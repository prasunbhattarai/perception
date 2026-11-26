"""Task 2: uncertainty calibration of the hidden-part estimates (post-hoc, fit on validation).

For each dataset the best combined configurations are re-run with raw hidden-node residuals
d (3,), predicted covariance C (3x3) and time-since-last-seen tau recorded.
Per sample NEES = d^T C^-1 d  (chi-square with 3 dof if calibrated).
Calibration maps fitted on VALIDATION, evaluated on TEST:
  raw      : as produced by the filter
  global   : C -> s C with one factor s = q95(NEES) / chi2_3(0.95)
  tau-bins : C -> s(tau) C, factor per occlusion-duration bin (uncertainty should grow
             the longer a part stays hidden); bins with < 200 samples fall back to global
Metrics: coverage at nominal 50/68/90/95/99 %, mean |coverage - nominal| (calibration error),
NEES/3, and sharpness = median predicted std (calibration must not just inflate everything).
Datasets: own simulation (protocol B, folded start), VR-Folding (start, mid), DOT real cloth.
Usage: python -I calibrate.py <results_dir> [sim|vr|dot ...]
"""
import json, os, sys
import numpy as np, torch
from scipy.stats import chi2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p6_combined as p6
p6.RECORD = True

LEVELS = np.array([0.50, 0.68, 0.90, 0.95, 0.99])
Q3 = chi2.ppf(LEVELS, 3)
BINS = [(1, 5), (6, 15), (16, 30), (31, 60), (61, 10 ** 9)]


def gather(outs):
    D, C, T = [], [], []
    for o in outs:
        if o is None: continue
        for d, c, t in o["raw"]: D.append(d); C.append(c); T.append(t)
    D, C, T = np.concatenate(D), np.concatenate(C), np.concatenate(T)
    nees = np.einsum("ni,nij,nj->n", D, np.linalg.inv(C + 1e-9 * np.eye(3)), D)
    return dict(nees=nees, tau=T, std=np.sqrt(np.trace(C, axis1=1, axis2=2) / 3))


def fit(val):
    g = np.quantile(val["nees"], 0.95) / chi2.ppf(0.95, 3)
    per = {}
    for lo, hi in BINS:
        m = (val["tau"] >= lo) & (val["tau"] <= hi)
        per[(lo, hi)] = float(np.quantile(val["nees"][m], 0.95) / chi2.ppf(0.95, 3)) if m.sum() >= 200 else float(g)
    return float(g), per


def factor(tau, g, per, mode):
    if mode == "raw": return np.ones_like(tau, dtype=float)
    if mode == "global": return np.full(len(tau), g)
    f = np.full(len(tau), g)
    for (lo, hi), s in per.items(): f[(tau >= lo) & (tau <= hi)] = s
    return f


def quantile_thresholds(val, by_tau):
    """Non-parametric recalibration (Kuleshov et al. 2018): the alpha-level region is
    {NEES <= empirical alpha-quantile of validation NEES}, optionally per tau bin."""
    thr = {None: np.quantile(val["nees"], LEVELS)}
    if by_tau:
        for lo, hi in BINS:
            m = (val["tau"] >= lo) & (val["tau"] <= hi)
            if m.sum() >= 200: thr[(lo, hi)] = np.quantile(val["nees"][m], LEVELS)
    return thr


def score(test, g, per, mode, val=None):
    if mode.startswith("quantile"):
        thr = quantile_thresholds(val, mode.endswith("tau"))
        T = np.tile(thr[None], (len(test["nees"]), 1))
        for k, v in thr.items():
            if k is None: continue
            m = (test["tau"] >= k[0]) & (test["tau"] <= k[1]); T[m] = v
        cov = (test["nees"][:, None] <= T).mean(0)
        s95 = T[:, 3] / chi2.ppf(0.95, 3)                       # implied variance factor at 95 %
        return dict(coverage=dict(zip([f"{int(l*100)}%" for l in LEVELS], cov.round(3).tolist())),
                    cal_error=float(np.abs(cov - LEVELS).mean()), nees3=float("nan"),
                    sharpness=float(np.median(test["std"] * np.sqrt(s95))), n=int(len(test["nees"])))
    s = factor(test["tau"], g, per, mode); n = test["nees"] / s
    cov = np.array([(n <= q).mean() for q in Q3])
    return dict(coverage=dict(zip([f"{int(l*100)}%" for l in LEVELS], cov.round(3).tolist())),
                cal_error=float(np.abs(cov - LEVELS).mean()), nees3=float(n.mean() / 3),
                sharpness=float(np.median(test["std"] * np.sqrt(s))), n=int(len(n)))


CACHE = "experiments/results/calib_cache"


def report(tag, val, test, out):
    os.makedirs(CACHE, exist_ok=True)
    g, per = fit(val)
    out[tag] = dict(global_factor=g, tau_factors={f"{a}-{b if b < 1e8 else 'inf'}": v for (a, b), v in per.items()})
    print(f"\n{tag}: fitted global factor {g:.2f}; per tau-bin " +
          ", ".join(f"{a}-{b if b < 1e8 else 'inf'}:{v:.2f}" for (a, b), v in per.items()), flush=True)
    np.savez_compressed(os.path.join(CACHE, tag.replace(" ", "_").replace("+", "p") + ".npz"),
                        **{f"val_{k}": v for k, v in val.items()}, **{f"test_{k}": v for k, v in test.items()})
    for mode in ("raw", "global", "tau-bins", "quantile", "quantile-tau"):
        r = score(test, g, per, mode, val); out[tag][mode] = r
        cv = r["coverage"]
        print(f"   {mode:9s} coverage 50/68/90/95/99 = {cv['50%']:.2f}/{cv['68%']:.2f}/{cv['90%']:.2f}/{cv['95%']:.2f}/{cv['99%']:.2f}"
              f"  cal.err {r['cal_error']:.3f}  NEES/3 {r['nees3']:.2f}  median std {r['sharpness']:.3f}", flush=True)


if __name__ == "__main__":
    rd = sys.argv[1]; which = sys.argv[2:] or ["sim", "vr", "dot"]
    path = os.path.join(rd, "calibration.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    if "sim" in which:
        tuned = json.load(open(os.path.join(rd, "p6_combined.json")))["B"]
        m = p6.PFS(use_vel=False).to(p6.DEV); m.load_state_dict(torch.load(os.path.join(rd, "pfsim_faith_mse.pt"), map_location=p6.DEV)); m.eval()
        val, test = p6.episodes(p6.load("experiments/sim", "val"), 60), p6.episodes(p6.load("experiments/sim", "test"), 100)
        for name in ("D  CCC + PF + EnKF", "D  kNN + PF + EnKF"):
            q = tuple(tuned[name]["q"])
            report(f"SIM {name.strip()}", gather(p6.run_config(p6.CONFIGS[name], val, "B", q, 0, m)),
                   gather(p6.run_config(p6.CONFIGS[name], test, "B", q, 1, m)), out)
            json.dump(out, open(path, "w"), indent=1)
    if "vr" in which:
        import vrf_pipeline as v
        tuned = json.load(open(os.path.join(rd, "p6_vr.json")))
        m = v.PFS(use_vel=False).to(v.DEV); m.load_state_dict(torch.load(os.path.join(rd, "pfvr_faith_mse.pt"), map_location=v.DEV)); m.eval()
        dv, dt = v.load_vr("experiments/vr/val.npz"), v.load_vr("experiments/vr/test.npz")
        for prot in ("start", "mid"):
            for name in ("D  kNN + PF + EnKF", "D  CCC + PF + EnKF"):
                pr = tuple(tuned[prot][name]["params"]); cfg = v.CONFIGS[name]
                report(f"VR-{prot} {name.strip()}", gather(v.run_cfg(cfg, dv, list(range(len(dv["X"]))), prot, pr, 0, m)),
                       gather(v.run_cfg(cfg, dt, list(range(len(dt["X"]))), prot, pr, 1, m)), out)
                json.dump(out, open(path, "w"), indent=1)
    if "dot" in which:
        import dot_combined as dc
        res = json.load(open(os.path.join(rd, "dot20_combined.json")))
        dyn = json.load(open(os.path.join(rd, "dot20_dynamics.json")))
        tag = "vel" if dyn["PF vel (MSE)"]["err1"] < dyn["PF faith (MSE)"]["err1"] else "faith"
        held = ["C25", "C26", "C27"]                                   # never seen by this model
        m = dc.PF2(use_vel=(tag == "vel")).to(dc.DEV); m.load_state_dict(torch.load(os.path.join(rd, f"pfdot17_{tag}.pt"), map_location=dc.DEV)); m.eval()
        seqs, train, test = dc.load_dot("experiments/data/dot_clean.npz")
        best = min((k for k in res if not k.startswith("A")), key=lambda k: res[k]["err_hidden"])
        cfg, pr = dc.CONFIGS[best], tuple(res[best]["params"])
        val_seqs = held
        report(f"DOT(held-out calib) {best.strip()}", gather([dc.run(cfg, seqs[s], pr, m, seed=0) for s in val_seqs]),
               gather([dc.run(cfg, seqs[s], pr, m, seed=1) for s in test]), out)
        json.dump(out, open(path, "w"), indent=1)
