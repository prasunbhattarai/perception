"""C1 (8 Dec 2026): does the hidden-state model's DISAGREEMENT between its 4 hypotheses tell us how wrong a hidden point
is, beyond the ensemble's own spread? If yes, use it for honest per-point uncertainty and a layer-ambiguity flag.

Base system = the shipped SDK setting: A1 + resample 0.25 + gates (min_obs 10, gap 1.0), TAPNext++ + sceptical.
Data: dev 70, both protocols; every 2nd frame, every hidden point after the plug-in (studies/hidden_model.C1_LOG):
error of the ensemble mean, ensemble covariance Ce, the model's probability-weighted hypothesis covariance Ch, distance
to the nearest hypothesis, frames since last seen (tau). Frames skipped by the min_obs gate are not logged.

Honest split: garments split in two halves by a fixed seed. Everything is FITTED on half A and SCORED on half B.
Covariance candidates (all scaled to 95% coverage on A; chi-square 3 dof, d^2 <= 7.815):
  E    s * Ce
  ED   s * tau^-g * Ce             (duration-shaped, like the SDK's calibration)
  EH   s * (Ce + a Ch)             (a from {0.25, 0.5, 1, 2, 4}: sharpest at 95% on A)
  EHD  s * tau^-g * (Ce + a Ch)
Scored on B: coverage (target 0.95), sharpness = median geometric-mean std (det^(1/6), spacings), coverage by tau quartile,
and AUROC for "bad point" (error > 1.5 spacings) of each uncertainty size and of the nearest-hypothesis distance.

Pre-set rule (written before running): C1 is ADOPTED if, on half B, for BOTH protocols, EH beats E or EHD beats ED:
  coverage within 0.02 of 0.95 for both, the model version >= 5% sharper, and its AUROC >= the counterpart's + 0.02.
Otherwise C1 is not adopted (the flag may still be reported if its AUROC alone is >= 0.70, as information only).
Results: studies/results/c1_confidence.json (+ logs in studies/results/c1_logs_*.npz, git-ignored); log
studies/c1_confidence_log.txt. Usage: python -I studies/c1_confidence.py run | analyse | all
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_model as H
import acc_plan as A                     # registers the A1 / R0 weights in H.MODEL

RES = os.path.join(H.ROOT, "studies", "results", "c1_confidence.json")
LOGS = os.path.join(H.ROOT, "studies", "results", "c1_logs_{}.npz")
TAG = "TAPNext++ + sceptical"; ARM, BETA = "A1", 0.25
BAD = 1.5; CHI95 = 7.815; AS = [0.25, 0.5, 1.0, 2.0, 4.0]; GS = np.linspace(0.0, 1.0, 11)
IU = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2])


def run():
    for ds in ("vr_mid", "vr_start"):
        if os.path.exists(LOGS.format(ds)):
            continue
        H.PLUG_MODE = "resample"; H.GATE_MIN_OBS, H.GATE_GAP = 10, 1.0; H.C1_LOG = []
        rows, wl = H.tracker_run(ARM, BETA, ds, TAG, "dev", name_extra="_c1_diag")
        L = np.concatenate(H.C1_LOG); H.C1_LOG = None
        np.savez_compressed(LOGS.format(ds), log=L)
        print(f"{ds}: {len(L)} hidden point-frames logged (median hidden {np.median([r['err_hidden'] for r in rows]):.3f}, "
              f"wrong layer {wl:.1%})", flush=True)


def unpack(v):
    M = np.zeros((len(v), 3, 3)); M[:, IU[0], IU[1]] = v; M[:, IU[1], IU[0]] = v
    return M


def d2(err, C):
    C = C + 1e-9 * np.eye(3)
    return np.einsum("ni,ni->n", err, np.linalg.solve(C, err[..., None])[..., 0])


def fit_scale(err, C, w):
    """smallest s with 95% of d^2(C * w * s) <= CHI95, i.e. s = q95(d^2 / CHI95) of the unit-scaled covariance."""
    return float(np.quantile(d2(err, C * w[:, None, None]) / CHI95, 0.95))


def sharp(C):
    return float(np.median(np.linalg.det(C + 1e-12 * np.eye(3)).clip(1e-30) ** (1 / 6)))


def auroc(score, y):
    from scipy.stats import rankdata
    r = rankdata(score); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def analyse():
    rng = np.random.default_rng(20261208); res = {}
    for ds in ("vr_mid", "vr_start"):
        L = np.load(LOGS.format(ds))["log"].astype(np.float64)
        gid = L[:, 0].astype(int); err = L[:, 2:5]; Ce = unpack(L[:, 5:11]); Ch = unpack(L[:, 11:17]); dn = L[:, 17]
        tau = np.maximum(L[:, 18], 1.0)
        g = np.unique(gid); ga = set(rng.permutation(g)[: len(g) // 2].tolist()); inA = np.isin(gid, list(ga)); inB = ~inA
        bad = np.linalg.norm(err, axis=1) > BAD
        out = dict(n_A=int(inA.sum()), n_B=int(inB.sum()), bad_share=float(bad.mean()))

        def fitted(name, C):
            best = None
            for gg in (GS if name.endswith("D") else [0.0]):
                w = tau ** (-gg); s = fit_scale(err[inA], C[inA], w[inA])
                sh = sharp(C[inA] * (w[inA] * s)[:, None, None])
                if best is None or sh < best[0]:
                    best = (sh, gg, s)
            _, gg, s = best; Cs = C * (tau ** (-gg) * s)[:, None, None]
            cov = d2(err[inB], Cs[inB]) <= CHI95
            q = np.quantile(tau[inB], [0.25, 0.5, 0.75]); qb = np.digitize(tau[inB], q)
            return dict(g=float(gg), s=s, cover_B=float(cov.mean()), sharp_B=sharp(Cs[inB]),
                        cover_by_tau_quartile=[float(cov[qb == k].mean()) for k in range(4)],
                        auroc_B=auroc(np.linalg.det(Cs[inB]), bad[inB])), Cs

        r = {}
        for name in ("E", "ED"):
            r[name], _ = fitted(name, Ce)
        for name in ("EH", "EHD"):
            best = None
            for a in AS:
                cand, _ = fitted(name, Ce + a * Ch)
                # choose a on A only: refit on A and compare sharpness on A
                w = np.ones(inA.sum()) if name == "EH" else tau[inA] ** (-cand["g"])
                shA = sharp((Ce + a * Ch)[inA] * (w * cand["s"])[:, None, None])
                if best is None or shA < best[0]:
                    best = (shA, a, cand)
            r[name] = dict(best[2], a=best[1])
        out["candidates"] = r
        out["flag_auroc_B"] = dict(nearest_hypothesis_dist=auroc(dn[inB], bad[inB]),
                                   hypothesis_spread=auroc(np.trace(Ch[inB], axis1=1, axis2=2), bad[inB]),
                                   ensemble_spread=auroc(np.trace(Ce[inB], axis1=1, axis2=2), bad[inB]))
        res[ds] = out
        print(f"\n{ds}: {out['n_A']} / {out['n_B']} point-frames (A / B), bad {out['bad_share']:.1%}", flush=True)
        for k, v in r.items():
            print(f"  {k:4s} a={v.get('a', '-')!s:4s} g={v['g']:.1f}: cover B {v['cover_B']:.3f} sharp B {v['sharp_B']:.3f} sp "
                  f"AUROC {v['auroc_B']:.3f} | cover by tau quartile {' '.join(f'{c:.2f}' for c in v['cover_by_tau_quartile'])}", flush=True)
        print("  flag AUROC (B): " + ", ".join(f"{k} {v:.3f}" for k, v in out["flag_auroc_B"].items()), flush=True)

    def wins(m, base):
        return all(abs(res[ds]["candidates"][m]["cover_B"] - 0.95) <= 0.02 and abs(res[ds]["candidates"][base]["cover_B"] - 0.95) <= 0.02
                   and res[ds]["candidates"][m]["sharp_B"] <= 0.95 * res[ds]["candidates"][base]["sharp_B"]
                   and res[ds]["candidates"][m]["auroc_B"] >= res[ds]["candidates"][base]["auroc_B"] + 0.02
                   for ds in ("vr_mid", "vr_start"))
    v = dict(EH_beats_E=wins("EH", "E"), EHD_beats_ED=wins("EHD", "ED"))
    v["adopt"] = v["EH_beats_E"] or v["EHD_beats_ED"]
    v["flag_informative"] = all(res[ds]["flag_auroc_B"]["nearest_hypothesis_dist"] >= 0.70 or res[ds]["flag_auroc_B"]["hypothesis_spread"] >= 0.70
                                for ds in ("vr_mid", "vr_start"))
    res["verdict"] = v; json.dump(res, open(RES, "w"), indent=1)
    print(f"\nVERDICT C1: {v}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("run", "all"):
        run()
    if cmd in ("analyse", "all"):
        analyse()
