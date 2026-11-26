"""Task 3: the combined system on REAL cloth (DOT), with the enlarged training set.

Train: ParticleFormer (pf2_dynamics.PF2: two held-corner end-effector particles as actions)
on the 20 clean training sequences (85/15 time split for validation); faithful (no velocity)
and +velocity variants. Open-loop comparison vs hold / damped / linear corner model / Hu WRM.
Test: identical protocol to P1 (hu_ekf.py): DOT C06, C07, C08, C10, first 300 frames,
5x5 patch occlusions (60 of every 120 frames), observation noise 0.1, same RNG seeds -> the
observations are bit-identical to P1, so P1's Hu-EKF numbers are a direct baseline.
Usage: python -I dot_combined.py train <dot_clean.npz> <results_dir>
       python -I dot_combined.py test  <dot_clean.npz> <results_dir>
"""
import json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pf2_dynamics as p2
from pf2_dynamics import PF2, DEV, windows, evaluate, hold_fn, damped_fn, linear_fn, fit_linear, hu_fn
from hu_ekf import GRIP
from pilot_filter import occlusion_masks
import p6_combined as p6
from p6_combined import run_enkf, egd, agg
from ccc import ccc_edges, knn_edges


def load_dot(path):
    d = np.load(path)
    seqs = {str(s): d[f"X_{s}"] / float(d[f"spacing_{s}"]) for s in d["names"]}
    return seqs, [str(s) for s in d["train"]], [str(s) for s in d["test"]]


class PF2Trans:
    def __init__(self, model, S):
        self.m, self.S, self.t = model, S, S["t0"]

    @torch.no_grad()
    def __call__(self, ens, ensp, *_):
        self.t += 1; t = self.t; n = len(ens)
        x = torch.tensor(ens, dtype=torch.float32, device=DEV)
        ee = torch.tensor(self.S["corners"][t - 1], dtype=torch.float32, device=DEV)[None].expand(n, -1, -1)
        u = torch.tensor(self.S["corners"][t] - self.S["corners"][t - 1], dtype=torch.float32, device=DEV)[None].expand(n, -1, -1)
        v = torch.tensor(ens - ensp, dtype=torch.float32, device=DEV) if self.m.use_vel else None
        return ens + self.m.step(x, ee, u, v).double().cpu().numpy()


def setup(Xn, seed=1, T=300):
    X = Xn[:T].astype(np.float64)
    rng = np.random.default_rng(seed); M = occlusion_masks(len(X), rng)
    Z = X + 0.1 * rng.standard_normal(X.shape)                      # identical to P1 / pilot
    return dict(X=X, V=~M, Z=Z, corners=X[:, GRIP], H=np.zeros(len(X), int), g=np.zeros((len(X), 3)),
                L=len(X), t0=0, Q=X.shape[1])


def run(cfg, Xn, params, model, seed=1):
    S = setup(Xn, seed)
    G = {"none": None, "kNN": knn_edges(S["Z"][0], 6), "CCC": ccc_edges(S["Z"][0], 0.8, 1.0)}[cfg["graph"]]
    filt = cfg.get("filt", True)
    return run_enkf(S, PF2Trans(model, S), params[0], E_noise=G, E_inext=G if cfg.get("inext") else None,
                    sig_l=0.15, filt=filt, rng=np.random.default_rng(100 + seed),
                    loc_D=egd(S["Z"][0], G) if filt else None, loc_c=params[1])


CONFIGS = {
    "A  PF alone (no filter)":    dict(graph="none", filt=False),
    "B  PF + EnKF (no topology)": dict(graph="none"),
    "D  kNN + PF + EnKF":         dict(graph="kNN"),
    "D  CCC + PF + EnKF":         dict(graph="CCC"),
    "D+ CCC + PF + EnKF + inext": dict(graph="CCC", inext=True),
}

if __name__ == "__main__":
    mode, path, rd = sys.argv[1], sys.argv[2], sys.argv[3]
    seqs, train, test = load_dot(path)
    holdout = mode.endswith("17")                       # 'train17': leave C25-C27 out for calibration
    if holdout: train = [s for s in train if s not in ("C25", "C26", "C27")]
    if mode.startswith("train"):
        tr = windows([seqs[s][:int(0.85 * len(seqs[s]))].astype(np.float32) for s in train])
        va = windows([seqs[s][int(0.85 * len(seqs[s])):].astype(np.float32) for s in train])
        te = windows([seqs[s].astype(np.float32) for s in test])
        print(f"windows train {len(tr[1])} val {len(va[1])} test {len(te[1])}", flush=True)
        res = {}
        bd = min((0.0, 0.5, 0.75, 0.9, 1.0), key=lambda d: evaluate(damped_fn(d), tr)["err5"])
        for name, fn in [("hold", hold_fn), (f"damped velocity ({bd})", damped_fn(bd)),
                         ("linear corner model", linear_fn(fit_linear(tr))), ("Hu WRM transition (R=5)", hu_fn(5.0))]:
            res[name] = evaluate(fn, te); print(name, {k: round(v, 4) for k, v in res[name].items()}, flush=True)
        for tag, use_vel in ((("vel", True),) if holdout else (("faith", False), ("vel", True))):
            print(f"PF {tag}", flush=True)
            m = PF2(use_vel=use_vel).to(DEV); p2.train(m, tr, va, "mse", epochs=25); m.eval()
            res[f"PF {tag} (MSE)"] = evaluate(lambda Pv, C, EE, m=m: m.rollout(Pv.to(DEV), C.to(DEV), EE.to(DEV)), te)
            print(" ", {k: round(v, 4) for k, v in res[f"PF {tag} (MSE)"].items()}, flush=True)
            torch.save(m.state_dict(), os.path.join(rd, f"pfdot{'17' if holdout else '20'}_{tag}.pt"))
            json.dump(res, open(os.path.join(rd, f"dot{'17' if holdout else '20'}_dynamics.json"), "w"), indent=1)
    else:
        dyn = json.load(open(os.path.join(rd, "dot20_dynamics.json")))
        tag = "vel" if dyn["PF vel (MSE)"]["err1"] < dyn["PF faith (MSE)"]["err1"] else "faith"
        model = PF2(use_vel=(tag == "vel")).to(DEV)
        model.load_state_dict(torch.load(os.path.join(rd, f"pfdot20_{tag}.pt"), map_location=DEV)); model.eval()
        print(f"using PF {tag} (better 1-step on test windows -- the quantity the filter uses)", flush=True)
        tune_seqs = [s for s in train[:2]]
        res = {}
        for name, cfg in CONFIGS.items():
            t0 = time.time()
            grid = [(0.0, 3.0)] if not cfg.get("filt", True) else [(q, c) for q in (0.03, 0.06, 0.12) for c in (1.5, 3.0)]
            best = grid[0] if len(grid) == 1 else min(grid, key=lambda pr: np.mean(
                [np.mean(run(cfg, seqs[s][:100], pr, model, seed=0)["err_hidden"]) for s in tune_seqs]))
            outs = [run(cfg, seqs[s], best, model, seed=1) for s in test]
            r = {k: agg(outs, k) for k in ("err_hidden", "haus_hidden", "err_vis", "nees_hidden", "cover95")}
            r.update(params=best, per_seq=[float(np.mean(o["err_hidden"])) for o in outs]); res[name] = r
            print(f"  {name:30s} params={best} hid={r['err_hidden']:.3f} haus={r['haus_hidden']:.3f} vis={r['err_vis']:.3f} "
                  f"NEES/3={r['nees_hidden']:.2f} cov95={r['cover95']:.2f} ({time.time()-t0:.0f}s)", flush=True)
            json.dump(res, open(os.path.join(rd, "dot20_combined.json"), "w"), indent=1)
        hu = json.load(open(os.path.join(rd, "hu_ekf.json")))["results"]
        for k in ("Hu faithful (CCC-EGD, hidden Q x0.5)", "Hu uniform + inextensibility"):
            print(f"  [P1 baseline, same observations] {k:38s} hid={np.mean([x['err_hidden'] for x in hu[k]]):.3f} "
                  f"NEES/3={np.mean([x['nees_hidden'] for x in hu[k]]):.2f} cov95={np.mean([x['cover95'] for x in hu[k]]):.2f}")
