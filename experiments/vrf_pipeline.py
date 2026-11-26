"""VR-Folding versions of (1) ParticleFormer training and (2) the P6 combined-system test.

Differences from the own-simulator pipeline: two grippers (left/right hand), positions from
the gripped mesh vertex, per-hand grasp flags; T-shirts are two-layered from frame 0.
  train : python -I vrf_pipeline.py train <vr_dir> <results_dir>
  test  : python -I vrf_pipeline.py test  <vr_dir> <results_dir> [start|mid ...]
Protocols: start = track nodes visible at frame 0 (flattened shirt, back layer hidden);
           mid   = start at 40% of the video (partially folded), nodes visible then.
"""
import json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pf_sim
from pf_sim import PFS, DEV, train as pf_train, evaluate, hold_fn, damped_fn
import p6_combined as p6
from p6_combined import R_OBS, NE, new_out, metrics_frame, agg, run_enkf, egd, wrm_matrix_any
from ccc import ccc_edges, knn_edges

K = 5


def park(gpos, gflag, X):
    g = gpos.copy()
    for h in range(g.shape[1]):
        last = X[0].mean(0) + np.array([0, 0, -10.0])
        for t in range(len(g)):
            if np.isnan(g[t, h]).any(): g[t, h] = last
            else: last = g[t, h]
    return g


def load_vr(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def windows_vr(d, stride, k=K):
    Pv, C, EE, GF, Y, VY, FOLD = [], [], [], [], [], [], []
    for e in range(len(d["X"])):
        X, L = d["X"][e], d["length"][e]
        g = park(d["gpos"][e], d["gflag"][e], X); gf = d["gflag"][e].astype(np.float32)
        far = np.argwhere(np.triu(d["geo"][e] >= 4))
        for t in range(1, L - k, stride):
            Pv.append(X[t - 1]); C.append(X[t]); Y.append(X[t + 1:t + 1 + k])
            EE.append(g[t:t + k + 1]); GF.append(gf[t + 1:t + 1 + k]); VY.append(d["vis"][e, t + 1:t + 1 + k])
            FOLD.append(np.linalg.norm(X[t, far[:, 0]] - X[t, far[:, 1]], axis=1).min() < 1.0)
    T = lambda a, dt=torch.float32: torch.tensor(np.stack(a), dtype=dt)
    return dict(Pv=T(Pv), C=T(C), EE=T(EE), GF=T(GF), Y=T(Y), VY=T(VY, torch.bool), FOLD=T(FOLD, torch.bool))


# ----------------------------------------------------------------------------- test (combined)
def setup_vr(d, e, protocol, rng):
    X, L = d["X"][e].astype(np.float64), int(d["length"][e])
    t0 = 0 if protocol == "start" else int(0.4 * L)
    nodes = np.flatnonzero(d["vis"][e, t0])
    if len(nodes) < 10 or L - t0 < 6: return None
    Z = X[:L, nodes] + R_OBS * rng.standard_normal((L, len(nodes), 3))
    return dict(X=X[:L, nodes], V=d["vis"][e, :L][:, nodes], Z=Z,
                g=park(d["gpos"][e], d["gflag"][e], X)[:L].astype(np.float64), gf=d["gflag"][e, :L],
                L=L, t0=t0, Q=len(nodes))


class Trans2:
    """ParticleFormer transition with two grippers (EnKF members batched)."""
    def __init__(self, model): self.model = model

    @torch.no_grad()
    def __call__(self, x, xp, g0, g1, gf):
        n = len(x)
        xt = torch.tensor(x, dtype=torch.float32, device=DEV)
        ee = torch.tensor(g0, dtype=torch.float32, device=DEV)[None].expand(n, -1, -1)
        u = torch.tensor(g1 - g0, dtype=torch.float32, device=DEV)[None].expand(n, -1, -1)
        f = torch.tensor(gf, dtype=torch.float32, device=DEV)[None].expand(n, -1)
        return x + self.model.step(xt, ee, u, f).double().cpu().numpy()


def run_enkf_vr(S, model, q, G, loc_c, inext=False, filt=True, rng=None):
    """Adapter: reuse p6.run_enkf by giving it per-step gripper arrays through a closure."""
    tr = Trans2(model)
    S2 = dict(S); t_ = {"t": S["t0"]}

    class Shim:                       # p6.run_enkf calls trans(ens, ensp, g[t-1], g[t], grasp)
        def __call__(self, ens, ensp, g0, g1, grasp):
            t = t_["t"] + 1; t_["t"] = t
            return tr(ens, ensp, S["g"][t - 1], S["g"][t], (S["gf"][t - 1] & S["gf"][t]).astype(np.float32))
    S2["H"] = np.zeros(S["L"], int); S2["g"] = np.zeros((S["L"], 3))
    locD = egd(S["Z"][S["t0"]], G) if filt else None
    return run_enkf(S2, Shim(), q, E_noise=G, E_inext=G if inext else None, filt=filt, rng=rng, loc_D=locD, loc_c=loc_c)


def run_hu_vr(S, G, q, R=2.0, kappa=0.5):
    Q, Z, t0 = S["Q"], S["Z"], S["t0"]
    D = egd(Z[t0], G)
    Xs = np.vstack([Z[t0], np.zeros((Q, 3))])
    P = np.block([[R_OBS ** 2 * np.eye(Q), np.zeros((Q, Q))], [np.zeros((Q, Q)), (3 * q) ** 2 * np.eye(Q)]])
    out = new_out(); near = {}
    for t in range(t0 + 1, S["L"]):
        vp = S["V"][t - 1]; vidx = np.flatnonzero(vp); pos = Xs[:Q]
        act = [h for h in range(2) if S["gf"][t - 1, h] and S["gf"][t, h]]
        for h in range(2):
            if h not in act: near.pop(h, None)
        if act:
            rows, cols, Pa = [D], [], [pos]
            for h in act:
                if h not in near: near[h] = int(np.argmin(np.linalg.norm(pos - S["g"][t - 1, h], axis=1)))
            Dg = np.array([np.linalg.norm(S["g"][t - 1, h] - pos[near[h]]) + D[near[h]] for h in act])     # (A,Q)
            Gm = np.zeros((len(act), len(act))) + 1e9; np.fill_diagonal(Gm, 0)
            Da = np.block([[D, Dg.T], [Dg, Gm]])
            Pa = np.vstack([pos, S["g"][t - 1, act]])
            Psi = wrm_matrix_any(Pa, np.concatenate([vidx, Q + np.arange(len(act))]), Da, R)[:Q]
            A = np.zeros((Q, Q)); A[:, vidx] = Psi[:, :len(vidx)]
            Bg = Psi[:, len(vidx):] @ (S["g"][t, act] - S["g"][t - 1, act])
        else:
            A = np.zeros((Q, Q)); A[:, vidx] = wrm_matrix_any(pos, vidx, D, R); Bg = np.zeros((Q, 3))
        I = np.eye(Q); F = np.block([[I, A], [np.zeros((Q, Q)), A]])
        Dq = np.diag(np.where(vp, 1.0, kappa)) * q ** 2
        Xs = F @ Xs + np.vstack([Bg, Bg]); P = F @ P @ F.T + np.block([[Dq, Dq], [Dq, Dq]])
        vis = S["V"][t]; idx = np.flatnonzero(vis)
        if len(idx):
            HP = P[idx]; Sm = HP[:, idx] + R_OBS ** 2 * np.eye(len(idx)); Kg = np.linalg.solve(Sm, HP).T
            Xs = Xs + Kg @ (Z[t, idx] - Xs[idx]); P = P - Kg @ HP; P = 0.5 * (P + P.T)
        metrics_frame(out, Xs[:Q], np.diag(P)[:Q, None, None] * np.eye(3)[None], S["X"][t], vis)
    return out


CONFIGS = {
    "E1 Hu-WRM + KF [CCC]":       dict(kind="hu", graph="CCC"),
    "E1 Hu-WRM + KF [kNN]":       dict(kind="hu", graph="kNN"),
    "A  PF alone (no filter)":    dict(kind="pf", graph=None, filt=False),
    "B  PF + EnKF (no topology)": dict(kind="pf", graph=None),
    "D  kNN + PF + EnKF":         dict(kind="pf", graph="kNN"),
    "D  CCC + PF + EnKF":         dict(kind="pf", graph="CCC"),
    "D+ CCC + PF + EnKF + inext": dict(kind="pf", graph="CCC", inext=True),
}


def build_graph(name, P):
    return None if name is None else (knn_edges(P, 6) if name == "kNN" else ccc_edges(P, 0.8, 0.5))


def run_cfg(cfg, d, eps, protocol, params, seed, model):
    rng = np.random.default_rng(seed); outs = []
    for e in eps:
        S = setup_vr(d, e, protocol, rng)
        if S is None: outs.append(None); continue
        G = cfg["graph_fn"](S["Z"][S["t0"]]) if "graph_fn" in cfg else build_graph(cfg["graph"], S["Z"][S["t0"]])
        if cfg["kind"] == "hu": outs.append(run_hu_vr(S, G, params[0]))
        else: outs.append(run_enkf_vr(S, model, params[0], G, params[1], cfg.get("inext", False), cfg.get("filt", True), rng))
    return outs


if __name__ == "__main__":
    mode, vd, rd = sys.argv[1], sys.argv[2], sys.argv[3]
    if mode == "train":
        tr = windows_vr(load_vr(os.path.join(vd, "train.npz")), 1)
        va = windows_vr(load_vr(os.path.join(vd, "val.npz")), 2)
        te = windows_vr(load_vr(os.path.join(vd, "test.npz")), 1)
        print(f"windows train {len(tr['C'])} val {len(va['C'])} test {len(te['C'])} (folded test {int(te['FOLD'].sum())})", flush=True)
        res = {}
        bd = min((0.0, 0.5, 0.8, 0.9, 1.0), key=lambda dd: evaluate(damped_fn(dd), tr, limit=3000)["err5"])
        for name, fn in [("hold", hold_fn), (f"damped velocity ({bd})", damped_fn(bd))]:
            res[name] = evaluate(fn, te); print(name, {k: round(v, 4) for k, v in res[name].items()}, flush=True)
        m = PFS(use_vel=False).to(DEV); pf_train(m, tr, va, "mse", epochs=20); m.eval()
        res["PF faithful (MSE)"] = evaluate(lambda *a: m.rollout(*a), te, gpu=True)
        print("PF faithful (MSE)", {k: round(v, 4) for k, v in res["PF faithful (MSE)"].items()}, flush=True)
        torch.save(m.state_dict(), os.path.join(rd, "pfvr_faith_mse.pt"))
        json.dump(res, open(os.path.join(rd, "pf_vr.json"), "w"), indent=1)
    else:
        prots = sys.argv[4:] or ["start", "mid"]
        model = PFS(use_vel=False).to(DEV)
        model.load_state_dict(torch.load(os.path.join(rd, "pfvr_faith_mse.pt"), map_location=DEV)); model.eval()
        dv, dt = load_vr(os.path.join(vd, "val.npz")), load_vr(os.path.join(vd, "test.npz"))
        ve, te = list(range(min(10, len(dv["X"])))), list(range(len(dt["X"])))
        allres = {}
        for prot in prots:
            print(f"\n=== VR-Folding protocol {prot} ===", flush=True); res = {}
            for name, cfg in CONFIGS.items():
                t0 = time.time()
                grid = [(q,) for q in (0.03, 0.06, 0.12)] if cfg["kind"] == "hu" else \
                       ([(0.0, 3.0)] if not cfg.get("filt", True) else [(q, c) for q in (0.03, 0.06, 0.12) for c in (1.5, 3.0)])
                best = grid[0] if len(grid) == 1 else min(grid, key=lambda pr: agg(run_cfg(cfg, dv, ve, prot, pr, 0, model), "err_hidden"))
                outs = run_cfg(cfg, dt, te, prot, best, 1, model)
                r = {k: agg(outs, k) for k in ("err_hidden", "haus_hidden", "err_vis", "nees_hidden", "cover95")}
                r.update(params=best, n=sum(o is not None for o in outs),
                         per_episode=[float(np.mean(o["err_hidden"])) if o is not None and len(o["err_hidden"]) else None for o in outs])
                res[name] = r
                print(f"  {name:30s} params={best} hid={r['err_hidden']:.3f} haus={r['haus_hidden']:.3f} vis={r['err_vis']:.3f} "
                      f"NEES/3={r['nees_hidden']:.2f} cov95={r['cover95']:.2f} ({r['n']} eps, {time.time()-t0:.0f}s)", flush=True)
                allres[prot] = res
                json.dump(allres, open(os.path.join(rd, "p6_vr.json"), "w"), indent=1)
