"""P6: combined system on simulated folded cloth -- CCC + ParticleFormer + Kalman filter.

Two protocols (simulated test episodes, observation noise r = 0.1, top-down visibility):
  A "track from start": all 225 particles tracked from the flat initial frame (graph built
    on the flat cloth -> topology is trivially right; isolates the dynamics model).
  B "folded start" (as P5c): start after the first fold; nodes = particles visible then;
    graph built from their noisy positions (kNN vs CCC h=0.5) -> CCC matters here.
Filters / configurations:
  E1  Hu-WRM + KF      : Hu et al. transition (WRM on graph EGD, gripper control), exact KF
  E2  damped-vel EnKF  : damped velocity transition, graph-correlated process noise
  A   PF alone         : ParticleFormer rollout, visible nodes reset to observations, no filter
  B   PF + EnKF        : ParticleFormer transition, diagonal process noise (no topology)
  D   G + PF + EnKF    : ParticleFormer transition, process noise correlated over graph G
                         (G = CCC -> full combination; G = kNN -> control)
  D+  ... + inextensibility pseudo-observations on G's edges
ParticleFormer = faithful model trained on simulation (pfsim_faith_mse.pt): no velocity,
gripper particle with motion + grasp flag. Inside the filter it is fed the CURRENT node set
(partial sets in protocol B, as ParticleFormer itself takes partial point clouds).
EnKF: stochastic EnKF, Ne members, perturbed observations, multiplicative inflation.
Process noise q tuned per configuration on validation episodes.

Usage: python -I p6_combined.py <sim_dir> <results_dir> [A|B ...]
"""
import json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cloth_sim as cs
from ccc import ccc_edges, knn_edges
from p5_ccc import egd, wrm_matrix_any, load
from pf_sim import PFS, DEV

R_OBS = 0.1
NE = 48


def spatial_cov(Q, E, alpha=0.05):
    if E is None: return np.eye(Q)
    L = np.zeros((Q, Q))
    for a, b in E:
        L[a, b] -= 1; L[b, a] -= 1; L[a, a] += 1; L[b, b] += 1
    K = np.linalg.inv(L + alpha * np.eye(Q)); d = np.sqrt(np.diag(K))
    return K / np.outer(d, d)


def episode_setup(ep, protocol, rng):
    X, V, GR, H, L = ep
    if protocol == "A":
        t0 = 0
    else:
        rel = np.flatnonzero((H[:L - 1] >= 0) & (H[1:L] < 0))
        if len(rel) < 2: return None
        t0 = rel[0] + 1
    nodes = np.arange(cs.N) if protocol == "A" else np.flatnonzero(V[t0])
    Z = X[:L, nodes].astype(np.float64) + R_OBS * rng.standard_normal((L, len(nodes), 3))
    g = GR[:L].astype(np.float64).copy()
    last = X[0].mean(0) + np.array([0, 0, -10.0])
    for t in range(L):
        if np.isnan(g[t]).any(): g[t] = last
        else: last = g[t]
    return dict(X=X[:L, nodes].astype(np.float64), V=V[:L, nodes], Z=Z, g=g, H=H[:L], L=L, t0=t0, Q=len(nodes))


def metrics_frame(out, est, cov, truth, vis):
    e = np.linalg.norm(est - truth, axis=1)
    if "raw" in out and cov is not None:                    # time since each node was last seen
        tau = np.where(vis, 0, out.get("_tau", np.zeros(len(vis))) + 1); out["_tau"] = tau
        h = ~vis
        if h.any(): out["raw"].append(((est - truth)[h], cov[h], tau[h]))
    if vis.any(): out["err_vis"].append(e[vis].mean())
    hid = np.flatnonzero(~vis)
    if len(hid):
        out["err_hidden"].append(e[hid].mean()); out["haus_hidden"].append(e[hid].max())
        if cov is not None:
            C = cov[hid] + 1e-9 * np.eye(3); d = (est - truth)[hid]
            nees = np.einsum("ni,nij,nj->n", d, np.linalg.inv(C), d)
            out["nees_hidden"].append(nees.mean() / 3); out["cover95"].append((nees <= 7.815).mean())


RECORD = False          # calibrate.py sets True to keep raw hidden-node residuals/covariances


def new_out():
    o = {"err_hidden": [], "haus_hidden": [], "err_vis": [], "nees_hidden": [], "cover95": []}
    if RECORD: o["raw"] = []
    return o


# ------------------------------------------------------------------ E1: Hu-WRM linear KF
def run_hu(S, E, q, R=2.0, kappa=0.5):
    Q, Z, t0 = S["Q"], S["Z"], S["t0"]
    D = egd(Z[t0], E)
    Xs = np.vstack([Z[t0], np.zeros((Q, 3))])
    P = np.block([[R_OBS ** 2 * np.eye(Q), np.zeros((Q, Q))], [np.zeros((Q, Q)), (3 * q) ** 2 * np.eye(Q)]])
    out = new_out(); near = None
    for t in range(t0 + 1, S["L"]):
        vp = S["V"][t - 1]; vidx = np.flatnonzero(vp); pos = Xs[:Q]
        if S["H"][t - 1] >= 0 and S["H"][t] >= 0:
            g0, g1 = S["g"][t - 1], S["g"][t]
            if near is None: near = int(np.argmin(np.linalg.norm(pos - g0, axis=1)))
            Dg = np.linalg.norm(g0 - pos[near]) + D[near]
            Da = np.vstack([np.hstack([D, Dg[:, None]]), np.append(Dg, 0)[None]])
            Psi = wrm_matrix_any(np.vstack([pos, g0]), np.append(vidx, Q), Da, R)[:Q]
            A = np.zeros((Q, Q)); A[:, vidx] = Psi[:, :len(vidx)]; Bg = Psi[:, -1:] @ (g1 - g0)[None]
        else:
            near = None
            A = np.zeros((Q, Q)); A[:, vidx] = wrm_matrix_any(pos, vidx, D, R); Bg = np.zeros((Q, 3))
        I = np.eye(Q); F = np.block([[I, A], [np.zeros((Q, Q)), A]])
        Dq = np.diag(np.where(vp, 1.0, kappa)) * q ** 2
        Xs = F @ Xs + np.vstack([Bg, Bg]); P = F @ P @ F.T + np.block([[Dq, Dq], [Dq, Dq]])
        vis = S["V"][t]; idx = np.flatnonzero(vis)
        if len(idx):
            HP = P[idx]; Sm = HP[:, idx] + R_OBS ** 2 * np.eye(len(idx)); K = np.linalg.solve(Sm, HP).T
            Xs = Xs + K @ (Z[t, idx] - Xs[idx]); P = P - K @ HP; P = 0.5 * (P + P.T)
        cov = np.diag(P)[:Q, None, None] * np.eye(3)[None]
        metrics_frame(out, Xs[:Q], cov, S["X"][t], vis)
    return out


# ------------------------------------------------------------------ EnKF (PF / damped)
def gaspari_cohn(r):
    """Gaspari & Cohn (1999) 5th-order compactly supported correlation, r = d / c (zero for r >= 2)."""
    r = np.abs(r); out = np.zeros_like(r)
    m1 = r <= 1; m2 = (r > 1) & (r < 2); a = r[m1]; b = r[m2]
    out[m1] = -0.25 * a**5 + 0.5 * a**4 + 0.625 * a**3 - 5/3 * a**2 + 1
    out[m2] = b**5 / 12 - 0.5 * b**4 + 0.625 * b**3 + 5/3 * b**2 - 5 * b + 4 - 2 / (3 * b)
    return out

class Transition:
    def __init__(self, kind, model=None, damp=0.8):
        self.kind, self.model, self.damp = kind, model, damp

    @torch.no_grad()
    def __call__(self, x, xp, g0, g1, grasp):
        """x, xp: (Ne,Q,3) current/previous; returns next positions (Ne,Q,3)."""
        if self.kind == "damped":
            return x + self.damp * (x - xp)
        xt = torch.tensor(x, dtype=torch.float32, device=DEV)
        ee = torch.tensor(g0, dtype=torch.float32, device=DEV).view(1, 1, 3).expand(len(x), 1, 3)
        u = torch.tensor(g1 - g0, dtype=torch.float32, device=DEV).view(1, 1, 3).expand(len(x), 1, 3)
        gf = torch.full((len(x), 1), float(grasp), device=DEV)
        dx = self.model.step(xt, ee, u, gf)
        return x + dx.double().cpu().numpy()


def run_enkf(S, trans, q, E_noise=None, E_inext=None, sig_l=0.15, infl=1.05, filt=True, rng=None,
             loc_D=None, loc_c=3.0):
    Q, Z, t0 = S["Q"], S["Z"], S["t0"]
    Lc = np.linalg.cholesky(spatial_cov(Q, E_noise) + 1e-9 * np.eye(Q))
    ens = Z[t0][None] + R_OBS * rng.standard_normal((NE, Q, 3))
    ensp = ens.copy()
    rest = None
    if E_inext is not None and len(E_inext):
        a, b = E_inext[:, 0], E_inext[:, 1]
        rest = np.linalg.norm(Z[t0, a] - Z[t0, b], axis=1)
    rho = None
    if loc_D is not None:
        rho = gaspari_cohn(np.where(np.isfinite(loc_D), loc_D, 1e9) / loc_c)       # node x node
    out = new_out()
    for t in range(t0 + 1, S["L"]):
        grasp = S["H"][t - 1] >= 0 and S["H"][t] >= 0
        nxt = trans(ens, ensp, S["g"][t - 1], S["g"][t], grasp)
        w = q * np.einsum("ij,njk->nik", Lc, rng.standard_normal((NE, Q, 3)))
        ensp, ens = ens, nxt + w
        m = ens.mean(0); ens = m + infl * (ens - m)
        vis = S["V"][t]; idx = np.flatnonzero(vis)
        if not filt:                                                     # config A: PF alone
            ens[:, idx] = Z[t, idx]
        else:
            Hx = [ens[:, idx].reshape(NE, -1)]; zz = [Z[t, idx].ravel()]; rr = [np.full(3 * len(idx), R_OBS ** 2)]
            if rest is not None:
                Hx.append(np.linalg.norm(ens[:, a] - ens[:, b], axis=2)); zz.append(rest); rr.append(np.full(len(rest), sig_l ** 2))
            Hx = np.concatenate(Hx, 1); zz = np.concatenate(zz); rr = np.concatenate(rr)
            if len(zz):
                Xa = ens.reshape(NE, -1); Xa_ = Xa - Xa.mean(0); Ha_ = Hx - Hx.mean(0)
                PHt = Xa_.T @ Ha_ / (NE - 1); Sm = Ha_.T @ Ha_ / (NE - 1)
                if rho is not None:                       # covariance localisation (obs located at a node)
                    oloc = [np.repeat(idx, 3)] + ([a] if rest is not None else [])
                    oloc = np.concatenate(oloc); sloc = np.repeat(np.arange(Q), 3)
                    PHt = PHt * rho[np.ix_(sloc, oloc)]; Sm = Sm * rho[np.ix_(oloc, oloc)]
                Sm = Sm + np.diag(rr)
                K = np.linalg.solve(Sm, PHt.T).T
                pert = zz[None] + np.sqrt(rr)[None] * rng.standard_normal((NE, len(zz)))
                ens = (Xa + (pert - Hx) @ K.T).reshape(NE, Q, 3)
        m = ens.mean(0); d = ens - m
        cov = np.einsum("nqi,nqj->qij", d, d) / (NE - 1) if filt else None
        metrics_frame(out, m, cov, S["X"][t], vis)
    return out


# ------------------------------------------------------------------ experiment driver
def agg(outs, k):
    v = [np.mean(o[k]) for o in outs if o is not None and len(o[k])]
    return float(np.mean(v)) if v else float("nan")


def graph(name, P):
    return {"none": None, "kNN": knn_edges(P, 6), "CCC": ccc_edges(P, 0.8, 0.5)}[name]


def run_config(cfg, eps, protocol, q, seed, model):
    rng = np.random.default_rng(seed); outs = []
    for ep in eps:
        S = episode_setup(ep, protocol, rng)
        if S is None: continue
        G = graph(cfg["graph"], S["Z"][S["t0"]])
        if cfg["filter"] == "hu":
            outs.append(run_hu(S, G, q[0] if isinstance(q, tuple) else q))
        else:
            tr = Transition(cfg["trans"], model)
            qq, c = q if isinstance(q, tuple) else (q, 3.0)
            locD = egd(S["Z"][S["t0"]], G) if cfg["filter"] != "none" else None   # EGD on G, Euclidean if G None
            outs.append(run_enkf(S, tr, qq, E_noise=G if cfg.get("corr") else None,
                                 E_inext=G if cfg.get("inext") else None, filt=cfg["filter"] != "none", rng=rng,
                                 loc_D=locD, loc_c=c))
    return outs


CONFIGS = {
    "E1 Hu-WRM + KF [CCC]":          dict(filter="hu", graph="CCC"),
    "E1 Hu-WRM + KF [kNN]":          dict(filter="hu", graph="kNN"),
    "E2 damped + EnKF [CCC noise]":  dict(filter="enkf", trans="damped", graph="CCC", corr=True),
    "A  PF alone (no filter)":       dict(filter="none", trans="pf", graph="none"),
    "B  PF + EnKF (no topology)":    dict(filter="enkf", trans="pf", graph="none"),
    "D  kNN + PF + EnKF":            dict(filter="enkf", trans="pf", graph="kNN", corr=True),
    "D  CCC + PF + EnKF":            dict(filter="enkf", trans="pf", graph="CCC", corr=True),
    "D+ CCC + PF + EnKF + inext":    dict(filter="enkf", trans="pf", graph="CCC", corr=True, inext=True),
}


def episodes(d, n=None):
    E = len(d["X"]) if n is None else n
    return [(d["X"][e], d["vis"][e], d["grip"][e], d["held"][e], d["length"][e]) for e in range(E)]


if __name__ == "__main__":
    sd, rd = sys.argv[1], sys.argv[2]
    protocols = sys.argv[3:] or ["B", "A"]
    model = PFS(use_vel=False).to(DEV)
    model.load_state_dict(torch.load(os.path.join(rd, "pfsim_faith_mse.pt"), map_location=DEV)); model.eval()
    val, test = load(sd, "val"), load(sd, "test")
    allres = {}
    for prot in protocols:
        n_val, n_test = (12, 100) if prot == "B" else (8, 40)
        ve, te = episodes(val, n_val * (2 if prot == "B" else 1)), episodes(test, n_test)
        print(f"\n=== protocol {prot} ===", flush=True)
        res = {}
        for name, cfg in CONFIGS.items():
            if prot == "A" and cfg["graph"] == "kNN": continue           # flat start: graphs identical
            t0 = time.time()
            qs = ((0.0, 3.0),) if cfg["filter"] == "none" else (((0.03,), (0.06,), (0.12,)) if cfg["filter"] == "hu"
                  else tuple((q, c) for q in (0.03, 0.06, 0.12) for c in (1.5, 3.0)))
            best = min(qs, key=lambda q: agg(run_config(cfg, ve, prot, q, 0, model), "err_hidden")) if len(qs) > 1 else qs[0]
            outs = run_config(cfg, te, prot, best, 1, model)
            r = {k: agg(outs, k) for k in ("err_hidden", "haus_hidden", "err_vis", "nees_hidden", "cover95")}
            r.update(q=best, n=sum(o is not None for o in outs)); res[name] = r
            print(f"  {name:32s} q,c={best} hid={r['err_hidden']:.3f} haus={r['haus_hidden']:.3f} vis={r['err_vis']:.3f} "
                  f"NEES/3={r['nees_hidden']:.2f} cov95={r['cover95']:.2f}  ({r['n']} eps, {time.time()-t0:.0f}s)", flush=True)
            allres[prot] = res
            json.dump(allres, open(os.path.join(rd, "p6_combined.json"), "w"), indent=1)
