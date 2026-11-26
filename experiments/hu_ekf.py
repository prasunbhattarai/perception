"""P1: Re-implementation of the invisible-deformation EKF of Hu et al.
"Autonomous robotic exploration of unknown soft objects", IJRR 2026
(doi:10.1177/02783649251415415; thesis ch.4 Eq. 4.1, 4.11-4.15, App. C.1),
adapted to DOT cloth with the two held top corners acting as grippers.

Components (thesis numbering):
  * CCC topology on the nodes (Def. 4.4) -> 1-skeleton graph          [ccc.py]
  * EGD = shortest path on that graph (Def. 4.2, App. C.1)
  * WRM / MLS deformation field (Eq. 4.1): displacement at x is
        U(x) = [1 x] M(x)^-1 P^T W(x) U_src,  M(x) = P^T W(x) P,  P = [1 X_src]
        W(x) = diag(phi(egd(n_i, x), R)),  phi(z,R) = max(0, 1 - z^2/R^2)^3
  * EKF (Eq. 4.11-4.13): state xi = [node positions ; node displacements],
        control g = [gripper positions ; gripper displacements],
        displacement' = Psi( [visible nodes ; grippers] ) [Gamma v ; g2]
        position'     = position + displacement'
    i.e. hidden-node motion is WRM-interpolated from visible nodes and grippers.
  * Observation: positions of visible nodes (Gamma = observability matrix).
    (Hu et al. also observe visible displacements from registration; we observe
     positions only and let the filter infer displacement -- documented deviation.)
  * Process noise: Hu et al. state "for the invisible part, we add a smaller
    covariance" -> kappa < 1 for hidden nodes ("faithful"); kappa = 1 ("uniform").
Adaptation notes (deviations, all documented):
  * nodes = the 225 DOT vertices (no eps-net subsampling; already sparse);
  * Psi is evaluated at the current estimated positions and treated as constant in
    the Jacobian (frozen-coefficient linearisation);
  * cloth is near-planar -> the linear-basis MLS matrix M is near-singular in the
    normal direction (Hu et al. target volumetric objects). Ridge-regularised.
  * gripper = exact GT position of top-corner vertices 0 and 14 (stand-in for
    forward kinematics); the *upcoming* motion g_{t+1}-g_t is the control.
  * no table in DOT (hanging / hand-held cloth) -> no inequality constraints;
    the optional '+inext' variant adds our edge-length pseudo-measurements.
Protocol identical to pilot_filter.py (same seeds, noise, occlusion masks, frames).

Usage: python -I hu_ekf.py <C01-10 root> <results_dir>
"""
import json, os, sys, time
import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy import sparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_stats
from data_stats import load_seq, grid_edges
from pilot_filter import occlusion_masks, summarise, _reobs
from ccc import ccc_edges, mesh_edges

N = 225
E_GRID = grid_edges(15)
GRIP = np.array([0, 14])          # held top corners (verified: top in image for all seqs)


def egd_matrix(P, edges):
    """All-pairs estimated geodesic distance over graph edges (Euclidean edge lengths)."""
    if edges is None:                                     # 'Euclidean' ablation: no topology
        return np.linalg.norm(P[:, None] - P[None], axis=-1)
    w = np.linalg.norm(P[edges[:, 0]] - P[edges[:, 1]], axis=1)
    G = sparse.coo_matrix((w, (edges[:, 0], edges[:, 1])), shape=(N, N)).tocsr()
    D = dijkstra(G, directed=False)
    return D                                              # inf where disconnected


def wrm_matrix(Xt, src_idx, D, R, ridge=1e-3):
    """Psi (N_targets=N, S): row k = MLS shape vector at node k from source nodes src_idx.
    Xt: (N,3) current positions; D: (N,N) EGD; src_idx: indices of source nodes."""
    Ps = np.hstack([np.ones((len(src_idx), 1)), Xt[src_idx]])          # S,4
    Z = D[:, src_idx]                                                   # N,S
    W = np.where(np.isfinite(Z), np.clip(1 - (Z / R) ** 2, 0, None) ** 3, 0.0)
    M = np.einsum("ks,si,sj->kij", W, Ps, Ps)                           # N,4,4
    tr = np.trace(M, axis1=1, axis2=2)[:, None, None]
    M = M + ridge * tr * np.eye(4) + 1e-12 * np.eye(4)
    xk = np.hstack([np.ones((N, 1)), Xt])                               # N,4
    a = np.linalg.solve(M, xk[..., None])[..., 0]                       # N,4  (M sym.)
    Psi = np.einsum("ki,si,ks->ks", a, Ps, W)                           # N,S
    Psi[W.sum(1) < 1e-9] = 0.0                                          # unobservable -> no motion
    return Psi


class HuEKF:
    """Per-axis decoupled when no edge constraints (shared covariance across x,y,z);
    full 3D state with iterated-EKF edge-length update when edges_c is given."""

    def __init__(self, x0, D, cfg, edges_c=None, rest=None):
        self.D, self.cfg, self.edges_c, self.rest = D, cfg, edges_c, rest
        self.r, self.q, self.R, self.kappa = cfg["r"], cfg["q"], cfg["R"], cfg.get("kappa", 1.0)
        self.full = edges_c is not None
        Z = np.zeros((N, N))
        P0 = np.block([[self.r ** 2 * np.eye(N), Z], [Z, (3 * self.q) ** 2 * np.eye(N)]])
        if self.full:
            from pf_ekf import LEKF
            self.f = LEKF.__new__(LEKF)                  # reuse its IEKF update
            self.f.n = 3 * N; self.f.r = self.r; self.f.edges_c = edges_c; self.f.rest = rest
            self.f.sig_l = cfg["sig_l"]; self.f.iters = 2
            self.f.x = np.concatenate([x0.ravel(), np.zeros(3 * N)])
            self.f.P = self._kron_state(P0)
        else:
            self.X = np.vstack([x0, np.zeros_like(x0)])   # (2N,3)
            self.P = P0

    @staticmethod
    def _kron_state(P):
        """(2N,2N) per-axis covariance -> (6N,6N) vertex-major full covariance."""
        return np.kron(P, np.eye(3))

    def pos(self):
        return self.f.x[:3 * N].reshape(N, 3) if self.full else self.X[:N].copy()

    def pos_cov(self):
        if self.full:
            P = self.f.P
            return np.stack([P[3 * i:3 * i + 3, 3 * i:3 * i + 3] for i in range(N)])
        return np.diag(self.P)[:N, None, None] * np.eye(3)[None]

    def predict(self, vis, g_pos, g_disp):
        """vis: visibility at current time (Gamma); g_pos (G,3) gripper positions at t;
        g_disp (G,3) gripper displacement t->t+1 (control)."""
        vidx = np.flatnonzero(vis)
        Xt = self.pos()
        # source nodes = visible nodes + grippers (grippers are corner vertices)
        src = np.concatenate([vidx, GRIP])
        Xsrc_pos = Xt.copy(); Xsrc_pos[GRIP] = g_pos                    # gripper pose from "FK"
        Psi = wrm_matrix(Xsrc_pos, src, self.D, self.R)                # N, S
        A = np.zeros((N, N)); A[:, vidx] = Psi[:, :len(vidx)]           # acts on state v
        Bg = Psi[:, len(vidx):] @ g_disp                                # N,3 control term
        I = np.eye(N)
        F = np.block([[I, A], [np.zeros((N, N)), A]])
        kap = np.where(vis, 1.0, self.kappa)
        Dq = np.diag(kap) * self.q ** 2
        Q = np.block([[Dq, Dq], [Dq, Dq]])                              # noise on new displacement
        if self.full:
            Ff = self._kron_state(F)
            self.f.x = Ff @ self.f.x + np.concatenate([Bg.ravel(), Bg.ravel()])
            self.f.P = Ff @ self.f.P @ Ff.T + self._kron_state(Q)
            self.f.P = 0.5 * (self.f.P + self.f.P.T)
        else:
            self.X = F @ self.X + np.vstack([Bg, Bg])
            self.P = F @ self.P @ F.T + Q
            self.P = 0.5 * (self.P + self.P.T)

    def update(self, z, vis):
        if self.full:
            self.f.update(z, vis); return
        idx = np.flatnonzero(vis)
        HP = self.P[idx]
        S = HP[:, idx] + self.r ** 2 * np.eye(len(idx))
        K = np.linalg.solve(S, HP).T
        self.X += K @ (z[idx] - self.X[idx])
        self.P -= K @ HP
        self.P = 0.5 * (self.P + self.P.T)


def build_graph(kind, P0, root):
    if kind == "ccc":   return ccc_edges(P0, 0.8, 1.0)
    if kind == "mesh":  return np.array(sorted(mesh_edges(root)))
    if kind == "euclid": return None
    raise ValueError(kind)


def run(X, M, cfg, rng, graph, root, inext=False):
    T = len(X)
    s = np.median(np.linalg.norm(X[0, E_GRID[:, 0]] - X[0, E_GRID[:, 1]], axis=1))
    Xn = X / s
    Z = Xn + cfg["r"] * rng.standard_normal(Xn.shape)     # same RNG order as pilot
    edges = build_graph(graph, Z[0], root)
    D = egd_matrix(Z[0], edges)                            # canonical model = first observation
    ec = rest = None
    if inext:
        ec = edges if edges is not None else grid_edges(15)
        rest = np.linalg.norm(Z[0, ec[:, 0]] - Z[0, ec[:, 1]], axis=1)
    kf = HuEKF(Z[0], D, cfg, ec, rest)
    out = {"err_hidden": [], "err_vis": [], "nees_hidden": [], "cover95": [], "err_reobs": [],
           "haus_hidden": []}
    for t in range(1, T):
        kf.predict(~M[t - 1], Xn[t - 1, GRIP], Xn[t, GRIP] - Xn[t - 1, GRIP])
        vis = ~M[t]
        kf.update(Z[t], vis)
        p = kf.pos(); e = np.linalg.norm(p - Xn[t], axis=1)
        out["err_vis"].append(e[vis].mean())
        if M[t].any():
            h = np.flatnonzero(M[t]); C = kf.pos_cov()[h]; d = (p - Xn[t])[h]
            nees = np.einsum("ni,nij,nj->n", d, np.linalg.inv(C), d)
            out["err_hidden"].append(e[h].mean()); out["haus_hidden"].append(e[h].max())
            out["nees_hidden"].append(nees.mean() / 3)
            out["cover95"].append((nees <= 7.815).mean())
        _reobs(out, M, t, e)
    return out


if __name__ == "__main__":
    root = sys.argv[1]; data_stats.ROOT = root; rd = sys.argv[2]; os.makedirs(rd, exist_ok=True)
    train, test = ["C01", "C02", "C03", "C04", "C05"], ["C06", "C07", "C08", "C10"]
    data = {s: load_seq(s) for s in train + test}
    r = 0.1
    # ---- tune q and R on training sequences (first 150 frames), per configuration ----
    def tune(graph, kappa):
        sc = []
        for q in (0.02, 0.05, 0.1, 0.2):
            for R in (2.0, 3.0, 5.0):
                cfg = dict(r=r, q=q, R=R, kappa=kappa); errs = []
                for s in train:
                    rng = np.random.default_rng(0); X = data[s][:150]
                    errs.append(summarise(run(X, occlusion_masks(len(X), rng), cfg, rng, graph, root))["err_hidden"])
                sc.append((np.mean(errs), q, R))
        e, q, R = min(sc); print(f"  tuned {graph} kappa={kappa}: q={q} R={R} train_hidden_err={e:.3f}", flush=True)
        return dict(r=r, q=q, R=R, kappa=kappa)

    configs = {}
    configs["Hu faithful (CCC-EGD, hidden Q x0.5)"] = ("ccc", tune("ccc", 0.5), False)
    configs["Hu uniform Q (CCC-EGD)"] = ("ccc", tune("ccc", 1.0), False)
    configs["Hu, Euclidean dist (no topology)"] = ("euclid", tune("euclid", 1.0), False)
    configs["Hu, true-mesh EGD (oracle topology)"] = ("mesh", tune("mesh", 1.0), False)
    configs["Hu uniform + inextensibility"] = ("ccc", dict(configs["Hu uniform Q (CCC-EGD)"][1], sig_l=0.05), True)
    results = {}
    for name, (graph, cfg, inext) in configs.items():
        res = []
        for s in test:
            rng = np.random.default_rng(1); X = data[s][:300]
            t0 = time.time(); o = summarise(run(X, occlusion_masks(len(X), rng), cfg, rng, graph, root, inext))
            o["seq"] = s; res.append(o)
            print(name, s, {k: round(v, 3) for k, v in o.items() if k != "seq"}, f"{time.time()-t0:.0f}s", flush=True)
        results[name] = res
        json.dump({"configs": {k: v[1] for k, v in configs.items()}, "results": results},
                  open(os.path.join(rd, "hu_ekf.json"), "w"), indent=1)
    # ---- summary incl. pilot baselines (same protocol) ----
    pil = json.load(open(os.path.join(rd, "pilot_filter.json")))["results"]
    rows = {f"[pilot] {k}": v for k, v in pil.items() if k in ("hold", "graph", "graph+inext")}
    rows.update(results)
    print("\nmethod                                    hidden_err  haus_hid  vis_err  NEES/3  cover95")
    for m, res in rows.items():
        g = lambda k: np.nanmean([x.get(k, np.nan) for x in res])
        print(f"{m:40s}  {g('err_hidden'):9.3f}  {g('haus_hidden'):8.3f}  {g('err_vis'):7.3f}  "
              f"{g('nees_hidden'):6.2f}  {g('cover95'):7.2f}")
