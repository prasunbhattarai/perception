"""Pilot: does structure (graph prior / inextensibility) help a Kalman filter
estimate *hidden* cloth vertices?  Uses the GT 225-vertex trajectories in C01-C10
with synthetic noise and synthetic patch occlusions.  No learned dynamics here:
this isolates the value of the *structural* information and of the filter itself.

Errors are reported in units of the sequence's rest grid spacing (dimensionless).
Usage:  python -I pilot_filter.py <C01-10 root> <out_dir>
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # own dir (run with -I)
from data_stats import load_seq, grid_edges
import data_stats

N, G = 225, 15
E_TRUE = grid_edges(G)


def laplacian(edges, n=N):
    L = np.zeros((n, n))
    for a, b in edges:
        L[a, b] -= 1; L[b, a] -= 1; L[a, a] += 1; L[b, b] += 1
    return L


def spatial_cov(edges, alpha):
    """GMRF covariance (L + alpha I)^-1, rescaled to unit marginal variance."""
    if edges is None:
        return np.eye(N)
    K = np.linalg.inv(laplacian(edges) + alpha * np.eye(N))
    d = np.sqrt(np.diag(K))
    return K / np.outer(d, d)


def wrong_edges():
    """Spurious edges as if the sheet were folded in half (row r <-> row 14-r).
    Geometrically plausible after a fold, physically false."""
    e = [(r * G + c, (G - 1 - r) * G + c) for r in range(G // 2) for c in range(G)]
    return np.vstack([E_TRUE, np.array(e)])


def occlusion_masks(T, rng, H=60, period=120, patch=5):
    """Boolean (T,N): True = hidden.  A random patch x patch block is hidden for
    H frames, then visible again for period-H frames."""
    M = np.zeros((T, N), bool)
    for t0 in range(30, T - 1, period):
        r, c = rng.integers(0, G - patch + 1, size=2)
        blk = [(r + i) * G + (c + j) for i in range(patch) for j in range(patch)]
        M[t0:t0 + H, blk] = True
    return M


class KF:
    """Constant-velocity filter.  Process noise = white acceleration, spatially
    correlated across vertices via K (N,N).
    Linear mode (no constraints): x,y,z decouple and share one (2N,2N) covariance.
    Constrained mode: full state x=[p(3N); v(3N)], inextensibility pseudo-measurements
    |p_i-p_j| = l_ij with an iterated EKF update (sparse Jacobians)."""

    def __init__(self, x0, K, q, r, edges_c=None, rest=None, sig_l=None, iters=2):
        self.r, self.edges_c, self.rest, self.sig_l, self.iters = r, edges_c, rest, sig_l, iters
        self.lin = edges_c is None
        Kx = K if self.lin else np.kron(K, np.eye(3))
        n = Kx.shape[0]; self.n = n
        # G = [0.5 I; I]  -> Q = q^2 [[.25K, .5K],[.5K, K]]
        self.Q = q ** 2 * np.block([[0.25 * Kx, 0.5 * Kx], [0.5 * Kx, Kx]])
        Z = np.zeros((n, n))
        self.P = np.block([[r ** 2 * np.eye(n), Z], [Z, (3 * q) ** 2 * Kx]])
        if self.lin:
            self.X = np.vstack([x0, np.zeros_like(x0)])          # (2N,3)
        else:
            self.x = np.concatenate([x0.ravel(), np.zeros(n)])  # (6N,)

    def predict(self):
        n, P = self.n, self.P
        if self.lin: self.X[:n] += self.X[n:]
        else: self.x[:n] += self.x[n:]
        A, B, C, D = P[:n, :n], P[:n, n:], P[n:, :n], P[n:, n:]
        self.P = np.block([[A + B + C + D, B + D], [C + D, D]]) + self.Q

    def update(self, z, vis):
        if self.lin:
            idx = np.flatnonzero(vis)
            HP = self.P[idx]
            S = HP[:, idx] + self.r ** 2 * np.eye(len(idx))
            Kg = np.linalg.solve(S, HP).T
            self.X += Kg @ (z[idx] - self.X[idx])
            self.P -= Kg @ HP
            self.P = 0.5 * (self.P + self.P.T)
            return
        from scipy import sparse
        idx = np.flatnonzero(np.repeat(vis, 3)); m0 = len(idx)
        zf = z.ravel()[idx]
        a, b = self.edges_c[:, 0], self.edges_c[:, 1]; ne = len(a)
        R = np.concatenate([self.r ** 2 * np.ones(m0), self.sig_l ** 2 * np.ones(ne)])
        zz = np.concatenate([zf, self.rest])
        xp, Pp = self.x.copy(), self.P
        xi = xp.copy()
        for _ in range(self.iters):
            p = xi[:self.n].reshape(N, 3)
            d = p[a] - p[b]; ln = np.linalg.norm(d, axis=1) + 1e-9; u = d / ln[:, None]
            rows = np.concatenate([np.arange(m0)] + [m0 + np.arange(ne)] * 6)
            cols = np.concatenate([idx] + [3 * a + k for k in range(3)] + [3 * b + k for k in range(3)])
            vals = np.concatenate([np.ones(m0)] + [u[:, k] for k in range(3)] + [-u[:, k] for k in range(3)])
            H = sparse.csr_matrix((vals, (rows, cols)), shape=(m0 + ne, 2 * self.n))
            HP = np.asarray(H @ Pp)
            S = np.asarray((H @ HP.T).T) + np.diag(R)
            Kg = np.linalg.solve(S, HP).T
            hx = np.concatenate([xi[idx], ln])
            xi = xp + Kg @ (zz - hx - H @ (xp - xi))
        self.x = xi
        self.P = Pp - Kg @ HP
        self.P = 0.5 * (self.P + self.P.T)

    def pos(self):
        return self.X[:N].copy() if self.lin else self.x[:self.n].reshape(N, 3)

    def pos_cov(self):
        if self.lin:
            return np.diag(self.P)[:N, None, None] * np.eye(3)[None]
        return np.stack([self.P[3 * i:3 * i + 3, 3 * i:3 * i + 3] for i in range(N)])


def run(X, M, method, cfg, rng):
    """Returns per-frame arrays of errors (grid units) and NEES for hidden vertices."""
    T = len(X)
    s = np.median(np.linalg.norm(X[0, E_TRUE[:, 0]] - X[0, E_TRUE[:, 1]], axis=1))  # grid spacing
    Xn = X / s                                    # work in grid units
    r = cfg["r"]
    Z = Xn + r * rng.standard_normal(Xn.shape)
    out = {"err_hidden": [], "err_vis": [], "nees_hidden": [], "cover95": [], "err_reobs": []}
    if method == "hold":
        last = Z[0].copy()
        for t in range(T):
            vis = ~M[t]; last[vis] = Z[t, vis]
            e = np.linalg.norm(last - Xn[t], axis=1)
            if M[t].any(): out["err_hidden"].append(e[M[t]].mean())
            out["err_vis"].append(e[vis].mean())
            _reobs(out, M, t, e)
        return out
    edges = {"indep": None, "graph": E_TRUE, "graph+inext": E_TRUE,
             "wronggraph": wrong_edges(), "wronggraph+inext": wrong_edges()}[method]
    K = spatial_cov(edges, cfg["alpha"])
    inext = method.endswith("+inext")
    ec = edges if inext else None
    rest = (np.linalg.norm(Z[0, ec[:, 0]] - Z[0, ec[:, 1]], axis=1) if inext else None)  # from noisy 1st frame
    kf = KF(Z[0], K, cfg["q"], r, ec, rest, cfg.get("sig_l"))
    for t in range(1, T):
        kf.predict()
        vis = ~M[t]
        kf.update(Z[t], vis)
        p = kf.pos(); e = np.linalg.norm(p - Xn[t], axis=1)
        out["err_vis"].append(e[vis].mean())
        if M[t].any():
            h = np.flatnonzero(M[t]); C = kf.pos_cov()[h]; d = (p - Xn[t])[h]
            nees = np.einsum("ni,nij,nj->n", d, np.linalg.inv(C), d)
            out["err_hidden"].append(e[h].mean())
            out["nees_hidden"].append(nees.mean() / 3)          # ~1 if calibrated
            out["cover95"].append((nees <= 7.815).mean())        # chi2(3) 95%
        _reobs(out, M, t, e)
    return out


def _reobs(out, M, t, e):
    """Error on vertices in the first frame after they become visible again."""
    if t > 0:
        back = M[t - 1] & ~M[t]
        if back.any(): out["err_reobs"].append(e[back].mean())


def summarise(o):
    f = lambda k: float(np.mean(o[k])) if len(o[k]) else float("nan")
    return {k: f(k) for k in o}


if __name__ == "__main__":
    data_stats.ROOT = sys.argv[1]
    out_dir = sys.argv[2]; os.makedirs(out_dir, exist_ok=True)
    seqs = [f"C{i:02d}" for i in range(1, 11)]
    train, test = seqs[:5], [s for s in seqs[5:] if s != "C09"]   # C09 has GT outliers
    data = {s: load_seq(s) for s in seqs}
    r = 0.1  # obs noise = 10% of grid spacing
    # ---- tune q / alpha on training sequences (short subsequences for speed) ----
    grid = {"indep": [dict(q=q, alpha=None) for q in (0.02, 0.05, 0.1, 0.2)],
            "graph": [dict(q=q, alpha=a) for q in (0.05, 0.1, 0.2, 0.4) for a in (0.01, 0.1, 1.0)]}
    best = {}
    for m, cands in grid.items():
        scores = []
        for c in cands:
            c = dict(c, r=r); errs = []
            for s in train:
                rng = np.random.default_rng(0); X = data[s][:300]
                errs.append(summarise(run(X, occlusion_masks(len(X), rng), m, c, rng))["err_hidden"])
            scores.append((np.mean(errs), c)); print(m, c, f"{np.mean(errs):.3f}", flush=True)
        best[m] = min(scores, key=lambda z: z[0])[1]
    print("best", best)
    cfgs = {"hold": dict(r=r), "indep": best["indep"], "graph": best["graph"],
            "graph+inext": dict(best["graph"], sig_l=0.05),
            "wronggraph": best["graph"], "wronggraph+inext": dict(best["graph"], sig_l=0.05)}
    results = {}
    for m, c in cfgs.items():
        res = []
        for s in test:
            rng = np.random.default_rng(1); X = data[s][:300]
            t0 = time.time(); o = summarise(run(X, occlusion_masks(len(X), rng), m, c, rng))
            o["seq"] = s; res.append(o)
            print(m, s, {k: round(v, 3) for k, v in o.items() if k != "seq"}, f"{time.time()-t0:.0f}s", flush=True)
        results[m] = res
    json.dump({"cfgs": cfgs, "results": results}, open(os.path.join(out_dir, "pilot_filter.json"), "w"), indent=1)
    print("\nmethod              hidden_err  vis_err  NEES/3  cover95  reobs_err")
    for m, res in results.items():
        g = lambda k: np.nanmean([x[k] for x in res])
        print(f"{m:18s}  {g('err_hidden'):9.3f}  {g('err_vis'):7.3f}  {g('nees_hidden'):6.2f}  "
              f"{g('cover95'):7.2f}  {g('err_reobs'):8.3f}")
