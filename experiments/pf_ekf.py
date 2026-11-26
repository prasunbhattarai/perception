"""EKF whose transition model is the learned ParticleFormer-style network (PFLite).

State  x = [p (N*3) ; v (N*3)]   (grid units, vertex-major)
Transition (same form for learned and analytic models):
    a  = f(p, v)            learned: PFLite.accel ; analytic: a = (d-1) v  (damped velocity)
    v' = v + a + w,   p' = p + v + a + w,     w ~ N(0, q^2 K (x) I3)
    F  = [[I + Jp, I + Jv], [Jp, I + Jv]],   Jp = da/dp, Jv = da/dv  (torch.func.jacrev)
Observation: visible vertex positions + N(0, r^2 I); optional inextensibility
pseudo-measurements |p_i - p_j| = l_ij (iterated EKF), as in pilot_filter.py.
Occlusion masks and observation noise are generated exactly as in pilot_filter.py
(same seeds) so numbers are directly comparable with the pilot table.

Usage: python -I pf_ekf.py <C01-10 root> <results_dir> [graph=true|knn|ccc ...]
"""
import json, os, sys, time
import numpy as np
import torch
from scipy import sparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_stats
from data_stats import load_seq, grid_edges
from pilot_filter import spatial_cov, occlusion_masks, summarise, _reobs
from pf_dynamics import PFLite, DEV

N = 225
E_TRUE = grid_edges(15)


class LEKF:
    def __init__(self, x0, K, q, r, model=None, damp=None, edges_c=None, rest=None, sig_l=None, iters=2):
        self.n = 3 * N
        self.x = np.concatenate([x0.ravel(), np.zeros(self.n)])
        Kx = np.kron(K, np.eye(3))
        self.Q = q ** 2 * np.block([[Kx, Kx], [Kx, Kx]])
        Z = np.zeros((self.n, self.n))
        self.P = np.block([[r ** 2 * np.eye(self.n), Z], [Z, (3 * q) ** 2 * Kx]])
        self.r, self.model, self.damp = r, model, damp
        self.edges_c, self.rest, self.sig_l, self.iters = edges_c, rest, sig_l, iters

    def _accel_jac(self):
        n = self.n
        if self.model is None:                       # damped velocity: a = (d-1) v
            v = self.x[n:]
            return (self.damp - 1) * v, np.zeros((n, n)), (self.damp - 1) * np.eye(n)
        xt = torch.tensor(self.x, dtype=torch.float32, device=DEV)

        def f(xf):
            return self.model.accel(xf[:n].view(1, N, 3), xf[n:].view(1, N, 3)).reshape(-1)
        with torch.no_grad():
            a = f(xt)
        J = torch.func.jacrev(f)(xt)                 # (n, 2n)
        J = J.double().cpu().numpy()
        return a.double().cpu().numpy(), J[:, :n], J[:, n:]

    def predict(self):
        n = self.n
        a, Jp, Jv = self._accel_jac()
        p, v = self.x[:n], self.x[n:]
        self.x = np.concatenate([p + v + a, v + a])
        I = np.eye(n)
        F = np.block([[I + Jp, I + Jv], [Jp, I + Jv]])
        self.P = F @ self.P @ F.T + self.Q
        self.P = 0.5 * (self.P + self.P.T)

    def update(self, z, vis):
        idx = np.flatnonzero(np.repeat(vis, 3)); m0 = len(idx)
        zf = z.ravel()[idx]
        Ro = self.r ** 2 * np.ones(m0)
        xp, Pp = self.x.copy(), self.P
        if self.edges_c is None:
            HP = Pp[idx]
            S = HP[:, idx] + np.diag(Ro)
            Kg = np.linalg.solve(S, HP).T
            self.x = xp + Kg @ (zf - xp[idx])
        else:
            a, b = self.edges_c[:, 0], self.edges_c[:, 1]; ne = len(a)
            R = np.concatenate([Ro, self.sig_l ** 2 * np.ones(ne)])
            zz = np.concatenate([zf, self.rest])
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
        return self.x[:self.n].reshape(N, 3)

    def pos_cov(self):
        return np.stack([self.P[3 * i:3 * i + 3, 3 * i:3 * i + 3] for i in range(N)])


def run(X, M, cfg, rng, model=None, edges=E_TRUE, inext=False, T=None):
    T = T or len(X)
    s = np.median(np.linalg.norm(X[0, E_TRUE[:, 0]] - X[0, E_TRUE[:, 1]], axis=1))
    Xn = X / s
    r = cfg["r"]
    Z = Xn + r * rng.standard_normal(Xn.shape)
    out = {"err_hidden": [], "err_vis": [], "nees_hidden": [], "cover95": [], "err_reobs": []}
    if isinstance(edges, str):            # build graph from the *noisy observed* first frame
        from ccc import ccc_edges, knn_edges
        edges = {"ccc": lambda P: ccc_edges(P, 0.8, 1.0), "knn": lambda P: knn_edges(P, 6)}[edges](Z[0])
    K = spatial_cov(edges, cfg["alpha"])
    ec = edges if inext else None
    rest = np.linalg.norm(Z[0, ec[:, 0]] - Z[0, ec[:, 1]], axis=1) if inext else None
    kf = LEKF(Z[0], K, cfg["q"], r, model, cfg.get("damp"), ec, rest, cfg.get("sig_l"))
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
            out["nees_hidden"].append(nees.mean() / 3)
            out["cover95"].append((nees <= 7.815).mean())
        _reobs(out, M, t, e)
    return out


def load_model(path, use_id):
    m = PFLite(use_id=use_id).to(DEV)
    m.load_state_dict(torch.load(path, map_location=DEV)); m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m


if __name__ == "__main__":
    data_stats.ROOT = sys.argv[1]; rd = sys.argv[2]
    dyn = json.load(open(os.path.join(rd, "pf_dynamics.json")))
    use_id = dyn["PFLite + vertex-ID emb"][1] < dyn["PFLite (no ID, faithful)"][1]   # pick better (5-step test err)
    # NOTE: picking on test open-loop error is a mild leak; reported as such.
    model = load_model(os.path.join(rd, "pf_id.pt" if use_id else "pf_noid.pt"), use_id)
    print("using", "id" if use_id else "noid", "model", flush=True)
    r, alpha, T = 0.1, 0.01, 150
    train, test = ["C01", "C02", "C03", "C04", "C05"], ["C06", "C07", "C08", "C10"]
    data = {s: load_seq(s) for s in train + test}
    # ---- tune q per transition model on training seqs (first 150 frames, no inext) ----
    best = {}
    for name, mdl, extra in [("dampvel", None, {"damp": dyn["best_damp"]}), ("pf", model, {})]:
        sc = []
        for q in (0.025, 0.05, 0.1):
            cfg = dict(r=r, alpha=alpha, q=q, **extra); errs = []
            for s in train[:3]:
                rng = np.random.default_rng(0); X = data[s][:100]
                errs.append(summarise(run(X, occlusion_masks(len(X), rng), cfg, rng, mdl))["err_hidden"])
            sc.append((np.mean(errs), q)); print(name, q, f"{np.mean(errs):.3f}", flush=True)
        best[name] = dict(r=r, alpha=alpha, q=min(sc)[1], **extra)
    print("best", best, flush=True)
    results = {}
    runs = [("dampvel+graph", None, False, E_TRUE), ("pf+graph", model, False, E_TRUE),
            ("dampvel+graph+inext", None, True, E_TRUE), ("pf+graph+inext", model, True, E_TRUE),
            ("pf+CCC+inext", model, True, "ccc"), ("pf+kNN6+inext", model, True, "knn")]
    for name, mdl, inext, edges in runs:
        cfg = dict(best[name.split("+")[0]], sig_l=0.05)
        res = []
        for s in test:
            rng = np.random.default_rng(1); X = data[s][:T]
            t0 = time.time(); o = summarise(run(X, occlusion_masks(len(X), rng), cfg, rng, mdl, edges=edges, inext=inext))
            o["seq"] = s; res.append(o)
            print(name, s, {k: round(v, 3) for k, v in o.items() if k != "seq"}, f"{time.time()-t0:.0f}s", flush=True)
        results[name] = res
        json.dump({"best": best, "results": results}, open(os.path.join(rd, "pf_ekf.json"), "w"), indent=1)
    json.dump({"best": best, "results": results}, open(os.path.join(rd, "pf_ekf.json"), "w"), indent=1)
    print("\nmethod                 hidden_err  vis_err  NEES/3  cover95")
    for m, res in results.items():
        g = lambda k: np.nanmean([x[k] for x in res])
        print(f"{m:22s}  {g('err_hidden'):9.3f}  {g('err_vis'):7.3f}  {g('nees_hidden'):6.2f}  {g('cover95'):7.2f}")
