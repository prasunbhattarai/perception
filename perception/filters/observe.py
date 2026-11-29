"""Phase 4 (F9) observation models: what the filter is told about the camera each frame.

oracle : labelled positions of the visible tracked particles + dataset visibility (Phases 0-3).
assoc  : (L1) the same observed points WITHOUT labels. Each frame they are matched one-to-one to
         tracked particles (Hungarian) against the predicted ensemble mean. Candidates are the
         particles the filter itself predicts to be on top (rendering its own cloth estimate).
         A match is accepted only inside a gate of sqrt(chi2 * (ensemble variance + r^2)),
         clipped to [gmin, gmax], so a point cannot pull a particle from far away (wrong layer).
         Before matching, the prediction is aligned to the point cloud with a smooth motion field
         (non-rigid ICP: nearest-point displacements, trimmed, smoothed over the cloth surface),
         so fast coherent motion the dynamics missed does not turn into neighbour swaps.
         Matched particles become the filter's "visible" set; the dataset visibility is used
         ONLY for scoring and for diagnostics (association accuracy), never by the filter.

No random numbers are drawn from the filter streams.
"""
import zlib
import numpy as np
from scipy.optimize import linear_sum_assignment

ASSOC_DEFAULT = dict(gate_chi2=16.27, gmin=0.5, gmax=3.0, vis_eps=0.15, cand="render", wrong_layer=3.0,
                     icp_iters=4, icp_ell=2.0, icp_trim=2.0)


class Associator:
    def __init__(self, ep, params=None, D=None, r_obs=0.1):
        self.p = {**ASSOC_DEFAULT, **(params or {})}
        self.ep, self.r2 = ep, r_obs ** 2
        self.nodes = np.asarray(ep.meta.get("nodes", np.arange(ep.Q)))
        self.D = D                                                 # template surface distance (diagnostic)
        self.R = None
        T = ep.meta.get("template")
        if self.p["cand"] == "render" and T is not None:
            from ..render import Renderer, surface_triangles
            from ..data.sim import _tris
            tris = surface_triangles(T.geo) if T.geo is not None else _tris(int(round(np.sqrt(len(T.rest)))))
            self.N = len(T.rest)
            self.tris_nodes = tris[np.isin(tris, self.nodes).all(1)]    # for backbones without a full cloth
            self.R_full, self.R_nodes = Renderer(tris), Renderer(self.tris_nodes)
        if D is not None:
            Dk = np.where(np.isfinite(D), D, 1e9)
            self.K = np.exp(-Dk ** 2 / (2 * self.p["icp_ell"] ** 2))       # smoothing kernel along the cloth
        else:
            self.K = None
        self.code = zlib.crc32(ep.name.encode()) & 0x7FFFFFFF
        self.stats = dict(n_obs=0, n_match=0, n_correct=0, n_wrong_layer=0)

    def candidates(self, m, trans):
        """Tracked particles predicted to be on top of the cloth (bool, Q)."""
        if self.p["cand"] != "render" or not hasattr(self, "R_full"):
            return np.ones(len(m), bool)
        full = np.zeros((self.N, 3))
        P = getattr(trans, "P", None)
        if P is not None and P.shape[1] == self.N:                     # physics / hybrid: full cloth state
            full[:] = P.mean(0).double().cpu().numpy()
            R = self.R_full
        else:
            R = self.R_nodes
        full[self.nodes] = m
        return R.visible(full, self.p["vis_eps"])[0].cpu().numpy()[self.nodes]

    def __call__(self, t, ens, trans):
        """-> (vis_f (Q,) bool, Zt (Q, 3) with NaN where unmatched)."""
        ep, p = self.ep, self.p
        Q = ep.Q
        src = np.flatnonzero(ep.V[t])                                   # camera points (labels dropped below)
        perm = np.random.default_rng([self.code, int(t), 11]).permutation(len(src))
        obs, lab = ep.Z[t, src[perm]], src[perm]                        # lab: diagnostics only
        Zt = np.full((Q, 3), np.nan); vis = np.zeros(Q, bool)
        if len(obs) == 0:
            return vis, Zt
        m = ens.mean(0)
        s2 = ens.var(0, ddof=1).sum(-1) / 3
        cand = np.flatnonzero(self.candidates(m, trans))
        if len(cand) == 0:
            return vis, Zt
        m = self.align(m, cand, obs)
        gate = np.clip(np.sqrt(p["gate_chi2"] * (s2[cand] + self.r2)), p["gmin"], p["gmax"])
        C = np.linalg.norm(obs[:, None] - m[cand][None], axis=-1)
        Cg = np.where(C <= gate[None], C, 1e6)
        r, c = linear_sum_assignment(Cg)
        keep = Cg[r, c] < 1e6
        r, c = r[keep], cand[c[keep]]
        vis[c] = True; Zt[c] = obs[r]
        st = self.stats
        st["n_obs"] += len(obs); st["n_match"] += len(r); st["n_correct"] += int((c == lab[r]).sum())
        if self.D is not None and len(r):
            st["n_wrong_layer"] += int((self.D[c, lab[r]] > p["wrong_layer"]).sum())
        return vis, Zt

    def align(self, m, cand, obs):
        """Non-rigid ICP of the candidate particles onto the observed points (matching aid only)."""
        if self.p["icp_iters"] <= 0 or len(obs) < 3:
            return m
        from scipy.spatial import cKDTree
        tree = cKDTree(obs)
        K = self.K if self.K is not None else np.exp(-np.linalg.norm(m[:, None] - m[None], axis=-1) ** 2 / (2 * self.p["icp_ell"] ** 2))
        Kc = K[np.ix_(cand, cand)]
        mc = m[cand].copy()
        for _ in range(self.p["icp_iters"]):
            dist, nn = tree.query(mc)
            back = cKDTree(mc).query(obs[nn])[1]                        # mutual nearest neighbours only
            w = ((dist < self.p["icp_trim"]) & (back == np.arange(len(mc)))).astype(float)
            dvec = (obs[nn] - mc) * w[:, None]
            u = (Kc @ dvec) / (Kc @ w + 1e-6)[:, None]
            mc = mc + u
        out = m.copy(); out[cand] = mc
        return out

    def summary(self):
        s = self.stats; n = max(s["n_obs"], 1); k = max(s["n_match"], 1)
        return dict(assoc_matched=s["n_match"] / n, assoc_correct=s["n_correct"] / k, assoc_wrong_layer=s["n_wrong_layer"] / k)
