"""Physics backbone (F6): batched position-based dynamics over ensemble members, on the GPU.

Each ensemble member owns a full cloth state: every particle of the template, including
particles the filter does not track. Untracked particles are latent: they are simulated but
never observed or scored. They keep layers apart (collisions) and transmit forces (constraints).

Interface (same as PFTransition): trans(ens, ensp, ep, t) -> (Ne, Q, 3) next tracked positions.
The episode must carry ep.meta["template"], a Template (built by the dataset module, no RNG).

Units: positions in particle-spacing units; time in frames. Gravity in units/frame^2.
"""
from dataclasses import dataclass
import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
TD = torch.float32


@dataclass
class Template:
    rest: np.ndarray         # (N, 3) rest (template) positions; only used for rest lengths and initialisation
    edges: np.ndarray        # (E, 2) constraint pairs
    stiff: np.ndarray        # (E,) per-edge stiffness in [0, 1]
    coll_ok: np.ndarray      # (N, N) bool: pair may collide (not topological neighbours)
    nodes: np.ndarray        # (Q,) tracked particle indices into the template
    gravity: np.ndarray      # (3,) unit gravity direction in the episode frame
    table_z: float = None    # camera-z of the table plane (positions clipped to z <= table_z); None = no table
    geo: np.ndarray = None   # (N, N) surface (geodesic) distance on the template; None = flat rest (Euclidean)

    def surface_distance(self, idx):
        """Distance along the cloth between template particles idx (rows/cols): the most two points of
        the cloth can be apart, before stretch."""
        if self.geo is not None:
            G = self.geo.astype(np.float64)
            fin = np.isfinite(G)
            if not fin.all():          # mesh artefact (disconnected pieces): no point is farther than the garment's size
                G = np.where(fin, G, G[fin].max())
            return G[np.ix_(idx, idx)]
        R = self.rest[idx]
        return np.linalg.norm(R[:, None] - R[None], axis=-1)


def grid_template(nodes, G=15, gravity=(0, 0, 1.0), table_z=30.0, rest=None):
    """Square G x G particle grid: structural, shear and bending edges (as experiments/cloth_sim.py)."""
    idx = np.arange(G * G).reshape(G, G)
    s = [(idx[i, j], idx[i, j + 1]) for i in range(G) for j in range(G - 1)] + \
        [(idx[i, j], idx[i + 1, j]) for i in range(G - 1) for j in range(G)]
    sh = [(idx[i, j], idx[i + 1, j + 1]) for i in range(G - 1) for j in range(G - 1)] + \
         [(idx[i, j + 1], idx[i + 1, j]) for i in range(G - 1) for j in range(G - 1)]
    b = [(idx[i, j], idx[i, j + 2]) for i in range(G) for j in range(G - 2)] + \
        [(idx[i, j], idx[i + 2, j]) for i in range(G - 2) for j in range(G)]
    E = np.array(s + sh + b)
    st = np.concatenate([np.full(len(s), 1.0), np.full(len(sh), 0.8), np.full(len(b), 0.15)])
    IJ = np.array([(k // G, k % G) for k in range(G * G)], float)
    if rest is None:
        rest = np.column_stack([IJ, np.full(G * G, table_z if table_z is not None else 0.0)])
    hops = np.abs(IJ[:, None] - IJ[None]).max(-1)
    return Template(rest=rest.astype(np.float64), edges=E, stiff=st, coll_ok=hops >= 2, nodes=np.asarray(nodes),
                    gravity=np.asarray(gravity, float), table_z=table_z)


def geodesic_template(rest, geo, nodes, near=1.6, bend=2.6, gravity=(0, 0, 1.0), table_z=30.0):
    """Irregular particle set (VR garments): constraints only between SURFACE neighbours (geodesic
    distance on the mesh), so layers that merely touch are not tied together, they collide instead."""
    iu = np.triu_indices(len(rest), 1)
    gd = geo[iu]
    s = np.column_stack(iu)[gd <= near]
    b = np.column_stack(iu)[(gd > near) & (gd <= bend)]
    E = np.vstack([s, b])
    st = np.concatenate([np.full(len(s), 1.0), np.full(len(b), 0.15)])
    return Template(rest=rest.astype(np.float64), edges=E, stiff=st, coll_ok=geo >= bend, nodes=np.asarray(nodes),
                    gravity=np.asarray(gravity, float), table_z=table_z, geo=geo)


DEFAULT = dict(grav=0.5, sub=10, iters=12, damp=0.98, stiff_scale=1.0, friction=0.6, coll_r=0.45, sor=1.5,
               rest_mode="template", slack_hi=0.0, slack_lo=0.0, vmax=5.0)
# rest_mode "template": rest lengths from the template; "initial": from each member's state when tracking starts.
HYBRID_GRAPH = True        # replay the hybrid physics step as a CUDA graph; bit-identical to eager (studies/results/sdk_hybrid_graph.json)
# vmax: speed limit in units/frame (stability guard: a large filter correction must not become a huge velocity).
# slack_hi / slack_lo: strain limiting -- an edge is only corrected when longer than L0*(1+slack_hi) or
# shorter than L0*(1-slack_lo) (0 = classic PBD, always pulled to L0).


class PBDTransition:
    """Batched PBD. Defaults match the simulator that generated the sim data (DT 0.1 s, 10 substeps,
    GRAV 50 units/s^2 -> 0.5 units/frame^2). Other datasets use parameters calibrated on training data."""

    def __init__(self, params=None):
        self.p = {**DEFAULT, **(params or {})}
        self._ep = None

    # ------------------------------------------------------------------ episode set-up
    def _setup(self, ep, ens, ensp):
        T = ep.meta["template"]
        self.T, self._ep = T, ep.name
        N = len(T.rest); self.N = N
        self.nodes = torch.as_tensor(T.nodes, device=DEV)
        self.a = torch.as_tensor(T.edges[:, 0], device=DEV); self.b = torch.as_tensor(T.edges[:, 1], device=DEV)
        R = torch.as_tensor(T.rest, dtype=TD, device=DEV)
        self.L0 = (R[self.a] - R[self.b]).norm(dim=-1)
        self.L0 = self.L0[None].expand(len(ens), -1).clone()                      # (Ne, E) per member
        self.k = torch.as_tensor(np.clip(T.stiff * self.p["stiff_scale"], 0, 1), dtype=TD, device=DEV)
        self._init_params(len(ens), ep)
        self.cnt = torch.bincount(self.a, minlength=N) + torch.bincount(self.b, minlength=N)
        self.cnt = self.cnt.clamp(min=1).to(TD)[None, :, None]
        self.coll_ok = torch.as_tensor(T.coll_ok, device=DEV)
        gv = np.asarray(self.p.get("gravity") or T.gravity, float)               # optional per-dataset override
        self.gdir = torch.as_tensor(gv / np.linalg.norm(gv), dtype=TD, device=DEV)
        # initial full state per member: tracked = ensemble; untracked from a local rigid fit in rest space
        P = self._init_untracked(ens, T)
        self.P = torch.as_tensor(P, dtype=TD, device=DEV)
        self._relax_untracked(T)
        if self.p["rest_mode"] == "initial":
            self.L0 = (self.P[:, self.a] - self.P[:, self.b]).norm(dim=-1)
        self.V = torch.zeros_like(self.P)                                   # units / frame
        self.V[:, self.nodes] = torch.as_tensor(ens - ensp, dtype=TD, device=DEV)
        self.att = None                    # (Ne, G) attached particle per gripper, -1 = none
        self.graph = None; self._need_capture = True; self.off = None

    # ------------------------------------------------------------------ material parameters (F7)
    def _init_params(self, Ne, ep):
        """Per-member material parameters. Without F7 every member uses the calibrated values. With F7
        (param_est=True) members start spread around them (log-uniform) and _adapt() moves poorly
        predicting members' parameters towards well predicting ones. Uses its own random generator
        (seeded from the episode name), so the filter's random streams are untouched."""
        p = self.p
        self.kmul = torch.ones(Ne, dtype=TD, device=DEV)
        self.dmp = torch.full((Ne,), float(p["damp"]), dtype=TD, device=DEV)
        self.gmag = torch.full((Ne,), float(p["grav"]), dtype=TD, device=DEV)
        self.score = None; self.last_pred = None; self.n_events = 0
        if not p.get("param_est"):
            return
        import zlib
        self.prng = np.random.default_rng(zlib.crc32(ep.name.encode()) + 17)
        u = lambda lo, hi: torch.as_tensor(np.exp(self.prng.uniform(np.log(lo), np.log(hi), Ne)), dtype=TD, device=DEV)
        w = p.get("est_spread", 2.0)                                                       # prior width (x / w .. x * w)
        self.kmul = u(1 / w, w).clamp(max=1.5)                                             # stiffness multiplier
        self.dmp = (1 - u(1 / w, w) * (1 - p["damp"])).clamp(0.5, 0.995)                   # damping around calibrated
        g0 = max(float(p["grav"]), 0.02)
        self.gmag = u(g0 / w, g0 * w) * (1.0 if p["grav"] > 0 else 0.5)                    # gravity strength

    def _adapt(self, ep, t):
        """Score each member's last prediction against the camera's observations of the visible tracked
        particles (never ground truth). Every `est_every` frames the worst quarter copies the parameters
        of the best quarter with a small multiplicative jitter. Positions are not touched."""
        if not self.p.get("param_est") or self.last_pred is None:
            return
        if self.p.get("est_score", "reobs") == "reobs":
            # particles hidden at t-2 and seen again at t-1: their predicted positions came from each
            # member's own physics running blind -- exactly the hidden-part skill we want to select for
            if t - 2 < 0:
                return
            sel = ep.V[t - 1] & ~ep.V[t - 2]
            if sel.sum() >= 1:
                z = torch.as_tensor(ep.Z[t - 1][sel], dtype=TD, device=DEV)
                idx = torch.as_tensor(np.flatnonzero(sel), device=DEV)
                e = (self.last_pred[:, idx] - z[None]).norm(dim=-1).mean(1)
                self.score = e if self.score is None else 0.7 * self.score + 0.3 * e
                self.n_events = getattr(self, "n_events", 0) + 1
            if self.score is None or getattr(self, "n_events", 0) < 3:
                return
        else:                                                  # "visible": one-frame error on visible particles (v1)
            vis = ep.V[t - 1]
            if vis.sum() < 3:
                return
            z = torch.as_tensor(ep.Z[t - 1][vis], dtype=TD, device=DEV)
            idx = torch.as_tensor(np.flatnonzero(vis), device=DEV)
            e = (self.last_pred[:, idx] - z[None]).norm(dim=-1).mean(1)                    # (Ne,)
            self.score = e if self.score is None else 0.8 * self.score + 0.2 * e
        if (t - self.t_start) % self.p.get("est_every", 5):
            return
        Ne = len(self.score); q = max(1, Ne // 4)
        order = torch.argsort(self.score)
        good, bad = order[:q], order[-q:]
        src = good[torch.as_tensor(self.prng.integers(0, q, q), device=DEV)]
        jit = lambda: torch.as_tensor(np.exp(self.prng.normal(0, 0.1, q)), dtype=TD, device=DEV)
        self.kmul[bad] = (self.kmul[src] * jit()).clamp(0.1, 3.0)
        self.dmp[bad] = (1 - (1 - self.dmp[src]) * jit()).clamp(0.5, 0.995)
        self.gmag[bad] = (self.gmag[src] * jit()).clamp(0.0, 5.0)
        self.score[bad] = self.score[src]

    def params_summary(self):
        """Ensemble-mean material estimate (for reports)."""
        return dict(stiff_mult=float(self.kmul.mean()), damp=float(self.dmp.mean()), grav=float(self.gmag.mean()))

    def _init_untracked(self, ens, T, K=8):
        Ne, N = len(ens), len(T.rest)
        P = np.zeros((Ne, N, 3)); P[:, T.nodes] = ens
        un = np.setdiff1d(np.arange(N), T.nodes)
        if len(un) == 0:
            return P
        Rn, Ru = T.rest[T.nodes], T.rest[un]
        nb = np.argsort(np.linalg.norm(Ru[:, None] - Rn[None], axis=-1), axis=1)[:, :K]     # (U, K)
        src = Rn[nb]                                                                        # (U, K, 3) rest
        dst = ens[:, nb]                                                                    # (Ne, U, K, 3) current
        cs, cd = src.mean(1), dst.mean(2)
        H = np.einsum("uki,nukj->nuij", src - cs[:, None], dst - cd[:, :, None])
        Uh, _, Vt = np.linalg.svd(H)
        d = np.sign(np.linalg.det(np.einsum("nuij,nujk->nuik", Uh, Vt)))
        Dm = np.ones(Uh.shape[:-1]); Dm[..., -1] = d
        Rm = np.einsum("nuji,nuj,nukj->nuik", Vt, Dm, Uh)                                    # rotation rest -> current
        P[:, un] = cd + np.einsum("nuij,uj->nui", Rm, Ru - cs)
        return P

    def _relax_untracked(self, T, iters=300):
        """Settle the initial guess of untracked particles: constraint + collision relaxation with all
        tracked particles held fixed, so a poor guess cannot pull the tracked (observed) cloth."""
        if len(T.nodes) == self.N:
            return
        Ne = self.P.shape[0]
        mask = torch.zeros((Ne, self.N, 1), dtype=torch.bool, device=DEV); mask[:, self.nodes] = True
        pin = (mask, self.P.clone())
        L0 = self.L0
        if self.p["rest_mode"] != "template":                 # template lengths while settling
            R = torch.as_tensor(T.rest, dtype=TD, device=DEV)
            self.L0 = (R[self.a] - R[self.b]).norm(dim=-1)[None].expand(Ne, -1).clone()
        it = self.p["iters"]; self.p["iters"] = 1
        P = self.P
        for _ in range(iters):
            P = self._constraints(P, pin)
            P = self._pin(self._collide(P), pin)
            if T.table_z is not None:
                P = torch.cat([P[..., :2], P[..., 2:].clamp(max=T.table_z)], -1)
        self.p["iters"] = it
        self.P = P
        if self.p["rest_mode"] == "initial":
            self.L0 = (self.P[:, self.a] - self.P[:, self.b]).norm(dim=-1)
        else:
            self.L0 = L0

    # ------------------------------------------------------------------ physics
    def _constraints(self, P, pin):
        a, b, sor = self.a, self.b, self.p["sor"]
        km = (self.k[None, :, None] * self.kmul[:, None, None]).clamp(max=1.0)              # (Ne, E, 1)
        for _ in range(self.p["iters"]):
            d = P[:, a] - P[:, b]
            ln = d.norm(dim=-1, keepdim=True) + 1e-9
            L0 = self.L0[..., None]
            tgt = torch.clamp(ln, min=L0 * (1 - self.p["slack_lo"]), max=L0 * (1 + self.p["slack_hi"]))  # strain limit
            c = (km * (ln - tgt) / ln / 2.0) * d                                           # equal weights
            corr = torch.zeros_like(P)
            corr.index_add_(1, a, -c); corr.index_add_(1, b, c)
            P = P + sor * corr / self.cnt
            if self.T.table_z is not None:
                P[..., 2] = P[..., 2].clamp(max=self.T.table_z)
            P = self._pin(P, pin)
        return P

    def _collide(self, P):
        r = self.p["coll_r"]
        D = torch.cdist(P, P)                                                       # (Ne, N, N)
        m = (D < 2 * r) & self.coll_ok[None]
        diff = P[:, :, None] - P[:, None]                                            # i - j
        push = torch.where(m[..., None], (0.5 * (2 * r - D) / (D + 1e-9))[..., None] * diff, torch.zeros((), device=DEV))
        return P + push.sum(2)                       # same per-pair push as experiments/cloth_sim.py

    def _pin_targets(self, idx, pos):
        """Dense pin mask (Ne, N, 1) and target positions (Ne, N, 3); no host-device sync."""
        Ne = idx.shape[0]
        mask = torch.zeros((Ne, self.N), dtype=torch.bool, device=DEV)
        tgt = torch.zeros((Ne, self.N, 3), dtype=TD, device=DEV)
        safe = idx.clamp(min=0)
        ok = (idx >= 0)
        mask.scatter_(1, safe, ok)
        tgt.scatter_(1, safe[..., None].expand(-1, -1, 3), pos * ok[..., None])
        return mask[..., None], tgt

    @staticmethod
    def _pin(P, pin):
        if pin is None:
            return P
        mask, tgt = pin
        return torch.where(mask, tgt, P)

    # ------------------------------------------------------------------ one frame (pure, graph-capturable)
    def _frame(self, P, V, g0, g1, att):
        p = self.p
        S = p["sub"]; h = 1.0 / S
        gacc = self.gmag[:, None, None] * self.gdir                                       # (Ne, 1, 3)
        damp = self.dmp[:, None, None]
        for s in range(S):
            pin = self._pin_targets(att, g0 + (g1 - g0) * (s + 1) / S)
            V = V + gacc * h
            Pn = P + V * h
            Pn = self._pin(Pn, pin)
            Pn = self._constraints(Pn, pin)
            Pn = self._collide(Pn)
            if self.T.table_z is not None:
                Pn = torch.cat([Pn[..., :2], Pn[..., 2:].clamp(max=self.T.table_z)], -1)
            Pn = self._pin(Pn, pin)
            V = (Pn - P) / h * damp
            V = V * torch.clamp(p["vmax"] / (V.norm(dim=-1, keepdim=True) + 1e-9), max=1.0)
            if self.T.table_z is not None:
                ont = (Pn[..., 2:] >= self.T.table_z - 1e-4)
                V = torch.cat([torch.where(ont, V[..., :2] * p["friction"], V[..., :2]),
                               torch.where(ont, V[..., 2:].clamp(max=0), V[..., 2:])], -1)
            P = Pn
        return P, V

    def _capture(self, Ne, G):
        """Record one frame as a CUDA graph (static buffers); replaying it avoids ~2000 kernel launches."""
        self.graph = None
        if DEV != "cuda" or not self.p.get("cuda_graph", True):
            return
        self.sP, self.sV = self.P.clone(), self.V.clone()
        self.sg0 = torch.zeros((Ne, G, 3), dtype=TD, device=DEV); self.sg1 = torch.zeros_like(self.sg0)
        self.satt = torch.full((Ne, G), -1, dtype=torch.long, device=DEV)
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(2):
                self._frame(self.sP, self.sV, self.sg0, self.sg1, self.satt)
        torch.cuda.current_stream().wait_stream(st)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.oP, self.oV = self._frame(self.sP, self.sV, self.sg0, self.sg1, self.satt)

    # ------------------------------------------------------------------ step
    @torch.no_grad()
    def __call__(self, ens, ensp, ep, t):
        if self._ep != ep.name or t == ep.t0 + 1:
            self._setup(ep, ens, ensp); self.t_start = t
        else:                                         # analysis moved tracked particles: positions only
            self.P[:, self.nodes] = torch.as_tensor(ens, dtype=TD, device=DEV)
        self._adapt(ep, t)
        Ne = len(ens)
        G = ep.g.shape[1]
        if self.att is None:
            self.att = torch.full((Ne, G), -1, dtype=torch.long, device=DEV)
        g0 = torch.as_tensor(ep.g[t - 1], dtype=TD, device=DEV)[None].expand(Ne, -1, -1)
        g1 = torch.as_tensor(ep.g[t], dtype=TD, device=DEV)[None].expand(Ne, -1, -1)
        on = torch.as_tensor(ep.gf[t], device=DEV)[None].expand(Ne, -1)
        # attach on grasp onset: nearest particle of each member to the gripper
        # the grabbed particle keeps its offset to the gripper/hand (VR hands are palms, not cloth points)
        new = on & (self.att < 0)
        near = torch.cdist(g1, self.P).argmin(-1)                                        # (Ne, G)
        self.att = torch.where(new, near, self.att)
        start = torch.gather(self.P, 1, near[..., None].expand(-1, -1, 3))
        if self.off is None:
            self.off = torch.zeros_like(g1)
        self.off = torch.where(new[..., None], start - g1, self.off)
        g0 = torch.where(new[..., None], g1, g0) + self.off                              # no jump on the onset frame
        g1 = g1 + self.off
        self.att = torch.where(on, self.att, torch.full_like(self.att, -1))
        if getattr(self, "graph", None) is None and self._need_capture:
            self._capture(Ne, G); self._need_capture = False
        if getattr(self, "graph", None) is not None:
            self.sP.copy_(self.P); self.sV.copy_(self.V); self.sg0.copy_(g0); self.sg1.copy_(g1); self.satt.copy_(self.att)
            self.graph.replay()
            P, V = self.oP.clone(), self.oV.clone()
        else:
            P, V = self._frame(self.P, self.V, g0, g1, self.att)
        P, V = self._guard(P, V)
        self.P, self.V = P, V
        self.last_pred = P[:, self.nodes].clone()
        return P[:, self.nodes].double().cpu().numpy()

    def _guard(self, P, V):
        """A member whose state became non-finite (rare numerical blow-up) is reset to its previous
        state with zero velocity. Resets are counted in self.resets (reported by studies)."""
        bad = ~torch.isfinite(P).all(dim=(1, 2)) | ~torch.isfinite(V).all(dim=(1, 2))
        nb = int(bad.sum())                                     # one host sync per frame
        if nb:
            self.resets = getattr(self, "resets", 0) + nb
            P = torch.where(bad[:, None, None], self.P, P)
            V = torch.where(bad[:, None, None], torch.zeros_like(V), V)
        return P, V


class HybridTransition(PBDTransition):
    """Learned motion + physics consistency (F6 = "pf+physics").

    1. The learned model (ParticleFormer) predicts the tracked particles.
    2. Physics advances the full cloth for one frame with the tracked particles driven along the
       learned prediction (like grippers). Untracked particles therefore follow through constraints,
       gravity and collisions.
    3. A short unpinned relaxation (constraints + collisions) lets physics correct the tracked
       particles too (no over-stretch, no layer interpenetration). The output blends the learned
       prediction with the relaxed result: out = learned + alpha * (relaxed - learned).
       alpha = 0 reproduces ParticleFormer exactly for the tracked particles.
    """

    def __init__(self, base, params=None, alpha=0.5, relax_iters=8, graph=None):
        super().__init__({**(params or {}), "cuda_graph": False})
        self.base, self.alpha, self.relax_iters = base, alpha, relax_iters
        self.use_graph = HYBRID_GRAPH if graph is None else bool(graph)      # not a config field: run IDs unchanged
        self._hgraph = None

    def _setup(self, ep, ens, ensp):
        super()._setup(ep, ens, ensp)
        self._hgraph = None                                    # tensors re-created per episode -> capture again

    def _hybrid_frame(self, P, V, start, end):
        """Pure physics part of one hybrid frame (graph-capturable): substeps with the tracked particles driven from
        `start` to `end`, then the unpinned relaxation and the blend. Returns (P, V) before the finiteness guard."""
        Ne = P.shape[0]
        p = self.p; S = p["sub"]; h = 1.0 / S
        gacc = self.gmag[:, None, None] * self.gdir
        damp = self.dmp[:, None, None]
        mask = torch.zeros((Ne, self.N, 1), dtype=torch.bool, device=DEV); mask[:, self.nodes] = True
        for s in range(S):
            tgt = torch.zeros_like(P); tgt[:, self.nodes] = start + (end - start) * (s + 1) / S
            pin = (mask, tgt)
            V = V + gacc * h
            Pn = self._pin(P + V * h, pin)
            Pn = self._constraints(Pn, pin)
            Pn = self._collide(Pn)
            if self.T.table_z is not None:
                Pn = torch.cat([Pn[..., :2], Pn[..., 2:].clamp(max=self.T.table_z)], -1)
            Pn = self._pin(Pn, pin)
            V = (Pn - P) / h * damp
            V = V * torch.clamp(p["vmax"] / (V.norm(dim=-1, keepdim=True) + 1e-9), max=1.0)
            P = Pn
        R = P.clone()                                                          # unpinned relaxation
        it = self.p["iters"]; self.p["iters"] = self.relax_iters
        R = self._constraints(R, None); R = self._collide(R)
        self.p["iters"] = it
        out = end + self.alpha * (R[:, self.nodes] - end)
        P = P.clone(); P[:, self.nodes] = out
        return P, V

    def _hcapture(self, Ne, Q):
        """Record _hybrid_frame as a CUDA graph on static buffers (one replay instead of thousands of launches)."""
        self.hP, self.hV = self.P.clone(), self.V.clone()
        self.hs = torch.zeros((Ne, Q, 3), dtype=TD, device=DEV); self.he = torch.zeros_like(self.hs)
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(2):
                self._hybrid_frame(self.hP, self.hV, self.hs, self.he)
        torch.cuda.current_stream().wait_stream(st)
        self._hgraph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._hgraph):
            self.hoP, self.hoV = self._hybrid_frame(self.hP, self.hV, self.hs, self.he)

    @torch.no_grad()
    def __call__(self, ens, ensp, ep, t):
        learned = self.base(ens, ensp, ep, t)                                  # (Ne, Q, 3) numpy
        if self._ep != ep.name or t == ep.t0 + 1:
            self._setup(ep, ens, ensp); self.t_start = t
        else:
            self.P[:, self.nodes] = torch.as_tensor(ens, dtype=TD, device=DEV)
        self._adapt(ep, t)
        Ne = len(ens); Q = len(self.T.nodes)
        start = self.P[:, self.nodes].clone()
        end = torch.as_tensor(learned, dtype=TD, device=DEV)
        if self.use_graph and DEV == "cuda":
            if self._hgraph is None:
                self._hcapture(Ne, Q)
            self.hP.copy_(self.P); self.hV.copy_(self.V); self.hs.copy_(start); self.he.copy_(end)
            self._hgraph.replay()
            P, V = self.hoP.clone(), self.hoV.clone()
        else:
            P, V = self._hybrid_frame(self.P, self.V, start, end)
        P, V = self._guard(P, V)
        out = P[:, self.nodes]
        self.P, self.V = P, V
        self.last_pred = out.clone()
        return out.double().cpu().numpy()
