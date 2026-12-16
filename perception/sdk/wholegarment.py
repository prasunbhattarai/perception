"""Whole-garment tracking pieces for the SDK (ported from the 13-16 Dec 2026 research round; reports/Whole-garment
tracking 2026-12-16.md):

  BirthRule            rule A of studies/wg_fp.py: decide, causally, when a particle that was hidden at the first frame
                       has come into view, and where in the image to start a point track on it.
  SilhouetteConstraint free_space="silhouette" of perception/filters/enkf.py (the configuration every official number
                       used): a hidden particle cannot lie over a pixel that shows NO object; it is moved sideways, at
                       its current camera depth, to the nearest object pixel. Research used a cloth-only render; the SDK
                       uses the object mask (default: pixels with depth), which may also contain hands - that only makes
                       the constraint weaker (conservative), never wrong.
  ChainConstraint      runs several enkf "constrain" hooks in order (silhouette first, then the hidden-state model,
                       as in the research filter, where free space runs before the constrain hook).

Live late tracks: the research ran a second full TAPNext++ pass with every late query handed in at t = 0 with a
future query time. TAPNext++ embeds a query whose time has not come as its mask token, and re-reads the query list
from the tracking state every frame, so the SDK gives the tracker one reserve query per first-frame-hidden particle at
start (query time = never) and sets a reserve's time and pixel when the birth rule fires: the same token sequence as
the research pass (TAPNextTracker.activate). Differences from the research arm, to be measured
(studies/sdk_v2_val.py): the birth rule reads the whole-garment filter's own estimate (research: a separate
first-frame-particles filter + skinning), and the first-frame tracks share the tracker with the reserve tokens.
"""
import numpy as np
from scipy.spatial import cKDTree


class BirthRule:
    """Rule A (studies/wg_fp.py births, RULES["A"] = (own 1.0, tau 0.5), PERSIST 2), all distances in particle spacings.
    A not-yet-tracked particle is predicted visible when it projects into the image, its camera depth is at most the
    measured depth there + tau, and the surface point at that pixel is more than `own` from every current claim of the
    tracker (so the pixel is not already owned by a tracked point). Born after `persist` consecutive predicted-visible
    filter frames; query pixel = its projection at the birth frame. Each particle is born at most once."""

    def __init__(self, n, tracked0, own=1.0, tau=0.5, persist=2):
        self.own, self.tau, self.persist = float(own), float(tau), int(persist)
        self.born = np.asarray(tracked0, bool).copy()           # (n,) tracked from the first frame or born since
        self.run = np.zeros(n, int)
        self.frame = np.full(n, -1); self.frame[self.born] = 0

    def __call__(self, k, frames, est_table, depth, claims_filter):
        """k frame; est_table (n,3) current estimate (table frame, NaN = none); depth (H,W) metres;
        claims_filter (m,3) current raw tracker claims (filter frame). Returns (ids (b,), pixels (b,2)) born now."""
        H, W = depth.shape
        n = len(est_table); ok = np.isfinite(est_table).all(1)
        C = np.full((n, 3), np.nan); uv = np.full((n, 2), np.nan)
        if ok.any():
            C[ok], uv[ok] = frames.project(est_table[ok])
        u = np.round(np.nan_to_num(uv, nan=-1)).astype(int)
        ins = ok & (u[:, 0] >= 0) & (u[:, 0] < W) & (u[:, 1] >= 0) & (u[:, 1] < H) & (np.nan_to_num(C[:, 2]) > 0)
        d = np.full(n, np.inf); d[ins] = depth[u[ins, 1], u[ins, 0]]
        d = np.where(np.isfinite(d) & (d > 0), d, np.inf)
        S = frames.backproject(np.where(ins[:, None], uv, np.nan), depth)          # filter frame
        cl = claims_filter[np.isfinite(claims_filter).all(1)] if len(claims_filter) else np.zeros((0, 3))
        dist = cKDTree(cl).query(np.nan_to_num(S, nan=1e6))[0] if len(cl) else np.full(n, np.inf)
        pv = ins & np.isfinite(d) & (C[:, 2] <= d + self.tau * frames.sp) & (dist > self.own)
        self.run = np.where(pv, self.run + 1, 0)
        new = np.flatnonzero(~self.born & (self.run >= self.persist))
        self.born[new] = True; self.frame[new] = k
        return new, uv[new]


class SilhouetteConstraint:
    """free_space="silhouette" (perception/filters/enkf.py) for an arbitrary pinhole camera. Particles under an active
    hand (within arm_r spacings in x-y, not above the hand by more than 0.5) are exempt, as in the research filter."""

    def __init__(self, frames, g, gf, arm_r=1.2):
        self.fr, self.g, self.gf, self.arm_r = frames, g, gf, float(arm_r)
        self.mask = None; self.near = None

    def set_mask(self, mask):
        """mask (H,W) bool: pixels showing the object. Computes the nearest-object-pixel map once per frame."""
        from scipy.ndimage import distance_transform_edt
        self.mask = np.asarray(mask, bool)
        if not self.mask.any() or self.mask.all():
            self.near = None; return
        _, (iy, ix) = distance_transform_edt(~self.mask, return_indices=True)
        self.near = (iy, ix)

    def __call__(self, t, ens_h, vis, Zt):
        if self.near is None:
            return ens_h
        fr = self.fr; H, W = self.mask.shape
        P = ens_h.reshape(-1, 3)
        ex = np.zeros(len(P), bool)
        for h in range(self.g.shape[1]):
            if self.gf[t, h]:
                gg = self.g[t, h]
                ex |= (np.linalg.norm(P[:, :2] - gg[:2], axis=1) < self.arm_r) & (P[:, 2] > gg[2] - 0.5)
        Wt = fr.to_table(P)
        C, uv = fr.project(Wt)
        px = np.floor(uv).astype(int)
        ins = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H) & (C[:, 2] > 0)
        out = np.zeros(len(P), bool)
        out[ins] = ~self.mask[px[ins, 1], px[ins, 0]]
        out &= ~ex
        if not out.any():
            return ens_h
        iy, ix = self.near
        ty, tx = iy[px[out, 1], px[out, 0]] + 0.5, ix[px[out, 1], px[out, 0]] + 0.5
        z = C[out, 2]
        Cn = np.c_[(tx - fr.cu) * z / fr.fx, (ty - fr.cv) * z / fr.fy, z]
        Wn = (np.c_[Cn, np.ones(len(Cn))] @ fr.C2W.T)[:, :3]
        P = P.copy(); P[out] = fr.to_filter(Wn)
        return P.reshape(ens_h.shape)


class ChainConstraint:
    """Apply enkf constrain hooks (t, ens_h, vis, Zt) -> ens_h in order. `.ambiguity` passes through from the hidden-
    state model if one is in the chain."""

    def __init__(self, *cons):
        self.cons = [c for c in cons if c is not None]

    @property
    def ambiguity(self):
        for c in self.cons:
            if hasattr(c, "ambiguity"):
                return c.ambiguity
        raise AttributeError("ambiguity")

    def __call__(self, t, ens_h, vis, Zt):
        for c in self.cons:
            ens_h = c(t, ens_h, vis, Zt)
        return ens_h
