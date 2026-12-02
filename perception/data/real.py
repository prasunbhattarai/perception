"""Real captures (studies/real/build_rgbench.py output, studies/results/real/<split>_episode.npz): real garments,
real robot grippers, one RGB-D camera. Same frame and units as VR-Folding. Ground truth X exists only at the first
frame (registered mesh); V after the first frame is NOT truth (it is filled with the tracker's own claims when a
replay observation file is used, else False). Scores that need truth are therefore NaN; use studies/real metrics."""
import numpy as np
from .episode import Episode, park
from ..paths import ROOT

R_OBS = 0.1
CONSTRAIN = False          # True / "front_only": add RealCameraConstraint to episodes (real-camera free space)


def load(split):
    d = np.load(ROOT / "studies" / "results" / "real" / f"{split}_episode.npz")
    return {k: d[k] for k in d.files}


def n_episodes(d):
    return len(d["X"])


def build(d, e, protocol, rng):
    X = d["X"][e].astype(np.float64); L = int(d["length"][e]); t0 = 0
    nodes = np.flatnonzero(d["vis"][e, t0])
    Xn = X[:L, nodes]
    Z = np.full_like(Xn, np.nan); Z[t0] = Xn[t0] + R_OBS * rng.standard_normal((len(nodes), 3))
    V = np.zeros((L, len(nodes)), bool); V[t0] = True
    meta = dict(nodes=nodes, depth=None, template=_template(d, e, nodes))
    if CONSTRAIN:                                                   # opt-in (studies/real/eval_rgbench.py round 2)
        import json
        name = str(d["names"][e]); base = ROOT / "studies" / "results" / "real"
        meta["constrain"] = RealCameraConstraint(np.load(base / f"{name}_video.npz"), json.load(open(base / f"{name}_meta.json")),
                                                 outline=CONSTRAIN != "front_only")
    return Episode(name=str(d["names"][e]), X=Xn, V=V, Z=Z, g=park(d["gpos"][e], None, X[0])[:L], gf=d["gflag"][e, :L],
                   t0=t0, meta=meta)


def _template(d, e, nodes):
    from ..filters.pbd import geodesic_template
    return geodesic_template(d["X"][e][0].astype(np.float64), d["geo"][e].astype(np.float64), nodes)


class RealCameraConstraint:
    """Free-space constraint in the REAL (tilted) camera, for hidden particles (members of the ensemble), using the
    observed depth image of the same frame (an online observation, not ground truth):
      - a hidden estimate projecting outside the observed cloth outline is moved sideways, at its camera depth, to the
        nearest pixel showing cloth (it would otherwise be seen);
      - a hidden estimate in front of the observed surface by more than `margin` metres is pushed back along the
        camera ray to `margin` behind it (the surface would otherwise not be visible).
    Frames: filter units (spacing, top-down, table at 30) <-> table frame (metres) <-> real camera."""

    def __init__(self, video, meta, margin=0.01, outline=True):
        from scipy.ndimage import distance_transform_edt
        self.D, self.M = video["depth"], video["mask"]
        self.f, self.cu, self.cv, self.S = meta["f"], meta["cu"], meta["cv"], meta["size"]
        self.sp, self.cx, self.cy = meta["spacing_m"], meta["cx"], meta["cy"]
        W2C = np.array(meta["W2C"]); self.R, self.t = W2C[:3, :3], W2C[:3, 3]
        self.margin, self.outline = margin, outline
        self.near = [distance_transform_edt(~m, return_distances=False, return_indices=True) for m in self.M]

    def __call__(self, t, P):
        sh = P.shape; X = P.reshape(-1, 3)
        W = np.stack([X[:, 0] * self.sp + self.cx, X[:, 1] * self.sp + self.cy, (30.0 - X[:, 2]) * self.sp], -1)
        C = W @ self.R.T + self.t
        z = np.maximum(C[:, 2], 1e-3)
        u = self.f * C[:, 0] / z + self.cu; v = self.f * C[:, 1] / z + self.cv
        ui = np.clip(np.round(u).astype(int), 0, self.S - 1); vi = np.clip(np.round(v).astype(int), 0, self.S - 1)
        out = ~self.M[t][vi, ui] if self.outline else np.zeros(len(ui), bool)
        if out.any():                                               # nearest cloth pixel, same depth
            ny, nx = self.near[t][0][vi[out], ui[out]], self.near[t][1][vi[out], ui[out]]
            u[out], v[out] = nx, ny; ui[out], vi[out] = nx, ny
        D = self.D[t][vi, ui]
        z = np.where(np.isfinite(D) & (z < D - self.margin), D + self.margin, z)
        C = np.stack([(u - self.cu) * z / self.f, (v - self.cv) * z / self.f, z], -1)
        W = (C - self.t) @ self.R                                   # inverse rotation (orthonormal)
        Xn = np.stack([(W[:, 0] - self.cx) / self.sp, (W[:, 1] - self.cy) / self.sp, 30.0 - W[:, 2] / self.sp], -1)
        return Xn.reshape(sh)
