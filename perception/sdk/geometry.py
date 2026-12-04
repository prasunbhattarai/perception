"""Geometry helpers for the SDK: particle sampling, cloth (geodesic) distances, unit conventions, camera projection.

Ported from the research pipeline so that the SDK depends only on the `perception` package:
  fps, mesh_geodesic          <- experiments/vrf_convert.py (identical arithmetic)
  top_surface_visible         <- studies/real/build_rgbench.py (first-frame visibility from the template mesh)
  Frames                      <- studies/real/build_rgbench.py (filter frame) and its track() back-projection

Conventions
  table frame (user-facing): metres, z up, table at z = 0.
  filter frame (internal):    units of particle spacing s, top-down: ((x - cx)/s, (y - cy)/s, Z_TABLE - z/s).
  camera frame:               metres, pinhole, camera = W2C @ table (4x4 homogeneous).
"""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

Z_TABLE = 30.0


def fps(P, m, seed=0):
    """Farthest-point sampling of m points of P (V, 3); returns indices (m,)."""
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(len(P)))]; d = np.linalg.norm(P - P[idx[0]], axis=1)
    for _ in range(m - 1):
        i = int(d.argmax()); idx.append(i); d = np.minimum(d, np.linalg.norm(P - P[i], axis=1))
    return np.array(idx)


def mesh_geodesic(V, F, sources):
    """Shortest-path distances along mesh edges between the vertices `sources` (n,) -> (n, n)."""
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    w = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    G = sparse.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(V), len(V))).tocsr()
    return dijkstra(G, directed=False, indices=sources)[:, sources]


class Frames:
    """Conversions between the table frame (metres), the filter frame (spacing units) and the camera."""

    def __init__(self, particles_table, W2C, fx, fy, cu, cv):
        self.sp = float(np.median(cKDTree(particles_table).query(particles_table, 2)[0][:, 1]))
        self.cx, self.cy = (float(v) for v in particles_table[:, :2].mean(0))
        self.W2C = np.asarray(W2C, dtype=np.float64); self.C2W = np.linalg.inv(self.W2C)
        self.fx, self.fy, self.cu, self.cv = float(fx), float(fy), float(cu), float(cv)

    # table <-> filter
    def to_filter(self, W):
        W = np.asarray(W, dtype=np.float64)
        return np.stack([(W[..., 0] - self.cx) / self.sp, (W[..., 1] - self.cy) / self.sp, Z_TABLE - W[..., 2] / self.sp], -1)

    def to_table(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.stack([X[..., 0] * self.sp + self.cx, X[..., 1] * self.sp + self.cy, (Z_TABLE - X[..., 2]) * self.sp], -1)

    def cov_to_table(self, C):
        """(..., 3, 3) covariance in filter units -> m^2 (Jacobian diag(s, s, -s))."""
        J = np.diag([self.sp, self.sp, -self.sp])
        return J @ C @ J.T

    # camera
    def project(self, W):
        """table points (n, 3) -> camera points (n, 3) and pixels (n, 2)."""
        C = (np.c_[W, np.ones(len(W))] @ self.W2C.T)[:, :3]
        uv = np.c_[self.fx * C[:, 0] / C[:, 2] + self.cu, self.fy * C[:, 1] / C[:, 2] + self.cv]
        return C, uv

    def backproject(self, xy, depth):
        """pixels (n, 2) + depth image (H, W) metres (inf / nan / <= 0 = no surface) -> filter-frame points (n, 3), NaN where
        off-image or no depth. Pixel lookup by rounding, as the research pipeline."""
        H, Wd = depth.shape
        out = np.full((len(xy), 3), np.nan)
        u = np.round(xy).astype(int)
        ok = np.isfinite(xy).all(1) & (u[:, 0] >= 0) & (u[:, 0] < Wd) & (u[:, 1] >= 0) & (u[:, 1] < H)
        z = np.full(len(xy), np.inf); z[ok] = depth[u[ok, 1], u[ok, 0]]
        ok &= np.isfinite(z) & (z > 0)                     # depth cameras mark missing depth with 0
        cam = np.c_[(xy[ok, 0] - self.cu) * z[ok] / self.fx, (xy[ok, 1] - self.cv) * z[ok] / self.fy, z[ok]]
        W = (np.c_[cam, np.ones(len(cam))] @ self.C2W.T)[:, :3]
        out[ok] = self.to_filter(W)
        return out


def top_surface_visible(frames, V_table, F, pidx, mask, tol=0.004, samples=6):
    """Which template particles are on the camera-facing top surface at the first frame AND fall on a pixel that shows
    the object (mask). Mesh z-buffer from the real camera, as studies/real/build_rgbench.py."""
    H, Wd = mask.shape
    Mc, _ = frames.project(V_table)
    a, b, c = Mc[F[:, 0]], Mc[F[:, 1]], Mc[F[:, 2]]
    w = np.linspace(0, 1, samples); wu, wv = np.meshgrid(w, w); keep = (wu + wv) <= 1; wu, wv = wu[keep], wv[keep]
    S = (a[:, None] * (1 - wu - wv)[None, :, None] + b[:, None] * wu[None, :, None] + c[:, None] * wv[None, :, None]).reshape(-1, 3)
    su = np.floor(frames.fx * S[:, 0] / S[:, 2] + frames.cu).astype(int); sv = np.floor(frames.fy * S[:, 1] / S[:, 2] + frames.cv).astype(int)
    ok = (su >= 0) & (su < Wd) & (sv >= 0) & (sv < H)
    zbuf = np.full(H * Wd, np.inf); np.minimum.at(zbuf, sv[ok] * Wd + su[ok], S[ok, 2])
    Pc, uv = frames.project(V_table[pidx])
    ui = np.round(uv).astype(int); inside = (ui[:, 0] >= 0) & (ui[:, 0] < Wd) & (ui[:, 1] >= 0) & (ui[:, 1] < H)
    pu = np.floor(uv).astype(int); pin = (pu[:, 0] >= 0) & (pu[:, 0] < Wd) & (pu[:, 1] >= 0) & (pu[:, 1] < H)
    zb = np.full(len(pidx), -np.inf); zb[pin] = zbuf[pu[pin, 1] * Wd + pu[pin, 0]]
    vis = inside & pin & (Pc[:, 2] <= zb + tol)
    vis[inside] &= mask[ui[inside, 1], ui[inside, 0]]
    return vis, uv
