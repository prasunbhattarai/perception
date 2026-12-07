"""Top-down pinhole camera shared by the simulator and the VR-Folding conversion.

The camera sits at the origin and looks along +z. A larger z means further from the camera.
"""
import numpy as np

FOCAL = 140.0
IMG = 160


def project(P):
    """P (..., 3) -> pixel coordinates (..., 2)."""
    return FOCAL * P[..., :2] / P[..., 2:3] + IMG / 2


def depth_buffer(P, splat_px=2.5):
    """Observed-surface depth map from visible observed points P (n, 3). Each point is
    splatted as a disc of radius splat_px. Returns (D, owner): D[pixel] is the minimum depth
    (inf where empty) and owner[pixel] is the index of the point that set it (-1 where empty)."""
    D = np.full(IMG * IMG, np.inf)
    owner = np.full(IMG * IMG, -1)
    if len(P) == 0:
        return D, owner
    r = int(np.ceil(splat_px))
    off = np.array([(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1) if dx * dx + dy * dy <= splat_px ** 2])
    px = np.floor(project(P)).astype(int)
    pix = (px[:, None, :] + off[None]).reshape(-1, 2)
    z = np.repeat(P[:, 2], len(off))
    idx = np.repeat(np.arange(len(P)), len(off))
    ok = (pix >= 0).all(1) & (pix < IMG).all(1)
    if not ok.any():                             # every point projects outside the image (e.g. cloth right under the
        return D, owner                          # camera): empty depth map instead of an IndexError (6 Dec)
    lin = pix[ok, 1] * IMG + pix[ok, 0]
    z, idx = z[ok], idx[ok]
    order = np.lexsort((z, lin))                 # per pixel, smallest depth first
    lin, z, idx = lin[order], z[order], idx[order]
    first = np.r_[True, lin[1:] != lin[:-1]]
    D[lin[first]] = z[first]
    owner[lin[first]] = idx[first]
    return D, owner


def render_depth(V, F, samples=6):
    """Dense depth image (IMG*IMG, inf = no cloth) of a triangle mesh V (n, 3), faces F (m, 3):
    what a depth camera sees of the cloth. Triangles are rasterised by barycentric sampling."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    u = np.linspace(0, 1, samples)
    uu, vv = np.meshgrid(u, u); m = (uu + vv) <= 1; uu, vv = uu[m], vv[m]
    S = (a[:, None] * (1 - uu - vv)[None, :, None] + b[:, None] * uu[None, :, None] + c[:, None] * vv[None, :, None]).reshape(-1, 3)
    px = np.floor(project(S)).astype(int)
    ok = (px >= 0).all(1) & (px < IMG).all(1) & (S[:, 2] > 1e-3)
    D = np.full(IMG * IMG, np.inf)
    np.minimum.at(D, px[ok, 1] * IMG + px[ok, 0], S[ok, 2])
    return D


def nearest_cloth_index(D):
    """For every pixel, the linear index of the nearest pixel with cloth (finite depth)."""
    from scipy.ndimage import distance_transform_edt
    empty = ~np.isfinite(D).reshape(IMG, IMG)
    if empty.all():
        return None
    _, (iy, ix) = distance_transform_edt(empty, return_indices=True)
    return (iy * IMG + ix).ravel()


def lookup(D, owner, P):
    """For points P (..., 3), return (observed depth at their pixel, owner, inside-image flag)."""
    px = np.floor(project(P)).astype(int)
    inside = (px >= 0).all(-1) & (px < IMG).all(-1)
    lin = np.where(inside, px[..., 1] * IMG + px[..., 0], 0)
    return np.where(inside, D[lin], np.inf), np.where(inside, owner[lin], -1), inside
