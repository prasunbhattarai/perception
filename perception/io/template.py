"""First-frame template placement: the SDK needs the object mesh in the table frame where the object lies at frame 0.

    mask = object_mask_from_depth(depth, K, W2C)                 # pixels standing above the table
    V, F = flat_template_from_mask(mask, depth, K, W2C)          # planar mesh of a flat-lying garment (>= 600 verts)
    V2, iou = register_template(V, F, mask, K, W2C)              # or: place a given flat template onto the mask

All meshes are in the table frame (metres, z up, table z = 0). Image <-> table goes through the camera ray meeting the
plane z = const (no depth needed for a flat object; depth is only used for the cloth height above the table).
"""
import numpy as np


def _rays(u, v, K, W2C):
    """camera centre (3,) and ray directions (n,3) in the table frame for pixels (u, v)."""
    fx, fy, cu, cv = K; R, t = W2C[:3, :3], W2C[:3, 3]
    d = np.c_[(np.asarray(u, float) - cu) / fx, (np.asarray(v, float) - cv) / fy, np.ones(np.size(u))] @ R   # R^T d
    return -R.T @ t, d


def pixels_to_plane(u, v, K, W2C, z=0.0):
    """table-frame points where the pixel rays meet the plane z (rays parallel to the plane -> nan)."""
    o, d = _rays(u, v, K, W2C)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (z - o[2]) / d[:, 2]
    s = np.where(s > 0, s, np.nan)
    return o + d * s[:, None]


def project(P, K, W2C):
    """table points (n,3) -> pixels (n,2) and camera depth (n,)."""
    fx, fy, cu, cv = K; C = P @ W2C[:3, :3].T + W2C[:3, 3]
    return np.c_[fx * C[:, 0] / C[:, 2] + cu, fy * C[:, 1] / C[:, 2] + cv], C[:, 2]


def depth_to_table(depth, K, W2C):
    """(H,W,3) table-frame points of a depth map (nan where no depth)."""
    H, W = depth.shape; fx, fy, cu, cv = K
    v, u = np.mgrid[0:H, 0:W]; z = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(np.float64)
    C = np.stack([(u - cu) / fx * z, (v - cv) / fy * z, z], -1)
    R, t = W2C[:3, :3], W2C[:3, 3]
    return (C - t) @ R                                                  # R^T (C - t)


def object_mask_from_depth(depth, K, W2C, min_height=0.003, max_height=0.5, largest=True, open_px=2, roi=None):
    """Pixels whose depth point stands min_height..max_height above the table (z). largest=True keeps the biggest
    connected blob (the object; drops hands / clutter); open_px removes speckle. roi=(x0,y0,x1,y1) table-xy limits."""
    import cv2
    P = depth_to_table(depth, K, W2C); z = P[..., 2]
    with np.errstate(invalid="ignore"):
        m = (z > min_height) & (z < max_height)
        if roi is not None:
            x0, y0, x1, y1 = roi; m &= (P[..., 0] > x0) & (P[..., 0] < x1) & (P[..., 1] > y0) & (P[..., 1] < y1)
    m = m.astype(np.uint8)
    if open_px:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_px + 1,) * 2)
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    if largest and m.any():
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n > 1:
            m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return m.astype(bool)


def render_mask(V, F, K, W2C, H, W):
    """(H,W) bool silhouette of a mesh seen by the camera."""
    import cv2
    uv, _ = project(np.asarray(V, float), K, W2C)
    m = np.zeros((H, W), np.uint8); S = 8                              # 3-bit sub-pixel precision
    tri = np.round(uv[np.asarray(F)] * S).astype(np.int32)
    ok = np.isfinite(uv[np.asarray(F)]).all((1, 2))
    cv2.fillPoly(m, list(tri[ok]), 1, lineType=cv2.LINE_8, shift=3)
    return m.astype(bool)


def _inside(P, mask, K, W2C):
    uv, _ = project(P, K, W2C); H, W = mask.shape
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    out = np.zeros(len(P), bool); out[ok] = mask[v[ok], u[ok]]
    return out


def flat_template_from_mask(mask, depth, K, W2C, garment="tshirt", min_verts=600, spacing=None, z=None):
    """Planar template of a flat-lying object: grid + resampled outline points on the table plane inside the mask,
    Delaunay triangulated, triangles whose centre falls outside the mask dropped. Returns (V (n,3), F (m,3)) in the
    table frame, faces counter-clockwise seen from above. spacing (m) defaults to <= 1 cm and fine enough for min_verts.
    z (cloth mid-height) defaults to half the median depth height of the mask (clipped to 1-10 mm), 2 mm without depth.
    garment is informational (the shape comes from the mask)."""
    import cv2
    from scipy.spatial import Delaunay
    mask = np.asarray(mask, bool); W2C = np.asarray(W2C, float)
    if z is None:
        z = 0.002
        if depth is not None:
            h = depth_to_table(depth, K, W2C)[..., 2][mask]; h = h[np.isfinite(h)]
            if len(h) > 20:
                z = float(np.clip(np.median(h) / 2, 0.001, 0.01))
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if not cs:
        raise ValueError("empty mask")
    # outline on the table plane (all contours: outer + holes), and its area from the pixel mask
    v, u = np.nonzero(mask); Pm = pixels_to_plane(u, v, K, W2C, z)
    lo, hi = np.nanmin(Pm[:, :2], 0), np.nanmax(Pm[:, :2], 0)
    big = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)
    outer = pixels_to_plane(big[:, 0], big[:, 1], K, W2C, z)[:, :2]
    area = 0.5 * abs(np.dot(outer[:, 0], np.roll(outer[:, 1], 1)) - np.dot(outer[:, 1], np.roll(outer[:, 0], 1)))
    if spacing is None:
        spacing = min(0.01, np.sqrt(area / (1.3 * min_verts)))
    for _ in range(6):                                                  # shrink spacing until enough vertices
        gx = np.arange(lo[0], hi[0] + spacing, spacing); gy = np.arange(lo[1], hi[1] + spacing, spacing)
        G = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2); G = np.c_[G, np.full(len(G), z)]
        G = G[_inside(G, mask, K, W2C)]
        B = []
        for c in cs:                                                    # outline points every ~spacing/2
            c = c.reshape(-1, 2).astype(float)
            if len(c) < 3:
                continue
            P = pixels_to_plane(c[:, 0], c[:, 1], K, W2C, z)
            seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[P, P[:1]][:, :2], axis=0), axis=1))]
            s = np.arange(0, seg[-1], spacing / 2)
            B.append(np.c_[np.interp(s, seg, np.r_[P[:, 0], P[0, 0]]), np.interp(s, seg, np.r_[P[:, 1], P[0, 1]]),
                           np.full(len(s), z)])
        B = np.vstack(B) if B else np.zeros((0, 3))
        if len(G):                                                      # drop outline points crowding grid points
            from scipy.spatial import cKDTree
            dd, _ = cKDTree(G[:, :2]).query(B[:, :2]); B = B[dd > spacing * 0.3]
        V = np.vstack([G, B]); V = V[np.isfinite(V).all(1)]
        if len(V) >= min_verts:
            break
        spacing *= 0.8
    tri = Delaunay(V[:, :2]).simplices
    cen = V[tri].mean(1)
    # keep a triangle when its centre AND its edge midpoints fall on the mask (dilated 1 px against rounding)
    md = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    keep = _inside(cen, md, K, W2C)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        keep &= _inside((V[tri[:, a]] + V[tri[:, b]]) / 2, md, K, W2C)
    e = np.linalg.norm(V[tri] - V[np.roll(tri, 1, 1)], axis=2).max(1)
    keep &= e < 3 * spacing                                            # no long slivers across concavities
    F = tri[keep]
    a = V[F[:, 1], :2] - V[F[:, 0], :2]; b = V[F[:, 2], :2] - V[F[:, 0], :2]
    F[a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0] = F[a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0][:, [0, 2, 1]]
    used = np.unique(F); remap = -np.ones(len(V), int); remap[used] = np.arange(len(used))
    return V[used], remap[F]


def mesh_area(V, F):
    return float(0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum())


def _pca(P):
    c = P.mean(0); w, E = np.linalg.eigh(np.cov((P - c).T))
    return c, w[::-1], E[:, ::-1]                                       # descending


def register_template(V, F, mask, K, W2C, scale=True, allow_mirror=False, refine=True, return_transform=False):
    """Rigid 2-D placement (+ optional uniform scale) of a flat template onto an object mask, in the table plane.
    PCA axes of the template vs the mask's footprint give candidate rotations (both axis directions; mirrored
    ones too with allow_mirror), plus every 15 deg about the matched centroids; each is scored by the IoU of the projected template vs the mask, the best is refined by
    a small local search. Returns (V placed, IoU) [, 3x3 xy transform] - IoU is the confidence (> 0.85 good)."""
    V = np.asarray(V, float); mask = np.asarray(mask, bool); W2C = np.asarray(W2C, float); H, W = mask.shape
    zt = float(np.median(V[:, 2]))
    v, u = np.nonzero(mask)
    if len(u) > 20000:
        sel = np.random.default_rng(0).choice(len(u), 20000, replace=False); u, v = u[sel], v[sel]
    M = pixels_to_plane(u, v, K, W2C, zt)[:, :2]; M = M[np.isfinite(M).all(1)]
    # template footprint, sampled uniformly by area (vertices may be unevenly spaced)
    T2 = V[:, :2]; rng = np.random.default_rng(1)
    Fa = np.asarray(F); e1, e2 = T2[Fa[:, 1]] - T2[Fa[:, 0]], T2[Fa[:, 2]] - T2[Fa[:, 0]]
    ar = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    idx = rng.choice(len(Fa), 20000, p=ar / ar.sum()); r = rng.random((20000, 2)); fl = r.sum(1) > 1; r[fl] = 1 - r[fl]
    S = T2[Fa[idx, 0]] + r[:, :1] * (T2[Fa[idx, 1]] - T2[Fa[idx, 0]]) + r[:, 1:] * (T2[Fa[idx, 2]] - T2[Fa[idx, 0]])
    cm, wm, Em = _pca(M); ct, wt, Et = _pca(S)
    s0 = float(np.sqrt(wm.sum() / wt.sum())) if scale else 1.0

    def place(A):                                                       # A: 3x3 affine on xy
        Q = V.copy(); Q[:, :2] = T2 @ A[:2, :2].T + A[:2, 2]; return Q

    def iou(A):
        R = render_mask(place(A), F, K, W2C, H, W)
        return float((R & mask).sum() / max(1, (R | mask).sum()))

    def make(Rm, s, t):
        A = np.eye(3); A[:2, :2] = s * Rm; A[:2, 2] = t; return A

    cands = []
    for sx in (1, -1):
        for sy in (1, -1):
            D = np.diag([sx, sy]); Rm = Em @ D @ Et.T                     # template axes -> mask axes
            if np.linalg.det(Rm) < 0 and not allow_mirror:
                continue
            cands.append(make(Rm, s0, cm - s0 * Rm @ ct))
    # PCA axes are unreliable for near-isotropic shapes (a T-shirt's covariance often is): also try every 15 deg
    for th in np.radians(np.arange(0, 360, 15)):
        for mir in ((1, -1) if allow_mirror else (1,)):
            Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.diag([1, mir])
            cands.append(make(Rm, s0, cm - s0 * Rm @ ct))
    scores = [iou(A) for A in cands]; A = cands[int(np.argmax(scores))]; best = max(scores)
    if refine:                                                          # coordinate search on angle, shift, scale
        step = dict(a=np.radians(4.0), t=0.01, s=0.03)
        for _ in range(12):
            improved = False
            for kind in ("a", "x", "y", "s"):
                for sgn in (1, -1):
                    B = A.copy(); c = B[:2, :2] @ ct + B[:2, 2]             # rotate / scale about the template centre
                    if kind == "a":
                        th = sgn * step["a"]; Rr = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
                        B[:2, :2] = Rr @ B[:2, :2]; B[:2, 2] = c - B[:2, :2] @ ct
                    elif kind == "s":
                        if not scale:
                            continue
                        B[:2, :2] *= 1 + sgn * step["s"]; B[:2, 2] = c - B[:2, :2] @ ct
                    else:
                        B[0 if kind == "x" else 1, 2] += sgn * step["t"]
                    sc = iou(B)
                    if sc > best + 1e-5:
                        A, best, improved = B, sc, True
            if not improved:
                step = {k: x / 2 for k, x in step.items()}
                if step["t"] < 0.0005:
                    break
    out = (place(A), best)
    return out + (A,) if return_transform else out
