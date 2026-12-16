"""Cloth-state metrics from one frame of the SDK's estimate (particles) plus the template mesh (16 Dec 2026).

Everything is computed on the DEFORMED TEMPLATE: all template vertices placed from the N tracked particles
(`deform_template`), so a metric sees the hidden layers the estimator keeps, not just the camera's view. The same
functions run on ground-truth vertices, which is how docs/TASK_OUTPUTS.md measures their agreement.

deform_template   vertex_t = sum_j w_j (p_j,t + R_j (v_0 - p_j,0)) over the k particles nearest the vertex on the
                  template (geodesic along mesh edges where connected, else 3x Euclidean), w = 1/(d + 1 cm)^2, R_j the
                  particle's local rotation (weighted Kabsch on its 8 nearest particles, first frame -> now). The
                  rotation term carries a folded-over flap's offsets over with it (a plain displacement average would
                  leave them unflipped). NaN particles are skipped (the next-nearest finite ones are used, up to 4k
                  candidates); a vertex with none is NaN. Interpolation error from TRUE particle positions on the 10
                  VR-Folding T-shirt runs: 0.5-1.2 cm mean over all vertices (docs/TASK_OUTPUTS.md).
rasterise         top-down rasterisation on a `cell` grid (default 1 cm): each face is split into m x m sub-triangles
                  (sub-triangle <= half a cell, m <= 12) whose centroids mark the cells it covers, giving (cell, face)
                  pairs and the face plane's height at the cell centre (clamped to the face's z range).
coverage          covered cells now / covered cells of the flat template (FlingBot's normalised coverage, Ha & Song
                  CoRL 2021: top-down area over flat area).
layer_map         per cell the number of distinct fabric thicknesses stacked there. method "template" (default): faces
                  over a cell belong to the same thickness when their FIRST-FRAME centroids are within `link` (2.5 cm) -
                  this does not need the estimate's heights to separate layers, and the two walls of a garment (front /
                  back panel, ~1 cm apart on the template) count as ONE thickness, so a flat shirt is 1 everywhere and a
                  half fold 2. method "z": distinct sheets = height gaps > `gap` (3 mm) at the cell, all walls counted.
flatness          sd of the top-surface height over covered cells (cm), plus its 95th-5th percentile range.
fold_line         faces whose normal flipped relative to the template (|n_z| > 0.5 then and > 0.3 now) form the flap; the
                  crease is the set of mesh edges between flipped and unflipped faces, the fold axis its principal line.
                  Angle is to the garment's current body (collar-hem) axis: 0 = fold along the body axis, 90 = across.
iou_with_target   top-down IoU with a target shape after the best rigid 2-D alignment (rotation grid + FFT translation),
                  as Cloth Funnels (Canberk et al. ICRA 2023) / UniFolding (Xue et al. CoRL 2023) score folds.
tshirt_predicates probabilities from the keypoint Gaussians (Monte Carlo, 200 samples): sleeve_tucked_under (sleeve end
                  below another part of the garment at its xy), sleeve_folded_in (sleeve end on top of the torso
                  region), folded_in_half (geometric: >= 60% of the covered area has >= 2 thicknesses and coverage in
                  0.35-0.70; its probability = share of keypoint-consistent rigid jitters of the flap, see the code).
"""
import numpy as np
from scipy import sparse, ndimage
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree

CELL = 0.01           # m, grid cell
LINK = 0.025          # m, template distance under which two faces over a cell are the same thickness
GAP = 0.003           # m, height gap separating sheets (method "z") / "below another layer"


# ---------------------------------------------------------------------------------------------- template deformation
class TemplateDeformer:
    """Places all template vertices (or a subset) from the tracked particles. Build once per template."""

    def __init__(self, V, F, pidx, k=6, k_rot=8, geo_limit=0.3, vids=None):
        V = np.asarray(V, np.float64); self.V, self.F, self.pidx = V, np.asarray(F), np.asarray(pidx)
        self.P0 = V[self.pidx]
        vids = np.arange(len(V)) if vids is None else np.asarray(vids)
        self.vids = vids
        e = np.vstack([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]])
        w = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1) + 1e-9
        G = sparse.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(V), len(V))).tocsr()
        geo = dijkstra(G, directed=False, indices=self.pidx, limit=geo_limit)[:, vids].T     # (n, N) inf beyond limit
        A = V[vids]; euc = np.sqrt(np.clip((A ** 2).sum(1)[:, None] + (self.P0 ** 2).sum(1)[None] - 2 * A @ self.P0.T, 0, None))
        D = np.where(np.isfinite(geo), geo, 3 * euc)                       # other panel / far: penalised Euclidean
        self.k = k = min(k, len(self.pidx))
        self.nb = np.argsort(D, 1)[:, :min(4 * k, len(self.pidx))]        # (n, 4k) candidates; the k nearest FINITE used
        self.w = 1.0 / (np.take_along_axis(D, self.nb, 1) + 0.01) ** 2
        self.off = V[vids][:, None] - self.P0[self.nb]                     # (n, 4k, 3) offsets on the template
        self.rnb = cKDTree(self.P0).query(self.P0, min(k_rot, len(self.pidx)))[1]     # (N, kr) incl. itself

    def rotations(self, pos):
        """Per-particle rotation first frame -> now: weighted Kabsch over its neighbours (NaN-safe). (N,3,3)."""
        A = self.P0[self.rnb]; B = pos[self.rnb]                           # (N, kr, 3)
        ok = np.isfinite(B).all(2)
        w = ok / np.maximum(ok.sum(1, keepdims=True), 1)
        B = np.nan_to_num(B)
        ca = (w[..., None] * A).sum(1, keepdims=True); cb = (w[..., None] * B).sum(1, keepdims=True)
        H = np.einsum("nk,nki,nkj->nij", w, A - ca, B - cb)
        U, _, Vt = np.linalg.svd(H)
        d = np.sign(np.linalg.det(np.einsum("nji,nkj->nik", Vt, U)))      # det(V U^T)
        D = np.ones((len(H), 3)); D[:, 2] = np.where(d == 0, 1, d)
        R = np.einsum("nji,nj,nkj->nik", Vt, D, U)                         # V diag U^T
        R[ok.sum(1) < 3] = np.eye(3)
        return R

    def __call__(self, pos, return_parts=False):
        """pos (N,3) particle positions now (NaN = unknown) -> (n,3) vertex positions (NaN where no finite particle)."""
        pos = np.asarray(pos, np.float64)
        R = self.rotations(pos)
        pred = pos[self.nb] + np.einsum("nkij,nkj->nki", R[self.nb], self.off)          # (n, k, 3)
        fin = np.isfinite(pred).all(2)
        w = self.w * (fin & (np.cumsum(fin, 1) <= self.k))                 # k nearest particles that are estimated
        s = w.sum(1, keepdims=True)
        wn = np.where(s > 0, w / np.where(s > 0, s, 1), np.nan)
        out = (wn[..., None] * np.nan_to_num(pred)).sum(1)
        out[s[:, 0] == 0] = np.nan
        return (out, pred, wn) if return_parts else out


def deform_template(V, F, pidx, pos_t, pos0=None, k=6):
    """All template vertices at time t from the particles (see TemplateDeformer). pos0 defaults to V[pidx]."""
    d = TemplateDeformer(V if pos0 is None else _with(V, pidx, pos0), F, pidx, k=k)
    return d(pos_t)


def _with(V, pidx, pos0):
    V = np.array(V, np.float64); V[pidx] = pos0
    return V


# -------------------------------------------------------------------------------------------------- rasterisation
class Grid:
    def __init__(self, lo, shape, cell=CELL):
        self.lo, self.shape, self.cell = np.asarray(lo, np.float64), tuple(int(s) for s in shape), float(cell)

    @classmethod
    def around(cls, *pts, cell=CELL, margin=0.05):
        P = np.vstack([p[:, :2] for p in pts]); P = P[np.isfinite(P).all(1)]
        lo, hi = P.min(0) - margin, P.max(0) + margin
        return cls(lo, np.ceil((hi - lo) / cell).astype(int)[::-1], cell)          # shape (H=y, W=x)

    def centre(self, c):
        iy, ix = np.divmod(c, self.shape[1])
        return np.c_[self.lo[0] + (ix + 0.5) * self.cell, self.lo[1] + (iy + 0.5) * self.cell]

    def index(self, xy):
        ix = np.floor((xy[..., 0] - self.lo[0]) / self.cell).astype(np.int64)
        iy = np.floor((xy[..., 1] - self.lo[1]) / self.cell).astype(np.int64)
        ok = (ix >= 0) & (iy >= 0) & (ix < self.shape[1]) & (iy < self.shape[0])
        return np.where(ok, iy * self.shape[1] + ix, -1)


def _cell_face(Vd, F, grid, faces=None, nmax=12):
    """Rasterise; returns (c, f, z): grid cell ids, face ids (into F), face height at the cell centre."""
    F = np.asarray(F)
    fid = np.arange(len(F)) if faces is None else (np.flatnonzero(faces) if np.asarray(faces).dtype == bool
                                                   else np.asarray(faces))
    T = Vd[F[fid]]
    ok = np.isfinite(T).all((1, 2)); T, fid = T[ok], fid[ok]
    if not len(fid):
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    ext = np.linalg.norm(T[:, [1, 2, 0], :2] - T[:, :, :2], axis=2).max(1)
    n = np.clip(np.ceil(ext / (0.5 * grid.cell)), 1, nmax).astype(int)
    C, Fi = [], []
    for m in np.unique(n):                         # centroids of the m x m sub-triangles (interior: no edge bleed)
        i, j = np.meshgrid(np.arange(m), np.arange(m))
        up, dn = i + j <= m - 1, i + j <= m - 2
        a = np.r_[i[up] + 1 / 3, i[dn] + 2 / 3]; b = np.r_[j[up] + 1 / 3, j[dn] + 2 / 3]
        B = np.c_[a, b, m - a - b] / m
        sel = n == m
        S = np.einsum("sk,fkd->fsd", B, T[sel][:, :, :2])
        C.append(grid.index(S).ravel()); Fi.append(np.repeat(fid[sel], len(B)))
    C, Fi = np.concatenate(C), np.concatenate(Fi)
    M = len(F) + 1; m = C >= 0
    c, f = np.divmod(np.unique(C[m] * M + Fi[m]), M)
    # face-plane height at the cell centre: barycentric coordinates in xy, clamped to the face's z range
    P = Vd[F[f]]; q = grid.centre(c)
    a, b, d = P[:, 0, :2], P[:, 1, :2], P[:, 2, :2]
    det = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (d[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    good = np.abs(det) > 1e-10; dd = np.where(good, det, 1)
    l1 = ((q[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (d[:, 0] - a[:, 0]) * (q[:, 1] - a[:, 1])) / dd
    l2 = ((b[:, 0] - a[:, 0]) * (q[:, 1] - a[:, 1]) - (q[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])) / dd
    z = P[:, 0, 2] + l1 * (P[:, 1, 2] - P[:, 0, 2]) + l2 * (P[:, 2, 2] - P[:, 0, 2])
    z = np.where(good, z, P[:, :, 2].mean(1))
    z = np.clip(z, P[:, :, 2].min(1), P[:, :, 2].max(1))
    return c, f, z


def _cell_max(c, z, ncell):
    top = np.full(ncell, -np.inf); np.maximum.at(top, c, z)
    return top


# ----------------------------------------------------------------------------------------------------------- metrics
def covered_mask(Vd, F, grid):
    c, _, _ = _cell_face(Vd, F, grid)
    m = np.zeros(grid.shape[0] * grid.shape[1], bool); m[c] = True
    return m.reshape(grid.shape)


def coverage(Vd, F, flat_area=None, V0=None, cell=CELL):
    """Normalised coverage: top-down area of the (deformed) mesh / flat area. flat_area (m^2) or the template V0's
    own top-down area. Returns (ratio, area_m2)."""
    g = Grid.around(Vd, cell=cell)
    a = covered_mask(Vd, F, g).sum() * cell ** 2
    if flat_area is None:
        flat_area = covered_mask(V0, F, Grid.around(V0, cell=cell)).sum() * cell ** 2
    return float(a / flat_area), float(a)


def layer_map(Vd, F, V0, grid=None, method="template", link=LINK, gap=GAP, cell=CELL):
    """Per-cell number of stacked fabric thicknesses (see module doc). Returns dict(grid, layers (H,W) int,
    top_z (H,W) m (NaN = empty), top_face (H,W) (-1 = empty))."""
    grid = grid or Grid.around(Vd, cell=cell)
    c, f, z = _cell_face(Vd, F, grid)
    ncell = grid.shape[0] * grid.shape[1]
    o = np.lexsort((z, c)); c, f, z = c[o], f[o], z[o]
    E = len(c)
    if method == "z":
        new = np.r_[True, (c[1:] != c[:-1]) | (z[1:] - z[:-1] > gap)]
        lab = np.cumsum(new) - 1
    else:                                       # template-distance clustering of the faces over each cell
        cen0 = V0[F[f]].mean(1)
        starts = np.r_[0, np.flatnonzero(c[1:] != c[:-1]) + 1]; cnt = np.diff(np.r_[starts, E])
        pos = np.arange(E) - np.repeat(starts, cnt)
        later = np.repeat(cnt, cnt) - pos - 1
        i = np.repeat(np.arange(E), later)
        j = i + 1 + (np.arange(len(i)) - np.repeat(np.cumsum(later) - later, later))
        link_ok = np.linalg.norm(cen0[i] - cen0[j], axis=1) < link
        G = sparse.coo_matrix((np.ones(link_ok.sum()), (i[link_ok], j[link_ok])), shape=(E, E))
        lab = connected_components(G, directed=False)[1]
    L = np.zeros(ncell, int)
    if E:
        u = np.unique(c * (lab.max() + 1) + lab) // (lab.max() + 1)
        np.add.at(L, u, 1)
    top = _cell_max(c, z, ncell); tf = np.full(ncell, -1)
    if E:
        last = np.r_[c[1:] != c[:-1], True]; tf[c[last]] = f[last]            # sorted by z within cell: last = top
    top[~np.isfinite(top)] = np.nan
    return dict(grid=grid, layers=L.reshape(grid.shape), top_z=top.reshape(grid.shape), top_face=tf.reshape(grid.shape),
                entries=(c, f, z))


def layer_stats(lm):
    L = lm["layers"]; cov = L > 0; n = max(int(cov.sum()), 1)
    return dict(max_layers=int(L.max()), area_m2=float(cov.sum() * lm["grid"].cell ** 2),
                frac1=float((L == 1).sum() / n), frac2=float((L == 2).sum() / n), frac3plus=float((L >= 3).sum() / n))


def flatness(lm):
    z = lm["top_z"][np.isfinite(lm["top_z"])] * 100
    if not len(z):
        return dict(height_sd_cm=float("nan"), height_range_cm=float("nan"))
    return dict(height_sd_cm=float(z.std()), height_range_cm=float(np.percentile(z, 95) - np.percentile(z, 5)),
                height_mean_cm=float(z.mean()))


def face_normals(Vd, F):
    T = Vd[F]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def rigid2d(A, B, w=None):
    """Best rotation R (2x2) and translation t with R A + t ~ B (weighted Kabsch in 2-D, no reflection)."""
    ok = np.isfinite(A).all(1) & np.isfinite(B).all(1)
    A, B = A[ok], B[ok]; w = np.ones(len(A)) if w is None else np.asarray(w)[ok]
    w = w / w.sum(); ca, cb = w @ A, w @ B
    H = ((A - ca) * w[:, None]).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H); d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R = Vt.T @ np.diag([1, d]) @ U.T
    return R, cb - R @ ca


def fold_line(Vd, F, V0, body_axis0=None, min_flip=0.05):
    """Fold axis from the flipped (folded-over) faces. body_axis0: (2,) collar->hem direction on the template (from
    tasks.keypoints.tshirt_frame); default the template's principal axis. Returns dict or None if < min_flip flipped."""
    n0, n1 = face_normals(V0, F), face_normals(Vd, F)
    ok = (np.abs(n0[:, 2]) > 0.5) & (np.abs(n1[:, 2]) > 0.3) & np.isfinite(n1).all(1)
    flip = ok & (n0[:, 2] * n1[:, 2] < 0)
    share = float(flip.sum() / max(ok.sum(), 1))
    res = dict(flipped_share=share)
    if share < min_flip:
        return dict(res, folded=False)
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); fe = np.tile(np.arange(len(F)), 3)
    key = np.sort(E, 1); kk = key[:, 0] * len(Vd) + key[:, 1]
    o = np.argsort(kk); kk, fe, key = kk[o], fe[o], key[o]
    pair = np.flatnonzero(kk[1:] == kk[:-1])                         # interior edges: faces fe[p], fe[p+1]
    a, b = fe[pair], fe[pair + 1]
    cr = ok[a] & ok[b] & (flip[a] != flip[b])
    if cr.sum() < 3:
        return dict(res, folded=False)
    M = Vd[key[pair[cr]]].mean(1)[:, :2]
    c = M.mean(0); U = np.linalg.svd(M - c, full_matrices=False)[2]; d = U[0]
    rms_off = float(np.sqrt(((M - c) @ U[1]) ** 2).mean())
    # current body axis: template axis rotated by the rigid fit of the unflipped part (it stays where it lay)
    base = np.zeros(len(Vd), bool); base[F[ok & ~flip].ravel()] = True
    if body_axis0 is None:
        P = V0[:, :2] - V0[:, :2].mean(0); body_axis0 = np.linalg.svd(P, full_matrices=False)[2][0]
    R, _ = rigid2d(V0[base, :2], Vd[base, :2])
    ax = R @ np.asarray(body_axis0, float)
    ang = float(np.degrees(np.arccos(min(1.0, abs(float(d @ ax) / np.linalg.norm(ax))))))
    return dict(res, folded=True, point=c.tolist(), direction=d.tolist(), angle_to_body_axis_deg=ang,
                crease_edges=int(cr.sum()), crease_rms_cm=rms_off * 100)


def iou_with_target(Vd, F, Vt, Ft=None, cell=CELL, n_rot=72):
    """Top-down IoU between the mesh (Vd, F) and a target mesh (Vt, Ft; default same faces) after the best rigid 2-D
    alignment (rotations every 360/n_rot deg about the centroid, translation by FFT cross-correlation).
    Returns (iou, angle_deg, shift_m)."""
    Ft = F if Ft is None else Ft
    ct = np.nanmean(Vt[:, :2], 0); cs = np.nanmean(Vd[:, :2], 0)
    r = max(np.nanmax(np.linalg.norm(Vt[:, :2] - ct, axis=1)), np.nanmax(np.linalg.norm(Vd[:, :2] - cs, axis=1))) + 0.05
    n = int(2 ** np.ceil(np.log2(2 * r / cell)))
    g = Grid(np.array([-n / 2 * cell] * 2), (n, n), cell)
    Vt0 = Vt.copy(); Vt0[:, :2] -= ct
    T = covered_mask(Vt0, Ft, g).astype(np.float64); FT = np.fft.rfft2(T); nt = T.sum()
    best = (-1.0, 0.0, (0, 0))
    for a in np.arange(n_rot) * 2 * np.pi / n_rot:
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        S = Vd.copy(); S[:, :2] = (Vd[:, :2] - cs) @ R.T
        M = covered_mask(S, F, g).astype(np.float64)
        X = np.fft.irfft2(np.conj(np.fft.rfft2(M)) * FT, s=(n, n))     # overlap for every cyclic shift of M
        k = int(X.argmax()); inter = X.flat[k]
        iou = inter / (nt + M.sum() - inter)
        if iou > best[0]:
            dy, dx = np.unravel_index(k, X.shape)
            best = (float(iou), float(np.degrees(a)), ((dx + n // 2) % n - n // 2, (dy + n // 2) % n - n // 2))
    return best[0], best[1], [best[2][0] * cell, best[2][1] * cell]


# ------------------------------------------------------------------------------------------------ T-shirt predicates
PAIRS = {"lateral": (("left_hem_corner", "right_hem_corner"), ("left_shoulder", "right_shoulder")),
         "vertical": (("left_hem_corner", "left_shoulder"), ("right_hem_corner", "right_shoulder"))}


def tshirt_predicates(Vd, F, V0, kps, frame, lm=None, n=200, exclude=0.12, pair_frac=0.2, seed=0):
    """Probabilities of T-shirt states from the keypoint Gaussians (Monte Carlo, n samples each).
    Vd (V,3) deformed template now; V0 template; kps: KeypointTracker output (name -> position, covariance, vid);
    frame: tasks.keypoints.tshirt_frame(V0, F); lm: layer_map(Vd, F, V0) (computed if None).
      <side>_sleeve_tucked_under  sleeve end > 3 mm below a part of the garment farther than `exclude` (template) from it
      <side>_sleeve_folded_in     sleeve end over the torso (template |u| inside the armpits) and on top of it
      folded_in_half              lateral (left onto right) or vertical (hem onto shoulders) keypoint pairs all within
                                  pair_frac x torso width in xy; _lateral / _vertical given too.
    Surfaces are compared over the 3x3 cells (+-1 cm) around each sample, so a keypoint on the outline still counts.
    The probabilities carry the keypoints' uncertainty only, not that of the surface they are compared with."""
    rng = np.random.default_rng(seed)
    lm = lm or layer_map(Vd, F, V0)
    g = lm["grid"]; c, f, z = lm["entries"]; ncell = g.shape[0] * g.shape[1]
    cen0 = V0[F[f]].mean(1)[:, :2]
    ua = lambda p: (p[..., :2] - frame["centre"]) @ frame["u"]
    lo, hi = sorted([ua(V0[kps["left_armpit"]["vid"]]), ua(V0[kps["right_armpit"]["vid"]])])
    torso = (ua(cen0) > lo) & (ua(cen0) < hi)
    near = lambda m: ndimage.maximum_filter(m.reshape(g.shape), size=3, mode="constant", cval=-np.inf).ravel()
    torso_top = near(_cell_max(c[torso], z[torso], ncell))       # 3x3 cells: a keypoint on the outline still counts
    samp = {}
    for k, d in kps.items():
        C = d["covariance"]; mu = d["position"]
        if not (np.isfinite(mu).all() and np.isfinite(C).all()):
            samp[k] = None; continue
        L = np.linalg.cholesky(C + 1e-10 * np.eye(3))
        samp[k] = mu + rng.standard_normal((n, 3)) @ L.T
    P = {}
    for side in ("left", "right"):
        s = samp.get(f"{side}_sleeve_end")
        if s is None:
            P[f"{side}_sleeve_tucked_under"] = P[f"{side}_sleeve_folded_in"] = None; continue
        far = np.linalg.norm(cen0 - V0[kps[f"{side}_sleeve_end"]["vid"], :2], axis=1) > exclude
        other = near(_cell_max(c[far], z[far], ncell))
        ci = g.index(s); okc = ci >= 0
        zo = np.where(okc, other[np.maximum(ci, 0)], -np.inf); zt = np.where(okc, torso_top[np.maximum(ci, 0)], -np.inf)
        P[f"{side}_sleeve_tucked_under"] = float(np.mean(s[:, 2] < zo - GAP))
        P[f"{side}_sleeve_folded_in"] = float(np.mean(np.isfinite(zt) & (s[:, 2] >= zt - GAP)))
    w = 2 * frame["half"][0] * pair_frac
    for kind, pairs in PAIRS.items():
        if any(samp.get(a) is None or samp.get(b) is None for a, b in pairs):
            P[f"folded_in_half_{kind}"] = None; continue
        P[f"folded_in_half_{kind}"] = np.all([np.linalg.norm(samp[a][:, :2] - samp[b][:, :2], axis=1) < w
                                              for a, b in pairs], 0)
    ok = [v for k, v in P.items() if k.startswith("folded_in_half_") and v is not None]
    P["folded_in_half"] = float(np.mean(np.any(ok, 0))) if ok else None
    for kind in PAIRS:
        if P[f"folded_in_half_{kind}"] is not None:
            P[f"folded_in_half_{kind}"] = float(np.mean(P[f"folded_in_half_{kind}"]))
    return P
