"""Semantic keypoints on the template, found without labels, and tracked through the SDK's particles (16 Dec 2026).

tshirt_keypoints(V, F)  T-shirt keypoints as template vertex ids, from the top-down outline of the template:
    1. rasterise the outline (cell = sqrt(area)/160); open it with a disk of growing radius until the opened part's
       remainder has two large pieces on opposite sides: those are the sleeves, the opened part is the torso.
    2. lateral axis u = from one sleeve's attachment to the other's; body axis v perpendicular, pointing to the
       collar: the side of the torso centre where the sleeves attach (sleeves join near the top, also when long sleeves
       hang down).
    3. sleeve_end = sleeve pixel farthest from the torso centre; shoulder / armpit = the top-most / bottom-most pixel
       of the sleeve-torso seam (contact band); collar = top-most outline pixel on the centre line; hem_centre the
       bottom-most; hem corners = outline-minus-sleeves pixels extreme in (+-u/half_width - v/half_height).
    4. each 2-D point -> the template vertex nearest in xy among those within 1 cm of the local top surface.
  "left" / "right" = the side at -u / +u seen from above with the collar pointing away from the viewer ("image left");
  front vs back cannot be told from geometry, so this is NOT the wearer's anatomical left.
  If no two sleeves are found (sleeves folded under on the template, sleeveless garments) the frame falls back to
  the outline's principal axes with quality "no_sleeves" (collar / hem direction then arbitrary).
  When the template mesh is a sewn garment with exactly 4 boundary loops (hem, neck, two cuffs - e.g. scanned real
  garments) the cuff / neck / hem loops refine sleeve_end, collar and hem_centre ("topology" in the quality list).
extreme_keypoints(V)    generic fallback for any object: the 4 corners of the top-down oriented bounding box (vertices
  extreme along +-a +-b of the principal axes).
KeypointTracker         a keypoint follows its k template-nearest particles (TemplateDeformer weights: IDW 1/(d+1cm)^2,
  offsets rotated with each particle's local rotation). Covariance (conservative) = sum w_j C_j + sum w_j (x_j - x)
  (x_j - x)^T + s^2 I (the weighted particle covariances, the spread of the particles' predictions, and the
  interpolation error s = 0.63 cm per axis measured from true particle positions). visible = any contributing particle
  observed this frame.
"""
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import chi2

from .metrics import Grid, covered_mask, TemplateDeformer

INTERP_SD = 0.0063    # m per axis: keypoint interpolation error from TRUE particles (rms 1.09 cm 3-D, VR-Folding T-shirts)
TSHIRT = ("collar", "left_shoulder", "right_shoulder", "left_sleeve_end", "right_sleeve_end", "left_armpit",
          "right_armpit", "left_hem_corner", "right_hem_corner", "hem_centre")


def _top_vertex(V, xy, tol=0.01, r=0.03):
    """Template vertex nearest xy among those within tol of the highest vertex within r (top sheet)."""
    d = np.linalg.norm(V[:, :2] - xy, axis=1)
    near = d < max(r, d.min() + 1e-6)
    zt = V[near, 2].max()
    cand = np.flatnonzero(near & (V[:, 2] > zt - tol))
    return int(cand[d[cand].argmin()])


def _boundary_loops(V, F):
    E = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)
    u, c = np.unique(E, axis=0, return_counts=True); B = u[c == 1]
    if not len(B):
        return []
    lab = connected_components(coo_matrix((np.ones(len(B)), (B[:, 0], B[:, 1])), shape=(len(V),) * 2), directed=False)[1]
    out = []
    for k in np.unique(lab[B[:, 0]]):
        m = lab[B[:, 0]] == k
        out.append((float(np.linalg.norm(V[B[m, 0]] - V[B[m, 1]], axis=1).sum()), np.unique(B[m])))
    return sorted(out, key=lambda x: -x[0])


def tshirt_frame(V, F):
    """Body frame of a flat T-shirt template from its top-down outline. Returns dict(centre (2,), u (2,) lateral,
    v (2,) to collar, half (2,) torso half extents, mask/grid/torso/sleeves for the keypoint step, quality)."""
    V = np.asarray(V, np.float64)
    g0 = Grid.around(V, cell=0.01, margin=0.02)
    area = covered_mask(V, F, g0).sum() * 1e-4
    cell = np.sqrt(area) / 160
    grid = Grid.around(V, cell=cell, margin=0.03)
    M = covered_mask(V, F, grid)
    M = ndimage.binary_closing(M, np.ones((3, 3)), iterations=2) | M
    M = ndimage.binary_fill_holes(M)
    yy, xx = np.mgrid[:M.shape[0], :M.shape[1]]
    XY = np.stack([grid.lo[0] + (xx + 0.5) * cell, grid.lo[1] + (yy + 0.5) * cell], -1)
    tot = M.sum(); best = None
    for frac in (0.08, 0.10, 0.12, 0.14, 0.17, 0.20, 0.24):
        R = frac * np.sqrt(tot)                                    # opening with a disk via distance transforms
        E = ndimage.distance_transform_edt(M) > R
        O = (ndimage.distance_transform_edt(~E) <= R) & M if E.any() else E
        lab, n = ndimage.label(O)
        if not n:
            continue
        T = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
        if T.sum() < 0.35 * tot:
            break
        rest, m = ndimage.label(M & ~ndimage.binary_dilation(T, iterations=1))
        sz = np.bincount(rest.ravel())[1:]
        big = np.flatnonzero(sz > 0.03 * tot) + 1
        if len(big) < 2:
            continue
        big = big[np.argsort(-sz[big - 1])][:2]
        c = XY[T].mean(0)
        dirs = [XY[rest == b].mean(0) - c for b in big]
        cosang = dirs[0] @ dirs[1] / (np.linalg.norm(dirs[0]) * np.linalg.norm(dirs[1]))
        if cosang < -0.5:                                          # on opposite sides of the torso
            best = (T, [rest == b for b in big]); break
    q = []
    if best is None:                                               # no sleeves: principal axes of the outline
        T = M; P = XY[M]; c = P.mean(0)
        ax = np.linalg.svd(P - c, full_matrices=False)[2]
        v = ax[0]; u = np.array([v[1], -v[0]]); S = []; q.append("no_sleeves")
    else:
        T, S = best; c = XY[T].mean(0)
        Tg = ndimage.binary_dilation(T, iterations=2)
        att = [XY[s & Tg].mean(0) for s in S]                      # sleeve-torso seams
        u = att[1] - att[0]; u /= np.linalg.norm(u)
        v = np.array([-u[1], u[0]])
        if (np.mean(att, 0) - c) @ v < 0:
            v = -v
        u = np.array([v[1], -v[0]])                                # right-handed (u, v): -u = image left, collar up
        if (att[0] - c) @ u > 0:
            S = S[::-1]
    Pu, Pv = (XY[T] - c) @ u, (XY[T] - c) @ v
    half = np.array([np.abs(Pu).max(), np.abs(Pv).max()])
    return dict(centre=c, u=u, v=v, half=half, grid=grid, mask=M, torso=T, sleeves=S, XY=XY, quality=q)


def tshirt_keypoints(V, F, return_frame=False):
    """dict name -> template vertex id (see module doc). With return_frame also the body frame (tshirt_frame)."""
    V = np.asarray(V, np.float64); F = np.asarray(F)
    fr = tshirt_frame(V, F); c, u, v, XY, M, T = fr["centre"], fr["u"], fr["v"], fr["XY"], fr["mask"], fr["torso"]
    U, W = (XY - c) @ u, (XY - c) @ v
    cell = fr["grid"].cell
    kp2 = {}
    centre_band = M & (np.abs(U) < 3 * cell + 0.01 * fr["half"][0])
    kp2["collar"] = XY[centre_band][W[centre_band].argmax()]
    kp2["hem_centre"] = XY[centre_band][W[centre_band].argmin()]
    body = M & ~np.any(fr["sleeves"], 0) if fr["sleeves"] else M   # outline without the sleeves (sharp corners)
    for side, sg in (("left", -1), ("right", 1)):
        s = (U * sg / fr["half"][0] - W / fr["half"][1])
        kp2[f"{side}_hem_corner"] = XY[body][s[body].argmax()]
    if fr["sleeves"]:
        Tg = ndimage.binary_dilation(T, iterations=2)
        for side, S in zip(("left", "right"), fr["sleeves"]):
            seam = S & Tg
            kp2[f"{side}_sleeve_end"] = XY[S][np.linalg.norm(XY[S] - c, axis=1).argmax()]
            kp2[f"{side}_shoulder"] = XY[seam][W[seam].argmax()]
            kp2[f"{side}_armpit"] = XY[seam][W[seam].argmin()]
    else:                                                          # torso corners stand in (quality "no_sleeves")
        for side, sg in (("left", -1), ("right", 1)):
            s = (U * sg / fr["half"][0] + W / fr["half"][1])
            kp2[f"{side}_shoulder"] = kp2[f"{side}_sleeve_end"] = XY[T][s[T].argmax()]
            kp2[f"{side}_armpit"] = XY[T][(U * sg)[T].argmax()]
    kp = {k: _top_vertex(V, kp2[k]) for k in TSHIRT}
    loops = _boundary_loops(V, F)                                 # sewn garment: hem, neck, 2 cuffs
    if len(loops) == 4 and abs(loops[2][0] - loops[3][0]) < 0.15 * loops[2][0]:
        for name, (_, lv) in (("hem_centre", loops[0]), ("collar", loops[1])):
            p = V[lv, :2]; d = np.abs((p - c) @ u)
            ext = (p - c) @ v
            sel = d < np.percentile(d, 20)
            kp[name] = int(lv[sel][(ext[sel] if name == "collar" else -ext[sel]).argmax()])
        cuffs = [V[l[1]].mean(0) for l in loops[2:4]]
        cuffs = sorted(cuffs, key=lambda p: (p[:2] - c) @ u)
        kp["left_sleeve_end"], kp["right_sleeve_end"] = (_top_vertex(V, p[:2]) for p in cuffs)
        fr["quality"].append("topology")
    return (kp, fr) if return_frame else kp


def extreme_keypoints(V):
    """4 corners of the top-down oriented bounding box: corner_pp / pm / mp / mn (signs along principal axes a, b)."""
    V = np.asarray(V, np.float64); P = V[:, :2] - V[:, :2].mean(0)
    a, b = np.linalg.svd(P, full_matrices=False)[2]
    A, B = P @ a / np.abs(P @ a).max(), P @ b / np.abs(P @ b).max()
    return {f"corner_{'p' if sa > 0 else 'm'}{'p' if sb > 0 else 'm'}": int((sa * A + sb * B).argmax())
            for sa in (1, -1) for sb in (1, -1)}


class KeypointTracker:
    """Per-frame keypoint estimates from a TrackerOutput (or arrays). keypoint_vids: dict name -> template vertex id."""

    def __init__(self, tr_pidx, V, keypoint_vids, F=None, k=4, interp_sd=INTERP_SD):
        self.names = list(keypoint_vids)
        vids = np.array([keypoint_vids[n] for n in self.names])
        V = np.asarray(V, np.float64)
        F = np.zeros((0, 3), int) if F is None else F                 # no faces: Euclidean neighbours (x3) only
        self.D = TemplateDeformer(V, F, tr_pidx, k=k, vids=vids)
        self.vids, self.interp_sd = vids, float(interp_sd)

    def __call__(self, positions, covariance, flags=None, ambiguity=None):
        """positions (N,3), covariance (N,3,3), flags (N,) str or int codes (0 = observed) -> dict name -> dict."""
        x, pred, w = self.D(positions, return_parts=True)
        C = np.asarray(covariance, np.float64)[self.D.nb]               # (n, k, 3, 3)
        okc = np.isfinite(C).all((2, 3)) & np.isfinite(w)
        wc = np.where(okc, np.nan_to_num(w), 0.0); wc /= np.maximum(wc.sum(1, keepdims=True), 1e-12)
        r = np.nan_to_num(pred - x[:, None])
        S = np.einsum("nk,nkij->nij", wc, np.nan_to_num(C)) + np.einsum("nk,nki,nkj->nij", np.nan_to_num(w), r, r) \
            + self.interp_sd ** 2 * np.eye(3)
        obs = None
        if flags is not None:
            fl = np.asarray(flags)
            obs = (fl == "observed") if fl.dtype.kind in "US" else (fl == 0)
        amb = None if ambiguity is None else np.asarray(ambiguity, np.float64)
        out = {}
        for i, n in enumerate(self.names):
            ok = np.isfinite(x[i]).all() and okc[i].any()
            cov = S[i] if ok else np.full((3, 3), np.nan)
            nb = self.D.nb[i][np.isfinite(w[i]) & (np.nan_to_num(w[i]) > 0)]
            a = amb[nb] if amb is not None else np.array([])
            out[n] = dict(vid=int(self.vids[i]), position=x[i], covariance=cov,
                          sigma_cm=float(np.sqrt(max(np.trace(cov), 0) / 3) * 100) if ok else float("nan"),
                          visible=bool(obs[nb].any()) if obs is not None and len(nb) else False,
                          ambiguity=float(np.nanmean(a)) if np.isfinite(a).any() else None)
        return out

    def step(self, out):
        """From a perception.sdk TrackerOutput."""
        return self(out.positions, out.covariance, out.flags, getattr(out, "ambiguity", None))


def inside95(x, mu, cov):
    """True when x lies in the 95% region of N(mu, cov)."""
    r = np.asarray(x) - mu
    return bool(r @ np.linalg.solve(cov + 1e-12 * np.eye(3), r) <= chi2.ppf(0.95, 3))
