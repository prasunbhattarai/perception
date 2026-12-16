"""Grasp candidates and per-point risk from one frame of the SDK's estimate (16 Dec 2026).

grasp_candidates ranks the tracked particles (and optionally the semantic keypoints) for a pinch grasp from above:
    score = 1.0 visible + 1.5 top_layer - 0.5 sd_cm - 0.5 ambiguity_cm + preference term
      visible    the particle was observed this frame
      top_layer  nothing of the garment lies > 5 mm above it at its xy (deformed-template top surface); a point under
                 another layer cannot be pinched from above, so it is ranked last whatever its other terms
      sd_cm      1-sd radius sqrt(trace(C)/3) of its covariance (calibrated: the SDK's regions are honest)
      ambiguity  the learned model's layer-ambiguity score (cm; 0 when not given)
      prefer     "visible" (no extra term), "edge" (+1 within 3 cm of the flat template's outline, decaying to 0 at 6 cm:
                 cloth is pinched at an edge), "centre" (+1 far from the outline: lifting from the middle)
  Candidates are at least `min_sep` (5 cm) apart (greedy non-maximum suppression). Each comes with the surface normal
  of the deformed mesh at that vertex (oriented up) and the approach direction (-normal).
point_risk(i) is the per-point summary a planner checks before committing: 1-sd and 95% radius (largest axis),
  flag, ambiguity, top-layer, and `risky` (hidden and sd > 3 cm, or ambiguity > 2 cm, or not on the top layer).
"""
import numpy as np
from scipy import ndimage
from scipy.stats import chi2

from .metrics import Grid, covered_mask, layer_map

FLAGS = ("observed", "predicted", "never_seen", "not_estimated")
RISK_SD_CM, RISK_AMB_CM, TOP_TOL = 3.0, 2.0, 0.005


def _arrays(out):
    """TrackerOutput or dict -> positions, covariance, flags (str), ambiguity (or None)."""
    g = (lambda k: getattr(out, k, None)) if not isinstance(out, dict) else out.get
    fl = np.asarray(g("flags"))
    if fl.dtype.kind not in "US":
        fl = np.array(FLAGS)[fl.astype(int)]
    return np.asarray(g("positions"), np.float64), np.asarray(g("covariance"), np.float64), fl, g("ambiguity")


def vertex_normals(Vd, F):
    T = Vd[F]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])               # area-weighted
    N = np.zeros_like(Vd); n = np.nan_to_num(n)
    for j in range(3):
        np.add.at(N, F[:, j], n)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    return N * np.where(N[:, 2:3] < 0, -1, 1)                                     # up-facing


def edge_distance(V0, F, pts_xy, cell=0.005):
    """Distance (m) of template xy points to the flat template's top-down outline."""
    g = Grid.around(V0, cell=cell)
    M = covered_mask(V0, F, g)
    D = ndimage.distance_transform_edt(M) * cell
    c = g.index(pts_xy)
    return np.where(c >= 0, D.ravel()[np.maximum(c, 0)], 0.0)


def _top(lm, P):
    """True where nothing lies more than TOP_TOL above point(s) P at their cell."""
    c = lm["grid"].index(P[:, :2]); tz = lm["top_z"].ravel()
    t = np.where(c >= 0, tz[np.maximum(c, 0)], np.nan)
    return ~(np.isfinite(t) & (P[:, 2] < t - TOP_TOL))


def point_risk(out, i, lm=None):
    """Risk summary of particle i (see module doc). lm: layer_map of the deformed template (optional)."""
    P, C, fl, amb = _arrays(out)
    c = C[i]
    ok = np.isfinite(c).all() and np.isfinite(P[i]).all()
    sd = float(np.sqrt(max(np.trace(c), 0) / 3) * 100) if ok else float("nan")
    r95 = float(np.sqrt(chi2.ppf(0.95, 3) * max(np.linalg.eigvalsh(c).max(), 0)) * 100) if ok else float("nan")
    a = None if amb is None or not np.isfinite(amb[i]) else float(amb[i] * 100)
    top = bool(_top(lm, P[i:i + 1])[0]) if lm is not None and ok else None
    hidden = fl[i] in ("predicted", "never_seen")
    risky = (not ok) or (hidden and sd > RISK_SD_CM) or (a is not None and a > RISK_AMB_CM) or (top is False)
    return dict(point=int(i), flag=str(fl[i]), sd_cm=sd, radius95_cm=r95, ambiguity_cm=a, top_layer=top, risky=bool(risky))


def grasp_candidates(out, Vd, F, pidx, V0, k=5, prefer="visible", keypoints=None, lm=None, min_sep=0.05):
    """Ranked grasp candidates (see module doc). out: TrackerOutput / dict of arrays; Vd (V,3) deformed template
    (tasks.metrics.deform_template); pidx (N,) particle vertex ids; V0 template; keypoints: KeypointTracker output
    (name -> dict) added to the pool. Returns a list of up to k dicts."""
    P, C, fl, amb = _arrays(out)
    F = np.asarray(F); pidx = np.asarray(pidx)
    lm = lm or layer_map(Vd, F, V0)
    N = vertex_normals(Vd, F)
    names = [None] * len(P); vids = list(pidx); pos = P.copy(); cov = C.copy()
    vis = fl == "observed"; ambc = np.zeros(len(P)) if amb is None else np.nan_to_num(np.asarray(amb, float) * 100)
    if keypoints:
        for n, d in keypoints.items():
            names.append(n); vids.append(d["vid"]); pos = np.vstack([pos, d["position"]])
            cov = np.concatenate([cov, d["covariance"][None]]); vis = np.r_[vis, d["visible"]]
            ambc = np.r_[ambc, (d.get("ambiguity") or 0.0) * 100]
    vids = np.asarray(vids)
    ok = np.isfinite(pos).all(1) & np.isfinite(cov).all((1, 2))
    sd = np.sqrt(np.clip(np.trace(np.nan_to_num(cov), axis1=1, axis2=2), 0, None) / 3) * 100
    top = _top(lm, np.nan_to_num(pos))
    de = edge_distance(V0, F, V0[vids, :2]) * 100
    s = 1.0 * vis + 1.5 * top - 0.5 * sd - 0.5 * ambc - 10.0 * ~top
    if prefer == "edge":
        s += np.clip(2 - de / 3, 0, 1)
    elif prefer == "centre":
        s += np.clip(de / 10, 0, 1)
    s[~ok] = -np.inf
    res = []
    for j in np.argsort(-s):
        if not np.isfinite(s[j]) or len(res) >= k:
            break
        if any(np.linalg.norm(pos[j] - r["position"]) < min_sep for r in res):
            continue
        n = N[vids[j]]
        why = [("visible" if vis[j] else "hidden"), ("top layer" if top[j] else "UNDER another layer"),
               f"sd {sd[j]:.1f} cm", f"{de[j]:.1f} cm from edge"] + ([f"ambiguity {ambc[j]:.1f} cm"] if ambc[j] else [])
        res.append(dict(point=int(j) if j < len(P) else None, keypoint=names[j], vid=int(vids[j]), position=pos[j],
                        normal=n, approach=-n, sigma_cm=float(sd[j]), visible=bool(vis[j]), top_layer=bool(top[j]),
                        edge_cm=float(de[j]), score=float(s[j]), reason=", ".join(why)))
    return res
