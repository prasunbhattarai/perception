"""10 Dec 2026: improve the vision hand tracker (studies/hand_tracker.py) on VALIDATION garments only (official_val20);
the official test is run once afterwards with the chosen variant.

Diagnosis of v1 on official_val20: big errors (> 5 cm) are mostly HEIGHT (median 7 of 10 cm), not close hands; 7% of
hand-frames missed. Variants (all use only RGB + depth, never the true hands):
  min_px / min_pts : blob thresholds (v1 150 / 50)
  z_mode           : 'arm'   = deepest arm pixel + 0.5 sp (v1)
                     'cloth' = highest cloth (smallest depth) in a ring r_in..r_out sp around the fitted arm axis
                     'max'   = the deeper (larger z) of the two candidates' ... no: 'min' = the higher of arm/cloth
                     'cloth_q' = 10th percentile of cloth depth in the ring (robust to stray points)
  smooth           : temporal median of the last 3 estimates per hand slot (0/1)
Score: per-frame hand count correct, position error (cm) median / mean / p90 / p99, identity flips between frames.
Usage: python -I studies/hand_tracker_tune.py   (writes studies/results/hand_tracker_tune.json)
"""
import itertools, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import official_bench as OB
import hand_tracker as HT

ROOT = OB.ROOT; SPLIT = "official_val20"


def arm_points(rgb, depth, f, size, min_px):
    m = HT.skin_mask(rgb) & np.isfinite(depth)
    if m.sum() < min_px:
        return None, None
    v, u = np.nonzero(m); z = depth[v, u]
    P = np.c_[(u + 0.5 - size / 2) * z / f, (v + 0.5 - size / 2) * z / f, z]
    cl = np.isfinite(depth) & ~m
    vc, uc = np.nonzero(cl); zc = depth[vc, uc]
    C = np.c_[(uc + 0.5 - size / 2) * zc / f, (vc + 0.5 - size / 2) * zc / f, zc]
    return P, C


def robust_axis(Q, R=HT.ARM_R, tol=0.3, it=3):
    """Arm axis (x, y) of a vertical cylinder of known radius from its visible wall points. The camera (on the z axis)
    sees the half of the wall facing it, so the axis lies on the FAR side of the points: start there (or at the mean if
    the camera looks down inside the tube), fit with all points, then keep inliers (|dist - R| < tol) and refit."""
    from scipy.optimize import least_squares
    m = Q[:, :2].mean(0); r = np.linalg.norm(m)
    c = m + R * m / r if r > R else m
    keep = np.ones(len(Q), bool)
    for _ in range(it):
        c = least_squares(lambda cc: np.linalg.norm(Q[keep, :2] - cc, axis=1) - R, c).x
        keep = np.abs(np.linalg.norm(Q[:, :2] - c, axis=1) - R) < tol
        if keep.sum() < 8:
            return None, None
    return c, Q[keep]


def hands_from(P, C, min_pts, z_mode, r_in=1.3, r_out=2.6):
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    import scipy.sparse as sps
    if P is None:
        return []
    if len(P) > 4000:
        P = P[np.random.default_rng(0).choice(len(P), 4000, replace=False)]
    pairs = cKDTree(P[:, :2]).query_pairs(1.0, output_type="ndarray")
    A = sps.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P)))
    n, lab = connected_components(A, directed=False)
    ct = cKDTree(C[:, :2]) if len(C) else None
    out = []
    for k in range(n):
        Q = P[lab == k]
        if len(Q) < min_pts:
            continue
        deep = None
        if z_mode == "robust":                                 # v2 fit: all wall points (vertical tube), start on the far
            cxy, Q = robust_axis(Q)                             # side from the camera axis, inliers only
            if Q is None:
                continue
            z_arm = np.percentile(Q[:, 2], 98) + 0.5
        else:
            deep = Q[Q[:, 2] >= Q[:, 2].max() - 1.0]
            cxy = HT.fit_circle_fixed_r(deep[:, :2]) if len(deep) >= 5 else deep[:, :2].mean(0)
            z_arm = Q[:, 2].max() + 0.5
        z_cl = np.nan
        if ct is not None:
            idx = ct.query_ball_point(cxy, r_out)
            if idx:
                R = C[idx]; d = np.linalg.norm(R[:, :2] - cxy, axis=1); R = R[d >= r_in]
                if len(R) >= 5:
                    z_cl = R[:, 2].min() if z_mode == "cloth" else np.percentile(R[:, 2], 10)
        if z_mode in ("arm", "robust", "gate") or not np.isfinite(z_cl):
            z = z_arm
        elif z_mode in ("cloth", "cloth_q"):
            z = z_cl
        else:                                                   # 'min': the higher point (smaller z) of the two
            z = min(z_arm, z_cl)
        if z_mode == "gate" and (z < Z_MIN or len(deep) < 5):   # v2: an arm whose deepest point is far above the
            continue                                            # table is cut off (covered by the other arm): not a hand
        out.append(np.array([cxy[0], cxy[1], z]))
    out.sort(key=lambda h: -h[2])
    return out[:2]


Z_MIN = 15.0                                                   # sp; the table is at 30, hands observed at 17-29


def track(frames_hands, smooth, hold=0):
    T = len(frames_hands); g = np.full((T, 2, 3), np.nan); fl = np.zeros((T, 2), bool); prev = [None, None]; hist = [[], []]; miss = [0, 0]
    for k, hs in enumerate(frames_hands):
        slots = [None, None]
        for h in hs:
            d = [np.linalg.norm(h[:2] - p[:2]) if p is not None else 1e9 for p in prev]
            free = [i for i in (0, 1) if slots[i] is None]
            i = min(free, key=lambda i: d[i]) if any(d[i] < 1e9 for i in free) else free[0]
            slots[i] = h
        for i in (0, 1):
            if slots[i] is not None:
                hist[i] = (hist[i] + [slots[i]])[-3:] if fl[k - 1, i] or k == 0 else [slots[i]]
                g[k, i] = np.median(hist[i], 0) if smooth and len(hist[i]) == 3 else slots[i]
                fl[k, i] = True; prev[i] = slots[i]
            elif hold and fl[k - 1, i] and k > 0 and miss[i] < hold:   # grasping hand hidden this frame: hold it
                g[k, i] = g[k - 1, i]; fl[k, i] = True; miss[i] += 1
            else:
                hist[i] = []
            if slots[i] is not None:
                miss[i] = 0
    return g, fl


def score(z, e, g, fl):
    L = int(z["length"][e]); s = float(z["spacing"][e]) * 100; tg, tf = z["gpos"][e, :L], z["gflag"][e, :L]
    err, ok, flips, last = [], [], 0, None
    for k in range(L):
        T_ = [i for i in (0, 1) if tf[k, i]]; E_ = [i for i in (0, 1) if fl[k, i]]
        ok.append(len(T_) == len(E_))
        if T_ and E_:
            best = min(itertools.permutations(E_, min(len(E_), len(T_))),
                       key=lambda p: sum(np.linalg.norm(tg[k, a] - g[k, b]) for a, b in zip(T_, p)))
            err += [np.linalg.norm(tg[k, a] - g[k, b]) * s for a, b in zip(T_, best)]
            if len(T_) == 2 and len(best) == 2:
                cur = tuple(best)
                flips += int(last is not None and cur != last); last = cur
        else:
            last = None
    return err, ok, flips


VARIANTS_ALL = {
    "v1": dict(min_px=150, min_pts=50, z_mode="arm", smooth=0),
    "px40": dict(min_px=40, min_pts=15, z_mode="arm", smooth=0),
    "cloth": dict(min_px=40, min_pts=15, z_mode="cloth", smooth=0),
    "cloth_q": dict(min_px=40, min_pts=15, z_mode="cloth_q", smooth=0),
    "minz": dict(min_px=40, min_pts=15, z_mode="min", smooth=0),
    "minz_s": dict(min_px=40, min_pts=15, z_mode="min", smooth=1),
    "cloth_s": dict(min_px=40, min_pts=15, z_mode="cloth", smooth=1),
    "robust": dict(min_px=40, min_pts=15, z_mode="robust", smooth=0),
    "robust150": dict(min_px=150, min_pts=50, z_mode="robust", smooth=0),
    "gate": dict(min_px=150, min_pts=50, z_mode="gate", smooth=0),
    "gate_hold3": dict(min_px=150, min_pts=50, z_mode="gate", smooth=0, hold=3),
    "gate_hold1": dict(min_px=150, min_pts=50, z_mode="gate", smooth=0, hold=1),
}
VARIANTS = {k: VARIANTS_ALL[k] for k in os.environ.get("HT_VARIANTS", ",".join(VARIANTS_ALL)).split(",")}


def main():
    from step2_render import render_video, FOCAL, SIZE
    z = np.load(os.path.join(OB.VR, f"{SPLIT}.npz")); names = [str(n) for n in z["names"]]
    acc = {k: dict(err=[], ok=[], flips=0) for k in VARIANTS}
    for e, nm in enumerate(names):
        t1 = time.time(); v = render_video(nm, "pattern"); st = v["stored"]; size = v["rgb"].shape[1]; f = FOCAL * size / SIZE
        pts = {}
        for mp in sorted({c["min_px"] for c in VARIANTS.values()}):
            pts[mp] = [arm_points(v["rgb"][st[k]], v["depth"][st[k]], f, size, mp) for k in range(len(st))]
        for tag, c in VARIANTS.items():
            fh = [hands_from(P, C, c["min_pts"], c["z_mode"]) for P, C in pts[c["min_px"]]]
            g, fl = track(fh, c["smooth"], c.get("hold", 0)); er, ok, fp = score(z, e, g, fl)
            acc[tag]["err"] += er; acc[tag]["ok"] += ok; acc[tag]["flips"] += fp
        print(f"{e + 1}/{len(names)} {nm} ({time.time() - t1:.0f}s)", flush=True)
        del v, pts
    out = {}
    for tag, a in acc.items():
        er = np.array(a["err"])
        out[tag] = dict(count_ok=float(np.mean(a["ok"])), median=float(np.median(er)), mean=float(er.mean()),
                        p90=float(np.percentile(er, 90)), p99=float(np.percentile(er, 99)), share_over5=float((er > 5).mean()),
                        identity_flips=a["flips"], n=len(er))
        o = out[tag]
        print(f"{tag:8s}: count ok {o['count_ok']:.1%} | error median {o['median']:.2f} mean {o['mean']:.2f} p90 {o['p90']:.2f} "
              f"p99 {o['p99']:.2f} cm | >5 cm {o['share_over5']:.1%} | identity flips {o['identity_flips']}", flush=True)
    fn = os.path.join(ROOT, "studies", "results", "hand_tracker_tune.json"); prev = json.load(open(fn)) if os.path.exists(fn) else {}; prev.update(out); json.dump(prev, open(fn, "w"), indent=1)


if __name__ == "__main__":
    main()
