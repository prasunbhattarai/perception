"""Query snapping for filter-placed late queries (15 Dec 2026; follow-up of report section 13.9).

Rule A (studies/wg_fp.py) places a late query at the PREDICTED pixel of the particle's whole-garment estimate; the
estimate is ~0.5 sp off, so the tracker follows a neighbouring cloth point labelled as this particle. A hidden
particle has never been seen, so appearance matching is impossible; snapping is geometric:

  S0  today: the pixel where the estimate projects (ray hit on the depth surface)
  S1  the visible-surface pixel (within a WIN-pixel window) whose 3-D point is nearest to the estimate
  S2  anchored: predict the particle from its GEODESIC neighbours (sewn rest mesh) that are tracker-visible now,
      by a local rigid fit (Kabsch) of their rest offsets to their CURRENT OBSERVED positions (today's tracker),
      then snap that prediction as in S1. Fallback to S1 with < 3 such neighbours.

Births (which particle, which frame) are rule A's, unchanged.
Choice (pre-set, val only): `diag` measures the query error (3-D distance between the snapped query's surface point
and the particle's true position) over rule-A births on official_val20. The method with the lowest MEAN error is
used for arm WGFPS (studies/wg_check.py), which is adopted over WGFPA only at <= 0.97 x val whole-surface, p < 0.05,
and then opened ONCE on the official test.

Usage: python -I studies/wg_snap.py diag
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
DIAG = os.path.join(ROOT, "studies", "results", "wg_snap_diag.json")
WIN, KGEO, GEO_MAX = 12, 8, 3.0          # pixel half-window; geodesic neighbours; max geodesic distance (spacings)


def geo_neighbours(name):
    """(225, KGEO) particle ids of the nearest particles by geodesic distance on the sewn rest mesh (-1 = none)."""
    import e2_completion as E2
    from step2_render import raw_path
    from vrf_convert import fps
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    raw = np.load(raw_path(name)); V = raw["verts"].astype(np.float64); F = raw["faces"].astype(np.int64)
    pidx = fps(V[0], 225); s = np.median(cKDTree(V[0, pidx]).query(V[0, pidx], 2)[0][:, 1])
    G, inv = E2.welded_graph(V[0], F.astype(np.int32))
    D = dijkstra(G, directed=False, indices=inv[pidx])[:, inv[pidx]] / s
    np.fill_diagonal(D, np.inf)
    nb = np.argsort(D, 1)[:, :KGEO]; dd = np.take_along_axis(D, nb, 1)
    return np.where(dd <= GEO_MAX, nb, -1)


def snap_surface(target, uv0, depth_k, size, win=WIN):
    """Pixel within the window around uv0 whose back-projected surface point is nearest to target (3,)."""
    from step2_render import FOCAL
    f = FOCAL * size / 512
    if not np.isfinite(uv0).all():
        return uv0
    cx, cy = int(round(uv0[0])), int(round(uv0[1]))
    x0, x1 = max(cx - win, 0), min(cx + win + 1, size); y0, y1 = max(cy - win, 0), min(cy + win + 1, size)
    if x0 >= x1 or y0 >= y1:
        return uv0
    z = depth_k[y0:y1, x0:x1]
    ys, xs = np.mgrid[y0:y1, x0:x1]
    ok = np.isfinite(z)
    if not ok.any():
        return uv0
    P = np.stack([(xs - size / 2) * z / f, (ys - size / 2) * z / f, z], -1)
    d = np.where(ok, np.linalg.norm(P - target, axis=-1), np.inf)
    j = np.unravel_index(np.argmin(d), d.shape)
    return np.array([xs[j], ys[j]], float)


def anchored(i, R0, nb, t0_vis, OP, OV, k, fallback):
    """Predict particle i at stored frame k from its tracker-visible geodesic neighbours (rigid fit)."""
    from e2_completion import kabsch
    if k >= len(OP):
        return fallback
    pos = -np.ones(len(t0_vis), int); pos[np.flatnonzero(t0_vis)] = np.arange(int(t0_vis.sum()))
    js = [j for j in nb[i] if j >= 0 and t0_vis[j] and OV[k][pos[j]] and np.isfinite(OP[k][pos[j]]).all()]
    if len(js) < 3:
        return fallback
    A = R0[js]; B = OP[k][pos[js]].astype(np.float64)
    R = kabsch(A - A.mean(0), B - B.mean(0))
    return B.mean(0) + R @ (R0[i] - A.mean(0))


def snap_births(kb, uvb, est, t0_vis, depth, stored, size, obs, nb, method):
    """Return new uv for born late particles (method S0 | S1 | S2)."""
    from step2_render import FOCAL
    if method == "S0":
        return uvb
    f = FOCAL * size / 512; OP, OV = obs; R0 = est[min(est)]; uv = uvb.copy()
    for i in np.flatnonzero((kb > 0) & ~t0_vis):
        k = int(kb[i]); C = est[k][i]
        tgt = C if method == "S1" else anchored(i, R0, nb, t0_vis, OP, OV, k, C)
        u0 = f * tgt[:2] / tgt[2] + size / 2
        uv[i] = snap_surface(tgt, u0, depth[stored[k]], size)
    return uv


def cmd_diag():
    import e2_completion as E2, wg_fp as WF, step2_trackers as S2
    from step2_render import render_video
    split = "official_val20"
    names = sorted(os.path.basename(f)[:-4] for f in os.listdir(os.path.join(E2.EST, split)))
    errs = {m: [] for m in ("S0", "S1", "S2")}
    for n, name in enumerate(names):
        t1 = time.time()
        gt = render_video(name, "pattern"); st, size = gt["stored"], gt["rgb"].shape[1]
        est, _ = WF.lbs_track(name, split); obs = WF.base_obs(name); t0v = gt["vis"][0]
        kb, uvb = WF.births(est, t0v, gt["depth"], st, size, "A", obs)
        nb = geo_neighbours(name); ids = np.flatnonzero((kb > 0) & ~t0v)
        line = []
        for m in errs:
            uv = snap_births(kb, uvb, est, t0v, gt["depth"], st, size, obs, nb, m)
            e = []
            for i in ids:
                P = S2.backproject(uv[i][None], gt["depth"][st[kb[i]]], size)[0]
                e.append(np.linalg.norm(P - gt["X"][kb[i], i]) if np.isfinite(P).all() else 5.0)
            errs[m] += e; line.append(f"{m} {np.mean(e):.2f}")
        print(f"{n+1}/{len(names)} {name}: births {len(ids)} | mean query error (sp) " + ", ".join(line)
              + f" ({time.time()-t1:.0f}s)", flush=True)
        del gt
    res = {m: dict(mean=float(np.mean(v)), median=float(np.median(v)), within1=float((np.array(v) < 1).mean()))
           for m, v in errs.items()}
    res["chosen"] = min(("S0", "S1", "S2"), key=lambda m: res[m]["mean"])
    json.dump(res, open(DIAG, "w"), indent=1)
    for m in ("S0", "S1", "S2"):
        print(f"{m}: mean {res[m]['mean']:.2f} sp, median {res[m]['median']:.2f}, within 1 sp {res[m]['within1']:.0%}")
    print("CHOSEN", res["chosen"])


if __name__ == "__main__":
    {"diag": cmd_diag}[sys.argv[1]](*sys.argv[2:])
