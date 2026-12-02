"""Real-data demo, part 1: turn an RGBench real capture (robot folding a real garment, one RealSense D455, coloured
cloth point clouds at ~4 fps) into (a) an RGB + depth video seen from the real camera, (b) a filter episode in the
harness format, and (c) real TAPNext++ observations for the Replay observation model.

Conventions (see rgbench_io.py):
  - Garment mesh (RGBench) placed in the table frame with the simulator's start pose (+0.10, 0, +0.01 m); on the first
    real frame the cloud lies within 0.9 cm (median) / 1.6 cm (p95) of it.
  - 225 tracked particles = farthest-point samples of the mesh (vrf_convert.fps, seed 0), exactly as for VR-Folding.
  - Filter frame = VR convention: units of particle spacing s, top-down: (x - cx)/s, (y - cy)/s, 30 - z/s
    (table at 30, gravity +z).
  - Video: pinhole f = 600 px, 512 x 512, from the REAL camera pose (the point clouds are stored in the camera frame);
    points splatted 2x2 with a z-buffer, small holes inpainted. Background grey (the clouds are segmented).
  - Visible at the first frame: |depth of the particle - observed depth| < 1.5 cm at its pixel.
  - Grippers: end-effector + arm base (0, +-0.25, 0); attached when the opening < 0.01 m.
  - No ground truth exists for hidden parts (single camera): X is known only at the first frame (the registered mesh).
Usage: python -I studies/real/build_rgbench.py <sequence> [<sequence> ...]
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import numpy as np
import cv2
from scipy.spatial import cKDTree
import rgbench_io as io

OUT = os.path.join(ROOT, "studies", "results", "real")
SIZE, FIMG = 512, 600.0
INIT = np.array([0.10, 0.0, 0.01])
GRIP_CLOSED = 0.01
VIS_TOL = 0.015
Z_TABLE = 30.0


def render(P, col, cu, cv):
    """Camera-frame points -> (rgb uint8, depth float32 metres, inf = none, mask)."""
    u = np.round(FIMG * P[:, 0] / P[:, 2] + cu).astype(int); v = np.round(FIMG * P[:, 1] / P[:, 2] + cv).astype(int)
    ok = (P[:, 2] > 0.1) & (u >= 0) & (u < SIZE - 1) & (v >= 0) & (v < SIZE - 1)
    u, v, z, c = u[ok], v[ok], P[ok, 2], col[ok]
    o = np.argsort(-z)                                         # far first; near points overwrite
    rgb = np.full((SIZE, SIZE, 3), 128, np.uint8); dep = np.full((SIZE, SIZE), np.inf, np.float32)
    for du in (0, 1):
        for dv in (0, 1):
            rgb[v[o] + dv, u[o] + du] = c[o]; dep[v[o] + dv, u[o] + du] = z[o]
    mask = np.isfinite(dep)
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    holes = (closed & ~mask).astype(np.uint8)
    if holes.any():
        rgb = cv2.inpaint(rgb, holes, 3, cv2.INPAINT_TELEA)
        d = np.where(mask, dep, 0).astype(np.float32)
        dep = np.where(closed, cv2.inpaint(d, holes, 3, cv2.INPAINT_TELEA), np.inf).astype(np.float32)
    return rgb, dep, closed


def build(seq):
    import vrf_convert as vc
    os.makedirs(OUT, exist_ok=True)
    s = io.sequence(seq); garment = s["garment"]
    T = len(s["files"]); W2C = s["W2C"]
    V, F = io.read_obj(io.mesh_path(garment)); V0 = V + INIT
    pidx = vc.fps(V0, 225)
    sp = float(np.median(cKDTree(V0[pidx]).query(V0[pidx], 2)[0][:, 1]))
    cx, cy = V0[pidx, :2].mean(0)
    to_v = lambda W: np.stack([(W[..., 0] - cx) / sp, (W[..., 1] - cy) / sp, Z_TABLE - W[..., 2] / sp], -1)
    geo = vc.mesh_geodesic(V0, F, pidx) / sp
    # registration check: first real cloud vs the placed mesh
    P0, _ = io.read_pcd(s["files"][0])
    reg = cKDTree(V0).query(io.to_world(P0, W2C))[0]
    cu = SIZE / 2 - FIMG * np.median(P0[:, 0] / P0[:, 2]); cv_ = SIZE / 2 - FIMG * np.median(P0[:, 1] / P0[:, 2])
    rgb, dep, mask = [], [], []
    for f in s["files"]:
        P, c = io.read_pcd(f); a, b, m = render(P, c, cu, cv_); rgb.append(a); dep.append(b); mask.append(m)
    rgb, dep, mask = np.stack(rgb), np.stack(dep), np.stack(mask)
    # particles at the first frame: camera frame, pixel, visibility
    Pc = (np.c_[V0[pidx], np.ones(225)] @ W2C.T)[:, :3]
    uv = np.c_[FIMG * Pc[:, 0] / Pc[:, 2] + cu, FIMG * Pc[:, 1] / Pc[:, 2] + cv_]
    ui = np.round(uv).astype(int); inside = (ui >= 0).all(1) & (ui < SIZE).all(1)
    # visible = top surface of the registered MESH at its pixel (mesh z-buffer from the real camera, as for
    # VR-Folding) and the pixel shows cloth. (A depth test against the cloud does not work: the cloud lies ~2.4 cm
    # behind the mesh and the two flat layers are only ~0.3 cm apart.)
    Mc = (np.c_[V0, np.ones(len(V0))] @ W2C.T)[:, :3]
    a, b, c = Mc[F[:, 0]], Mc[F[:, 1]], Mc[F[:, 2]]
    w = np.linspace(0, 1, 6); wu, wv = np.meshgrid(w, w); keep = (wu + wv) <= 1; wu, wv = wu[keep], wv[keep]
    S = (a[:, None] * (1 - wu - wv)[None, :, None] + b[:, None] * wu[None, :, None] + c[:, None] * wv[None, :, None]).reshape(-1, 3)
    su = np.floor(FIMG * S[:, 0] / S[:, 2] + cu).astype(int); sv = np.floor(FIMG * S[:, 1] / S[:, 2] + cv_).astype(int)
    ok = (su >= 0) & (su < SIZE) & (sv >= 0) & (sv < SIZE)
    zbuf = np.full(SIZE * SIZE, np.inf); np.minimum.at(zbuf, sv[ok] * SIZE + su[ok], S[ok, 2])
    pu = np.floor(uv).astype(int); pin = (pu >= 0).all(1) & (pu < SIZE).all(1)
    zb = np.full(225, -np.inf); zb[pin] = zbuf[pu[pin, 1] * SIZE + pu[pin, 0]]
    vis0 = inside & pin & (Pc[:, 2] <= zb + 0.004)
    vis0[inside] &= mask[0][ui[inside, 1], ui[inside, 0]]
    # grippers
    gpos = np.full((T, 2, 3), np.nan); gflag = np.zeros((T, 2), bool)
    for h, side in enumerate(("left", "right")):
        t, p, g = io.arm(s["dir"], side)
        for k, tk in enumerate(s["times"]):
            j = int(np.argmin(np.abs(t - tk)))
            if g[j] < GRIP_CLOSED:
                gflag[k, h] = True; gpos[k, h] = to_v(p[j])
    X = np.full((T, 225, 3), np.nan); X[0] = to_v(V0[pidx])
    vis = np.zeros((T, 225), bool); vis[0] = vis0
    np.savez_compressed(os.path.join(OUT, f"{seq}_video.npz"), rgb=rgb, depth=dep, mask=mask)
    meta = dict(seq=seq, garment=garment, frames=T, seconds=float(s["times"][-1] - s["times"][0]), spacing_m=sp,
                cx=float(cx), cy=float(cy), cu=float(cu), cv=float(cv_), f=FIMG, size=SIZE, W2C=W2C.tolist(),
                visible_at_start=int(vis0.sum()), pidx=pidx.tolist(),
                reg_cm_median=float(np.median(reg) * 100), reg_cm_p95=float(np.percentile(reg, 95) * 100))
    json.dump(meta, open(os.path.join(OUT, f"{seq}_meta.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(OUT, f"{seq}_episode.npz"), X=X[None].astype(np.float32), vis=vis[None],
                        gpos=gpos[None].astype(np.float32), gflag=gflag[None], geo=geo[None].astype(np.float32),
                        length=np.array([T]), spacing=np.array([1.0]), names=np.array([seq]), uv0=uv)
    print(f"{seq}: {T} frames, spacing {sp * 100:.1f} cm, visible at start {vis0.sum()}/225, "
          f"grasp frames L/R {gflag[:, 0].sum()}/{gflag[:, 1].sum()}, registration {np.median(reg) * 100:.1f} cm "
          f"(p95 {np.percentile(reg, 95) * 100:.1f})", flush=True)
    return meta


def track(seq):
    """TAPNext++ on the real video; replay observation file (filter frame) for perception.filters.observe.Replay."""
    import step2_trackers as S2
    v = np.load(os.path.join(OUT, f"{seq}_video.npz")); e = np.load(os.path.join(OUT, f"{seq}_episode.npz"))
    meta = json.load(open(os.path.join(OUT, f"{seq}_meta.json")))
    nodes = np.flatnonzero(e["vis"][0, 0])
    trk = S2.TAPNextPP()
    t0 = time.time(); xy, vv = trk.track(v["rgb"], e["uv0"][nodes]); sec = time.time() - t0
    W2C = np.array(meta["W2C"]); C2W = np.linalg.inv(W2C)
    sp, cx, cy, f, cu, cv_ = meta["spacing_m"], meta["cx"], meta["cy"], meta["f"], meta["cu"], meta["cv"]
    T = len(xy); P = np.full((T, len(nodes), 3), np.nan)
    for k in range(T):
        u = np.round(xy[k]).astype(int); ok = (u >= 0).all(1) & (u < SIZE).all(1)
        z = np.full(len(nodes), np.inf); z[ok] = v["depth"][k][u[ok, 1], u[ok, 0]]; ok &= np.isfinite(z)
        cam = np.c_[(xy[k, ok, 0] - cu) * z[ok] / f, (xy[k, ok, 1] - cv_) * z[ok] / f, z[ok]]
        W = (np.c_[cam, np.ones(len(cam))] @ C2W.T)[:, :3]
        P[k, ok] = np.stack([(W[:, 0] - cx) / sp, (W[:, 1] - cy) / sp, Z_TABLE - W[:, 2] / sp], -1)
    np.savez_compressed(os.path.join(OUT, f"tapnextpp__{seq}__real__start_obs.npz"), P=P.astype(np.float32),
                        vis=vv & np.isfinite(P[..., 0]), nodes_global=nodes, t0=0, xy=xy.astype(np.float32))
    print(f"{seq}: TAPNext++ {T} frames in {sec:.0f}s; observed share per frame {np.mean(vv):.2f}", flush=True)


if __name__ == "__main__":
    for seq in sys.argv[1:]:
        build(seq); track(seq)
