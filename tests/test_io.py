"""perception.io tests (no pytest needed): python -m tests.test_io

1. ChArUco table calibration on a synthetic image rendered under a known camera pose (PnP and PnP + depth plane)
2. FolderSource / RecordingSource round trips; open_source dispatch
3. record() from a RecordingSource -> a recording that recording.check() accepts (given template and flat template)
4. flat_template_from_mask: area of a rectangle under an oblique camera; register_template: known rotation + shift
"""
import os, shutil, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import cv2
from perception.testbench import recording as rec
from perception.io import calib as C, sources as S, template as TP
from perception.io.record import record

FAILS = []
K = (900.0, 900.0, 640.0, 360.0); WH = (1280, 720)


def expect(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def look_at(cam, target=(0, 0, 0)):
    """W2C (table -> camera) for a camera at `cam` looking at `target` (x right, y down, z forward)."""
    cam = np.asarray(cam, float); f = np.asarray(target, float) - cam; f /= np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1.0]); x /= np.linalg.norm(x); y = np.cross(f, x)
    W = np.eye(4); W[:3, :3] = np.stack([x, y, f]); W[:3, 3] = -W[:3, :3] @ cam
    return W


def plane_depth(W2C, z=0.0, Kc=K, wh=WH, raised=None):
    """depth map of the plane z (plus a raised table-xy box (x0,y0,x1,y1,h) if given) seen by the camera."""
    W, H = wh; v, u = np.mgrid[0:H, 0:W]
    o, d = TP._rays(u.ravel(), v.ravel(), Kc, W2C)
    s = (z - o[2]) / d[:, 2]; P = o + d * s[:, None]
    if raised is not None:
        x0, y0, x1, y1, h = raised
        s2 = (h - o[2]) / d[:, 2]; P2 = o + d * s2[:, None]
        hit = (P2[:, 0] > x0) & (P2[:, 0] < x1) & (P2[:, 1] > y0) & (P2[:, 1] < y1); P[hit] = P2[hit]
    Cc = P @ W2C[:3, :3].T + W2C[:3, 3]
    return Cc[:, 2].reshape(H, W).astype(np.float32)


def render_board(spec, W2C, origin="center", pps=80):
    b = spec.board(); sx, sy = spec.squares
    img = b.generateImage((sx * pps, sy * pps), marginSize=0, borderBits=1)
    a = spec.square_m / pps
    A = np.array([[a, 0, 0.5 * a], [0, a, 0.5 * a], [0, 0, 1]])        # board pixel -> board metres (pixel centres)
    T_cb = W2C @ C._table_from_board(spec, origin)
    Hm = C._Kmat(K) @ np.c_[T_cb[:3, 0], T_cb[:3, 1], T_cb[:3, 3]] @ A
    out = cv2.warpPerspective(img, Hm, WH, flags=cv2.INTER_AREA, borderValue=170)
    out = cv2.GaussianBlur(out, (3, 3), 0.6)
    out = np.clip(out + np.random.default_rng(0).normal(0, 2, out.shape), 0, 255).astype(np.uint8)
    return np.repeat(out[..., None], 3, 2)


def pose_err(Wa, Wb):
    Ca, Cb = -Wa[:3, :3].T @ Wa[:3, 3], -Wb[:3, :3].T @ Wb[:3, 3]      # camera centres in the table frame
    Rr = Wa[:3, :3] @ Wb[:3, :3].T
    return np.linalg.norm(Ca - Cb) * 1000, np.degrees(np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1)))


def test_calib():
    spec = C.BoardSpec((10, 7), 0.040, 0.030)
    for i, cam in enumerate([(0.05, -0.35, 0.55), (-0.2, -0.25, 0.7), (0.0, -0.05, 0.6)]):
        Wt = look_at(cam, (0.02, 0.01, 0))
        img = render_board(spec, Wt)
        dep = plane_depth(Wt) + np.random.default_rng(i).normal(0, 0.001, (WH[1], WH[0])).astype(np.float32)
        cal = C.calibrate_table(img, K, spec, depth=dep)
        ep, ap = pose_err(np.array(cal["W2C_pnp"]), Wt); ed, ad = pose_err(np.array(cal["W2C"]), Wt)
        expect(ep < 2 and ap < 0.5, f"calib pose {i} PnP only: {ep:.2f} mm, {ap:.3f} deg "
               f"({cal['n_corners']} corners, rms {cal['rms_px']:.2f} px)")
        expect(ed < 2 and ad < 0.5, f"calib pose {i} PnP + depth plane: {ed:.2f} mm, {ad:.3f} deg "
               f"(plane rms {cal['plane_rms_mm']:.2f} mm, angle {cal['plane_angle_deg']:.3f} deg)")
    # corner origin, save / load, board image
    Wt = look_at((0.05, -0.35, 0.55)); img = render_board(spec, Wt, origin="corner")
    cal = C.calibrate_table(img, K, spec, origin="corner")
    e, a = pose_err(np.array(cal["W2C"]), Wt)
    expect(e < 2 and a < 0.5, f"calib corner origin: {e:.2f} mm, {a:.3f} deg")
    d = tempfile.mkdtemp()
    try:
        C.save_calibration(os.path.join(d, "c.json"), cal); c2 = C.load_calibration(os.path.join(d, "c.json"))
        expect(np.allclose(c2["W2C"], cal["W2C"]) and c2["K"] == K, "calibration save / load")
        bi = C.generate_board_image(os.path.join(d, "b.png"), spec, dpi=200)
        ppm = 200 / 0.0254; det = C.detect(cv2.imread(os.path.join(d, "b.png"), cv2.IMREAD_GRAYSCALE), spec)
        expect(det is not None and len(det[2]) == 54 and abs(bi.shape[1] - (0.4 + 0.02) * ppm) < 3,
               f"board image detectable ({0 if det is None else len(det[2])}/54 corners), physical width right")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    expect(_raises(lambda: C.calibrate_table(np.full((480, 640, 3), 128, np.uint8), K, spec)), "no board -> error")


def _raises(f):
    try:
        f(); return False
    except Exception:                                                  # noqa: BLE001
        return True


def synthetic_recording(path, T=6, raised=(-0.15, -0.1, 0.15, 0.1, 0.006)):
    """small recording: tilted camera, a raised flat 'garment' box on the table, one gripper closing at frame 3."""
    Kc = (300.0, 300.0, 160.0, 120.0); wh = (320, 240); W2C = look_at((0.0, -0.45, 0.6))
    dep = plane_depth(W2C, Kc=Kc, wh=wh, raised=raised)
    g = np.linspace(-0.12, 0.12, 16); X, Y = np.meshgrid(g, g * 0.6)
    V = np.c_[X.ravel(), Y.ravel(), np.full(X.size, 0.003)]
    F = []
    for i in range(15):
        for j in range(15):
            a = i * 16 + j; F += [[a, a + 1, a + 16], [a + 1, a + 17, a + 16]]
    rgb = np.random.default_rng(0).integers(0, 255, (T, wh[1], wh[0], 3), dtype=np.uint8)
    gp = np.full((T, 1, 3), np.nan, np.float32); gc = np.zeros((T, 1), bool); gc[3:, 0] = True; gp[3:, 0] = V[0]
    rec.save(path, dict(name="syn", object_type="tshirt", fps=10.0,
                        camera=dict(K=list(Kc), W2C=W2C.tolist(), width=wh[0], height=wh[1]), source="test"),
             V, np.array(F), dict(rgb=rgb, depth=np.repeat(dep[None], T, 0), gripper_pos=gp, gripper_closed=gc))
    return Kc, W2C


def test_sources_and_record():
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, "rec"); Kc, W2C = synthetic_recording(p)
        expect(not rec.check(p)[0], f"synthetic recording valid ({rec.check(p)[0]})")
        with S.open_source(p) as src:
            fr = list(src)
            expect(isinstance(src, S.RecordingSource) and isinstance(src, S.FrameSource) and len(fr) == 6
                   and src.size == (320, 240) and fr[3].grippers[0][1] and fr[0].depth.dtype == np.float32,
                   "RecordingSource: 6 frames, size, grippers, FrameSource protocol")
        f = os.path.join(d, "folder"); S.write_folder(f, fr, Kc, fps=10.0, W2C=W2C)
        with S.open_source(f) as src:
            fr2 = list(src)
            ok = all(np.array_equal(a.rgb, b.rgb) and np.nanmax(np.abs(a.depth - b.depth)) <= 0.00051 for a, b in zip(fr, fr2))
            expect(isinstance(src, S.FolderSource) and len(fr2) == 6 and ok and src.K == Kc and np.allclose(src.W2C, W2C),
                   "FolderSource round trip (rgb exact, depth within 0.5 mm as 16-bit mm PNG)")
        f2 = os.path.join(d, "folder_npy"); S.write_folder(f2, fr, Kc, depth_png=False)
        with S.FolderSource(f2) as src:
            expect(all(np.array_equal(a.depth, b.depth) for a, b in zip(fr, src)), "FolderSource .npy depth exact")
        expect(_raises(lambda: S.open_source("nonsense")), "open_source rejects unknown spec")
        # record from the recording, with its template
        r = rec.load(p); o1 = os.path.join(d, "out1")
        with S.RecordingSource(p) as src:
            record(src, o1, template=(r.V, r.F), verbose=False)
        P, W = rec.check(o1); r1 = rec.load(o1)
        expect(not P and r1.T == 6 and abs(r1.meta["fps"] - 10) < 1e-6 and r1.streams["gripper_closed"][3:].all()
               and np.allclose(r1.W2C, W2C), f"record() from RecordingSource passes check (problems {P})")
        # record with a flat template from the depth mask (the raised 30 x 20 cm box) and a calibration dict
        o2 = os.path.join(d, "out2")
        with S.RecordingSource(p) as src:
            record(src, o2, frames=4, flat_template=True, calib=dict(K=Kc, W2C=W2C), verbose=False)
        P, W = rec.check(o2); r2 = rec.load(o2); A = TP.mesh_area(r2.V, r2.F)
        expect(not P and r2.T == 4 and len(r2.V) >= 600 and abs(A / 0.06 - 1) < 0.05 and np.isnan(r2.streams["gripper_pos"][0]).all(),
               f"record() flat template: {len(r2.V)} verts, area {A * 1e4:.0f} cm^2 (true 600), check problems {P}")
        # record from a folder source needs a calibration
        with S.FolderSource(f2) as src:
            expect(_raises(lambda: record(src, os.path.join(d, "out3"), template=(r.V, r.F), verbose=False)),
                   "record() without calibration -> error")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def poly_mesh(inside, lo, hi, h=0.01, z=0.003):
    """grid mesh of the region inside(x, y) (vectorised), h spacing."""
    from scipy.spatial import Delaunay
    X, Y = np.meshgrid(np.arange(lo[0], hi[0] + 1e-9, h), np.arange(lo[1], hi[1] + 1e-9, h))
    P = np.c_[X.ravel(), Y.ravel()]; P = P[inside(P[:, 0], P[:, 1])]
    T = Delaunay(P).simplices; c = P[T].mean(1); T = T[inside(c[:, 0], c[:, 1])]
    e = np.linalg.norm(P[T] - P[np.roll(T, 1, 1)], axis=2).max(1); T = T[e < 1.5 * h]
    return np.c_[P, np.full(len(P), z)], T


def test_template():
    W2C = look_at((0.1, -0.5, 0.6)); H, W = WH[1], WH[0]
    # rectangle 40 x 30 cm -> area 0.12 m^2
    V, F = np.array([[-0.2, -0.15, 0.003], [0.2, -0.15, 0.003], [0.2, 0.15, 0.003], [-0.2, 0.15, 0.003]]), np.array([[0, 1, 2], [0, 2, 3]])
    m = TP.render_mask(V, F, K, W2C, H, W)
    Vt, Ft = TP.flat_template_from_mask(m, None, K, W2C, z=0.003)
    A = TP.mesh_area(Vt, Ft); a = Vt[Ft[:, 1], :2] - Vt[Ft[:, 0], :2]; b = Vt[Ft[:, 2], :2] - Vt[Ft[:, 0], :2]
    expect(abs(A / 0.12 - 1) < 0.03 and len(Vt) >= 600 and (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] > 0).all(),
           f"flat template of a 40x30 cm rectangle: area {A * 1e4:.0f} cm^2 (true 1200), {len(Vt)} verts, faces CCW")
    # depth mask: a raised rectangle on the table
    dep = plane_depth(W2C, raised=(-0.2, -0.15, 0.2, 0.15, 0.005))
    md = TP.object_mask_from_depth(dep, K, W2C)
    iou = (md & m).sum() / (md | m).sum()
    expect(iou > 0.97, f"object_mask_from_depth vs true silhouette IoU {iou:.3f}")
    Vd, Fd = TP.flat_template_from_mask(md, dep, K, W2C)
    expect(abs(TP.mesh_area(Vd, Fd) / 0.12 - 1) < 0.03 and 0.001 <= Vd[:, 2].mean() <= 0.01,
           f"flat template from depth mask: area {TP.mesh_area(Vd, Fd) * 1e4:.0f} cm^2, z {Vd[:, 2].mean() * 1000:.1f} mm")
    # register a T-shirt-like (asymmetric T) template under a known rotation / shift
    tee = lambda x, y: ((np.abs(x) < 0.12) & (y > -0.3) & (y < 0.1)) | ((np.abs(x) < 0.28) & (y >= 0.0) & (y < 0.12))
    Vg, Fg = poly_mesh(tee, (-0.3, -0.32), (0.3, 0.14))
    th = np.radians(35); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); t = np.array([0.05, -0.03])
    Vtrue = Vg.copy(); Vtrue[:, :2] = Vg[:, :2] @ R.T + t
    mt = TP.render_mask(Vtrue, Fg, K, W2C, H, W)
    for sc in (False, True):
        Vr, iou = TP.register_template(Vg, Fg, mt, K, W2C, scale=sc)
        err = np.linalg.norm(Vr - Vtrue, axis=1)
        expect(err.max() < 0.01 and err.mean() < 0.005 and iou > 0.95,
               f"register_template (scale={sc}) recovers 35 deg + (5, -3) cm: mean err {err.mean() * 1000:.1f} mm, "
               f"max {err.max() * 1000:.1f} mm, IoU {iou:.3f}")


if __name__ == "__main__":
    test_calib(); test_sources_and_record(); test_template()
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED'}")
    sys.exit(1 if FAILS else 0)
