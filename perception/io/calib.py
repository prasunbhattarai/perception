"""Camera -> table calibration from a ChArUco board lying flat on the table (OpenCV >= 4.7 object API).

Table frame produced (what the SDK expects): metres, origin at the board centre (or its top-left chessboard corner,
origin="corner"), x along the board's square rows (left -> right as printed), y toward the printed top edge,
z UP out of the table toward the camera; the table surface (= board surface) is z = 0.
OpenCV's board frame is x right, y DOWN the printed page, z INTO the table, so table = Rx(180 deg) * board (+ shift).

    spec = BoardSpec(squares=(7, 5), square_m=0.030, marker_m=0.022)
    generate_board_image("board.png", spec)                # print at 100 % scale; measure a square, fix square_m
    cal = calibrate_table(rgb, K, spec, depth=depth)       # dict: W2C, rms_px, n_corners, plane_rms_mm, ...
    save_calibration("calib.json", cal); cal = load_calibration("calib.json")

Depth refinement (depth given, refine=True): a plane is fitted (robust SVD) to the depth points inside the board; the
board pose is then tilted / shifted so the table plane matches the DEPTH plane (rotation about the board centre, the
in-plane yaw and position from PnP are kept). The SDK compares the depth map to z = 0, so the depth camera's own
plane is the one that has to sit at z = 0; the PnP-only pose is kept in the result as W2C_pnp. Reported:
plane_rms_mm (flatness / depth noise on the board), plane_angle_deg (PnP vs depth normal) and plane_offset_mm (PnP
board centre to the depth plane): large values mean a bad depth-colour alignment, wrong depth scale or a wrong
square size.
"""
import datetime, json
from dataclasses import dataclass, asdict
import numpy as np

R_BT = np.diag([1.0, -1.0, -1.0])           # table axes expressed in the OpenCV board frame (rotation 180 deg about x)


@dataclass
class BoardSpec:
    squares: tuple = (7, 5)                  # squares along x (columns), y (rows)
    square_m: float = 0.030                  # chessboard square side, metres (MEASURE the print)
    marker_m: float = 0.022                  # ArUco marker side, metres
    dictionary: str = "DICT_5X5_100"
    legacy: bool = False                     # OpenCV < 4.6 boards (setLegacyPattern) - only for old prints

    def board(self):
        import cv2
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        b = cv2.aruco.CharucoBoard(tuple(int(x) for x in self.squares), float(self.square_m), float(self.marker_m), d)
        if self.legacy:
            b.setLegacyPattern(True)
        return b

    @property
    def size_m(self):
        return self.squares[0] * self.square_m, self.squares[1] * self.square_m

    @staticmethod
    def parse(squares="7x5", square_mm=30.0, marker_mm=None, dictionary="DICT_5X5_100"):
        sx, sy = (int(x) for x in str(squares).lower().split("x"))
        marker_mm = float(marker_mm) if marker_mm else 0.73 * float(square_mm)
        return BoardSpec((sx, sy), float(square_mm) / 1000, marker_mm / 1000, dictionary)


def generate_board_image(path, spec=None, dpi=300, margin_mm=10.0):
    """Write a printable board PNG with its DPI set, so printing at 100 % ('actual size') gives square_m squares.
    A label under the board states the spec. Returns the image (H, W) uint8."""
    import cv2
    spec = spec or BoardSpec()
    ppm = dpi / 0.0254                                                  # pixels per metre on paper
    bw, bh = (int(round(s * ppm)) for s in spec.size_m); m = int(round(margin_mm / 1000 * ppm))
    img = np.full((bh + 2 * m + int(0.4 * m) + 40, bw + 2 * m), 255, np.uint8)
    img[m:m + bh, m:m + bw] = spec.board().generateImage((bw, bh), marginSize=0, borderBits=1)
    txt = (f"ChArUco {spec.squares[0]}x{spec.squares[1]}  square {spec.square_m * 1000:.1f} mm  marker "
           f"{spec.marker_m * 1000:.1f} mm  {spec.dictionary}  print at 100% ({dpi} dpi), measure a square")
    cv2.putText(img, txt, (m, m + bh + int(0.4 * m) + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * dpi / 150, 0, max(1, dpi // 150))
    try:                                                                # PNG with physical DPI so printers scale right
        from PIL import Image
        Image.fromarray(img).save(path, dpi=(dpi, dpi))
    except ImportError:
        cv2.imwrite(path, img)
    return img


def _Kmat(K):
    fx, fy, cu, cv = K
    return np.array([[fx, 0, cu], [0, fy, cv], [0, 0, 1.0]])


def detect(rgb, spec):
    """ChArUco corners: (obj (n,3) board metres, img (n,2) pixels, ids (n,)) or None when < 6 corners."""
    import cv2
    gray = rgb if rgb.ndim == 2 else cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    b = spec.board()
    cc, ci, _, _ = cv2.aruco.CharucoDetector(b).detectBoard(gray)
    if ci is None or len(ci) < 6:
        return None
    obj, img = b.matchImagePoints(cc, ci)
    return obj.reshape(-1, 3).astype(np.float64), img.reshape(-1, 2).astype(np.float64), ci.ravel()


def _table_from_board(spec, origin):
    """4x4 board -> table: p_table = R_BT^T (p_board - o)."""
    sx, sy = spec.size_m
    o = np.array([sx / 2, sy / 2, 0.0]) if origin == "center" else np.array([spec.square_m, spec.square_m, 0.0])
    T = np.eye(4); T[:3, :3] = R_BT.T; T[:3, 3] = -R_BT.T @ o
    return T


def _rot_a_to_b(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b); v = np.cross(a, b); c = float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def fit_plane(P, iters=3):
    """Robust plane fit: (unit normal n, offset d with n.x = d, inlier rms metres, inlier mask)."""
    keep = np.ones(len(P), bool)
    for _ in range(iters):
        c = P[keep].mean(0); _, _, Vt = np.linalg.svd(P[keep] - c, full_matrices=False); n = Vt[2]
        r = (P - c) @ n; mad = np.median(np.abs(r[keep] - np.median(r[keep]))) * 1.4826 + 1e-5
        keep = np.abs(r) < 3 * mad
    c = P[keep].mean(0); _, _, Vt = np.linalg.svd(P[keep] - c, full_matrices=False); n = Vt[2]
    return n, float(n @ c), float(np.sqrt(np.mean(((P[keep] - c) @ n) ** 2))), keep


def board_depth_points(depth, K, W2C, spec, origin="center", shrink=0.85):
    """Camera-frame points of the depth map inside the board outline (shrunk about its centre to skip the edge)."""
    import cv2
    T_tb = _table_from_board(spec, origin)
    sx, sy = spec.size_m; ctr = np.array([sx / 2, sy / 2])
    quad = np.array([[0, 0], [sx, 0], [sx, sy], [0, sy]]); quad = ctr + (quad - ctr) * shrink
    C = (W2C @ T_tb @ np.c_[quad, np.zeros(4), np.ones(4)].T).T[:, :3]
    fx, fy, cu, cv = K
    uv = np.c_[fx * C[:, 0] / C[:, 2] + cu, fy * C[:, 1] / C[:, 2] + cv]
    m = np.zeros(depth.shape, np.uint8); cv2.fillConvexPoly(m, np.round(uv).astype(np.int32), 1)
    v, u = np.nonzero(m.astype(bool) & np.isfinite(depth) & (depth > 0))
    z = depth[v, u].astype(np.float64)
    return np.c_[(u - cu) / fx * z, (v - cv) / fy * z, z]


def calibrate_table(rgb, K, spec=None, depth=None, origin="center", dist=None, refine=True):
    """W2C (table -> camera) from one image of the board lying on the table. Returns a dict (see save_calibration);
    raises RuntimeError when the board is not found. rgb: (H,W,3) RGB or gray; depth: (H,W) metres aligned to rgb."""
    import cv2
    spec = spec or BoardSpec()
    det = detect(rgb, spec)
    if det is None:
        raise RuntimeError("ChArUco board not found (need >= 6 corners): check lighting, focus, board spec / dictionary")
    obj, img, ids = det
    Km = _Kmat(K); dc = np.zeros(5) if dist is None else np.asarray(dist, float)
    ok, rv, tv = cv2.solvePnP(obj, img, Km, dc, flags=cv2.SOLVEPNP_IPPE)              # planar target, then refine
    if not ok:
        raise RuntimeError("solvePnP failed")
    rv, tv = cv2.solvePnPRefineLM(obj, img, Km, dc, rv, tv)
    proj, _ = cv2.projectPoints(obj, rv, tv, Km, dc)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, 1))))
    T_cb = np.eye(4); T_cb[:3, :3] = cv2.Rodrigues(rv)[0]; T_cb[:3, 3] = tv.ravel()
    W2C = T_cb @ np.linalg.inv(_table_from_board(spec, origin))
    if W2C[:3, 2] @ W2C[:3, 3] > 0:                                    # z-up must point toward the camera
        raise RuntimeError("board seen from behind (z points away from the camera): check the board / image")
    out = dict(K=[float(x) for x in K], W2C=W2C.tolist(), W2C_pnp=W2C.tolist(), origin=origin, board=asdict(spec),
               rms_px=rms, n_corners=int(len(ids)), n_corners_total=int((spec.squares[0] - 1) * (spec.squares[1] - 1)),
               width=int(rgb.shape[1]), height=int(rgb.shape[0]), method="pnp",
               camera_height_m=float(-(W2C[:3, :3].T @ W2C[:3, 3])[2]), date=datetime.datetime.now().isoformat(timespec="seconds"))
    if depth is not None:
        P = board_depth_points(depth, K, W2C, spec, origin)
        if len(P) < 100:
            out["depth_warning"] = f"only {len(P)} valid depth points on the board: depth refinement skipped"
        else:
            n, d, prms, keep = fit_plane(P)
            if n @ np.array([0, 0, 1.0]) > 0:                          # orient toward the camera (camera at origin)
                n, d = -n, -d
            nz = W2C[:3, 2]; c = W2C[:3, 3]                            # PnP table normal and origin, camera frame
            out.update(plane_rms_mm=prms * 1000, plane_inliers=float(keep.mean()), n_depth_points=int(len(P)),
                       plane_angle_deg=float(np.degrees(np.arccos(np.clip(n @ nz, -1, 1)))),
                       plane_offset_mm=float((n @ c - d) * 1000))
            if refine:
                R = _rot_a_to_b(nz, n) @ W2C[:3, :3]; c2 = c - (n @ c - d) * n
                W2 = np.eye(4); W2[:3, :3] = R; W2[:3, 3] = c2
                out.update(W2C=W2.tolist(), method="pnp+depth-plane",
                           camera_height_m=float(-(R.T @ c2)[2]))
    return out


def calibrate_from_source(source, spec=None, n=15, origin="center", refine=True):
    """Calibrate from an open FrameSource: n frames, median depth (less noise), last colour frame. Adds
    pnp_spread_mm: spread of the per-frame PnP board positions (large = board detection unstable)."""
    spec = spec or BoardSpec(); rgbs, deps, pos = [], [], []
    for k, f in enumerate(source):
        rgbs.append(f.rgb); deps.append(f.depth)
        try:
            pos.append(np.array(calibrate_table(f.rgb, f.K, spec, origin=origin)["W2C"])[:3, 3])
        except RuntimeError:
            pass
        if k + 1 >= n:
            break
    if not pos:
        raise RuntimeError(f"board not found in any of {len(rgbs)} frames")
    D = np.stack(deps).astype(np.float32); D[~(np.isfinite(D) & (D > 0))] = np.nan
    with np.errstate(all="ignore"):
        dm = np.nanmedian(D, 0)
    out = calibrate_table(rgbs[-1], source.K, spec, depth=np.nan_to_num(dm, nan=0.0), origin=origin, refine=refine)
    out.update(n_frames=len(rgbs), n_frames_detected=len(pos), pnp_spread_mm=float(np.linalg.norm(np.std(pos, 0)) * 1000))
    return out


def save_calibration(path, cal):
    json.dump({"format": "perception-calibration/1", **cal}, open(path, "w", encoding="utf-8"), indent=1)


def load_calibration(path):
    """dict with K (tuple), W2C (4x4 array) and the stored report fields."""
    c = json.load(open(path, encoding="utf-8"))
    c["K"] = tuple(float(x) for x in c["K"]); c["W2C"] = np.array(c["W2C"], float)
    return c


def summary(cal):
    s = [f"corners {cal['n_corners']}/{cal['n_corners_total']}, reprojection RMS {cal['rms_px']:.2f} px, "
         f"camera {cal['camera_height_m'] * 100:.1f} cm above the table, method {cal['method']}"]
    if "plane_rms_mm" in cal:
        s.append(f"depth plane: residual {cal['plane_rms_mm']:.2f} mm, angle to board {cal['plane_angle_deg']:.2f} deg, "
                 f"offset {cal['plane_offset_mm']:.1f} mm")
    if "pnp_spread_mm" in cal:
        s.append(f"{cal['n_frames_detected']}/{cal['n_frames']} frames detected, PnP spread {cal['pnp_spread_mm']:.2f} mm")
    if "depth_warning" in cal:
        s.append("warning: " + cal["depth_warning"])
    warn = []
    if cal["rms_px"] > 1.0:
        warn.append("reprojection RMS > 1 px (blur, wrong K, or the board is not flat)")
    if cal.get("plane_angle_deg", 0) > 2:
        warn.append("depth plane tilted > 2 deg from the board (depth/colour misalignment or wrong square size)")
    if abs(cal.get("plane_offset_mm", 0)) > 10:
        warn.append("depth plane > 1 cm from the board (wrong square size / depth scale?)")
    return "\n".join(s + ["WARNING: " + w for w in warn])
