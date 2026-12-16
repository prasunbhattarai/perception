"""Shared, dependency-free helpers for the exporters (Rerun, MCAP, LeRobot) and the ROS 2 converters.

Nothing here imports rerun, mcap, lerobot or ROS, so every function is unit-testable on any machine.

Conventions (same as the SDK, perception/sdk/tracker.py):
  positions (N, 3) metres, table frame (z up, table at z = 0), NaN = not estimated
  covariance (N, 3, 3) m^2 (calibrated); flags: "observed" | "predicted" | "never_seen" | "not_estimated"
  saved runs (bench/runs/<name>/estimates.npz) store flags as int codes FLAG below.
"""
import json, os
from dataclasses import dataclass
import numpy as np

FLAG = {"observed": 0, "predicted": 1, "never_seen": 2, "not_estimated": 3}      # = perception.testbench.metrics.FLAG
FLAG_NAMES = {v: k for k, v in FLAG.items()}
CHI2_3_95 = 7.814727903251178        # chi-square 95% quantile, 3 degrees of freedom (scipy.stats.chi2.ppf(0.95, 3))

# RGBA colours per flag code (0-255): observed green, predicted orange, never_seen grey, not_estimated transparent
FLAG_COLORS = np.array([[40, 200, 70, 255], [255, 150, 20, 255], [150, 150, 150, 255], [0, 0, 0, 0]], np.uint8)

# One state point as packed bytes: shared by the MCAP foxglove.PointCloud and the ROS 2 sensor_msgs/PointCloud2.
# sigma_m = 1-sd radius sqrt(trace(C)/3); c?? = covariance entries (m^2); flag = FLAG code; vertex_id = template vertex.
STATE_DTYPE = np.dtype({"names": ["x", "y", "z", "sigma_m", "cxx", "cxy", "cxz", "cyy", "cyz", "czz", "ambiguity",
                                  "vertex_id", "flag"],
                        "formats": ["<f4"] * 11 + ["<u4", "u1"],
                        "offsets": [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48],
                        "itemsize": 52})


@dataclass
class FrameState:
    """Duck-typed stand-in for perception.sdk.TrackerOutput (exporters accept either)."""
    positions: np.ndarray
    covariance: np.ndarray
    flags: np.ndarray
    frame: int
    observed: np.ndarray = None
    ambiguity: np.ndarray = None


def flag_codes(flags):
    """flags as str names (SDK output) or int codes (saved runs) -> (N,) uint8 codes."""
    f = np.asarray(flags)
    if f.dtype.kind in "iub":
        return f.astype(np.uint8)
    return np.array([FLAG[str(x)] for x in f], np.uint8)


def sigma(cov):
    """(..., 3, 3) covariance -> 1-sd radius sqrt(trace / 3) in metres (NaN where the covariance is NaN)."""
    c = np.asarray(cov, np.float64)
    return np.sqrt(np.clip(np.trace(c, axis1=-2, axis2=-1) / 3, 0, None))


def state_records(out, vertex_ids=None):
    """TrackerOutput-like -> structured array (N,) of STATE_DTYPE (little-endian, packed exactly as the point-cloud
    fields declare). Not-estimated points keep NaN coordinates (consumers skip them; ROS is_dense = False)."""
    P = np.asarray(out.positions, np.float64); N = len(P)
    C = np.asarray(out.covariance, np.float64) if out.covariance is not None else np.full((N, 3, 3), np.nan)
    r = np.zeros(N, STATE_DTYPE)
    r["x"], r["y"], r["z"] = P[:, 0], P[:, 1], P[:, 2]
    r["sigma_m"] = sigma(C)
    for name, (i, j) in zip(("cxx", "cxy", "cxz", "cyy", "cyz", "czz"), ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
        r[name] = C[:, i, j]
    amb = getattr(out, "ambiguity", None)
    r["ambiguity"] = np.nan if amb is None else np.asarray(amb, np.float64)
    r["vertex_id"] = np.arange(N) if vertex_ids is None else np.asarray(vertex_ids)
    r["flag"] = flag_codes(out.flags)
    return r


def records_to_state(rec):
    """Inverse of state_records: structured array -> dict(positions (N,3), covariance (N,3,3), flags (N,) uint8, ...)."""
    rec = np.asarray(rec)
    P = np.stack([rec["x"], rec["y"], rec["z"]], 1).astype(np.float64)
    C = np.empty((len(rec), 3, 3))
    for name, (i, j) in zip(("cxx", "cxy", "cxz", "cyy", "cyz", "czz"), ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
        C[:, i, j] = C[:, j, i] = rec[name]
    return dict(positions=P, covariance=C, flags=rec["flag"].copy(), sigma_m=rec["sigma_m"].astype(np.float64),
                ambiguity=rec["ambiguity"].astype(np.float64), vertex_ids=rec["vertex_id"].astype(np.int64))


# ---------------------------------------------------------------------------------------------- uncertainty ellipsoids
def rotation_to_quaternion_xyzw(R):
    """(n, 3, 3) proper rotations -> (n, 4) unit quaternions (x, y, z, w), w >= 0. Shepperd's method (stable)."""
    R = np.asarray(R, np.float64).reshape(-1, 3, 3)
    q = np.empty((len(R), 4))
    tr = np.trace(R, axis1=1, axis2=2)
    d = np.stack([R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]], 1)
    case = np.where(tr > d.max(1), 3, d.argmax(1))
    for c in range(4):
        m = case == c
        if not m.any():
            continue
        Rm = R[m]
        if c == 3:
            s = np.sqrt(1 + tr[m]) * 2
            q[m] = np.stack([(Rm[:, 2, 1] - Rm[:, 1, 2]) / s, (Rm[:, 0, 2] - Rm[:, 2, 0]) / s,
                             (Rm[:, 1, 0] - Rm[:, 0, 1]) / s, 0.25 * s], 1)
        else:
            i, j, k = c, (c + 1) % 3, (c + 2) % 3
            s = np.sqrt(1 + Rm[:, i, i] - Rm[:, j, j] - Rm[:, k, k]) * 2
            qq = np.empty((m.sum(), 4))
            qq[:, i] = 0.25 * s
            qq[:, j] = (Rm[:, j, i] + Rm[:, i, j]) / s
            qq[:, k] = (Rm[:, k, i] + Rm[:, i, k]) / s
            qq[:, 3] = (Rm[:, k, j] - Rm[:, j, k]) / s
            q[m] = qq
    q *= np.where(q[:, 3:4] < 0, -1.0, 1.0)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def quaternion_xyzw_to_rotation(q):
    q = np.asarray(q, np.float64).reshape(-1, 4); x, y, z, w = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], 1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], 1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1)], 1)


def covariance_ellipsoids(cov, chi2q=CHI2_3_95):
    """(n, 3, 3) covariance (m^2) -> half_sizes (n, 3) m and quaternions (n, 4) xyzw of the confidence ellipsoid
    {x : x^T C^-1 x <= chi2q} (default 95% for 3-D). Eigendecomposition C = R diag(l) R^T with R made a proper rotation
    (det +1); half_size_i = sqrt(chi2q * l_i). Reconstruct: C = R diag(half^2 / chi2q) R^T."""
    C = np.asarray(cov, np.float64).reshape(-1, 3, 3)
    C = 0.5 * (C + np.swapaxes(C, 1, 2))
    lam, R = np.linalg.eigh(C)
    R = R.copy()
    R[:, :, 2] *= np.sign(np.linalg.det(R))[:, None]                     # reflection -> rotation
    return np.sqrt(chi2q * np.clip(lam, 0, None)), rotation_to_quaternion_xyzw(R)


def ellipsoid_to_covariance(half_sizes, quats_xyzw, chi2q=CHI2_3_95):
    R = quaternion_xyzw_to_rotation(quats_xyzw)
    lam = np.asarray(half_sizes, np.float64) ** 2 / chi2q
    return np.einsum("nij,nj,nkj->nik", R, lam, R)


# --------------------------------------------------------------------------------------------- deformed template mesh
class MeshDeformer:
    """Moves every template vertex with the particles: vertex_i = V_i + sum_j w_ij (p_j - V[pidx_j]) over the k nearest
    estimated particles on the template (rest shape), inverse-distance weights w ~ 1 / (d + eps). Cheap and smooth; it
    does not know about cloth layers, so a vertex between two layers far from every particle can be pulled wrongly.
    Neighbour sets are cached per set of estimated particles (it rarely changes)."""

    def __init__(self, V, pidx, k=4, eps=1e-4):
        from scipy.spatial import cKDTree
        self.V = np.asarray(V, np.float64); self.pidx = np.asarray(pidx)
        self.k, self.eps, self._cache = int(k), float(eps), {}
        self._tree_cls = cKDTree

    def _weights(self, ok):
        key = ok.tobytes()
        if key not in self._cache:
            rows = np.flatnonzero(ok); k = min(self.k, len(rows))
            d, j = self._tree_cls(self.V[self.pidx[rows]]).query(self.V, k)
            d, j = d.reshape(len(self.V), k), j.reshape(len(self.V), k)
            w = 1.0 / (d + self.eps); w /= w.sum(1, keepdims=True)
            if len(self._cache) > 16:
                self._cache.clear()
            self._cache[key] = (rows[j], w)
        return self._cache[key]

    def __call__(self, positions):
        P = np.asarray(positions, np.float64)
        ok = np.isfinite(P).all(1)
        if not ok.any():
            return self.V.copy()
        J, w = self._weights(ok)
        disp = P - self.V[self.pidx]                                          # (N, 3), finite where ok
        return self.V + np.einsum("vk,vkc->vc", w, disp[J])


# ------------------------------------------------------------------------------------------------------- status
def frame_status(out, risk_sd_cm=3.0, honesty=None, grippers=None):
    """Per-frame summary used by every exporter: counts per flag, hidden share (predicted + never_seen over estimated),
    median / max 1-sd radius of hidden points (cm), honesty (share of re-appearing points inside their 95% region, if
    given: a float or the dict of DeformableTracker.honesty_report()), and alerts (list of str)."""
    f = flag_codes(out.flags); C = np.asarray(out.covariance, np.float64)
    est = f != FLAG["not_estimated"]; hid = (f == FLAG["predicted"]) | (f == FLAG["never_seen"])
    sd = sigma(C) * 100
    hs = sd[hid & np.isfinite(sd)]
    if isinstance(honesty, dict):
        honesty = honesty.get("coverage95_calibrated", honesty.get("coverage95_raw"))
    st = dict(frame=int(out.frame), n_points=int(len(f)), n_estimated=int(est.sum()),
              n_observed=int((f == FLAG["observed"]).sum()), n_predicted=int((f == FLAG["predicted"]).sum()),
              n_never_seen=int((f == FLAG["never_seen"]).sum()),
              hidden_share=float(hid.sum() / max(est.sum(), 1)),
              hidden_sigma_cm_median=float(np.median(hs)) if len(hs) else None,
              hidden_sigma_cm_max=float(hs.max()) if len(hs) else None,
              honesty=None if honesty is None else float(honesty), alerts=[])
    if len(hs) and np.median(hs) > risk_sd_cm:
        st["alerts"].append(f"hidden points uncertain: median 1-sd {np.median(hs):.1f} cm > {risk_sd_cm:.1f} cm")
    if est.sum() and st["n_observed"] == 0 and out.frame > 0:
        st["alerts"].append("no point observed this frame (occlusion or tracking loss): estimate is prediction only")
    if grippers is not None:
        st["grippers"] = [dict(position=None if p is None else [float(x) for x in np.asarray(p).ravel()[:3]],
                               closed=bool(c)) for p, c in grippers]
    return st


def json_clean(x):
    """Recursively replace non-finite floats with None (strict JSON)."""
    if isinstance(x, dict):
        return {k: json_clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ------------------------------------------------------------------------------------------------------- saved runs
@dataclass
class SavedRun:
    path: str
    positions: np.ndarray        # (T, N, 3)
    covariance: np.ndarray       # (T, N, 3, 3)
    flags: np.ndarray            # (T, N) int codes
    vertex_ids: np.ndarray       # (N,) template vertex ids of the particles (= tracker.pidx)
    frame_index: np.ndarray      # (T,) recording frame of each row
    report: dict

    @property
    def T(self):
        return len(self.positions)

    @property
    def fps(self):
        return float(self.report.get("info", {}).get("fps") or 0) or None

    def frame(self, t):
        return FrameState(self.positions[t].astype(np.float64), self.covariance[t].astype(np.float64),
                          self.flags[t], int(self.frame_index[t]), self.flags[t] == FLAG["observed"], None)

    def alerts_by_frame(self):
        """Run-level alerts placed on their frames: risky grasps (from report.json)."""
        A = {}
        for e in self.report.get("scores", {}).get("grasps", {}).get("events", []):
            msg = (f"gripper {e['gripper']} closed near point {e['point']} "
                   f"({'hidden' if e.get('hidden_before') else 'visible'} before, 1-sd {e.get('sd_cm')} cm)")
            if e.get("risky"):
                msg = "RISKY GRASP: " + msg
            A.setdefault(int(e["frame"]), []).append(msg)
        return A


def load_run(run_dir):
    """Read bench/runs/<name>/ (estimates.npz + report.json) into a SavedRun."""
    d = np.load(os.path.join(run_dir, "estimates.npz"))
    rp = os.path.join(run_dir, "report.json")
    report = json.load(open(rp, encoding="utf-8")) if os.path.exists(rp) else {}
    T = len(d["positions"])
    fi = d["frame_index"] if "frame_index" in d else np.arange(T)
    return SavedRun(os.path.abspath(run_dir), d["positions"], d["covariance"], d["flags"].astype(np.int64),
                    d["vertex_ids"], np.asarray(fi, np.int64), report)


def find_recording(run, recording=None):
    """Path of the recording a run was made from: explicit argument, report.json info.recording, or
    bench/recordings/<run name> next to the run folder."""
    if recording:
        return recording
    p = run.report.get("info", {}).get("recording")
    if p and os.path.exists(p):
        return p
    name = run.report.get("info", {}).get("name") or os.path.basename(run.path.rstrip("/\\"))
    guess = os.path.join(os.path.dirname(os.path.dirname(run.path)), "recordings", name)
    return guess if os.path.exists(guess) else None


class _NpzFrames:
    """Frame k of a (T, ...) array inside an .npz, decompressed by streaming (only one frame in memory). Fast for
    increasing k (the exporters' access pattern); going backwards reopens the member."""

    def __init__(self, npz_path, key):
        import zipfile
        self.zf = zipfile.ZipFile(npz_path); self.member = key + ".npy"
        self._open()

    def _open(self):
        self.f = self.zf.open(self.member)
        v = np.lib.format.read_magic(self.f)
        rd = np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0
        self.shape, fortran, self.dtype = rd(self.f)
        if fortran:
            raise ValueError("Fortran-ordered arrays are not supported")
        self.frame_bytes = int(np.prod(self.shape[1:])) * self.dtype.itemsize
        self.next = 0

    def __len__(self):
        return int(self.shape[0])

    def __getitem__(self, k):
        k = int(k)
        if not 0 <= k < self.shape[0]:
            raise IndexError(k)
        if k < self.next:
            self.f.close(); self._open()
        while self.next < k:                                              # skip forward
            self.f.read(self.frame_bytes); self.next += 1
        buf = self.f.read(self.frame_bytes); self.next += 1
        return np.frombuffer(buf, self.dtype).reshape(self.shape[1:])


class LightRecording:
    """What the exporters need from a recording folder, without decompressing streams they do not use
    (perception.testbench.recording.load reads every stream; a real RGBench recording is ~1 GB in memory)."""

    def __init__(self, path, rgb=False, depth=False):
        from perception.testbench.recording import read_obj
        self.path = os.path.abspath(path)
        self.meta = json.load(open(os.path.join(path, "recording.json"), encoding="utf-8"))
        self.V, self.F = read_obj(os.path.join(path, "template.obj"))
        cam = self.meta["camera"]
        self.K = tuple(float(x) for x in cam["K"]); self.W2C = np.array(cam["W2C"], np.float64)
        self.npz = os.path.join(path, "streams.npz")
        with np.load(self.npz) as z:
            self.gripper_pos, self.gripper_closed = z["gripper_pos"], z["gripper_closed"]
        self.rgb = _NpzFrames(self.npz, "rgb") if rgb else None             # rgb[k]: one frame, streamed
        self.depth = _NpzFrames(self.npz, "depth") if depth else None
        if "width" in cam and "height" in cam:
            self.size = (int(cam["width"]), int(cam["height"]))
        else:
            sh = _NpzFrames(self.npz, "depth").shape
            self.size = (int(sh[2]), int(sh[1]))

    @property
    def fps(self):
        return float(self.meta["fps"])

    def grippers(self, k):
        P, C = self.gripper_pos[k], self.gripper_closed[k]
        return [(P[h].astype(np.float64) if C[h] and np.isfinite(P[h]).all() else None, bool(C[h])) for h in range(len(C))]


def project(W2C, K, P):
    """table points (n, 3) -> pixels (n, 2) and camera depth (n,). K = (fx, fy, cu, cv) or 3x3."""
    K = np.asarray(K, np.float64)
    fx, fy, cu, cv = (K[0, 0], K[1, 1], K[0, 2], K[1, 2]) if K.shape == (3, 3) else tuple(K)
    C = (np.c_[P, np.ones(len(P))] @ np.asarray(W2C, np.float64).T)[:, :3]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.c_[fx * C[:, 0] / C[:, 2] + cu, fy * C[:, 1] / C[:, 2] + cv]
    return uv, C[:, 2]


def K_matrix(K):
    K = np.asarray(K, np.float64)
    if K.shape == (3, 3):
        return K
    fx, fy, cu, cv = K
    return np.array([[fx, 0, cu], [0, fy, cv], [0, 0, 1.0]])
