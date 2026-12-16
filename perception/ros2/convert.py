"""Pure-Python conversions between the SDK and ROS 2 message contents. No ROS import here, so all of it is
unit-tested without a ROS installation (tests/test_export.py); perception_node.py copies these into real messages.

sensor_msgs/PointField datatypes (NOT the same numbering as foxglove.NumericType):
    INT8=1 UINT8=2 INT16=3 UINT16=4 INT32=5 UINT32=6 FLOAT32=7 FLOAT64=8
"""
import json
import numpy as np

from perception.export.common import (STATE_DTYPE, CHI2_3_95, FLAG, MeshDeformer, covariance_ellipsoids,
                                      flag_codes, frame_status, json_clean, state_records, rotation_to_quaternion_xyzw,
                                      quaternion_xyzw_to_rotation)

INT8, UINT8, INT16, UINT16, INT32, UINT32, FLOAT32, FLOAT64 = 1, 2, 3, 4, 5, 6, 7, 8
_ROS_TYPE = {"i1": INT8, "u1": UINT8, "i2": INT16, "u2": UINT16, "i4": INT32, "u4": UINT32, "f4": FLOAT32, "f8": FLOAT64}
_NP_TYPE = {v: k for k, v in _ROS_TYPE.items()}

# visualization_msgs/Marker constants
SPHERE, TRIANGLE_LIST, ADD, DELETEALL = 2, 11, 0, 3


def pointcloud2_fields(dtype=STATE_DTYPE):
    """[{name, offset, datatype, count}] for sensor_msgs/PointField, matching dtype's byte layout."""
    return [{"name": n, "offset": int(dtype.fields[n][1]), "datatype": _ROS_TYPE[dtype.fields[n][0].str[1:]], "count": 1}
            for n in dtype.names]


def to_pointcloud2_fields_and_bytes(out, vertex_ids=None):
    """TrackerOutput-like -> dict with everything a sensor_msgs/PointCloud2 needs except the header:
    fields, data (bytes, little-endian), point_step, row_step, width (= N particles), height 1, is_dense False
    (not-estimated particles have NaN x, y, z), is_bigendian False. Fields: x y z sigma_m cxx cxy cxz cyy cyz czz
    ambiguity (FLOAT32), vertex_id (UINT32), flag (UINT8: 0 observed, 1 predicted, 2 never_seen, 3 not_estimated)."""
    rec = state_records(out, vertex_ids)
    return {"fields": pointcloud2_fields(), "data": rec.tobytes(), "point_step": STATE_DTYPE.itemsize,
            "row_step": STATE_DTYPE.itemsize * len(rec), "width": len(rec), "height": 1, "is_dense": False,
            "is_bigendian": False}


def from_pointcloud2_bytes(data, fields, point_step, is_bigendian=False):
    """Generic decoder: PointCloud2 bytes + field list (dicts or objects with name/offset/datatype) -> structured
    numpy array. Works on clouds from other publishers too."""
    get = (lambda f, k: f[k]) if fields and isinstance(fields[0], dict) else (lambda f, k: getattr(f, k))
    e = ">" if is_bigendian else "<"
    dt = np.dtype({"names": [get(f, "name") for f in fields],
                   "formats": [e + _NP_TYPE[get(f, "datatype")] for f in fields],
                   "offsets": [get(f, "offset") for f in fields], "itemsize": int(point_step)})
    return np.frombuffer(bytes(data), dt)


def _color(r, g, b, a):
    return {"r": float(r), "g": float(g), "b": float(b), "a": float(a)}


def marker_dicts(out, V, F, pidx=None, frame_id="table", ns="perception", deformer=None, chi2q=CHI2_3_95,
                 ellipsoid_flags=("predicted",)):
    """visualization_msgs/MarkerArray content as a list of dicts (header stamp left to the caller):
      0: DELETEALL (clears last frame's ellipsoids, whose number changes)
      1: TRIANGLE_LIST "mesh" - the template deformed with the particles (needs pidx or a MeshDeformer); points are
         the 3 corners of every face, in order
      2..: one SPHERE per predicted point, scaled and rotated to its 95% covariance ellipsoid (scale = diameters)
    Positions in metres, frame_id the table frame."""
    P = np.asarray(out.positions, np.float64); C = np.asarray(out.covariance, np.float64); f = flag_codes(out.flags)
    M = [{"ns": ns, "id": 0, "action": DELETEALL, "type": 0, "frame_id": frame_id}]
    if deformer is None and pidx is not None:
        deformer = MeshDeformer(V, pidx)
    if deformer is not None and F is not None:
        mv = deformer(np.where((f != FLAG["not_estimated"])[:, None], P, np.nan))
        tri = mv[np.asarray(F, int).ravel()]
        M.append({"ns": ns + "/mesh", "id": 1, "type": TRIANGLE_LIST, "action": ADD, "frame_id": frame_id,
                  "pose": {"position": [0.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]},
                  "scale": [1.0, 1.0, 1.0], "color": _color(0.35, 0.55, 0.9, 0.8),
                  "points": tri.tolist()})
    e = np.isfinite(P).all(1) & np.isin(f, [FLAG[x] for x in ellipsoid_flags]) & np.isfinite(C).all((1, 2))
    if e.any():
        half, q = covariance_ellipsoids(C[e], chi2q)
        for i, (p, h, qq) in enumerate(zip(P[e], half, q)):
            M.append({"ns": ns + "/uncertainty", "id": 2 + i, "type": SPHERE, "action": ADD, "frame_id": frame_id,
                      "pose": {"position": p.tolist(), "orientation": qq.tolist()},
                      "scale": (2 * np.maximum(h, 1e-4)).tolist(), "color": _color(1.0, 0.6, 0.1, 0.35),
                      "points": []})
    return M


def status_json(out, honesty=None, grippers=None, alerts=None):
    st = frame_status(out, honesty=honesty, grippers=grippers)
    st["alerts"] += list(alerts or [])
    return json.dumps(json_clean(st), allow_nan=False)


# ------------------------------------------------------------------------------------------------ incoming messages
def image_to_numpy(encoding, height, width, step, data, depth_scale_16u=0.001):
    """sensor_msgs/Image content -> numpy. Colour encodings -> (H, W, 3) uint8 RGB; depth 16UC1 (millimetres, the
    RealSense / Azure Kinect / ZED default) -> float32 metres with 0 = no depth; 32FC1 -> float32 metres."""
    enc = encoding.lower()
    buf = np.frombuffer(bytes(data), np.uint8)
    if enc in ("rgb8", "bgr8", "rgba8", "bgra8", "mono8", "8uc1", "8uc3"):
        ch = {"rgb8": 3, "bgr8": 3, "8uc3": 3, "rgba8": 4, "bgra8": 4, "mono8": 1, "8uc1": 1}[enc]
        a = buf.reshape(height, step)[:, :width * ch].reshape(height, width, ch)
        if enc in ("bgr8", "bgra8", "8uc3"):
            a = a[..., [2, 1, 0]]
        elif ch == 4:
            a = a[..., :3]
        elif ch == 1:
            a = np.repeat(a, 3, axis=2)
        return np.ascontiguousarray(a)
    if enc in ("16uc1", "mono16"):
        a = buf.reshape(height, step)[:, :width * 2].copy().view("<u2").reshape(height, width)
        return a.astype(np.float32) * np.float32(depth_scale_16u)
    if enc == "32fc1":
        return buf.reshape(height, step)[:, :width * 4].copy().view("<f4").reshape(height, width)
    raise ValueError(f"unsupported image encoding {encoding!r}")


def camera_info_K(k):
    """sensor_msgs/CameraInfo.k (row-major 3x3, 9 values) -> (fx, fy, cu, cv). Images must be rectified."""
    k = np.asarray(k, np.float64).reshape(3, 3)
    return float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])


def transform_to_matrix(translation, quaternion_xyzw):
    T = np.eye(4)
    T[:3, :3] = quaternion_xyzw_to_rotation(quaternion_xyzw)[0]
    T[:3, 3] = np.asarray(translation, np.float64)
    return T


def matrix_to_transform(T):
    T = np.asarray(T, np.float64)
    return T[:3, 3].copy(), rotation_to_quaternion_xyzw(T[None, :3, :3])[0]


def load_calib_json(path):
    """Calibration file alternative to TF: {"W2C": 4x4 table -> camera optical frame} (as in recording.json's camera
    block), optionally with "K": [fx, fy, cu, cv]."""
    d = json.load(open(path, encoding="utf-8"))
    d = d.get("camera", d)
    return np.array(d["W2C"], np.float64), (tuple(d["K"]) if "K" in d else None)
