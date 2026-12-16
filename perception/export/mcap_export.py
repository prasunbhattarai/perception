"""MCAP export with Foxglove JSON-schema messages (opens in Foxglove / Lichtblick; no ROS needed).

    from perception.export.mcap_export import McapStateWriter, export_run_mcap
    with McapStateWriter("run.mcap", K=K, W2C=W2C, size=(W, H), V=tr.V, F=tr.F, pidx=tr.pidx, fps=30) as w:
        for k, ... in stream:
            out = tr.step(rgb, depth, grippers)
            w.write_frame(k, out, rgb=rgb, grippers=grippers, honesty=tr.honesty_report())
    export_run_mcap("bench/runs/<name>", "run.mcap")            # saved run (+ its recording for images, mesh)

Topics (frame ids: "table" = table frame, metres, z up; "camera" = optical frame, x right, y down, z forward):
    /perception/state        foxglove.PointCloud      one point per particle, fields below (NaN xyz = not estimated)
    /perception/scene        foxglove.SceneUpdate     entity "mesh" (deformed template, triangles) and entity
                                                      "uncertainty" (95% ellipsoids of predicted points as spheres
                                                      with per-axis size and orientation)
    /camera/image            foxglove.CompressedImage jpeg
    /camera/calibration      foxglove.CameraCalibration
    /tf                      foxglove.FrameTransform  table -> camera (parent table, child camera)
    /perception/status       perception.Status        JSON: counts per flag, hidden share, hidden 1-sd (cm), honesty,
                                                      alerts, grippers
PointCloud fields (little-endian, stride 52 bytes): x y z sigma_m cxx cxy cxz cyy cyz czz ambiguity (float32),
vertex_id (uint32), flag (uint8: 0 observed, 1 predicted, 2 never_seen, 3 not_estimated). Schemas: official
foxglove-sdk JSON schemas in perception/export/schemas (MIT).
"""
import base64, io, json, os
import numpy as np

from .common import (STATE_DTYPE, CHI2_3_95, FLAG, MeshDeformer, covariance_ellipsoids, frame_status, flag_codes,
                     json_clean, state_records, load_run, find_recording, K_matrix, LightRecording, rotation_to_quaternion_xyzw)

SCHEMA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schemas")
# foxglove.NumericType (differs from ROS sensor_msgs/PointField!): UINT8=1, UINT32=5, FLOAT32=7
FOXGLOVE_NUMERIC = {"u1": 1, "i1": 2, "u2": 3, "i2": 4, "u4": 5, "i4": 6, "f4": 7, "f8": 8}

STATUS_SCHEMA = {
    "title": "perception.Status", "type": "object",
    "description": "Per-frame summary of the Perception SDK's deformable-object state estimate.",
    "properties": {
        "timestamp": {"type": "object", "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}}},
        "frame": {"type": "integer"}, "n_points": {"type": "integer"}, "n_estimated": {"type": "integer"},
        "n_observed": {"type": "integer"}, "n_predicted": {"type": "integer"}, "n_never_seen": {"type": "integer"},
        "hidden_share": {"type": "number", "description": "(predicted + never_seen) / estimated"},
        "hidden_sigma_cm_median": {"type": ["number", "null"], "description": "median 1-sd radius of hidden points, cm"},
        "hidden_sigma_cm_max": {"type": ["number", "null"]},
        "honesty": {"type": ["number", "null"],
                    "description": "share of re-appearing points inside their 95% region (target ~0.88-0.95)"},
        "alerts": {"type": "array", "items": {"type": "string"}},
        "grippers": {"type": "array", "items": {"type": "object", "properties": {
            "position": {"type": ["array", "null"], "items": {"type": "number"}}, "closed": {"type": "boolean"}}}},
    },
    "required": ["frame", "hidden_share", "alerts"],
}


def _schema(name):
    return open(os.path.join(SCHEMA_DIR, name + ".json"), "rb").read()


def _ts(ns):
    return {"sec": int(ns // 1_000_000_000), "nsec": int(ns % 1_000_000_000)}


def pointcloud_fields(dtype=STATE_DTYPE):
    return [{"name": n, "offset": int(dtype.fields[n][1]), "type": FOXGLOVE_NUMERIC[dtype.fields[n][0].str[1:]]}
            for n in dtype.names]


def pointcloud_msg(out, ns, vertex_ids=None, frame_id="table"):
    rec = state_records(out, vertex_ids)
    return {"timestamp": _ts(ns), "frame_id": frame_id,
            "pose": {"position": {"x": 0, "y": 0, "z": 0}, "orientation": {"x": 0, "y": 0, "z": 0, "w": 1}},
            "point_stride": STATE_DTYPE.itemsize, "fields": pointcloud_fields(),
            "data": base64.b64encode(rec.tobytes()).decode("ascii")}


def decode_pointcloud(msg):
    """foxglove.PointCloud JSON dict (as written here) -> structured array of STATE_DTYPE."""
    assert msg["point_stride"] == STATE_DTYPE.itemsize
    return np.frombuffer(base64.b64decode(msg["data"]), STATE_DTYPE)


def _entity(ns, eid, frame_id="table", **prims):
    e = {"timestamp": _ts(ns), "frame_id": frame_id, "id": eid, "lifetime": {"sec": 0, "nsec": 0},
         "frame_locked": False, "metadata": [], "arrows": [], "cubes": [], "spheres": [], "cylinders": [], "lines": [],
         "triangles": [], "texts": [], "models": []}
    e.update(prims)
    return e


def _pose(p=(0, 0, 0), q=(0, 0, 0, 1)):
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
            "orientation": {"x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "w": float(q[3])}}


def scene_msg(out, ns, mesh_vertices=None, F=None, chi2q=CHI2_3_95, ellipsoid_flags=("predicted",), frame_id="table"):
    ents = []
    if mesh_vertices is not None and F is not None:
        ents.append(_entity(ns, "mesh", frame_id, triangles=[{
            "pose": _pose(), "points": [{"x": float(a), "y": float(b), "z": float(c)} for a, b, c in mesh_vertices],
            "color": {"r": 0.35, "g": 0.55, "b": 0.9, "a": 0.8}, "colors": [],
            "indices": [int(i) for i in np.asarray(F).ravel()]}]))
    P = np.asarray(out.positions, np.float64); C = np.asarray(out.covariance, np.float64); f = flag_codes(out.flags)
    e = np.isfinite(P).all(1) & np.isin(f, [FLAG[x] for x in ellipsoid_flags]) & np.isfinite(C).all((1, 2))
    sph = []
    if e.any():
        half, q = covariance_ellipsoids(C[e], chi2q)
        for p, h, qq in zip(P[e], half, q):
            sph.append({"pose": _pose(p, qq), "size": {"x": 2 * float(h[0]), "y": 2 * float(h[1]), "z": 2 * float(h[2])},
                        "color": {"r": 1.0, "g": 0.6, "b": 0.1, "a": 0.3}})
    ents.append(_entity(ns, "uncertainty", frame_id, spheres=sph))
    return {"deletions": [], "entities": ents}


def frame_transform_msg(W2C, ns, parent="table", child="camera"):
    """FrameTransform gives the child frame's pose in the parent frame: camera -> table = inv(W2C)."""
    C2W = np.linalg.inv(np.asarray(W2C, np.float64))
    q = rotation_to_quaternion_xyzw(C2W[None, :3, :3])[0]
    t = C2W[:3, 3]
    return {"timestamp": _ts(ns), "parent_frame_id": parent, "child_frame_id": child,
            "translation": {"x": float(t[0]), "y": float(t[1]), "z": float(t[2])},
            "rotation": {"x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "w": float(q[3])}}


def calibration_msg(K, size, ns, frame_id="camera"):
    Km = K_matrix(K)
    return {"timestamp": _ts(ns), "frame_id": frame_id, "width": int(size[0]), "height": int(size[1]),
            "distortion_model": "plumb_bob", "D": [0.0] * 5, "K": Km.ravel().tolist(),
            "R": np.eye(3).ravel().tolist(), "P": np.c_[Km, np.zeros(3)].ravel().tolist()}


def jpeg_bytes(rgb, quality=85):
    from PIL import Image
    b = io.BytesIO(); Image.fromarray(np.ascontiguousarray(rgb)).save(b, format="JPEG", quality=int(quality))
    return b.getvalue()


class McapStateWriter:
    """Streaming MCAP writer (live use or saved runs). Messages are timestamped t0_ns + k / fps (or the ns you pass)."""

    TOPICS = {"/perception/state": "foxglove.PointCloud", "/perception/scene": "foxglove.SceneUpdate",
              "/camera/image": "foxglove.CompressedImage", "/camera/calibration": "foxglove.CameraCalibration",
              "/tf": "foxglove.FrameTransform", "/perception/status": "perception.Status"}

    def __init__(self, path, K=None, W2C=None, size=None, V=None, F=None, pidx=None, fps=30.0, t0_ns=0,
                 jpeg_quality=85, mesh_k=4, metadata=None):
        from mcap.writer import Writer, CompressionType
        self.f = open(path, "wb")
        self.w = Writer(self.f, compression=CompressionType.ZSTD)
        self.w.start(profile="", library="perception-sdk")
        self.ch = {}
        for topic, sname in self.TOPICS.items():
            data = json.dumps(STATUS_SCHEMA).encode() if sname == "perception.Status" else _schema(sname.split(".")[1])
            sid = self.w.register_schema(name=sname, encoding="jsonschema", data=data)
            self.ch[topic] = self.w.register_channel(topic=topic, message_encoding="json", schema_id=sid)
        if metadata:
            self.w.add_metadata("perception", {str(k): str(v) for k, v in metadata.items()})
        self.K, self.W2C, self.size, self.F = K, W2C, size, F
        self.tf_ok = W2C is not None and np.linalg.det(np.asarray(W2C, np.float64)[:3, :3]) > 0
        if W2C is not None and not self.tf_ok:
            import warnings
            warnings.warn("W2C has a reflection (det < 0: the table frame and the camera frame differ in handedness, "
                          "e.g. a converted left-handed Unity scene); a FrameTransform cannot express it, so /tf is "
                          "not written. Camera images still export; 3-D overlay on the image will be missing.")
        self.pidx = None if pidx is None else np.asarray(pidx)
        self.deformer = MeshDeformer(V, pidx, k=mesh_k) if (V is not None and F is not None and pidx is not None) else None
        self.fps, self.t0, self.q = float(fps or 30.0), int(t0_ns), jpeg_quality
        self.seq = {t: 0 for t in self.TOPICS}

    def _put(self, topic, msg, ns):
        self.w.add_message(channel_id=self.ch[topic], log_time=int(ns), publish_time=int(ns), sequence=self.seq[topic],
                           data=json.dumps(json_clean(msg), separators=(",", ":"), allow_nan=False).encode())
        self.seq[topic] += 1

    def write_frame(self, k, out, rgb=None, grippers=None, honesty=None, alerts=None, ns=None):
        ns = self.t0 + int(round(k * 1e9 / self.fps)) if ns is None else int(ns)
        if self.tf_ok:
            self._put("/tf", frame_transform_msg(self.W2C, ns), ns)
        if self.K is not None and self.size is not None:
            self._put("/camera/calibration", calibration_msg(self.K, self.size, ns), ns)
        self._put("/perception/state", pointcloud_msg(out, ns, self.pidx), ns)
        mv = None
        if self.deformer is not None:
            P = np.asarray(out.positions, np.float64)
            mv = self.deformer(np.where(flag_codes(out.flags)[:, None] != FLAG["not_estimated"], P, np.nan))
        self._put("/perception/scene", scene_msg(out, ns, mv, self.F), ns)
        if rgb is not None:
            self._put("/camera/image", {"timestamp": _ts(ns), "frame_id": "camera", "format": "jpeg",
                                        "data": base64.b64encode(jpeg_bytes(rgb, self.q)).decode("ascii")}, ns)
        st = frame_status(out, honesty=honesty, grippers=grippers)
        st["alerts"] += list(alerts or [])
        st["timestamp"] = _ts(ns)
        self._put("/perception/status", st, ns)
        return st

    def close(self):
        if self.w is not None:
            self.w.finish(); self.f.close(); self.w = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def export_run_mcap(run_dir, out_mcap="run.mcap", rec_path=None, images=True, log=print):
    """Saved run (bench/runs/<name>) -> MCAP. Without the recording: state, uncertainty and status only."""
    run = load_run(run_dir)
    rec_path = find_recording(run, rec_path)
    r = None
    if rec_path:
        r = LightRecording(rec_path, rgb=images)
    info = run.report.get("info", {}); h = run.report.get("scores", {}).get("honesty", {})
    honesty = h.get("coverage95_calibrated", h.get("coverage95_raw"))
    kw = {}
    if r is not None:
        kw = dict(K=r.K, W2C=r.W2C, size=r.size, V=r.V, F=r.F)
    A = run.alerts_by_frame()
    meta = {k: info.get(k) for k in ("name", "object_type", "preset", "tracker", "source", "version") if k in info}
    with McapStateWriter(out_mcap, pidx=run.vertex_ids, fps=run.fps or (r.fps if r else 30.0),
                         metadata=meta, **kw) as w:
        for t in range(run.T):
            k = int(run.frame_index[t])
            w.write_frame(k, run.frame(t), rgb=r.rgb[k] if (r is not None and images) else None,
                          grippers=r.grippers(k) if r is not None else None, honesty=honesty, alerts=A.get(k))
    log(f"mcap: {run.T} frames -> {out_mcap}")
    return out_mcap


def read_mcap(path):
    """{topic: [decoded JSON message, ...]} plus {topic: schema name} (for tests and quick inspection)."""
    from mcap.reader import make_reader
    msgs, schemas = {}, {}
    with open(path, "rb") as f:
        for schema, channel, message in make_reader(f).iter_messages():
            msgs.setdefault(channel.topic, []).append(json.loads(message.data))
            schemas[channel.topic] = schema.name
    return msgs, schemas
