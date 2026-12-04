"""Recording format (perception-recording/1): one folder per recorded manipulation run.

    <name>/
      recording.json      metadata (below)
      streams.npz         rgb (T,H,W,3) uint8; depth (T,H,W) float32 metres (inf / nan / 0 = no surface);
                          gripper_pos (T,G,3) float32 metres, table frame (nan = unknown);
                          gripper_closed (T,G) bool; optional mask (T,H,W) bool (pixels showing the object)
      template.obj        object mesh, metres, table frame, placed where the object lies in the FIRST frame
      ground_truth.npz    optional: verts (T,V,3) float32, template vertex order, table frame (simulated recordings)
      tracks.npz          optional: precomputed 2-D point tracks xy (T,Q,2), vis (T,Q) for the points the SDK starts
                          on (used with --recorded-tracks; must match the SDK's own first-frame choice)

recording.json:
    {"format": "perception-recording/1", "name": str, "object_type": "tshirt" | ..., "fps": float,
     "camera": {"K": [fx, fy, cu, cv], "W2C": 4x4 table->camera, "width": W, "height": H},
     "source": str (free text: where it came from), "notes": str (optional)}

Table frame: metres, z up, the table surface at z = 0. Full description: docs/RECORDING_FORMAT.md.
"""
import json, os
from dataclasses import dataclass, field
import numpy as np

FORMAT = "perception-recording/1"


def read_obj(path):
    V, F = [], []
    for line in open(path, encoding="latin-1"):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) for t in line.split()[1:]]
            idx = [i - 1 if i > 0 else len(V) + i for i in idx]
            for j in range(1, len(idx) - 1):                     # fan-triangulate polygons
                F.append([idx[0], idx[j], idx[j + 1]])
    return np.array(V, np.float64), np.array(F, np.int64)


def write_obj(path, V, F):
    with open(path, "w", encoding="utf-8") as f:
        for v in V:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for t in F:
            f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")


@dataclass
class Recording:
    path: str
    meta: dict
    V: np.ndarray                   # template vertices (V, 3)
    F: np.ndarray                   # template faces (F, 3)
    streams: dict                   # arrays (loaded into memory once)
    ground_truth: dict = None
    tracks: dict = None

    @property
    def name(self):
        return self.meta["name"]

    @property
    def T(self):
        return int(len(self.streams["rgb"]))

    @property
    def K(self):
        return tuple(float(x) for x in self.meta["camera"]["K"])

    @property
    def W2C(self):
        return np.array(self.meta["camera"]["W2C"], np.float64)

    def grippers(self, k):
        """SDK gripper list for frame k: [(xyz or None, closed), ...]."""
        P, C = self.streams["gripper_pos"][k], self.streams["gripper_closed"][k]
        return [(P[h].astype(np.float64) if C[h] and np.isfinite(P[h]).all() else None, bool(C[h])) for h in range(len(C))]


def load(path):
    path = os.path.abspath(path)
    meta = json.load(open(os.path.join(path, "recording.json"), encoding="utf-8"))
    V, F = read_obj(os.path.join(path, "template.obj"))
    streams = dict(np.load(os.path.join(path, "streams.npz")))       # load once: npz members re-decompress per access
    gt = os.path.join(path, "ground_truth.npz"); tr = os.path.join(path, "tracks.npz")
    return Recording(path, meta, V, F, streams,
                     dict(np.load(gt)) if os.path.exists(gt) else None,
                     dict(np.load(tr)) if os.path.exists(tr) else None)


def save(path, meta, V, F, streams, ground_truth=None, tracks=None):
    os.makedirs(path, exist_ok=True)
    meta = {"format": FORMAT, **meta}
    write_obj(os.path.join(path, "template.obj"), V, F)
    np.savez_compressed(os.path.join(path, "streams.npz"), **streams)
    if ground_truth is not None:
        np.savez_compressed(os.path.join(path, "ground_truth.npz"), **ground_truth)
    if tracks is not None:
        np.savez_compressed(os.path.join(path, "tracks.npz"), **tracks)
    json.dump(meta, open(os.path.join(path, "recording.json"), "w", encoding="utf-8"), indent=1)   # written last = complete


def is_recording(path):
    return os.path.exists(os.path.join(path, "recording.json"))


def check(path):
    """Validate a recording folder. Returns (problems, warnings) as lists of strings; no problems = usable."""
    P, W = [], []
    for f in ("recording.json", "streams.npz", "template.obj"):
        if not os.path.exists(os.path.join(path, f)):
            P.append(f"missing {f}")
    if P:
        return P, W
    try:
        r = load(path)
    except Exception as e:                                          # noqa: BLE001 - report any read failure
        return [f"cannot read: {e}"], W
    m, s = r.meta, r.streams
    if m.get("format") != FORMAT:
        W.append(f"format is {m.get('format')!r}, expected {FORMAT!r}")
    for k in ("name", "camera", "fps"):
        if k not in m:
            P.append(f"recording.json: missing '{k}'")
    cam = m.get("camera", {})
    if len(cam.get("K", [])) != 4:
        P.append("camera.K must be [fx, fy, cu, cv]")
    if np.array(cam.get("W2C", [])).shape != (4, 4):
        P.append("camera.W2C must be a 4x4 matrix (table -> camera)")
    for k in ("rgb", "depth", "gripper_pos", "gripper_closed"):
        if k not in s:
            P.append(f"streams.npz: missing '{k}'")
    if P:
        return P, W
    T = len(s["rgb"])
    if s["rgb"].ndim != 4 or s["rgb"].shape[-1] != 3 or s["rgb"].dtype != np.uint8:
        P.append(f"rgb must be (T,H,W,3) uint8, got {s['rgb'].shape} {s['rgb'].dtype}")
    if s["depth"].shape != s["rgb"].shape[:3]:
        P.append(f"depth shape {s['depth'].shape} does not match rgb {s['rgb'].shape[:3]}")
    if s["gripper_pos"].shape[:1] != (T,) or s["gripper_pos"].shape[-1] != 3:
        P.append(f"gripper_pos must be (T,G,3), got {s['gripper_pos'].shape}")
    if s["gripper_closed"].shape != s["gripper_pos"].shape[:2]:
        P.append("gripper_closed must be (T,G) matching gripper_pos")
    if "mask" in s and s["mask"].shape != s["rgb"].shape[:3]:
        P.append("mask shape does not match rgb")
    d = s["depth"][0]; fin = np.isfinite(d) & (d > 0)
    if fin.mean() < 0.01:
        P.append("first depth frame has almost no valid pixels")
    elif np.median(d[fin]) > 10:
        W.append(f"median depth {np.median(d[fin]):.1f} - depth must be in METRES")
    if len(r.V) < 225:
        P.append(f"template has {len(r.V)} vertices; at least 225 needed")
    if r.V[:, 2].min() < -0.05:
        W.append(f"template goes {-r.V[:, 2].min() * 100:.1f} cm below the table (z < 0): check the table frame")
    ext = np.ptp(r.V, 0)
    if ext.max() > 3 or ext.max() < 0.05:
        W.append(f"template size {ext.round(3).tolist()} m - is it in metres?")
    # template in front of the camera and on the image
    C = (np.c_[r.V, np.ones(len(r.V))] @ r.W2C.T)[:, :3]
    if (C[:, 2] <= 0).any():
        P.append("part of the template is behind the camera: check W2C")
    else:
        fx, fy, cu, cv = r.K; H, Wd = s["rgb"].shape[1:3]
        u, v = fx * C[:, 0] / C[:, 2] + cu, fy * C[:, 1] / C[:, 2] + cv
        inside = ((u >= 0) & (u < Wd) & (v >= 0) & (v < H)).mean()
        if inside < 0.5:
            P.append(f"only {inside:.0%} of the template projects into the image: check K / W2C / template placement")
        elif inside < 0.95:
            W.append(f"{1 - inside:.0%} of the template projects outside the image")
    if not s["gripper_closed"].any():
        W.append("no gripper is ever closed: the object is never moved by a gripper (estimates stay near the start)")
    if m.get("object_type") not in ("tshirt",):
        W.append(f"object_type {m.get('object_type')!r} is not validated (validated: tshirt); results are experimental")
    if r.ground_truth is not None and r.ground_truth["verts"].shape != (T, len(r.V), 3):
        P.append(f"ground_truth verts must be (T,V,3) = {(T, len(r.V), 3)}, got {r.ground_truth['verts'].shape}")
    return P, W
