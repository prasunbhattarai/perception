"""Converters from the datasets this project has into the recording format (recording.py).

rgbench    real robot folds (RGBench, two-arm robot, RealSense), prepared by studies/real/build_rgbench.py into
           studies/results/real/<seq>_{meta.json,video.npz,episode.npz}. No ground truth for hidden parts exists.
           The stored TAPNext++ tracks are included (tracks.npz) for fast replays.
vrfolding  simulated human folds (VR-Folding, Unity + Obi cloth), rendered as RGB-D by studies/step2_render.py with a
           patterned texture, stored frames only (~6 fps). Ground truth for every mesh vertex is included.
           Use DEVELOPMENT-split garments (held out from the shipped T-shirt model's training): `--dev N`.
Both need this research repository (data in data_dl/, helpers in studies/); recordings from other sources are made
by writing the format directly (docs/RECORDING_FORMAT.md).
"""
import json, os, sys
import numpy as np
from .recording import save

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REAL = os.path.join(ROOT, "studies", "results", "real")


def _research_path(*sub):
    for p in [os.path.join(ROOT, *s) for s in sub]:
        if p not in sys.path:
            sys.path.insert(0, p)


# ----------------------------------------------------------------------------------------------------------- RGBench
def rgbench_sequences():
    return sorted(f[:-10] for f in os.listdir(REAL) if f.endswith("_meta.json")) if os.path.isdir(REAL) else []


def object_type_of(name):
    n = name.lower()
    for key, t in (("tshirt", "tshirt"), ("t-shirt", "tshirt"), ("hoodie", "hoodie"), ("coat", "coat"),
                   ("shirt", "shirt"), ("pant", "trousers"), ("trouser", "trousers"), ("towel", "towel"),
                   ("skirt", "skirt"), ("dress", "dress"), ("short", "shorts")):
        if key in n:
            return t
    return "unknown"


def rgbench(seq, out):
    _research_path(("studies", "real"))
    import rgbench_io as io
    from build_rgbench import INIT
    meta = json.load(open(os.path.join(REAL, f"{seq}_meta.json")))
    video = dict(np.load(os.path.join(REAL, f"{seq}_video.npz")))
    ep = np.load(os.path.join(REAL, f"{seq}_episode.npz"))
    V, F = io.read_obj(io.mesh_path(meta["garment"]))
    sp, cx, cy = meta["spacing_m"], meta["cx"], meta["cy"]
    g = ep["gpos"][0].astype(np.float64)                                          # filter frame of build_rgbench
    gpos = np.stack([g[..., 0] * sp + cx, g[..., 1] * sp + cy, (30.0 - g[..., 2]) * sp], -1).astype(np.float32)
    closed = ep["gflag"][0].astype(bool)
    gpos[~closed] = np.nan
    T = int(meta["frames"])
    tracks = None
    tf = os.path.join(REAL, f"tapnextpp__{seq}__real__start_obs.npz")
    if os.path.exists(tf):
        o = np.load(tf); tracks = dict(xy=o["xy"], vis=o["vis"])
    H, W = video["rgb"].shape[1:3]
    save(os.path.join(out, seq),
         dict(name=seq, object_type=object_type_of(meta["garment"]), garment=meta["garment"],
              fps=round(T / meta["seconds"], 3) if meta.get("seconds") else 4.0, frames=T,
              camera=dict(K=[meta["f"], meta["f"], meta["cu"], meta["cv"]], W2C=meta["W2C"], width=W, height=H),
              source="RGBench real robot fold (two-arm robot, RealSense); prepared by studies/real/build_rgbench.py",
              notes="template = RGBench garment mesh placed flat at the registered start pose; no hidden-part ground truth"),
         V + INIT, F,
         dict(rgb=video["rgb"], depth=video["depth"].astype(np.float32), mask=video["mask"].astype(bool),
              gripper_pos=gpos, gripper_closed=closed),
         tracks=tracks)
    return os.path.join(out, seq)


# -------------------------------------------------------------------------------------------------------- VR-Folding
def vrfolding_dev(n=None):
    from perception.data import vr
    names = [str(x) for x in vr.load("dev")["names"]]
    return names[:n] if n else names


def vrfolding(name, out, texture="pattern"):
    """Table frame: Unity (x, y up, z) -> (x, z, y - y_table): right-handed, z up, table at 0 (lowest vertex over the
    episode). The render camera looks straight down; its frame (metres) is (x - cx, y - cz, 30 s - z), i.e.
    W2C = [[1,0,0,-cx],[0,1,0,-cz],[0,0,-1,30 s],[0,0,0,1]] with s the particle spacing (the renderer works in
    spacing units, so depth is multiplied by s)."""
    _research_path(("studies",), ("experiments",))
    import step2_render as R
    d = np.load(R.raw_path(name)); Vr = d["verts"].astype(np.float64); F = d["faces"].astype(np.int64); grip = d["grip"]
    _, _, _, pidx, s = R.load_mesh(name)
    y_tab = Vr[..., 1].min(); cx, cz = Vr[0, :, 0].mean(), Vr[0, :, 2].mean()
    Vt = np.stack([Vr[..., 0], Vr[..., 2], Vr[..., 1] - y_tab], -1)              # (T, V, 3) table frame, metres
    v = R.render_video(name, texture, interp=1)
    T = len(Vt)
    W2C = [[1, 0, 0, -cx], [0, 1, 0, -cz], [0, 0, -1, R.cs.Z_TABLE * s], [0, 0, 0, 1]]
    depth = (v["depth"] * s).astype(np.float32)
    depth[~np.isfinite(depth)] = np.inf
    gpos = np.full((T, 2, 3), np.nan, np.float32); closed = grip >= 0
    for h in range(2):
        ok = closed[:, h]
        gpos[ok, h] = Vt[np.flatnonzero(ok), grip[ok, h]]
    vis_v = np.zeros((T, Vt.shape[1]), bool); vis_v[:, pidx] = v["vis"]
    save(os.path.join(out, name),
         dict(name=name, object_type=object_type_of(name), fps=6.0, frames=T,
              camera=dict(K=[R.FOCAL, R.FOCAL, R.SIZE / 2, R.SIZE / 2], W2C=W2C, width=R.SIZE, height=R.SIZE),
              source=f"VR-Folding (simulated human fold, Unity + Obi), rendered by studies/step2_render.py ({texture} texture)",
              notes="ground truth for every vertex; visibility truth for the 225 sampled particles (ground_truth.visible_known)"),
         Vt[0], F,
         dict(rgb=v["rgb"], depth=depth, gripper_pos=gpos, gripper_closed=closed),
         ground_truth=dict(verts=Vt.astype(np.float32), visible=vis_v, visible_known=np.isin(np.arange(Vt.shape[1]), pidx)))
    return os.path.join(out, name)
