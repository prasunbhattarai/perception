"""SDK timing (3 Dec 2026), GPU otherwise idle: ms per frame on a recorded real fold, recorded tracker output (so the
tracker's own ~59 ms/frame is excluded), default CPU float64 update vs gpu_update=True; 2 repeats each, median frame."""
import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "studies", "real")]
import numpy as np
import rgbench_io as io
from build_rgbench import INIT
from perception.sdk import DeformableTracker, ReplayPointTracker
OUT = os.path.join(ROOT, "studies", "results", "real"); seq = "green_tshirt_fold_2025-07-28-18-21-20"
meta = json.load(open(os.path.join(OUT, f"{seq}_meta.json"))); video = dict(np.load(os.path.join(OUT, f"{seq}_video.npz")))   # video loaded once: indexing a compressed npz re-decompresses on every access
ep = np.load(os.path.join(OUT, f"{seq}_episode.npz")); obs = np.load(os.path.join(OUT, f"tapnextpp__{seq}__real__start_obs.npz"))
V, F = io.read_obj(io.mesh_path(meta["garment"])); gpos, gflag = ep["gpos"][0].astype(np.float64), ep["gflag"][0]
res = {}
for gpu in (False, True, False, True):
    tr = DeformableTracker(V + INIT, F, (meta["f"], meta["f"], meta["cu"], meta["cv"]), np.array(meta["W2C"]),
                           point_tracker=ReplayPointTracker(obs["xy"], obs["vis"]), session=seq, gpu_update=gpu)
    ts = []
    for k in range(int(meta["frames"])):
        grips = [(tr.frames.to_table(gpos[k, h]) if gflag[k, h] else None, bool(gflag[k, h])) for h in range(2)]
        t0 = time.time(); tr.step(video["rgb"][k], video["depth"][k], grips, mask=video["mask"][k]); ts.append(time.time() - t0)
    res.setdefault("gpu" if gpu else "cpu", []).append(float(np.median(ts[2:]) * 1000))
print(json.dumps(res)); json.dump(res, open(os.path.join(ROOT, "studies", "results", "sdk_timing.json"), "w"))
