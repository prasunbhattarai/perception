"""Speed step (4 Dec 2026): CUDA-graph replay of the hybrid physics step (filters/pbd.py HYBRID_GRAPH).
Check: in PyTorch deterministic mode the graph path must give BIT-IDENTICAL positions to the eager path, on a real
RGBench fold through the SDK and on 2 VR-Folding dev garments through the research harness; then per-frame time.
PASS RULE: max |difference| == 0 everywhere -> enable by default."""
import json, os, sys, time, dataclasses
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "studies"), os.path.join(ROOT, "studies", "real")]
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np, torch
torch.use_deterministic_algorithms(True)
from perception.filters import pbd
from perception import metrics

def sdk_run():
    import rgbench_io as io
    from build_rgbench import INIT
    from perception.sdk import DeformableTracker, ReplayPointTracker
    OUT = os.path.join(ROOT, "studies", "results", "real"); seq = "green_tshirt_fold_2025-07-28-18-21-20"
    meta = json.load(open(f"{OUT}/{seq}_meta.json")); video = dict(np.load(f"{OUT}/{seq}_video.npz")); ep = np.load(f"{OUT}/{seq}_episode.npz")
    obs = np.load(f"{OUT}/tapnextpp__{seq}__real__start_obs.npz"); V, F = io.read_obj(io.mesh_path(meta["garment"]))
    tr = DeformableTracker(V + INIT, F, (meta["f"], meta["f"], meta["cu"], meta["cv"]), np.array(meta["W2C"]),
                           point_tracker=ReplayPointTracker(obs["xy"], obs["vis"]), session=seq)
    gpos, gflag = ep["gpos"][0].astype(np.float64), ep["gflag"][0]; P, ts = [], []
    for k in range(int(meta["frames"])):
        grips = [(tr.frames.to_table(gpos[k, h]) if gflag[k, h] else None, bool(gflag[k, h])) for h in range(2)]
        torch.cuda.synchronize(); t0 = time.time()
        P.append(tr.step(video["rgb"][k], video["depth"][k], grips, mask=video["mask"][k]).positions)
        torch.cuda.synchronize(); ts.append(time.time() - t0)
    return np.nan_to_num(np.array(P)), float(np.median(ts[2:]) * 1000)

def vr_run():
    import step4_layers as S4
    from perception.harness.runner import run
    ref = S4.configs()[("vr_mid", "simulated tracker")]
    est = []; orig = metrics.Recorder.frame
    def frame(self, t, m, cov, truth, vis):
        est.append(np.array(m, copy=True)); return orig(self, t, m, cov, truth, vis)
    metrics.Recorder.frame = frame
    t0 = time.time(); rows, _ = run(dataclasses.replace(ref, episodes=[0, 2]))[:2]; dt = time.time() - t0
    metrics.Recorder.frame = orig
    return np.concatenate([e.ravel() for e in est]), dt / sum(r["frames"] for r in rows) * 1000

res = {}
out = {}
for flag in (False, True):
    pbd.HYBRID_GRAPH = flag
    out[flag] = dict(sdk=sdk_run(), vr=vr_run())
for k in ("sdk", "vr"):
    a, ta = out[False][k]; b, tb = out[True][k]
    res[k] = dict(max_abs_diff=float(np.abs(a - b).max()), eager_ms_per_frame=round(ta, 1), graph_ms_per_frame=round(tb, 1))
res["passes"] = all(res[k]["max_abs_diff"] == 0.0 for k in ("sdk", "vr"))
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(ROOT, "studies", "results", "sdk_hybrid_graph.json"), "w"), indent=1)
