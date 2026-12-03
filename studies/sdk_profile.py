"""SDK profile (4 Dec 2026): where do ~270 ms per frame go? cProfile over the SDK on a recorded real fold (recorded
tracker output, so the tracker is excluded), plus per-stage wall times with CUDA synchronisation around the forecast."""
import cProfile, io, json, os, pstats, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "studies", "real")]
import numpy as np, torch
import rgbench_io as rio
from build_rgbench import INIT
from perception.sdk import DeformableTracker, ReplayPointTracker
OUT = os.path.join(ROOT, "studies", "results", "real"); seq = "green_tshirt_fold_2025-07-28-18-21-20"
meta = json.load(open(os.path.join(OUT, f"{seq}_meta.json"))); video = dict(np.load(os.path.join(OUT, f"{seq}_video.npz")))   # video loaded once: indexing a compressed npz re-decompresses on every access
ep = np.load(os.path.join(OUT, f"{seq}_episode.npz")); obs = np.load(os.path.join(OUT, f"tapnextpp__{seq}__real__start_obs.npz"))
V, F = rio.read_obj(rio.mesh_path(meta["garment"])); gpos, gflag = ep["gpos"][0].astype(np.float64), ep["gflag"][0]

def session():
    return DeformableTracker(V + INIT, F, (meta["f"], meta["f"], meta["cu"], meta["cv"]), np.array(meta["W2C"]),
                             point_tracker=ReplayPointTracker(obs["xy"], obs["vis"]), session=seq)

def frames(tr):
    for k in range(int(meta["frames"])):
        grips = [(tr.frames.to_table(gpos[k, h]) if gflag[k, h] else None, bool(gflag[k, h])) for h in range(2)]
        tr.step(video["rgb"][k], video["depth"][k], grips, mask=video["mask"][k])

# 1) stage timing: wrap the transition (forecast) with CUDA sync
tr = session(); T_fore = []
def timed_start(*a, **k):
    out = orig_start(*a, **k)
    inner = tr.trans
    class Timed:
        def __getattr__(self, n): return getattr(inner, n)
        def __call__(self, *a, **k):
            torch.cuda.synchronize(); t0 = time.time(); r = inner(*a, **k); torch.cuda.synchronize(); T_fore.append(time.time() - t0); return r
    return out, Timed()
orig_start = tr.start
t_all = []
k0 = time.time()
for k in range(int(meta["frames"])):
    grips = [(tr.frames.to_table(gpos[k, h]) if gflag[k, h] else None, bool(gflag[k, h])) for h in range(2)]
    t0 = time.time(); tr.step(video["rgb"][k], video["depth"][k], grips, mask=video["mask"][k]); torch.cuda.synchronize(); t_all.append(time.time() - t0)
    if k == 0:   # replace the transition used by the running generator: it holds a reference via episode_iter's closure -> time it by monkeypatching __call__ instead
        cls = type(tr.trans); orig_call = cls.__call__
        def call(self, *a, **kw):
            torch.cuda.synchronize(); t1 = time.time(); r = orig_call(self, *a, **kw); torch.cuda.synchronize(); T_fore.append(time.time() - t1); return r
        cls.__call__ = call
cls.__call__ = orig_call
stage = dict(frame_ms_median=float(np.median(t_all[2:]) * 1000), forecast_ms_median=float(np.median(T_fore[2:]) * 1000))
stage["rest_ms_median"] = stage["frame_ms_median"] - stage["forecast_ms_median"]
print("stages", json.dumps(stage), flush=True)

# 2) cProfile of a full session
pr = cProfile.Profile(); tr = session(); pr.enable(); frames(tr); pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(18)
txt = s.getvalue(); print(txt[txt.index("ncalls"):][:4500])
json.dump(stage, open(os.path.join(ROOT, "studies", "results", "sdk_profile.json"), "w"), indent=1)
