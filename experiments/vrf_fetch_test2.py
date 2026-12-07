"""Fresh flattening TEST batch (7 Dec): clips of TEST garments (instance id % 5 == 0) that are NOT already downloaded,
fetched into data_dl/vrflattening/videos_test2. Same per-frame byte-range fetch as vrf_fetch.py.
Usage: VRF_TASK=flattening python -I vrf_fetch_test2.py <n> [seed]"""
import collections, glob, os, pickle, sys, time
import numpy as np
os.environ.setdefault("VRF_TASK", "flattening")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vrf_fetch as VF
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IDX = os.path.join(ROOT, "data_dl", "vrflattening", "index.pkl")
OUT = os.path.join(ROOT, "data_dl", "vrflattening", "videos_test2")
have = {os.path.basename(f) for f in glob.glob(os.path.join(ROOT, "data_dl", "vrflattening", "videos", "*.npz"))}
n, seed = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 7
os.makedirs(OUT, exist_ok=True); t0 = time.time()
D = pickle.load(open(IDX, "rb"))
cand = sorted(k for k, v in D["summary"].items() if int(k[1]) % 5 == 0 and len(v["frames"]) >= 30
              and f"{k[0]}_{k[1]}_{k[2]}.npz" not in have)
rng = np.random.default_rng(seed); chosen = [cand[i] for i in rng.choice(len(cand), min(n, len(cand)), replace=False)]
cs = set(chosen); groups = collections.defaultdict(list)
for e in D["samples"]:
    p = e[0].split("/")
    if len(p) < 5 or p[3].count("_") < 3: continue
    inst, _, vid, frm = p[3].rsplit("_", 3)
    if (p[1], inst, vid) in cs: groups[(p[1], inst, vid, frm)].append(e)
del D
print(f"test-garment candidates not yet downloaded: {len(cand)}; fetching {len(chosen)}", flush=True)
done = 0
for vk in chosen:
    fn = os.path.join(OUT, f"{vk[0]}_{vk[1]}_{vk[2]}.npz")
    if os.path.exists(fn): done += 1; continue
    frames = sorted(f for (c, i, v, f) in groups if (c, i, v) == vk)
    try:
        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(lambda f: VF.fetch_frame(groups[vk + (f,)], f == frames[0]), frames))
    except Exception as err:
        print(f"  SKIP {os.path.basename(fn)}: {type(err).__name__}", flush=True); continue
    verts = np.stack([r["mesh/cloth_verts/"] for r in res]).astype(np.float32)
    grip = np.stack([[int(r["grip_vertex_id/left_grip_vertex_id/"][0]), int(r["grip_vertex_id/right_grip_vertex_id/"][0])] for r in res])
    np.savez_compressed(fn + ".tmp.npz", verts=verts, faces=res[0]["mesh/cloth_faces_tri/"].astype(np.int32), grip=grip.astype(np.int32),
                        frame_ids=np.array([int(f) for f in frames]), scale=float(res[0]["attrs"].get("scale", 1.0)))
    os.replace(fn + ".tmp.npz", fn); done += 1
    print(f"  [{done}/{len(chosen)}] {os.path.basename(fn)} T={len(frames)} ({time.time() - t0:.0f}s)", flush=True)
print("done", flush=True)
