"""Throughput of the v2 SDK on one VR-Folding validation video rendered at 5x the filter rate (as a 30 fps camera with
the filter at 6 Hz): median ms per tr.advance() (point tracker only) and per tr.step() (tracker + filter), whole garment
and start-visible. Writes studies/results/sdk_v2_timing.json."""
import json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "studies"))
import sdk_v2_val as SV

def run(name, whole):
    import step2_render as R, e0_physics_forecast as E0, torch
    from scipy.spatial import cKDTree
    from vrf_convert import fps
    from perception.sdk import DeformableTracker
    raw = np.load(E0.raw_file(name)); V = raw["verts"].astype(np.float64); F = raw["faces"].astype(np.int64)
    pidx = fps(V[0], 225); s = float(np.median(cKDTree(V[0, pidx]).query(V[0, pidx], 2)[0][:, 1]))
    y_tab = V[..., 1].min(); cx, cz = V[0, :, 0].mean(), V[0, :, 2].mean()
    Vt = np.stack([V[..., 0], V[..., 2], V[..., 1] - y_tab], -1)
    W2C = np.array([[1, 0, 0, -cx], [0, 1, 0, -cz], [0, 0, -1, 30 * s], [0, 0, 0, 1]])
    vid = R.render_video(name, "pattern", interp=5); depth = vid["depth"]; depth *= np.float32(s)
    h = np.load(os.path.join(SV.HANDS, f"{name}.npz")); G, GF = h["g"], h["gf"]
    tr = DeformableTracker(Vt[0], F, (R.FOCAL, R.FOCAL, R.SIZE / 2, R.SIZE / 2), W2C, session=name, whole_object=whole)
    st = list(vid["stored"]); ta, ts, tm = [], [], []
    for k in range(min(len(st), len(G))):
        grip = [((G[k, j, 0] * s + cx, G[k, j, 1] * s + cz, (30 - G[k, j, 2]) * s) if GF[k, j] else None, bool(GF[k, j])) for j in range(2)]
        if k:
            for f in range(st[k - 1] + 1, st[k]):
                torch.cuda.synchronize(); t0 = time.perf_counter(); tr.advance(vid["rgb"][f]); torch.cuda.synchronize(); ta.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); o = tr.step(vid["rgb"][st[k]], depth[st[k]], grip); ts.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); tr.mesh(o); tm.append(time.perf_counter() - t0)
    a, b, m = 1000 * np.median(ta), 1000 * np.median(ts[1:]), 1000 * np.median(tm[1:])
    return dict(advance_ms=a, step_ms=b, mesh_ms=m, cycle_ms_5x=4 * a + b, filter_hz=1000 / (4 * a + b),
                camera_fps_supported=5000 / (4 * a + b))

if __name__ == "__main__":
    name = SV.names()[0]; res = {}
    for whole in (True, False):
        res["whole" if whole else "start"] = r = run(name, whole); print(name, "whole" if whole else "start", {k: round(v, 1) for k, v in r.items()}, flush=True)
    json.dump(res, open(os.path.join(ROOT, "studies", "results", "sdk_v2_timing.json"), "w"), indent=1)
