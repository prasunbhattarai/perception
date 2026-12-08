"""Robustness / fault-injection test for the SDK (8 Dec 2026): the tracker must degrade, never blow up.

Replays the recorded real robot fold (RGBench, recorded TAPNext++ output) through DeformableTracker with deliberately
broken inputs, with the hidden-state model OFF and ON. After every frame it checks:
  no_exception   step() never raises (except the documented capacity error, tested separately)
  finite         every particle the filter estimates has finite position and covariance
  plausible      estimated positions stay within BOUND_M of the template centroid (cloth cannot teleport)
  psd            covariances symmetric and positive semi-definite (min eigenvalue >= -1e-10 m^2)
  latency        per-frame step time (report p95; fail if p95 > LATENCY_S)
Faults (each over the whole sequence unless noted):
  depth_nan30     30% of depth pixels NaN every frame
  depth_dropout   depth all invalid (inf) for frames 10-14
  depth_zero      depth all zeros at frame 20
  track_nan       tracker returns NaN pixels for every point, frames 20-24
  track_jumps     20% of tracked points jump to random pixels every frame (reported visible)
  track_offimage  all points reported far outside the image, frames 15-19
  grip_none       grippers reported closed with unknown position (None) the whole time
  grip_nan        gripper positions NaN when closed
  grip_teleport   gripper position jumps 1.5 m at frame 25
  frozen          frames 20-29 replay frame 19 (frozen camera)
  all_hidden      tracker reports every point not visible, frames 10-39
Usage (repository root, .venv): CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m tests.test_robustness
"""
import json, os, sys, time, traceback
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies"), os.path.join(ROOT, "studies", "real")]
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np

SEQ = "green_tshirt_fold_2025-07-28-18-21-20"
OUT = os.path.join(ROOT, "studies", "results", "real")
BOUND_M = 2.0
LATENCY_S = 1.0          # generous: laptop GPU; real-time target is set elsewhere


def load():
    import rgbench_io as io
    from build_rgbench import INIT
    meta = json.load(open(os.path.join(OUT, f"{SEQ}_meta.json")))
    video = dict(np.load(os.path.join(OUT, f"{SEQ}_video.npz"))); ep = np.load(os.path.join(OUT, f"{SEQ}_episode.npz"))
    obs = np.load(os.path.join(OUT, f"tapnextpp__{SEQ}__real__start_obs.npz"))
    V, F = io.read_obj(io.mesh_path(meta["garment"]))
    return meta, video, ep, obs, V + INIT, F


class FaultyTracker:
    def __init__(self, xy, vis, fault, H, W, seed=0):
        self.xy, self.vis, self.fault, self.H, self.W = xy, vis, fault, H, W
        self.rng = np.random.default_rng(seed); self.k = 0

    def start(self, rgb, q):
        self.k = 0

    def step(self, rgb):
        self.k += 1; k = min(self.k, len(self.xy) - 1)
        xy = np.array(self.xy[k], np.float64); v = np.array(self.vis[k], bool)
        if self.fault == "track_nan" and 20 <= self.k <= 24:
            xy[:] = np.nan
        if self.fault == "track_jumps":
            j = self.rng.random(len(xy)) < 0.2
            xy[j] = self.rng.uniform([0, 0], [self.W, self.H], (j.sum(), 2)); v[j] = True
        if self.fault == "track_offimage" and 15 <= self.k <= 19:
            xy[:] = 1e6; v[:] = True
        if self.fault == "all_hidden" and 10 <= self.k <= 39:
            v[:] = False
        if self.fault == "frozen" and 20 <= self.k <= 29:
            xy = np.array(self.xy[19], np.float64); v = np.array(self.vis[19], bool)
        return xy, v


def run(fault, hidden_model, data):
    from perception.sdk import DeformableTracker
    meta, video, ep, obs, V, F = data
    H, W = video["depth"].shape[1:3]
    tr = DeformableTracker(V, F, (meta["f"], meta["f"], meta["cu"], meta["cv"]), np.array(meta["W2C"]), preset="tshirt",
                           point_tracker=FaultyTracker(obs["xy"], obs["vis"], fault, H, W), session=SEQ, hidden_model=hidden_model)
    gpos, gflag = ep["gpos"][0].astype(np.float64), ep["gflag"][0]
    rng = np.random.default_rng(1); c0 = V.mean(0)
    res = dict(no_exception=True, finite=True, plausible=True, psd=True, lat=[], error=None, worst_dist_m=0.0, frames=0)
    for k in range(int(meta["frames"])):
        kk = 19 if (fault == "frozen" and 20 <= k <= 29) else k
        depth = np.array(video["depth"][kk], np.float64)
        if fault == "depth_nan30":
            depth[rng.random(depth.shape) < 0.3] = np.nan
        if fault == "depth_dropout" and 10 <= k <= 14:
            depth[:] = np.inf
        if fault == "depth_zero" and k == 20:
            depth[:] = 0.0
        grips = []
        for h in range(gpos.shape[1]):
            pos = tr.frames.to_table(gpos[kk, h]) if gflag[kk, h] else None
            if fault == "grip_none" and gflag[kk, h]:
                pos = None
            if fault == "grip_nan" and gflag[kk, h]:
                pos = np.full(3, np.nan)
            if fault == "grip_teleport" and k == 25 and pos is not None:
                pos = pos + np.array([1.5, 0, 0])
            grips.append((pos, bool(gflag[kk, h])))
        try:
            t0 = time.perf_counter()
            o = tr.step(video["rgb"][kk], depth, grips, mask=video["mask"][kk])
            res["lat"].append(time.perf_counter() - t0)
        except Exception as e:
            res["no_exception"] = False; res["error"] = f"frame {k}: {type(e).__name__}: {e}"
            res["trace"] = traceback.format_exc(limit=3); break
        res["frames"] += 1
        est = tr.state
        P = o.positions[est]; C = o.covariance[est]
        if not np.isfinite(P).all():
            res["finite"] = False
        if k > 0:
            if not np.isfinite(C).all():
                res["finite"] = False
            else:
                sym = np.abs(C - C.transpose(0, 2, 1)).max()
                ev = np.linalg.eigvalsh((C + C.transpose(0, 2, 1)) / 2).min()
                if sym > 1e-9 or ev < -1e-10:
                    res["psd"] = False
        if np.isfinite(P).any():
            d = float(np.nanmax(np.linalg.norm(P - c0, axis=1)))
            res["worst_dist_m"] = max(res["worst_dist_m"], d)
            if d > BOUND_M:
                res["plausible"] = False
    lat = np.array(res.pop("lat")) if res["frames"] else np.array([np.nan])
    res["latency_p95_s"] = float(np.percentile(lat[1:] if len(lat) > 1 else lat, 95))
    res["ok"] = bool(res["no_exception"] and res["finite"] and res["plausible"] and res["psd"] and res["latency_p95_s"] <= LATENCY_S)
    return res


def capacity_check(data):
    """Running past `capacity` must raise the documented RuntimeError, not something else."""
    from perception.sdk import DeformableTracker
    meta, video, ep, obs, V, F = data
    tr = DeformableTracker(V, F, (meta["f"], meta["f"], meta["cu"], meta["cv"]), np.array(meta["W2C"]), preset="tshirt",
                           point_tracker=FaultyTracker(obs["xy"], obs["vis"], "none", 1, 1), session=SEQ, capacity=5)
    gpos, gflag = ep["gpos"][0].astype(np.float64), ep["gflag"][0]
    try:
        for k in range(8):
            grips = [(tr.frames.to_table(gpos[k, h]) if gflag[k, h] else None, bool(gflag[k, h])) for h in range(gpos.shape[1])]
            tr.step(video["rgb"][k], video["depth"][k], grips, mask=video["mask"][k])
    except RuntimeError as e:
        return "capacity" in str(e)
    except Exception:
        return False
    return False


FAULTS = ["none", "depth_nan30", "depth_dropout", "depth_zero", "track_nan", "track_jumps", "track_offimage",
          "grip_none", "grip_nan", "grip_teleport", "frozen", "all_hidden"]


def main(faults=None):
    import torch
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    data = load(); out = {}; ok = True
    for f in (faults or FAULTS):
        for hm in (None, "tshirt"):
            r = run(f, hm, data); out[f"{f}|{hm or 'off'}"] = r; ok &= r["ok"]
            print(f"{'PASS' if r['ok'] else 'FAIL'}  {f:15s} hidden={str(hm):6s} frames {r['frames']:3d}  finite {r['finite']}  "
                  f"plausible {r['plausible']} (worst {r['worst_dist_m']:.2f} m)  psd {r['psd']}  p95 {r['latency_p95_s'] * 1000:.0f} ms"
                  + (f"  ERROR {r['error']}" if r["error"] else ""), flush=True)
    cap = capacity_check(data); out["capacity_error_documented"] = cap; ok &= cap
    print(f"{'PASS' if cap else 'FAIL'}  capacity end raises the documented RuntimeError", flush=True)
    json.dump(out, open(os.path.join(ROOT, "studies", "results", "robustness.json"), "w"), indent=1, default=str)
    print("ROBUSTNESS", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1:] or None) else 1)
