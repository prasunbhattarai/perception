"""Step 2b/2c (NEXT_STEPS_PLAN.md): run real point trackers on rendered VR-Folding videos (studies/step2_render.py)
and measure, against mesh ground truth, the quantities the simulated tracker in the filter assumes
(perception/filters/observe.py Tracks: perfect occlusion knowledge, re-ID 80% at reappearance, noise ~0.2,
jumps 0.2%/frame).

Setting (matches the filter): queries = the tracked particles visible at the first filtered frame t0 (protocol
'start': t0 = 0, 'mid': t0 = 40% of the video), placed at their true pixel at t0; the tracker sees the video from t0
on at 5x the stored frame rate (30 fps-like); everything is scored on the stored frames t > t0.
A 3-D observation is the tracker's pixel back-projected with the rendered depth at that pixel (tracker + depth camera).

Per stored frame and tracked particle, with truth vis (particle on top) and tracker flag v_hat:
  visible & v_hat        -> TRACKED: 3-D error e; "good" if e < GOOD (1 spacing), else "lost/jumped"
  visible & not v_hat    -> MISSED
  hidden  & v_hat        -> FALSE VISIBLE (the tracker reports the occluding layer or a wrong spot): 3-D error e
  hidden  & not v_hat    -> correctly hidden
Re-identification event: a particle that was hidden for >= 1 stored frame becomes visible again. Outcome over its
first REID_WINDOW visible frames: CORRECT if the tracker reports it visible with e < GOOD in at least one of them
(first such frame = delay), WRONG if it reports it visible only with e >= GOOD, MISSED if never visible.
Binned by how many stored frames the particle was hidden (1-2, 3-5, 6-10, 11-20, >20).

Prediction (written 2 Dec 2026, before any tracker run):
  - pattern texture, TAPNext++ / Track-On2: re-ID 40-60% for short occlusions (<= 5 frames), < 30% for > 20 frames;
    overall re-ID below the assumed 80%.
  - plain texture: re-ID < 20% overall; many FALSE VISIBLE (trackers keep following the top layer).
  - CoTracker3 online (sliding window, no long memory): re-ID lowest of the three on long occlusions.
  - tracking noise while visible: median 3-D error 0.1-0.3 spacings on pattern (comparable with the 0.2 assumed).
Gate (plan section 4, step 2): re-ID >= 70% on pattern -> label-free chain holds; 50-70% usable with a stated loss;
  < 50% -> identity must come from a printed coded cloth.

Usage: python -I studies/step2_trackers.py run <tracker> [n_garments] | table
"""
import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np

OUT_DIR = os.environ.get("STEP2_OUT") or os.path.join(ROOT, "studies", "results", "step2")   # env overrides: Step 1 error model
CKPT = os.path.join(ROOT, "third_party", "checkpoints")
GOOD = 1.0                      # spacings: closer than the next particle
REID_WINDOW = 3                 # stored frames after reappearance
BINS = [(1, 2), (3, 5), (6, 10), (11, 20), (21, 10 ** 6)]
TEXTURES = ("pattern", "plain")
PROTOCOLS = ("start", "mid")


# ------------------------------------------------------------------ trackers: track(frames RGB uint8 (T,H,W,3), q (Q,2) xy at frame 0)
class TAPNextPP:
    name = "tapnextpp"

    def __init__(self):
        sys.path.insert(0, os.path.join(ROOT, "third_party", "tapnet"))
        from tapnet.tapnextpp.votsp2026.model import TAPNextPP as M
        import torch
        self.m = M.from_checkpoint(os.path.join(CKPT, "tapnextpp_ckpt.pt"), device="cuda", input_resolution=256)
        self.torch = torch

    def track(self, frames, q):
        xy, vis, st = [], [], None
        for t, f in enumerate(frames):
            p, v, st = self.m.track_frame(np.ascontiguousarray(f[..., ::-1]), q.astype(np.float32) if t == 0 else None, st)
            xy.append(p); vis.append(v)
        return np.stack(xy), np.stack(vis)


class CoTrackerOnline:
    name = "cotracker3_online"

    def __init__(self):
        sys.path.insert(0, os.path.join(ROOT, "third_party", "co-tracker"))
        from cotracker.predictor import CoTrackerOnlinePredictor
        import torch
        self.torch = torch
        self.m = CoTrackerOnlinePredictor(checkpoint=os.path.join(CKPT, "scaled_online.pth")).to("cuda").eval()

    def track(self, frames, q):
        torch = self.torch; s = self.m.step; T = len(frames)
        qq = torch.tensor(np.c_[np.zeros(len(q)), q], dtype=torch.float32, device="cuda")[None]
        vid = torch.from_numpy(frames).permute(0, 3, 1, 2).float()          # (T, 3, H, W) on CPU
        chunk = lambda a, b: vid[a:b][None].cuda()
        first = True
        with torch.no_grad():                                              # windowing exactly as online_demo.py
            for i in range(s, T, s):
                if first:
                    self.m(chunk(max(0, i - 2 * s), i), is_first_step=True, queries=qq); first = False
                else:
                    self.m(chunk(max(0, i - 2 * s), i))
            last = T - 1
            tr, vi = self.m(chunk(last + 1 - ((last % s) + s + 1), last + 1))
        return tr[0, :T].cpu().numpy(), vi[0, :T].cpu().numpy() > 0.5


class TrackOn2:
    """Track-On2, DINOv2 version (branch track-on2; the DINOv3 main version needs gated weights). mmcv's compiled
    deformable attention is replaced by a pure-PyTorch copy (third_party/mmcv_shim)."""
    name = "trackon2"

    def __init__(self):
        sys.path.insert(0, os.path.join(ROOT, "third_party", "mmcv_shim"))
        sys.path.insert(0, os.path.join(ROOT, "third_party", "track_on2"))
        import torch
        import yaml
        from argparse import Namespace
        from model.trackon_predictor import Predictor
        # same as track_on2 utils.train_utils.load_args_from_yaml (that module pulls in dataset code)
        args = Namespace(**yaml.safe_load(open(os.path.join(ROOT, "third_party", "track_on2", "config", "test_dinov2.yaml"))))
        self.torch = torch
        self.m = Predictor(args, checkpoint_path=os.path.join(CKPT, "trackon2_dinov2_checkpoint.pt")).to("cuda").eval()

    def track(self, frames, q):
        torch = self.torch
        self.m.reset()
        xy, vis = [], []
        with torch.no_grad():
            for t, f in enumerate(frames):
                fr = torch.from_numpy(f).permute(2, 0, 1)[None].float().cuda()
                P, V = self.m.forward_frame(fr, torch.tensor(q, dtype=torch.float32, device="cuda") if t == 0 else None)
                xy.append(P.cpu().numpy()); vis.append(V.cpu().numpy().astype(bool))
        return np.stack(xy), np.stack(vis)


class Static:
    """Metric calibration baseline: every point stays at its query pixel and is always 'visible'. Whatever this
    scores as re-identification is what the metric gives away for free (point did not move while hidden)."""
    name = "static"

    def track(self, frames, q):
        return np.repeat(q[None].astype(float), len(frames), 0), np.ones((len(frames), len(q)), bool)


TRACKERS = {"tapnextpp": TAPNextPP, "cotracker3_online": CoTrackerOnline, "trackon2": TrackOn2, "static": Static}


# ------------------------------------------------------------------ scoring
def backproject(xy, depth, size):
    """Pixels (Q,2) + rendered depth image -> 3-D camera points (Q,3); NaN where off-image or no surface."""
    from step2_render import FOCAL, SIZE
    f = FOCAL * size / SIZE
    u = np.round(xy).astype(int); ok = np.isfinite(xy).all(1) & (u >= 0).all(1) & (u < size).all(1)
    out = np.full((len(xy), 3), np.nan)
    z = np.full(len(xy), np.inf); z[ok] = depth[u[ok, 1], u[ok, 0]]
    ok &= np.isfinite(z)
    out[ok] = np.c_[(xy[ok] - size / 2) * z[ok, None] / f, z[ok]]
    return out


def score(gt, pred_xy, pred_vis, t0, nodes):
    """Per-episode counts. gt: render_video dict; pred_*: on the video frames from stored[t0] on."""
    st = gt["stored"]; size = gt["rgb"].shape[1]
    T = len(st)
    E = np.full((T, len(nodes)), np.nan); V = np.zeros((T, len(nodes)), bool)
    for k in range(t0 + 1, T):
        i = st[k] - st[t0]
        P = backproject(pred_xy[i], gt["depth"][st[k]], size)              # pred columns = the queried nodes
        E[k] = np.linalg.norm(P - gt["X"][k, nodes], axis=1)
        V[k] = pred_vis[i]
    vis = gt["vis"][:, nodes]
    r = dict(frames=int(T - t0 - 1), particles=int(len(nodes)))
    rng = slice(t0 + 1, T)
    tv, pv, e = vis[rng], V[rng], E[rng]
    tracked = tv & pv
    r["n_vis"] = int(tv.sum()); r["n_hid"] = int((~tv).sum())
    r["n_tracked"] = int(tracked.sum()); r["n_missed"] = int((tv & ~pv).sum())
    r["n_good"] = int((tracked & (e < GOOD)).sum()); r["n_lost"] = int((tracked & ~(e < GOOD)).sum())
    r["n_false_vis"] = int((~tv & pv).sum()); r["n_false_vis_near"] = int((~tv & pv & (e < GOOD)).sum())
    r["err_tracked"] = e[tracked & np.isfinite(e)].tolist()
    # the same on particles that have MOVED >= GOOD since t0 (static cloth is scored "good" for free)
    X = gt["X"][:, nodes]
    mv = (np.linalg.norm(X - X[t0][None], axis=-1) >= GOOD)[rng]
    r["n_vis_moved"] = int((tv & mv).sum()); r["n_good_moved"] = int((tracked & mv & (e < GOOD)).sum())
    r["n_missed_moved"] = int((tv & mv & ~pv).sum())
    r["err_tracked_moved"] = e[tracked & mv & np.isfinite(e)].tolist()
    # re-identification events
    ev = []
    for j in range(len(nodes)):
        hid = 0; last = t0
        for k in range(t0 + 1, T):
            if not vis[k, j]:
                hid += 1; continue
            if hid > 0:
                w = [kk for kk in range(k, min(T, k + REID_WINDOW + 3)) if vis[kk, j]][:REID_WINDOW]
                good = [kk for kk in w if V[kk, j] and E[kk, j] < GOOD]
                anyv = [kk for kk in w if V[kk, j]]
                out = "correct" if good else ("wrong" if anyv else "missed")
                moved = float(np.linalg.norm(X[k, j] - X[last, j]))     # displacement while hidden
                ev.append((hid, out, (good[0] - k) if good else -1, moved))
            hid = 0; last = k
    r["reid_events"] = ev
    return r


def episodes(n):
    d = np.load(os.path.join(ROOT, "experiments", "vr", f"{os.environ.get('STEP2_SPLIT', 'dev')}.npz"))
    names = [str(x) for x in d["names"]][:n]; L = d["length"]
    return [(nm, int(L[i])) for i, nm in enumerate(names)]


def cmd_run(tracker, n=10):
    from step2_render import render_video
    os.makedirs(OUT_DIR, exist_ok=True)
    trk = TRACKERS[tracker]()
    for name, L in episodes(n):
        txs = os.environ.get("STEP2_TEXTURES", ",".join(TEXTURES)).split(",")
        prs = os.environ.get("STEP2_PROTOCOLS", ",".join(PROTOCOLS)).split(",")
        todo = [(tx, pr) for tx in txs for pr in prs
                if not os.path.exists(os.path.join(OUT_DIR, f"{tracker}__{name}__{tx}__{pr}.json"))]
        for tx in sorted({t for t, _ in todo}):
            gt = render_video(name, tx)
            for pr in [p for t, p in todo if t == tx]:
                t0 = 0 if pr == "start" else int(0.4 * L)
                nodes = np.flatnonzero(gt["vis"][t0])
                frames = gt["rgb"][gt["stored"][t0]:]
                t1 = time.time()
                xy, v = trk.track(frames, gt["uv"][t0, nodes])
                sec = max(time.time() - t1, 1e-6)
                ks = gt["stored"][t0:] - gt["stored"][t0]
                np.savez_compressed(os.path.join(OUT_DIR, f"{tracker}__{name}__{tx}__{pr}.npz"),
                                    xy=xy[ks].astype(np.float32), vis=v[ks], nodes=nodes, t0=t0)
                r = score(gt, xy, v, t0, nodes)
                r.update(tracker=tracker, garment=name, texture=tx, protocol=pr, seconds=sec, video_frames=len(frames))
                json.dump(r, open(os.path.join(OUT_DIR, f"{tracker}__{name}__{tx}__{pr}.json"), "w"))
                ev = [x for x in r["reid_events"] if x[3] >= GOOD]; c = sum(x[1] == "correct" for x in ev)
                print(f"{tracker} {name} {tx:7s} {pr:5s} good(moved) {r['n_good_moved'] / max(r['n_vis_moved'], 1):.2f} "
                      f"missed {r['n_missed'] / max(r['n_vis'], 1):.2f} false-vis {r['n_false_vis'] / max(r['n_hid'], 1):.2f} "
                      f"re-ID(moved) {c}/{len(ev)} ({len(frames) / sec:.0f} fps)", flush=True)
            del gt


def cmd_obs():
    """Step 2d: 3-D observations for perception.filters.observe.Replay. For every saved tracker run (*.npz with the
    tracker's pixels at the stored frames from t0), back-project with the rendered depth (geometry only, so one render
    per garment serves all trackers and textures) and write *_obs.npz: P (frames, Q, 3) camera frame, vis, nodes, t0."""
    import glob
    from step2_render import render_video
    runs = sorted(f for f in glob.glob(os.path.join(OUT_DIR, "*.npz"))          # finished runs only (json written last)
                  if not f.endswith("_obs.npz") and os.path.exists(f[:-4] + ".json"))
    todo = [f for f in runs if not os.path.exists(f[:-4] + "_obs.npz")]
    by_g = {}
    for f in todo:
        by_g.setdefault(os.path.basename(f).split("__")[1], []).append(f)
    for g, fs in sorted(by_g.items()):
        gt = render_video(g, "plain")
        for f in fs:
            z = np.load(f); t0 = int(z["t0"]); xy = z["xy"]
            P = np.stack([backproject(xy[k], gt["depth"][gt["stored"][t0 + k]], gt["rgb"].shape[1]) for k in range(len(xy))])
            np.savez_compressed(f[:-4] + "_obs.npz", P=P.astype(np.float32), vis=z["vis"], nodes_global=z["nodes"], t0=t0)
        print(f"obs {g}: {len(fs)} runs", flush=True)
        del gt


def cmd_table():
    import glob
    R = [json.load(open(f)) for f in glob.glob(os.path.join(OUT_DIR, "*.json"))]
    out = {}
    for trk in sorted({r["tracker"] for r in R}):
        for tx in TEXTURES:
            for pr in PROTOCOLS + ("all",):
                S = [r for r in R if r["tracker"] == trk and r["texture"] == tx and (pr == "all" or r["protocol"] == pr)]
                if not S:
                    continue
                sm = lambda k: sum(r[k] for r in S)
                ev = [e for r in S for e in r["reid_events"]]
                err = np.concatenate([np.array(r["err_tracked"]) for r in S]) if S else np.zeros(0)
                errm = np.concatenate([np.array(r["err_tracked_moved"]) for r in S])
                reid = lambda E_: (sum(x[1] == "correct" for x in E_) / len(E_), len(E_)) if E_ else (float("nan"), 0)
                ev1 = [x for x in ev if x[3] >= GOOD]; ev2 = [x for x in ev if x[3] >= 2 * GOOD]
                row = dict(episodes=len(S), garments=len({r["garment"] for r in S}),
                           good_of_visible=sm("n_good") / max(sm("n_vis"), 1),
                           good_of_visible_moved=sm("n_good_moved") / max(sm("n_vis_moved"), 1),
                           missed_of_visible=sm("n_missed") / max(sm("n_vis"), 1),
                           false_vis_of_hidden=sm("n_false_vis") / max(sm("n_hid"), 1),
                           false_vis_near_share=sm("n_false_vis_near") / max(sm("n_false_vis"), 1),
                           err_good_moved_median=float(np.median(errm[errm < GOOD])) if (errm < GOOD).any() else float("nan"),
                           reid_all=reid(ev), reid_moved1=reid(ev1), reid_moved2=reid(ev2),
                           reid_moved1_wrong=sum(x[1] == "wrong" for x in ev1) / max(len(ev1), 1),
                           fps=float(np.mean([r["video_frames"] / r["seconds"] for r in S])))
                for lo, hi in BINS:
                    row[f"reid_moved1_hidden_{lo}_{hi if hi < 10 ** 6 else 'up'}"] = reid([x for x in ev1 if lo <= x[0] <= hi])
                out.setdefault(trk, {}).setdefault(tx, {})[pr] = row
                print(f"{trk:18s} {tx:7s} {pr:5s} n={row['episodes']:3d}  good(moved) {row['good_of_visible_moved']:.2f}  "
                      f"missed {row['missed_of_visible']:.2f}  false-vis {row['false_vis_of_hidden']:.2f} (near {row['false_vis_near_share']:.2f})  "
                      f"err {row['err_good_moved_median']:.2f}  re-ID all {row['reid_all'][0]:.2f}  moved>=1 {row['reid_moved1'][0]:.2f} "
                      f"(n={row['reid_moved1'][1]}, wrong {row['reid_moved1_wrong']:.2f})  moved>=2 {row['reid_moved2'][0]:.2f}  "
                      + " ".join(f"h{k.split('_', 4)[4]}:{v[0]:.2f}/{v[1]}" for k, v in row.items() if k.startswith("reid_moved1_hidden"))
                      + f"  {row['fps']:.0f} fps")
    json.dump(out, open(os.path.join(ROOT, "studies", "results", "step2_trackers.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        cmd_run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10)
    elif sys.argv[1] == "obs":
        cmd_obs()
    else:
        cmd_table()
