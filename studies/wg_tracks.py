"""Whole-garment TAPNext++ tracks (13 Dec 2026; follow-up of studies/wg_check.py GO).

Every particle that is ever visible gets ONE query, at the stored frame where it first becomes visible, at its true
pixel there (the same privilege as today's t0 queries, which are true pixels at t0). TAPNext++ online supports late
queries: tapnet/tapnext/tapnext_torch.py embed_queries inserts a query token when (query time - state.step) == 0 and
'unknown' tokens before it, so one streaming pass per video tracks all particles. Before its first appearance a
particle is reported not visible. Particles never visible get no query (reported not visible throughout).

Output (start protocol only): studies/results/step2_wg/tapnextpp__<name>__pattern__start.npz (xy, vis on stored frames,
nodes = 0..224, birth) and *_obs.npz (P, vis, nodes_global, t0) in the format perception.filters.observe.Replay reads.

Usage: STEP2_SPLIT=<split> python -I studies/wg_tracks.py run [n]      (resumes; skips videos already done)
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
OUT_DIR = os.path.join(ROOT, "studies", "results", "step2_wg")


def track_late(trk, frames, uv_birth, t_birth):
    """frames (T,H,W,3) RGB; uv_birth (Q,2) display pixels; t_birth (Q,) VIDEO frame index of each query."""
    import torch
    sys.path.insert(0, os.path.join(ROOT, "third_party", "tapnet"))
    from tapnet.tapnextpp.votsp2026 import utils
    M = trk.m; dev = M.device
    xy, vis, st = [], [], None
    for t, f in enumerate(frames):
        bgr = np.ascontiguousarray(f[..., ::-1]); h, w = bgr.shape[:2]
        frame_t = utils.preprocess_frame(bgr, dev, M.input_resolution)
        q_t = None
        if t == 0:
            mp = utils.display_to_model(uv_birth.astype(np.float32), h, w, M.MODEL_SIZE)
            q = np.zeros((len(mp), 3), np.float32); q[:, 0] = t_birth; q[:, 1] = mp[:, 1]; q[:, 2] = mp[:, 0]
            q_t = torch.from_numpy(q).to(dev)[None]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            tracks, _, vis_logits, st = M._model(video=frame_t, query_points=q_t, state=st)
        p = tracks[0, 0].cpu().float().numpy()[:, ::-1].copy()
        xy.append(utils.model_to_display(p, h, w, M.MODEL_SIZE)); vis.append((vis_logits[0, 0, :, 0] > 0).cpu().numpy())
    return np.stack(xy), np.stack(vis)


def cmd_run(n=10 ** 6):
    import step2_trackers as S2
    from step2_render import render_video
    os.makedirs(OUT_DIR, exist_ok=True)
    split = os.environ.get("STEP2_SPLIT", "official_val20")
    d = np.load(os.path.join(ROOT, "experiments", "vr", f"{split}.npz"))
    names = [str(x) for x in d["names"]][:int(n)]
    trk = S2.TAPNextPP()
    for k, name in enumerate(names):
        base = os.path.join(OUT_DIR, f"tapnextpp__{name}__pattern__start")
        if os.path.exists(base + "_obs.npz"):
            continue
        t1 = time.time()
        gt = render_video(name, "pattern")
        vis_gt, st = gt["vis"], gt["stored"]
        Q = vis_gt.shape[1]; ever = vis_gt.any(0)
        kb = np.where(ever, vis_gt.argmax(0), -1)                           # stored frame of first appearance
        ids = np.flatnonzero(ever)
        uv = gt["uv"][kb[ids], ids]; tb = st[kb[ids]]
        xy_v, v_v = track_late(trk, gt["rgb"], uv, tb)
        xy = np.full((len(st), Q, 2), np.nan, np.float32); v = np.zeros((len(st), Q), bool)
        xy[:, ids] = xy_v[st]; v[:, ids] = v_v[st]
        v &= (np.arange(len(st))[:, None] >= kb[None]) & ever[None]        # nothing before first appearance
        P = np.stack([S2.backproject(np.nan_to_num(xy[i], nan=-1e4), gt["depth"][st[i]], gt["rgb"].shape[1])
                      for i in range(len(st))])
        nodes = np.arange(Q)
        np.savez_compressed(base + ".npz", xy=xy, vis=v, nodes=nodes, t0=0, birth=kb)
        np.savez_compressed(base + "_obs.npz", P=P.astype(np.float32), vis=v, nodes_global=nodes, t0=0)
        late = (kb > 0)
        err = np.linalg.norm(P - gt["X"], axis=-1); hv = v & vis_gt
        good = lambda m: float((err[m] < 1.0).mean()) if m.any() else float("nan")
        print(f"{k+1}/{len(names)} {name}: Q {Q}, ever visible {ever.mean():.0%}, late {late.mean():.0%} | "
              f"good while visible: t0-set {good(hv & ~late[None])}, late {good(hv & late[None])} | "
              f"false-visible late {float((v & ~vis_gt & late[None]).sum() / max((~vis_gt & late[None]).sum(), 1)):.2f} "
              f"({time.time()-t1:.0f}s)", flush=True)
        del gt


if __name__ == "__main__":
    {"run": cmd_run}[sys.argv[1]](*sys.argv[2:])
