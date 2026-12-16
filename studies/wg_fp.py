"""Whole-garment tracks with FILTER-PLACED late queries (14 Dec 2026; removes the true-pixel shortcut of wg_tracks.py).

wg_tracks.py started a tracker on every late particle at its TRUE pixel at its TRUE first appearance. Here no truth
is used to place late queries:
  1. Base estimate: today's realistic filter run (t0-visible particles only; studies/results/e2_estimates/<split>),
     completed to the whole garment by LBS (the E2 winner). Causal: frame k uses only the filter mean at frame k.
  2. Every hidden-at-t0 particle is projected into the camera. It is "predicted visible" at frame k when its pixel is
     on a rendered surface and its estimated depth is not more than TAU spacings behind the depth map there
     (perfect depth, as in every official number here).
  3. Born at the PERSIST-th consecutive predicted-visible frame, with a query at its PREDICTED pixel at that frame.
     The tracker then follows whatever cloth is at that pixel and reports it as that particle.
t0-visible particles keep their true-pixel t0 queries, exactly as in today's system and in wg_tracks.py.
Nothing else changes (same TAPNext++ pass, same sceptical gate downstream).

REVISED 14 Dec, after the first calibration video and BEFORE any filter run (diagnostic: scratchpad fp_diag.py):
  the depth test alone cannot separate "newly visible" from "just under the top layer" (layer gap ~0.6 sp, estimate
  error ~0.3-0.5 sp): only 4-6 of 104-119 births were good. Added an OWNERSHIP test: the surface point at the
  predicted pixel must be farther than OWN spacings from every point today's tracker currently reports visible
  (base TAPNext++ replay, studies/results/step2; causal). Best single-video precision was 0.56 at 16% recall, so a
  birth-quality criterion would choose "almost no births". The rule is therefore chosen by the downstream VAL
  whole-garment score, among three PRE-SET rules (retrained model acc_A1offN_wg.pt, the chosen WG model):
      A  OWN 1.0, TAU 0.5      B  OWN 1.5, TAU 0.5      C  OWN 0.5, TAU 0.5        (PERSIST 2 for all)
  The best val rule is opened ONCE on the official test. `calib` still prints birth quality for the record.

Usage: python -I studies/wg_fp.py calib                         (official_val20, writes studies/results/wg_fp_calib.json)
       STEP2_SPLIT=<split> python -I studies/wg_fp.py run <A|B|C>   (tracks into studies/results/step2_wgfp<rule>; resumes)
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
OUT_ROOT = os.path.join(ROOT, "studies", "results")
BASE_OBS = os.path.join(ROOT, "studies", "results", "step2")
CALIB = os.path.join(ROOT, "studies", "results", "wg_fp_calib.json")
RULES = {"A": (1.0, 0.5), "B": (1.5, 0.5), "C": (0.5, 0.5)}          # name -> (OWN, TAU) in spacings
LEARNED = {"L3": 0.3, "L5": 0.5, "L7": 0.7}                          # studies/wg_birth.py detector, threshold
PERSIST = 2
out_dir = lambda rule: os.path.join(OUT_ROOT, f"step2_wgfp{rule}")


def base_obs(name):
    d = np.load(os.path.join(BASE_OBS, f"tapnextpp__{name}__pattern__start_obs.npz"))
    return d["P"], d["vis"]


def lbs_track(name, split):
    """Whole-garment camera-frame estimate (spacing units) of the 225 particles on every filter frame, from the
    base filter run + LBS. Returns dict k (stored frame) -> (225, 3)."""
    import e2_completion as E2
    from step2_render import raw_path
    from vrf_convert import fps
    from scipy.spatial import cKDTree
    z = np.load(os.path.join(E2.EST, split, f"{name}.npz"))
    nodes, t0, T, M = z["nodes"], int(z["t0"]), z["t"], z["mean"].astype(np.float64)
    raw = np.load(raw_path(name)); V = raw["verts"].astype(np.float64); F = raw["faces"].astype(np.int64)
    pidx = fps(V[0], 225); tv = pidx[nodes]
    s = np.median(cKDTree(V[0, pidx]).query(V[0, pidx], 2)[0][:, 1])
    y_tab = V[..., 1].min(); cx, cz = V[0, :, 0].mean(), V[0, :, 2].mean()
    to_unity = lambda C: np.stack([C[..., 0] * s + cx, (E2.Z_TABLE - C[..., 2]) * s + y_tab, C[..., 1] * s + cz], -1)
    to_cam = lambda U: np.stack([(U[..., 0] - cx) / s, (U[..., 2] - cz) / s, E2.Z_TABLE - (U[..., 1] - y_tab) / s], -1)
    knn, w, nb, _ = E2.lbs_setup(V[0], F.astype(np.int32), tv, s)
    U0, P0 = V[t0], V[t0][tv]
    out = {}
    for k in np.argsort(T):
        L = E2.lbs(U0, P0, to_unity(M[k]), knn, w, nb)
        out[int(T[k])] = to_cam(L[pidx])
    return out, nodes


ORACLE = ("OT", "OW", "OP", "OTP")   # diagnostic only (val): rule A with one truth ingredient; needs GT set by cmd_run
GT = {}


def oracle_births(rule, est, t0_vis, depth, stored, size, obs, persist):
    """OT  true first-appearance frame for rule-A-born particles that are ever visible; our predicted pixel then.
    OW  rule A's who and when; the TRUE pixel of the particle at the birth frame.
    OP  rule A's births minus particles that are never visible (true WHO filter on our births).
    OTP every ever-visible late particle, born at its true first appearance; our predicted pixel then."""
    from step2_render import FOCAL
    kb, uv = births(est, t0_vis, depth, stored, size, "A", obs, persist)
    vis = GT["vis"]; ever = vis.any(0); first = np.where(ever, vis.argmax(0), -1); late = ~t0_vis
    f = FOCAL * size / 512
    proj = lambda k, i: f * est[k][i][:2] / est[k][i][2] + size / 2
    born = (kb > 0) & late
    if rule == "OW":
        for i in np.flatnonzero(born):
            uv[i] = GT["uv"][kb[i], i]
    elif rule == "OT":
        for i in np.flatnonzero(born & ever):
            kb[i] = first[i]; uv[i] = proj(kb[i], i)
    elif rule == "OP":
        kb[born & ~ever] = -1; uv[born & ~ever] = np.nan
    elif rule == "OTP":
        kb[late] = -1; uv[late] = np.nan
        for i in np.flatnonzero(late & ever):
            kb[i] = first[i]; uv[i] = proj(kb[i], i)
    return kb, uv


GTMESH = {}     # set by cmd_run for rule AZ: name, split (to rebuild the estimated full mesh), Vc0, F, pidx


def owner_births(est, t0_vis, depth, stored, size, obs, persist):
    """AZ (16 Dec; reports/Beat EPFL plan 2026-12-16.md section 6): rule A births, then at each birth pixel render the
    FILTER'S estimated whole-garment mesh (garment coordinates, z-buffer) and take the particle on top there (nearest
    particle in the flat layout on that panel). If it is a t0-tracked particle, the 'new cloth' is cloth we already
    track: no birth. Otherwise the birth is labelled with that top particle (once per particle). Causal: frame-k
    estimate only. No truth used."""
    import gcoord_data as GD, gcoord_render as G, step2_render as R
    kb, uv = births(est, t0_vis, depth, stored, size, "A", obs, persist)
    meshes = GD.est_meshes(GTMESH["name"], GTMESH["split"])
    Vc0, F, pidx = GTMESH["Vc0"], GTMESH["F"], GTMESH["pidx"]
    uvc, _ = R.uv_and_panels(Vc0, F); pg, _ = G.particle_gc(Vc0[None], F, pidx)
    rend = G.GCRenderer(size); cache = {}
    nkb = np.where(t0_vis, 0, -1); nuv = np.full_like(uv, np.nan)
    order = np.argsort(np.where(kb > 0, kb, 10 ** 9))
    for i in order:
        if kb[i] <= 0 or t0_vis[i]:
            continue
        k = int(kb[i])
        if k not in cache:
            cache[k] = G.atlas_to_gc(rend.frame(meshes[k], F, uvc, [])[0])
        u = np.round(uv[i]).astype(int)
        if not ((u >= 0).all() and (u < size).all()):
            continue
        lab = cache[k][u[1], u[0]]
        if not np.isfinite(lab).all():
            continue
        c = np.flatnonzero(pg[:, 2] == lab[2])
        q = c[np.argmin(np.linalg.norm(pg[c, :2] - lab[:2], axis=1))]
        if t0_vis[q] or nkb[q] >= 0:
            continue
        nkb[q] = k; nuv[q] = uv[i]
    return nkb, nuv


def births(est, t0_vis, depth, stored, size, rule, obs, persist=PERSIST):
    """est: dict k -> (225,3); depth: video depth frames; obs = (P, vis) of today's tracker (t0 set).
    Returns kb (225,) stored birth frame (-1 none), uv (225,2)."""
    from step2_render import FOCAL
    import step2_trackers as S2
    from scipy.spatial import cKDTree
    if rule in ORACLE:
        return oracle_births(rule, est, t0_vis, depth, stored, size, obs, persist)
    if rule == "AZ":                                                 # rule A births, owner check on the estimated mesh
        return owner_births(est, t0_vis, depth, stored, size, obs, persist)
    if rule == "AS1":                                                # rule A births, query snapped (studies/wg_snap.py)
        import wg_snap as SN
        kb, uvb = births(est, t0_vis, depth, stored, size, "A", obs, persist)
        return kb, SN.snap_births(kb, uvb, est, t0_vis, depth, stored, size, obs, None, "S1")
    if rule in LEARNED:
        import wg_birth as WB
        return WB.births_learned(est, t0_vis, depth, stored, size, LEARNED[rule], obs, persist)
    own, tau = RULES[rule]; OP, OV = obs
    f = FOCAL * size / 512
    Q = len(t0_vis); kb = np.full(Q, -1); uvb = np.full((Q, 2), np.nan); run = np.zeros(Q, int)
    kb[t0_vis] = 0
    for k in sorted(est):
        if k == 0:
            continue
        C = est[k]; uv = f * C[:, :2] / C[:, 2:3] + size / 2
        u = np.round(uv).astype(int); ok = (u >= 0).all(1) & (u < size).all(1) & (C[:, 2] > 0)
        d = np.full(Q, np.inf); d[ok] = depth[stored[k]][u[ok, 1], u[ok, 0]]
        S = S2.backproject(uv, depth[stored[k]], size)
        ob = OP[k][OV[k]] if k < len(OP) else np.zeros((0, 3)); ob = ob[np.isfinite(ob).all(1)]
        dist = cKDTree(ob).query(np.nan_to_num(S, nan=1e6))[0] if len(ob) else np.full(Q, np.inf)
        pv = ok & np.isfinite(d) & (C[:, 2] <= d + tau) & (dist > own)
        run = np.where(pv, run + 1, 0)
        new = (kb < 0) & (run >= persist)
        kb[new] = k; uvb[new] = uv[new]
    return kb, uvb


def cmd_calib():
    import step2_trackers as S2
    from step2_render import render_video
    split = "official_val20"
    import e2_completion as E2
    names = sorted(os.path.basename(f)[:-4] for f in os.listdir(os.path.join(E2.EST, split)))
    stats = {t: dict(good=0, bad=0, born=0) for t in RULES}; late_vis_total = 0
    for n, name in enumerate(names):
        t1 = time.time()
        gt = render_video(name, "pattern"); est, _ = lbs_track(name, split)
        C0 = est[min(est)]; chk = float(np.linalg.norm(C0 - gt["X"][min(est)], axis=1).mean())
        t0v = gt["vis"][0]; late_vis_total += int((~t0v & gt["vis"].any(0)).sum())
        obs = base_obs(name)
        for tau in RULES:
            kb, uv = births(est, t0v, gt["depth"], gt["stored"], gt["rgb"].shape[1], tau, obs)
            ids = np.flatnonzero((kb > 0) & ~t0v)
            for i in ids:
                k = kb[i]; P = S2.backproject(uv[i][None], gt["depth"][gt["stored"][k]], gt["rgb"].shape[1])[0]
                g = bool(gt["vis"][k, i]) and np.isfinite(P).all() and np.linalg.norm(P - gt["X"][k, i]) < 1.0
                stats[tau]["good" if g else "bad"] += 1
            stats[tau]["born"] += len(ids)
        print(f"{n+1}/{len(names)} {name}: frame check (estimate vs truth at first frame) {chk:.2f} sp | "
              + " ".join(f"rule {t}: born {stats[t]['born']} good {stats[t]['good']}" for t in RULES)
              + f" ({time.time()-t1:.0f}s)", flush=True)
        del gt
    res = dict(stats=stats, late_ever_visible=late_vis_total, rules=RULES, persist=PERSIST)
    json.dump(res, open(CALIB, "w"), indent=1)
    for t in RULES:
        v = stats[t]
        print(f"rule {t} {RULES[t]}: births {v['born']} (of {late_vis_total} late particles that are ever visible), "
              f"good {v['good']} ({v['good']/max(v['born'],1):.0%}), bad {v['bad']}")


def cmd_run(rule, n=10 ** 6):
    import step2_trackers as S2
    import wg_tracks as WT
    from step2_render import render_video
    OUT_DIR = out_dir(rule); os.makedirs(OUT_DIR, exist_ok=True)
    split = os.environ.get("STEP2_SPLIT", "official_val20")
    import e2_completion as E2
    d = np.load(os.path.join(ROOT, "experiments", "vr", f"{split}.npz"))
    names = [str(x) for x in d["names"] if os.path.exists(os.path.join(E2.EST, split, f"{x}.npz"))][:int(n)]
    todo = [x for x in names if not os.path.exists(os.path.join(OUT_DIR, f"tapnextpp__{x}__pattern__start_obs.npz"))]
    if not todo:
        print(f"filter-placed tracks {split}: rule {rule} already done ({len(names)} videos)", flush=True); return
    trk = S2.TAPNextPP()
    print(f"filter-placed tracks {split}: {len(names)} videos, rule {rule} {RULES.get(rule, LEARNED.get(rule, 'A + snap S1' if rule == 'AS1' else ('A + owner check' if rule == 'AZ' else 'oracle diagnostic')))}", flush=True)
    for k, name in enumerate(names):
        base = os.path.join(OUT_DIR, f"tapnextpp__{name}__pattern__start")
        if os.path.exists(base + "_obs.npz"):
            continue
        t1 = time.time()
        gt = render_video(name, "pattern"); st = gt["stored"]; size = gt["rgb"].shape[1]
        est, _ = lbs_track(name, split)
        GT.clear(); GT.update(vis=gt["vis"], uv=gt["uv"])               # used only by the ORACLE diagnostic rules
        if rule == "AZ":
            import step2_render as R_
            _Vc, _F, _g, _pidx, _s = R_.load_mesh(name)
            GTMESH.update(name=name, split=split, Vc0=_Vc[0], F=_F, pidx=_pidx)       # frame-0 template only
        t0v = gt["vis"][0]                                           # t0 queries: true pixels, as today
        kb, uvb = births(est, t0v, gt["depth"], st, size, rule, base_obs(name))
        uvb[t0v] = gt["uv"][0, t0v]
        ids = np.flatnonzero(kb >= 0); Q = len(t0v)
        xy_v, v_v = WT.track_late(trk, gt["rgb"], uvb[ids], st[kb[ids]])
        xy = np.full((len(st), Q, 2), np.nan, np.float32); v = np.zeros((len(st), Q), bool)
        xy[:, ids] = xy_v[st]; v[:, ids] = v_v[st]
        v &= (np.arange(len(st))[:, None] >= kb[None]) & (kb >= 0)[None]
        P = np.stack([S2.backproject(np.nan_to_num(xy[i], nan=-1e4), gt["depth"][st[i]], size) for i in range(len(st))])
        nodes = np.arange(Q)
        np.savez_compressed(base + ".npz", xy=xy, vis=v, nodes=nodes, t0=0, birth=kb, rule=rule)
        np.savez_compressed(base + "_obs.npz", P=P.astype(np.float32), vis=v, nodes_global=nodes, t0=0)
        late = ~t0v; vg = gt["vis"]; err = np.linalg.norm(P - gt["X"], axis=-1); hv = v & vg
        good = lambda m: float((err[m] < 1.0).mean()) if m.any() else float("nan")
        lv = late & vg.any(0)
        print(f"{k+1}/{len(names)} {name}: late ever-visible {int(lv.sum())}, born {int(((kb > 0) & late).sum())} "
              f"(of those ever visible {int(((kb > 0) & lv).sum())}) | good while visible: t0-set {good(hv & t0v[None]):.2f}, "
              f"late {good(hv & late[None]):.2f} | late reported visible but hidden "
              f"{float((v & ~vg & late[None]).sum() / max((v & late[None]).sum(), 1)):.2f} ({time.time()-t1:.0f}s)", flush=True)
        del gt


if __name__ == "__main__":
    {"calib": cmd_calib, "run": cmd_run}[sys.argv[1]](*sys.argv[2:])
