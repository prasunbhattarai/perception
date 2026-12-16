"""E0 (NEDO assessment, reports/NEDO assessment 2026-12-13.md section 10): does real cloth physics forecast HIDDEN
VR-Folding cloth better than the learned motion model (ParticleFormer), given the true state and the true grasps?

PRE-SET RULE (written 13 Dec 2026 before any run):
  data     dev 70 (motion model pfvr_p5_train_tshirt_nodev.pt never saw dev).
  windows  RELEASE: start at every frame where a hand lets go (grasp flag 1 -> 0); OTHER: every 10th frame (from 5),
           at least 3 frames away from a release. All start from the TRUE state (frames t0-1, t0).
  arms     PF   = ParticleFormer open-loop rollout on all 225 particles, true hand trajectory;
           VBD  = Newton VBD on the full sewn VR mesh (studies/garment_sim.GarmentSim defaults: stiff 5, bend 1,
                  friction 0.25, gravity, table), true initial velocity, grasped vertices (1.5 cm geodesic patch)
                  driven rigidly along the true grasp-vertex path; 5 sim frames (1/30 s) per VR frame (6 fps);
           HOLD = positions frozen at t0 (sanity floor).
  metric   mean error (spacings) of particles HIDDEN at t0+h, h in {5, 10, 30} (30 only for release windows);
           wrong layer = hidden particle estimate closer to a true particle > 3 geodesic spacings away than to its own.
  PASS     on RELEASE windows at h = 10: mean over garments of the per-garment mean error, VBD <= 0.90 x PF, and
           paired Wilcoxon over garments p < 0.05; AND on OTHER windows at h = 10: VBD <= 1.05 x PF.
  FAIL  -> close physics-in-the-forecast for VR-Folding (and with it NEDO's in-filter role).

VALIDITY FIX (added 13 Dec after a 1-video smoke run, BEFORE the dev run): with the default self-contact margin
(0.3 cm) a still VR cloth collapses ~2.1 cm in 3 sim frames (Obi keeps the layers ~1-2 cm apart). The contact
margin is therefore calibrated on STILL frames (no hand, truth motion < 0.1 cm/frame) of 5 official_val20 videos
(not dev): pick the margin in MARGINS with the lowest 2-frame drift from truth. Forecast error plays no part in the
choice. `calib` writes CALIB; `run` uses it (default margin if CALIB is missing). The pre-set rule is unchanged.

Usage: python -I studies/e0_physics_forecast.py calib
       python -I studies/e0_physics_forecast.py run [n_videos]     (resumes; per-video results in RES_DIR)
       python -I studies/e0_physics_forecast.py verdict
"""
import glob, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments")); sys.path.insert(0, ROOT)
RES_DIR = os.path.join(ROOT, "studies", "results", "e0_physics_forecast")
OUT = os.path.join(ROOT, "studies", "results", "e0_physics_forecast.json")
MODEL = os.path.join(ROOT, "experiments", "results", "pfvr_p5_train_tshirt_nodev.pt")
HZ = (5, 10, 30)
SIMF = 5                 # sim frames (1/30 s) per VR frame (frame_ids step 5)
Z_TABLE = 30.0
PATCH_CM = 1.5
CALIB = os.path.join(ROOT, "studies", "results", "e0_contact_calib.json")
MARGINS = (0.3, 0.75, 1.25, 2.0)          # cm; detection gap = 0.5 x margin
# second calibration round (thick margins exploded because same-panel neighbours interacted): margin with
# rest-shape contact exclusion radius = 2.5 x margin. Keys "m@x" = margin m, exclusion x.
MARGINS_X = ((1.0, 2.5), (2.0, 5.0))


BASE_CONTACT = None


def set_margin(GS, m, excl=None):
    global BASE_CONTACT
    if BASE_CONTACT is None:
        BASE_CONTACT = dict(GS.CONTACT)
    GS.CONTACT = dict(BASE_CONTACT, particle_self_contact_margin=float(m), particle_self_contact_gap=0.5 * float(m))
    if excl is not None:
        GS.CONTACT["particle_rest_shape_contact_exclusion_radius"] = float(excl)


def use_calib(GS):
    if os.path.exists(CALIB):
        c = json.load(open(CALIB)); set_margin(GS, c["chosen_margin"], c.get("chosen_exclusion"))
    return GS.CONTACT["particle_self_contact_margin"]
Z0 = 0.3                 # cm above the table for the lowest VR height


def raw_file(name):
    f = glob.glob(os.path.join(ROOT, "data_dl", "vrfolding", "*", name + ".npz"))
    return f[0]


def park(gpos, gflag):
    """Non-grasping hands sit at their last grasp position (first grasp before any), as the filter's episode.park."""
    g = gpos.copy(); T = len(g)
    for h in range(2):
        ok = gflag[:, h] & np.isfinite(g[:, h]).all(-1)
        if not ok.any():
            g[:, h] = 0.0; continue
        last = g[np.flatnonzero(ok)[0], h]
        for t in range(T):
            if ok[t]: last = g[t, h]
            else: g[t, h] = last
    return g


def windows(gflag, L):
    rel = sorted({t for h in range(2) for t in range(1, L) if gflag[t - 1, h] and not gflag[t, h]})
    rel = [t for t in rel if t + 10 < L]
    oth = [t for t in range(5, L - 10, 10) if all(abs(t - r) >= 3 for r in rel)]
    return rel, oth


def score(P, X, vis, geo):
    """P, X (225,3) predicted / true; hidden = ~vis. Returns (mean hidden error, wrong-layer share) or None."""
    hid = np.flatnonzero(~vis)
    if len(hid) == 0:
        return None
    e = np.linalg.norm(P[hid] - X[hid], axis=1)
    D = np.linalg.norm(P[hid][:, None] - X[None], axis=-1)            # (h, 225)
    far = geo[hid] > 3.0
    dfar = np.where(far, D, np.inf).min(1)
    return float(e.mean()), float((dfar < e).mean())


def run_video(k, d, pf, dev):
    import torch
    import garment_sim as GS
    from vrf_convert import fps
    name = str(d["names"][k]); L = int(d["length"][k]); s = float(d["spacing"][k])
    X, vis, geo, gflag = d["X"][k, :L], d["vis"][k, :L], d["geo"][k], d["gflag"][k, :L]
    raw = np.load(raw_file(name)); V = raw["verts"].astype(np.float64); F = raw["faces"].astype(np.int32); grip = raw["grip"]
    assert len(V) == L, (name, len(V), L)
    pidx = fps(V[0], 225)
    y_tab = V[..., 1].min(); cx, cz = V[0, :, 0].mean(), V[0, :, 2].mean()
    to_cam = lambda U: np.stack([(U[..., 0] - cx) / s, (U[..., 2] - cz) / s, Z_TABLE - (U[..., 1] - y_tab) / s], -1)
    chk = np.abs(to_cam(V[:, pidx]) - X).max()
    assert chk < 1e-3, ("conversion mismatch", name, chk)
    mx, mz = V[0, :, 0].mean(), V[0, :, 2].mean()
    to_sim = lambda U: np.stack([(U[..., 0] - mx) * 100, (U[..., 2] - mz) * 100, (U[..., 1] - y_tab) * 100 + Z0], -1)
    from_sim = lambda P: np.stack([P[..., 0] / 100 + mx, (P[..., 2] - Z0) / 100 + y_tab, P[..., 1] / 100 + mz], -1)
    rel, oth = windows(gflag, L)
    gp = park(d["gpos"][k, :L].astype(np.float64), gflag)
    use_calib(GS)
    sim = GS.GarmentSim(V[0], F)
    Ps = to_sim(V)                                              # (L, Vn, 3) cm, true path in sim frame
    dtv = SIMF / GS.FPS
    out = []
    for kind, starts in (("release", rel), ("other", oth)):
        for t0 in starts:
            H = min(30 if kind == "release" else 10, L - 1 - t0)
            rec = {"kind": kind, "t0": int(t0), "H": int(H)}
            # --- PF open-loop
            with torch.no_grad():
                tt = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=dev)[None]
                R = pf.rollout(tt(X[t0 - 1]), tt(X[t0]), tt(gp[t0:t0 + H + 1]), tt(gflag[t0:t0 + H].astype(np.float32)), k=H)
                R = R[0].cpu().numpy()
            # --- VBD
            t = time.time()
            sim.release()
            sim.set_positions(Ps[t0])
            vel = (Ps[t0] - Ps[t0 - 1]) / dtv
            sim.state.particle_qd.assign(np.asarray(vel, np.float32)[sim.keep])
            cur = None; anchor = None; VB = []
            for j in range(H):
                t_a, t_b = t0 + j, t0 + j + 1
                held = tuple(int(v) for v in grip[t_a] if v >= 0)
                if held != cur:
                    if held:
                        q = sim.positions()
                        patches = [sim.geo_patch(v, PATCH_CM) for v in held]
                        ids = np.concatenate(patches); src = np.concatenate([[n] * len(p) for n, p in enumerate(patches)])
                        sim.grab(ids)
                        anchor = (q[ids].copy(), src, [Ps[t_a, v].copy() for v in held], list(held))
                    else:
                        sim.release(); anchor = None
                    cur = held
                for m in range(SIMF):
                    if anchor is not None:
                        q0, src, g0, hv = anchor
                        a = (m + 1) / SIMF
                        tg = np.stack([q0[i] + (Ps[t_a, hv[src[i]]] * (1 - a) + Ps[t_b, hv[src[i]]] * a) - g0[src[i]]
                                       for i in range(len(q0))])
                        P = sim.frame(tg)
                    else:
                        P = sim.frame()
                VB.append(to_cam(from_sim(P))[pidx])
            rec["vbd_s"] = round(time.time() - t, 2)
            VB = np.array(VB)
            for h in HZ:
                if h > H: continue
                ta = t0 + h
                for arm, Pred in (("PF", R[h - 1]), ("VBD", VB[h - 1]), ("HOLD", X[t0])):
                    sc = score(Pred, X[ta], vis[ta], geo)
                    if sc is not None:
                        rec[f"{arm}_h{h}"] = sc
                rec["vbd_finite"] = bool(np.isfinite(VB).all())
            out.append(rec)
    return {"name": name, "windows": out}


def cmd_run(n=None):
    import torch
    from perception.models import particleformer as PFm
    os.makedirs(RES_DIR, exist_ok=True)
    d = np.load(os.path.join(ROOT, "experiments", "vr", "dev.npz"))
    dev = "cuda"
    pf = PFm.load("pfs", MODEL, use_vel=PFm.uses_velocity(MODEL)).eval()
    N = len(d["names"]) if n is None else int(n)
    t_all = time.time()
    for k in range(N):
        fn = os.path.join(RES_DIR, f"{d['names'][k]}.json")
        if os.path.exists(fn):
            continue
        t = time.time()
        r = run_video(k, d, pf, dev)
        json.dump(r, open(fn, "w"))
        nr = sum(w["kind"] == "release" for w in r["windows"])
        print(f"{k+1}/{N} {r['name']} windows {len(r['windows'])} (release {nr}) {time.time()-t:.0f}s total {time.time()-t_all:.0f}s",
              flush=True)


def cmd_calib():
    import garment_sim as GS
    v = np.load(os.path.join(ROOT, "experiments", "vr", "official_val20.npz"))
    names = [str(n) for n in v["names"][:5]]
    res = json.load(open(CALIB))["by_margin"] if os.path.exists(CALIB) else {}
    for m in list(MARGINS) + list(MARGINS_X):
        key = f"{m[0]}@{m[1]}" if isinstance(m, tuple) else str(m)
        if key in res:
            continue
        set_margin(GS, *(m if isinstance(m, tuple) else (m,))); errs = []
        for name in names:
            raw = np.load(raw_file(name)); V = raw["verts"].astype(np.float64); F = raw["faces"].astype(np.int32)
            grip = raw["grip"]; L = len(V); y_tab = V[..., 1].min(); mx, mz = V[0, :, 0].mean(), V[0, :, 2].mean()
            Ps = np.stack([(V[..., 0] - mx) * 100, (V[..., 2] - mz) * 100, (V[..., 1] - y_tab) * 100 + Z0], -1)
            still = [t for t in range(1, L - 2) if (grip[t:t + 3] < 0).all()
                     and np.linalg.norm(Ps[t + 2] - Ps[t], axis=1).mean() < 0.2]
            still = still[::max(1, len(still) // 4)][:4]
            sim = GS.GarmentSim(V[0], F)
            for t in still:
                sim.set_positions(Ps[t])
                sim.state.particle_qd.assign(np.asarray((Ps[t] - Ps[t - 1]) / (SIMF / GS.FPS), np.float32)[sim.keep])
                for _ in range(2 * SIMF):
                    P = sim.frame()
                errs.append(float(np.linalg.norm(P - Ps[t + 2], axis=1).mean()))
        res[key] = {"drift_cm": float(np.mean(errs)), "n": len(errs)}
        print(f"margin {m} cm: 2-frame drift {np.mean(errs):.3f} cm over {len(errs)} still frames", flush=True)
    best = min(res, key=lambda k: res[k]["drift_cm"])
    bm, bx = (best.split("@") + [None])[:2]
    json.dump({"videos": names, "by_margin": res, "chosen_margin": float(bm),
               "chosen_exclusion": None if bx is None else float(bx)}, open(CALIB, "w"), indent=1)
    print("chosen margin", best)


def cmd_verdict():
    from scipy.stats import wilcoxon
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES_DIR, "*.json")))]
    res = {"n_garments": len(R), "table": {}}
    for kind in ("release", "other"):
        for h in HZ:
            per = {a: [] for a in ("PF", "VBD", "HOLD")}; wl = {a: [] for a in per}
            for r in R:
                W = [w for w in r["windows"] if w["kind"] == kind and all(f"{a}_h{h}" in w for a in per)]
                if not W: continue
                for a in per:
                    per[a].append(np.mean([w[f"{a}_h{h}"][0] for w in W])); wl[a].append(np.mean([w[f"{a}_h{h}"][1] for w in W]))
            if not per["PF"]: continue
            row = {a: {"err": float(np.mean(per[a])), "wrong_layer": float(np.mean(wl[a]))} for a in per}
            row["n_garments"] = len(per["PF"])
            row["n_windows"] = int(sum(1 for r in R for w in r["windows"] if w["kind"] == kind and f"PF_h{h}" in w))
            row["VBD_over_PF"] = float(np.mean(per["VBD"]) / np.mean(per["PF"]))
            row["VBD_better_garments"] = float(np.mean(np.array(per["VBD"]) < np.array(per["PF"])))
            row["p_wilcoxon"] = float(wilcoxon(per["VBD"], per["PF"]).pvalue) if len(per["PF"]) > 5 else None
            res["table"][f"{kind}_h{h}"] = row
            print(f"{kind:8s} h{h:<2d} n={row['n_garments']:2d}/{row['n_windows']:4d}  PF {row['PF']['err']:.3f} "
                  f"(WL {row['PF']['wrong_layer']:.2f})  VBD {row['VBD']['err']:.3f} (WL {row['VBD']['wrong_layer']:.2f})  "
                  f"HOLD {row['HOLD']['err']:.3f}  VBD/PF {row['VBD_over_PF']:.3f}  p {row['p_wilcoxon']}")
    r10, o10 = res["table"].get("release_h10"), res["table"].get("other_h10")
    ok = bool(r10 and o10 and r10["VBD_over_PF"] <= 0.90 and r10["p_wilcoxon"] is not None and r10["p_wilcoxon"] < 0.05
              and o10["VBD_over_PF"] <= 1.05)
    res["verdict"] = "PASS" if ok else "FAIL"
    print("VERDICT:", res["verdict"])
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else "run"
    if c == "run":
        cmd_run(sys.argv[2] if len(sys.argv) > 2 else None)
    elif c == "calib":
        cmd_calib()
    elif c == "verdict":
        cmd_verdict()
