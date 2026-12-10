"""10 Dec 2026 (user request): run the official test with an ESTIMATED hand position instead of ground truth.

Vision hand tracker on the rendered video the point tracker sees (studies/step2_render.py): hands are drawn as
skin-coloured vertical arms (cylinders, radius ARM_R = 1.2 sp) reaching down to the grasp point. The tracker uses only
the RGB image and the depth image (the same ideal depth camera as everywhere else), never the true hand position:
  1. skin pixels: colour ratio test (the renderer scales the skin colour by shading only, so r/g and r/b are constant);
  2. back-project skin pixels with depth -> 3-D points on the arm wall;
  3. cluster the points in x-y (one cluster per hand, link distance 1.0 sp); for each cluster fit a circle of known
     radius 1.2 sp -> arm axis (x, y); grasp height z = deepest arm pixel + 0.5 sp (the arm ends 0.5 above the grasp);
  4. hand slots: clusters are matched to last frame's hands by x-y distance; grasp flag = hand found this frame.
Known optimism (stated): the renderer draws a hand ONLY while it grasps, so grasp timing comes for free from
visibility; real hands are visible when not grasping and must be classified. Hand shape is an idealised cylinder.
Commands: estimate (all official-test videos -> studies/results/hands_est/<video>.npz, + accuracy vs truth)
          run (official test with estimated hands; same setting as studies/official_bench.py) | table
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import official_bench as OB

ROOT = OB.ROOT
SPLIT = os.environ.get("HAND_SPLIT", OB.TEST)            # tuning/diagnosis on official_val20, final run on official_test
VER = os.environ.get("HAND_VER", "")                     # "" = v1 tracker (10 Dec, first run); "v2" = improved
OUT = os.path.join(ROOT, "studies", "results", "hands_est" + (f"_{VER}" if VER else "") + ("" if SPLIT == OB.TEST else f"_{SPLIT}"))
RES = os.path.join(ROOT, "studies", "results", "hand_tracker" + (f"_{os.environ.get('HAND_VER')}" if os.environ.get("HAND_VER") else "") + ".json")
SKIN = np.array([0.87, 0.67, 0.55]); ARM_R = 1.2


def skin_mask(rgb, tol=1.6):
    """The renderer outputs SKIN * shade (shade 0.35..1) rounded to 8 bits: given red, green and blue must match the
    implied shade within rounding (tol in 8-bit levels)."""
    c = rgb.astype(np.float64)
    k = c[..., 0] / (SKIN[0] * 255.0)
    ok = (k > 0.33) & (k < 1.02)
    return ok & (np.abs(c[..., 1] - k * SKIN[1] * 255) < tol) & (np.abs(c[..., 2] - k * SKIN[2] * 255) < tol)


def fit_circle_fixed_r(xy, r=ARM_R):
    from scipy.optimize import least_squares
    c0 = xy.mean(0)
    res = least_squares(lambda c: np.linalg.norm(xy - c, axis=1) - r, c0)
    return res.x


def detect(rgb, depth, f, size):
    m = skin_mask(rgb) & np.isfinite(depth)
    if m.sum() < 150:
        return []
    v, u = np.nonzero(m); z = depth[v, u]
    P = np.c_[(u + 0.5 - size / 2) * z / f, (v + 0.5 - size / 2) * z / f, z]
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    if len(P) > 4000:
        P = P[np.random.default_rng(0).choice(len(P), 4000, replace=False)]
    import scipy.sparse as sps
    try:
        pairs = cKDTree(P[:, :2]).query_pairs(1.0, output_type="ndarray")
        A = sps.coo_matrix((np.ones(len(pairs), np.float32), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P)))
        n, lab = connected_components(A, directed=False)
    except MemoryError:                                    # 10 Dec: a huge arm blob (millions of pairs) on a low-memory
        P = P[np.random.default_rng(1).choice(len(P), min(len(P), 1500), replace=False)]   # machine: fewer points,
        pairs = cKDTree(P[:, :2]).query_pairs(1.0, output_type="ndarray")              # only for such frames
        A = sps.coo_matrix((np.ones(len(pairs), np.float32), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P)))
        n, lab = connected_components(A, directed=False)
    hands = []
    for k in range(n):
        Q = P[lab == k]
        if len(Q) < 50:
            continue
        deep = Q[Q[:, 2] >= Q[:, 2].max() - 1.0]
        cxy = fit_circle_fixed_r(deep[:, :2]) if len(deep) >= 5 else deep[:, :2].mean(0)
        hands.append(np.array([cxy[0], cxy[1], Q[:, 2].max() + 0.5]))
    hands.sort(key=lambda h: -h[2])
    return hands[:2]


def estimate():
    from step2_render import render_video, FOCAL, SIZE
    os.makedirs(OUT, exist_ok=True)
    z = np.load(os.path.join(OB.VR, f"{SPLIT}.npz")); names = [str(n) for n in z["names"]]
    gp, gf, spc = z["gpos"], z["gflag"], z["spacing"]
    lim = int(os.environ.get("HAND_LIMIT", 10 ** 6))
    for e, nm in enumerate(names[:lim]):
        f_out = os.path.join(OUT, f"{nm}.npz")
        if os.path.exists(f_out):
            continue
        t1 = time.time(); v = render_video(nm, "pattern"); st = v["stored"]; T = len(st)
        if VER in ("v2", "v3"):                                  # v2: v1 detection + height gate (drop arms whose deepest
            import hand_tracker_tune as TT                       # point is < 15 sp: covered by the other arm), no hold.
            size = v["rgb"].shape[1]; f = FOCAL * size / SIZE    # v3: keep every detection like v1, but an implausible
            mode = "gate" if VER == "v2" else "arm"              # height (< 15 sp) reuses that hand's last good position
            fh = [TT.hands_from(*TT.arm_points(v["rgb"][st[k]], v["depth"][st[k]], f, size, 150), 50, mode) for k in range(T)]
            g, fl = TT.track(fh, 0, 0)
            if VER == "v3":
                good = [None, None]
                for k in range(T):
                    for i in (0, 1):
                        if not fl[k, i]:
                            good[i] = None; continue
                        if g[k, i, 2] < TT.Z_MIN:
                            if good[i] is not None:
                                g[k, i] = good[i]
                        else:
                            good[i] = g[k, i].copy()
            np.savez_compressed(f_out, g=g.astype(np.float32), gf=fl)
            print(f"{e + 1}/{len(names)} {nm}: {fl.any(1).sum()}/{T} frames with a hand ({time.time() - t1:.0f}s)", flush=True)
            del v
            continue
        g = np.full((T, 2, 3), np.nan); fl = np.zeros((T, 2), bool); prev = [None, None]
        for k in range(T):
            hs = detect(v["rgb"][st[k]], v["depth"][st[k]], FOCAL * v["rgb"].shape[1] / SIZE, v["rgb"].shape[1])
            slots = [None, None]
            for h in hs:                                            # match to last known positions
                d = [np.linalg.norm(h[:2] - p[:2]) if p is not None else 1e9 for p in prev]
                free = [i for i in (0, 1) if slots[i] is None]
                i = min(free, key=lambda i: d[i]) if any(d[i] < 1e9 for i in free) else free[0]
                slots[i] = h
            for i in (0, 1):
                if slots[i] is not None:
                    g[k, i] = slots[i]; fl[k, i] = True; prev[i] = slots[i]
        np.savez_compressed(f_out, g=g.astype(np.float32), gf=fl)
        print(f"{e + 1}/{len(names)} {nm}: {fl.any(1).sum()}/{T} frames with a hand ({time.time() - t1:.0f}s)", flush=True)
        del v
    accuracy()


def accuracy():
    """Estimated vs true grasp positions (cm), hand slots matched per frame by the cheaper assignment."""
    z = np.load(os.path.join(OB.VR, f"{SPLIT}.npz")); names = [str(n) for n in z["names"]]
    err, flag_ok, n_true, n_est = [], [], 0, 0
    for e, nm in enumerate(names):
        f = os.path.join(OUT, f"{nm}.npz")
        if not os.path.exists(f):
            continue
        h = np.load(f); L = int(z["length"][e]); s = float(z["spacing"][e]) * 100
        tg, tf = z["gpos"][e, :L], z["gflag"][e, :L]
        for k in range(L):
            T_ = [tg[k, i] for i in (0, 1) if tf[k, i]]; E_ = [h["g"][k, i] for i in (0, 1) if h["gf"][k, i]]
            n_true += len(T_); n_est += len(E_); flag_ok.append(len(T_) == len(E_))
            if T_ and E_:
                import itertools
                best = min((sum(np.linalg.norm(a - b) for a, b in zip(T_, p)) / min(len(T_), len(p)), p)
                           for p in itertools.permutations(E_, min(len(E_), len(T_))))
                for a, b in zip(T_, best[1]):
                    err.append(np.linalg.norm(a - b) * s)
    err = np.array(err)
    out = dict(frames=len(flag_ok), hand_count_correct=float(np.mean(flag_ok)), true_hand_frames=n_true, est_hand_frames=n_est,
               err_cm=dict(median=float(np.median(err)), mean=float(err.mean()), p90=float(np.percentile(err, 90)), p99=float(np.percentile(err, 99))))
    res = json.load(open(RES)) if os.path.exists(RES) else {}; res["accuracy" if SPLIT == OB.TEST else f"accuracy_{SPLIT}"] = out; json.dump(res, open(RES, "w"), indent=1)
    print(f"HAND TRACKER vs truth: hand count right on {out['hand_count_correct']:.1%} of frames ({n_est} estimated vs {n_true} true hand-frames); "
          f"position error median {out['err_cm']['median']:.2f} cm, mean {out['err_cm']['mean']:.2f}, p90 {out['err_cm']['p90']:.2f}, p99 {out['err_cm']['p99']:.2f}", flush=True)


def run():
    from perception.data import vr
    from perception.data.episode import park
    import hidden_model as H, rev2_train as R2
    R2.MODEL["A"] = OB.MOTION; H.MODEL["A1off"] = os.path.join(ROOT, "experiments", "results", "acc_A1off.pt")
    z = np.load(os.path.join(OB.VR, f"{SPLIT}.npz")); X = z["X"]; names = [str(n) for n in z["names"]]
    eps = [i for i, n in enumerate(names) if OB.has_replays(n) and os.path.exists(os.path.join(OUT, f"{n}.npz"))]
    res = json.load(open(RES)) if os.path.exists(RES) else {}; R_ = res.setdefault("official" if SPLIT == OB.TEST else SPLIT, {})
    arms = (("A1off",) if SPLIT != OB.TEST else ("A1off", None))
    for arm in arms:
        for ds in ("vr_start", "vr_mid"):
            key = f"{arm or 'none'}_{ds}"
            if key in R_:
                continue
            orig = vr.build

            def build(dd, e, protocol, rng):
                ep = orig(dd, e, protocol, rng)
                if ep is None:
                    return None
                h = np.load(os.path.join(OUT, f"{ep.name}.npz")); L = len(ep.gf)
                gpos = np.where(h["gf"][:L, :, None], h["g"][:L], np.nan)
                ep.g = park(gpos, None, dd["X"][e][0].astype(np.float64))[:L]; ep.gf = h["gf"][:L].copy()
                return ep
            vr.build = build
            try:
                H.PLUG_MODE = "resample" if arm else "pull"; H.GATE_MIN_OBS, H.GATE_GAP = (10, 1.0) if arm else (0, np.inf)
                t0 = time.time()
                rows, wl = H.tracker_run(arm, 0.25 if arm else 0.0, ds, "TAPNext++ + sceptical", SPLIT, episodes=eps, name_extra="_esthands")
            finally:
                vr.build = orig
            fr = H.BENCH.get("frames", [])
            mv = np.array([np.linalg.norm(X[e, t] - X[e, t - 1], axis=1).mean() > OB.MOVE_THR for e, t, _, _ in fr])
            a = np.array([f[2] for f in fr]); E = np.array([f[0] for f in fr])
            R_[key] = dict(n=len(rows), mean_cm=float(a[mv].mean()), a3=float((a[mv] < 3).mean()), a5=float((a[mv] < 5).mean()),
                           wrong_layer=wl, per_video=[float(a[mv & (E == e)].mean()) for e in sorted(set(E[mv]))], minutes=(time.time() - t0) / 60)
            json.dump(res, open(RES, "w"), indent=1)
            r = R_[key]; print(f"ESTIMATED HANDS [{SPLIT} {VER or 'v1'}] {key}: mean {r['mean_cm']:.3f} cm, A3 {r['a3']:.1%}, A5 {r['a5']:.1%}, wrong layer {wl:.1%} (n={r['n']}, {r['minutes']:.1f} min)", flush=True)
    if SPLIT == OB.TEST:
        table()


def table():
    from scipy.stats import wilcoxon
    res = json.load(open(RES)); ob = json.load(open(OB.RES)); R_ = res.get("official", {})
    print("\nOfficial VR-Folding test, moving frames: mean / A3 / A5")
    print("EPFL 2024 (published): 2.36 / 84.7% / 97.9% | GarmentTracking: 3.88 / 29.8% / 85.8%")
    for ds in ("vr_start", "vr_mid"):
        b = ob[f"A1off_{ds}"]["moving"]; print(f"{ds} TRUE hands, v2+gates: {b['mean_cm']:.2f} / {b['a3']:.1%} / {b['a5']:.1%}")
        for arm in ("A1off", "none"):
            r = R_.get(f"{arm}_{ds}")
            if r:
                print(f"{ds} ESTIMATED hands, {'v2+gates' if arm == 'A1off' else 'no model'}: {r['mean_cm']:.2f} / {r['a3']:.1%} / {r['a5']:.1%}")
        if f"A1off_{ds}" in R_ and f"none_{ds}" in R_:
            x, y = np.array(R_[f"none_{ds}"]["per_video"]), np.array(R_[f"A1off_{ds}"]["per_video"])
            print(f"   hidden-state model with estimated hands: {y.mean() / x.mean() - 1:+.1%} per video (p={wilcoxon(y, x).pvalue:.2g})")


if __name__ == "__main__":
    {"estimate": estimate, "run": run, "table": table, "accuracy": accuracy}[sys.argv[1]]()
