"""9 Dec 2026: head-to-head on VR-Folding's OFFICIAL test split (task #3, user-approved).

Our earlier numbers used our own split; 61 of the 98 official test garments were in our motion model's training set.
Here every learned part is retrained on official-TRAIN garments only and selected on 20 official-VAL videos:
  motion   ParticleFormer motion model, same recipe as studies/step0_retrain_nodev.py -> experiments/results/pfvr_official.pt
  a1       hidden-state model v2 (A1 recipe: studies/acc_plan.train_a1) -> experiments/results/acc_A1off.pt
  run      the shipped setting, fixed BEFORE this test (TAPNext++ + sceptical; resample 0.25; gates min_obs 10 / gap 1.0),
           without and with the hidden-state model, on every official-TEST video that has TAPNext++ replays
           (protocols start and mid). Opened once.
Metrics, in their convention (deep_vrfolding_sota.md 1.3): per-frame mean error (cm) of the tracked points, averaged
over frames; A3cm / A5cm = share of frames under 3 / 5 cm; static frames removed (a stored frame is "moving" if the
true tracked points moved on average > MOVE_THR spacings since the previous stored frame). Also all-frame numbers.
Not like-for-like and stated as such: we score the 225 tracked points (theirs ~6,000 surface points incl. never-seen
ones), one top-down camera + a real point tracker (theirs 4-view point clouds).
Scalar settings tuned earlier on our dev set (10 of whose garments are official-test) are kept: no learned weights.
Usage: python -I studies/official_bench.py motion | a1 | run | table      (log: studies/official_bench_log.txt)
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_model as H

ROOT = H.ROOT; VR = os.path.join(ROOT, "experiments", "vr")
MOTION = os.path.join(ROOT, "experiments", "results", "pfvr_official.pt")
RES = os.path.join(ROOT, "studies", "results", "official_bench.json")
STEP2 = os.path.join(ROOT, "studies", "results", "step2")
MOVE_THR = 0.02            # spacings (~0.8 mm) mean motion per stored frame
TRAIN, VAL, TEST = "official_train", "official_val20", "official_test"


def windows_lean(path, stride, k=5):
    """Same windows as vrf_pipeline.windows_vr (identical values, checked), but filled into preallocated tensors one
    video at a time: peak memory ~1x the windows instead of ~3x (the first official run was stopped for low memory)."""
    import torch
    from vrf_pipeline import park
    z = np.load(path); Z = {key: z[key] for key in ("X", "vis", "gpos", "gflag", "geo", "length")}; del z  # each array read once
    L = Z["length"]; NE = len(L)
    n = int(sum(len(range(1, int(l) - k, stride)) for l in L)); N = Z["X"].shape[2]
    out = dict(Pv=torch.empty(n, N, 3), C=torch.empty(n, N, 3), EE=None, GF=None, Y=torch.empty(n, k, N, 3),
               VY=torch.empty(n, k, N, dtype=torch.bool), FOLD=torch.empty(n, dtype=torch.bool))
    i = 0
    for e in range(NE):
        X, vis, gpos, gflag, geo = Z["X"][e], Z["vis"][e], Z["gpos"][e], Z["gflag"][e], Z["geo"][e]
        g = park(gpos, gflag, X); gf = gflag.astype(np.float32); far = np.argwhere(np.triu(geo >= 4))
        ts = list(range(1, int(L[e]) - k, stride))
        if out["EE"] is None:
            out["EE"] = torch.empty((n, k + 1) + g.shape[1:]); out["GF"] = torch.empty((n, k) + gf.shape[1:])
        for t in ts:
            out["Pv"][i] = torch.from_numpy(np.asarray(X[t - 1], np.float32)); out["C"][i] = torch.from_numpy(np.asarray(X[t], np.float32))
            out["Y"][i] = torch.from_numpy(np.asarray(X[t + 1:t + 1 + k], np.float32))
            out["EE"][i] = torch.from_numpy(np.asarray(g[t:t + k + 1], np.float32)); out["GF"][i] = torch.from_numpy(gf[t + 1:t + 1 + k])
            out["VY"][i] = torch.from_numpy(np.asarray(vis[t + 1:t + 1 + k], bool))
            out["FOLD"][i] = bool(np.linalg.norm(X[t, far[:, 0]] - X[t, far[:, 1]], axis=1).min() < 1.0); i += 1
    assert i == n
    return out


def motion():
    sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
    import torch
    from vrf_pipeline import windows_vr, load_vr
    from pf_sim import PFS, DEV
    from phase5_dynamics import train
    if os.path.exists(MOTION):
        print("motion model exists", flush=True); return
    tr = windows_lean(os.path.join(VR, f"{TRAIN}.npz"), 1); va = windows_lean(os.path.join(VR, f"{VAL}.npz"), 2)
    print(f"motion: training on official-train videos, {len(tr['C'])} windows", flush=True)
    m = PFS(use_vel=True).to(DEV); t0 = time.time()
    train(m, tr, va, noise=0.05); m.eval(); torch.save(m.state_dict(), MOTION + ".tmp"); os.replace(MOTION + ".tmp", MOTION)
    print(f"motion: done in {(time.time() - t0) / 60:.0f} min", flush=True)


def a1():
    import acc_plan as A
    A.TRAIN = TRAIN; A.MODEL["A1off"] = os.path.join(ROOT, "experiments", "results", "acc_A1off.pt")
    H.MODEL["A1off"] = A.MODEL["A1off"]; A.RES = os.path.join(ROOT, "studies", "results", "official_bench_train.json")
    eps = H.load_real(TRAIN); n = A.load_replays(eps)
    assert n >= 250, f"needs tracker outputs for >= 250 training garments, found {n}"
    print(f"A1off: {n} of {len(eps)} official-train videos have real TAPNext++ outputs", flush=True)
    orig = H.load_real
    H.load_real = lambda split, _e=eps: _e if split == TRAIN else orig(VAL if split == "val" else split)
    try:
        A.train("A1off", sample_fn=A.a1_batch)
    finally:
        H.load_real = orig


def has_replays(name):
    return all(os.path.exists(os.path.join(STEP2, f"tapnextpp__{name}__pattern__{p}_obs.npz")) for p in ("start", "mid"))


def run():
    import rev2_train as R2
    assert os.path.exists(MOTION), "train the motion model first"
    H.MODEL["A1off"] = os.path.join(ROOT, "experiments", "results", "acc_A1off.pt"); assert os.path.exists(H.MODEL["A1off"])
    R2.MODEL["A"] = MOTION                                         # tracker_run reads the motion model from here
    z = np.load(os.path.join(VR, f"{TEST}.npz")); names = [str(n) for n in z["names"]]
    X, L = z["X"], z["length"]
    eps = [i for i, n in enumerate(names) if has_replays(n)]
    print(f"run: {len(eps)} of {len(names)} official-test videos have replays", flush=True)
    res = json.load(open(RES)) if os.path.exists(RES) else {}
    for ds in ("vr_start", "vr_mid"):
        for arm in (None, "A1off"):
            key = f"{arm or 'none'}_{ds}"
            if key in res:
                continue
            H.PLUG_MODE = "resample" if arm else "pull"
            H.GATE_MIN_OBS, H.GATE_GAP = (10, 1.0) if arm else (0, np.inf)
            t0 = time.time()
            rows, wl = H.tracker_run(arm, 0.25 if arm else 0.0, ds, "TAPNext++ + sceptical", TEST, episodes=eps, name_extra="_official")
            fr = H.BENCH.get("frames", [])
            mv = np.array([np.linalg.norm(X[e, t] - X[e, t - 1], axis=1).mean() > MOVE_THR for e, t, _, _ in fr])
            a = np.array([f[2] for f in fr]); hcm = np.array([f[3] for f in fr])
            bench = lambda m: dict(frames=int(m.sum()), mean_cm=float(a[m].mean()), hidden_cm=float(np.nanmean(hcm[m])),
                                   a3=float((a[m] < 3).mean()), a5=float((a[m] < 5).mean()))
            res[key] = dict(n=len(rows), per_clip=[r["err_hidden"] for r in rows], median_hidden=float(np.median([r["err_hidden"] for r in rows])),
                            wrong_layer=wl, moving=bench(mv), all=bench(np.ones(len(a), bool)),
                            per_video_moving_cm=[float(a[mv & (np.array([f[0] for f in fr]) == e)].mean()) for e in sorted({f[0] for f in fr})],
                            minutes=(time.time() - t0) / 60)
            json.dump(res, open(RES, "w"), indent=1)
            b = res[key]["moving"]
            print(f"{key}: moving frames {b['frames']}: mean {b['mean_cm']:.2f} cm, hidden {b['hidden_cm']:.2f} cm, "
                  f"A3 {b['a3']:.1%}, A5 {b['a5']:.1%} | wrong layer {wl:.1%} | {res[key]['minutes']:.0f} min", flush=True)
    table()


def table():
    from scipy.stats import wilcoxon
    res = json.load(open(RES))
    print("\nOFFICIAL VR-Folding Tshirt-folding TEST split (moving frames; cm)")
    print("method | input | mean err | A3cm | A5cm")
    print("GarmentTracking (CVPR 2023, published) | 4-view point cloud | 3.88 | - | 85.8%")
    print("EPFL 2024 (published) | 4-view point cloud | 2.36 | - | 97.9%")
    for k in sorted(res):
        b = res[k]["moving"]; c = res[k]["all"]
        print(f"ours {k} (n={res[k]['n']}) | 1 camera + TAPNext++, 225 tracked pts | {b['mean_cm']:.2f} | {b['a3']:.1%} | {b['a5']:.1%}"
              f"   [all frames {c['mean_cm']:.2f} / {c['a3']:.1%} / {c['a5']:.1%}; hidden pts {b['hidden_cm']:.2f}; wrong layer {res[k]['wrong_layer']:.1%}]")
    for ds in ("vr_start", "vr_mid"):
        if f"none_{ds}" in res and f"A1off_{ds}" in res:
            x, y = np.array(res[f"none_{ds}"]["per_video_moving_cm"]), np.array(res[f"A1off_{ds}"]["per_video_moving_cm"])
            print(f"{ds}: hidden-state model vs none, per-video mean error {y.mean() / x.mean() - 1:+.1%} (Wilcoxon p={wilcoxon(y, x).pvalue:.3g})")


if __name__ == "__main__":
    {"motion": motion, "a1": a1, "run": run, "table": table}[sys.argv[1]]()
