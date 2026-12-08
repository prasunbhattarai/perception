"""Reverse-video Step 2 (user's idea, 5 Dec 2026): does training the motion model on simulated pick-up clips, and on
the same clips PLAYED BACKWARDS, lower hidden-point error on VR?

Arms (same recipe as studies/step0_retrain_nodev.py: PFS velocity input, input noise 0.05, 5-step unroll, MSE,
20 epochs, best checkpoint on VR validation windows):
  A  VR only (672 garments)                         = experiments/results/pfvr_p5_train_tshirt_nodev.pt (exists)
  B  VR + 2000 simulated forward pick-up clips
  C  VR + 1000 forward clips + the SAME 1000 clips reversed      (same number of simulated clips as B)
Clips (experiments/cloth_sim.py): flat or once-folded start, grab a random particle anywhere, lift U(3,7) over 5-8
frames, then (half of the clips) carry sideways U(4,14) over 15-30 frames, stop. Generated as in
studies/rev1_reversibility.py. Sim has one gripper: the second VR hand is parked (flag 0), as in VR data.

Evaluation: full tracker, dev set (70 garments), realistic tracker (TAPNext++ + sceptical gate, as studies/step4_layers.py),
VR-mid and VR start, all three arms run under the same harness; paired per-garment Wilcoxon vs A.
RULE (written before): B or C wins if VR-mid hidden error (median over garments) is >= 3% lower than A with
p < 0.05, and VR start is not worse by more than 2%.
PREDICTION: B within +-2% of A (sim pre-training hurt before; mixing is gentler); C no better than B (Step 1 shows
reversed clips differ from real put-downs).

Usage: python -I studies/rev2_train.py clips | train B | train C | eval | all     (each stage resumable)
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studies"), os.path.join(ROOT, "experiments")):
    sys.path.insert(0, p)
import numpy as np

RES = os.path.join(ROOT, "studies", "results")
CLIPS = os.path.join(RES, "rev2_clips.npz")
OUT = os.path.join(RES, "rev2.json")
MODEL = {"A": os.path.join(ROOT, "experiments", "results", "pfvr_p5_train_tshirt_nodev.pt"),
         "B": os.path.join(ROOT, "experiments", "results", "pfvr_rev2_B_fwd.pt"),
         "C": os.path.join(ROOT, "experiments", "results", "pfvr_rev2_C_fwdrev.pt"),
         "D": os.path.join(ROOT, "experiments", "results", "pfvr_rev2_D_fwd2000rev.pt")}
N_CLIPS, K = 2000, 5


# ------------------------------------------------------------------ clips
def make_clips():
    import cloth_sim as C
    import stage1_spread as S1
    if os.path.exists(CLIPS):
        return
    Xs, Gs = [], []; t0 = time.time()
    for i in range(N_CLIPS):
        rng = np.random.default_rng([11, i])
        if i % 2 == 0:
            sim = C.Sim(C.flat_cloth(rng))
            for _ in range(5):
                sim.step_frame(None)
        else:
            x0, v0, _ = S1.make_start(rng); sim = C.Sim(x0); sim.v = v0; sim.L0 = S1.REST_L0
        k = int(rng.integers(C.N)); sim.held = k; sim.grip = sim.x[k].copy(); g0 = sim.grip.copy()
        lift = rng.uniform(3, 7); tg = [g0 + np.array([0, 0, -lift * s]) for s in C.smooth(int(rng.integers(5, 9)))]
        if (i // 2) % 2 == 0:
            ang = rng.uniform(0, 2 * np.pi); L = rng.uniform(4, 14); top = tg[-1]
            tg += [top + np.array([np.cos(ang) * L * s, np.sin(ang) * L * s, 0]) for s in C.smooth(int(rng.integers(15, 31)))]
        X, G = [sim.x.copy()], [g0.copy()]
        for g in tg:
            sim.step_frame(g); X.append(sim.x.copy()); G.append(sim.grip.copy())
        Xs.append(np.array(X, np.float32)); Gs.append(np.array(G, np.float32))
        if (i + 1) % 200 == 0:
            print(f"clips {i + 1}/{N_CLIPS}, {time.time() - t0:.0f} s", flush=True)
    lens = np.array([len(x) for x in Xs]); T = lens.max()
    pad = lambda a: np.concatenate([a, np.repeat(a[-1:], T - len(a), 0)])
    np.savez_compressed(CLIPS + ".tmp.npz", X=np.stack([pad(x) for x in Xs]), G=np.stack([pad(g) for g in Gs]), length=lens)
    os.replace(CLIPS + ".tmp.npz", CLIPS)


def clip_windows(ids, reverse_too):
    """Training windows in the VR format (two hands, second parked) from forward (and reversed) clips."""
    import torch
    import cloth_sim as C
    d = np.load(CLIPS); far = np.argwhere(np.triu(C.HOPS >= 4))
    d = {k: d[k] for k in ("X", "G", "length")}                    # read once (npz re-reads the whole array per access)
    Pv, Cc, EE, GF, Y, VY, FOLD = [], [], [], [], [], [], []
    for e in ids:
        L = int(d["length"][e]); X0, G0 = d["X"][e][:L], d["G"][e][:L]
        for X, G in ([(X0, G0), (X0[::-1], G0[::-1])] if reverse_too else [(X0, G0)]):
            park = X[0].mean(0) + np.array([0, 0, -10.0], np.float32)
            for t in range(1, L - K):
                Pv.append(X[t - 1]); Cc.append(X[t]); Y.append(X[t + 1:t + 1 + K])
                EE.append(np.stack([G[t:t + K + 1], np.repeat(park[None], K + 1, 0)], 1))
                GF.append(np.tile(np.array([1.0, 0.0], np.float32), (K, 1)))
                VY.append(np.ones((K, X.shape[1]), bool))
                FOLD.append(np.linalg.norm(X[t, far[:, 0]] - X[t, far[:, 1]], axis=1).min() < 1.0)
    T = lambda a, dt=torch.float32: torch.tensor(np.stack(a), dtype=dt)
    return dict(Pv=T(Pv), C=T(Cc), EE=T(EE), GF=T(GF), Y=T(Y), VY=T(VY, torch.bool), FOLD=T(FOLD, torch.bool))


# ------------------------------------------------------------------ training
def train_arm(arm):
    import torch
    from vrf_pipeline import windows_vr, load_vr
    from pf_sim import PFS, DEV
    from phase5_dynamics import train
    if os.path.exists(MODEL[arm]):
        print(f"arm {arm}: model exists"); return
    VR = os.path.join(ROOT, "experiments", "vr")
    tr = windows_vr(load_vr(os.path.join(VR, "train_tshirt_big_nodev.npz")), 1)
    va = windows_vr(load_vr(os.path.join(VR, "val.npz")), 2)
    sim = (clip_windows(range(N_CLIPS), False) if arm == "B" else clip_windows(range(N_CLIPS // 2), True) if arm == "C"
           else clip_windows(range(N_CLIPS), True))                 # D: all 2000 forward + the same 2000 reversed
    n_vr, n_sim = len(tr["C"]), len(sim["C"])
    tr = {k: torch.cat([tr[k], sim[k]]) for k in tr}; del sim
    print(f"arm {arm}: {n_vr} VR + {n_sim} simulated windows ({n_sim / (n_vr + n_sim):.0%} simulated)", flush=True)
    m = PFS(use_vel=True).to(DEV); t0 = time.time()
    train(m, tr, va, noise=0.05); m.eval(); torch.save(m.state_dict(), MODEL[arm] + ".tmp"); os.replace(MODEL[arm] + ".tmp", MODEL[arm])
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res.setdefault("train", {})[arm] = dict(vr_windows=n_vr, sim_windows=n_sim, minutes=(time.time() - t0) / 60)
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"arm {arm}: trained in {(time.time() - t0) / 60:.0f} min", flush=True)


# ------------------------------------------------------------------ evaluation
def evaluate():
    from scipy.stats import wilcoxon
    from perception.data import vr
    from perception.harness.runner import run
    import step4_layers as S4
    d = vr.load("dev"); res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    E = res.setdefault("eval", {})
    for (ds, tag), cfg in S4.configs().items():
        if tag != "TAPNext++ + sceptical":
            continue
        per = {}
        for arm in ("A", "B", "C"):
            c = dataclasses.replace(cfg, name=f"rev2_{arm}_{ds}", model_path=os.path.relpath(MODEL[arm], ROOT).replace("\\", "/"),
                                    episodes=list(range(70)))
            rows, _ = run(c, data=d)
            per[arm] = np.array([r["err_hidden"] for r in rows])
            E.setdefault(ds, {})[arm] = dict(median_hidden=float(np.median(per[arm])), mean_hidden=float(per[arm].mean()))
            print(f"{ds} arm {arm}: median hidden {np.median(per[arm]):.4f}", flush=True)
            json.dump(res, open(OUT, "w"), indent=1)
        for arm in ("B", "C"):
            rel = np.median(per[arm]) / np.median(per["A"]) - 1
            p = float(wilcoxon(per[arm], per["A"]).pvalue); better = float(np.mean(per[arm] < per["A"]))
            E[ds][arm].update(vs_A=float(rel), p=p, better_on=better)
            print(f"{ds} arm {arm} vs A: {rel:+.1%} (p={p:.3g}, better on {better:.0%} of garments)", flush=True)
    for arm in ("B", "C"):
        m, s = E["vr_mid"][arm], E["vr_start"][arm]
        win = m["vs_A"] <= -0.03 and m["p"] < 0.05 and s["vs_A"] <= 0.02
        E[f"verdict_{arm}"] = "WIN" if win else "NO WIN"
        print(f"RULE arm {arm}: VR-mid {m['vs_A']:+.1%} (p={m['p']:.3g}), VR start {s['vs_A']:+.1%} -> {E[f'verdict_{arm}']}")
    json.dump(res, open(OUT, "w"), indent=1)
    print("REV2 COMPLETE")


def evaluate_d():
    """Arm D (added 5 Dec at the user's request: 2000 forward + the same 2000 reversed = double the simulated data).
    Re-runs A, B, C, D under one harness and keeps per-garment errors (the first eval kept medians only).
    RULE (written before): D wins if VR-mid hidden error >= 3% below A with p < 0.05 and VR start not worse by > 2%.
    Also reported: D vs B (does adding the reversed copies on top of the same forward clips help?)."""
    from scipy.stats import wilcoxon
    from perception.data import vr
    from perception.harness.runner import run
    import step4_layers as S4
    d = vr.load("dev"); res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    E = res.setdefault("eval_all", {})
    for (ds, tag), cfg in S4.configs().items():
        if tag != "TAPNext++ + sceptical":
            continue
        per = {}
        for arm in ("A", "B", "C", "D"):
            if "per_garment" in E.get(ds, {}).get(arm, {}):
                per[arm] = np.array(E[ds][arm]["per_garment"]); continue
            c = dataclasses.replace(cfg, name=f"rev2_{arm}_{ds}", model_path=os.path.relpath(MODEL[arm], ROOT).replace("\\", "/"),
                                    episodes=list(range(70)))
            rows, _ = run(c, data=d)
            per[arm] = np.array([r["err_hidden"] for r in rows])
            E.setdefault(ds, {})[arm] = dict(median_hidden=float(np.median(per[arm])), per_garment=per[arm].tolist())
            print(f"{ds} arm {arm}: median hidden {np.median(per[arm]):.4f}", flush=True)
            json.dump(res, open(OUT, "w"), indent=1)
        for arm, ref in (("B", "A"), ("C", "A"), ("D", "A"), ("C", "B"), ("D", "B")):
            rel = np.median(per[arm]) / np.median(per[ref]) - 1; p = float(wilcoxon(per[arm], per[ref]).pvalue)
            E[ds][f"{arm}_vs_{ref}"] = dict(rel=float(rel), p=p, better_on=float(np.mean(per[arm] < per[ref])))
            print(f"{ds} {arm} vs {ref}: {rel:+.1%} (p={p:.3g}, better on {np.mean(per[arm] < per[ref]):.0%} of garments)", flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    for arm in ("B", "C", "D"):
        m, s_ = E["vr_mid"][f"{arm}_vs_A"], E["vr_start"][f"{arm}_vs_A"]
        win = m["rel"] <= -0.03 and m["p"] < 0.05 and s_["rel"] <= 0.02
        E[f"verdict_{arm}"] = "WIN" if win else "NO WIN"
        print(f"RULE arm {arm}: VR-mid {m['rel']:+.1%} (p={m['p']:.3g}), VR start {s_['rel']:+.1%} -> {E[f'verdict_{arm}']}")
    json.dump(res, open(OUT, "w"), indent=1)
    print("REV2 D COMPLETE")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("clips", "all"):
        make_clips()
    if cmd == "train":
        train_arm(sys.argv[2])
    if cmd == "evalD":
        evaluate_d()
    if cmd == "all":
        train_arm("B"); train_arm("C")
    if cmd in ("eval", "all"):
        evaluate()
