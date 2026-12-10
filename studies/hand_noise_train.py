"""10 Dec 2026, option 1 (user-approved): train the models to expect IMPERFECT hands.

With the vision hand tracker (studies/hand_tracker.py v1) the official result is 2.52 / 2.63 cm (start / mid), vs 2.21 /
2.36 with ground-truth hands; both learned models were trained on exact hand positions. Here they are retrained with
the tracker's REAL error patterns injected into the hand inputs (targets unchanged).

Error library (lib): run tracker v1 on the first N_LIB official-TRAIN videos (never validation / test), match its hands to
the truth per frame, store per video the sequence of per-hand outcomes: error vector (sp) or 'missed'. Injection takes
a random contiguous stretch of a random library sequence (keeps bad spells and their length), so a true held hand gets
that frame's error or is dropped (flag off). Each training video gets NOISY_SHARE noisy, else exact hands.

Arms (both trained on official_train only, selected on official_val20 with the v1 tracker's estimated hands):
  H   hidden-state model retrained with hand noise (A1 recipe)                 -> experiments/results/acc_A1offN.pt
  HM  H + motion model retrained with hand noise (PFS recipe)                   -> experiments/results/pfvr_officialN.pt
RULE (written before any run): pick the arm with the lowest mean of (start, mid) mean error on official_val20 (moving
frames, v1 estimated hands); it must beat the current models (2.199 / 2.295 cm, studies/hand_tracker_val_log.txt) by
>= 3% on that mean, else STOP. If it passes: ONE run on the official test with estimated hands, vs 2.52 / 2.63 cm and
EPFL 2024 (2.36 cm).
Usage: python -I studies/hand_noise_train.py lib | hidden | motion | val | test     (log studies/hand_noise_log.txt)
"""
import itertools, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_model as H
import official_bench as OB

ROOT = H.ROOT
N_LIB, NOISY_SHARE = 120, 0.8
LIB = os.path.join(ROOT, "studies", "results", "hand_noise_lib.npz")
RES = os.path.join(ROOT, "studies", "results", "hand_noise.json")
HID = os.path.join(ROOT, "experiments", "results", "acc_A1offN.pt")
MOT = os.path.join(ROOT, "experiments", "results", "pfvr_officialN.pt")
HANDS_TRAIN = os.path.join(ROOT, "studies", "results", "hands_est_official_train")


# ------------------------------------------------------------------ error library
def lib():
    """Tracker v1 on the first N_LIB official-train videos, then the per-hand outcome sequences."""
    env = dict(os.environ, HAND_SPLIT=OB.TRAIN, HAND_LIMIT=str(N_LIB))
    import subprocess
    subprocess.run([sys.executable, "-u", "-I", os.path.join(ROOT, "studies", "hand_tracker.py"), "estimate"], env=env, check=True)
    z = np.load(os.path.join(OB.VR, f"{OB.TRAIN}.npz")); names = [str(n) for n in z["names"]]
    seqs = []
    for e, nm in enumerate(names[:N_LIB]):
        f = os.path.join(HANDS_TRAIN, f"{nm}.npz")
        if not os.path.exists(f):
            continue
        h = np.load(f); L = int(z["length"][e]); tg, tf = z["gpos"][e, :L], z["gflag"][e, :L]
        for slot in (0, 1):                                    # one outcome sequence per true hand slot
            seq = np.full((L, 4), np.nan)                       # (dx, dy, dz, held) ; held = 1 true hand present
            for k in range(L):
                if not tf[k, slot]:
                    continue
                seq[k, 3] = 1.0
                E = [i for i in (0, 1) if h["gf"][k, i]]
                T = [i for i in (0, 1) if tf[k, i]]
                if not E:
                    continue                                    # missed: error stays NaN
                best = min(itertools.permutations(E, min(len(E), len(T))),
                           key=lambda p: sum(np.linalg.norm(tg[k, a] - h["g"][k, b]) for a, b in zip(T, p)))
                m = dict(zip(T, best))
                if slot in m:
                    seq[k, :3] = h["g"][k, m[slot]] - tg[k, slot]
            held = seq[:, 3] == 1
            if held.any():
                seqs.append(seq[held])                          # only the held frames, in order
    lens = np.array([len(s) for s in seqs]); flat = np.concatenate(seqs)
    np.savez_compressed(LIB, flat=flat, lens=lens)
    err = np.linalg.norm(flat[:, :3], axis=1); miss = np.isnan(err)
    print(f"LIB: {len(seqs)} hand sequences, {len(flat)} held hand-frames; missed {miss.mean():.1%}; error (sp) median "
          f"{np.nanmedian(err):.3f}, p90 {np.nanpercentile(err, 90):.2f}, share > 1.2 sp {(err[~miss] > 1.2).mean():.1%}", flush=True)


def load_lib():
    z = np.load(LIB); flat, lens = z["flat"], z["lens"]; starts = np.r_[0, np.cumsum(lens)[:-1]]
    return [flat[s:s + l] for s, l in zip(starts, lens)]


def noisy_hands(gpos, gflag, rng, seqs):
    """Inject library error stretches into the held frames of each hand: returns (gpos', gflag')."""
    gp = gpos.copy(); gf = gflag.copy()
    for slot in range(gf.shape[1]):
        held = np.flatnonzero(gf[:, slot])
        if not len(held):
            continue
        s = seqs[int(rng.integers(len(seqs)))]
        o = int(rng.integers(len(s)))
        for j, k in enumerate(held):
            d = s[(o + j) % len(s), :3]
            if np.isnan(d).any():
                gf[k, slot] = False; gp[k, slot] = np.nan
            else:
                gp[k, slot] = gpos[k, slot] + d
    return gp, gf


# ------------------------------------------------------------------ hidden-state model with hand noise
def hidden():
    import acc_plan as A
    if os.path.exists(HID):
        print("hidden: exists", flush=True); return
    seqs = load_lib(); rng0 = np.random.default_rng(123)
    A.TRAIN = OB.TRAIN; A.MODEL["A1offN"] = HID; H.MODEL["A1offN"] = HID
    A.RES = os.path.join(ROOT, "studies", "results", "hand_noise_train.json")
    eps = H.load_real(OB.TRAIN); n = A.load_replays(eps)
    for e in eps:                                              # 4 noisy realisations per video, fixed seed
        e["hand_var"] = [noisy_hands(e["gpos"], e["gflag"], rng0, seqs) for _ in range(4)]
    print(f"hidden: {n} of {len(eps)} official-train videos have replays; noisy hands share {NOISY_SHARE}", flush=True)
    s_std, s_rep = H.sample, A.sample_replay

    def with_hands(fn):
        def g(ep, rng, *a, **k):
            if "hand_var" in ep and rng.random() < NOISY_SHARE:
                gp, gf = ep["hand_var"][int(rng.integers(4))]
                keep = ep["gpos"], ep["gflag"]; ep["gpos"], ep["gflag"] = gp, gf
                try:
                    return fn(ep, rng, *a, **k)
                finally:
                    ep["gpos"], ep["gflag"] = keep
            return fn(ep, rng, *a, **k)
        return g
    H.sample = with_hands(s_std); A.sample_replay = with_hands(s_rep)
    orig = H.load_real
    H.load_real = lambda split, _e=eps: _e if split == OB.TRAIN else orig(OB.VAL if split == "val" else split)
    try:
        A.train("A1offN", sample_fn=A.a1_batch)
    finally:
        H.load_real = orig; H.sample = s_std; A.sample_replay = s_rep


# ------------------------------------------------------------------ motion model with hand noise
def motion():
    sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
    import torch
    from pf_sim import PFS, DEV
    from phase5_dynamics import train
    from vrf_convert_extra import save
    from make_dev_split import videos
    if os.path.exists(MOT):
        print("motion: exists", flush=True); return
    seqs = load_lib(); rng = np.random.default_rng(456)
    tmp = os.path.join(OB.VR, "official_train_handnoise.npz")
    if not os.path.exists(tmp):                                 # same videos, hands replaced (NOISY_SHARE of videos)
        V = videos(os.path.join(OB.VR, f"{OB.TRAIN}.npz"))
        for v in V:
            if rng.random() < NOISY_SHARE:
                v["gpos"], v["gflag"] = noisy_hands(v["gpos"], v["gflag"], rng, seqs)
        save(tmp, V); del V
    tr = OB.windows_lean(tmp, 1); va = OB.windows_lean(os.path.join(OB.VR, f"{OB.VAL}.npz"), 2)
    print(f"motion: {len(tr['C'])} windows (hand noise on {NOISY_SHARE:.0%} of videos)", flush=True)
    m = PFS(use_vel=True).to(DEV); t0 = time.time()
    train(m, tr, va, noise=0.05); m.eval(); torch.save(m.state_dict(), MOT + ".tmp"); os.replace(MOT + ".tmp", MOT)
    print(f"motion: done in {(time.time() - t0) / 60:.0f} min", flush=True)


# ------------------------------------------------------------------ evaluation with the v1 tracker's estimated hands
def evaluate(split, arm_key, hid_path, mot_path, hands_dir, tag):
    from perception.data import vr
    from perception.data.episode import park
    import rev2_train as R2
    R2.MODEL["A"] = mot_path; H.MODEL[arm_key] = hid_path
    z = np.load(os.path.join(OB.VR, f"{split}.npz")); X = z["X"]; names = [str(n) for n in z["names"]]
    eps = [i for i, n in enumerate(names) if OB.has_replays(n) and os.path.exists(os.path.join(hands_dir, f"{n}.npz"))]
    res = json.load(open(RES)) if os.path.exists(RES) else {}; R_ = res.setdefault(split, {})
    for ds in ("vr_start", "vr_mid"):
        key = f"{tag}_{ds}"
        if key in R_:
            continue
        orig = vr.build

        def build(dd, e, protocol, rng):
            ep = orig(dd, e, protocol, rng)
            if ep is None:
                return None
            h = np.load(os.path.join(hands_dir, f"{ep.name}.npz")); L = len(ep.gf)
            ep.g = park(np.where(h["gf"][:L, :, None], h["g"][:L], np.nan), None, dd["X"][e][0].astype(np.float64))[:L]
            ep.gf = h["gf"][:L].copy()
            return ep
        vr.build = build
        try:
            H.PLUG_MODE = "resample"; H.GATE_MIN_OBS, H.GATE_GAP = 10, 1.0; t0 = time.time()
            rows, wl = H.tracker_run(arm_key, 0.25, ds, "TAPNext++ + sceptical", split, episodes=eps, name_extra=f"_hn_{tag}")
        finally:
            vr.build = orig
        fr = H.BENCH.get("frames", [])
        mv = np.array([np.linalg.norm(X[e, t] - X[e, t - 1], axis=1).mean() > OB.MOVE_THR for e, t, _, _ in fr])
        a = np.array([f[2] for f in fr]); E = np.array([f[0] for f in fr])
        R_[key] = dict(n=len(rows), mean_cm=float(a[mv].mean()), a3=float((a[mv] < 3).mean()), a5=float((a[mv] < 5).mean()),
                       wrong_layer=wl, per_video=[float(a[mv & (E == e)].mean()) for e in sorted(set(E[mv]))], minutes=(time.time() - t0) / 60)
        json.dump(res, open(RES, "w"), indent=1)
        r = R_[key]; print(f"[{split}] {key}: mean {r['mean_cm']:.3f} cm, A3 {r['a3']:.1%}, A5 {r['a5']:.1%}, wrong layer {wl:.1%} (n={r['n']})", flush=True)
    return R_


ARMS = {"H": ("A1offN", HID, OB.MOTION), "HM": ("A1offN", HID, MOT)}
BASE_VAL = (2.199 + 2.295) / 2                                  # current models, v1 hands, official_val20


def val():
    hd = os.path.join(ROOT, "studies", "results", "hands_est_official_val20")
    for tag, (k, hp, mp) in ARMS.items():
        if os.path.exists(hp) and os.path.exists(mp):
            R_ = evaluate(OB.VAL, k, hp, mp, hd, tag)
    res = json.load(open(RES)); R_ = res[OB.VAL]
    sc = {t: (R_[f"{t}_vr_start"]["mean_cm"] + R_[f"{t}_vr_mid"]["mean_cm"]) / 2 for t in ARMS if f"{t}_vr_mid" in R_}
    best = min(sc, key=sc.get); gain = 1 - sc[best] / BASE_VAL
    res["choice"] = dict(scores=sc, base=BASE_VAL, best=best, gain=gain, chosen=best if gain >= 0.03 else None)
    json.dump(res, open(RES, "w"), indent=1)
    print(f"VAL: base {BASE_VAL:.3f} | " + " | ".join(f"{t} {s:.3f}" for t, s in sc.items()) +
          f" -> best {best} ({gain:+.1%}) -> {'GO to official test' if gain >= 0.03 else 'STOP, not adopted'}", flush=True)


def test():
    from scipy.stats import wilcoxon
    res = json.load(open(RES)); ch = res["choice"]["chosen"]; assert ch, "validation did not pass"
    k, hp, mp = ARMS[ch]
    R_ = evaluate(OB.TEST, k, hp, mp, os.path.join(ROOT, "studies", "results", "hands_est"), ch)
    ref = json.load(open(os.path.join(ROOT, "studies", "results", "hand_tracker.json")))["official"]
    for ds in ("vr_start", "vr_mid"):
        a, b = np.array(ref[f"A1off_{ds}"]["per_video"]), np.array(R_[f"{ch}_{ds}"]["per_video"])
        print(f"OFFICIAL {ds}: estimated hands, current models {ref[f'A1off_{ds}']['mean_cm']:.3f} cm -> hand-noise-trained "
              f"{R_[f'{ch}_{ds}']['mean_cm']:.3f} cm (A3 {R_[f'{ch}_{ds}']['a3']:.1%}, A5 {R_[f'{ch}_{ds}']['a5']:.1%}); "
              f"per-video {b.mean() / a.mean() - 1:+.1%} (p={wilcoxon(b, a).pvalue:.2g}) | EPFL 2024: 2.36 / 84.7% / 97.9%", flush=True)


if __name__ == "__main__":
    {"lib": lib, "hidden": hidden, "motion": motion, "val": val, "test": test}[sys.argv[1]]()
