"""Whole-garment hidden-state model (stage 2 of the whole-garment build, 13 Dec 2026).

Same recipe as studies/hand_noise_train.hidden (A1 + hand noise, 30k steps, batch 64, AdamW 5e-4, selection on
official_val20 with the standard fixed validation set), with two changes so the model sees what the whole-garment
filter gives it:
  * replay half: real whole-garment TAPNext++ tracks (studies/wg_tracks.py, queries at first appearance, Q = 225) for
    official-train videos, instead of the t0-visible replays;
  * standard half: with probability WG_SHARE the sample uses ALL 225 particles from t0 = 0 (every particle "seen" at
    t0 = the given start state), otherwise the usual t0-visible sample.
Output: experiments/results/acc_A1offN_wg.pt.

Usage: STEP2_SPLIT=official_train python -I studies/wg_tracks.py run 300     (tracks first)
       python -I studies/wg_train.py hidden
"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, ROOT)
import hidden_model as H
import official_bench as OB
import hand_noise_train as HN

WG_DIR = os.path.join(ROOT, "studies", "results", "step2_wg")
HID_WG = os.path.join(ROOT, "experiments", "results", "acc_A1offN_wg.pt")
WG_SHARE = 0.5


def sample_wg(ep, rng):
    """Standard sample with all particles tracked from t0 = 0 (start state given for every particle)."""
    v = ep["vis"].copy(); v[:, 0] = True
    keep = ep["vis"]; ep["vis"] = v
    try:
        return H._sample_orig(ep, rng, t0=0)
    finally:
        ep["vis"] = keep


def hidden():
    import acc_plan as A
    if os.path.exists(HID_WG):
        print("hidden_wg: exists", flush=True); return
    seqs = HN.load_lib(); rng0 = np.random.default_rng(123)
    A.TRAIN = OB.TRAIN; A.MODEL["A1offN_wg"] = HID_WG; H.MODEL["A1offN_wg"] = HID_WG
    A.RES = os.path.join(ROOT, "studies", "results", "wg_train.json")
    A.STEP2 = WG_DIR
    eps = H.load_real(OB.TRAIN); n = A.load_replays(eps)
    assert n >= 250, f"needs whole-garment tracks for >= 250 official-train videos, found {n}"
    for e in eps:
        e["hand_var"] = [HN.noisy_hands(e["gpos"], e["gflag"], rng0, seqs) for _ in range(4)]
    print(f"hidden_wg: {n} of {len(eps)} official-train videos have whole-garment tracks", flush=True)
    H._sample_orig = H.sample
    s_std, s_rep = H.sample, A.sample_replay

    def std(ep, rng, *a, **k):
        if not a and not k and rng.random() < WG_SHARE:
            return sample_wg(ep, rng)
        return s_std(ep, rng, *a, **k)

    def with_hands(fn):
        def g(ep, rng, *a, **k):
            if "hand_var" in ep and rng.random() < HN.NOISY_SHARE:
                gp, gf = ep["hand_var"][int(rng.integers(4))]
                keep = ep["gpos"], ep["gflag"]; ep["gpos"], ep["gflag"] = gp, gf
                try:
                    return fn(ep, rng, *a, **k)
                finally:
                    ep["gpos"], ep["gflag"] = keep
            return fn(ep, rng, *a, **k)
        return g
    H.sample = with_hands(std); A.sample_replay = with_hands(s_rep)
    orig = H.load_real
    H.load_real = lambda split, _e=eps: _e if split == OB.TRAIN else orig(OB.VAL if split == "val" else split)
    try:
        A.train("A1offN_wg", sample_fn=A.a1_batch)
    finally:
        H.load_real = orig; H.sample = s_std; A.sample_replay = s_rep


if __name__ == "__main__":
    {"hidden": hidden}[sys.argv[1]]()
