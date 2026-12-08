"""8 Dec 2026, step 1 of the accuracy/confidence plan: a NEW untouched folding test set (test_all, the reserved set,
was used on 7 Dec). Holds out N garments (by instance, fixed seed) from experiments/vr/train_tshirt_big_nodev.npz:
  experiments/vr/test_fold2.npz        held-out videos (never trained, tuned or selected on)
  experiments/vr/train_nodev_v2.npz    the remaining training videos
  experiments/vr/test_fold2_garments.txt
Every model compared on test_fold2 must be trained on train_nodev_v2 only (baseline R0 is retrained).
Usage: python -I studies/make_test2_split.py
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "studies")]
import numpy as np
from vrf_convert_extra import save, names_of
from make_dev_split import videos

VR = os.path.join(ROOT, "experiments", "vr"); N, SEED = 70, 20261208

if __name__ == "__main__":
    key = lambda n: n.split("_")[1]
    tr = videos(os.path.join(VR, "train_tshirt_big_nodev.npz"))
    inst = sorted({key(e["name"]) for e in tr})
    held = set(np.random.default_rng(SEED).choice(inst, N, replace=False).tolist())
    test = [e for e in tr if key(e["name"]) in held]; rest = [e for e in tr if key(e["name"]) not in held]
    used = {key(n) for sp in ("val", "dev", "test", "test_all", "test_extra") for n in names_of(os.path.join(VR, f"{sp}.npz"))}
    assert not (held & used), "test_fold2 garment found in another split"
    assert not (held & {key(e["name"]) for e in rest}), "test_fold2 garment left in training"
    save(os.path.join(VR, "test_fold2.npz"), test); save(os.path.join(VR, "train_nodev_v2.npz"), rest)
    open(os.path.join(VR, "test_fold2_garments.txt"), "w").write("\n".join(sorted(e["name"] for e in test)) + "\n")
    print(f"test_fold2: {len(test)} videos / {len(held)} garments; train_nodev_v2: {len(rest)} videos; leak checks passed")
