"""Step 0b (NEXT_STEPS_PLAN.md): a development set for screening and tuning, so the test sets are touched only
by finalists. Holds out N_DEV garments (random, fixed seed) from the 580 newly downloaded T-shirt garments
(experiments/vr/train_tshirt_big_new.npz, never in val/test). Writes
  experiments/vr/dev.npz                     the held-out videos (split name "dev" for the harness)
  experiments/vr/train_tshirt_big_nodev.npz  original 161 + the remaining new videos (training)
  experiments/vr/dev_garments.txt            the held-out garment list
Usage: python -I studies/make_dev_split.py
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import numpy as np
from vrf_convert_extra import save, names_of

VR = os.path.join(ROOT, "experiments", "vr")
N_DEV, SEED = 70, 20261201


def videos(path):
    z = np.load(path); t = {k: z[k] for k in z.files}; del z
    return [dict(X=t["X"][i][:t["length"][i]], vis=t["vis"][i][:t["length"][i]], gpos=t["gpos"][i][:t["length"][i]],
                 gflag=t["gflag"][i][:t["length"][i]], geo=t["geo"][i], length=int(t["length"][i]),
                 spacing=float(t["spacing"][i]), name=str(t["names"][i])) for i in range(len(t["X"]))]


if __name__ == "__main__":
    key = lambda n: n.split("_")[1]
    new = videos(os.path.join(VR, "train_tshirt_big_new.npz"))
    inst = sorted({key(e["name"]) for e in new})
    dev_inst = set(np.random.default_rng(SEED).choice(inst, N_DEV, replace=False).tolist())
    dev = [e for e in new if key(e["name"]) in dev_inst]
    rest = [e for e in new if key(e["name"]) not in dev_inst]
    orig = videos(os.path.join(VR, "train.npz"))
    held = {key(n) for sp in ("val", "test", "test_all") for n in names_of(os.path.join(VR, f"{sp}.npz"))}
    assert not (dev_inst & held), "dev garment found in val/test"
    assert not (dev_inst & {key(e["name"]) for e in orig + rest}), "dev garment found in training"
    save(os.path.join(VR, "dev.npz"), dev)
    save(os.path.join(VR, "train_tshirt_big_nodev.npz"), orig + rest)
    open(os.path.join(VR, "dev_garments.txt"), "w").write("\n".join(sorted(e["name"] for e in dev)) + "\n")
    print(f"dev: {len(dev)} videos / {len(dev_inst)} garments; training: {len(orig) + len(rest)} videos "
          f"(original {len(orig)} + new {len(rest)}); leak checks passed")
