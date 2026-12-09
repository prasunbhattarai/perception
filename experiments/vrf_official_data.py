"""Build the OFFICIAL-split data files (9 Dec 2026) from every converted T-shirt folding video we have.

Split = experiments/vrf_official_split.py (GarmentTracking's own split, reproduced exactly). Garment = instance id
(video name field 1). Writes:
  experiments/vr/official_train.npz   all our videos whose garment is in the official TRAIN list
  experiments/vr/official_val20.npz   20 official-VAL videos (fixed seed): model selection only
  experiments/vr/official_test.npz    all our videos whose garment is in the official TEST list
Leak checks: no garment in two files. Usage: python -I experiments/vrf_official_data.py
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "studies")]
import numpy as np
from vrf_convert_extra import save
from make_dev_split import videos

VR = os.path.join(ROOT, "experiments", "vr")
SOURCES = ("train_tshirt_big", "val", "test_all", "test_extra")     # together: every converted T-shirt folding video

if __name__ == "__main__":
    off = {nm: set(open(os.path.join(VR, f"official_{nm}_garments.txt")).read().split()) for nm in ("train", "val", "test")}
    out, seen = {k: [] for k in off}, set()
    for src in SOURCES:
        for e in videos(os.path.join(VR, f"{src}.npz")):
            if e["name"] in seen:
                continue
            seen.add(e["name"]); g = e["name"].split("_")[1]
            for k, s in off.items():
                if g in s:
                    out[k].append(e)
    for k in out:
        out[k].sort(key=lambda e: e["name"])
    gs = {k: {e["name"].split("_")[1] for e in v} for k, v in out.items()}
    assert not (gs["train"] & gs["val"]) and not (gs["train"] & gs["test"]) and not (gs["val"] & gs["test"])
    rng = np.random.default_rng(20261209); v20 = [out["val"][i] for i in sorted(rng.choice(len(out["val"]), 20, replace=False))]
    save(os.path.join(VR, "official_train.npz"), out["train"]); save(os.path.join(VR, "official_val20.npz"), v20)
    save(os.path.join(VR, "official_test.npz"), out["test"])
    for k in out:
        print(f"official {k}: {len(out[k])} videos / {len(gs[k])} of {len(off[k])} garments")
