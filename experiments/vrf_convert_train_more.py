"""Enlarge the VR-Folding TRAINING set without touching validation or test.

Takes newly downloaded videos (one or more folders) and keeps only those that are
(a) not already in any existing split (train, val, test, test_extra), and
(b) from garment instances (category + instance id) that do NOT appear in val, test or test_extra,
so no validation/test garment can leak into training. They are converted exactly like vrf_convert.py.
Writes  <vr>/<tag>_new.npz  (only the new videos) and  <vr>/<tag>.npz  (original train + new).
Usage: python -I vrf_convert_train_more.py <vr_dir> <tag> <videos_dir> [<videos_dir> ...]
"""
import glob, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vrf_convert import convert_video
from vrf_convert_extra import names_of, save


def key(name):
    p = name.split("_")
    return p[0], p[1]                     # (category, garment instance)


def conv(f):
    try:
        e = convert_video(f, 225); e["name"] = os.path.basename(f)[:-4]
        return e
    except Exception as err:              # a broken video is skipped, not fatal
        print(f"  SKIP {os.path.basename(f)}: {type(err).__name__}: {err}", flush=True)
        return None


if __name__ == "__main__":
    vr, tag, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
    old = {sp: names_of(os.path.join(vr, f"{sp}.npz")) for sp in ("train", "val", "test", "test_extra")}
    old_all = set(sum(old.values(), []))
    held_out = {key(n) for sp in ("val", "test", "test_extra") for n in old[sp]}
    files, dup, leak = [], 0, 0
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
            n = os.path.basename(f)[:-4]
            if n in old_all: dup += 1; continue
            if key(n) in held_out: leak += 1; continue
            files.append(f)
    print(f"new training videos {len(files)}; skipped duplicates {dup}; skipped (garment in val/test) {leak}", flush=True)
    with Pool(6) as pool:
        new = [e for e in pool.imap(conv, files, chunksize=4) if e is not None]
    print(f"converted {len(new)}", flush=True)
    save(os.path.join(vr, f"{tag}_new.npz"), new)
    t = np.load(os.path.join(vr, "train.npz"))
    orig = [dict(X=t["X"][i][:t["length"][i]], vis=t["vis"][i][:t["length"][i]], gpos=t["gpos"][i][:t["length"][i]],
                 gflag=t["gflag"][i][:t["length"][i]], geo=t["geo"][i], length=int(t["length"][i]),
                 spacing=float(t["spacing"][i]), name=str(t["names"][i])) for i in range(len(t["X"]))]
    save(os.path.join(vr, f"{tag}.npz"), orig + new)
    # leak check on the written file
    names = names_of(os.path.join(vr, f"{tag}.npz"))
    assert not ({key(n) for n in names} & held_out), "LEAK: a validation/test garment is in the training set"
    print(f"{tag}: {len(names)} training videos (original {len(orig)} + new {len(new)}); leak check passed", flush=True)
