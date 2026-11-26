"""Enlarge the VR-Folding TEST set without touching the train/val split.

Takes the extra downloaded videos (videos_extra/) and keeps only those that are
(a) not already among the original 201 videos, and
(b) from garment instances that do not appear in the original train or val splits.
They are converted exactly like vrf_convert.py and written to experiments/vr/test_extra.npz.
test_all.npz is the original test split plus the extras.
Usage: python -I vrf_convert_extra.py <videos_extra_dir> <vr_dir>
"""
import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vrf_convert import convert_video


def names_of(path):
    return [str(n) for n in np.load(path)["names"]]


def save(path, L):
    Tm = max(e["length"] for e in L)
    pad = lambda a: np.concatenate([a, np.repeat(a[-1:], Tm - len(a), 0)])
    np.savez_compressed(path, X=np.stack([pad(e["X"]) for e in L]), vis=np.stack([pad(e["vis"]) for e in L]),
                        gpos=np.stack([pad(e["gpos"]) for e in L]), gflag=np.stack([pad(e["gflag"]) for e in L]),
                        geo=np.stack([e["geo"] for e in L]), length=np.array([e["length"] for e in L]),
                        spacing=np.array([e["spacing"] for e in L]), names=np.array([e["name"] for e in L]))


if __name__ == "__main__":
    xdir, vr = sys.argv[1], sys.argv[2]
    old = {sp: names_of(os.path.join(vr, f"{sp}.npz")) for sp in ("train", "val", "test")}
    old_all = set(sum(old.values(), []))
    used_inst = {n.split("_")[1] for sp in ("train", "val") for n in old[sp]}
    keep, skip_dup, skip_inst = [], 0, 0
    for f in sorted(glob.glob(os.path.join(xdir, "*.npz"))):
        n = os.path.basename(f)[:-4]
        if n in old_all: skip_dup += 1; continue
        if n.split("_")[1] in used_inst: skip_inst += 1; continue
        e = convert_video(f, 225); e["name"] = n; keep.append(e)
    print(f"extra videos kept {len(keep)}; skipped duplicates {skip_dup}; skipped (garment in train/val) {skip_inst}")
    save(os.path.join(vr, "test_extra.npz"), keep)
    t = np.load(os.path.join(vr, "test.npz"))
    orig = [dict(X=t["X"][i][:t["length"][i]], vis=t["vis"][i][:t["length"][i]], gpos=t["gpos"][i][:t["length"][i]],
                 gflag=t["gflag"][i][:t["length"][i]], geo=t["geo"][i], length=int(t["length"][i]),
                 spacing=float(t["spacing"][i]), name=str(t["names"][i])) for i in range(len(t["X"]))]
    save(os.path.join(vr, "test_all.npz"), orig + keep)
    print(f"test_all: {len(orig) + len(keep)} garments-videos (original test {len(orig)} + extra {len(keep)})")
