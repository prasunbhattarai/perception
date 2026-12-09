"""Reproduce the OFFICIAL VR-Folding split (GarmentTracking, Xue et al. CVPR 2023) for Tshirt folding (9 Dec 2026).

Their code (github.com/xiaoxiaoxh/GarmentTracking, datasets/tracking_dataset.py, SparseUnet3DTrackingDataModule2):
instances = sample keys' first field, grouped (pandas sorts them); split [8, 1, 1] of the instance count (leftover to
train); np.random.RandomState(seed=0).permutation over instance indices; train / val / test = consecutive slices.
Configs predict_tracking_gt.yaml / predict_tracking_noise.yaml: dataset_split [8,1,1], split_seed 0.
Check: 989 instances / 66,830 samples, which matches their Supp. Tab. 4 (Shirt folding 989 instances, 66,830 frames).
Writes experiments/vr/official_{train,val,test}_garments.txt (instance ids). Usage: python -I experiments/vrf_official_split.py
"""
import os, pickle
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def split(category="Tshirt"):
    idx = pickle.load(open(os.path.join(ROOT, "data_dl", "vrfolding", "index.pkl"), "rb"))
    keys = set()
    for x in idx["samples"]:
        p = x[0].split("/")
        if len(p) >= 4 and p[1] == category and p[2] == "samples" and p[3] and not p[3].startswith("."):
            keys.add(p[3])
    inst = sorted({k.split("_")[0] for k in keys})
    n = len(inst); sp = (np.array([8, 1, 1]) / 10 * n).astype(np.int64); sp[0] += n - sp.sum()
    perm = np.random.RandomState(seed=0).permutation(np.arange(n))
    parts = perm[:sp[0]], perm[sp[0]:sp[0] + sp[1]], perm[sp[0] + sp[1]:]
    return len(keys), n, [sorted(inst[i] for i in p) for p in parts]


if __name__ == "__main__":
    ns, n, (tr, va, te) = split()
    print(f"Tshirt folding: {ns} samples, {n} instances -> train {len(tr)} / val {len(va)} / test {len(te)}")
    assert (ns, n) == (66830, 989), "does not match the paper's counts"
    for nm, s in (("train", tr), ("val", va), ("test", te)):
        open(os.path.join(ROOT, "experiments", "vr", f"official_{nm}_garments.txt"), "w").write("\n".join(s) + "\n")
