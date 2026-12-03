"""Learned refiner, step 1 (3 Dec 2026): out-of-fold motion models. The refiner learns from filter outputs on the
672 training garments; the motion model inside that filter must not have seen those garments (an in-sample model
drifts less, so the refiner would learn too small a correction). Two folds: fold k = garments with index % 2 == k.
Model for fold k is trained on the OTHER fold with the reference recipe (studies/step0_retrain_nodev.py: velocity
input, noise 0.05, 5-step unroll, 20 epochs). Resumable: skips a fold whose model exists (a killed run restarts that fold's training).
Usage: python -I studies/refine_folds.py <k>
"""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies"), os.path.join(ROOT, "experiments")]
import numpy as np, torch
from vrf_pipeline import windows_vr, load_vr
from pf_sim import PFS, DEV
from phase5_dynamics import train

VR = os.path.join(ROOT, "experiments", "vr")

def fold_data(k, train_on_other=True):
    d = load_vr(os.path.join(VR, "train_tshirt_big_nodev.npz"))
    idx = np.arange(len(d["X"])); sel = idx[idx % 2 != k] if train_on_other else idx[idx % 2 == k]
    return {key: v[sel] for key, v in d.items()}, sel

if __name__ == "__main__":
    k = int(sys.argv[1]); path = os.path.join(ROOT, "experiments", "results", f"pfvr_fold{k}.pt")
    if os.path.exists(path):
        print(f"fold {k} model exists, skipping", flush=True); sys.exit(0)
    d, sel = fold_data(k)
    tr = windows_vr(d, 1); va = windows_vr(load_vr(os.path.join(VR, "val.npz")), 2)
    print(f"fold {k}: training on {len(sel)} videos ({len(tr['C'])} windows)", flush=True)
    torch.manual_seed(k)
    m = PFS(use_vel=True).to(DEV); t0 = time.time(); train(m, tr, va, noise=0.05); m.eval()
    torch.save(m.state_dict(), path + ".tmp"); os.replace(path + ".tmp", path)          # atomic: never a half-written model
    print(f"done fold {k} in {(time.time() - t0) / 60:.0f} min", flush=True)
