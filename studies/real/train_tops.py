"""Category model test: train the VR velocity model on VR-Folding TOPS only (experiments/vr/train_top_new.npz, 673
videos; 60 held out as validation), same recipe as the T-shirt models (velocity input, input noise 0.05, 5-step
unroll, MSE, 20 epochs), then use it on the top-like real RGBench garments.
Prediction (written 2 Dec 2026): on the 13 top-like real folds (hoodie, coat, blazer, sunwear) the Tops model beats
the T-shirt model on reappearance on >= 8/13 folds and beats hold-last on >= 50%.
Usage: python -I studies/real/train_tops.py
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import numpy as np
import torch
from vrf_pipeline import windows_vr, load_vr
from pf_sim import PFS, DEV
from phase5_dynamics import train

VR = os.path.join(ROOT, "experiments", "vr")
PATH = os.path.join(ROOT, "experiments", "results", "pfvr_tops_only.pt")


def split(d, n_val=60, seed=0):
    idx = np.random.default_rng(seed).permutation(len(d["X"])); va, tr = idx[:n_val], idx[n_val:]
    sub = lambda ii: {k: (v[ii] if hasattr(v, "__len__") and len(v) == len(d["X"]) else v) for k, v in d.items()}
    return sub(np.sort(tr)), sub(np.sort(va))


if __name__ == "__main__":
    d = load_vr(os.path.join(VR, "train_top_new.npz")); dtr, dva = split(d)
    tr = windows_vr(dtr, 1); va = windows_vr(dva, 2)
    print(f"training on {len(dtr['X'])} Tops videos ({len(tr['C'])} windows), validation {len(dva['X'])} Tops videos", flush=True)
    m = PFS(use_vel=True).to(DEV)
    t0 = time.time(); train(m, tr, va, noise=0.05); m.eval(); torch.save(m.state_dict(), PATH)
    json.dump(dict(videos=len(dtr["X"]), minutes=(time.time() - t0) / 60),
              open(os.path.join(ROOT, "studies", "results", "real", "train_tops.json"), "w"))
    print(f"done in {(time.time() - t0) / 60:.0f} min -> {PATH}", flush=True)
