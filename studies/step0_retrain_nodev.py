"""Step 0b (NEXT_STEPS_PLAN.md): retrain the more-data VR velocity model WITHOUT the 70 development garments
(experiments/vr/train_tshirt_big_nodev.npz, 672 videos), same recipe as studies/phase5_data.py (velocity input,
input noise 0.05, 5-step unroll, MSE, 20 epochs). This becomes the reference model for all development-set
screening. Usage: python -I studies/step0_retrain_nodev.py
"""
import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import torch
from vrf_pipeline import windows_vr, load_vr
from pf_sim import PFS, DEV, evaluate
from phase5_dynamics import train

VR = os.path.join(ROOT, "experiments", "vr")
PATH = os.path.join(ROOT, "experiments", "results", "pfvr_p5_train_tshirt_nodev.pt")
OUT = os.path.join(ROOT, "studies", "results", "step0_retrain_nodev.json")

if __name__ == "__main__":
    d = load_vr(os.path.join(VR, "train_tshirt_big_nodev.npz"))
    tr = windows_vr(d, 1); va = windows_vr(load_vr(os.path.join(VR, "val.npz")), 2)
    print(f"training on {len(d['X'])} videos, {len(tr['C'])} windows", flush=True)
    m = PFS(use_vel=True).to(DEV)
    t0 = time.time(); train(m, tr, va, noise=0.05); m.eval(); torch.save(m.state_dict(), PATH)
    mins = (time.time() - t0) / 60; del tr, d
    te = windows_vr(load_vr(os.path.join(VR, "test.npz")), 1)
    ol = {k: float(v) for k, v in evaluate(lambda *a: m.rollout(*a), te, gpu=True).items()}
    json.dump(dict(videos=672, train_minutes=mins, open_loop=ol), open(OUT, "w"), indent=1)
    print(f"done in {mins:.0f} min; open-loop hid_err5 {ol['hid_err5']:.4f} (742-garment model: see phase5_data.json)", flush=True)
