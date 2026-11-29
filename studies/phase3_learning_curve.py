"""Does ParticleFormer improve with more training data? (VR-Folding T-shirts)

Retrains the VR ParticleFormer (same recipe as experiments/vrf_pipeline.py: faithful PFS, MSE, 20 epochs)
on nested subsets of the 161 training garments (40, 80, 161), then measures
  1. open-loop prediction error on the test windows (1-step and 5-step mean), and
  2. hidden-part error INSIDE the Phase 2 default filter (silhouette + uncertainty growth + auto graph)
     on the same 60-episode pilot subsets of VR flat start and VR half-folded (paired, CRN seeds).
If error is still falling steeply from 80 to 161 garments, more data should pay off.

Resumable: trained models are kept (experiments/results/pfvr_lc<n>.pt); filter runs are stored per episode.
Usage: python -I studies/phase3_learning_curve.py
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import numpy as np
import torch
from vrf_pipeline import windows_vr, load_vr
from pf_sim import PFS, DEV, train as pf_train, evaluate
import phase3_pilot as S
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "phase3_learning_curve.json")
SIZES = (40, 80, 161)
VR = os.path.join(ROOT, "experiments", "vr")


def subset(d, idx):
    return {k: (v[idx] if k != "names" or True else v) for k, v in d.items()}


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    tr_all = load_vr(os.path.join(VR, "train.npz"))
    order = np.random.default_rng(0).permutation(len(tr_all["X"]))           # nested subsets
    va = windows_vr(load_vr(os.path.join(VR, "val.npz")), 2)
    te = windows_vr(load_vr(os.path.join(VR, "test.npz")), 1)
    for n in SIZES:
        key = str(n); R = res.setdefault(key, {})
        path = os.path.join(ROOT, "experiments", "results", f"pfvr_lc{n}.pt")
        if not os.path.exists(path):
            tr = windows_vr(subset(tr_all, np.sort(order[:n])), 1)
            print(f"[{n} garments] training on {len(tr['C'])} windows", flush=True)
            t0 = time.time()
            m = PFS(use_vel=False).to(DEV); pf_train(m, tr, va, "mse", epochs=20); m.eval()
            torch.save(m.state_dict(), path)
            R["train_minutes"] = (time.time() - t0) / 60
        if "open_loop" not in R:
            m = PFS(use_vel=False).to(DEV); m.load_state_dict(torch.load(path, map_location=DEV)); m.eval()
            R["open_loop"] = {k: float(v) for k, v in evaluate(lambda *a: m.rollout(*a), te, gpu=True).items()}
        for ds in ("vr_start", "vr_mid"):
            if ds in R:
                continue
            base = [c for d, t, c in S.configs() if d == ds and t == "learned"][0]
            cfg = dataclasses.replace(base, name=f"p3lc_{ds}_n{n}", model_path=os.path.relpath(path, ROOT).replace("\\", "/"))
            d = store.run_dir(cfg)
            rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
            R[ds] = dict(median=float(np.median([r["err_hidden"] for r in rows])), n=len(rows),
                         per_episode={int(r["episode"]): r["err_hidden"] for r in rows})
        json.dump(res, open(OUT, "w"), indent=1)
        ol = R["open_loop"]
        print(f"[{n:3d} garments] open-loop {', '.join(f'{k} {v:.4f}' for k, v in ol.items())}  |  in filter: "
              f"VR start {R['vr_start']['median']:.4f}  VR mid {R['vr_mid']['median']:.4f}", flush=True)
    print("LEARNING CURVE COMPLETE")


if __name__ == "__main__":
    main()
