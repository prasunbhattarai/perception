"""VR lever: is the VR ParticleFormer too small? Same recipe as the VR default (velocity input, noise 0.05,
5-step unroll, 20 epochs) with a wider / deeper transformer:
  d 256, 3 layers   (wider)
  d 128, 6 layers   (deeper)
Open-loop on VR test windows + inside the current default filter on VR validation, paired with the VR velocity
model. Resumable. Usage: python -I studies/phase5_bigvr.py
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import numpy as np
import torch
from vrf_pipeline import windows_vr, load_vr
from pf_sim import PFS, DEV, evaluate
from phase5_dynamics import train
import phase5_retune as RT
import phase4_pilot as P
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "phase5_bigvr.json")
VR = os.path.join(ROOT, "experiments", "vr")
VARIANTS = [("wider (d 256, 3 layers)", dict(d=256, layers=3)), ("deeper (d 128, 6 layers)", dict(d=128, layers=6))]
EPS = {"vr_start": list(range(8)), "vr_mid": list(range(8))}


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    ref = json.load(open(os.path.join(ROOT, "studies", "results", "phase5_dynamics.json")))["velocity input, noise 0.05"]
    tr = va = te = None
    for tag, kw in VARIANTS:
        R = res.setdefault(tag, {})
        path = os.path.join(ROOT, "experiments", "results", f"pfvr_p5_big_d{kw['d']}_l{kw['layers']}.pt")
        if not os.path.exists(path):
            if tr is None:
                tr = windows_vr(load_vr(os.path.join(VR, "train.npz")), 1); va = windows_vr(load_vr(os.path.join(VR, "val.npz")), 2)
            print(f"[{tag}] training on {len(tr['C'])} VR windows", flush=True)
            m = PFS(use_vel=True, **kw).to(DEV)
            t0 = time.time(); train(m, tr, va, noise=0.05); m.eval(); torch.save(m.state_dict(), path)
            R["train_minutes"] = (time.time() - t0) / 60
        if "open_loop" not in R:
            te = te or windows_vr(load_vr(os.path.join(VR, "test.npz")), 1)
            m = PFS(use_vel=True, **kw).to(DEV); m.load_state_dict(torch.load(path, map_location=DEV)); m.eval()
            R["open_loop"] = {k: float(v) for k, v in evaluate(lambda *a: m.rollout(*a), te, gpu=True).items()}
        json.dump(res, open(OUT, "w"), indent=1)
        for ds, eps in EPS.items():
            if ds in R:
                continue
            cfg = dataclasses.replace(RT.default(ds), name=f"p5d_{ds}", split="val", episodes=eps,
                                      model_path=os.path.relpath(path, ROOT).replace("\\", "/"))
            d = store.run_dir(cfg)
            rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
            _, cal = P.load(cfg)
            pe = {str(r["episode"]): r["err_hidden"] for r in rows}
            rp = {str(k): v for k, v in ref[ds]["per_episode"].items()}
            c = sorted(set(pe) & set(rp)); a = np.array([pe[e] for e in c]); b = np.array([rp[e] for e in c])
            R[ds] = dict(median=float(np.median(a)), mean=float(a.mean()), ref_median=float(np.median(b)), ref_mean=float(b.mean()),
                         wins=float(np.mean(a < b)), cov95=cal["coverage"]["95%"], per_episode=pe)
            json.dump(res, open(OUT, "w"), indent=1)
        print(f"[{tag}] open-loop hid_err5 {R['open_loop']['hid_err5']:.4f} (VR velocity model 0.4240)", flush=True)
        for ds in EPS:
            r = R[ds]
            print(f"   {ds:8s} median {r['median']:.4f} vs {r['ref_median']:.4f} ({(r['median'] / r['ref_median'] - 1) * 100:+.1f}%)  "
                  f"mean {r['mean']:.4f} vs {r['ref_mean']:.4f}  wins {r['wins']:.0%}  cov95 {r['cov95']:.2f}", flush=True)
    print("BIG VR STUDY COMPLETE")


if __name__ == "__main__":
    main()
