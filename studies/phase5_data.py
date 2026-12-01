"""VR lever: more training data. Retrain the VR velocity model (same recipe as the current default: velocity input,
input noise 0.05, 5-step unroll, MSE, 20 epochs) on the enlarged VR-Folding training set, with ONLY the
amount of data changed:
  T-shirts x4.5 : experiments/vr/train_tshirt_big.npz (original 161 + newly downloaded T-shirts)
Validation and test garments are untouched (leak check in experiments/vrf_convert_train_more.py).
Open-loop on VR test windows + inside the current default filter on VR validation (start 0-7, mid 0-7),
paired with the current VR velocity model. Resumable. Usage: python -I studies/phase5_data.py [tag ...]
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

OUT = os.path.join(ROOT, "studies", "results", "phase5_data.json")
VR = os.path.join(ROOT, "experiments", "vr")
SETS = {"train_tshirt_big": "T-shirts x4.5 (velocity model, same recipe)"}
EPS = {"vr_start": list(range(8)), "vr_mid": list(range(8))}


def main(tags):
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    ref = json.load(open(os.path.join(ROOT, "studies", "results", "phase5_dynamics.json")))["velocity input, noise 0.05"]
    va = te = None
    for tg in tags:
        tag = SETS[tg]; R = res.setdefault(tag, {})
        path = os.path.join(ROOT, "experiments", "results", f"pfvr_p5_{tg}.pt")
        if not os.path.exists(path):
            d = load_vr(os.path.join(VR, f"{tg}.npz"))
            tr = windows_vr(d, 1); va = va or windows_vr(load_vr(os.path.join(VR, "val.npz")), 2)
            R["videos"] = int(len(d["X"])); R["windows"] = int(len(tr["C"]))
            print(f"[{tag}] training on {len(d['X'])} videos, {len(tr['C'])} windows", flush=True)
            m = PFS(use_vel=True).to(DEV)
            t0 = time.time(); train(m, tr, va, noise=0.05); m.eval(); torch.save(m.state_dict(), path)
            R["train_minutes"] = (time.time() - t0) / 60
            del tr, d
        if "open_loop" not in R:
            te = te or windows_vr(load_vr(os.path.join(VR, "test.npz")), 1)
            m = PFS(use_vel=True).to(DEV); m.load_state_dict(torch.load(path, map_location=DEV)); m.eval()
            R["open_loop"] = {k: float(v) for k, v in evaluate(lambda *a: m.rollout(*a), te, gpu=True).items()}
        json.dump(res, open(OUT, "w"), indent=1)
        for ds, eps in EPS.items():
            if ds in R:
                continue
            cfg = dataclasses.replace(RT.default(ds), name=f"p5d_{ds}", split="val", episodes=eps,
                                      model_path=os.path.relpath(path, ROOT).replace("\\", "/"))
            dd = store.run_dir(cfg)
            rows, _, _ = run(cfg, resume_dir=dd); store.finalize(cfg, dd, rows)
            _, cal = P.load(cfg)
            pe = {str(r["episode"]): r["err_hidden"] for r in rows}
            rp = {str(k): v for k, v in ref[ds]["per_episode"].items()}
            c = sorted(set(pe) & set(rp)); a = np.array([pe[e] for e in c]); b = np.array([rp[e] for e in c])
            R[ds] = dict(median=float(np.median(a)), mean=float(a.mean()), ref_median=float(np.median(b)), ref_mean=float(b.mean()),
                         wins=float(np.mean(a < b)), cov95=cal["coverage"]["95%"], per_episode=pe)
            json.dump(res, open(OUT, "w"), indent=1)
        print(f"[{tag}] open-loop hid_err5 {R['open_loop']['hid_err5']:.4f} (current VR model 0.4240)", flush=True)
        for ds in EPS:
            r = R[ds]
            print(f"   {ds:8s} median {r['median']:.4f} vs current {r['ref_median']:.4f} ({(r['median'] / r['ref_median'] - 1) * 100:+.1f}%)  "
                  f"mean {r['mean']:.4f} vs {r['ref_mean']:.4f}  wins {r['wins']:.0%}  cov95 {r['cov95']:.2f}", flush=True)
    print("DATA STUDY COMPLETE")


if __name__ == "__main__":
    main(sys.argv[1:] or list(SETS))
