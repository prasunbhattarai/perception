"""Phase 5d follow-up: velocity-input ParticleFormer for the SIMULATOR (the VR winner of studies/phase5_dynamics.py).

Same training recipe as experiments/pf_sim.py (5-step unroll, MSE, 20 epochs, train windows stride 2), plus
velocity input and input noise 0.05 / 0.1. Evaluated open-loop on the sim test windows and inside the Phase 5
default filter on sim validation episodes 0-11, paired with the deployed sim model (same seeds).
Resumable: models in experiments/results/pfsim_p5_<tag>.pt.
Usage: python -I studies/phase5_dynamics_sim.py
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import numpy as np
import torch
from pf_sim import PFS, DEV, evaluate, load_windows
from phase5_dynamics import train
import phase5_under_surface as U
import phase4_pilot as P
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "phase5_dynamics_sim.json")
SIM = os.path.join(ROOT, "experiments", "sim")
VARIANTS = [
    ("deployed model (original)", dict(path="experiments/results/pfsim_faith_mse.pt")),
    ("velocity input, noise 0.05", dict(noise=0.05, use_vel=True)),
    ("velocity input, noise 0.1", dict(noise=0.1, use_vel=True)),
]
EPS = list(range(12))


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    tr = va = te = None
    for tag, opt in VARIANTS:
        R = res.setdefault(tag, {})
        slug = tag.replace(" ", "_").replace(",", "").replace(".", "")
        path = os.path.join(ROOT, opt["path"]) if "path" in opt else os.path.join(ROOT, "experiments", "results", f"pfsim_p5_{slug}.pt")
        use_vel = opt.get("use_vel", False)
        if te is None:
            te = load_windows(os.path.join(SIM, "test.npz"), stride=2)
        if not os.path.exists(path):
            if tr is None:
                tr = load_windows(os.path.join(SIM, "train.npz"), stride=2)
                va = load_windows(os.path.join(SIM, "val.npz"), stride=4)
            print(f"[{tag}] training on {len(tr['C'])} windows", flush=True)
            t0 = time.time()
            m = PFS(use_vel=use_vel).to(DEV)
            train(m, tr, va, noise=opt.get("noise", 0.01))
            m.eval(); torch.save(m.state_dict(), path)
            R["train_minutes"] = (time.time() - t0) / 60
        if "open_loop" not in R:
            m = PFS(use_vel=use_vel).to(DEV); m.load_state_dict(torch.load(path, map_location=DEV)); m.eval()
            R["open_loop"] = {k: float(v) for k, v in evaluate(lambda *a: m.rollout(*a), te, gpu=True).items()}
        if "sim" not in R:
            base = dataclasses.replace(U.phase5_default("sim"), name="p5d_sim", split="val", episodes=EPS)
            cfg = dataclasses.replace(base, model_path=os.path.relpath(path, ROOT).replace("\\", "/"), model_use_vel=use_vel)
            d = store.run_dir(cfg)
            rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
            _, cal = P.load(cfg)
            R["sim"] = dict(median=float(np.median([r["err_hidden"] for r in rows])), mean=float(np.mean([r["err_hidden"] for r in rows])),
                            cov95=cal["coverage"]["95%"], per_episode={int(r["episode"]): r["err_hidden"] for r in rows})
        json.dump(res, open(OUT, "w"), indent=1)
        ol = R["open_loop"]
        b = res[VARIANTS[0][0]]["sim"]["per_episode"]; pe = R["sim"]["per_episode"]
        pe = {str(k): v for k, v in pe.items()}; b = {str(k): v for k, v in b.items()}
        wins = np.mean([pe[e] < b[e] for e in b])
        print(f"[{tag:28s}] open-loop hid_err5 {ol['hid_err5']:.4f} | in filter (sim validation): median {R['sim']['median']:.4f} "
              f"mean {R['sim']['mean']:.4f} (cov95 {R['sim']['cov95']:.2f}) wins vs deployed {wins:.0%}", flush=True)
    print("SIM DYNAMICS COMPLETE")


if __name__ == "__main__":
    main()
