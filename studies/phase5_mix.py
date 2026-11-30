"""Phase 5d: multi-model ensemble on VR (config model_mix; filters.transitions.MixTransition).

Wrong-layer diagnostic: in ~60% of wrong-layer events ALL 48 members sit on the wrong part, and the floor test
showed the remaining VR error is SYSTEMATIC motion error (random per-step noise up to 0.1 barely hurts). With
one model every member shares that bias. Here member i is moved by model i % M, using VR models already
trained in Phase 5d, so their different biases spread across the ensemble.
  mix 2: velocity model + geodesic model
  mix 3: + sim-pretrained (lr 1e-3)
  mix 4: + velocity, input noise 0.1
Inside the current default filter on VR validation (start 0-7, mid 0-7), paired with the velocity model.
Resumable. Usage: python -I studies/phase5_mix.py
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase5_retune as RT
import phase4_pilot as P
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "phase5_mix.json")
M = "experiments/results/"
EXTRA = [M + "pfvr_p5_geo.pt", M + "pfvr_p5_simpre_lr0001.pt", M + "pfvr_p5_velocity_input_noise_01.pt"]
VARIANTS = [("mix 2: velocity + geodesic", EXTRA[:1]), ("mix 3: + sim-pretrained", EXTRA[:2]), ("mix 4: + velocity noise 0.1", EXTRA[:3])]
EPS = {"vr_start": list(range(8)), "vr_mid": list(range(8))}


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    ref = json.load(open(os.path.join(ROOT, "studies", "results", "phase5_dynamics.json")))["velocity input, noise 0.05"]
    for tag, mix in VARIANTS:
        R = res.setdefault(tag, {})
        for ds, eps in EPS.items():
            if ds in R:
                continue
            cfg = dataclasses.replace(RT.default(ds), name=f"p5mix_{ds}", split="val", episodes=eps, model_mix=list(mix))
            d = store.run_dir(cfg)
            rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
            _, cal = P.load(cfg)
            pe = {str(r["episode"]): r["err_hidden"] for r in rows}
            rp = {str(k): v for k, v in ref[ds]["per_episode"].items()}
            c = sorted(set(pe) & set(rp)); a = np.array([pe[e] for e in c]); b = np.array([rp[e] for e in c])
            R[ds] = dict(median=float(np.median(a)), mean=float(a.mean()), ref_median=float(np.median(b)), ref_mean=float(b.mean()),
                         wins=float(np.mean(a < b)), cov95=cal["coverage"]["95%"], per_episode=pe)
            json.dump(res, open(OUT, "w"), indent=1)
        print(f"[{tag}]", flush=True)
        for ds in EPS:
            r = R[ds]
            print(f"   {ds:8s} median {r['median']:.4f} vs velocity model {r['ref_median']:.4f} ({(r['median'] / r['ref_median'] - 1) * 100:+.1f}%)  "
                  f"mean {r['mean']:.4f} vs {r['ref_mean']:.4f}  wins {r['wins']:.0%}  cov95 {r['cov95']:.2f}", flush=True)
    print("MIX STUDY COMPLETE")


if __name__ == "__main__":
    main()
