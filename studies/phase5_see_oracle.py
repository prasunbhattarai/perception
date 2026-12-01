"""Diagnostic for "see this frame": why is most of its open-loop gain (-44%) lost inside the filter?

Runs the velocity model and the see-this-frame model with ORACLE observations (labelled, dataset visibility) in
place of the label-free tracker, on VR validation (start 0-7, mid 0-7). If the see model's gain over the velocity
model is much larger with oracle observations, tracker errors are what lose it (fix: train with tracker-like
errors). If it stays small, the way the correction is applied in the filter is the problem.
Resumable. Usage: python -I studies/phase5_see_oracle.py
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase5_retune as RT
import phase4_pilot as P
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "phase5_see_oracle.json")
EPS = {"vr_start": list(range(8)), "vr_mid": list(range(8))}
MODELS = [("velocity model", None), ("see this frame", "experiments/results/pfvr_p5_see_train.pt")]


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for ds, eps in EPS.items():
        for tag, path in MODELS:
            key = f"{tag}, oracle observations"
            R = res.setdefault(ds, {})
            if key in R:
                continue
            cfg = dataclasses.replace(RT.default(ds), name=f"p5seeo_{ds}", split="val", episodes=eps, obs_model="oracle",
                                      obs_params=None, calib_labels="all")
            if path:
                cfg = dataclasses.replace(cfg, model_path=path)
            d = store.run_dir(cfg)
            rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
            _, cal = P.load(cfg)
            R[key] = dict(median=float(np.median([r["err_hidden"] for r in rows])), mean=float(np.mean([r["err_hidden"] for r in rows])),
                          cov95=cal["coverage"]["95%"], per_episode={str(r["episode"]): r["err_hidden"] for r in rows})
            json.dump(res, open(OUT, "w"), indent=1)
        a, b = R["see this frame, oracle observations"], R["velocity model, oracle observations"]
        w = np.mean([a["per_episode"][e] < b["per_episode"][e] for e in b["per_episode"]])
        print(f"{ds:8s} ORACLE obs: velocity {b['median']:.4f} (mean {b['mean']:.4f})  see {a['median']:.4f} (mean {a['mean']:.4f})  "
              f"change {(a['median'] / b['median'] - 1) * 100:+.1f}%  wins {w:.0%}", flush=True)
    print("SEE ORACLE COMPLETE")


if __name__ == "__main__":
    main()
