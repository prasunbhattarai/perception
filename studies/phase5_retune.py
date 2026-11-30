"""Phase 5d follow-up: re-tune the uncertainty after the velocity model (validation split).

With the velocity-input dynamics the filter's 95% coverage went slightly conservative on the full test sets
(sim 0.973, VR start 0.966, VR-mid 0.957). The members are now more accurate, so the spread added for hidden
particles (growth coefficient hetero_b) and the process noise q may be larger than needed. Grid around the
current values; pick the setting with cov95 closest to 0.95 (and >= 0.945 on every dataset) whose hidden error is
not worse than the current setting by more than 1%.
Base = 5a default + velocity model. Resumable. Usage: python -I studies/phase5_retune.py
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase5_under_surface as U
import phase4_pilot as P
from phase5_pilot_d import VEL, SIM_VEL
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "phase5_retune.json")
EPS = {"sim": list(range(12)), "vr_start": list(range(8)), "vr_mid": list(range(8))}
SETTINGS = [("current", 1.0, 1.0), ("growth b x0.75", 0.75, 1.0), ("growth b x0.5", 0.5, 1.0), ("growth b x0.25", 0.25, 1.0),
            ("process noise q x0.75", 1.0, 0.75), ("b x0.5, q x0.75", 0.5, 0.75)]


def default(ds):
    """5a default + velocity model = the current default after Phase 5d."""
    d = U.phase5_default(ds)
    return dataclasses.replace(d, model_path=SIM_VEL["velocity-input model"] if ds == "sim" else VEL, model_use_vel=True)


def cfgs():
    for ds, eps in EPS.items():
        b = dataclasses.replace(default(ds), name=f"p5r_{ds}", split="val", episodes=eps)
        for name, fb, fq in SETTINGS:
            yield ds, name, dataclasses.replace(b, hetero_b=b.hetero_b * fb, q=b.q * fq)


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for ds, name, c in cfgs():
        d = store.run_dir(c)
        rows, _, _ = run(c, resume_dir=d); store.finalize(c, d, rows)
        _, cal = P.load(c)
        r = dict(hidden=float(np.median([x["err_hidden"] for x in rows])), mean=float(np.mean([x["err_hidden"] for x in rows])),
                 cov95=cal["coverage"]["95%"], cov95_reappearing=cal["cov95_reappearing"],
                 cov95_never=cal["cov95_never_reappearing"], blowups=int(sum(x["err_hidden"] > 5 for x in rows)))
        res.setdefault(ds, {})[name] = r
        print(f"{ds:8s} {name:24s} b={c.hetero_b:.3f} q={c.q:.3f}  " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    print("RETUNE COMPLETE")


if __name__ == "__main__":
    main()
