"""Phase 5a tuning (validation split): quick fixes on the Phase 4 default (tracks + 80% re-ID + safety net).

  growth exponent p (hetero_p): g = 1 + b * (min(d, dmax)/d0)^p   (p = 1 is the current rule)
  tangent guard N (tangent_guard): geometric re-matches observe only along the normal for N frames
  calibration labels (calib_labels = appearance): honesty check learns only from appearance re-IDs

Reports median hidden error, ACI 95% coverage (all / reappearing / never-reappearing) and coverage of far-hidden
points is not available from the stored summary, so the d-binned check is done in the pilot analysis.
Resumable. Usage: python -I studies/phase5_tune.py
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase4_final as F4
import phase4_pilot as P
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "phase5_tune.json")
EPS = {"sim": list(range(12)), "vr_mid": list(range(8))}
SETTINGS = [
    ("Phase 4 default (+ safety net)", dict()),
    ("growth p=1.5", dict(hetero_p=1.5)),
    ("growth p=2", dict(hetero_p=2.0)),
    ("growth p=2, b halved", dict(hetero_p=2.0, half_b=True)),
    ("tangent guard 3", dict(tangent_guard=3)),
    ("tangent guard 5", dict(tangent_guard=5)),
    ("tangent guard 10", dict(tangent_guard=10)),
    ("calibration: appearance only", dict(calib_labels="appearance")),
]


def base(ds):
    c = [c for d, t, c in F4.configs() if d == ds and t == "tracks + re-ID 80%"][0]
    return dataclasses.replace(c, name=f"p5t_{ds}", split="val", episodes=EPS[ds], reach_observed="on")


def cfgs():
    for ds in EPS:
        b = base(ds)
        for name, over in SETTINGS:
            over = dict(over)
            if over.pop("half_b", False):
                over["hetero_b"] = b.hetero_b / 2
            yield ds, name, dataclasses.replace(b, **over)


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for ds, name, c in cfgs():
        d = store.run_dir(c)
        rows, _, _ = run(c, resume_dir=d); store.finalize(c, d, rows)
        _, cal = P.load(c)
        r = dict(hidden=float(np.median([x["err_hidden"] for x in rows])), visible=float(np.median([x["err_vis"] for x in rows])),
                 cov95=cal["coverage"]["95%"], cov95_reappearing=cal["cov95_reappearing"],
                 cov95_never=cal["cov95_never_reappearing"], blowups=int(sum(x["err_hidden"] > 5 for x in rows)))
        res.setdefault(ds, {})[name] = r
        print(f"{ds:7s} {name:32s} " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    print("TUNING COMPLETE")


if __name__ == "__main__":
    main()
