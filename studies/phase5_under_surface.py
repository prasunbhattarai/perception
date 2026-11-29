"""Phase 5b-0 (validation): 'under the surface' constraint.

The error breakdown showed that on VR ~60% of hidden error is wrong-layer, and in 74-79% of those cases the
estimate sits ABOVE the truth (median 0.4 too close to the camera): covered hidden layers float up towards the
visible top layer. NOTE: the default F1 mode is "silhouette" (sideways rule only), where fs_margin has no effect;
this test therefore switches F1 to mode "both" (silhouette + depth rule against the dense camera image). F1 (free space) only forbids a hidden particle from being more than fs_margin IN FRONT of the
observed surface (fs_margin = +0.25 allows 0.25 in front). A negative margin -h instead requires covered hidden
particles to lie at least h BEHIND the observed surface (under the top layer). Hand-occluded particles stay exempt.

Base = Phase 5 default (tracks + 80% re-ID + safety net + growth p=2 + appearance-only calibration).
Usage: python -I studies/phase5_under_surface.py
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase4_final as F4
import phase4_pilot as P
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "phase5_under_surface.json")
EPS = {"sim": list(range(12)), "vr_start": list(range(8)), "vr_mid": list(range(8))}
MARGINS = [None, 0.25, 0.0, -0.2, -0.4, -0.6]          # None = current default (silhouette only)


def phase5_default(ds):
    c = [c for d, t, c in F4.configs() if d == ds and t == "tracks + re-ID 80%"][0]
    return dataclasses.replace(c, reach_observed="on", hetero_p=2.0, calib_labels="appearance")


def cfgs():
    for ds, eps in EPS.items():
        b = dataclasses.replace(phase5_default(ds), name=f"p5u_{ds}", split="val", episodes=eps)
        for m in MARGINS:
            yield ds, m, (b if m is None else dataclasses.replace(b, free_space="both", fs_margin=m))


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for ds, m, c in cfgs():
        d = store.run_dir(c)
        rows, _, _ = run(c, resume_dir=d); store.finalize(c, d, rows)
        _, cal = P.load(c)
        r = dict(hidden=float(np.median([x["err_hidden"] for x in rows])), mean=float(np.mean([x["err_hidden"] for x in rows])),
                 visible=float(np.median([x["err_vis"] for x in rows])), cov95=cal["coverage"]["95%"],
                 blowups=int(sum(x["err_hidden"] > 5 for x in rows)))
        key = "silhouette only (current default)" if m is None else f"depth rule, margin {m:+.2f}"
        res.setdefault(ds, {})[key] = r
        tag = "" if m is None else "(0.25 in front allowed)" if m == 0.25 else f"(at least {-m:.1f} below surface)" if m < 0 else "(at the surface)"
        print(f"{ds:8s} {key:34s} {tag:30s} " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    print("UNDER-SURFACE TEST COMPLETE")


if __name__ == "__main__":
    main()
