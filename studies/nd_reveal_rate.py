"""N12 (3 Dec 2026, interdisciplinary round): how often would a robot need a REVEAL / RESET action (industrial laundry
practice: hang, re-grasp, lay flat so all cloth is visible again; radiotherapy practice: intermittent X-ray re-measure)
to keep hidden error under a budget?
Measured law (own_diagnostics N3, replicated on 208 test garments): hidden error ~ 0.14 x distance carried while
hidden. So error stays below e* if no hidden particle is carried more than D* = e*/0.14 between reveals.
Simulation on ground truth (dev + test_all, VR start and VR-mid protocols, tracked particles): NET displacement of each
hidden particle since it was last visible or since the last reveal; when the 90th percentile of 0.14 x net displacement
over hidden particles exceeds e*, a reveal happens (all particles reset to known). (First version used accumulated path
length and an 'any particle' trigger: wrong, path length includes simulator jitter; fixed before interpreting.) Report reveals per minute (ASSUMED 10 fps stored frames; at 6 fps divide by 1.67) and
share of episodes needing none.
PREDICTION (written before): for e* = 1 spacing (~4 cm) about 1-3 reveals/min; for e* = 0.25 (~1 cm) > 10/min
(impractical) -> reveals are a coarse safety tool, not a precision tool.
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT]
import numpy as np
from perception.data import vr
out = {}
for f0, prot in ((0.0, "vr_start"), (0.4, "vr_mid")):
    res = {}
    for e_star in (0.25, 0.5, 1.0, 2.0):
        D = e_star / 0.14; rates, none = [], 0
        for split in ("dev", "test_all"):
            d = vr.load(split)
            for e in range(len(d["X"])):
                X = d["X"][e].astype(np.float64); V = d["vis"][e]; L = int(d["length"][e]); t0 = int(f0 * L)
                nodes = np.flatnonzero(V[t0])
                if len(nodes) < 10 or L - t0 < 6:
                    continue
                ref = X[t0, nodes].copy(); n = 0                 # position when last seen / at last reveal
                for t in range(t0 + 1, L):
                    vis = V[t, nodes]
                    ref[vis] = X[t, nodes][vis]
                    hid = ~vis
                    if hid.sum() < 3:
                        continue
                    net = np.linalg.norm(X[t, nodes][hid] - ref[hid], axis=1)
                    if np.percentile(0.14 * net, 90) > e_star:
                        n += 1; ref = X[t, nodes].copy()
                minutes = (L - t0) / 10 / 60
                rates.append(n / minutes); none += (n == 0)
        r = np.array(rates)
        res[f"e{e_star}"] = dict(D_star=D, reveals_per_min_median=float(np.median(r)), p90=float(np.percentile(r, 90)),
                                 share_episodes_none=none / len(r), episodes=len(r))
    out[prot] = res
    print(prot, json.dumps(res), flush=True)
json.dump(out, open(os.path.join(ROOT, "studies", "results", "nd_reveal_rate.json"), "w"), indent=1)
