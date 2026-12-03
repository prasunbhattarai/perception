"""N6 (3 Dec 2026): does buried-layer slip in VR-Folding depend on hand acceleration? (tests whether the dataset's
low simulated gravity (3 m/s^2 in the public VR-Garment Obi config) makes buried layers friction-limited).
For hidden particles (hidden at t-1, t) with a visible particle above within 2 spacings in xy: slip ratio =
|d_i - d_cover| / |d_i| (own step > 0.1). Binned by the larger hand acceleration magnitude at t (second difference of
attached hand positions, spacings/frame^2, converted with the garment's spacing in m and an ASSUMED 10 fps).
PREDICTION (written before): if friction-limited, median slip ratio rises from < 0.4 at low acceleration to > 0.8 at
high; if flat across bins, slip is kinematic (not friction-limited).
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
import numpy as np
from perception.data import vr
d = vr.load(os.environ.get("ND_SPLIT", "dev")); rows = []
for e in range(len(d["X"])):
    X = d["X"][e].astype(np.float64); V = d["vis"][e]; L = int(d["length"][e]); sp = float(d["spacing"][e])
    G = d["gpos"][e].astype(np.float64); F = d["gflag"][e]
    for t in range(2, L):
        acc = 0.0
        for h in range(G.shape[1]):
            if F[t, h] and F[t - 1, h] and F[t - 2, h] and np.isfinite(G[t - 2:t + 1, h]).all():
                acc = max(acc, np.linalg.norm(G[t, h] - 2 * G[t - 1, h] + G[t - 2, h]))
        both = V[t - 1] & V[t]
        for i in np.flatnonzero(~V[t] & ~V[t - 1]):
            own = np.linalg.norm(X[t, i] - X[t - 1, i])
            if own < 0.1: continue
            c = np.flatnonzero(both); c = c[X[t - 1, c, 2] < X[t - 1, i, 2]]   # camera z = 30 - height: above = smaller z
            if not len(c): continue
            dxy = np.linalg.norm(X[t - 1, c, :2] - X[t - 1, i, :2], axis=1)
            if dxy.min() > 2: continue
            j = c[dxy.argmin()]
            rel = np.linalg.norm((X[t, i] - X[t - 1, i]) - (X[t, j] - X[t - 1, j]))
            rows.append((acc * sp * 100, rel / own))   # acc in m/s^2 at an assumed 10 fps (dt^2 = 0.01)
R = np.array(rows); out = dict(n=int(len(R)), gpos_unit_note="gpos assumed in same units as X (spacings)")
qs = np.quantile(R[:, 0], [0, .25, .5, .75, .9, 1.0])
out["bins"] = []
for a, b in zip(qs[:-1], qs[1:]):
    m = (R[:, 0] >= a) & (R[:, 0] <= b)
    out["bins"].append(dict(acc_lo=float(a), acc_hi=float(b), n=int(m.sum()), slip_ratio_median=float(np.median(R[m, 1])),
                            slip_ratio_p25=float(np.percentile(R[m, 1], 25)), slip_ratio_p75=float(np.percentile(R[m, 1], 75))))
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(ROOT, "studies", "results", "nd_slip_acc" + ("" if os.environ.get("ND_SPLIT", "dev") == "dev" else "_" + os.environ["ND_SPLIT"]) + ".json"), "w"), indent=1)
