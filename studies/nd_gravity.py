"""N9 (3 Dec 2026, gap round): what gravity did VR-Folding's simulator use while recording?
The public VR-Garment code sets -9.81 m/s^2 after loading but the repo is probably a later version than the recorder
(gap_tactile_friction_vrfolding.md). Free-falling cloth cannot accelerate downward faster than g (drag and cloth
tension away from the hands only slow it), so the largest COHERENT downward accelerations of cloth that is high
above the table and far from both hands give a lower bound on g.
Per frame t: particles with height > 1.5 spacings above the table and > 4 spacings from every attached hand; a_down =
second difference of height (spacings/frame^2) x spacing (m) / dt^2. Coherent = per-frame MEDIAN over those
particles (needs >= 10 of them). Stored frames are every 5th recorded frame (raw frame_ids); dt = 0.1 s if recorded
at Unity's 0.02 s fixed step (10 fps, as the paper's "10 FPS") or 0.167 s if at 30 fps.
PREDICTION (written before): at dt = 0.1 s the top coherent accelerations (p99.9 / max of per-frame medians) reach
5-10 m/s^2 -> g = 3 rejected for the recorder; if they stay < 3 m/s^2 at dt = 0.1, reduced gravity (or a slower frame
rate) is likely. Splits: dev + test_all (278 T-shirt videos).
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
import numpy as np
from perception.data import vr
Z_TABLE = None
med, allp = [], []
for split in ("dev", "test_all"):
    d = vr.load(split)
    for e in range(len(d["X"])):
        X = d["X"][e].astype(np.float64); L = int(d["length"][e]); sp = float(d["spacing"][e])
        G = d["gpos"][e].astype(np.float64); F = d["gflag"][e]
        z_tab = X[:L, :, 2].max()                       # camera z = Z_TABLE - height; table = largest z
        h = z_tab - X[:L, :, 2]                         # height above table, spacings
        for t in range(1, L - 1):
            a = -(h[t + 1] - 2 * h[t] + h[t - 1])       # downward acceleration, spacings/frame^2
            m = h[t] > 1.5
            for k in range(G.shape[1]):
                if F[t, k] and np.isfinite(G[t, k]).all():
                    m &= np.linalg.norm(X[t] - G[t, k], axis=1) > 4
            if m.sum() >= 10:
                med.append(np.median(a[m]) * sp); allp.extend((a[m] * sp).tolist())
med, allp = np.array(med), np.array(allp)
out = {"frames": int(len(med)), "particles": int(len(allp))}
for dt, tag in ((0.1, "dt0.1s_10fps"), (1 / 6, "dt0.167s_6fps")):
    s = 1 / dt ** 2
    out[tag] = dict(coherent_pct_90_99_999=(np.percentile(med, [90, 99, 99.9]) * s).tolist(), coherent_max=float(med.max() * s),
                    particle_pct_99_999=(np.percentile(allp, [99, 99.9]) * s).tolist())
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(ROOT, "studies", "results", "nd_gravity.json"), "w"), indent=1)
