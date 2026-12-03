"""Research check (3 Dec 2026), data only: the T-shirt is a tube; front and back panels at the same garment location
(u, v) lie on top of each other. When a flap folds over, its tracked (front) particles become hidden and its back
panel becomes VISIBLE just above them. Twin of tracked particle i = the particle of the other panel nearest to i in the
flat frame-0 layout (in-plane distance). Question: for hidden tracked particle-frames, how often is the twin visible,
and how far is the twin from the particle (truth)? If the gap is small (~1 thickness), the visible twin is an
anchor that pins the in-plane position (the error source found by research_geom).
Compare with the filter's hidden error (0.84 mean over particle-frames, research_geom, VR-mid real tracker).
Prediction (written before the run): twin visible for 30-50% of hidden particle-frames; median twin gap 0.3-0.6.
Usage: python -I studies/research_twin.py
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
import numpy as np
from perception.data import vr

def main():
    d = vr.load("dev"); res = {}
    for prot, f0 in (("vr_mid", 0.4), ("vr_start", 0.0)):
        gaps, cov, rest_d, gaps_all, ntw = [], [], [], [], []
        for e in range(len(d["X"])):
            X = d["X"][e].astype(np.float64); V = d["vis"][e].astype(bool); L = int(d["length"][e])
            t0 = int(f0 * L); nodes = np.flatnonzero(V[t0])
            if len(nodes) < 10 or L - t0 < 6:
                continue
            R = X[0]; z = R[:, 2]; up = z > np.median(z)               # panel by height in the flat layout
            for i in nodes:
                other = np.flatnonzero(up != up[i])
                k = other[np.linalg.norm(R[other, :2] - R[i, :2], axis=1).argmin()]
                rest_d.append(np.linalg.norm(R[k, :2] - R[i, :2]))
                for t in range(t0 + 1, L):
                    if V[t, i]:
                        continue
                    g = np.linalg.norm(X[t, k] - X[t, i]); gaps_all.append(g)
                    cov.append(V[t, k])
                    if V[t, k]:
                        gaps.append(g)
        gaps, gaps_all, cov = np.array(gaps), np.array(gaps_all), np.array(cov)
        res[prot] = dict(hidden_particle_frames=int(len(cov)), twin_visible_share=float(cov.mean()),
                         twin_gap_when_visible_pct=[float(x) for x in np.percentile(gaps, [10, 50, 90])],
                         twin_gap_all_pct=[float(x) for x in np.percentile(gaps_all, [10, 50, 90])],
                         twin_rest_inplane_dist_pct=[float(x) for x in np.percentile(rest_d, [10, 50, 90])])
        print(prot, json.dumps(res[prot]), flush=True)
    json.dump(res, open(os.path.join(ROOT, "studies", "results", "research_twin.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
