"""N5 (3 Dec 2026): how much of the top-hidden cloth would a second view see? Ground truth, dev 70.
Point-splat visibility: particle i is visible from a direction if no other particle within lateral radius r (in the
plane orthogonal to the view) is closer to the camera by more than eps. Validated against the dataset's top-view
visibility first (agreement), then applied from BELOW (glass table) and from 45-deg oblique views (4 azimuths).
Camera-frame z = 30 - height, so 'closer to a top camera' = smaller z.
PREDICTION (written before): below-view sees 40-60% of top-hidden tracked particle-frames; best oblique 15-30%.
Usage: python -I studies/nd_views.py
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
import numpy as np
from perception.data import vr

def vis_from(X, d, r=0.6, eps=0.15):
    d = d / np.linalg.norm(d)
    a = np.cross(d, [1.0, 0, 0]);  a = a if np.linalg.norm(a) > 1e-6 else np.cross(d, [0, 1.0, 0]); a /= np.linalg.norm(a)
    b = np.cross(d, a)
    p = np.stack([X @ a, X @ b], 1); depth = X @ d          # depth larger = farther from the camera
    D = np.linalg.norm(p[:, None] - p[None], axis=-1)
    occ = (D < r) & (depth[None, :] < depth[:, None] - eps)  # j in front of i
    return ~occ.any(1)

d = vr.load("dev"); out = {}
dirs = {"top": [0, 0, 1.0], "below": [0, 0, -1.0]}
for k, az in enumerate((0, 90, 180, 270)):
    t = np.deg2rad(az); dirs[f"obl{az}"] = [np.cos(t) * np.sin(np.pi / 4), np.sin(t) * np.sin(np.pi / 4), np.cos(np.pi / 4)]
R_SPLAT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.6
for prot, f0 in (("vr_mid", 0.4), ("vr_start", 0.0)):
    agree, n_hid, seen = [], 0, {k: 0 for k in dirs}; seen_any_obl = 0; seen_below_or_obl = 0
    for e in range(len(d["X"])):
        X = d["X"][e].astype(np.float64); V = d["vis"][e]; L = int(d["length"][e]); t0 = int(f0 * L)
        nodes = np.flatnonzero(V[t0])
        if len(nodes) < 10 or L - t0 < 6: continue
        for t in range(t0 + 1, L, 2):
            # direction vectors in camera frame: camera z points DOWN (z = 30 - height), so 'top camera' looks along +z
            vs = {k: vis_from(X[t], np.array(v), r=R_SPLAT) for k, v in dirs.items()}
            agree.append((vs["top"][nodes] == V[t, nodes]).mean())
            h = nodes[~V[t, nodes]]; n_hid += len(h)
            for k in dirs: seen[k] += vs[k][h].sum()
            obl = np.zeros(X.shape[1], bool)
            for k in dirs:
                if k.startswith("obl"): obl |= vs[k]
            seen_any_obl += obl[h].sum(); seen_below_or_obl += (obl | vs["below"])[h].sum()
    res = dict(top_rule_agreement=float(np.mean(agree)), hidden_particle_frames=int(n_hid),
               **{f"{k}_sees_share_of_top_hidden": float(seen[k] / n_hid) for k in dirs},
               any_of_4_oblique=float(seen_any_obl / n_hid), below_or_any_oblique=float(seen_below_or_obl / n_hid))
    out[prot] = res; print(prot, json.dumps(res), flush=True)
json.dump(out, open(os.path.join(ROOT, "studies", "results", f"nd_views_r{R_SPLAT}.json"), "w"), indent=1)
