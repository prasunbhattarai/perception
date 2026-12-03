"""N11 (3 Dec 2026, interdisciplinary round): value of a per-pixel LAYER-COUNT image (backlit light table).

Technology transfer: transmitted-light inspection from textile web manufacturing (thickness / defect detection) and
light tables. Light through n fabric layers falls roughly as T^n, so a camera above a backlit table sees the number
of layers per pixel (for light fabrics; dark fabrics block it). A hidden (buried) particle must lie where there are
>= 2 layers; an estimate in a single-layer region is impossible (that layer is the visible top surface).

Layer count from ground truth (225 particles): at an xy location, count the number of distinct cloth sheets among
particles within lateral radius R = 0.8 spacings, where two particles belong to different sheets if they are > 3
spacings apart along the cloth (geodesic). Estimator under test: the semi-closed-loop rollout of nd_revealed variant A
(whole-garment state, perfect observations of visible tracked particles; single member) — a stand-in for the filter.
Constraint: a hidden estimate whose xy location has layer count <= 1 is moved in xy (height kept) to the nearest
true particle location with layer count >= 2 (a perfect layer-count image).
PREDICTION (written before the run): 15–30% of hidden estimates sit in single-layer regions; the projection lowers
hidden mean error by 3–8%. GO RULE: >= 5% on both protocols -> a light-table layer-count channel is worth a hardware
prototype; < 2% -> layer-count images do not address the buried in-plane error.
Usage: python -I studies/nd_layercount.py [episodes]
"""
import json, os, sys
from dataclasses import replace
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
from perception.data import vr
from perception.models import particleformer
from perception.filters.transitions import PFTransition
from nd_shrink import MODEL

R = 0.8


def layer_count(P, G, q):
    """P (N,3) true particle positions, G (N,N) geodesic, q (M,3) query points -> (M,) number of sheets near q."""
    d = np.linalg.norm(P[None, :, :2] - q[:, None, :2], axis=-1)
    out = np.zeros(len(q), int)
    for m in range(len(q)):
        idx = np.flatnonzero(d[m] < R)
        sheets = []
        for i in idx:
            if not any(G[i, j] <= 3 for j in sheets):
                sheets.append(i)
        out[m] = len(sheets)
    return out


def main(n):
    split = os.environ.get("ND_SPLIT", "dev"); d = vr.load(split)
    model = particleformer.load("pfs", MODEL, use_vel=particleformer.uses_velocity(MODEL))
    trans = PFTransition(model, "pfs")
    out = {}
    for prot in ("mid", "start"):
        e0, e1, viol, n_h = [], [], 0, 0
        for e in range(min(n, len(d["X"]))):
            ep = vr.build(d, e, prot, np.random.default_rng(e))
            if ep is None:
                continue
            nodes = np.asarray(ep.meta["nodes"]); L = ep.L
            Xall = d["X"][e][:L].astype(np.float64); Vall = d["vis"][e][:L].astype(bool)
            G = d["geo"][e].astype(np.float64); G = np.where(np.isfinite(G), G, 1e3)
            full = replace(ep, X=Xall, V=Vall, Z=Xall)
            trk = np.zeros(Xall.shape[1], bool); trk[nodes] = True
            est = Xall[ep.t0].copy(); estp = Xall[max(ep.t0 - 1, 0)].copy()
            for t in range(ep.t0 + 1, L):
                pred = trans(est[None], estp[None], full, t)[0]
                m = Vall[t] & trk
                pred[m] = Xall[t][m]
                estp, est = est, pred
                h = np.flatnonzero(~Vall[t] & trk)
                if not len(h):
                    continue
                c = layer_count(Xall[t], G, est[h])
                cand = np.flatnonzero(layer_count(Xall[t], G, Xall[t]) >= 2)
                proj = est[h].copy()
                bad = c <= 1
                if bad.any() and len(cand):
                    dd = np.linalg.norm(est[h][bad][:, None, :2] - Xall[t][cand][None, :, :2], axis=-1)
                    proj[bad, :2] = Xall[t][cand][dd.argmin(1), :2]
                e0 += np.linalg.norm(est[h] - Xall[t][h], axis=1).tolist()
                e1 += np.linalg.norm(proj - Xall[t][h], axis=1).tolist()
                viol += int(bad.sum()); n_h += len(h)
        e0, e1 = np.array(e0), np.array(e1)
        res = dict(hidden_particle_frames=n_h, share_in_single_layer_region=viol / max(n_h, 1),
                   err_mean=float(e0.mean()), err_mean_projected=float(e1.mean()), change=float(e1.mean() / e0.mean() - 1),
                   err_median=float(np.median(e0)), err_median_projected=float(np.median(e1)))
        out["vr_" + prot] = res
        print(prot, json.dumps(res), flush=True)
    sfx = "" if split == "dev" else "_" + split
    json.dump(out, open(os.path.join(ROOT, "studies", "results", f"nd_layercount{sfx}.json"), "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10_000)
