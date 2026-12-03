"""N8 (3 Dec 2026): are hidden-cloth motions discrete modes (left behind ~0 / carried with a hand ~1)?
For hidden tracked particles (hidden at t-1 and t) while at least one hand is attached and moving (> 0.3 spacings/step):
ratio = (d_i . d_g) / |d_g|^2 for the nearest attached hand g (projection of the particle step on the hand step), and
the across component |d_i - ratio d_g| / |d_g|. Histogram of ratio.
PREDICTION (written before): bimodal, >= 50% of mass within 0.2 of 0 or 1 -> a mode-switching (IMM/RBPF) forecast is
justified; unimodal broad -> modes are not the right latent.
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
import numpy as np
from perception.data import vr
d = vr.load(os.environ.get("ND_SPLIT", "dev")); out = {}
for prot, f0 in (("vr_mid", 0.4), ("vr_start", 0.0)):
    R, A = [], []
    for e in range(len(d["X"])):
        X = d["X"][e].astype(np.float64); V = d["vis"][e]; L = int(d["length"][e]); t0 = int(f0 * L)
        G = d["gpos"][e].astype(np.float64); F = d["gflag"][e]
        nodes = np.flatnonzero(V[t0])
        if len(nodes) < 10 or L - t0 < 6: continue
        for t in range(t0 + 1, L):
            hs = [h for h in range(G.shape[1]) if F[t, h] and F[t - 1, h] and np.linalg.norm(G[t, h] - G[t - 1, h]) > 0.3]
            if not hs: continue
            for i in nodes:
                if V[t, i] or V[t - 1, i]: continue
                h = min(hs, key=lambda h: np.linalg.norm(X[t - 1, i] - G[t - 1, h]))
                dg = G[t, h] - G[t - 1, h]; di = X[t, i] - X[t - 1, i]
                r = di @ dg / (dg @ dg); R.append(r); A.append(np.linalg.norm(di - r * dg) / np.linalg.norm(dg))
    R, A = np.array(R), np.array(A)
    hist, edges = np.histogram(np.clip(R, -0.5, 1.5), bins=20, range=(-0.5, 1.5))
    res = dict(n=int(len(R)), near0=float((np.abs(R) < 0.2).mean()), near1=float((np.abs(R - 1) < 0.2).mean()),
               between=float(((R >= 0.2) & (R <= 0.8)).mean()), pct=np.percentile(R, [10, 25, 50, 75, 90]).tolist(),
               across_median=float(np.median(A)), hist=hist.tolist(), edges=edges.tolist())
    out[prot] = res; print(prot, json.dumps({k: v for k, v in res.items() if k != "edges"}), flush=True)
json.dump(out, open(os.path.join(ROOT, "studies", "results", "nd_modes" + ("" if os.environ.get("ND_SPLIT", "dev") == "dev" else "_" + os.environ["ND_SPLIT"]) + ".json"), "w"), indent=1)
