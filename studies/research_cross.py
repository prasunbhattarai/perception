"""Research checks from the literature round (3 Dec 2026), read-only, dev, real tracker, VR-mid + VR start.
For wrong-layer hidden particle-frames (member mean m_i nearer true particle k, > 3 spacings away on the cloth, than
to its own truth x_i):
  C1 "on a visible layer": k is visible now -> the estimate lies on cloth the camera sees; a 'would have been seen'
     rule with a thickness margin could reject it (lit_cloth_occlusion.md idea 5). Go rule: share >= 30%.
  C2 "crossed": with n = local normal of the true surface at k (PCA of k's cloth neighbours), the estimate is on the
     OTHER side of k's layer from the truth: sign((m_i - x_k).n) != sign((x_i - x_k).n). A side-memory non-crossing
     constraint (CDCPD2-style) targets exactly these. Go rule: share of wrong-layer ERROR >= 30%.
Also the share of ALL hidden error in each class.
Prediction (written before the run): C1 20-40%; C2 30-50% of wrong-layer error.
Resumable: per-episode results cached in studies/results/research_cross_cache/.
Usage: python -I studies/research_cross.py [episodes]
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
from perception.data import vr
from perception.harness.runner import run
import step4_layers as S4

def normals(X, G):
    n = np.zeros_like(X)
    for k in range(len(X)):
        nb = np.flatnonzero(G[k] < 1.6)
        P = X[nb] - X[nb].mean(0)
        n[k] = np.linalg.svd(P, full_matrices=False)[2][-1] if len(nb) >= 3 else (0, 0, 1)
    return n

def main(n):
    d = vr.load("dev"); orig = vr.build; acc = []

    def build(dd, e, protocol, rng):
        ep = orig(dd, e, protocol, rng)
        if ep is None:
            return None
        nodes = np.asarray(ep.meta["nodes"]); Xf = dd["X"][e].astype(np.float64); visf = dd["vis"][e]
        G = dd["geo"][e].astype(np.float64); G = np.where(np.isfinite(G), G, G[np.isfinite(G)].max())

        def inspect(t, ens):
            hid = np.flatnonzero(~ep.V[t])
            if not len(hid):
                return
            gi = nodes[hid]; Xt = Xf[t]; m = ens[:, hid].mean(0); own = np.linalg.norm(m - Xt[gi], axis=1)
            dm = np.linalg.norm(m[:, None] - Xt[None], axis=-1); k = dm.argmin(1)
            wrong = (G[gi, k] > S4.WRONG) & (dm.min(1) < own)
            onvis = visf[t, k].astype(bool)
            cross = np.zeros(len(hid), bool)
            if wrong.any():
                N = normals(Xt, G)
                w = np.flatnonzero(wrong); nk = N[k[w]]
                cross[w] = np.sign(((m[w] - Xt[k[w]]) * nk).sum(1)) != np.sign(((Xt[gi[w]] - Xt[k[w]]) * nk).sum(1))
            acc.append(np.column_stack([own, wrong, onvis, cross]))
        ep.meta["inspect"] = inspect
        return ep
    vr.build = build
    res = {}
    for (ds, tag), cfg in S4.configs().items():
        if tag != "TAPNext++ + sceptical":
            continue
        cache = os.path.join(ROOT, "studies", "results", "research_cross_cache"); os.makedirs(cache, exist_ok=True)
        parts = []
        for e in range(n):                                   # resumable: one cached file per episode
            f = os.path.join(cache, f"{ds}_{e}.npy")
            if not os.path.exists(f):
                acc.clear()
                run(dataclasses.replace(cfg, name=f"rcross_{ds}", episodes=[e]), data=d)
                np.save(f + ".tmp.npy", np.concatenate(acc) if acc else np.zeros((0, 4))); os.replace(f + ".tmp.npy", f)
            parts.append(np.load(f))
        A = np.concatenate(parts); e = A[:, 0]; w = A[:, 1] > 0; v = A[:, 2] > 0; c = A[:, 3] > 0
        r = dict(wrong_share_of_error=float(e[w].sum() / e.sum()),
                 C1_on_visible_layer_events=float(v[w].mean()), C1_error_share_of_wrong=float(e[w & v].sum() / e[w].sum()),
                 C2_crossed_events=float(c[w].mean()), C2_error_share_of_wrong=float(e[w & c].sum() / e[w].sum()),
                 C2_error_share_of_all_hidden=float(e[w & c].sum() / e.sum()))
        res[ds] = r
        print(ds, json.dumps(r), flush=True)
        json.dump(res, open(os.path.join(ROOT, "studies", "results", "research_cross.json"), "w"), indent=1)
    vr.build = orig

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 70)
