"""Score every filter variant on the real RGBench folds against hold-last, on two reappearance measures:
  plain  every report after >= 2 unreported frames
  moved  only those where the point moved >= 1 spacing while unreported (drop-outs of still cloth excluded)
Win = the variant's median distance (estimate one frame before vs the report) is below hold-last's, per fold
(folds with >= 5 events). Usage: python -I studies/real/compare.py [variant ...]   (default: all *_est.npy)
"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
R = os.path.join(ROOT, "studies", "results", "real")


def events(P, vis, est):
    out = []; T, Q = vis.shape
    for j in range(Q):
        gap, last = 0, None
        for t in range(1, T):
            if not vis[t, j]:
                gap += 1; continue
            if gap >= 2 and last is not None and np.isfinite(P[t, j]).all():
                out.append((np.linalg.norm(P[t, j] - P[last, j]), np.linalg.norm(est[t - 1, j] - P[t, j])))
            gap = 0; last = t
    return out


def main(keys):
    seqs = sorted(os.path.basename(f)[:-10] for f in glob.glob(os.path.join(R, "*_meta.json")))
    keys = keys or sorted({os.path.basename(f).split("_fold_")[1].split("_", 6)[-1][:-8] for f in glob.glob(os.path.join(R, "*_est.npy"))})
    res = {}
    for k in keys:
        per = {}
        for seq in seqs:
            f = os.path.join(R, f"{seq}_{k}_est.npy")
            if not os.path.exists(f):
                continue
            m = json.load(open(os.path.join(R, f"{seq}_meta.json"))); sp = m["spacing_m"] * 100
            o = np.load(os.path.join(R, f"tapnextpp__{seq}__real__start_obs.npz")); P = o["P"].astype(float); v = o["vis"]
            hl = P.copy(); cur = np.load(os.path.join(R, f"{seq}_episode.npz"))["X"][0, 0, o["nodes_global"]].astype(float)
            for t in range(len(P)):
                ok = v[t] & np.isfinite(P[t, :, 0]); cur[ok] = P[t, ok]; hl[t] = cur
            e, h = events(P, v, np.load(f)), events(P, v, hl)
            row = {}
            for name, sel in (("plain", lambda d: True), ("moved", lambda d: d >= 1.0)):
                ii = [i for i, (d, _) in enumerate(e) if sel(d)]
                if len(ii) >= 5:
                    row[name] = (float(np.median([e[i][1] for i in ii]) * sp), float(np.median([h[i][1] for i in ii]) * sp))
            per[seq] = dict(garment=m.get("garment", seq.split("_fold")[0]), **row)
        res[k] = per
        for name in ("plain", "moved"):
            w = [r[name][0] < r[name][1] for r in per.values() if name in r]
            byg = {}
            for r in per.values():
                if name in r:
                    byg.setdefault(r["garment"], []).append(r[name][0] < r[name][1])
            print(f"{k:22s} {name:5s}: better than hold-last on {np.mean(w):.0%} of {len(w)} folds   "
                  + "  ".join(f"{g[:10]} {np.mean(x):.0%}" for g, x in sorted(byg.items())))
    json.dump(res, open(os.path.join(ROOT, "studies", "results", "real_compare.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
