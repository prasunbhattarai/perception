"""10 Dec 2026: extra verification of the official-split result (user request: "verify no leaks and the number is real").

A. hidden duplicates: is any official-TEST garment a near-copy of an official-TRAIN garment under another instance id?
   Shape descriptor of the flat garment at frame 0 (225 particles in metres, centred): D2 distribution (sorted
   pairwise distances, 64 quantiles) + covariance eigenvalues. For each test garment: distance to its nearest TRAIN
   garment, compared with the nearest-neighbour distance among train garments themselves (duplicates would show
   as test->train distances far below the train->train ones). Also exact checks: identical particle clouds.
B. bookkeeping: official_test.npz holds only official-test garments; frame counts match the scored totals.
C. trivial baselines on the same frames and metric (so the metric is not trivially small):
   'stay where it started' (each particle frozen at its t0 position) and 'rigid follow of the true centroid'
   (oracle translation: the frame-0 shape moved with the TRUE centroid, an upper-bound-ish easy baseline).
Usage: python -I studies/official_verify.py
"""
import json, os, sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import official_bench as OB

ROOT = OB.ROOT; VR = OB.VR


def desc(X0, sp):
    P = (X0 - X0.mean(0)) * sp                                   # metres
    d = np.sort(np.linalg.norm(P[:, None] - P[None], axis=-1)[np.triu_indices(len(P), 1)])
    q = np.quantile(d, np.linspace(0.02, 0.98, 64))
    ev = np.sort(np.linalg.eigvalsh(np.cov(P.T)))[::-1]
    return np.concatenate([q, np.sqrt(ev)])


def load(sp):
    z = np.load(os.path.join(VR, f"{sp}.npz"))
    return [str(n) for n in z["names"]], z["X"][:, 0].astype(np.float64), z["spacing"].astype(np.float64)


def main():
    out = {}
    # ---- A
    tn, tX, ts = load(OB.TEST); rn, rX, rs = load(OB.TRAIN)
    Dt = np.stack([desc(x, s) for x, s in zip(tX, ts)]); Dr = np.stack([desc(x, s) for x, s in zip(rX, rs)])
    tr_tree = cKDTree(Dr)
    d_tt, j = tr_tree.query(Dt, 1)                                # test -> nearest train
    d_rr = tr_tree.query(Dr, 2)[0][:, 1]                          # train -> nearest other train
    exact = int(sum(np.allclose(tX[i] - tX[i].mean(0), rX[j[i]] - rX[j[i]].mean(0), atol=1e-4) for i in range(len(tn))))
    out["A"] = dict(test_to_train_nn=dict(min=float(d_tt.min()), p5=float(np.percentile(d_tt, 5)), median=float(np.median(d_tt))),
                    train_to_train_nn=dict(min=float(d_rr.min()), p5=float(np.percentile(d_rr, 5)), median=float(np.median(d_rr))),
                    exact_identical_pairs=exact,
                    closest=[(tn[i], rn[j[i]], float(d_tt[i])) for i in np.argsort(d_tt)[:5]])
    print(f"A. nearest TRAIN garment (shape-descriptor distance, m): test->train min {d_tt.min():.4f} / 5th pct {np.percentile(d_tt, 5):.4f} / "
          f"median {np.median(d_tt):.4f}; train->train min {d_rr.min():.4f} / 5th pct {np.percentile(d_rr, 5):.4f} / median {np.median(d_rr):.4f}")
    print(f"   exact identical frame-0 particle clouds (test vs nearest train): {exact}")
    print("   closest pairs:", [(a, b, round(c, 4)) for a, b, c in out["A"]["closest"]])
    # ---- B
    off = set(open(os.path.join(VR, "official_test_garments.txt")).read().split())
    z = np.load(os.path.join(VR, f"{OB.TEST}.npz")); L = z["length"]; X = z["X"]; spc = z["spacing"]
    ok_ids = all(n.split("_")[1] in off for n in tn)
    n_start = int(sum(l - 1 for l in L)); n_mid = int(sum(l - 1 - int(0.4 * l) for l in L))
    ob = json.load(open(OB.RES))
    out["B"] = dict(all_in_official_test=ok_ids, frames_start_expected=n_start, frames_start_scored=ob["A1off_vr_start"]["all"]["frames"],
                    frames_mid_expected=n_mid, frames_mid_scored=ob["A1off_vr_mid"]["all"]["frames"])
    print(f"B. all {len(tn)} test videos are official-test garments: {ok_ids}; frames t>t0 expected start {n_start} / scored "
          f"{out['B']['frames_start_scored']}, mid {n_mid} / scored {out['B']['frames_mid_scored']}")
    # ---- C (start protocol, same moving-frame filter and per-frame mean over the t0-visible particles)
    res = {}
    for prot in ("start", "mid"):
        fr_stay, fr_rigid = [], []
        for e in range(len(L)):
            t0 = 0 if prot == "start" else int(0.4 * L[e]); nodes = np.flatnonzero(z["vis"][e, t0]); s = spc[e] * 100
            for t in range(t0 + 1, int(L[e])):
                if np.linalg.norm(X[e, t] - X[e, t - 1], axis=1).mean() <= OB.MOVE_THR:
                    continue
                tru = X[e, t, nodes]; P0 = X[e, t0, nodes]
                fr_stay.append(np.linalg.norm(P0 - tru, axis=1).mean() * s)
                fr_rigid.append(np.linalg.norm(P0 - P0.mean(0) + tru.mean(0) - tru, axis=1).mean() * s)
        for nm, a in (("stay_at_t0", np.array(fr_stay)), ("rigid_true_centroid", np.array(fr_rigid))):
            res[f"{nm}_{prot}"] = dict(frames=len(a), mean_cm=float(a.mean()), a3=float((a < 3).mean()), a5=float((a < 5).mean()))
            print(f"C. baseline {nm:20s} {prot:5s}: {len(a)} moving frames, mean {a.mean():.2f} cm, A3 {(a < 3).mean():.1%}, A5 {(a < 5).mean():.1%}")
    out["C"] = res
    json.dump(out, open(os.path.join(ROOT, "studies", "results", "official_verify.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
