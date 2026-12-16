"""Re-labelling born tracks by trajectory fit (16 Dec 2026; follow-up of report section 13.11).

The oracle ablation showed ~78% of the rule-A -> true-pixel gap is the QUERY POSITION: a late track follows a cloth
point near, but not at, the particle it is labelled as. Here a born track keeps its pixel, but its LABEL is chosen
after W frames: the late particle whose whole-garment estimate trajectory (base filter + LBS) best fits the track's
observed 3-D trajectory over frames [birth, birth + W). Labels are unique per video (greedy on fit cost).
Candidates: late (hidden-at-t0) particles whose estimate at the birth frame is within R_CAND spacings of the
observed point.

Offline diagnostic on official_val20 rule-A tracks (studies/results/step2_wgfpA), no filter runs:
  label error = mean over the track's visible frames in the window of |observed point - TRUE position of label|
  for the original label (rule A) vs relabelled with W in {1, 3, 5, 10}.

Usage: python -I studies/wg_relabel.py diag
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
OUT = os.path.join(ROOT, "studies", "results", "wg_relabel_diag.json")
WS, R_CAND = (1, 3, 5, 10), 2.0


def relabel(P, V, kb, t0v, est, W, win_eval=None):
    """P (T,Q,3), V (T,Q) observed late tracks (column = original label); returns new label per column (-1 = none)."""
    Q = len(t0v); T = len(P); late = ~t0v
    cols = np.flatnonzero((kb > 0) & late)
    cand_ids = np.flatnonzero(late)
    rows = []
    for c in cols:
        ks = [k for k in range(kb[c], min(kb[c] + W, T)) if V[k, c] and np.isfinite(P[k, c]).all() and k in est]
        if not ks:
            continue
        Y = np.stack([P[k, c] for k in ks])
        E = np.stack([est[k][cand_ids] for k in ks])                    # (n, C, 3)
        cost = np.linalg.norm(E - Y[:, None], axis=-1).mean(0)
        near = np.linalg.norm(est[ks[0]][cand_ids] - Y[0], axis=1) <= R_CAND
        for j in np.flatnonzero(near):
            rows.append((cost[j], c, cand_ids[j]))
    new = np.full(Q, -1); used = set(); done = set()
    for cst, c, j in sorted(rows):
        if c in done or j in used:
            continue
        new[c] = j; done.add(c); used.add(j)
    return new


def cmd_diag():
    import e2_completion as E2, wg_fp as WF
    split = "official_val20"
    z = np.load(os.path.join(E2.VR, f"{split}.npz")); names_all = [str(n) for n in z["names"]]
    names = sorted(os.path.basename(f)[:-4] for f in os.listdir(os.path.join(E2.EST, split)))
    agg = {"orig": [], **{f"W{w}": [] for w in WS}}; acc = {f"W{w}": [] for w in WS}; lost = {f"W{w}": 0 for w in WS}
    for n, name in enumerate(names):
        t1 = time.time()
        e = names_all.index(name); X = z["X"][e].astype(np.float64)
        est, _ = WF.lbs_track(name, split)
        k0 = min(est); chk = float(np.linalg.norm(est[k0] - X[k0], axis=1).mean())
        f = np.load(os.path.join(WF.out_dir("A"), f"tapnextpp__{name}__pattern__start.npz"))
        o = np.load(os.path.join(WF.out_dir("A"), f"tapnextpp__{name}__pattern__start_obs.npz"))
        P, V, kb = o["P"].astype(np.float64), o["vis"], f["birth"]; t0v = kb == 0
        T = min(len(P), len(X))
        cols = np.flatnonzero((kb > 0) & ~t0v)

        def err(c, lab, W=10):
            ks = [k for k in range(kb[c], min(kb[c] + W, T)) if V[k, c] and np.isfinite(P[k, c]).all()]
            return float(np.mean([np.linalg.norm(P[k, c] - X[k, lab]) for k in ks])) if ks else np.nan
        e0 = [err(c, c) for c in cols]; agg["orig"] += e0
        line = [f"orig {np.nanmean(e0):.2f}"]
        for w in WS:
            new = relabel(P[:T], V[:T], kb, t0v, est, w)
            ew = [err(c, new[c]) if new[c] >= 0 else err(c, c) for c in cols]
            agg[f"W{w}"] += ew; acc[f"W{w}"] += [new[c] == c for c in cols if new[c] >= 0]
            lost[f"W{w}"] += int(sum(new[c] < 0 for c in cols))
            line.append(f"W{w} {np.nanmean(ew):.2f}")
        print(f"{n+1}/{len(names)} {name}: frame check {chk:.2f} sp | births {len(cols)} | label error (sp) " + ", ".join(line)
              + f" ({time.time()-t1:.0f}s)", flush=True)
    res = {}
    for k, v in agg.items():
        a = np.array(v); a = a[np.isfinite(a)]
        res[k] = dict(mean=float(a.mean()), median=float(np.median(a)), within05=float((a < 0.5).mean()), within1=float((a < 1).mean()))
        if k in acc:
            res[k]["kept_original_label"] = float(np.mean(acc[k])); res[k]["unlabelled"] = lost[k]
    json.dump(res, open(OUT, "w"), indent=1)
    for k, r in res.items():
        extra = f", kept original label {r['kept_original_label']:.0%}, unlabelled {r['unlabelled']}" if "unlabelled" in r else ""
        print(f"{k}: label error mean {r['mean']:.2f} sp, median {r['median']:.2f}, within 0.5 sp {r['within05']:.0%}, within 1 sp {r['within1']:.0%}{extra}")


if __name__ == "__main__":
    {"diag": cmd_diag}[sys.argv[1]](*sys.argv[2:])
