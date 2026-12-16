"""Score whole-garment arms with the OFFICIAL VR-Folding frame rule (16 Dec 2026).

GarmentTracking's code (predict_tracking_gt.py, use_valid_grip_interval: True) predicts and scores only frames inside
grip intervals: an interval opens at the first frame where any hand grips and closes at the frame where both hands
are released (inclusive) or at the video end. We previously scored every moving frame instead.
Per-frame scores come from studies/results/e2_completion/<split>_<arm>/ (LBS whole-garment, cm).

Usage: python -I studies/wg_official_score.py <split> <ref_arm> <arm> [<arm> ...]     (arm "" = BASE)
Prints, per arm, pooled mean / A3 / A5 under both rules, and the per-video paired comparison with ref_arm on the
official rule (ratio of means, Wilcoxon p).
"""
import glob, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def intervals(g):
    iv = np.zeros(len(g), bool); inn = False
    for t in range(len(g)):
        if not inn and g[t]:
            inn = True
        if inn:
            iv[t] = True
        if inn and not g[t]:
            inn = False
    return iv


def load(split, arm):
    d = np.load(os.path.join(ROOT, "experiments", "vr", f"{split}.npz")); names = [str(n) for n in d["names"]]
    sd = split + (f"_{arm}" if arm else "")
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "studies", "results", "e2_completion", sd, "*.json"))):
        r = json.load(open(f)); e = names.index(r["name"]); T = int(d["length"][e])
        iv = intervals(d["gflag"][e, :T].any(1))
        z = np.load(os.path.join(ROOT, "studies", "results", "e2_estimates", sd, f"{r['name']}.npz"))
        ts = np.sort(z["t"]); ts = ts[ts > int(z["t0"])]
        sc = np.array([x[0] for x in r["scores"]["LBS"]]); mv = np.array(r["moving"])
        out[r["name"]] = dict(official=sc[iv[ts]], moving=sc[mv])
    return out


def main(split, ref, *arms):
    from scipy.stats import wilcoxon
    R = load(split, ref)
    for arm in (ref,) + arms:
        A = load(split, arm); names = sorted(set(A) & set(R))
        line = f"{arm or 'BASE':10s} {len(names):3d} videos"
        for rule in ("official", "moving"):
            v = np.concatenate([A[n][rule] for n in names])
            line += f" | {rule}: {v.mean():.2f} cm A3 {100*(v<3).mean():.1f} A5 {100*(v<5).mean():.1f}"
        if arm != ref:
            a = np.array([A[n]["official"].mean() for n in names if len(A[n]["official"])])
            b = np.array([R[n]["official"].mean() for n in names if len(R[n]["official"])])
            line += f" | official vs {ref or 'BASE'}: {a.mean()/b.mean()-1:+.1%} (p={wilcoxon(a, b).pvalue:.2g})"
        print(line)


if __name__ == "__main__":
    main(*sys.argv[1:])
