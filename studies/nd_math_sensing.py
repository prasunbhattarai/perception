"""nd_math_sensing (3 Dec 2026) -- extra views and tactile layer counting as observations (MATHEMATICAL_ANALYSIS.md s.9).

1. N5 splat model (studies/nd_views.py): shares of top-hidden tracked particle-frames "seen" by each view for splat
   radii r = 0.6 / 1.0 / 1.4, net of the false-visible floor (share the TOP view itself calls visible although the
   dataset says hidden). Net gain = share(view) - floor. Union bound check for 4 obliques.
2. Tactile layer count as a discrete channel (Tirumala et al. 2022 confusion matrix, Table I, as recorded in
   manipulation_task_state.md). Rows = true layers 0..3, columns = predicted. Two cells are not recorded in the note
   (row 1 has 0.001 unassigned, row 2 has 0.004 unassigned); ASSUMED: row 1 -> class 2, row 2 -> class 1.
   Mutual information I(L; S) = H(L) - H(L | S) under stated priors, and the Bayes accuracy.
Usage: .venv/Scripts/python.exe -I studies/nd_math_sensing.py      Writes no files.
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CM = np.array([[1.000, 0.000, 0.000, 0.000],
               [0.000, 0.999, 0.001, 0.000],     # 0.001 ASSUMED to go to class 2
               [0.030, 0.004, 0.866, 0.100],     # 0.004 ASSUMED to go to class 1
               [0.128, 0.256, 0.138, 0.478]])


def H(p):
    p = np.asarray(p, float); p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def mi(prior, C):
    joint = prior[:, None] * C
    ps = joint.sum(0)
    return H(prior) - sum(ps[s] * H(joint[:, s] / ps[s]) for s in range(C.shape[1]) if ps[s] > 0), float(joint.max(0).sum())


def views():
    print("1. N5 view coverage net of the top-view false-visible floor (share of top-hidden tracked particle-frames):")
    for r, f in ((0.6, "nd_views.json"), (1.0, "nd_views_r1.0.json"), (1.4, "nd_views_r1.4.json")):
        d = json.load(open(os.path.join(ROOT, "studies", "results", f)))
        for prot in ("vr_mid", "vr_start"):
            v = d[prot]; fl = v["top_sees_share_of_top_hidden"]
            obl = [v[f"obl{a}_sees_share_of_top_hidden"] for a in (0, 90, 180, 270)]
            print(f"   r={r} {prot:8s}: agreement {v['top_rule_agreement']:.3f}, floor {fl:.3f} | below {v['below_sees_share_of_top_hidden']:.3f}"
                  f" (net {v['below_sees_share_of_top_hidden']-fl:+.3f}) | one oblique {min(obl):.3f}-{max(obl):.3f}"
                  f" | any of 4 {v['any_of_4_oblique']:.3f} (net {v['any_of_4_oblique']-fl:+.3f}, union bound {min(1,sum(obl)):.3f})"
                  f" | below or any {v['below_or_any_oblique']:.3f} (net {v['below_or_any_oblique']-fl:+.3f})")


def tactile():
    print("2. tactile layer count channel (rows true 0..3):")
    print("   row sums", CM.sum(1).round(4).tolist())
    priors = {"uniform 0-3": np.array([.25, .25, .25, .25]),
              "grasp in folding (ASSUMED 1:0.5, 2:0.35, 3:0.15)": np.array([0, .5, .35, .15]),
              "1 vs 2 only (0.5/0.5)": np.array([0, .5, .5, 0]),
              "2 vs 3 only (0.5/0.5)": np.array([0, 0, .5, .5])}
    for name, p in priors.items():
        I, acc = mi(p, CM)
        print(f"   prior {name:45s}: H(L) {H(p):.3f} bits, I(L;S) {I:.3f} bits ({I/max(H(p),1e-9):.0%} of H), Bayes accuracy {acc:.3f}")
    # value for the filter: if the count resolves a binary which-layer ambiguity at the grasp
    print("   binary 1-vs-2 ambiguity resolved with prob ~ Bayes accuracy above; residual entropy H(L|S) = H(L) - I")


def main():
    views(); tactile()


if __name__ == "__main__":
    main()
