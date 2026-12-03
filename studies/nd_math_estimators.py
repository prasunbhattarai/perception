"""nd_math_estimators (3 Dec 2026) -- point estimates under Euclidean loss, and (fair) CRPS for ensemble training
(MATHEMATICAL_ANALYSIS.md section 8).

1. Two-mode lemma: truth in cluster A (centre a) with probability q, in B (centre b) otherwise; the ensemble puts
   weight w > 1/2 on A. Expected Euclidean loss of reporting a, b, the ensemble mean m = w a + (1-w) b, or any point
   on the segment, for |a - b| = 1. Checks that the loss is linear along the segment and that the mean beats the
   majority cluster iff q < 1/2 (for any w > 1/2).
2. Geometric median vs mean for a 3-D bimodal ensemble with within-cluster spread (Weiszfeld iterations).
3. Ensemble CRPS (Lang et al., AIFS-CRPS Eq. 1-3 as recorded in distributional_dynamics_hybrid_filters.md):
      CRPS   = (1/M) sum_j |x_j - y| - 1/(2 M^2)      sum_j sum_k |x_j - x_k|
      fCRPS  = (1/M) sum_j |x_j - y| - 1/(2 M (M-1)) sum_j sum_k |x_j - x_k|
      afCRPS = (1/M) sum_j |x_j - y| - (1 - eps)/(2 M (M-1)) sum_j sum_k |x_j - x_k|,  eps = (1 - alpha)/M
   Truth y ~ N(0, 1); members x_j ~ N(0, s^2) i.i.d.; expected score vs s for M = 2, 4, 48 (Monte Carlo). A score is
   "fair" if the expected score is minimised at s = 1 (members drawn from the true distribution) for every M.
Usage: .venv/Scripts/python.exe -I studies/nd_math_estimators.py      Writes no files.
"""
import numpy as np


def two_mode():
    print("1. two-mode lemma, |a-b| = 1, loss of reporting a point at fraction u from a towards b:")
    for q in (0.3, 0.5, 0.7):
        for w in (0.6, 0.8):
            us = np.linspace(0, 1, 6)
            loss = q * us + (1 - q) * (1 - us)
            mean_u = 1 - w
            print(f"   q={q}, w={w}: loss at u=0..1 {np.round(loss, 2).tolist()} (linear); report a: {q*0+(1-q):.2f}, "
                  f"mean (u={mean_u:.1f}): {q*mean_u+(1-q)*(1-mean_u):.2f}, b: {q:.2f} -> mean beats a: {q*mean_u+(1-q)*(1-mean_u) < (1-q)}")


def weiszfeld(P, it=200):
    x = P.mean(0)
    for _ in range(it):
        d = np.maximum(np.linalg.norm(P - x, axis=1), 1e-9)
        x = (P / d[:, None]).sum(0) / (1 / d).sum()
    return x


def gmed_vs_mean(rng):
    print("2. geometric median vs mean, 48 members, clusters 1.0 apart, within-cluster sd 0.15, truth = A w.p. q:")
    for w, q in ((0.6, 0.6), (0.6, 0.4), (0.8, 0.8), (0.8, 0.3), (0.5, 0.5)):
        res = {"mean": [], "gmed": [], "majority": []}
        for _ in range(3000):
            nA = int(round(48 * w))
            A = rng.normal(0, 0.15, (nA, 3)); B = rng.normal(0, 0.15, (48 - nA, 3)) + [1, 0, 0]
            P = np.vstack([A, B])
            y = (np.array([0, 0, 0.0]) if rng.random() < q else np.array([1.0, 0, 0])) + rng.normal(0, 0.15, 3)
            res["mean"].append(np.linalg.norm(P.mean(0) - y)); res["gmed"].append(np.linalg.norm(weiszfeld(P) - y))
            res["majority"].append(np.linalg.norm((A.mean(0) if nA >= 24 else B.mean(0)) - y))
        print(f"   w={w}, q={q}: mean {np.mean(res['mean']):.3f}  geometric median {np.mean(res['gmed']):.3f}  "
              f"majority-cluster centre {np.mean(res['majority']):.3f}")


def crps(x, y, kind, alpha=0.95):
    M = x.shape[1]
    skill = np.abs(x - y[:, None]).mean(1)
    pair = np.abs(x[:, :, None] - x[:, None, :]).sum((1, 2))
    if kind == "std":
        return skill - pair / (2 * M * M)
    if kind == "fair":
        return skill - pair / (2 * M * (M - 1))
    eps = (1 - alpha) / M
    return skill - (1 - eps) * pair / (2 * M * (M - 1))


def crps_fairness(rng):
    print("3. expected ensemble CRPS vs member spread s (truth N(0,1)); minimiser should be s = 1:")
    ss = np.round(np.arange(0.5, 1.51, 0.05), 2)
    for M in (2, 4, 48):
        n = 60000 if M < 48 else 6000
        y = rng.standard_normal(n); z = rng.standard_normal((n, M))
        out = {}
        for kind in ("std", "fair", "afcrps"):
            sc = [crps(s * z, y, kind).mean() for s in ss]
            out[kind] = (ss[int(np.argmin(sc))], min(sc), sc[list(ss).index(1.0)])
        print(f"   M={M:2d}: argmin s  CRPS {out['std'][0]:.2f} | fair {out['fair'][0]:.2f} | almost-fair(0.95) {out['afcrps'][0]:.2f};"
              f"  score at s=1: CRPS {out['std'][2]:.4f}, fair {out['fair'][2]:.4f}")


def main():
    rng = np.random.default_rng(0)
    two_mode(); gmed_vs_mean(rng); crps_fairness(rng)


if __name__ == "__main__":
    main()
