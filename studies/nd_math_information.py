"""nd_math_information (3 Dec 2026) -- information bound for the hidden configuration (MATHEMATICAL_ANALYSIS.md s.2).

1. Exact linear-Gaussian update: with hidden h, visible v, observation y = v + noise, the hidden posterior mean moves by
   K_h (y - v_f) with K_h = C_hv (C_vv + R)^-1. If C_hv = 0, K_h = 0 and the hidden mean and covariance are unchanged.
2. Finite ensembles (stochastic EnKF, Ne = 48): the SAMPLE cross-covariance is not zero even when the true one is.
   Monte Carlo: true C_hv = 0, unit prior variances, R = r^2 I with r = 0.2 / prior std 1 (sceptical filter r_obs),
   p visible coordinates observed. Reports the RMS spurious shift of the hidden mean (in prior std units) and the
   spurious shrinkage of the hidden ensemble variance, with and without localisation (Schur product with 0).
3. Partial information: if the hidden coordinate has true correlation c with ONE observed coordinate, the best
   possible variance reduction is c^2 / (1 + r^2) -- i.e. you need |c| ~ 0.5 to remove 25% of the variance.
4. Smoothing ceiling from research_diag.json: share that ever reappears x oracle gain on them.
Usage: .venv/Scripts/python.exe -I studies/nd_math_information.py      Writes no files.
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def enkf_spurious(ne, p, r=0.2, trials=4000, loc=False, rng=np.random.default_rng(0)):
    shifts, var_ratio = [], []
    for _ in range(trials):
        h = rng.standard_normal(ne); V = rng.standard_normal((ne, p))       # independent: true C_hv = 0
        y = rng.standard_normal(p) * np.sqrt(1 + r * r)                     # truth drawn from the same prior + noise
        if loc:
            shifts.append(0.0); var_ratio.append(1.0); continue
        ha = h - h.mean(); Va = V - V.mean(0)
        Chv = ha @ Va / (ne - 1); Cvv = Va.T @ Va / (ne - 1) + r * r * np.eye(p)
        K = np.linalg.solve(Cvv, Chv)                                       # (p,)
        pert = y[None] + r * rng.standard_normal((ne, p))
        h_new = h + (pert - V) @ K
        shifts.append(h_new.mean() - h.mean()); var_ratio.append(h_new.var(ddof=1) / h.var(ddof=1))
    return float(np.sqrt(np.mean(np.square(shifts)))), float(np.mean(var_ratio))


def main():
    print("1. exact Kalman: hidden gain K_h = C_hv (C_vv+R)^-1 = 0 when C_hv = 0 (identity, no computation needed)")
    print("2. stochastic EnKF with true C_hv = 0, prior std 1, r = 0.2:")
    for ne in (16, 48, 200):
        for p in (1, 3, 30, 120):
            if p >= ne:
                continue
            s, v = enkf_spurious(ne, p, trials=2000 if ne < 200 else 500)
            print(f"   Ne={ne:3d}, p={p:3d}: RMS spurious mean shift {s:.3f} prior-std;  hidden variance after/before {v:.3f}"
                  f"  (theory ~ p/(Ne-1) = {p/(ne-1):.3f} for the shift^2)")
    s, v = enkf_spurious(48, 30, loc=True)
    print(f"   with localisation (C_hv set to 0): shift {s}, variance ratio {v}")
    print("3. single-coordinate partial information, r = 0.2: variance reduction c^2/(1+r^2):")
    for c in (0.1, 0.3, 0.5, 0.7, 0.9):
        print(f"   c={c}: {c*c/(1+0.04):.3f}")
    d = json.load(open(os.path.join(ROOT, "studies", "results", "research_diag.json")))["vr_mid"]
    share, g = d["smoothable_share"], d["smoothable_change_oracle"]
    print(f"4. smoothing ceiling: reappearing share {share:.3f} x oracle gain on them {g:+.3f} = {share*g:+.4f} "
          f"(measured overall oracle change {d['orac']['change']:+.4f}, realistic {d['real']['change']:+.4f})")


if __name__ == "__main__":
    main()
