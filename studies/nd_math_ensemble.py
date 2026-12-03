"""nd_math_ensemble (3 Dec 2026) -- multi-model ensemble bias averaging (MATHEMATICAL_ANALYSIS.md section 4).

Model: each of M models has a drift error b_m with equal variance s^2 and pairwise correlation rho (exchangeable).
The error of the cross-model mean has RMS s * sqrt(rho + (1 - rho)/M) (generic variance-of-a-mean identity; NOT from
Hagedorn et al. 2005 -- see verification note). A fraction phi of the single-model mean-square error is this
averageable drift; the rest (1 - phi) is unaffected. Then
    r_M^2 = E_M^2 / E_1^2 = 1 - phi (1 - rho) (1 - 1/M)
so the measured r_3 fixes c = phi (1 - rho) = (1 - r_3^2) / (2/3), and every prediction r_M depends only on c.
Inputs (MEASURED, studies/results/research_mix.json): VR-mid 0.620 vs 0.672 (p 0.0005), VR start 0.612 vs 0.640
(p 7e-7), n = 70 dev garments.
Also: a rough 95% interval for the measured change from the Wilcoxon p (z = Phi^-1(1 - p/2), SE = |change| / z),
propagated to rho and the M -> infinity limit; and a Monte Carlo check of the formula.
Usage: .venv/Scripts/python.exe -I studies/nd_math_ensemble.py      Writes no files.
"""
import json, os
import numpy as np
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def r_of(c, M):
    return np.sqrt(np.maximum(1 - c * (1 - 1 / M), 0))


def main():
    mix = json.load(open(os.path.join(ROOT, "studies", "results", "research_mix.json")))
    for prot in ("vr_mid", "vr_start"):
        m = mix[prot]; r3 = m["median"] / m["ref"]
        c = (1 - r3 ** 2) * 1.5
        rho = 1 - c                     # phi = 1
        z = norm.ppf(1 - m["p"] / 2); se = abs(m["change"]) / z
        lo, hi = m["change"] - 1.96 * se, m["change"] + 1.96 * se
        print(f"{prot}: r3 = {r3:.4f} (change {100*m['change']:+.1f}%), c = phi(1-rho) = {c:.4f}, rho(phi=1) = {rho:.3f}")
        for phi in (1.0, 0.8, 0.6):
            if c <= phi:
                print(f"   phi={phi}: rho = {1 - c/phi:.3f}")
        print("   predicted change vs single model: " + ", ".join(f"M={M}: {100*(r_of(c, M)-1):+.1f}%" for M in (2, 3, 4, 6, 12, 48)) +
              f", M->inf: {100*(np.sqrt(1-c)-1):+.1f}%")
        print(f"   predicted change vs the 3-model ensemble: M=6: {100*(r_of(c,6)/r3-1):+.1f}%, M->inf: {100*(np.sqrt(1-c)/r3-1):+.1f}%")
        print(f"   z = {z:.2f}, SE of change ~ {100*se:.1f} pts, 95% CI of change [{100*lo:.1f}%, {100*hi:.1f}%]")
        for ch in (lo, hi):
            rr = 1 + ch; cc = (1 - rr ** 2) * 1.5
            print(f"      change {100*ch:+.1f}% -> rho(phi=1) = {1-cc:.3f}, M=6 {100*(r_of(cc,6)-1):+.1f}%, M->inf {100*(np.sqrt(max(1-cc,0))-1):+.1f}%")
    print("sensitivity table: change at M (rows rho, phi = 1)")
    for rho in (0.5, 0.6, 0.7, 0.78, 0.87, 0.95):
        print(f"   rho={rho:.2f}: " + "  ".join(f"M={M}: {100*(r_of(1-rho, M)-1):+5.1f}%" for M in (3, 6, 12)) +
              f"  M->inf {100*(np.sqrt(rho)-1):+5.1f}%")
    # what rho must new members have to reach -15% at M = 6 (phi=1): solve 1-(1-rho)(5/6) = 0.85^2
    for target in (0.10, 0.15, 0.20):
        rho_needed = 1 - (1 - (1 - target) ** 2) / (5 / 6)
        print(f"   to reach {-100*target:.0f}% at M=6 (phi=1) needs rho <= {rho_needed:.3f}")
    # Monte Carlo check of the formula with exchangeable correlated Gaussian errors in 3-D
    rng = np.random.default_rng(0); n = 200_000
    for rho, M in ((0.778, 3), (0.778, 6), (0.5, 4)):
        shared = rng.standard_normal((n, 3)) * np.sqrt(rho)
        indiv = rng.standard_normal((n, M, 3)) * np.sqrt(1 - rho)
        e = shared[:, None] + indiv
        rms1 = np.sqrt((e[:, 0] ** 2).sum(1).mean()); rmsM = np.sqrt((e.mean(1) ** 2).sum(1).mean())
        mean1 = np.linalg.norm(e[:, 0], axis=1).mean(); meanM = np.linalg.norm(e.mean(1), axis=1).mean()
        print(f"   MC rho={rho}, M={M}: RMS ratio {rmsM/rms1:.4f} vs formula {np.sqrt(rho+(1-rho)/M):.4f}; "
              f"mean-Euclidean ratio {meanM/mean1:.4f}")


if __name__ == "__main__":
    main()
