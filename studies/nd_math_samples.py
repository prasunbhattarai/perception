"""nd_math_samples (3 Dec 2026) -- data requirements and sample sizes (MATHEMATICAL_ANALYSIS.md section 12).

Inputs (MEASURED, per-episode values):
  studies/results/step0_reference.json   dev 70, per-episode hidden error (simulated tracker), 161-garment vs
                                          672-garment model, noise 'current' and 'x0.5', VR-mid and VR start
  studies/results/phase3_learning_curve.json  40 / 80 / 161 training garments, 60 test episodes (older protocol)
  studies/results/research_mix.json       3-model ensemble vs reference (median, Wilcoxon p, n = 70)
Computes:
  1. per-episode spread: CV of the per-episode error; SD of the paired log ratio between two configurations
  2. learning curve: change per doubling of training garments; power-law exponent alpha in e = c N^-alpha
  3. paired sample size to detect a 3% (and 5%, 10%) change at two-sided alpha 0.05 with 80% power:
       normal approximation n = ((z_0.975 + z_0.80) sd / |log(1 - delta)|)^2, and a bootstrap Wilcoxon power curve
       built from the observed paired log ratios (centred, then shifted by log(1 - delta))
  4. SD implied by the 3-model result's Wilcoxon p (normal approximation, crude)
  5. real-world validation: n for paired continuous metrics if real per-episode SD is 1x, 1.5x, 2x dev; n for a
     binary per-fold outcome (e.g. "filter beats hold-last") to detect a difference between proportions
Usage: .venv/Scripts/python.exe -I studies/nd_math_samples.py      (~1 min; writes no files)
"""
import json, os
import numpy as np
from scipy.stats import norm, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Z = norm.ppf(0.975) + norm.ppf(0.80)


def pe(d):
    p = d["per_episode"]
    return {int(k): v for k, v in p.items()} if isinstance(p, dict) else dict(enumerate(p))


def main():
    s0 = json.load(open(os.path.join(ROOT, "studies", "results", "step0_reference.json")))
    lr_all = []
    print("1. per-episode spread (dev 70, simulated tracker):")
    for prot in ("vr_mid", "vr_start"):
        A = pe(s0[prot]["current default (161 garments)"]["noise current"])
        B = pe(s0[prot]["more data (672 garments, no dev)"]["noise current"])
        C = pe(s0[prot]["more data (672 garments, no dev)"]["noise x0.5"])
        k = sorted(set(A) & set(B) & set(C))
        a, b, c = (np.array([X[i] for i in k]) for X in (A, B, C))
        for name, x in (("161", a), ("672", b)):
            print(f"   {prot} {name}: n {len(x)}, median {np.median(x):.3f}, mean {x.mean():.3f}, SD {x.std(ddof=1):.3f}, CV {x.std(ddof=1)/x.mean():.2f}")
        for name, (x, y) in (("672 vs 161", (b, a)), ("672 noise x0.5 vs current", (c, b))):
            lr = np.log(x / y)
            lr_all.append((prot, name, lr))
            print(f"   {prot} paired log ratio {name}: mean {lr.mean():+.4f} ({100*(np.exp(lr.mean())-1):+.1f}%), SD {lr.std(ddof=1):.4f}, "
                  f"better on {np.mean(lr < 0):.2f}, Wilcoxon p {wilcoxon(lr).pvalue:.2g}")
    print("2. learning curve:")
    lc = json.load(open(os.path.join(ROOT, "studies", "results", "phase3_learning_curve.json")))
    for prot in ("vr_start", "vr_mid"):
        Ns = sorted(int(k) for k in lc)
        meds = [lc[str(n)][prot]["median"] for n in Ns]
        alpha = -np.polyfit(np.log(Ns), np.log(meds), 1)[0]
        print(f"   phase3 {prot}: N {Ns} -> median {np.round(meds, 3).tolist()}; alpha {alpha:.3f}; "
              f"per doubling {100*(2**-alpha-1):+.1f}%")
        a = np.median(list(pe(s0[prot]["current default (161 garments)"]["noise current"]).values()))
        b = np.median(list(pe(s0[prot]["more data (672 garments, no dev)"]["noise current"]).values()))
        al = -np.log(b / a) / np.log(672 / 161)
        print(f"   step0 {prot}: 161 -> 672 garments median {a:.3f} -> {b:.3f} ({100*(b/a-1):+.1f}%); alpha {al:.3f}; "
              f"per doubling {100*(2**-al-1):+.1f}%; predicted for 2x more (1344) {100*(2**-al-1):+.1f}%, 4x (2688) {100*(4**-al-1):+.1f}%")
    print("3. paired sample size (two-sided 0.05, power 0.8), normal approximation:")
    for prot, name, lr in lr_all:
        sd = lr.std(ddof=1)
        ns = {dl: int(np.ceil((Z * sd / abs(np.log(1 - dl))) ** 2)) for dl in (0.03, 0.05, 0.10)}
        print(f"   SD {sd:.4f} ({prot}, {name}): n for 3% {ns[0.03]}, 5% {ns[0.05]}, 10% {ns[0.10]}")
    rng = np.random.default_rng(0)
    print("   bootstrap Wilcoxon power for a 3% change, residuals from each paired comparison:")
    for prot, name, lr in lr_all:
        r = lr - lr.mean()
        row = []
        for n in (30, 50, 70, 100, 150, 208):
            hits = 0
            for _ in range(600):
                x = rng.choice(r, n) + np.log(0.97)
                hits += wilcoxon(x).pvalue < 0.05
            row.append(f"n={n}: {hits/600:.2f}")
        print(f"   {prot} {name}: " + ", ".join(row))
    print("4. SD of the paired log ratio implied by the 3-model result (median change / Wilcoxon z, crude):")
    mix = json.load(open(os.path.join(ROOT, "studies", "results", "research_mix.json")))
    for prot in ("vr_mid", "vr_start"):
        m = mix[prot]; z = norm.ppf(1 - m["p"] / 2); eff = np.log(m["median"] / m["ref"])
        sd = abs(eff) * np.sqrt(m["n"]) / z
        print(f"   {prot}: effect {eff:+.4f}, z {z:.2f} -> implied SD {sd:.3f}; n for 3% at that SD: {int(np.ceil((Z*sd/abs(np.log(0.97)))**2))}")
    print("5. real-world validation (ASSUMED real SD = k x dev SD):")
    sd_dev = np.median([lr.std(ddof=1) for _, _, lr in lr_all])
    for kf in (1.0, 1.5, 2.0, 3.0):
        sd = kf * sd_dev
        print(f"   k={kf}: SD {sd:.3f}; n for 3% {int(np.ceil((Z*sd/abs(np.log(0.97)))**2))}, 5% {int(np.ceil((Z*sd/abs(np.log(0.95)))**2))}, "
              f"10% {int(np.ceil((Z*sd/abs(np.log(0.90)))**2))}")
    print("   binary per-fold outcome, one-sample test of a rate against p0 (normal approx.), and two-proportion:")
    for p0, p1 in ((0.5, 0.7), (0.5, 0.8), (0.74, 0.90), (0.41, 0.60)):
        n1 = int(np.ceil(((norm.ppf(0.975) * np.sqrt(p0 * (1 - p0)) + norm.ppf(0.8) * np.sqrt(p1 * (1 - p1))) / (p1 - p0)) ** 2))
        pb = (p0 + p1) / 2
        n2 = int(np.ceil(((norm.ppf(0.975) * np.sqrt(2 * pb * (1 - pb)) + norm.ppf(0.8) * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) / (p1 - p0)) ** 2))
        print(f"   {p0:.2f} -> {p1:.2f}: one-sample n {n1}; two independent groups n {n2} per group")
    n = 34
    for p in (0.41, 0.74, 0.90):
        half = 1.96 * np.sqrt(p * (1 - p) / n)
        print(f"   with n = 34 folds, a measured rate {p:.2f} has a 95% half-width ~ {half:.2f}")


if __name__ == "__main__":
    main()
