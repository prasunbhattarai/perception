"""Statistics for paired configuration comparisons and interactions (IMPLEMENTATION_PLAN.md §4).

Every configuration is evaluated on the same episodes with common random numbers, so all
comparisons are paired per episode.
"""
import numpy as np
from scipy.stats import wilcoxon


def _by_episode(rows, metric):
    return {r["episode"]: r[metric] for r in rows if r.get(metric) == r.get(metric)}


def aligned(metric, *row_sets):
    """Per-episode arrays for several runs, restricted to the episodes present in all of them."""
    maps = [_by_episode(r, metric) for r in row_sets]
    common = sorted(set.intersection(*[set(m) for m in maps]))
    return common, [np.array([m[e] for e in common]) for m in maps]


def bootstrap_ci(x, n=5000, alpha=0.05, rng=None):
    rng = rng or np.random.default_rng(0)
    if len(x) == 0:
        return (float("nan"), float("nan"))
    bs = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def _wilcoxon(x):
    x = np.asarray(x)
    if len(x) < 5 or np.allclose(x, 0):
        return float("nan")
    return float(wilcoxon(x).pvalue)


def paired(rows_a, rows_b, metric="err_hidden"):
    """Compare A against B (B = reference). Negative mean_diff means A is better (lower error)."""
    eps, (a, b) = aligned(metric, rows_a, rows_b)
    d = a - b
    return dict(n=len(d), mean_a=float(a.mean()), mean_b=float(b.mean()), mean_diff=float(d.mean()),
                rel_change=float(d.mean() / b.mean()), win_rate=float((d < 0).mean()),
                ci95=bootstrap_ci(d), p=_wilcoxon(d))


def interaction(r00, r10, r01, r11, metric="err_hidden"):
    """2x2 interaction of factors A and B. Arguments are the runs for (A,B) = 00, 10, 01, 11.

    Per-episode contrast = (y11 - y01) - (y10 - y00): the extra effect of A when B is present.
    For an error metric, negative means synergy (together better than the sum of the parts).

    Classification follows IMPLEMENTATION_PLAN.md §4.2:
      S+  significant beneficial interaction;
      R   both singles help, interaction significantly harmful, and 11 is not better than the
          best single (redundant);
      A-  11 is worse than the best single;
      none  no significant interaction.
    """
    eps, (y00, y10, y01, y11) = aligned(metric, r00, r10, r01, r11)
    c = (y11 - y01) - (y10 - y00)
    p = _wilcoxon(c)
    eA, eB = (y10 - y00).mean(), (y01 - y00).mean()
    y_best = y10 if y10.mean() <= y01.mean() else y01
    d_best = y11 - y_best                                   # combination vs best single, per episode
    p_best = _wilcoxon(d_best)
    sig = p == p and p < 0.05
    worse_than_best = p_best == p_best and p_best < 0.05 and d_best.mean() > 0
    if sig and c.mean() < 0:
        cls = "S+"
    elif worse_than_best:
        cls = "A-"
    elif sig and c.mean() > 0 and eA < 0 and eB < 0:
        cls = "R"
    else:
        cls = "none"
    return dict(n=len(c), effect_A=float(eA), effect_B=float(eB), interaction=float(c.mean()),
                ci95=bootstrap_ci(c), p=p, mean=dict(y00=float(y00.mean()), y10=float(y10.mean()),
                                                     y01=float(y01.mean()), y11=float(y11.mean())), cls=cls)


def benjamini_hochberg(pvals, q=0.10):
    p = np.asarray(pvals, float); n = len(p)
    order = np.argsort(p); ranked = p[order]
    thresh = q * (np.arange(1, n + 1) / n)
    passed = ranked <= thresh
    k = np.max(np.nonzero(passed)[0]) + 1 if passed.any() else 0
    out = np.zeros(n, bool); out[order[:k]] = True
    return out


def holm(pvals, alpha=0.05):
    p = np.asarray(pvals, float); n = len(p)
    order = np.argsort(p); out = np.zeros(n, bool)
    for rank, i in enumerate(order):
        if p[i] <= alpha / (n - rank): out[i] = True
        else: break
    return out


def required_n(sigma_d, delta, alpha=0.05, power=0.8):
    """Paired-sample size for detecting a mean difference delta (normal approximation)."""
    from scipy.stats import norm
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return int(np.ceil((z * sigma_d / delta) ** 2))
