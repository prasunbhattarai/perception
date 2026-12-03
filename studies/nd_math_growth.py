"""nd_math_growth (3 Dec 2026) -- error-growth law for hidden cloth (MATHEMATICAL_ANALYSIS.md section 3).

Inputs (read-only):
  studies/results/research_diag.json  filter (TAPNext++ real tracker + sceptical gate, VR-mid, dev 70) error by
                                       frames-since-last-seen bin, hold-last error, median true carried distance
  studies/results/nd_shrink.json       N3 regression of true carried displacement D on predicted P
  experiments/vr/dev.npz               ground truth (positions in particle spacings)

What it computes:
  1. Mean / median hidden time tau per bin from ground-truth visibility (VR-mid, tracked nodes = visible at t0),
     and the median carried distance |X_t - X_s| (checks that the bins match research_diag's definition).
  2. Least-squares fits e(tau) = a + b tau^gamma (grid over gamma, closed-form a, b) for the filter error, the
     hold-last error and the true carried distance.
  3. Excess error over the 1-2-frame level divided by the median carried distance, per bin.
  4. Which error-accumulation model fits the filter's growth, using the REAL hidden trajectories:
       random-walk model: per-step errors independent, size kappa*|d_k|  -> error scale S_rw = sqrt(sum_k |d_k|^2)
       persistent model : one error per hidden interval proportional to the carried displacement -> S_p = |D|
     Fit err_bin = a + kappa * mean(S) over the 6 bins for each model and compare residuals.
  5. What beta (N3) a persistent zero-mean rotation error implies: beta ~ E[cos theta].
Usage: .venv/Scripts/python.exe -I studies/nd_math_growth.py
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BINS = [(1, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, 10_000)]


def fit_power(tau, e, gammas=np.linspace(0.05, 2.0, 1951)):
    best = None
    for g in gammas:
        A = np.stack([np.ones_like(tau), tau ** g], 1)
        coef, *_ = np.linalg.lstsq(A, e, rcond=None)
        r = e - A @ coef
        sse = float(r @ r)
        if best is None or sse < best[0]:
            best = (sse, g, coef)
    sse, g, (a, b) = best
    return dict(a=float(a), b=float(b), gamma=float(g), rmse=float(np.sqrt(sse / len(e))))


def main():
    diag = json.load(open(os.path.join(ROOT, "studies", "results", "research_diag.json")))["vr_mid"]["by_hidden_time"]
    err = np.array([r["err"] for r in diag]); hold = np.array([r["err_hold"] for r in diag])
    moved_diag = np.array([r["moved_median"] for r in diag]); share = np.array([r["share"] for r in diag])

    d = np.load(os.path.join(ROOT, "experiments", "vr", "dev.npz"))
    X, VIS, LEN = d["X"].astype(np.float64), d["vis"], d["length"]
    taus = {b: [] for b in BINS}; Dn = {b: [] for b in BINS}; Srw = {b: [] for b in BINS}
    for e in range(len(X)):
        L = int(LEN[e]); t0 = int(0.4 * L); nodes = np.flatnonzero(VIS[e, t0])
        if len(nodes) < 10 or L - t0 < 6:
            continue
        x = X[e, :L, nodes].transpose(1, 0, 2)     # (L, n, 3)
        v = VIS[e, :L][:, nodes]
        last = np.full(len(nodes), t0); ss = np.zeros(len(nodes))
        for t in range(t0 + 1, L):
            step2 = ((x[t] - x[t - 1]) ** 2).sum(1)
            ss = np.where(v[t], 0.0, ss + step2)
            last = np.where(v[t], t, last)
            for i in np.flatnonzero(~v[t]):
                tau = t - last[i]
                for b in BINS:
                    if b[0] <= tau <= b[1]:
                        taus[b].append(tau); Dn[b].append(np.linalg.norm(x[t, i] - x[last[i], i])); Srw[b].append(np.sqrt(ss[i]))
                        break
    tau_mean = np.array([np.mean(taus[b]) for b in BINS]); tau_n = np.array([len(taus[b]) for b in BINS])
    D_med = np.array([np.median(Dn[b]) for b in BINS]); D_mean = np.array([np.mean(Dn[b]) for b in BINS])
    S_rw = np.array([np.mean(Srw[b]) for b in BINS]); S_rw_med = np.array([np.median(Srw[b]) for b in BINS])
    out = dict(bins=[f"{a}-{b}" for a, b in BINS], tau_mean=tau_mean.tolist(), n=tau_n.tolist(),
               share_gt=(tau_n / tau_n.sum()).tolist(), share_diag=share.tolist(),
               carried_median_gt=D_med.tolist(), carried_median_diag=moved_diag.tolist(),
               carried_mean_gt=D_mean.tolist(), rw_scale_mean_gt=S_rw.tolist())
    print("bin        tau_mean   n      share(gt/diag)   carried median gt/diag   mean|D|   mean sqrt(sum d^2)")
    for k, b in enumerate(BINS):
        print(f"{out['bins'][k]:9s} {tau_mean[k]:7.2f} {tau_n[k]:7d}   {out['share_gt'][k]:.3f}/{share[k]:.3f}"
              f"        {D_med[k]:.3f}/{moved_diag[k]:.3f}            {D_mean[k]:.3f}     {S_rw[k]:.3f}")

    # 2. power-law fits (tau = mean hidden time of the bin from ground truth)
    fits = {name: fit_power(tau_mean, y) for name, y in
            (("filter_err", err), ("hold_last_err", hold), ("carried_median", moved_diag), ("carried_mean_gt", D_mean))}
    # sensitivity: bin midpoints instead of means (41+ -> 50)
    mid = np.array([1.5, 4, 8, 15.5, 30.5, 50.0])
    fits_mid = {name: fit_power(mid, y) for name, y in (("filter_err", err), ("hold_last_err", hold), ("carried_median", moved_diag))}
    # fit without the 41+ bin (2% of frames)
    fits_no41 = {name: fit_power(tau_mean[:5], y[:5]) for name, y in (("filter_err", err), ("carried_median", moved_diag))}
    out.update(fits=fits, fits_midpoint_tau=fits_mid, fits_without_41plus=fits_no41)
    print("\npower-law fits e = a + b tau^gamma (tau = GT bin mean):")
    for k, v in fits.items():
        print(f"  {k:16s} a={v['a']:.3f} b={v['b']:.4f} gamma={v['gamma']:.2f} rmse={v['rmse']:.3f}")
    print("  (bin midpoints)", {k: round(v["gamma"], 2) for k, v in fits_mid.items()})
    print("  (without 41+ bin)", {k: round(v["gamma"], 2) for k, v in fits_no41.items()})

    # 3. excess / carried
    ex = (err[1:] - err[0]) / moved_diag[1:]
    out["excess_over_carried_median"] = ex.tolist()
    w = share[1:] / share[1:].sum()
    out["excess_ratio_share_weighted_mean"] = float((ex * w).sum())
    print("\nexcess error over the 1-2 bin / median carried distance:", np.round(ex, 3).tolist(),
          " share-weighted mean %.3f" % out["excess_ratio_share_weighted_mean"])

    # 4. accumulation models on the real trajectories
    res = {}
    print("  median sqrt(sum d^2) per bin:", S_rw_med.round(3).tolist())
    for name, S in (("random_walk_mean", S_rw), ("random_walk_median", S_rw_med), ("persistent_mean|D|", D_mean),
                    ("persistent_median|D|", D_med)):
        A = np.stack([np.ones(6), S], 1); coef, *_ = np.linalg.lstsq(A, err, rcond=None)
        r = err - A @ coef
        res[name] = dict(a=float(coef[0]), kappa=float(coef[1]), rmse=float(np.sqrt((r ** 2).mean())),
                         resid=r.round(3).tolist())
        print(f"  model {name:22s}: err = {coef[0]:.3f} + {coef[1]:.3f} * S   rmse {res[name]['rmse']:.4f}  resid {r.round(3).tolist()}")
    # growth exponent of each scale itself
    res["gamma_of_rw_scale"] = fit_power(tau_mean, S_rw)["gamma"]
    res["gamma_of_mean|D|"] = fit_power(tau_mean, D_mean)["gamma"]
    res["gamma_of_rw_median"] = fit_power(tau_mean, S_rw_med)["gamma"]
    print("  gamma of median random-walk scale %.2f" % res["gamma_of_rw_median"])
    print("  gamma of random-walk scale %.2f, of mean |D| %.2f" % (res["gamma_of_rw_scale"], res["gamma_of_mean|D|"]))
    out["accumulation_models"] = res

    # 5. N3 beta under a persistent zero-mean rotation error theta (plus equal-size magnitude scatter)
    sh = json.load(open(os.path.join(ROOT, "studies", "results", "nd_shrink.json")))
    for prot in ("vr_mid", "vr_start"):
        a = sh[prot]["all"]
        th = np.arccos(a["cos_median"])
        print(f"\nN3 {prot}: beta={a['beta']:.3f}, median cos={a['cos_median']:.3f} -> median angle {np.degrees(th):.1f} deg;"
              f" along {a['err_along']:.3f} / across {a['err_across']:.3f} (ratio {a['err_along']/a['err_across']:.2f})")
    rng = np.random.default_rng(0)
    n = 200_000
    for sig in (0.10, 0.14, 0.20):
        # persistent relative error: P = (1+s) R(theta) D with s, theta ~ N(0, sig^2): beta = <D,P>/<P,P>
        th = rng.normal(0, sig, n); s = rng.normal(0, sig, n); Dm = np.abs(rng.normal(3, 1.5, n)) + 0.1
        P_par = (1 + s) * np.cos(th) * Dm; P_perp = (1 + s) * np.sin(th) * Dm
        beta = (Dm * P_par).sum() / ((P_par ** 2 + P_perp ** 2).sum())
        relerr = np.sqrt((P_par - Dm) ** 2 + P_perp ** 2).mean() / Dm.mean()
        print(f"  persistent scatter sigma={sig:.2f}: beta={beta:.3f}  mean|P-D|/mean|D|={relerr:.3f}")
        out.setdefault("beta_toy", []).append(dict(sigma=sig, beta=float(beta), rel_err=float(relerr)))
    return out   # printed output is quoted in research/MATHEMATICAL_ANALYSIS.md; no files are written


if __name__ == "__main__":
    main()
