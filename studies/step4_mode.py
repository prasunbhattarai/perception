"""Step 4 follow-up 1: report the DOMINANT CLUSTER of the ensemble for hidden particles instead of the mean.

Step 4 found that wrong-layer error is ~60% of the hidden error and that in 53-69% of wrong-layer events some
members are essentially right but outvoted. Reporting only (the filter state is unchanged): for each hidden particle
take the member with the most other members within radius r, and report the mean of the members within r of it.
Both reports are scored on the SAME members in one run (read-only inspect hook), so the comparison is exact.

Prediction (written 3 Dec 2026, before the run): hidden error -2% to -5%; it helps when the right cluster is the
larger one and hurts when the wrong one is.
Pass rule: VR-mid with the real tracker (TAPNext++ + sceptical filter) improves by >= 3% median, paired p < 0.05, at
one of the two radii (0.75, 1.5 spacings, chosen on this dev set), and VR start is not worse at that radius.
Usage: python -I studies/step4_mode.py [episodes]
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
from perception.data import vr
from perception.harness.runner import run
import step4_layers as S4

OUT = os.path.join(ROOT, "studies", "results", "step4_mode.json")
RADII = (0.75, 1.5)


def dominant(M, r):
    """M (Ne, h, 3) -> (h, 3): mean of the members within r of the member with most neighbours within r."""
    D = np.linalg.norm(M[:, None] - M[None], axis=-1)              # (Ne, Ne, h)
    near = D <= r
    c = near.sum(1).argmax(0)                                      # (h,) index of the densest member
    sel = near[c, :, np.arange(M.shape[1])]                        # (h, Ne)
    return np.einsum("hn,nhd->hd", sel, M) / sel.sum(1, keepdims=True)


def main(n):
    from scipy.stats import wilcoxon
    d = vr.load("dev"); orig = vr.build
    PER = {}

    def build(dd, e, protocol, rng):
        ep = orig(dd, e, protocol, rng)
        if ep is None:
            return None
        X = ep.X; acc = PER.setdefault(e, {k: [] for k in ("mean",) + tuple(f"r{r}" for r in RADII)})

        def inspect(t, ens):
            hid = np.flatnonzero(~ep.V[t])
            if not len(hid):
                return
            M = ens[:, hid]; Xt = X[t, hid]
            acc["mean"].append(np.linalg.norm(M.mean(0) - Xt, axis=1).mean())
            for r in RADII:
                acc[f"r{r}"].append(np.linalg.norm(dominant(M, r) - Xt, axis=1).mean())
        ep.meta["inspect"] = inspect
        return ep
    vr.build = build
    res = {}
    for (ds, tag), cfg in S4.configs().items():
        if tag != "TAPNext++ + sceptical":
            continue
        PER.clear()
        run(dataclasses.replace(cfg, name=f"s4m_{ds}", episodes=list(range(n))), data=d)
        ep_err = {e: {k: float(np.mean(v)) for k, v in a.items() if v} for e, a in PER.items() if a["mean"]}
        base = np.array([ep_err[e]["mean"] for e in sorted(ep_err)])
        r_ = dict(episodes=len(base), mean_report=float(np.median(base)))
        for r in RADII:
            x = np.array([ep_err[e][f"r{r}"] for e in sorted(ep_err)])
            r_[f"r{r}"] = dict(median=float(np.median(x)), change=float(np.median(x) / np.median(base) - 1),
                               better_on=float(np.mean(x < base)), p=float(wilcoxon(x, base).pvalue))
        res[ds] = r_
        print(f"{ds:8s} n={r_['episodes']} mean-report {r_['mean_report']:.4f}  " + "  ".join(
            f"dominant r={r}: {r_[f'r{r}']['median']:.4f} ({r_[f'r{r}']['change'] * 100:+.1f}%, better on {r_[f'r{r}']['better_on']:.0%}, "
            f"p={r_[f'r{r}']['p']:.2g})" for r in RADII), flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    vr.build = orig


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 70)
