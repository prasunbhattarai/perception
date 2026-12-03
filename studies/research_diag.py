"""Research diagnostics (3 Dec 2026), read-only on today's best realistic setup (TAPNext++ + sceptical filter,
current noise, dev 70). Three questions, each tied to an algorithm family:

D1  Estimator: the score is mean EUCLIDEAN error, so under the ensemble as posterior the Bayes-optimal report is the
    geometric (spatial) median of the members, not the mean (which minimises SQUARED error). Also the
    coordinate-wise median. Reporting only.
D2  Where the error comes from: hidden error and wrong-layer rate vs time since the particle was last visible.
D3  Information that arrives later: for hidden stretches that END with the particle reappearing, an ensemble
    smoother (EnKS: x_s += C(x_s, x_b^f) (C(x_b^f) + R)^-1 (y_b - mean x_b^f), member identity kept through time)
    using y_b = the filter's own analysis at reappearance (realistic) or the truth (oracle), and a linear-ramp
    heuristic. Bounds what a fixed-lag / offline mode could gain.
Prediction (written before the run): D1 -1% to -4%; D2 error grows with hidden time, wrong-layer mostly after
10+ frames; D3 realistic EnKS -10% to -25% on smoothable particle-frames.
D4 (added after the 3-episode smoke test showed only 15-19% of hidden particle-frames ever reappear): hold-last
    (last analysis mean while visible), blends l*filter + (1-l)*hold, and the per-particle-frame oracle min(filter,
    hold) as a ceiling for a learned per-particle selector. 'moved' = true displacement since last visible.
Usage: python -I studies/research_diag.py [episodes]
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
from perception.data import vr
from perception.harness.runner import run
import step4_layers as S4

OUT = os.path.join(ROOT, "studies", "results", "research_diag.json")
BINS = [(1, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, 10_000)]


def geomedian(M, it=40):
    """M (ne, h, 3) -> (h, 3) Weiszfeld spatial median per particle."""
    y = M.mean(0)
    for _ in range(it):
        w = 1.0 / np.maximum(np.linalg.norm(M - y[None], axis=-1), 1e-6)       # (ne, h)
        y = (w[..., None] * M).sum(0) / w.sum(0)[:, None]
    return y


def analyse(ep, dd, e, F, A, r_obs):
    nodes = np.asarray(ep.meta["nodes"]); Xf = dd["X"][e].astype(np.float64)
    G = dd["geo"][e].astype(np.float64); G = np.where(np.isfinite(G), G, G[np.isfinite(G)].max())
    V = ep.V; X = ep.X; ts = sorted(A)
    t0 = ts[0] - 1
    # last-visible bookkeeping
    last = np.full(ep.Q, t0)
    hold = A[ts[0]].mean(0).copy()   # last analysis mean while visible (hold-last report)
    rows = []   # (t, i, err_mean, err_gmed, err_cmed, since, wrong, err_hold, err_l25, err_l50, err_l75, moved)
    est = {}
    for t in ts:
        last = np.where(V[t], t, last)
        hold[V[t]] = A[t].mean(0)[V[t]]
        hid = np.flatnonzero(~V[t])
        if not len(hid):
            continue
        M = A[t][:, hid]; m = M.mean(0); gm = geomedian(M); cm = np.median(M, 0)
        Xt = X[t, hid]; own = np.linalg.norm(m - Xt, axis=1)
        dm = np.linalg.norm(m[:, None] - Xf[t][None], axis=-1); k = dm.argmin(1)
        wrong = (G[nodes[hid], k] > S4.WRONG) & (dm.min(1) < own)
        for j, i in enumerate(hid):
            est[(t, i)] = m[j]
            h = hold[i]
            rows.append((t, i, own[j], np.linalg.norm(gm[j] - Xt[j]), np.linalg.norm(cm[j] - Xt[j]), t - last[i], wrong[j],
                         np.linalg.norm(h - Xt[j]), *(np.linalg.norm(l * m[j] + (1 - l) * h - Xt[j]) for l in (0.25, 0.5, 0.75)),
                         np.linalg.norm(X[t, i] - X[last[i], i])))
    R = np.array(rows, dtype=float) if rows else np.zeros((0, 12))
    # D3 smoother over stretches that end with reappearance
    sm_real, sm_orac, sm_ramp = {}, {}, {}
    for i in range(ep.Q):
        t = ts[0]
        while t <= ts[-1]:
            if V[t, i]:
                t += 1; continue
            a = t - 1; b = t
            while b <= ts[-1] and not V[b, i]:
                b += 1
            if b <= ts[-1] and b in F and b in A:
                Fb = F[b][:, i]; fm = Fb.mean(0); Fd = Fb - fm
                S = Fd.T @ Fd / (len(Fb) - 1) + r_obs ** 2 * np.eye(3)
                for y, out in ((A[b][:, i].mean(0), sm_real), (X[b, i], sm_orac)):
                    g = np.linalg.solve(S, y - fm)
                    for s in range(a + 1, b):
                        As = A[s][:, i]; Ad = As - As.mean(0)
                        C = Ad.T @ Fd / (len(Fb) - 1)
                        out[(s, i)] = As.mean(0) + C @ g
                y = A[b][:, i].mean(0)
                for s in range(a + 1, b):
                    sm_ramp[(s, i)] = A[s][:, i].mean(0) + (s - a) / (b - a) * (y - fm)
            t = b
    def err(dic):
        return np.array([np.linalg.norm(dic.get((int(t), int(i)), est[(int(t), int(i))]) - X[int(t), int(i)]) for t, i in R[:, :2]]) if len(R) else np.zeros(0)
    smoothable = np.array([(int(t), int(i)) in sm_real for t, i in R[:, :2]], bool) if len(R) else np.zeros(0, bool)
    return R, err(sm_real), err(sm_orac), err(sm_ramp), smoothable


def main(n):
    from scipy.stats import wilcoxon
    d = vr.load("dev"); orig = vr.build
    cur = {}
    res = {}

    def build(dd, e, protocol, rng):
        ep = orig(dd, e, protocol, rng)
        if ep is None:
            return None
        F, A = {}, {}
        cur["ep"] = (ep, dd, e, F, A)
        ep.meta["inspect_forecast"] = lambda t, ens: F.__setitem__(t, ens.astype(np.float32).copy())
        ep.meta["inspect"] = lambda t, ens: A.__setitem__(t, ens.astype(np.float64).copy())
        PEND.append(cur["ep"])
        return ep
    vr.build = build
    for (ds, tag), cfg in S4.configs().items():
        if tag != "TAPNext++ + sceptical":
            continue
        global PEND
        PEND = []; per = []
        allR, allre, allor, allra, allsm = [], [], [], [], []
        import perception.harness.runner as RN
        for e in range(n):            # one episode at a time so ensembles can be dropped
            PEND = []
            run(dataclasses.replace(cfg, name=f"rdiag_{ds}", episodes=[e]), data=d)
            for ep, dd, ee, F, A in PEND:
                R, re_, or_, ra_, sm = analyse(ep, dd, ee, F, A, cfg.r_obs)
                if len(R):
                    per.append(dict(mean=R[:, 2].mean(), gmed=R[:, 3].mean(), cmed=R[:, 4].mean(), hold=R[:, 7].mean(),
                                    l25=R[:, 8].mean(), l50=R[:, 9].mean(), l75=R[:, 10].mean(), omin=np.minimum(R[:, 2], R[:, 7]).mean(), real=re_.mean(), orac=or_.mean(), ramp=ra_.mean(),
                                    sm_share=sm.mean(), sm_mean=R[sm, 2].mean() if sm.any() else np.nan, sm_real=re_[sm].mean() if sm.any() else np.nan))
                    allR.append(R); allre.append(re_); allor.append(or_); allra.append(ra_); allsm.append(sm)
            if e % 10 == 9:
                print(f"  {ds} {e + 1}/{n}", flush=True)
        R = np.concatenate(allR); re_ = np.concatenate(allre); or_ = np.concatenate(allor); ra_ = np.concatenate(allra); sm = np.concatenate(allsm)
        base = np.array([p["mean"] for p in per])
        out = dict(episodes=len(per), particle_frames=len(R), median_episode_mean=float(np.median(base)))
        for k in ("gmed", "cmed", "real", "orac", "ramp", "hold", "l25", "l50", "l75", "omin"):
            x = np.array([p[k] for p in per])
            out[k] = dict(median=float(np.median(x)), change=float(np.median(x) / np.median(base) - 1), better_on=float(np.mean(x < base)),
                          p=float(wilcoxon(x, base).pvalue))
        out["smoothable_share"] = float(sm.mean())
        out["smoothable_change_real"] = float(re_[sm].mean() / R[sm, 2].mean() - 1)
        out["smoothable_change_oracle"] = float(or_[sm].mean() / R[sm, 2].mean() - 1)
        out["by_hidden_time"] = []
        for lo, hi in BINS:
            k = (R[:, 5] >= lo) & (R[:, 5] <= hi)
            if k.any():
                out["by_hidden_time"].append(dict(frames=f"{lo}-{hi}", share=float(k.mean()), err=float(R[k, 2].mean()),
                                                  err_hold=float(R[k, 7].mean()), moved_median=float(np.median(R[k, 11])),
                                                  filter_beats_hold=float(np.mean(R[k, 2] < R[k, 7])),
                                                  wrong_rate=float(R[k, 6].mean()), err_share=float(R[k, 2].sum() / R[:, 2].sum())))
        res[ds] = out
        print(json.dumps({ds: out}, indent=1), flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    vr.build = orig


PEND = []
if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 70)
