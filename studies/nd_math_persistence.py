"""nd_math_persistence (3 Dec 2026) -- is the hidden-cloth error a random walk or a persistent (correlated) drift?
And does N3's beta ~ 1 say anything about conditional-mean shrinkage? (MATHEMATICAL_ANALYSIS.md section 3)

Same semi-closed-loop rollout as nd_shrink.py / N3: reference 672-garment velocity model, one member, no noise,
visible tracked particles reset to TRUTH every frame, hidden ones keep the model's prediction (dev 70, VR-mid and
VR start). For a hidden particle last seen at s, at time t: D = X_t - X_s (true carried displacement),
P = est_t - X_s (predicted), e_t = P - D (error; e_s = 0 because the particle was reset at s).

Reported:
  energies  E|D|^2, E|P|^2, E|e|^2 and both regression slopes:
            beta_DP = <D,P>/<P,P> (N3's beta: truth on prediction) and beta_PD = <D,P>/<D,D> (prediction on truth).
            A calibrated conditional-mean predictor gives beta_DP = 1 and E|P|^2 = E|D|^2 - E|e|^2 (prediction
            shorter in energy than truth); a "truth + independent noise" predictor gives beta_PD = 1,
            E|P|^2 = E|D|^2 + E|e|^2.
  increments delta_t = e_t - e_{t-1} (the error added in one step). Lag-k correlation
            corr_k = sum <delta_t, delta_{t-k}> / sqrt(sum|delta_t|^2 sum|delta_{t-k}|^2) within one hidden interval.
            Independent steps (random walk) -> corr_k ~ 0.
  variance ratio VR(tau) = E|e_tau|^2 / E[sum_{k<=tau} |delta_k|^2] per hidden-time bin:
            1 for a random walk; grows towards tau for a fully persistent drift.
  kappa_step = sqrt(E|delta|^2 / E|d|^2): per-step error relative to the true step of hidden particles;
  e2_over_sum_d2 = E|e_tau|^2 / E[sum_k |d_k|^2] per bin: constant if the per-step relative error is constant.
Usage: .venv/Scripts/python.exe -I studies/nd_math_persistence.py [episodes]
Runtime: ~1-3 min on the RTX 4050 (one member). Writes no files.
"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
from perception.data import vr
from perception.models import particleformer
from perception.filters.transitions import PFTransition
from nd_shrink import MODEL

BINS = [(1, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, 10_000)]
LAGS = (1, 2, 3, 5, 10)


def roll(trans, ep):
    X, V, t0 = ep.X, ep.V, ep.t0
    est = X[t0].copy(); estp = X[max(t0 - 1, 0)].copy()
    Q = ep.Q; last = np.full(Q, t0)
    hist = [[] for _ in range(Q)]          # current hidden interval: list of error vectors e_t
    sd2 = np.zeros(Q)                      # sum of TRUE squared step lengths since last seen
    rows, pairs, vr_rows = [], {k: [0.0, 0.0, 0.0] for k in LAGS}, []
    for t in range(t0 + 1, ep.L):
        pred = trans(est[None], estp[None], ep, t)[0]
        pred[V[t]] = X[t][V[t]]
        estp, est = est, pred
        for i in range(Q):
            if V[t, i]:
                hist[i] = []; last[i] = t; sd2[i] = 0.0; continue
            sd2[i] += float(((X[t, i] - X[t - 1, i]) ** 2).sum())
            s = last[i]
            D = X[t, i] - X[s, i]; P = est[i] - X[s, i]; e = P - D
            hist[i].append(e)
            rows.append((t - s, *D, *P))
            h = hist[i]
            dl = [h[0]] + [h[j] - h[j - 1] for j in range(1, len(h))]     # increments (e_s = 0)
            dt = dl[-1]
            for k in LAGS:
                if len(dl) > k:
                    dk = dl[-1 - k]
                    pairs[k][0] += float(dt @ dk); pairs[k][1] += float(dt @ dt); pairs[k][2] += float(dk @ dk)
            vr_rows.append((t - s, float(e @ e), float(sum(x @ x for x in dl)), sd2[i], float(dt @ dt),
                            float(((X[t, i] - X[t - 1, i]) ** 2).sum())))
    return rows, pairs, vr_rows


def main(n):
    d = vr.load("dev")
    model = particleformer.load("pfs", MODEL, use_vel=particleformer.uses_velocity(MODEL))
    trans = PFTransition(model, "pfs")
    for prot in ("mid", "start"):
        R, VRr = [], []; PA = {k: [0.0, 0.0, 0.0] for k in LAGS}
        for e in range(min(n, len(d["X"]))):
            ep = vr.build(d, e, prot, np.random.default_rng(e))
            if ep is None:
                continue
            r, p, v = roll(trans, ep)
            R += r; VRr += v
            for k in LAGS:
                for j in range(3):
                    PA[k][j] += p[k][j]
        R = np.array(R); VRr = np.array(VRr)
        D, P = R[:, 1:4], R[:, 4:7]; E = P - D
        dd, pp, ee, dp = (D * D).sum(1).mean(), (P * P).sum(1).mean(), (E * E).sum(1).mean(), (D * P).sum(1).mean()
        res = dict(n=len(R), mean_absD=float(np.linalg.norm(D, axis=1).mean()), mean_absP=float(np.linalg.norm(P, axis=1).mean()),
                   mean_err=float(np.linalg.norm(E, axis=1).mean()), E_D2=float(dd), E_P2=float(pp), E_e2=float(ee),
                   beta_DP=float(dp / pp), beta_PD=float(dp / dd),
                   condmean_identity_residual=float((dd - ee - pp) / dd),
                   kappa_step=float(np.sqrt(VRr[:, 4].mean() / VRr[:, 5].mean())),
                   lag_corr={k: PA[k][0] / np.sqrt(PA[k][1] * PA[k][2]) for k in LAGS}, vr_by_bin={})
        for a, b in BINS:
            m = (VRr[:, 0] >= a) & (VRr[:, 0] <= b)
            res["vr_by_bin"][f"{a}-{b}"] = dict(n=int(m.sum()), tau_mean=float(VRr[m, 0].mean()),
                                                 VR=float(VRr[m, 1].mean() / VRr[m, 2].mean()),
                                                 e2_over_sum_d2=float(VRr[m, 1].mean() / VRr[m, 3].mean()))
            mm = (R[:, 0] >= a) & (R[:, 0] <= b)
            res["vr_by_bin"][f"{a}-{b}"]["beta_DP"] = float((D[mm] * P[mm]).sum() / (P[mm] * P[mm]).sum())
            res["vr_by_bin"][f"{a}-{b}"]["mean|D|"] = float(np.linalg.norm(D[mm], axis=1).mean())
            res["vr_by_bin"][f"{a}-{b}"]["mean|P|"] = float(np.linalg.norm(P[mm], axis=1).mean())
            res["vr_by_bin"][f"{a}-{b}"]["mean_err"] = float(np.linalg.norm(E[mm], axis=1).mean())
        print("VR " + prot, json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10_000)
