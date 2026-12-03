"""New-directions diagnostic N3 (3 Dec 2026): does the motion model SHRINK the motion of hidden cloth?

Observation that motivated it (computed from research_diag's table, see MATHEMATICAL_ANALYSIS.md): the filter's
excess hidden error over the 1-2-frame level is a near-constant 12-16% of the TRUE distance carried while hidden,
at every hidden duration (growth exponent 0.89 vs 0.80 for the motion itself; a random walk would give 0.5). That is
the signature of a proportional (gain) error. An MSE-trained one-step regressor predicts the conditional MEAN
displacement; where the input does not determine the motion (buried cloth), the mean is shorter than any actual
motion ("regression to the mean"), so carried cloth lags.

Test (dev 70, reference 672-garment velocity model, single member, no noise):
  semi-closed-loop rollout from the protocol start: visible particles reset to TRUTH each frame (perfect
  observations), hidden particles keep the model's own prediction. For hidden particle i at t, last visible at s:
  D = X_t - X_s (true carried displacement), P = est_t - X_s (predicted).
  beta = <D,P>/<P,P> (regression of truth on prediction; beta > 1 = shrinkage), split along / across P.
  Cross-validated correction: fit beta on even episodes, apply P <- beta P on odd episodes (and vice versa);
  also a per-step version (scale every hidden one-step displacement by beta_step) re-rolled.
PREDICTION (written before the run): beta 1.05-1.25; carried-displacement correction lowers hidden mean error by
2-8%. GO RULE: >= 5% cross-validated on VR-mid and VR start not worse -> test inside the filter (scale the hidden
part of the forecast, or retrain with a distributional / multi-hypothesis loss).
Usage: python -I studies/nd_shrink.py [episodes]
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
import numpy as np
from perception.data import vr
from perception.models import particleformer
from perception.filters.transitions import PFTransition

MODEL = os.path.join(ROOT, "experiments", "results", "pfvr_p5_train_tshirt_nodev.pt")
BINS = [(1, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, 10_000)]


def rollout(trans, ep, scale=1.0):
    X, V = ep.X, ep.V
    t0 = ep.t0
    est = X[t0].copy(); estp = X[max(t0 - 1, 0)].copy()
    last = np.full(ep.Q, t0)
    rows = []   # (episode-local) since, D(3), P(3)
    for t in range(t0 + 1, ep.L):
        pred = trans(est[None], estp[None], ep, t)[0]
        step = pred - est
        new = est + np.where(V[t][:, None], step, scale * step)
        new[V[t]] = X[t][V[t]]
        estp, est = est, new
        last = np.where(V[t], t, last)
        for i in np.flatnonzero(~V[t]):
            s = last[i]
            rows.append((t - s, *(X[t, i] - X[s, i]), *(est[i] - X[s, i])))
    return np.array(rows) if rows else np.zeros((0, 7))


def stats(R, beta=None):
    D, P = R[:, 1:4], R[:, 4:7]
    b = (D * P).sum() / max((P * P).sum(), 1e-12)
    u = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-9)
    along = (D * u).sum(1); pn = np.linalg.norm(P, axis=1)
    m = pn > 0.5
    E = np.linalg.norm(D - P, axis=1)
    out = dict(n=int(len(R)), beta=float(b), err=float(E.mean()), err_pct=np.percentile(E, [25, 50, 75, 90, 99]).tolist(),
               err_share_top10pct=float(np.sort(E)[int(0.9 * len(E)):].sum() / max(E.sum(), 1e-12)),
               ratio_along_over_pred_median=float(np.median(along[m] / pn[m])) if m.any() else None,
               cos_median=float(np.median((D[m] * u[m]).sum(1) / np.maximum(np.linalg.norm(D[m], axis=1), 1e-9))) if m.any() else None,
               err_along=float(np.abs(along - pn).mean()), err_across=float(np.linalg.norm(D - along[:, None] * u, axis=1).mean()))
    if beta is not None:
        out["err_scaled"] = float(np.linalg.norm(D - beta * P, axis=1).mean())
    return out


def main(n):
    d = vr.load(os.environ.get("ND_SPLIT", "dev"))
    model = particleformer.load("pfs", MODEL, use_vel=particleformer.uses_velocity(MODEL))
    trans = PFTransition(model, "pfs")
    out = {}
    for prot in ("mid", "start"):
        per = {}
        for e in range(min(n, len(d["X"]))):
            ep = vr.build(d, e, prot, np.random.default_rng(e))
            if ep is None:
                continue
            per[e] = rollout(trans, ep)
        keys = sorted(per)
        R = np.concatenate([per[k] for k in keys])
        ev = np.concatenate([per[k] for k in keys if k % 2 == 0]); od = np.concatenate([per[k] for k in keys if k % 2 == 1])
        b_ev, b_od = stats(ev)["beta"], stats(od)["beta"]
        cv_err = (np.linalg.norm(od[:, 1:4] - b_ev * od[:, 4:7], axis=1).sum() +
                  np.linalg.norm(ev[:, 1:4] - b_od * ev[:, 4:7], axis=1).sum()) / len(R)
        res = dict(all=stats(R), beta_even=b_ev, beta_odd=b_od, cv_err_scaled=float(cv_err),
                   cv_change=float(cv_err / stats(R)["err"] - 1), by_since={})
        for a, b in BINS:
            m = (R[:, 0] >= a) & (R[:, 0] <= b)
            if m.any():
                res["by_since"][f"{a}-{b}"] = stats(R[m])
        # per-step scaling, re-rolled (cross-validated beta from the other half)
        errs = []
        for e in keys:
            bb = b_od if e % 2 == 0 else b_ev
            ep = vr.build(d, e, prot, np.random.default_rng(e))
            Rs = rollout(trans, ep, scale=bb)
            errs.append(np.linalg.norm(Rs[:, 1:4] - Rs[:, 4:7], axis=1))
        res["step_scaled_err"] = float(np.concatenate(errs).mean())
        res["step_scaled_change"] = float(res["step_scaled_err"] / res["all"]["err"] - 1)
        out["vr_" + prot] = res
        print(prot, json.dumps(res, indent=1), flush=True)
    json.dump(out, open(os.path.join(ROOT, "studies", "results", "nd_shrink" + ("" if os.environ.get("ND_SPLIT", "dev") == "dev" else "_" + os.environ["ND_SPLIT"]) + ".json"), "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10_000)
