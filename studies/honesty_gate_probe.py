"""Probe: does the gate hide honesty-check misses?

For every re-appearance CLAIM (tracker says visible at t, point not used at t-1), record:
  accepted by the gate?, Mahalanobis d2 vs the calibrated 95% region (s*Cp + R, as tracker._calibrate_update),
  and (simulated recordings) the true error of the forecast mean and of the claim.
Usage: python honesty_probe.py <recording> [--recorded-tracks] -> prints a JSON line.
"""
import json, sys
import numpy as np
from scipy.stats import chi2
from perception.testbench import recording as rec_io
from perception.testbench.runner import make_tracker
from perception.sdk.live import LiveObservations

path = sys.argv[1]; recorded = "--recorded-tracks" in sys.argv
r = rec_io.load(path)
tr, _ = make_tracker(r, None, recorded, False)
Q95 = chi2.ppf(0.95, 3)
ev = []
orig = LiveObservations.__call__


def probe(self, t, ens, trans):
    prev_used = self.last_used.copy()
    raw = self.V[t].astype(bool) & np.isfinite(self.P[t][:, 0])
    v, Zt = orig(self, t, ens, trans)
    raw_prev = (self.V[t-1].astype(bool) & np.isfinite(self.P[t-1][:, 0])) if t > 1 else raw
    cand = np.flatnonzero(raw & ~prev_used) if t > 1 else np.array([], int)
    if len(cand):
        m = ens.mean(0); s = np.exp(tr.cal_log_s); R = tr.cfg.r_obs ** 2 * np.eye(3)
        truth = None
        if r.ground_truth is not None:
            truth = tr.frames.to_filter(r.ground_truth["verts"][t][tr.pidx[tr.state]])
        for i in cand:
            d = ens[:, i] - m[i]; Cp = d.T @ d / (len(ens) - 1)
            nu = self.P[t][i] - m[i]
            e = dict(first=bool(not raw_prev[i]), acc=bool(v[i]), d2=float(nu @ np.linalg.solve(s * Cp + R, nu)),
                     d2_raw=float(nu @ np.linalg.solve(Cp + R, nu)), dist=float(np.linalg.norm(nu)))
            if truth is not None:
                tn = truth[i] - m[i]
                e["d2_truth"] = float(tn @ np.linalg.solve(s * Cp, tn))      # forecast vs truth, no obs noise
                e["claim_err"] = float(np.linalg.norm(self.P[t][i] - truth[i]))  # spacings
            ev.append(e)
    return v, Zt


LiveObservations.__call__ = probe
s = r.streams
for k in range(r.T):
    tr.step(s["rgb"][k], s["depth"][k], r.grippers(k), mask=s["mask"][k] if "mask" in s else None)
h = tr.honesty_report()
acc = np.array([e["acc"] for e in ev]); ins = np.array([e["d2"] <= Q95 for e in ev])
out = dict(name=r.name, claims=len(ev), accepted=int(acc.sum()), rejected=int((~acc).sum()),
           sdk_honesty=h.get("coverage95_calibrated"), sdk_events=h.get("reobservations"),
           inside_among_accepted=float(ins[acc].mean()) if acc.any() else None,
           inside_among_all_claims=float(ins.mean()) if len(ev) else None,
           inside_among_rejected=float(ins[~acc].mean()) if (~acc).any() else None)
if ev and "claim_err" in ev[0]:
    good = np.array([e["claim_err"] < 1.0 for e in ev])            # claim within 1 spacing of the truth = correct claim
    tin = np.array([e["d2_truth"] <= Q95 for e in ev])
    out.update(correct_claims=int(good.sum()), rejected_correct=int((~acc & good).sum()),
               truth_inside_all_claims=float(tin.mean()), truth_inside_accepted=float(tin[acc].mean()) if acc.any() else None,
               truth_inside_rejected=float(tin[~acc].mean()) if (~acc).any() else None,
               honesty_correct_claims_all=float(ins[good].mean()) if good.any() else None)
fst = np.array([e["first"] for e in ev])
out.update(first_claims=int(fst.sum()), first_accepted=int((fst & acc).sum()),
           inside_first_all=float(ins[fst].mean()) if fst.any() else None)
if ev and "claim_err" in ev[0]:
    out.update(first_correct=int((fst & good).sum()), first_correct_rejected=int((fst & good & ~acc).sum()),
               honesty_first_correct=float(ins[fst & good].mean()) if (fst & good).any() else None,
               truth_inside_first=float(tin[fst].mean()) if fst.any() else None)
print("RESULT " + json.dumps(out))
