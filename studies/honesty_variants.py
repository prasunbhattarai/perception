"""Which re-appearance events should drive the honesty check and the online calibration (ACI)?

Review finding (reports/System review 2026-12-04.md, 3.1): today both use only re-appearances the 3-sd gate ACCEPTED,
which hides most misses. Calibration changes only the reported covariance, not the positions, so one SDK run per
recording (calibrate=False) is enough: every re-appearance claim is logged with its forecast, and ACI is replayed
offline for each event rule:
  A  accepted re-appearances (current SDK: accepted now, not used last frame)
  B  first claims: the tracker reports the point now but not last frame, and it was not used last frame (gate ignored)
  C  A or B
Scores: the honesty value each rule reports (prequential, as the SDK), the final scale, and on simulated recordings the
coverage of ALL hidden points' calibrated 95% regions against the truth (target 0.95).
Usage: python studies/honesty_variants.py <recording> [--recorded-tracks]  -> one JSON line (RESULT ...)
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scipy.stats import chi2
from perception.testbench import recording as rec_io
from perception.sdk import DeformableTracker, ReplayPointTracker
from perception.sdk.live import LiveObservations
from perception.sdk.tracker import CAL_S0, CAL_GAMMA

Q95 = chi2.ppf(0.95, 3)
path = sys.argv[1]; recorded = "--recorded-tracks" in sys.argv
r = rec_io.load(path)
pt = ReplayPointTracker(r.tracks["xy"], r.tracks["vis"]) if recorded else None
preset = "tshirt" if r.meta.get("object_type") == "tshirt" else "generic"
tr = DeformableTracker(r.V, r.F, r.K, r.W2C, preset=preset, point_tracker=pt, session=r.name, warn_unvalidated=False,
                       calibrate=False, capacity=max(3000, r.T + 1))
ev = []                                       # (t, rule mask bits, nu, Cp)
orig = LiveObservations.__call__


def probe(self, t, ens, trans):
    prev_used = self.last_used.copy()
    raw = self.V[t].astype(bool) & np.isfinite(self.P[t][:, 0])
    raw_prev = self.V[t - 1].astype(bool) & np.isfinite(self.P[t - 1][:, 0])
    v, Zt = orig(self, t, ens, trans)
    if t > 1:
        A = v & ~prev_used
        B = raw & ~raw_prev & ~prev_used
        m = ens.mean(0)
        for i in np.flatnonzero(A | B):
            d = ens[:, i] - m[i]
            ev.append((t, bool(A[i]), bool(B[i]), self.P[t][i] - m[i], d.T @ d / (len(ens) - 1)))
    return v, Zt


LiveObservations.__call__ = probe
s = r.streams
pos, covs, hid = [], [], []
for k in range(r.T):
    o = tr.step(s["rgb"][k], s["depth"][k], r.grippers(k), mask=s["mask"][k] if "mask" in s else None)
    pos.append(o.positions.copy()); covs.append(o.covariance.copy())
    hid.append(np.isin(o.flags.astype(str), ["predicted", "never_seen"]))
R = tr.cfg.r_obs ** 2 * np.eye(3)
gt = r.ground_truth["verts"][:, tr.pidx].astype(np.float64) if r.ground_truth is not None else None
out = dict(name=r.name, object_type=r.meta.get("object_type"), frames=r.T)
for rule in ("A", "B", "C"):
    log_s = np.log(CAL_S0); hits = []; s_at = np.full(r.T, np.nan); s_at[0] = np.exp(log_s)
    j = 0
    for t in range(1, r.T):                    # SDK order: events of frame t update s, then frame t is output with it
        while j < len(ev) and ev[j][0] == t:
            _, a, b, nu, Cp = ev[j]; j += 1
            if not {"A": a, "B": b, "C": a or b}[rule]:
                continue
            hit = bool(nu @ np.linalg.solve(np.exp(log_s) * Cp + R, nu) <= Q95)
            hits.append(hit); log_s += CAL_GAMMA * (float(not hit) - 0.05)
        s_at[t] = np.exp(log_s)
    res = dict(events=len(hits), honesty=float(np.mean(hits)) if hits else None, final_scale=float(np.exp(log_s)),
               median_scale=float(np.nanmedian(s_at)))
    if gt is not None:                         # hidden points (SDK flags, as the batch report) vs truth, scale s_t
        ins = []
        for t in range(1, r.T):
            for i in np.flatnonzero(hid[t] & np.isfinite(covs[t]).all((1, 2))):
                e = pos[t][i] - gt[t, i]
                ins.append(bool(e @ np.linalg.solve(s_at[t] * covs[t][i], e) <= Q95))
        res["truth_cov95"] = float(np.mean(ins)) if ins else None; res["truth_n"] = len(ins)
    out[rule] = res
print("RESULT " + json.dumps(out))
