"""RL research R4 (4 Dec 2026): what does each gate ACTUALLY accept during its own run?

R2/R3 classifiers were judged offline on observations logged under today's gate (GRF). Hypothesis (distribution
shift): under a learned gate the filter state changes (spread, distances), so the gate behaves differently in its own
run than offline. Measured here on fold 0 (14 dev garments), both protocols, for GRF, hard, soft2, cs3: per tracker
claim, used or not, correct or not (within 1 spacing of truth), re-found after hiding, the gate statistic z and the
ensemble spread at that moment.
PREDICTION (written before): under the learned gates the in-run ensemble spread is larger than under GRF (median sd
+10% or more), and the in-run share of wrong observations used is higher than offline (by >= 1 point of claims).
If both hold, distribution shift is confirmed and DAgger-style retraining is the next step; if not, the failure comes
from something else (e.g. a few very damaging acceptances), to be found before any RL.
Usage: python -I studies/rl_gate_inrun.py <vr_mid|vr_start> | table
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
import rl_learned_gate as G            # installs the learned-gate Replay patch
from perception.filters import observe

OUT = os.path.join(ROOT, "studies", "results", "rl_gate_inrun.json")
LOG = []
_patched = observe.Replay.__call__


def _logged(self, t, ens, trans):
    out = _patched(self, t, ens, trans)
    v = out[0]
    k = t - self.ep.t0
    P = self.P[k].astype(np.float64); raw = self.V[k].astype(bool) & np.isfinite(P[:, 0])
    err = np.linalg.norm(np.nan_to_num(P) - self.ep.X[t], axis=1)
    m = ens.mean(0); sd = np.sqrt(ens.var(0, ddof=1).mean(-1))
    z = np.linalg.norm(np.nan_to_num(P) - m, axis=1) / np.sqrt(sd ** 2 + self.r2)
    reap = raw & ~getattr(self, "_l_prev", np.zeros_like(raw)); self._l_prev = raw.copy()
    idx = np.flatnonzero(raw)
    LOG.append(np.c_[v[idx], err[idx] < 1.0, reap[idx], z[idx], sd[idx], err[idx]])
    return out


observe.Replay.__call__ = _logged


def configs(ds):
    f0 = G.folds()[0]
    grf = dataclasses.replace(G.base(ds), name=f"rlgate_inrun_grf_{ds}", episodes=f0)
    out = {"GRF": grf}
    for v in ("", "soft2", "cs3"):
        c = G.gate_configs(ds, v)[0]
        out[v or "hard"] = dataclasses.replace(c, name=c.name + "_inrun")
    return out


def cmd_run(ds):
    from perception.harness.runner import run
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for tag, cfg in configs(ds).items():
        key = f"{ds}_{tag}"
        if key in res:
            continue
        LOG.clear()
        rows, _ = run(cfg)[:2]
        L = np.concatenate(LOG); used, good, reap, z, sd, err = L[:, 0] > 0, L[:, 1] > 0, L[:, 2] > 0, L[:, 3], L[:, 4], L[:, 5]
        res[key] = dict(hidden_median=float(np.median([r["err_hidden"] for r in rows])), claims=int(len(L)),
                        used_share=float(used.mean()), precision=float(good[used].mean()),
                        wrong_used_of_claims=float((used & ~good).mean()), good_dropped_of_claims=float((~used & good).mean()),
                        refound_correct_used=float(used[reap & good].mean()) if (reap & good).any() else None,
                        median_sd=float(np.median(sd)), median_z=float(np.median(z)),
                        wrong_used_mean_err=float(err[used & ~good].mean()) if (used & ~good).any() else None)
        json.dump(res, open(OUT, "w"), indent=1)
        print(key, json.dumps(res[key]), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "table":
        for k, v in json.load(open(OUT)).items():
            print(k, json.dumps(v))
    else:
        cmd_run(sys.argv[1])
