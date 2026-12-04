"""RL research, own experiment R1 (4 Dec 2026): headroom of LEARNING WHICH TRACKER OBSERVATIONS TO ACCEPT.

The classic RL-for-perception use here would be a policy / contextual bandit that accepts or rejects each real tracker
observation (today: a hand-set "sceptical" gate). Any such learned gate — RL, bandit or supervised — is bounded above by
an ORACLE gate that uses ground truth to accept exactly the correct observations (error < tau = 1 spacing, the
project's "bad observation" threshold). This measures that bound in the full 48-member EnKF.

Configurations (dev 70, both protocols, real TAPNext++ output on patterned cloth, current noise; step4_layers):
  GRF       today's sceptical gate (gate 3 sd, front 0.5)                                 (cached)
  O1        oracle only: no sceptical rules; reject exactly the observations with error >= tau
  O2        sceptical gate + oracle (also reject bad observations the sceptical gate kept)
  SIM       simulated tracker (80% re-identification, small noise)                        (cached; reference)
PREDICTION (written before): O1 and O2 within 1% of GRF on VR-mid (GRF is already within 0.3% of SIM there) and
recover at most half of the VR-start gap (GRF 0.640 vs SIM 0.589): O1/O2 0.61–0.63.
DECISION RULE: if the best oracle is < 3% better than GRF on both protocols, a learned observation gate (RL or
supervised) is not worth building; if >= 5% on either, build a supervised gate first (labels exist) and keep RL
(REINFORCE through the filter, NG-RANSAC style) as the alternative only if the supervised gate misses.

R5 (added 4 Dec, after R4; written before running) — WHICH correct observations carry the oracle's gain?
  O3far   today's gate + rescue the CORRECT observations it rejected that lie > 3 sd from the ensemble (z > 3)
  O3near  today's gate + rescue the CORRECT observations it rejected that lie <= 3 sd (z <= 3)
PREDICTION: O3far captures >= 60% of O1's gain (≥ −4% vs GRF on both protocols); O3near ≤ −2%.
If confirmed: the value is in correct-but-surprising observations, which forecast-based gates cannot identify.
Usage: python -I studies/rl_oracle_gate.py run <vr_mid|vr_start> [O3] | table
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
import step4_layers as S4
from perception.filters import observe

OUT = os.path.join(ROOT, "studies", "results", "rl_oracle_gate.json")
TAU = 1.0

_orig_init, _orig_call = observe.Replay.__init__, observe.Replay.__call__


def _init(self, ep, params=None, D=None, r_obs=0.1):
    _orig_init(self, ep, params, D, r_obs)
    self.oracle_tau = float((params or {}).get("oracle_tau", 0.0))
    self.rescue = (params or {}).get("rescue_good_z")          # [lo, hi]: add back correct rejected claims with lo < z <= hi


def _call(self, t, ens, trans):
    v, Zt = _orig_call(self, t, ens, trans)
    if getattr(self, "rescue", None):
        k = t - self.ep.t0
        P = self.P[k].astype(np.float64); raw = self.V[k].astype(bool) & np.isfinite(P[:, 0])
        m = ens.mean(0); sd = np.sqrt(ens.var(0, ddof=1).mean(-1) + self.r2)
        z = np.linalg.norm(np.nan_to_num(P) - m, axis=1) / sd
        good = np.linalg.norm(np.nan_to_num(P) - self.ep.X[t], axis=1) < TAU
        lo, hi = self.rescue
        add = raw & ~v & good & (z > lo) & (z <= hi)
        v = v | add
        Zt = np.where(add[:, None], P, Zt)
    if getattr(self, "oracle_tau", 0.0) > 0:
        err = np.linalg.norm(np.nan_to_num(Zt, nan=1e9) - self.ep.X[t], axis=1)
        bad = v & (err >= self.oracle_tau)
        v = v & ~bad
        Zt = np.where(v[:, None], Zt, np.nan)
        self.last_oracle_rejected = int(bad.sum())
    return v, Zt


observe.Replay.__init__, observe.Replay.__call__ = _init, _call


def configs(ds):
    grf = S4.configs()[(ds, "TAPNext++ + sceptical")]
    sim = S4.configs()[(ds, "simulated tracker")]
    op = dict(grf.obs_params)
    o1 = dataclasses.replace(grf, name=f"rlgate_o1_{ds}", obs_params={**op, "gate_k": 0.0, "front": 0.0, "oracle_tau": TAU})
    o2 = dataclasses.replace(grf, name=f"rlgate_o2_{ds}", obs_params={**op, "oracle_tau": TAU})
    o3f = dataclasses.replace(grf, name=f"rlgate_o3far_{ds}", obs_params={**op, "rescue_good_z": [3.0, 1e9]})
    o3n = dataclasses.replace(grf, name=f"rlgate_o3near_{ds}", obs_params={**op, "rescue_good_z": [-1.0, 3.0]})
    return dict(GRF=grf, O1=o1, O2=o2, SIM=sim, O3far=o3f, O3near=o3n)


def cmd_run(ds, only=None):
    from perception.harness.runner import run
    from perception.harness import store
    for tag, cfg in configs(ds).items():
        if only and not tag.startswith(only):
            continue
        d = store.run_dir(cfg)
        if not (d / "meta.json").exists():
            rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
        print(f"done {tag} {ds}", flush=True)


def cmd_table():
    from scipy.stats import wilcoxon
    import phase4_pilot as P
    res = {}
    for ds in ("vr_mid", "vr_start"):
        C = configs(ds); R = {}
        for tag, cfg in C.items():
            try:
                a = P.load(cfg)
                if a and a[0] is not None:
                    R[tag] = {r["episode"]: r for r in a[0]}
            except Exception:
                pass
        if "GRF" not in R:
            continue
        b = R["GRF"]; out = {}
        for tag, a in R.items():
            k = sorted(set(a) & set(b))
            x = np.array([a[e]["err_hidden"] for e in k]); y = np.array([b[e]["err_hidden"] for e in k])
            out[tag] = dict(n=len(k), median=float(np.median(x)), change_vs_GRF=float(np.median(x) / np.median(y) - 1),
                            wins=float(np.mean(x < y)), p=float(wilcoxon(x, y).pvalue) if tag != "GRF" else None,
                            obs_share=float(np.mean([a[e].get("replay_obs_share", np.nan) for e in k])) if tag != "SIM" else None)
        res[ds] = out
        print(ds, json.dumps(out))
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    cmd_run(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None) if sys.argv[1] == "run" else cmd_table()
