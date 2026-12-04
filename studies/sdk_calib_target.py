"""Calibration start value s0 AND ACI target, tuned against TRUTH on simulated T-shirts (follow-up of sdk_calib_claims.py).

Finding (sdk_calib_claims.json "simcheck"): with pre-gate claims as events, hidden-point truth coverage drifts from too
narrow early (0.72 in the first quarter of a run, s0 = 1.52) to too wide late (0.99), and s0 = 6.6 (learned on real
folds) is too wide everywhere (0.99). Claims include tracker identity errors, which always count as misses, so steering
the claim hit rate to 0.95 over-inflates. Fix candidate: steer it to a lower target h (log s += gamma * (miss - (1 - h))).
Protocol: 10 simulated T-shirts (live TAPNext++, cached by sdk_calib_claims.py simcheck), split 5/5 by sorted order
parity; grid (s0, h, gamma) chosen on one half by the mean |coverage - 0.95| over run quarters, scored on the other;
then swapped. PASS: every quarter's mean truth coverage in [0.90, 0.98] on the scoring half, both directions.
Usage: python studies/sdk_calib_target.py
"""
import glob, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import chi2

SIMDIR = os.path.join(ROOT, "studies", "results", "sdk_calib_claims_sim")
OUT = os.path.join(ROOT, "studies", "results", "sdk_calib_target.json")
Q = chi2.ppf(0.95, 3); R = 0.2 ** 2 * np.eye(3)
S0 = (1.5, 2.0, 3.0, 4.0, 5.0, 6.6); H = (0.95, 0.93, 0.92, 0.90, 0.88, 0.85); G = (0.05, 0.1, 0.2)

data = {}
for f in sorted(glob.glob(os.path.join(SIMDIR, "*.npz"))):
    z = np.load(f)
    T = int(z["T"]); hid = z["hid"]; cov = z["cov"]; err = z["pos"] - z["gt"]
    items = []                                                       # (t, e^T C^-1 e) for hidden points, raw cov
    for t in range(1, T):
        for i in np.flatnonzero(hid[t] & np.isfinite(cov[t]).all((1, 2))):
            items.append((t, float(err[t, i] @ np.linalg.solve(cov[t, i], err[t, i]))))
    data[os.path.basename(f)[:-4]] = dict(T=T, it=np.array(items), et=z["et"], enu=z["enu"], eCp=z["eCp"])


def replay(d, s0, h, g):
    """Scale per frame (events of frame t update s before frame t is output, as the SDK); returns quarter coverages,
    whole-run coverage and claim hit rate (the honesty value)."""
    log_s = np.log(s0); s_at = np.full(d["T"], s0, float); j = 0; et, enu, eCp = d["et"], d["enu"], d["eCp"]; hits = []
    for t in range(1, d["T"]):
        while j < len(et) and et[j] == t:
            miss = enu[j] @ np.linalg.solve(np.exp(log_s) * eCp[j] + R, enu[j]) > Q
            hits.append(not miss); log_s += g * (float(miss) - (1 - h)); j += 1
        s_at[t] = np.exp(log_s)
    t, m = d["it"][:, 0].astype(int), d["it"][:, 1]
    inside = m / s_at[t] <= Q                                        # e^T (s C)^-1 e = m / s
    T = d["T"]; qs = []
    for qi in range(4):
        sel = (t >= 1 + qi * (T - 1) / 4) & (t < 1 + (qi + 1) * (T - 1) / 4)
        qs.append(inside[sel].mean() if sel.any() else np.nan)
    return np.array(qs), inside.mean(), float(np.mean(hits)) if hits else np.nan


def score(names, s0, h, g):
    R_ = [replay(data[n], s0, h, g) for n in names]
    q = np.nanmean([r[0] for r in R_], axis=0)
    return dict(quarters=q.tolist(), whole=float(np.mean([r[1] for r in R_])), honesty=float(np.nanmean([r[2] for r in R_])),
                obj=float(np.mean(np.abs(q - 0.95))))


names = sorted(data); A, B = names[0::2], names[1::2]
res = dict(n=len(names), A=A, B=B)
for tune, sc, tag in ((A, B, "A_to_B"), (B, A, "B_to_A")):
    best = min(((score(tune, s0, h, g)["obj"], s0, h, g) for s0 in S0 for h in H for g in G))
    _, s0, h, g = best
    r = score(sc, s0, h, g)
    r.update(s0=s0, target=h, gamma=g, current=score(sc, 1.517, 0.95, 0.1),
             passes=bool(all(0.90 <= x <= 0.98 for x in r["quarters"])))
    res[tag] = r
    print(tag, json.dumps(r), flush=True)
allr = {f"{s0},{h},{g}": score(names, s0, h, g) for s0 in S0 for h in H for g in G}
res["all_top5"] = sorted(allr.items(), key=lambda kv: kv[1]["obj"])[:5]
for k, v in res["all_top5"]:
    print("all", k, json.dumps(v))
json.dump(res, open(OUT, "w"), indent=1)
