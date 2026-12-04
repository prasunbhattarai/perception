"""SDK fix 1 (4 Dec 2026): the SDK's uncertainty is OVERCONFIDENT on real cloth (95% region held a median 78% of
re-appearing points over 31 RGBench folds). Fix candidate: ONLINE adaptive conformal inference (ACI; Gibbs & Candes
2021; this project's Phase 1 method, perception/calibration.py), driven only by re-observations (no ground truth):
each time a hidden point reappears, its innovation nu (tracker report minus the filter's prior prediction) is tested
against the 95% region of s * Cp + r_obs^2 I; log s += gamma * (miss - 0.05) per event.

Data: all 36 RGBench folds, SDK "tshirt" preset with the RECORDED TAPNext++ output (deterministic), events collected
in time order (collect step, cached per fold -> resumable).
Honest protocol: folds split by parity within each garment type (A = even, B = odd positions). gamma and the starting
scale s0 are chosen on A only; coverage is scored on B, PREQUENTIALLY (each event is scored with the scale BEFORE it
updates it), so no event is scored by a scale that already learned from it. Then the roles are swapped (B tunes,
A scores) as a second check.
PREDICTION (written before): raw coverage on B ≈ 0.78; calibrated median 0.90–0.95; s0 (95% scale) ≈ 2–5.
PASS RULE: calibrated median coverage95 over the scoring half within [0.90, 0.97] AND >= 80% of its folds >= 0.85,
in both directions (A->B and B->A) -> make online calibration the SDK default.
Usage: python -I studies/sdk_calib.py collect | analyse
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies", "real")]
import numpy as np
from scipy.stats import chi2

REAL = os.path.join(ROOT, "studies", "results", "real")
CACHE = os.path.join(ROOT, "studies", "results", "sdk_calib")
OUT = os.path.join(ROOT, "studies", "results", "sdk_calib.json")
Q95 = chi2.ppf(0.95, 3)
R_OBS = 0.2
GAMMAS = (0.005, 0.01, 0.02, 0.05, 0.1)


def sequences():
    return sorted(f[:-10] for f in os.listdir(REAL) if f.endswith("_meta.json"))


def garment(seq):
    return seq.split("_fold_")[0]


def cmd_collect():
    import rgbench_io as io
    from build_rgbench import INIT
    from perception.sdk import DeformableTracker, ReplayPointTracker
    os.makedirs(CACHE, exist_ok=True)
    for seq in sequences():
        fn = os.path.join(CACHE, f"{seq}.npz")
        if os.path.exists(fn):
            continue
        meta = json.load(open(os.path.join(REAL, f"{seq}_meta.json")))
        video = dict(np.load(os.path.join(REAL, f"{seq}_video.npz"))); ep = np.load(os.path.join(REAL, f"{seq}_episode.npz"))
        obs = np.load(os.path.join(REAL, f"tapnextpp__{seq}__real__start_obs.npz"))
        V, F = io.read_obj(io.mesh_path(meta["garment"]))
        tr = DeformableTracker(V + INIT, F, (meta["f"], meta["f"], meta["cu"], meta["cv"]), np.array(meta["W2C"]),
                               point_tracker=ReplayPointTracker(obs["xy"], obs["vis"]), session=seq, warn_unvalidated=False)
        gpos, gflag = ep["gpos"][0].astype(np.float64), ep["gflag"][0]
        for k in range(int(meta["frames"])):
            grips = [(tr.frames.to_table(gpos[k, h]) if gflag[k, h] else None, bool(gflag[k, h])) for h in range(2)]
            tr.step(video["rgb"][k], video["depth"][k], grips, mask=video["mask"][k])
        re = tr.rec.re
        if re["t"]:
            np.savez(fn, t=np.concatenate(re["t"]), nu=np.concatenate(re["nu"]), Cp=np.concatenate(re["Cp"]),
                     tau=np.concatenate(re["tau"]))
        else:
            np.savez(fn, t=np.zeros(0), nu=np.zeros((0, 3)), Cp=np.zeros((0, 3, 3)), tau=np.zeros(0))
        print(f"{seq}: {len(np.concatenate(re['t'])) if re['t'] else 0} re-observations", flush=True)


def d2(nu, Cp, s):
    S = s * Cp + R_OBS ** 2 * np.eye(3)[None]
    return np.einsum("ni,nij,nj->n", nu, np.linalg.inv(S), nu)


def run_fold(ev, gamma, log_s0):
    """Prequential ACI over one fold's events (time order). Returns per-event hit flags and the final scale."""
    o = np.argsort(ev["t"], kind="stable")
    nu, Cp = ev["nu"][o], ev["Cp"][o]
    log_s = log_s0; hits = []
    for j in range(len(nu)):
        miss = d2(nu[j:j + 1], Cp[j:j + 1], np.exp(log_s))[0] > Q95
        hits.append(not miss)
        log_s += gamma * (float(miss) - 0.05)
    return np.array(hits, bool), float(np.exp(log_s))


def required_scale(evs):
    """Smallest s with 95% of the pooled events inside (offline, used only to pick s0 on the tuning half)."""
    lo, hi = 0.01, 1e4
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        cov = np.mean(np.concatenate([d2(e["nu"], e["Cp"], mid) <= Q95 for e in evs]))
        lo, hi = (mid, hi) if cov < 0.95 else (lo, mid)
    return hi


def cmd_analyse():
    seqs = [s for s in sequences() if os.path.exists(os.path.join(CACHE, f"{s}.npz"))]
    EV = {s: dict(np.load(os.path.join(CACHE, f"{s}.npz"))) for s in seqs}
    EV = {s: e for s, e in EV.items() if len(e["t"]) >= 5}
    by_g = {}
    for s in sorted(EV):
        by_g.setdefault(garment(s), []).append(s)
    A = [s for g in by_g.values() for i, s in enumerate(g) if i % 2 == 0]
    B = [s for g in by_g.values() for i, s in enumerate(g) if i % 2 == 1]
    res = dict(folds=len(EV), split=dict(A=A, B=B))
    for tune, score, tag in ((A, B, "A_to_B"), (B, A, "B_to_A")):
        s0 = required_scale([EV[s] for s in tune])
        best = None
        for g in GAMMAS:                                       # choose gamma on the tuning half (prequential error)
            cov = [run_fold(EV[s], g, np.log(s0))[0].mean() for s in tune]
            err = abs(np.median(cov) - 0.95) + np.mean(np.abs(np.array(cov) - 0.95))
            best = (err, g) if best is None or err < best[0] else best
        g = best[1]
        raw = {s: float((d2(EV[s]["nu"], EV[s]["Cp"], 1.0) <= Q95).mean()) for s in score}
        cal = {s: float(run_fold(EV[s], g, np.log(s0))[0].mean()) for s in score}
        fixed = {s: float((d2(EV[s]["nu"], EV[s]["Cp"], s0) <= Q95).mean()) for s in score}   # s0 only, no online update
        rc, cc, fc = np.array(list(raw.values())), np.array(list(cal.values())), np.array(list(fixed.values()))
        res[tag] = dict(s0=float(s0), sd_inflation=float(np.sqrt(s0)), gamma=g,
                        raw_median=float(np.median(rc)), raw_share_ge_085=float((rc >= 0.85).mean()),
                        calibrated_median=float(np.median(cc)), calibrated_share_ge_085=float((cc >= 0.85).mean()),
                        calibrated_min=float(cc.min()), fixed_scale_median=float(np.median(fc)),
                        fixed_scale_share_ge_085=float((fc >= 0.85).mean()),
                        passes=bool(0.90 <= np.median(cc) <= 0.97 and (cc >= 0.85).mean() >= 0.80),
                        per_fold=dict(raw=raw, calibrated=cal))
        print(tag, json.dumps({k: v for k, v in res[tag].items() if k != "per_fold"}), flush=True)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    {"collect": cmd_collect, "analyse": cmd_analyse}[sys.argv[1]]()
