"""Re-learn the calibration start value s0 (and gamma) for the new event rule (review 4 Dec 2026).

Since commit 9262396 the SDK calibrates on every re-appearance CLAIM, judged before the sceptical gate
(cal_events="claims"), but s0 = 1.517 and gamma = 0.1 were learned with the old rule (gate-accepted events,
studies/sdk_calib.py). Under the new rule the scale climbs to 3-5 only late in a run, so early regions are too narrow.

Protocol: identical to studies/sdk_calib.py (36 RGBench folds, recorded TAPNext++ output, folds split by parity within
each garment type; s0 and gamma tuned on one half, coverage scored prequentially on the other, then swapped), with the
events the SDK now uses (tracker.obs.claims).
PREDICTION (written before): s0 about 3-4 (rule-C final scales: real median 2.6, real T-shirts 3.7).
PASS RULE (as sdk_calib.py): calibrated median coverage in [0.90, 0.97] and >= 80% of scoring folds >= 0.85, both
directions. Then a truth check on the 10 simulated T-shirts (studies/honesty_variants.py runs, live tracker):
hidden points inside the 95% region vs truth, whole run and per quarter of the run, for the old and new (s0, gamma).
Usage: python studies/sdk_calib_claims.py collect | analyse | simcheck
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies"), os.path.join(ROOT, "studies", "real")]
import numpy as np
import sdk_calib as base

base.CACHE = os.path.join(ROOT, "studies", "results", "sdk_calib_claims")
base.OUT = os.path.join(ROOT, "studies", "results", "sdk_calib_claims.json")
SIMDIR = os.path.join(ROOT, "studies", "results", "sdk_calib_claims_sim")


def cmd_collect():
    import rgbench_io as io
    from build_rgbench import INIT
    from perception.sdk import DeformableTracker, ReplayPointTracker
    os.makedirs(base.CACHE, exist_ok=True)
    for seq in base.sequences():
        fn = os.path.join(base.CACHE, f"{seq}.npz")
        if os.path.exists(fn):
            continue
        meta = json.load(open(os.path.join(base.REAL, f"{seq}_meta.json")))
        video = dict(np.load(os.path.join(base.REAL, f"{seq}_video.npz"))); ep = np.load(os.path.join(base.REAL, f"{seq}_episode.npz"))
        obs = np.load(os.path.join(base.REAL, f"tapnextpp__{seq}__real__start_obs.npz"))
        V, F = io.read_obj(io.mesh_path(meta["garment"]))
        tr = DeformableTracker(V + INIT, F, (meta["f"], meta["f"], meta["cu"], meta["cv"]), np.array(meta["W2C"]),
                               point_tracker=ReplayPointTracker(obs["xy"], obs["vis"]), session=seq, warn_unvalidated=False)
        gpos, gflag = ep["gpos"][0].astype(np.float64), ep["gflag"][0]
        t, nu, Cp = [], [], []
        for k in range(int(meta["frames"])):
            n0 = len(tr.obs.claims) if tr.k >= 0 else 0
            grips = [(tr.frames.to_table(gpos[k, h]) if gflag[k, h] else None, bool(gflag[k, h])) for h in range(2)]
            tr.step(video["rgb"][k], video["depth"][k], grips, mask=video["mask"][k])
            for c in tr.obs.claims[n0:]:
                t.append(np.full(len(c[2]), k)); nu.append(c[2]); Cp.append(c[3])
        np.savez(fn, t=np.concatenate(t) if t else np.zeros(0), nu=np.concatenate(nu) if nu else np.zeros((0, 3)),
                 Cp=np.concatenate(Cp) if Cp else np.zeros((0, 3, 3)))
        print(f"{seq}: {sum(len(x) for x in t)} claims", flush=True)


def cmd_simcheck():
    """Truth check on simulated T-shirts with old and new (s0, gamma): runs studies/honesty_variants.py-style logging
    once per recording (cached), then replays ACI (rule C) offline."""
    import glob, subprocess
    from scipy.stats import chi2
    res = json.load(open(base.OUT))
    new = [(res[k]["s0"], res[k]["gamma"]) for k in ("A_to_B", "B_to_A")]
    s0n = float(np.exp(np.mean([np.log(s) for s, _ in new]))); gn = float(np.median([g for _, g in new]))
    settings = {"old (1.517, 0.1)": (1.517, 0.1), f"new ({s0n:.2f}, {gn})": (s0n, gn)}
    os.makedirs(SIMDIR, exist_ok=True)
    recs = sorted(p for p in glob.glob(os.path.join(ROOT, "bench", "recordings", "Tshirt_*")))
    for p in recs:                                            # one process per recording (RAM), cached
        fn = os.path.join(SIMDIR, os.path.basename(p) + ".npz")
        if not os.path.exists(fn):
            subprocess.run([sys.executable, os.path.abspath(__file__), "simlog", p, fn], check=True)
    Q = chi2.ppf(0.95, 3); R = base.R_OBS ** 2 * np.eye(3)
    out = {}
    for name, (s0, g) in settings.items():
        per = []; quart = [[] for _ in range(4)]
        for p in recs:
            z = np.load(os.path.join(SIMDIR, os.path.basename(p) + ".npz"), allow_pickle=True)
            T = int(z["T"]); et, enu, eCp = z["et"], z["enu"], z["eCp"]
            log_s = np.log(s0); s_at = np.full(T, np.nan); s_at[0] = s0; j = 0
            for t in range(1, T):
                while j < len(et) and et[j] == t:
                    miss = enu[j] @ np.linalg.solve(np.exp(log_s) * eCp[j] + R, enu[j]) > Q
                    log_s += g * (float(miss) - 0.05); j += 1
                s_at[t] = np.exp(log_s)
            ins_t = []
            for t in range(1, T):
                h = z["hid"][t] & np.isfinite(z["cov"][t]).all((1, 2))
                for i in np.flatnonzero(h):
                    e = z["pos"][t, i] - z["gt"][t, i]
                    ins_t.append((t, e @ np.linalg.solve(s_at[t] * z["cov"][t, i], e) <= Q))
            a = np.array(ins_t, float)
            per.append(a[:, 1].mean())
            for qi in range(4):
                sel = (a[:, 0] >= 1 + qi * (T - 1) / 4) & (a[:, 0] < 1 + (qi + 1) * (T - 1) / 4)
                if sel.any():
                    quart[qi].append(a[sel, 1].mean())
        out[name] = dict(truth_cov95_mean=float(np.mean(per)), min=float(np.min(per)), max=float(np.max(per)),
                         by_quarter=[float(np.mean(q)) if q else None for q in quart])
        print(name, json.dumps(out[name]), flush=True)
    res["simcheck"] = out
    json.dump(res, open(base.OUT, "w"), indent=1)


def cmd_simlog(path, fn):
    """One simulated recording, calibration off: positions, raw covariances, hidden flags, truth, rule-C events."""
    from perception.testbench import recording as rec_io
    from perception.sdk import DeformableTracker
    r = rec_io.load(path)
    tr = DeformableTracker(r.V, r.F, r.K, r.W2C, preset="tshirt", session=r.name, warn_unvalidated=False,
                           calibrate=False, capacity=max(3000, r.T + 1))
    s = r.streams; pos, cov, hid = [], [], []; et, enu, eCp = [], [], []
    for k in range(r.T):
        n0 = len(tr.obs.claims) if tr.k >= 0 else 0
        o = tr.step(s["rgb"][k], s["depth"][k], r.grippers(k))
        pos.append(o.positions); cov.append(o.covariance); hid.append(np.isin(o.flags.astype(str), ["predicted", "never_seen"]))
        for c in tr.obs.claims[n0:]:
            et.append(np.full(len(c[2]), k)); enu.append(c[2]); eCp.append(c[3])
    np.savez(fn, T=r.T, pos=np.array(pos), cov=np.array(cov), hid=np.array(hid),
             gt=r.ground_truth["verts"][:, tr.pidx].astype(np.float64),
             et=np.concatenate(et), enu=np.concatenate(enu), eCp=np.concatenate(eCp))
    print(f"{r.name}: logged", flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "collect":
        cmd_collect()
    elif c == "analyse":
        base.cmd_analyse()
    elif c == "simcheck":
        cmd_simcheck()
    elif c == "simlog":
        cmd_simlog(sys.argv[2], sys.argv[3])
