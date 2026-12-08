"""Duration-shaped calibration (follow-up of sdk_calib_claims.py / sdk_calib_target.py, 4 Dec 2026).

Finding: the widening a hidden point's covariance needs for 95% truth coverage depends on how long it has been hidden
(10.6x at 1 frame -> 0.9x at 32+, about 10.6 * tau^-0.6; 10 simulated T-shirts). One scale per run therefore gives
0.72 coverage early in a run and 0.99 late.
Candidate: covariance of a hidden point = s_t * tau^-beta * C (tau = frames since its observation was last used,
this frame included); s_t adapted online by ACI from re-appearance claims (pre-gate), each claim tested with its own
tau: log s += gamma * (miss - (1 - h)).
Protocol: 10 simulated T-shirts (live TAPNext++), split 5/5 (sorted order parity). Grid (s0, beta, gamma, h) chosen
on one half by mean |coverage - 0.95| over run quarters and duration bins; scored on the other half; swapped.
PASS (written before): on the scoring half, every run quarter and every duration bin with >= 200 hidden point-frames
has truth coverage in [0.90, 0.98], in both directions.
Real check (report only, no truth): 36 RGBench folds (recorded tracks), prequential claim coverage with the chosen
parameters vs the current default.
Usage: python studies/sdk_calib_tau.py collect | simlog | analyse

C4 (8 Dec 2026): with env CAL_HIDDEN_MODEL=tshirt the same protocol runs with the learned hidden-state model ON (SDK
defaults: v2 + resample 0.25 + gates): separate result dirs/files (suffix _hm), and "current" = the shipping claims
defaults (s0 14, beta 0.65, gamma 0.075, target 0.88). Pre-set (written before running): if the current defaults pass
the PASS rule above with the model on in both directions, keep them. Otherwise adopt the retuned constants for
hidden_model on if they pass; if neither passes, adopt them only if their objective is lower on both scoring halves.
The real-fold check (collect) is also run with the model on.
"""
import glob, json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies"), os.path.join(ROOT, "studies", "real")]
import numpy as np
from scipy.stats import chi2

RES = os.path.join(ROOT, "studies", "results")
REALDIR = os.path.join(RES, "sdk_calib_tau_real"); SIMDIR = os.path.join(RES, "sdk_calib_tau_sim")
OUT = os.path.join(RES, "sdk_calib_tau.json")
Q = chi2.ppf(0.95, 3); RO2 = 0.2 ** 2
BINS = ((1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 10 ** 6))
S0 = (1.5, 3.0, 5.0, 7.0, 10.0, 14.0, 20.0); BETA = (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0)
GAM = (0.05, 0.1); H = (0.95, 0.92, 0.90, 0.88)
CURRENT = (1.517, 0.0, 0.1, 0.95)
HM = os.environ.get("CAL_HIDDEN_MODEL") or None
if HM:
    REALDIR += "_hm"; SIMDIR += "_hm"; OUT = OUT[:-5] + "_hm.json"
    CURRENT = (14.0, 0.65, 0.075, 0.88)


def _events(tr, n0):
    out = []
    for c in tr.obs.claims[n0:]:
        out.append((c[2], c[3], c[5]))
    return out


def cmd_collect():
    """Real folds: re-appearance claims with hidden duration (recorded tracks, deterministic)."""
    import sdk_calib as base, rgbench_io as io
    from build_rgbench import INIT
    from perception.sdk import DeformableTracker, ReplayPointTracker
    os.makedirs(REALDIR, exist_ok=True)
    for seq in base.sequences():
        fn = os.path.join(REALDIR, f"{seq}.npz")
        if os.path.exists(fn):
            continue
        meta = json.load(open(os.path.join(base.REAL, f"{seq}_meta.json")))
        video = dict(np.load(os.path.join(base.REAL, f"{seq}_video.npz"))); ep = np.load(os.path.join(base.REAL, f"{seq}_episode.npz"))
        obs = np.load(os.path.join(base.REAL, f"tapnextpp__{seq}__real__start_obs.npz"))
        V, F = io.read_obj(io.mesh_path(meta["garment"]))
        tr = DeformableTracker(V + INIT, F, (meta["f"], meta["f"], meta["cu"], meta["cv"]), np.array(meta["W2C"]),
                               point_tracker=ReplayPointTracker(obs["xy"], obs["vis"]), session=seq, warn_unvalidated=False, hidden_model=HM)
        gpos, gflag = ep["gpos"][0].astype(np.float64), ep["gflag"][0]
        t, nu, Cp, tau = [], [], [], []
        for k in range(int(meta["frames"])):
            n0 = len(tr.obs.claims) if tr.k >= 0 else 0
            grips = [(tr.frames.to_table(gpos[k, h]) if gflag[k, h] else None, bool(gflag[k, h])) for h in range(2)]
            tr.step(video["rgb"][k], video["depth"][k], grips, mask=video["mask"][k])
            for a, b, c in _events(tr, n0):
                t.append(np.full(len(a), k)); nu.append(a); Cp.append(b); tau.append(c)
        cat = lambda x, sh: np.concatenate(x) if x else np.zeros(sh)
        np.savez(fn, t=cat(t, 0), nu=cat(nu, (0, 3)), Cp=cat(Cp, (0, 3, 3)), tau=cat(tau, 0))
        print(f"{seq}: {sum(len(x) for x in t)} claims", flush=True)


def cmd_simlog():
    os.makedirs(SIMDIR, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(ROOT, "bench", "recordings", "Tshirt_*"))):
        fn = os.path.join(SIMDIR, os.path.basename(p) + ".npz")
        if not os.path.exists(fn):                                     # one process per recording (RAM)
            subprocess.run([sys.executable, os.path.abspath(__file__), "simlog1", p, fn], check=True)


def cmd_simlog1(path, fn):
    """One simulated recording, calibration off: positions, raw covariance, hidden flags and durations, truth, claims."""
    from perception.testbench import recording as rec_io
    from perception.sdk import DeformableTracker
    r = rec_io.load(path)
    tr = DeformableTracker(r.V, r.F, r.K, r.W2C, preset="tshirt", session=r.name, warn_unvalidated=False, hidden_model=HM,
                           calibrate=False, capacity=max(3000, r.T + 1))
    s = r.streams; pos, cov, hid, tauo = [], [], [], []; et, enu, eCp, etau = [], [], [], []
    for k in range(r.T):
        n0 = len(tr.obs.claims) if tr.k >= 0 else 0
        o = tr.step(s["rgb"][k], s["depth"][k], r.grippers(k))
        pos.append(o.positions); cov.append(o.covariance); hid.append(np.isin(o.flags.astype(str), ["predicted", "never_seen"]))
        ta = np.zeros(len(tr.pidx), int)
        if k > 0:
            ta[tr.state] = tr.obs.hidden_for
        tauo.append(ta)
        for a, b, c in _events(tr, n0):
            et.append(np.full(len(a), k)); enu.append(a); eCp.append(b); etau.append(c)
    np.savez(fn, T=r.T, pos=np.array(pos), cov=np.array(cov), hid=np.array(hid), tau=np.array(tauo),
             gt=r.ground_truth["verts"][:, tr.pidx].astype(np.float64),
             et=np.concatenate(et), enu=np.concatenate(enu), eCp=np.concatenate(eCp), etau=np.concatenate(etau))
    print(f"{r.name}: logged", flush=True)


# ------------------------------------------------------------------------------------------------------------ analysis
def _prep_events(et, enu, eCp):
    """Per event: eigen-decomposition of Cp so d2(scale) is cheap: nu^T (a Cp + R)^-1 nu = sum w_k^2 / (a l_k + R)."""
    l, U = np.linalg.eigh(eCp)
    w2 = np.einsum("nij,ni->nj", U, enu) ** 2
    return dict(t=np.asarray(et, int), l=np.clip(l, 0, None), w2=w2)


def replay(ev, tau_ev, T, s0, beta, g, h):
    """Prequential ACI; returns the scale per frame (events of frame t update s before frame t is output) and hits."""
    log_s = np.log(s0); s_at = np.full(T, s0); hits = []; j = 0; n = len(ev["t"])
    f = tau_ev.astype(float) ** (-beta)
    for t in range(1, T):
        while j < n and ev["t"][j] == t:
            a = np.exp(log_s) * f[j]
            miss = (ev["w2"][j] / (a * ev["l"][j] + RO2)).sum() > Q
            hits.append(not miss); log_s += g * (float(miss) - (1 - h)); j += 1
        s_at[t] = np.exp(log_s)
    return s_at, np.array(hits, bool)


def load_sim():
    D = {}
    for f in sorted(glob.glob(os.path.join(SIMDIR, "*.npz"))):
        z = np.load(f); T = int(z["T"]); cov = z["cov"]; err = z["pos"] - z["gt"]
        tt, tau, m = [], [], []
        for t in range(1, T):
            i = np.flatnonzero(z["hid"][t] & np.isfinite(cov[t]).all((1, 2)))
            m.append(np.einsum("ni,ni->n", err[t, i], np.linalg.solve(cov[t, i], err[t, i][..., None])[..., 0]))
            tt.append(np.full(len(i), t)); tau.append(z["tau"][t, i])
        D[os.path.basename(f)[:-4]] = dict(T=T, t=np.concatenate(tt), tau=np.maximum(np.concatenate(tau), 1),
                                           m=np.concatenate(m), ev=_prep_events(z["et"], z["enu"], z["eCp"]),
                                           etau=np.maximum(z["etau"], 1))
    return D


def sim_score(D, names, prm):
    s0, beta, g, h = prm
    qs = [[] for _ in range(4)]; bs = [[] for _ in BINS]; whole = []; hon = []
    for n in names:
        d = D[n]
        s_at, hits = replay(d["ev"], d["etau"], d["T"], s0, beta, g, h)
        inside = d["m"] / (s_at[d["t"]] * d["tau"] ** (-beta)) <= Q
        whole.append(inside); hon.append(hits)
        T = d["T"]
        for qi in range(4):
            sel = (d["t"] >= 1 + qi * (T - 1) / 4) & (d["t"] < 1 + (qi + 1) * (T - 1) / 4)
            qs[qi].append(inside[sel])
        for bi, (lo, hi) in enumerate(BINS):
            bs[bi].append(inside[(d["tau"] >= lo) & (d["tau"] < hi)])
    q = [float(np.concatenate(x).mean()) for x in qs]
    b = [(float(np.concatenate(x).mean()) if len(np.concatenate(x)) else None, int(len(np.concatenate(x)))) for x in bs]
    vals = q + [v for v, c in b if c >= 200]
    return dict(quarters=q, bins=b, whole=float(np.concatenate(whole).mean()),
                honesty=float(np.concatenate(hon).mean()), obj=float(np.mean(np.abs(np.array(vals) - 0.95))),
                passes=bool(all(0.90 <= v <= 0.98 for v in vals)))


def cmd_analyse():
    D = load_sim(); names = sorted(D); A, B = names[0::2], names[1::2]
    grid = [(s0, be, g, h) for s0 in S0 for be in BETA for g in GAM for h in H]
    res = dict(n_sim=len(names), A=A, B=B, grid=dict(s0=S0, beta=BETA, gamma=GAM, target=H))
    chosen = []
    for tune, sc, tag in ((A, B, "A_to_B"), (B, A, "B_to_A")):
        best = min(grid, key=lambda p: sim_score(D, tune, p)["obj"])
        r = sim_score(D, sc, best); r["params"] = dict(s0=best[0], beta=best[1], gamma=best[2], target=best[3])
        r["current"] = sim_score(D, sc, CURRENT)
        res[tag] = r; chosen.append(best)
        print(tag, json.dumps(r), flush=True)
    final = (float(np.exp(np.mean([np.log(c[0]) for c in chosen]))), float(np.mean([c[1] for c in chosen])),
             float(np.median([c[2] for c in chosen])), float(np.mean([c[3] for c in chosen])))
    res["final_params"] = dict(s0=final[0], beta=final[1], gamma=final[2], target=final[3])
    res["final_all_sim"] = sim_score(D, names, final); res["current_all_sim"] = sim_score(D, names, CURRENT)
    print("final", json.dumps(res["final_params"]), json.dumps(res["final_all_sim"]), flush=True)
    # real folds: prequential claim coverage (honesty) per fold, chosen vs current
    real = {}
    for f in sorted(glob.glob(os.path.join(REALDIR, "*.npz"))):
        z = np.load(f)
        if len(z["t"]) < 5:
            continue
        o = np.argsort(z["t"], kind="stable"); ev = _prep_events(z["t"][o], z["nu"][o], z["Cp"][o])
        T = int(z["t"].max()) + 1
        real[os.path.basename(f)[:-4]] = {k: float(replay(ev, np.maximum(z["tau"][o], 1), T, *p)[1].mean())
                                          for k, p in (("chosen", final), ("current", CURRENT))}
    for k in ("chosen", "current"):
        v = np.array([x[k] for x in real.values()])
        res[f"real_{k}"] = dict(median=float(np.median(v)), share_ge_085=float((v >= 0.85).mean()), min=float(v.min()))
        print("real", k, json.dumps(res[f"real_{k}"]), flush=True)
    res["real_per_fold"] = real
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "collect":
        cmd_collect()
    elif c == "simlog":
        cmd_simlog()
    elif c == "simlog1":
        cmd_simlog1(sys.argv[2], sys.argv[3])
    elif c == "analyse":
        cmd_analyse()
