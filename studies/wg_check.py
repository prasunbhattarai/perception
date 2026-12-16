"""Whole-garment tracking GO-CHECK (13 Dec 2026; next step after reports/NEDO assessment 2026-12-13.md section 13).

Question: if the filter tracked ALL 225 particles (not only those visible at t0) and picked up cloth that becomes
visible later, how much would the WHOLE-GARMENT error drop? (Official test fact: 51% of particles are hidden at t0,
75% of those become visible later, 18% of their particle-frames are visible; today those observations are discarded.)

Setting = realistic (E2): hand tracker v1 + hand-noise models (acc_A1offN + pfvr_officialN), v2 + gates, TAPNext++ +
sceptical, start protocol, official_val20 (14 videos with replays + estimated hands). Completion = LBS (E2 winner),
scored on every mesh vertex, moving frames.

Arms
  BASE      today's system (Q = t0-visible particles): the E2 validation run (studies/results/e2_completion/official_val20).
  WGOPT     Q = all 225. t0-visible particles: real TAPNext++ replay (unchanged). Others: SIMULATED tracker, truth +
            0.1 sp noise whenever truly visible, from their first appearance on (perfect re-identification: optimistic).
  WGBIRTH   as WGOPT, but a late particle is observed only from its first appearance until its first occlusion, then
            lost for good (a tracker that never re-finds points: pessimistic for the late half).
  Both start every particle from the (noisy) true t0 state, as today's system does for its tracked particles.
  WGREAL    (added 13 Dec, after the GO, before its run) Q = all 225, ALL observations from REAL TAPNext++ tracks with a
            query at each particle's first appearance (studies/wg_tracks.py), sceptical gate as usual; current models.
            Same rule as WGBIRTH: <= 0.90 x BASE, p < 0.05, start-tracked particles not > 3% worse.
  WGREALT   (added 13 Dec, before its run) WGREAL with the hidden-state model retrained on whole-garment data
            (studies/wg_train.py, acc_A1offN_wg.pt). Adopted over WGREAL only if val whole-surface <= 0.97 x WGREAL,
            paired p < 0.05. The chosen arm is then run ONCE on the official test (`test`).
  WGFPA/B/C (added 14 Dec, before their runs) as WGREALT, but late queries are FILTER-PLACED (studies/wg_fp.py):
            no true pixels; three pre-set birth rules A/B/C. The lowest val whole-surface rule is chosen; GO rule as
            WGREAL (<= 0.90 x BASE, p < 0.05, start-tracked not > 3% worse). The chosen rule is run ONCE on the
            official test (`test_fp`) whatever the verdict.
  WGFPL3/5/7 (added 14 Dec, before their runs) as WGFPA, births from the learned detector (studies/wg_birth.py) at
            threshold 0.3/0.5/0.7. The best one is adopted over rule A only at <= 0.97 x WGFPA val, p < 0.05; if
            adopted it is opened ONCE on the official test (`test_fpl`).
  WGFPAS1   (added 15 Dec, before its run) rule A births with the query snapped to the visible-surface pixel nearest
            in 3-D to the estimate (studies/wg_snap.py S1, chosen by val query error). Adopted over WGFPA only at
            <= 0.97 x val, p < 0.05; then opened ONCE on the official test (`test_fps`).
  WGFPOT/OW/OP/OTP (added 15 Dec) DIAGNOSTIC ORACLE ABLATION, val only, never tested: rule A with one truth
            ingredient (OT true birth timing, OW true query pixel, OP true who-filter, OTP true who+timing). Each
            arm's share of the WGFPA -> WGREALT gap is reported; no adoption.
  WGFPAN    (added 16 Dec, before its run) rule A tracks; late observations keep only their surface-normal component
            (tangential part -> ensemble mean). Adopted over WGFPA only at <= 0.97 x val, p < 0.05; then opened ONCE
            on the official test (`test_fpn`).
  WGFPAG2/WGFPAGI (added 16 Dec, before their runs) rule A with the hidden-model jump gate GATE_GAP 2.0 / off
            (was 1.0, tuned on the old start-visible metric). Judged by studies/wg_official_score.py on the OFFICIAL
            grip-interval frame rule: adopted over WGFPA only at <= 0.97 x val whole-garment, paired p < 0.05.
            Result 16 Dec: both +0.0% / +0.1% -> not adopted.
  WGFPAMED  (added 16 Dec, before its run) rule A; reported point estimate = per-particle geometric median of the
            ensemble instead of the mean (filter unchanged). Same bar as WGFPAG2.
  WGFPAST / WGFPAAC (added 16 Dec, before their runs) rule A with hidden-hypothesis persistence: members keep their
            hypothesis with prob 0.9 (ST) / draw from evidence accumulated over frames with forgetting 0.9 (AC).
            Same bar as WGFPAG2 (official rule, <= 0.97 x WGFPA val, p < 0.05). Result 16 Dec: +0.8% / +1.8%, not adopted.
  WGFPAZ    (added 16 Dec, before its run) rule A births + owner check on the filter's estimated mesh (studies/wg_fp.py
            owner_births): births on already-tracked cloth dropped, others relabelled to the top particle. Same bar.

PRE-SET RULE (written before any run):
  GO (build the real whole-garment tracker) if WGBIRTH whole-surface mean <= 0.90 x BASE (per-video, paired Wilcoxon
  p < 0.05, 14 videos). Report WGOPT as the optimistic bound. If only WGOPT passes: GO only with a re-identification
  plan; if neither: STOP.
  Also reported: error on the t0-tracked particles (must not get worse by > 3%, else the extra particles hurt them).

Usage: python -I studies/wg_check.py run    |    python -I studies/wg_check.py verdict
"""
import glob, json, os, sys, types
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments")); sys.path.insert(0, ROOT)
import e2_completion as E2
from perception.filters.observe import Replay as _ORIG_REPLAY        # captured before dump() swaps the class

SPLIT = os.environ.get("WG_SPLIT", "official_val20")
HID_WG = os.path.join(ROOT, "experiments", "results", "acc_A1offN_wg.pt")
OUT = os.path.join(ROOT, "studies", "results", "wg_check.json")
ARMS = ("WGOPT", "WGBIRTH", "WGREAL", "WGREALT", "WGFPA", "WGFPB", "WGFPC", "WGFPL3", "WGFPL5", "WGFPL7", "WGFPAS1", "WGFPOT", "WGFPOW", "WGFPOP", "WGFPOTP", "WGFPAN", "WGFPAG2", "WGFPAGI", "WGFPAMED", "WGFPAST", "WGFPAAC", "WGFPAZ")
WG_DIR = os.path.join(ROOT, "studies", "results", "step2_wg")
R_NORMAL = 1.5                                                          # spacings, WGFPAN surface-normal fit
FP_ARMS = ("WGFPA", "WGFPB", "WGFPC")                                   # filter-placed births (studies/wg_fp.py)
EXTRA = ("WGFPAS1", "WGFPOT", "WGFPOW", "WGFPOP", "WGFPOTP", "WGFPAN")       # snapping; oracle ablation (val diagnostic only)
FPL_ARMS = ("WGFPL3", "WGFPL5", "WGFPL7")                               # learned birth detector (studies/wg_birth.py)
REAL_DIRS = {"WGREAL": WG_DIR, "WGREALT": WG_DIR,
             **{a: os.path.join(ROOT, "studies", "results", f"step2_wgfp{a[4:]}") for a in FP_ARMS + FPL_ARMS + EXTRA}}
REAL_DIRS["WGFPAN"] = REAL_DIRS["WGFPA"]                             # same tracks as rule A; surface-only update
GAP_ARMS = {"WGFPAG2": 2.0, "WGFPAGI": 1e9}                            # rule A with the jump gate (GATE_GAP) changed
for _a in GAP_ARMS:
    REAL_DIRS[_a] = REAL_DIRS["WGFPA"]
REAL_DIRS["WGFPAMED"] = REAL_DIRS["WGFPA"]                           # rule A, geometric-median point estimate
HYP_ARMS = {"WGFPAST": dict(STICKY_P=0.9), "WGFPAAC": dict(ACCUM_A=0.9)}   # rule A, hypothesis persistence
for _a in HYP_ARMS:
    REAL_DIRS[_a] = REAL_DIRS["WGFPA"]
REAL_DIRS["WGFPAZ"] = os.path.join(ROOT, "studies", "results", "step2_wgfpAZ")   # rule A + owner check
RETRAINED = ("WGREALT",) + FP_ARMS + FPL_ARMS + EXTRA + tuple(GAP_ARMS) + ("WGFPAMED",) + tuple(HYP_ARMS) + ("WGFPAZ",)


class WGReplay:
    """Real replay for the t0-visible particles (positions `sub` in the full node list) + simulated late tracking."""
    def __init__(self, ep, params=None, D=None, r_obs=0.1):
        _R = _ORIG_REPLAY
        self.ep, self.sub = ep, np.asarray(ep.meta["replay_nodes"]); self.mode = ep.meta["wg_mode"]
        if self.mode in REAL_DIRS:
            self.inner = _ORIG_REPLAY(ep, dict(params or {}, dir=REAL_DIRS[self.mode]), D, r_obs); return
        px = types.SimpleNamespace(name=ep.name, t0=ep.t0, meta={"nodes": np.asarray(ep.meta["nodes"])[self.sub]},
                                   X=ep.X[:, self.sub], V=ep.V[:, self.sub])
        self.inner = _R(px, params, None if D is None else D[np.ix_(self.sub, self.sub)], r_obs)
        Q = ep.X.shape[1]; self.late = np.ones(Q, bool); self.late[self.sub] = False
        self.born = np.zeros(Q, bool); self.lost = np.zeros(Q, bool)
        import zlib
        self.rng = np.random.default_rng(zlib.crc32(ep.name.encode()) + 99)

    def __call__(self, t, ens, trans):
        if self.mode == "WGFPAN":
            return self.surface_only(*self.inner(t, ens, trans), ens)
        if self.mode in REAL_DIRS:
            return self.inner(t, ens, trans)
        vs, Zs = self.inner(t, ens[:, self.sub], trans)
        Q = ens.shape[1]; v = np.zeros(Q, bool); Z = np.full((Q, 3), np.nan)
        v[self.sub] = vs; Z[self.sub] = Zs
        vis = self.ep.V[t].astype(bool) & self.late
        if self.mode == "WGBIRTH":
            self.lost |= self.born & self.late & ~vis
            self.born |= vis
            vis = vis & ~self.lost
        if vis.any():
            v[vis] = True; Z[vis] = self.ep.X[t][vis] + 0.1 * self.rng.standard_normal((int(vis.sum()), 3))
        return v, Z

    def surface_only(self, v, Z, ens):
        """Late (hidden-at-t0) observations keep only their component along the local surface normal (PCA of the
        visible observations within R_NORMAL spacings); the tangential part, where the label offset lives, is replaced
        by the ensemble mean. t0-set observations are unchanged."""
        late = np.ones(len(v), bool); late[self.sub] = False
        idx = np.flatnonzero(v & late)
        if not len(idx):
            return v, Z
        from scipy.spatial import cKDTree
        ok = np.flatnonzero(v & np.isfinite(Z).all(1)); tree = cKDTree(Z[ok]); mu = ens.mean(0); Z = Z.copy()
        for i in idx:
            nb = ok[tree.query_ball_point(Z[i], R_NORMAL)]
            if len(nb) < 4:
                continue
            A = Z[nb] - Z[nb].mean(0); n = np.linalg.svd(A, full_matrices=False)[2][-1]
            Z[i] = mu[i] + n * float(n @ (Z[i] - mu[i]))
        return v, Z

    def summary(self):
        return self.inner.summary()


def dump(arm):
    import hidden_model as H, rev2_train as R2, hand_noise_train as HN, official_bench as OB
    from perception.data import vr
    from perception.data.episode import Episode, park
    from perception.filters import observe
    out = os.path.join(E2.EST, f"{SPLIT}_{arm}"); os.makedirs(out, exist_ok=True)
    R2.MODEL["A"] = HN.MOT; H.MODEL["A1offN"] = HID_WG if arm in RETRAINED else HN.HID
    if arm in RETRAINED:
        assert os.path.exists(HID_WG), "train acc_A1offN_wg.pt first (studies/wg_train.py hidden)"
    z = np.load(os.path.join(E2.VR, f"{SPLIT}.npz")); names = [str(n) for n in z["names"]]
    hd = E2.HANDS[SPLIT]
    eps = [i for i, n in enumerate(names) if OB.has_replays(n) and os.path.exists(os.path.join(hd, f"{n}.npz"))
           and (arm not in REAL_DIRS or os.path.exists(os.path.join(REAL_DIRS[arm], f"tapnextpp__{n}__pattern__start_obs.npz")))
           and not os.path.exists(os.path.join(out, f"{n}.npz"))]
    print(f"{arm}: {len(eps)} videos to run", flush=True)
    if not eps:
        return
    orig_build, orig_replay = vr.build, observe.Replay; recs = {}

    def build(dd, e, protocol, rng):
        assert protocol == "start"
        X, L = dd["X"][e].astype(np.float64), int(dd["length"][e]); t0 = 0
        sub = np.flatnonzero(dd["vis"][e, t0]); nodes = np.arange(X.shape[1])
        Z = X[:L, nodes] + vr.R_OBS * rng.standard_normal((L, len(nodes), 3))
        name = str(dd["names"][e])
        ep = Episode(name=name, X=X[:L, nodes], V=dd["vis"][e, :L][:, nodes], Z=Z,
                     g=park(dd["gpos"][e], None, X[0])[:L], gf=dd["gflag"][e, :L], t0=t0,
                     meta=dict(nodes=nodes, depth=vr._depth_camera(name, float(dd["spacing"][e])),
                               template=vr._template(dd, e, nodes), spacing_m=float(dd["spacing"][e]),
                               replay_nodes=sub, wg_mode=arm))
        h = np.load(os.path.join(hd, f"{name}.npz"))
        ep.g = park(np.where(h["gf"][:L, :, None], h["g"][:L], np.nan), None, X[0])[:L]; ep.gf = h["gf"][:L].copy()
        rec = recs.setdefault(e, {"name": name, "nodes": nodes, "sub": sub, "t0": t0, "frames": []})
        ep.meta = E2.HookDict(ep.meta, rec["frames"])
        return ep
    vr.build = build; observe.Replay = WGReplay
    E2.POINT_EST = "median" if arm == "WGFPAMED" else "mean"
    H.STICKY_P, H.ACCUM_A = 0.0, 0.0
    for _k, _v in HYP_ARMS.get(arm, {}).items():
        setattr(H, _k, _v)
    try:
        H.PLUG_MODE = "resample"; H.GATE_MIN_OBS, H.GATE_GAP = 10, GAP_ARMS.get(arm, 1.0)
        H.tracker_run("A1offN", 0.25, "vr_start", "TAPNext++ + sceptical", SPLIT, episodes=eps, name_extra=f"_wg_{arm}")
    finally:
        vr.build = orig_build; observe.Replay = orig_replay
    for e, r in recs.items():
        T = np.array([f[0] for f in r["frames"]]); M = np.stack([f[1] for f in r["frames"]]); S = np.stack([f[2] for f in r["frames"]])
        np.savez_compressed(os.path.join(out, f"{r['name']}.npz"), nodes=r["nodes"], sub=r["sub"], t0=r["t0"], t=T, mean=M, var=S)
    print(f"{arm}: saved {len(recs)}", flush=True)


def tracked_err(split_dir, name, sub_from=None):
    """Moving-frame mean error (cm) on the t0-visible particles."""
    z = np.load(os.path.join(E2.VR, f"{SPLIT}.npz")); names = [str(n) for n in z["names"]]; e = names.index(name)
    X = z["X"][e]; s = float(z["spacing"][e]) * 100; d = np.load(os.path.join(E2.EST, split_dir, f"{name}.npz"))
    sub = np.flatnonzero(z["vis"][e, 0]); nodes = d["nodes"]; pos = np.searchsorted(nodes, sub)
    err = [np.linalg.norm(m[pos] - X[t][sub], axis=1).mean() * s for t, m in zip(d["t"], d["mean"])
           if t > 0 and np.linalg.norm(X[t] - X[t - 1], axis=1).mean() > E2.MOVE_THR]
    return float(np.mean(err))


def cmd_run(arms=None):
    for arm in (arms.split(",") if arms else ARMS):
        dump(arm)
        E2.cmd_complete(f"{SPLIT}_{arm}", ("LBS",))


def cmd_verdict():
    from scipy.stats import wilcoxon
    base, RB = E2.summarise(SPLIT)
    names = [r["name"] for r in RB]; res = {"BASE": dict(base["arms"]["LBS"])}
    res["BASE"]["tracked_cm"] = float(np.mean([tracked_err(SPLIT, n) for n in names]))
    B = np.array(base["arms"]["LBS"]["per_video"])
    print(f"BASE    whole {res['BASE']['mean_cm']:.2f} cm  A3 {res['BASE']['a3']:.1%}  A5 {res['BASE']['a5']:.1%}  "
          f"near {res['BASE']['near_cm']:.2f} far {res['BASE']['far_cm']:.2f}  tracked {res['BASE']['tracked_cm']:.2f}")
    for arm in [a for a in ARMS if os.path.isdir(os.path.join(ROOT, "studies", "results", "e2_completion", f"{SPLIT}_{a}"))]:
        S, R = E2.summarise(f"{SPLIT}_{arm}")
        assert [r["name"] for r in R] == names, "video sets differ"
        a = dict(S["arms"]["LBS"]); P = np.array(a["per_video"])
        a["vs_base"] = float(P.mean() / B.mean() - 1); a["p"] = float(wilcoxon(P, B).pvalue)
        a["tracked_cm"] = float(np.mean([tracked_err(f"{SPLIT}_{arm}", n) for n in names]))
        res[arm] = a
        print(f"{arm:7s} whole {a['mean_cm']:.2f} cm  A3 {a['a3']:.1%}  A5 {a['a5']:.1%}  near {a['near_cm']:.2f} far {a['far_cm']:.2f}  "
              f"tracked {a['tracked_cm']:.2f}  vs BASE {a['vs_base']:+.1%} (p={a['p']:.2g})")
    ok = lambda k: res[k]["vs_base"] <= -0.10 and res[k]["p"] < 0.05 and res[k]["tracked_cm"] <= 1.03 * res["BASE"]["tracked_cm"]
    if "WGREAL" in res:
        res["verdict_real"] = "GO" if ok("WGREAL") else "STOP"
        print("VERDICT (real tracker):", res["verdict_real"])
    if "WGREALT" in res:
        a, b = np.array(res["WGREALT"]["per_video"]), np.array(res["WGREAL"]["per_video"])
        r = a.mean() / b.mean(); p = float(wilcoxon(a, b).pvalue)
        res["chosen"] = "WGREALT" if (r <= 0.97 and p < 0.05) else "WGREAL"
        print(f"retrained vs current (whole-garment): {r-1:+.1%} (p={p:.2g}) -> chosen {res['chosen']}")
    fp = [a for a in FP_ARMS if a in res]
    if fp:
        res["chosen_fp"] = min(fp, key=lambda a: res[a]["mean_cm"])
        res["verdict_fp"] = "GO" if ok(res["chosen_fp"]) else "STOP"
        print(f"filter-placed births: best rule {res['chosen_fp']} -> VERDICT {res['verdict_fp']}")
    fl = [a for a in FPL_ARMS if a in res]
    if fl and "WGFPA" in res:
        best = min(fl, key=lambda a: res[a]["mean_cm"])
        a, b = np.array(res[best]["per_video"]), np.array(res["WGFPA"]["per_video"])
        r = a.mean() / b.mean(); p = float(wilcoxon(a, b).pvalue)
        res["chosen_fpl"] = best if (r <= 0.97 and p < 0.05) else None
        print(f"learned birth detector: best {best} vs rule A {r-1:+.1%} (p={p:.2g}) -> "
              f"{'ADOPT ' + best if res['chosen_fpl'] else 'NOT adopted (keep rule A)'}")
    if "WGFPAS1" in res and "WGFPA" in res:
        a, b = np.array(res["WGFPAS1"]["per_video"]), np.array(res["WGFPA"]["per_video"])
        r = a.mean() / b.mean(); p = float(wilcoxon(a, b).pvalue)
        res["chosen_fps"] = "WGFPAS1" if (r <= 0.97 and p < 0.05) else None
        print(f"query snapping S1 vs rule A: {r-1:+.1%} (p={p:.2g}) -> {'ADOPT' if res['chosen_fps'] else 'NOT adopted'}")
    if "WGFPAN" in res and "WGFPA" in res:
        a, b = np.array(res["WGFPAN"]["per_video"]), np.array(res["WGFPA"]["per_video"])
        r = a.mean() / b.mean(); p = float(wilcoxon(a, b).pvalue)
        res["chosen_fpn"] = "WGFPAN" if (r <= 0.97 and p < 0.05) else None
        print(f"surface-only update vs rule A: {r-1:+.1%} (p={p:.2g}) -> {'ADOPT' if res['chosen_fpn'] else 'NOT adopted'}")
    res["verdict"] = "GO" if ok("WGBIRTH") else ("GO only with a re-identification plan" if ok("WGOPT") else "STOP")
    print("VERDICT:", res["verdict"])
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    old.update(res); json.dump(old, open(OUT, "w"), indent=1)


def cmd_test(key="chosen"):
    """ONE official-test opening of the chosen arm (needs WG_SPLIT=official_test in the environment).
    key = chosen (true-pixel births) | chosen_fp (filter-placed births; result stored as test_fp)."""
    from scipy.stats import wilcoxon
    assert SPLIT == "official_test", "run with WG_SPLIT=official_test"
    res = json.load(open(OUT)); ch = res[key]
    tkey = {"chosen": "test", "chosen_fp": "test_fp", "chosen_fpl": "test_fpl", "chosen_fps": "test_fps", "chosen_fpn": "test_fpn"}[key]
    assert ch, f"{key}: nothing chosen"
    assert tkey not in res, f"{tkey} already opened"
    dump(ch); E2.cmd_complete(f"{SPLIT}_{ch}", ("LBS",))
    base, RB = E2.summarise(SPLIT); S, R = E2.summarise(f"{SPLIT}_{ch}")
    names = [r["name"] for r in R]; bmap = {r["name"]: v for r, v in zip(RB, base["arms"]["LBS"]["per_video"])}
    a = np.array(S["arms"]["LBS"]["per_video"]); b = np.array([bmap[n] for n in names])
    t = dict(S["arms"]["LBS"]); t.update(arm=ch, n_videos=len(R), vs_base=float(a.mean() / b.mean() - 1), p=float(wilcoxon(a, b).pvalue),
             tracked_cm=float(np.mean([tracked_err(f"{SPLIT}_{ch}", n) for n in names])))
    res[tkey] = t; json.dump(res, open(OUT, "w"), indent=1)
    print(f"OFFICIAL TEST whole garment ({len(R)} videos, {ch}): {t['mean_cm']:.2f} cm, A3 {t['a3']:.1%}, A5 {t['a5']:.1%} "
          f"(start-tracked points {t['tracked_cm']:.2f}) | vs today's whole-garment 2.81 cm: {t['vs_base']:+.1%} (p={t['p']:.2g}) "
          f"| EPFL 2024 2.36 / 84.7% / 97.9%")


if __name__ == "__main__":
    {"run": cmd_run, "verdict": cmd_verdict, "test": cmd_test, "test_fp": lambda: cmd_test("chosen_fp"),
     "test_fpl": lambda: cmd_test("chosen_fpl"), "test_fps": lambda: cmd_test("chosen_fps"),
     "test_fpn": lambda: cmd_test("chosen_fpn")}[sys.argv[1]](*sys.argv[2:])
