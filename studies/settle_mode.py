"""9 Dec 2026: "released, settle" mode (user-approved), from the official-split bad-frame diagnosis
(reports/AUDIT_2026-12-09.md sections 6-7): ~70% of frames over 5 cm are drift AFTER the hands let go; if the error
stopped growing at release, A5cm would be 96.0 / 94.7% instead of 92.7 / 91.7% (bookkeeping, not a prediction).

Mechanism (post-update hook ep.meta["noncross"] in perception/filters/enkf.py: after the camera update and the
hidden-state model, before the next frame): on frames where NO hand holds the cloth (and at least `delay` frames
after the last hand-held frame), every particle not used as observed this frame is moved only part of the way the
filter wanted:  x_t = x_{t-1} + s * (x_t^filter - x_{t-1}) + (1 - s) * d_vis
  s       share of the filter's own move kept (0 = freeze, 1 = off)
  follow  d_vis = mean displacement of the observed particles this frame (the visible cloth's settling), else 0
  delay   frames after release before damping starts (a flap may still be falling)
Shipped setting otherwise: TAPNext++ + sceptical, motion model pfvr_p5_train_tshirt_nodev, hidden-state v2 (acc_A1),
resample 0.25, gates min_obs 10 / gap 1.0. Baseline = that setting without settle.

RULE (written before any run):
  1. Selection on DEV only (70 garments, unseen by both models): grid s {0, 0.5} x follow {0, 1} x delay {0, 3}.
     Pick the config with the highest mean A5 over the two protocols (start, mid), among configs whose median
     hidden error is not worse than baseline by more than 2% on either protocol. If none improves mean A5 by at
     least 1 point over baseline -> STOP, not adopted.
  2. Confirmation ONCE on test_all (208 garments, unseen by both models), chosen config vs baseline:
     per-video mean error on moving frames better on BOTH protocols, paired Wilcoxon p < 0.05 on at least one,
     A5 not lower on either, tail guard (<= 5% of garments more than 50% worse, mean not worse). -> ADOPT, else NOT.
  3. If adopted: one run on the official test (official models) for the reported number. Never used for tuning.
Metrics as studies/official_bench.py: moving frames (true mean motion > 0.02 spacings), mean cm, A3 / A5.
Usage: python -I studies/settle_mode.py dev | confirm | official | table     (log studies/settle_mode_log.txt)
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_model as H
import acc_plan  # noqa: F401  (registers the acc_A1 weights in H.MODEL)
import official_bench as OB

ROOT = H.ROOT
RES = os.path.join(ROOT, "studies", "results", "settle_mode.json")
GRID = [dict(s=s, follow=f, delay=d) for s in (0.0, 0.5) for f in (0, 1) for d in (0, 3)]
cfg_key = lambda c: "base" if c is None else f"s{c['s']}_f{c['follow']}_d{c['delay']}"


def make_settle(ep, c):
    st = dict(prev=None, last_hand=-10 ** 6)
    gf = np.asarray(ep.gf)

    def settle(t, ens, vis):
        held = bool(np.asarray(gf[t]).any())
        if held:
            st["last_hand"] = t
        prev = st["prev"]
        if prev is not None and not held and t - st["last_hand"] > c["delay"]:
            hid = ~np.asarray(vis, bool)
            if hid.any():
                obs = ~hid
                d = (ens[:, obs].mean(0) - prev[:, obs].mean(0)).mean(0) if (c["follow"] and obs.sum() >= 3) else 0.0
                ens = ens.copy(); ens[:, hid] = prev[:, hid] + c["s"] * (ens[:, hid] - prev[:, hid]) + (1 - c["s"]) * d
        st["prev"] = ens.copy()
        return ens
    return settle


def evaluate(split, c, ds, arm, motion=None):
    from perception.data import vr
    import rev2_train as R2
    old_motion = R2.MODEL["A"]
    if motion:
        R2.MODEL["A"] = motion
    z = np.load(os.path.join(OB.VR, f"{split}.npz")); X = z["X"]; names = [str(n) for n in z["names"]]
    eps = [i for i, n in enumerate(names) if OB.has_replays(n)][:int(os.environ.get("SETTLE_SMOKE", 10 ** 6))]
    orig = vr.build

    def build(dd, e, protocol, rng):
        ep = orig(dd, e, protocol, rng)
        if ep is not None and c is not None:
            ep.meta["noncross"] = make_settle(ep, c)
        return ep
    vr.build = build
    try:
        H.PLUG_MODE = "resample"; H.GATE_MIN_OBS, H.GATE_GAP = 10, 1.0
        t0 = time.time()
        rows, wl = H.tracker_run(arm, 0.25, ds, "TAPNext++ + sceptical", split, episodes=eps, name_extra=f"_settle_{cfg_key(c)}")
    finally:
        vr.build = orig; R2.MODEL["A"] = old_motion
    fr = H.BENCH.get("frames", [])
    E = np.array([f[0] for f in fr]); T = np.array([f[1] for f in fr]); a = np.array([f[2] for f in fr])
    mv = np.array([np.linalg.norm(X[e, t] - X[e, t - 1], axis=1).mean() > OB.MOVE_THR for e, t in zip(E, T)])
    vids = sorted(set(E[mv]))
    return dict(n=len(rows), median_hidden=float(np.median([r["err_hidden"] for r in rows])), wrong_layer=wl,
                frames=int(mv.sum()), mean_cm=float(a[mv].mean()), a3=float((a[mv] < 3).mean()), a5=float((a[mv] < 5).mean()),
                per_video=[float(a[mv & (E == e)].mean()) for e in vids], videos=[int(e) for e in vids], minutes=(time.time() - t0) / 60)


def _run(stage, split, configs, arm, motion=None):
    res = json.load(open(RES)) if os.path.exists(RES) else {}; S = res.setdefault(stage, {})
    for c in configs:
        for ds in ("vr_start", "vr_mid"):
            key = f"{cfg_key(c)}_{ds}"
            if key in S:
                continue
            S[key] = evaluate(split, c, ds, arm, motion); json.dump(res, open(RES, "w"), indent=1)
            r = S[key]
            print(f"{stage} {key}: mean {r['mean_cm']:.3f} cm, A3 {r['a3']:.1%}, A5 {r['a5']:.1%}, median hidden {r['median_hidden']:.3f}, "
                  f"wrong layer {r['wrong_layer']:.1%} ({r['minutes']:.1f} min)", flush=True)
    return res


def dev():
    res = _run("dev", "dev", [None] + GRID, "A1")
    D = res["dev"]; b = lambda k, ds: D[f"{k}_{ds}"]
    a5 = lambda k: (b(k, "vr_start")["a5"] + b(k, "vr_mid")["a5"]) / 2
    ok = [cfg_key(c) for c in GRID if all(b(cfg_key(c), ds)["median_hidden"] <= 1.02 * b("base", ds)["median_hidden"] for ds in ("vr_start", "vr_mid"))]
    best = max(ok, key=a5) if ok else None
    gain = a5(best) - a5("base") if best else 0.0
    res["dev_choice"] = dict(chosen=best if gain >= 0.01 else None, gain_a5=gain, eligible=ok)
    json.dump(res, open(RES, "w"), indent=1)
    print(f"DEV: base A5 {a5('base'):.1%}; eligible {ok}; best {best} A5 {a5(best) if best else float('nan'):.1%} "
          f"(gain {gain * 100:+.1f} pts) -> {'GO to confirmation' if gain >= 0.01 else 'STOP, not adopted'}", flush=True)


def confirm():
    from scipy.stats import wilcoxon
    res = json.load(open(RES)); ch = res["dev_choice"]["chosen"]
    assert ch, "dev stage did not pass"
    c = next(g for g in GRID if cfg_key(g) == ch)
    res = _run("test_all", "test_all", [None, c], "A1"); T = res["test_all"]; out = {}
    for ds in ("vr_start", "vr_mid"):
        x, y = T[f"base_{ds}"], T[f"{ch}_{ds}"]
        assert x["videos"] == y["videos"]
        a, b = np.array(x["per_video"]), np.array(y["per_video"])
        out[ds] = dict(rel=float(b.mean() / a.mean() - 1), p=float(wilcoxon(b, a).pvalue), a5=(x["a5"], y["a5"]),
                       share_50pct_worse=float(np.mean(b / a - 1 > 0.5)), median_rel=float(np.median(b / a - 1)))
    win = (all(out[d]["rel"] < 0 and out[d]["a5"][1] >= out[d]["a5"][0] and out[d]["share_50pct_worse"] <= 0.05 for d in out)
           and any(out[d]["p"] < 0.05 for d in out))
    res["confirm"] = dict(config=ch, **out, verdict="ADOPT" if win else "NOT ADOPTED"); json.dump(res, open(RES, "w"), indent=1)
    for d, o in out.items():
        print(f"TEST_ALL {d}: per-video mean error {o['rel']:+.1%} (p={o['p']:.3g}), A5 {o['a5'][0]:.1%} -> {o['a5'][1]:.1%}, "
              f">50% worse {o['share_50pct_worse']:.0%}", flush=True)
    print(f"RULE: {res['confirm']['verdict']} ({ch})", flush=True)


def official():
    res = json.load(open(RES)); assert res.get("confirm", {}).get("verdict") == "ADOPT"
    ch = res["confirm"]["config"]; c = next(g for g in GRID if cfg_key(g) == ch)
    H.MODEL["A1off"] = os.path.join(ROOT, "experiments", "results", "acc_A1off.pt")
    _run("official", OB.TEST, [c], "A1off", motion=OB.MOTION)
    table()


def table():
    res = json.load(open(RES))
    for stage in ("dev", "test_all", "official"):
        for k, r in sorted(res.get(stage, {}).items()):
            print(f"{stage:8s} {k:22s} mean {r['mean_cm']:.3f} cm  A3 {r['a3']:.1%}  A5 {r['a5']:.1%}  median hidden {r['median_hidden']:.3f}  wrong layer {r['wrong_layer']:.1%}")
    if "official" in res:
        ref = json.load(open(OB.RES))
        for ds in ("vr_start", "vr_mid"):
            print(f"official {ds} without settle: mean {ref[f'A1off_{ds}']['moving']['mean_cm']:.3f} cm, A5 {ref[f'A1off_{ds}']['moving']['a5']:.1%}")


if __name__ == "__main__":
    {"dev": dev, "confirm": confirm, "official": official, "table": table}[sys.argv[1]]()
