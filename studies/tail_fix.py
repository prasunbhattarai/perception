"""8 Dec: tune the tail fix on DEV, then test it ONCE on test_fold2.

Diagnosis (studies/tail_diag.py, studies/tail_diag_log.txt): all 8 worst blow-ups began when the tracker had (almost)
no observed points; the model, without an anchor, proposed 2-3.5 spacing moves each frame and hidden error grew to
~20 cm while the plain tracker held ~4 cm.

Gates (studies/hidden_model.py): GATE_MIN_OBS = skip the model on frames with fewer used observations; GATE_GAP = skip
points the model would move more than this (spacings) in one frame.
Grid (written before running): N in {10, 25} x G in {inf, 1.0}; model R, resample 0.5, TAPNext++ + sceptical, dev 70.
Selection (pre-set): among settings passing the TAIL GUARD on dev (mean per-garment hidden error not worse AND <= 5%
of garments > 50% worse, both protocols), the lowest dev median (mid + start). Reference "none" = dev runs without a
model (studies/results/fold_verdict.json, same deterministic seeds).
Test: R0 (not trained on test_fold2) + resample 0.5 + chosen gates on test_fold2, full rule incl. tail guard.
Results: studies/results/tail_fix.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_model as H

RES = os.path.join(H.ROOT, "studies", "results", "tail_fix.json")
GRID = [(10, np.inf), (25, np.inf), (10, 1.0), (25, 1.0)]
TAG = "TAPNext++ + sceptical"


def stats(none, mod):
    a, b = np.array(none), np.array(mod); r = b / a - 1
    return dict(median_rel=float(np.median(b) / np.median(a) - 1), mean_rel=float(b.mean() / a.mean() - 1),
                share_50=float((r > 0.5).mean()), worst=float(r.max()), better_on=float((b < a).mean()))


def tune():
    from scipy.stats import wilcoxon
    res = json.load(open(RES)) if os.path.exists(RES) else {}; D = res.setdefault("dev", {})
    none = json.load(open(os.path.join(H.ROOT, "studies", "results", "fold_verdict.json")))["dev"]
    H.PLUG_MODE = "resample"
    for n, g in GRID:
        for ds in ("vr_mid", "vr_start"):
            key = f"N{n}_G{g}_{ds}"
            if key in D:
                continue
            H.GATE_MIN_OBS, H.GATE_GAP = n, g
            rows, wl = H.tracker_run("R", 0.5, ds, TAG, "dev", name_extra=f"_tail_N{n}_G{g}")
            h = [r["err_hidden"] for r in rows]
            D[key] = dict(per_clip=h, wrong_layer=wl, cover95=float(np.nanmean([r.get("cover95", np.nan) for r in rows])),
                          **stats(none[f"none_{ds}"]["per_clip"], h))
            json.dump(res, open(RES, "w"), indent=1)
            d = D[key]
            print(f"DEV {key}: median {d['median_rel']:+.1%} MEAN {d['mean_rel']:+.1%} >50% worse {d['share_50']:.0%} worst {d['worst']:+.0%} "
                  f"wrong layer {wl:.1%} (none {none[f'none_{ds}']['wrong_layer']:.1%}) cover {d['cover95']:.2f}", flush=True)
    H.GATE_MIN_OBS, H.GATE_GAP = 0, np.inf
    ok = [(n, g) for n, g in GRID if all(D[f"N{n}_G{g}_{ds}"]["mean_rel"] <= 0 and D[f"N{n}_G{g}_{ds}"]["share_50"] <= 0.05
                                         for ds in ("vr_mid", "vr_start"))]
    if not ok:
        res["chosen"] = None; json.dump(res, open(RES, "w"), indent=1)
        print("NO gate setting passes the tail guard on dev", flush=True); return None
    n, g = min(ok, key=lambda ng: D[f"N{ng[0]}_G{ng[1]}_vr_mid"]["median_rel"] + D[f"N{ng[0]}_G{ng[1]}_vr_start"]["median_rel"])
    res["chosen"] = dict(min_obs=n, gap=None if not np.isfinite(g) else g); json.dump(res, open(RES, "w"), indent=1)
    print(f"CHOSEN on dev: min_obs {n}, gap {g} (passing the tail guard: {ok})", flush=True)
    return n, g


def test(n, g):
    """R0 + resample 0.5 + gates on test_fold2 (ONE opening for this finalist). none = acc_plan.json test_fold2 runs."""
    from scipy.stats import wilcoxon
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import acc_plan as A
    res = json.load(open(RES)); T = res.setdefault("test_fold2", {})
    E = json.load(open(A.RES))["test_fold2"]
    H.PLUG_MODE = "resample"; H.GATE_MIN_OBS, H.GATE_GAP = n, g
    for ds in ("vr_mid", "vr_start"):
        if ds in T:
            continue
        rows, wl = H.tracker_run("R0", 0.5, ds, TAG, "test_fold2", name_extra=f"_tailfix_t2")
        h = [r["err_hidden"] for r in rows]; fr = H.BENCH.get("frames", [])
        a = np.array([f[2] for f in fr])
        T[ds] = dict(per_clip=h, wrong_layer=wl, cover95=float(np.nanmean([r.get("cover95", np.nan) for r in rows])),
                     bench=dict(mean_err_all_cm=float(a.mean()), acc_3cm=float((a < 3).mean()), acc_5cm=float((a < 5).mean())),
                     **stats(E[f"none_{ds}"]["per_clip"], h))
        json.dump(res, open(RES, "w"), indent=1)
    H.GATE_MIN_OBS, H.GATE_GAP = 0, np.inf
    r = {}
    for ds in ("vr_mid", "vr_start"):
        a, b = np.array(E[f"none_{ds}"]["per_clip"]), np.array(T[ds]["per_clip"])
        r[ds] = dict(**{k: T[ds][k] for k in ("median_rel", "mean_rel", "share_50", "worst")}, p=float(wilcoxon(b, a).pvalue),
                     wl=float(T[ds]["wrong_layer"] / E[f"none_{ds}"]["wrong_layer"] - 1),
                     cov_drop=float(E[f"none_{ds}"]["cover95"] - T[ds]["cover95"]))
    median_win = (r["vr_mid"]["wl"] <= -0.10 and r["vr_mid"]["median_rel"] <= -0.03 and r["vr_mid"]["p"] < 0.05
                  and r["vr_start"]["median_rel"] <= 0.02 and r["vr_mid"]["cov_drop"] <= 0.03)
    tail_ok = all(r[ds]["mean_rel"] <= 0 and r[ds]["share_50"] <= 0.05 for ds in ("vr_mid", "vr_start"))
    res["rule"] = dict(**r, median_rule=median_win, tail_guard=tail_ok, verdict="WIN" if (median_win and tail_ok) else "NO WIN")
    json.dump(res, open(RES, "w"), indent=1)
    for ds in ("vr_mid", "vr_start"):
        x = r[ds]; b = T[ds]["bench"]
        print(f"TEST_FOLD2 {ds}: median {x['median_rel']:+.1%} (p={x['p']:.3g}) MEAN {x['mean_rel']:+.1%} >50% worse {x['share_50']:.0%} "
              f"worst {x['worst']:+.0%} wrong layer {x['wl']:+.1%} cover drop {x['cov_drop']:+.2f} | all-point mean {b['mean_err_all_cm']:.2f} cm, "
              f"<5 cm {b['acc_5cm']:.1%}", flush=True)
    print(f"RULE R0 + resample 0.5 + gates(min_obs {n}, gap {g}) on test_fold2: median rule {median_win}, tail guard {tail_ok} -> {res['rule']['verdict']}", flush=True)


if __name__ == "__main__":
    ch = tune()
    if ch:
        test(*ch)
