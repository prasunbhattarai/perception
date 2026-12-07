"""7 Dec, plan step 4: SDK HEADLINE test of the hidden-state model on real FOLDING garments.

Model: R (studies/hidden_model.py, real VR-Folding folding train only; best VAL hidden error 0.600).
Plug-in: chosen on folding VAL (20 garments; simulated tracker - no TAPNext++ replay files for VAL) with the same
pre-set selection as for flattening: among (mode, beta) in the grid whose cover95 drop vs no model is <= 0.03 on both
protocols, the lowest VR-mid + VR start median hidden error.
Test: dev 70 garments, headline tracker TAPNext++ + sceptical gate, VR-mid / VR start, vs the same tracker without model.
Pre-set rule (unchanged): wrong layer <= -10% AND VR-mid hidden <= -3% (Wilcoxon p < 0.05) AND VR start <= +2%
AND cover95 drop <= 0.03. Written before running. Results: studies/results/fold_verdict.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_model as H
from scipy.stats import wilcoxon

OUT = os.path.join(H.ROOT, "studies", "results", "fold_verdict.json")
GRID = {"resample": (0.25, 0.5, 1.0), "shift": (0.5, 1.0)}
ARM = "R"


def summ(rows, wl):
    return dict(per_clip=[r["err_hidden"] for r in rows], median_hidden=float(np.median([r["err_hidden"] for r in rows])),
                wrong_layer=wl, cover95=float(np.nanmean([r.get("cover95", np.nan) for r in rows])), n=len(rows))


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}; T = res.setdefault("val", {}); E = res.setdefault("dev", {})
    for ds in ("vr_mid", "vr_start"):
        if f"none_{ds}" not in T:
            H.PLUG_MODE = "pull"; T[f"none_{ds}"] = summ(*H.tracker_run(None, 0.0, ds, "simulated tracker", "val", name_extra="_fold"))
            json.dump(res, open(OUT, "w"), indent=1); print(f"VAL none {ds}: {T[f'none_{ds}']['median_hidden']:.3f}", flush=True)
    for mode, betas in GRID.items():
        for beta in betas:
            for ds in ("vr_mid", "vr_start"):
                key = f"{mode}_{beta}_{ds}"
                if key in T:
                    continue
                H.PLUG_MODE = mode
                T[key] = summ(*H.tracker_run(ARM, beta, ds, "simulated tracker", "val", name_extra=f"_fold_{mode}"))
                json.dump(res, open(OUT, "w"), indent=1); n = T[f"none_{ds}"]
                print(f"VAL {key}: hidden {T[key]['median_hidden']:.3f} ({n['median_hidden']:.3f}), wrong layer {T[key]['wrong_layer']:.1%} "
                      f"({n['wrong_layer']:.1%}), cover95 {T[key]['cover95']:.2f} ({n['cover95']:.2f})", flush=True)
    ok = [(m, b) for m, bs in GRID.items() for b in bs
          if all(T[f"{m}_{b}_{ds}"]["cover95"] >= T[f"none_{ds}"]["cover95"] - 0.03 for ds in ("vr_mid", "vr_start"))]
    if not ok:
        res["verdict"] = "NO WIN (no plug-in keeps coverage on VAL)"; json.dump(res, open(OUT, "w"), indent=1)
        print(res["verdict"], flush=True); return
    mode, beta = min(ok, key=lambda mb: T[f"{mb[0]}_{mb[1]}_vr_mid"]["median_hidden"] + T[f"{mb[0]}_{mb[1]}_vr_start"]["median_hidden"])
    res["chosen"] = dict(mode=mode, beta=beta); print(f"CHOSEN on folding VAL: {mode} {beta}", flush=True)
    tag = "TAPNext++ + sceptical"
    for ds in ("vr_mid", "vr_start"):
        for a in (None, ARM):
            key = f"{a or 'none'}_{ds}"
            if key in E:
                continue
            H.PLUG_MODE = mode
            E[key] = summ(*H.tracker_run(a, beta if a else 0.0, ds, tag, "dev", name_extra=f"_fold_dev_{mode}"))
            json.dump(res, open(OUT, "w"), indent=1)
            print(f"DEV {key}: hidden {E[key]['median_hidden']:.4f} wrong layer {E[key]['wrong_layer']:.1%} cover95 {E[key]['cover95']:.2f} (n={E[key]['n']})", flush=True)
    r = {}
    for ds in ("vr_mid", "vr_start"):
        a, b = np.array(E[f"none_{ds}"]["per_clip"]), np.array(E[f"{ARM}_{ds}"]["per_clip"])
        r[ds] = dict(rel=float(np.median(b) / np.median(a) - 1), p=float(wilcoxon(b, a).pvalue), better_on=float(np.mean(b < a)),
                     wl=float(E[f"{ARM}_{ds}"]["wrong_layer"] / E[f"none_{ds}"]["wrong_layer"] - 1),
                     cov_drop=float(E[f"none_{ds}"]["cover95"] - E[f"{ARM}_{ds}"]["cover95"]))
    win = (r["vr_mid"]["wl"] <= -0.10 and r["vr_mid"]["rel"] <= -0.03 and r["vr_mid"]["p"] < 0.05 and r["vr_start"]["rel"] <= 0.02
           and r["vr_mid"]["cov_drop"] <= 0.03)
    res["rule"] = dict(**r, verdict="WIN" if win else "NO WIN"); json.dump(res, open(OUT, "w"), indent=1)
    print(f"HEADLINE RULE (folding dev 70, TAPNext++ + sceptical, {ARM} + {mode} {beta}): VR-mid hidden {r['vr_mid']['rel']:+.1%} "
          f"(p={r['vr_mid']['p']:.3g}, better on {r['vr_mid']['better_on']:.0%}), wrong layer {r['vr_mid']['wl']:+.1%}, VR start "
          f"{r['vr_start']['rel']:+.1%}, cover95 drop {r['vr_mid']['cov_drop']:+.2f} / {r['vr_start']['cov_drop']:+.2f} -> {res['rule']['verdict']}", flush=True)


if __name__ == "__main__":
    main()
