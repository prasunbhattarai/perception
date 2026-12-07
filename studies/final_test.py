"""ONE-SHOT final test on the reserved folding test set test_all (208 garments, never used to build, tune or select
anything). Written 7 Dec 17:20, before running. Nothing is tuned here.

Setup (fixed): model R (perception/sdk/models/hidden_tshirt_v1.pt = experiments/results/hidden_R.pt) with plug-in
resample, beta 0.5 (chosen on folding VAL, studies/fold_verdict.py); tracker TAPNext++ + sceptical gate (SDK headline
config), protocols VR-mid and VR start; versus the same tracker without the model.
Pre-set rule (unchanged): WIN = wrong layer <= -10% AND VR-mid median hidden <= -3% (paired Wilcoxon p < 0.05) AND
VR start <= +2% AND cover95 drop <= 0.03. Results: studies/results/final_test.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_model as H
from scipy.stats import wilcoxon

OUT = os.path.join(H.ROOT, "studies", "results", "final_test.json")
MODE, BETA, ARM, SPLIT, TAG = "resample", 0.5, "R", "test_all", "TAPNext++ + sceptical"

res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for ds in ("vr_mid", "vr_start"):
    for a in (None, ARM):
        key = f"{a or 'none'}_{ds}"
        if key in res:
            continue
        H.PLUG_MODE = MODE
        rows, wl = H.tracker_run(a, BETA if a else 0.0, ds, TAG, SPLIT, name_extra="_final")
        res[key] = dict(per_clip=[r["err_hidden"] for r in rows], names=[r.get("name") for r in rows],
                        median_hidden=float(np.median([r["err_hidden"] for r in rows])), wrong_layer=wl,
                        cover95=float(np.nanmean([r.get("cover95", np.nan) for r in rows])), n=len(rows))
        json.dump(res, open(OUT, "w"), indent=1)
        print(f"FINAL {key}: hidden {res[key]['median_hidden']:.4f} wrong layer {wl:.1%} cover95 {res[key]['cover95']:.2f} (n={len(rows)})", flush=True)
r = {}
for ds in ("vr_mid", "vr_start"):
    a, b = np.array(res[f"none_{ds}"]["per_clip"]), np.array(res[f"{ARM}_{ds}"]["per_clip"])
    r[ds] = dict(rel=float(np.median(b) / np.median(a) - 1), p=float(wilcoxon(b, a).pvalue), better_on=float(np.mean(b < a)),
                 wl=float(res[f"{ARM}_{ds}"]["wrong_layer"] / res[f"none_{ds}"]["wrong_layer"] - 1),
                 cov_drop=float(res[f"none_{ds}"]["cover95"] - res[f"{ARM}_{ds}"]["cover95"]))
win = (r["vr_mid"]["wl"] <= -0.10 and r["vr_mid"]["rel"] <= -0.03 and r["vr_mid"]["p"] < 0.05 and r["vr_start"]["rel"] <= 0.02
       and r["vr_mid"]["cov_drop"] <= 0.03)
res["rule"] = dict(**r, verdict="WIN" if win else "NO WIN"); json.dump(res, open(OUT, "w"), indent=1)
print(f"FINAL RULE (test_all 208, TAPNext++ + sceptical, R + resample 0.5): VR-mid hidden {r['vr_mid']['rel']:+.1%} "
      f"(p={r['vr_mid']['p']:.3g}, better on {r['vr_mid']['better_on']:.0%}), wrong layer {r['vr_mid']['wl']:+.1%}, VR start "
      f"{r['vr_start']['rel']:+.1%} (p={r['vr_start']['p']:.3g}), cover95 drop {r['vr_mid']['cov_drop']:+.2f} / {r['vr_start']['cov_drop']:+.2f} "
      f"-> {res['rule']['verdict']}", flush=True)
