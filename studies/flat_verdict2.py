"""7 Dec verdict: Rf with the plug-in chosen on VAL (studies/results/flat_plugin.json 'chosen') on the FRESH flattening
test batch flat_test2 (test garments, never used). Pre-set rule, unchanged from 6 Dec:
  WIN = wrong layer <= -10% AND VR-mid median hidden <= -3% (paired Wilcoxon p < 0.05) AND VR start <= +2%
        AND cover95 drop <= 0.03 (both vs the same tracker without the model).
Also reported on the old TEST (flat_test, already seen - flagged). Results: studies/results/flat_verdict2.json"""
import json, os, sys, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flat_model as FM, hidden_model as H
from scipy.stats import wilcoxon

OUT = os.path.join(FM.ROOT, "studies", "results", "flat_verdict2.json")


def convert_test2():
    import vrf_convert as VC
    fs = sorted(glob.glob(os.path.join(FM.ROOT, "data_dl", "vrflattening", "videos_test2", "*.npz")))
    L = []
    for f in fs:
        try:
            e = VC.convert_video(f, 225); e["name"] = os.path.basename(f)[:-4]; L.append(e)
        except Exception as err:
            print(f"  SKIP {os.path.basename(f)}: {err}", flush=True)
    Tm = max(e["length"] for e in L); pad = lambda a: np.concatenate([a, np.repeat(a[-1:], Tm - len(a), 0)])
    np.savez_compressed(os.path.join(FM.ROOT, "experiments", "vr", "flat_test2.npz"),
                        **{k: np.stack([pad(e[k]) for e in L]) for k in ("X", "vis", "gpos", "gflag")},
                        geo=np.stack([e["geo"] for e in L]), length=np.array([e["length"] for e in L]),
                        spacing=np.array([e["spacing"] for e in L]), names=np.array([e["name"] for e in L]))
    print(f"flat_test2: {len(L)} clips", flush=True)


def verdict(split, arm="Rf"):
    ch = json.load(open(FM.PLUG_RES))[arm]["chosen"]; mode, beta = ch["mode"], ch["beta"]
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}; E = res.setdefault(split, {})
    for ds in ("vr_mid", "vr_start"):
        for a in (None, arm):
            key = f"{a or 'none'}_{ds}"
            if key in E:
                continue
            H.PLUG_MODE = mode
            rows, wl = H.tracker_run(a, beta if a else 0.0, ds, FM.TAG, split, name_extra=f"_v2_{mode}")
            E[key] = dict(per_clip=[r["err_hidden"] for r in rows], median_hidden=float(np.median([r["err_hidden"] for r in rows])),
                          wrong_layer=wl, cover95=float(np.nanmean([r.get("cover95", np.nan) for r in rows])), n=len(rows))
            json.dump(res, open(OUT, "w"), indent=1)
            print(f"{split} {key}: hidden {E[key]['median_hidden']:.3f} wrong layer {wl:.1%} cover95 {E[key]['cover95']:.2f} (n={len(rows)})", flush=True)
    r = {}
    for ds in ("vr_mid", "vr_start"):
        a, b = np.array(E[f"none_{ds}"]["per_clip"]), np.array(E[f"{arm}_{ds}"]["per_clip"])
        r[ds] = dict(rel=float(np.median(b) / np.median(a) - 1), p=float(wilcoxon(b, a).pvalue),
                     wl=float(E[f"{arm}_{ds}"]["wrong_layer"] / E[f"none_{ds}"]["wrong_layer"] - 1),
                     cov_drop=float(E[f"none_{ds}"]["cover95"] - E[f"{arm}_{ds}"]["cover95"]))
    win = (r["vr_mid"]["wl"] <= -0.10 and r["vr_mid"]["rel"] <= -0.03 and r["vr_mid"]["p"] < 0.05 and r["vr_start"]["rel"] <= 0.02
           and r["vr_mid"]["cov_drop"] <= 0.03)
    E["rule"] = dict(**r, mode=mode, beta=beta, verdict="WIN" if win else "NO WIN"); json.dump(res, open(OUT, "w"), indent=1)
    print(f"RULE {arm} + {mode} {beta} on {split}: VR-mid hidden {r['vr_mid']['rel']:+.1%} (p={r['vr_mid']['p']:.3g}), wrong layer "
          f"{r['vr_mid']['wl']:+.1%}, VR start {r['vr_start']['rel']:+.1%}, cover95 drop mid {r['vr_mid']['cov_drop']:+.2f} / start "
          f"{r['vr_start']['cov_drop']:+.2f} -> {E['rule']['verdict']}", flush=True)


if __name__ == "__main__":
    if "convert" in sys.argv:
        convert_test2()
    verdict("flat_test2")
    verdict("flat_test")          # already seen on 6 Dec - reported, flagged
