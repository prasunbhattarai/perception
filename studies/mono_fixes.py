"""9 Dec 2026 evening (user-approved): software-only fixes for plain-camera depth (studies/mono_self.py, self-anchored
Depth Anything V2 Small). Baseline = the measured "self" setting (dev 3.29 / 3.67 cm).

Grid (studies/mono_self.FIX): slope_ema {0.5, 0.8} x res_ema {0, 0.5} x shrink {1, 0.5}  (base = 0.5 / 0 / 1).
RULE (written before any run):
  1. DEV: pick the config with the lowest mean of (start, mid) mean error on moving frames. It must beat the base by
     >= 3% on that mean, else STOP (not adopted).
  2. test_all (208 garments, never used to tune): chosen vs base, per-video mean error better on BOTH protocols,
     paired Wilcoxon p < 0.05 on at least one, <= 5% of garments more than 50% worse -> ADOPT, else NOT.
Usage: python -I studies/mono_fixes.py dev | confirm      (log studies/mono_fixes_log.txt)
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mono_self as MS, mono_depth_obs as MD

GRID = [dict(slope_ema=a, res_ema=b, shrink=c) for a in (0.5, 0.8) for b in (0.0, 0.5) for c in (1.0, 0.5)]
tag = lambda c: "self" if c == GRID[0] else f"fix_a{c['slope_ema']}_r{c['res_ema']}_s{c['shrink']}"


def run(split, configs):
    os.environ["MONO_SPLIT"] = split
    for c in configs:
        MS.FIX.update(c); os.environ["MONO_TAG"] = tag(c); MS.evaluate()


def score(E, k):
    return (E[f"{k}_vr_start"]["mean_cm"] + E[f"{k}_vr_mid"]["mean_cm"]) / 2


def dev():
    run("dev", GRID)
    res = json.load(open(MD.RES)); E = res["eval"]
    best = min((tag(c) for c in GRID), key=lambda k: score(E, k)); gain = 1 - score(E, best) / score(E, "self")
    res["fix_choice"] = dict(chosen=best if (best != "self" and gain >= 0.03) else None, gain=gain)
    json.dump(res, open(MD.RES, "w"), indent=1)
    for c in GRID:
        k = tag(c); print(f"DEV {k}: start {E[k + '_vr_start']['mean_cm']:.3f} / mid {E[k + '_vr_mid']['mean_cm']:.3f} cm, "
                          f"A5 {E[k + '_vr_start']['a5']:.1%} / {E[k + '_vr_mid']['a5']:.1%}", flush=True)
    print(f"DEV choice: {best} ({gain:+.1%} vs self) -> {'GO to test_all' if res['fix_choice']['chosen'] else 'STOP, not adopted'}", flush=True)


def confirm():
    from scipy.stats import wilcoxon
    res = json.load(open(MD.RES)); ch = res["fix_choice"]["chosen"]; assert ch
    c = next(g for g in GRID if tag(g) == ch)
    run("test_all", [GRID[0], c])
    res = json.load(open(MD.RES)); E = res["eval"]; out = {}
    for ds in ("vr_start", "vr_mid"):
        x, y = E[f"test_all__self_{ds}"], E[f"test_all__{ch}_{ds}"]; assert x["videos"] == y["videos"]
        a, b = np.array(x["per_video"]), np.array(y["per_video"])
        out[ds] = dict(rel=float(b.mean() / a.mean() - 1), p=float(wilcoxon(b, a).pvalue), worse50=float(np.mean(b / a - 1 > 0.5)),
                       base_cm=x["mean_cm"], fix_cm=y["mean_cm"], base_a5=x["a5"], fix_a5=y["a5"])
    win = all(o["rel"] < 0 and o["worse50"] <= 0.05 for o in out.values()) and any(o["p"] < 0.05 for o in out.values())
    res["fix_confirm"] = dict(config=ch, **out, verdict="ADOPT" if win else "NOT ADOPTED"); json.dump(res, open(MD.RES, "w"), indent=1)
    for d, o in out.items():
        print(f"TEST_ALL {d}: {o['base_cm']:.3f} -> {o['fix_cm']:.3f} cm ({o['rel']:+.1%}, p={o['p']:.3g}), A5 {o['base_a5']:.1%} -> {o['fix_a5']:.1%}, >50% worse {o['worse50']:.0%}", flush=True)
    print(f"RULE: {res['fix_confirm']['verdict']} ({ch})", flush=True)


if __name__ == "__main__":
    {"dev": dev, "confirm": confirm}[sys.argv[1]]()
