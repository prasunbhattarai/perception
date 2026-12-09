"""9 Dec 2026: (1) stack the 3-model motion ensemble on the shipped hidden-state setting; (2) re-validate the shipped
setting on CLEAN data.

Why (2): the motion model (pfvr_p5_train_tshirt_nodev.pt, 672 garments) was trained on all 70 test_fold2 garments, so
the 8 Dec test_fold2 numbers are not fully held-out. The reserved set test_all (208) and dev (70) are excluded from
every model's training (motion model, the 2 extra ensemble models, A1).

Arms (TAPNext++ + sceptical):
  BASE  A1 + resample 0.25 + gates (the shipped SDK setting)
  MIX   BASE + the 3-model motion ensemble (member i moved by model i % 3; studies/research_mix.py models)
Steps (rules written before running):
  dev     MIX vs BASE (a2_veto.json dev_base, same seeds). PASS: VR-mid median <= -3% (Wilcoxon p < 0.05), VR start
          median <= +1%, mean not worse and <= 5% of garments > 50% worse on both, wrong layer not worse on both.
  test    test_all 208 (used once before, 7 Dec, for v1):
          BASE always: the clean re-validation of the shipped setting vs none (final_test.json, same tracker) under
          the full pre-set rule + tail guard, and clean benchmark numbers (all-point mean error cm, % frames < 5 cm).
          MIX only if dev passed: the same rule, plus better than BASE (rule as in dev).
Results: studies/results/ens_combo.json; log studies/ens_combo_log.txt. Usage: python -I studies/ens_combo.py dev | test | all
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_model as H
import acc_plan as A                     # registers the A1 weights in H.MODEL

RES = os.path.join(H.ROOT, "studies", "results", "ens_combo.json")
TAG = "TAPNext++ + sceptical"; ARM, BETA = "A1", 0.25
MIX = ["experiments/results/pfvr_rest_nodev.pt", "experiments/results/pfvr_rest_v2_nodev.pt"]


def run(split, ds, mix):
    H.PLUG_MODE = "resample"; H.GATE_MIN_OBS, H.GATE_GAP = 10, 1.0; H.MODEL_MIX = MIX if mix else None
    try:
        rows, wl = H.tracker_run(ARM, BETA, ds, TAG, split, name_extra=f"_ens_{'mix' if mix else 'base'}")
    finally:
        H.MODEL_MIX = None
    fr = H.BENCH.get("frames", []); a = np.array([f[2] for f in fr])
    return dict(per_clip=[r["err_hidden"] for r in rows], wrong_layer=wl,
                cover95=float(np.nanmean([r.get("cover95", np.nan) for r in rows])),
                bench=dict(mean_err_all_cm=float(a.mean()), acc_3cm=float((a < 3).mean()), acc_5cm=float((a < 5).mean())))


def cmp(ref, new):
    from scipy.stats import wilcoxon
    a, b = np.array(ref["per_clip"]), np.array(new["per_clip"]); r = b / a - 1
    return dict(median_rel=float(np.median(b) / np.median(a) - 1), mean_rel=float(b.mean() / a.mean() - 1),
                share_50=float((r > 0.5).mean()), worst=float(r.max()), wl_rel=float(new["wrong_layer"] / ref["wrong_layer"] - 1),
                cover_drop=float(ref["cover95"] - new["cover95"]), better_on=float((b < a).mean()),
                p=float(wilcoxon(b, a, alternative="less").pvalue))


def stack_pass(m, s):
    return (m["median_rel"] <= -0.03 and m["p"] < 0.05 and s["median_rel"] <= 0.01
            and all(x["mean_rel"] <= 0 and x["share_50"] <= 0.05 and x["wl_rel"] <= 0 for x in (m, s)))


def full_rule(m, s):
    rule = m["wl_rel"] <= -0.10 and m["median_rel"] <= -0.03 and m["p"] < 0.05 and s["median_rel"] <= 0.02 and all(x["cover_drop"] <= 0.03 for x in (m, s))
    tail = all(x["mean_rel"] <= 0 and x["share_50"] <= 0.05 for x in (m, s))
    return rule, tail


def load():
    return json.load(open(RES)) if os.path.exists(RES) else {}


def say(tag, c):
    print(f"{tag}: median {c['median_rel']:+.1%} (p={c['p']:.2g}, better on {c['better_on']:.0%}) mean {c['mean_rel']:+.1%} "
          f">50% {c['share_50']:.0%} worst {c['worst']:+.0%} wrong layer {c['wl_rel']:+.1%} cover drop {c['cover_drop']:+.2f}", flush=True)


def cmd_dev():
    res = load(); D = res.setdefault("dev", {})
    base = json.load(open(os.path.join(H.ROOT, "studies", "results", "a2_veto.json")))["dev_base"]
    for ds in ("vr_mid", "vr_start"):
        if ds not in D:
            D[ds] = run("dev", ds, True); D[ds]["vs_base"] = cmp(base[ds], D[ds]); json.dump(res, open(RES, "w"), indent=1)
        say(f"DEV MIX vs BASE {ds}", D[ds]["vs_base"])
    res["dev_pass"] = bool(stack_pass(D["vr_mid"]["vs_base"], D["vr_start"]["vs_base"])); json.dump(res, open(RES, "w"), indent=1)
    print(f"DEV RULE (MIX stacked on BASE): {'PASS' if res['dev_pass'] else 'FAIL'}", flush=True)


def cmd_test():
    res = load(); T = res.setdefault("test_all", {})
    none = json.load(open(os.path.join(H.ROOT, "studies", "results", "final_test.json")))
    arms = ["BASE"] + (["MIX"] if res.get("dev_pass") else [])
    for arm in arms:
        for ds in ("vr_mid", "vr_start"):
            k = f"{arm}_{ds}"
            if k not in T:
                T[k] = run("test_all", ds, arm == "MIX"); json.dump(res, open(RES, "w"), indent=1)
    out = {}
    for arm in arms:
        vn = {ds: cmp(none[f"none_{ds}"], T[f"{arm}_{ds}"]) for ds in ("vr_mid", "vr_start")}
        for ds in vn:
            say(f"TEST_ALL {arm} vs none {ds}", vn[ds])
            b = T[f"{arm}_{ds}"]["bench"]
            print(f"   benchmark {arm} {ds}: all-point mean {b['mean_err_all_cm']:.2f} cm, < 3 cm {b['acc_3cm']:.1%}, < 5 cm {b['acc_5cm']:.1%}", flush=True)
        rule, tail = full_rule(vn["vr_mid"], vn["vr_start"]); out[arm] = dict(vs_none=vn, rule=rule, tail_guard=tail)
        print(f"RULE {arm} vs none on test_all: rule {rule}, tail guard {tail} -> {'WIN' if rule and tail else 'NO WIN'}", flush=True)
    if "MIX" in arms:
        vb = {ds: cmp(T[f"BASE_{ds}"], T[f"MIX_{ds}"]) for ds in ("vr_mid", "vr_start")}
        for ds in vb:
            say(f"TEST_ALL MIX vs BASE {ds}", vb[ds])
        out["MIX"]["vs_base"] = vb; out["MIX"]["adopt"] = bool(out["MIX"]["rule"] and out["MIX"]["tail_guard"] and stack_pass(vb["vr_mid"], vb["vr_start"]))
        print(f"MIX ADOPT: {out['MIX']['adopt']}", flush=True)
    res["verdict"] = out; json.dump(res, open(RES, "w"), indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("dev", "all"):
        cmd_dev()
    if cmd in ("test", "all"):
        cmd_test()
