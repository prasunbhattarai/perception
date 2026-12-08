"""A2 (8 Dec 2026): the learned hidden-state model vetoes implausible RE-APPEARANCE claims.

A re-appearance claim = a point the filter did not use last frame that the tracker (TAPNext++ + sceptical gate) now
claims as observed. Wrong ones (the tracker latching onto the wrong layer) pull the filter onto the wrong layer. The veto
runs the model with those claims masked out and drops a claim farther than T spacings from ALL K hypotheses
(variant "ens": also farther than T from the ensemble mean). Code: studies/hidden_model.veto, enkf 'veto' hook.

Base system = the shipped SDK setting: A1 + resample 0.25 + gates (min_obs 10, gap 1.0).

Steps (written before running):
  diag   dev 70, both protocols, veto in log-only mode (= the dev baseline of the base system). Per claim: distance to
         the nearest hypothesis, to the ensemble mean, and the claim's true error. "Bad" claim = true error > 1.5
         spacings. For each variant (model / ens) pick the T in {0.5, 0.75, ..., 4} maximising
         (share of bad claims vetoed - share of good claims vetoed) on dev vr_mid; drop a variant if that gap < 0.15
         (no useful separation -> A2 stops here).
  tune   the (<= 2) candidates on dev, both protocols. Keep those passing on dev vs the base system: wrong layer (mid)
         lower; median hidden not worse by > 1% (both); mean not worse (both); <= 5% of garments > 50% worse (both).
         Choose the lowest dev mid wrong layer.
  test   ONE opening of test_fold2 for the chosen one. Adopt into the SDK if: the full pre-set rule + tail guard vs no
         model holds AND vs the base system (A1 + gates, acc_plan.json test_fold2, same seeds) wrong layer is lower on
         mid and median hidden is not worse by > 1% on both protocols.
Results: studies/results/a2_veto.json; log studies/a2_veto_log.txt.
Usage: python -I studies/a2_veto.py diag | tune | test | all
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_model as H
import acc_plan as A                     # registers the A1 / R0 weights in H.MODEL

RES = os.path.join(H.ROOT, "studies", "results", "a2_veto.json")
TAG = "TAPNext++ + sceptical"; ARM, BETA = "A1", 0.25
BAD = 1.5
TS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]


def base():
    H.PLUG_MODE = "resample"; H.GATE_MIN_OBS, H.GATE_GAP = 10, 1.0
    H.VETO_T, H.VETO_ENS, H.VETO_LOG = None, False, None


def load():
    return json.load(open(RES)) if os.path.exists(RES) else {}


def save(res):
    json.dump(res, open(RES, "w"), indent=1)


def summ(rows, wl):
    h = [r["err_hidden"] for r in rows]
    return dict(per_clip=h, wrong_layer=wl, cover95=float(np.nanmean([r.get("cover95", np.nan) for r in rows])))


def cmp(ref, new):
    a, b = np.array(ref["per_clip"]), np.array(new["per_clip"]); r = b / a - 1
    return dict(median_rel=float(np.median(b) / np.median(a) - 1), mean_rel=float(b.mean() / a.mean() - 1),
                share_50=float((r > 0.5).mean()), wl_rel=float(new["wrong_layer"] / ref["wrong_layer"] - 1),
                cover_drop=float(ref["cover95"] - new["cover95"]))


def diag():
    res = load(); D = res.setdefault("dev_base", {}); L = res.setdefault("dev_claims", {})
    for ds in ("vr_mid", "vr_start"):
        if ds in D:
            continue
        base(); H.VETO_LOG = []
        rows, wl = H.tracker_run(ARM, BETA, ds, TAG, "dev", name_extra="_a2_diag")
        D[ds] = summ(rows, wl); L[ds] = H.VETO_LOG; H.VETO_LOG = None; save(res)
        print(f"DEV base {ds}: median hidden {np.median(D[ds]['per_clip']):.3f} wrong layer {wl:.1%} cover {D[ds]['cover95']:.2f} "
              f"| {len(L[ds])} re-appearance claims", flush=True)
    sel = {}
    for ds in ("vr_mid", "vr_start"):
        c = np.array(L[ds]); dm, de, er = c[:, 0], c[:, 1], c[:, 2]; bad = er > BAD
        print(f"{ds}: {len(c)} claims, bad (true error > {BAD} sp) {bad.mean():.1%}; median dist to nearest hypothesis "
              f"bad {np.median(dm[bad]):.2f} / good {np.median(dm[~bad]):.2f} sp", flush=True)
        for v in ("model", "ens"):
            best = None
            for T in TS:
                drop = (dm > T) & ((de > T) if v == "ens" else True)
                gap = drop[bad].mean() - drop[~bad].mean()
                print(f"  {v:5s} T {T:4.2f}: vetoes {drop[bad].mean():5.1%} of bad, {drop[~bad].mean():5.1%} of good (gap {gap:+.2f})", flush=True)
                if ds == "vr_mid" and (best is None or gap > best[1]):
                    best = (T, float(gap))
            if ds == "vr_mid":
                sel[v] = best
    cand = {v: b[0] for v, b in sel.items() if b[1] >= 0.15}
    res["candidates"] = cand; res["separation"] = sel; save(res)
    print(f"CANDIDATES (gap >= 0.15 on dev mid): {cand or 'none -> A2 stops'}", flush=True)
    return cand


def tune():
    res = load(); cand = res.get("candidates") or {}; T_ = res.setdefault("dev_tune", {}); B = res["dev_base"]
    for v, T in cand.items():
        for ds in ("vr_mid", "vr_start"):
            key = f"{v}_T{T}_{ds}"
            if key in T_:
                continue
            base(); H.VETO_T, H.VETO_ENS = T, (v == "ens")
            rows, wl = H.tracker_run(ARM, BETA, ds, TAG, "dev", name_extra=f"_a2_{v}_{T}")
            T_[key] = summ(rows, wl); T_[key].update(cmp(B[ds], T_[key])); save(res)
            d = T_[key]
            print(f"DEV {key} vs base: median {d['median_rel']:+.1%} mean {d['mean_rel']:+.1%} >50% {d['share_50']:.0%} "
                  f"wrong layer {d['wl_rel']:+.1%} cover drop {d['cover_drop']:+.2f}", flush=True)
    base()
    ok = []
    for v, T in cand.items():
        m, s = T_[f"{v}_T{T}_vr_mid"], T_[f"{v}_T{T}_vr_start"]
        if m["wl_rel"] < 0 and all(x["median_rel"] <= 0.01 and x["mean_rel"] <= 0 and x["share_50"] <= 0.05 for x in (m, s)):
            ok.append((m["wrong_layer"], v, T))
    res["chosen"] = None if not ok else dict(variant=min(ok)[1], T=min(ok)[2]); save(res)
    print(f"CHOSEN on dev: {res['chosen'] or 'none passes -> A2 stops'}", flush=True)
    return res["chosen"]


def test():
    from scipy.stats import wilcoxon

    res = load(); ch = res["chosen"]; T2 = res.setdefault("test_fold2", {})
    E = json.load(open(A.RES))["test_fold2"]
    for ds in ("vr_mid", "vr_start"):
        if ds in T2:
            continue
        base(); H.VETO_T, H.VETO_ENS = ch["T"], ch["variant"] == "ens"
        rows, wl = H.tracker_run(ARM, BETA, ds, TAG, "test_fold2", name_extra=f"_a2_t2")
        fr = H.BENCH.get("frames", []); a = np.array([f[2] for f in fr])
        T2[ds] = summ(rows, wl); T2[ds]["bench"] = dict(mean_err_all_cm=float(a.mean()), acc_5cm=float((a < 5).mean()))
        save(res)
    base()
    out = {}
    for ds in ("vr_mid", "vr_start"):
        none, a1 = E[f"none_{ds}"], E[f"A1_{ds}"]
        vn, va = cmp(none, T2[ds]), cmp(a1, T2[ds])
        p = float(wilcoxon(T2[ds]["per_clip"], none["per_clip"], alternative="less").pvalue)
        out[ds] = dict(vs_none=vn, vs_A1=va, p_vs_none=p)
        print(f"TEST_FOLD2 {ds}: vs none median {vn['median_rel']:+.1%} (p={p:.2g}) mean {vn['mean_rel']:+.1%} >50% {vn['share_50']:.0%} "
              f"wrong layer {vn['wl_rel']:+.1%} cover drop {vn['cover_drop']:+.2f} | vs A1+gates median {va['median_rel']:+.1%} "
              f"wrong layer {va['wl_rel']:+.1%} | all-point {T2[ds]['bench']['mean_err_all_cm']:.2f} cm", flush=True)
    m, s = out["vr_mid"], out["vr_start"]
    rule = (m["vs_none"]["wl_rel"] <= -0.10 and m["vs_none"]["median_rel"] <= -0.03 and m["p_vs_none"] < 0.05
            and s["vs_none"]["median_rel"] <= 0.02 and all(x["vs_none"]["cover_drop"] <= 0.03 for x in (m, s)))
    tail = all(x["vs_none"]["mean_rel"] <= 0 and x["vs_none"]["share_50"] <= 0.05 for x in (m, s))
    better = m["vs_A1"]["wl_rel"] < 0 and all(x["vs_A1"]["median_rel"] <= 0.01 for x in (m, s))
    res["verdict"] = dict(rule=rule, tail_guard=tail, better_than_A1_gates=better, adopt=bool(rule and tail and better), detail=out)
    save(res)
    print(f"VERDICT A2 ({ch}): rule {rule}, tail guard {tail}, better than A1+gates {better} -> "
          f"{'ADOPT' if rule and tail and better else 'NOT ADOPTED'}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("diag", "all"):
        c = diag()
        if cmd == "all" and not c:
            sys.exit(0)
    if cmd in ("tune", "all"):
        c = tune()
        if cmd == "all" and not c:
            sys.exit(0)
    if cmd in ("test", "all"):
        test()
