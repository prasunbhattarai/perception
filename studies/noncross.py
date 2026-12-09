"""Non-crossing constraint (9 Dec 2026; rank 1 of reports/Motion model decision 2026-12-09.md).

Why: 3 Dec go-check (studies/research_cross.py, dev 70): estimates that ended on the OTHER side of a nearby layer
carry 36-37% of wrong-layer error and 22-23% of ALL hidden error. Source: CDCPD2 (arXiv 2011.00627, eq. 23) side
memory.

Algorithm (filter-side, uses only the filter's own estimates; enkf 'noncross' hook, after the hidden-state model):
  pairs  (i, j): i hidden now, j any particle, near in 3-D (|m_i - m_j| < R_NEAR, ensemble means) and far along the
         cloth (geodesic > G_FAR spacings): j's layer is "another layer" for i.
  normal n_j: PCA normal of j's cloth neighbours (geodesic < 1.6) at the ensemble mean, oriented consistently over time
         (first toward the camera axis, then agreeing with the previous frame).
  memory side s_ij = sign((m_i - m_j) . n_j) taken from the PREVIOUS frame's output when the pair forms, kept while
         the pair stays within 1.5 R_NEAR; dropped after.
  enforce  for every member, if s_ij * (x_i - x_j) . n_j < THICK, move x_i along n_j to s_ij * THICK (one pass,
         pairs in order of depth of violation; a particle takes the largest correction among its pairs).
Grid (pre-set): THICK in {0.1, 0.3} spacings x R_NEAR in {1.0, 1.5}; G_FAR = 3 (the wrong-layer definition).
Base system: the shipped SDK setting (A1 + resample 0.25 + gates). Reference for the dev rule: a2_veto.json dev_base
(same seeds, same garments).
Dev selection (pre-set; decision doc): among settings with VR-mid median <= -3% vs base (Wilcoxon p < 0.05), VR start
median not worse (<= +1%), tail guard (mean not worse, <= 5% of garments > 50% worse, both protocols) and wrong layer
not worse on either protocol: the lowest VR-mid median. Then ONE opening of test_fold2: the same rule vs A1 + gates
(acc_plan.json test_fold2) plus the full pre-set rule + tail guard vs no model.
Results: studies/results/noncross.json; log studies/noncross_log.txt. Usage: python -I studies/noncross.py tune | test
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_model as H
import acc_plan as A                     # registers the A1 weights in H.MODEL

RES = os.path.join(H.ROOT, "studies", "results", "noncross.json")
TAG = "TAPNext++ + sceptical"; ARM, BETA = "A1", 0.25
GRID = [(0.1, 1.0), (0.3, 1.0), (0.1, 1.5), (0.3, 1.5)]
G_FAR = 3.0


def make_noncross(G, thick, rnear, gfar=G_FAR, truth=None, oracle_side=False):
    """G: (Q, Q) geodesic distances between the filter's particles (spacings). Returns the enkf 'noncross' hook."""
    Q = len(G); G = np.where(np.isfinite(G), G, 1e9)
    nbrs = [np.flatnonzero(G[k] < 1.6) for k in range(Q)]
    far = G > gfar
    st = dict(prev=None, nprev=None, mem={}, stats=dict(pairs=0, fixes=0, formed=0, side_agree=0))

    def normals(X, idx):
        out = np.zeros((len(idx), 3))
        for a, k in enumerate(idx):
            nb = nbrs[k]
            if len(nb) >= 3:
                P = X[nb] - X[nb].mean(0); n = np.linalg.svd(P, full_matrices=False)[2][-1]
            else:
                n = np.array([0.0, 0.0, 1.0])
            ref = st["nprev"][k] if st["nprev"] is not None and np.isfinite(st["nprev"][k]).all() else np.array([0.0, 0.0, 1.0])
            out[a] = n if n @ ref >= 0 else -n
        return out

    def hook(t, ens, vis):
        m = ens.mean(0); hid = np.flatnonzero(~vis)
        nall = np.full((Q, 3), np.nan)
        if len(hid) and st["prev"] is not None:
            D = np.linalg.norm(m[hid][:, None] - m[None], axis=-1)              # (h, Q)
            near = (D < rnear) & far[hid]
            keep = (D < 1.5 * rnear) & far[hid]
            mem = {}
            js = np.unique(np.flatnonzero(keep.any(0)))
            if len(js):
                nall[js] = normals(m, js)
            for a, i in enumerate(hid):
                for j in np.flatnonzero(keep[a]):
                    key = (int(i), int(j))
                    if key in st["mem"]:
                        mem[key] = st["mem"][key]
                    elif near[a, j]:                                            # new pair: side from the previous frame
                        s = np.sign((st["prev"][i] - st["prev"][j]) @ nall[j])
                        if s != 0:
                            mem[key] = s
                            if truth is not None:                               # diagnostic: is the remembered side right?
                                X = truth(t - 1); nb = nbrs[j]; P = X[nb] - X[nb].mean(0)
                                nt = np.linalg.svd(P, full_matrices=False)[2][-1] if len(nb) >= 3 else nall[j]
                                nt = nt if nt @ nall[j] >= 0 else -nt
                                st["stats"]["formed"] += 1
                                st["stats"]["side_agree"] += int(np.sign((X[i] - X[j]) @ nt) == s)
                                if oracle_side:                                 # upper bound: remember the TRUE side
                                    mem[key] = float(np.sign((X[i] - X[j]) @ nt)) or s
            st["mem"] = mem; st["stats"]["pairs"] += len(mem)
            if mem:
                ens = ens.copy()
                corr = np.zeros((ens.shape[0], Q, 3)); best = np.zeros((ens.shape[0], Q))
                for (i, j), s in mem.items():
                    n = nall[j]
                    d = ((ens[:, i] - ens[:, j]) @ n) * s                       # (Ne,) signed distance on its side
                    v = d < thick
                    if v.any():
                        amt = thick - d                                         # > 0 where violated
                        upd = v & (amt > best[:, i])
                        best[upd, i] = amt[upd]; corr[upd, i] = (s * amt[upd])[:, None] * n[None]
                fix = best > 0
                if fix.any():
                    ens = ens + corr; st["stats"]["fixes"] += int(fix.sum())
        st["prev"] = ens.mean(0)
        st["nprev"] = np.where(np.isfinite(nall), nall, st["nprev"] if st["nprev"] is not None else np.nan)
        return ens
    hook.stats = st["stats"]
    return hook


def run_arm(thick, rnear, split, ds, name):
    """tracker_run with the shipped setting + the non-crossing hook (per-episode build wrapper)."""
    from perception.data import vr
    orig = vr.build; d = vr.load(split); stats = []

    def build(dd, e, protocol, rng):
        ep = orig(dd, e, protocol, rng)
        if ep is None:
            return None
        nodes = np.asarray(ep.meta["nodes"]); G = dd["geo"][e].astype(np.float64)[np.ix_(nodes, nodes)]
        hk = make_noncross(G, thick, rnear); ep.meta["noncross"] = hk; stats.append(hk.stats)
        return ep
    vr.build = build
    H.PLUG_MODE = "resample"; H.GATE_MIN_OBS, H.GATE_GAP = 10, 1.0
    try:
        rows, wl = H.tracker_run(ARM, BETA, ds, TAG, split, name_extra=name)    # tracker_run wraps vr.build again
    finally:
        vr.build = orig
    fr = H.BENCH.get("frames", []); a = np.array([f[2] for f in fr]) if fr else np.zeros(0)
    return dict(per_clip=[r["err_hidden"] for r in rows], wrong_layer=wl,
                cover95=float(np.nanmean([r.get("cover95", np.nan) for r in rows])),
                pairs=int(sum(s["pairs"] for s in stats)), fixes=int(sum(s["fixes"] for s in stats)),
                bench=dict(mean_err_all_cm=float(a.mean()) if len(a) else None, acc_5cm=float((a < 5).mean()) if len(a) else None))


def cmp(ref, new):
    from scipy.stats import wilcoxon
    a, b = np.array(ref["per_clip"]), np.array(new["per_clip"]); r = b / a - 1
    return dict(median_rel=float(np.median(b) / np.median(a) - 1), mean_rel=float(b.mean() / a.mean() - 1),
                share_50=float((r > 0.5).mean()), worst=float(r.max()), wl_diff=float(new["wrong_layer"] - ref["wrong_layer"]),
                cover_drop=float(ref["cover95"] - new["cover95"]),
                p=float(wilcoxon(b, a, alternative="less").pvalue) if np.any(a != b) else 1.0)


def passes_vs(c_mid, c_start):
    return (c_mid["median_rel"] <= -0.03 and c_mid["p"] < 0.05 and c_start["median_rel"] <= 0.01
            and all(c["mean_rel"] <= 0 and c["share_50"] <= 0.05 and c["wl_diff"] <= 0 for c in (c_mid, c_start)))


def load():
    return json.load(open(RES)) if os.path.exists(RES) else {}


def tune():
    res = load(); D = res.setdefault("dev", {})
    base = json.load(open(os.path.join(H.ROOT, "studies", "results", "a2_veto.json")))["dev_base"]
    for th, rn in GRID:
        for ds in ("vr_mid", "vr_start"):
            key = f"T{th}_R{rn}_{ds}"
            if key in D:
                continue
            D[key] = run_arm(th, rn, "dev", ds, f"_nc_T{th}_R{rn}")
            D[key]["vs_base"] = cmp(base[ds], D[key]); json.dump(res, open(RES, "w"), indent=1)
            c = D[key]["vs_base"]
            print(f"DEV {key} vs A1+gates: median {c['median_rel']:+.1%} (p={c['p']:.2g}) mean {c['mean_rel']:+.1%} "
                  f">50% {c['share_50']:.0%} worst {c['worst']:+.0%} wrong layer {D[key]['wrong_layer']:.1%} ({c['wl_diff']*100:+.1f} pt) "
                  f"cover drop {c['cover_drop']:+.2f} | pairs {D[key]['pairs']} fixes {D[key]['fixes']}", flush=True)
    ok = [(D[f"T{th}_R{rn}_vr_mid"]["vs_base"]["median_rel"], th, rn) for th, rn in GRID
          if passes_vs(D[f"T{th}_R{rn}_vr_mid"]["vs_base"], D[f"T{th}_R{rn}_vr_start"]["vs_base"])]
    res["chosen"] = None if not ok else dict(thick=min(ok)[1], rnear=min(ok)[2]); json.dump(res, open(RES, "w"), indent=1)
    print(f"CHOSEN on dev: {res['chosen'] or 'none passes -> not adopted, test set not opened'}", flush=True)
    return res["chosen"]


def test():
    res = load(); ch = res["chosen"]; T = res.setdefault("test_fold2", {})
    E = json.load(open(A.RES))["test_fold2"]
    for ds in ("vr_mid", "vr_start"):
        if ds not in T:
            T[ds] = run_arm(ch["thick"], ch["rnear"], "test_fold2", ds, "_nc_t2"); json.dump(res, open(RES, "w"), indent=1)
    vA = {ds: cmp(E[f"A1_{ds}"], T[ds]) for ds in T}; vN = {ds: cmp(E[f"none_{ds}"], T[ds]) for ds in T}
    rule = (vN["vr_mid"]["wl_diff"] / E["none_vr_mid"]["wrong_layer"] <= -0.10 and vN["vr_mid"]["median_rel"] <= -0.03
            and vN["vr_mid"]["p"] < 0.05 and vN["vr_start"]["median_rel"] <= 0.02 and all(v["cover_drop"] <= 0.03 for v in vN.values()))
    tail = all(v["mean_rel"] <= 0 and v["share_50"] <= 0.05 for v in vN.values())
    better = passes_vs(vA["vr_mid"], vA["vr_start"])
    res["verdict"] = dict(vs_A1=vA, vs_none=vN, rule=rule, tail_guard=tail, better_than_A1_gates=better, adopt=bool(rule and tail and better))
    json.dump(res, open(RES, "w"), indent=1)
    for ds in ("vr_mid", "vr_start"):
        print(f"TEST_FOLD2 {ds}: vs A1+gates median {vA[ds]['median_rel']:+.1%} (p={vA[ds]['p']:.2g}) mean {vA[ds]['mean_rel']:+.1%} "
              f"wrong layer {vA[ds]['wl_diff']*100:+.1f} pt | vs none median {vN[ds]['median_rel']:+.1%} | all-point {T[ds]['bench']['mean_err_all_cm']:.2f} cm", flush=True)
    print(f"VERDICT non-crossing {ch}: rule {rule}, tail {tail}, better than A1+gates {better} -> {'ADOPT' if rule and tail and better else 'NOT ADOPTED'}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "tune"
    if cmd == "tune":
        c = tune()
    elif cmd == "test":
        test()
    elif cmd == "all":
        if tune():
            test()
