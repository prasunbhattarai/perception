"""9 Dec 2026: where do our bad frames come from? (official split, after studies/official_bench.py)

Our share of frames under 5 cm is 92.7% / 91.6% (start / mid) vs EPFL 2024's 97.9%. This re-runs the SAME setting as
the official run (A1off + gates, TAPNext++ + sceptical, official motion model; deterministic: same seeds, the means
are checked against official_bench.json) and logs per moving frame:
  err (mean over tracked points, cm), err_vis / err_hid (truly visible / hidden points), share hidden,
  tracker quality at that frame from the replay file: share of truly visible points the tracker reports with error
  >= 1 spacing ("bad claims"), share of hidden points it claims visible ("false visible"), share of visible points
  it does not report ("missed"); hand attached; frames since t0; true motion; garment.
Then for frames > 5 cm: how much of the error is on visible vs hidden points, how concentrated in few garments,
and how they differ from good frames. Measurement only: no tuning, no new model.
Usage: python -I studies/official_badframes.py run | report      (writes studies/results/official_badframes.npz/json)
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_model as H
import official_bench as OB

ROOT = H.ROOT
OUT = os.path.join(ROOT, "studies", "results", "official_badframes.npz")
REP = os.path.join(ROOT, "studies", "results", "official_badframes.json")
COLS = ("prot", "e", "t", "k", "err", "err_vis", "err_hid", "hid_share", "bad_claim", "false_vis", "missed",
        "hand", "motion", "wrong_layer", "spacing_cm")


class _Meta(dict):
    """ep.meta whose 'inspect' entry, when set by tracker_run, also calls our logger."""
    def __init__(self, d, log):
        super().__init__(d); self._log = log

    def __setitem__(self, k, v):
        if k == "inspect":
            f, log = v, self._log
            v = lambda t, ens, _f=f: (_f(t, ens), log(t, ens))
        super().__setitem__(k, v)


def run():
    from perception.data import vr
    import rev2_train as R2
    R2.MODEL["A"] = OB.MOTION; H.MODEL["A1off"] = os.path.join(ROOT, "experiments", "results", "acc_A1off.pt")
    z = np.load(os.path.join(OB.VR, f"{OB.TEST}.npz")); names = [str(n) for n in z["names"]]
    eps = [i for i, n in enumerate(names) if OB.has_replays(n)]
    rows = []
    for pi, ds in enumerate(("vr_start", "vr_mid")):
        orig = vr.build

        def build(dd, e, protocol, rng, _pi=pi):
            ep = orig(dd, e, protocol, rng)
            if ep is None:
                return None
            nodes = np.asarray(ep.meta["nodes"]); Xf = dd["X"][e].astype(np.float64); sp = float(dd["spacing"][e]) * 100
            Ds = dd["geo"][e].astype(np.float64)
            prot = "start" if ep.t0 == 0 else "mid"
            rz = np.load(os.path.join(OB.STEP2, f"tapnextpp__{ep.name}__pattern__{prot}_obs.npz")); P, V = rz["P"], rz["vis"]

            def log(t, ens):
                if t <= ep.t0 or np.linalg.norm(Xf[t] - Xf[t - 1], axis=1).mean() <= OB.MOVE_THR:
                    return
                tr = Xf[t][nodes]; err = np.linalg.norm(ens.mean(0) - tr, axis=1); vis = ep.V[t]
                k = t - ep.t0; Pk = P[k]; claim = V[k].astype(bool) & np.isfinite(Pk[:, 0])
                perr = np.linalg.norm(np.nan_to_num(Pk) - tr, axis=1)
                hid = np.flatnonzero(~vis); wl = 0.0
                if len(hid):
                    m = ens[:, hid].mean(0); own = err[hid]
                    dm = np.linalg.norm(m[:, None] - Xf[t][None], axis=-1); kk = dm.argmin(1)
                    wl = float(np.mean((Ds[nodes[hid], kk] > H.WRONG) & (dm.min(1) < own)))
                rows.append((_pi, e, t, k, err.mean() * sp, err[vis].mean() * sp if vis.any() else np.nan,
                             err[~vis].mean() * sp if (~vis).any() else np.nan, float((~vis).mean()),
                             float(np.mean(claim[vis] & (perr[vis] >= 1.0))) if vis.any() else np.nan,
                             float(np.mean(claim[~vis])) if (~vis).any() else np.nan,
                             float(np.mean(~claim[vis])) if vis.any() else np.nan,
                             float(bool(np.asarray(ep.gf[t]).any())), float(np.linalg.norm(Xf[t] - Xf[t - 1], axis=1).mean()), wl, sp))
            ep.meta = _Meta(ep.meta, log)
            return ep
        vr.build = build
        try:
            H.PLUG_MODE = "resample"; H.GATE_MIN_OBS, H.GATE_GAP = 10, 1.0
            H.tracker_run("A1off", 0.25, ds, "TAPNext++ + sceptical", OB.TEST, episodes=eps, name_extra="_official_diag")
        finally:
            vr.build = orig
        a = np.array([r for r in rows if r[0] == pi])
        ref = json.load(open(OB.RES))[f"A1off_{ds}"]["moving"]
        print(f"{ds}: {len(a)} moving frames, mean {a[:, 4].mean():.3f} cm (official run: {ref['frames']} frames, {ref['mean_cm']:.3f} cm)", flush=True)
    np.savez_compressed(OUT, rows=np.array(rows), cols=np.array(COLS), names=np.array(names))
    report()


def report():
    z = np.load(OUT); R = z["rows"]; C = {c: i for i, c in enumerate(z["cols"])}; names = z["names"]
    out = {}
    for pi, ds in enumerate(("start", "mid")):
        a = R[R[:, C["prot"]] == pi]; g = lambda c: a[:, C[c]]
        bad = g("err") >= 5; n = len(a)
        # 1. visible vs hidden contribution to the error in bad frames
        hs = g("hid_share"); ev = np.nan_to_num(g("err_vis")); eh = np.nan_to_num(g("err_hid"))
        cv, ch = (1 - hs) * ev, hs * eh                     # contributions to the frame mean (cm)
        # 2. concentration in garments
        ge = g("e").astype(int); per = {e: bad[ge == e].sum() for e in np.unique(ge)}
        top = sorted(per.items(), key=lambda kv: -kv[1]); cum = np.cumsum([v for _, v in top]) / max(bad.sum(), 1)
        n_g = len(per); g_any = sum(v > 0 for v in per.values())
        # 3. what-if (bookkeeping, not a prediction): share of frames under 5 cm if the bad frames' visible / hidden
        #    errors were as in the median good frame
        med_v, med_h = np.nanmedian(g("err_vis")[~bad]), np.nanmedian(g("err_hid")[~bad])
        fix_v = ((1 - hs) * np.where(bad, np.minimum(ev, med_v), ev) + ch) < 5
        fix_h = (cv + hs * np.where(bad, np.minimum(eh, med_h), eh)) < 5
        # 4. drop the worst garments
        drop = lambda k: float((~bad[~np.isin(ge, [e for e, _ in top[:k]])]).mean())
        comp = lambda c: dict(bad=float(np.nanmean(g(c)[bad])), good=float(np.nanmean(g(c)[~bad])))
        out[ds] = dict(frames=n, a5=float((~bad).mean()), n_bad=int(bad.sum()),
                       bad_err_cm=float(g("err")[bad].mean()),
                       bad_contrib_visible_cm=float(cv[bad].mean()), bad_contrib_hidden_cm=float(ch[bad].mean()),
                       garments=n_g, garments_with_bad=int(g_any),
                       top5_garments_share_of_bad=float(cum[min(4, len(cum) - 1)]), top10_share=float(cum[min(9, len(cum) - 1)]),
                       top_garments=[(str(names[e]), int(v), int((ge == e).sum())) for e, v in top[:8]],
                       a5_if_visible_fixed=float(fix_v.mean()), a5_if_hidden_fixed=float(fix_h.mean()),
                       a5_without_top5=drop(5), a5_without_top10=drop(10),
                       compare={c: comp(c) for c in ("hid_share", "bad_claim", "false_vis", "missed", "hand", "motion", "wrong_layer", "k")})
        o = out[ds]
        print(f"\n=== {ds}: {n} moving frames, A5 {o['a5']:.1%}, {o['n_bad']} frames >= 5 cm (mean {o['bad_err_cm']:.1f} cm)")
        print(f"  error in bad frames: visible points contribute {o['bad_contrib_visible_cm']:.2f} cm, hidden {o['bad_contrib_hidden_cm']:.2f} cm")
        print(f"  bad frames in {g_any} of {n_g} garments; worst 5 garments hold {o['top5_garments_share_of_bad']:.0%}, worst 10 {o['top10_share']:.0%}")
        print(f"  A5 without worst 5 garments {o['a5_without_top5']:.1%}, without worst 10 {o['a5_without_top10']:.1%}")
        print(f"  bookkeeping: A5 if bad frames' VISIBLE error were typical {o['a5_if_visible_fixed']:.1%}; if HIDDEN error were typical {o['a5_if_hidden_fixed']:.1%}")
        for c, v in o["compare"].items():
            print(f"  {c:12s} bad {v['bad']:.3f}  good {v['good']:.3f}")
        print("  worst garments (bad frames / moving frames):", o["top_garments"])
    json.dump(out, open(REP, "w"), indent=1)


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
