"""10 Dec 2026: audit of the official-split head-to-head (studies/official_bench.py; 2.21 / 2.36 cm), user-requested.

checks (no runs):
  1. leakage: official-TEST garments vs every training set of the official models (official_train, official_val20)
  2. tuning contact: official-TEST garments that were in any set we tuned / selected on (dev, val, test_all, test_fold2);
     official result recomputed WITHOUT them (per-video moving-frame means)
  3. coverage: share of each garment's 225 particles we score (only particles visible at t0 are tracked; the papers
     score the whole surface incl. never-seen parts)
ablations (official test, official models, shipped setting; the published methods get NO hand information):
  hands_noise1 / hands_noise2 : true hand grasp positions + Gaussian noise sigma 1 / 2 cm (a hand tracker)
  hands_off                   : no hand information at all (no grasp flags)
Usage: python -I studies/official_audit.py checks | ablate | table      (log studies/official_audit_log.txt)
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_model as H
import official_bench as OB

ROOT = H.ROOT; VR = OB.VR
RES = os.path.join(ROOT, "studies", "results", "official_audit.json")
names_of = lambda sp: [str(n) for n in np.load(os.path.join(VR, f"{sp}.npz"))["names"]]
gid = lambda n: n.split("_")[1]


def checks():
    res = json.load(open(RES)) if os.path.exists(RES) else {}
    test = names_of(OB.TEST); tg = {gid(n) for n in test}
    leak = {sp: sorted(tg & {gid(n) for n in names_of(sp)}) for sp in ("official_train", "official_val20")}
    touched = {sp: sorted(tg & {gid(n) for n in names_of(sp)}) for sp in ("dev", "val", "test_all", "test_fold2")}
    tset = set().union(*map(set, touched.values()))
    ob = json.load(open(OB.RES)); out = {}
    for ds in ("vr_start", "vr_mid"):
        for arm in ("none", "A1off"):
            pv = np.array(ob[f"{arm}_{ds}"]["per_video_moving_cm"])
            keep = np.array([gid(n) not in tset for n in test])
            out[f"{arm}_{ds}"] = dict(all=float(pv.mean()), untouched=float(pv[keep].mean()), n_untouched=int(keep.sum()))
    z = np.load(os.path.join(VR, f"{OB.TEST}.npz")); L = z["length"]; vis = z["vis"]
    cov = {"start": [], "mid": []}
    for e in range(len(L)):
        for p, t0 in (("start", 0), ("mid", int(0.4 * L[e]))):
            cov[p].append(float(vis[e, t0].mean()))
    res["checks"] = dict(leak=leak, touched=touched, n_touched=len(tset), per_video_means=out,
                         coverage={p: dict(mean=float(np.mean(v)), min=float(np.min(v)), max=float(np.max(v))) for p, v in cov.items()})
    json.dump(res, open(RES, "w"), indent=1)
    print("1. LEAKAGE official-test garments found in:", {k: len(v) for k, v in leak.items()})
    print("2. official-test garments touched by our tuning/selection sets:", {k: len(v) for k, v in touched.items()}, f"-> {len(tset)} distinct")
    for k, v in out.items():
        print(f"   {k}: per-video mean {v['all']:.3f} cm (all 95) vs {v['untouched']:.3f} cm ({v['n_untouched']} never touched)")
    for p, v in res["checks"]["coverage"].items():
        print(f"3. COVERAGE {p}: we score {v['mean']:.0%} of the 225 particles on average (min {v['min']:.0%}, max {v['max']:.0%})")


ABL = {"hands_noise1": dict(sigma_cm=1.0), "hands_noise2": dict(sigma_cm=2.0), "hands_off": dict(off=True)}


def ablate():
    import time
    from perception.data import vr
    import rev2_train as R2
    R2.MODEL["A"] = OB.MOTION; H.MODEL["A1off"] = os.path.join(ROOT, "experiments", "results", "acc_A1off.pt")
    z = np.load(os.path.join(VR, f"{OB.TEST}.npz")); X = z["X"]; names = [str(n) for n in z["names"]]
    eps = [i for i, n in enumerate(names) if OB.has_replays(n)]
    res = json.load(open(RES)) if os.path.exists(RES) else {}; A = res.setdefault("ablations", {})
    for tag, a in ABL.items():
        for ds in ("vr_start", "vr_mid"):
            key = f"{tag}_{ds}"
            if key in A:
                continue
            orig = vr.build

            def build(dd, e, protocol, rng, _a=a):
                ep = orig(dd, e, protocol, rng)
                if ep is None:
                    return None
                if _a.get("off"):
                    ep.gf = np.zeros_like(ep.gf)
                else:
                    s = _a["sigma_cm"] / (float(dd["spacing"][e]) * 100.0)          # cm -> spacings
                    r = np.random.default_rng(10_000 + e)
                    ep.g = ep.g + s * r.standard_normal(ep.g.shape) * np.asarray(ep.gf, bool)[..., None]
                return ep
            vr.build = build
            try:
                H.PLUG_MODE = "resample"; H.GATE_MIN_OBS, H.GATE_GAP = 10, 1.0
                t0 = time.time()
                rows, wl = H.tracker_run("A1off", 0.25, ds, "TAPNext++ + sceptical", OB.TEST, episodes=eps, name_extra=f"_audit_{tag}")
            finally:
                vr.build = orig
            fr = H.BENCH.get("frames", [])
            mv = np.array([np.linalg.norm(X[e, t] - X[e, t - 1], axis=1).mean() > OB.MOVE_THR for e, t, _, _ in fr])
            a_ = np.array([f[2] for f in fr])
            A[key] = dict(mean_cm=float(a_[mv].mean()), a3=float((a_[mv] < 3).mean()), a5=float((a_[mv] < 5).mean()),
                          wrong_layer=wl, minutes=(time.time() - t0) / 60)
            json.dump(res, open(RES, "w"), indent=1)
            r = A[key]; print(f"ABLATION {key}: mean {r['mean_cm']:.3f} cm, A3 {r['a3']:.1%}, A5 {r['a5']:.1%}, wrong layer {wl:.1%} ({r['minutes']:.1f} min)", flush=True)
    table()


def table():
    res = json.load(open(RES)); ob = json.load(open(OB.RES))
    print("\nofficial test, with hidden-state model (moving frames): mean cm / A3 / A5")
    for ds in ("vr_start", "vr_mid"):
        b = ob[f"A1off_{ds}"]["moving"]; print(f"  {ds} true hands (reported): {b['mean_cm']:.2f} / {b['a3']:.1%} / {b['a5']:.1%}")
        for tag in ABL:
            r = res.get("ablations", {}).get(f"{tag}_{ds}")
            if r:
                print(f"  {ds} {tag:13s}: {r['mean_cm']:.2f} / {r['a3']:.1%} / {r['a5']:.1%}")


if __name__ == "__main__":
    {"checks": checks, "ablate": ablate, "table": table}[sys.argv[1]]()
