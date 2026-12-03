"""SDK step 1 (3 Dec 2026): whole-garment filter state inside the FULL 48-member EnKF (research direction D2a).

Today the filter state = particles visible at the protocol start ("tracked nodes"). N7 (single-member rollout, perfect
observations) found that estimating the WHOLE garment lowers hidden error on the tracked particles by 6.7% / 5.4% /
7.9% on VR start (dev / test / Tops) and 13–16% on VR-mid (partly oracle initialisation).

Variants (simulated-tracker reference configuration, current noise, dev 70; step4_layers configs):
  base         today: state = tracked nodes.
  full         state = all 225 garment particles; ONLY the tracked nodes are ever observed (untracked particles are
               marked never visible to the observation model); never-seen particles initialised at their frame-t0
               position. VR start: frame 0 is the flat template, so this initialisation is REALISTIC. VR-mid: it is
               an ORACLE (truth at t0) — upper bound.
  full_prior   VR-mid only, REALISTIC initialisation: never-seen particles placed by the flat template, rigidly aligned
               (Kabsch) to the tracked nodes' observed positions at t0.
Score: the project metric restricted to the TRACKED nodes — per frame, mean error of the ensemble mean over tracked
nodes that are truly hidden; time-averaged per episode; median over episodes; paired Wilcoxon vs base. Computed for
every variant (base too) through the filter's read-only inspect hook, and checked against the harness's own
err_hidden on base.
PREDICTION (written before the run): full on VR start −4 to −8%; full_prior on VR-mid −2 to +3%; full (oracle) on VR-mid
−8 to −15%.
PASS RULE: full on VR start ≥ 3% better (p < 0.05) AND full_prior on VR-mid not worse than +1% -> adopt the
whole-garment state as the SDK default for flat-start use.
Usage: python -I studies/sdk_fullstate.py run <vr_start|vr_mid> | table
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
import step4_layers as S4
from perception.data import vr
from perception.data.episode import Episode, park

OUT = os.path.join(ROOT, "studies", "results", "sdk_fullstate.json")
CACHE = os.path.join(ROOT, "studies", "results", "sdk_fullstate")


def kabsch(P0, P1):
    c0, c1 = P0.mean(0), P1.mean(0)
    U, S, Vt = np.linalg.svd((P0 - c0).T @ (P1 - c1))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, c1 - R @ c0


def make_build(variant, store, outdir=None):
    orig = vr.build

    def build(dd, e, protocol, rng):
        ep = orig(dd, e, protocol, rng)
        if ep is None:
            return None
        nodes = np.asarray(ep.meta["nodes"]); L = ep.L; t0 = ep.t0
        Xall = dd["X"][e][:L].astype(np.float64); Vtrue = dd["vis"][e][:L].astype(bool)
        if variant == "base":
            ep_ = ep; trk = np.arange(len(nodes)); Vt = ep.V
        else:
            N = Xall.shape[1]
            trk_mask = np.zeros(N, bool); trk_mask[nodes] = True
            V = Vtrue & trk_mask[None]                              # untracked particles are never observed
            Z = Xall + vr.R_OBS * rng.standard_normal(Xall.shape)
            Z[:, nodes] = ep.Z                                      # tracked: identical observations to base
            if variant == "full_prior":
                unseen = ~trk_mask
                R, tr = kabsch(Xall[0, nodes], ep.Z[t0])            # flat template -> observed tracked nodes at t0
                Z[t0, unseen] = Xall[0, unseen] @ R.T + tr
            ep_ = Episode(name=ep.name, X=Xall, V=V, Z=Z, g=ep.g, gf=ep.gf, t0=t0,
                          meta=dict(nodes=np.arange(N), depth=ep.meta["depth"], template=vr._template(dd, e, np.arange(N))))
            trk = nodes; Vt = Vtrue[:, nodes]
        errs = []

        def inspect(t, ens):
            h = np.flatnonzero(~Vt[t])
            if len(h):
                m = ens[:, trk[h]].mean(0)
                errs.append(float(np.linalg.norm(m - Xall[t, nodes[h]], axis=1).mean()))
            if outdir is not None and t == L - 1:                   # episode finished: persist (resumable)
                fn = os.path.join(outdir, f"{e}.json")
                json.dump(dict(ours=float(np.mean(errs)) if errs else None), open(fn + ".tmp", "w")); os.replace(fn + ".tmp", fn)
        ep_.meta["inspect"] = inspect
        store[ep.name] = errs
        return ep_
    return orig, build


def configs(ds):
    ref = S4.configs()[(ds, "simulated tracker")]
    vs = ["base", "full"] + (["full_prior"] if ds == "vr_mid" else [])
    return {v: dataclasses.replace(ref, name=f"sdkfull_{v}_{ds}") for v in vs}


def cmd_run(ds):
    """One harness call per configuration (data and model loaded once). The episode metric is written by the inspect
    hook at each episode's last frame, so a stopped run resumes from the episodes not yet on disk."""
    from perception.harness.runner import run
    for v, cfg in configs(ds).items():
        outdir = os.path.join(CACHE, f"{v}_{ds}"); os.makedirs(outdir, exist_ok=True)
        old = os.path.join(CACHE, f"{v}_{ds}.json")                    # first (slow) layout: migrate finished episodes
        if os.path.exists(old):
            for e_, r in json.load(open(old)).items():
                fn = os.path.join(outdir, f"{e_}.json")
                if r and not os.path.exists(fn):
                    json.dump(dict(ours=r["ours"], harness=r["harness"]), open(fn, "w"))
        todo = [e for e in cfg.episodes if not os.path.exists(os.path.join(outdir, f"{e}.json"))]
        if todo:
            orig, build = make_build(v, {}, outdir)
            vr.build = build
            try:
                rows, _ = run(dataclasses.replace(cfg, episodes=todo))[:2]
            finally:
                vr.build = orig
            for r in rows:                                              # harness metric, for the base-check only
                fn = os.path.join(outdir, f"{r['episode']}.json")
                if os.path.exists(fn):
                    x = json.load(open(fn)); x["harness"] = r["err_hidden"]; json.dump(x, open(fn, "w"))
        print(f"done {v} {ds}", flush=True)


def cmd_table():
    from scipy.stats import wilcoxon
    out = {}
    for ds in ("vr_mid", "vr_start"):
        R = {}
        for v in configs(ds):
            dd = os.path.join(CACHE, f"{v}_{ds}")
            if os.path.isdir(dd):
                R[v] = {f[:-5]: json.load(open(os.path.join(dd, f))) for f in os.listdir(dd) if f.endswith(".json")}
                R[v] = {e: r for e, r in R[v].items() if r.get("ours") is not None}
        if "base" not in R:
            continue
        b = R["base"]
        res = {"base": dict(n=len(b), median=float(np.median([r["ours"] for r in b.values()])),
                            harness_median=float(np.median([r["harness"] for r in b.values() if "harness" in r])),
                            ours_vs_harness_max_abs=float(max((abs(r["ours"] - r["harness"]) for r in b.values() if "harness" in r), default=float("nan"))))}
        for v, a in R.items():
            if v == "base":
                continue
            k = sorted(set(a) & set(b))
            x = np.array([a[e]["ours"] for e in k]); y = np.array([b[e]["ours"] for e in k])
            res[v] = dict(n=len(k), median=float(np.median(x)), change=float(np.median(x) / np.median(y) - 1),
                          wins=float(np.mean(x < y)), p=float(wilcoxon(x, y).pvalue) if len(k) > 5 else None)
        out[ds] = res
        print(ds, json.dumps(res))
    json.dump(out, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    cmd_run(sys.argv[2]) if sys.argv[1] == "run" else cmd_table()
