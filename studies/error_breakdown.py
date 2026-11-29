"""Where does the remaining hidden-part error come from? (offline, CPU only, from stored runs + ground truth)

For every hidden tracked particle at every frame of a stored run, the event log holds its error vector
d = estimate - truth. With the full ground-truth cloth (all template particles) we classify each event:

  wrong layer : the estimate is closer to a part of the TRUE cloth that is far from this particle along the
                cloth (surface distance > 3 spacings) than to the particle's own true position -- the
                estimate sits on another layer / another part of the garment.
  covered     : (not wrong layer) the particle lies under another layer of cloth (true cloth in front of it
                along its camera ray, > 0.5 units).
  uncovered   : (not wrong layer) hidden but not under cloth -- e.g. under the hand/arm, at a silhouette edge.

and split every error vector into its component along the true surface normal ("across": depth / layer
offset) and within the surface ("along": sliding). Errors are also binned by frames hidden (tau) and by
surface distance to the nearest visible particle.

Runs analysed: the labelled oracle (Phase 3 hybrid) and the Phase 4 default (tracks + 80% re-ID), full test
sets, so the gap between them is also decomposed.

Usage: python -I studies/error_breakdown.py [max_episodes_per_dataset]
Output: studies/results/error_breakdown.json, studies/error_breakdown_log.txt (via tee)
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase4_final as F4
import phase4_pilot as P
from perception.harness import store
from perception.data import sim, vr
from perception.render import surface_triangles

OUT = os.path.join(ROOT, "studies", "results", "error_breakdown.json")
SETS = {"sim": (sim, "test_big", "B"), "vr_start": (vr, "test_all", "start"), "vr_mid": (vr, "test_all", "mid")}
WRONG = 3.0
TAU_BINS = [(1, 5), (6, 15), (16, 30), (31, 10 ** 9)]
D_BINS = [(0, 2), (2, 4), (4, 6), (6, 10 ** 9)]


def vertex_normals(X, tris):
    a, b, c = X[tris[:, 0]], X[tris[:, 1]], X[tris[:, 2]]
    fn = np.cross(b - a, c - a)
    vn = np.zeros_like(X)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    n = np.linalg.norm(vn, axis=1, keepdims=True)
    return np.where(n > 1e-9, vn / np.maximum(n, 1e-9), np.array([0.0, 0.0, 1.0]))


def covered_mask(Xt, idx, tris, samples=5):
    """True cloth in front of each particle (camera at origin looking along +z): for particle i, is there a
    point of the true surface on (nearly) the same camera ray, more than 0.5 units closer to the camera?"""
    from perception import camera
    u = np.linspace(0, 1, samples); uu, vv = np.meshgrid(u, u); m = (uu + vv) <= 1 + 1e-9
    a, b, c = Xt[tris[:, 0]], Xt[tris[:, 1]], Xt[tris[:, 2]]
    S = (a[:, None] * (1 - uu[m] - vv[m])[None, :, None] + b[:, None] * uu[m][None, :, None] + c[:, None] * vv[m][None, :, None]).reshape(-1, 3)
    D = np.full(camera.IMG * camera.IMG, np.inf)
    px = np.floor(camera.project(S)).astype(int); ok = (px >= 0).all(1) & (px < camera.IMG).all(1)
    np.minimum.at(D, px[ok, 1] * camera.IMG + px[ok, 0], S[ok, 2])
    q = np.floor(camera.project(Xt[idx])).astype(int); ins = (q >= 0).all(1) & (q < camera.IMG).all(1)
    lin = np.where(ins, q[:, 1] * camera.IMG + q[:, 0], 0)
    return ins & np.isfinite(D[lin]) & (Xt[idx, 2] > D[lin] + 0.5)


def analyse(ds, cfg, max_eps):
    mod, split, prot = SETS[ds]
    d = mod.load(split)
    run_dir = store.RESULTS_DIR / store.run_id(cfg)
    files = sorted((run_dir / "ep").glob("*.npz"), key=lambda f: int(f.stem))[:max_eps]
    acc = dict(n=0, err=[], wrong=[], cov=[], along=[], across=[], tau=[], dvis=[])
    for f in files:
        e = int(f.stem)
        ev = np.load(f)
        if "t" not in ev.files or len(ev["t"]) == 0:
            continue
        ep = mod.build(d, e, prot, np.random.default_rng(0))          # nodes/template only (no RNG-dependent use)
        if ep is None:
            continue
        T = ep.meta["template"]; nodes = np.asarray(ep.meta["nodes"])
        Dsurf = T.surface_distance(np.arange(len(T.rest)))
        tris = sim._tris() if mod is sim else surface_triangles(T.geo)
        Xall = d["X"][e].astype(np.float64)
        tt, ii, dd, tau = ev["t"], ev["i"], ev["d"], ev["tau"]
        for t in np.unique(tt):
            sel = tt == t
            i, dv = ii[sel], dd[sel]
            Xt = Xall[t]
            gi = nodes[i]
            est = Xt[gi] + dv
            # wrong layer: nearest true particle to the estimate is far along the cloth and closer than own truth
            dist = np.linalg.norm(est[:, None] - Xt[None], axis=-1)
            k = dist.argmin(1)
            wrong = (Dsurf[gi, k] > WRONG) & (dist[np.arange(len(k)), k] < np.linalg.norm(dv, axis=1))
            n = vertex_normals(Xt, tris)[gi]
            across = np.abs(np.einsum("kd,kd->k", dv, n))
            along = np.linalg.norm(dv - np.einsum("kd,kd->k", dv, n)[:, None] * n, axis=1)
            vis_g = nodes[ep.V[t]]
            dvis = Dsurf[np.ix_(gi, vis_g)].min(1) if len(vis_g) else np.full(len(gi), np.inf)
            acc["err"].append(np.linalg.norm(dv, axis=1)); acc["wrong"].append(wrong)
            acc["cov"].append(covered_mask(Xt, gi, tris)); acc["along"].append(along); acc["across"].append(across)
            acc["tau"].append(tau[sel]); acc["dvis"].append(dvis)
        acc["n"] += 1
    A = {k: np.concatenate(v) for k, v in acc.items() if k != "n"}
    err, wrong, cov = A["err"], A["wrong"], A["cov"]
    tot, tot2 = err.sum(), (err ** 2).sum()
    cls = {"wrong layer": wrong, "covered (right layer)": cov & ~wrong, "uncovered (right layer)": ~cov & ~wrong}
    out = dict(episodes=acc["n"], events=int(len(err)), mean_err=float(err.mean()), median_err=float(np.median(err)))
    out["classes"] = {name: dict(share_events=float(m.mean()), share_error=float(err[m].sum() / tot),
                                 share_sq_error=float((err[m] ** 2).sum() / tot2), mean_err=float(err[m].mean()) if m.any() else float("nan"))
                      for name, m in cls.items()}
    out["along_vs_across"] = dict(mean_along=float(A["along"].mean()), mean_across=float(A["across"].mean()),
                                  share_sq_along=float((A["along"] ** 2).sum() / tot2))
    out["by_tau"] = {f"{lo}-{hi if hi < 10**8 else 'inf'}": dict(share_events=float(((A['tau'] >= lo) & (A['tau'] <= hi)).mean()),
                     mean_err=float(err[(A['tau'] >= lo) & (A['tau'] <= hi)].mean()) if ((A['tau'] >= lo) & (A['tau'] <= hi)).any() else float('nan'))
                     for lo, hi in TAU_BINS}
    out["by_dist_to_visible"] = {f"{lo}-{hi if hi < 10**8 else 'inf'}": dict(share_events=float(((A['dvis'] >= lo) & (A['dvis'] < hi)).mean()),
                                 mean_err=float(err[(A['dvis'] >= lo) & (A['dvis'] < hi)].mean()) if ((A['dvis'] >= lo) & (A['dvis'] < hi)).any() else float('nan'))
                                 for lo, hi in D_BINS}
    return out


def main():
    max_eps = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 9
    res = {}
    for ds in SETS:
        runs = [("oracle (labels)", P.oracle(ds)),
                ("tracks + 80% re-ID", [c for d, t, c in F4.configs() if d == ds and t == "tracks + re-ID 80%"][0])]
        for tag, cfg in runs:
            r = analyse(ds, cfg, max_eps)
            res.setdefault(ds, {})[tag] = r
            c = r["classes"]
            print(f"\n=== {ds} | {tag} | {r['episodes']} episodes, {r['events']} hidden events, mean error {r['mean_err']:.3f} ===")
            for name, v in c.items():
                print(f"  {name:24s} {v['share_events']:6.1%} of events  {v['share_error']:6.1%} of error  "
                      f"{v['share_sq_error']:6.1%} of squared error  mean {v['mean_err']:.3f}")
            a = r["along_vs_across"]
            print(f"  along the surface (sliding) mean {a['mean_along']:.3f} | across (depth/layer) mean {a['mean_across']:.3f} | "
                  f"sliding share of squared error {a['share_sq_along']:.1%}")
            print("  by frames hidden:   " + "  ".join(f"{k}: {v['share_events']:.0%} ev, err {v['mean_err']:.3f}" for k, v in r["by_tau"].items()))
            print("  by dist to visible: " + "  ".join(f"{k}: {v['share_events']:.0%} ev, err {v['mean_err']:.3f}" for k, v in r["by_dist_to_visible"].items()), flush=True)
            json.dump(res, open(OUT, "w"), indent=1)
    print("BREAKDOWN COMPLETE")


if __name__ == "__main__":
    main()
