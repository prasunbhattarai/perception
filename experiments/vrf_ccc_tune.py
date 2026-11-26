"""Task 1: fair re-tuning of CCC (r, h) and kNN (k) for VR-Folding T-shirts.

The CCC setting used so far (r=0.8, h=0.5) was tuned on the own simulator, where fold layers
are ~0.9 apart. VR-Folding layers are ~0.16 apart, so h is re-tuned on VALIDATION garments
(per protocol), k for kNN likewise, then both are evaluated once on the 20 test garments with
the filter parameters (q, c) already tuned in p6_vr.json. Paired Wilcoxon on test garments.
Usage: python -I vrf_ccc_tune.py <vr_dir> <results_dir>
"""
import json, os, sys, time
import numpy as np, torch
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vrf_pipeline as v
from ccc import ccc_edges, knn_edges

if __name__ == "__main__":
    vd, rd = sys.argv[1], sys.argv[2]
    prev = json.load(open(os.path.join(rd, "p6_vr.json")))
    model = v.PFS(use_vel=False).to(v.DEV)
    model.load_state_dict(torch.load(os.path.join(rd, "pfvr_faith_mse.pt"), map_location=v.DEV)); model.eval()
    dv, dt = v.load_vr(os.path.join(vd, "val.npz")), v.load_vr(os.path.join(vd, "test.npz"))
    ve, te = list(range(len(dv["X"]))), list(range(len(dt["X"])))
    cands = {f"CCC r={r} h={h}": (lambda P, r=r, h=h: ccc_edges(P, r, h)) for r in (0.6, 0.8, 1.0) for h in (0.15, 0.25, 0.35, 0.5)}
    cands.update({f"kNN k={k}": (lambda P, k=k: knn_edges(P, k)) for k in (4, 6, 8)})
    out = {}
    for prot in ("start", "mid"):
        params = tuple(prev[prot]["D  CCC + PF + EnKF"]["params"])
        print(f"\n=== {prot}: filter params {params}; tuning graph on {len(ve)} val garments ===", flush=True)
        val = {}
        for name, fn in cands.items():
            t0 = time.time()
            val[name] = v.agg(v.run_cfg(dict(kind="pf", graph_fn=fn), dv, ve, prot, params, 0, model), "err_hidden")
            print(f"  val {name:18s} hidden err {val[name]:.3f} ({time.time()-t0:.0f}s)", flush=True)
        best_ccc = min((k for k in val if k.startswith("CCC")), key=val.get)
        best_knn = min((k for k in val if k.startswith("kNN")), key=val.get)
        res = {}
        for name in (best_ccc, best_knn):
            outs = v.run_cfg(dict(kind="pf", graph_fn=cands[name]), dt, te, prot, params, 1, model)
            res[name] = dict(err_hidden=v.agg(outs, "err_hidden"), nees=v.agg(outs, "nees_hidden"), cover95=v.agg(outs, "cover95"),
                             per_episode=[float(np.mean(o["err_hidden"])) if o is not None and len(o["err_hidden"]) else np.nan for o in outs])
            print(f"  TEST {name:18s} hidden err {res[name]['err_hidden']:.3f}  NEES/3 {res[name]['nees']:.2f}  cov95 {res[name]['cover95']:.2f}", flush=True)
        a, b = np.array(res[best_ccc]["per_episode"]), np.array(res[best_knn]["per_episode"]); m = ~np.isnan(a) & ~np.isnan(b)
        p = wilcoxon(a[m], b[m]).pvalue
        print(f"  tuned CCC vs tuned kNN: CCC better in {(a[m] < b[m]).mean():.0%} of {m.sum()} garments; "
              f"mean {a[m].mean():.3f} vs {b[m].mean():.3f}; Wilcoxon p={p:.2g}", flush=True)
        out[prot] = dict(val=val, best_ccc=best_ccc, best_knn=best_knn, test=res, p=float(p))
        json.dump(out, open(os.path.join(rd, "vr_ccc_tune.json"), "w"), indent=1)
