"""Paired per-episode significance of the P6 folded-start result (protocol B).

Re-runs the main configurations with the q/c tuned in p6_combined.json on the same test
episodes, for several random seeds (observation noise + ensemble sampling), and reports
paired Wilcoxon tests of per-episode mean hidden-node error, CCC+PF+EnKF vs each other.
Usage: python -I p6_significance.py <sim_dir> <results_dir> [seeds...]
"""
import json, os, sys
import numpy as np, torch
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p6_combined as p

MAIN = "D  CCC + PF + EnKF"
OTHERS = ["D+ CCC + PF + EnKF + inext", "D  kNN + PF + EnKF", "B  PF + EnKF (no topology)", "A  PF alone (no filter)", "E1 Hu-WRM + KF [CCC]"]

if __name__ == "__main__":
    sd, rd = sys.argv[1], sys.argv[2]
    seeds = [int(s) for s in sys.argv[3:]] or [1, 2]
    tuned = json.load(open(os.path.join(rd, "p6_combined.json")))["B"]
    model = p.PFS(use_vel=False).to(p.DEV)
    model.load_state_dict(torch.load(os.path.join(rd, "pfsim_faith_mse.pt"), map_location=p.DEV)); model.eval()
    te = p.episodes(p.load(sd, "test"), 100)
    per = {}
    for name in [MAIN] + OTHERS:
        q = tuned[name]["q"]; q = tuple(q) if isinstance(q, list) else q
        errs = []
        for s in seeds:
            outs = p.run_config(p.CONFIGS[name], te, "B", q, s, model)
            errs.append([np.mean(o["err_hidden"]) if o is not None and len(o["err_hidden"]) else np.nan for o in outs])
        per[name] = np.array(errs)                     # (seeds, episodes)
        print(f"{name:32s} mean hidden err per seed: {np.round(np.nanmean(per[name], 1), 3)}", flush=True)
    res = {}
    print(f"\nPaired comparison: {MAIN} vs ...   (per episode, pooled over seeds)")
    for o in OTHERS:
        a, b = per[MAIN].ravel(), per[o].ravel(); m = ~np.isnan(a) & ~np.isnan(b)
        d = a[m] - b[m]; pv = wilcoxon(a[m], b[m]).pvalue
        res[o] = dict(win_rate=float((d < 0).mean()), mean_diff=float(d.mean()), median_diff=float(np.median(d)),
                      rel_improvement=float(-d.mean() / b[m].mean()), p_wilcoxon=float(pv), n=int(m.sum()))
        print(f"  vs {o:30s} better in {res[o]['win_rate']:.0%} of {m.sum()} episode-runs; "
              f"mean diff {d.mean():+.3f} ({res[o]['rel_improvement']:.0%} lower); Wilcoxon p={pv:.2g}")
    json.dump({"seeds": seeds, "per_episode": {k: v.tolist() for k, v in per.items()}, "tests": res},
              open(os.path.join(rd, "p6_significance.json"), "w"), indent=1)
