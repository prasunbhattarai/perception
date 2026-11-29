"""Phase 4 safety-net check: does reach_observed (cap on observed particles + repair of absurd members)
change healthy episodes, and does it remove the blow-ups?

Runs tracks + re-ID 80% with the safety net ON on the Phase 3/4 pilot subsets, plus the two finalist blow-up
episodes, and compares with the finalist runs (safety net off). Note: hybrid runs differ slightly run to run
(GPU rounding amplified by matching), so medians are compared, not single episodes.

Usage: python -I studies/phase4_safety_check.py      -> studies/results/phase4_safety_check.json
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase4_final as F
import phase3_pilot as S
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "phase4_safety_check.json")


def rows_of(cfg):
    return {r["episode"]: r for r in map(json.loads, open(store.RESULTS_DIR / store.run_id(cfg) / "rows.jsonl"))}


def main():
    res = {}
    for ds, tag, cfg in F.configs():
        if tag != "tracks + re-ID 80%":
            continue
        off = rows_of(cfg)
        blow = [e for e, r in off.items() if r["err_hidden"] > 5]
        alt = [c for d, t, c in F.configs() if d == ds and t == "tracks + re-ID 50%"][0]
        blow += [e for e, r in rows_of(alt).items() if r["err_hidden"] > 5]
        pilot = S.N_PILOT[ds]
        eps = sorted(set(pilot if pilot != "all" else []) | set(blow))
        on = dataclasses.replace(cfg, name=cfg.name + "_safety", episodes=eps, reach_observed="on")
        d = store.run_dir(on)
        rows, _, _ = run(on, resume_dir=d); store.finalize(on, d, rows)
        r_on = {r["episode"]: r for r in rows}
        common = sorted(set(r_on) & set(off) - set(blow))
        a = np.array([r_on[e]["err_hidden"] for e in common]); b = np.array([off[e]["err_hidden"] for e in common])
        res[ds] = dict(n=len(common), median_off=float(np.median(b)), median_on=float(np.median(a)),
                       change_pct=float((np.median(a) / np.median(b) - 1) * 100),
                       episodes_changed_over_5pct=float(np.mean(np.abs(a / b - 1) > 0.05)),
                       repairs=int(sum(r_on[e].get("n_member_repair", 0) > 0 for e in common)),
                       blowups={int(e): dict(off=float(off[e]["err_hidden"]) if e in off else None, on=float(r_on[e]["err_hidden"]))
                                for e in sorted(set(blow))})
        print(ds, json.dumps(res[ds]), flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    print("SAFETY CHECK COMPLETE")


if __name__ == "__main__":
    main()
