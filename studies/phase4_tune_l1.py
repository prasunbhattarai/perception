"""Phase 4 tuning (validation split): L1 association settings on the hybrid default. Resumable."""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase3_final as F
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "phase4_tune_l1.json")
EPS = {"sim": list(range(12)), "vr_mid": list(range(8))}
SETTINGS = [
    ("oracle", None),
    ("default (icp, gate 0.5-3)", {}),
    ("no icp, gate 0.35-1", dict(icp_iters=0, gmin=0.35, gmax=1.0)),
    ("icp trim 0.6, gate 0.35-1", dict(icp_trim=0.6, gmin=0.35, gmax=1.0)),
    ("icp trim 0.6, gate 0.35-0.6", dict(icp_trim=0.6, gmin=0.35, gmax=0.6)),
    ("icp trim 1, gate 0.5-1, all candidates", dict(icp_trim=1.0, gmin=0.5, gmax=1.0, cand="all")),
]


def cfgs():
    for ds, tag, c in F.configs():
        if tag != "hybrid" or ds not in EPS:
            continue
        for name, p in SETTINGS:
            over = dict(obs_model="oracle") if p is None else dict(obs_model="assoc", obs_params=p or None)
            if p == {}:
                over["obs_params"] = None
            yield ds, name, dataclasses.replace(c, name=f"p4t_{ds}", split="val", episodes=EPS[ds], **over)


def main():
    res = {}
    for ds, name, c in cfgs():
        d = store.run_dir(c)
        rows, _, _ = run(c, resume_dir=d); store.finalize(c, d, rows)
        r = dict(hidden=float(np.median([x["err_hidden"] for x in rows])), visible=float(np.median([x["err_vis"] for x in rows])))
        for k in ("assoc_matched", "assoc_correct", "assoc_wrong_layer"):
            if k in rows[0]:
                r[k] = float(np.mean([x[k] for x in rows]))
        res.setdefault(ds, {})[name] = r
        print(f"{ds:7s} {name:40s} " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    print("TUNING COMPLETE")


if __name__ == "__main__":
    main()
