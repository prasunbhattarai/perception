"""Phase 4 tuning (validation split): L2 depth-only and L3 depth + anchors, on the hybrid default. Resumable."""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase3_final as F
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "phase4_tune_depth.json")
EPS = {"sim": list(range(12)), "vr_mid": list(range(8))}
SETTINGS = [
    ("L2 depth only", dict()),
    ("L3 depth + 2% anchors", dict(anchor_frac=0.02)),
    ("L3 depth + 5% anchors", dict(anchor_frac=0.05)),
    ("L3 depth + 10% anchors", dict(anchor_frac=0.10)),
    ("anchors 5% only (no depth)", dict(anchor_frac=0.05, depth_gate=-1.0)),
]


def cfgs():
    for ds, tag, c in F.configs():
        if tag != "hybrid" or ds not in EPS:
            continue
        for name, p in SETTINGS:
            yield ds, name, dataclasses.replace(c, name=f"p4t_{ds}", split="val", episodes=EPS[ds], obs_model="depth", obs_params=p or None)


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for ds, name, c in cfgs():
        d = store.run_dir(c)
        rows, _, _ = run(c, resume_dir=d); store.finalize(c, d, rows)
        r = dict(hidden=float(np.median([x["err_hidden"] for x in rows])), visible=float(np.median([x["err_vis"] for x in rows])),
                 blowups=int(sum(x["err_hidden"] > 5 for x in rows)))
        for k in ("depth_per_frame", "depth_true_top", "anchors_per_frame", "anchor_wrong"):
            if k in rows[0]:
                r[k] = float(np.mean([x[k] for x in rows]))
        res.setdefault(ds, {})[name] = r
        print(f"{ds:7s} {name:30s} " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    print("TUNING COMPLETE")


if __name__ == "__main__":
    main()
