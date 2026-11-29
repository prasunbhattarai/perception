"""Phase 4 tuning (validation split): L3-tracks (realistic point tracker) on the hybrid default. Resumable."""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase3_final as F
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "phase4_tune_tracks.json")
EPS = {"sim": list(range(12)), "vr_mid": list(range(8))}
SETTINGS = [
    ("tracks, default (ratio 0.6)", dict()),
    ("tracks, ratio 0.4", dict(ratio=0.4)),
    ("tracks, no ratio test", dict(ratio=1.0)),
    ("tracks, strict new matches (gate 0.35-1)", dict(gmin=0.35, gmax=1.0, icp_trim=0.6)),
    ("tracks, 2x drift and jumps", dict(drift=0.02, jump=0.004)),
    ("tracks, perfect tracker", dict(track_noise=1.0, drift=0.0, jump=0.0)),
    ("tracks + re-identification 80%", dict(reid=0.8)),
    ("tracks + re-identification 95%", dict(reid=0.95)),
]


def cfgs():
    for ds, tag, c in F.configs():
        if tag != "hybrid" or ds not in EPS:
            continue
        for name, p in SETTINGS:
            yield ds, name, dataclasses.replace(c, name=f"p4t_{ds}", split="val", episodes=EPS[ds], obs_model="tracks",
                                                obs_params=p or None)


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for ds, name, c in cfgs():
        d = store.run_dir(c)
        rows, _, _ = run(c, resume_dir=d); store.finalize(c, d, rows)
        r = dict(hidden=float(np.median([x["err_hidden"] for x in rows])), visible=float(np.median([x["err_vis"] for x in rows])),
                 blowups=int(sum(x["err_hidden"] > 5 for x in rows)))
        for k in ("tracked_share", "tracked_correct", "new_matched", "new_correct"):
            r[k] = float(np.mean([x[k] for x in rows]))
        res.setdefault(ds, {})[name] = r
        print(f"{ds:7s} {name:44s} " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    print("TUNING COMPLETE")


if __name__ == "__main__":
    main()
