"""Phase 2, step 1: tune feature settings on VALIDATION data only (never the test sets).

Tuned:
- F1/F2: margin and splat radius (free-space test).
- F4: strength b.
- F5: cap.
Each setting is judged by validation hidden-part error. Coverage is a guardrail.
Results go to studies/results/phase2_tune.json and are reused by the screening design.
Resumable: every (setting, dataset) run is stored episode by episode.

Usage: python -I studies/phase2_tune.py [--hours H]
"""
import dataclasses, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from perception.harness.config import Config
from perception.harness.runner import run, summarize
from perception.harness import store

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "phase2_tune.json")
VAL = {   # dataset: (base config overrides)
    "sim": dict(dataset="sim", protocol="B", split="val", model_kind="pfs", model_path="experiments/results/pfsim_faith_mse.pt",
                graph="ccc", graph_params=dict(r=0.8, h=0.5), q=0.06, loc_c=3.0),
    "vr_mid": dict(dataset="vr", protocol="mid", split="val", model_kind="pfs", model_path="experiments/results/pfvr_faith_mse.pt",
                   graph="knn", graph_params=dict(k=6), q=0.12, loc_c=3.0),
}
GRID = [("baseline", {})]
GRID += [(f"F1 m={m} s={s}", dict(free_space="project", fs_margin=m, fs_splat_px=s)) for m in (0.25, 0.6, 1.0) for s in (2.5, 5.0)]
GRID += [(f"F4 b={b}", dict(noise_model="hetero", hetero_b=b)) for b in (0.5, 1.0, 2.0)]
GRID += [(f"F5 cap={c}", dict(update="robust", robust_cap=c)) for c in (2.0, 4.0)]
# dense depth camera versions of F1 (realistic camera: the whole visible surface)
GRID += [(f"F1d mode=depth m={m}", dict(free_space="depth", fs_margin=m)) for m in (0.25, 0.6)]
GRID += [("F1d mode=silhouette m=0.25", dict(free_space="silhouette", fs_margin=0.25))]
GRID += [(f"F1d mode=both m={m}", dict(free_space="both", fs_margin=m)) for m in (0.25, 0.6)]


def main(hours):
    deadline = time.time() + hours * 3600 if hours else None
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for ds, over in VAL.items():
        for tag, f in GRID:
            cfg = Config(name=f"p2tune_{ds}_{tag.replace(' ', '_').replace('=', '')}", rng_mode="crn", seed=1,
                         log_events=False, **over, **f)
            d = store.run_dir(cfg)
            rows, _, complete = run(cfg, resume_dir=d, deadline=deadline)
            if not complete:
                print(f"time budget reached during {cfg.name}; re-run to resume", flush=True)
                json.dump(res, open(OUT, "w"), indent=1); return
            s = summarize(rows); res.setdefault(ds, {})[tag] = s
            print(f"{ds:7s} {tag:16s} hid={s['err_hidden']:.4f} cov95={s['cover95']:.2f} n={s['n_episodes']} "
                  f"t/ep={s['runtime_s']:.1f}s", flush=True)
            os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(res, open(OUT, "w"), indent=1)
    print("TUNING COMPLETE")


if __name__ == "__main__":
    h = float(sys.argv[sys.argv.index("--hours") + 1]) if "--hours" in sys.argv else None
    main(h)
