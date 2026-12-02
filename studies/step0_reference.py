"""Step 0 (NEXT_STEPS_PLAN.md): reference runs on the DEVELOPMENT set (experiments/vr/dev.npz, 70 held-out garments,
both protocols), at three process-noise settings each (rule 0d).

Models:  current default  = 5a default + velocity model (161 garments)
         more data (nodev) = same recipe on 672 videos (742 minus the 70 dev garments), studies/step0_retrain_nodev.py
Noise:   current (q, growth b) ; q and b x0.5   (x0.25 dropped on 2 Dec to save time)

Predictions written before the run (1 Dec 2026):
  - current default on dev: hidden error close to its test-set level (VR-mid ~0.65-0.72, VR start lower).
  - more data (nodev) vs current: VR start about -5 to -10%, VR-mid about -1 to -4% (as on the pilot/test sets).
  - lower noise: little change for the current model (Phase 5 re-tune), cov95 drops below 0.95.
    If the more-data model gains MORE from lower noise than the current one, the noise/model coupling (2.1) is real.

Usage: python -I studies/step0_reference.py check | run | table
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase5_retune as RT
import phase4_pilot as P
from perception.harness.runner import run
from perception.harness.parallel import run_parallel
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "step0_reference.json")
DS = ("vr_mid", "vr_start")
MODELS = {"current default (161 garments)": None,
          "more data (672 garments, no dev)": "experiments/results/pfvr_p5_train_tshirt_nodev.pt"}
NOISE = [("noise current", 1.0), ("noise x0.5", 0.5)]          # x0.25 dropped (user, 2 Dec)
N_DEV = 70


def configs():
    out = []
    for ds in DS:
        base = dataclasses.replace(RT.default(ds), split="dev", episodes=list(range(N_DEV)))
        for mi, (mtag, path) in enumerate(MODELS.items()):
            m = base if path is None else dataclasses.replace(base, model_path=path)
            for ntag, f in NOISE:
                out.append((ds, mtag, ntag, dataclasses.replace(m, name=f"s0ref_m{mi}_{ntag.split()[-1]}_{ds}",
                                                                 q=m.q * f, hetero_b=m.hetero_b * f)))
    return out


def cmd_check():
    """Serial and parallel runs of the same 6 episodes must give identical rows."""
    import tempfile, pathlib
    cfg = dataclasses.replace(configs()[0][3], name="s0check", episodes=list(range(6)))
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        a, b = pathlib.Path(td, "serial"), pathlib.Path(td, "parallel")
        for p in (a, b): (p / "ep").mkdir(parents=True)
        t0 = time.time(); ra, _, _ = run(cfg, resume_dir=a); ts = time.time() - t0
        t0 = time.time(); rb, _, _ = run_parallel(cfg, resume_dir=b, workers=3); tp = time.time() - t0
    skip = {"runtime_s"}
    same = all({k: v for k, v in x.items() if k not in skip} == {k: v for k, v in y.items() if k not in skip} for x, y in zip(ra, rb))
    print(f"identical rows: {same and len(ra) == len(rb)} (n={len(ra)}); serial {ts:.0f}s, parallel (3 workers) {tp:.0f}s")
    for x, y in zip(ra, rb):
        for k in x:
            if k in skip or x[k] == y.get(k): continue
            if isinstance(x[k], float) and isinstance(y.get(k), float):
                print(f"  ep {x['episode']} {k}: {x[k]:.6g} vs {y[k]:.6g} (rel {abs(x[k] - y[k]) / (abs(x[k]) + 1e-12):.1e})")
            else:
                print(f"  ep {x['episode']} {k}: {x[k]!r} vs {y.get(k)!r}")


def cmd_run():
    for ds, mtag, ntag, cfg in configs():
        d = store.run_dir(cfg)
        if (d / "meta.json").exists():
            continue
        t0 = time.time()
        rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
        print(f"done {ds:8s} {mtag:34s} {ntag:14s} median hid={np.median([r['err_hidden'] for r in rows]):.4f} "
              f"n={len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    print("STEP0 REFERENCE COMPLETE")


def cmd_table():
    res = {}
    for ds, mtag, ntag, cfg in configs():
        got = P.load(cfg)
        if got is None:
            continue
        rows, cal = got
        a = np.array([r["err_hidden"] for r in rows])
        res.setdefault(ds, {}).setdefault(mtag, {})[ntag] = dict(
            n=len(a), median=float(np.median(a)), mean=float(a.mean()), cov95=cal["coverage"]["95%"],
            blowups=int((a > 5).sum()), per_episode={str(r["episode"]): r["err_hidden"] for r in rows})
    json.dump(res, open(OUT, "w"), indent=1)
    for ds, R in res.items():
        ref = R.get("current default (161 garments)", {}).get("noise current")
        for mtag, N in R.items():
            for ntag, r in N.items():
                rel = ""
                if ref and r is not ref:
                    c = sorted(set(r["per_episode"]) & set(ref["per_episode"]))
                    x = np.array([r["per_episode"][e] for e in c]); y = np.array([ref["per_episode"][e] for e in c])
                    rel = f"  vs current/noise current {(np.median(x) / np.median(y) - 1) * 100:+.1f}% median, wins {np.mean(x < y):.0%}"
                print(f"{ds:8s} {mtag:34s} {ntag:14s} n={r['n']} median {r['median']:.4f} mean {r['mean']:.4f} "
                      f"cov95 {r['cov95']:.3f} blowups {r['blowups']}{rel}")


if __name__ == "__main__":
    {"check": cmd_check, "run": cmd_run, "table": cmd_table}[sys.argv[1]]()
