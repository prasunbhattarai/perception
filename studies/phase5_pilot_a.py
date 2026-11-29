"""Phase 5a pilot: quick-fix switches on the Phase 4 default (+ safety net), paired with the stored
safety-net run on the same episodes (pilot subsets + the two finalist blow-up episodes).
Tangent guard was rejected in tuning (VR-mid +4% hidden error; studies/phase5_tune_log.txt).

Resumable. Usage: python -I studies/phase5_pilot_a.py run | table
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase4_final as F4
import phase3_pilot as S
import phase4_pilot as P
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "phase5_pilot_a.json")
SWITCHES = [("growth p=2", dict(hetero_p=2.0)),
            ("calibration: appearance only", dict(calib_labels="appearance")),
            ("growth p=2 + appearance calibration", dict(hetero_p=2.0, calib_labels="appearance"))]


def base(ds):
    """The stored safety-net check run (studies/phase4_safety_check.py) = Phase 4 default + safety net."""
    cfg = [c for d, t, c in F4.configs() if d == ds and t == "tracks + re-ID 80%"][0]
    off = {r["episode"]: r for r in map(json.loads, open(store.RESULTS_DIR / store.run_id(cfg) / "rows.jsonl"))}
    blow = [e for e, r in off.items() if r["err_hidden"] > 5]
    alt = [c for d, t, c in F4.configs() if d == ds and t == "tracks + re-ID 50%"][0]
    blow += [e for e, r in map(lambda r: (r["episode"], r), map(json.loads, open(store.RESULTS_DIR / store.run_id(alt) / "rows.jsonl"))) if r["err_hidden"] > 5]
    eps = sorted(set(S.N_PILOT[ds]) | set(blow))
    return dataclasses.replace(cfg, name=cfg.name + "_safety", episodes=eps, reach_observed="on")


def configs():
    out = []
    for ds in ("sim", "vr_start", "vr_mid"):
        b = base(ds)
        out.append((ds, "Phase 4 default + safety net", b))
        for tag, over in SWITCHES:
            out.append((ds, tag, dataclasses.replace(b, name=f"p5a_{ds}", **over)))
    return out


def cmd_run():
    for ds, tag, cfg in configs():
        d = store.run_dir(cfg)
        if (d / "meta.json").exists():
            continue
        t0 = time.time()
        rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
        print(f"done {ds:8s} {tag:36s} median hid={np.median([r['err_hidden'] for r in rows]):.4f} n={len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    print("PILOT A COMPLETE")


def cmd_table():
    from perception.harness import analysis
    res = {}
    for ds in ("sim", "vr_start", "vr_mid"):
        cf = [(t, c) for d, t, c in configs() if d == ds]
        ref = P.load(cf[0][1])
        rb = {r["episode"]: r for r in ref[0]}
        print(f"\n=== {ds} ({len(rb)} episodes) ===")
        for tag, c in cf:
            got = P.load(c)
            if got is None:
                print(f"  {tag:36s} (not finished)"); continue
            rows, cal = got
            by = {r["episode"]: r for r in rows}
            common = sorted(set(by) & set(rb))
            a = np.array([by[e]["err_hidden"] for e in common]); b = np.array([rb[e]["err_hidden"] for e in common])
            p = analysis._wilcoxon(a - b) if len(common) > 5 and tag != cf[0][0] else float("nan")
            print(f"  {tag:36s} median {np.median(a):.4f} ({(np.median(a) / np.median(b) - 1) * 100:+5.1f}%)  "
                  f"wins {np.mean(a < b):4.0%}  p={p:.2g}  cov95 {cal['coverage']['95%']:.3f}  reappearing {cal['cov95_reappearing']:.3f}  "
                  f"never {cal['cov95_never_reappearing']:.3f}  blow-ups {int(np.sum(a > 5))}")
            res.setdefault(ds, {})[tag] = dict(median=float(np.median(a)), change_pct=float((np.median(a) / np.median(b) - 1) * 100),
                                              win=float(np.mean(a < b)), p=float(p), cov95=cal["coverage"]["95%"],
                                              cov95_reappearing=cal["cov95_reappearing"], cov95_never=cal["cov95_never_reappearing"])
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    {"run": cmd_run, "table": cmd_table}[sys.argv[1] if len(sys.argv) > 1 else "table"]()
