"""Phase 5 finalists (VR, full test sets, 208 episodes each): the velocity-input VR ParticleFormer vs the 5a default
(Phase 4 default + safety net + growth p=2 + appearance-only calibration), paired on the same episodes and seeds.
The stored Phase 4 finalist (tracks + 80% re-ID, no safety net) is shown as a reference.

Resumable. Usage: python -I studies/phase5_final_d.py run | table
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase4_final as F4
import phase4_pilot as P
import phase5_under_surface as U
from phase5_pilot_d import VEL, SIM_VEL
from perception.harness.runner import run
from perception.harness import store, analysis

OUT = os.path.join(ROOT, "studies", "results", "phase5_final_d.json")
DS = ("vr_start", "vr_mid", "sim")


def configs():
    out = []
    for ds in DS:
        p4 = [c for d, t, c in F4.configs() if d == ds and t == "tracks + re-ID 80%"][0]
        d5 = U.phase5_default(ds)
        out.append((ds, "Phase 4 finalist (reference)", p4))
        out.append((ds, "5a default", d5))
        out.append((ds, "5a default + velocity model", dataclasses.replace(d5, name=f"p5f_{ds}", model_path=SIM_VEL["velocity-input model"] if ds == "sim" else VEL, model_use_vel=True)))
    return out


def cmd_run():
    todo = [x for x in configs() if x[1] != "Phase 4 finalist (reference)"]
    todo.sort(key=lambda x: "velocity" not in x[1])          # velocity runs first
    for ds, tag, cfg in todo:
        d = store.run_dir(cfg)
        if (d / "meta.json").exists():
            continue
        t0 = time.time()
        rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
        print(f"done {ds:8s} {tag:30s} median hid={np.median([r['err_hidden'] for r in rows]):.4f} n={len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    print("FINAL D COMPLETE")


def cmd_table():
    res = {}
    for ds in DS:
        cf = [(t, c) for d, t, c in configs() if d == ds]
        ref = {r["episode"]: r for r in P.load(cf[1][1])[0]}                  # paired against the 5a default
        print(f"\n=== {ds} ===")
        for tag, c in cf:
            got = P.load(c)
            if got is None:
                print(f"  {tag:30s} (not finished)"); continue
            rows, cal = got
            by = {r["episode"]: r for r in rows}
            common = sorted(set(by) & set(ref))
            a = np.array([by[e]["err_hidden"] for e in common]); b = np.array([ref[e]["err_hidden"] for e in common])
            p = analysis._wilcoxon(a - b) if tag != cf[1][0] else float("nan")
            print(f"  {tag:30s} n={len(common)} median {np.median(a):.4f} ({(np.median(a) / np.median(b) - 1) * 100:+5.1f}% vs 5a)  "
                  f"mean {a.mean():.4f}  wins {np.mean(a < b):4.0%}  p={p:.2g}  cov95 {cal['coverage']['95%']:.3f}  "
                  f"reappearing {cal['cov95_reappearing']:.3f}  never {cal['cov95_never_reappearing']:.3f}  blow-ups {int(np.sum(a > 5))}")
            res.setdefault(ds, {})[tag] = dict(n=len(common), median=float(np.median(a)), mean=float(a.mean()),
                                              change_pct=float((np.median(a) / np.median(b) - 1) * 100), win=float(np.mean(a < b)),
                                              p=float(p), cov95=cal["coverage"]["95%"], cov95_reappearing=cal["cov95_reappearing"],
                                              cov95_never=cal["cov95_never_reappearing"], blowups=int(np.sum(a > 5)))
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    {"run": cmd_run, "table": cmd_table}[sys.argv[1]]()
