"""Phase 5d pilot: the velocity-input VR ParticleFormer (studies/phase5_dynamics.py, the winner on validation) inside
the current default (Phase 4 default + safety net + growth p=2 + appearance-only calibration), paired against the
stored Phase 5a pilot run of that default on the same 60-episode test subsets (same seeds).

Resumable. Usage: python -I studies/phase5_pilot_d.py run | table
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase5_pilot_a as A
import phase4_pilot as P
from perception.harness.runner import run
from perception.harness import store, analysis

OUT = os.path.join(ROOT, "studies", "results", "phase5_pilot_d.json")
VEL = "experiments/results/pfvr_p5_velocity_input_noise_005.pt"
SIM_VEL = {"velocity-input model": "experiments/results/pfsim_p5_velocity_input_noise_005.pt",
           "velocity-input model, noise 0.1": "experiments/results/pfsim_p5_velocity_input_noise_01.pt"}
DS = ("vr_start", "vr_mid", "sim")


def configs():
    out = []
    for ds in DS:
        d = [c for d_, t, c in A.configs() if d_ == ds and t == "growth p=2 + appearance calibration"][0]
        out.append((ds, "current default (5a)", d))
        if ds == "sim":
            for tag, path in SIM_VEL.items():
                out.append((ds, tag, dataclasses.replace(d, name=f"p5d_{ds}", model_path=path, model_use_vel=True)))
        else:
            out.append((ds, "velocity-input model", dataclasses.replace(d, name=f"p5d_{ds}", model_path=VEL, model_use_vel=True)))
    return out


def cmd_run():
    for ds, tag, cfg in configs():
        d = store.run_dir(cfg)
        if (d / "meta.json").exists():
            continue
        t0 = time.time()
        rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
        print(f"done {ds:8s} {tag:32s} median hid={np.median([r['err_hidden'] for r in rows]):.4f} n={len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    print("PILOT D COMPLETE")


def cmd_table():
    res = {}
    for ds in DS:
        cf = [(t, c) for d, t, c in configs() if d == ds]
        rb = {r["episode"]: r for r in P.load(cf[0][1])[0]}
        print(f"\n=== {ds} ({len(rb)} episodes) ===")
        for tag, c in cf:
            got = P.load(c)
            if got is None:
                print(f"  {tag:32s} (not finished)"); continue
            rows, cal = got
            by = {r["episode"]: r for r in rows}
            common = sorted(set(by) & set(rb))
            a = np.array([by[e]["err_hidden"] for e in common]); b = np.array([rb[e]["err_hidden"] for e in common])
            p = analysis._wilcoxon(a - b) if tag != cf[0][0] else float("nan")
            print(f"  {tag:32s} median {np.median(a):.4f} ({(np.median(a) / np.median(b) - 1) * 100:+5.1f}%)  mean {a.mean():.4f}  "
                  f"wins {np.mean(a < b):4.0%}  p={p:.2g}  cov95 {cal['coverage']['95%']:.3f}  reappearing {cal['cov95_reappearing']:.3f}  "
                  f"never {cal['cov95_never_reappearing']:.3f}  blow-ups {int(np.sum(a > 5))}")
            res.setdefault(ds, {})[tag] = dict(median=float(np.median(a)), mean=float(a.mean()),
                                              change_pct=float((np.median(a) / np.median(b) - 1) * 100), win=float(np.mean(a < b)),
                                              p=float(p), cov95=cal["coverage"]["95%"], cov95_reappearing=cal["cov95_reappearing"],
                                              cov95_never=cal["cov95_never_reappearing"])
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    {"run": cmd_run, "table": cmd_table}[sys.argv[1]]()
