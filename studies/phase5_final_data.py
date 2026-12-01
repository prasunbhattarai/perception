"""Phase 5d-final: the more-data VR model (742 T-shirt videos, studies/phase5_data.py) on the FULL VR test sets
(208 + 208 episodes), paired with the stored current default (5a + velocity model, studies/phase5_final_d.py).
Resumable. Usage: python -I studies/phase5_final_data.py run | table
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase5_final_d as F
import phase4_pilot as P
from perception.harness.runner import run
from perception.harness import store, analysis

OUT = os.path.join(ROOT, "studies", "results", "phase5_final_data.json")
MODEL = "experiments/results/pfvr_p5_train_tshirt_big.pt"
DS = ("vr_mid", "vr_start")


def configs():
    out = []
    for ds in DS:
        cur = [c for d, t, c in F.configs() if d == ds and t == "5a default + velocity model"][0]
        out.append((ds, "current default (velocity, 161 garments)", cur))
        out.append((ds, "more data (velocity, 742 garments)", dataclasses.replace(cur, name=f"p5fdata_{ds}", model_path=MODEL)))
    return out


def cmd_run():
    for ds, tag, cfg in configs():
        d = store.run_dir(cfg)
        if (d / "meta.json").exists():
            continue
        t0 = time.time()
        rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
        print(f"done {ds:8s} {tag:42s} median hid={np.median([r['err_hidden'] for r in rows]):.4f} n={len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    print("FINAL DATA COMPLETE")


def cmd_table():
    res = {}
    for ds in DS:
        cf = [(t, c) for d, t, c in configs() if d == ds]
        rb = {r["episode"]: r for r in P.load(cf[0][1])[0]}
        print(f"\n=== {ds} ({len(rb)} episodes) ===")
        for tag, c in cf:
            rows, cal = P.load(c)
            by = {r["episode"]: r for r in rows}
            common = sorted(set(by) & set(rb))
            a = np.array([by[e]["err_hidden"] for e in common]); b = np.array([rb[e]["err_hidden"] for e in common])
            p = analysis._wilcoxon(a - b) if tag != cf[0][0] else float("nan")
            print(f"  {tag:42s} n={len(common)} median {np.median(a):.4f} ({(np.median(a) / np.median(b) - 1) * 100:+5.1f}%)  mean {a.mean():.4f}  "
                  f"wins {np.mean(a < b):4.0%}  p={p:.2g}  cov95 {cal['coverage']['95%']:.3f}  reappearing {cal['cov95_reappearing']:.3f}  "
                  f"never {cal['cov95_never_reappearing']:.3f}  blow-ups {int(np.sum(a > 5))}")
            res.setdefault(ds, {})[tag] = dict(n=len(common), median=float(np.median(a)), mean=float(a.mean()),
                                              change_pct=float((np.median(a) / np.median(b) - 1) * 100), win=float(np.mean(a < b)),
                                              p=float(p), cov95=cal["coverage"]["95%"], cov95_reappearing=cal["cov95_reappearing"],
                                              cov95_never=cal["cov95_never_reappearing"], blowups=int(np.sum(a > 5)))
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    {"run": cmd_run, "table": cmd_table}[sys.argv[1]]()
