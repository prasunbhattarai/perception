"""Phase 2 follow-up: the exact recommended default, which the half-fraction design did not contain.

Trio = silhouette rule (F1) + uncertainty growth (F4) + auto graph (F10); layer order (F2), robust
update (F5) and can't-stretch (F12) off. Same datasets, seeds (CRN) and tuned settings as the
screening, so its rows pair episode-by-episode with every screening run. Resumable.

Usage: python -I studies/phase2_trio.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import phase2_screen as P
from perception.harness.runner import run, summarize
from perception.harness import store
from perception import calibration as cal

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "phase2_trio.json")
TRIO = {"F1": 1, "F2": -1, "F4": 1, "F5": -1, "F10": 1, "F12": -1}
BASE = {f: -1 for f in P.FACTORS}


def rows_of(lv, ds, tz):
    cfg = P.make_config(lv, ds, tz)
    d = store.run_dir(cfg)
    if not (d / "meta.json").exists():
        rows, _, complete = run(cfg, resume_dir=d)
        store.finalize(cfg, d, rows)
    rows = [json.loads(l) for l in open(d / "rows.jsonl")]
    ev = {}
    for f in (d / "ep").glob("*.npz"):
        z = np.load(f); ev[int(f.stem)] = {k: z[k] for k in z.files}
    return rows, cal.evaluate(ev, "aci", gamma=0.1)


def main():
    tz = P.tuned(); res = {}
    for ds in P.DATASETS:
        rt, ct = rows_of(TRIO, ds, tz); rb, _ = rows_of(BASE, ds, tz)
        mt = float(np.median([r["err_hidden"] for r in rt])); mb = float(np.median([r["err_hidden"] for r in rb]))
        s = summarize(rt)
        res[ds] = dict(median=mt, baseline_median=mb, change=mt / mb - 1, raw_cov95=s["cover95"],
                       aci_cov95=ct["coverage"]["95%"], aci_cal_err=ct["cal_error"],
                       diverged=int(sum(r["err_hidden"] > 5 for r in rt)), runtime_s=s["runtime_s"])
        print(f"{ds:9s} trio median={mt:.4f} ({(mt/mb-1)*100:+.1f}% vs baseline)  raw cov95={s['cover95']:.2f}  "
              f"ACI cov95={ct['coverage']['95%']:.2f}  diverged={res[ds]['diverged']}  {s['runtime_s']:.1f}s/ep", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(res, open(OUT, "w"), indent=1)
    print("TRIO COMPLETE")


if __name__ == "__main__":
    main()
