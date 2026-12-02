"""Real-data demo on ALL RGBench fold sequences: build + TAPNext++ + filter vs hold-last (round 1 settings, no depth
rules), then a summary table per garment. Sequences whose mesh registration is poor (median > 2 cm or p95 > 4 cm on
the first frame) are listed but excluded from the summary.
Prediction (written 2 Dec 2026, before the run): the filter beats hold-last on reappearance on >= 70% of all folds;
T-shirt / shirt / tops better than skirts and dresses (the motion model was trained on T-shirts only).
Usage: python -I studies/real/run_all.py [build | eval | table]   (no argument: all three)
"""
import glob, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
import rgbench_io as io

OUT = os.path.join(ROOT, "studies", "results", "real")
PY = sys.executable


def seqs():
    return sorted(os.path.basename(d) for d in glob.glob(os.path.join(io.DATA, "*", "*_fold_*")) if os.path.isdir(os.path.join(d, "segment_pcds")))


def cmd_build():
    todo = [s for s in seqs() if not os.path.exists(os.path.join(OUT, f"tapnextpp__{s}__real__start_obs.npz"))]
    for s in todo:
        r = subprocess.run([PY, "-I", os.path.join(HERE, "build_rgbench.py"), s], capture_output=True, text=True)
        print("\n".join(l for l in (r.stdout + r.stderr).splitlines() if s in l or "Error" in l)[-600:], flush=True)


def ok(s):
    m = json.load(open(os.path.join(OUT, f"{s}_meta.json")))
    return m.get("reg_cm_median", 0) <= 2.0 and m.get("reg_cm_p95", 0) <= 4.0


def cmd_eval():
    ev = json.load(open(os.path.join(OUT, "eval.json"))) if os.path.exists(os.path.join(OUT, "eval.json")) else {}
    todo = [s for s in seqs() if os.path.exists(os.path.join(OUT, f"{s}_meta.json")) and "filter" not in ev.get(s, {})]
    if todo:
        subprocess.run([PY, "-I", os.path.join(HERE, "eval_rgbench.py")] + todo)


def cmd_table():
    ev = json.load(open(os.path.join(OUT, "eval.json")))
    rows = []
    for s in seqs():
        if s not in ev or "filter" not in ev[s]:
            continue
        m = json.load(open(os.path.join(OUT, f"{s}_meta.json"))); f, h = ev[s]["filter"], ev[s]["hold_last"]
        rows.append(dict(seq=s, garment=m.get("garment", s.split("_fold")[0]), ok=ok(s), reg=m.get("reg_cm_median", float("nan")),
                         rf=f["reappear_cm_median"], rh=h["reappear_cm_median"], n=f["reappear_events"],
                         pf=f["final_cm_p90"], ph=h["final_cm_p90"], of=f["silhouette_violation"], oh=h["silhouette_violation"],
                         ff=f["in_front_violation"], fh=h["in_front_violation"]))
    print(f"{'sequence':42s} reg(cm) reappear f/h (n)      final p90 f/h   outline f/h   in front f/h")
    for r in rows:
        print(f"{r['seq']:42s} {r['reg']:5.1f}{' ' if r['ok'] else '*'} {r['rf']:5.1f}/{r['rh']:5.1f} ({r['n']:3d})   "
              f"{r['pf']:5.1f}/{r['ph']:5.1f}   {r['of']:.2f}/{r['oh']:.2f}     {r['ff']:.2f}/{r['fh']:.2f}")
    good = [r for r in rows if r["ok"] and r["n"] >= 5]
    by = {}
    for r in good:
        by.setdefault(r["garment"], []).append(r)
    print("\nper garment (registration ok, >= 5 reappearance events): wins = filter better than hold-last")
    summ = {}
    for g, R in sorted(by.items()):
        w_r = np.mean([r["rf"] < r["rh"] for r in R]); w_p = np.mean([r["pf"] < r["ph"] for r in R])
        ch = np.median([r["rf"] / r["rh"] - 1 for r in R])
        summ[g] = dict(folds=len(R), reappear_wins=float(w_r), final_p90_wins=float(w_p), reappear_change_median=float(ch))
        print(f"  {g:18s} folds {len(R)}  reappear wins {w_r:.0%} (median change {ch * 100:+.0f}%)  final-p90 wins {w_p:.0%}")
    w = np.mean([r["rf"] < r["rh"] for r in good]); wp = np.mean([r["pf"] < r["ph"] for r in good])
    print(f"ALL: {len(good)} folds, reappear wins {w:.0%}, final-p90 wins {wp:.0%}; excluded (registration) "
          f"{sum(not r['ok'] for r in rows)}, too few events {sum(r['ok'] and r['n'] < 5 for r in rows)}")
    json.dump(dict(rows=rows, per_garment=summ, all=dict(folds=len(good), reappear_wins=float(w), final_p90_wins=float(wp))),
              open(os.path.join(ROOT, "studies", "results", "real_all.json"), "w"), indent=1)


if __name__ == "__main__":
    for c in (sys.argv[1:] or ["build", "eval", "table"]):
        {"build": cmd_build, "eval": cmd_eval, "table": cmd_table}[c]()
