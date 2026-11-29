"""Phase 3 finalists on the FULL test sets, paired episode by episode with the Phase 2 default.

Candidates (all with the reachability safety cap):
  hybrid      : ParticleFormer + physics consistency (alpha 0.6)              -> candidate new default
  physics+F7  : calibrated physics with material estimation (sim, DOT)        -> preset for cloth that physics fits
Reference: the Phase 2 default (silhouette + uncertainty growth + auto graph) from the stored Phase 2
follow-up run (studies/phase2_trio.py) for sim / VR; for DOT the Phase 3 pilot's learned base (the pilot
already used all 4 DOT test sequences), plus the Hu et al. filter from Phase 1 for context.

Resumable at episode level. Usage: python -I studies/phase3_final.py run | status | table
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase2_screen as P
import phase3_pilot as S
from perception.harness.runner import run, summarize
from perception.harness import store
from perception import calibration as cal

OUT = os.path.join(ROOT, "studies", "results", "phase3_final.json")
CANDIDATES = [
    ("hybrid", dict(backbone="hybrid", hybrid_alpha=0.6, reach_guard="on"), ("sim", "vr_start", "vr_mid", "dot")),
    # hybrid+F7 dropped after the VR check: F7 won only 40% of episodes with the hybrid (studies/phase3_f7_log.txt)
    ("physics+F7", dict(backbone="physics", reach_guard="on", param_aug="on"), ("sim", "dot")),
]
F7_SPREAD = 1.5


def reference(ds):
    """Phase 2 default on the full set (stored), or the pilot's learned DOT base."""
    if ds == "dot":
        return [c for d, t, c in S.configs() if d == "dot" and t == "learned"][0]
    trio = {"F1": 1, "F2": -1, "F4": 1, "F5": -1, "F10": 1, "F12": -1}
    return P.make_config(trio, ds, P.tuned())


def configs():
    out = []
    for tag, over, dsets in CANDIDATES:
        for ds in dsets:
            b = S.base_config(ds)
            phys = dict(S.PHYS["dot" if ds == "dot" else "vr" if ds.startswith("vr") else "sim"])
            if over.get("param_aug") == "on":
                phys["est_spread"] = F7_SPREAD
            name = f"p3f_{ds}_{tag.replace('+', 'p')}"
            out.append((ds, tag, dataclasses.replace(b, name=name, episodes="all", phys_params=phys, **over)))
    return out


def cmd_run():
    for ds, tag, cfg in configs():
        d = store.run_dir(cfg)
        if (d / "meta.json").exists():
            continue
        t0 = time.time()
        rows, _, complete = run(cfg, resume_dir=d)
        store.finalize(cfg, d, rows)
        print(f"done {ds:8s} {tag:11s} median hid={np.median([r['err_hidden'] for r in rows]):.4f} "
              f"n={len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    print("FINAL RUNS COMPLETE")


def cmd_status():
    cf = configs(); done = sum((store.run_dir(c) / "meta.json").exists() for _, _, c in cf)
    eps = sum(store.episodes_done(store.run_dir(c)) for _, _, c in cf)
    print(f"final runs complete: {done}/{len(cf)}   episodes stored: {eps}")


def load(cfg):
    d = store.RESULTS_DIR / store.run_id(cfg)
    if not (d / "meta.json").exists():
        return None
    rows = [json.loads(l) for l in open(d / "rows.jsonl")]
    ev = {}
    for f in (d / "ep").glob("*.npz"):
        z = np.load(f); ev[int(f.stem)] = {k: z[k] for k in z.files}
    return rows, cal.evaluate(ev, "aci", gamma=0.1)


def cmd_table():
    from perception.harness import analysis
    res = {}
    for ds in ("sim", "vr_start", "vr_mid", "dot"):
        ref = load(reference(ds))
        if ref is None:
            continue
        rb = {r["episode"]: r for r in ref[0]}
        print(f"\n=== {ds} ===")
        print(f"  {'Phase 2 default' if ds != 'dot' else 'learned base':14s} median {np.median([r['err_hidden'] for r in ref[0]]):.4f}  "
              f"mean {np.mean([r['err_hidden'] for r in ref[0]]):.4f}  ACI cov95 {ref[1]['coverage']['95%']:.2f}  n={len(ref[0])}")
        for d2, tag, cfg in configs():
            if d2 != ds:
                continue
            got = load(cfg)
            if got is None:
                print(f"  {tag:14s} (not finished)"); continue
            rows, c = got
            common = sorted(set(r["episode"] for r in rows) & set(rb))
            a = np.array([[r for r in rows if r["episode"] == e][0]["err_hidden"] for e in common])
            b = np.array([rb[e]["err_hidden"] for e in common])
            p = analysis._wilcoxon(a - b) if len(common) > 5 else float("nan")
            div = int(np.sum(a > 5)); cap = int(np.sum([r.get("n_reach", 0) > 0 for r in rows]))
            print(f"  {tag:14s} median {np.median(a):.4f} ({(np.median(a) / np.median(b) - 1) * 100:+5.1f}%)  mean {np.mean(a):.4f}  "
                  f"wins {np.mean(a < b):4.0%}  p={p:.2g}  ACI cov95 {c['coverage']['95%']:.2f}  blow-ups {div}  "
                  f"cap used in {cap} eps  {np.mean([r['runtime_s'] for r in rows]):.1f}s/ep")
            res.setdefault(ds, {})[tag] = dict(median=float(np.median(a)), ref_median=float(np.median(b)), mean=float(np.mean(a)),
                                              win=float(np.mean(a < b)), p=float(p), aci95=c["coverage"]["95%"], blowups=div)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    {"run": cmd_run, "status": cmd_status, "table": cmd_table}[sys.argv[1] if len(sys.argv) > 1 else "status"]()
