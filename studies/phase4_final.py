"""Phase 4 finalists on the FULL test sets: label-free perception with point tracks + re-identification,
paired episode by episode with the labelled oracle (stored Phase 3 full-set hybrid runs).

Candidates (Phase 3 default underneath: Phase 2 default + hybrid backbone + reach cap):
  tracks + re-ID 80%  : candidate honest-perception default
  tracks + re-ID 50%  : weaker-tracker requirement check
DOT: the pilot already used all 4 test sequences (studies/phase4_pilot.py), so it is not re-run.

Resumable at episode level. Usage: python -I studies/phase4_final.py run | status | table
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase4_pilot as P
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "phase4_final.json")
CANDIDATES = [("tracks + re-ID 80%", dict(obs_model="tracks", obs_params=dict(reid=0.8))),
              ("tracks + re-ID 50%", dict(obs_model="tracks", obs_params=dict(reid=0.5)))]


def configs():
    out = []
    for ds in ("sim", "vr_start", "vr_mid"):
        b = P.oracle(ds)
        for tag, over in CANDIDATES:
            out.append((ds, tag, dataclasses.replace(b, name=f"p4f_{ds}_{tag.replace(' ', '_').replace('%', '')}", **over)))
    return out


def cmd_run():
    for ds, tag, cfg in configs():
        d = store.run_dir(cfg)
        if (d / "meta.json").exists():
            continue
        t0 = time.time()
        rows, _, _ = run(cfg, resume_dir=d)
        store.finalize(cfg, d, rows)
        print(f"done {ds:8s} {tag:20s} median hid={np.median([r['err_hidden'] for r in rows]):.4f} n={len(rows)} "
              f"({time.time() - t0:.0f}s)", flush=True)
    print("FINAL RUNS COMPLETE")


def cmd_status():
    cf = configs(); done = sum((store.run_dir(c) / "meta.json").exists() for _, _, c in cf)
    eps = sum(store.episodes_done(store.run_dir(c)) for _, _, c in cf)
    print(f"final runs complete: {done}/{len(cf)}   episodes stored: {eps}")


def cmd_table():
    from perception.harness import analysis
    res = {}
    for ds in ("sim", "vr_start", "vr_mid"):
        ref = P.load(P.oracle(ds))
        if ref is None:
            continue
        rb = {r["episode"]: r for r in ref[0]}
        print(f"\n=== {ds} ({len(rb)} episodes) ===")
        print(f"  {'oracle (labels)':22s} median {np.median([r['err_hidden'] for r in ref[0]]):.4f}  "
              f"visible {np.median([r['err_vis'] for r in ref[0]]):.3f}  ACI cov95 {ref[1]['coverage']['95%']:.2f}")
        for d2, tag, cfg in configs():
            if d2 != ds:
                continue
            got = P.load(cfg)
            if got is None:
                print(f"  {tag:22s} (not finished)"); continue
            rows, c = got
            by = {r["episode"]: r for r in rows}
            common = sorted(set(by) & set(rb))
            a = np.array([by[e]["err_hidden"] for e in common]); b = np.array([rb[e]["err_hidden"] for e in common])
            p = analysis._wilcoxon(a - b) if len(common) > 5 else float("nan")
            ratio = np.median(a) / np.median(b)
            print(f"  {tag:22s} median {np.median(a):.4f} ({ratio:4.2f}x oracle)  mean {np.mean(a):.4f}  "
                  f"visible {np.median([by[e]['err_vis'] for e in common]):.3f}  ACI cov95 {c['coverage']['95%']:.2f}  "
                  f"blow-ups {int(np.sum(a > 5))}  {np.mean([r['runtime_s'] for r in rows]):.1f}s/ep  n={len(common)}")
            res.setdefault(ds, {})[tag] = dict(median=float(np.median(a)), oracle=float(np.median(b)), ratio=float(ratio),
                                              mean=float(np.mean(a)), p=float(p), aci95=c["coverage"]["95%"],
                                              blowups=int(np.sum(a > 5)), n=len(common))
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    {"run": cmd_run, "status": cmd_status, "table": cmd_table}[sys.argv[1] if len(sys.argv) > 1 else "status"]()
