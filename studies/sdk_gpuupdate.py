"""SDK step 3 (3 Dec 2026): validate the opt-in GPU float32 EnKF correction step (cfg.gpu_update).

Same random draws (CPU generator, same order); only the matrix algebra runs in float32 on the GPU. Not bit-identical,
so it is checked statistically: realistic configuration (TAPNext++ + sceptical filter, current noise; step4_layers),
dev 70, both protocols, paired against the cached float64 CPU runs. Speed: per-frame wall time from the rows (the two
protocols run in parallel, as the cached reference runs did).
PREDICTION (written before): median hidden-error change within ±0.5% (float32 differs at ~1e-7 relative; the filter
amplifies differences to the ~1% per-episode level seen between repeat GPU runs, which averages out in the median);
per-frame time −20 to −50% (ENGINEERING_FEASIBILITY: update 23–129 ms CPU vs 2.7–7.4 ms GPU; other costs unchanged).
PASS RULE: median change within ±1% on both protocols AND Wilcoxon p > 0.05 or change < 0 -> enable gpu_update in the
SDK presets.
Usage: python -I studies/sdk_gpuupdate.py run <vr_mid|vr_start> | table
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
import step4_layers as S4

OUT = os.path.join(ROOT, "studies", "results", "sdk_gpuupdate.json")


def configs(ds):
    ref = S4.configs()[(ds, "TAPNext++ + sceptical")]
    return ref, dataclasses.replace(ref, name=f"sdkgpu_{ds}", gpu_update=True)


def cmd_run(ds):
    from perception.harness.runner import run
    from perception.harness import store
    ref, new = configs(ds)
    d = store.run_dir(new)
    if not (d / "meta.json").exists():
        rows, _, _ = run(new, resume_dir=d); store.finalize(new, d, rows)
    print(f"done {new.name}", flush=True)


def cmd_table():
    from scipy.stats import wilcoxon
    import phase4_pilot as P
    res = {}
    for ds in ("vr_mid", "vr_start"):
        ref, new = configs(ds)
        try:
            a_, b_ = P.load(new), P.load(ref)
        except Exception as ex:
            print(ds, "missing", ex); continue
        if not a_ or a_[0] is None:
            continue
        pa = {r["episode"]: r for r in a_[0]}; pb = {r["episode"]: r for r in b_[0]}
        k = sorted(set(pa) & set(pb))
        a = np.array([pa[e]["err_hidden"] for e in k]); b = np.array([pb[e]["err_hidden"] for e in k])
        ta = np.array([pa[e]["runtime_s"] / max(pa[e]["frames"], 1) for e in k]); tb = np.array([pb[e]["runtime_s"] / max(pb[e]["frames"], 1) for e in k])
        res[ds] = dict(n=len(k), median=float(np.median(a)), ref=float(np.median(b)), change=float(np.median(a) / np.median(b) - 1),
                       wins=float(np.mean(a < b)), p=float(wilcoxon(a, b).pvalue),
                       ms_per_frame=float(np.median(ta) * 1000), ref_ms_per_frame=float(np.median(tb) * 1000),
                       time_change=float(np.median(ta) / np.median(tb) - 1))
        print(ds, json.dumps(res[ds]))
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    cmd_run(sys.argv[2]) if sys.argv[1] == "run" else cmd_table()
