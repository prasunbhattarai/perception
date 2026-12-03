"""Research experiment (3 Dec 2026): multi-model forecast ensemble (lit_filtering_theory.md rank 2). Member i is moved
by model i % 3: reference 672-garment model + the two rest-coordinate models trained today (same data and recipe,
different inputs). Theory: if the models' drift errors have correlation rho, the bias of the ensemble mean shrinks
by sqrt(rho + (1 - rho)/M). Caveat: same data, same seed -> rho likely high.
Prediction (written before the run): -1% to -4% on VR-mid with the real tracker.
Pass rule: VR-mid real tracker >= 3% better median, paired p < 0.05, VR start not worse. Two rounds max.
Usage: python -I studies/research_mix.py run | table
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
import step4_layers as S4

OUT = os.path.join(ROOT, "studies", "results", "research_mix.json")
MIX = ["experiments/results/pfvr_rest_nodev.pt", "experiments/results/pfvr_rest_v2_nodev.pt"]


def configs():
    for (ds, tag), ref in S4.configs().items():
        if tag == "TAPNext++ + sceptical":
            yield ds, ref, dataclasses.replace(ref, name=f"rmix3_{ds}", model_mix=list(MIX))


def cmd_run():
    from perception.harness.runner import run
    from perception.harness import store
    for ds, ref, new in configs():
        for cfg in (ref, new):
            d = store.run_dir(cfg)
            if (d / "meta.json").exists():
                continue
            rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
            print(f"done {cfg.name} median hid={np.median([r['err_hidden'] for r in rows]):.4f}", flush=True)


def cmd_table():
    from scipy.stats import wilcoxon
    import phase4_pilot as P
    res = {}
    for ds, ref, new in configs():
        a_, b_ = P.load(new), P.load(ref)
        pa = {r["episode"]: r["err_hidden"] for r in a_[0]}; pb = {r["episode"]: r["err_hidden"] for r in b_[0]}
        k = sorted(set(pa) & set(pb)); a = np.array([pa[e] for e in k]); b = np.array([pb[e] for e in k])
        r = dict(n=len(k), median=float(np.median(a)), ref=float(np.median(b)), change=float(np.median(a) / np.median(b) - 1),
                 wins=float(np.mean(a < b)), p=float(wilcoxon(a, b).pvalue))
        res[ds] = r
        print(ds, json.dumps(r))
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    {"run": cmd_run, "table": cmd_table}[sys.argv[1]]()
