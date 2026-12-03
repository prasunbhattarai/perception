"""SDK step 2 (3 Dec 2026): (a) confirm the 3-model forecast ensemble on the 208-garment test set; (b) measure the
correlation of the three models' errors directly.

(a) Simulated-tracker configuration (real-tracker observations exist only for the dev set), test_all (208 T-shirts,
    never trained on), both protocols: reference model alone vs model_mix (reference + the two rest-coordinate models,
    member i moved by model i % 3), paired.
(b) dev 70, VR-mid, simulated tracker, model_mix run with a read-only hook: for every hidden tracked particle-frame,
    each model's member-subset mean error e_m (3-vector). rho_ij = sum(e_i . e_j) / sqrt(sum|e_i|^2 sum|e_j|^2);
    MATHEMATICAL_ANALYSIS C1 inferred rho = 0.778 (VR-mid) from the −7.7% gain via sqrt(rho + (1 - rho)/M).
PREDICTION (written before): (a) VR-mid −3 to −8%, VR start −2 to −5%, both p < 0.05; (b) mean pairwise rho 0.70–0.85.
PASS RULE for adopting model_mix as an SDK option: (a) ≥ 3% on VR-mid, p < 0.05, VR start not worse.
Usage: python -I studies/sdk_ensemble.py test <vr_mid|vr_start> | corr | table
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
import step4_layers as S4
from perception.data import vr

OUT = os.path.join(ROOT, "studies", "results", "sdk_ensemble.json")
MIX = ["experiments/results/pfvr_rest_nodev.pt", "experiments/results/pfvr_rest_v2_nodev.pt"]


def test_configs(ds):
    ref = S4.configs()[(ds, "simulated tracker")]
    base = dataclasses.replace(ref, name=f"sdkens_base_test_{ds}", split="test_all", episodes="all")
    return base, dataclasses.replace(base, name=f"sdkens_mix3_test_{ds}", model_mix=list(MIX))


def cmd_test(ds):
    from perception.harness.runner import run
    from perception.harness import store
    for cfg in test_configs(ds):
        d = store.run_dir(cfg)
        if not (d / "meta.json").exists():
            rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
        print(f"done {cfg.name}", flush=True)


def cmd_corr():
    from perception.harness.runner import run
    ref = S4.configs()[("vr_mid", "simulated tracker")]
    cfg = dataclasses.replace(ref, name="sdkens_corr_vr_mid", model_mix=list(MIX))
    S = np.zeros((3, 3)); n = 0
    orig = vr.build

    def build(dd, e, protocol, rng):
        ep = orig(dd, e, protocol, rng)
        if ep is None:
            return None
        def inspect(t, ens):
            nonlocal S, n
            h = np.flatnonzero(~ep.V[t])
            if not len(h):
                return
            E = np.stack([ens[m::3][:, h].mean(0) - ep.X[t, h] for m in range(3)])      # (3, h, 3)
            F = E.reshape(3, -1)
            S += F @ F.T; n += len(h)
        ep.meta["inspect"] = inspect
        return ep
    vr.build = build
    try:
        run(cfg)
    finally:
        vr.build = orig
    rho = S / np.sqrt(np.outer(np.diag(S), np.diag(S)))
    pair = [rho[0, 1], rho[0, 2], rho[1, 2]]
    res = dict(hidden_particle_frames=int(n), rho=rho.tolist(), mean_pairwise_rho=float(np.mean(pair)),
               rms_error_per_model=np.sqrt(np.diag(S) / max(n, 1)).tolist())
    print(json.dumps(res), flush=True)
    all_ = json.load(open(OUT)) if os.path.exists(OUT) else {}
    all_["correlation_dev_vr_mid"] = res
    json.dump(all_, open(OUT, "w"), indent=1)


def cmd_table():
    from scipy.stats import wilcoxon
    import phase4_pilot as P
    all_ = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for ds in ("vr_mid", "vr_start"):
        base, mix = test_configs(ds)
        try:
            a_, b_ = P.load(mix), P.load(base)
        except Exception as ex:
            print(ds, "missing", ex); continue
        if not a_ or a_[0] is None or not b_ or b_[0] is None:
            continue
        pa = {r["episode"]: r["err_hidden"] for r in a_[0]}; pb = {r["episode"]: r["err_hidden"] for r in b_[0]}
        k = sorted(set(pa) & set(pb)); a = np.array([pa[e] for e in k]); b = np.array([pb[e] for e in k])
        all_[f"test_{ds}"] = dict(n=len(k), median=float(np.median(a)), ref=float(np.median(b)),
                                  change=float(np.median(a) / np.median(b) - 1), wins=float(np.mean(a < b)),
                                  p=float(wilcoxon(a, b).pvalue))
        print(ds, json.dumps(all_[f"test_{ds}"]))
    json.dump(all_, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    {"test": lambda: cmd_test(sys.argv[2]), "corr": cmd_corr, "table": cmd_table}[sys.argv[1]]()
