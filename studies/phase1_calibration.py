"""Phase 1 study: calibration of hidden-part uncertainty (factor F3) on top of the winner.

Hypothesis H1 (IMPLEMENTATION_PLAN.md):
    Online ACI driven by re-observation innovations reaches 95% +/- 3% coverage on DOT after
    warm-up, where offline quantile calibration reached only 0.74.

For each dataset there is a calibration split, used for the offline fit and for tuning gamma,
and an evaluation split. Runs use common random numbers (rng_mode="crn"). The winner
configurations reuse the hyperparameters tuned on 26 Nov.

Usage: python -I studies/phase1_calibration.py <dataset> [<dataset> ...]   (dataset: dot | sim | vr)
"""
import dataclasses
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from perception.harness.config import Config
from perception.harness.runner import run, summarize
from perception.harness import store
from perception import calibration as cal

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "phase1.json")


def base(dataset):
    if dataset == "sim":
        return Config(dataset="sim", protocol="B", rng_mode="crn", seed=1, model_kind="pfs",
                      model_path="experiments/results/pfsim_faith_mse.pt")
    if dataset == "vr":
        return Config(dataset="vr", rng_mode="crn", seed=1, model_kind="pfs",
                      model_path="experiments/results/pfvr_faith_mse.pt")
    return Config(dataset="dot", protocol="full", rng_mode="crn", seed=1, model_kind="pf2",
                  model_path="experiments/results/pfdot17_vel.pt", model_use_vel=True)


def variants(dataset):
    """(tag, overrides, calibration split, evaluation split)."""
    knn = dict(graph="knn", graph_params=dict(k=6))
    ccc = dict(graph="ccc", graph_params=dict(r=0.8, h=0.5))
    if dataset == "sim":
        return [("knn_pf_enkf", dict(**knn, q=0.06, loc_c=3.0), "val", "test_big"),
                ("ccc_pf_enkf", dict(**ccc, q=0.06, loc_c=3.0), "val", "test_big")]
    if dataset == "vr":
        out = []
        for prot, q in (("start", 0.06), ("mid", 0.12)):
            out += [(f"{prot}_knn_pf_enkf", dict(**knn, protocol=prot, q=q, loc_c=3.0), "val", "test_all"),
                    (f"{prot}_ccc_pf_enkf", dict(**ccc, protocol=prot, q=q, loc_c=3.0), "val", "test_all")]
        return out
    ccc_dot = dict(graph="ccc", graph_params=dict(r=0.8, h=1.0))
    return [("knn_pf_enkf", dict(**knn, q=0.03, loc_c=3.0), "calib", "test"),
            ("ccc_pf_enkf_inext", dict(**ccc_dot, q=0.03, loc_c=3.0, inext=True, sig_l=0.15), "calib", "test"),
            ("hu_kf", dict(**ccc_dot, filter="hu_kf", q=0.05, hu_R=5.0, hu_kappa=0.5, hu_gripper_mode="node"), "calib", "test")]


def get(cfg):
    """Run (or load from the result store) and return rows and events."""
    if store.is_cached(cfg):
        rid = store.run_id(cfg)
        return store.load_rows(rid), store.load_events(rid)
    t = time.time()
    rows, ev = run(cfg)
    store.save(cfg, rows, ev)
    print(f"    ran {cfg.name} on {cfg.split}: n={len(rows)} ({time.time()-t:.0f}s)", flush=True)
    return rows, ev


def main(datasets):
    allres = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for ds in datasets:
        b = base(ds)
        for tag, over, csplit, esplit in variants(ds):
            name = f"p1_{ds}_{tag}"
            cfg_c = dataclasses.replace(b, name=name + "_cal", split=csplit, **over)
            cfg_e = dataclasses.replace(b, name=name + "_eval", split=esplit, **over)
            print(f"\n=== {name} ===", flush=True)
            _, ev_c = get(cfg_c)
            rows_e, ev_e = get(cfg_e)
            acc = summarize(rows_e)
            off = cal.fit_offline(ev_c)
            g, gres = cal.tune_gamma(ev_c)
            gt, _ = cal.tune_gamma(ev_c, method="aci_tau")
            res = dict(accuracy=acc, offline_scales=off.tolist(), gamma=g, gamma_tau=gt, gamma_grid=gres, methods={})
            for m, gm in (("raw", g), ("offline", g), ("aci", g), ("aci_warm", g), ("aci_tau", gt)):
                r = cal.evaluate(ev_e, m, gamma=gm, offline_scales=off)
                res["methods"][m] = r
                c = r["coverage"]
                print(f"  {m:9s} cov 50/68/90/95/99 = {c['50%']:.2f}/{c['68%']:.2f}/{c['90%']:.2f}/{c['95%']:.2f}/{c['99%']:.2f}"
                      f"  cal.err {r['cal_error']:.3f}  95%: reappearing {r['cov95_reappearing']:.2f} / never {r['cov95_never_reappearing']:.2f}"
                      f"  rolling95 first->last {r['roll95_first']:.2f}->{r['roll95_last']:.2f}  s95 {r['final_scale95']:.2f}", flush=True)
            print(f"  accuracy (CRN, {esplit}): hid={acc['err_hidden']:.4f}  n={acc['n_episodes']}  gamma={g} gamma_tau={gt}", flush=True)
            allres[name] = res
            os.makedirs(os.path.dirname(OUT), exist_ok=True)
            json.dump(allres, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:] or ["dot", "sim"])
