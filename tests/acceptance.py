"""Phase-0 acceptance test: the new harness must reproduce the 26 Nov results within ±1%.

Runs the key baselines in rng_mode="legacy", which replays the original random streams, with
the hyperparameters that were tuned on 26 Nov. Each result is compared with the stored value
in experiments/results/*.json.

Usage (from the repository root): python -I -m tests.acceptance [quick]
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root (works with -I)
from perception.harness.config import Config
from perception.harness.runner import run, summarize
from perception.paths import MODEL_DIR

TOL = 0.01


def expected():
    sim = json.load(open(MODEL_DIR / "p6_combined.json"))["B"]
    vr = json.load(open(MODEL_DIR / "p6_vr.json"))
    dot = json.load(open(MODEL_DIR / "dot20_combined.json"))
    hu = json.load(open(MODEL_DIR / "hu_ekf.json"))["results"]["Hu faithful (CCC-EGD, hidden Q x0.5)"]
    return {
        "sim_ccc_pf_enkf": sim["D  CCC + PF + EnKF"]["err_hidden"],
        "sim_knn_pf_enkf": sim["D  kNN + PF + EnKF"]["err_hidden"],
        "sim_hu_ccc": sim["E1 Hu-WRM + KF [CCC]"]["err_hidden"],
        "sim_pf_alone": sim["A  PF alone (no filter)"]["err_hidden"],
        "vr_start_knn_pf_enkf": vr["start"]["D  kNN + PF + EnKF"]["err_hidden"],
        "vr_mid_ccc_pf_enkf": vr["mid"]["D  CCC + PF + EnKF"]["err_hidden"],
        "dot_knn_pf_enkf": dot["D  kNN + PF + EnKF"]["err_hidden"],
        "dot_ccc_inext": dot["D+ CCC + PF + EnKF + inext"]["err_hidden"],
        "dot_hu_p1": sum(x["err_hidden"] for x in hu) / len(hu),
    }


def configs():
    S = dict(dataset="sim", protocol="B", split="test", episodes=100, rng_mode="legacy", seed=1,
             model_kind="pfs", model_path="experiments/results/pfsim_faith_mse.pt")
    V = dict(dataset="vr", split="test", rng_mode="legacy", seed=1, model_kind="pfs",
             model_path="experiments/results/pfvr_faith_mse.pt")
    D = dict(dataset="dot", protocol="p1", split="test", rng_mode="legacy", seed=1, model_kind="pf2",
             model_path="experiments/results/pfdot20_vel.pt", model_use_vel=True)
    ccc_sim = dict(graph="ccc", graph_params=dict(r=0.8, h=0.5))
    ccc_dot = dict(graph="ccc", graph_params=dict(r=0.8, h=1.0))
    knn = dict(graph="knn", graph_params=dict(k=6))
    return [
        Config(name="sim_ccc_pf_enkf", **S, **ccc_sim, q=0.06, loc_c=3.0),
        Config(name="sim_knn_pf_enkf", **S, **knn, q=0.06, loc_c=3.0),
        Config(name="sim_hu_ccc", **S, **ccc_sim, filter="hu_kf", q=0.06, hu_R=2.0, hu_kappa=0.5),
        Config(name="sim_pf_alone", **S, graph="none", filter="model_only", q=0.0, corr_noise=False),
        Config(name="vr_start_knn_pf_enkf", **V, protocol="start", **knn, q=0.06, loc_c=3.0),
        Config(name="vr_mid_ccc_pf_enkf", **V, protocol="mid", **ccc_sim, q=0.12, loc_c=3.0),
        Config(name="dot_knn_pf_enkf", **D, **knn, q=0.03, loc_c=3.0),
        Config(name="dot_ccc_inext", **D, **ccc_dot, q=0.03, loc_c=3.0, inext=True, sig_l=0.15),
        Config(name="dot_hu_p1", **D, **ccc_dot, filter="hu_kf", q=0.05, hu_R=5.0, hu_kappa=0.5, hu_gripper_mode="node"),
    ]


if __name__ == "__main__":
    quick = "quick" in sys.argv[1:]
    exp = expected()
    ok_all = True
    for cfg in configs():
        if quick and cfg.dataset == "sim" and cfg.filter != "hu_kf":
            continue
        t = time.time()
        rows, _ = run(cfg)
        got = summarize(rows)["err_hidden"]
        rel = abs(got - exp[cfg.name]) / exp[cfg.name]
        ok = rel <= TOL
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'}  {cfg.name:24s} expected {exp[cfg.name]:.4f}  got {got:.4f}  "
              f"rel.diff {rel*100:.3f}%  ({time.time()-t:.0f}s, n={len(rows)})", flush=True)
    print("ACCEPTANCE", "PASSED" if ok_all else "FAILED")
