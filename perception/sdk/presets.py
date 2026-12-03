"""Presets: one per object category. Each is the full research configuration it was validated with.

"tshirt"  VALIDATED. The configuration of the real-cloth pipeline (studies/real/eval_rgbench.py): 672-garment VR-Folding
          T-shirt velocity model, hybrid learned + physics forecast, heteroscedastic process noise, reach guard,
          sceptical observation layer (gate 3 sd, front 0.5, r_obs 0.2). Evidence: research/FINDINGS_SUMMARY.md.
"generic" NOT VALIDATED. Same model with larger observation scepticism and process noise; for other cloth items until a
          category model exists (the T-shirt model does not transfer to other real garments: RGBench, 41% plain
          reappearance wins, 90% on moved points).
Other object types (ropes, bags, soft solids) need their own trained motion model: add a preset with its model_path.
"""
import os
from dataclasses import replace
from ..harness.config import Config

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
# tshirt_v1.pt = experiments/results/pfvr_p5_train_tshirt_nodev.pt (same bytes), shipped with the package

_TSHIRT = dict(
    name="sdk_tshirt", dataset="real", protocol="start", split="sdk", episodes=[0],
    filter="enkf", model_kind="pfs", model_path=os.path.join(MODELS, "tshirt_v1.pt"), model_use_vel=True,
    damp=0.8, graph="knn", graph_params={"k": 6}, q=0.06, loc_c=3.0, infl=1.05, ne=48, corr_noise=True, inext=False,
    sig_l=0.15, r_obs=0.2, rng_mode="crn", seed=1, log_events=True, free_space="off", depth_order="off",
    noise_model="hetero", update="enkf", backbone="hybrid", param_aug="off", action_source="gt", obs_model="replay",
    topology_mode="auto", mixture_k=1, fs_margin=0.25, fs_splat_px=2.5, hetero_b=0.5, hetero_d0=3.0, hetero_dmax=6.0,
    robust_cap=4.0, phys_params={"grav": 0.0, "iters": 12, "damp": 0.9, "stiff_scale": 1.0, "coll_r": 0.25,
                                 "rest_mode": "initial"},
    reach_guard="on", obs_params={"gate_k": 3.0, "front": 0.5}, reach_observed="on", hetero_p=2.0,
    calib_labels="appearance")

VALIDATED = {"tshirt"}


def make_config(preset="tshirt", **overrides):
    if preset == "tshirt":
        c = Config(**_TSHIRT)
    elif preset == "generic":
        c = replace(Config(**_TSHIRT), name="sdk_generic", r_obs=0.3, q=0.08,
                    obs_params={"gate_k": 2.5, "front": 0.5})
    else:
        raise ValueError(f"unknown preset {preset!r}; available: tshirt (validated), generic")
    return replace(c, **overrides) if overrides else c
