"""Run configuration: one switch per factor, plus validity rules (IMPLEMENTATION_PLAN.md §2).

The fields cover what Phase 0 implements. The later factors (F1, F2, F4–F12) appear as fields
already, so that configurations and stored results keep a stable schema. Until a factor is
implemented, any value other than its baseline is rejected by `validate`.
"""
from dataclasses import dataclass, field, asdict
import json

IMPLEMENTED = {
    "free_space": ["off", "project", "depth", "silhouette", "both"], "depth_order": ["off", "on"], "noise_model": ["scalar", "hetero"],
    "update": ["enkf", "robust"], "backbone": ["learned", "physics", "hybrid"], "param_aug": ["off", "on"], "obs_model": ["oracle", "assoc", "depth", "tracks", "replay"],
    "mixture_k": [1], "topology_mode": ["static", "auto"],
}


PHASE3_DEFAULTS = {"phys_params": None, "hybrid_alpha": 0.6, "reach_guard": "off", "reach_factor": 1.3, "reach_margin": 1.5,
                   "obs_params": None, "reach_observed": "off",
                   "hetero_p": 1.0, "tangent_guard": 0, "calib_labels": "all", "model_mix": None,
                   "gpu_update": False}       # Phase 5                       # Phase 4 parameters share the same rule


@dataclass
class Config:
    name: str = "run"
    dataset: str = "sim"                 # sim | vr | dot
    protocol: str = "B"                  # sim: A|B ; vr: start|mid ; dot: p1
    split: str = "test"
    episodes: object = "all"             # "all" | int n (first n) | list of indices
    filter: str = "enkf"                 # enkf | model_only | hu_kf
    model_kind: str = "pfs"              # pfs | pf2 | damped
    model_path: str = ""
    model_use_vel: bool = False
    damp: float = 0.8
    graph: str = "knn"                   # none | knn | ccc | radius
    graph_params: dict = field(default_factory=dict)
    q: float = 0.06
    loc_c: float = 3.0
    infl: float = 1.05
    ne: int = 48
    corr_noise: bool = True              # process noise correlated over the graph
    inext: bool = False                  # F12 inextensibility pseudo-observations
    sig_l: float = 0.15
    r_obs: float = 0.1
    hu_R: float = 2.0
    hu_kappa: float = 0.5
    hu_gripper_mode: str = "extra"       # extra | node
    rng_mode: str = "crn"                # legacy | crn
    seed: int = 1
    log_events: bool = True
    # ---- future factors (baseline values only, until implemented) ----
    free_space: str = "off"              # F1
    depth_order: str = "off"             # F2
    noise_model: str = "scalar"          # F4
    update: str = "enkf"                 # F5
    backbone: str = "learned"            # F6
    param_aug: str = "off"               # F7
    action_source: str = "gt"            # F8
    obs_model: str = "oracle"            # F9
    topology_mode: str = "static"        # F10 ("auto": graph chosen per dataset on validation; set graph accordingly)
    mixture_k: int = 1                   # F11
    # ---- Phase-2 feature parameters ----
    fs_margin: float = 0.25              # F1/F2 depth margin (grid units)
    fs_splat_px: float = 2.5             # observed-surface splat radius (pixels)
    hetero_b: float = 1.0                # F4
    hetero_d0: float = 3.0
    hetero_dmax: float = 6.0
    robust_cap: float = 4.0              # F5
    # ---- Phase-3 parameters (omitted from the run-ID hash while at default, so older run IDs are unchanged) ----
    phys_params: dict = None             # F6 physics settings (calibrated per dataset on training data)
    hybrid_alpha: float = 0.6            # F6 hybrid: how far physics may move the learned prediction
    reach_guard: str = "off"             # safety cap: hidden particle within (factor * cloth surface distance + margin) of a visible one
    reach_factor: float = 1.3
    reach_margin: float = 1.5
    # ---- Phase-4 parameters (same rule) ----
    obs_params: dict = None              # F9 observation-model settings (filters.observe.ASSOC_DEFAULT)
    reach_observed: str = "off"          # safety cap also on observed particles (within reach_margin of their observation)
    # ---- Phase-5 parameters (same rule) ----
    hetero_p: float = 1.0                # F4 growth exponent: g = 1 + b * (min(d, dmax) / d0) ** p   (1 = Phase 2 rule)
    tangent_guard: int = 0               # frames a geometric re-match may only correct along the surface normal (0 = off)
    calib_labels: str = "all"            # "appearance": calibration learns only from appearance re-identifications
    model_mix: list = None               # Phase 5d multi-model ensemble: extra model paths; member i uses model i % (1 + len)
    gpu_update: bool = False             # SDK step 3: EnKF correction step in float32 on the GPU (random draws unchanged, CPU)

    def to_json(self):
        d = asdict(self)
        for k, v in PHASE3_DEFAULTS.items():
            if d.get(k) == v:
                d.pop(k)
        return json.dumps(d, indent=1)

    @staticmethod
    def from_dict(d):
        return Config(**d)


def validate(c: Config):
    """Return a list of problems; an empty list means the configuration is valid."""
    p = []
    ok_proto = {"sim": {"A", "B"}, "vr": {"start", "mid"}, "dot": {"p1", "full"}, "real": {"start"}}
    if c.dataset not in ok_proto: p.append(f"unknown dataset {c.dataset}")
    elif c.protocol not in ok_proto[c.dataset]: p.append(f"protocol {c.protocol} invalid for {c.dataset}")
    if c.filter not in ("enkf", "model_only", "hu_kf"): p.append(f"unknown filter {c.filter}")
    if c.filter != "hu_kf" and c.model_kind in ("pfs", "pf2") and not c.model_path: p.append("model_path required")
    if c.dataset == "dot" and c.model_kind == "pfs": p.append("DOT models are pf2 (held corners, no grasp flag)")
    if c.dataset in ("sim", "vr") and c.model_kind == "pf2": p.append("sim/vr models are pfs")
    if c.filter == "hu_kf" and c.hu_gripper_mode == "node" and c.dataset != "dot": p.append("gripper_mode node only for DOT")
    if c.inext and c.graph == "none": p.append("inext requires a graph")
    if c.filter == "model_only" and c.inext: p.append("inext needs a filter update")
    # ---- structural rules from the plan (Section 2.1) ----
    if c.depth_order != "off" and c.free_space == "off": p.append("F2 depth_order requires F1 free_space")
    if c.param_aug != "off" and c.backbone == "learned": p.append("F7 param_aug requires a physics backbone (F6)")
    if c.backbone == "hybrid" and c.model_kind not in ("pfs", "pf2"): p.append("F6 hybrid needs a learned model")
    if c.obs_model != "oracle" and c.param_aug != "off": p.append("F7 scores members on labelled re-observations; not label-free yet")
    if c.obs_model != "oracle" and c.filter != "enkf": p.append("F9 observation models are implemented in the EnKF only")
    if c.mixture_k > 1 and c.free_space == "off" and c.obs_model == "oracle":
        p.append("F11 mixture needs discriminating evidence (F1 or non-oracle F9)")
    if c.action_source == "estimated" and c.dataset == "sim": p.append("F8 estimated actions need video (not in sim)")
    if (c.free_space != "off" or c.depth_order != "off") and c.dataset == "dot":
        p.append("F1/F2 need physical occlusion; DOT occlusions are synthetic patches")
    if c.filter != "enkf" and (c.free_space != "off" or c.depth_order != "off" or c.noise_model != "scalar" or c.update != "enkf"):
        p.append("Phase-2 features are implemented in the EnKF only")
    for k, allowed in IMPLEMENTED.items():
        if getattr(c, k) not in allowed: p.append(f"factor {k}={getattr(c, k)} not implemented yet")
    return p
