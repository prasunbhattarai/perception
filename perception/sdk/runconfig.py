"""Run configuration files (YAML or JSON): the DeformableTracker settings of a run, saved with every result so a score
can be reproduced.

    # perception.yaml
    preset: tshirt
    whole_object: true          # whole garment: late tracks + skinned dense mesh (the official realistic setting)
    hidden_model: auto          # auto | none | <path to weights>
    silhouette: true
    calibrate: true
    tracker_every: 1            # feed the point tracker every camera frame, run the filter on every Nth (advance())
    monitor: {alpha: 0.05, window: 5}

`load(path)` -> dict (validated keys); `tracker_kwargs(cfg)` -> keyword arguments for DeformableTracker.
"""
import json, os

TRACKER_KEYS = {"preset", "n_particles", "whole_object", "hidden_model", "hidden_pull", "hidden_mode", "hidden_min_obs",
                "hidden_gap", "silhouette", "late_tracks", "birth_params", "calibrate", "cal_s0", "cal_gamma", "cal_events",
                "cal_beta", "cal_target", "obs_mask", "obs_mask_spacings", "capacity", "seed", "session"}
OTHER_KEYS = {"tracker_every", "monitor", "export", "notes"}
DEFAULTS = dict(preset="tshirt", whole_object=False, hidden_model="auto", silhouette=True, calibrate=True, tracker_every=1)


def load(path):
    txt = open(path, encoding="utf-8").read()
    if path.endswith((".yaml", ".yml")):
        import yaml
        cfg = yaml.safe_load(txt) or {}
    else:
        cfg = json.loads(txt)
    bad = set(cfg) - TRACKER_KEYS - OTHER_KEYS
    if bad:
        raise ValueError(f"{path}: unknown keys {sorted(bad)}; allowed: {sorted(TRACKER_KEYS | OTHER_KEYS)}")
    if str(cfg.get("hidden_model", "auto")).lower() in ("none", "off", "false"):
        cfg["hidden_model"] = None
    return {**DEFAULTS, **cfg}


def tracker_kwargs(cfg):
    return {k: v for k, v in cfg.items() if k in TRACKER_KEYS}


def save(cfg, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    json.dump(cfg, open(path, "w", encoding="utf-8"), indent=1, default=str)
