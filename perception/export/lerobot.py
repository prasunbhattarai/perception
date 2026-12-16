"""Object-state features for robot-learning datasets (LeRobot v3 and plain .npz).

A policy that folds cloth can be conditioned on the SDK's estimate instead of (or besides) raw images. These functions
turn one TrackerOutput into fixed-size float32 vectors (no NaN), so they can be stored as dataset features:

    observation.object_state    (N*3,)  particle positions, table frame, metres, flattened x0 y0 z0 x1 ...;
                                        0 where not estimated (see object_sigma)
    observation.object_sigma    (N,)    1-sd radius sqrt(trace(C)/3), metres; SIGMA_UNKNOWN (1 m) where not estimated
    observation.object_visible  (N,)    1.0 = observed this frame, 0.0 = predicted / never seen / not estimated

N = number of particles (225 by default) or len(keypoints) when a subset of particle rows is chosen.
"""
import json, os
import numpy as np

from .common import FLAG, flag_codes, sigma, load_run

SIGMA_UNKNOWN = 1.0          # metres: "no idea" value for points the filter does not estimate (finite, policy-safe)
FEATURE_KEYS = ("observation.object_state", "observation.object_sigma", "observation.object_visible")


def state_features(out, keypoints=None):
    """TrackerOutput-like -> {feature name: float32 array}. keypoints: optional sequence of particle row indices
    (0..N-1) to keep, e.g. a fixed set of semantic points; default all particles."""
    P = np.asarray(out.positions, np.float64); C = np.asarray(out.covariance, np.float64)
    f = flag_codes(out.flags)
    if keypoints is not None:
        kp = np.asarray(keypoints, int); P, C, f = P[kp], C[kp], f[kp]
    ok = np.isfinite(P).all(1) & (f != FLAG["not_estimated"])
    sd = sigma(C)
    sd = np.where(ok & np.isfinite(sd), sd, SIGMA_UNKNOWN)
    return {"observation.object_state": np.where(ok[:, None], P, 0.0).astype(np.float32).ravel(),
            "observation.object_sigma": sd.astype(np.float32),
            "observation.object_visible": (f == FLAG["observed"]).astype(np.float32)}


def lerobot_features(n_points):
    """Feature spec for LeRobotDataset.create(features=...) (merge with the robot's own features)."""
    names3 = [f"p{i}_{c}" for i in range(n_points) for c in "xyz"]
    names1 = [f"p{i}" for i in range(n_points)]
    return {"observation.object_state": {"dtype": "float32", "shape": (3 * n_points,), "names": names3},
            "observation.object_sigma": {"dtype": "float32", "shape": (n_points,), "names": names1},
            "observation.object_visible": {"dtype": "float32", "shape": (n_points,), "names": names1}}


def run_features(run_dir, keypoints=None):
    """Saved run -> {feature: (T, D) float32} plus frame_index (T,)."""
    run = load_run(run_dir)
    rows = [state_features(run.frame(t), keypoints) for t in range(run.T)]
    F = {k: np.stack([r[k] for r in rows]) for k in FEATURE_KEYS}
    F["frame_index"] = run.frame_index.copy()
    return F


def export_npz_features(run_dir, out, keypoints=None):
    """Saved run -> .npz with the three features (T, D) float32, frame_index (T,), vertex_ids (N,) and a JSON
    feature spec (key "features_json"). Returns the dict written."""
    run = load_run(run_dir)
    F = run_features(run_dir, keypoints)
    n = F["observation.object_sigma"].shape[1]
    vid = run.vertex_ids if keypoints is None else run.vertex_ids[np.asarray(keypoints, int)]
    spec = {k: {**v, "shape": list(v["shape"]), "names": None} for k, v in lerobot_features(n).items()}
    data = {k.replace(".", "__"): v for k, v in F.items()}
    data.update(vertex_ids=np.asarray(vid), fps=np.float64(run.fps or 0.0),
                features_json=np.array(json.dumps({"features": spec, "sigma_unknown_m": SIGMA_UNKNOWN,
                                                   "units": "metres, table frame (z up, table z=0)"})))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez_compressed(out, **data)
    return data


def add_to_lerobot_dataset(dataset, run_dir, task, frame_fn=None, keypoints=None, save_episode=True):
    """UNTESTED (lerobot is not installed in the development environment). Appends one saved run as one episode of a
    LeRobot v3 dataset (lerobot >= 0.4, `LeRobotDataset.add_frame(frame)` with frame["task"], then `save_episode()`).

    dataset: a LeRobotDataset created with features that include lerobot_features(N) (plus the robot's own).
    frame_fn(k) -> dict: the robot's other features for recording frame k (images, observation.state, action, ...);
    LeRobot validates that every declared feature is present in each frame.
    Call dataset.finalize() once after the last episode (LeRobot v3 writes parquet footers there).
    API checked against huggingface/lerobot main, src/lerobot/datasets/lerobot_dataset.py (Dec 2026).
    """
    try:
        import lerobot  # noqa: F401
    except ImportError as e:
        raise ImportError("add_to_lerobot_dataset needs lerobot (pip install lerobot)") from e
    run = load_run(run_dir)
    for t in range(run.T):
        k = int(run.frame_index[t])
        frame = dict(frame_fn(k)) if frame_fn is not None else {}
        frame.update(state_features(run.frame(t), keypoints))
        frame["task"] = task
        dataset.add_frame(frame)
    if save_episode:
        dataset.save_episode()
    return run.T
