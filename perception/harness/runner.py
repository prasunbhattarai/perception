"""Run one configuration over a dataset split: build episodes, build the graph, run the filter,
and return per-episode result rows plus event logs."""
import subprocess
import time
import numpy as np

from .config import Config, validate
from .seeds import Streams
from .. import graphs
from ..data import sim, vr, dot
from ..filters import enkf, hu_kf
from ..filters.transitions import PFTransition, DampedTransition
from ..metrics import Recorder
from ..models import particleformer
from ..paths import ROOT

DATASETS = {"sim": sim, "vr": vr, "dot": dot}
_MODEL_CACHE = {}


def git_commit():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def get_model(cfg):
    if cfg.model_kind == "damped":
        return None
    key = (cfg.model_kind, cfg.model_path, cfg.model_use_vel)
    if key not in _MODEL_CACHE:
        path = cfg.model_path if ":" in cfg.model_path or cfg.model_path.startswith("/") else str(ROOT / cfg.model_path)
        _MODEL_CACHE[key] = particleformer.load(cfg.model_kind, path, cfg.model_use_vel)
    return _MODEL_CACHE[key]


def episode_indices(cfg, n_total):
    if cfg.episodes == "all":
        return list(range(n_total))
    if isinstance(cfg.episodes, int):
        return list(range(min(cfg.episodes, n_total)))
    return list(cfg.episodes)


def run(cfg: Config, data=None, verbose=False):
    problems = validate(cfg)
    if problems:
        raise ValueError("invalid configuration: " + "; ".join(problems))
    mod = DATASETS[cfg.dataset]
    d = data if data is not None else mod.load(cfg.split)
    streams = Streams(cfg)
    model = get_model(cfg)
    trans = (DampedTransition(cfg.damp) if cfg.model_kind == "damped" else
             PFTransition(model, cfg.model_kind) if cfg.filter != "hu_kf" else None)
    rows, events = [], {}
    for e in episode_indices(cfg, mod.n_episodes(d)):
        obs_rng, f_rng = streams.for_episode(e)
        ep = mod.build(d, e, cfg.protocol, obs_rng)
        if ep is None:
            continue
        t0 = time.time()
        P0 = ep.Z[ep.t0]
        G = graphs.build(cfg.graph, P0, cfg.graph_params)
        rec = Recorder(cfg.log_events)
        if cfg.filter == "hu_kf":
            hu_kf.run(ep, graphs.geodesic(P0, G), rec, cfg.q, cfg.hu_R, cfg.hu_kappa, cfg.r_obs, cfg.hu_gripper_mode)
        else:
            filt = cfg.filter == "enkf"
            enkf.run(ep, trans, f_rng, rec, cfg.q,
                     E_noise=G if cfg.corr_noise else None, E_inext=G if cfg.inext else None,
                     sig_l=cfg.sig_l, infl=cfg.infl, filt=filt,
                     loc_D=graphs.geodesic(P0, G) if filt else None, loc_c=cfg.loc_c, ne=cfg.ne, r_obs=cfg.r_obs)
        row = dict(config=cfg.name, dataset=cfg.dataset, protocol=cfg.protocol, split=cfg.split,
                   episode=int(e), episode_name=ep.name, Q=ep.Q, frames=ep.L - ep.t0 - 1,
                   runtime_s=time.time() - t0, **rec.summary())
        rows.append(row)
        if cfg.log_events and rec.events() is not None:
            events[int(e)] = rec.events()
        if verbose:
            print(f"  [{cfg.name}] ep {e} hid={row['err_hidden']:.3f} ({row['runtime_s']:.1f}s)", flush=True)
    return rows, events


def summarize(rows):
    """Mean over episodes of the per-episode means (identical to the 26 Nov aggregation)."""
    out = {}
    for k in ("err_hidden", "haus_hidden", "err_vis", "nees_hidden", "cover95", "runtime_s"):
        v = [r[k] for r in rows if r.get(k) == r.get(k)]          # drop NaN
        out[k] = float(np.mean(v)) if v else float("nan")
    out["n_episodes"] = len(rows)
    return out
