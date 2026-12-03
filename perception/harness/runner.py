"""Run one configuration over a dataset split: build episodes, build the graph, run the filter,
and return per-episode result rows plus event logs."""
import subprocess
import time
from dataclasses import replace
import numpy as np

from .config import Config, validate
from .seeds import Streams
from .. import graphs
from ..data import sim, vr, dot, real
from ..filters import enkf, hu_kf
from ..filters.transitions import PFTransition, DampedTransition
from ..metrics import Recorder
from ..models import particleformer
from ..paths import ROOT

DATASETS = {"sim": sim, "vr": vr, "dot": dot, "real": real}
_MODEL_CACHE = {}


def git_commit():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def _abs(path):
    return path if ":" in path or path.startswith("/") else str(ROOT / path)


def get_model(cfg):
    if cfg.model_kind == "damped":
        return None
    key = (cfg.model_kind, cfg.model_path, cfg.model_use_vel)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = particleformer.load(cfg.model_kind, _abs(cfg.model_path), cfg.model_use_vel)
    return _MODEL_CACHE[key]


def episode_indices(cfg, n_total):
    if cfg.episodes == "all":
        return list(range(n_total))
    if isinstance(cfg.episodes, int):
        return list(range(min(cfg.episodes, n_total)))
    return list(cfg.episodes)


def feature_kwargs(cfg):
    mode = "sparse" if cfg.free_space in ("off", "project") else cfg.free_space
    fs = dict(margin=cfg.fs_margin, splat_px=cfg.fs_splat_px, mode=mode)
    return dict(free_space=fs if cfg.free_space != "off" else None,
                depth_order=fs if cfg.depth_order == "on" else None,
                hetero=dict(b=cfg.hetero_b, d0=cfg.hetero_d0, dmax=cfg.hetero_dmax, p=cfg.hetero_p) if cfg.noise_model == "hetero" else None,
                robust=dict(cap=cfg.robust_cap) if cfg.update == "robust" else None,
                reach=dict(factor=cfg.reach_factor, margin=cfg.reach_margin, observed=cfg.reach_observed == "on")
                if cfg.reach_guard == "on" else None)


def make_transition(cfg):
    """The forecast model of a configuration (learned / mixture / physics / hybrid). Shared by run() and the SDK."""
    model = get_model(cfg)
    trans = (DampedTransition(cfg.damp) if cfg.model_kind == "damped" else
             PFTransition(model, cfg.model_kind) if cfg.filter != "hu_kf" else None)
    if cfg.model_mix and trans is not None and cfg.model_kind in ("pfs", "pf2"):
        from ..filters.transitions import MixTransition
        extra = [PFTransition(get_model(replace(cfg, model_path=p, model_use_vel=particleformer.uses_velocity(_abs(p)))), cfg.model_kind)
                 for p in cfg.model_mix]
        trans = MixTransition([trans] + extra)
    pp = {**(cfg.phys_params or {}), **({"param_est": True} if cfg.param_aug == "on" else {})}
    if cfg.backbone == "physics":
        from ..filters.pbd import PBDTransition
        trans = PBDTransition(pp)
    elif cfg.backbone == "hybrid":
        from ..filters.pbd import HybridTransition
        trans = HybridTransition(trans, pp, alpha=cfg.hybrid_alpha)
    return trans


def episode_iter(cfg, ep, trans, f_rng, obs=None):
    """Per-episode EnKF setup (graph, recorder, feature switches, observation model) and the frame generator
    (filters.enkf.run_iter). Shared by run() and the SDK (perception/sdk). obs: an observation model instance to use
    instead of the one cfg.obs_model would build (the SDK passes a live one). Returns (recorder, generator, obs)."""
    P0 = ep.Z[ep.t0]
    G = graphs.build(cfg.graph, P0, cfg.graph_params)
    rec = Recorder(cfg.log_events)
    filt = cfg.filter == "enkf"
    fk = feature_kwargs(cfg)
    if fk.get("reach") is not None and "template" in ep.meta:      # cloth surface distance between tracked nodes
        T_ = ep.meta["template"]; fk["reach"]["D"] = T_.surface_distance(np.asarray(T_.nodes))
    if obs is None and cfg.obs_model in ("assoc", "depth", "tracks", "replay"):
        from ..filters.observe import Associator, DepthAnchors, Tracks, Replay
        T_ = ep.meta.get("template")
        cls = {"assoc": Associator, "depth": DepthAnchors, "tracks": Tracks, "replay": Replay}[cfg.obs_model]
        op = dict(cfg.obs_params or {})
        if cfg.tangent_guard: op["guard_frames"] = int(cfg.tangent_guard)
        if cfg.calib_labels != "all": op["calib_labels"] = cfg.calib_labels
        obs = cls(ep, op or None, T_.surface_distance(np.asarray(T_.nodes)) if T_ is not None else None, cfg.r_obs)
    it = enkf.run_iter(ep, trans, f_rng, rec, cfg.q,
                       E_noise=G if cfg.corr_noise else None, E_inext=G if cfg.inext else None,
                       sig_l=cfg.sig_l, infl=cfg.infl, filt=filt,
                       loc_D=graphs.geodesic(P0, G) if filt else None, loc_c=cfg.loc_c, ne=cfg.ne, r_obs=cfg.r_obs,
                       obs=obs, gpu_update=getattr(cfg, "gpu_update", False), **fk)
    return rec, it, obs


def run(cfg: Config, data=None, verbose=False, resume_dir=None, deadline=None):
    """Run cfg over its episodes.

    resume_dir: per-episode results are written there as they finish (atomic writes), and
                episodes already present are loaded instead of recomputed. This makes a run
                resumable at episode granularity.
    deadline  : time.time() value. Stop (cleanly, between episodes) once it is passed.
                Returns (rows, events, complete_flag) when resume_dir is given.
    """
    problems = validate(cfg)
    if problems:
        raise ValueError("invalid configuration: " + "; ".join(problems))
    mod = DATASETS[cfg.dataset]
    d = data if data is not None else mod.load(cfg.split)
    streams = Streams(cfg)
    trans = make_transition(cfg)
    rows, events = [], {}
    complete = True
    if resume_dir is not None:
        from . import store as _store
    if cfg.rng_mode == "legacy" and resume_dir is not None:
        raise ValueError("legacy RNG shares one stream across episodes; it is not resumable")
    for e in episode_indices(cfg, mod.n_episodes(d)):
        if resume_dir is not None:
            got = _store.load_episode(resume_dir, e)
            if got is not None:
                if got[0] is not None:
                    rows.append(got[0])
                    if got[1]: events[int(e)] = got[1]
                continue
            if deadline is not None and time.time() > deadline:
                complete = False
                break
        obs_rng, f_rng = streams.for_episode(e)
        ep = mod.build(d, e, cfg.protocol, obs_rng)
        if ep is None:
            if resume_dir is not None:
                _store.save_episode(resume_dir, e, None, None)       # mark "not applicable"
            continue
        t0 = time.time()
        obs = None
        if cfg.filter == "hu_kf":
            rec = Recorder(cfg.log_events)
            P0 = ep.Z[ep.t0]
            G = graphs.build(cfg.graph, P0, cfg.graph_params)
            hu_kf.run(ep, graphs.geodesic(P0, G), rec, cfg.q, cfg.hu_R, cfg.hu_kappa, cfg.r_obs, cfg.hu_gripper_mode)
        else:
            rec, it, obs = episode_iter(cfg, ep, trans, f_rng)
            for _ in it:
                pass
        row = dict(config=cfg.name, dataset=cfg.dataset, protocol=cfg.protocol, split=cfg.split,
                   episode=int(e), episode_name=ep.name, Q=ep.Q, frames=ep.L - ep.t0 - 1,
                   runtime_s=time.time() - t0, **rec.summary())
        if cfg.reach_guard == "on" or cfg.backbone != "learned":           # Phase-3 safety counters
            row["n_reach"] = int(getattr(rec, "n_reach", 0))
            if cfg.reach_observed == "on" or getattr(rec, "n_singular", 0):
                row["n_member_repair"] = int(getattr(rec, "n_member_repair", 0)); row["n_singular"] = int(getattr(rec, "n_singular", 0))
            row["n_phys_reset"] = int(getattr(trans, "resets", 0)); trans.resets = 0
            if cfg.param_aug == "on" and hasattr(trans, "params_summary"):
                row.update({f"mat_{k}": v for k, v in trans.params_summary().items()})
        if cfg.obs_model != "oracle" and cfg.filter == "enkf" and obs is not None:
            row.update(obs.summary())
        from ..task_metrics import episode_metrics                       # extra columns only (SDK step 4)
        row.update(episode_metrics(ep, rec.est, ep.meta.get("spacing_m")))
        rows.append(row)
        ev = rec.events() if cfg.log_events else None
        if ev is not None:
            events[int(e)] = ev
        if resume_dir is not None:
            _store.save_episode(resume_dir, e, row, ev)
        if verbose:
            print(f"  [{cfg.name}] ep {e} hid={row['err_hidden']:.3f} ({row['runtime_s']:.1f}s)", flush=True)
    if resume_dir is not None:
        return rows, events, complete
    return rows, events


def summarize(rows):
    """Mean over episodes of the per-episode means (identical to the 26 Nov aggregation)."""
    out = {}
    for k in ("err_hidden", "haus_hidden", "err_vis", "nees_hidden", "cover95", "runtime_s"):
        v = [r[k] for r in rows if r.get(k) == r.get(k)]          # drop NaN
        out[k] = float(np.mean(v)) if v else float("nan")
    out["n_episodes"] = len(rows)
    return out
