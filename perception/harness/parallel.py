"""Step 0c (NEXT_STEPS_PLAN.md): run one configuration's episodes in parallel worker processes.

Every episode draws its random numbers from its own index (rng_mode "crn"), so splitting the episodes across
processes gives the same per-episode results as a serial run. Each worker runs runner.run on an interleaved
slice of the episodes and writes into the SAME resume folder (atomic per-episode writes); the parent then calls
runner.run once more, which only loads the finished episodes, and returns exactly what a serial run returns.

Not for code that monkeypatches the filter at import time in a script (e.g. studies/diag_floor.py): spawned
workers re-import only the perception package, so such patches would be lost. Use the serial run there.
"""
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from .runner import run, episode_indices, DATASETS

DEFAULT_WORKERS = int(os.environ.get("PERCEPTION_WORKERS", "4"))


def _worker(args):
    cfg, resume_dir = args
    import torch
    torch.set_num_threads(1)
    run(cfg, resume_dir=resume_dir)
    return len(cfg.episodes)


def run_parallel(cfg, resume_dir, workers=None, data=None):
    """Same return value as run(cfg, resume_dir=resume_dir): (rows, events, complete)."""
    workers = workers or DEFAULT_WORKERS
    if cfg.rng_mode != "crn":
        raise ValueError("parallel runs need rng_mode 'crn' (per-episode random streams)")
    from . import store
    eps = episode_indices(cfg, DATASETS[cfg.dataset].n_episodes(data if data is not None else DATASETS[cfg.dataset].load(cfg.split)))
    todo = [e for e in eps if store.load_episode(resume_dir, e) is None]
    if workers > 1 and len(todo) > 1:
        chunks = [todo[i::workers] for i in range(workers) if todo[i::workers]]
        with ProcessPoolExecutor(len(chunks)) as ex:
            list(ex.map(_worker, [(replace(cfg, episodes=c), resume_dir) for c in chunks]))
    return run(cfg, data=data, resume_dir=resume_dir)
