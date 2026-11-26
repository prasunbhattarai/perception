"""Random-number management.

legacy : reproduces the exact random streams of the 26 Nov experiments, for acceptance tests.
    - sim, vr: one generator seeded with `seed`, shared sequentially across the episodes.
    - dot: an observation generator `seed` per sequence, plus a filter generator `100 + seed`.

crn (common random numbers): every (dataset, split, episode, role) gets its own independent,
reproducible generator. All configurations then see identical observation noise, masks and
initial ensembles for a given episode, so per-episode paired comparisons are low-noise and
independent of episode order or subset.
"""
import zlib
import numpy as np

ROLES = {"obs": 1, "filter": 2}


def _code(s):
    return zlib.crc32(str(s).encode()) & 0x7FFFFFFF


def crn(seed, dataset, split, episode, role):
    return np.random.default_rng(np.random.SeedSequence([seed, _code(dataset), _code(split), int(episode), ROLES[role]]))


class Streams:
    """Hands out (obs_rng, filter_rng) per episode according to rng_mode."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.shared = np.random.default_rng(cfg.seed) if cfg.rng_mode == "legacy" else None

    def for_episode(self, e):
        c = self.cfg
        if c.rng_mode == "legacy":
            if c.dataset == "dot":
                return np.random.default_rng(c.seed), np.random.default_rng(100 + c.seed)
            return self.shared, self.shared
        return crn(c.seed, c.dataset, c.split, e, "obs"), crn(c.seed, c.dataset, c.split, e, "filter")
