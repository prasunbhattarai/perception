"""Streaming plumbing: growable episode buffers and a live version of the sceptical observation layer.

LiveObservations subclasses filters.observe.Replay, so the gating logic (gate_k, front, dropout) is the SAME code as
the validated research pipeline; only the data source changes (frames pushed one at a time instead of a file).
"""
import numpy as np
from ..data.episode import Episode
from ..filters.observe import Replay


class LiveObservations(Replay):
    def __init__(self, ep, params, D, r_obs, capacity, Q):
        p = dict(params or {})
        self.ep = ep
        self.P = np.full((capacity, Q, 3), np.nan, np.float32)
        self.V = np.zeros((capacity, Q), bool)
        self.r2 = r_obs ** 2
        self.gate_k, self.gmin, self.gmax = float(p.get("gate_k", 0)), float(p.get("gmin", 0.5)), float(p.get("gmax", 3.0))
        self.front = float(p.get("front", 0))
        self.dropout, self.still = float(p.get("dropout", 0)), float(p.get("still", 0.5))
        self.nb_share = float(p.get("nb_share", 0.5)); self.prev_raw = np.zeros(Q, bool)
        self.Dsurf = D
        self.last = np.full((Q, 3), np.nan); self.prev_v = np.zeros(Q, bool); self.prev_P = None
        self.stats = dict(n=0, n_obs=0, n_obs_good=0, n_obs_hidden=0, n_claims=0, n_rej=0, n_rej_bad=0, n_kept_bad=0, n_pseudo=0)
        self.last_used = np.zeros(Q, bool)

    def push(self, t, P, vis):
        self.P[t] = P; self.V[t] = vis

    def __call__(self, t, ens, trans):
        v, Zt = super().__call__(t, ens, trans)
        self.last_used = v.copy()
        return v, Zt


def stream_episode(name, X0, g0, capacity, rng, r_obs0, template):
    """Episode with preallocated buffers, shaped like perception.data.real.build (ground truth only at frame 0):
    X[0] = template particles, V[0] = True, Z[0] = X[0] + r_obs0 * noise; later frames are filled as they arrive."""
    Q, G = len(X0), len(g0)
    X = np.full((capacity, Q, 3), np.nan); X[0] = X0
    V = np.zeros((capacity, Q), bool); V[0] = True
    Z = np.full((capacity, Q, 3), np.nan); Z[0] = X0 + r_obs0 * rng.standard_normal((Q, 3))
    g = np.zeros((capacity, G, 3)); g[0] = g0
    gf = np.zeros((capacity, G), bool)
    return Episode(name=name, X=X, V=V, Z=Z, g=g, gf=gf, t0=0,
                   meta=dict(nodes=np.arange(Q), depth=None, template=template))
