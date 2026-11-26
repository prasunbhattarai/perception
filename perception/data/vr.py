"""VR-Folding T-shirt subset (experiments/vrf_convert.py output), two hands as grippers."""
import numpy as np
from .episode import Episode, park
from ..paths import VR_DIR

R_OBS = 0.1


def load(split):
    d = np.load(VR_DIR / f"{split}.npz")
    return {k: d[k] for k in d.files}


def n_episodes(d):
    return len(d["X"])


def build(d, e, protocol, rng):
    """protocol 'start': nodes visible at frame 0; 'mid': start at 40% of the video."""
    X, L = d["X"][e].astype(np.float64), int(d["length"][e])
    t0 = 0 if protocol == "start" else int(0.4 * L)
    nodes = np.flatnonzero(d["vis"][e, t0])
    if len(nodes) < 10 or L - t0 < 6: return None
    Z = X[:L, nodes] + R_OBS * rng.standard_normal((L, len(nodes), 3))
    return Episode(name=str(d["names"][e]), X=X[:L, nodes], V=d["vis"][e, :L][:, nodes], Z=Z,
                   g=park(d["gpos"][e], None, X[0])[:L], gf=d["gflag"][e, :L], t0=t0, meta=dict(nodes=nodes))
