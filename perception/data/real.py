"""Real captures (studies/real/build_rgbench.py output, studies/results/real/<split>_episode.npz): real garments,
real robot grippers, one RGB-D camera. Same frame and units as VR-Folding. Ground truth X exists only at the first
frame (registered mesh); V after the first frame is NOT truth (it is filled with the tracker's own claims when a
replay observation file is used, else False). Scores that need truth are therefore NaN; use studies/real metrics."""
import numpy as np
from .episode import Episode, park
from ..paths import ROOT

R_OBS = 0.1


def load(split):
    d = np.load(ROOT / "studies" / "results" / "real" / f"{split}_episode.npz")
    return {k: d[k] for k in d.files}


def n_episodes(d):
    return len(d["X"])


def build(d, e, protocol, rng):
    X = d["X"][e].astype(np.float64); L = int(d["length"][e]); t0 = 0
    nodes = np.flatnonzero(d["vis"][e, t0])
    Xn = X[:L, nodes]
    Z = np.full_like(Xn, np.nan); Z[t0] = Xn[t0] + R_OBS * rng.standard_normal((len(nodes), 3))
    V = np.zeros((L, len(nodes)), bool); V[t0] = True
    return Episode(name=str(d["names"][e]), X=Xn, V=V, Z=Z, g=park(d["gpos"][e], None, X[0])[:L], gf=d["gflag"][e, :L],
                   t0=t0, meta=dict(nodes=nodes, depth=None, template=_template(d, e, nodes)))


def _template(d, e, nodes):
    from ..filters.pbd import geodesic_template
    return geodesic_template(d["X"][e][0].astype(np.float64), d["geo"][e].astype(np.float64), nodes)
