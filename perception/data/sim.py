"""Own position-based-dynamics simulator (experiments/cloth_sim.py output)."""
import numpy as np
from .episode import Episode, park
from ..paths import SIM_DIR

R_OBS = 0.1


def load(split):
    d = np.load(SIM_DIR / f"{split}.npz")
    return {k: d[k] for k in d.files}


def n_episodes(d):
    return len(d["X"])


def build(d, e, protocol, rng):
    """protocol 'A': track all particles from the flat start; 'B': start after the first
    release of a 2-action episode, nodes = particles visible then. Returns None (without
    consuming random numbers) when the episode is not applicable -- identical to legacy."""
    X, V, GR, H, L = d["X"][e], d["vis"][e], d["grip"][e], d["held"][e], int(d["length"][e])
    if protocol == "A":
        t0 = 0
    else:
        rel = np.flatnonzero((H[:L - 1] >= 0) & (H[1:L] < 0))
        if len(rel) < 2: return None
        t0 = int(rel[0] + 1)
    nodes = np.arange(X.shape[1]) if protocol == "A" else np.flatnonzero(V[t0])
    Z = X[:L, nodes].astype(np.float64) + R_OBS * rng.standard_normal((L, len(nodes), 3))
    g = park(GR[:L], None, X[0])
    from .depth import DepthCamera
    tris = _tris()
    cam = DepthCamera(lambda t, X=X: X[t].astype(np.float64), tris, f"sim{e}")
    return Episode(name=f"sim{e}", X=X[:L, nodes].astype(np.float64), V=V[:L, nodes], Z=Z, g=g,
                   gf=(H[:L] >= 0)[:, None], t0=t0, meta=dict(nodes=nodes, depth=cam, template=_template(nodes)))


def _template(nodes):
    """Known cloth template: 15 x 15 grid, unit spacing, lying on the table (z = 30), gravity +z."""
    from ..filters.pbd import grid_template
    return grid_template(nodes)


def _tris(G=15):
    return np.array([t for i in range(G - 1) for j in range(G - 1)
                     for t in ((i * G + j, i * G + j + 1, (i + 1) * G + j),
                               (i * G + j + 1, (i + 1) * G + j + 1, (i + 1) * G + j))])
