"""DOT real cloth (experiments/data/dot_clean.npz), held top corners (vertices 0, 14) as
pseudo-grippers, synthetic 5x5 patch occlusions (60 of every 120 frames) as in P1."""
import numpy as np
from .episode import Episode
from ..paths import DOT_FILE

R_OBS = 0.1
G, N = 15, 225
GRIP = np.array([0, 14])


CALIB = ["C25", "C26", "C27"]          # excluded from pfdot17 training -> calibration split


def load(split):
    d = np.load(DOT_FILE)
    names = CALIB if split == "calib" else [str(s) for s in d[split]]
    return dict(names=names, X={s: d[f"X_{s}"] / float(d[f"spacing_{s}"]) for s in names})


def n_episodes(d):
    return len(d["names"])


def occlusion_masks(T, rng, H=60, period=120, patch=5):
    M = np.zeros((T, N), bool)
    for t0 in range(30, T - 1, period):
        r, c = rng.integers(0, G - patch + 1, size=2)
        blk = [(r + i) * G + (c + j) for i in range(patch) for j in range(patch)]
        M[t0:t0 + H, blk] = True
    return M


def build(d, e, protocol, rng, T=300):
    """protocol 'p1': first 300 frames (as P1); 'full': the whole sequence (more occlusion events)."""
    if protocol == "full":
        T = None
    s = d["names"][e]
    X = d["X"][s][:T].astype(np.float64)
    M = occlusion_masks(len(X), rng)
    Z = X + R_OBS * rng.standard_normal(X.shape)
    return Episode(name=s, X=X, V=~M, Z=Z, g=X[:, GRIP], gf=np.ones((len(X), 2), bool), t0=0,
                   meta=dict(grip_nodes=GRIP, template=_template()))


def _template():
    """15 x 15 marker grid, unit spacing; no table. Gravity direction is set from training data by
    the physics parameters (phys_params["gravity"])."""
    from ..filters.pbd import grid_template
    IJ = np.array([(k // 15, k % 15) for k in range(225)], float)
    return grid_template(np.arange(225), table_z=None, rest=np.column_stack([IJ, np.zeros(225)]))
