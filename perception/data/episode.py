"""Common episode schema used by every filter and dataset."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Episode:
    name: str
    X: np.ndarray        # (L, Q, 3) ground-truth positions of tracked nodes (float64)
    V: np.ndarray        # (L, Q) bool, visible to the camera
    Z: np.ndarray        # (L, Q, 3) noisy observations (only used where visible)
    g: np.ndarray        # (L, G, 3) gripper / hand / held-corner positions (parked when inactive)
    gf: np.ndarray       # (L, G) bool, gripper attached
    t0: int              # first filtered frame (filter is initialised from Z[t0])
    meta: dict = field(default_factory=dict)

    @property
    def L(self): return len(self.X)

    @property
    def Q(self): return self.X.shape[1]


def park(gpos, gflag, X0):
    """Fill gripper positions while not attached with the last known position
    (before first grasp: cloth centroid 10 units above, in camera-z)."""
    g = gpos.astype(np.float64).copy()
    if g.ndim == 2: g = g[:, None]
    for h in range(g.shape[1]):
        last = X0.mean(0) + np.array([0, 0, -10.0])
        for t in range(len(g)):
            if np.isnan(g[t, h]).any(): g[t, h] = last
            else: last = g[t, h]
    return g
