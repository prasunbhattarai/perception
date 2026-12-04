import numpy as np
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# 1. GROUND TRUTH: a rope = 50 ordered 3D points, shape (50, 3)
N = 50
t = np.linspace(0, 2 * np.pi, N)
gt = np.stack([t, np.sin(t), 0.3 * np.cos(2 * t)], axis=1)

# 2. CORRUPT IT: camera noise + a hidden (occluded) section
noisy = gt + rng.normal(0, 0.02, gt.shape)
occluded = np.zeros(N, dtype=bool)
occluded[20:35] = True            # nodes 20..34 are hidden
visible = ~occluded

# 3. A DUMB "TRACKER": keep visible nodes, fill hidden ones by straight-line interpolation
idx = np.arange(N)
pred = np.stack(
    [np.interp(idx, idx[visible], noisy[visible, d]) for d in range(3)], axis=1
)

# 4. METRICS
def chamfer(a, b):
    """Average nearest-neighbour distance, both directions. No node matching needed."""
    d_ab, _ = cKDTree(b).query(a)
    d_ba, _ = cKDTree(a).query(b)
    return d_ab.mean() + d_ba.mean()

node_err = np.linalg.norm(pred - gt, axis=1)   # needs node i <-> node i

print(f"Chamfer:               {chamfer(pred, gt):.4f}")
print(f"Per-node, visible:     {node_err[visible].mean():.4f}")
print(f"Per-node, occluded:    {node_err[occluded].mean():.4f}")

# 5. PLOT
ax = plt.figure().add_subplot(projection="3d")
ax.plot(*gt.T, "g-", label="ground truth")
ax.plot(*pred.T, "r--", label="prediction")
ax.scatter(*gt[occluded].T, c="k", s=10, label="occluded nodes")
ax.legend()
plt.show()