"""Surface graphs (edges in local node indices), geodesic distances and graph covariances."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def knn_edges(P, k=6):
    _, nb = cKDTree(P).query(P, k + 1)
    e = {(min(i, j), max(i, j)) for i in range(len(P)) for j in nb[i, 1:]}
    return np.array(sorted(e))


def ccc_edges(P, r=0.8, h=0.5):
    """Cylinder-Cech complex 1-skeleton (Hu et al., IJRR 2026): axis = camera z.
    Edge iff ||xy_i - xy_j|| <= 2r and |z_i - z_j| <= h."""
    pairs = np.array(sorted(cKDTree(P[:, :2]).query_pairs(2 * r)))
    if len(pairs) == 0:
        return pairs.reshape(0, 2)
    return pairs[np.abs(P[pairs[:, 0], 2] - P[pairs[:, 1], 2]) <= h]


def radius_edges(P, rad):
    return np.array(sorted(cKDTree(P).query_pairs(rad))).reshape(-1, 2)


def build(name, P, params=None):
    params = params or {}
    if name in (None, "none"):
        return None
    if name == "knn":
        return knn_edges(P, params.get("k", 6))
    if name == "ccc":
        return ccc_edges(P, params.get("r", 0.8), params.get("h", 0.5))
    if name == "radius":
        return radius_edges(P, params.get("rad", 1.45))
    raise ValueError(f"unknown graph {name}")


def geodesic(P, E):
    """All-pairs shortest-path distance on graph E (Euclidean edge weights); Euclidean if E is None."""
    if E is None:
        return np.linalg.norm(P[:, None] - P[None], axis=-1)
    w = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
    G = sparse.coo_matrix((w, (E[:, 0], E[:, 1])), shape=(len(P), len(P))).tocsr()
    return dijkstra(G, directed=False)


def laplacian_cov(Q, E, alpha=0.05):
    """Unit-diagonal GMRF covariance (L + alpha I)^-1 over graph E (identity if E is None)."""
    if E is None:
        return np.eye(Q)
    L = np.zeros((Q, Q))
    for a, b in E:
        L[a, b] -= 1; L[b, a] -= 1; L[a, a] += 1; L[b, b] += 1
    K = np.linalg.inv(L + alpha * np.eye(Q)); d = np.sqrt(np.diag(K))
    return K / np.outer(d, d)


def gaspari_cohn(r):
    """Gaspari & Cohn (1999) 5th-order compactly supported taper, r = d / c (zero for r >= 2)."""
    r = np.abs(r); out = np.zeros_like(r)
    m1 = r <= 1; m2 = (r > 1) & (r < 2); a = r[m1]; b = r[m2]
    out[m1] = -0.25 * a**5 + 0.5 * a**4 + 0.625 * a**3 - 5/3 * a**2 + 1
    out[m2] = b**5 / 12 - 0.5 * b**4 + 0.625 * b**3 + 5/3 * b**2 - 5 * b + 4 - 2 / (3 * b)
    return out
