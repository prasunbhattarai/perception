"""Sewing for VR-Folding garment meshes (pure numpy/scipy; no simulator imports).

VR-Folding T-shirt meshes are 2+ disconnected pieces (front / back panels). Their seam vertices coincide EXACTLY
(< 0.01 cm, and stay at 0.000 cm through real videos). The next nearest cross-piece pairs start at ~0.05 cm and are
NOT seams: panel interiors lying on each other, hem / neck / cuff openings. So sew only within WELD_M = 0.0005 m.
(6 Dec review: 0.4 cm welded ~54 interior vertices per shirt, sewed openings shut, dropped ~25 faces.)
"""
import numpy as np

WELD_M = 0.0005


def weld_map(P, F, tol):
    """Merge vertices of DIFFERENT mesh pieces closer than tol (same units as P). Returns (keep, inv): reduced
    vertices P[keep], reduced faces inv[F]; full = reduced[inv]."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    n = len(P); e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    parent = np.arange(n)

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i, j in cKDTree(P).query_pairs(tol, output_type="ndarray"):
        if lab[i] != lab[j]:
            ri, rj = root(i), root(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
    r = np.array([root(i) for i in range(n)])
    keep, inv = np.unique(r, return_inverse=True)
    return keep, inv


def welded_faces(F, inv):
    Fr = inv[F]
    return Fr[(Fr[:, 0] != Fr[:, 1]) & (Fr[:, 1] != Fr[:, 2]) & (Fr[:, 0] != Fr[:, 2])]
