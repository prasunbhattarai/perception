"""Cylinder-Cech complex (CCC) 1-skeleton + simpler graph baselines.

CCC definition (Hu et al., IJRR 2026, doi:10.1177/02783649251415415; thesis Def. 4.4):
  C_{r,h}(y) = {x : -h/2 <= x3 - y3 <= h/2, (x1-y1)^2 + (x2-y2)^2 <= r^2}
  axis = camera optical axis (cylinders perpendicular to the image plane);
  a simplex is in the complex iff the cylinders of its vertices share a point.
For two identical axis-aligned cylinders this is exactly:
  ||xy_i - xy_j|| <= 2r   and   |z_i - z_j| <= h.
We only need the 1-skeleton (edges) to feed a graph prior / constraints, so higher
simplices are not built.  Coordinates must be in the camera frame (DOT: cam001 = world).
Vertex subsampling (eps-separated net) is skipped: the 225 DOT vertices are already sparse.

Usage: python -I ccc.py <C01-10 root>   -> edge precision/recall study
"""
import os, sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_stats
from data_stats import load_seq, grid_edges, ply_faces

N = 225


def ccc_edges(P, r, h):
    t = cKDTree(P[:, :2])
    pairs = np.array(sorted(t.query_pairs(2 * r)))
    if len(pairs) == 0: return pairs.reshape(0, 2)
    keep = np.abs(P[pairs[:, 0], 2] - P[pairs[:, 1], 2]) <= h
    return pairs[keep]


def radius_edges(P, rad):                 # Vietoris-Rips / Euclidean-ball 1-skeleton
    return np.array(sorted(cKDTree(P).query_pairs(rad))).reshape(-1, 2)


def knn_edges(P, k):
    _, nb = cKDTree(P).query(P, k + 1)
    e = {(min(i, j), max(i, j)) for i in range(len(P)) for j in nb[i, 1:]}
    return np.array(sorted(e))


def mesh_edges(root):
    _, F = ply_faces(os.path.join(root, "C01", "template", "frame000001_cam001.ply"))
    e = set()
    for f in F:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            e.add((min(a, b), max(a, b)))
    return e


def geodesic_hops():
    """Grid hop distance between vertices (Chebyshev on the 15x15 grid, diagonals allowed)."""
    ij = np.array([(k // 15, k % 15) for k in range(N)])
    return np.abs(ij[:, None] - ij[None]).max(-1)


def edge_quality(edges, mesh, hops):
    s = {tuple(e) for e in map(tuple, edges)}
    tp = len(s & mesh)
    far = sum(hops[a, b] >= 3 for a, b in s)    # physically distant (>=3 hops) = "across a fold"
    return dict(n=len(s), precision=tp / max(len(s), 1), recall=tp / len(mesh), far_edges=far)


def most_folded_frame(X, hops):
    """Frame where geodesically-far vertex pairs (>=4 hops) come closest in 3D, relative
    to the grid spacing.  This is where proximity-based graphs should fail."""
    far = np.argwhere(np.triu(hops >= 4))
    E = grid_edges(15)
    best, bt = np.inf, 0
    for t in range(0, len(X), 5):
        s = np.median(np.linalg.norm(X[t, E[:, 0]] - X[t, E[:, 1]], axis=1))
        d = np.linalg.norm(X[t, far[:, 0]] - X[t, far[:, 1]], axis=1).min() / s
        if d < best: best, bt = d, t
    return bt, best


if __name__ == "__main__":
    root = sys.argv[1]; data_stats.ROOT = root
    mesh = mesh_edges(root); hops = geodesic_hops(); E = grid_edges(15)
    rng = np.random.default_rng(0)
    print(f"reference mesh edges: {len(mesh)}")
    for seq in ["C06", "C07", "C08", "C10"]:
        X = load_seq(seq)
        tf, dmin = most_folded_frame(X, hops)
        for tag, t in [("frame0", 0), (f"folded t={tf} (closest far pair {dmin:.2f} grid)", tf)]:
            s = np.median(np.linalg.norm(X[t, E[:, 0]] - X[t, E[:, 1]], axis=1))
            P = X[t] / s + 0.1 * rng.standard_normal((N, 3))
            print(f"\n{seq} {tag}")
            for name, e in [("knn k=4", knn_edges(P, 4)), ("knn k=6", knn_edges(P, 6)),
                            ("radius 1.2", radius_edges(P, 1.2)), ("radius 1.6", radius_edges(P, 1.6)),
                            ("CCC r=0.6 h=0.5", ccc_edges(P, 0.6, 0.5)), ("CCC r=0.8 h=1.0", ccc_edges(P, 0.8, 1.0)),
                            ("CCC r=0.8 h=0.5", ccc_edges(P, 0.8, 0.5))]:
                q = edge_quality(e, mesh, hops)
                print(f"  {name:18s} edges={q['n']:4d} prec={q['precision']:.2f} rec={q['recall']:.2f} far={q['far_edges']}")
