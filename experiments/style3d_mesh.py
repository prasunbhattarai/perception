"""Licence-clean garment meshes (9 Dec 2026): Style3D garments from newton-assets (BSD 3-Clause, Copyright (c) 2025
Style3D; see data_dl/style3d/LICENSE). Replaces CLOTH3D-derived VR-Folding meshes (non-commercial) for our own
simulated training data.

load(name, faces=11000): the garment's 3-D mesh (one sewn, manifold piece in the source), simplified with quadric
decimation to about `faces` triangles (VR-Folding T-shirts have ~11,000), largest connected component kept, returned
in the VR-Folding / Unity convention used by studies/garment_sim.py: metres, (x, y up, z). Cached in
data_dl/style3d/cache/.

Files: data_dl/style3d/garments/<name>.usd (downloaded 9 Dec from github.com/newton-physics/newton-assets, style3d/).
Needs usd-core (Pixar, TOST-1.0) and open3d.
"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "data_dl", "style3d")
NAMES = ("Female_T_Shirt", "Women_Sweatshirt", "Women_Skirt")


def _raw(name):
    from pxr import Usd, UsdGeom
    st = Usd.Stage.Open(os.path.join(DIR, "garments", name + ".usd"))
    geom = UsdGeom.Mesh(st.GetPrimAtPath(f"/Root/{name}/Root_Garment"))
    V = np.asarray(geom.GetPointsAttr().Get(), np.float64)
    cnt = np.asarray(geom.GetFaceVertexCountsAttr().Get()); idx = np.asarray(geom.GetFaceVertexIndicesAttr().Get())
    assert (cnt == 3).all(), "expected a triangle mesh"
    return V, idx.reshape(-1, 3).astype(np.int64)


def load(name="Female_T_Shirt", faces=11000):
    os.makedirs(os.path.join(DIR, "cache"), exist_ok=True)
    fn = os.path.join(DIR, "cache", f"{name}_{faces}.npz")
    if os.path.exists(fn):
        z = np.load(fn); return z["V"], z["F"]
    import open3d as o3d
    V, F = _raw(name)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    m = m.simplify_quadric_decimation(target_number_of_triangles=int(faces))
    m.remove_degenerate_triangles(); m.remove_duplicated_triangles(); m.remove_duplicated_vertices()
    m.remove_non_manifold_edges(); m.remove_unreferenced_vertices()
    lab, cnt, _ = m.cluster_connected_triangles(); lab = np.asarray(lab); keep = int(np.argmax(np.asarray(cnt)))
    m.remove_triangles_by_mask(lab != keep); m.remove_unreferenced_vertices()
    V2 = np.asarray(m.vertices, np.float64); F2 = np.asarray(m.triangles, np.int32)
    np.savez(fn, V=V2, F=F2)
    return V2, F2


def check(name="Female_T_Shirt", faces=11000):
    """Mesh sanity: components, boundary / non-manifold edges, edge length, size."""
    from collections import Counter
    import scipy.sparse as sp, scipy.sparse.csgraph as cg
    V, F = load(name, faces)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    n, _ = cg.connected_components(sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(V),) * 2), directed=False)
    c = Counter(tuple(sorted(e)) for e in E.tolist())
    L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    return dict(verts=len(V), faces=len(F), components=int(n), boundary_edges=sum(1 for v in c.values() if v == 1),
                nonmanifold_edges=sum(1 for v in c.values() if v > 2), edge_cm_median=float(np.median(L) * 100),
                edge_cm_min=float(L.min() * 100), size_m=(V.max(0) - V.min(0)).round(3).tolist())


if __name__ == "__main__":
    import json
    for nm in NAMES:
        print(nm, json.dumps(check(nm)))
