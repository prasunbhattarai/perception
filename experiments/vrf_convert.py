"""Convert fetched VR-Folding videos into the episode format used by our pipeline.

Per video (verts (T,V,3) in Unity coords, y up; faces; grip (T,2) vertex ids, -1 = none):
  * particles: farthest-point sampling of M=225 mesh vertices on frame 0 (fixed IDs over time)
  * units: divide by the median nearest-neighbour spacing of the particles at frame 0
  * camera frame: top-down pinhole camera (as cloth_sim): x_cam = x, y_cam = z, depth
    z_cam = Z_TABLE - (y - y_table); table = lowest vertex height over the video
  * visibility: z-buffer of the FULL garment mesh (all faces) + hand occlusion (vertical
    cylinder above each gripped vertex, as the robot arm in cloth_sim)
  * grippers: G=2 (left/right hand). position = gripped vertex position; flag = gripping
  * geodesic distance between particles on the frame-0 mesh graph (for false-edge metrics)
Split by garment instance (no instance shared between splits): ~80/10/10 %.
Usage: python -I vrf_convert.py <videos_dir> <out_dir> [M]
"""
import glob, os, sys
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cloth_sim as cs

EPS_VIS = 0.08            # depth tolerance (units) for "this particle is the top surface"


def fps(P, m, seed=0):
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(len(P)))]; d = np.linalg.norm(P - P[idx[0]], axis=1)
    for _ in range(m - 1):
        i = int(d.argmax()); idx.append(i); d = np.minimum(d, np.linalg.norm(P - P[i], axis=1))
    return np.array(idx)


def mesh_geodesic(V, F, sources):
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    w = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    G = sparse.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(V), len(V))).tocsr()
    return dijkstra(G, directed=False, indices=sources)[:, sources]


def garment_geodesic(V0, F, pidx):
    """Geodesic distances between tracked particles over the SEWN mesh (seam vertices of the front / back panels
    merged, experiments/mesh_weld.py). On the raw 2-piece mesh ~50% of pairs were infinite (6 Dec review)."""
    import mesh_weld as MW
    keep, inv = MW.weld_map(V0, F, MW.WELD_M)
    return mesh_geodesic(V0[keep], MW.welded_faces(F, inv), inv[pidx])


def visibility_mesh(Vc, F, Pidx, grips, samples=4, arm_r=1.2):
    a, b, c = Vc[F[:, 0]], Vc[F[:, 1]], Vc[F[:, 2]]
    u = np.linspace(0, 1, samples); uu, vv = np.meshgrid(u, u); m = (uu + vv) <= 1; uu, vv = uu[m], vv[m]
    S = (a[:, None] * (1 - uu - vv)[None, :, None] + b[:, None] * uu[None, :, None] + c[:, None] * vv[None, :, None]).reshape(-1, 3)
    px = np.floor(cs.project(S)).astype(int); ok = (px >= 0).all(1) & (px < cs.IMG).all(1) & (S[:, 2] > 1)
    zbuf = np.full(cs.IMG * cs.IMG, np.inf)
    np.minimum.at(zbuf, px[ok, 1] * cs.IMG + px[ok, 0], S[ok, 2])
    P = Vc[Pidx]; pp = np.floor(cs.project(P)).astype(int)
    inimg = (pp >= 0).all(1) & (pp < cs.IMG).all(1)
    zb = np.full(len(P), -np.inf); zb[inimg] = zbuf[pp[inimg, 1] * cs.IMG + pp[inimg, 0]]
    vis = inimg & (P[:, 2] > 1) & (P[:, 2] <= zb + EPS_VIS)          # behind / above the camera: not visible
    for g in grips:
        d = np.linalg.norm(P[:, :2] - g[:2], axis=1)
        vis &= ~((d < arm_r) & (P[:, 2] > g[2] - 0.5))
    return vis


def convert_video(fn, M):
    d = np.load(fn); V = d["verts"].astype(np.float64); F = d["faces"]; grip = d["grip"]
    T = len(V)
    pidx = fps(V[0], M)
    s = np.median(cKDTree(V[0, pidx]).query(V[0, pidx], 2)[0][:, 1])
    y_tab = V[..., 1].min()
    cx, cz = V[0, :, 0].mean(), V[0, :, 2].mean()
    Vc = np.stack([(V[..., 0] - cx) / s, (V[..., 2] - cz) / s, cs.Z_TABLE - (V[..., 1] - y_tab) / s], -1)
    X = Vc[:, pidx].astype(np.float32)
    gpos = np.full((T, 2, 3), np.nan, np.float32); gflag = (grip >= 0)
    for h in range(2):
        ok = grip[:, h] >= 0
        gpos[ok, h] = Vc[np.flatnonzero(ok), grip[ok, h]]
    vis = np.stack([visibility_mesh(Vc[t], F, pidx, [g for g in gpos[t] if not np.isnan(g).any()]) for t in range(T)])
    geo = garment_geodesic(V[0], F, pidx) / s
    return dict(X=X, vis=vis, gpos=gpos, gflag=gflag, geo=geo.astype(np.float32), spacing=s, length=T)


if __name__ == "__main__":
    vdir, out = sys.argv[1], sys.argv[2]; M = int(sys.argv[3]) if len(sys.argv) > 3 else 225
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(vdir, "*.npz")))
    inst = sorted({os.path.basename(f).split("_")[1] for f in files})
    rng = np.random.default_rng(0); perm = rng.permutation(len(inst))
    n_te = max(1, round(0.1 * len(inst))); n_va = max(1, round(0.1 * len(inst)))
    split_of = {inst[i]: ("test" if k < n_te else "val" if k < n_te + n_va else "train") for k, i in enumerate(perm)}
    eps = {"train": [], "val": [], "test": []}
    for k, f in enumerate(files):
        e = convert_video(f, M); e["name"] = os.path.basename(f)[:-4]
        eps[split_of[os.path.basename(f).split("_")[1]]].append(e)
        if k % 20 == 0: print(f"  {k+1}/{len(files)} {e['name']} T={e['length']} vis={e['vis'].mean():.2f}", flush=True)
    for sp, L in eps.items():
        if not L: continue
        Tm = max(e["length"] for e in L)
        pad = lambda a: np.concatenate([a, np.repeat(a[-1:], Tm - len(a), 0)])
        np.savez_compressed(os.path.join(out, sp + ".npz"),
                            X=np.stack([pad(e["X"]) for e in L]), vis=np.stack([pad(e["vis"]) for e in L]),
                            gpos=np.stack([pad(e["gpos"]) for e in L]), gflag=np.stack([pad(e["gflag"]) for e in L]),
                            geo=np.stack([e["geo"] for e in L]), length=np.array([e["length"] for e in L]),
                            spacing=np.array([e["spacing"] for e in L]), names=np.array([e["name"] for e in L]))
        far = []
        for e in L:
            G = e["geo"]; iu = np.argwhere(np.triu(G >= 4))
            far.append(min(np.linalg.norm(e["X"][t, iu[:, 0]] - e["X"][t, iu[:, 1]], axis=1).min() for t in range(0, e["length"], 5)))
        print(f"{sp}: {len(L)} videos, frames {sum(e['length'] for e in L)}, mean visible {np.mean([e['vis'].mean() for e in L]):.2f}, "
              f"min visible/frame {min(e['vis'].mean(1).min() for e in L):.2f}, folded (far pair<1.0) {np.mean(np.array(far) < 1.0):.2f}, "
              f"median closest far pair {np.median(far):.2f}", flush=True)
