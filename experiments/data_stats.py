"""Characterise the local C01-C10 sequences (225-vertex GT surfaces)."""
import glob, os, sys
import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "C01-10"


def load_seq(seq):
    files = sorted(glob.glob(os.path.join(ROOT, seq, "coordinates", "3d", "*.txt")))
    return np.stack([np.loadtxt(f, delimiter=",") for f in files])  # T,225,3


def grid_edges(n=15):
    e = []
    for i in range(n):
        for j in range(n):
            k = i * n + j
            if j + 1 < n: e.append((k, k + 1))
            if i + 1 < n: e.append((k, k + n))
    return np.array(e)


def ply_faces(path):
    with open(path) as f:
        lines = f.read().splitlines()
    nv = int([l for l in lines if l.startswith("element vertex")][0].split()[-1])
    h = lines.index("end_header") + 1
    V = np.array([list(map(float, l.split())) for l in lines[h:h + nv]])
    F = np.array([list(map(int, l.split()))[1:] for l in lines[h + nv:] if l.strip()])
    return V, F


if __name__ == "__main__":
    E = grid_edges()
    V0, F = ply_faces(os.path.join(ROOT, "C01", "template", "frame000001_cam001.ply"))
    X0 = load_seq("C01")[0]
    ratio = np.linalg.norm(V0, axis=1) / np.linalg.norm(X0, axis=1)
    print(f"template faces={len(F)} ; template/coord norm ratio mean={ratio.mean():.3f} std={ratio.std():.4f}")
    # check grid-edge hypothesis via mesh faces
    fe = set()
    for f in F:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            fe.add((min(a, b), max(a, b)))
    print(f"mesh unique edges={len(fe)}; 4-neighbour grid edges contained in mesh: "
          f"{sum((min(a,b),max(a,b)) in fe for a,b in E)}/{len(E)}")
    print("seq  T   rest_edge  edge_strain_std  max|strain|  step_mean  step_p99  extent")
    for s in [f"C{i:02d}" for i in range(1, 11)]:
        X = load_seq(s)
        L = np.linalg.norm(X[:, E[:, 0]] - X[:, E[:, 1]], axis=-1)
        L0 = np.median(L)
        strain = L / L0 - 1
        step = np.linalg.norm(np.diff(X, axis=0), axis=-1)
        ext = np.ptp(X.reshape(-1, 3), axis=0)
        print(f"{s} {len(X):4d}  {L0:7.3f}    {strain.std():.4f}         {np.abs(strain).max():.3f}     "
              f"{step.mean():.3f}     {np.percentile(step, 99):.3f}    {np.round(ext, 0)}")
