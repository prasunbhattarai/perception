"""nd_math_geometry (3 Dec 2026) -- constraint counting for a hidden cloth patch (MATHEMATICAL_ANALYSIS.md section 6).

Checks the DEEP_RESEARCH_REPORT section 3.2 count dof = n_F - n_I + 2 numerically with a rigidity matrix:
a triangulated r x c grid disk (inextensible edges = distance constraints), interface vertices pinned (visible,
known positions), the remaining (hidden) vertices free in 3-D. Infinitesimal dof = 3 n_H - rank(R_free), where R_free
is the rigidity matrix restricted to the free coordinates. Generic 3-D positions (random smooth bump) vs a perfectly
FLAT sheet (shows the extra out-of-plane flexibility of flat stacks).
Cases: (a) flap: interface = one full side of the grid; (b) enclosed hole: interface = whole boundary;
       (c) corner flap: interface = an L-shaped part of the boundary.
Usage: .venv/Scripts/python.exe -I studies/nd_math_geometry.py      Writes no files.
"""
import numpy as np


def grid(r, c):
    idx = lambda i, j: i * c + j
    E = set()
    for i in range(r):
        for j in range(c):
            if j + 1 < c: E.add((idx(i, j), idx(i, j + 1)))
            if i + 1 < r: E.add((idx(i, j), idx(i + 1, j)))
            if i + 1 < r and j + 1 < c: E.add((idx(i, j), idx(i + 1, j + 1)))
    P = np.array([[i, j, 0.0] for i in range(r) for j in range(c)])
    return P, sorted(E)


def dof(P, E, pinned):
    n = len(P); free = [v for v in range(n) if v not in pinned]
    cols = {v: k for k, v in enumerate(free)}
    rows = []
    for a, b in E:
        if a in pinned and b in pinned:
            continue
        row = np.zeros(3 * len(free)); d = P[a] - P[b]
        if a in cols: row[3 * cols[a]:3 * cols[a] + 3] = d
        if b in cols: row[3 * cols[b]:3 * cols[b] + 3] = -d
        rows.append(row)
    R = np.array(rows)
    return 3 * len(free) - np.linalg.matrix_rank(R, tol=1e-8), len(free)


def main():
    rng = np.random.default_rng(0)
    r, c = 5, 5
    P0, E = grid(r, c)
    bump = P0.copy(); bump[:, 2] = 0.3 * np.sin(1.3 * P0[:, 0] + 0.4) * np.cos(0.9 * P0[:, 1]) + 0.05 * rng.standard_normal(len(P0))
    boundary = [v for v in range(r * c) if v // c in (0, r - 1) or v % c in (0, c - 1)]
    cases = {"flap (interface = one side, 5 vertices)": [v for v in range(c)],
             "enclosed hole (interface = whole boundary)": boundary,
             "corner flap (interface = L, 9 vertices)": sorted(set(range(c)) | {i * c for i in range(r)})}
    for name, pinned in cases.items():
        pinned = set(pinned)
        nI = len(pinned); nF = len([v for v in boundary if v not in pinned])
        pred = nF - nI + 2
        d_gen, nH = dof(bump, E, pinned); d_flat, _ = dof(P0, E, pinned)
        print(f"{name}: n_H {nH}, n_I {nI}, n_F {nF}; formula n_F - n_I + 2 = {pred}; rigidity-matrix dof: generic {d_gen}, "
              f"flat {d_flat}  (negative formula = over-determined -> generic dof 0)")


if __name__ == "__main__":
    main()
