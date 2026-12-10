"""9 Dec 2026 (user request): how does the system do on REAL cloth, visible vs hidden?
DOT (Li et al., TPAMI 2024; CC0): real cloth with a 15 x 15 invisible-marker grid, 3-D ground truth in camera-1
millimetres (experiments/data/dot_clean.npz). Earlier DOT tests hid synthetic 5 x 5 patches. Here 'hidden' is REAL
self-occlusion seen from camera 1 (cam001: identity pose, so the coordinates are already in its frame): a marker is
hidden if the segment camera -> marker crosses the cloth surface (grid triangulated, 2 triangles per cell, triangles
touching the marker excluded; 1 mm tolerance).
stats : how much of the cloth is really hidden per sequence
Usage: python -I studies/dot_real_occlusion.py stats
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np

G = 15
TRI = np.array([t for r in range(G - 1) for c in range(G - 1)
                for t in (((r * G + c), (r * G + c + 1), ((r + 1) * G + c)), ((r * G + c + 1), ((r + 1) * G + c + 1), ((r + 1) * G + c)))])


def visible(X, tol=1.0):
    """X (225, 3) mm in camera frame -> bool (225,) visible from the origin."""
    A, B, C = X[TRI[:, 0]], X[TRI[:, 1]], X[TRI[:, 2]]
    e1, e2 = B - A, C - A                                         # (F, 3)
    D = X / np.linalg.norm(X, axis=1, keepdims=True)              # ray directions (Q, 3)
    L = np.linalg.norm(X, axis=1)
    p = np.cross(D[:, None], e2[None])                            # (Q, F, 3)
    det = np.einsum("fk,qfk->qf", e1, p)
    ok = np.abs(det) > 1e-9; inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
    s = -A[None]                                                  # origin - A
    u = np.einsum("qfk,qfk->qf", np.broadcast_to(s, p.shape), p) * inv
    q = np.cross(np.broadcast_to(s, p.shape), e1[None])
    v = np.einsum("qk,qfk->qf", D, q) * inv
    t = np.einsum("fk,qfk->qf", e2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < L[:, None] - tol)
    own = (TRI[None] == np.arange(len(X))[:, None, None]).any(-1)  # triangles touching the marker
    return ~(hit & ~own).any(1)


def stats():
    z = np.load(os.path.join(ROOT, "experiments", "data", "dot_clean.npz")); out = {}
    for s in [str(n) for n in z["names"]]:
        X = z[f"X_{s}"]; V = np.stack([visible(x) for x in X]); h = 1 - V.mean(1)
        out[s] = dict(frames=len(X), spacing_mm=float(z[f"spacing_{s}"]), hidden_mean=float(h.mean()), hidden_max=float(h.max()),
                      frames_with_10pct_hidden=float((h >= 0.1).mean()))
        np.save(os.path.join(ROOT, "studies", "results", f"dot_vis_{s}.npy"), V)
        o = out[s]; print(f"{s}: spacing {o['spacing_mm']:.1f} mm, hidden {o['hidden_mean']:.1%} mean / {o['hidden_max']:.1%} max, "
                          f"frames with >=10% hidden {o['frames_with_10pct_hidden']:.0%}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "studies", "results", "dot_real_occlusion.json"), "w"), indent=1)


if __name__ == "__main__":
    {"stats": stats}[sys.argv[1]]()
