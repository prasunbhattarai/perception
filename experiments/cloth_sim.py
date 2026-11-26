"""P4: Minimal cloth simulator for controlled experiments (no robot needed).

Position-Based Dynamics (Mueller et al. 2007) on a 15x15 particle grid (same layout as DOT):
  * distance constraints: structural (grid), shear (diagonals), bending (2-apart), Jacobi + SOR
  * gravity, table plane with simple friction, particle self-collision (non-neighbour pairs)
  * one gripper: picks the nearest particle, lift -> move -> lower -> release (pick-and-place),
    which produces real folds; 'drag' episodes keep the gripper low.
Camera: pinhole at the origin looking down +z onto the table (table plane z = Z_TABLE).
  depth = z. A particle is VISIBLE iff it is the nearest cloth surface along its pixel ray
  (z-buffer of the rasterised mesh) and not covered by the robot arm (vertical cylinder
  above the gripper). Upward = -z.
Units: 1 = rest grid spacing. Frames at 10 Hz (as ParticleFormer), 10 PBD substeps/frame.

Outputs (npz): X (E,T,N,3) GT positions, vis (E,T,N) bool, grip (E,T,3) gripper position,
  held (E,T) index of grasped particle or -1, kind (E,) 0=pick-place 1=drag.
Usage: python -I cloth_sim.py <out.npz> <n_episodes> <seed> [--preview <png>]
"""
import sys
import numpy as np
from scipy.spatial import cKDTree

G = 15; N = G * G
Z_TABLE = 30.0
F_PIX = 4.0            # focal length in pixels per unit at depth 1 -> ~ 4*30/30 = 4 px/unit? (see below)
IMG = 160              # image size (pixels)
FOCAL = 140.0          # pixels; at depth 30, 1 unit ~ 4.7 px
DT, SUB = 0.1, 10
GRAV = 50.0            # units / s^2   (1 unit ~ 2 cm -> ~ 1 g)


def make_edges():
    idx = np.arange(N).reshape(G, G)
    s = [(idx[i, j], idx[i, j + 1]) for i in range(G) for j in range(G - 1)] + \
        [(idx[i, j], idx[i + 1, j]) for i in range(G - 1) for j in range(G)]
    sh = [(idx[i, j], idx[i + 1, j + 1]) for i in range(G - 1) for j in range(G - 1)] + \
         [(idx[i, j + 1], idx[i + 1, j]) for i in range(G - 1) for j in range(G - 1)]
    b = [(idx[i, j], idx[i, j + 2]) for i in range(G) for j in range(G - 2)] + \
        [(idx[i, j], idx[i + 2, j]) for i in range(G - 2) for j in range(G)]
    return np.array(s), np.array(sh), np.array(b)


STRUCT, SHEAR, BEND = make_edges()
ALL_E = np.vstack([STRUCT, SHEAR, BEND])
STIFF = np.concatenate([np.full(len(STRUCT), 1.0), np.full(len(SHEAR), 0.8), np.full(len(BEND), 0.15)])
IJ = np.array([(k // G, k % G) for k in range(N)])
HOPS = np.abs(IJ[:, None] - IJ[None]).max(-1)          # grid Chebyshev hops
TRIS = np.array([t for i in range(G - 1) for j in range(G - 1)
                 for t in (((i * G + j), (i * G + j + 1), ((i + 1) * G + j)),
                           ((i * G + j + 1), ((i + 1) * G + j + 1), ((i + 1) * G + j)))])


def rest_lengths(X0):
    return np.linalg.norm(X0[ALL_E[:, 0]] - X0[ALL_E[:, 1]], axis=1)


def flat_cloth(rng):
    th = rng.uniform(0, 2 * np.pi)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    xy = (IJ - (G - 1) / 2) @ R.T + rng.uniform(-3, 3, 2)
    return np.column_stack([xy, np.full(N, Z_TABLE)]).astype(np.float64)


class Sim:
    def __init__(self, X0, coll_r=0.45, damping=0.98, iters=12):
        self.x = X0.copy(); self.v = np.zeros_like(X0)
        self.L0 = rest_lengths(X0); self.coll_r = coll_r; self.damp = damping; self.iters = iters
        self.held = -1; self.grip = None

    def _project(self, p, w):
        a, b = ALL_E[:, 0], ALL_E[:, 1]
        for _ in range(self.iters):
            d = p[a] - p[b]; ln = np.linalg.norm(d, axis=1) + 1e-9
            wa, wb = w[a], w[b]; ws = wa + wb + 1e-12
            c = (STIFF * (ln - self.L0) / ln / ws)[:, None] * d
            corr = np.zeros_like(p); cnt = np.bincount(a, minlength=N) + np.bincount(b, minlength=N)
            for k in range(3):
                corr[:, k] = -np.bincount(a, wa * c[:, k], N) + np.bincount(b, wb * c[:, k], N)
            p += 1.5 * corr / np.maximum(cnt, 1)[:, None]           # Jacobi + SOR
            p[:, 2] = np.minimum(p[:, 2], Z_TABLE)                   # table
            if self.held >= 0: p[self.held] = self.grip
        return p

    def _collide(self, p):
        pairs = cKDTree(p).query_pairs(2 * self.coll_r, output_type="ndarray")
        if len(pairs) == 0: return p
        pairs = pairs[HOPS[pairs[:, 0], pairs[:, 1]] >= 2]          # skip mesh neighbours
        if len(pairs) == 0: return p
        d = p[pairs[:, 0]] - p[pairs[:, 1]]; ln = np.linalg.norm(d, axis=1) + 1e-9
        c = (0.5 * (2 * self.coll_r - ln) / ln)[:, None] * d
        for k in range(3):
            p[:, k] += np.bincount(pairs[:, 0], c[:, k], N) - np.bincount(pairs[:, 1], c[:, k], N)
        return p

    def step_frame(self, grip_target):
        """Advance one frame; gripper linearly interpolated to grip_target over the substeps."""
        h = DT / SUB
        g0 = self.grip.copy() if self.grip is not None else None
        for s in range(SUB):
            if self.held >= 0:
                self.grip = g0 + (grip_target - g0) * (s + 1) / SUB
            w = np.ones(N);
            if self.held >= 0: w[self.held] = 0.0
            self.v[:, 2] += GRAV * h
            p = self.x + self.v * h
            if self.held >= 0: p[self.held] = self.grip
            p = self._project(p, w)
            p = self._collide(p)
            p[:, 2] = np.minimum(p[:, 2], Z_TABLE)
            if self.held >= 0: p[self.held] = self.grip
            v = (p - self.x) / h * self.damp
            on = p[:, 2] >= Z_TABLE - 1e-6
            v[on, :2] *= 0.6; v[on, 2] = np.minimum(v[on, 2], 0)    # friction / no bounce
            self.x, self.v = p, v
        if self.held < 0 and grip_target is not None:
            self.grip = grip_target


# ----------------------------------------------------------------------------- camera
def project(P):
    return FOCAL * P[:, :2] / P[:, 2:3] + IMG / 2


def visibility(X, grip=None, arm_r=1.2, samples=8, eps=0.35):
    """z-buffer visibility of particles from the top-down camera (+ robot-arm occlusion)."""
    a, b, c = X[TRIS[:, 0]], X[TRIS[:, 1]], X[TRIS[:, 2]]
    u = np.linspace(0, 1, samples)
    uu, vv = np.meshgrid(u, u); m = (uu + vv) <= 1
    uu, vv = uu[m], vv[m]
    S = (a[:, None] * (1 - uu - vv)[None, :, None] + b[:, None] * uu[None, :, None] + c[:, None] * vv[None, :, None]).reshape(-1, 3)
    px = np.floor(project(S)).astype(int)
    ok = (px >= 0).all(1) & (px < IMG).all(1)
    zbuf = np.full(IMG * IMG, np.inf)
    np.minimum.at(zbuf, px[ok, 1] * IMG + px[ok, 0], S[ok, 2])
    pp = np.floor(project(X)).astype(int)
    inimg = (pp >= 0).all(1) & (pp < IMG).all(1)
    zb = np.full(N, -np.inf)
    zb[inimg] = zbuf[pp[inimg, 1] * IMG + pp[inimg, 0]]
    vis = inimg & (X[:, 2] <= zb + eps)
    if grip is not None:                                   # vertical arm above the gripper
        d_xy = np.linalg.norm(X[:, :2] - grip[:2], axis=1)
        vis &= ~((d_xy < arm_r) & (X[:, 2] > grip[2] - 0.5))
    return vis


# ----------------------------------------------------------------------------- episodes
def smooth(n):
    s = np.linspace(0, 1, n + 1)[1:]
    return 3 * s ** 2 - 2 * s ** 3


def run_episode(rng, kind=None, n_actions=None):
    sim = Sim(flat_cloth(rng))
    for _ in range(5): sim.step_frame(None)                 # settle
    kind = rng.integers(0, 2) if kind is None else kind      # 0 pick-place, 1 drag
    if kind == 0:
        kind = 0 if rng.random() < 0.8 else 1
    n_actions = rng.integers(1, 3) if n_actions is None else n_actions
    X, VIS, GR, HELD = [], [], [], []

    def record():
        X.append(sim.x.copy()); GR.append(sim.grip.copy() if sim.grip is not None else np.full(3, np.nan))
        HELD.append(sim.held); VIS.append(visibility(sim.x, sim.grip if sim.held >= 0 else None))

    record()
    for _ in range(n_actions):
        # choose a pick particle: 60% corner/edge, else anywhere; prefer currently visible
        vis = visibility(sim.x)
        border = np.flatnonzero(((IJ == 0) | (IJ == G - 1)).any(1) & vis)
        cand = border if (rng.random() < 0.6 and len(border)) else np.flatnonzero(vis)
        k = rng.choice(cand)
        sim.held = k; sim.grip = sim.x[k].copy()
        start = sim.grip.copy()
        # target: towards / across the cloth centre (folds), random length
        ctr = sim.x.mean(0)
        dirv = ctr[:2] - start[:2]; dirv /= np.linalg.norm(dirv) + 1e-9
        ang = rng.normal(0, 0.5); R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        disp = (R @ dirv) * rng.uniform(4, 14)
        lift = rng.uniform(3, 7) if kind == 0 else 0.3
        n_up, n_mv, n_dn = rng.integers(5, 9), rng.integers(15, 30), rng.integers(5, 9)
        for s in smooth(n_up):
            sim.step_frame(start + np.array([0, 0, -lift * s])); record()
        top = start + np.array([0, 0, -lift])
        for s in smooth(n_mv):
            sim.step_frame(top + np.array([disp[0] * s, disp[1] * s, 0])); record()
        end_top = top + np.array([disp[0], disp[1], 0])
        place_z = min(Z_TABLE - 0.5, end_top[2] + lift)
        for s in smooth(n_dn):
            sim.step_frame(end_top + np.array([0, 0, (place_z - end_top[2]) * s])); record()
        sim.held = -1
        for _ in range(rng.integers(5, 10)):
            sim.step_frame(None); record()
    return (np.array(X, np.float32), np.array(VIS), np.array(GR, np.float32), np.array(HELD), int(kind))


def fold_stats(X):
    """Closest 3D distance between geodesically-far (>=4 hops) particle pairs, final frame."""
    far = np.argwhere(np.triu(HOPS >= 4))
    return np.linalg.norm(X[far[:, 0]] - X[far[:, 1]], axis=1).min()


if __name__ == "__main__":
    out, n_ep, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    rng = np.random.default_rng(seed)
    eps = [run_episode(rng) for _ in range(n_ep)]
    T = max(len(e[0]) for e in eps)
    pad = lambda a, fill: np.concatenate([a, np.repeat(a[-1:] if fill is None else np.full_like(a[-1:], fill), T - len(a), 0)])
    np.savez_compressed(out,
                        X=np.stack([pad(e[0], None) for e in eps]),
                        vis=np.stack([pad(e[1], None) for e in eps]),
                        grip=np.stack([pad(e[2], None) for e in eps]),
                        held=np.stack([pad(e[3], -1) for e in eps]),
                        length=np.array([len(e[0]) for e in eps]),
                        kind=np.array([e[4] for e in eps]))
    fs = np.array([fold_stats(e[0][-1]) for e in eps])
    vf = np.array([e[1].mean() for e in eps])
    print(f"saved {n_ep} episodes to {out}; T_max={T}; mean len={np.mean([len(e[0]) for e in eps]):.1f}")
    print(f"visible fraction: mean {vf.mean():.2f}  min {vf.min():.2f}")
    print(f"final closest far-pair distance: median {np.median(fs):.2f}  fraction folded(<1.0) {(fs < 1.0).mean():.2f}")
    if len(sys.argv) > 5 and sys.argv[4] == "--preview":
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        X, V = eps[0][0], eps[0][1]
        ts = np.linspace(0, len(X) - 1, 6).astype(int)
        fig = plt.figure(figsize=(18, 6))
        for i, t in enumerate(ts):
            ax = fig.add_subplot(2, 6, i + 1, projection="3d")
            ax.scatter(X[t, :, 0], X[t, :, 1], -X[t, :, 2], c=np.where(V[t], "tab:blue", "tab:red"), s=6)
            ax.set_title(f"t={t} vis={V[t].mean():.2f}"); ax.set_zlim(-Z_TABLE - 1, -Z_TABLE + 10)
            ax2 = fig.add_subplot(2, 6, 6 + i + 1)
            uv = project(X[t]); ax2.scatter(uv[:, 0], -uv[:, 1], c=np.where(V[t], "tab:blue", "tab:red"), s=6)
            ax2.set_aspect("equal"); ax2.set_title("camera view (red=hidden)")
        plt.tight_layout(); plt.savefig(sys.argv[5], dpi=80)
        print("preview ->", sys.argv[5])
