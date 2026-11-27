"""Animated GIF of one simulated folding episode.

Panels:
  1. 3D view: cloth particles (blue = visible to the camera, red = hidden) and the gripper (black).
  2. Camera view: the dense depth image the camera sees (purple = lying on the table / far,
     green-yellow = lifted, closer to the camera), with the tracked
     particles overlaid.
  3. Filter view (after the first fold): true positions of hidden particles (red dots) and the
     filter's estimates (orange crosses), with lines showing the error. Top-down projection.

Usage: python -I studies/visualize_episode.py [episode_index] [out.gif]
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from perception.harness.config import Config
from perception.harness.runner import run
from perception.data import sim
from perception import camera

ep_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 3
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "media", f"fold_episode_{ep_idx}.gif")
os.makedirs(os.path.dirname(out), exist_ok=True)

d = sim.load("test_big")
L = int(d["length"][ep_idx]); X = d["X"][ep_idx][:L]; V = d["vis"][ep_idx][:L]; G = d["grip"][ep_idx][:L]; H = d["held"][ep_idx][:L]

# filter run (winner baseline: CCC + ParticleFormer + EnKF) on this single episode, common random numbers
cfg = Config(name="viz", dataset="sim", protocol="B", split="test_big", episodes=[ep_idx], rng_mode="crn", seed=1,
             model_kind="pfs", model_path="experiments/results/pfsim_faith_mse.pt", graph="ccc",
             graph_params=dict(r=0.8, h=0.5), q=0.06, loc_c=3.0, log_events=True)
rows, ev = run(cfg)
est = {}
if ev:
    E = ev[ep_idx]
    from perception.harness.seeds import Streams
    o, _ = Streams(cfg).for_episode(ep_idx); ep = sim.build(d, ep_idx, "B", o); nodes = ep.meta["nodes"]; t0 = ep.t0
    for t, i, dd in zip(E["t"], E["i"], E["d"]):
        est.setdefault(int(t), []).append((nodes[i], ep.X[t, i] + dd))
else:
    t0 = L

tris = sim._tris()
fig = plt.figure(figsize=(15, 5))
ax1 = fig.add_subplot(1, 3, 1, projection="3d"); ax2 = fig.add_subplot(1, 3, 2); ax3 = fig.add_subplot(1, 3, 3)
lim = np.array([X[..., 0].min() - 1, X[..., 0].max() + 1, X[..., 1].min() - 1, X[..., 1].max() + 1])


def frame(t):
    for a in (ax1, ax2, ax3): a.cla()
    x, v = X[t], V[t]
    ax1.scatter(x[v, 0], x[v, 1], -x[v, 2], c="tab:blue", s=8, label="visible")
    ax1.scatter(x[~v, 0], x[~v, 1], -x[~v, 2], c="tab:red", s=8, label="hidden")
    if H[t] >= 0 and not np.isnan(G[t]).any():
        ax1.scatter([G[t, 0]], [G[t, 1]], [-G[t, 2]], c="k", s=60, marker="v", label="gripper")
    ax1.set_xlim(lim[0], lim[1]); ax1.set_ylim(lim[2], lim[3]); ax1.set_zlim(-31, -22)
    ax1.set_title(f"3D cloth  (frame {t}/{L-1})  hidden {(~v).mean():.0%}"); ax1.legend(loc="upper left", fontsize=7)
    D = camera.render_depth(x.astype(float), tris).reshape(camera.IMG, camera.IMG)
    img = np.where(np.isfinite(D), D, np.nan)
    ax2.imshow(img, cmap="viridis_r", vmin=26, vmax=30.5)
    uv = camera.project(x)
    ax2.scatter(uv[v, 0], uv[v, 1], c="white", s=4); ax2.scatter(uv[~v, 0], uv[~v, 1], c="red", s=4)
    ax2.set_title("camera view: depth image\n(white = visible particles, red = hidden ones)"); ax2.axis("off")
    ax3.set_xlim(lim[0], lim[1]); ax3.set_ylim(lim[3], lim[2]); ax3.set_aspect("equal")
    if t in est:
        ids = np.array([n for n, _ in est[t]]); P = np.array([p for _, p in est[t]])
        T = X[t, ids]
        for a, b in zip(T, P): ax3.plot([a[0], b[0]], [a[1], b[1]], c="grey", lw=0.6)
        ax3.scatter(T[:, 0], T[:, 1], c="tab:red", s=10, label="true hidden position")
        ax3.scatter(P[:, 0], P[:, 1], c="tab:orange", marker="x", s=14, label="filter's guess")
        err = np.linalg.norm(P - T, axis=1).mean()
        ax3.set_title(f"filter (CCC+ParticleFormer+EnKF)\nhidden-part error {err:.2f} grid spacings"); ax3.legend(loc="upper right", fontsize=7)
    else:
        ax3.set_title("filter starts after the first fold" if t < t0 else "no hidden particles")
    return []


anim = FuncAnimation(fig, frame, frames=range(0, L), interval=150)
anim.save(out, writer=PillowWriter(fps=7))
print("saved", out, "frames", L, "filter starts at", t0)
