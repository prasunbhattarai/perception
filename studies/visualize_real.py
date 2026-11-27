"""Animated GIFs for the real-motion cloth datasets.

vr  : one VR-Folding T-shirt (real human folding motion, full garment mesh).
      Panels: 3D garment particles (blue visible / red hidden, black = hands gripping),
      dense depth camera image, and the filter's hidden-part guesses (orange) vs truth (red).
dot : one DOT real-cloth video. The REAL camera image (cam001), the marker positions, the
      artificially hidden patch, and the filter's guesses for the hidden markers projected
      into the image.

Usage: python -I studies/visualize_real.py vr  [garment_index]
       python -I studies/visualize_real.py dot [sequence e.g. C06]
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from perception.harness.config import Config
from perception.harness.runner import run
from perception.harness.seeds import Streams
from perception import camera

os.makedirs(os.path.join(ROOT, "media"), exist_ok=True)


def vr_gif(idx):
    from perception.data import vr
    d = vr.load("test_all")
    cfg = Config(name="viz", dataset="vr", protocol="start", split="test_all", episodes=[idx], rng_mode="crn", seed=1,
                 model_kind="pfs", model_path="experiments/results/pfvr_faith_mse.pt", graph="knn",
                 graph_params=dict(k=6), q=0.06, loc_c=3.0, log_events=True)
    rows, ev = run(cfg)
    o, _ = Streams(cfg).for_episode(idx); ep = vr.build(d, idx, "start", o)
    L = int(d["length"][idx]); X = d["X"][idx][:L]; Vis = d["vis"][idx][:L]; gp = d["gpos"][idx][:L]; gf = d["gflag"][idx][:L]
    nodes = ep.meta["nodes"]; cam = ep.meta["depth"]
    est = {}
    for t, i, dd in zip(ev[idx]["t"], ev[idx]["i"], ev[idx]["d"]):
        est.setdefault(int(t), []).append((nodes[i], ep.X[t, i] + dd))
    lim = [X[..., 0].min() - 1, X[..., 0].max() + 1, X[..., 1].min() - 1, X[..., 1].max() + 1]
    fig = plt.figure(figsize=(15, 5))
    ax1 = fig.add_subplot(1, 3, 1, projection="3d"); ax2 = fig.add_subplot(1, 3, 2); ax3 = fig.add_subplot(1, 3, 3)

    def frame(t):
        for a in (ax1, ax2, ax3): a.cla()
        x, v = X[t], Vis[t]
        ax1.scatter(x[v, 0], x[v, 1], -x[v, 2], c="tab:blue", s=6, label="visible")
        ax1.scatter(x[~v, 0], x[~v, 1], -x[~v, 2], c="tab:red", s=6, label="hidden")
        for h in range(2):
            if gf[t, h] and not np.isnan(gp[t, h]).any():
                ax1.scatter([gp[t, h, 0]], [gp[t, h, 1]], [-gp[t, h, 2]], c="k", s=60, marker="v")
        ax1.set_xlim(lim[0], lim[1]); ax1.set_ylim(lim[2], lim[3]); ax1.set_zlim(-31, -20)
        ax1.set_title(f"VR-Folding T-shirt {str(d['names'][idx])}\nframe {t}/{L-1}, hidden {(~v).mean():.0%} (black = hands)")
        ax1.legend(loc="upper left", fontsize=7)
        D, _ = cam(t)
        ax2.imshow(np.where(np.isfinite(D), D, np.nan).reshape(camera.IMG, camera.IMG), cmap="viridis_r", vmin=24, vmax=30.5)
        uv = camera.project(x); ax2.scatter(uv[v, 0], uv[v, 1], c="white", s=3); ax2.scatter(uv[~v, 0], uv[~v, 1], c="red", s=3)
        ax2.set_title("camera depth image (full garment surface)\nwhite = visible particles, red = hidden"); ax2.axis("off")
        ax3.set_xlim(lim[0], lim[1]); ax3.set_ylim(lim[3], lim[2]); ax3.set_aspect("equal")
        if t in est:
            ids = np.array([n for n, _ in est[t]]); P = np.array([p for _, p in est[t]]); T = X[t, ids]
            for a, b in zip(T, P): ax3.plot([a[0], b[0]], [a[1], b[1]], c="grey", lw=0.5)
            ax3.scatter(T[:, 0], T[:, 1], c="tab:red", s=8, label="true hidden position")
            ax3.scatter(P[:, 0], P[:, 1], c="tab:orange", marker="x", s=12, label="filter's guess")
            ax3.set_title(f"filter (kNN+ParticleFormer+EnKF)\nhidden-part error {np.linalg.norm(P - T, axis=1).mean():.2f} grid spacings")
            ax3.legend(loc="upper right", fontsize=7)
        return []

    out = os.path.join(ROOT, "media", f"vr_tshirt_{idx}.gif")
    FuncAnimation(fig, frame, frames=range(L), interval=150).save(out, writer=PillowWriter(fps=6))
    print("saved", out, "frames", L)


def dot_gif(seq):
    import cv2
    from perception.data import dot
    d = dot.load("test")
    e = d["names"].index(seq)
    cfg = Config(name="viz", dataset="dot", protocol="p1", split="test", episodes=[e], rng_mode="crn", seed=1,
                 model_kind="pf2", model_path="experiments/results/pfdot20_vel.pt", model_use_vel=True,
                 filter="hu_kf", graph="ccc", graph_params=dict(r=0.8, h=1.0), q=0.05, hu_R=5.0, hu_kappa=0.5,
                 hu_gripper_mode="node", log_events=True)
    rows, ev = run(cfg)
    o, _ = Streams(cfg).for_episode(e); ep = dot.build(d, e, "p1", o)
    sp = float(np.load(os.path.join(ROOT, "experiments", "data", "dot_clean.npz"))[f"spacing_{seq}"])
    fu, u0, v0 = 2321.057704, 633.512012, 512.165181                      # cam001 intrinsics (calib_info.txt)
    proj = lambda P: np.stack([fu * P[:, 0] / P[:, 2] + u0, fu * P[:, 1] / P[:, 2] + v0], 1)
    est = {}
    for t, i, dd in zip(ev[e]["t"], ev[e]["i"], ev[e]["d"]):
        est.setdefault(int(t), []).append((i, ep.X[t, i] + dd))
    frames = list(range(1, ep.L, 2))
    fig, ax = plt.subplots(figsize=(8, 6.7))

    def frame(t):
        ax.cla()
        f = os.path.join(ROOT, "C01-10", seq, "images", "normal_view", f"frame{t + 1:06d}_cam001.jpg")
        img = cv2.imread(f)
        if img is not None:
            ax.imshow(np.clip(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(float) * 2.2, 0, 255).astype(np.uint8))
        P = proj(ep.X[t] * sp); v = ep.V[t]
        ax.scatter(P[v, 0], P[v, 1], c="cyan", s=5, label="visible markers")
        ax.scatter(P[~v, 0], P[~v, 1], c="red", s=8, label="artificially hidden markers (truth)")
        if t in est:
            Q = proj(np.array([p for _, p in est[t]]) * sp)
            ax.scatter(Q[:, 0], Q[:, 1], c="orange", marker="x", s=14, label="filter's guess")
        ax.set_title(f"DOT real cloth {seq}, frame {t} (Hu et al. filter, best on real hanging cloth)")
        ax.legend(loc="lower left", fontsize=7); ax.axis("off")
        return []

    out = os.path.join(ROOT, "media", f"dot_{seq}.gif")
    FuncAnimation(fig, frame, frames=frames, interval=100).save(out, writer=PillowWriter(fps=10))
    print("saved", out, "frames", len(frames))


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "vr"
    if kind == "vr":
        vr_gif(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    else:
        dot_gif(sys.argv[2] if len(sys.argv) > 2 else "C06")
