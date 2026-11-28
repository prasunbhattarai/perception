"""Side-by-side animation of several VR-Folding T-shirts tracked by a chosen screening combination.

Picks shirts across the range of how much of the garment gets hidden (light -> heaviest), runs
the chosen combination AND the baseline on each, and animates:
  top row    : 3D garment (blue = visible to the camera, red = hidden, black = hands)
  middle row : the dense depth camera image, with visible/hidden particles and the guesses projected
  bottom row : top-down view of hidden particles: red = truth, orange x = filter's guess,
               title shows this frame's hidden-part error for the combination and the baseline.

Usage: python -I studies/visualize_shirts.py [combo]   combo: "F1 F10" (default = #18, silhouette + auto graph)
"""
import os, sys, dataclasses
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import phase2_screen as P
from perception.harness.runner import run
from perception.harness.seeds import Streams
from perception.data import vr
from perception import camera

on = sys.argv[1].split() if len(sys.argv) > 1 else ["F1", "F10"]
names = {"F1": "silhouette", "F2": "layer order", "F4": "uncertainty growth", "F5": "robust",
         "F10": "auto graph", "F12": "can't-stretch"}
label = " + ".join(names[f] for f in on)

d = vr.load("test_all")
hid = np.array([(~d["vis"][e][:int(d["length"][e])]).mean(1).max() for e in range(len(d["names"]))])
order = np.argsort(hid)
picks = [int(order[int(q * (len(order) - 1))]) for q in (0.2, 0.5, 0.8)] + [int(order[-1])]

tz = P.tuned()
def cfg_for(feats):
    lv = {f: (1 if f in feats else -1) for f in P.FACTORS}
    c = P.make_config(lv, "vr_start", tz)
    return dataclasses.replace(c, name="viz_" + c.name, episodes=picks, log_events=True)

CAMS = {}
def estimates(cfg):
    _, ev = run(cfg)
    out = {}
    for e in picks:
        o, _ = Streams(cfg).for_episode(e); ep = vr.build(d, e, "start", o); nodes = ep.meta["nodes"]
        CAMS[e] = ep.meta["depth"]
        est = {}
        if e in ev:
            for t, i, dd in zip(ev[e]["t"], ev[e]["i"], ev[e]["d"]):
                est.setdefault(int(t), {})[int(nodes[i])] = ep.X[t, i] + dd
        out[e] = est
    return out

print("shirts:", [str(d["names"][e]) for e in picks], "max hidden:", [f"{hid[e]:.0%}" for e in picks], flush=True)
E_combo = estimates(cfg_for(on)); E_base = estimates(cfg_for([]))

Ls = {e: int(d["length"][e]) for e in picks}; T = max(Ls.values())
n = len(picks)
fig = plt.figure(figsize=(4.2 * n, 12.4))
top = [fig.add_subplot(3, n, k + 1, projection="3d") for k in range(n)]
mid = [fig.add_subplot(3, n, n + k + 1) for k in range(n)]
bot = [fig.add_subplot(3, n, 2 * n + k + 1) for k in range(n)]
fig.suptitle(f"VR-Folding T-shirts, real human folding motion  |  filter: {label}  vs  baseline", fontsize=12)
total = {e: [[], []] for e in picks}


def err(est, X, t):
    if t not in est: return None, None, None
    ids = np.array(sorted(est[t])); Pq = np.array([est[t][i] for i in ids])
    return ids, Pq, np.linalg.norm(Pq - X[t, ids], axis=1).mean()


def frame(f):
    for k, e in enumerate(picks):
        L = Ls[e]; t = min(f, L - 1)
        X = d["X"][e][:L]; V = d["vis"][e][:L]; gp = d["gpos"][e][:L]; gf = d["gflag"][e][:L]
        lim = [X[..., 0].min() - 1, X[..., 0].max() + 1, X[..., 1].min() - 1, X[..., 1].max() + 1]
        a, b = top[k], bot[k]; a.cla(); b.cla()
        x, v = X[t], V[t]
        a.scatter(x[v, 0], x[v, 1], -x[v, 2], c="tab:blue", s=4)
        a.scatter(x[~v, 0], x[~v, 1], -x[~v, 2], c="tab:red", s=4)
        for h in range(2):
            if gf[t, h] and not np.isnan(gp[t, h]).any():
                a.scatter([gp[t, h, 0]], [gp[t, h, 1]], [-gp[t, h, 2]], c="k", s=50, marker="v")
        a.set_xlim(lim[0], lim[1]); a.set_ylim(lim[2], lim[3]); a.set_zlim(-31, -20); a.set_axis_off()
        a.set_title(f"shirt {k + 1}: {str(d['names'][e]).split('_')[1]}  frame {t}/{L - 1}\nhidden now {(~v).mean():.0%}", fontsize=9)
        m = mid[k]; m.cla()
        D, _ = CAMS[e](t)
        m.imshow(np.where(np.isfinite(D), D, np.nan).reshape(camera.IMG, camera.IMG), cmap="viridis_r", vmin=24, vmax=30.5)
        uv = camera.project(x); m.scatter(uv[v, 0], uv[v, 1], c="white", s=2); m.scatter(uv[~v, 0], uv[~v, 1], c="red", s=2)
        if t in E_combo[e]:
            q = camera.project(np.array(list(E_combo[e][t].values()))); m.scatter(q[:, 0], q[:, 1], c="orange", marker="x", s=6)
        m.set_title("camera depth image (yellow = closer)\nwhite visible, red hidden, orange x = guess", fontsize=8); m.axis("off")
        b.set_xlim(lim[0], lim[1]); b.set_ylim(lim[3], lim[2]); b.set_aspect("equal"); b.set_xticks([]); b.set_yticks([])
        b.scatter(x[v, 0], x[v, 1], c="lightgrey", s=3)
        ids, Pq, ec = err(E_combo[e], X, t); _, _, eb = err(E_base[e], X, t)
        if ids is not None:
            for p, q in zip(X[t, ids], Pq): b.plot([p[0], q[0]], [p[1], q[1]], c="grey", lw=0.4)
            b.scatter(X[t, ids, 0], X[t, ids, 1], c="tab:red", s=6, label="true hidden")
            b.scatter(Pq[:, 0], Pq[:, 1], c="tab:orange", marker="x", s=9, label="guess")
            if f < L: total[e][0].append(ec); total[e][1].append(eb if eb is not None else np.nan)
            b.set_title(f"error now: {ec:.2f} (baseline {eb:.2f})\nrunning avg: {np.mean(total[e][0]):.2f} "
                        f"(baseline {np.nanmean(total[e][1]):.2f})", fontsize=9)
            if k == 0: b.legend(loc="upper right", fontsize=7)
        else:
            b.set_title("nothing hidden yet", fontsize=9)
    return []


out = os.path.join(ROOT, "media", f"shirts_{'_'.join(on)}.gif")
FuncAnimation(fig, frame, frames=range(T + 8), interval=150).save(out, writer=PillowWriter(fps=6))
for e in picks:
    print(f"{str(d['names'][e])}: avg hidden error {np.mean(total[e][0]):.3f} vs baseline {np.nanmean(total[e][1]):.3f}")
print("saved", out)
