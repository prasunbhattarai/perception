"""Animation: a screening combination vs the baseline on several episodes of one dataset.

Default combination = the Phase 2 winner (silhouette + uncertainty growth + auto graph).
Episodes are picked by how much of the cloth gets hidden (20th / 50th / 80th percentile and the most
hidden one), so they are not cherry-picked for good results.

Rows:
  top    : 3D cloth (blue = visible to the camera, red = hidden, black = gripper / hands)
  middle : the dense depth camera image with visible (white) / hidden (red) particles and the
           winner's guesses (orange x)
  bottom : top-down view of hidden particles: red = truth, orange x = winner's guess; title shows the
           error now and the running average, with the baseline's in brackets

Usage: python -I studies/visualize_winner.py <sim|vr_start|vr_mid> ["F1 F4 F10"]
Output: media/winner_<dataset>.gif (or media/combo_<dataset>_<features>.gif for other combinations)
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
from perception.data import vr, sim
from perception import camera

ds = sys.argv[1] if len(sys.argv) > 1 else "sim"
on = sys.argv[2].split() if len(sys.argv) > 2 else ["F1", "F4", "F10"]
NAMES = {"F1": "silhouette", "F2": "layer order", "F4": "uncertainty growth", "F5": "robust",
         "F10": "auto graph", "F12": "can't-stretch"}
label = " + ".join(NAMES[f] for f in on)
mod = sim if ds == "sim" else vr
proto = {"sim": "B", "vr_start": "start", "vr_mid": "mid"}[ds]
d = mod.load(P.DATASETS[ds]["split"])
TITLE = {"sim": "simulated robot folds (own physics simulator)",
         "vr_start": "VR-Folding T-shirts, human folding from a flat start",
         "vr_mid": "VR-Folding T-shirts, tracking starts half-way through the fold"}[ds]


def access(e):
    L = int(d["length"][e]); X = d["X"][e][:L]; V = d["vis"][e][:L]
    if ds == "sim":
        g = d["grip"][e][:L][:, None]; gf = (d["held"][e][:L] >= 0)[:, None]
    else:
        g = d["gpos"][e][:L]; gf = d["gflag"][e][:L]
    return L, X, V, g, gf


# episodes applicable to the protocol, picked by maximum hidden fraction
cands = [e for e in range(len(d["X"])) if mod.build(d, e, proto, np.random.default_rng(0)) is not None]
hid = {e: (~access(e)[2]).mean(1).max() for e in cands}
order = sorted(cands, key=lambda e: hid[e])
picks = [order[int(q * (len(order) - 1))] for q in (0.2, 0.5, 0.8)] + [order[-1]]

tz = P.tuned()
def cfg_for(feats):
    lv = {f: (1 if f in feats else -1) for f in P.FACTORS}
    if lv["F1"] < 0: lv["F2"] = -1
    c = P.make_config(lv, ds, tz)
    return dataclasses.replace(c, name="viz_" + c.name, episodes=picks, log_events=True)

CAMS, T0 = {}, {}
def estimates(cfg):
    _, ev = run(cfg)
    out = {}
    for e in picks:
        o, _ = Streams(cfg).for_episode(e); ep = mod.build(d, e, proto, o); nodes = ep.meta["nodes"]
        CAMS[e] = ep.meta["depth"]; T0[e] = ep.t0
        est = {}
        if e in ev:
            for t, i, dd in zip(ev[e]["t"], ev[e]["i"], ev[e]["d"]):
                est.setdefault(int(t), {})[int(nodes[i])] = ep.X[t, i] + dd
        out[e] = est
    return out

print(ds, "episodes:", picks, "max hidden:", [f"{hid[e]:.0%}" for e in picks], flush=True)
E_win = estimates(cfg_for(on)); E_base = estimates(cfg_for([]))

Ls = {e: access(e)[0] for e in picks}; T = max(Ls.values())
n = len(picks)
fig = plt.figure(figsize=(4.2 * n, 12.4))
top = [fig.add_subplot(3, n, k + 1, projection="3d") for k in range(n)]
mid = [fig.add_subplot(3, n, n + k + 1) for k in range(n)]
bot = [fig.add_subplot(3, n, 2 * n + k + 1) for k in range(n)]
fig.suptitle(f"{TITLE}\nfilter: {label}  (orange)   vs   baseline (numbers in brackets)", fontsize=12)
total = {e: [[], []] for e in picks}


def err(est, X, t):
    if t not in est: return None, None, None
    ids = np.array(sorted(est[t])); Pq = np.array([est[t][i] for i in ids])
    return ids, Pq, np.linalg.norm(Pq - X[t, ids], axis=1).mean()


def frame(f):
    for k, e in enumerate(picks):
        L, X, V, g, gf = access(e); t = min(f, L - 1)
        lim = [X[..., 0].min() - 1, X[..., 0].max() + 1, X[..., 1].min() - 1, X[..., 1].max() + 1]
        a, b, m = top[k], bot[k], mid[k]; a.cla(); b.cla(); m.cla()
        x, v = X[t], V[t]
        a.scatter(x[v, 0], x[v, 1], -x[v, 2], c="tab:blue", s=4)
        a.scatter(x[~v, 0], x[~v, 1], -x[~v, 2], c="tab:red", s=4)
        for h in range(g.shape[1]):
            if gf[t, h] and not np.isnan(g[t, h]).any():
                a.scatter([g[t, h, 0]], [g[t, h, 1]], [-g[t, h, 2]], c="k", s=50, marker="v")
        a.set_xlim(lim[0], lim[1]); a.set_ylim(lim[2], lim[3]); a.set_zlim(-31, -20); a.set_axis_off()
        a.set_title(f"episode {k + 1}  frame {t}/{L - 1}\nhidden now {(~v).mean():.0%}", fontsize=9)
        D, _ = CAMS[e](t)
        m.imshow(np.where(np.isfinite(D), D, np.nan).reshape(camera.IMG, camera.IMG), cmap="viridis_r", vmin=24, vmax=30.5)
        uv = camera.project(x); m.scatter(uv[v, 0], uv[v, 1], c="white", s=2); m.scatter(uv[~v, 0], uv[~v, 1], c="red", s=2)
        if t in E_win[e]:
            q = camera.project(np.array(list(E_win[e][t].values()))); m.scatter(q[:, 0], q[:, 1], c="orange", marker="x", s=6)
        m.set_title("camera depth image (yellow = closer)\nwhite visible, red hidden, orange x = guess", fontsize=8); m.axis("off")
        b.set_xlim(lim[0], lim[1]); b.set_ylim(lim[3], lim[2]); b.set_aspect("equal"); b.set_xticks([]); b.set_yticks([])
        b.scatter(x[v, 0], x[v, 1], c="lightgrey", s=3)
        ids, Pq, ew = err(E_win[e], X, t); _, _, eb = err(E_base[e], X, t)
        if ids is not None:
            for p, q in zip(X[t, ids], Pq): b.plot([p[0], q[0]], [p[1], q[1]], c="grey", lw=0.4)
            b.scatter(X[t, ids, 0], X[t, ids, 1], c="tab:red", s=6, label="true hidden")
            b.scatter(Pq[:, 0], Pq[:, 1], c="tab:orange", marker="x", s=9, label="guess")
            if f < L: total[e][0].append(ew); total[e][1].append(eb if eb is not None else np.nan)
            b.set_title(f"error now: {ew:.2f} ({eb:.2f})\nrunning avg: {np.mean(total[e][0]):.2f} "
                        f"({np.nanmean(total[e][1]):.2f})", fontsize=9)
            if k == 0: b.legend(loc="upper right", fontsize=7)
        else:
            b.set_title(f"filter starts at frame {T0[e]}" if t < T0[e] else "nothing hidden", fontsize=9)
    return []


tag = "winner" if sorted(on) == ["F1", "F10", "F4"] else "combo_" + "_".join(on)
out = os.path.join(ROOT, "media", f"{tag}_{ds}.gif")
FuncAnimation(fig, frame, frames=range(T + 8), interval=150).save(out, writer=PillowWriter(fps=6))
for e in picks:
    print(f"  episode {e}: avg hidden error {np.mean(total[e][0]):.3f}  vs baseline {np.nanmean(total[e][1]):.3f}")
print("saved", out)
