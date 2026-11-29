"""Animation of the CURRENT winning system, drawn from stored runs (no filter is re-run, no GPU).

  sim / VR : Phase 4 default = Phase 2 features + hybrid physics + reach cap + point tracks with 80%
             re-identification (no oracle labels) + safety net   (studies/phase4_safety_check.py runs)
  DOT      : best label-free setting on real cloth = unlabelled points (L1) on the hybrid  (phase4_pilot.py)
In brackets: the original Phase 0-1 base system (WITH oracle labels) on the same episodes.

Episodes are picked by how much of the cloth gets hidden (20th / 50th / 80th percentile and the most hidden),
so they are not cherry-picked for good results.

Rows: 3-D cloth (blue visible, red hidden, black = gripper/hands) | camera depth image with guesses (sim/VR) |
      top-down view of hidden particles: red truth, orange x = current system's guess, grey line = error.

Usage: python -I studies/visualize_current.py <sim|vr_start|vr_mid|dot>   -> media/current_<dataset>.gif
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import phase2_screen as P2
import phase3_pilot as S
import phase4_pilot as P4
import phase5_pilot_a as A
from perception.harness import store
from perception.harness.seeds import Streams
from perception.harness.runner import DATASETS
from perception import camera

ds = sys.argv[1] if len(sys.argv) > 1 else "sim"
if ds == "dot":
    cur = [c for d_, t, c in P4.configs() if d_ == "dot" and t == "L1 unlabelled points"][0]
    base = [c for d_, t, c in S.configs() if d_ == "dot" and t == "learned"][0]
    STEP = 3
else:
    cur = A.base(ds)
    base = P2.make_config({f: -1 for f in P2.FACTORS}, ds, P2.tuned())
    STEP = 1
TITLE = {"sim": "simulated robot folds (own physics simulator)",
         "vr_start": "VR-Folding T-shirts, human folding from a flat start",
         "vr_mid": "VR-Folding T-shirts, tracking starts half-way through the fold",
         "dot": "DOT: real cloth video (hidden parts = occluded patches)"}[ds]
mod = DATASETS[cur.dataset]
d = mod.load(cur.split)


def stored(cfg, e):
    got = store.load_episode(store.RESULTS_DIR / store.run_id(cfg), e)
    return got if got is not None and got[0] is not None else None


# candidate episodes: present in both stored runs
eps = cur.episodes if cur.episodes != "all" else list(range(mod.n_episodes(d)))
cands = [e for e in eps if stored(cur, e) is not None and stored(base, e) is not None]
EP = {}
for e in cands:
    o, _ = Streams(cur).for_episode(e)
    EP[e] = mod.build(d, e, cur.protocol, o)
hid = {e: (~EP[e].V[EP[e].t0:]).mean(1).max() for e in cands}
order = sorted(cands, key=lambda e: hid[e])
picks = list(dict.fromkeys([order[int(q * (len(order) - 1))] for q in (0.2, 0.5, 0.8)] + [order[-1]]))
if ds == "dot":
    picks = picks[:2]


def estimates(cfg, e):
    ev = stored(cfg, e)[1]; ep = EP[e]; out = {}
    if ev:
        for t, i, dd in zip(ev["t"], ev["i"], ev["d"]):
            out.setdefault(int(t), {})[int(i)] = ep.X[t, i] + dd
    return out


E_cur = {e: estimates(cur, e) for e in picks}
E_base = {e: estimates(base, e) for e in picks}
print(ds, "episodes:", picks, "max hidden:", [f"{hid[e]:.0%}" for e in picks], flush=True)

has_cam = ds != "dot"
rows = 3 if has_cam else 2
n = len(picks)
fig = plt.figure(figsize=(4.2 * n, 4.1 * rows + 0.4))
top = [fig.add_subplot(rows, n, k + 1, projection="3d") for k in range(n)]
mid = [fig.add_subplot(rows, n, n + k + 1) for k in range(n)] if has_cam else None
bot = [fig.add_subplot(rows, n, (rows - 1) * n + k + 1) for k in range(n)]
fig.suptitle(f"{TITLE}\ncurrent system, NO oracle labels (orange)   vs   original base system WITH labels "
             f"(numbers in brackets)", fontsize=11)
total = {e: [[], []] for e in picks}
T = max(EP[e].L for e in picks)


def err(est, X, t):
    if t not in est:
        return None, None, None
    ids = np.array(sorted(est[t])); Pq = np.array([est[t][i] for i in ids])
    return ids, Pq, np.linalg.norm(Pq - X[t, ids], axis=1).mean()


def frame(f):
    f = f * STEP
    for k, e in enumerate(picks):
        ep = EP[e]; X, V = ep.X, ep.V; L = ep.L; t = min(f, L - 1)
        lim = [X[..., 0].min() - 1, X[..., 0].max() + 1, X[..., 1].min() - 1, X[..., 1].max() + 1]
        zr = [-X[..., 2].max() - 0.5, -X[..., 2].min() + 0.5]
        a, b = top[k], bot[k]; a.cla(); b.cla()
        x, v = X[t], V[t]
        a.scatter(x[v, 0], x[v, 1], -x[v, 2], c="tab:blue", s=4)
        a.scatter(x[~v, 0], x[~v, 1], -x[~v, 2], c="tab:red", s=4)
        for h in range(ep.g.shape[1]):
            if ep.gf[t, h] and not np.isnan(ep.g[t, h]).any():
                a.scatter([ep.g[t, h, 0]], [ep.g[t, h, 1]], [-ep.g[t, h, 2]], c="k", s=50, marker="v")
        a.set_xlim(lim[0], lim[1]); a.set_ylim(lim[2], lim[3]); a.set_zlim(*zr); a.set_axis_off()
        a.set_title(f"episode {e}  frame {t}/{L - 1}\nhidden now {(~v).mean():.0%}", fontsize=9)
        if has_cam:
            m = mid[k]; m.cla()
            D, _ = ep.meta["depth"](t)
            m.imshow(np.where(np.isfinite(D), D, np.nan).reshape(camera.IMG, camera.IMG), cmap="viridis_r", vmin=24, vmax=30.5)
            uv = camera.project(x); m.scatter(uv[v, 0], uv[v, 1], c="white", s=2); m.scatter(uv[~v, 0], uv[~v, 1], c="red", s=2)
            if t in E_cur[e]:
                q = camera.project(np.array(list(E_cur[e][t].values()))); m.scatter(q[:, 0], q[:, 1], c="orange", marker="x", s=6)
            m.set_title("camera depth image (yellow = closer)\nwhite visible, red hidden, orange x = guess", fontsize=8); m.axis("off")
        b.set_xlim(lim[0], lim[1]); b.set_ylim(lim[3], lim[2]); b.set_aspect("equal"); b.set_xticks([]); b.set_yticks([])
        b.scatter(x[v, 0], x[v, 1], c="lightgrey", s=3)
        ids, Pq, ew = err(E_cur[e], X, t); _, _, eb = err(E_base[e], X, t)
        if ids is not None:
            for p, q in zip(X[t, ids], Pq):
                b.plot([p[0], q[0]], [p[1], q[1]], c="grey", lw=0.4)
            b.scatter(X[t, ids, 0], X[t, ids, 1], c="tab:red", s=6, label="true hidden")
            b.scatter(Pq[:, 0], Pq[:, 1], c="tab:orange", marker="x", s=9, label="guess")
            if f < L:
                total[e][0].append(ew); total[e][1].append(eb if eb is not None else np.nan)
            b.set_title(f"hidden error now: {ew:.2f} ({eb:.2f})\nrunning avg: {np.mean(total[e][0]):.2f} "
                        f"({np.nanmean(total[e][1]):.2f})", fontsize=9)
            if k == 0:
                b.legend(loc="upper right", fontsize=7)
        else:
            b.set_title(f"filter starts at frame {ep.t0}" if t <= ep.t0 else "nothing hidden", fontsize=9)
    return []


out = os.path.join(ROOT, "media", f"current_{ds}.gif")
FuncAnimation(fig, frame, frames=range((T + 8) // STEP), interval=150).save(out, writer=PillowWriter(fps=6))
for e in picks:
    print(f"  episode {e}: avg hidden error {np.mean(total[e][0]):.3f}  vs base {np.nanmean(total[e][1]):.3f}")
print("saved", out)
