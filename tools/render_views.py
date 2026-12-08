import sys, os, numpy as np
sys.path.insert(0, "D:/Perception/studies"); sys.path.insert(0, "D:/Perception/experiments"); sys.path.insert(0, "D:/Perception")
import hidden_model as H, vrf_convert as VC, cloth_sim as cs
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
fn, out = sys.argv[1], sys.argv[2]
d = np.load(fn); V = d["verts"].astype(np.float64); nc = int(d["n_crumple"]) if "n_crumple" in d else 0
il = int(d["i_lift"]) if "i_lift" in d else 0; nf = int(d["n_fwd"]) if "n_fwd" in d else len(V)
e = H.convert_multiview(fn)                      # 225 tracked points + per-camera visibility (same as training)
s = e["spacing"]; y_tab = V[..., 1].min(); cx, cz = V[0, :, 0].mean(), V[0, :, 2].mean()
Vc = np.stack([(V[..., 0] - cx) / s, (V[..., 2] - cz) / s, cs.Z_TABLE - (V[..., 1] - y_tab) / s], -1)
Rs = H.view_rots(); names = ["camera 1: top", "camera 2: tilted 45° (N)", "camera 3: tilted 45° (E)", "camera 4: tilted 45° (S)", "camera 5: tilted 45° (W)"]
proj = lambda P, v: P if v == 0 else (P - H.PIVOT) @ Rs[v].T + H.PIVOT
allp = np.concatenate([proj(Vc.reshape(-1, 3), v)[:, :2] for v in range(5)]); lo, hi = allp.min(0) - 2, allp.max(0) + 2
fig, ax = plt.subplots(2, 3, figsize=(15, 9.5)); ax = ax.ravel()
def phase(t):
    if "n_fwd" not in d: return "REAL recording (VR-Folding flattening)"
    return "falling into a pile" if t < nc else ("pile, about to grab" if t < il else ("LIFT (hand pulls up)" if t < nf else "REVERSE (lift played backwards)"))
def draw(t):
    for a in ax: a.clear()
    for v in range(5):
        P = proj(Vc[t], v); X = proj(e["X"][t], v); vis = e["vis"][v, t]
        a = ax[v]; a.scatter(P[:, 0], P[:, 1], s=0.15, c="0.75")
        a.scatter(X[vis, 0], X[vis, 1], s=7, c="tab:green", label=f"seen ({vis.sum()})")
        a.scatter(X[~vis, 0], X[~vis, 1], s=7, c="tab:red", label=f"hidden ({(~vis).sum()})")
        a.set_xlim(lo[0], hi[0]); a.set_ylim(lo[1], hi[1]); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        a.set_title(names[v], fontsize=10); a.legend(loc="lower right", fontsize=8)
    a = ax[5]; h = (V[t, :, 1] - y_tab) * 100
    a.scatter((V[t, :, 0] - cx) * 100, h, s=0.2, c=h, cmap="viridis"); a.axhline(0, c="k", lw=1)
    a.set_xlim(((V[..., 0] - cx) * 100).min() - 5, ((V[..., 0] - cx) * 100).max() + 5); a.set_ylim(-3, ((V[..., 1] - y_tab) * 100).max() + 5)
    a.set_title("side view (height above table, cm) - not a camera", fontsize=10)
    fig.suptitle(f"{os.path.basename(fn)}   frame {t}/{len(V) - 1}   {phase(t)}\ngreen = a camera sees that tracked point, red = hidden from it (grey = full mesh)", fontsize=12)
anim = FuncAnimation(fig, draw, frames=len(V)); anim.save(out, writer=PillowWriter(fps=4)); print("saved", out)
