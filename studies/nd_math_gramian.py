"""nd_math_gramian (3 Dec 2026) -- pilot empirical observability Gramian of the LEARNED forecast model
(MATHEMATICAL_ANALYSIS.md section 5).

Question: through the learned motion model, how much does the configuration of HIDDEN cloth at time s change what
the model predicts for VISIBLE cloth over the next T frames? If it changes nothing, no filter update can learn the
hidden configuration from visible observations (the EnKF cross-covariance comes from exactly this sensitivity).

Model: reference 672-garment velocity ParticleFormer (nd_shrink.MODEL), deterministic (dropout 0), no PBD blend.
State: the tracked nodes of the VR-mid protocol (as in the filter). Window: start s = frame (after t0) with most hidden
tracked nodes such that s + T <= L - 1; T = 20 frames (2 s at 10 fps) or less if the video is shorter.
Perturbations: every coordinate of every node hidden at s, +-eps (eps = 0.05 spacings), applied to x_s and x_{s-1}
together (velocity unchanged). Rollout is semi-closed-loop: the model predicts all nodes; the forecast of the nodes
visible at t is recorded as the output y_t, then visible nodes are reset to the TRUE positions (perfect observations),
hidden ones keep the prediction (so a hidden perturbation persists and keeps acting through the model).
Gramian (symmetric central differences, Boyacioglu et al. 2024 Eq. 5-7 as recorded in
distributional_dynamics_hybrid_filters.md):  W = 1/(4 eps^2) sum_t Phi_t^T Phi_t,  Phi_t = [y_t^{+j} - y_t^{-j}]_j.
Outputs used: (a) VIS-ONLY = nodes visible at s AND at t (information via coupling to visible cloth);
              (b) ALL = all nodes visible at t (includes hidden nodes that reappear inside the window).
Scale: a coordinate observed directly in every frame of the window has W_jj = T, so lambda/T is "fraction of a
direct observation". With observation noise sigma = 0.2 spacings (sceptical-filter r_obs), the linearised
Cramer-Rao bound on a unit direction v is sigma / sqrt(v^T W v).
Also: Rayleigh quotients for collective motions of the hidden set (rigid x, y, z translation, in-plane rotation).
Usage: .venv/Scripts/python.exe -I studies/nd_math_gramian.py [episodes] [T] [eps]
Writes no files.
"""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
import torch
from perception.data import vr
from perception.models import particleformer
from perception.filters.transitions import PFTransition
from nd_shrink import MODEL

SIGMA = 0.2


def window(ep, T):
    V = ep.V; L = ep.L
    cands = range(max(ep.t0 + 2, 1), L - T)
    if not len(cands):
        return None
    return max(cands, key=lambda s: (~V[s]).sum())


def gramian(trans, ep, s, T, eps):
    X, V = ep.X, ep.V; Q = ep.Q
    H = np.flatnonzero(~V[s]); n = 3 * len(H)
    B = 2 * n
    cur = np.repeat(X[s][None], B, 0); prv = np.repeat(X[s - 1][None], B, 0)
    for j in range(n):
        i, a = H[j // 3], j % 3
        cur[2 * j, i, a] += eps; prv[2 * j, i, a] += eps
        cur[2 * j + 1, i, a] -= eps; prv[2 * j + 1, i, a] -= eps
    W_vis = np.zeros((n, n)); W_all = np.zeros((n, n))
    vis0 = V[s]
    for t in range(s + 1, s + T + 1):
        pred = trans(cur, prv, ep, t)                     # (B, Q, 3)
        m_all = V[t]; m_vis = V[t] & vis0
        for m, W in ((m_vis, W_vis), (m_all, W_all)):
            if m.any():
                Y = pred[:, m].reshape(B, -1)
                Phi = (Y[0::2] - Y[1::2]).T                  # (outputs, n)
                W += Phi.T @ Phi
        pred[:, V[t]] = X[t][V[t]]
        prv, cur = cur, pred
    W_vis /= 4 * eps ** 2; W_all /= 4 * eps ** 2
    # collective directions of the hidden set
    P = X[s][H]; c = P.mean(0)
    dirs = {}
    for k, name in enumerate(("transl_x", "transl_y", "transl_z")):
        v = np.zeros((len(H), 3)); v[:, k] = 1; dirs[name] = v.ravel() / np.linalg.norm(v)
    v = np.zeros((len(H), 3)); v[:, 0] = -(P[:, 1] - c[1]); v[:, 1] = P[:, 0] - c[0]
    dirs["rot_z"] = v.ravel() / max(np.linalg.norm(v), 1e-9)
    return H, W_vis, W_all, dirs


def main(n_ep, T, eps):
    d = vr.load(os.environ.get("ND_SPLIT", "dev"))
    model = particleformer.load("pfs", MODEL, use_vel=particleformer.uses_velocity(MODEL))
    trans = PFTransition(model, "pfs")
    rows = []; t_start = time.time(); n_roll = 0
    for e in range(min(n_ep, len(d["X"]))):
        ep = vr.build(d, e, "mid", np.random.default_rng(e))
        if ep is None:
            continue
        TT = min(T, ep.L - ep.t0 - 3)
        if TT < 5:
            continue
        s = window(ep, TT)
        if s is None or (~ep.V[s]).sum() < 3:
            continue
        t1 = time.time()
        H, Wv, Wa, dirs = gramian(trans, ep, s, TT, eps)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.time() - t1; n_roll += 2 * 3 * len(H)
        lv = np.clip(np.linalg.eigvalsh(Wv), 0, None) / TT; la = np.clip(np.linalg.eigvalsh(Wa), 0, None) / TT
        rq = {k: float(v @ Wv @ v) / TT for k, v in dirs.items()}
        rqa = {k: float(v @ Wa @ v) / TT for k, v in dirs.items()}
        diag_v = np.diag(Wv) / TT
        rows.append(dict(ep=e, s=s, T=TT, hidden=len(H), n=3 * len(H), secs=dt, lv=lv, la=la, rq=rq, rqa=rqa, diag_v=diag_v))
        print(f"ep {e:2d} s={s:3d} T={TT} hidden={len(H):3d} dims={3*len(H):3d}  {dt:5.2f}s | VIS-ONLY lambda/T: "
              f"max {lv.max():.3g} median {np.median(lv):.3g} min {lv.min():.2g}; frac < 0.01: {(lv < 0.01).mean():.2f}; "
              f"ALL: max {la.max():.3g} median {np.median(la):.3g}, frac < 0.01: {(la < 0.01).mean():.2f} | "
              f"rigid x/y/z/rot (vis): {rq['transl_x']:.3g}/{rq['transl_y']:.3g}/{rq['transl_z']:.3g}/{rq['rot_z']:.3g}",
              flush=True)
    LV = np.concatenate([r["lv"] for r in rows]); LA = np.concatenate([r["la"] for r in rows])
    DV = np.concatenate([r["diag_v"] for r in rows])
    print(f"\nwindows {len(rows)}, hidden dims total {len(LV)}, rollouts {n_roll}, wall {time.time()-t_start:.1f}s "
          f"(per window mean {np.mean([r['secs'] for r in rows]):.2f}s)")
    for name, L_ in (("VIS-ONLY eigen lambda/T", LV), ("ALL eigen lambda/T", LA), ("VIS-ONLY per-coordinate W_jj/T", DV)):
        q = np.percentile(L_, [10, 25, 50, 75, 90, 99])
        print(f"{name:32s} pct10/25/50/75/90/99 = {np.round(q, 4).tolist()}; share < 0.001 {np.mean(L_ < 1e-3):.2f}, "
              f"< 0.01 {np.mean(L_ < 1e-2):.2f}, < 0.1 {np.mean(L_ < 0.1):.2f}, >= 1 {np.mean(L_ >= 1):.3f}")
    # Cramer-Rao bound, sigma = 0.2, on per-coordinate directions (vis-only) using the window's T
    crb = np.concatenate([SIGMA / np.sqrt(np.maximum(r["diag_v"] * r["T"], 1e-12)) for r in rows])
    print(f"CRB std (sigma {SIGMA}) per hidden coordinate, VIS-ONLY: median {np.median(crb):.2f} spacings; "
          f"share > 1 spacing {np.mean(crb > 1):.2f}; share > 0.5 {np.mean(crb > 0.5):.2f}")
    for k in ("transl_x", "transl_y", "transl_z", "rot_z"):
        v = np.array([r["rq"][k] for r in rows]); va = np.array([r["rqa"][k] for r in rows])
        print(f"collective {k:9s} v^T W v / T: VIS-ONLY median {np.median(v):.4f} (p10 {np.percentile(v,10):.4f}, "
              f"p90 {np.percentile(v,90):.4f}); ALL median {np.median(va):.4f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 20, int(a[1]) if len(a) > 1 else 20, float(a[2]) if len(a) > 2 else 0.05)
