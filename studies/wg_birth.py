"""Learned birth detector for whole-garment tracking (14 Dec 2026; follow-up of report section 13.8).

The hand-made birth rule (studies/wg_fp.py rule A) starts only ~19% of late trackers on the right cloth. Here a small
classifier decides, per hidden-at-t0 particle and frame, whether that particle is visible now at its predicted pixel.
Inputs are causal and truth-free (same as rule A): the base filter's LBS whole-garment estimate, the perfect depth
image, and today's tracker output for the t0 set.

Features per (particle, frame):
  dz        estimated depth minus depth-map depth at the predicted pixel (spacings)
  own       distance from the surface point there to the nearest tracker-visible observation
  dens      number of tracker-visible observations within 1.5 sp of that surface point
  nb_vis    share of the particle's 6 rest-neighbours that are t0-tracked and tracker-visible now
  nb_hid    share that are t0-tracked and tracker-hidden now
  nb_trk    share that are t0-tracked
  rough     depth range in a 7x7 window around the pixel (spacings; fold edges)
  gap       3-D distance between the estimate and the surface point
  move      displacement of the estimate since t0
  tfrac     frame / video length
Label: truly visible at that frame AND the surface point within 1 spacing of the particle's true position.
Training: official_train videos with base filter estimates (studies/results/e2_estimates/official_train).
Birth: p > THR on PERSIST = 2 consecutive frames. THR pre-set candidates 0.3 / 0.5 / 0.7 (arms WGFPL3/5/7), chosen
by val whole-garment score; the chosen one is opened ONCE on the official test.

Usage: python -I studies/wg_birth.py build <split>     (features -> studies/results/wg_birth/<split>.npz; resumes)
       python -I studies/wg_birth.py train             (-> studies/results/wg_birth/model.pkl, val AUC printed)
"""
import os, pickle, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
OUT = os.path.join(ROOT, "studies", "results", "wg_birth")
MODEL = os.path.join(OUT, "model.pkl")
FEATS = ("dz", "own", "dens", "nb_vis", "nb_hid", "nb_trk", "rough", "gap", "move", "tfrac")
PERSIST = 2


def frame_features(k, C, C0, t0_vis, nbr, depth_k, OP, OV, size, T):
    """Features (Q, F) at stored frame k, plus mask of usable rows and the predicted pixels."""
    from step2_render import FOCAL
    import step2_trackers as S2
    from scipy.spatial import cKDTree
    f = FOCAL * size / 512; Q = len(C)
    uv = f * C[:, :2] / C[:, 2:3] + size / 2
    u = np.round(uv).astype(int); ok = (u >= 0).all(1) & (u < size).all(1) & (C[:, 2] > 0)
    d = np.full(Q, np.inf); d[ok] = depth_k[u[ok, 1], u[ok, 0]]
    ok &= np.isfinite(d)
    S = S2.backproject(uv, depth_k, size)
    ob = OP[k][OV[k]] if k < len(OP) else np.zeros((0, 3)); ob = ob[np.isfinite(ob).all(1)]
    Sq = np.nan_to_num(S, nan=1e6)
    if len(ob):
        tr = cKDTree(ob); own = tr.query(Sq)[0]; dens = np.array([len(x) for x in tr.query_ball_point(Sq, 1.5)])
    else:
        own = np.full(Q, 99.); dens = np.zeros(Q)
    vis_now = np.zeros(Q, bool); vis_now[np.flatnonzero(t0_vis)] = OV[k] if k < len(OV) else False
    nb_trk = t0_vis[nbr].mean(1); nb_vis = (t0_vis[nbr] & vis_now[nbr]).mean(1); nb_hid = nb_trk - nb_vis
    rough = np.full(Q, 99.)
    D = np.where(np.isfinite(depth_k), depth_k, np.nan)
    for i in np.flatnonzero(ok):
        w = D[max(u[i, 1] - 3, 0):u[i, 1] + 4, max(u[i, 0] - 3, 0):u[i, 0] + 4]
        rough[i] = np.nanmax(w) - np.nanmin(w) if np.isfinite(w).any() else 99.
    X = np.stack([C[:, 2] - d, np.minimum(own, 99.), dens, nb_vis, nb_hid, nb_trk, np.minimum(rough, 99.),
                  np.linalg.norm(C - np.nan_to_num(S, nan=1e3), axis=1).clip(max=99.),
                  np.linalg.norm(C - C0, axis=1), np.full(Q, k / max(T - 1, 1))], 1)
    X[~np.isfinite(X)] = 99.
    return X, ok, uv, S


def video_setup(name, split):
    import wg_fp as WF
    est, _ = WF.lbs_track(name, split)
    C0 = est[min(est)]
    from scipy.spatial import cKDTree
    nbr = cKDTree(C0).query(C0, 7)[1][:, 1:]
    return est, C0, nbr, WF.base_obs(name)


def cmd_build(split):
    import e2_completion as E2
    from step2_render import render_video
    os.makedirs(os.path.join(OUT, split), exist_ok=True)
    names = sorted(os.path.basename(f)[:-4] for f in os.listdir(os.path.join(E2.EST, split)))
    print(f"build {split}: {len(names)} videos", flush=True)
    for n, name in enumerate(names):
        fn = os.path.join(OUT, split, f"{name}.npz")
        if os.path.exists(fn):
            continue
        t1 = time.time()
        gt = render_video(name, "pattern"); st, size = gt["stored"], gt["rgb"].shape[1]
        est, C0, nbr, (OP, OV) = video_setup(name, split)
        t0v = gt["vis"][0]; late = np.flatnonzero(~t0v); T = len(st)
        Xs, Ys, Ks, Is = [], [], [], []
        for k in sorted(est):
            if k == 0 or k >= T:
                continue
            X, ok, uv, S = frame_features(k, est[k], C0, t0v, nbr, gt["depth"][st[k]], OP, OV, size, T)
            ids = late[ok[late]]
            y = gt["vis"][k, ids] & (np.linalg.norm(np.nan_to_num(S[ids], nan=1e3) - gt["X"][k, ids], axis=1) < 1.0)
            Xs.append(X[ids]); Ys.append(y); Ks.append(np.full(len(ids), k)); Is.append(ids)
        np.savez_compressed(fn, X=np.concatenate(Xs).astype(np.float32), y=np.concatenate(Ys), k=np.concatenate(Ks), i=np.concatenate(Is))
        print(f"{n+1}/{len(names)} {name}: rows {sum(len(y) for y in Ys)}, positives {int(sum(y.sum() for y in Ys))} ({time.time()-t1:.0f}s)", flush=True)
        del gt


def load(split):
    d = os.path.join(OUT, split); fs = sorted(os.listdir(d))
    Z = [np.load(os.path.join(d, f)) for f in fs]
    return np.concatenate([z["X"] for z in Z]), np.concatenate([z["y"] for z in Z])


class Net:
    """Small MLP birth classifier (torch; scikit-learn is not installed). predict_proba like sklearn."""
    def __init__(self, mu, sd, state):
        self.mu, self.sd, self.state = mu, sd, state; self.m = None

    def _build(self):
        import torch.nn as nn
        F = len(self.mu)
        m = nn.Sequential(nn.Linear(F, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
        return m

    def predict_proba(self, X):
        import torch
        if self.m is None:
            self.m = self._build(); self.m.load_state_dict(self.state); self.m.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.m(torch.from_numpy(((X - self.mu) / self.sd).astype(np.float32)))).numpy()[:, 0]
        return np.stack([1 - p, p], 1)


def auc(y, p):
    o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cmd_train(epochs=8, seed=0):
    import torch, torch.nn as nn
    X, y = load("official_train"); Xv, yv = load("official_val20")
    print(f"train rows {len(y)} (positives {y.mean():.1%}), val rows {len(yv)} (positives {yv.mean():.1%})", flush=True)
    X = np.minimum(X, 20.); Xv = np.minimum(Xv, 20.)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net(mu, sd, None); m = net._build(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    Xt = torch.from_numpy(((X - mu) / sd).astype(np.float32)); yt = torch.from_numpy(y.astype(np.float32))
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(int(epochs)):
        perm = torch.from_numpy(rng.permutation(len(y)))
        for b in range(0, len(y), 2048):
            idx = perm[b:b + 2048]
            loss = lossf(m(Xt[idx])[:, 0], yt[idx]); opt.zero_grad(); loss.backward(); opt.step()
        net.state = m.state_dict(); net.m = None
        p = net.predict_proba(Xv)[:, 1]
        print(f"  epoch {ep+1}: loss {loss.item():.4f}, val AUC {auc(yv, p):.3f}", flush=True)
    for thr in (0.3, 0.5, 0.7):
        s_ = p > thr
        print(f"  thr {thr}: flagged {s_.mean():.1%} of rows, precision {yv[s_].mean() if s_.any() else 0:.2f}, recall {s_[yv].mean():.2f}")
    pickle.dump(dict(mu=mu, sd=sd, state={k: v.cpu() for k, v in m.state_dict().items()}), open(MODEL, "wb"))


_M = None


def births_learned(est, t0_vis, depth, stored, size, thr, obs, persist=PERSIST):
    """Same contract as wg_fp.births: kb (225,) stored birth frame (-1 none), uv (225,2)."""
    global _M
    if _M is None:
        d = pickle.load(open(MODEL, "rb")); _M = Net(d["mu"], d["sd"], d["state"])
    OP, OV = obs; C0 = est[min(est)]
    from scipy.spatial import cKDTree
    nbr = cKDTree(C0).query(C0, 7)[1][:, 1:]
    Q = len(t0_vis); kb = np.full(Q, -1); uvb = np.full((Q, 2), np.nan); run = np.zeros(Q, int); kb[t0_vis] = 0
    T = len(stored)
    for k in sorted(est):
        if k == 0 or k >= T:
            continue
        X, ok, uv, _ = frame_features(k, est[k], C0, t0_vis, nbr, depth[stored[k]], OP, OV, size, T)
        p = np.zeros(Q); c = ok & ~t0_vis
        if c.any():
            p[c] = _M.predict_proba(np.minimum(X[c], 20.))[:, 1]
        run = np.where(p > thr, run + 1, 0)
        new = (kb < 0) & (run >= persist)
        kb[new] = k; uvb[new] = uv[new]
    return kb, uvb


if __name__ == "__main__":
    {"build": cmd_build, "train": cmd_train}[sys.argv[1]](*sys.argv[2:])
