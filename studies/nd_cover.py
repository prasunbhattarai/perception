"""New-directions diagnostic N1 (3 Dec 2026), ground truth only, dev 70 T-shirts.

Hypothesis (physics: friction between stacked fabric layers): a buried particle is carried by the layer lying ON TOP
of it in space (an Eulerian / across-layer neighbour), not by its neighbours along the cloth. Earlier diagnostics only
tested along-the-cloth (geodesic) anchors (ARAP/Kabsch, tethers, twins) and found a visible anchor for only 4% of
hidden particle-frames. Spatial neighbours from the covering layer exist almost always.

Predictors, open loop from the last frame s where particle i was visible (TRUE positions, so this is an upper bound
on what the idea can deliver; noise variant included):
  hold      x_i(s)
  cov_trk   chain per-step motion transfer: at each step u, take the k nearest visible TRACKED particles (visible at
            u-1 and u) to the current estimate in 3-D at u-1, fit a rigid motion (Kabsch, k>=3) and apply it.
  cov_any   same, but any visible particle of the garment (incl. back panel / newly revealed, untracked surface) --
            simulates tracking new surface as it appears.
  cov_any_above  as cov_any but only visible particles ABOVE the estimate (z larger): the covering layer.
  geo_trk   same, k nearest visible tracked particles in GEODESIC distance (the along-the-cloth anchor, reference).
  *_n       same with observation noise 0.2 spacings on the visible positions (sceptical-filter r_obs).

Also: per-step slip = |dx_i - dx_cover| for hidden i vs the single nearest visible particle above it (truth), and
the share of hidden particle-frames that have any visible particle within 1.5 spacings above them.

Filter reference (research_diag, real tracker, VR-mid, mean over hidden particle-frames): 0.84 overall;
by frames hidden 1-2/3-5/6-10/11-20/21-40/41+: 0.50/0.64/0.76/0.88/1.17/1.64.

PREDICTION (written before the run): cov_trk ~0.9-1.3 (no better than the filter); cov_any ~0.6-0.9;
slip median ~0.15-0.3 spacings/frame vs own motion ~0.3. GO RULE: a cov_* predictor (noise version) <= 0.65 mean
on VR-mid (>= 20% below the filter's 0.84) -> build it into the filter as a forecast/pseudo-observation.
BUG FIX (3 Dec, after the first full run): "above" originally used larger z, but positions are in camera frame
(z = 30 - height), so the first run's cov_above and slip rows were the layer BELOW. Fixed; other rows unchanged.
Usage: python -I studies/nd_cover.py [episodes]
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
import numpy as np
from perception.data import vr

BINS = [(1, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, 10_000)]
K = 4


def kabsch_apply(P0, P1, x):
    """rigid fit P0->P1 (n,3), apply to x (3,). n<3: translation only."""
    if len(P0) < 3:
        return x + (P1 - P0).mean(0)
    c0, c1 = P0.mean(0), P1.mean(0)
    H = (P0 - c0).T @ (P1 - c1)
    U, S, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R @ (x - c0) + c1


def run_ep(X, V, nodes, G, t0, L, sp, rng):
    """returns rows: (since, hold, cov_trk, cov_any, cov_above, geo_trk, cov_trk_n, cov_any_n, cov_above_n) in spacings"""
    N = X.shape[1]
    trk = np.zeros(N, bool); trk[nodes] = True
    noise = 0.2 * sp * rng.standard_normal(X.shape)
    Xn = X + noise
    rows, slips = [], []
    names = ["cov_trk", "cov_any", "cov_above", "geo_trk", "cov_trk_n", "cov_any_n", "cov_above_n"]
    est = {}            # i -> dict name -> current estimate
    last = {}
    for i in nodes:
        last[i] = t0
    for t in range(t0 + 1, L):
        both = V[t - 1] & V[t]
        for i in nodes:
            if V[t, i]:
                last[i] = t; est.pop(i, None); continue
            s = last[i]
            if i not in est:
                est[i] = {n: X[s, i].copy() if not n.endswith("_n") else Xn[s, i].copy() for n in names}
            for n in names:
                Xs = Xn if n.endswith("_n") else X
                x = est[i][n]
                if n.startswith("cov_trk"):
                    cand = np.flatnonzero(both & trk)
                elif n.startswith("geo"):
                    cand = np.flatnonzero(both & trk)
                else:
                    cand = np.flatnonzero(both)
                cand = cand[cand != i]
                if n.startswith("cov_above"):
                    cand = cand[Xs[t - 1, cand, 2] < x[2]]   # camera z = 30 - height: above = smaller z
                if len(cand) == 0:
                    continue                      # no anchor: hold
                if n.startswith("geo"):
                    dd = G[i, cand]
                else:
                    dd = np.linalg.norm(Xs[t - 1, cand] - x, axis=1)
                sel = cand[np.argsort(dd)[:K]]
                est[i][n] = kabsch_apply(Xs[t - 1, sel], Xs[t, sel], x)
            tr = X[t, i]
            rows.append([t - s, np.linalg.norm(X[s, i] - tr) / sp] + [np.linalg.norm(est[i][n] - tr) / sp for n in names])
            # slip vs nearest visible particle above (truth), for steps where i hidden at t-1 and t
            if not V[t - 1, i]:
                c = np.flatnonzero(both); c = c[X[t - 1, c, 2] < X[t - 1, i, 2]]   # above = smaller camera z
                if len(c):
                    dxy = np.linalg.norm(X[t - 1, c, :2] - X[t - 1, i, :2], axis=1)
                    j = c[dxy.argmin()]
                    gap = np.linalg.norm(X[t - 1, j] - X[t - 1, i]) / sp
                    own = np.linalg.norm(X[t, i] - X[t - 1, i]) / sp
                    rel = np.linalg.norm((X[t, i] - X[t - 1, i]) - (X[t, j] - X[t - 1, j])) / sp
                    slips.append((gap, own, rel, G[i, j] / sp))
    return rows, slips


def main(n):
    d = vr.load(os.environ.get("ND_SPLIT", "dev"))
    rng = np.random.default_rng(0)
    out = {}
    cols = ["since", "hold", "cov_trk", "cov_any", "cov_above", "geo_trk", "cov_trk_n", "cov_any_n", "cov_above_n"]
    for prot, f0 in (("vr_mid", 0.4), ("vr_start", 0.0)):
        allrows, allslips = [], []
        per_ep = []
        for e in range(min(n, len(d["X"]))):
            X = d["X"][e].astype(np.float64); V = d["vis"][e].astype(bool); L = int(d["length"][e])
            sp = 1.0; t0 = int(f0 * L)
            nodes = np.flatnonzero(V[t0])
            if len(nodes) < 10 or L - t0 < 6:
                continue
            G = d["geo"][e].astype(np.float64); G = np.where(np.isfinite(G), G, np.nanmax(G[np.isfinite(G)]))
            rows, slips = run_ep(X[:L], V[:L], nodes, G, t0, L, sp, rng)
            if rows:
                R = np.array(rows); allrows.append(R); per_ep.append(np.median(R[:, 1:], 0))
            allslips += slips
        R = np.concatenate(allrows); S = np.array(allslips); P = np.array(per_ep)
        res = dict(hidden_particle_frames=int(len(R)), episodes=int(len(P)),
                   mean={c: float(R[:, k].mean()) for k, c in enumerate(cols) if k},
                   median_of_episode_medians={c: float(np.median(P[:, k - 1])) for k, c in enumerate(cols) if k},
                   by_since={})
        for a, b in BINS:
            m = (R[:, 0] >= a) & (R[:, 0] <= b)
            res["by_since"][f"{a}-{b}"] = dict(share=float(m.mean()), **{c: float(R[m, k].mean()) for k, c in enumerate(cols) if k})
        if len(S):
            res["slip"] = dict(n=int(len(S)), gap_to_cover_pct=np.percentile(S[:, 0], [10, 50, 90]).tolist(),
                               own_step_pct=np.percentile(S[:, 1], [10, 50, 90]).tolist(),
                               rel_step_pct=np.percentile(S[:, 2], [10, 50, 90]).tolist(),
                               rel_over_own_median=float(np.median(S[:, 2] / np.maximum(S[:, 1], 1e-6))),
                               cover_within_1p5=float((S[:, 0] < 1.5).mean()),
                               cover_geodesic_far_share=float((S[:, 3] > 3).mean()))
        out[prot] = res
        print(prot, json.dumps(res, indent=1), flush=True)
    os.makedirs(os.path.join(ROOT, "studies", "results"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "studies", "results", "nd_cover" + ("" if os.environ.get("ND_SPLIT", "dev") == "dev" else "_" + os.environ["ND_SPLIT"]) + ".json"), "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10_000)
