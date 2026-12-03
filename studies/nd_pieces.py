"""New-directions diagnostic N2 (3 Dec 2026), ground truth only, dev 70 T-shirts, VR-mid and VR start.

Question: how low-dimensional is cloth motion, and does each hidden particle share its per-step rigid motion with a
group of VISIBLE particles (anywhere on the garment, not only along-the-cloth neighbours)?

Method (per frame step t-1 -> t, all 225 particles, TRUE positions):
  greedy RANSAC cover of the displacement field by rigid motions: hypotheses = Kabsch fits on a seed particle and its
  5 nearest particles in 3-D at t-1 (300 seeds); inlier if residual < tau; take the hypothesis with most uncovered
  inliers, repeat until 95% of particles are covered or no hypothesis adds >= 4 particles.
Reported:
  pieces      number of rigid pieces needed to cover 95% (motion degrees of freedom ~ 6 x pieces vs 675 raw)
  anchored    share of HIDDEN tracked-node particle-frames whose piece contains >= 3 VISIBLE tracked nodes
  anchored_mv same, restricted to hidden particles that moved > 0.2 spacings in that step
  geo_far     among anchored_mv, share whose visible piece members are all > 3 spacings away along the cloth
              (i.e. invisible to the earlier local-patch analysis)
Tolerances tau = 0.05 and 0.10 spacings (per-step motion median ~0.3 for moving particles).

PREDICTION (written before the run): pieces 3-8; anchored_mv 40-70%; geo_far 20-50%.
Interpretation rule: if anchored_mv >= 50%, the hidden state is mostly determined by WHICH visible group each hidden
particle moves with (a discrete assignment), and a segmentation-style formulation (hidden particle -> co-moving
visible group) is worth building; if < 25%, hidden motion carries information not present in visible motion.
Usage: python -I studies/nd_pieces.py [episodes]
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
import numpy as np
from perception.data import vr


def kabsch(P0, P1):
    c0, c1 = P0.mean(0), P1.mean(0)
    H = (P0 - c0).T @ (P1 - c1)
    U, S, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, c1 - R @ c0


def cover(A, B, tau, rng, nseed=300, k=6):
    N = len(A)
    d = np.linalg.norm(A[:, None] - A[None], axis=-1)
    nn = np.argsort(d, 1)[:, :k]
    seeds = rng.choice(N, size=min(nseed, N), replace=False)
    Rs, ts = [], []
    for s in seeds:
        R, t = kabsch(A[nn[s]], B[nn[s]]); Rs.append(R); ts.append(t)
    Rs = np.array(Rs); ts = np.array(ts)
    pred = np.einsum("hij,nj->hni", Rs, A) + ts[:, None]
    inl = np.linalg.norm(pred - B[None], axis=-1) < tau          # (h, N)
    label = np.full(N, -1)
    p = 0
    while (label >= 0).mean() < 0.95:
        gain = (inl & (label < 0)[None]).sum(1)
        h = gain.argmax()
        if gain[h] < 4:
            break
        label[inl[h] & (label < 0)] = p; p += 1
    return label, p


def main(n):
    d = vr.load(os.environ.get("ND_SPLIT", "dev")); rng = np.random.default_rng(0)
    out = {}
    for prot, f0 in (("vr_mid", 0.4), ("vr_start", 0.0)):
        for tau in (0.05, 0.10):
            pieces, anch, anch_mv, far, covered, anyv_mv = [], [], [], [], [], []
            for e in range(min(n, len(d["X"]))):
                X = d["X"][e].astype(np.float64); V = d["vis"][e].astype(bool); L = int(d["length"][e])
                t0 = int(f0 * L); nodes = np.flatnonzero(V[t0])
                if len(nodes) < 10 or L - t0 < 6:
                    continue
                G = d["geo"][e].astype(np.float64)
                trk = np.zeros(X.shape[1], bool); trk[nodes] = True
                for t in range(t0 + 1, L):
                    lab, p = cover(X[t - 1], X[t], tau, rng)
                    pieces.append(p); covered.append((lab >= 0).mean())
                    visn = trk & V[t] & V[t - 1]
                    step = np.linalg.norm(X[t] - X[t - 1], axis=1)
                    for i in nodes:
                        if V[t, i]:
                            continue
                        if lab[i] < 0:
                            a = False; members = np.zeros(0, int)
                        else:
                            members = np.flatnonzero((lab == lab[i]) & visn)
                            a = len(members) >= 3
                        anch.append(a)
                        if step[i] > 0.2:
                            anch_mv.append(a)
                            anyv_mv.append(lab[i] >= 0 and ((lab == lab[i]) & V[t] & V[t - 1]).sum() >= 3)
                            if a:
                                far.append(bool((G[i, members] > 3).all()))
            pieces = np.array(pieces)
            res = dict(steps=int(len(pieces)), pieces_pct=np.percentile(pieces, [10, 50, 90]).tolist(),
                       covered_mean=float(np.mean(covered)),
                       anchored=float(np.mean(anch)), anchored_moving=float(np.mean(anch_mv)), anchored_moving_any_visible=float(np.mean(anyv_mv)),
                       n_hidden=int(len(anch)), n_hidden_moving=int(len(anch_mv)),
                       geo_far_share_of_anchored_moving=float(np.mean(far)) if far else None)
            out[f"{prot}_tau{tau}"] = res
            print(prot, tau, json.dumps(res), flush=True)
    json.dump(out, open(os.path.join(ROOT, "studies", "results", "nd_pieces" + ("" if os.environ.get("ND_SPLIT", "dev") == "dev" else "_" + os.environ["ND_SPLIT"]) + ".json"), "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10_000)
