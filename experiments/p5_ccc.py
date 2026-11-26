"""P5: Does CCC give better structure than simple graphs on FOLDED cloth?

(a) edge quality on VISIBLE points (what a camera sees), parameter sweeps, matched recall,
    camera tilt 0/30/60 deg (CCC assumes the optical axis ~ surface normal).
(b) Hu et al.'s motion-based non-manifold detection (thesis Eq. 4.17, gap criterion on
    neighbour displacement differences) applied to a kNN graph: can it remove the false
    cross-layer edges without CCC?
(c) downstream: Hu-style EKF (WRM transition on EGD, gripper control, visible-node
    observations) started from a FOLDED state; nodes = particles visible at the start;
    graph built from their noisy positions; compare graphs on hidden-node estimation.
Definitions: true neighbour = grid Chebyshev hop 1; false (cross-layer) edge = hop >= 3.

Usage: python -I p5_ccc.py <sim_dir> <results_dir> [a|b|c ...]
"""
import json, os, sys, time
import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy import sparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cloth_sim as cs
from ccc import ccc_edges, knn_edges, radius_edges
from hu_ekf import wrm_matrix

HOPS = cs.HOPS
NOISE = 0.1


def load(sim_dir, split):
    d = np.load(os.path.join(sim_dir, split + ".npz"))
    return {k: d[k] for k in d.files}


def tilt(X, deg):
    """Rotate the scene about the x-axis through the table centre (camera tilt)."""
    if deg == 0: return X
    a = np.deg2rad(deg); c0 = np.array([0, 0, cs.Z_TABLE])
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return (X - c0) @ R.T + c0


def graph_families():
    f = {}
    for k in (3, 4, 5, 6, 8): f[f"knn k={k}"] = ("kNN", lambda P, k=k: knn_edges(P, k))
    for r in (1.1, 1.25, 1.45, 1.6): f[f"radius {r}"] = ("radius", lambda P, r=r: radius_edges(P, r))
    for r in (0.6, 0.7, 0.8):
        for h in (0.3, 0.5, 0.7, 1.0):
            f[f"CCC r={r} h={h}"] = ("CCC", lambda P, r=r, h=h: ccc_edges(P, r, h))
    return f


def edge_quality(E, ids):
    """E: local edges over node ids. returns (#true-neighbour edges found, #false edges)."""
    if len(E) == 0: return 0, 0
    h = HOPS[ids[E[:, 0]], ids[E[:, 1]]]
    return int((h == 1).sum()), int((h >= 3).sum())


# ------------------------------------------------------------------------------------ (a)
def part_a(test, rd):
    fams = graph_families(); rng = np.random.default_rng(0)
    out = {}
    for deg in (0, 30, 60):
        tot = {k: np.zeros(3) for k in fams}; n_true = 0; n_frames = 0
        for e in range(len(test["X"])):
            for t in range(0, test["length"][e], 5):
                Xt = tilt(test["X"][e, t].astype(np.float64), deg)
                vis = cs.visibility(Xt, None)
                ids = np.flatnonzero(vis)
                if len(ids) < 10: continue
                P = Xt[ids] + NOISE * rng.standard_normal((len(ids), 3))
                hv = HOPS[np.ix_(ids, ids)]; n_true += int((np.triu(hv == 1, 1)).sum()); n_frames += 1
                for name, (fam, fn) in fams.items():
                    E = fn(P); tp, fp = edge_quality(E, ids)
                    tot[name] += (tp, fp, len(E))
        res = {k: dict(family=fams[k][0], recall=v[0] / n_true, false_per_frame=v[1] / n_frames,
                       edges_per_frame=v[2] / n_frames) for k, v in tot.items()}
        out[str(deg)] = res
        print(f"\n--- camera tilt {deg} deg  ({n_frames} frames, visible points only) ---")
        for target in (0.80, 0.90, 0.95):
            print(f"  recall >= {target:.2f}: ", end="")
            for fam in ("kNN", "radius", "CCC"):
                ok = [(v["false_per_frame"], k, v["recall"]) for k, v in res.items() if v["family"] == fam and v["recall"] >= target]
                if ok:
                    fp, k, rc = min(ok); print(f"{fam}: {fp:6.2f} false/frame [{k}, rec {rc:.2f}]   ", end="")
                else:
                    print(f"{fam}: (none reaches)   ", end="")
            print()
    json.dump(out, open(os.path.join(rd, "p5a_edges.json"), "w"), indent=1)


# ------------------------------------------------------------------------------------ (b)
def hu_nm_detect(P, U, eps, a1):
    """Hu et al. Eq. 4.17 (Euclidean-difference variant A1): node flagged if the largest gap
    between consecutive sorted ||U(x)-U(y)|| over y within eps of x is >= a1."""
    from scipy.spatial import cKDTree
    t = cKDTree(P); flagged = np.zeros(len(P), bool)
    for i, nb in enumerate(t.query_ball_point(P, eps)):
        nb = [j for j in nb if j != i]
        if len(nb) < 2: continue
        a = np.sort(np.linalg.norm(U[nb] - U[i], axis=1))
        a = np.concatenate([[0.0], a])
        flagged[i] = np.diff(a).max() >= a1
    return flagged


def part_b(test, rd, lag=3):
    rng = np.random.default_rng(1)
    rows = []
    for a1 in (0.3, 0.5, 0.8, 1.2):
        tp0 = fp0 = tp1 = fp1 = tpe = fpe = 0
        for e in range(len(test["X"])):
            L = test["length"][e]
            for t in range(lag, L, 3):
                if test["held"][e, t] < 0: continue                 # only while the cloth is moving
                vis = test["vis"][e, t] & test["vis"][e, t - lag]
                ids = np.flatnonzero(vis)
                if len(ids) < 10: continue
                P = test["X"][e, t, ids] + NOISE * rng.standard_normal((len(ids), 3))
                Pp = test["X"][e, t - lag, ids] + NOISE * rng.standard_normal((len(ids), 3))
                U = P - Pp
                E = knn_edges(P, 6)
                tp, fp = edge_quality(E, ids); tp0 += tp; fp0 += fp
                fl = hu_nm_detect(P, U, 1.6, a1)
                keep = ~(fl[E[:, 0]] | fl[E[:, 1]])                  # remove simplices at flagged nodes
                tp, fp = edge_quality(E[keep], ids); tp1 += tp; fp1 += fp
                # edge-level variant: drop edge if its endpoints' displacements differ by >= a1
                ke = np.linalg.norm(U[E[:, 0]] - U[E[:, 1]], axis=1) < a1
                tp, fp = edge_quality(E[ke], ids); tpe += tp; fpe += fp
        r = dict(a1=a1, true_kept_node=tp1 / max(tp0, 1), false_kept_node=fp1 / max(fp0, 1),
                 true_kept_edge=tpe / max(tp0, 1), false_kept_edge=fpe / max(fp0, 1), false_total=fp0)
        rows.append(r)
        print(f"  a1={a1}: Hu node-level -> keeps {r['true_kept_node']:.2f} of true, {r['false_kept_node']:.2f} of false edges | "
              f"edge-level -> keeps {r['true_kept_edge']:.2f} true, {r['false_kept_edge']:.2f} false  (false edges before: {fp0})", flush=True)
    json.dump(rows, open(os.path.join(rd, "p5b_nm.json"), "w"), indent=1)


# ------------------------------------------------------------------------------------ (c)
def egd(P, E):
    if E is None: return np.linalg.norm(P[:, None] - P[None], axis=-1)
    w = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
    G = sparse.coo_matrix((w, (E[:, 0], E[:, 1])), shape=(len(P), len(P))).tocsr()
    return dijkstra(G, directed=False)


def run_c(ep, graph_fn, cfg, rng):
    """Hu-style EKF on one 2-action episode, starting at the end of the first action."""
    X, V, GR, H, L = ep
    held_on = np.flatnonzero(H[:L] >= 0)
    # start = first frame after the first action's release
    starts = np.flatnonzero((H[:L - 1] >= 0) & (H[1:L] < 0))
    if len(starts) < 2: return None
    t0 = starts[0] + 1
    nodes = np.flatnonzero(V[t0])
    Q = len(nodes); r, q, R = cfg["r"], cfg["q"], cfg["R"]
    Z = X[:L, nodes].astype(np.float64) + r * rng.standard_normal((L, Q, 3))
    E = graph_fn(Z[t0]) if graph_fn is not None else None
    D = egd(Z[t0], E)
    Xs = np.vstack([Z[t0], np.zeros((Q, 3))]); P = np.block([[r ** 2 * np.eye(Q), np.zeros((Q, Q))],
                                                             [np.zeros((Q, Q)), (3 * q) ** 2 * np.eye(Q)]])
    near = None
    out = {"err_hidden": [], "haus_hidden": [], "nees_hidden": [], "cover95": [], "err_vis": []}
    for t in range(t0 + 1, L):
        vis_prev = V[t - 1, nodes]
        vidx = np.flatnonzero(vis_prev)
        pos = Xs[:Q]
        grasp = H[t - 1] >= 0 and H[t] >= 0
        if grasp:
            g0, g1 = GR[t - 1].astype(np.float64), GR[t].astype(np.float64)
            if near is None or H[t - 2] < 0:
                near = int(np.argmin(np.linalg.norm(pos - g0, axis=1)))
            Dg = np.linalg.norm(g0 - pos[near]) + D[near]                    # App. C.1
            Daug = np.vstack([D, Dg[None]]); Daug = np.hstack([Daug, np.append(Dg, 0)[:, None]])
            Paug = np.vstack([pos, g0[None]])
            src = np.append(vidx, Q)
            Psi = wrm_matrix_any(Paug, src, Daug, R)[:Q]
            A = np.zeros((Q, Q)); A[:, vidx] = Psi[:, :len(vidx)]
            Bg = Psi[:, -1:] @ (g1 - g0)[None]
        else:
            near = None
            Psi = wrm_matrix_any(pos, vidx, D, R)
            A = np.zeros((Q, Q)); A[:, vidx] = Psi
            Bg = np.zeros((Q, 3))
        I = np.eye(Q); F = np.block([[I, A], [np.zeros((Q, Q)), A]])
        kap = np.where(vis_prev, 1.0, cfg["kappa"]); Dq = np.diag(kap) * q ** 2
        Xs = F @ Xs + np.vstack([Bg, Bg]); P = F @ P @ F.T + np.block([[Dq, Dq], [Dq, Dq]])
        vis = V[t, nodes]; idx = np.flatnonzero(vis)
        if len(idx):
            HP = P[idx]; S = HP[:, idx] + r ** 2 * np.eye(len(idx)); K = np.linalg.solve(S, HP).T
            Xs = Xs + K @ (Z[t, idx] - Xs[idx]); P = P - K @ HP; P = 0.5 * (P + P.T)
        e = np.linalg.norm(Xs[:Q] - X[t, nodes], axis=1)
        if vis.any(): out["err_vis"].append(e[vis].mean())
        hid = np.flatnonzero(~vis)
        if len(hid):
            var = np.diag(P)[hid]; nees = e[hid] ** 2 / var
            out["err_hidden"].append(e[hid].mean()); out["haus_hidden"].append(e[hid].max())
            out["nees_hidden"].append(nees.mean() / 3); out["cover95"].append((nees <= 7.815).mean())
    return out


def wrm_matrix_any(Pall, src, D, R):
    """wrm_matrix for an arbitrary number of nodes (hu_ekf's version assumes N=225 targets)."""
    import hu_ekf
    old = hu_ekf.N; hu_ekf.N = len(Pall)
    try:
        return wrm_matrix(Pall, src, D, R)
    finally:
        hu_ekf.N = old


def episodes(d):
    for e in range(len(d["X"])):
        L = d["length"][e]
        yield (d["X"][e], d["vis"][e], d["grip"][e], d["held"][e], L)


def part_c(val, test, rd):
    mesh_local = lambda ids: None
    graphs = {
        "no graph (Euclidean)": None,
        "kNN k=6": lambda P: knn_edges(P, 6),
        "radius 1.45": lambda P: radius_edges(P, 1.45),
        "CCC r=0.8 h=1.0": lambda P: ccc_edges(P, 0.8, 1.0),
        "CCC r=0.8 h=0.5": lambda P: ccc_edges(P, 0.8, 0.5),
    }
    agg = lambda outs, k: float(np.mean([np.mean(o[k]) for o in outs if o and len(o[k])]))
    results = {}
    for name, fn in graphs.items():
        # tune q, R on val
        best = None
        for q in (0.03, 0.06, 0.12):
            for R in (2.0, 3.5, 5.0):
                cfg = dict(r=NOISE, q=q, R=R, kappa=0.5); outs = []
                rng = np.random.default_rng(0)
                for ep in list(episodes(val))[:40]:
                    outs.append(run_c(ep, fn, cfg, rng))
                s = agg(outs, "err_hidden")
                if best is None or s < best[0]: best = (s, cfg)
        cfg = best[1]; rng = np.random.default_rng(1); outs = []
        t0 = time.time()
        for ep in episodes(test):
            outs.append(run_c(ep, fn, cfg, rng))
        n = sum(o is not None for o in outs)
        results[name] = dict(cfg=cfg, n_episodes=n, **{k: agg(outs, k) for k in
                             ("err_hidden", "haus_hidden", "err_vis", "nees_hidden", "cover95")})
        print(f"  {name:22s} q={cfg['q']} R={cfg['R']}  " +
              " ".join(f"{k}={results[name][k]:.3f}" for k in ("err_hidden", "haus_hidden", "err_vis", "nees_hidden", "cover95")) +
              f"  ({n} eps, {time.time()-t0:.0f}s)", flush=True)
        json.dump(results, open(os.path.join(rd, "p5c_ekf.json"), "w"), indent=1)


if __name__ == "__main__":
    sd, rd = sys.argv[1], sys.argv[2]; os.makedirs(rd, exist_ok=True)
    parts = sys.argv[3:] or ["a", "b", "c"]
    test = load(sd, "test")
    if "a" in parts: print("=== (a) edge quality ==="); part_a(test, rd)
    if "b" in parts: print("\n=== (b) Hu motion-based false-edge detection on kNN k=6 ==="); part_b(test, rd)
    if "c" in parts:
        print("\n=== (c) Hu-style EKF from a folded start ===")
        part_c(load(sd, "val"), test, rd)
