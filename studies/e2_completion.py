"""E2 (NEDO assessment, reports/NEDO assessment 2026-12-13.md section 10): whole-garment completion.
Turn the filter's per-frame estimate of the ~110 tracked particles into a FULL garment mesh (every VR mesh vertex,
including parts never seen) and score it like the published methods (whole surface, cm, A3/A5, moving frames).

Setting = the realistic one (technical record section 12): vision hand tracker v1 + hand-noise-trained models
(acc_A1offN + pfvr_officialN), v2 + gates, TAPNext++ + sceptical, START protocol (mid restarts from truth and is
not comparable with published numbers).

Completion arms (all start from the true full mesh at t0, which the system is given, like GarmentTracking GT-init):
  LBS    skinning: each tracked particle gets a local rotation (Kabsch over its 6 geodesic neighbours, t0 -> now);
         each mesh vertex = weighted sum over its 4 geodesically nearest tracked particles of R_i (v_t0 - p_i,t0) + mu_i,
         Gaussian weights, sigma = 1.5 spacings.
  PHYS   Newton VBD on the sewn full mesh (studies/garment_sim, contact as calibrated in E0), tracked-particle
         vertices pinned to the estimate (linear over the 5 sim frames per VR frame), everything else free physics.
  LBSR   LBS, then 2 sim frames of VBD relaxation with the tracked vertices pinned (physics as a post-process).

PRE-SET RULE (13 Dec 2026, before any run):
  dev = official_val20 (start). Score = moving-frame mean over all mesh vertices (cm).
  Physics is ADOPTED only if PHYS or LBSR beats LBS by >= 5% (per-video means, paired Wilcoxon p < 0.05) and at most
  2% of frames are > 50% worse than LBS. Otherwise LBS is the completion method.
  The chosen arm is then run ONCE on the official test (95 videos) to give the whole-surface number vs EPFL 2.36 cm.

Usage: python -I studies/e2_completion.py dump  <split>     (official_val20 | official_test)
       python -I studies/e2_completion.py complete <split> [arms]
       python -I studies/e2_completion.py verdict
       python -I studies/e2_completion.py test                (chosen arm, official test, once)
"""
import glob, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments")); sys.path.insert(0, ROOT)
VR = os.path.join(ROOT, "experiments", "vr")
EST = os.path.join(ROOT, "studies", "results", "e2_estimates")
OUT = os.path.join(ROOT, "studies", "results", "e2_completion.json")
HANDS = {"official_val20": os.path.join(ROOT, "studies", "results", "hands_est_official_val20"),
         "official_test": os.path.join(ROOT, "studies", "results", "hands_est"),
         "official_train": os.path.join(ROOT, "studies", "results", "hands_est_official_train")}
Z_TABLE, MOVE_THR, SIMF = 30.0, 0.02, 5
SIGMA, KNN, NB = 1.5, 4, 6


POINT_EST = "mean"      # reported point estimate per particle: "mean" | "median" (geometric median of the members)


def geo_median(ens, iters=20):
    """Per-particle geometric median of an ensemble (N, Q, 3) by Weiszfeld iterations."""
    m = ens.mean(0)
    for _ in range(iters):
        w = 1.0 / np.maximum(np.linalg.norm(ens - m, axis=-1), 1e-6)          # (N, Q)
        m = (w[..., None] * ens).sum(0) / w.sum(0)[:, None]
    return m


class HookDict(dict):
    """ep.meta that wraps the 'inspect' hook tracker_run installs, to record the ensemble every frame."""
    def __init__(self, base, rec):
        super().__init__(base); self._rec = rec

    def __setitem__(self, k, v):
        if k == "inspect":
            f = v
            def v(t, ens, *a, _f=f):
                est = geo_median(ens) if POINT_EST == "median" else ens.mean(0)
                self._rec.append((t, est.astype(np.float32), ens.var(0).sum(-1).astype(np.float32)))
                return _f(t, ens, *a)
        super().__setitem__(k, v)


def cmd_dump(split):
    import hidden_model as H, rev2_train as R2, hand_noise_train as HN, official_bench as OB
    from perception.data import vr
    from perception.data.episode import park
    out = os.path.join(EST, split); os.makedirs(out, exist_ok=True)
    R2.MODEL["A"] = HN.MOT; H.MODEL["A1offN"] = HN.HID
    z = np.load(os.path.join(VR, f"{split}.npz")); names = [str(n) for n in z["names"]]
    hd = HANDS[split]
    eps = [i for i, n in enumerate(names) if OB.has_replays(n) and os.path.exists(os.path.join(hd, f"{n}.npz"))
           and not os.path.exists(os.path.join(out, f"{n}.npz"))]
    print(f"dump {split}: {len(eps)} videos to run", flush=True)
    if not eps:
        return
    orig = vr.build; recs = {}

    def build(dd, e, protocol, rng):
        ep = orig(dd, e, protocol, rng)
        if ep is None:
            return None
        h = np.load(os.path.join(hd, f"{ep.name}.npz")); L = len(ep.gf)
        ep.g = park(np.where(h["gf"][:L, :, None], h["g"][:L], np.nan), None, dd["X"][e][0].astype(np.float64))[:L]
        ep.gf = h["gf"][:L].copy()
        rec = recs.setdefault(e, {"name": ep.name, "nodes": np.asarray(ep.meta["nodes"]), "t0": ep.t0, "frames": []})
        ep.meta = HookDict(ep.meta, rec["frames"])
        return ep
    vr.build = build
    try:
        H.PLUG_MODE = "resample"; H.GATE_MIN_OBS, H.GATE_GAP = 10, 1.0
        H.tracker_run("A1offN", 0.25, "vr_start", "TAPNext++ + sceptical", split, episodes=eps, name_extra="_e2dump")
    finally:
        vr.build = orig
    for e, r in recs.items():
        T = np.array([f[0] for f in r["frames"]]); M = np.stack([f[1] for f in r["frames"]]); S = np.stack([f[2] for f in r["frames"]])
        np.savez_compressed(os.path.join(out, f"{r['name']}.npz"), nodes=r["nodes"], t0=r["t0"], t=T, mean=M, var=S)
    print(f"dump {split}: saved {len(recs)}", flush=True)


# ------------------------------------------------------------------ geometry helpers
def welded_graph(V0, F):
    import mesh_weld as MW
    from scipy import sparse
    keep, inv = MW.weld_map(V0, F, MW.WELD_M); Fw = MW.welded_faces(F, inv); Vw = V0[keep]
    e = np.vstack([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]); w = np.linalg.norm(Vw[e[:, 0]] - Vw[e[:, 1]], axis=1)
    return sparse.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(Vw), len(Vw))).tocsr(), inv


def lbs_setup(V0, F, tv, s):
    """tv: mesh vertex ids of the tracked particles. Returns per-vertex (k nearest tracked, weights) and per-particle
    neighbour lists, all by geodesic distance on the sewn rest mesh."""
    from scipy.sparse.csgraph import dijkstra
    G, inv = welded_graph(V0, F)
    D = dijkstra(G, directed=False, indices=inv[tv])[:, inv]                  # (Q, Vn) metres
    D = np.where(np.isfinite(D), D, 1e3)
    knn = np.argsort(D, 0)[:KNN].T                                            # (Vn, k)
    dk = np.take_along_axis(D.T, knn, 1)
    w = np.exp(-(dk / (SIGMA * s)) ** 2) + 1e-12; w /= w.sum(1, keepdims=True)
    Dq = D[:, tv]; nb = np.argsort(Dq, 1)[:, :NB + 1]
    return knn, w, nb, D.min(0)


def kabsch(A, B):
    """Rotation R minimising |R A - B| for centred point sets (n,3)."""
    U, _, Vt = np.linalg.svd(A.T @ B)
    dd = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, dd]) @ U.T


def lbs(U0, P0, mu, knn, w, nb):
    R = np.empty((len(P0), 3, 3))
    for i in range(len(P0)):
        n = nb[i]; R[i] = kabsch(P0[n] - P0[n].mean(0), mu[n] - mu[n].mean(0))
    rel = U0[:, None] - P0[knn]                                               # (Vn, k, 3)
    moved = np.einsum("vkab,vkb->vka", R[knn], rel) + mu[knn]
    return (w[..., None] * moved).sum(1)


def frame_scores(Pred, Tru, near):
    e = np.linalg.norm(Pred - Tru, axis=1) * 100
    return float(e.mean()), float(e[near].mean()), float(e[~near].mean()) if (~near).any() else np.nan


# ------------------------------------------------------------------ completion
def complete_video(name, split, arms, sim_cache):
    import garment_sim as GS, e0_physics_forecast as E0
    from vrf_convert import fps
    z = np.load(os.path.join(EST, split, f"{name}.npz"))
    nodes, t0, T, M = z["nodes"], int(z["t0"]), z["t"], z["mean"].astype(np.float64)
    raw = np.load(E0.raw_file(name)); V = raw["verts"].astype(np.float64); F = raw["faces"].astype(np.int32)
    pidx = fps(V[0], 225); tv = pidx[nodes]
    from scipy.spatial import cKDTree
    s = np.median(cKDTree(V[0, pidx]).query(V[0, pidx], 2)[0][:, 1])
    y_tab = V[..., 1].min(); cx, cz = V[0, :, 0].mean(), V[0, :, 2].mean()
    to_unity = lambda C: np.stack([C[..., 0] * s + cx, (Z_TABLE - C[..., 2]) * s + y_tab, C[..., 1] * s + cz], -1)
    Xc = np.stack([(V[:, pidx, 0] - cx) / s, (V[:, pidx, 2] - cz) / s, Z_TABLE - (V[:, pidx, 1] - y_tab) / s], -1)
    knn, w, nb, dmin = lbs_setup(V[0], F, tv, s)
    near = dmin <= 1.0 * s
    U0, P0 = V[t0], V[t0][tv]
    order = np.argsort(T); T, M = T[order], M[order]
    keep = T > t0
    res = {a: [] for a in arms}; moving = []
    if "PHYS" in arms or "LBSR" in arms:
        E0.use_calib(GS)
        mx, mz = V[0, :, 0].mean(), V[0, :, 2].mean()
        to_sim = lambda U: np.stack([(U[..., 0] - mx) * 100, (U[..., 2] - mz) * 100, (U[..., 1] - y_tab) * 100 + E0.Z0], -1)
        from_sim = lambda P: np.stack([P[..., 0] / 100 + mx, (P[..., 2] - E0.Z0) / 100 + y_tab, P[..., 1] / 100 + mz], -1)
        sim = GS.GarmentSim(V[0], F)
    prev_mu = to_unity(M[np.flatnonzero(T == t0)[0]]) if (T == t0).any() else P0
    if "PHYS" in arms:
        sim.set_positions(to_sim(U0)); sim.grab(tv)
    for k in np.flatnonzero(keep):
        t = int(T[k]); mu = to_unity(M[k])
        moving.append(bool(np.linalg.norm(Xc[t] - Xc[t - 1], axis=1).mean() > MOVE_THR))
        L = lbs(U0, P0, mu, knn, w, nb) if ("LBS" in arms or "LBSR" in arms) else None
        if "LBS" in arms:
            res["LBS"].append(frame_scores(L, V[t], near))
        if "PHYS" in arms:
            a0, a1 = to_sim(prev_mu), to_sim(mu)
            for m in range(SIMF):
                P = sim.frame(a0 + (a1 - a0) * (m + 1) / SIMF)
            res["PHYS"].append(frame_scores(from_sim(P), V[t], near))
        if "LBSR" in arms:
            sim2 = sim_cache.setdefault(name, None)
            if sim2 is None:
                sim2 = GS.GarmentSim(V[0], F); sim2.grab(tv); sim_cache[name] = sim2
            sim2.set_positions(to_sim(L))
            a1 = to_sim(mu)
            for m in range(2):
                P2 = sim2.frame(a1)
            res["LBSR"].append(frame_scores(from_sim(P2), V[t], near))
        prev_mu = mu
    return {"name": name, "moving": moving, "near_share": float(near.mean()), "n_vertices": int(len(near)),
            "scores": {a: res[a] for a in arms}}


def cmd_complete(split, arms=("LBS", "PHYS", "LBSR")):
    out = os.path.join(ROOT, "studies", "results", "e2_completion", split); os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(EST, split, "*.npz")))
    for k, f in enumerate(files):
        name = os.path.basename(f)[:-4]; fn = os.path.join(out, f"{name}.json")
        old = json.load(open(fn)) if os.path.exists(fn) else None
        todo = [a for a in arms if old is None or a not in old["scores"]]
        if not todo:
            continue
        t = time.time()
        r = complete_video(name, split, todo, {})
        if old is not None:
            old["scores"].update(r["scores"]); r = old
        json.dump(r, open(fn, "w"))
        print(f"{k+1}/{len(files)} {name} " + " ".join(f"{a} {np.mean([x[0] for x in r['scores'][a]]):.2f}" for a in r["scores"])
              + f" cm ({time.time()-t:.0f}s)", flush=True)


def summarise(split):
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(ROOT, "studies", "results", "e2_completion", split, "*.json")))]
    arms = sorted(set.intersection(*[set(r["scores"]) for r in R]))
    out = {"n_videos": len(R), "arms": {}}
    for a in arms:
        allf = np.array([x for r in R for x, m in zip(r["scores"][a], r["moving"]) if m])
        out["arms"][a] = dict(mean_cm=float(allf[:, 0].mean()), a3=float((allf[:, 0] < 3).mean()), a5=float((allf[:, 0] < 5).mean()),
                              near_cm=float(allf[:, 1].mean()), far_cm=float(np.nanmean(allf[:, 2])),
                              per_video=[float(np.mean([x[0] for x, m in zip(r["scores"][a], r["moving"]) if m])) for r in R])
    return out, R


def cmd_verdict():
    from scipy.stats import wilcoxon
    S, R = summarise("official_val20")
    for a, v in S["arms"].items():
        print(f"{a:5s} whole-surface {v['mean_cm']:.2f} cm  A3 {v['a3']:.1%}  A5 {v['a5']:.1%}  | near tracked {v['near_cm']:.2f}  far {v['far_cm']:.2f}")
    L = np.array(S["arms"]["LBS"]["per_video"]); best, choice = None, "LBS"
    for a in ("PHYS", "LBSR"):
        if a not in S["arms"]:
            continue
        P = np.array(S["arms"][a]["per_video"]); ratio = P.mean() / L.mean(); p = float(wilcoxon(P, L).pvalue)
        fl = np.array([x[0] for r in R for x, m in zip(r["scores"]["LBS"], r["moving"]) if m])
        fa = np.array([x[0] for r in R for x, m in zip(r["scores"][a], r["moving"]) if m])
        worse = float((fa > 1.5 * fl).mean())
        S["arms"][a].update(vs_LBS=ratio - 1, p=p, frames_50pct_worse=worse)
        print(f"{a} vs LBS: {ratio-1:+.1%} (p={p:.2g}), frames >50% worse {worse:.1%}")
        if ratio <= 0.95 and p < 0.05 and worse <= 0.02 and (best is None or ratio < best):
            best, choice = ratio, a
    S["chosen"] = choice
    print("CHOSEN:", choice)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res["val"] = S; json.dump(res, open(OUT, "w"), indent=1)


def cmd_test():
    res = json.load(open(OUT)); ch = res["val"]["chosen"]
    cmd_dump("official_test")
    cmd_complete("official_test", (ch,))
    S, _ = summarise("official_test"); res["test"] = S; json.dump(res, open(OUT, "w"), indent=1)
    v = S["arms"][ch]
    print(f"OFFICIAL TEST whole surface ({S['n_videos']} videos, {ch}): {v['mean_cm']:.2f} cm, A3 {v['a3']:.1%}, A5 {v['a5']:.1%} "
          f"(near tracked {v['near_cm']:.2f}, far {v['far_cm']:.2f}) | EPFL 2024 2.36 / 84.7% / 97.9%")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "dump":
        cmd_dump(sys.argv[2])
    elif c == "complete":
        cmd_complete(sys.argv[2], tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ("LBS", "PHYS", "LBSR"))
    elif c == "verdict":
        cmd_verdict()
    elif c == "test":
        cmd_test()
