"""Go/no-go: can a single depth view choose the right fold outcome? (16 Dec 2026; Beat-EPFL plan lever 6)

The error anatomy showed the tail is error built up fold by fold, frozen in large rigid pieces (a rigid fit per garment
quarter would fix 84% of bad frames), mostly the folded flap that stays hidden. Question: given the current system's
estimate at a fold end, does a set of rigid region hypotheses contain a much better garment, and does render-and-
compare against the ONE depth image pick it?

Frames: official_val20 (14 videos), current system WGFPA estimates (e2_estimates/official_val20_WGFPA), at every fold
end (frame where both hands are released after a grasp) and at the final frame.
Regions: 6 k-means clusters of the frame-0 template particles (the template is given to the system).
Hypotheses per region: in-plane rigid moves about the region centroid, shifts {-2,-1,0,1,2} sp in x and y, rotations
{-20, 0, 20} deg (75 per region); coordinate search over regions, 2 rounds. Moved particles -> LBS full mesh.
Scores:
  DEPTH  (truth-free) render the hypothesis mesh (no arms) and compare with the observed depth image (cloth + arms):
         over pixels where either shows cloth and the observation is not an arm: |depth difference| clipped at 3 sp
         where both are cloth, 3 sp where only one is.
  ORACLE true whole-garment vertex error (upper bound of the hypothesis set).
Error: mean over all mesh vertices of |estimate - truth| in cm (as e2_completion.frame_scores).

PRE-SET GO (before any run): (a) ORACLE choice lowers the mean error over these frames by >= 25%, AND
(b) DEPTH choice achieves >= 50% of ORACLE's reduction.

Usage: python -I studies/fold_check.py run
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
OUT = os.path.join(ROOT, "studies", "results", "fold_check.json")
SPLIT, ARM, S, NREG = "official_val20", "official_val20_WGFPA", 256, 6
SHIFTS, ROTS = (-2, -1, 0, 1, 2), (-20, 0, 20)


def kmeans(X, k, iters=30, seed=0):
    rng = np.random.default_rng(seed); C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
        C = np.stack([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
    return lab


def video(name, rend):
    import e2_completion as E2, step2_render as R, gcoord_render as G
    from vrf_convert import fps
    from scipy.spatial import cKDTree
    d = np.load(os.path.join(E2.VR, f"{SPLIT}.npz")); names = [str(n) for n in d["names"]]; e = names.index(name)
    z = np.load(os.path.join(E2.EST, ARM, f"{name}.npz")); T, M = z["t"], z["mean"].astype(np.float64)
    Vc, F, grip, pidx, s = R.load_mesh(name)                    # camera frame, spacing units
    raw = np.load(R.raw_path(name)); V = raw["verts"].astype(np.float64)
    y_tab = V[..., 1].min(); cx, cz = V[0, :, 0].mean(), V[0, :, 2].mean()
    to_unity = lambda C: np.stack([C[..., 0] * s + cx, (E2.Z_TABLE - C[..., 2]) * s + y_tab, C[..., 1] * s + cz], -1)
    to_cam = lambda U: np.stack([(U[..., 0] - cx) / s, (U[..., 2] - cz) / s, E2.Z_TABLE - (U[..., 1] - y_tab) / s], -1)
    knn, w, nb, _ = E2.lbs_setup(V[0], F.astype(np.int32), pidx, s)
    U0, P0 = V[0], V[0][pidx]
    mesh = lambda P: to_cam(E2.lbs(U0, P0, to_unity(P), knn, w, nb))
    uvc, _ = R.uv_and_panels(Vc[0], F)
    reg = kmeans(Vc[0, pidx][:, :2], NREG)
    L = int(d["length"][e]); g = d["gflag"][e, :L].any(1)
    frames = sorted(set([t for t in range(1, L) if g[t - 1] and not g[t]] + [L - 1]))
    tmap = {int(t): k for k, t in enumerate(T)}
    out = []
    for t in frames:
        if t not in tmap:
            continue
        P = M[tmap[t]].copy()
        gts = [Vc[t, grip[t, h]] for h in range(2) if grip[t, h] >= 0]
        gc4, dobs = rend.frame(Vc[t], F, uvc, gts)
        cloth_obs = gc4[..., 3] > 0.5; arm = np.isfinite(dobs) & ~cloth_obs
        err = lambda Pm: float(np.linalg.norm(mesh(Pm) - Vc[t], axis=1).mean() * s * 100)

        def dscore(Pm):
            gp, dp = rend.frame(mesh(Pm), F, uvc, [])
            cp = gp[..., 3] > 0.5; use = (cp | cloth_obs) & ~arm
            both = cp & cloth_obs
            v = np.where(both, np.minimum(np.abs(np.nan_to_num(dp) - np.nan_to_num(dobs)), 3.0), 3.0)
            return float(v[use].mean()) if use.any() else 0.0

        def search(score):
            Q = P.copy()
            for _ in range(2):
                for r in range(NREG):
                    idx = np.flatnonzero(reg == r); c = Q[idx, :2].mean(0); best, bq = np.inf, None
                    for a in ROTS:
                        th = np.deg2rad(a); Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
                        base = (Q[idx, :2] - c) @ Rm.T + c
                        for dx in SHIFTS:
                            for dy in SHIFTS:
                                cand = Q.copy(); cand[idx, :2] = base + (dx, dy)
                                sc = score(cand)
                                if sc < best:
                                    best, bq = sc, cand
                    Q = bq
            return Q
        t1 = time.time()
        e0 = err(P); eo = err(search(err)); ed = err(search(dscore))
        out.append(dict(name=name, t=int(t), final=bool(t == L - 1), orig=e0, oracle=eo, depth=ed))
        print(f"  {name} t={t}{' (final)' if t == L-1 else ''}: orig {e0:.2f} cm | oracle-chosen {eo:.2f} | depth-chosen {ed:.2f} ({time.time()-t1:.0f}s)", flush=True)
    return out


def cmd_run():
    import e2_completion as E2, gcoord_render as G
    rend = G.GCRenderer(S)
    names = sorted(f[:-4] for f in os.listdir(os.path.join(E2.EST, ARM)))
    rows = []
    for n, name in enumerate(names):
        rows += video(name, rend)
        print(f"{n+1}/{len(names)} {name} done", flush=True)
    o = np.array([r["orig"] for r in rows]); a = np.array([r["oracle"] for r in rows]); dd = np.array([r["depth"] for r in rows])
    red_o = 1 - a.mean() / o.mean(); red_d = 1 - dd.mean() / o.mean()
    res = dict(frames=len(rows), orig=float(o.mean()), oracle=float(a.mean()), depth=float(dd.mean()),
               oracle_reduction=float(red_o), depth_reduction=float(red_d),
               share_of_oracle=float(red_d / red_o) if red_o > 0 else 0.0,
               under3=dict(orig=float((o < 3).mean()), oracle=float((a < 3).mean()), depth=float((dd < 3).mean())),
               worse_by_05=float((dd > o + 0.5).mean()), rows=rows)
    res["GO"] = bool(red_o >= 0.25 and res["share_of_oracle"] >= 0.5)
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    {"run": cmd_run}[sys.argv[1]](*sys.argv[2:])
