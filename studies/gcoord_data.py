"""Training / evaluation data for the depth-only garment-coordinate correction network (16 Dec 2026).

Per stored frame k >= 1 of a video that has base-filter estimates (studies/results/e2_estimates/<split>):
  depth  (S,S)    rendered true depth (cloth + arms), inf = none
  gc     (S,S,3)  TRUE garment coordinates (u, v, panel) of the visible cloth, NaN elsewhere   [label]
  prior  (S,S,3)  garment coordinates where the FILTER'S whole-garment estimate (base filter mean + LBS, the same
                  estimate rule A uses) projects, NaN elsewhere                                 [input]
  pdepth (S,S)    depth of that estimated surface, inf = none                                    [input]
The network sees depth, the cloth mask (finite gc), prior and pdepth: never colour (our print encodes position).
S = 256 (half the 512 tracking resolution; pixel coordinates scale by 0.5).

Usage: python -I studies/gcoord_data.py build <split> [every]      (-> studies/results/gcoord/<split>/<video>.npz)
"""
import os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
OUT = os.path.join(ROOT, "studies", "results", "gcoord")
S = 256


def est_meshes(name, split):
    """Full-mesh LBS estimate (camera frame, spacing units) on every filter frame: dict k -> (V, 3)."""
    import e2_completion as E2
    from step2_render import raw_path
    from vrf_convert import fps
    from scipy.spatial import cKDTree
    z = np.load(os.path.join(E2.EST, split, f"{name}.npz"))
    nodes, t0, T, M = z["nodes"], int(z["t0"]), z["t"], z["mean"].astype(np.float64)
    raw = np.load(raw_path(name)); V = raw["verts"].astype(np.float64); F = raw["faces"].astype(np.int64)
    pidx = fps(V[0], 225); tv = pidx[nodes]
    s = np.median(cKDTree(V[0, pidx]).query(V[0, pidx], 2)[0][:, 1])
    y_tab = V[..., 1].min(); cx, cz = V[0, :, 0].mean(), V[0, :, 2].mean()
    to_unity = lambda C: np.stack([C[..., 0] * s + cx, (E2.Z_TABLE - C[..., 2]) * s + y_tab, C[..., 1] * s + cz], -1)
    to_cam = lambda U: np.stack([(U[..., 0] - cx) / s, (U[..., 2] - cz) / s, E2.Z_TABLE - (U[..., 1] - y_tab) / s], -1)
    knn, w, nb, _ = E2.lbs_setup(V[0], F.astype(np.int32), tv, s)
    U0, P0 = V[t0], V[t0][tv]
    return {int(T[k]): to_cam(E2.lbs(U0, P0, to_unity(M[k]), knn, w, nb)) for k in np.argsort(T)}


def build_video(name, split, every=1):
    import step2_render as R, gcoord_render as G
    Vc, F, grip, pidx, s = R.load_mesh(name)
    uvc, _ = R.uv_and_panels(Vc[0], F)
    est = est_meshes(name, split)
    rend = G.GCRenderer(S)
    ks = [k for k in sorted(est) if 1 <= k < len(Vc)][::every]
    D, GC, PR, PD = [], [], [], []
    for k in ks:
        g = [Vc[k, grip[k, h]] for h in range(2) if grip[k, h] >= 0]
        gc4, dep = rend.frame(Vc[k], F, uvc, g)
        pc4, pdep = rend.frame(est[k], F, uvc, [])
        D.append(dep); GC.append(G.atlas_to_gc(gc4)); PR.append(G.atlas_to_gc(pc4)); PD.append(pdep)
    lo, span = R.uv_frame(Vc[0])
    return dict(k=np.array(ks), depth=np.stack(D).astype(np.float16), gc=np.stack(GC).astype(np.float16),
                prior=np.stack(PR).astype(np.float16), pdepth=np.stack(PD).astype(np.float16), span=float(span),
                spacing_m=float(s))


def cmd_build(split, every=1):
    import e2_completion as E2
    od = os.path.join(OUT, split); os.makedirs(od, exist_ok=True)
    names = sorted(f[:-4] for f in os.listdir(os.path.join(E2.EST, split)))
    print(f"build {split}: {len(names)} videos, every {every}", flush=True)
    for n, name in enumerate(names):
        fn = os.path.join(od, f"{name}.npz")
        if os.path.exists(fn):
            continue
        t1 = time.time()
        d = build_video(name, split, int(every))
        np.savez(fn, **d)
        cl = np.isfinite(d["gc"][..., 0].astype(np.float32)); pv = np.isfinite(d["prior"][..., 0].astype(np.float32))
        both = cl & pv
        g, p = d["gc"].astype(np.float32), d["prior"].astype(np.float32)
        err = np.linalg.norm(g[..., :2][both] - p[..., :2][both], axis=-1) * d["span"]
        pan = (g[..., 2][both] == p[..., 2][both]).mean()
        print(f"{n+1}/{len(names)} {name}: frames {len(d['k'])}, cloth px/frame {cl.sum((1,2)).mean():.0f}, prior "
              f"covers {both.sum()/max(cl.sum(),1):.0%} of cloth | prior vs truth on cloth: layout error median "
              f"{np.median(err):.2f} sp, panel agree {pan:.1%} ({time.time()-t1:.0f}s)", flush=True)


if __name__ == "__main__":
    {"build": cmd_build}[sys.argv[1]](*sys.argv[2:])
