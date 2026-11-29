"""Phase 4 Step 0: pre-flight measurements, no filter (PHASE4_PLAN.md §5).

  (a) Renderer at truth: render the ground-truth cloth particles and compare with the depth camera
      image (true full mesh + noise 0.1). Residual should be close to the camera noise; otherwise
      the renderer is wrong and nothing built on it can be trusted.
  (b) Visibility from rendering: does "on top in my own rendering" reproduce the dataset's
      visibility (which the filter may no longer use)?
  (c) Association without labels: match the unlabelled visible observations to particles
      (one-to-one, gated) using the truth and using predictions with filter-sized errors.
      Reports correct-label rate and wrong-LAYER rate (matched particle far along the cloth).
  (d) Depth ambiguity: fraction of hidden particles lying under another layer of cloth.
  (e) Renderer speed: 48 members on the GPU.

Usage: python -I studies/phase4_preflight.py      -> studies/results/phase4_preflight.json
"""
import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from perception.data import sim, vr
from perception.render import Renderer, surface_triangles, DEV

OUT = os.path.join(ROOT, "studies", "results", "phase4_preflight.json")
SETS = {"sim": (sim, "test_big", "B"), "vr_start": (vr, "test_all", "start"), "vr_mid": (vr, "test_all", "mid")}
N_EP, EVERY = 20, 5
PRED_ERR = {"sim": 0.25, "vr_start": 0.65, "vr_mid": 0.70}     # ~Phase 3 hidden error (mean 3-D error)
GATE = 3.0            # association gate (units)
WRONG_LAYER = 3.0     # matched particle farther than this along the cloth = wrong layer / wrong spot


def corr_noise(D, rng, target, ell=2.0):
    K = np.exp(-(D ** 2) / (2 * ell ** 2)); K /= K.sum(1, keepdims=True)
    n = K @ rng.standard_normal((len(D), 3))
    return n * (target / np.linalg.norm(n, axis=1).mean())


def associate(obs, pred, cand):
    """One-to-one gated matching of observations (n, 3) to candidate particles pred[cand]."""
    if len(obs) == 0 or len(cand) == 0:
        return np.full(len(obs), -1)
    C = np.linalg.norm(obs[:, None] - pred[cand][None], axis=-1)
    Cg = np.where(C <= GATE, C, 1e6)
    r, c = linear_sum_assignment(Cg)
    out = np.full(len(obs), -1)
    keep = Cg[r, c] < 1e6
    out[r[keep]] = cand[c[keep]]
    return out


def main():
    res = {}
    for key, (mod, split, prot) in SETS.items():
        d = mod.load(split); n = mod.n_episodes(d)
        eps = np.linspace(0, n - 1, 3 * N_EP).astype(int)
        A = dict(resid_med=[], resid_p90=[], iou=[], vis_agree=[], vis_false_hidden=[], vis_false_visible=[],
                 covered=[], **{f"assoc_{lv}_{m}": [] for lv in ("truth", "pred") for m in ("correct", "wrong_layer", "unmatched")})
        used = 0
        for e in eps:
            if used >= N_EP:
                break
            rng = np.random.default_rng(int(e))
            ep = mod.build(d, int(e), prot, rng)
            if ep is None or ep.meta.get("depth") is None:
                continue
            used += 1
            T = ep.meta["template"]
            Dsurf = T.surface_distance(np.arange(len(T.rest)))
            tris = sim._tris() if mod is sim else surface_triangles(T.geo)
            R = Renderer(tris)
            nodes = np.asarray(ep.meta["nodes"]); Xall = d["X"][e].astype(np.float64)
            for t in range(ep.t0 + 1, ep.L, EVERY):
                Xf = Xall[t]
                Dc = ep.meta["depth"](t)[0]
                Dr = R.render(Xf)[0].cpu().numpy()
                fc, fr = np.isfinite(Dc), np.isfinite(Dr)
                both = fc & fr
                if both.sum() < 20:
                    continue
                r = np.abs(Dr[both] - Dc[both])
                A["resid_med"].append(np.median(r)); A["resid_p90"].append(np.percentile(r, 90))
                A["iou"].append((fc & fr).sum() / (fc | fr).sum())
                # (b) visibility of tracked nodes from own rendering vs dataset visibility
                vr_ = R.visible(Xf)[0].cpu().numpy()[nodes]; vt = ep.V[t]
                A["vis_agree"].append(np.mean(vr_ == vt))
                A["vis_false_visible"].append(np.mean(vr_[~vt]) if (~vt).any() else np.nan)
                A["vis_false_hidden"].append(np.mean(~vr_[vt]) if vt.any() else np.nan)
                # (d) hidden tracked particles covered by another layer (cloth in front at their pixel)
                hid = ~vt
                if hid.any():
                    Dh = R.lookup(torch.as_tensor(Dc, device=DEV)[None].float(), Xf[nodes][hid][None])[0].cpu().numpy()
                    A["covered"].append(np.mean(np.isfinite(Dh) & (Xf[nodes][hid][:, 2] > Dh + 0.5)))
                # (c) association: unlabelled observations of the visible nodes, shuffled
                vis_idx = np.flatnonzero(vt)
                if len(vis_idx) < 3:
                    continue
                obs = ep.Z[t, vis_idx]
                perm = rng.permutation(len(obs)); obs, truth = obs[perm], nodes[vis_idx[perm]]
                for lv in ("truth", "pred"):
                    pred = Xf if lv == "truth" else Xf + corr_noise(Dsurf, rng, PRED_ERR[key])
                    cand_mask = R.visible(pred)[0].cpu().numpy()
                    cand = nodes[cand_mask[nodes]]                        # tracked particles predicted visible
                    m = associate(obs, pred, cand)
                    ok = m >= 0
                    A[f"assoc_{lv}_correct"].append(np.mean(m == truth))
                    A[f"assoc_{lv}_unmatched"].append(np.mean(~ok))
                    A[f"assoc_{lv}_wrong_layer"].append(np.mean(Dsurf[m[ok], truth[ok]] > WRONG_LAYER) if ok.any() else 0.0)
        res[key] = {k: float(np.nanmean(v)) for k, v in A.items()}
        res[key]["episodes"] = used
        print(key, json.dumps({k: round(v, 3) for k, v in res[key].items()}), flush=True)
    # (e) speed: 48 members of 225 particles
    d = vr.load("test_all"); ep = vr.build(d, 0, "start", np.random.default_rng(0)); T = ep.meta["template"]
    for name, tris in (("sim grid", sim._tris()), ("vr surface", surface_triangles(T.geo))):
        R = Renderer(tris)
        P = torch.as_tensor(np.repeat(d["X"][0][5][None], 48, 0), device=DEV).float()
        for _ in range(3): R.render(P)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(50): R.render(P)
        torch.cuda.synchronize()
        res[f"render_ms_48_{name.split()[0]}"] = (time.time() - t0) / 50 * 1000
        res[f"triangles_{name.split()[0]}"] = int(len(tris))
        print(f"render 48 members ({name}, {len(tris)} triangles): {res[f'render_ms_48_{name.split()[0]}']:.2f} ms", flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print("PREFLIGHT COMPLETE")


if __name__ == "__main__":
    main()
