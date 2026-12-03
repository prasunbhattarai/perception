"""New-directions diagnostic N4 (3 Dec 2026): is the hidden error concentrated where manipulation needs it?

Proxy estimator: the semi-closed-loop rollout of nd_shrink.py (reference model, visible particles reset to truth,
i.e. perfect observations; hidden particles from the model). Splits hidden error by:
  boundary vs interior  - boundary = particle whose same-panel neighbours within 2 spacings leave an empty sector > 120 deg in the flat frame-0
                          layout (garment outline: hem, sleeves, collar, side seams = where grasps and fold lines go)
  next-grasp particle    - at each grasp onset t_g (hand flag rises) the tracked particle nearest the hand at t_g;
                          its estimate error at t_g - 1 if it is hidden then (the "where do I grasp" question)
PREDICTION (written before the run): boundary particles are 35-50% of hidden particle-frames with error within
+-15% of interior; next-grasp particles hidden before grasp in 20-40% of grasps, error 0.8-1.5 spacings.
This is descriptive (no go rule): it sizes a task-relevant metric for the roadmap.
Usage: python -I studies/nd_task.py [episodes]
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
from perception.data import vr
from perception.models import particleformer
from perception.filters.transitions import PFTransition
from nd_shrink import MODEL


def run(trans, ep):
    X, V = ep.X, ep.V; t0 = ep.t0
    est = X[t0].copy(); estp = X[max(t0 - 1, 0)].copy(); E = {}
    for t in range(t0 + 1, ep.L):
        pred = trans(est[None], estp[None], ep, t)[0]
        pred[V[t]] = X[t][V[t]]
        estp, est = est, pred
        E[t] = np.linalg.norm(est - X[t], axis=1)
    return E


def main(n):
    d = vr.load(os.environ.get("ND_SPLIT", "dev"))
    model = particleformer.load("pfs", MODEL, use_vel=particleformer.uses_velocity(MODEL))
    trans = PFTransition(model, "pfs")
    out = {}
    for prot in ("mid", "start"):
        eb, ei, grasp_hidden, grasp_all, grasp_err, grasp_err_vis = [], [], 0, 0, [], []
        for e in range(min(n, len(d["X"]))):
            ep = vr.build(d, e, prot, np.random.default_rng(e))
            if ep is None:
                continue
            nodes = np.asarray(ep.meta["nodes"]); R = d["X"][e][0].astype(np.float64)
            up = R[:, 2] > np.median(R[:, 2])
            Rn = R[nodes]; same = up[nodes][:, None] == up[nodes][None]
            # neighbours among ALL particles of the same panel (not only tracked ones)
            bnd = np.zeros(len(nodes), bool)
            for j, i in enumerate(nodes):
                q = np.flatnonzero((up == up[i]) & (np.linalg.norm(R[:, :2] - R[i, :2], axis=1) < 2.0)); q = q[q != i]
                if len(q) < 3:
                    bnd[j] = True; continue
                a = np.sort(np.arctan2(R[q, 1] - R[i, 1], R[q, 0] - R[i, 0]))
                gaps = np.diff(np.concatenate([a, a[:1] + 2 * np.pi]))
                bnd[j] = gaps.max() > 2 * np.pi / 3     # outline: neighbours leave a > 120 deg empty sector
            E = run(trans, ep)
            for t, err in E.items():
                h = ~ep.V[t]
                eb += err[h & bnd].tolist(); ei += err[h & ~bnd].tolist()
            for g in range(ep.gf.shape[1]):
                f = ep.gf[:, g]
                for t in range(ep.t0 + 2, ep.L):
                    if f[t] and not f[t - 1]:
                        i = np.linalg.norm(ep.X[t] - ep.g[t, g], axis=1).argmin()
                        grasp_all += 1
                        if not ep.V[t - 1, i]:
                            grasp_hidden += 1; grasp_err.append(E[t - 1][i])
                        else:
                            grasp_err_vis.append(E[t - 1][i])
        eb, ei = np.array(eb), np.array(ei)
        res = dict(boundary_share=float(len(eb) / (len(eb) + len(ei))), boundary_err_mean=float(eb.mean()),
                   interior_err_mean=float(ei.mean()), boundary_err_median=float(np.median(eb)),
                   interior_err_median=float(np.median(ei)),
                   grasps=grasp_all, grasp_target_hidden_share=float(grasp_hidden / max(grasp_all, 1)),
                   grasp_target_hidden_err_mean=float(np.mean(grasp_err)) if grasp_err else None,
                   grasp_target_hidden_err_median=float(np.median(grasp_err)) if grasp_err else None)
        out["vr_" + prot] = res
        print(prot, json.dumps(res), flush=True)
    json.dump(out, open(os.path.join(ROOT, "studies", "results", "nd_task" + ("" if os.environ.get("ND_SPLIT", "dev") == "dev" else "_" + os.environ["ND_SPLIT"]) + ".json"), "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10_000)
