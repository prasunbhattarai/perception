"""New-directions diagnostic N7 (3 Dec 2026): headroom of OBSERVING THE REVEALED SURFACE (direction D2).

Today the filter state and the observations contain only the particles visible at the first filtered frame
("tracked nodes"). Surface revealed later (e.g. the back panel after a fold) is never tracked. N1 showed kinematic
transfer from ANY visible particle is 38% better than from tracked ones only. Does observing that surface help the
learned forecast estimate the hidden TRACKED particles?

Semi-closed-loop rollout with the reference velocity model (one member, perfect observations), state = ALL 225 particles:
  A0  state = tracked nodes only, reset visible tracked nodes (today's setting; = nd_shrink rollout)
  A   state = all particles, reset visible tracked nodes only (untracked ones are free, model-predicted)
  B   state = all particles, reset ALL visible particles (revealed untracked surface observed)
Error on hidden TRACKED particles (mean, spacings). Also B's error on hidden untracked particles (never-seen cloth).
PREDICTION (written before): B is 10-25% better than A on hidden tracked particles; A within +-5% of A0.
GO RULE: B <= 0.90 x A on VR-mid -> build revealed-surface correspondence (canonical (panel,u,v) map) into the filter.
Usage: python -I studies/nd_revealed.py [episodes]
"""
import json, os, sys
from dataclasses import replace
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
from perception.data import vr
from perception.models import particleformer
from perception.filters.transitions import PFTransition
from nd_shrink import MODEL


def roll(trans, ep, reset_mask_fn):
    X, V = ep.X, ep.V; t0 = ep.t0
    est = X[t0].copy(); estp = X[max(t0 - 1, 0)].copy(); E = {}
    for t in range(t0 + 1, ep.L):
        pred = trans(est[None], estp[None], ep, t)[0]
        m = reset_mask_fn(t)
        pred[m] = X[t][m]
        estp, est = est, pred
        E[t] = np.linalg.norm(est - X[t], axis=1)
    return E


def main(n):
    d = vr.load(os.environ.get("ND_SPLIT", "dev"))
    model = particleformer.load("pfs", MODEL, use_vel=particleformer.uses_velocity(MODEL))
    trans = PFTransition(model, "pfs")
    out = {}
    for prot in ("mid", "start"):
        acc = {"A0": [], "A": [], "B": [], "B_untracked_hidden": [], "A_untracked_hidden": []}
        per_ep = []
        for e in range(min(n, len(d["X"]))):
            ep = vr.build(d, e, prot, np.random.default_rng(e))
            if ep is None:
                continue
            nodes = np.asarray(ep.meta["nodes"]); L = ep.L
            Xall = d["X"][e][:L].astype(np.float64); Vall = d["vis"][e][:L].astype(bool)
            full = replace(ep, X=Xall, V=Vall, Z=Xall)
            trk = np.zeros(Xall.shape[1], bool); trk[nodes] = True
            E0 = roll(trans, ep, lambda t: ep.V[t])
            EA = roll(trans, full, lambda t: Vall[t] & trk)
            EB = roll(trans, full, lambda t: Vall[t])
            ea, eb, e0 = [], [], []
            for t in E0:
                h = ~Vall[t] & trk                      # hidden tracked (in full indexing)
                hn = ~ep.V[t]                           # same particles in node indexing
                e0 += E0[t][hn].tolist(); ea += EA[t][h].tolist(); eb += EB[t][h].tolist()
                hu = ~Vall[t] & ~trk
                acc["A_untracked_hidden"] += EA[t][hu].tolist(); acc["B_untracked_hidden"] += EB[t][hu].tolist()
            acc["A0"] += e0; acc["A"] += ea; acc["B"] += eb
            if ea:
                per_ep.append((np.median(ea), np.median(eb)))
        P = np.array(per_ep)
        res = {k: float(np.mean(v)) for k, v in acc.items()}
        res["B_over_A"] = res["B"] / res["A"]
        res["episodes"] = int(len(P)); res["B_better_share"] = float((P[:, 1] < P[:, 0]).mean())
        res["median_of_episode_medians_A"] = float(np.median(P[:, 0])); res["median_of_episode_medians_B"] = float(np.median(P[:, 1]))
        try:
            from scipy.stats import wilcoxon
            res["wilcoxon_p"] = float(wilcoxon(P[:, 0], P[:, 1]).pvalue)
        except Exception:
            pass
        out["vr_" + prot] = res
        print(prot, json.dumps(res), flush=True)
    json.dump(out, open(os.path.join(ROOT, "studies", "results", "nd_revealed" + ("" if os.environ.get("ND_SPLIT", "dev") == "dev" else "_" + os.environ["ND_SPLIT"]) + ".json"), "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10_000)
