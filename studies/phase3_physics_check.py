"""Phase 3, step 1 check: open-loop prediction error of the physics backbone vs ParticleFormer.

Starts every rollout from the TRUE state (all particles), rolls the model forward k frames with the
true gripper inputs, and measures the mean particle error after 1 and k frames. No filter, no noise.

Usage: python -I studies/phase3_physics_check.py [sim|vr] [n_episodes]
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from perception.data.episode import Episode, park
from perception.filters.pbd import PBDTransition, grid_template, geodesic_template
from perception.filters.transitions import PFTransition
from perception.models import particleformer

kind = sys.argv[1] if len(sys.argv) > 1 else "sim"
n_ep = int(sys.argv[2]) if len(sys.argv) > 2 else 20
K = 5


def episodes():
    if kind == "sim":
        from perception.data import sim
        d = sim.load("val")
        for e in range(n_ep):
            L = int(d["length"][e]); X = d["X"][e][:L].astype(np.float64); H = d["held"][e][:L]
            T = grid_template(np.arange(225), rest=X[0])
            yield Episode(name=f"sim{e}", X=X, V=np.ones(X.shape[:2], bool), Z=X, g=park(d["grip"][e][:L], None, X[0]),
                          gf=(H >= 0)[:, None], t0=0, meta=dict(template=T))
    else:
        from perception.data import vr
        d = vr.load("val")
        for e in range(n_ep):
            L = int(d["length"][e]); X = d["X"][e][:L].astype(np.float64)
            T = geodesic_template(X[0], d["geo"][e].astype(np.float64), np.arange(225))
            yield Episode(name=f"vr{e}", X=X, V=np.ones(X.shape[:2], bool), Z=X, g=park(d["gpos"][e], None, X[0])[:L],
                          gf=d["gflag"][e, :L], t0=0, meta=dict(template=T))


pf = PFTransition(particleformer.load("pfs", f"experiments/results/pf{kind}_faith_mse.pt"), "pfs")
res = {"pbd": [[], []], "pf": [[], []]}; tt = {"pbd": 0.0, "pf": 0.0}; nf = 0
for ep in episodes():
    for t0 in range(1, ep.L - K, 3):                     # rollouts from many start frames
        for name in ("pbd", "pf"):
            sub = Episode(name=f"{ep.name}_{t0}_{name}", X=ep.X[t0 - 1:], V=ep.V[t0 - 1:], Z=ep.Z[t0 - 1:],
                          g=ep.g[t0 - 1:], gf=ep.gf[t0 - 1:], t0=0, meta=ep.meta)
            trans = PBDTransition() if name == "pbd" else pf
            ensp = ep.X[t0 - 1][None].repeat(4, 0); ens = ep.X[t0][None].repeat(4, 0)
            s = time.time()
            for k in range(1, K + 1):
                nxt = trans(ens, ensp, sub, k + 1) if name == "pbd" else trans(ens, ensp, sub, k + 1)
                ensp, ens = ens, nxt
                err = np.linalg.norm(ens[0] - ep.X[t0 + k], axis=1).mean()
                if k == 1: res[name][0].append(err)
                if k == K: res[name][1].append(err)
            tt[name] += time.time() - s
        nf += K
for name in res:
    print(f"{kind} {name:4s}  1-frame error {np.mean(res[name][0]):.4f}   {K}-frame error {np.mean(res[name][1]):.4f}   "
          f"{1000 * tt[name] / nf:.1f} ms/frame (4 members)")
