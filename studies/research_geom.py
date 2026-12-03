"""Research check (3 Dec 2026): is 'wrong-layer' error really layer confusion, or in-plane drift inside tightly stacked
layers? For hidden particle-frames on today's best realistic setup (dev, VR-mid), decompose the error of the member
mean into the component along the table normal (world z, verified: flat garment normal = z) and in-plane, and measure
the LAYER GAP: distance from the particle's true position to the nearest true particle > 3 spacings away on the cloth.
If wrong-layer events have small vertical error and gaps << 1 spacing, the 'wrong layer' label mostly marks in-plane
drift in a stack, and the fix is in-plane localisation, not layer identity.
Prediction (written before the run): wrong-layer events: median layer gap 0.3-0.6; in-plane share of error > 70%.
Usage: python -I studies/research_geom.py [episodes]
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
from perception.data import vr
from perception.harness.runner import run
import step4_layers as S4

def main(n):
    d = vr.load("dev"); orig = vr.build; acc = []

    def build(dd, e, protocol, rng):
        ep = orig(dd, e, protocol, rng)
        if ep is None:
            return None
        nodes = np.asarray(ep.meta["nodes"]); Xf = dd["X"][e].astype(np.float64)
        G = dd["geo"][e].astype(np.float64); G = np.where(np.isfinite(G), G, G[np.isfinite(G)].max())

        def inspect(t, ens):
            hid = np.flatnonzero(~ep.V[t])
            if not len(hid):
                return
            gi = nodes[hid]; Xt = Xf[t]; m = ens[:, hid].mean(0); ev = m - Xt[gi]; own = np.linalg.norm(ev, axis=1)
            dm = np.linalg.norm(m[:, None] - Xt[None], axis=-1); k = dm.argmin(1)
            wrong = (G[gi, k] > S4.WRONG) & (dm.min(1) < own)
            dt = np.linalg.norm(Xt[gi][:, None] - Xt[None], axis=-1); far = G[gi] > S4.WRONG
            gap = np.where(far, dt, np.inf).min(1)
            sd = np.linalg.norm(ens[:, hid] - m[None], axis=-1).mean(0)            # ensemble spread
            acc.append(np.column_stack([own, np.abs(ev[:, 2]), np.linalg.norm(ev[:, :2], axis=1), gap, wrong, sd]))
        ep.meta["inspect"] = inspect
        return ep
    vr.build = build
    cfg = S4.configs()[("vr_mid", "TAPNext++ + sceptical")]
    run(dataclasses.replace(cfg, name="rgeom_vr_mid", episodes=list(range(n))), data=d)
    A = np.concatenate(acc); w = A[:, 4] > 0
    out = {}
    for name, k in (("wrong_layer", w), ("right_layer", ~w), ("all", np.ones(len(A), bool))):
        B = A[k]
        out[name] = dict(n=int(k.sum()), err=float(B[:, 0].mean()), vertical=float(B[:, 1].mean()), in_plane=float(B[:, 2].mean()),
                         in_plane_share_sq=float((B[:, 2] ** 2).sum() / (B[:, 0] ** 2).sum()),
                         layer_gap_median=float(np.median(B[:, 3])), layer_gap_p90=float(np.percentile(B[:, 3], 90)),
                         spread=float(B[:, 5].mean()), err_over_spread=float(np.median(B[:, 0] / np.maximum(B[:, 5], 1e-6))))
    # how often is ANY hidden particle within 1 spacing (3-D) of another layer?
    out["stacked_share(gap<1)"] = float((A[:, 3] < 1).mean())
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(ROOT, "studies", "results", "research_geom.json"), "w"), indent=1)

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 70)
