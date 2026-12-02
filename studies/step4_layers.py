"""Step 4 (NEXT_STEPS_PLAN.md): wrong-layer diagnostic on TODAY'S best setup (dev set, 672-garment model).

For every truly hidden tracked particle at every frame, from the filter's 48 analysis members (read-only hook):
  wrong layer   the member mean's nearest true particle lies > 3 spacings away ON THE CLOTH (geodesic) and nearer
                than the particle's own true position (same rule as studies/diag_layers.py)
  error share   share of the summed hidden error that comes from wrong-layer particle-frames
  members       at wrong-layer events: fraction of members on another part; "all on other" (> 80%), "split"
                (20-80%), "some right" (>= 10% of members within 1 spacing of the truth)
Configs: simulated tracker (Step 0 reference) and real TAPNext++ + sceptical filter, both at current noise.

Decision rule (plan, written before Phase 5; unchanged):
  all on other in > 50% of wrong-layer events -> the model lacks information (add gripped-vertex / template inputs)
  mostly split                                 -> report the dominant cluster / small mixture
  wrong-layer share of the error < ~30%        -> stop, not worth a new mechanism
Prediction (written 2 Dec 2026, before the run): wrong-layer rate 30-40% of hidden particle-frames, 50-65% of the
hidden error; "all on other" 55-65% (as in Phase 5), slightly lower with the real tracker.
Usage: python -I studies/step4_layers.py [episodes]
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
from perception.data import vr
from perception.harness.runner import run

OUT = os.path.join(ROOT, "studies", "results", "step4_layers.json")
WRONG = 3.0
ACC = {}


def configs():
    import step0_reference as S0, step2_robust as SR
    out = {}
    for ds in ("vr_mid", "vr_start"):
        sim = [c for d_, m_, n_, c in S0.configs() if d_ == ds and m_.startswith("more data") and n_ == "noise current"][0]
        grf = [c for d_, t_, r_, f_, c in SR.configs("pattern") if d_ == ds and t_ == "GRF"][0]
        real = dataclasses.replace(grf, q=sim.q, hetero_b=sim.hetero_b)          # current noise (best with GRF)
        out[(ds, "simulated tracker")] = sim
        out[(ds, "TAPNext++ + sceptical")] = real
    return out


def main(n):
    d = vr.load("dev"); orig = vr.build
    res = {}

    def build(dd, e, protocol, rng):
        ep = orig(dd, e, protocol, rng)
        if ep is None:
            return None
        nodes = np.asarray(ep.meta["nodes"]); Xfull = dd["X"][e].astype(np.float64); Ds = dd["geo"][e].astype(np.float64)

        def inspect(t, ens):
            hid = np.flatnonzero(~ep.V[t])
            if not len(hid):
                return
            gi = nodes[hid]; Xt = Xfull[t]; M = ens[:, hid]                     # (Ne, h, 3)
            m = M.mean(0)
            own = np.linalg.norm(m - Xt[gi], axis=1)
            dm = np.linalg.norm(m[:, None] - Xt[None], axis=-1); k = dm.argmin(1)
            wrong = (Ds[gi, k] > WRONG) & (dm.min(1) < own)
            dmem = np.linalg.norm(M[:, :, None] - Xt[None, None], axis=-1); km = dmem.argmin(-1)
            ownm = np.linalg.norm(M - Xt[gi][None], axis=-1)
            other = (Ds[np.broadcast_to(gi, km.shape), km] > WRONG) & (dmem.min(-1) < ownm)
            right = ownm < 1.0
            ACC["err"].append(own); ACC["wrong"].append(wrong)
            ACC["fo"].append(other.mean(0)[wrong]); ACC["fr"].append(right.mean(0)[wrong])
        ep.meta["inspect"] = inspect
        return ep
    vr.build = build
    for (ds, tag), cfg in configs().items():
        for k in ("err", "wrong", "fo", "fr"):
            ACC[k] = []
        cfg = dataclasses.replace(cfg, name=f"s4_{tag[:4]}_{ds}", episodes=list(range(n)))
        rows, _ = run(cfg, data=d)
        e = np.concatenate(ACC["err"]); w = np.concatenate(ACC["wrong"]); fo = np.concatenate(ACC["fo"]); fr = np.concatenate(ACC["fr"])
        r = dict(episodes=len(rows), hidden_particle_frames=int(len(e)), median_hidden_err=float(np.median([x["err_hidden"] for x in rows])),
                 wrong_layer_rate=float(w.mean()), wrong_layer_error_share=float(e[w].sum() / e.sum()),
                 err_right_layer_median=float(np.median(e[~w])), err_wrong_layer_median=float(np.median(e[w])),
                 events=int(w.sum()), all_on_other=float(np.mean(fo > 0.8)), split=float(np.mean((fo >= 0.2) & (fo <= 0.8))),
                 some_right=float(np.mean(fr >= 0.1)))
        res.setdefault(ds, {})[tag] = r
        print(f"{ds:8s} {tag:22s} n={r['episodes']} median hidden {r['median_hidden_err']:.3f} | wrong layer: "
              f"{r['wrong_layer_rate']:.0%} of hidden particle-frames, {r['wrong_layer_error_share']:.0%} of the error "
              f"(err right layer {r['err_right_layer_median']:.2f}, wrong {r['err_wrong_layer_median']:.2f}) | at events: "
              f"all on other {r['all_on_other']:.0%}, split {r['split']:.0%}, some members right {r['some_right']:.0%}", flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    vr.build = orig


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 70)
