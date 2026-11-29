"""Wrong-layer diagnostic (VR): are the 48 members SPLIT between layers or all IN THE GAP, and which part of the
dynamics (ParticleFormer alone, physics alone, the blend) drives hidden particles onto the wrong layer?

Re-runs the labelled oracle hybrid (Phase 3 full-set config; wrong-layer share is the same with and without labels)
on pilot episodes with recording hooks:
  - after each update: the analysis ensemble (all members) -> per wrong-layer event: how many members sit on the
    right part, on another part, or in between, and member spread vs the error of the mean;
  - each frame: one-step predictions of hidden particles from the SAME prior ensemble by ParticleFormer alone, by
    the blend (current hybrid), and by a physics-only PBD transition run alongside -> their errors and wrong-layer
    rates against the truth.
Usage: python -I studies/diag_layers.py [episodes per dataset]
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase4_pilot as P
import phase3_pilot as S
from perception.filters import enkf, pbd
from perception.harness.runner import run
from perception.data import vr

OUT = os.path.join(ROOT, "studies", "results", "diag_layers.json")
WRONG = 3.0
CUR = {}          # current episode context


def classify(pos, gi, Xt, Ds):
    """pos (h, 3) or (Ne, h, 3): estimates of template particles gi; Xt (N, 3) truth -> wrong-layer mask."""
    de = np.linalg.norm(pos[..., :, None, :] - Xt, axis=-1)                     # (..., h, N)
    k = de.argmin(-1)
    near = de.min(-1)
    own = np.linalg.norm(pos - Xt[gi], axis=-1)
    return (Ds[np.broadcast_to(gi, k.shape), k] > WRONG) & (near < own)


def main():
    n_eps = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    acc = {}
    orig_call = pbd.HybridTransition.__call__
    orig_guard = enkf._reach_guard

    def hyb_call(self, ens, ensp, ep, t):
        CUR["t"] = t
        learned = self.base(ens, ensp, ep, t)
        self.base = _Fixed(learned, self.base)            # reuse the same learned prediction inside the blend
        out = orig_call(self, ens, ensp, ep, t)
        self.base = self.base.inner
        phys = CUR["phys"](ens, ensp, ep, t)
        c = CUR
        hid = np.flatnonzero(~ep.V[t])
        if len(hid):
            gi = c["nodes"][hid]; Xt = c["X"][t]
            for name, pred in (("learned only", learned), ("physics only", phys), ("blend (current)", out)):
                m = pred[:, hid].mean(0)
                e = np.linalg.norm(m - Xt[gi], axis=1)
                w = classify(m, gi, Xt, c["Ds"])
                mv = np.linalg.norm((m - ens[:, hid].mean(0)) - (Xt[gi] - c["X"][t - 1][gi]), axis=1)   # motion error this step
                a = c["acc"].setdefault(name, dict(err=[], wrong=[], move=[]))
                a["err"].append(e); a["wrong"].append(w); a["move"].append(mv)
        return out

    def guard(ens, hidden, idx, z, D, reach, rec):
        out = orig_guard(ens, hidden, idx, z, D, reach, rec)
        c = CUR; t = c["t"]
        hid = np.flatnonzero(hidden)
        if len(hid):
            gi = c["nodes"][hid]; Xt = c["X"][t]
            mem = out[:, hid]                                        # (Ne, h, 3)
            m = mem.mean(0)
            wm = classify(m, gi, Xt, c["Ds"])                        # wrong-layer events (mean)
            if wm.any():
                wmem = classify(mem, gi, Xt, c["Ds"])                # (Ne, h) member on another part
                own = np.linalg.norm(mem - Xt[gi][None], axis=-1)    # (Ne, h)
                right = own < 0.4                                    # member essentially at its true spot
                spread = np.sqrt(((mem - m[None]) ** 2).sum(-1).mean(0))
                err = np.linalg.norm(m - Xt[gi], axis=1)
                a = c["acc"].setdefault("members", dict(frac_right=[], frac_other=[], spread_over_err=[], gap=[]))
                a["frac_right"].append(right.mean(0)[wm]); a["frac_other"].append(wmem.mean(0)[wm])
                a["spread_over_err"].append((spread / np.maximum(err, 1e-9))[wm])
        return out

    pbd.HybridTransition.__call__ = hyb_call
    enkf._reach_guard = guard
    res = {}
    for ds in ("vr_start", "vr_mid"):
        cfg = P.oracle(ds)
        d = vr.load(cfg.split)
        c_acc = {}
        eps = list(S.N_PILOT[ds])[:n_eps]
        for e in eps:
            ep = vr.build(d, e, cfg.protocol, np.random.default_rng(0))
            if ep is None:
                continue
            T = ep.meta["template"]
            CUR.clear(); CUR.update(nodes=np.asarray(ep.meta["nodes"]), X=d["X"][e].astype(np.float64),
                                    Ds=T.surface_distance(np.arange(len(T.rest))), t=ep.t0 + 1, acc=c_acc,
                                    phys=pbd.PBDTransition(cfg.phys_params))
            run(dataclasses.replace(cfg, name="diag_" + cfg.name, episodes=[e], log_events=False))
        r = {}
        for name in ("learned only", "physics only", "blend (current)"):
            a = c_acc[name]; err = np.concatenate(a["err"]); w = np.concatenate(a["wrong"])
            mv = np.concatenate(a["move"])
            r[name] = dict(one_step_hidden_err=float(np.median(err)), mean=float(err.mean()), wrong_layer_rate=float(w.mean()),
                           motion_err_per_step=float(mv.mean()))
        mbr = c_acc["members"]
        fr = np.concatenate(mbr["frac_right"]); fo = np.concatenate(mbr["frac_other"]); so = np.concatenate(mbr["spread_over_err"])
        r["members_at_wrong_layer_events"] = dict(
            events=int(len(fr)),
            share_events_some_members_right=float(np.mean(fr >= 0.1)),       # >= 5 of 48 members essentially correct
            share_events_split=float(np.mean((fo >= 0.2) & (fo <= 0.8))),   # members on both parts
            share_events_all_on_other=float(np.mean(fo > 0.8)),
            share_events_mostly_in_gap=float(np.mean((fo < 0.2) & (fr < 0.1))),
            median_spread_over_error=float(np.median(so)))
        res[ds] = r
        print(f"\n=== {ds} (labelled oracle hybrid, {len(eps)} episodes) ===")
        for name in ("learned only", "physics only", "blend (current)"):
            v = r[name]
            print(f"  one-step prediction, {name:16s} hidden error median {v['one_step_hidden_err']:.3f} mean {v['mean']:.3f}  "
                  f"wrong-layer rate {v['wrong_layer_rate']:.1%}  motion error per step {v['motion_err_per_step']:.3f}")
        m = r["members_at_wrong_layer_events"]
        print(f"  wrong-layer events {m['events']}: some members right {m['share_events_some_members_right']:.0%} | "
              f"split across parts {m['share_events_split']:.0%} | all on other part {m['share_events_all_on_other']:.0%} | "
              f"mostly in the gap {m['share_events_mostly_in_gap']:.0%} | member spread / error of mean (median) {m['median_spread_over_error']:.2f}",
              flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    print("DIAGNOSTIC COMPLETE")


class _Fixed:
    """Stand-in for the learned transition that returns an already computed prediction once."""
    def __init__(self, pred, inner):
        self.pred, self.inner = pred, inner

    def __call__(self, *a, **k):
        return self.pred


if __name__ == "__main__":
    main()
