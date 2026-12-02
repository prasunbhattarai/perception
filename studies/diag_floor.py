"""Floor decomposition: with PERFECT motion, where does the remaining VR hidden error (0.32-0.38) come from?

studies/phase5_floor.py showed that the default filter still has 0.32 (VR start) / 0.38 (VR-mid) hidden error
when every member moves by the true displacement. The VR adapter tracks only nodes visible at t0 and starts
them at truth + 0.1 noise, so the starting state cannot explain that floor. This script keeps the perfect
motion and removes the filter's own ingredients one at a time (first 12 episodes of each VR pilot subset):

  A  default filter, perfect motion                       (reproduces the floor on this subset)
  B  A without the physics blend                          (backbone = learned)
  C  B with small plain process noise                     (q = 0.01, no growth for hidden parts)
  D  no filter at all, oracle observations                (visible parts set to their observations; the true minimum)
  G  C without the silhouette rule and the reach caps
  E  A with oracle observations                           (no tracker errors)
  F  C with oracle observations

Resumable. Usage: python -I studies/diag_floor.py run | table
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase5_pilot_d as D
import phase4_pilot as P
from perception.filters import transitions
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "diag_floor.json")
DS = ("vr_mid", "vr_start")
N_EP = 12


def _perfect(self, ens, ensp, ep, t):
    return ens + (ep.X[t] - ep.X[t - 1])[None]


transitions.PFTransition.__call__ = _perfect

VAR = [("A default filter", {}),
       ("B no physics blend", dict(backbone="learned")),
       ("C B + small plain noise", dict(backbone="learned", q=0.01, noise_model="scalar")),
       ("D no filter, oracle obs", dict(backbone="learned", q=0.01, noise_model="scalar", filter="model_only", obs_model="oracle",
                                        obs_params=None, calib_labels="all", free_space="off", reach_guard="off", reach_observed="off")),
       ("G C without silhouette/caps", dict(backbone="learned", q=0.01, noise_model="scalar", free_space="off", reach_guard="off",
                                            reach_observed="off")),
       ("E A + oracle observations", dict(obs_model="oracle", obs_params=None, calib_labels="all")),
       ("F C + oracle observations", dict(backbone="learned", q=0.01, noise_model="scalar", obs_model="oracle",
                                          obs_params=None, calib_labels="all"))]


def configs():
    out = []
    for ds in DS:
        vel = [c for d, t, c in D.configs() if d == ds and t == "velocity-input model"][0]
        eps = list(vel.episodes)[:N_EP]
        for tag, kw in VAR:
            out.append((ds, tag, dataclasses.replace(vel, name=f"diagfloor_{tag[0]}_{ds}", episodes=eps, **kw)))
    return out


def cmd_run():
    for ds, tag, cfg in configs():
        d = store.run_dir(cfg)
        if (d / "meta.json").exists():
            continue
        t0 = time.time()
        rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
        print(f"done {ds:8s} {tag:28s} median hid={np.median([r['err_hidden'] for r in rows]):.4f} "
              f"mean {np.mean([r['err_hidden'] for r in rows]):.4f} n={len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    print("DIAG FLOOR COMPLETE")


def cmd_table():
    res = {}
    for ds, tag, cfg in configs():
        got = P.load(cfg)
        if got is None:
            continue
        a = np.array([r["err_hidden"] for r in got[0]])
        res.setdefault(ds, {})[tag] = dict(n=len(a), median=float(np.median(a)), mean=float(a.mean()),
                                          err_vis=float(np.mean([r["err_vis"] for r in got[0]])))
        print(f"{ds:8s} {tag:28s} n={len(a)} median {np.median(a):.4f} mean {a.mean():.4f}")
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    {"run": cmd_run, "table": cmd_table}[sys.argv[1]]()
