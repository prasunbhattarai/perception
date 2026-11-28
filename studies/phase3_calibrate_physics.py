"""Phase 3, step 1b: calibrate the physics backbone per dataset on TRAINING data (never test).

Score = mean particle error of open-loop rollouts started from the true state, after 1 and after 5
frames, with the true gripper/hand inputs. Reference rows: no motion, constant velocity, ParticleFormer.
Search: coarse grid, then a local refinement around the best setting. Resumable per setting.

Results: studies/results/phase3_physics_params.json (best settings, plus every scored setting).

Usage: python -I studies/phase3_calibrate_physics.py [vr|dot|all]
"""
import itertools, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from perception.data.episode import Episode, park
from perception.filters.pbd import PBDTransition, grid_template, geodesic_template
from perception.filters.transitions import PFTransition
from perception.models import particleformer

OUT = os.path.join(ROOT, "studies", "results", "phase3_physics_params.json")
K = 5
STARTS = 12           # rollout start frames per episode


def dot_gravity(names, X):
    """Gravity direction in the DOT camera frame, from TRAINING sequences: hanging cloth at frame 0,
    mean direction from the top (held) row to the bottom row."""
    v = []
    for s in names:
        x0 = X[s][0]
        v.append(x0[210:225].mean(0) - x0[0:15].mean(0))
    g = np.mean([u / np.linalg.norm(u) for u in v], 0)
    return g / np.linalg.norm(g)


def episodes(kind):
    if kind == "vr":
        from perception.data import vr
        d = vr.load("train")
        for e in range(0, len(d["X"]), max(1, len(d["X"]) // 16))[:16]:
            L = int(d["length"][e]); X = d["X"][e][:L].astype(np.float64)
            T = geodesic_template(X[0], d["geo"][e].astype(np.float64), np.arange(225))
            yield Episode(name=f"vr{e}", X=X, V=np.ones(X.shape[:2], bool), Z=X, g=park(d["gpos"][e], None, X[0])[:L],
                          gf=d["gflag"][e, :L], t0=0, meta=dict(template=T))
    else:
        from perception.data import dot
        d = dot.load("train")
        gdir = dot_gravity(d["names"], d["X"])
        for s in d["names"]:
            X = d["X"][s][:300].astype(np.float64)
            T = grid_template(np.arange(225), gravity=gdir, table_z=None,
                              rest=np.column_stack([np.array([(k // 15, k % 15) for k in range(225)], float), np.zeros(225)]))
            yield Episode(name=f"dot{s}", X=X, V=np.ones(X.shape[:2], bool), Z=X, g=X[:, dot.GRIP],
                          gf=np.ones((len(X), 2), bool), t0=0, meta=dict(template=T))


def score(eps, make, K=K):
    e1, eK = [], []
    for ep in eps:
        starts = np.linspace(1, ep.L - K - 1, STARTS).astype(int)
        for t0 in starts:
            sub = Episode(name=f"{ep.name}_{t0}_{id(make)}_{time.time()}", X=ep.X[t0 - 1:], V=ep.V[t0 - 1:], Z=ep.Z[t0 - 1:],
                          g=ep.g[t0 - 1:], gf=ep.gf[t0 - 1:], t0=0, meta=ep.meta)
            tr = make()
            ensp = ep.X[t0 - 1][None].repeat(2, 0); ens = ep.X[t0][None].repeat(2, 0)
            for k in range(1, K + 1):
                nxt = tr(ens, ensp, sub, k + 1) if tr is not None else (ens if make is NOMOTION else 2 * ens - ensp)
                ensp, ens = ens, nxt
                err = np.linalg.norm(ens[0] - ep.X[t0 + k], axis=1).mean()
                if k == 1: e1.append(err)
            eK.append(err)
    return float(np.mean(e1)), float(np.mean(eK))


def NOMOTION(): return None
def CONSTVEL(): return None


def main(kinds):
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for kind in kinds:
        eps = list(episodes(kind)); R = res.setdefault(kind, {"scores": {}})
        print(f"\n=== {kind}: {len(eps)} training episodes ===", flush=True)
        if kind == "dot":
            from perception.data import dot
            d = dot.load("train"); R["gravity_dir"] = dot_gravity(d["names"], d["X"]).tolist()
        refs = {"no motion": NOMOTION, "constant velocity": CONSTVEL}
        pf = (PFTransition(particleformer.load("pfs", "experiments/results/pfvr_faith_mse.pt"), "pfs") if kind == "vr" else
              PFTransition(particleformer.load("pf2", "experiments/results/pfdot20_vel.pt", True), "pf2"))
        refs["ParticleFormer"] = lambda: pf
        for name, mk in refs.items():
            if name not in R["scores"]:
                R["scores"][name] = score(eps, mk); json.dump(res, open(OUT, "w"), indent=1)
            print(f"  {name:28s} 1-frame {R['scores'][name][0]:.4f}  {K}-frame {R['scores'][name][1]:.4f}", flush=True)
        grid = dict(grav=[0.0, 0.05, 0.2] if kind == "vr" else [0.05, 0.2, 0.5],
                    damp=[0.8, 0.95], iters=[4, 12], stiff_scale=[0.5, 1.0], coll_r=[0.25])
        cands = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]

        def run_set(cands):
            for p in cands:
                key = json.dumps(p, sort_keys=True)
                if key not in R["scores"]:
                    R["scores"][key] = score(eps, lambda p=p: PBDTransition({**p, "cuda_graph": False}))
                    json.dump(res, open(OUT, "w"), indent=1)
                print(f"  physics {key:80s} 1-frame {R['scores'][key][0]:.4f}  {K}-frame {R['scores'][key][1]:.4f}", flush=True)

        run_set(cands)
        phys = {k: v for k, v in R["scores"].items() if k.startswith("{")}
        best = json.loads(min(phys, key=lambda k: phys[k][1]))                  # judged on 5-frame error
        # local refinement around the best
        loc = []
        for k, f in (("grav", (0.5, 2.0)), ("damp", (None,)), ("iters", (None,)), ("stiff_scale", (0.75, 1.25)), ("coll_r", (0.6, 1.6))):
            for m in f:
                if m is None: continue
                q = dict(best); q[k] = round(best[k] * m, 4)
                if k == "stiff_scale": q[k] = min(q[k], 1.0)
                loc.append(q)
        loc += [{**best, "damp": dv} for dv in (0.6, 0.7, 0.9, 0.98) if dv != best["damp"]]
        loc += [{**best, "iters": iv} for iv in (2, 8, 20) if iv != best["iters"]]
        run_set(loc)
        phys = {k: v for k, v in R["scores"].items() if k.startswith("{")}
        bk = min(phys, key=lambda k: phys[k][1])
        R["best"] = json.loads(bk); R["best_score"] = phys[bk]
        json.dump(res, open(OUT, "w"), indent=1)
        print(f"  BEST {bk}  1-frame {phys[bk][0]:.4f}  {K}-frame {phys[bk][1]:.4f}", flush=True)
    print("CALIBRATION COMPLETE")


if __name__ == "__main__":
    k = sys.argv[1] if len(sys.argv) > 1 else "all"
    main(["vr", "dot"] if k == "all" else [k])
