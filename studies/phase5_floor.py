"""VR floor test: how much of the VR hidden error could better motion prediction remove?

Runs the CURRENT default filter (5a + velocity model) on the VR pilot subsets (60 test episodes each) with the
learned transition replaced by:
  perfect motion        : every member moves by the TRUE displacement of each particle (x_t - x_{t-1})
  perfect motion + noise: the same plus N(0, s^2) per coordinate per step (s = 0.05, 0.1): a very good but
                          imperfect model
  hold still            : hidden parts do not move (lower bar: what the filter gets from observations only)
Everything else (observation model, tracks + re-ID, hybrid physics blend, guards, calibration) is unchanged, so
the result answers "if ParticleFormer were perfect, what would the error be?". Paired with the stored velocity
model pilot runs (studies/phase5_pilot_d.py).
Resumable. Usage: python -I studies/phase5_floor.py run | table
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase5_pilot_d as D
import phase4_pilot as P
from perception.filters import transitions
from perception.harness.runner import run
from perception.harness import store, analysis

OUT = os.path.join(ROOT, "studies", "results", "phase5_floor.json")
MODES = [("perfect motion", 0.0), ("perfect motion + noise 0.05", 0.05), ("perfect motion + noise 0.1", 0.1), ("hold still", None)]
DS = ("vr_mid", "vr_start")
MODE = {}
_orig = transitions.PFTransition.__call__


def _patched(self, ens, ensp, ep, t):
    s = MODE.get("s", "off")
    if s == "off":
        return _orig(self, ens, ensp, ep, t)
    if s is None:                                                   # hold still
        return ens.copy()
    rng = np.random.default_rng(1000003 * t + len(ens))
    return ens + (ep.X[t] - ep.X[t - 1])[None] + s * rng.standard_normal(ens.shape)


transitions.PFTransition.__call__ = _patched


def configs():
    out = []
    for ds in DS:
        vel = [c for d, t, c in D.configs() if d == ds and t == "velocity-input model"][0]
        out.append((ds, "velocity model (current default)", vel, "off"))
        slug = {0.0: "0", 0.05: "005", 0.1: "01", None: "hold"}
        for tag, s in MODES:
            out.append((ds, tag, dataclasses.replace(vel, name=f"p5floor_{slug[s]}_{ds}"), s))
    return out


def cmd_run():
    for ds, tag, cfg, s in configs():
        d = store.run_dir(cfg)
        if (d / "meta.json").exists():
            continue
        MODE["s"] = s
        t0 = time.time()
        rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
        print(f"done {ds:8s} {tag:34s} median hid={np.median([r['err_hidden'] for r in rows]):.4f} n={len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    MODE["s"] = "off"
    print("FLOOR RUN COMPLETE")


def cmd_table():
    res = {}
    for ds in DS:
        cf = [(t, c) for d, t, c, _ in configs() if d == ds]
        rb = {r["episode"]: r for r in P.load(cf[0][1])[0]}
        print(f"\n=== {ds} ===")
        for tag, c in cf:
            got = P.load(c)
            if got is None:
                print(f"  {tag:34s} (not finished)"); continue
            rows, cal = got
            by = {r["episode"]: r for r in rows}
            common = sorted(set(by) & set(rb))
            a = np.array([by[e]["err_hidden"] for e in common]); b = np.array([rb[e]["err_hidden"] for e in common])
            print(f"  {tag:34s} n={len(common)} median {np.median(a):.4f} ({(np.median(a) / np.median(b) - 1) * 100:+6.1f}% vs current)  "
                  f"mean {a.mean():.4f}  cov95 {cal['coverage']['95%']:.3f}")
            res.setdefault(ds, {})[tag] = dict(n=len(common), median=float(np.median(a)), mean=float(a.mean()),
                                              change_pct=float((np.median(a) / np.median(b) - 1) * 100), cov95=cal["coverage"]["95%"])
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    {"run": cmd_run, "table": cmd_table}[sys.argv[1]]()
