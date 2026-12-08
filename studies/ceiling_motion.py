"""Ceiling test (8 Dec 2026): on TODAY's system, how much could ANY better motion model gain?

The remaining hidden error (and wrong layer) comes from hidden points drifting while unseen (A2 / C1, 8 Dec). The
30 Nov floor test (studies/phase5_floor.py) said a perfect motion model would cut hidden error ~46-52%, but on the old
system (simulated tracker, velocity model, VR pilot subsets). Re-run on the current system: dev 70, TAPNext++ +
sceptical (real tracker), the shipped SDK model setting.

Arms (the learned transition, PFTransition, replaced; everything else unchanged, as in phase5_floor.py):
  P0   perfect motion: every member moves by the TRUE displacement of each particle (x_t - x_{t-1}); no hidden model
  P1   perfect motion + N(0, 0.1^2) per coordinate per step (a very good but imperfect model); no hidden model
  P0M  perfect motion + the hidden-state model (A1 + resample 0.25 + gates): does the model still add on top?
References (same dev garments, same seeds, already run today): none = no model, learned motion
(studies/results/fold_verdict.json dev); base = A1 + gates (studies/results/a2_veto.json dev_base).

Reading (pre-set, as in the 5 Dec note): if P0 cuts the median hidden error vs base by >= 25% on both protocols, a
better motion model is worth pursuing (next: candidates + a keep / replace / augment document). If < 25%, the effort
goes elsewhere (observations: real camera, point tracker, shape prior). P1 shows how much of the ceiling survives a
realistic error.
Results: studies/results/ceiling_motion.json; log studies/ceiling_motion_log.txt.
Usage: python -I studies/ceiling_motion.py run | table
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_model as H
import acc_plan as A                     # registers the A1 weights in H.MODEL
from perception.filters import transitions

RES = os.path.join(H.ROOT, "studies", "results", "ceiling_motion.json")
TAG = "TAPNext++ + sceptical"
ARMS = [("P0", 0.0, None), ("P1", 0.1, None), ("P0M", 0.0, "A1")]
MODE = {"s": "off"}
_orig = transitions.PFTransition.__call__


def _patched(self, ens, ensp, ep, t):
    s = MODE["s"]
    if s == "off":
        return _orig(self, ens, ensp, ep, t)
    rng = np.random.default_rng(1000003 * t + len(ens))
    return ens + (ep.X[t] - ep.X[t - 1])[None] + s * rng.standard_normal(ens.shape)


transitions.PFTransition.__call__ = _patched


def load():
    return json.load(open(RES)) if os.path.exists(RES) else {}


def run_all():
    res = load()
    for name, s, arm in ARMS:
        for ds in ("vr_mid", "vr_start"):
            key = f"{name}_{ds}"
            if key in res:
                continue
            H.PLUG_MODE = "resample"; H.GATE_MIN_OBS, H.GATE_GAP = (10, 1.0) if arm else (0, np.inf)
            MODE["s"] = s
            try:
                rows, wl = H.tracker_run(arm, 0.25 if arm else 0.0, ds, TAG, "dev", name_extra=f"_ceil_{name}")
            finally:
                MODE["s"] = "off"
            res[key] = dict(per_clip=[r["err_hidden"] for r in rows], wrong_layer=wl,
                            cover95=float(np.nanmean([r.get("cover95", np.nan) for r in rows])))
            json.dump(res, open(RES, "w"), indent=1)
            print(f"{key}: median hidden {np.median(res[key]['per_clip']):.3f} wrong layer {wl:.1%} cover {res[key]['cover95']:.2f}", flush=True)


def table():
    res = load()
    fv = json.load(open(os.path.join(H.ROOT, "studies", "results", "fold_verdict.json")))["dev"]
    a2 = json.load(open(os.path.join(H.ROOT, "studies", "results", "a2_veto.json")))["dev_base"]
    out = {}
    for ds in ("vr_mid", "vr_start"):
        ref = {"none (learned motion, no model)": fv[f"none_{ds}"], "base (A1 + gates)": a2[ds]}
        rows = dict(ref, **{n: res[f"{n}_{ds}"] for n, _, _ in ARMS if f"{n}_{ds}" in res})
        bm = np.median(a2[ds]["per_clip"]); bw = a2[ds]["wrong_layer"]
        print(f"\n=== {ds} (dev 70, TAPNext++ + sceptical) ===")
        out[ds] = {}
        for k, v in rows.items():
            m = float(np.median(v["per_clip"])); d = m / bm - 1; dw = v["wrong_layer"] / bw - 1
            out[ds][k] = dict(median=m, vs_base=d, wrong_layer=v["wrong_layer"], wl_vs_base=dw, mean=float(np.mean(v["per_clip"])))
            print(f"  {k:34s} median {m:.3f} ({d:+.1%} vs base)  mean {np.mean(v['per_clip']):.3f}  wrong layer {v['wrong_layer']:.1%} ({dw:+.1%})")
    if all(f"P0_{ds}" in res for ds in ("vr_mid", "vr_start")):
        big = all(out[ds]["P0"]["vs_base"] <= -0.25 for ds in ("vr_mid", "vr_start"))
        out["reading"] = "better motion model worth pursuing (ceiling >= 25%)" if big else "ceiling < 25%: effort goes elsewhere"
        print(f"\nREADING: {out['reading']}")
    res["table"] = out; json.dump(res, open(RES, "w"), indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        run_all(); table()
    else:
        table()
