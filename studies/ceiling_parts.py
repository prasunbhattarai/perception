"""Ceiling decomposition (8 Dec 2026): of the -36% that PERFECT motion would give (studies/ceiling_motion.py), how much
could a REALISTIC model reach, and what kind of model?

Partial oracles. The learned transition runs as usual, then one oracle correction is applied to the HIDDEN particles
(dataset visibility at t). No hidden-state model, dev 70, TAPNext++ + sceptical (the same as arm P0 of
ceiling_motion.py):
  EARLY  true displacement only while a particle has been hidden <= 5 frames (learned after): is the damage done at
         the start of a hidden stretch?
  LATE   true displacement only after 5 frames hidden
  RIGID  ONE rigid transform per frame (Kabsch: learned ensemble mean of the hidden set -> truth), applied to every
         member's hidden particles: 6 numbers per frame
  LAP6   the smoothest correction: the residual truth - learned mean on hidden particles, least-squares projected on
         the 6 lowest Laplacian modes of the particle graph (kNN 6 on the frame-0 shape): 18 numbers per frame
  LAP24  the same with 24 modes: 72 numbers per frame
  LAP6V  (added 8 Dec 23:40, go-check for the "global low-mode analysis" in research_notes/Motion model for hidden
         cloth/low_dim_model_error.md) like LAP6, but the 6 coefficients are fitted on the VISIBLE particles' true
         residual (what a real system could estimate), with the graph prior as ridge (weight lambda_k + 0.05), and
         applied to the hidden particles. Go if it captures >= 50% of LAP6's gain on VR-mid (pre-set in that note).

Reading (pre-set): share of the ceiling captured = (none - arm) / (none - P0) on median hidden error, where none =
learned motion and no model (fold_verdict dev). If RIGID or LAP6 captures >= 50% on both protocols, the missing
correction is LOW-DIMENSIONAL. A model only has to get a few numbers per frame right, from the grippers and the
visible cloth, which is learnable. If only LAP24 or more does, a dense better dynamics model is needed.
EARLY vs LATE says where the error is created.
Results: studies/results/ceiling_parts.json; log studies/ceiling_parts_log.txt. Usage: python -I studies/ceiling_parts.py run | table
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_model as H
from perception.filters import transitions

RES = os.path.join(H.ROOT, "studies", "results", "ceiling_parts.json")
TAG = "TAPNext++ + sceptical"
ARMS = ["EARLY", "LATE", "RIGID", "LAP6", "LAP24", "LAP6V"]
MODE = {"s": "off"}; CACHE = {}
_orig = transitions.PFTransition.__call__


def kabsch(A, B):
    ca, cb = A.mean(0), B.mean(0); U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    d = np.sign(np.linalg.det(Vt.T @ U.T)); D = np.diag([1, 1, d]); R = Vt.T @ D @ U.T
    return R, cb - ca @ R.T


def modes(ep, K):
    if CACHE.get("ep") is not ep:                   # new episode: drop modes of the previous one (id() can be reused)
        CACHE.clear(); CACHE["ep"] = ep
    key = (id(ep), K)
    if key not in CACHE:
        from scipy.spatial import cKDTree
        X0 = ep.X[0]; Q = len(X0); _, nb = cKDTree(X0).query(X0, 7)
        W = np.zeros((Q, Q))
        for i in range(Q):
            W[i, nb[i, 1:]] = 1.0
        W = np.maximum(W, W.T); L = np.diag(W.sum(1)) - W
        w, U = np.linalg.eigh(L); CACHE[key] = U[:, :K]; CACHE[key + ("w",)] = w[:K]
    return CACHE[key]


def hidden_for(ep, t):
    V = ep.V[: t + 1]; tau = np.zeros(V.shape[1], int)
    for k in range(t, -1, -1):                      # frames since last visible (dataset visibility), up to t
        still = ~V[k] & (tau == t - k)
        tau[still] += 1
    return tau


def _patched(self, ens, ensp, ep, t):
    s = MODE["s"]
    nxt = _orig(self, ens, ensp, ep, t)
    if s == "off":
        return nxt
    hid = ~ep.V[t]
    if not hid.any():
        return nxt
    true = ens + (ep.X[t] - ep.X[t - 1])[None]
    nxt = nxt.copy()
    if s in ("EARLY", "LATE"):
        tau = hidden_for(ep, t)
        sel = hid & ((tau <= 5) if s == "EARLY" else (tau > 5))
        nxt[:, sel] = true[:, sel]
    elif s == "RIGID":
        if hid.sum() >= 3:
            R, T = kabsch(nxt.mean(0)[hid], ep.X[t][hid])
            nxt[:, hid] = nxt[:, hid] @ R.T + T
    elif s == "LAP6V":
        vis = ep.V[t]
        if vis.sum() >= 10:
            Ba = modes(ep, 6); lam = CACHE[(id(ep), 6, "w")]
            Bv = Ba[vis]; r = ep.X[t][vis] - nxt.mean(0)[vis]
            c = np.linalg.solve(Bv.T @ Bv + np.diag(lam + 0.05), Bv.T @ r)     # ridge = graph prior on coefficients
            nxt[:, hid] += (Ba[hid] @ c)[None]
    else:
        B = modes(ep, int(s[3:]))[hid]                                  # (h, K)
        r = ep.X[t][hid] - nxt.mean(0)[hid]                              # (h, 3)
        c, *_ = np.linalg.lstsq(B, r, rcond=None)
        nxt[:, hid] += (B @ c)[None]
    return nxt


transitions.PFTransition.__call__ = _patched


def load():
    return json.load(open(RES)) if os.path.exists(RES) else {}


def run_all():
    res = load()
    H.PLUG_MODE = "resample"; H.GATE_MIN_OBS, H.GATE_GAP = 0, np.inf
    for name in ARMS:
        for ds in ("vr_mid", "vr_start"):
            key = f"{name}_{ds}"
            if key in res:
                continue
            MODE["s"] = name; CACHE.clear()
            try:
                rows, wl = H.tracker_run(None, 0.0, ds, TAG, "dev", name_extra=f"_ceilp_{name}")
            finally:
                MODE["s"] = "off"
            res[key] = dict(per_clip=[r["err_hidden"] for r in rows], wrong_layer=wl,
                            cover95=float(np.nanmean([r.get("cover95", np.nan) for r in rows])))
            json.dump(res, open(RES, "w"), indent=1)
            print(f"{key}: median hidden {np.median(res[key]['per_clip']):.3f} wrong layer {wl:.1%}", flush=True)


def table():
    res = load()
    fv = json.load(open(os.path.join(H.ROOT, "studies", "results", "fold_verdict.json")))["dev"]
    cm = json.load(open(os.path.join(H.ROOT, "studies", "results", "ceiling_motion.json")))
    out = {}
    for ds in ("vr_mid", "vr_start"):
        n = np.median(fv[f"none_{ds}"]["per_clip"]); p = np.median(cm[f"P0_{ds}"]["per_clip"])
        print(f"\n=== {ds}: none {n:.3f}, perfect motion {p:.3f} (ceiling {p / n - 1:+.1%}) ===")
        out[ds] = {}
        for a in ARMS:
            if f"{a}_{ds}" not in res:
                continue
            m = float(np.median(res[f"{a}_{ds}"]["per_clip"])); share = (n - m) / (n - p)
            out[ds][a] = dict(median=m, vs_none=m / n - 1, ceiling_share=share, wrong_layer=res[f"{a}_{ds}"]["wrong_layer"])
            print(f"  {a:6s} median {m:.3f} ({m / n - 1:+.1%} vs none)  captures {share:.0%} of the ceiling  wrong layer {res[f'{a}_{ds}']['wrong_layer']:.1%}")
    if all(a in out.get(ds, {}) for ds in ("vr_mid", "vr_start") for a in ("RIGID", "LAP6")):
        low = any(all(out[ds][a]["ceiling_share"] >= 0.5 for ds in ("vr_mid", "vr_start")) for a in ("RIGID", "LAP6"))
        out["reading"] = "missing correction is LOW-dimensional" if low else "low-dimensional oracles capture < 50%: dense dynamics needed"
        print(f"\nREADING: {out['reading']}")
    res["table"] = out; json.dump(res, open(RES, "w"), indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        run_all(); table()
    else:
        table()
