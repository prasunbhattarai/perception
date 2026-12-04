"""RL research R6, step 2: does visual re-identification separate correct from wrong tracker observations where the
forecast cannot (z in 3–6, 47% correct)? Joins the appearance features (rl_reid_features.py) to the claims logged under
today's gate (rl_learned_gate.py collect: per frame t > t0, claims in index order) and reports AUC of ncc_query,
ncc_prev and the forecast statistic z, overall and per z band.
DECISION RULE (written before): AUC of the best appearance feature >= 0.75 in the z 3–6 band -> retrain the learned gate
with these features (same CV protocol as R2/R3); < 0.65 -> appearance at this patch size does not carry the missing
evidence, stop this thread.
Usage: python -I studies/rl_reid_check.py
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
from perception.data import vr

STEP2 = os.path.join(ROOT, "studies", "results", "step2")
REID = os.path.join(ROOT, "studies", "results", "rl_reid")
FEAT = os.path.join(ROOT, "studies", "results", "rl_learned_gate")
OUT = os.path.join(ROOT, "studies", "results", "rl_reid_check.json")


def auc(y, s):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)) if n1 and n0 else None


def joined(ds):
    prot = "mid" if ds == "vr_mid" else "start"
    d = vr.load("dev"); F = dict(np.load(os.path.join(FEAT, f"features_{ds}.npz")))
    rows = []
    for e in range(len(d["X"])):
        key = f"ep{e}"; name = str(d["names"][e])
        fr = os.path.join(REID, f"{name}.npz")
        if key not in F or not os.path.exists(fr):
            continue
        R = np.load(fr); obs = np.load(os.path.join(STEP2, f"tapnextpp__{name}__pattern__{prot}_obs.npz"))
        P, V = obs["P"].astype(np.float64), obs["vis"].astype(bool)
        q, pv = R[f"ncc_query_{prot}"], R[f"ncc_prev_{prot}"]
        nq, npv = [], []
        for k in range(1, len(V)):
            idx = np.flatnonzero(V[k] & np.isfinite(P[k, :, 0]))
            nq.append(q[k, idx]); npv.append(pv[k, idx])
        nq, npv = np.concatenate(nq), np.concatenate(npv)
        A = F[key]
        if len(A) != len(nq):
            print(f"skip {name}: {len(A)} logged claims vs {len(nq)}"); continue
        rows.append(np.c_[A[:, 0], A[:, 9], nq, npv])
    return np.concatenate(rows)


def main():
    res = {}
    for ds in ("vr_mid", "vr_start"):
        J = joined(ds); z, y, nq, npv = J[:, 0], J[:, 1].astype(int), J[:, 2], J[:, 3]
        r = dict(claims=int(len(J)))
        for lo, hi in ((0, 1e9), (0, 1), (1, 3), (3, 6), (6, 1e9)):
            m = (z >= lo) & (z < hi)
            r[f"z{lo:g}-{hi:g}"] = dict(n=int(m.sum()), correct=float(y[m].mean()), auc_ncc_query=auc(y[m], nq[m]),
                                        auc_ncc_prev=auc(y[m], npv[m]), auc_minus_z=auc(y[m], -z[m]),
                                        auc_ncc_sum=auc(y[m], nq[m] + npv[m]))
        res[ds] = r
        print(ds, json.dumps(r, indent=1), flush=True)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
