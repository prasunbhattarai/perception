"""Diagnose R2: where do the learned gate (held-out fold model, p >= 0.5) and today's sceptical gate (GRF: reject if
distance > clip(3*sqrt(var + r^2), 0.5, 3) or report > 0.5 in front) disagree, and are those observations good?
Uses the claims logged under GRF (features + label 'within 1 spacing of truth')."""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np, torch
import rl_learned_gate as G
R2 = 0.2 ** 2
out = {}
for ds in ("vr_mid", "vr_start"):
    D = dict(np.load(os.path.join(G.DATA, f"features_{ds}.npz")))
    rows = []
    for k, test in enumerate(G.folds()):
        net = G.load_net(os.path.join(G.DATA, f"gate_fold{k}.pt"))
        A = np.concatenate([a for e, a in D.items() if int(e[2:]) in test])
        with torch.no_grad():
            p = torch.sigmoid(net(torch.as_tensor(A[:, :G.NF], dtype=torch.float32))).numpy()[:, 0]
        sd, dist, front, y = A[:, 2], A[:, 3], A[:, 1], A[:, G.NF].astype(bool)
        grf = (dist <= np.clip(3 * np.sqrt(sd ** 2 + R2), 0.5, 3.0)) & (front <= 0.5)
        rows.append(np.c_[grf, p >= 0.5, y, dist, A[:, 4], A[:, 5]])
    R = np.concatenate(rows); grf, lrn, y, dist, reap, since = R[:, 0] > 0, R[:, 1] > 0, R[:, 2] > 0, R[:, 3], R[:, 4] > 0, R[:, 5]
    def cell(m):
        return dict(share_of_claims=float(m.mean()), good=float(y[m].mean()) if m.any() else None,
                    median_dist=float(np.median(dist[m])) if m.any() else None, reappearing=float(reap[m].mean()) if m.any() else None)
    out[ds] = dict(claims=int(len(R)), grf_accept=float(grf.mean()), learned_accept=float(lrn.mean()),
                   both_accept=cell(grf & lrn), learned_only=cell(lrn & ~grf), grf_only=cell(grf & ~lrn), both_reject=cell(~grf & ~lrn),
                   bad_accepted_grf=float((grf & ~y).mean()), bad_accepted_learned=float((lrn & ~y).mean()),
                   good_rejected_grf=float((~grf & y).mean()), good_rejected_learned=float((~lrn & y).mean()))
    print(ds, json.dumps(out[ds], indent=1))
json.dump(out, open(os.path.join(ROOT, "studies", "results", "rl_gate_diagnose.json"), "w"), indent=1)
