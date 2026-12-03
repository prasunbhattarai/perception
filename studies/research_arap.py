"""Research check (3 Dec 2026): can a hidden particle's IN-PLANE position be recovered by rigid extrapolation from
visible particles on the same patch of cloth? (research_geom: 79% of wrong-layer squared error is in-plane drift of
buried cloth in stacks 0.7 spacings apart; identity inputs could not fix it.)
For each hidden particle i and frame t: visible particles j with along-cloth distance G_ij <= r; Kabsch (rotation +
translation, no scale) from their FLAT template positions (frame 0) to their current positions; predict
x_i = R r_i + t. Current positions of the visible particles: the filter's analysis mean (realistic) or the truth
(oracle). Fit residual (RMS) is the confidence; a selector uses the extrapolation when residual < tau and >= 4
neighbours, else the filter mean.
Also isometry check: ratio |x_i - x_j| / G_ij for truth and filter mean (compression = ratio < 1 is NOT caught by
tethers, which only forbid ratio > 1).
Prediction (written before the run): oracle selector -5% to -15%, realistic -3% to -10% on VR-mid.
Go rule: realistic selector >= 4% better on VR-mid (mean over particle-frames) -> build as an EnKF pseudo-observation.
v2 (ARAP_TWO_PANEL=1, added after the first smoke: tracked-only anchors cover 0.1-14% of hidden particle-frames):
anchors from both panels, true positions; an upper bound for 'track newly visible cloth too' (needs labels for new
points: simulated tracker, or a canonical-coordinate network on real video).
Usage: python -I studies/research_arap.py [episodes]
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
from perception.data import vr
from perception.harness.runner import run
import step4_layers as S4

RADII = (2.0, 3.0, 5.0); TAUS = (0.1, 0.2, 0.3, 0.5)
TWO = os.environ.get("ARAP_TWO_PANEL") == "1"   # v2: anchors = ALL visible particles of BOTH panels (true positions, as a
                                                # tracker that also follows newly visible back-panel points would give),
                                                # neighbourhood by in-plane distance in the flat layout


def kabsch(P, Q):
    """rigid P -> Q; returns R, t, rms."""
    pc, qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    dd = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, dd]) @ U.T
    res = np.sqrt((((P - pc) @ R.T + qc - Q) ** 2).sum(1).mean())
    return R, qc - pc @ R.T, res


def main(n):
    d = vr.load("dev"); orig = vr.build; acc = []; iso = []

    def build(dd, e, protocol, rng):
        ep = orig(dd, e, protocol, rng)
        if ep is None:
            return None
        nodes = np.asarray(ep.meta["nodes"]); Xf = dd["X"][e].astype(np.float64)
        G = dd["geo"][e].astype(np.float64); G = np.where(np.isfinite(G), G, G[np.isfinite(G)].max())
        Gn = G[np.ix_(nodes, nodes)]; rest = Xf[0][nodes]
        visf = dd["vis"][e].astype(bool); R0 = Xf[0]
        Dxy = np.linalg.norm(R0[nodes][:, None, :2] - R0[None, :, :2], axis=-1)       # tracked x all, flat in-plane

        def inspect(t, ens):
            V = ep.V[t]; hid = np.flatnonzero(~V); vis = np.flatnonzero(V)
            if not len(hid) or len(vis) < 4:
                return
            m = ens.mean(0); Xt = ep.X[t]
            if TWO:
                va = np.flatnonzero(visf[t]); Xa = Xf[t]
                for i in hid:
                    row = [np.linalg.norm(m[i] - Xt[i])]
                    for r in RADII:
                        nb = va[Dxy[i, va] <= r]
                        if len(nb) < 4:
                            row += [np.nan] * 4; continue
                        R, tt, res_ = kabsch(R0[nb], Xa[nb])
                        e_ = np.linalg.norm(R0[nodes[i]] @ R.T + tt - Xt[i])
                        row += [e_, res_, e_, res_]
                    acc.append(row)
                return
            for i in hid:
                row = [np.linalg.norm(m[i] - Xt[i])]
                for r in RADII:
                    nb = vis[Gn[i, vis] <= r]
                    if len(nb) < 4:
                        row += [np.nan] * 4; continue
                    for cur in (m, Xt):
                        R, tt, res = kabsch(rest[nb], cur[nb])
                        row += [np.linalg.norm(rest[i] @ R.T + tt - Xt[i]), res]
                acc.append(row)
                nb = vis[(Gn[i, vis] <= 3) & (Gn[i, vis] > 0.5)]
                if len(nb):
                    g = Gn[i, nb]
                    iso.append([np.median(np.linalg.norm(Xt[nb] - Xt[i], axis=1) / g), np.median(np.linalg.norm(m[nb] - m[i], axis=1) / g)])
        ep.meta["inspect"] = inspect
        return ep
    vr.build = build
    res = {}
    for (ds, tag), cfg in S4.configs().items():
        if tag != "TAPNext++ + sceptical":
            continue
        acc.clear(); iso.clear()
        run(dataclasses.replace(cfg, name=f"rarap_{ds}", episodes=list(range(n))), data=d)
        A = np.array(acc); base = A[:, 0]; out = dict(n=len(A), filter_mean_err=float(base.mean()))
        for k, r in enumerate(RADII):
            er, rr, eo, ro = A[:, 1 + 4 * k], A[:, 2 + 4 * k], A[:, 3 + 4 * k], A[:, 4 + 4 * k]
            ok = np.isfinite(er)
            o = dict(coverage=float(ok.mean()), extrap_real_err_where_ok=float(er[ok].mean()), filter_err_where_ok=float(base[ok].mean()),
                     extrap_oracle_err_where_ok=float(eo[ok].mean()))
            for tau in TAUS:
                for lab, e_, r_ in (("real", er, rr), ("oracle", eo, ro)):
                    use = ok & (r_ < tau)
                    comb = np.where(use, e_, base)
                    o[f"{lab}_tau{tau}"] = dict(used=float(use.mean()), change=float(comb.mean() / base.mean() - 1),
                                                 err_used_extrap=float(e_[use].mean()) if use.any() else None,
                                                 err_used_filter=float(base[use].mean()) if use.any() else None)
            out[f"r{r}"] = o
        I = np.array(iso) if iso else np.full((1, 2), np.nan)
        out["isometry_ratio_truth"] = [float(x) for x in np.percentile(I[:, 0], [10, 50, 90])]
        out["isometry_ratio_filter"] = [float(x) for x in np.percentile(I[:, 1], [10, 50, 90])]
        res[ds] = out
        print(ds, json.dumps(out, indent=1), flush=True)
        json.dump(res, open(os.path.join(ROOT, "studies", "results", "research_arap_two.json" if TWO else "research_arap.json"), "w"), indent=1)
    vr.build = orig


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 70)
