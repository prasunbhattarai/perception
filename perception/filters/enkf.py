"""Stochastic ensemble Kalman filter.

Components:
- graph-correlated process noise;
- Gaspari-Cohn covariance localisation on geodesic distance;
- multiplicative inflation;
- optional inextensibility pseudo-observations.

The random-number order is identical to the 26 Nov code (experiments/p6_combined.run_enkf).
"""
import numpy as np
from ..graphs import laplacian_cov, gaspari_cohn


def run(ep, trans, rng, rec, q, E_noise=None, E_inext=None, sig_l=0.15, infl=1.05, filt=True,
        loc_D=None, loc_c=3.0, ne=48, r_obs=0.1):
    Q, Z, t0 = ep.Q, ep.Z, ep.t0
    Lc = np.linalg.cholesky(laplacian_cov(Q, E_noise) + 1e-9 * np.eye(Q))
    ens = Z[t0][None] + r_obs * rng.standard_normal((ne, Q, 3))
    ensp = ens.copy()
    rest = None
    if E_inext is not None and len(E_inext):
        a, b = E_inext[:, 0], E_inext[:, 1]
        rest = np.linalg.norm(Z[t0, a] - Z[t0, b], axis=1)
    rho = gaspari_cohn(np.where(np.isfinite(loc_D), loc_D, 1e9) / loc_c) if loc_D is not None else None
    for t in range(t0 + 1, ep.L):
        nxt = trans(ens, ensp, ep, t)
        w = q * np.einsum("ij,njk->nik", Lc, rng.standard_normal((ne, Q, 3)))
        ensp, ens = ens, nxt + w
        m = ens.mean(0)
        ens = m + infl * (ens - m)
        vis = ep.V[t]
        idx = np.flatnonzero(vis)
        new = np.flatnonzero(vis & ~ep.V[t - 1])                 # re-observed now (no RNG used)
        if len(new):
            pm = ens[:, new].mean(0); pd = ens[:, new] - pm
            rec.reobs(t, new, pm, np.einsum("nqi,nqj->qij", pd, pd) / (ne - 1), Z[t, new])
        if not filt:                                     # model alone: visible nodes reset to observations
            ens[:, idx] = Z[t, idx]
        else:
            Hx = [ens[:, idx].reshape(ne, -1)]
            zz = [Z[t, idx].ravel()]
            rr = [np.full(3 * len(idx), r_obs ** 2)]
            if rest is not None:
                Hx.append(np.linalg.norm(ens[:, a] - ens[:, b], axis=2))
                zz.append(rest)
                rr.append(np.full(len(rest), sig_l ** 2))
            Hx, zz, rr = np.concatenate(Hx, 1), np.concatenate(zz), np.concatenate(rr)
            if len(zz):
                Xa = ens.reshape(ne, -1)
                Xa_, Ha_ = Xa - Xa.mean(0), Hx - Hx.mean(0)
                PHt = Xa_.T @ Ha_ / (ne - 1)
                Sm = Ha_.T @ Ha_ / (ne - 1)
                if rho is not None:                      # observations are located at their node
                    oloc = np.concatenate([np.repeat(idx, 3)] + ([a] if rest is not None else []))
                    sloc = np.repeat(np.arange(Q), 3)
                    PHt = PHt * rho[np.ix_(sloc, oloc)]
                    Sm = Sm * rho[np.ix_(oloc, oloc)]
                Sm = Sm + np.diag(rr)
                K = np.linalg.solve(Sm, PHt.T).T
                pert = zz[None] + np.sqrt(rr)[None] * rng.standard_normal((ne, len(zz)))
                ens = (Xa + (pert - Hx) @ K.T).reshape(ne, Q, 3)
        m = ens.mean(0)
        d = ens - m
        cov = np.einsum("nqi,nqj->qij", d, d) / (ne - 1) if filt else None
        rec.frame(t, m, cov, ep.X[t], vis)
    return rec
