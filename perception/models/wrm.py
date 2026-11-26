"""Weighted-residual-method / moving-least-squares deformation field (Hu et al. IJRR 2026, Eq. 4.1)."""
import numpy as np


def wrm_matrix(Xt, src_idx, D, R, ridge=1e-3):
    """Psi (n_targets, S): row k = MLS shape vector at target k from source nodes src_idx.
    Xt: (n,3) positions (targets are all rows); D: (n,n) distances; R: compact support radius."""
    n = len(Xt)
    Ps = np.hstack([np.ones((len(src_idx), 1)), Xt[src_idx]])
    Z = D[:, src_idx]
    W = np.where(np.isfinite(Z), np.clip(1 - (Z / R) ** 2, 0, None) ** 3, 0.0)
    M = np.einsum("ks,si,sj->kij", W, Ps, Ps)
    tr = np.trace(M, axis1=1, axis2=2)[:, None, None]
    M = M + ridge * tr * np.eye(4) + 1e-12 * np.eye(4)
    xk = np.hstack([np.ones((n, 1)), Xt])
    a = np.linalg.solve(M, xk[..., None])[..., 0]
    Psi = np.einsum("ki,si,ks->ks", a, Ps, W)
    Psi[W.sum(1) < 1e-9] = 0.0
    return Psi
