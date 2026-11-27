"""Hu et al. (IJRR 2026) EKF for invisible deformation, in linear form.

The covariance is shared across the three axes.
- State: [node positions; node displacements].
- Transition: WRM/MLS interpolation of node displacements from the visible nodes and the
  grippers, using geodesic distance on the surface graph.
- Hidden nodes get process noise scaled by kappa (Hu et al.: "smaller covariance").

gripper_mode = "extra": each active gripper is an extra source node, attached to its nearest
node at grasp time. Used for the simulator and VR, as in p6_combined / vrf_pipeline.
gripper_mode = "node": the grippers ARE cloth nodes (the DOT held corners), as in
experiments/hu_ekf.py.
"""
import numpy as np
from ..models.wrm import wrm_matrix


def run(ep, D, rec, q, R=2.0, kappa=0.5, r_obs=0.1, gripper_mode="extra"):
    Q, Z, t0 = ep.Q, ep.Z, ep.t0
    I, Zq = np.eye(Q), np.zeros((Q, Q))
    Xs = np.vstack([Z[t0], np.zeros((Q, 3))])
    P = np.block([[r_obs ** 2 * I, Zq], [Zq, (3 * q) ** 2 * I]])
    near = {}
    for t in range(t0 + 1, ep.L):
        vp = ep.V[t - 1]
        vidx = np.flatnonzero(vp)
        pos = Xs[:Q]
        if gripper_mode == "node":
            gn = ep.meta["grip_nodes"]
            src = np.concatenate([vidx, gn])
            Pn = pos.copy()
            Pn[gn] = ep.g[t - 1]
            Psi = wrm_matrix(Pn, src, D, R)
            A = np.zeros((Q, Q))
            A[:, vidx] = Psi[:, :len(vidx)]
            Bg = Psi[:, len(vidx):] @ (ep.g[t] - ep.g[t - 1])
        else:
            act = [h for h in range(ep.g.shape[1]) if ep.gf[t - 1, h] and ep.gf[t, h]]
            for h in list(near):
                if h not in act:
                    near.pop(h)
            if act:
                for h in act:
                    if h not in near:
                        near[h] = int(np.argmin(np.linalg.norm(pos - ep.g[t - 1, h], axis=1)))
                Dg = np.array([np.linalg.norm(ep.g[t - 1, h] - pos[near[h]]) + D[near[h]] for h in act])
                Gm = np.zeros((len(act), len(act))) + 1e9
                np.fill_diagonal(Gm, 0)
                Da = np.block([[D, Dg.T], [Dg, Gm]])
                Pa = np.vstack([pos, ep.g[t - 1, act]])
                Psi = wrm_matrix(Pa, np.concatenate([vidx, Q + np.arange(len(act))]), Da, R)[:Q]
                A = np.zeros((Q, Q))
                A[:, vidx] = Psi[:, :len(vidx)]
                Bg = Psi[:, len(vidx):] @ (ep.g[t, act] - ep.g[t - 1, act])
            else:
                A = np.zeros((Q, Q))
                A[:, vidx] = wrm_matrix(pos, vidx, D, R)
                Bg = np.zeros((Q, 3))
        F = np.block([[I, A], [Zq, A]])
        Dq = np.diag(np.where(vp, 1.0, kappa)) * q ** 2
        Xs = F @ Xs + np.vstack([Bg, Bg])
        P = F @ P @ F.T + np.block([[Dq, Dq], [Dq, Dq]])
        P = 0.5 * (P + P.T)
        vis = ep.V[t]
        idx = np.flatnonzero(vis)
        new = np.flatnonzero(vis & ~ep.V[t - 1])
        if len(new):
            rec.reobs(t, new, Xs[new], np.diag(P)[new, None, None] * np.eye(3)[None], Z[t, new])
        if len(idx):
            HP = P[idx]
            Sm = HP[:, idx] + r_obs ** 2 * np.eye(len(idx))
            K = np.linalg.solve(Sm, HP).T
            Xs = Xs + K @ (Z[t, idx] - Xs[idx])
            P = P - K @ HP
            P = 0.5 * (P + P.T)
        rec.frame(t, Xs[:Q], np.diag(P)[:Q, None, None] * np.eye(3)[None], ep.X[t], vis)
    return rec
