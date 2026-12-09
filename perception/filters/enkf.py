"""Stochastic ensemble Kalman filter.

Baseline components:
- graph-correlated process noise;
- Gaspari-Cohn covariance localisation on geodesic distance;
- multiplicative inflation;
- optional inextensibility pseudo-observations (F12).

The random-number order is identical to the 26 Nov code (experiments/p6_combined.run_enkf). With
every Phase-2 switch off, the filter reproduces the reference results exactly.

Phase-2 switches (none of them consume random numbers):
  F1 free_space : a hidden particle cannot be IN FRONT of the observed surface. The surface
                  is the depth map of the visible observations, splatted. After the update,
                  each member's hidden particles with z < D(u, v) - margin are moved back
                  along their camera ray to depth D - margin. Particles under an active
                  gripper or hand (arm occlusion) are exempt.
  F2 depth_order: a hidden particle i lying behind visible particle j at the same pixel is on
                  a different layer. Localisation rho[i, j] is set to 0 for that frame, so
                  j's observation cannot "correct" i.
  F4 hetero     : process noise grows with each particle's geodesic distance to the nearest
                  visible particle: g_i = 1 + b * min(d_i, dmax) / d0. Visible particles get g = 1.
  F5 robust     : innovation-driven adaptive inflation (Student-t style). If the mean
                  normalised innovation s > 1, the prior anomalies are scaled by sqrt(min(s, cap)).
"""
import numpy as np
from ..graphs import laplacian_cov, gaspari_cohn
from .. import camera


def _arm_exempt(P, ep, t, arm_r=1.2):
    """P (..., 3) -> bool mask of points under an active gripper/hand (arm occlusion region)."""
    ex = np.zeros(P.shape[:-1], bool)
    for h in range(ep.g.shape[1]):
        if ep.gf[t, h]:
            g = ep.g[t, h]
            ex |= (np.linalg.norm(P[..., :2] - g[:2], axis=-1) < arm_r) & (P[..., 2] > g[2] - 0.5)
    return ex


def run(ep, trans, rng, rec, q, **kw):
    """Run the filter over the whole episode (see run_iter for the arguments). Returns the Recorder."""
    for _ in run_iter(ep, trans, rng, rec, q, **kw):
        pass
    return rec


def run_iter(ep, trans, rng, rec, q, E_noise=None, E_inext=None, sig_l=0.15, infl=1.05, filt=True,
             loc_D=None, loc_c=3.0, ne=48, r_obs=0.1,
             free_space=None, depth_order=None, hetero=None, robust=None, reach=None, obs=None, gpu_update=False):
    """Generator form of the filter (SDK streaming, 3 Dec 2026): processes frames t0+1 .. ep.L-1 in order and yields
    (t, mean (Q,3), covariance (Q,3,3) or None, ensemble (Ne,Q,3)) after each frame. The data of frame t (ep.g, ep.gf,
    the observation model's input) must be in place before the generator is advanced to frame t. Consuming it fully
    is exactly the former run(): same arithmetic, same random-number order.
    obs: None = oracle observations (labelled, dataset visibility). Otherwise an observation model
    (filters.observe.Associator) giving the filter its own visible set and observations each frame;
    the dataset visibility is then used for scoring only."""
    Q, Z, t0 = ep.Q, ep.Z, ep.t0
    vis_prev = ep.V[t0].copy(); lab_prev = vis_prev.copy()
    Lc = np.linalg.cholesky(laplacian_cov(Q, E_noise) + 1e-9 * np.eye(Q))
    ens = Z[t0][None] + r_obs * rng.standard_normal((ne, Q, 3))
    ensp = ens.copy()
    rest = None
    if E_inext is not None and len(E_inext):
        a, b = E_inext[:, 0], E_inext[:, 1]
        rest = np.linalg.norm(Z[t0, a] - Z[t0, b], axis=1)
    rho0 = gaspari_cohn(np.where(np.isfinite(loc_D), loc_D, 1e9) / loc_c) if loc_D is not None else None
    Dgeo = None
    if hetero is not None:
        Dgeo = loc_D if loc_D is not None else np.linalg.norm(Z[t0][:, None] - Z[t0][None], axis=-1)
        Dgeo = np.where(np.isfinite(Dgeo), Dgeo, 1e9)
    Dreach = None
    if reach is not None:
        Dreach = reach.get("D")                     # cloth surface distance (template); fallback: graph geodesic
        if Dreach is None:
            Dreach = loc_D if loc_D is not None else np.linalg.norm(Z[t0][:, None] - Z[t0][None], axis=-1)
    for t in range(t0 + 1, ep.L):
        vis = ep.V[t] if obs is None else vis_prev        # label-free: noise growth uses last frame's matches
        idx = np.flatnonzero(vis)
        nxt = trans(ens, ensp, ep, t)
        if hetero is not None and len(idx):
            d = Dgeo[:, idx].min(1)                                   # distance to nearest visible
            p_ = hetero.get("p", 1.0)
            if p_ == 1.0:                                              # Phase 2 rule, bit-identical
                gmul = np.where(vis, 1.0, 1.0 + hetero["b"] * np.minimum(d, hetero["dmax"]) / hetero["d0"])
            else:                                                      # Phase 5: curved growth (research: d^1.5 - d^2)
                gmul = np.where(vis, 1.0, 1.0 + hetero["b"] * (np.minimum(d, hetero["dmax"]) / hetero["d0"]) ** p_)
            w = q * np.einsum("ij,njk->nik", gmul[:, None] * Lc, rng.standard_normal((ne, Q, 3)))
        else:
            w = q * np.einsum("ij,njk->nik", Lc, rng.standard_normal((ne, Q, 3)))
        ens_tm2 = ensp
        ensp, ens = ens, nxt + w
        if reach is not None and reach.get("observed"):
            ens = _repair_members(ens, rec)
        m = ens.mean(0); ens = m + infl * (ens - m)
        insf = ep.meta.get("inspect_forecast")             # read-only diagnostic hook: forecast ensemble (research_diag)
        if insf is not None:
            insf(t, ens)
        dob = None                           # depth-only pseudo-observations (index, camera depth, variance)
        if obs is None:
            Zt = Z[t]; idx3 = idx
            new = np.flatnonzero(vis & ~ep.V[t - 1])             # re-observed now (no RNG used)
        else:
            out = obs(t, ens, trans)
            vis, Zt = out[0], out[1]
            dob = out[2] if len(out) > 2 else None
            extra = out[3] if len(out) > 3 else {}
            vet = ep.meta.get("veto")                           # A2 (8 Dec 2026): learned model vetoes implausible
            if vet is not None:                                 # re-appearance claims (None elsewhere: unchanged)
                drop = vet(t, ens, vis, Zt, lab_prev)
                if drop is not None and drop.any():
                    vis = vis & ~drop; Zt = np.where(drop[:, None], np.nan, Zt)
            idx = np.flatnonzero(vis)                          # observed in any way (noise growth, free space)
            lab = vis & np.isfinite(Zt[:, 0])                   # observed with a 3-D position (label or match)
            idx3 = np.flatnonzero(lab)
            new = np.flatnonzero(lab & ~lab_prev)               # observed now, not last frame
            vis_prev, lab_prev = vis, lab
        sp = getattr(trans, "base", trans)
        if getattr(getattr(sp, "m", None), "see", False):
            # "see this frame" (Phase 5d): re-predict the step t-1 -> t with this frame's observed positions as input,
            # and move HIDDEN particles by the difference (the physics blend is not re-run; it is stateful)
            seen = (lab if obs is not None else ep.V[t]) & np.isfinite(Zt[:, 0])
            d0 = sp(ensp, ens_tm2, ep, t)
            sp.obs_now = np.where(seen[:, None], Zt, np.nan)
            d1 = sp(ensp, ens_tm2, ep, t)
            sp.obs_now = None
            ens = ens.copy(); ens[:, ~seen] += (d1 - d0)[:, ~seen]
        Zc = Zt
        if obs is not None and "calib" in extra:                # the observation model chooses calibration events
            new = np.flatnonzero(extra["calib"]); Zc = extra["calib_z"]
        if len(new):
            pm = ens[:, new].mean(0); pd = ens[:, new] - pm
            rec.reobs(t, new, pm, np.einsum("nqi,nqj->qij", pd, pd) / (ne - 1), Zc[new])
        obs_buf = None                       # sparse buffer from visible tracked observations (+ owners)
        dense = None                         # dense depth camera image: (D, nearest-cloth index)
        if (free_space is not None or depth_order is not None) and len(idx):
            obs_buf = camera.depth_buffer(Zt[idx3], (free_space or depth_order).get("splat_px", 2.5))
            cam = ep.meta.get("depth")
            if cam is not None and (free_space or depth_order).get("mode", "sparse") != "sparse":
                dense = cam(t)
        if not filt:
            ens[:, idx3] = Zt[idx3]
        else:
            rho = rho0
            if depth_order is not None and obs_buf is not None and rho0 is not None:
                hid = np.flatnonzero(~vis)
                if len(hid):
                    mh = ens[:, hid].mean(0)
                    Dm, own, ins = camera.lookup(*obs_buf, mh)
                    if dense is not None:                          # behind the REAL surface at that pixel
                        Dm, _, _ = camera.lookup(dense[0], np.zeros(len(dense[0]), int), mh)
                    behind = ins & (own >= 0) & (mh[:, 2] > Dm + depth_order["margin"]) & ~_arm_exempt(mh, ep, t)
                    if behind.any():
                        rho = rho0.copy()
                        hi, vj = hid[behind], idx3[own[behind]]
                        rho[hi, vj] = 0.0; rho[vj, hi] = 0.0
            if robust is not None and len(idx3):
                # adaptive inflation of the OBSERVED components only (hidden ones would compound
                # frame after frame because nothing pulls them back): lambda = excess innovation
                # variance / forecast variance, clipped to [1, cap]
                Hv = ens[:, idx3].reshape(ne, -1)
                nu2 = (Zt[idx3].ravel() - Hv.mean(0)) ** 2
                lam = (nu2.mean() - r_obs ** 2) / max(Hv.var(0, ddof=1).mean(), 1e-12)
                lam = float(np.clip(lam, 1.0, robust["cap"]))
                if lam > 1:
                    mv = ens[:, idx3].mean(0); ens[:, idx3] = mv + np.sqrt(lam) * (ens[:, idx3] - mv)
            Hx = [ens[:, idx3].reshape(ne, -1)]; zz = [Zt[idx3].ravel()]; rr = [np.full(3 * len(idx3), r_obs ** 2)]
            if obs is not None and extra.get("obs_var_scale") is not None:     # per-observation trust (RL research R3)
                rr = [np.repeat(r_obs ** 2 * np.asarray(extra["obs_var_scale"], float)[idx3], 3)]
            if rest is not None:
                Hx.append(np.linalg.norm(ens[:, a] - ens[:, b], axis=2)); zz.append(rest); rr.append(np.full(len(rest), sig_l ** 2))
            if dob is not None and len(dob[0]):
                Hx.append(ens[:, dob[0], 2]); zz.append(dob[1]); rr.append(np.full(len(dob[0]), dob[2]))
            prj = extra.get("proj") if obs is not None else None   # normal-only observations: n . x = n . z
            if prj is not None and len(prj[0]):
                Hx.append(np.einsum("nkd,kd->nk", ens[:, prj[0]], prj[1])); zz.append(prj[2]); rr.append(np.full(len(prj[0]), prj[3]))
            Hx = np.concatenate(Hx, 1); zz = np.concatenate(zz); rr = np.concatenate(rr)
            if len(zz) and gpu_update:                   # SDK step 3: same algebra in float32 on the GPU
                ens = _gpu_update(ens, Hx, zz, rr, rho, idx3, rest, a if rest is not None else None, dob, prj, Q, ne, rng)
            elif len(zz):
                Xa = ens.reshape(ne, -1); Xa_ = Xa - Xa.mean(0); Ha_ = Hx - Hx.mean(0)
                PHt = Xa_.T @ Ha_ / (ne - 1); Sm = Ha_.T @ Ha_ / (ne - 1)
                if rho is not None:
                    oloc = np.concatenate([np.repeat(idx3, 3)] + ([a] if rest is not None else [])
                                          + ([dob[0]] if dob is not None and len(dob[0]) else [])
                                          + ([prj[0]] if prj is not None and len(prj[0]) else []))
                    sloc = np.repeat(np.arange(Q), 3)
                    PHt = PHt * rho[np.ix_(sloc, oloc)]; Sm = Sm * rho[np.ix_(oloc, oloc)]
                Sm = Sm + np.diag(rr)
                try:
                    K = np.linalg.solve(Sm, PHt.T).T
                except np.linalg.LinAlgError:              # diverged members only; healthy runs never reach this
                    K = (np.linalg.pinv(np.nan_to_num(Sm, nan=0.0, posinf=1e12, neginf=-1e12)) @ np.nan_to_num(PHt.T)).T
                    rec.n_singular = getattr(rec, "n_singular", 0) + 1
                pert = zz[None] + np.sqrt(rr)[None] * rng.standard_normal((ne, len(zz)))
                ens = (Xa + (pert - Hx) @ K.T).reshape(ne, Q, 3)
            if free_space is not None and obs_buf is not None:
                hid = np.flatnonzero(~vis)
                mode = free_space.get("mode", "sparse")
                if len(hid):
                    P = ens[:, hid]                                    # (ne, h, 3)
                    ex = _arm_exempt(P, ep, t)
                    if mode in ("silhouette", "both") and dense is not None and dense[1] is not None:
                        # a hidden particle cannot lie over EMPTY background (it would be visible):
                        # move it sideways, at its current depth, to the nearest pixel showing cloth
                        D, near = dense
                        px = np.floor(camera.project(P)).astype(int)
                        ins = (px >= 0).all(-1) & (px < camera.IMG).all(-1)
                        lin = np.where(ins, px[..., 1] * camera.IMG + px[..., 0], 0)
                        out = ins & ~np.isfinite(D[lin]) & ~ex
                        if out.any():
                            tgt = near[lin[out]]
                            u, v = tgt % camera.IMG + 0.5, tgt // camera.IMG + 0.5
                            z = P[..., 2][out]
                            P[..., 0][out] = (u - camera.IMG / 2) * z / camera.FOCAL
                            P[..., 1][out] = (v - camera.IMG / 2) * z / camera.FOCAL
                    if mode in ("depth", "both", "sparse"):
                        buf = (dense[0], np.zeros(len(dense[0]), int)) if (dense is not None and mode != "sparse") else obs_buf
                        Dm, _, ins = camera.lookup(*buf, P)
                        lim = Dm - free_space["margin"]
                        viol = ins & np.isfinite(Dm) & (P[..., 2] < lim) & ~ex
                        if viol.any():
                            f = np.where(viol, lim / P[..., 2], 1.0)          # move along the camera ray
                            P = P * f[..., None]
                    ens[:, hid] = P
        con = ep.meta.get("constrain")                       # episode-supplied camera constraint (real data; None elsewhere)
        if con is not None and filt:
            hid = np.flatnonzero(~vis)
            if len(hid):
                ens = ens.copy()
                ens[:, hid] = con(t, ens[:, hid], vis, Zt) if ep.meta.get("constrain_obs") else con(t, ens[:, hid])
        nc = ep.meta.get("noncross")                         # non-crossing constraint (9 Dec 2026; None elsewhere)
        if nc is not None and filt:
            ens = nc(t, ens, vis)
        insp = ep.meta.get("inspect")                        # read-only diagnostic hook (studies/step4_layers.py)
        if insp is not None:
            insp(t, ens, vis) if ep.meta.get("inspect_vis") else insp(t, ens)
        if reach is not None and len(idx3) and Dreach is not None:
            ens = _reach_guard(ens, ~vis, idx3, Zt, Dreach, reach, rec)
            if reach.get("observed"):                        # observed particles: within `margin` of their own observation
                v = ens[:, idx3] - Zt[idx3][None]; r = np.linalg.norm(v, axis=-1)
                bad = r > reach["margin"]
                if bad.any():
                    f = np.where(bad, reach["margin"] / np.maximum(r, 1e-12), 1.0)
                    ens = ens.copy(); ens[:, idx3] = Zt[idx3][None] + v * f[..., None]
                    rec.n_reach = getattr(rec, "n_reach", 0) + int(bad.sum())
        if reach is not None and reach.get("observed"):
            ens = _repair_members(ens, rec)
        m = ens.mean(0); d = ens - m
        cov = np.einsum("nqi,nqj->qij", d, d) / (ne - 1) if filt else None
        rec.frame(t, m, cov, ep.X[t], ep.V[t])                 # scoring: true visibility
        yield t, m, cov, ens


_GPU_RHO = {}


def _gpu_update(ens, Hx, zz, rr, rho, idx3, rest, a, dob, prj, Q, ne, rng):
    """Stochastic EnKF analysis in float32 on the GPU (opt-in, cfg.gpu_update). Same formulas and the same random
    perturbations, drawn from the same CPU generator in the same order as the float64 CPU path; only the matrix algebra
    moves (localised gain and linear solve). Not bit-identical to the CPU path (float32 vs float64)."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    f = torch.float32
    Xa = ens.reshape(ne, -1)
    X = torch.as_tensor(Xa, dtype=f, device=dev); H = torch.as_tensor(Hx, dtype=f, device=dev)
    Xc = X - X.mean(0); Hc = H - H.mean(0)
    PHt = Xc.T @ Hc / (ne - 1); Sm = Hc.T @ Hc / (ne - 1)
    if rho is not None:
        key = id(rho)
        if key not in _GPU_RHO:
            _GPU_RHO.clear(); _GPU_RHO[key] = torch.as_tensor(rho, dtype=f, device=dev)
        R = _GPU_RHO[key]
        oloc = np.concatenate([np.repeat(idx3, 3)] + ([a] if rest is not None else [])
                              + ([dob[0]] if dob is not None and len(dob[0]) else [])
                              + ([prj[0]] if prj is not None and len(prj[0]) else []))
        sl = torch.as_tensor(np.repeat(np.arange(Q), 3), device=dev); ol = torch.as_tensor(oloc, device=dev)
        PHt = PHt * R[sl][:, ol]; Sm = Sm * R[ol][:, ol]
    Sm = Sm + torch.diag(torch.as_tensor(rr, dtype=f, device=dev))
    K = torch.linalg.solve(Sm, PHt.T).T
    pert = zz[None] + np.sqrt(rr)[None] * rng.standard_normal((ne, len(zz)))       # same draws as the CPU path
    D = torch.as_tensor(pert, dtype=f, device=dev) - H
    out = X + D @ K.T
    return out.double().cpu().numpy().reshape(ne, Q, 3)


def _repair_members(ens, rec, limit=1e3):
    """Safety net (no RNG): a member with a non-finite or absurd coordinate (|x| > limit; cloth lives within
    about +-50 units) is replaced by a copy of a healthy member. Healthy runs never trigger it."""
    badm = ~(np.isfinite(ens) & (np.abs(ens) < limit)).all(axis=(1, 2))
    if badm.any() and (~badm).any():
        good = np.flatnonzero(~badm)
        ens = ens.copy(); ens[badm] = ens[good[np.arange(badm.sum()) % len(good)]]
        rec.n_member_repair = getattr(rec, "n_member_repair", 0) + int(badm.sum())
    return ens


def _reach_guard(ens, hidden, idx, z, D, reach, rec):
    """Safety cap (no RNG): cloth cannot stretch much, so a hidden particle i cannot be farther from a
    visible particle j than the cloth length between them. For each hidden particle, take the visible
    particle j with the smallest graph-geodesic distance D[i, j] and allow at most
    reach["factor"] * D[i, j] + reach["margin"]; a member violating it is pulled back onto that sphere.
    Healthy estimates are far inside the bound; it only stops run-away divergence."""
    hid = np.flatnonzero(hidden)
    if not len(hid):
        return ens
    Dh = D[np.ix_(hid, idx)]
    Dh = np.where(np.isfinite(Dh), Dh, np.inf)
    j = Dh.argmin(1); dj = Dh[np.arange(len(hid)), j]
    ok = np.isfinite(dj)
    if not ok.any():
        return ens
    hid, j, dj = hid[ok], j[ok], dj[ok]
    anchor = z[idx[j]]                                                   # (h, 3) observed visible particle
    bound = reach["factor"] * dj + reach["margin"]
    v = ens[:, hid] - anchor[None]
    r = np.linalg.norm(v, axis=-1)
    bad = r > bound[None]
    if bad.any():
        f = np.where(bad, bound[None] / np.maximum(r, 1e-12), 1.0)
        ens = ens.copy(); ens[:, hid] = anchor[None] + v * f[..., None]
        rec.n_reach = getattr(rec, "n_reach", 0) + int(bad.sum())
    return ens
