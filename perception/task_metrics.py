"""Task-level metrics (SDK step 4, 3 Dec 2026). Computed after an episode from the per-frame estimates the Recorder
already sees; they add columns to a result row and never change existing numbers.

- dcorr_sp / dcorr_cm : per-frame mean distance between estimate and truth over ALL state particles (visible and
                        hidden), averaged over frames. This is an ANALOGUE of VR-Folding's Dcorr (GarmentTracking,
                        CVPR 2023): theirs averages ~6,000 surface points matched by canonical correspondence; ours
                        averages the filter's state particles (identity known). cm needs the garment's spacing (m).
- a3cm / a5cm         : share of frames whose per-frame Dcorr-analogue is below 3 / 5 cm (VR-Folding's A3cm / A5cm
                        definition applied to the analogue).
- grasp_*             : next-grasp-point error. For every grasp onset t_g (a gripper flag rises after the first
                        filtered frame), the state particle nearest that gripper at t_g is the grasp target; its
                        estimate error at t_g - 1 is what a planner choosing the grasp would have used.
                        grasp_n (onsets), grasp_err_mean (spacings), grasp_hidden_share (target hidden at t_g - 1),
                        grasp_err_hidden_mean (spacings, over hidden targets only).
"""
import numpy as np


def episode_metrics(ep, est, spacing_m=None):
    """ep: Episode; est: dict t -> (Q, 3) estimate (ensemble mean) for t > ep.t0. Returns a dict of new columns."""
    ts = sorted(est)
    if not ts:
        return {}
    out = {}
    per = np.array([np.linalg.norm(est[t] - ep.X[t], axis=1).mean() for t in ts])
    out["dcorr_sp"] = float(per.mean())
    if spacing_m:
        cm = per * spacing_m * 100.0
        out["dcorr_cm"] = float(cm.mean())
        out["a3cm"] = float((cm < 3.0).mean())
        out["a5cm"] = float((cm < 5.0).mean())
    errs, hid = [], []
    for h in range(ep.gf.shape[1]):
        f = ep.gf[:, h]
        for t in range(ep.t0 + 2, ep.L):
            if f[t] and not f[t - 1] and (t - 1) in est:
                i = int(np.linalg.norm(ep.X[t] - ep.g[t, h], axis=1).argmin())
                errs.append(float(np.linalg.norm(est[t - 1][i] - ep.X[t - 1, i])))
                hid.append(not bool(ep.V[t - 1, i]))
    out["grasp_n"] = len(errs)
    if errs:
        e = np.array(errs); hm = np.array(hid)
        out["grasp_err_mean"] = float(e.mean())
        out["grasp_hidden_share"] = float(hm.mean())
        out["grasp_err_hidden_mean"] = float(e[hm].mean()) if hm.any() else float("nan")
    return out
