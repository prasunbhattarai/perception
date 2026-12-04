"""Run scores computed from a run's per-frame estimates (all in the user-facing table frame, metres -> reported in cm).

Without ground truth (any real recording):
  visibility   share of sampled points tracked from the first frame, ever observed, and mean share hidden per frame
  uncertainty  1-sd radius of hidden (predicted) points: median over all hidden point-frames (each hidden point counts
               once per frame, so frames with many hidden points weigh more), 90th percentile, and per frame (median
               over the frame's hidden points; frames above a threshold)
  honesty      the SDK's truth-free coverage check (re-appearing points inside their 95% region; target = the SDK's
               calibration target, 0.88 by default because tracker identity errors count as misses)
  grasps       every gripper closing: the estimated point nearest the grasp, whether it was hidden just before and
               how uncertain it was; "risky" = hidden and 1-sd radius above the threshold
  outcome      shape change first -> last frame from the estimate: footprint (top-down convex-hull area) ratio,
               height (95th percentile of z), extent. These are geometric measures, NOT a fold-quality rubric.
With ground truth (simulated recordings): estimation error of all / hidden / observed points (cm), share of frames
with mean error < 3 / 5 cm, coverage of the 95% regions of hidden points against the truth, and the outcome measures
computed on the truth, so a user can see how far the testing scores themselves can be trusted.
"""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.stats import chi2

FLAG = {"observed": 0, "predicted": 1, "never_seen": 2, "not_estimated": 3}
RISK_SD_CM = 3.0          # a hidden point whose 1-sd radius exceeds this counts as uncertain


def _area(P):
    try:
        return float(ConvexHull(P[:, :2]).volume)
    except Exception:                                       # noqa: BLE001 - degenerate point sets
        return float("nan")


def _shape(P):
    P = P[np.isfinite(P[:, 0])]
    if len(P) < 3:
        return dict(footprint_m2=float("nan"), height_cm=float("nan"), extent_cm=[float("nan")] * 2)
    return dict(footprint_m2=_area(P), height_cm=float(np.percentile(P[:, 2], 95) * 100),
                extent_cm=[float(x) for x in np.round(np.ptp(P[:, :2], 0) * 100, 1)])


def outcome(P0, P1):
    a, b = _shape(P0), _shape(P1)
    return dict(start=a, end=b, footprint_ratio=float(b["footprint_m2"] / a["footprint_m2"]) if a["footprint_m2"] else None)


def run_scores(pos, cov, flags, grip_pos, grip_closed, honesty, gt=None, gt_vis=None, risk_sd_cm=RISK_SD_CM):
    """pos (T,N,3) m; cov (T,N,3,3) m^2 (NaN when unknown); flags (T,N) int codes (FLAG); grip_pos (T,G,3);
    grip_closed (T,G); gt (T,N,3) truth at the same points or None; gt_vis (T,N) truth visibility or None."""
    T, N = flags.shape
    est = flags != FLAG["not_estimated"]
    hid = (flags == FLAG["predicted"]) | (flags == FLAG["never_seen"])
    sd = np.sqrt(np.clip(np.trace(np.nan_to_num(cov), axis1=2, axis2=3) / 3, 0, None)) * 100      # (T,N) cm
    sd[~np.isfinite(cov).all((2, 3))] = np.nan
    S = {}
    S["visibility"] = dict(points_sampled=int(N), points_estimated=int(est[0].sum()),
                           tracked_from_start=float((flags[0] == FLAG["observed"]).mean()),
                           ever_observed=float((flags == FLAG["observed"]).any(0).mean()),
                           mean_hidden_share=float((hid.sum(1) / np.maximum(est.sum(1), 1))[1:].mean()) if T > 1 else 0.0)
    hs = np.array([np.nanmedian(sd[t][hid[t]]) if hid[t].any() else np.nan for t in range(T)])
    ok = np.isfinite(hs)
    pooled = sd[hid][np.isfinite(sd[hid])]
    S["uncertainty"] = dict(hidden_sd_cm=float(np.median(pooled)) if len(pooled) else None,
                            hidden_sd_cm_median=float(np.nanmedian(hs)) if ok.any() else None,
                            hidden_sd_cm_p90=float(np.nanpercentile(sd[hid], 90)) if np.isfinite(sd[hid]).any() else None,
                            frames_above_threshold=int((hs > risk_sd_cm).sum()), threshold_cm=risk_sd_cm,
                            per_frame_hidden_sd_cm=[None if not np.isfinite(x) else round(float(x), 2) for x in hs])
    S["honesty"] = honesty
    events = []
    for h in range(grip_closed.shape[1]):
        for k in range(1, T):
            if grip_closed[k, h] and not grip_closed[k - 1, h] and np.isfinite(grip_pos[k, h]).all():
                P = pos[k - 1]; okp = np.isfinite(P[:, 0])
                if not okp.any():
                    continue
                d = np.linalg.norm(P - grip_pos[k, h], axis=1); d[~okp] = np.inf; i = int(d.argmin())
                e = dict(frame=int(k), gripper=int(h), point=i, distance_cm=round(float(d[i] * 100), 2),
                         hidden_before=bool(hid[k - 1, i]),
                         sd_cm=None if not np.isfinite(sd[k - 1, i]) else round(float(sd[k - 1, i]), 2))
                e["risky"] = bool(e["hidden_before"] and e["sd_cm"] is not None and e["sd_cm"] > risk_sd_cm)
                if gt is not None:
                    e["true_error_cm"] = round(float(np.linalg.norm(P[i] - gt[k - 1, i]) * 100), 2)
                events.append(e)
    S["grasps"] = dict(n=len(events), hidden_targets=int(sum(e["hidden_before"] for e in events)),
                       risky=int(sum(e["risky"] for e in events)), events=events)
    S["outcome"] = outcome(pos[0], pos[-1])
    if gt is not None:
        err = np.linalg.norm(pos - gt, axis=2) * 100                                   # (T,N) cm
        hv = (~gt_vis) if gt_vis is not None else hid
        m_all = np.array([np.nanmean(err[t][est[t]]) for t in range(1, T)])
        m_hid = np.array([np.nanmean(err[t][est[t] & hv[t]]) if (est[t] & hv[t]).any() else np.nan for t in range(1, T)])
        m_obs = np.array([np.nanmean(err[t][est[t] & ~hv[t]]) if (est[t] & ~hv[t]).any() else np.nan for t in range(1, T)])
        q = chi2.ppf(0.95, 3); inside = []
        for t in range(1, T):
            for i in np.flatnonzero(hid[t] & np.isfinite(cov[t]).all((1, 2))):
                r = pos[t, i] - gt[t, i]
                inside.append(float(r @ np.linalg.solve(cov[t, i] + 1e-12 * np.eye(3), r)) <= q)
        S["ground_truth"] = dict(err_all_cm=float(np.nanmean(m_all)), err_hidden_cm=float(np.nanmean(m_hid)),
                                 err_observed_cm=float(np.nanmean(m_obs)), a3cm=float(np.mean(m_all < 3)),
                                 a5cm=float(np.mean(m_all < 5)),
                                 hidden_coverage95=float(np.mean(inside)) if inside else None,
                                 hidden_from="ground-truth visibility" if gt_vis is not None else "SDK flags",
                                 outcome_truth=outcome(gt[0][est[0]], gt[-1][est[-1]]))
    return S
