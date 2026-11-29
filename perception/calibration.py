"""Phase 1: calibration of hidden-particle uncertainty (factor F3), on stored event logs.

Every method outputs, for each confidence level alpha, a covariance scale s_alpha. The
alpha-region for a hidden particle with posterior covariance C is
    {x : (x - m)^T C^-1 (x - m) <= s_alpha * chi2_3(alpha)}.

Information each method is allowed to use:
  raw           s = 1.
  offline       s_alpha = q_alpha(truth NEES on a VALIDATION run) / chi2_3(alpha). This is the
                26 Nov quantile recalibration, which needs ground truth from a calibration set.
  aci           Online adaptive conformal inference (Gibbs & Candes 2021), driven ONLY by
                re-observation innovations, which are available at test time without ground
                truth. When a hidden particle reappears, its innovation nu = z - prior mean is
                checked against nu^T (s_alpha * Cp + r^2 I)^-1 nu <= chi2_3(alpha). After each
                frame with re-observations:
                    log s_alpha += gamma * (miss_rate - (1 - alpha)).
  aci_warm      aci, but started from the offline scales instead of 1.
  aci_tau       aci with a separate scale per occlusion-duration bin (tau).
Ground truth is used only to SCORE the methods (coverage of hidden-particle truth), and by
"offline" on its separate validation run.

Stream order: episodes in index order, frames in time order. At frame t the hidden regions
are evaluated with the CURRENT scales before the re-observations of frame t update them.
"""
import numpy as np
from scipy.stats import chi2

LEVELS = np.array([0.50, 0.68, 0.90, 0.95, 0.99])
Q3 = chi2.ppf(LEVELS, 3)
TAU_BINS = [(1, 5), (6, 15), (16, 30), (31, 60), (61, 10 ** 9)]


def _nees(d, C):
    C = C + 1e-9 * np.eye(3)
    try:
        Ci = np.linalg.inv(C)
    except np.linalg.LinAlgError:                  # diverged filter: degenerate covariance; never hit by healthy runs
        Ci = np.linalg.pinv(np.nan_to_num(C, nan=0.0, posinf=1e12, neginf=-1e12))
    return np.einsum("ni,nij,nj->n", d, Ci, d)


def _bin(tau):
    b = np.zeros(len(tau), int)
    for k, (lo, hi) in enumerate(TAU_BINS):
        b[(tau >= lo) & (tau <= hi)] = k
    return b


def stream(events):
    """events: {episode: dict} -> per-episode lists of per-frame (hidden_nees, hidden_tau,
    reappear_flag, reobs (nu, Cp, tau)), time ordered."""
    out = []
    for e in sorted(events):
        ev = events[e]
        if "t" not in ev:
            continue
        hn = _nees(ev["d"], ev["C"])
        has_r = "rt" in ev
        rt = ev["rt"] if has_r else np.array([], int)
        # does a hidden particle reappear later in this episode? (bias check only)
        later = {}
        if has_r:
            for t_r, i_r in zip(ev["rt"], ev["ri"]):
                later.setdefault(int(i_r), []).append(int(t_r))
        reap = np.array([any(tr > t for tr in later.get(int(i), [])) for t, i in zip(ev["t"], ev["i"])])
        frames = []
        for t in np.unique(np.concatenate([ev["t"], rt])):
            mh = ev["t"] == t
            mr = rt == t if has_r else np.zeros(0, bool)
            frames.append(dict(t=int(t), nees=hn[mh], tau=ev["tau"][mh], reap=reap[mh],
                               nu=ev["rnu"][mr] if has_r else None, Cp=ev["rCp"][mr] if has_r else None,
                               rtau=ev["rtau"][mr] if has_r else None))
        out.append(frames)
    return out


def truth_nees(events):
    """All hidden-particle truth NEES values with tau (for offline fitting and scoring)."""
    n, tau = [], []
    for e in sorted(events):
        if "t" in events[e]:
            n.append(_nees(events[e]["d"], events[e]["C"])); tau.append(events[e]["tau"])
    return np.concatenate(n), np.concatenate(tau)


def fit_offline(val_events):
    n, _ = truth_nees(val_events)
    return np.quantile(n, LEVELS) / Q3


def _safe_inv(S):
    """Inverse with a pseudo-inverse fallback (non-finite or singular covariances from diverged members)."""
    try:
        return np.linalg.inv(S)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(np.nan_to_num(S, nan=0.0, posinf=1e12, neginf=-1e12))


def evaluate(events, method, r_obs=0.1, gamma=0.05, offline_scales=None):
    """Run a calibration method over the stream and score the coverage of hidden truth.
    Returns coverage per level, calibration error, coverage split by 'reappears later' (bias
    check), the scale trajectory, and the rolling 95% coverage over time."""
    S = stream(events)
    nb = len(TAU_BINS) if method == "aci_tau" else 1
    if method in ("offline",) or method == "aci_warm":
        init = np.log(np.asarray(offline_scales))
    else:
        init = np.zeros(len(LEVELS))
    logs = np.tile(init, (nb, 1))
    R = r_obs ** 2 * np.eye(3)
    hits, reap_all, traj, n_upd = [], [], [], 0
    for frames in S:
        for f in frames:
            if len(f["nees"]):
                b = _bin(f["tau"]) if nb > 1 else np.zeros(len(f["nees"]), int)
                s = np.exp(logs[b])                                       # (n, levels)
                hits.append(f["nees"][:, None] <= s * Q3[None])
                reap_all.append(f["reap"])
            if method.startswith("aci") and f["nu"] is not None and len(f["nu"]):
                rb = _bin(f["rtau"]) if nb > 1 else np.zeros(len(f["nu"]), int)
                for k in np.unique(rb):
                    m = rb == k
                    nu, Cp = f["nu"][m], f["Cp"][m]
                    for j in range(len(LEVELS)):
                        Sj = np.exp(logs[k, j]) * Cp + R
                        miss = (np.einsum("ni,nij,nj->n", nu, _safe_inv(Sj), nu) > Q3[j]).mean()
                        logs[k, j] += gamma * (miss - (1 - LEVELS[j]))
                n_upd += 1
            traj.append(np.exp(logs[0, 3]))
    H = np.concatenate(hits) if hits else np.zeros((0, len(LEVELS)), bool)
    RP = np.concatenate(reap_all) if reap_all else np.zeros(0, bool)
    cov = H.mean(0)
    w = 500
    roll95 = np.convolve(H[:, 3], np.ones(w) / w, mode="valid") if len(H) > w else H[:, 3].astype(float)
    return dict(method=method, coverage=dict(zip([f"{int(l*100)}%" for l in LEVELS], cov.round(3).tolist())),
                cal_error=float(np.abs(cov - LEVELS).mean()), n=int(len(H)), n_updates=n_upd,
                cov95_reappearing=float(H[RP, 3].mean()) if RP.any() else float("nan"),
                cov95_never_reappearing=float(H[~RP, 3].mean()) if (~RP).any() else float("nan"),
                final_scale95=float(np.exp(logs[0, 3])), roll95_first=float(roll95[0]) if len(roll95) else float("nan"),
                roll95_last=float(roll95[-1]) if len(roll95) else float("nan"))


def tune_gamma(val_events, r_obs=0.1, grid=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2), method="aci"):
    """Choose gamma on a validation stream by calibration error (never on test)."""
    res = {g: evaluate(val_events, method, r_obs, g)["cal_error"] for g in grid}
    return min(res, key=res.get), res
