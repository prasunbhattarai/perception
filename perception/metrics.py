"""Per-frame metrics and hidden-particle event logging.

Per-frame metrics follow the 26 Nov experiments exactly: mean error over hidden particles,
max error (Hausdorff), NEES/3, and chi-square(3) 95% coverage.

The event log also stores, for every hidden particle at every frame:
- the frame and particle index,
- the error vector,
- the covariance,
- tau, the number of frames since the particle was last seen.

This log is the input for offline and online calibration (Phase 1).
"""
import numpy as np

CHI2_3_95 = 7.815


class Recorder:
    def __init__(self, log_events=True):
        self.frames = {"err_hidden": [], "haus_hidden": [], "err_vis": [], "nees_hidden": [], "cover95": []}
        self.log_events = log_events
        self.ev = {"t": [], "i": [], "d": [], "C": [], "tau": []}
        # re-observation events: label available WITHOUT ground truth (innovation of a particle
        # that was hidden at t-1 and is visible at t, w.r.t. the PRIOR (predicted) estimate)
        self.re = {"t": [], "i": [], "nu": [], "Cp": [], "tau": []}
        self.tau = None
        self.est = {}        # t -> estimate (ensemble mean); used only by task_metrics (SDK step 4)

    def reobs(self, t, idx, prior_mean, prior_cov, z):
        """idx: particles hidden at t-1 and visible at t; prior_mean/cov: filter prediction for
        them before the update at t; z: their observations at t."""
        if not self.log_events or len(idx) == 0:
            return
        tau_prev = self.tau[idx] if self.tau is not None else np.zeros(len(idx))
        self.re["t"].append(np.full(len(idx), t)); self.re["i"].append(np.asarray(idx))
        self.re["nu"].append(z - prior_mean); self.re["Cp"].append(prior_cov); self.re["tau"].append(tau_prev)

    def frame(self, t, est, cov, truth, vis):
        self.est[t] = np.array(est, dtype=np.float64)
        e = np.linalg.norm(est - truth, axis=1)
        self.tau = np.where(vis, 0, (self.tau if self.tau is not None else np.zeros(len(vis))) + 1)
        if vis.any():
            self.frames["err_vis"].append(e[vis].mean())
        hid = np.flatnonzero(~vis)
        if len(hid):
            self.frames["err_hidden"].append(e[hid].mean())
            self.frames["haus_hidden"].append(e[hid].max())
            d = (est - truth)[hid]
            if cov is not None:
                C = cov[hid] + 1e-9 * np.eye(3)
                try:
                    Ci = np.linalg.inv(C)
                except np.linalg.LinAlgError:          # diverged filter: degenerate covariance; never hit by healthy runs
                    Ci = np.linalg.pinv(np.nan_to_num(C, nan=0.0, posinf=1e12, neginf=-1e12))
                nees = np.einsum("ni,nij,nj->n", d, Ci, d)
                self.frames["nees_hidden"].append(nees.mean() / 3)
                self.frames["cover95"].append((nees <= CHI2_3_95).mean())
            if self.log_events:
                self.ev["t"].append(np.full(len(hid), t))
                self.ev["i"].append(hid)
                self.ev["d"].append(d)
                self.ev["C"].append(cov[hid] if cov is not None else np.full((len(hid), 3, 3), np.nan))
                self.ev["tau"].append(self.tau[hid])

    def summary(self):
        return {k: (float(np.mean(v)) if len(v) else float("nan")) for k, v in self.frames.items()}

    def events(self):
        if not self.ev["t"]:
            return None
        out = {k: np.concatenate(v) for k, v in self.ev.items()}
        if self.re["t"]:
            out.update({f"r{k}": np.concatenate(v) for k, v in self.re.items()})
        return out
