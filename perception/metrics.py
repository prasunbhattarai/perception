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
        self.tau = None

    def frame(self, t, est, cov, truth, vis):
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
                nees = np.einsum("ni,nij,nj->n", d, np.linalg.inv(C), d)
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
        return {k: np.concatenate(v) for k, v in self.ev.items()}
