"""Uncertainty-triggered handoff / regrasp alarm with a conformal false-alarm guarantee (16 Dec 2026).

Following FIPER ("Failure Prediction at Runtime for Generative Robot Policies", NeurIPS 2025, arXiv 2510.09459) and
FAIL-Detect (RSS 2025, arXiv 2503.08558): calibrate a score threshold on SUCCESSFUL runs only, alarm when a score
aggregated over a time window exceeds it.
  per-frame score  "hidden_p90_sd": 90th percentile of the 1-sd radius (cm) over hidden particles (0 if none hidden)
                   "keypoint_sd":   largest keypoint 1-sd radius (cm) (needs a KeypointTracker)
                   or any callable(out) -> float
  windowed score   mean of the last `window` per-frame scores (frames from 1; the first frame is the template)
  run score        max windowed score over the run
  threshold        with n calibration run scores sorted s_(1) <= ... <= s_(n): s_(k), k = ceil((n+1)(1-alpha)) (split
                   conformal; inf when k > n, i.e. too few runs for this alpha). If calibration and new successful runs
                   are exchangeable, P(a new successful run ever alarms) <= alpha - a RUN-level false-alarm rate.
The guarantee says nothing about detecting failures: how well alarms track real error is measured, not assumed
(docs/TASK_OUTPUTS.md: leave-one-run-out false-alarm rate and AUROC against true windowed error).
"""
import json, math
from dataclasses import dataclass, field
import numpy as np

FLAGS = ("observed", "predicted", "never_seen", "not_estimated")


def _flags_str(fl):
    fl = np.asarray(fl)
    return fl if fl.dtype.kind in "US" else np.array(FLAGS)[fl.astype(int)]


def particle_sd_cm(cov):
    sd = np.sqrt(np.clip(np.trace(np.nan_to_num(cov), axis1=-2, axis2=-1), 0, None) / 3) * 100
    return np.where(np.isfinite(cov).all((-2, -1)), sd, np.nan)


def hidden_p90_sd(positions, covariance, flags, **_):
    fl = _flags_str(flags); sd = particle_sd_cm(np.asarray(covariance, np.float64))
    h = ((fl == "predicted") | (fl == "never_seen")) & np.isfinite(sd)
    return float(np.percentile(sd[h], 90)) if h.any() else 0.0


def keypoint_sd_score(kt):
    """Score function: largest keypoint 1-sd radius (cm) from KeypointTracker kt."""
    def f(positions, covariance, flags, ambiguity=None, **_):
        o = kt(positions, covariance, flags, ambiguity)
        s = [d["sigma_cm"] for d in o.values() if np.isfinite(d["sigma_cm"])]
        return float(max(s)) if s else 0.0
    return f


def windowed(seq, window):
    s = np.asarray(seq, np.float64)
    if len(s) < window:
        return np.array([s.mean()]) if len(s) else np.array([0.0])
    c = np.cumsum(np.r_[0, s])
    return (c[window:] - c[:-window]) / window


def conformal_threshold(run_scores, alpha):
    s = np.sort(np.asarray(run_scores, np.float64)); n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    return float(s[k - 1]) if 1 <= k <= n else float("inf")


@dataclass
class Alert:
    frame: int
    reason: str
    score: float
    threshold: float
    region: list = field(default_factory=list)      # particle ids (or keypoint names) driving the score


class UncertaintyMonitor:
    def __init__(self, score="hidden_p90_sd", alpha=0.05, window=5, keypoint_tracker=None, threshold=None):
        self.name = score if isinstance(score, str) else getattr(score, "__name__", "custom")
        self.kt = keypoint_tracker
        if score == "hidden_p90_sd":
            self.fn = hidden_p90_sd
        elif score == "keypoint_sd":
            if keypoint_tracker is None:
                raise ValueError("score 'keypoint_sd' needs keypoint_tracker=KeypointTracker(...)")
            self.fn = keypoint_sd_score(keypoint_tracker)
        elif callable(score):
            self.fn = score
        else:
            raise ValueError(f"unknown score {score!r}")
        self.alpha, self.window, self.threshold = float(alpha), int(window), threshold
        self.n_cal, self.cal_scores = 0, []
        self.reset()

    def reset(self):
        self.buf, self.frame = [], -1

    def score(self, positions, covariance, flags, ambiguity=None):
        return self.fn(positions=positions, covariance=covariance, flags=flags, ambiguity=ambiguity)

    def sequence(self, positions, covariance, flags):
        """Per-frame scores of a saved run (T,N,3), (T,N,3,3), (T,N) -> (T-1,) from frame 1."""
        return np.array([self.score(positions[t], covariance[t], flags[t]) for t in range(1, len(flags))])

    def calibrate(self, sequences):
        """sequences: per-frame score arrays of SUCCESSFUL runs. Sets and returns the threshold."""
        self.cal_scores = [float(windowed(s, self.window).max()) for s in sequences]
        self.n_cal = len(self.cal_scores)
        self.threshold = conformal_threshold(self.cal_scores, self.alpha)
        return self.threshold

    def run_alarms(self, seq):
        """Frames (index into seq) where the windowed score exceeds the threshold."""
        w = windowed(seq, self.window)
        return np.flatnonzero(w > self.threshold) + (min(self.window, len(seq)) - 1)

    def update(self, out):
        """Feed one TrackerOutput; returns an Alert when the windowed score exceeds the threshold, else None."""
        if self.threshold is None:
            raise RuntimeError("calibrate() or load() the monitor first")
        self.frame = int(getattr(out, "frame", self.frame + 1))
        if self.frame == 0:                                   # the first frame is the template itself
            return None
        s = self.score(out.positions, out.covariance, out.flags, getattr(out, "ambiguity", None))
        self.buf = (self.buf + [s])[-self.window:]
        if len(self.buf) < self.window or np.mean(self.buf) <= self.threshold:
            return None
        return Alert(self.frame, f"{self.name} mean over {self.window} frames {np.mean(self.buf):.2f} > "
                     f"{self.threshold:.2f} (alpha {self.alpha})", float(np.mean(self.buf)), float(self.threshold),
                     self._region(out))

    def _region(self, out):
        if self.name == "keypoint_sd" and self.kt is not None:
            o = self.kt(out.positions, out.covariance, out.flags)
            return [n for n, d in o.items() if np.isfinite(d["sigma_cm"]) and d["sigma_cm"] > self.threshold]
        sd = particle_sd_cm(np.asarray(out.covariance, np.float64)); fl = _flags_str(out.flags)
        h = ((fl == "predicted") | (fl == "never_seen")) & np.isfinite(sd)
        if not h.any():
            return []
        return [int(i) for i in np.flatnonzero(h & (sd >= np.percentile(sd[h], 90)))]

    def save(self, path):
        json.dump(dict(score=self.name, alpha=self.alpha, window=self.window, threshold=self.threshold,
                       n_calibration=self.n_cal, calibration_run_scores=self.cal_scores), open(path, "w"), indent=1)

    @classmethod
    def load(cls, path, keypoint_tracker=None, score=None):
        d = json.load(open(path))
        m = cls(score or d["score"], d["alpha"], d["window"], keypoint_tracker, d["threshold"])
        m.n_cal, m.cal_scores = d.get("n_calibration", 0), d.get("calibration_run_scores", [])
        return m


def auroc(score, label):
    """Area under the ROC curve (Mann-Whitney), ties averaged. None when a class is empty."""
    from scipy.stats import rankdata
    s, y = np.asarray(score, float), np.asarray(label, bool)
    if y.all() or not y.any():
        return None
    r = rankdata(s)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))
