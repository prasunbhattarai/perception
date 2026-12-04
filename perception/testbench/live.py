"""Live mode: frames go through the SDK one at a time, at camera speed, with a window that updates every frame.

    perception live <recording> [--speed 1.0] [--fast] [--drop-late] [--save] [--video out.mp4] [--headless]

Today the frames come from a recording played at its real frame rate (RecordingSource): exactly what the engine would
see from a camera, one frame at a time with no look-ahead. A live camera plugs in as another FrameSource yielding the
same LiveFrame objects (see CameraSource below: not implemented, needs an RGB-D camera to test).
By default every frame is processed, late if the engine is slower than the camera. --drop-late behaves like a
real camera instead: when a newer frame has already arrived, the stale one is skipped (the engine always works
on the latest frame); the report then covers the processed frames only and lists how many were dropped.

Window (keys): left = camera image with the estimate drawn on it (green = seen now, red = hidden, estimated; circles =
1-sd uncertainty), right = top-down view of the whole garment estimate. Status lines: frame, engine time per frame,
whether it keeps up with real time, hidden share and uncertainty, honesty check so far, grasp alerts.
  space pause/resume   h hidden points only   u uncertainty circles   t ground truth (simulated recordings)   q / Esc quit
"""
import os, time
from dataclasses import dataclass
import numpy as np
from . import recording as rec_io
from .metrics import FLAG, RISK_SD_CM

GREEN, RED, GREY, BLUE, WHITE, ORANGE, YELLOW = (60, 200, 60), (40, 40, 230), (150, 150, 150), (230, 140, 40), \
    (255, 255, 255), (0, 140, 255), (0, 220, 255)            # BGR


@dataclass
class LiveFrame:
    rgb: np.ndarray                 # (H, W, 3) uint8
    depth: np.ndarray               # (H, W) metres
    grippers: list                  # [(xyz or None, closed), ...] table frame
    mask: np.ndarray = None
    truth: np.ndarray = None        # (V, 3) ground-truth vertices, simulated recordings only


class RecordingSource:
    """Plays a recording as if it were a camera: frame k becomes available at k / (fps * speed) seconds."""

    def __init__(self, r, speed=1.0, fast=False):
        self.r, self.speed, self.fast = r, float(speed), bool(fast)
        self.fps = float(r.meta["fps"])

    def __len__(self):
        return self.r.T

    def __iter__(self):
        s = self.r.streams; gt = self.r.ground_truth
        for k in range(self.r.T):
            yield LiveFrame(s["rgb"][k], s["depth"][k], self.r.grippers(k), s["mask"][k] if "mask" in s else None,
                            gt["verts"][k] if gt is not None else None)


class CameraSource:
    """Placeholder for a live RGB-D camera (e.g. Intel RealSense via pyrealsense2): would yield LiveFrame objects with
    depth in metres aligned to colour, and gripper positions from the robot. Not implemented: needs hardware to test."""

    def __init__(self, *a, **k):
        raise NotImplementedError("live camera input is not implemented yet (needs an RGB-D camera to build and test); "
                                  "use a recording: perception live <recording>")


class Display:
    def __init__(self, r, tr, height=540, panel=480):
        self.r, self.tr, self.h, self.pw = r, tr, height, panel
        H, W = r.streams["rgb"].shape[1:3]
        self.scale = height / H; self.cw = int(round(W * self.scale))
        V = r.V[:, :2]; lo, hi = V.min(0), V.max(0); c = (lo + hi) / 2; ext = (hi - lo).max() * 1.4 + 0.05
        self.c, self.ext = c, ext
        self.hidden_only = False; self.unc = True; self.truth = True
        self.ms_hist = []; self.alert = None; self.alert_until = 0

    def _td(self, P):
        """table xy -> panel pixels (x right, y up)."""
        u = (P[:, 0] - self.c[0]) / self.ext * self.pw + self.pw / 2
        v = self.pw / 2 - (P[:, 1] - self.c[1]) / self.ext * self.pw + 30
        return np.c_[u, v]

    def draw(self, k, n, frame, out, ms, lag, status):
        import cv2
        tr = self.tr
        img = cv2.resize(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR), (self.cw, self.h))
        P = out.positions; ok = np.isfinite(P[:, 0]); fl = np.array([FLAG[str(f)] for f in out.flags])
        sd = np.full(len(P), np.nan)
        if np.isfinite(out.covariance).any():
            sd[ok] = np.sqrt(np.clip(np.trace(out.covariance[ok], axis1=1, axis2=2) / 3, 0, None))
        if ok.any():
            C, uv = tr.frames.project(P[ok]); uv = uv * self.scale
            idx = np.flatnonzero(ok)
            for j, i in enumerate(idx):
                hid = fl[i] in (FLAG["predicted"], FLAG["never_seen"])
                if self.hidden_only and not hid:
                    continue
                col = GREEN if fl[i] == FLAG["observed"] else (RED if fl[i] == FLAG["predicted"] else GREY)
                p = tuple(int(x) for x in uv[j])
                if hid and self.unc and np.isfinite(sd[i]) and C[j, 2] > 0:
                    rr = int(min(80, tr.frames.fx * sd[i] / C[j, 2] * self.scale))
                    if rr > 2:
                        cv2.circle(img, p, rr, (90, 90, 200), 1, cv2.LINE_AA)
                cv2.circle(img, p, 3, col, -1, cv2.LINE_AA)
        for pos, closed in frame.grippers:
            if pos is not None:
                _, g = tr.frames.project(np.asarray(pos)[None]); g = tuple(int(x) for x in g[0] * self.scale)
                cv2.circle(img, g, 9, BLUE, -1 if closed else 2, cv2.LINE_AA)
        # top-down panel
        pan = np.full((self.h, self.pw, 3), 28, np.uint8)
        cv2.putText(pan, "top-down view (whole estimate)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        if self.truth and frame.truth is not None:
            for q in self._td(frame.truth[tr.pidx]):
                cv2.circle(pan, (int(q[0]), int(q[1])), 2, (110, 110, 110), -1)
        if ok.any():
            Q = self._td(P[ok]); idx = np.flatnonzero(ok)
            for j, i in enumerate(idx):
                hid = fl[i] in (FLAG["predicted"], FLAG["never_seen"])
                if self.hidden_only and not hid:
                    continue
                col = GREEN if fl[i] == FLAG["observed"] else (RED if fl[i] == FLAG["predicted"] else GREY)
                p = (int(Q[j, 0]), int(Q[j, 1]))
                if hid and self.unc and np.isfinite(sd[i]):
                    rr = int(min(60, sd[i] / self.ext * self.pw))
                    if rr > 2:
                        cv2.circle(pan, p, rr, (90, 90, 200), 1, cv2.LINE_AA)
                cv2.circle(pan, p, 3, col, -1, cv2.LINE_AA)
        for pos, closed in frame.grippers:
            if pos is not None:
                q = self._td(np.asarray(pos)[None])[0]
                cv2.circle(pan, (int(q[0]), int(q[1])), 8, BLUE, -1 if closed else 2, cv2.LINE_AA)
        # status bar
        bar = np.full((150, self.cw + self.pw, 3), 18, np.uint8)
        self.ms_hist.append(ms); fps_eng = 1000.0 / max(np.mean(self.ms_hist[-10:]), 1e-3)
        live_ok = lag < 0.25
        lines = [(f"frame {k + 1}/{n}   engine {ms:.0f} ms/frame ({fps_eng:.1f} fps)   camera {status['fps']:.1f} fps   " +
                  ("REAL TIME OK" if live_ok else f"BEHIND by {lag:.1f} s"), GREEN if live_ok else ORANGE),
                 (f"seen now {status['seen']}   hidden (estimated) {status['hidden']}   hidden uncertainty median "
                  f"{status['sd']}", WHITE),
                 (f"honesty check so far {status['honesty']}" + (f"   hidden error vs ground truth {status['err']}"
                                                                 if status.get('err') else ""), WHITE),
                 (status["validated"], YELLOW if "NOT" in status["validated"] else GREY)]
        if self.alert and time.time() < self.alert_until:
            lines.append(self.alert)
        for i, (t, col) in enumerate(lines):
            cv2.putText(bar, t, (10, 24 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        keys = "space pause  h hidden only  u uncertainty  t truth  q quit"
        cv2.putText(bar, keys, (self.cw + self.pw - 430, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.42, GREY, 1, cv2.LINE_AA)
        return np.vstack([np.hstack([img, pan]), bar])


def live(rec_path, speed=1.0, fast=False, save=False, out=os.path.join("bench", "runs"), video=None, headless=False,
         preset=None, recorded_tracks=False, whole_object=False, drop_late=False, log=print):
    import cv2
    from .runner import make_tracker, finish
    r = rec_io.load(rec_path)
    tr, preset = make_tracker(r, preset, recorded_tracks, whole_object)
    src = RecordingSource(r, speed, fast)
    disp = Display(r, tr)
    T = len(src); N = len(tr.pidx)
    pos = np.full((T, N, 3), np.nan); cov = np.full((T, N, 3, 3), np.nan); flags = np.full((T, N), 3, np.int8)
    times = []; writer = None; win = f"Perception live - {r.name}"
    validated = ("T-shirt preset (validated)" if preset == "tshirt" and r.meta.get("object_type") == "tshirt"
                 else f"object type {r.meta.get('object_type')}: NOT validated - experimental")
    period = 1.0 / (src.fps * src.speed)
    t_start = time.time(); paused_for = 0.0; k = -1; quit_ = False; done = []
    if recorded_tracks and drop_late:
        raise ValueError("--drop-late needs the live tracker: recorded tracks cannot skip frames")
    for k, fr in enumerate(src):
        due = t_start + paused_for + k * period
        if drop_late and not fast and k > 0 and k < T - 1 and time.time() >= due + period:
            continue                                 # frame k+1 has already arrived: a live system skips frame k
        if not fast:
            while time.time() < due:
                time.sleep(min(0.005, due - time.time()) if due > time.time() else 0)
        lag = 0.0 if fast else max(0.0, time.time() - due)
        t0 = time.time()
        o = tr.step(fr.rgb, fr.depth, fr.grippers, mask=fr.mask)
        ms = (time.time() - t0) * 1000; times.append(ms / 1000)
        if k == 0:                                   # first frame = start-up (tracker / model loading): the clock starts after it
            t_start = time.time() - paused_for; lag = 0.0
        pos[k], cov[k] = o.positions, o.covariance; flags[k] = [FLAG[str(f)] for f in o.flags]
        prev = done[-1] if done else None; done.append(k)
        st = _status(tr, o, fr, src.fps * src.speed, validated, k, prev, r, pos, cov, flags, disp)
        canvas = disp.draw(k, T, fr, o, ms, lag, st)
        if video:
            if writer is None:
                writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), src.fps * src.speed,
                                         (canvas.shape[1], canvas.shape[0]))
            writer.write(canvas)
        if not headless:
            cv2.imshow(win, canvas)
            key = cv2.waitKey(1) & 0xFF
            p0 = None
            while True:
                if key in (ord("q"), 27):
                    quit_ = True; break
                if key == ord("h"):
                    disp.hidden_only = not disp.hidden_only
                elif key == ord("u"):
                    disp.unc = not disp.unc
                elif key == ord("t"):
                    disp.truth = not disp.truth
                elif key == ord(" "):
                    p0 = time.time() if p0 is None else None
                if key in (ord("h"), ord("u"), ord("t")):
                    cv2.imshow(win, disp.draw(k, T, fr, o, ms, lag, st))
                if p0 is None:
                    break
                key = cv2.waitKey(30) & 0xFF                         # paused: wait for keys
                if p0 is not None and key == ord(" "):
                    paused_for += time.time() - p0; break
            if quit_:
                break
    n = len(done); seen_to = k + 1
    if writer is not None:
        writer.release()
    behind = [t for t in times[1:] if t > period]
    log(f"{r.name}: {n}/{T} frames processed" + (f" ({seen_to - n} dropped as late)" if drop_late else "") +
        f", engine median {np.median(times[1:]) * 1000:.0f} ms/frame "
        f"(camera period {period * 1000:.0f} ms; frames slower than the camera: {len(behind)})")
    d = None
    if save and n > 1:
        idx = np.array(done)
        d = finish(r, tr, preset, pos[idx], cov[idx], flags[idx], times, None, out, "TAPNext++ (live)" if not
                   recorded_tracks else "recorded tracks", whole_object, log, frame_idx=idx)
    if not headless:
        cv2.putText(canvas, "finished - press any key", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, YELLOW, 2, cv2.LINE_AA)
        if not quit_:
            cv2.imshow(win, canvas); cv2.waitKey(0)
        cv2.destroyAllWindows()
    return d


def _status(tr, o, fr, fps, validated, k, prev, r, pos, cov, flags, disp):
    """prev: the previously PROCESSED frame (k - 1, or earlier when frames were dropped); None at the first frame."""
    fl = np.array([FLAG[str(f)] for f in o.flags]); est = fl != FLAG["not_estimated"]
    hid = (fl == FLAG["predicted"]) | (fl == FLAG["never_seen"])
    sd = np.sqrt(np.clip(np.trace(np.nan_to_num(o.covariance), axis1=1, axis2=2) / 3, 0, None)) * 100
    h = tr.honesty_report()
    st = dict(fps=fps, validated=validated, seen=f"{(fl == FLAG['observed']).sum()}/{est.sum()}",
              hidden=f"{hid.sum()}/{est.sum()}", sd=f"{np.median(sd[hid]):.1f} cm" if hid.any() else "-",
              honesty=(f"{h['coverage95_calibrated']:.2f} ({h['reobservations']} checks)" if h.get("reobservations")
                       else "no checks yet"))
    if fr.truth is not None and hid.any():
        e = np.linalg.norm(o.positions[hid] - fr.truth[tr.pidx][hid], axis=1) * 100
        st["err"] = f"{np.nanmean(e):.1f} cm"
    for h_, (gp, closed) in enumerate(fr.grippers):           # grasp alert at a gripper's closing
        if prev is not None and closed and gp is not None:     # same rule as metrics.run_scores, on processed frames
            if not r.streams["gripper_closed"][prev, h_]:
                P = pos[prev]; okp = np.isfinite(P[:, 0])
                if okp.any():
                    d = np.linalg.norm(P - gp, axis=1); d[~okp] = np.inf; i = int(d.argmin())
                    was_hidden = flags[prev, i] in (FLAG["predicted"], FLAG["never_seen"])
                    c = cov[prev, i]
                    s = float(np.sqrt(max(np.trace(c) / 3, 0)) * 100) if np.isfinite(c).all() else float("nan")
                    if was_hidden and np.isfinite(s) and s > RISK_SD_CM:
                        disp.alert = (f"GRASP {h_ + 1}: on HIDDEN cloth, uncertain (+/-{s:.1f} cm) - RISKY", ORANGE)
                    elif was_hidden:
                        disp.alert = (f"GRASP {h_ + 1}: on hidden cloth, estimate +/-{s:.1f} cm", YELLOW)
                    else:
                        disp.alert = (f"GRASP {h_ + 1}: on visible cloth", GREEN)
                    disp.alert_until = time.time() + 2.5
    return st
