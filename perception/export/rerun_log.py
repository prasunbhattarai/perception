"""Rerun (https://rerun.io) logging of the SDK's estimates, live or from a saved run.

    from perception.export.rerun_log import RerunLogger
    log = RerunLogger("perception", spawn=True)                 # or save_path="run.rrd" (or both)
    log.log_setup(tr.V, tr.F, K, W2C, (W, H), pidx=tr.pidx)
    for k, (rgb, depth, grippers) in enumerate(stream):
        out = tr.step(rgb, depth, grippers)
        log.log_frame(k, out, rgb=rgb, depth=depth, grippers=grippers, honesty=tr.honesty_report())
    log.close()

    export_run_rrd("bench/runs/<name>", None, "run.rrd")        # saved run (+ its recording for images) -> .rrd

Entity layout (table frame, metres, z up):
    world                         view coordinates right-handed z-up (static)
    world/table                   table plane (static)
    world/camera                  camera pose (table <- camera, static); world/camera/image: pinhole + rgb + projected
                                  points; world/camera/depth: depth image (metres)
    world/object/points           particles coloured by flag (observed green, predicted orange, never_seen grey)
    world/object/uncertainty      95% covariance ellipsoids of predicted points
    world/object/mesh             template mesh deformed with the particles (inverse-distance, k = 4)
    world/grippers                gripper positions (red = closed)
    world/keypoints               optional named keypoints
    metrics/*                     hidden_share, hidden_sigma_cm (median 1-sd of hidden points), honesty
    alerts                        text log
Timelines: "frame" (sequence) and "time" (duration, seconds = frame / fps, when fps is known).
Tested against rerun-sdk 0.46.1 (rr.set_time / rr.Scalars API, introduced in 0.23).
"""
import numpy as np

from .common import (FLAG, FLAG_COLORS, CHI2_3_95, MeshDeformer, covariance_ellipsoids, flag_codes, frame_status,
                     project, K_matrix, load_run, find_recording, LightRecording)

MIN_RERUN = "0.23"


def _rr():
    try:
        import rerun as rr
    except ImportError as e:                                               # pragma: no cover
        raise ImportError("Rerun export needs rerun-sdk >= 0.23: pip install 'rerun-sdk>=0.23'") from e
    return rr


class RerunLogger:
    def __init__(self, app_id="perception", spawn=False, save_path=None, fps=None, recording_id=None,
                 point_radius=0.006, chi2q=CHI2_3_95, ellipsoid_flags=("predicted",), jpeg_quality=85):
        """spawn: start (or connect to) a local Rerun viewer; save_path: also/instead write an .rrd file.
        With neither, data is buffered in memory (rec.memory_recording() is not used: call .rec yourself).
        fps: camera rate, adds the "time" timeline. ellipsoid_flags: which points get uncertainty ellipsoids.
        jpeg_quality: images are JPEG-compressed in the recording (None = raw)."""
        rr = self.rr = _rr()
        self.rec = rr.RecordingStream(app_id, recording_id=recording_id)
        if spawn and save_path:
            self.rec.spawn(connect=False)
            self.rec.set_sinks(rr.GrpcSink(), rr.FileSink(str(save_path)))
        elif spawn:
            self.rec.spawn()
        elif save_path:
            self.rec.save(str(save_path))
        self.fps, self.point_radius, self.chi2q = fps, float(point_radius), float(chi2q)
        self.ellipsoid_codes = [FLAG[f] for f in ellipsoid_flags]
        self.jpeg_quality = jpeg_quality
        self.deformer = None; self.F = None; self.K = None; self.W2C = None; self.size = None

    # ------------------------------------------------------------------------------------------------------ static
    def log_setup(self, V, F, K, W2C, size, pidx=None, mesh_k=4):
        """Static scene: coordinate system, table plane, camera (pinhole + pose so the 3-D view shows it).
        V (Nv,3), F (Nf,3) template mesh (table frame); K (fx,fy,cu,cv) or 3x3; W2C (4,4) table -> camera;
        size (width, height) pixels; pidx (N,) template vertex ids of the particles (tracker.pidx; needed for the mesh)."""
        rr, rec = self.rr, self.rec
        self.K, self.W2C, self.size = K_matrix(K), np.asarray(W2C, np.float64), (int(size[0]), int(size[1]))
        self.F = np.asarray(F, np.int64)
        if pidx is not None:
            self.deformer = MeshDeformer(V, pidx, k=mesh_k)
        rec.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        V = np.asarray(V, np.float64)
        lo, hi = V[:, :2].min(0) - 0.25, V[:, :2].max(0) + 0.25
        quad = np.array([[lo[0], lo[1], 0], [hi[0], lo[1], 0], [hi[0], hi[1], 0], [lo[0], hi[1], 0]])
        rec.log("world/table", rr.Mesh3D(vertex_positions=quad, triangle_indices=[[0, 1, 2], [0, 2, 3]],
                                         albedo_factor=[200, 200, 210, 90]), static=True)
        C2W = np.linalg.inv(self.W2C)
        rec.log("world/camera", rr.Transform3D(translation=C2W[:3, 3], mat3x3=C2W[:3, :3]), static=True)
        rec.log("world/camera/image", rr.Pinhole(image_from_camera=self.K, resolution=list(self.size),
                                                 camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=0.1),
                static=True)
        rec.log("world/camera/depth", rr.Pinhole(image_from_camera=self.K, resolution=list(self.size),
                                                 camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=0.1),
                static=True)
        for name, col in (("hidden_share", [255, 150, 20]), ("hidden_sigma_cm", [220, 60, 60]),
                          ("honesty", [60, 120, 220])):
            rec.log(f"metrics/{name}", rr.SeriesLines(colors=[col], names=[name]), static=True)

    def _time(self, k):
        self.rec.set_time("frame", sequence=int(k))
        if self.fps:
            self.rec.set_time("time", duration=float(k) / float(self.fps))

    # ------------------------------------------------------------------------------------------------------ frame
    def log_frame(self, k, out, rgb=None, depth=None, grippers=None, alerts=None, keypoints=None, honesty=None,
                  status=None):
        """One frame. out: TrackerOutput (or anything with positions/covariance/flags/frame).
        grippers: SDK list [(xyz or None, closed), ...]; alerts: list of str; keypoints: {name: xyz (3,)};
        honesty: float or tracker.honesty_report() dict; status: precomputed frame_status (else computed here).
        Returns the frame status dict."""
        rr, rec = self.rr, self.rec
        self._time(k)
        P = np.asarray(out.positions, np.float64); f = flag_codes(out.flags)
        C = np.asarray(out.covariance, np.float64)
        ok = np.isfinite(P).all(1) & (f != FLAG["not_estimated"])
        cols = FLAG_COLORS[f]
        rec.log("world/object/points", rr.Points3D(P[ok], colors=cols[ok], radii=self.point_radius,
                                                   class_ids=f[ok].astype(np.uint16)))
        e = ok & np.isin(f, self.ellipsoid_codes) & np.isfinite(C).all((1, 2))
        if e.any():
            half, q = covariance_ellipsoids(C[e], self.chi2q)
            rec.log("world/object/uncertainty", rr.Ellipsoids3D(centers=P[e], half_sizes=half, quaternions=q,
                                                               colors=[255, 150, 20, 70], fill_mode="solid"))
        else:
            rec.log("world/object/uncertainty", rr.Clear(recursive=False))
        if self.deformer is not None and ok.sum() >= 1:
            rec.log("world/object/mesh", rr.Mesh3D(vertex_positions=self.deformer(np.where(ok[:, None], P, np.nan)),
                                                   triangle_indices=self.F, albedo_factor=[90, 140, 230, 200]))
        if grippers is not None:
            G = [(np.asarray(p, np.float64).ravel()[:3] if p is not None else None, bool(c)) for p, c in grippers]
            G = [(p, c) for p, c in G if p is not None and np.isfinite(p).all()]
            if G:
                rec.log("world/grippers", rr.Points3D([p for p, _ in G], radii=0.015,
                                                     colors=[[230, 40, 40] if c else [120, 120, 120] for _, c in G],
                                                     labels=[f"gripper {'closed' if c else 'open'}" for _, c in G]))
            else:
                rec.log("world/grippers", rr.Clear(recursive=False))
        if keypoints:
            names = list(keypoints)                       # name -> xyz, or name -> KeypointTracker dict
            KP = np.array([np.asarray(keypoints[n]["position"] if isinstance(keypoints[n], dict) else keypoints[n],
                                      np.float64).ravel()[:3] for n in names])
            rec.log("world/keypoints", rr.Points3D(KP, radii=0.012, colors=[250, 230, 40], labels=names,
                                                   show_labels=True))
        if rgb is not None:
            img = rr.Image(np.ascontiguousarray(rgb))
            if self.jpeg_quality:
                img = img.compress(jpeg_quality=int(self.jpeg_quality))
            rec.log("world/camera/image", img)
        if depth is not None:
            rec.log("world/camera/depth", rr.DepthImage(np.nan_to_num(np.asarray(depth, np.float32), nan=0.0,
                                                                      posinf=0.0, neginf=0.0), meter=1.0))
        if self.W2C is not None and ok.any():
            uv, z = project(self.W2C, self.K, P[ok])
            vis = z > 0
            rec.log("world/camera/image/points", rr.Points2D(uv[vis], colors=cols[ok][vis], radii=2.5))
        st = status or frame_status(out, honesty=honesty, grippers=grippers)
        rec.log("metrics/hidden_share", rr.Scalars(st["hidden_share"]))
        if st["hidden_sigma_cm_median"] is not None:
            rec.log("metrics/hidden_sigma_cm", rr.Scalars(st["hidden_sigma_cm_median"]))
        if st.get("honesty") is not None:
            rec.log("metrics/honesty", rr.Scalars(st["honesty"]))
        for a in list(st.get("alerts", [])) + list(alerts or []):
            rec.log("alerts", rr.TextLog(a, level="WARN"))
        return st

    def log_text(self, path, text, markdown=True):
        self.rec.log(path, self.rr.TextDocument(text, media_type="text/markdown" if markdown else None), static=True)

    def close(self):
        self.rec.flush()
        self.rec.disconnect()


def export_run_rrd(run_dir, rec_path=None, out_rrd="run.rrd", images=True, depth=False, log=print):
    """Saved run (bench/runs/<name>) -> .rrd. rec_path: its recording (default: from report.json); without a recording
    the camera, images, grippers and mesh are left out (points, ellipsoids and metrics only). Returns out_rrd."""
    run = load_run(run_dir)
    rec_path = find_recording(run, rec_path)
    r = None
    if rec_path:
        r = LightRecording(rec_path, rgb=images, depth=depth)
    fps = run.fps or (r.fps if r is not None else None)
    import re
    name = re.sub(r"[^A-Za-z0-9_-]", "_", str(run.report.get("info", {}).get("name", "run")))
    lg = RerunLogger(f"perception_{name}", save_path=out_rrd, fps=fps)
    if r is not None:
        lg.log_setup(r.V, r.F, r.K, r.W2C, r.size, pidx=run.vertex_ids)
    else:
        lg.rec.log("world", lg.rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    info = run.report.get("info", {}); h = run.report.get("scores", {}).get("honesty", {})
    honesty = h.get("coverage95_calibrated", h.get("coverage95_raw"))
    lg.log_text("report", f"# {info.get('name', 'run')}\n\n{info.get('source', '')}\n\nframes {run.T}, preset "
                          f"`{info.get('preset')}`, tracker {info.get('tracker')}\n\nhonesty (whole run, re-appearing "
                          f"points inside their 95% region): {honesty}")
    A = run.alerts_by_frame()
    for t in range(run.T):
        out = run.frame(t); k = int(run.frame_index[t])
        kw = {}
        if r is not None:
            kw["grippers"] = r.grippers(k)
            if images:
                kw["rgb"] = r.rgb[k]
            if depth:
                kw["depth"] = r.depth[k]
        lg.log_frame(k, out, alerts=A.get(k), honesty=honesty, **kw)
    lg.close()
    log(f"rerun: {run.T} frames -> {out_rrd}")
    return out_rrd


def read_rrd_entities(path):
    """Entity paths stored in an .rrd file (uses rerun.chunk.RrdReader, rerun-sdk >= 0.29)."""
    from rerun.chunk import RrdReader
    rd = RrdReader(str(path))
    paths = set()
    for ch in rd.stream().to_chunks():
        paths.add(str(ch.entity_path))
    return sorted(paths)
