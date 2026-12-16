"""`perception track`: run the SDK on a live camera (or any frame source) frame by frame.

    perception track --source realsense --calib calib.json --flat-template --rerun
    perception track --source bench/recordings/NAME --whole-object --mcap out.mcap --out bench/live/NAME
    perception track --source orbbec --calib calib.json --template shirt.obj --config perception.yaml --seconds 30

The point tracker sees every camera frame; the filter runs on every --filter-every'th frame (advance() in between),
as the research pipeline (TAPNext++ at 5x the filter rate). Hands/grippers: a recording carries them; a camera has none
unless --hands is given (not yet available for cameras: see README "Hands"), in which case the estimate of hidden
parts drifts much more (official test without hand input: 6.16 cm vs 2.35 cm with estimated hands).
"""
import json, os, sys, time
import numpy as np


def add_subparsers(sub):
    p = sub.add_parser("track", help="live tracking from a camera or frame source (Rerun / MCAP / saved run)")
    p.add_argument("--source", required=True, help="realsense[:serial] | orbbec[:serial] | recording folder | image folder")
    p.add_argument("--calib", help="calibration JSON from `perception calib table` (cameras and image folders)")
    p.add_argument("--template", help="template mesh .obj (metres, table frame, placed as the object lies at the start)")
    p.add_argument("--flat-template", action="store_true", help="build a flat template from the first frame's object mask")
    p.add_argument("--config", help="YAML/JSON run configuration (perception/sdk/runconfig.py)")
    p.add_argument("--preset", default=None); p.add_argument("--whole-object", action="store_true")
    p.add_argument("--filter-every", type=int, default=None, help="filter update every N camera frames (default 1)")
    p.add_argument("--frames", type=int, default=None); p.add_argument("--seconds", type=float, default=None)
    p.add_argument("--rerun", action="store_true", help="open a live Rerun viewer"); p.add_argument("--rrd", default=None)
    p.add_argument("--mcap", default=None); p.add_argument("--out", default=None, help="save estimates + summary here")
    p.add_argument("--monitor", default=None, help="handoff monitor threshold JSON (perception tasks calibrate-monitor)")
    p.add_argument("--realtime", action="store_true", help="pace recordings at their frame rate")
    p.set_defaults(func=cmd_track)


def _template(a, src, first):
    from perception.testbench.recording import read_obj
    W2C = getattr(src, "W2C", None)
    if a.template:
        V, F = read_obj(a.template); return V, F, W2C
    if a.flat_template:
        from perception.io.template import object_mask_from_depth, flat_template_from_mask
        m = first.mask if first.mask is not None else object_mask_from_depth(first.depth, first.K, W2C)
        V, F = flat_template_from_mask(m, first.depth, first.K, W2C)
        return V, F, W2C
    r = getattr(src, "r", None)                                       # a recording carries its template
    if r is not None:
        return r.V, r.F, W2C
    raise SystemExit("give --template FILE or --flat-template")


def cmd_track(a):
    import perception                                                 # noqa: F401 - BLAS thread cap
    from perception.io.sources import open_source
    from perception.sdk import DeformableTracker
    from perception.sdk import runconfig
    cfg = runconfig.load(a.config) if a.config else dict(runconfig.DEFAULTS)
    if a.preset: cfg["preset"] = a.preset
    if a.whole_object: cfg["whole_object"] = True
    if a.filter_every: cfg["tracker_every"] = a.filter_every
    every = max(int(cfg.get("tracker_every", 1)), 1)
    src = open_source(a.source, realtime=a.realtime) if os.path.isdir(a.source) else open_source(a.source)
    if a.calib:
        from perception.io.calib import load_calibration
        c = load_calibration(a.calib); src.W2C = c["W2C"]
        if os.path.isdir(a.source) and not hasattr(src, "r"):
            src.K = c["K"]
    if getattr(src, "W2C", None) is None:
        raise SystemExit("no camera-to-table calibration: run `perception calib table` and pass --calib")
    tr = rr = mc = mon = None; pos, cov, flg, times, fidx = [], [], [], [], []
    limit = a.frames or (int(a.seconds * (src.fps or 30)) if a.seconds else None)
    with src:
        for fr in src:
            if limit is not None and fr.index >= limit:
                break
            grips = fr.grippers if fr.grippers is not None else [(None, False), (None, False)]
            if tr is None:
                V, F, W2C = _template(a, src, fr)
                tr = DeformableTracker(V, F, fr.K, W2C, session=os.path.basename(a.source.rstrip("/\\")) or "live",
                                       capacity=max(3000, (limit or 0) // every + 2), **runconfig.tracker_kwargs(cfg))
                if a.rerun or a.rrd:
                    from perception.export.rerun_log import RerunLogger
                    rr = RerunLogger("perception", spawn=a.rerun, save_path=a.rrd, fps=(src.fps or 30) / every)
                    rr.log_setup(V, F, fr.K, W2C, src.size, pidx=tr.pidx)
                if a.mcap:
                    from perception.export.mcap_export import McapStateWriter
                    mc = McapStateWriter(a.mcap, fr.K, W2C, src.size, V, F, tr.pidx, fps=(src.fps or 30) / every)
                if a.monitor:
                    from perception.tasks.monitor import UncertaintyMonitor
                    mon = UncertaintyMonitor.load(a.monitor)
            elif fr.index % every:
                tr.advance(fr.rgb); continue
            t0 = time.perf_counter()
            o = tr.step(fr.rgb, fr.depth, grips, mask=fr.mask)
            times.append(time.perf_counter() - t0)
            alert = mon.update(o) if mon is not None else None
            alerts = [alert] if alert else None
            if alert:
                print(f"ALERT frame {fr.index}: {alert}", flush=True)
            if rr is not None:
                rr.log_frame(o.frame, o, rgb=fr.rgb, grippers=grips, alerts=alerts, honesty=tr.honesty_report())
            if mc is not None:
                mc.write_frame(o.frame, o, rgb=fr.rgb, grippers=grips, honesty=tr.honesty_report(), alerts=alerts)
            pos.append(o.positions); cov.append(o.covariance); fidx.append(fr.index)
            flg.append([{"observed": 0, "predicted": 1, "never_seen": 2, "not_estimated": 3}[str(f)] for f in o.flags])
            if len(pos) % 30 == 0:
                print(f"frame {fr.index}: {1000 * np.median(times[-30:]):.0f} ms/step, "
                      f"hidden {np.mean([str(f) != 'observed' for f in o.flags]):.0%}", flush=True)
    if mc is not None: mc.close()
    if rr is not None: rr.close()
    if tr is None:
        print("no frames"); return 1
    summ = dict(frames=len(pos), ms_per_step=round(1000 * float(np.median(times[1:])), 1) if len(times) > 1 else None,
                honesty=tr.honesty_report(), config=cfg, source=a.source)
    print(json.dumps({k: v for k, v in summ.items() if k != "config"}, indent=1, default=str))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        np.savez_compressed(os.path.join(a.out, "estimates.npz"), positions=np.asarray(pos, np.float32),
                            covariance=np.asarray(cov, np.float32), flags=np.asarray(flg, np.int8),
                            vertex_ids=tr.pidx, frame_index=np.asarray(fidx))
        json.dump(summ, open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8"), indent=1, default=str)
        print("saved", a.out)
    return 0
