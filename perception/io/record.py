"""Record a camera (any FrameSource) into a perception-recording/1 folder that `perception run` / `live` can play.

    with open_source("realsense") as src:
        record(src, "bench/recordings/fold01", seconds=20, object_type="tshirt",
               calib="calib.json", flat_template=True, grippers_fn=robot.grippers)

grippers_fn(frame) -> [(xyz table metres or None, closed bool), ...] (same list the SDK's step() takes), called once
per frame; without it the gripper streams are NaN / False (frames from a recording keep the recording's grippers).
Template: template_obj (an .obj already in the table frame where the object lies), template=(V, F), or
flat_template=True (planar mesh built from the first frame's depth mask - for a garment lying flat on the table).
Frames are kept in RAM until the end: ~1.2 MB per 640x480 frame (20 s at 30 fps ~ 0.7 GB); use `every` to decimate.
"""
import os, time
import numpy as np
from perception.testbench import recording as rec_io


def _calib(calib, source):
    if calib is None:
        W2C = getattr(source, "W2C", None)
        if W2C is None:
            raise ValueError("no calibration: pass calib= (calib.json or dict) - run `perception calib table` first")
        return dict(K=tuple(source.K), W2C=np.asarray(W2C, float))
    if isinstance(calib, str):
        from .calib import load_calibration
        calib = load_calibration(calib)
    return dict(calib, K=tuple(calib["K"]), W2C=np.asarray(calib["W2C"], float))


def record(source, out_path, seconds=None, frames=None, object_type="tshirt", template_obj=None, grippers_fn=None,
           calib=None, template=None, flat_template=False, every=1, name=None, notes="", mask_fn=None, verbose=True):
    """Record frames from an (opened) FrameSource. Stops after `seconds` of source time or `frames` kept frames (or at
    the end of the source). Returns the recording path. mask_fn(frame) -> (H,W) bool optional object mask stream."""
    cal = _calib(calib, source); K, W2C = cal["K"], cal["W2C"]
    if seconds is None and frames is None and not hasattr(source, "__len__"):
        raise ValueError("live source: give seconds= or frames=")
    rgb, dep, gp, gc, mk, ts = [], [], [], [], [], []
    t_wall = time.perf_counter()
    for k, f in enumerate(source):
        if seconds is not None and f.t > seconds:
            break
        if k % every:
            continue
        if tuple(np.round(f.K, 3)) != tuple(np.round(K, 3)) and not rgb:
            print(f"warning: source K {tuple(f.K)} differs from the calibration K {tuple(K)} (calibrated at another "
                  "resolution?); the calibration K is written")
        g = grippers_fn(f) if grippers_fn else f.grippers
        rgb.append(np.asarray(f.rgb, np.uint8)); dep.append(np.asarray(f.depth, np.float32)); ts.append(f.t)
        gp.append([np.full(3, np.nan) if p is None else np.asarray(p, float) for p, _ in (g or [])])
        gc.append([bool(c) for _, c in (g or [])])
        m = mask_fn(f) if mask_fn else f.mask
        mk.append(m)
        if verbose and len(rgb) % 30 == 0:
            print(f"  {len(rgb)} frames ({f.t:.1f} s)", flush=True)
        if frames is not None and len(rgb) >= frames:
            break
    if not rgb:
        raise RuntimeError("no frames recorded")
    T = len(rgb); G = max([len(x) for x in gc] + [1])
    P = np.full((T, G, 3), np.nan, np.float32); C = np.zeros((T, G), bool)
    for t in range(T):
        if gc[t]:
            P[t, :len(gc[t])] = np.array(gp[t]); C[t, :len(gc[t])] = gc[t]
    streams = dict(rgb=np.stack(rgb), depth=np.stack(dep), gripper_pos=P, gripper_closed=C)
    if all(m is not None for m in mk):
        streams["mask"] = np.stack(mk).astype(bool)
    # template at the first frame
    if template_obj is not None:
        V, F = rec_io.read_obj(template_obj)
    elif template is not None:
        V, F = (np.asarray(x) for x in template)
    elif flat_template:
        from .template import object_mask_from_depth, flat_template_from_mask
        m0 = streams["mask"][0] if "mask" in streams else object_mask_from_depth(dep[0], K, W2C)
        if m0.sum() < 200:
            raise RuntimeError("flat template: no object found above the table in the first frame (check calibration)")
        V, F = flat_template_from_mask(m0, dep[0], K, W2C, garment=object_type)
    else:
        raise ValueError("give template_obj=, template=(V, F) or flat_template=True")
    dt = float(np.median(np.diff(ts))) if T > 1 else 0.0               # kept-frame spacing (includes `every`)
    fps = 1.0 / dt if dt > 0 else float(getattr(source, "fps", 30.0) or 30.0) / every
    H, W = streams["rgb"].shape[1:3]
    cam = dict(K=[float(x) for x in K], W2C=np.asarray(W2C, float).tolist(), width=int(W), height=int(H))
    for k in ("rms_px", "n_corners", "plane_rms_mm", "plane_angle_deg", "method", "date"):
        if k in cal:
            cam.setdefault("calibration", {})[k] = cal[k]
    meta = dict(name=name or os.path.basename(os.path.normpath(out_path)), object_type=object_type, fps=fps, camera=cam,
                source=f"perception record from {type(source).__name__}" + (
                    f" {getattr(source, 'device_name', '')} {getattr(source, 'device_serial', '')}".rstrip()),
                notes=notes)
    rec_io.save(out_path, meta, V, F, streams)
    if verbose:
        print(f"recorded {T} frames ({fps:.1f} fps, {time.perf_counter() - t_wall:.1f} s wall) -> {out_path}")
    return out_path
