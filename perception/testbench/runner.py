"""Run the SDK over a recording and write the run's results:

    <out>/<name>/estimates.npz   positions (T,N,3) m, covariance (T,N,3,3) m^2, flags (T,N) (metrics.FLAG codes),
                                 sampled template vertex ids (N,)
    <out>/<name>/report.json     everything measured (metrics.run_scores) + run information
    <out>/<name>/report.md       the same, readable
    <out>/<name>/viewer.html     interactive page (self-contained)
Batch: every recording in a folder, resumable (skips runs that already have report.json), plus summary.md/.csv and
index.html. Compare: two runs side by side.
"""
import csv, json, os, time
import numpy as np
from . import recording as rec_io
from .metrics import FLAG, run_scores
from .viewer import jpeg_b64, page_html

VERSION = "testbench 0.1"


def make_tracker(r, preset=None, recorded_tracks=False, whole_object=False):
    """SDK tracker for a loaded recording. Returns (tracker, preset)."""
    from perception.sdk import DeformableTracker, ReplayPointTracker
    preset = preset or ("tshirt" if r.meta.get("object_type") == "tshirt" else "generic")
    pt = None
    if recorded_tracks:
        if r.tracks is None:
            raise ValueError(f"{r.name}: --recorded-tracks given but the recording has no tracks.npz")
        pt = ReplayPointTracker(r.tracks["xy"], r.tracks["vis"])
    tr = DeformableTracker(r.V, r.F, r.K, r.W2C, preset=preset, point_tracker=pt, session=r.name,
                           whole_object=whole_object, warn_unvalidated=False, capacity=max(3000, r.T + 1))
    return tr, preset


def run(rec_path, out, preset=None, recorded_tracks=False, whole_object=False, viewer=True, log=print):
    r = rec_io.load(rec_path)
    tr, preset = make_tracker(r, preset, recorded_tracks, whole_object)
    s = r.streams; T = r.T
    N = len(tr.pidx)
    pos = np.full((T, N, 3), np.nan); cov = np.full((T, N, 3, 3), np.nan); flags = np.full((T, N), 3, np.int8)
    frames, times = [], []
    for k in range(T):
        t0 = time.time()
        o = tr.step(s["rgb"][k], s["depth"][k], r.grippers(k), mask=s["mask"][k] if "mask" in s else None)
        times.append(time.time() - t0)
        pos[k], cov[k] = o.positions, o.covariance
        flags[k] = [FLAG[str(f)] for f in o.flags]
        if viewer:
            frames.append(_viewer_frame(tr, o, s["rgb"][k], k))
    return finish(r, tr, preset, pos, cov, flags, times, frames if viewer else None, out,
                  "recorded tracks" if recorded_tracks else "TAPNext++ (live)", whole_object, log)


def finish(r, tr, preset, pos, cov, flags, times, frames, out, tracker_name, whole_object=False, log=print, frame_idx=None):
    """Scores, report.md/json, estimates.npz and (if frames is not None) viewer.html for a finished session.
    frame_idx: recording frame of each row of pos (live mode with dropped frames); default 0 .. len(pos)-1."""
    from perception.sdk import VALIDATED
    s = r.streams; T = len(pos); N = pos.shape[1]; viewer = frames is not None
    fi = np.arange(T) if frame_idx is None else np.asarray(frame_idx)
    gt = gt_vis = None
    if r.ground_truth is not None:
        gt = r.ground_truth["verts"][fi][:, tr.pidx].astype(np.float64)
        if "visible" in r.ground_truth and r.ground_truth.get("visible_known", np.ones(len(r.V), bool))[tr.pidx].all():
            gt_vis = r.ground_truth["visible"][fi][:, tr.pidx]
    S = run_scores(pos, cov, flags, s["gripper_pos"][fi].astype(np.float64), s["gripper_closed"][fi].astype(bool),
                   tr.honesty_report(), gt, gt_vis)
    for e in S["grasps"]["events"]:
        e["frame"] = int(fi[e["frame"]])                       # recording frame number (differs when frames were dropped)
    ms = float(np.median(times[1:]) * 1000) if T > 1 else None
    info = dict(name=r.name, recording=r.path, object_type=r.meta.get("object_type"), source=r.meta.get("source"),
                preset=preset, validated=preset in VALIDATED and r.meta.get("object_type") == "tshirt",
                frames=T, frames_dropped=int(fi[-1] + 1 - T) if T else 0,
                seconds=round((fi[-1] + 1 if T else 0) / float(r.meta["fps"]), 2), fps=float(r.meta["fps"]),
                tracker=tracker_name, whole_object=bool(whole_object),
                ms_per_frame=round(ms, 1) if ms else None, spacing_cm=round(tr.frames.sp * 100, 2),
                ground_truth=gt is not None, version=VERSION, date=time.strftime("%Y-%m-%d %H:%M"))
    d = os.path.join(out, r.name); os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, "estimates.npz"), positions=pos.astype(np.float32),
                        covariance=cov.astype(np.float32), flags=flags, vertex_ids=tr.pidx, frame_index=fi)
    if viewer:
        H, W = s["rgb"].shape[1:3]  # noqa
        vinfo = dict(sequence=r.name, garment=r.meta.get("garment", r.meta.get("object_type")), frames=T,
                     seconds=info["seconds"], spacing_cm=info["spacing_cm"], tracked=int(len(tr.nodes)), points=N,
                     tracker=info["tracker"], whole_object=bool(whole_object), ms_per_frame=info["ms_per_frame"],
                     honesty=S["honesty"], size=int(max(H, W)), width=int(W), height=int(H), fps=info["fps"])
        open(os.path.join(d, "viewer.html"), "w", encoding="utf-8").write(page_html(vinfo, frames))
    report = dict(info=info, scores=S)
    try:                                                         # task outputs (perception/tasks, docs/TASK_OUTPUTS.md)
        from perception.tasks import task_report
        TR = task_report(d, r.path, every=5)
        json.dump(TR, open(os.path.join(d, "tasks.json"), "w", encoding="utf-8"), indent=1, default=float)
        report["tasks"] = {k: TR[k] for k in ("last", "keypoint_quality") if k in TR}
    except Exception as e:                                       # noqa: BLE001 - tasks are extra; never lose a run
        report["tasks"] = dict(error=f"{e.__class__.__name__}: {e}")
    open(os.path.join(d, "report.md"), "w", encoding="utf-8").write(report_md(report))
    json.dump(report, open(os.path.join(d, "report.json"), "w", encoding="utf-8"), indent=1)   # last = complete
    log(f"{r.name}: {T} frames, {info['ms_per_frame']} ms/frame -> {d}")
    return d


def _viewer_frame(tr, out, rgb, k):
    est = out.positions; ok = np.isfinite(est[:, 0])
    uv = np.full((len(est), 2), np.nan); zc = np.full(len(est), np.nan)
    if ok.any():
        C, uv[ok] = tr.frames.project(est[ok]); zc[ok] = C[:, 2]
    sd = np.full(len(est), np.nan)
    if np.isfinite(out.covariance).any():
        sd[ok] = np.sqrt(np.clip(np.trace(out.covariance[ok], axis1=1, axis2=2) / 3, 0, None))
    rpx = np.where(np.isfinite(sd) & (zc > 0), tr.frames.fx * sd / np.where(zc > 0, zc, 1), 0.0)
    gp = [[round(float(c), 4) for c in tr.frames.to_table(tr.ep.g[k, h])] + [int(tr.ep.gf[k, h])] for h in range(tr.ep.g.shape[1])]
    return dict(img=jpeg_b64(rgb), p=np.round(np.nan_to_num(est, nan=0.0), 4).tolist(),
                uv=np.round(np.nan_to_num(uv, nan=-1.0), 1).tolist(), sd=np.round(np.nan_to_num(sd, nan=0.0) * 100, 2).tolist(),
                r=np.round(np.nan_to_num(rpx, nan=0.0), 1).tolist(), f=[FLAG[str(x)] for x in out.flags], g=gp)


def _f(x, nd=2, unit=""):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}{unit}"


def report_md(R):
    i, S = R["info"], R["scores"]
    v, u, h, g, o = S["visibility"], S["uncertainty"], S["honesty"], S["grasps"], S["outcome"]
    L = [f"# Run report: {i['name']}", "",
         f"{i['source']}  ", f"Object type **{i['object_type']}**, preset `{i['preset']}`, {i['frames']} frames "
         f"({i['seconds']} s), tracker: {i['tracker']}, {i['ms_per_frame']} ms/frame. {i['version']}, {i['date']}.", ""]
    if not i["validated"]:
        L += ["> **Not validated for this object type.** Only T-shirts are validated; treat every number below as "
              "experimental.", ""]
    L += ["## What was seen", "",
          "| measure | value |", "|---|---|",
          f"| points sampled on the object | {v['points_sampled']} (estimated: {v['points_estimated']}) |",
          f"| tracked from the first frame | {v['tracked_from_start']:.0%} |",
          f"| ever observed during the run | {v['ever_observed']:.0%} |",
          f"| average share hidden per frame | {v['mean_hidden_share']:.0%} |", "",
          "## How sure the estimate is", "",
          "| measure | value |", "|---|---|",
          f"| hidden points, 1-sd radius (median over all hidden point-frames) | {_f(u.get('hidden_sd_cm'), 1, ' cm')} |",
          f"| hidden points, 1-sd radius (median over frames) | {_f(u['hidden_sd_cm_median'], 1, ' cm')} |",
          f"| hidden points, 1-sd radius (90th percentile) | {_f(u['hidden_sd_cm_p90'], 1, ' cm')} |",
          f"| frames where hidden cloth is uncertain (median > {u['threshold_cm']} cm) | {u['frames_above_threshold']} of {i['frames']} |",
          f"| honesty check: re-appearing points inside their 95% region (target {_f(h.get('target', 0.95), 2)}) | "
          f"{_f(h.get('coverage95_calibrated'), 2)} from {h.get('reobservations', 0)} re-appearances |", "",
          "## Grasps", "",
          f"{g['n']} grasps; target point hidden just before the grasp: {g['hidden_targets']}; risky (hidden and "
          f"1-sd radius > {u['threshold_cm']} cm): **{g['risky']}**.", ""]
    if g["events"]:
        L += ["| frame | gripper | target hidden before | 1-sd radius | distance gripper-point | risky |" +
              (" true error |" if "true_error_cm" in g["events"][0] else ""),
              "|---|---|---|---|---|---|" + ("---|" if "true_error_cm" in g["events"][0] else "")]
        for e in g["events"]:
            L.append(f"| {e['frame']} | {e['gripper']} | {'yes' if e['hidden_before'] else 'no'} | {_f(e['sd_cm'], 1, ' cm')} | "
                     f"{_f(e['distance_cm'], 1, ' cm')} | {'**yes**' if e['risky'] else 'no'} |" +
                     (f" {_f(e['true_error_cm'], 1, ' cm')} |" if "true_error_cm" in e else ""))
        L.append("")
    L += ["## Shape change (start → end)", "",
          "Geometric measures from the estimate, not a fold-quality score.", "",
          "| measure | start | end |", "|---|---|---|",
          f"| footprint (top-down area) | {_f(o['start']['footprint_m2'] * 1e4, 0, ' cm²')} | {_f(o['end']['footprint_m2'] * 1e4, 0, ' cm²')} |",
          f"| height (95th pct.) | {_f(o['start']['height_cm'], 1, ' cm')} | {_f(o['end']['height_cm'], 1, ' cm')} |",
          f"| extent x × y | {o['start']['extent_cm'][0]} × {o['start']['extent_cm'][1]} cm | {o['end']['extent_cm'][0]} × {o['end']['extent_cm'][1]} cm |",
          f"| footprint ratio end/start | | {_f(o['footprint_ratio'], 2)} |", ""]
    if "ground_truth" in S:
        t = S["ground_truth"]; ot = t["outcome_truth"]
        L += ["## Accuracy against ground truth (simulated recording)", "",
              "| measure | value |", "|---|---|",
              f"| mean error, all estimated points | {_f(t['err_all_cm'], 2, ' cm')} |",
              f"| mean error, hidden points | {_f(t['err_hidden_cm'], 2, ' cm')} |",
              f"| mean error, visible points | {_f(t['err_observed_cm'], 2, ' cm')} |",
              f"| frames with mean error < 3 cm / < 5 cm | {t['a3cm']:.0%} / {t['a5cm']:.0%} |",
              f"| hidden points inside their 95% region (target 0.95) | {_f(t['hidden_coverage95'], 2)} |",
              f"| footprint ratio: estimate vs truth | {_f(o['footprint_ratio'], 2)} vs {_f(ot['footprint_ratio'], 2)} |",
              f"| end height: estimate vs truth | {_f(o['end']['height_cm'], 1, ' cm')} vs {_f(ot['end']['height_cm'], 1, ' cm')} |", "",
              f"Hidden = {t['hidden_from']}.", ""]
    tk = R.get("tasks") or {}
    if tk.get("last"):
        t = tk["last"]; lay = t.get("layers") or {}; fl = t.get("flatness") or {}
        L += ["## Task outputs at the last frame (`tasks.json`; definitions docs/TASK_OUTPUTS.md)", "",
              "| measure | value |", "|---|---|",
              f"| coverage (top-down area / flat area) | {_f(t.get('coverage'), 2)} |"]
        for k, v in lay.items():
            if isinstance(v, (int, float)):
                L.append(f"| layers: {k} | {_f(v, 2)} |")
        for k, v in fl.items():
            if isinstance(v, (int, float)):
                L.append(f"| flatness: {k} | {_f(v, 2)} |")
        for k, v in (t.get("predicates") or {}).items():
            pv = v.get("p") if isinstance(v, dict) else v
            if isinstance(pv, (int, float)):
                L.append(f"| P({k}) | {_f(pv, 2)} |")
        L += ["", "Keypoints, grasp candidates and the per-frame series are in `tasks.json`.", ""]
    elif tk.get("error"):
        L += ["## Task outputs", "", f"not computed: {tk['error']}", ""]
    L += ["## Limits", "",
          "- Validated for T-shirts only (simulated hidden-part error ~2.5 cm; real-cloth hidden accuracy has no ground truth).",
          "- Points never seen are prior guesses; the honesty check can only test points that re-appear.",
          "- Viewer: `viewer.html` next to this file.", ""]
    return "\n".join(L)


# --------------------------------------------------------------------------------------------------- batch / compare
ROW = [("frames", lambda R: R["info"]["frames"]), ("object", lambda R: R["info"]["object_type"]),
       ("validated", lambda R: R["info"]["validated"]),
       ("ever_observed", lambda R: R["scores"]["visibility"]["ever_observed"]),
       ("hidden_share", lambda R: R["scores"]["visibility"]["mean_hidden_share"]),
       ("hidden_sd_cm", lambda R: R["scores"]["uncertainty"].get("hidden_sd_cm", R["scores"]["uncertainty"]["hidden_sd_cm_median"])),
       ("uncertain_frames", lambda R: R["scores"]["uncertainty"]["frames_above_threshold"]),
       ("honesty95", lambda R: R["scores"]["honesty"].get("coverage95_calibrated")),
       ("grasps", lambda R: R["scores"]["grasps"]["n"]), ("risky_grasps", lambda R: R["scores"]["grasps"]["risky"]),
       ("footprint_ratio", lambda R: R["scores"]["outcome"]["footprint_ratio"]),
       ("err_hidden_cm", lambda R: R["scores"].get("ground_truth", {}).get("err_hidden_cm")),
       ("ms_per_frame", lambda R: R["info"]["ms_per_frame"])]


def load_report(d):
    return json.load(open(os.path.join(d, "report.json"), encoding="utf-8"))


def batch(rec_dir, out, force=False, log=print, **kw):
    recs = sorted(p for p in (os.path.join(rec_dir, x) for x in os.listdir(rec_dir)) if rec_io.is_recording(p))
    for i, p in enumerate(recs):
        name = json.load(open(os.path.join(p, "recording.json"), encoding="utf-8"))["name"]
        if not force and os.path.exists(os.path.join(out, name, "report.json")):
            log(f"[{i + 1}/{len(recs)}] skip {name} (done)"); continue
        log(f"[{i + 1}/{len(recs)}] {name}")
        try:
            run(p, out, log=log, **kw)
        except Exception as e:                                   # noqa: BLE001 - one bad recording must not stop a batch
            log(f"  FAILED: {e}")
    return summary(out)


def summary(out):
    runs = sorted(d for d in os.listdir(out) if os.path.exists(os.path.join(out, d, "report.json")))
    R = [load_report(os.path.join(out, d)) for d in runs]
    with open(os.path.join(out, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["run"] + [k for k, _ in ROW])
        for d, r in zip(runs, R):
            w.writerow([d] + [fn(r) for _, fn in ROW])
    fmt = lambda x: "–" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x))
    L = [f"# Batch summary ({len(R)} runs)", "", "| run | " + " | ".join(k for k, _ in ROW) + " |",
         "|---|" + "---|" * len(ROW)]
    for d, r in zip(runs, R):
        L.append(f"| [{d}]({d}/report.md) | " + " | ".join(fmt(fn(r)) for _, fn in ROW) + " |")
    L += ["", "Columns: ever_observed / hidden_share = shares of sampled points; hidden_sd_cm = median 1-sd radius over all "
          "hidden point-frames; uncertain_frames = frames whose hidden 1-sd radius exceeds 3 cm; honesty95 = re-appearing "
          "points inside their 95% region (target 0.88 since 4 Dec 2026: tracker errors count as misses); risky_grasps = grasps of hidden, uncertain points; "
          "footprint_ratio = end/start top-down area; err_hidden_cm = error of hidden points vs ground truth "
          "(simulated recordings only)."]
    open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    rows = "".join(f'<tr><td><a href="{d}/viewer.html">{d}</a> · <a href="{d}/report.md">report</a></td>' +
                   "".join(f"<td>{fmt(fn(r))}</td>" for _, fn in ROW) + "</tr>" for d, r in zip(runs, R))
    html_ = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Runs</title><style>body{{font-family:system-ui,"
             f"sans-serif;margin:24px}}td,th{{padding:3px 8px;border-bottom:1px solid #ddd;font-size:13px;text-align:left}}"
             f"</style></head><body><h1>Runs ({len(R)})</h1><table><tr><th>run</th>" +
             "".join(f"<th>{k}</th>" for k, _ in ROW) + f"</tr>{rows}</table></body></html>")
    open(os.path.join(out, "index.html"), "w", encoding="utf-8").write(html_)
    return os.path.join(out, "summary.md")


def compare(a, b):
    A, B = load_report(a), load_report(b)
    L = [f"| measure | {A['info']['name']} | {B['info']['name']} |", "|---|---|---|"]
    fmt = lambda x: "–" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))
    for k, fn in ROW:
        L.append(f"| {k} | {fmt(fn(A))} | {fmt(fn(B))} |")
    return "\n".join(L)
