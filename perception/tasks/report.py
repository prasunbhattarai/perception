"""Task-level report of one saved run: keypoints, cloth-state metrics, predicates, grasp candidates, alerts (16 Dec 2026).

    from perception.tasks import task_report
    rep = task_report("bench/runs/<name>", "bench/recordings/<name>", every=5, monitor="bench/monitor.json")

Reads only estimates.npz, recording.json, template.obj and (if present) ground_truth.npz - not the image streams.
Returns a JSON-able dict; with ground truth every quantity is also computed on the truth (`truth` keys) and the
keypoint errors / 95%-region coverage are given, so the report says how far its own numbers can be trusted.
"""
import json, os
import numpy as np

from ..testbench.recording import read_obj
from .keypoints import tshirt_keypoints, extreme_keypoints, KeypointTracker, inside95
from .metrics import (TemplateDeformer, Grid, layer_map, layer_stats, flatness, covered_mask, fold_line,
                      iou_with_target, tshirt_predicates)
from .grasp import grasp_candidates
from .monitor import UncertaintyMonitor


def _j(x):
    """numpy -> JSON-able (rounded)."""
    if isinstance(x, dict):
        return {k: _j(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_j(v) for v in x]
    if isinstance(x, np.ndarray):
        return _j(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 5)
    return x


def load_light(rec_path):
    meta = json.load(open(os.path.join(rec_path, "recording.json"), encoding="utf-8"))
    V, F = read_obj(os.path.join(rec_path, "template.obj"))
    gt = os.path.join(rec_path, "ground_truth.npz")
    G = np.load(gt)["verts"].astype(np.float64) if os.path.exists(gt) else None
    return meta, V, F, G


class TaskContext:
    """Everything that depends only on the template (built once per run / tracker)."""

    def __init__(self, V, F, pidx, object_type="tshirt"):
        self.V, self.F, self.pidx = np.asarray(V, np.float64), np.asarray(F), np.asarray(pidx)
        self.tshirt = object_type == "tshirt"
        if self.tshirt:
            self.kp_vids, self.frame = tshirt_keypoints(self.V, self.F, return_frame=True)
        else:
            self.kp_vids, self.frame = extreme_keypoints(self.V), None
        self.deform = TemplateDeformer(self.V, self.F, self.pidx)
        self.kt = KeypointTracker(self.pidx, self.V, self.kp_vids, F=self.F)
        self.flat_area = covered_mask(self.V, self.F, Grid.around(self.V)).sum() * 1e-4

    def state(self, Vd, kps=None, full=False):
        """Metrics of a deformed template Vd (estimate or truth)."""
        lm = layer_map(Vd, self.F, self.V)
        r = dict(coverage=float(lm["layers"].astype(bool).sum() * 1e-4 / self.flat_area), layers=layer_stats(lm),
                 flatness=flatness(lm))
        if full:
            ax = self.frame["v"] if self.frame else None
            r["fold_line"] = fold_line(Vd, self.F, self.V, ax)
            if self.tshirt and kps is not None:
                r["predicates"] = tshirt_predicates(Vd, self.F, self.V, kps, self.frame, lm=lm)
        return r, lm


def task_report(run_dir, rec_path, every=5, monitor=None, k_grasp=5, prefer="visible", target=None):
    """monitor: UncertaintyMonitor or path to its JSON (alerts listed when given); target: (V,3) target shape of the
    same template (IoU after rigid alignment)."""
    e = np.load(os.path.join(run_dir, "estimates.npz"))
    pos, cov, fl = e["positions"].astype(np.float64), e["covariance"].astype(np.float64), e["flags"]
    meta, V, F, G = load_light(rec_path)
    ctx = TaskContext(V, F, e["vertex_ids"], meta.get("object_type", "tshirt"))
    T = len(pos); frames = sorted(set(range(0, T, every)) | {T - 1})
    rep = dict(run=os.path.basename(os.path.normpath(run_dir)), object_type=meta.get("object_type"),
               keypoint_quality=(ctx.frame or {}).get("quality", ["generic"]), keypoint_vids=ctx.kp_vids,
               frames=frames, keypoints={n: dict(position=[], sigma_cm=[], visible=[]) for n in ctx.kp_vids},
               over_time=dict(coverage=[], max_layers=[], frac_multi_layer=[], height_sd_cm=[]))
    if G is not None:
        rep["truth"] = dict(coverage=[], max_layers=[], frac_multi_layer=[], keypoint_error_cm=[], keypoint_in95=[])
    for t in frames:
        kps = ctx.kt(pos[t], cov[t], fl[t])
        Vd = ctx.deform(pos[t])
        st, lm = ctx.state(Vd, kps, full=t == T - 1)
        for n, d in kps.items():
            k = rep["keypoints"][n]; k["position"].append(d["position"]); k["sigma_cm"].append(d["sigma_cm"])
            k["visible"].append(d["visible"])
        o = rep["over_time"]
        o["coverage"].append(st["coverage"]); o["max_layers"].append(st["layers"]["max_layers"])
        o["frac_multi_layer"].append(1 - st["layers"]["frac1"]); o["height_sd_cm"].append(st["flatness"]["height_sd_cm"])
        if G is not None:
            gt_kps = {n: dict(d, position=G[t, d["vid"]], covariance=1e-10 * np.eye(3)) for n, d in kps.items()}
            sg, lg = ctx.state(G[t], gt_kps, full=t == T - 1)
            tr = rep["truth"]
            tr["coverage"].append(sg["coverage"]); tr["max_layers"].append(sg["layers"]["max_layers"])
            tr["frac_multi_layer"].append(1 - sg["layers"]["frac1"])
            tr["keypoint_error_cm"].append({n: float(np.linalg.norm(d["position"] - G[t, d["vid"]]) * 100)
                                            for n, d in kps.items()})
            tr["keypoint_in95"].append({n: inside95(G[t, d["vid"]], d["position"], d["covariance"])
                                        for n, d in kps.items() if np.isfinite(d["covariance"]).all()})
        if t == T - 1:
            rep["last"] = dict(frame=t, **st)
            rep["grasp_candidates"] = grasp_candidates(dict(positions=pos[t], covariance=cov[t], flags=fl[t]), Vd, F,
                                                       ctx.pidx, ctx.V, k=k_grasp, prefer=prefer, keypoints=kps, lm=lm)
            if G is not None:
                rep["truth"]["last"] = sg
                g = Grid.around(Vd, G[t]); le = layer_map(Vd, F, V, grid=g)["layers"]; lt = layer_map(G[t], F, V, grid=g)["layers"]
                u = (le > 0) | (lt > 0)
                rep["truth"]["layer_agreement"] = float((le[u] == lt[u]).mean())
                rep["truth"]["multi_layer_agreement"] = float(((le[u] >= 2) == (lt[u] >= 2)).mean())
                rep["truth"]["iou_est_vs_truth"] = iou_with_target(Vd, F, G[t], n_rot=36)[0]
            if target is not None:
                rep["last"]["iou_with_target"] = iou_with_target(Vd, F, np.asarray(target, np.float64))[0]
    if monitor is not None:
        m = UncertaintyMonitor.load(monitor) if isinstance(monitor, str) else monitor
        seq = m.sequence(pos, cov, fl)
        rep["alerts"] = dict(score=m.name, alpha=m.alpha, window=m.window, threshold=m.threshold,
                             frames=[int(i) + 1 for i in m.run_alarms(seq)], per_frame_score=seq)
    return _j(rep)
