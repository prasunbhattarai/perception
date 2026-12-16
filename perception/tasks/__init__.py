"""Task outputs on top of the SDK's hidden-state estimate (16 Dec 2026): what a garment-manipulation planner asks for.

    from perception.tasks import tshirt_keypoints, KeypointTracker, TemplateDeformer, layer_map, grasp_candidates, ...
    kp  = tshirt_keypoints(tr.V, tr.F)                       # name -> template vertex id (no labels needed)
    kt  = KeypointTracker(tr.pidx, tr.V, kp, F=tr.F)
    dfm = TemplateDeformer(tr.V, tr.F, tr.pidx)
    out = tr.step(rgb, depth, grippers)
    kps = kt.step(out)                                       # name -> position, covariance, sigma_cm, visible, ambiguity
    Vd  = dfm(out.positions)                                 # whole template mesh now (hidden layers included)
    lm  = layer_map(Vd, tr.F, tr.V); layer_stats(lm); flatness(lm); fold_line(Vd, tr.F, tr.V)
    grasp_candidates(out, Vd, tr.F, tr.pidx, tr.V, keypoints=kps)
    mon = UncertaintyMonitor.load("monitor.json"); alert = mon.update(out)

Definitions, validation and measured agreement: docs/TASK_OUTPUTS.md.
"""
from .metrics import (TemplateDeformer, deform_template, Grid, covered_mask, coverage, layer_map, layer_stats, flatness,
                      fold_line, iou_with_target, tshirt_predicates, rigid2d)
from .keypoints import tshirt_keypoints, tshirt_frame, extreme_keypoints, KeypointTracker, TSHIRT, inside95
from .grasp import grasp_candidates, point_risk, vertex_normals
from .monitor import (UncertaintyMonitor, Alert, hidden_p90_sd, keypoint_sd_score, conformal_threshold, windowed,
                      auroc)
from .report import task_report, TaskContext

__all__ = ["TemplateDeformer", "deform_template", "Grid", "covered_mask", "coverage", "layer_map", "layer_stats",
           "flatness", "fold_line", "iou_with_target", "tshirt_predicates", "rigid2d", "tshirt_keypoints",
           "tshirt_frame", "extreme_keypoints", "KeypointTracker", "TSHIRT", "inside95", "grasp_candidates",
           "point_risk", "vertex_normals", "UncertaintyMonitor", "Alert", "hidden_p90_sd", "keypoint_sd_score",
           "conformal_threshold", "windowed", "auroc", "task_report", "TaskContext"]
