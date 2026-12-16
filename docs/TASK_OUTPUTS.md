# Task outputs (`perception/tasks/`)

16 Dec 2026. What a garment-handling planner asks of a state estimator, computed from the SDK's per-frame output
(`TrackerOutput`: 225 particles with calibrated covariance, flags, ambiguity) and the template mesh. Every number below
comes from `python -m perception.tasks.validate` on the saved runs in `bench/` (10 simulated VR-Folding T-shirt runs
with ground truth, 36 real folds without). Tests: `python -m tests.test_tasks`.

## Why these outputs

| Need (who uses it) | Output here |
|---|---|
| Standard cloth scores: normalised coverage (FlingBot, Ha & Song, CoRL 2021); IoU with a goal shape after the best rigid alignment (Cloth Funnels, Canberk et al., ICRA 2023; UniFolding, Xue et al., CoRL 2023) | `coverage`, `iou_with_target` |
| What only a hidden-state estimator can give: how many layers lie where, how flat the top is, where the fold is, whether a sleeve is tucked under | `layer_map`, `layer_stats`, `flatness`, `fold_line`, `tshirt_predicates` |
| Semantic grasp points (shoulders, sleeve ends, hem corners, collar) with 3-D position, uncertainty, visibility | `tshirt_keypoints`, `KeypointTracker` |
| Where to grasp now, ranked by how sure we are and whether it is reachable | `grasp_candidates`, `point_risk` |
| When to stop and regrasp / hand off, with a false-alarm rate the user sets (FIPER, NeurIPS 2025, arXiv 2510.09459; FAIL-Detect, RSS 2025, arXiv 2503.08558: calibrate on successful runs only, alarm on a windowed score) | `UncertaintyMonitor` |
| One JSON per run for the testbench report | `task_report` |

## Common machinery: the deformed template

`TemplateDeformer(V, F, pidx)` places every template vertex from the 225 particles:
`v_t = sum_j w_j (p_j,t + R_j (v_0 - p_j,0))` over the k = 6 nearest particles on the template (distance along mesh
edges where connected, otherwise 3x straight-line distance), weights `1/(d + 1 cm)^2`, `R_j` the particle's local
rotation (weighted Kabsch fit over its 8 nearest particles, first frame to now). The rotation term moves a folded-over
flap's offsets with the flap (a plain displacement average leaves them unflipped). Particles that are not estimated
(NaN) are skipped and the next nearest are used.

Interpolation error alone (TRUE particle positions in, compared with the true mesh, 10 VR-Folding runs): 0.5-1.2 cm
mean over all vertices per run; at the keypoints median 0.42 cm, rms 1.09 cm, 95th percentile 2.46 cm.

Rasterisation (`_cell_face`): top-down on a 1 cm grid; each triangle is split into sub-triangles of at most half a cell
and their centroids mark the cells it covers; the face plane's height at the cell centre is kept.

## 1. Keypoints

**`tshirt_keypoints(V, F)`** returns `{name: template vertex id}` for collar, left/right shoulder, left/right sleeve end,
left/right armpit, left/right hem corner, hem centre. No labels: from the top-down outline.
1. Outline mask; open it with a disk of growing radius (8-24% of sqrt(area)) until what the opening removed contains two
   big pieces on opposite sides of the rest: those are the sleeves, the rest the torso.
2. Lateral axis from one sleeve-torso seam to the other; body axis perpendicular, pointing to the side where the sleeves
   attach (= collar side; also holds for long sleeves hanging down).
3. Sleeve end = sleeve pixel farthest from the torso centre; shoulder / armpit = collar-most / hem-most pixel of the
   seam; collar / hem centre = the outline's extreme pixels on the centre line; hem corners = outline-without-sleeves
   pixels extreme along (+-lateral - vertical).
4. Each point becomes the template vertex nearest in xy within 1 cm of the local top surface.
5. If the mesh is a sewn garment with exactly 4 boundary loops (hem, neck, 2 cuffs of similar length: the scanned real
   T-shirt and shirt templates), the cuff, neck and hem loops refine sleeve ends, collar and hem centre (quality
   `topology`).

"left" means the side on the left when the garment is seen from above with the collar pointing away from the viewer.
Front and back cannot be told apart from geometry, so it is not the wearer's left. If no two sleeves are found, the
frame falls back to the outline's principal axes and the result carries quality `no_sleeves`. In that case
collar-vs-hem and the sleeve keypoints have no meaning.

`extreme_keypoints(V)` is the generic fallback for other objects: the 4 corners of the top-down oriented bounding box.

**`KeypointTracker(pidx, V, kp, F)`**: per frame, each keypoint gives `position` (3), `covariance` (3x3),
`sigma_cm` = sqrt(trace/3), `visible` (any contributing particle observed this frame) and `ambiguity`.
`covariance = sum w_j C_j + sum w_j (x_j - x)(x_j - x)^T + (0.63 cm)^2 I`. These are the particles' covariances, the
spread of their predictions for the keypoint, and the measured interpolation error (rms 1.09 cm in 3-D, so
0.63 cm per axis).

### Placement validation (no labels): 12 T-shirt-like templates (10 VR-Folding first frames, green T-shirt, white shirt)

| Check | Result |
|---|---|
| Two sleeves found | 10 / 12. The two misses (VR 00305, 01035) are box-shaped first frames with no visible sleeves, flagged `no_sleeves`. |
| Sleeve ends farther from the body axis than both hem corners (10 with sleeves) | 10 / 10 |
| Left/right sleeve-end symmetry (difference in distance from the body axis / larger distance) | 0.8-9.1% |
| Same vertices (within 3 cm) after 4 random in-plane rotations + 1 mirror flip | 1.00 on 6 templates (incl. both real ones); 0.68-0.96 on 4 VR; 0.20 / 0.60 on the 2 `no_sleeves` ones; mean 0.84 |
| Synthetic T-shirt at 0 / 37 / 145 / 270 deg and mirrored + 61 deg | every keypoint within 3.5 cm of its true place (tests) |

### Tracking accuracy vs truth: 10 VR-Folding runs, every frame >= 1, 6,650 keypoint-frames

Truth = `ground_truth verts[t, vid]`. The 95% coverage is the share of truths inside the keypoint's 95% ellipsoid
(target 0.95).

| | median error | mean | 90th pct | 95% coverage |
|---|---|---|---|---|
| all keypoint-frames | **1.78 cm** | 3.36 cm | 8.55 cm | **0.85** |
| visible (58%) | 0.74 cm | | | 0.90 |
| hidden (42%) | 5.01 cm | | | 0.79 |

Median error per keypoint: hem centre 0.70, collar 0.93, hem corners 1.0 / 1.3, armpits 2.1 / 3.0, shoulders 3.4 / 3.7,
sleeve ends 5.1 / 5.4 cm. The sleeve ends are the hardest because they are folded in and hidden early.

**The keypoint covariance under-covers.** 85% of truths fall inside the 95% region, and 79% of hidden ones. The SDK's
particle regions are calibrated, but a keypoint sits at the edge of its particle neighbourhood, where the estimate
extrapolates. Inflating hidden keypoints' covariance (about x1.5 sd) would be the next fix. It was not done here
because no held-out data was left to tune it on.

## 2. Cloth-state metrics (`metrics.py`)

| Output | Definition |
|---|---|
| `coverage(Vd, F, V0=V)` | covered 1-cm cells of the deformed mesh / covered cells of the flat template (FlingBot normalised coverage). |
| `layer_map(Vd, F, V0)` | Number of stacked fabric thicknesses per cell. Default method `template`: faces over a cell are the same thickness when their first-frame centroids are within 2.5 cm. So a flat garment is 1 everywhere, even though its front and back walls are separate surfaces, and a half fold is 2. This method does not need the estimate's heights to separate layers. Method `z` counts height gaps > 3 mm, walls included; it over-counts on crumpled cloth. Also returns `top_z` and `top_face`. |
| `layer_stats(lm)` | max layers; share of covered area with 1 / 2 / 3+ thicknesses |
| `flatness(lm)` | sd (and 5-95% range) of the top-surface height over covered cells, cm |
| `fold_line(Vd, F, V0, body_axis)` | Faces whose normal flipped relative to the template are the flap; the crease is the mesh edges between flipped and unflipped faces; the fold axis is their principal line. Angle is measured to the current body axis: the template axis rotated by the rigid fit of the unflipped part. 0 deg = along the body, 90 deg = across. |
| `iou_with_target(Vd, F, Vt)` | top-down IoU after the best rigid 2-D alignment (rotation every 5 deg, translation by FFT cross-correlation) |
| `tshirt_predicates(Vd, F, V0, kps, frame)` | Probabilities from 200 Monte Carlo samples of the keypoint Gaussians (definitions below). Surfaces are compared over +-1 cm around each sample. |

Predicate definitions:
- `sleeve_tucked_under`: the sleeve end is more than 3 mm below a part of the garment that is more than 12 cm from it on
  the template.
- `sleeve_folded_in`: the sleeve end is over the torso (between the armpits on the template) and on top of it.
- `folded_in_half`: the lateral pairs (left/right hem corners and shoulders) or the vertical pairs (hem corner to
  shoulder, both sides) are all within 20% of the torso width in xy.

### Agreement with the same metric on the true mesh: 10 VR runs, every 5th frame + last frame (137 frames)

The `true particles` column feeds TRUE particle positions through the same interpolation. It shows how much of the gap
is interpolation and how much is estimation.

| Metric | estimate, all frames | estimate, last frame | true particles, all / last |
|---|---|---|---|
| coverage, absolute error (coverage is a 0-1 ratio) | 0.020 | 0.044 | 0.005 / 0.008 |
| layer count, exact agreement per cell | 60% | 20% | 81% / 61% |
| single vs multi-layer agreement per cell | 86% | 73% | 95% / 93% |
| multi-layer share of area, absolute error | 0.040 | 0.071 | 0.016 / 0.025 |
| max layers, estimate - truth | -0.18 | -0.3 | -0.38 / -0.9 |
| flatness (height sd), absolute error | 0.37 cm | 0.50 cm | 0.08 / 0.14 cm |
| IoU estimate vs truth after rigid alignment | | 0.82 | |

At the last frame the estimate's coverage is below the truth in 9 of 10 runs (estimate vs truth: 0.25 vs 0.40 at
worst, 0.30 vs 0.30 at best).

Fold line: the VR-Folding final states are multi-fold, with about 50% of faces flipped and sleeves folded in. A single
fold axis is ill-defined there. The estimate's angle differs from the truth's by a median of about 11 deg and a mean
of 15 deg (max 44 deg), and the true-particle version is equally erratic on 3 of the 10 runs. On a single half fold
the axis is exact (synthetic test: offset < 1 mm, angle 0.0 and 90.0 deg). Treat `fold_line` as valid for single folds
only.

Predicates: the estimate's probability compared with the same predicate on the true mesh and true keypoints. Accuracy
counts P > 0.5 as a "yes". Base rate = share of frames where the truth says yes.

| predicate | all frames: accuracy / AUROC (base rate) | last frame (n=10): accuracy |
|---|---|---|
| left sleeve tucked under | 0.85 / 0.95 (0.29) | 0.6 |
| right sleeve tucked under | 0.91 / 0.92 (0.20) | 0.8 |
| left sleeve folded in | 0.86 / 0.92 (0.47) | 0.9 |
| right sleeve folded in | 0.89 / 0.97 (0.35) | 0.8 |
| folded in half | 0.91 / 0.83 (0.12) | 0.9 |

At the last frame, "tucked under" ranks perfectly for the left sleeve (AUROC 1.0) but the probabilities are too low:
truly tucked sleeves get P < 0.5. The comparison ignores the uncertainty of the covering surface, and a hidden sleeve
end's 5 cm error blurs the 3 mm height test. The truth here is the same definition applied to the true mesh: this
measures estimation agreement, not whether the definitions match a human's labels, for which no labels exist.

## 3. Grasp candidates (`grasp.py`)

`grasp_candidates(out, Vd, F, pidx, V0, k=5, prefer="visible"|"edge"|"centre", keypoints=kps)` ranks particles (and
keypoints) by `1.0 visible + 1.5 top_layer - 0.5 sd_cm - 0.5 ambiguity_cm` plus a preference term:
- `edge`: +1 within 3 cm of the flat outline, for pinching at an edge.
- `centre`: rises with distance from the outline.

A point under another layer gets -10, so it ranks last. Candidates are kept at least 5 cm apart. Each candidate
carries:
- `position`, `sigma_cm`, `visible`, `top_layer`, `edge_cm`;
- `normal` (up-facing vertex normal of the deformed mesh) and `approach` = -normal;
- `reason`, a human-readable string.

`point_risk(out, i, lm)` returns:
- the 1-sd and 95% radii (the 95% radius on the largest axis);
- flag, ambiguity and top-layer;
- `risky`: hidden with sd > 3 cm, ambiguity > 2 cm, or covered.

Validation on 10 VR runs, every 10th frame, top 5 per frame (310 candidates):
- median true position error 0.62 cm (90th percentile 3.75 cm);
- **79% are truly on the top layer** (true mesh, 5 mm tolerance), against 48% for random estimated particles;
- 79% are visible.

Synthetic tests: a covered point is never proposed, and its `point_risk` is `risky`.

## 4. Handoff / regrasp monitor (`monitor.py`)

`UncertaintyMonitor(score, alpha, window=5)`:
- Per-frame score: `hidden_p90_sd` (90th percentile of hidden particles' 1-sd radius, cm), `keypoint_sd` (largest
  keypoint sd, cm), or any callable.
- Windowed score: the mean over the last `window` frames.
- Run score: the maximum windowed score over the run.
- Threshold: the k-th smallest of n calibration run scores, k = ceil((n+1)(1-alpha)). It is infinite if k > n.

If new successful runs are exchangeable with the calibration runs, P(a successful run ever alarms) <= alpha. This is a
run-level false-alarm rate. `update(out)` returns an `Alert(frame, reason, score, threshold, region)`, where region is
the top-10% hidden particles, or the keypoints over the threshold. `save` / `load` keep the threshold as JSON.

### Leave-one-run-out false-alarm rate

Calibrate on all other runs and check whether the held-out run alarms. All saved runs are treated as successful.

| score @ alpha | pooled 46 runs | pooled, on sim runs | pooled, on real runs | calibrated on real only (36) | on sim only (10) |
|---|---|---|---|---|---|
| hidden_p90_sd @ 0.05 | 0.04 | 0.10 | 0.03 | 0.03 | 0.00 |
| hidden_p90_sd @ 0.10 | 0.09 | 0.30 | 0.03 | 0.08 | 0.10 |
| hidden_p90_sd @ 0.20 | 0.20 | 0.40 | 0.14 | 0.19 | 0.20 |
| keypoint_sd @ 0.10 | 0.09 | 0.30 | 0.03 | 0.08 | 0.10 |
| keypoint_sd @ 0.20 | 0.20 | 0.70 | 0.06 | 0.19 | 0.20 |

The guarantee holds on average and within one domain. When sim and real runs are pooled, sim runs alarm far more
(0.3-0.7 at alpha 0.1-0.2): they are not exchangeable with the real ones. **Calibrate per setup** (camera, garment
family), on that setup's own successful runs.

### Do alarms track real error? AUROC on the 10 VR runs (625 windows)

AUROC = how well the windowed score ranks windows whose true error is above 5 cm. The clock baseline uses only the
time into the run.

| score vs label (base rate) | AUROC | clock baseline | mean within-run AUROC |
|---|---|---|---|
| hidden_p90_sd vs mean particle error > 5 cm (4%) | 0.96 | 0.95 | 1.00 (6 runs with positives) |
| hidden_p90_sd vs 90th-pct particle error > 5 cm (42%) | 0.93 | 0.94 | 0.98 |
| keypoint_sd vs largest keypoint error > 5 cm (80%) | 0.97 | 0.98 | 0.99 |

**Honest reading:** the score does follow the true error. But on these runs error grows steadily as the fold goes on,
so time alone ranks windows as well. These data cannot show that the monitor catches failures earlier than a clock
would. That needs runs whose failures happen at different times, or failed runs. The false-alarm side is solid; the
detection side is unproven.

## 5. Report

`task_report(run_dir, rec_path, every=5, monitor=None, target=None)` reads `estimates.npz`, `recording.json`,
`template.obj` and `ground_truth.npz` if present; it does not load the image streams. It returns JSON-able data:
- keypoints over time (position, sigma, visible);
- coverage, layers, multi-layer share and flatness over time;
- at the last frame: all metrics, the fold line, predicates and grasp candidates;
- alerts, when a calibrated monitor is given;
- with ground truth: the same metrics on the truth, keypoint errors, 95% hits, layer agreement and estimate-vs-truth
  IoU.

Cost per frame on this laptop (CPU):
- 7k-vertex template: deform 33 ms, metrics + predicates 0.13 s, grasp 0.16 s, one-off setup 0.6 s.
- 30k-vertex scanned shirt: 0.13 s, 0.68 s, 0.42 s, 1.4 s.

## Limits

- T-shirt semantics only. Other garments get the 4 bounding-box corners. Sleeve detection needs the sleeves to show in
  the template's outline (2 of 10 VR first frames fail and are flagged). Left/right is image-left, not anatomical.
- Everything inherits the estimate's error. Hidden keypoints are off by a median of 5 cm. Exact per-cell layer counts
  agree only 60% of the time (20% at the most-folded last frame); multi-layer vs single-layer agrees 86%.
- Keypoint 95% regions cover 85%, not 95% (79% for hidden keypoints).
- `fold_line` is meaningful for a single fold only.
- The predicates' truth is the same definition applied to true data; no human labels were used. Probabilities are
  under-confident for tucked sleeves at the end of a fold.
- The monitor's alpha guarantee needs calibration runs from the same setup. Its value as a failure detector beyond
  "time into the fold" is not shown on these data.
- Validated on 10 simulated runs with truth, plus label-free checks on 2 real templates. No real-garment ground truth.
