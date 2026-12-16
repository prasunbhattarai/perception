# Perception SDK (v0.2, 16 Dec 2026)

Streaming estimation of where every point of a deformable object is — including the parts hidden under folds, hands
or other layers — with a **calibrated per-point uncertainty**, from one RGB-D camera, the gripper/hand positions and a
template mesh. On top of the state: task outputs (keypoints, layer map, coverage, fold predicates, grasp candidates),
an uncertainty handoff monitor, exports (Rerun, MCAP/Foxglove, ROS 2, LeRobot features), camera capture and calibration.

**Status: research-grade, validated for T-shirts only.** The shipped weights are research-only until the training-data
licence is cleared (see "Licence"). Read "What it can and cannot do" before relying on it.

## Install

```bash
pip install perception_dom-0.2.0-py3-none-any.whl          # built with: pip wheel . --no-deps -w dist
pip install "perception_dom[rerun,mcap,realsense]"          # optional extras (see pyproject.toml)
# Live point tracker (not on PyPI): clone google-deepmind/tapnet and get the TAPNext++ checkpoint, then set
#   PERCEPTION_TAPNET_DIR=<tapnet clone>  PERCEPTION_TAPNEXT_CKPT=<path to tapnextpp_ckpt.pt>
perception doctor                                           # checks GPU, models, tracker, optional integrations
```

## Quick start (Python)

```python
from perception.sdk import DeformableTracker

tr = DeformableTracker(V, F,                       # template mesh, metres, table frame (z up, table z = 0), placed as the
                       K=(fx, fy, cu, cv),         #   object lies at the first frame; pinhole intrinsics (pixels)
                       W2C=W2C,                    # (4, 4) table -> camera (perception calib table)
                       whole_object=True)          # whole garment (recommended when the template is the true start shape)
for k, (rgb, depth, grippers) in enumerate(camera):
    if k % 5:                                      # camera at 30 fps, filter at 6 fps: feed the tracker in between
        tr.advance(rgb); continue
    out = tr.step(rgb, depth, grippers)            # grippers: [(xyz_m or None, closed_bool), ...]
    out.positions, out.covariance                  # (225, 3) m, (225, 3, 3) m^2 (calibrated)
    out.flags                                      # "observed" | "predicted" | "never_seen" | "not_estimated"
    out.ambiguity                                  # (225,) m: layer-ambiguity of hidden points (high = maybe another layer)
    mesh = tr.mesh(out)                            # (V, 3) every template vertex (skinned from the 225 particles)
print(tr.honesty_report())                         # truth-free check of the 95% regions on re-appearing points
```

Task outputs (`perception.tasks`, docs/TASK_OUTPUTS.md):

```python
from perception.tasks import tshirt_keypoints, KeypointTracker, TemplateDeformer, layer_map, grasp_candidates, UncertaintyMonitor
kt = KeypointTracker(tr.pidx, tr.V, tshirt_keypoints(tr.V, tr.F), F=tr.F)
kps = kt.step(out)                       # collar, shoulders, sleeve ends, armpits, hem corners: position, cov, sigma, visible
Vd = TemplateDeformer(tr.V, tr.F, tr.pidx)(out.positions)
lm = layer_map(Vd, tr.F, tr.V)           # fabric layers per 1 cm cell
grasp_candidates(out, Vd, tr.F, tr.pidx, tr.V, keypoints=kps)
alert = UncertaintyMonitor.load("monitor.json").update(out)    # handoff/regrasp trigger (conformal threshold)
```

## Command line

| Command | What it does | Docs |
|---|---|---|
| `perception doctor` | environment check | |
| `perception calib board / table` | print a ChArUco board; camera-to-table calibration (PnP + depth plane) | docs/CAMERAS_AND_CALIBRATION.md |
| `perception sources`, `perception record` | list cameras (RealSense, Orbbec); record a perception-recording | docs/CAMERAS_AND_CALIBRATION.md |
| `perception track --source realsense --calib c.json --flat-template --rerun` | live tracking from a camera or recording; live Rerun view, MCAP, saved run, monitor alerts | this file |
| `perception run / batch / live / compare` | testbench: run recordings, reports, viewer pages | docs/TESTBENCH.md |
| `perception tasks <run>`, `perception monitor calibrate <good runs> --out m.json` | task report; calibrate the handoff monitor | docs/TASK_OUTPUTS.md |
| `perception export <run> --rerun x.rrd / --mcap x.mcap / --npz x.npz` | exports | docs/EXPORT_AND_ROS2.md |
| ROS 2 node `perception/ros2/perception_node.py` | PointCloud2 + MarkerArray + status (Jazzy; untested on a live graph) | docs/EXPORT_AND_ROS2.md |

Run settings can be kept in a YAML file (`--config`, `perception/sdk/runconfig.py`).

## What is inside (v2 defaults)

| Part | Implementation |
|---|---|
| Point tracker | TAPNext++ online (checkpoint memory-mapped); one tracker carries the first-frame points AND a reserve query per point hidden at the start, activated when that cloth comes into view (`perception/sdk/wholegarment.py`) |
| Late births (whole_object) | rule A: a not-yet-tracked particle is born after 2 filter frames predicted visible (in image, not behind the measured surface by > 0.5 spacing, pixel not owned by a tracked point within 1 spacing) |
| Observations | back-projection with depth; sceptical gate (reject > 3 sd from the ensemble, reject reports in front of the estimate) |
| Motion model | ParticleFormer trained on the **official VR-Folding train split with hand-position noise** (`tshirt_v2_motion.pt`), blended 60/40 with a physics (PBD) referee |
| Filter | 48-member ensemble Kalman filter, localisation along the sewn cloth, heteroscedastic noise, reach guard |
| Free space | silhouette: hidden particles may not sit over pixels showing no object (mask from `step(mask=...)`, default valid depth) |
| Hidden-state model | 4-hypothesis transformer, resample 0.25, gates min_obs 10 / gap 1.0 (`hidden_tshirt_v3.pt`, whole garment `hidden_tshirt_v3_wg.pt`); **on by default** |
| Uncertainty | online duration-shaped calibration (ACI on re-appearance claims), `honesty_report()` |
| Dense mesh | skinning (local rotations, 4 geodesic neighbours) — the completion of the official number |

`LEGACY_V1` (`DeformableTracker(..., **LEGACY_V1)`) restores the 8 Dec pipeline (v1 models, no hidden model, no
silhouette); `tests/test_sdk.py` proves it equal to the research pipeline.

## Evidence

**1. Official VR-Folding test (95 videos, T-shirt folding), research pipeline, realistic setting** — vision hand
tracker (not true grasp points), models trained with hand noise, TAPNext++ + sceptical, perfect rendered depth, true
first-frame mesh as the template (as GarmentTracking's GT-init). Source: reports/Whole-garment tracking 2026-12-16.md.

| System | Whole garment (every mesh vertex) | A3 | A5 | Start-visible points |
|---|---|---|---|---|
| Before (first-frame points + skinning) | 2.81 cm | 64.2% | 87.6% | 2.35 cm |
| **Whole garment with late tracks (= SDK `whole_object=True`)** | **2.32 cm** | **74.7%** | **93.7%** | **2.18 cm / 77.0% / 94.6%** |
| EPFL 2024 (4-view point clouds) | — | — | — | 2.36 cm / 84.7% / 97.9% |

Under the official frame rule (grip intervals only): 2.11 cm / 81.1% / 96.2% (reports/Beat EPFL plan 2026-12-16.md).
Our mean error is lower than EPFL's; EPFL is ahead on A3/A5 (fewer bad frames). Not a clean win.

**2. The shipped streaming SDK reproduces it** (`studies/sdk_v2_val.py`, pre-set rule: at most +3% worse than the
research arm). The research ran offline in two passes; the SDK runs live, one frame at a time, with reserve-query
births. Validation split (official_val20, 14 videos, same inputs):

| Setting | SDK (live, streaming) | Research (offline, 2 passes) | Difference |
|---|---|---|---|
| **Whole garment** (`whole_object=True`) | **2.01 cm**, A3 79.9%, A5 98.7% | 2.06 cm, A3 79.7%, A5 96.4% | −2.5% (per-video p = 0.46) |
| Start-visible points + skinning (default) | 2.42 cm, A3 72.5%, A5 91.1% | 2.50 cm, A3 73.4%, A5 91.4% | −3.3% (p = 0.39) |

Verdict: **ACCEPTED** for both (pre-set bar: at most +3% worse). Every mesh vertex, moving frames, cm; results
`studies/results/sdk_v2_val.json`. The official test set was not reopened for the SDK (its number above is the
research pipeline's, which the SDK matches on validation).

**3. The hidden-state model** passes the pre-set rule (median, wrong layer, coverage, tail guard) on three test sets,
including 208 garments unseen by every model: VR-mid −10.0% (p = 2e-27), start −17.5%, wrong layer −13% / −18.5%.
History and every number: docs/history/SDK_README_v1_2026-12-09.md, docs/WINNING_MODEL_TECHNICAL_DOCUMENTATION.md.

**Task outputs** (docs/TASK_OUTPUTS.md, 10 simulated folds): keypoint error median 1.8 cm (hidden 5.0 cm), keypoint 95%
regions hold 85% (under-cover); single- vs multi-layer per cell 86% agreement with truth; coverage error 0.02;
fold predicates AUROC 0.83–0.97; top-5 grasp candidates on the true top layer 79% (random 48%). Monitor: false-alarm
rate matches α when calibrated per setup, but it does not yet beat "time into the fold" at predicting large errors.

## What it can and cannot do

- **Validated:** T-shirt folding with a top-down RGB-D camera, hands or grippers known (robot TF, or the research
  vision hand tracker on renders). Accuracy numbers above use **perfect depth**; real depth noise is not yet measured.
- **Hands matter most:** without any hand/gripper input the official error is 6.16 cm instead of 2.35 cm. For robots,
  give the gripper TCP and open/closed state (ROS node reads them from TF). A vision hand tracker for real cameras is
  not shipped yet (the research one works on renders only).
- **Template:** whole_object needs the template in the object's actual first-frame shape (`perception.io.template`:
  flat template from the object mask, or registration of a given mesh). With a flat template on an already folded
  object, whole-object estimates get much worse (+50% on simulated folds).
- **Speed (RTX 4050 laptop, measured `studies/sdk_v2_timing.py`):** TAPNext++ ~60 ms per camera frame (`advance`),
  filter step ~105 ms (start-visible) / ~130 ms (whole garment), dense mesh 3 ms. With the validated 5:1 tracker-to-
  filter ratio that is **~13–15 camera frames/s with the filter at ~3 Hz: not real time at 30 fps** on this laptop.
  The point tracker is the bottleneck; a desktop GPU, a lower camera rate (feed every 2nd frame), or `--filter-every`
  trade-offs are untested for accuracy.
- **Other objects:** the interface is object-agnostic, but each category needs its own motion and hidden-state model.
  `generic` preset = T-shirt model with more scepticism (not validated).
- **Real cloth:** no hidden ground truth exists; the honesty check (re-appearing points) is the truth-free evidence.

## Licence

The shipped weights (`tshirt_v2_motion.pt`, `hidden_tshirt_v3*.pt`, and the v1 files) were trained on VR-Folding,
whose garments come from CLOTH3D (non-commercial per its challenge terms). Treat them as **non-commercial research
models** until cleared or retrained on commercially licensed garments (reports/Licence request drafts 2026-12-08.md).
Code and third-party code used: TAPNext++, Newton, Warp (Apache-2.0); Rerun (MIT/Apache-2.0); Foxglove schemas (MIT).
