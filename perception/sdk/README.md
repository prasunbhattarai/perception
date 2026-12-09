# Perception SDK (v0.1, 3 Dec 2026)

Streaming estimation of where every tracked point of a deformable object is — including the parts hidden under folds
— with a per-point uncertainty, from one RGB-D camera, the gripper/hand positions and a template mesh.

**Status: research-grade, validated for T-shirts only.** Read "What it can and cannot do" before relying on it.

## Install

```bash
# 1. PyTorch with CUDA for your GPU (pytorch.org), then:
pip install perception_dom-0.1.0-py3-none-any.whl        # built with: pip wheel . --no-deps -w dist
# 2. Live point tracker (optional; not on PyPI): clone google-deepmind/tapnet and get the TAPNext++ checkpoint, then
#    set PERCEPTION_TAPNET_DIR=<tapnet clone> and PERCEPTION_TAPNEXT_CKPT=<path to tapnextpp_ckpt.pt>
#    (in this repository both are found automatically under third_party/).
```

The T-shirt motion model ships inside the package (`perception/sdk/models/tshirt_v1.pt`, 1.7 MB). Checked: the
wheel unpacked outside the repository gives exactly the same output as the repository copy (difference 0.0 m).
Importing `perception` caps NumPy's BLAS at 1 thread (`PERCEPTION_BLAS_THREADS`; 0 = library default): on a 12-core
laptop this made the filter's linear solves ~100x faster.

## Quick start

```python
import numpy as np
from perception.sdk import DeformableTracker

tr = DeformableTracker(template_vertices,          # (V, 3) metres, table frame (z up, table z = 0), placed where the
                       template_faces,             #   object lies at the first frame; (F, 3) int
                       K=(fx, fy, cu, cv),         # pinhole intrinsics, pixels (or a 3x3 matrix)
                       W2C=W2C,                    # (4, 4) table -> camera
                       preset="tshirt")            # motion model per object category (only "tshirt" is validated)
for rgb, depth, grippers in stream:                # rgb (H,W,3) uint8 RGB, depth (H,W) metres (inf/nan = none)
    out = tr.step(rgb, depth, grippers)            # grippers: [(position_xyz_m or None, closed_bool), ...]
    out.positions      # (225, 3) metres; NaN for points the filter does not estimate
    out.covariance     # (225, 3, 3) m^2
    out.observed       # (225,) bool: an observation was used this frame
    out.flags          # "observed" | "predicted" | "never_seen" | "not_estimated"
    out.ambiguity      # (225,) m, hidden_model only: layer-ambiguity score of predicted points (else NaN / None)
print(tr.honesty_report())                         # coverage of the 95% region at re-observations
```

The first `step` initialises: it samples 225 points on the template (farthest-point sampling), finds which are on the
camera-facing top surface, starts the point tracker (TAPNext++) on them and starts the filter.

Options: `whole_object=True` (see below), `session="name"` (keys the random streams; same session + inputs + PyTorch
deterministic mode = same result), `point_tracker=` (any object with `start(rgb, queries_xy)` / `step(rgb)`),
`capacity=` (maximum frames per session), `gpu_update=True` (EnKF correction step in float32 on the GPU; see
`studies/results/sdk_gpuupdate.json` for its validation status).

## ⚠ Licence status of the shipped models (checked 8 Dec 2026): research use only until cleared

**Both shipped models were trained on VR-Folding:**
- `tshirt_v1.pt`, the motion model (default);
- `hidden_tshirt_v2.pt` (and the older `hidden_tshirt_v1.pt`), the hidden-state model (opt-in).

**What the licences say**
- The VR-Folding card on Hugging Face says MIT.
- The VR-Folding paper says its garments were "selected from the CLOTH3D dataset".
- The ChaLearn garment challenge built on CLOTH3D states that the data "cannot be used for commercial purposes".
- GIM3D, another CLOTH3D derivative, restricts use to non-commercial research.

So the MIT tag may not cover the garment meshes. **Treat the shipped weights as non-commercial research models.**

**Before any commercial use**
1. get written confirmation from the CLOTH3D and VR-Folding authors (or a licence); or
2. retrain on garment meshes and data with a clear commercial licence, and re-verify against the pre-set tests.

Code and the third-party code it uses are commercially usable: TAPNext++, SAM2, Newton and Warp are Apache-2.0.

## Option: learned hidden-state model (`hidden_model="tshirt"`, v2 8 Dec 2026, off by default)

```python
tr = DeformableTracker(V, F, K, W2C, preset="tshirt", hidden_model="tshirt")
# defaults: hidden_pull=0.25, hidden_mode="resample", hidden_min_obs=10, hidden_gap=1.0
```

**What it does.** A small transformer (`perception/sdk/models/hidden_tshirt_v2.pt`, 2.3 MB) looks at:
- what the camera sees now;
- where each hidden point was last seen, and how long ago;
- the template;
- the hands.

It proposes 4 whole-garment hypotheses with probabilities. After each filter update, every ensemble member draws one hypothesis with those probabilities. Its hidden points then move part-way toward it (`hidden_pull`), keeping the member's own deviation, so the reported uncertainty is not collapsed.

v2 was trained on the **real point tracker's outputs** (TAPNext++ claims, mistakes included) as well as clean data.

**Two safety gates** (on by default):
- **`hidden_min_obs`:** skip the model on frames with fewer than 10 used observations;
- **`hidden_gap`:** don't move any point more than 1 particle spacing in one frame.

Without the gates the v1 model badly hurt about 1 garment in 10: up to 3× the error, mean error worse than no model. Every such blow-up began when the tracker saw (almost) nothing. Code: `perception/models/hidden_state.py`.

**Evidence** (pre-set rule, set before testing: wrong layer ≤ −10%, VR-mid hidden ≤ −3% with p < 0.05, VR start ≤ +2%, 95% coverage drop ≤ 0.03, PLUS the tail guard: mean per-garment error not worse and ≤ 5% of garments more than 50% worse):

| Test | Median hidden error | Mean | Wrong layer | Garments >50% worse | Verdict |
|---|---|---|---|---|---|
| **v2 + gates**: folding test set test_fold2 (70 garments the hidden-state models never saw; ⚠ the MOTION model did train on them, see note), TAPNext++ + sceptical | VR-mid **−8.1%** (p = 1e-7); VR start **−11.0%** | −5.8% / −9.7% | **−10.2%** (a thin pass) | **0 / 0** | **WIN** |
| **v2 + gates, CLEAN re-test (9 Dec): reserved folding set test_all, 208 garments unseen by EVERY model (motion model included)**, TAPNext++ + sceptical | VR-mid **−10.0%** (p = 2e-27, better on 86%); VR start **−17.5%** (p = 2e-33, 95%) | −9.6% / −14.4% | **−13.0% / −18.5%** | 1 / 0 (worst +63%) | **WIN** |
| *v1 without gates* (7 Dec): reserved folding set, 208 garments | VR-mid −8.6%; start −6.8% | **+1.8% / +15.9%** | −14.5% | **18 / 33** | median-only win, **fails the tail guard** |

**Layer-ambiguity score** (`out.ambiguity`, 8 Dec 2026, information only).
- **What it is:** how much the model's 4 hypotheses disagree about each predicted point, in metres. High means the point may be on another layer; prefer not to grasp it blind.
- **Evidence:** on dev (70 garments, real tracker) it ranks bad hidden points (more than 1.5 spacings off) with AUROC 0.82 / 0.83, against 0.76 / 0.74 for the filter's own spread.
- **What it does not do:** it changes no position or covariance. Folding it into the covariance narrowly missed its pre-set bar (`studies/c1_confidence.py`).
- **When it is NaN:** on observed points, and on frames where the `hidden_min_obs` gate skips the model.

> **⚠ Correction (9 Dec 2026):** the motion model was trained on garments that include all 70 test_fold2 garments, so the test_fold2 row above is not fully held out.
> The clean re-test on the 208-garment reserved set (unseen by every model) replaces it as the headline. Its result is larger, not smaller.

**Head-to-head on the OFFICIAL VR-Folding test split** (9 Dec 2026; T-shirt folding; 95 of the 98 official test garments)
- **Split:** GarmentTracking's own, reproduced exactly (`experiments/vrf_official_split.py`).
- **Training:** the motion model and the hidden-state model were retrained on official-train garments only; no learned weight saw a test garment.
- **Scoring:** the papers' convention: per-frame mean error, moving frames only, A3cm / A5cm = share of frames under 3 / 5 cm.
- **Reproduce:** `python -I studies/official_bench.py table`.

| Method | Input | Mean error | Under 3 cm | Under 5 cm |
|---|---|---|---|---|
| GarmentTracking (CVPR 2023) | 4-view point clouds | 3.88 cm | – | 85.8% |
| EPFL 2024 | 4-view point clouds | 2.36 cm | – | 97.9% |
| Ours, no hidden-state model (start / mid) | 1 top-down camera + TAPNext++ | 2.55 / 2.57 cm | 68.7 / 67.6% | 90.2 / 89.6% |
| **Ours + hidden-state model (start / mid)** | 1 top-down camera + TAPNext++ | **2.21 / 2.36 cm** | **76.0 / 72.2%** | **92.7 / 91.6%** |

- **Effect of the hidden-state model:** per-video mean error −12.8% / −9.5% (paired Wilcoxon p < 1e-12); wrong layer 37.5% → 29.6% and 38.7% → 33.3%.
- **Not like-for-like:**
  - we score the 225 tracked points, not ~6,000 points over the whole surface (including never-seen parts);
  - one camera instead of four;
  - a few scalar settings were tuned on our dev set, which includes 10 official-test garments.
- **Fair summary:** with one camera we match the best published mean error; the share of frames under 5 cm is still behind EPFL 2024.
- The earlier numbers on our own split (2.53 / 2.21 cm on 208 garments) are superseded by this table.

**Limits**
- T-shirts only, and n_particles must be 225.
- The model was trained on VR-Folding top-down views (VR motion, simulated cloth).
- No real-camera test yet beyond one robot recording.
- Most of the gain comes from the gates. v2 beats the v1 architecture with gates mainly at clip start (−6.1%, p = 0.04).
- It adds one network forward per frame, a few ms on a GPU.
- Not yet reviewed for default-on. **The training data licence is unresolved** (see above).

**Evidence files:**
- `studies/acc_plan.py` and `studies/results/acc_plan.json` (v2);
- `studies/tail_fix.py` (gates);
- `reports/HANDOFF.md`.

Tests: `tests/test_hidden_state.py`, `tests/test_robustness.py`.

## What is inside (identical to the validated research pipeline)

| Part | Implementation |
|---|---|
| Point tracker | TAPNext++ online (`TAPNextTracker`); replaceable |
| Observations | tracker pixels back-projected with depth; sceptical gate (reject > 3 sd from the ensemble, reject reports in front of the estimate) — `filters/observe.Replay` logic, subclassed |
| Motion model | ParticleFormer trained on 672 VR-Folding T-shirts, blended 60/40 with a physics (PBD) referee |
| Filter | 48-member ensemble Kalman filter, localisation along the cloth, uncertainty growing with distance from visible cloth, reach guard |
| Equivalence | `tests/test_sdk.py`: on a recorded real robot fold the SDK equals the research pipeline (strict, same stored inputs: 1.8e-15 spacings; computing its own inputs in float64: within 0.004 spacings ≈ 0.17 mm). Run with `CUBLAS_WORKSPACE_CONFIG=:4096:8` |

Reproducibility: GPU runs vary by up to ~1.3% per sequence unless PyTorch deterministic algorithms are on
(`torch.use_deterministic_algorithms(True)` + `CUBLAS_WORKSPACE_CONFIG=:4096:8`).

## What it can and cannot do (measured; details in research/FINDINGS_SUMMARY.md)

- **Accuracy (simulated T-shirt folding, VR-Folding):** hidden-point error ≈ 0.59–0.67 particle spacings (≈ 2.4–2.7 cm)
  with a simulated tracker; the real TAPNext++ tracker adds +7% (patterned cloth) to +16% (plain cloth) with the
  sceptical gate.
- **Real cloth (RGBench robot folds):** no hidden ground truth exists. For points that moved while hidden it beats
  "stay where last seen" on 90% of folds; on T-shirts/shirts on 100%. On other garments it often predicts T-shirt
  motion (plain reappearance score: 41% of folds).
- **Fundamental limit:** cloth buried under folds is nearly invisible to a camera (for 98% of hidden directions the
  visible cloth carries < 1% of the information a direct observation would). Hidden estimates come mostly from the
  motion model; expect scatter of ~14% of the distance a buried part was carried.
- **Never-seen parts** (hidden at the first frame) are not estimated by default (`not_estimated`). Option
  `whole_object=True` estimates every template particle (flag `never_seen`: only first-frame points are tracked, so
  these are never observed). Measured on simulated T-shirts inside the full filter: hidden error on the tracked points
  −3.2% when the template matches the object's first-frame shape (flat start), but **+50% worse** when the object is
  already folded and the template is flat (`studies/results/sdk_fullstate_summary.md`). Use it only when the template
  is placed in the object's actual first-frame shape.
- **Uncertainty is calibrated online on real cloth (default `calibrate=True`).** Uncalibrated, the 95% region held a
  median 75–78% of re-appearing points over 36 RGBench folds (9 garment types). The SDK scales the covariance of
  predicted points by s (start 1.52 ≈ ranges 23% wider, learned on real folds) and adapts s from every point that
  reappears (adaptive conformal inference). Held-out test, folds split by garment, tuned on one half and scored on the
  other, both directions: median coverage 0.95 / 0.95, every fold ≥ 0.88 (`studies/results/sdk_calib.json`).
  **Correction (review 4 Dec 2026):** that check counted only re-appearances the sceptical gate had accepted; the gate
  rejects exactly the points that came back far from their forecast, so it hid most misses (simulated T-shirts: check
  0.97, truth 0.84). Since then the calibration and the honesty check use every re-appearance the tracker reports,
  judged before the gate (`cal_events="claims"`, default): simulated T-shirts, hidden points inside their 95% region
  vs truth 0.94 (0.93–0.96 on every fold); typical scale s ≈ 3–4, i.e. hidden-point regions about 1.8× wider than
  before. The old rule: `cal_events="accepted"`. Evidence: `reports/System review 2026-12-04.md`,
  `studies/honesty_variants.py`. Re-observations are still a biased sample (tracker identity errors count as misses,
  so on real cloth the check errs on the cautious side) and never-revealed points cannot be certified from data.
  **Duration-shaped calibration (default since 4 Dec 2026, night):** with one scale per run, coverage was 0.72 early in
  a run and 0.99 late, because the widening a hidden point needs depends on how long it has been hidden (about
  10.6 × τ^−0.6, τ = frames hidden). A point hidden τ frames now gets s_t · τ^−0.65 · C (s0 = 14, gamma 0.075; ACI
  steers the claim hit rate to 0.88, since claims include tracker errors). Held-out simulated halves: hidden points
  inside their 95% region vs truth 0.94–0.97 overall; worst run quarter 0.87 (before 0.75), every duration bin
  0.92–0.98 (before 0.77–1.00); closer to 0.95 than before on 17 of 20 held-out checks, but short of the bar set
  beforehand (all within [0.90, 0.98]). The honesty check now reads about 0.88 by design. `studies/sdk_calib_tau.py`.
- **Speed (measured, RTX 4050 laptop):** 88.5 ms per frame end to end with the live TAPNext++ tracker (≈ 11 frames/s;
  `examples/sdk_rgbench_demo.py`); 31–32 ms per frame for the filter alone (`studies/results/sdk_timing.json`).
  History: 267–285 ms -> 71–75 ms (BLAS thread cap) -> 31–32 ms (CUDA-graph replay of the physics referee,
  bit-identical to the eager path: `studies/results/sdk_hybrid_graph.json`). `gpu_update=True` adds nothing.
- **Multi-model forecast (3 T-shirt models), config override `model_mix=[...]`:** on 208 test T-shirts (simulated
  tracker) hidden error −2.2% (VR-mid, better on 72%) and −5.1% (VR start, 74%); consistent but below the pre-set 3%
  adoption bar on VR-mid, so it is not a preset (`studies/results/sdk_ensemble.json`).
- **Other object types:** the interface is object-agnostic, but each category needs its own trained motion model.

## Presets

`tshirt` (validated) · `generic` (same model, more sceptical; not validated). Add a category by training a
ParticleFormer on that category and adding a preset with its `model_path`.

## Task metrics (harness)

Every harness result row now also carries task-level columns (`perception/task_metrics.py`): `dcorr_cm`, `a3cm`,
`a5cm` (VR-Folding-style accuracy, computed over the filter's state particles — an analogue, not the published
canonical-correspondence metric) and `grasp_n`, `grasp_err_mean`, `grasp_hidden_share`, `grasp_err_hidden_mean`
(error at the point a gripper grasps next, one frame before the grasp).
