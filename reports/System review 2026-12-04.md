# System review: SDK + testbench (4 Dec 2026)

Scope: `perception/sdk` (engine) and `perception/testbench` (testing system), checked against the written description of
the system, by reading all the code and running tests and new measurements. Commit reviewed: `da611ec`.

## 1. Short verdict

The engine does what the description says, and the streaming SDK provably reproduces the research pipeline. The tests
pass. **One claim does not hold:** the truth-free "honesty check" (and the online calibration that learns from it) is
scored only on observations that already passed the 3-sd gate, so it cannot see most of its own misses. It reads
0.95–1.00 even when the true coverage is 0.63–0.84. Two further issues matter before a live camera: real-data tests use
depth that is already cut down to the garment, and live mode never drops frames.

## 2. Tests run

| test | result |
|---|---|
| `tests/test_testbench.py` (format, scores, end to end on a real fold) | 18/18 PASS |
| `tests/test_sdk.py` strict (SDK vs research pipeline, same inputs) | PASS, max difference 1.8e-15 spacings |
| `tests/test_sdk.py` native (SDK computes everything itself) | PASS, max difference 0.004 spacings (0.17 mm) over 48 frames |
| Earlier 46-run batch (`bench/runs`), re-read | median 86.5 ms/frame including live TAPNext++ |
| New: honesty-gate probe, 10 recordings (below) | finding 3.1 |

Both suites must be run with the project's `.venv`. The global Python 3.12 has a broken scipy (only a leftover
`scipy/stats` folder, no install record), so both fail there on import. The usage line in `tests/test_sdk.py`
(`python -I -m tests.test_sdk`) fails in any environment: `-I` removes the current folder from the import path, so the
`tests` package cannot be found. `python -m tests.test_sdk` works.

## 3. Findings (most important first)

### 3.1 The honesty check is filtered by the gate, so it is optimistic (major)

**What the code does.** A "re-appearance" (`enkf.run_iter`: `new = lab & ~lab_prev`) is a point whose observation was
*accepted* now and was not accepted last frame. Acceptance comes after the sceptical gate (`observe.Replay`), which
rejects claims more than 3 sd from the forecast. The honesty check then asks whether the point fell inside its 95% region,
which is about 2.8 sd in 3-D. So a point that comes back far from its forecast is rejected by the gate and never counted
as a miss. Once calibration has scaled the region by about 1.2× or more, every accepted claim is inside it by
construction. That explains why 25 of the 33 real non-T-shirt folds read 0.99–1.00. The ACI calibration learns from
the same filtered events, so it settles on a scale that is too small.

**Measured** (`studies/honesty_gate_probe.py`; raw output in `studies/results/honesty_gate_probe/`). For every tracker
claim on a point not used the frame before, it records whether the gate accepted it and where it lay relative to the
95% region. Sanity check: the probe's accepted count equals the SDK's own event count on all 10 runs.

| recording | SDK honesty | first claims accepted | first claims inside region (all) | correct claims the gate rejected | truth inside region at re-appearance |
|---|---|---|---|---|---|
| Tshirt_00074 (sim) | 0.95 | 102/163 | 0.74 | 21 of 102 | 0.74 |
| Tshirt_00409 (sim) | 0.96 | 218/304 | 0.77 | 11 of 206 | 0.83 |
| Tshirt_00564 (sim) | 0.97 | 160/225 | 0.73 | 6 of 159 | 0.80 |
| Tshirt_01154 (sim) | 0.98 | 122/172 | 0.75 | 15 of 131 | 0.84 |
| Tshirt_01330 (sim) | 0.97 | 47/89 | 0.66 | 9 of 41 | 0.63 |
| green_tshirt ×3 (real) | 0.94–0.95 | 23–57% | 0.51–0.62 | no truth | no truth |
| blue_dress (real) | 1.00 | 52/67 | 0.82 | no truth | no truth |
| grey_pleat_skirt (real) | 0.98 | 28/47 | 0.79 | no truth | no truth |

"First claim" = the first frame the tracker reports the point again. "Correct" = the claim is within 1 spacing of the
truth. On simulated folds the gate throws away 4–22% of *correct* re-appearances, and those are exactly the ones where
the forecast was wrong. Scored on correct claims only, the honesty check would read 0.80–0.98 instead of 0.95–0.98.
This matches the gap already seen against ground truth in the batch: honesty mean 0.97 vs truth coverage 0.83.

**Consequence.** The truth-free number cannot certify calibration as described. This also affects the evidence for the
calibration itself: the held-out result "real coverage 0.78 → 0.95" (`studies/sdk_calib.py`, SDK README) was measured
with this same gate-filtered statistic, and the starting scale `CAL_S0 = 1.517` was learned from it. The calibrated
uncertainty is therefore probably still too narrow on real cloth, as it is on simulated cloth (truth coverage 0.83). The docs (`TESTBENCH.md` line 104)
put the gap down to "simulated cloth"; the probe shows the main cause is selection by the gate.

**Options** (not implemented):
- (a) Report it as what it is: "consistency of accepted re-observations", next to the number of rejected re-appearance claims.
- (b) Score honesty and drive ACI on all re-appearance claims, accepting that tracker identity errors count as misses (conservative).
- (c) Score them on claims that pass a forecast-independent check, such as the visual re-identification features from
  RL research R6 (AUC 0.81–0.84), so the check does not depend on the forecast it is judging.

Option (b) is cheap to test with the existing batch.

### 3.2 Real-data depth is pre-segmented (major for the live-camera plan)

RGBench depth is a point cloud rendered back into the camera (`studies/real/build_rgbench.py`). It is finite **only
on the garment** (finite depth equals the mask on every pixel; about 90% of each image is `inf`). VR-Folding renders
show only the cloth. So in every test so far, a track that slips off the cloth back-projects to "no depth" and is
dropped. A real RGB-D camera returns depth for the table, the robot and the arms. The same slip would then become a
plausible 3-D observation on the table, and the gate is the only defence. The SDK has no segmentation step (`mask` is
used only at the first frame). The recording format calls the mask optional and does not say that depth is expected to
be masked. **Before a camera source:** decide where the per-frame garment mask comes from, and test once with
unmasked depth.

### 3.3 Live mode never drops frames

`RecordingSource` releases frame k at k/fps, so it is causal (no look-ahead). But when the engine is slower than the
camera, it still processes every frame, later and later. A real camera keeps producing frames and a live system must
skip some. Recordings run at 4–8 fps and the engine at about 11 fps, so this has not shown up. A RealSense at 30 fps
(33 ms) against 88 ms per frame would fall behind immediately, and in real use the tracker would see larger motion
between the frames it gets. Suggest a "latest frame only" source option, so a recording can reproduce what a camera
would deliver.

### 3.4 Smaller issues

| # | where | issue | effect |
|---|---|---|---|
| a | `sdk/geometry.py` `backproject` | depth 0 (how RealSense marks missing depth) is treated as valid: the point lands at the camera centre (verified: 1 m above the table) | the gate rejects it today, so a lost observation rather than a wrong one; one-line fix `ok &= z > 0` (`start()` already uses `depth > 0`) |
| b | `sdk/tracker.py` `_grippers` | a gripper reported closed with unknown position (NaN) is treated as open, so physics releases the grasp | rare; better to keep the last position and stay closed |
| c | `filters/observe.Replay` (front rule) | "in front" means higher in the top-down filter frame, not closer along the real camera ray | fine for overhead cameras; wrong for oblique ones |
| d | gate | "3 sd" is isotropic (mean coordinate variance) and clipped to [0.5, 3] spacings | the cap binds in 0–24% of frames (it applies when the hidden 1-sd radius exceeds 1 spacing); description slightly simplified |
| e | localisation | uses geodesic distance on a k=6 nearest-neighbour graph of the first-frame positions, not the mesh surface | the same as the mesh for flat starts; if the garment starts folded, layers get linked |
| f | hybrid forecast | grippers drive only the learned model; the physics step does not see them | design note: the description's "gripper positions are the actions" is true via the learned model only |
| g | `testbench/metrics.py` | with ground truth, errors split hidden/visible by true visibility, but coverage uses the SDK's flags | labelled in the report, but the two numbers cover different point sets |
| h | `testbench/live.py` `_status` | grasp alert uses the 1-sd radius from frame k but position and flag from k−1 (`run_scores` uses k−1 for all); `flags[k-1][hid].size >= 0` is always true | small inconsistency between live alerts and the report |
| i | `sdk/tracker.py` `TrackerOutput` | the `flags` comment lists 3 values; `never_seen` is a 4th (README has it) | docs |
| j | tests | no tests for live mode, the converters or the CLI; the end-to-end "honesty plausible" test checks the statistic from 3.1 | coverage gap |

## 4. Description vs code

| claim | status |
|---|---|
| 225 points sampled, the visible ones kept | true (farthest-point sampling, first-frame z-buffer + mask; `whole_object` is opt-in) |
| TAPNext++ 2-D tracking, depth lift | true |
| EnKF, 48 members, hybrid ParticleFormer + position-based physics, CUDA graph | true (blend alpha 0.6, 8-iteration relaxation) |
| gate rejects > 3 sd, among other rules | true, with the cap and isotropic sd (3.4 d) plus the "front" rule |
| correction localised along the cloth's surface graph | approximately (3.4 e) |
| ACI calibration and honesty check "without ground truth" | runs as described, but it is **gate-filtered** (3.1) |
| about 88 ms per frame on the RTX 4050 | true: median 86.5 ms over 46 runs, live tracker included |
| recording format, check, converters, runner scores, outputs, live mode | all present and working; caveats 3.2, 3.3 |

## 5. Reproduce

```
.venv/Scripts/python.exe tests/test_testbench.py
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/Scripts/python.exe -m tests.test_sdk
.venv/Scripts/python.exe studies/honesty_gate_probe.py bench/recordings/Tshirt_00564_000076
.venv/Scripts/python.exe studies/honesty_gate_probe.py bench/recordings/green_tshirt_fold_2025-07-28-18-21-20 --recorded-tracks
```

## 6. Fixes applied (4 Dec 2026, evening)

| finding | fix |
|---|---|
| 3.1 honesty check filtered by the gate | the calibration and the honesty check now use every re-appearance claim, judged **before** the gate (`DeformableTracker(cal_events="claims")`, the new default; `"accepted"` = old behaviour). Positions are unchanged. |
| 3.3 live mode never drops frames | `perception live --drop-late`: when a newer frame has already arrived, the stale one is skipped; the report covers the processed frames and gives `frames_dropped`; grasp events keep recording frame numbers |
| 3.4 a, depth 0 | `backproject`: depth ≤ 0 = no measurement |
| 3.4 b, closed gripper with unknown position | holds its last known position (a gripper never located stays unattached) |
| 3.4 h, live grasp alert | position, flag and 1-sd radius all from the previously processed frame (same rule as the report) |
| 3.4 i, docs; test usage line | fixed; `docs/TESTBENCH.md`, `docs/RECORDING_FORMAT.md` (pre-masked depth, gripper rule) and SDK README (calibration correction) updated |

Not changed: 3.2 (needs a decision on where the per-frame garment mask comes from), 3.4 c/d/e/f/g (design notes).

**Choosing the event rule** (`studies/honesty_variants.py`, results in `studies/results/honesty_variants/`): one
uncalibrated run per recording, then ACI replayed offline for each rule (calibration does not change positions).
Replaying rule A reproduces the first batch exactly (honesty and truth coverage on every run).

| rule (9 simulated T-shirts, live tracker) | honesty reads | hidden points inside 95% region vs truth | scale (median) |
|---|---|---|---|
| A: accepted re-appearances (old) | 0.97 | 0.84 (0.71–0.93) | 1.1 |
| B: first claims only | 0.86 | 0.95 (0.93–0.96) | 4.5 |
| **C: A or B (new default)** | 0.90 | 0.94 (0.93–0.96) | 3.7 |

C was chosen over B: the same coverage, and its honesty value is closer to the truth (mean gap 0.05 vs 0.08; A: 0.13).

**Full batch with the new default** (`bench/runs_cal`, 46 recordings, live TAPNext++; compared with `bench/runs`):

| | first batch | new |
|---|---|---|
| simulated (10): hidden inside 95% region vs truth | 0.83 | **0.94** (0.93–0.96 on every fold) |
| simulated: honesty check | 0.97 | 0.89 (0.85–0.92) |
| simulated: hidden-point error | 2.63 cm | 2.63 cm (positions unchanged) |
| simulated: hidden 1-sd radius (median over frames) | 1.50 cm | 2.26 cm |
| simulated: risky grasps (sum over 10 runs) | 4 | 11 |
| real (36): honesty check, median | 1.00 | 0.91 |
| real (36): final scale, median | 1.17 | 2.63 |
| real T-shirts (3): honesty check | 0.95 | 0.86 |
| speed | 88 ms/frame | 79–100 ms/frame for the runs made on an unloaded machine (the 18 runs made under memory pressure: 117–193 ms) |

Notes:
- **Uncertainty change on real folds.** The median hidden 1-sd radius on real folds barely changes (1.75 → 1.78 cm),
  although the scale doubles. In the first half of a fold only 1–5 points are hidden per frame and few re-appear,
  so the scale grows mostly in the second half. There it widens the regions 1.5–4× (traced on
  brown_coat …17-56-25, green_tshirt …18-29-24). The "median over frames" summary weights the near-empty early
  frames equally and hides this. A per-hidden-point summary would be more telling.
- **Slow start.** Calibration starts at s = 1.52 (learned with the old rule) and needs much of a run to reach 3–5, so
  early regions are still too narrow. Next step: re-learn the start value with rule C on held-out folds
  (as `studies/sdk_calib.py`).
- **Honesty below 0.95 is expected now.** Under rule C it reads 0.85–0.92 on simulated folds while the truth is 0.94:
  it now errs on the cautious side, since tracker identity errors count as misses.
- **Memory.** A long batch in one process ran out of memory on this machine (about 22 of 27.7 GB committed by other
  programs); the process itself stays flat at about 3.2 GB. Run one process per recording when memory is tight.

Tests after the fixes: `tests/test_testbench.py` 28/28 PASS (new: depth 0, gripper hold, live = batch, drop-late,
calibration rule = offline replay, old rule reproduced exactly, positions unchanged); `tests/test_sdk.py` strict and
native PASS (unchanged: 1.8e-15 and 0.004 spacings).

## 7. Follow-up: re-learning the calibration (4 Dec 2026, night)

**Report summary fixed.** Run reports and batch summaries now headline the hidden 1-sd radius as the median over all
hidden point-frames (`uncertainty.hidden_sd_cm`); the old median over frames is kept. With it, the effect of the new
calibration is visible: real folds 2.64 → 3.47 cm (1.33×; the old summary showed 1.75 → 1.78), simulated folds
1.77 → 3.45 cm.

**Start value re-learned on real folds** (`studies/sdk_calib_claims.py`, same protocol as `studies/sdk_calib.py`,
36 RGBench folds split by garment). It **passes** that study's rule in both directions: s0 = 6.25 / 6.96 (prediction
was 3–4), held-out calibrated coverage median 0.94 / 0.96, every fold ≥ 0.88. **But it is not adopted**, because the
truth check on the 10 simulated T-shirts shows a problem neither setting fixes:

| hidden points inside 95% region vs truth | whole run | 1st quarter | 2nd | 3rd | 4th |
|---|---|---|---|---|---|
| s0 = 1.52 (current default) | 0.94 | 0.72 | 0.86 | 0.96 | 0.99 |
| s0 = 6.6 (learned on real folds) | 0.99 | 0.90 | 0.98 | 0.99 | 1.00 |

Tuning s0, gamma and the ACI target together on 5 simulated folds and scoring on the other 5
(`studies/sdk_calib_target.py`) halves the error (mean |coverage − 0.95| over quarters 0.09–0.10 → 0.03–0.05) but
**fails** the pass rule written beforehand (every quarter within [0.90, 0.98]) in both directions.

**Cause: the uncertainty has the wrong shape over time.** The widening needed for 95% truth coverage depends on how
long a point has been hidden (raw ensemble covariance, 10 simulated folds, 40,780 hidden point-frames):

| frames hidden so far | 1 | 2–3 | 4–7 | 8–15 | 16–31 | 32+ |
|---|---|---|---|---|---|---|
| widening needed | 10.6× | 6.2× | 3.8× | 2.4× | 1.6× | 0.9× |

This is close to 10.6 · τ^−0.6 (τ = frames hidden), within about 15% in every bin. Just-hidden points are very
overconfident and long-hidden ones slightly too wide. Early in a run every hidden point is recently hidden, so one
scale per run cannot be right at both ends. **Next step (not started):** calibrate with a duration-shaped scale,
s · τ^−β: learn β and s0 on half the simulated folds, check on the rest by quarter and by duration, and check on real
folds with the held-out claim protocol. The SDK knows each point's hidden duration, so this is cheap to add. The
current default (claims, s0 = 1.52) stays until then.

## 8. Duration-shaped calibration (adopted, 4 Dec 2026, night)

**Method** (`studies/sdk_calib_tau.py`, results `studies/results/sdk_calib_tau.json`). A hidden point that has gone τ
frames without a used observation gets covariance s_t · τ^−β · C. s_t adapts online (ACI) from pre-gate re-appearance
claims, each tested with its own τ: log s += γ (miss − (1 − h)). The parameters (s0, β, γ, h) were tuned against
truth on 5 simulated T-shirts and scored on the other 5, both ways. β came out 0.6 / 0.7 (the diagnostic predicted
about 0.6), s0 14 / 14, h 0.88 / 0.88. Adopted: s0 = 14, β = 0.65, γ = 0.075, h = 0.88
(`perception/sdk/tracker.py` `CAL`).

**Held-out result.** Mean |coverage − 0.95| over run quarters and duration bins: 0.080 → 0.021 (A→B) and
0.076 → 0.023 (B→A). Closer to 0.95 than the old setting on 17 of 20 held-out checks; 1 equal; 2 slightly worse, both
over-covered by 0.007–0.013. **The bar set beforehand (every quarter and bin within [0.90, 0.98]) was missed**: one
quarter at 0.874 (B→A), and the last quarter at 0.989 (A→B). It was adopted anyway because it beats the old default
clearly on the same held-out data (worst quarter 0.87 vs 0.75, worst duration bin 0.92 vs 0.77).

**End to end** (full batch `bench/runs_tau`, 46 recordings, live TAPNext++, testbench as shipped):

| | first batch (`runs`) | gate fix (`runs_cal`) | duration-shaped (`runs_tau`) |
|---|---|---|---|
| simulated: hidden points inside 95% region vs truth | 0.83 (worst fold 0.71) | 0.94 (0.93) | **0.96 (0.93)** |
| simulated, by run quarter | 0.74 / 0.73 / 0.83 / 0.91 | 0.76 / 0.86 / 0.97 / 0.99 | **0.93 / 0.92 / 0.96 / 0.98** |
| simulated: honesty check (target) | 0.97 (0.95) | 0.89 (0.95) | 0.88 (0.88) |
| simulated: hidden error | 2.63 cm | 2.63 cm | 2.63 cm |
| simulated: hidden 1-sd radius (all hidden point-frames) | – | – | 2.64 cm |
| simulated / real: risky grasps flagged | 4 / 4 | 11 / 4 | 10 / 6 |
| real: honesty check, median | 1.00 | 0.91 | 0.91 |
| real: hidden 1-sd radius (all hidden point-frames) | 2.64 cm | 3.47 cm | 3.82 cm |
| speed (median) | 87 ms/frame | 92 | 85 |

**Meaning for users.** The honesty check now targets 0.88, not 0.95, because tracker identity errors count as misses.
Reports show the target next to the value. The old behaviour is still available: `cal_events="accepted"` restores
the old rule and its old constants exactly (tested).

**Limits.** All truth evidence is from 10 simulated T-shirts (Obi cloth, rendered texture, live tracker). The
parameters were tuned on simulation and are used on real cloth, where they cannot be checked against truth. Real
non-T-shirt folds use the same calibration with the generic preset.

Tests: `tests/test_testbench.py` 29/29 (the SDK reproduces the study's offline replay exactly on a real fold:
148 events, 0.899, scale 11.38); `tests/test_sdk.py` strict and native PASS (unchanged).

## 9. Raw camera depth (finding 3.2), tested with synthetic raw depth

`studies/raw_depth.py`, results in `studies/results/raw_depth.json` and `studies/results/raw_depth/` (resumable).
RGBench ships only garment-segmented point clouds, so raw depth was synthesised: every no-depth pixel gets the table
plane, placed at the cloth's own resting height, so a track slipping off the cloth lands at flat-cloth height, as on
a real table. The first frame keeps its garment mask. A height-above-table mask was ruled out beforehand: real flat
cloth lies within ±6 mm of the table (77% of a real T-shirt's depth pixels are below 5 mm).

All 46 recordings × 4 conditions: M = masked depth, R = raw depth, RS = raw + estimate-silhouette mask, MS = masked
+ mask. The mask rejects a tracker report farther than 1 particle spacing from the projected previous estimate
(threshold fixed beforehand).

| | M | R | RS | MS |
|---|---|---|---|---|
| simulated hidden error | 2.626 cm | 2.644 cm (+0.7%) | 2.633 cm | 2.653 cm (+1.0%) |
| simulated visible error | 1.73 cm | 1.77 cm | 1.74 cm | 1.74 cm |
| simulated accepted observations ≥ 1 spacing from truth | 739 | 749 | 759 | 746 |
| real: accepted observations off the garment (of ~128,000) | 0 | 17 | 17 | 0 |
| real: observations discarded by the mask | 0 | 0 | 2,403 | 2,443 |
| real: estimate shift vs M, median / max | – | 0.003 / 0.55 cm | 0.31 / 0.99 cm | 0.26 / 0.75 cm |

**Result.** Raw depth barely matters: the sceptical gate already rejects table points (prediction was "a few %"; it
was 0.7%). The 703 extra off-garment observations accepted in simulation are near-edge points close to the truth
(wrong accepted observations only 739 → 749). The estimate-silhouette mask **fails** all three adoption conditions
(recovers 56% of the loss, 75% needed; cuts real off-garment observations by 0%; costs +1.04% on clean depth). It
stays an off-by-default option marked not recommended.

**Not covered:** robot arms in the depth image (no arm geometry in the data), and real-sensor edge artefacts (flying
pixels, holes). These are the first things to check with a real camera.
