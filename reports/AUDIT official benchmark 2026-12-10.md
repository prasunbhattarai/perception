# Audit of the official VR-Folding head-to-head (10 Dec 2026)

**Claim audited:** on the official VR-Folding T-shirt folding test split, the system scores 2.21 cm (start) / 2.36 cm (mid) per-frame mean error. The comparison was GarmentTracking 3.88 cm and EPFL 2024 2.36 cm. Source: `studies/official_bench.py` (9 Dec).

**Method:**
- my own checks and ablations (`studies/official_audit.py`, results in `studies/results/official_audit.json`);
- an independent code review by a separate agent, given the code but not my conclusions.

## Verdict
- **The arithmetic is correct and there is no leakage.**
- **The comparison is not like-for-like.**
  - The 2.21 cm depends on **ground-truth hand grasp positions** that the published methods do not get.
  - It covers **only the half of the garment visible at the start.**
- With realistic hand information it is about **2.3–2.5 cm on that half.** That is competitive with EPFL 2024 (2.36 cm, whole garment), not a win.
- **Without any hand information it is 6.2 cm,** worse than both published methods.

## 1. Correctness (no problems found)

| Check | Result |
|---|---|
| Official split reproduced | exact: 989 instances, 66,830 samples |
| Official-test garments in the training sets of the models used | **0** in official_train; **0** in official_val20 |
| Units | error in spacings × spacing (m) × 100. Spacing 0.024–0.056 m. Reviewer checked the raw units against the input point clouds: 5.8 mm agreement |
| Indexing / off-by-one / mid start index | no bug (reviewer) |
| Reproducibility | re-run matched to 3 decimals (2.212 vs 2.211; 2.356 vs 2.355) |
| Earlier tuning on garments that are official-test (39 of 95 touched by dev / val / test_all / test_fold2) | excluding them changes nothing: 2.13 vs 2.12 cm start, 2.21 vs 2.25 mid (per-video means) |
| Still-frame removal, frame averaging | matches the papers. Removing still frames makes ours slightly **worse** (all frames 2.05 vs moving 2.21) |

## 2. Fairness: inputs and scoring vs the published methods

| Item | Ours | GarmentTracking | EPFL 2024 | Effect |
|---|---|---|---|---|
| Hand grasp positions every frame | **ground truth** | none | none | **large, in our favour** (section 3) |
| Points scored | only those visible at t0: **49%** of the 225 particles (start), **34%** (mid) | ~6,000 points, whole surface incl. never-seen | same | in our favour (never-seen parts are not estimated or scored) |
| "mid" protocol | re-starts from ground truth at 40% of the clip | GT only at frame 0 | no init | **mid is not comparable**; quote start only |
| First frame / template | GT shape + noise 0.1 spacing; exact frame-0 template | GT init + GT canonical mesh (same) | **no template, no init** | fair vs GarmentTracking; in our favour vs EPFL |
| Depth / silhouette | rendered, noise-free, 1 view | rendered, 4 views | rendered, 4 views | depth fair (all simulated); **fewer views is against us** |
| Tracker texture | our own non-repeating print (easiest case) | dataset two-tone texture | same | probably in our favour |
| Video for the tracker | mesh linearly interpolated ×5 (smooth 30 fps) | stored frames | stored frames | probably in our favour |
| Missing test videos | 95 of 98 (3 never downloaded) | 98 | 98 | cosmetic |

**Correction:** EPFL 2024 also reports A3cm = **84.7%**. It was shown as "–" in our table. Ours is 76.0% (start), so they lead on A3 and A5.

## 3. How much do the true hand positions matter? (official test, official models, shipped setting)

Values are start / mid.

| Hand information | Mean error | Under 3 cm | Under 5 cm | Wrong layer |
|---|---|---|---|---|
| Ground truth (reported) | 2.21 / 2.36 cm | 76.0 / 72.2% | 92.7 / 91.6% | 29.6 / 33.3% |
| + 1 cm noise (good hand tracker) | 2.27 / 2.43 cm | 75.2 / 71.2% | 92.2 / 90.8% | 30.6 / 34.5% |
| + 2 cm noise | 2.46 / 2.59 cm | 71.9 / 67.4% | 89.9 / 88.9% | 33.1 / 36.7% |
| **None** | **6.16 / 6.46 cm** | 29.8 / 33.0% | 52.5 / 48.9% | 52.1 / 56.0% |

**Reading:** the motion model is action-driven. It needs to know where the cloth is held, and with no hands it predicts almost no motion.
- **Robot use:** grasp points are known from the robot. This input is legitimate and the ~2.2–2.3 cm regime applies.
- **Human folding:** a hand tracker is required. With 1–2 cm hand error, expect ~2.3–2.5 cm.
- **No hand input** (as in the papers): the system is not competitive.

## 4. Other notes (reviewer)
- The benchmark hook scores the ensemble before the reach guard and member repair (`enkf.py:235` vs `238–248`). Effect is probably tiny; move the hook or check that the two agree.
- The "moving frame" test uses all 225 true points, not the tracked ones (docstring mismatch). Cosmetic.

## 5. The fair headline
"On the official VR-Folding T-shirt test, with **known grasp points (robot setting)** and one ideal depth camera, our per-frame error on the **part of the garment visible at the start** is 2.2 cm (2.3 cm with a 1 cm hand tracker). The best published method (4 depth cameras, no hand input, whole garment) reports 2.36 cm. We have not shown a like-for-like win."

## 6. Fixes before quoting any number
1. Quote **start only**, labelled "+ known grasp points".
2. Add the published A3 values (GarmentTracking 29.8%, EPFL 84.7%) to the table.
3. Score the whole garment: estimate never-seen particles (at least with a template prior) and report all-225 error.
4. Run with a real or simulated hand tracker for the human-folding setting.
5. Report the plain texture as well.

## 7. Extra verification (10 Dec, user request): `studies/official_verify.py`, `studies/results/official_verify.json`

**Ground truth in the code path at test time.** Every read of truth in `perception/filters` and in the plug-in was checked:

| Truth read | Status in the winning configuration |
|---|---|
| `enkf.py:102` (true visibility) | only runs when no observation model is set; the winning run uses the replay model, so it is **inactive** |
| `pbd._adapt` (`ep.V`, `ep.Z`) | only runs with `param_est`, which needs `param_aug = on`; the config has `param_aug = off`, so it is **inactive** |
| `observe.py:66–261` | belongs to the Associator / DepthAnchors / Tracks models, which are **not used** |
| `Replay` truth reads (`observe.py:373, 404–405`) | **statistics only**; they do not affect the estimate |
| `transitions.py:46` (`held_oracle`) | **not reached** by the PFS model |
| Plug-in `truth=` argument | used only by C1_LOG / veto logging, both off |

Truth that **is** used, and is disclosed:
- start state, tracked set and template (GT init);
- hand grasp positions;
- rendered depth;
- full-mesh silhouette.

**Hidden duplicate garments (test vs train under another instance id).** Shape descriptor of the flat frame-0 garment: D2 distribution plus covariance eigenvalues, in metres.

| Nearest-neighbour distance | Min | 5th percentile | Median |
|---|---|---|---|
| test → nearest train | 0.0091 | 0.0127 | 0.0264 |
| train → nearest other train | 0.0070 | 0.0105 | 0.0243 |

- Test garments are **not** closer to training garments than training garments are to each other.
- 0 identical frame-0 particle clouds.
- **No duplicate leak.**

**Bookkeeping.**
- All 95 test videos are official-test garments.
- Scored frames equal the expected frames: 6,594 start / 3,960 mid (frames with t > t0, before the moving-frame filter).

**Trivial baselines** (same frames, points and metric):

| Baseline | Start: mean / A3 / A5 | Mid: mean |
|---|---|---|
| Freeze every point at t0 | 15.79 cm / 11.5% / 15.9% | 14.24 cm |
| Frame-0 shape moved with the TRUE centroid | 15.75 cm | 13.50 cm |

Ours is 2.21 cm. The metric is not trivially easy: the system recovers about 86% of the motion error.

**Tracker.** TAPNext++ is a pretrained third-party model. The videos it runs on were rendered by us (our own textures), so it cannot have seen them in its training.

**Conclusion:** no leakage found by any of these checks. The 2.21 cm is a real, reproducible measurement *of what it measures*: the robot setting, start-visible points, ideal depth. The caveats in sections 2–5 still apply.

## 8. With an estimated hand tracker instead of ground-truth hands (10 Dec; `studies/hand_tracker.py`, `studies/results/hand_tracker.json`)
**The tracker** works from RGB + depth only:
- skin-colour pixels;
- back-projected with the (ideal) depth;
- clustered per hand, with a circle fit of the known arm radius;
- grasp height = deepest arm pixel + 0.5 sp.

It never reads the true hand positions.

**Optimism (stated):** the renderer draws a hand only while it grasps, so grasp timing comes for free. The hands are also idealised cylinders.

**Hand-tracker accuracy** (95 test videos):

| Measure | Value |
|---|---|
| Hand count correct | 95.3% of frames |
| Position error, median | 0.18 cm |
| Position error, mean | 2.54 cm |
| Position error, p90 | 8.28 cm |
| Position error, p99 | 26.87 cm |

The heavy tail comes mostly from two hands close together.

**Official test, moving frames** (mean / A3 / A5):

| Setting | Start | Mid |
|---|---|---|
| True hands, v2 + gates | 2.21 / 76.0% / 92.7% | 2.36 / 72.2% / 91.6% |
| **Estimated hands, v2 + gates** | **2.52 / 71.0% / 90.2%** | **2.63 / 67.9% / 88.4%** |
| Estimated hands, no hidden-state model | 3.29 / 52.9% / 82.6% | 3.05 / 57.5% / 84.7% |
| EPFL 2024 (published; whole garment, 4 views, no hands) | 2.36 / 84.7% / 97.9% | – |

**Effect of the hidden-state model with estimated hands** (per video):
- start **−22.3% (p = 1.8e-16)**;
- mid **−14.8% (p = 1.1e-14)**.

That is larger than with true hands (−12.8% / −9.5%): the model makes the system robust to hand error.

**Reading:** with a realistic vision hand tracker we are at 2.52 cm (start), **behind EPFL 2024's 2.36 cm** on mean error and on A3 / A5. This holds even though we still score only start-visible points. **No win** in this setting. Improving the hand tracker's tail (close hands) is the obvious lever: with a 1 cm Gaussian hand error we measured 2.27 cm (section 3).

## 9. Hand-tracker improvement attempts (10 Dec, tuned on official_val20 only; official test NOT re-opened)
**Diagnosis of v1** on validation:
- big errors (> 5 cm) are on 20% of hand-frames;
- they mix height (median 7 cm of 10 cm) and sideways error;
- 7% of hand-frames have a missed hand.

**Cause** (frame inspection): in the renderer an arm is a vertical tube up to the camera. Near the image centre one arm covers a large part of the image and can hide the other hand. The cut-off arm fragment then gives an implausible height (e.g. 5 sp instead of ~24).

**Standalone accuracy** (`studies/hand_tracker_tune.py`, `studies/results/hand_tracker_tune.json`):

| Variant | Hand count right | Mean error | Share > 5 cm |
|---|---|---|---|
| v1 | 93.6% | 3.02 cm | 20.5% |
| cloth-ring height | – | worse | – |
| temporal median | – | much worse (lag: hands move a lot between stored frames) | – |
| full-wall circle fit | – | much worse (wrong geometric assumption) | – |
| **v2, height gate** (drop arms with deepest point < 15 sp) | 82.5% | **2.50 cm** | **11.9%** |
| v2 + hold hidden hand 1 / 3 frames | – | worse | – |

**End-to-end on validation** (14 garments with replays; v2 + gates model; mean cm):

| Tracker | Start | Mid |
|---|---|---|
| v1 | **2.20** | **2.30** |
| v2 (gate, hands dropped) | 2.64 | 3.06 |
| v3 (keep every hand, reuse the last good position when the height is implausible) | 2.21 | 2.30 |

**Verdict:** no variant beats v1 end-to-end. A missed hand costs more than an occasionally wrong position. v1 remains the hand tracker, and the official result with estimated hands stays at **2.52 / 2.63 cm** (section 8).

**Interpretation:** the remaining hand errors come largely from the renderer's idealised vertical arms. Real arms enter from the side, and gloves with coloured fingertips mark the grasp point directly. Further work on hand tracking should happen on real recordings, not on these renders.

## 10. Option 1: models trained to expect imperfect hands (10 Dec; `studies/hand_noise_train.py`, `studies/results/hand_noise.json`, log `studies/hand_noise_log.txt`)
**Hand-error library:**
- source: tracker v1 on 120 official-TRAIN videos;
- missed 6.9% of held hand-frames;
- error median 0.047 sp, p90 2.06 sp;
- 17% of hand-frames more than 1.2 sp off.

**Training:** both models were retrained on official_train with library error stretches injected into the hand inputs of 80% of videos; targets unchanged.
- Hidden-state model: `experiments/results/acc_A1offN.pt`, best val 0.594.
- Motion model: `experiments/results/pfvr_officialN.pt`, val 0.264.

**Rule** (written before the runs): pick on official_val20 with v1 estimated hands; the winner must be ≥ 3% better than the current models; then one official-test run.

**Validation** (14 garments, mean of start and mid):

| Arm | Score (cm) |
|---|---|
| Current models | 2.247 |
| H (hidden-state model only) | 2.256 |
| **HM (both models)** | **2.140 (−4.7%)** → GO |

**Official test, estimated hands, HM, opened once:**

| Measure | Start | Mid |
|---|---|---|
| Mean error | **2.35 cm** (2.348) | 2.52 cm |
| A3cm | 73.5% | 69.7% |
| A5cm | 91.3% | 90.0% |
| Per-video change vs the current models with the same hands | **−7.7%, p = 9.1e-10** | −4.8%, p = 1.1e-4 |

The current models with estimated hands scored 2.52 / 2.63 cm.

**Reading:**
- With a realistic vision hand tracker, the start-protocol mean error now **ties EPFL 2024** (2.35 vs 2.36 cm).
- EPFL still leads clearly on A3 (84.7%) and A5 (97.9%).
- The remaining caveats still hold: we score start-visible points only, assume an ideal depth camera, and get grasp timing from the render.
- Mid is not comparable (ground-truth restart).
