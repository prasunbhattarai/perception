# Beat EPFL: research findings and plan (16 Dec 2026)

Five research agents ran in parallel. Their full reports (with sources) are in the session scratchpad and are summarised here:
1. State of the art on VR-Folding.
2. Error anatomy on validation.
3. Cross-domain surface correspondence.
4. Estimation theory.
5. Benchmark rules and data.

Every number below was rechecked by me unless marked.

## 1. Scoring correction: the official frame rule

**The official rule.** GarmentTracking's code (`predict_tracking_gt.py`, `use_valid_grip_interval: True`) predicts and scores only frames inside grip intervals:
- an interval opens at the first frame where any hand grips;
- it closes at the frame where both hands are released, or at the end of the video;
- frames outside intervals are skipped entirely.

We scored every moving frame. That adds about 40% extra frames, mostly cloth settling after release, which are our hardest frames.

**Re-scored** (no new test opening; same saved outputs, different frame set). Cells are mean error / A3 / A5:

| Official test, 95 videos, whole garment | Our rule (moving, 6,014 frames) | **Official rule (grip intervals, 3,588 frames)** |
|---|---|---|
| Before the round | 2.81 / 64.2% / 87.6% | 2.50 / 69.8% / 93.0% |
| **Realistic (WGFPA)** | 2.32 / 74.7% / 93.7% | **2.11 / 81.1% / 96.2%** |
| True-pixel bound (WGREALT) | 1.78 / 87.1% / 98.0% | 1.69 / 89.6% / 98.6% |
| EPFL 2024 (published) | — | 2.36 / 84.7% / 97.9% |

On validation (14 videos) under the official rule, WGFPA scores 1.91 / 84.3 / 97.6.

**Remaining scoring differences, not yet matched:**
- Official error uses about 6,000 area-uniform surface points matched in canonical space; we use mesh vertices. The agent estimated the effect as small; not measured.
- EPFL's own frame selection is not stated. It reuses GarmentTracking's data and compares against its numbers.

**Fairness, both directions:**
- *For us:* ground-truth first frame and template; our own printed texture for the tracker (on plain cloth our tracker's error roughly doubles); 5× interpolated video.
- *For EPFL:* 4 views; no hands needed; EPFL fits garment panels at the best frame of the whole sequence (offline). Its shape prior may have been trained on the same CLOTH3D garments as VR-Folding (ambiguous wording, unconfirmed).
- *Labelling fix:* EPFL scores the **whole garment**. The like-for-like comparison is our whole-garment number, not the start-visible points.

**Current standing (official rule, official test):**
- mean error **2.11 vs 2.36**: better;
- A3 **81.1% vs 84.7%**: 3.6 points behind;
- A5 **96.2% vs 97.9%**: 1.7 points behind.

## 2. Who EPFL is and why it is consistent

Li, Dumery, Deng, Fua, *Reconstruction of Manipulated Garment with Guided Deformation Prior*, NeurIPS 2024, arXiv 2405.10934. Code is not released.

How it works:
- Each frame, a "UV mapper" (sparse 3-D conv + transformer) classifies every observed point's garment position (128 bins per UV axis, plus front/back).
- A diffusion deformation prior then completes the hidden cloth.
- Every frame is registered from scratch, so errors cannot accumulate.

Status: still the best published VR-Folding result. GaPT-DAR (CVPR 2025) scores 3.85 cm, A3 32.3%. No 2025–26 paper beats EPFL on VR-Folding (agent 1).

## 3. Where our bad frames come from (validation, WGFPA, moving-frame rule)

151 of 743 frames are ≥ 3 cm, about 20 A3 points of deficit (agent 2).

**Source 1: late-query position, ~10 points.** The true-pixel oracle fixes these frames. They point to "where on the garment is newly visible cloth".

**Source 2: fold-by-fold accumulation, frozen in, ~10 points.** These frames stay bad even in the true-pixel bound.
- No frame is bad before the first fold ends. The bad-frame rate by number of completed folds is 0, 4, 33, 48 and 100% for 0–4 folds.
- About +0.9 cm of error per fold.
- The error is in large rigid pieces: a rigid fit per garment quarter would fix 84% of bad frames. 64% of the error is more than 2 spacings from any visible tracked point.
- It is mostly the folded flap that stays hidden to the end (agent 4: 71% of the bad-frame error in the last fifth of the clip). The flap is off by about 5.5 cm, mostly in-plane.

**Ruled out as main causes:**
- hand-position error;
- grasp-flag errors;
- never-visible cloth (6%);
- layer flips (3%);
- silhouette violations (0%);
- covariance inflation;
- smoothing: the flap is never seen again (proxy −0.5%, optimistic +4 A3).

Many post-release frames, source 2's worst, fall **outside** the official grip intervals. That is why the official rule helps us.

**Side bug:** the estimated hand labels are swapped left/right relative to truth in 72% of two-hand grasp frames. The score is not affected, but it should be fixed for the SDK.

## 4. Ranked plan

Decision metric from now on: **the official grip-interval rule**. The moving-frame rule is also reported. Every win bar is set before its run.

| # | Lever | Targets | Evidence | Effort | Risk |
|---|---|---|---|---|---|
| 0 | **Bigger validation set**: more official_val20 videos (14 is underpowered for 1–3% effects) | decision quality | agent 5; our recent p values | ~0.5 day of tracking (GPU, sequential) | low |
| 1 | **Hypothesis persistence**: the hidden-state model gives 4 hypotheses, and today a member re-draws one each frame. Accumulate evidence over time (MHT-style) | source 2 (flap) | best-of-4 hypothesis error is 21% below the top hypothesis (0.470 vs 0.593 sp) | 1-day check + 2–3 days | medium |
| 2 | **Re-tune `GATE_GAP`** (1-spacing jump gate) under the whole-garment metric: it blocks large flap corrections | source 2 | tuned on the old start-visible metric | config, 1–2 val runs | low |
| 3 | **Geometric-median point estimate** (the metric is unsquared distance) | both, small | theory | 0.5 day | low |
| 4 | **Soft trust for late / re-acquired tracks** (Student-t / learned claim probability) | source 1 | late tracks 3.0 cm vs untracked 3.7 | 1 day | low–medium |
| 5 | **Per-frame garment-coordinate (UV/NOCS) measurement** from a learned point network, fused with our estimate: EPFL's mechanism | sources 1 and 2 (re-anchoring every frame) | EPFL's A3. The agents disagree on predictor accuracy (~3–4 cm vs ~8 cm) | cheap accuracy check first, then 4–7 days | medium–high |
| 6 | Batch re-estimation of the settled end state with explicit fold hypotheses (4D-Var style) | source 2 | only lever big enough alone | 1–2 weeks | high |

**Order:**
1. Do 2 and 3 now: cheap, and they can be judged on the existing 14-video val.
2. Start 0 in the background.
3. Then 1.
4. Run the accuracy check for 5 in parallel, as a CPU/GPU-light offline check.

Aim: close the 3.6-point A3 gap on the official rule. Then open the official test once for the combined system.

## 5. Results of the cheap levers (16 Dec, val, official frame rule; bar ≤ −3%, p < 0.05)

| Arm | Change | Official-rule val | A3 | A5 | vs rule A |
|---|---|---|---|---|---|
| WGFPA | rule A (reference) | 1.91 | 84.3% | 97.6% | — |
| WGFPAG2 / WGFPAGI | jump gate 2.0 / off | 1.91 / 1.91 | 84.0% | 97.6% | +0.0% / +0.1% |
| WGFPAMED | geometric-median estimate | 1.92 | 83.8% | 97.6% | +0.4% (p = 1e-4) |
| WGFPAST | members keep their hypothesis (p = 0.9) | 1.93 | 83.4% | 96.9% | +0.8% |
| WGFPAAC | hypothesis evidence accumulated over time | 1.95 | 83.4% | 96.9% | +1.8% (p = 0.005) |

**None was adopted.** The cheap levers that make better use of information we already have are exhausted, which matches the estimation agent's caution. What remains needs **new information per frame**: EPFL's per-point garment-coordinate measurement (lever 5) or explicit fold hypotheses (lever 6).

**Validity note for lever 5:** our tracker sees our own non-repeating print, which encodes garment position. A garment-coordinate network must therefore use **depth/geometry only** (as EPFL does), or it would be learning the print.

## 6. Garment-coordinate network go/no-go and the owner check (16 Dec)

**Labels:**
- Per-pixel garment coordinates are rendered by `studies/gcoord_render.py`, using the texture atlas: flat-layout (u, v) plus panel.
- Checked against particle truth: layout distance median 0.11 sp, p95 0.18.
- Panel mismatches are at seams (12% of particles), or where the dataset visibility flag is generous (the pixel shows another layer 0.35 sp away).

**Network** (`studies/gcoord_net.py`):
- ResNet-18 U-Net, depth-only. Inputs: the cloth mask and the filter's estimate rendered as a prior map. Outputs: 64-bin u, v and panel.
- Trained on the 69 train videos with real priors, corrupted on the fly. 12 epochs, 28 min.

**Pre-set go/no-go at rule-A birth pixels** (val, 1,099 births):

| Label source | Layout error median (sp) | Panel correct |
|---|---|---|
| Rule A (particle's own label) | 0.26 | **52%** |
| Network | 0.83 | **91%** |
| Filter estimate at the pixel | 0.18 | — |

**Result: NO-GO** (bar: network ≤ 0.7 × rule A).

**Diagnostic** (offline, val; 3-D distance between the labelled particle and the particle actually at the pixel):
- 40% of rule-A births land where the estimated mesh shows an **already-tracked** particle on top. Rule A's label is within 0.5 sp there only 6% of the time.
- Relabelling to the estimated mesh's top particle: mean label error 1.00 → 0.63 sp; within 0.5 sp 30% → 63%.

**Owner check, arm WGFPAZ** (studies/wg_fp.py `owner_births`):
- Rule:
  - drop births whose top particle (in the estimated mesh) is already tracked;
  - relabel the others to that top particle.
- Born per video: about half as many. Late on-target: ~0.72 → ~0.74. False-visible: 0.66 → ~0.48.
- Val, official rule: **1.91 cm (−0.4%, p = 1)**, A3 84.3 → 81.2, A5 97.6 → 97.8.
- **Not adopted.**

**Reinterpretation of the oracle ablation (§13.11):**
- WGFPOW gave each born track the **true pixel of its particle at the birth frame, even when that particle was still hidden**. That leaks the hidden particle's true image position, which no identification method could know.
- So its 78% "share of the gap" is not attainable by better identification.
- Every truth-free improvement in label quality has failed to move the score: learned detector, snapping, relabelling, owner check (63% vs 30% within 0.5 sp). Birth labelling is therefore **not** the lever we thought.

**Where this leaves the comparison** (official test, official frame rule):
- mean 2.11 vs EPFL 2.36 (better);
- A3 81.1 vs 84.7, A5 96.2 vs 97.9 (behind).

## 7. Fold-outcome go/no-go (lever 6) → **NO-GO** (16 Dec)

`studies/fold_check.py`.
- **Setup:** val, current system (WGFPA), 52 frames (every fold end plus the final frame).
- **Hypotheses:** rigid in-plane moves of 6 template regions; 75 per region, 2 rounds of coordinate search.

| Choice | Mean error over the 52 frames | Frames < 3 cm | Final frames only (14) |
|---|---|---|---|
| Current estimate | 2.63 cm | 63% | 3.25 cm |
| ORACLE-chosen hypothesis (truth) | 2.11 cm (−20%) | 79% | 2.47 |
| **DEPTH-chosen (render-and-compare, one view)** | **3.27 cm (+24%)** | 56% | 4.18 |

- 42% of frames got more than 0.5 cm worse with the depth choice.
- Pre-set bars: (a) oracle ≥ 25%, **failed** (20%); (b) depth ≥ 50% of the oracle gain, **failed** (it made things worse).

**Reading:** one depth view sees only the top of the folded stack. Render-and-compare rewards moves that fit the visible top surface, while it displaces the hidden layers. Even with the truth choosing, rigid region moves recover only 20%.

**Conclusion:** the remaining tail is not recoverable from a single view with the methods tested. Recommendation: stop the benchmark chase. Report 2.11 / 81.1 / 96.2 (official rule, official test) against EPFL 2.36 / 84.7 / 97.9, as "lower mean error with 1 view vs 4; behind on A3/A5". Move to real-camera depth, the untested assumption.
