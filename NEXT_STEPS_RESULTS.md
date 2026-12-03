# Next steps: results of Step 0 and Step 1a

Written 2 Dec 2026. Plan: `NEXT_STEPS_PLAN.md`. Covers Step 0 (measuring stick) and Step 1a (Tops as extra
training data). Steps 1b–1d have not started.

**Metric:** hidden error = median distance between estimated and true position of hidden points, in particle
spacings. **Lower is better.** cov95 = how often the truth falls inside the 95% range; target 0.95. Changes are
paired (same episodes), "wins" = share of episodes where the candidate is better, p = Wilcoxon signed-rank.

---

## 1. Summary

1. **The floor is the filter's own noise, on both protocols.** With perfect motion, cutting the process noise
   takes hidden error from 0.39 to 0.15 (VR-mid) and 0.32 to 0.14 (VR start). With perfect observations too, the
   floor is 0.07–0.08. About 80% of today's error is the motion model.
2. **A development set exists:** 70 T-shirt garments never trained on, both protocols. On it the current default
   scores what it scores on the test sets (VR-mid 0.705 vs 0.693, VR start 0.660 vs 0.659).
3. **More data is the new reference:** −5.0% (VR-mid) and −10.8% (VR start) on the dev set; on the full test sets
   −2.7% and −9.4%.
4. **Noise and model quality are coupled, as predicted.** Half noise hurts the old model (+0.9%, +2.5%) but helps
   the more-data model on VR-mid (−2.1%) and is neutral on VR start.
5. **Tops fail Step 1a.** Adding 673 Tops to the training data makes T-shirt tracking worse at all four settings
   (+1.4% to +3.4%). Dropped after one round, as the pass rule said.
6. **Parallel episode runs were tried and dropped:** slower than serial on this laptop.

**New reference for Step 1b–1d:** more-data model (672 T-shirts, no dev garments),
`experiments/results/pfvr_p5_train_tshirt_nodev.pt`. Noise: VR-mid q and growth ×0.5; VR start current.
Dev scores to beat: **VR-mid 0.656, VR start 0.589.** Step 1 pass rule (−10% VR-mid vs the current default
0.705) means VR-mid ≤ 0.634, i.e. a further −3.3% from the new reference.

---

## 2. Step 0a: floor diagnostic (complete)

First 12 episodes of each VR pilot subset; every member moved by the TRUE displacement (`studies/diag_floor.py`,
`studies/results/diag_floor.json`).

| Setting (perfect motion in all rows) | VR-mid | VR start |
|---|---|---|
| A. Default filter | 0.390 | 0.324 |
| B. A without the physics blend | 0.408 | 0.322 |
| C. B with small plain process noise (q 0.01, no growth) | 0.148 | 0.141 |
| G. C without the silhouette rule and reach caps | 0.148 | 0.134 |
| D. No filter, oracle observations | 0.157 | 0.157 |
| E. A with oracle observations | 0.287 | 0.263 |
| F. C with oracle observations | **0.077** | **0.069** |

**Reading:**
- Physics blend, silhouette rule and caps are not the cause (B, G ≈ A, C).
- Process noise is the cause (A → C).
- Simulated tracker errors cost about 0.06–0.10 at default noise (A vs E) and 0.07 at low noise (C vs F).
- With perfect motion and perfect observations the filter averages noise below the raw observation level
  (F 0.07 < D 0.16).
- Plan section 2.1 holds on both protocols. Direction D (shape priors for tracked points) has no support.

---

## 3. Step 0b: development set (complete)

- 70 garments held out at random (seed 20261201) from the 580 newly downloaded T-shirt garments.
  List: `experiments/vr/dev_garments.txt`. Data: `experiments/vr/dev.npz` (split name `dev`).
- 70 valid episodes per protocol, all with depth. Leak checks passed (no dev garment in train, val or test).
- Training set without them: `experiments/vr/train_tshirt_big_nodev.npz` (161 original + 511 new = 672 videos).
- Retrained on it (same recipe, 44 min): open-loop hid_err5 **0.377** vs 0.386 for the 742-garment model.
  Holding out 70 garments costs nothing measurable.
- Code change: `perception/data/vr.py` also searches `data_dl/vrfolding/videos_more/` for the raw mesh
  (depth camera). No val/test garment is there, so earlier results are unchanged.

---

## 4. Step 0c: parallel episode runs (tried, dropped)

- `perception/harness/parallel.py` runs a configuration's episodes in worker processes.
- 6 dev episodes: per-episode differences up to 0.4% vs serial (floating point; the workers change the thread
  count), and **slower**: 156 s with 3 workers vs 108–115 s serial. The run is bound by the shared GPU, not the CPU.
- Not used. All results here are serial and comparable with earlier phases. The file is kept for a machine with
  more GPU headroom.

---

## 5. Step 0d: reference runs on the dev set (2 noise settings)

`studies/step0_reference.py`, `studies/results/step0_reference.json`. 70 episodes per row. The ×0.25 setting was
dropped on 2 Dec to save time (the rule allows 2–3 settings). Change and wins are vs the current default at
current noise.

| Protocol | Model | Noise | Hidden error | Change | Wins | cov95 |
|---|---|---|---|---|---|---|
| VR-mid | current default (161) | current | 0.705 | | | 0.956 |
| VR-mid | current default (161) | ×0.5 | 0.711 | +0.9% | 46% | 0.952 |
| VR-mid | more data (672, no dev) | current | 0.670 | −5.0% | 76% | 0.963 |
| VR-mid | more data (672, no dev) | ×0.5 | **0.656** | **−7.0%** | 80% | 0.963 |
| VR start | current default (161) | current | 0.660 | | | 0.965 |
| VR start | current default (161) | ×0.5 | 0.677 | +2.5% | 16% | 0.963 |
| VR start | more data (672, no dev) | current | **0.589** | **−10.8%** | 86% | 0.969 |
| VR start | more data (672, no dev) | ×0.5 | 0.588 | −11.0% | 76% | 0.964 |

No blow-ups in any row.

**Noise coupling (more-data model, ×0.5 vs current):**
- VR-mid: −2.1% median, wins 59%, p = 0.08.
- VR start: −0.1% median, mean +1.5%.
- So VR-mid prefers half noise, while VR start is indifferent (mean slightly worse). Per-scenario presets
  allow both.

**Predictions vs outcome:**

| Prediction (written before the run) | Outcome |
|---|---|
| Current default on dev close to test level (VR-mid 0.65–0.72) | 0.705 / 0.660 ✓ |
| More data: VR start −5 to −10%, VR-mid −1 to −4% | −10.8% ✓ (edge); −5.0% ✗ (better than predicted) |
| Lower noise: little change for the current model | +0.9% / +2.5% ✓ (slightly worse) |
| More-data model gains more from lower noise | VR-mid yes; VR start no |

---

## 6. Phase 5 more-data finals (full test sets, 208 episodes each)

Run before this plan started; finished 1 Dec (`studies/results/phase5_final_data.json`). These models were chosen
on pilot subsets that are part of these test sets, so the numbers may be slightly optimistic (plan section 2.3).

| Set | Current default | More data (742) | Change | Wins | p | cov95 |
|---|---|---|---|---|---|---|
| VR-mid | 0.693 | 0.674 | −2.7% | 65% | 6×10⁻⁸ | 0.958 |
| VR start | 0.659 | 0.597 | −9.4% | 86% | 3×10⁻²⁷ | 0.968 |

---

## 7. Step 1a: Tops as extra training data (failed, dropped)

`studies/step1a_tops.py`, `studies/results/step1a_tops.json`.
- Data: 673 VR-Folding Tops videos, converted with the val/test leak check (`experiments/vr/train_top_new.npz`).
- Trained on 672 T-shirts + 673 Tops (1,345 videos, 69k windows), same recipe, 77 min.

**Prediction:** small effect; open-loop 0.36–0.39; dev VR start −3% to +1%, VR-mid −2% to +1%.
**Pass rule:** VR-mid ≤ +0.5% and one protocol better with wins > 55%, p < 0.05; cov95 0.93–0.97; no blow-ups.

Open-loop T-shirt hid_err5: 0.380 vs 0.377 (+0.8%). Dev set, paired vs the T-shirt-only model:

| Protocol | Noise | Tops + T-shirts | T-shirts only | Change | Tops win | p | cov95 |
|---|---|---|---|---|---|---|---|
| VR-mid | current | 0.686 | 0.670 | +2.4% | 37% | 0.047 | 0.955 |
| VR-mid | ×0.5 | 0.667 | 0.656 | +1.7% | 24% | 0.0007 | 0.955 |
| VR start | current | 0.597 | 0.589 | +1.4% | 33% | 0.001 | 0.969 |
| VR start | ×0.5 | 0.608 | 0.588 | +3.4% | 33% | 0.007 | 0.962 |

**Verdict:** fails (worse everywhere, significant at all four settings).
- Tops are a different garment shape. With the model size fixed, they appear to take capacity away from T-shirt
  motion.
- Following rule 2 there is no second round. Flattening shirts (plan 1a) are the remaining data option; they
  are T-shirts, so the shape argument does not apply.

---

## 8. Time: estimate vs actual (rule 5)

| Item | Estimate (×1.5 padded) | Actual |
|---|---|---|
| 0a finish floor diagnostic | ~20 min | ~25 min compute (but run twice after interruptions) |
| 0b dev set + retrain | ~2 h + 40 min | ~30 min build + 44 min retrain |
| 0c parallel runner | 2–3 h | ~40 min build + test; dropped |
| 0d reference runs | (not estimated separately) | 8 runs × 70 eps ≈ 2 h 15 min with a shared GPU |
| 1a Tops (convert, train, 4 dev runs) | ~1 h train + ~40 min runs | ~10 min convert, 77 min train, ~45 min runs |

- Wall-clock overran mainly because of a RAM crash on 1 Dec (more than two heavy jobs at once).
- Episodes run about 2× slower when two jobs share the GPU.

---

## 9. Next (not started)

- Step 1b: train with tracker-like observation errors (on the 672 T-shirt set).
- Then 1d (model as the motion step), then 1c (closed-loop training).
- Each is judged on the dev set against **VR-mid 0.656 (noise ×0.5) and VR start 0.589 (current noise)**,
  at both noise settings.

## 10. Files

| What | File |
|---|---|
| Dev split builder | `studies/make_dev_split.py` |
| Retrain without dev garments | `studies/step0_retrain_nodev.py`, log `studies/step0_retrain_nodev_log.txt` |
| Reference runs | `studies/step0_reference.py`, log `studies/step0_reference_log.txt` |
| Floor diagnostic | `studies/diag_floor.py`, log `studies/diag_floor_log.txt` |
| Tops test | `studies/step1a_tops.py`, logs `studies/step1a_tops_log.txt`, `studies/convert_top_log.txt` |
| Parallel runner (unused) | `perception/harness/parallel.py` |

---

# Step 2: real point trackers on rendered video (2 Dec 2026)

**Question:** the filter has always used a SIMULATED tracker (knows exactly when a point is covered, re-identifies 80%
of reappearing points, small noise). How good are real published trackers on folding cloth, and what do they cost
the filter?

## Method

- `studies/step2_render.py`: VR-Folding meshes rendered as RGB + depth video (moderngl; Open3D's renderer went black
  after ~150 frames and crashed on cleanup). Same camera and the same 225 tracked particles as the harness; ground
  truth visibility is the harness rule. Two textures:
  - **pattern:** non-repeating print, with different print regions on the front and back panels;
  - **plain:** single colour, so only shading gives structure.

  Hands are skin-coloured cylinders. Stored frames are every 5th recorded frame, so 4 interpolated frames are
  inserted (30-fps-like video); scoring uses the stored frames only.
- Trackers:
  - **TAPNext++** (DeepMind, 256 px);
  - **CoTracker3 online** (Meta, 16-frame windows);
  - **Track-On2**, DINOv2 version. The DINOv3 version needs gated weights, and mmcv's compiled deformable attention
    was replaced by a line-for-line pure-PyTorch copy (`third_party/mmcv_shim`).
  - **static:** a do-nothing baseline.
- 70 dev garments × 2 protocols × 2 textures (Track-On2: 20 garments). Queries are the particles visible at the first
  filtered frame, as in the filter.
- **Metric fix:** under the naive count (any reappearing point found within 1 spacing) the static baseline scores
  36–45% re-ID, because most cloth barely moves. The headline is therefore **re-ID of points that moved ≥ 1 spacing
  while hidden** (static: 7%).
- `Replay` observation model (`perception/filters/observe.py`): the filter is fed each tracker's actual output
  (pixel + rendered depth → 3-D, with the tracker's own labels and visibility flags). Paired against the Step 0
  reference (more-data model, simulated tracker) on the same episodes. Script: `studies/step2_replay.py`.

## Tracker quality (`studies/results/step2_trackers.json`)

| Tracker | Texture | Re-ID, moved points | Re-ID, any reappearance | Hidden 1–2 → >20 frames | Wrong re-ID | "Visible" while covered | Error while tracked | fps (RTX 4050) |
|---|---|---|---|---|---|---|---|---|
| TAPNext++ | pattern | **44%** | 65% | 55% → 19% | 13% | 20% | 0.18 | 17 |
| TAPNext++ | plain | **35%** | 60% | 48% → 13% | 16% | 24% | 0.35 | 17 |
| CoTracker3 online | pattern | 30% | 55% | 44% → 10% | 11% | 18% | 0.11 | 20 |
| CoTracker3 online | plain | 17% | 46% | 28% → 4% | 12% | 19% | 0.30 | 20 |
| Track-On2 (20 garments) | pattern | 28% | 55% | 41% → 7% | 18% | 18% | 0.08 | 8 |
| Track-On2 (20 garments) | plain | 23% | 52% | 31% → 7% | 21% | 23% | 0.20 | 8 |
| static (do nothing) | either | 7% | 36% | | 93% | 100% | 0.75 | |

**TAPNext++ vs CoTracker3,** paired per episode (140 episodes), moved re-ID:
- pattern: 47% vs 32%, TAPNext++ better on 87% of episodes, p = 8×10⁻²¹;
- plain: 39% vs 19%, better on 93%, p = 2×10⁻²².

## Cost inside the filter (`studies/results/step2_replay.json`)

Hidden error, median (lower is better), real tracker vs the simulated tracker on the same episodes. Reference noise:
VR-mid ×0.5, VR start current. 70 episodes per row (Track-On2: 20).

| Tracker | Texture | VR-mid | VR start | cov95 (mid / start; target 0.95) |
|---|---|---|---|---|
| simulated (re-ID 80%) | | 0.656 | 0.589 | 0.963 / 0.969 |
| **TAPNext++** | pattern | **0.787 (+20%)** | **0.776 (+32%)** | 0.885 / 0.871 |
| TAPNext++ | plain | 0.946 (+44%) | 1.033 (+75%) | 0.855 / 0.850 |
| CoTracker3 online | pattern | 1.119 (+71%) | 1.104 (+87%) | 0.916 / 0.933 |
| CoTracker3 online | plain | 1.173 (+79%) | 1.288 (+119%) | 0.876 / 0.873 |
| Track-On2 | pattern | 1.162 (+85%) | 0.992 (+71%) | 0.804 / 0.833 |
| Track-On2 | plain | 1.342 (+114%) | 1.239 (+113%) | 0.744 / 0.812 |

- Every row is worse than the simulated tracker (p ≤ 2×10⁻⁶; worse on 84–100% of episodes).
- No blow-ups.
- 19–32% of the real observations are "visible" claims for covered particles, and the filter takes them as is.

**Predictions vs outcome:**

| Prediction (written before the runs) | Outcome |
|---|---|
| Pattern re-ID 40–60% (short hides), < 30% (> 20 frames) | 55% / 19% ✓ |
| Plain re-ID < 20% overall | 35% (TAPNext++) ✗, 17% (CoTracker3) ✓ |
| CoTracker3 lowest on long hides | 10% / 4%, together with Track-On2 ✓ |
| Filter cost TAPNext++ pattern +3 to +10%, plain +5 to +15% | +20/+32% and +44/+75% ✗ (much larger) |
| cov95 below 0.93 with real trackers | 0.74–0.93 ✓ |

## Verdict

1. **The 80% re-ID assumption is not met by any tested tracker on rendered folding cloth.**
   - Best: TAPNext++, 44% (pattern) / 35% (plain) on moved points, 60–65% counted the simulation's way.
   - Under the plan's gate this is between "usable with a stated loss" (any-reappearance count) and "identity must
     come from a coded cloth" (moved-point count).
2. **A real tracker is now the largest error source.**
   - The best tracker costs the filter +20% (VR-mid) to +32% (VR start) on patterned cloth, and +44% to +75% on
     plain cloth.
   - This is more than all motion-model gains since Phase 5.
   - Every accuracy number measured with the simulated tracker is optimistic by at least this much.
3. **TAPNext++ is clearly the best of the three**; CoTracker3 and Track-On2 (DINOv2) are far behind inside the filter.
4. **Rendered video is the best case** (no blur, no sensor noise, simple hands). Real video will not be better.

## Limits

- Clean rendering; cylinder hands.
- Track-On2 is the DINOv2 version on a pure-PyTorch attention copy (not checked against the compiled kernel), and was
  run on 20 garments only.
- The filter replays tracker labels without any gating or re-association. Part of the loss may be recoverable on the
  filter side (next item).

## Possible next steps (not started)

1. **Filter-side robustness (hours):** do not take tracker "visible" claims at face value. Candidates:
   - reject observations inconsistent with depth or with the expected layer;
   - the existing robust update;
   - drop labels that disagree with neighbours.

   Measures how much of the loss is the filter's blind trust.
2. **Fine-tune TAPNext++ on rendered folding cloth (days):** the renderer gives unlimited labelled training video.
3. **Coded-print cloth, tested in simulation first:** identity from the print; a test-kit mode for the SDK.
4. **Step 1b should train with the measured error pattern,** not the simulated one.

## Files

| What | File |
|---|---|
| Renderer | `studies/step2_render.py` |
| Trackers + scoring + obs builder | `studies/step2_trackers.py`, log `studies/step2_trackers_log.txt` |
| Filter replay | `studies/step2_replay.py`, log `studies/step2_replay_log.txt`; `Replay` in `perception/filters/observe.py` |
| Raw tracker outputs | `studies/results/step2/` |
| Third-party code + weights (not in git) | `third_party/` |

---

# Step 2e: a sceptical filter for real-tracker observations (2 Dec 2026)

**Idea:** most of the real-tracker loss comes from "visible" claims for covered points that the filter accepted
without question. Options added to the `Replay` observation model (`perception/filters/observe.py`); the filter itself
is unchanged. Script: `studies/step2_robust.py`. TAPNext++ output, dev set (70 garments), reference noise.

| Variant | What it adds |
|---|---|
| G | Gate: reject an observation farther than 3 sd (ensemble spread + observation noise) from the ensemble mean, clipped to 0.5–3 spacings |
| GR | G + observation noise 0.2 instead of 0.1 (TAPNext++'s error while tracking well is ~0.18) |
| GRF | GR + reject observations more than 0.5 spacings in front of the ensemble mean (the covering layer) |

**Honesty metric note:** the usual cov95 (ACI on re-observations) compares the prediction with the OBSERVATION. With
a real tracker the observation can be wrong, so that score partly measures tracker error, and it changes with what
the gate lets through. The table therefore also reports the **truth-based coverage**: the share of hidden particles
whose true position lies in the filter's raw 95% ellipsoid, per-frame mean.

Hidden error, median; change vs the simulated tracker on the same 70 episodes:

| Texture | Protocol | Simulated | Face value | G | GR | **GRF** | Truth coverage: sim / face / GRF |
|---|---|---|---|---|---|---|---|
| pattern | VR-mid | 0.656 | 0.787 (+20%) | 0.727 (+11%) | 0.697 (+6.3%) | **0.702 (+7.0%)** | 0.53 / 0.41 / 0.64 |
| pattern | VR start | 0.589 | 0.776 (+32%) | 0.660 (+12%) | 0.677 (+15%) | **0.640 (+8.7%)** | 0.68 / 0.53 / 0.76 |
| plain | VR-mid | 0.656 | 0.946 (+44%) | | | **0.761 (+16%)** | 0.53 / 0.33 / 0.62 |
| plain | VR start | 0.589 | 1.033 (+75%) | | | **0.718 (+22%)** | 0.68 / 0.43 / 0.73 |

- GRF vs face value: better on 69% / 90% (pattern) and 89% / 99% (plain) of garments, all p < 0.001.
- No blow-ups.
- GRF rejects 11–21% of the tracker's "visible" claims; 49–65% of the rejected ones were wrong (≥ 1 spacing off).

**Prediction vs outcome:** predicted VR-mid pattern G ≈ +12%, GR ≈ +10%, GRF +8 to +10%. Outcome: +11%, +6.3%, +7.0%
(✓, slightly better). The predicted cov95 recovery (0.92–0.94) did not happen on the observation-based score
(0.80–0.85), but the truth-based coverage improved markedly (above the simulated tracker).

**Verdict:**
- **Target met on patterned cloth:** under +10% on both protocols (+7.0%, +8.7%), recovering about two-thirds of
  the real-tracker loss.
- **Plain cloth stays clearly worse** (+16%, +22%).
- GRF becomes the default way to consume real tracker output.
- A note for later: even with the simulated tracker the raw (un-calibrated) coverage of true hidden positions is only
  0.53–0.68. The 0.95 figures come from the ACI calibration step.

---

# Step 1 (1a+1b): "see this frame" trained with tracker-like observations — failed, line closed (2 Dec 2026)

Script `studies/step1b_see_tracker.py`.
- **Model:** "see this frame" (Phase 5d), warm-started from the 672-garment reference.
- **Training observations:** misses, jumps, and false "visible" claims on the covering layer, at TAPNext++ rates
  measured on 60 TRAINING garments (pattern):

  | Rate | Value |
  |---|---|
  | Miss | 8.8% |
  | Jump | 8.6% |
  | False claim | 20.7% |
  | Noise σ | 0.029 per axis |

  This σ is dominated by static cloth; on moving cloth the real error is ~0.18, so training under-represents noise
  on moving points.
- **Open-loop hidden err5 (test windows):** with tracker-like observations 0.161, without 0.372 (reference 0.377),
  i.e. −57% alone.
- **Inside the filter:** dev set, real TAPNext++ replay + GRF, paired with the reference model:

| Protocol | Noise | Reference | See model | Change | Wins | p |
|---|---|---|---|---|---|---|
| VR-mid | current | 0.672 | 0.677 | +0.7% | 30% | 0.002 |
| VR-mid | ×0.5 | 0.702 | 0.705 | +0.4% | 56% | 0.11 |
| VR start | current | 0.640 | 0.653 | +2.0% | 43% | 0.19 |
| VR start | ×0.5 | 0.685 | 0.675 | −1.5% | 53% | 0.32 |

**Pass rule** (written before): VR-mid ≤ 0.667 at its best noise. Outcome 0.677: **fail**. Prediction (−4% to −8%
VR-mid) was wrong. This was the second and last round of the idea (rule 2); the line is closed. As in Phase 5d, a
large open-loop gain does not survive the filter. Likely reasons:
1. The over-trusting noise model in training.
2. The post-correction plumbing (1d) moving hidden particles toward the tracker's wrong-layer claims.

Neither is tested further, under the rule.

**Side finding:** with GRF, the CURRENT process noise is better than ×0.5 on both protocols (VR-mid 0.672 vs 0.702,
VR start 0.640 vs 0.685). **Best realistic numbers (TAPNext++, patterned, sceptical filter): VR-mid 0.672, VR start
0.640.** Within 2% of the old default with the idealised simulated tracker (0.705 / 0.660 at Step 0).

---

# Step 2f: coded-print cloth in simulation — on its own it is much worse than a tracker (2 Dec 2026)

Script `studies/step2_coded.py`.
- **Print:** the garment's outside printed with unique ArUco markers (OpenCV DICT_4X4_1000; front/back panels
  different IDs; inside unprinted). 12×12 markers per panel (~2 spacings) and 8×8 (~3 spacings).
- **Decoding:** the 70 dev garments rendered at 1024 px, each stored frame decoded on its own (image + mirror).
  Particles inside a read marker are observed through the marker's homography + rendered depth.
- **Detector tuning** (thresholds, 2× upscaling) changed the count by at most 1–2 markers per frame, so the limit is
  the print on wrinkled/folded cloth, not the settings.

| | Read, visible particles (start / mid) | Wrong position (≥ 1 spacing) | Claims on covered | Re-ID, moved points | Markers read / frame |
|---|---|---|---|---|---|
| 12×12 | 33% / 20% | 1.5–2.0% | ~1% | 4–6% | 15 |
| 8×8 | 25% / 12% | 2.6–3.1% | ~1% | 3–4% | 5 |
| TAPNext++ (Step 2) | ~90% reported | — | 20% | 44% | — |

Filter, dev set, current noise (best for real-tracker input), hidden error median:

| | VR-mid | VR start |
|---|---|---|
| simulated tracker | 0.670 | 0.589 |
| **TAPNext++ + sceptical filter** | **0.672** | **0.640** |
| coded 12×12, face value / sceptical | 0.997 / 0.981 | 0.883 / 0.882 |
| coded 8×8, face value / sceptical | 1.010 / 1.010 | 0.947 / 0.912 |

- Coded cloth alone is worse than TAPNext++ by 38–50%, on 90–99% of garments (p < 10⁻¹¹).
- Truth-based coverage is high (0.89–0.97): with few observations the filter is uncertain, but honest about it.

**Prediction** (VR-mid 0.60–0.66, read rate 40–70%) **was wrong.** Markers on wrinkled, folding cloth are read rarely,
and almost never at the moment a point reappears: crumpled, tilted, partly covered. The identity information
arrives too seldom to help.

**Verdict:** coded cloth does NOT replace a tracker. Dense coverage (a tracker that is often a bit wrong) beats sparse
certainty (a code that is rarely read). The remaining coded-cloth idea is a hybrid: TAPNext++ for coverage, markers
to correct or confirm a track's identity when one is read. Not tested.

---

# Real cloth, first run: RGBench robot folds (2 Dec 2026)

**Why:** no filming is possible, and Flat'n'Fold's public link has expired (a request draft is in
`research_notes/flatnfold_data_request.md`). RGBench (AAAI 2026, CC BY 4.0, Hugging Face
`RGBench/RGBench-Cloth-Sim2Real-v1`) has real garments folded by a two-arm robot:
- coloured cloth point clouds from one RealSense D455 at ~4 fps;
- the robot's gripper poses;
- a registered garment mesh.

**Pipeline** (`studies/real/rgbench_io.py`, `build_rgbench.py`, `eval_rgbench.py`; dataset `real` in the harness):
- **Template:** RGBench mesh placed with the simulator's start pose; it lies within 0.7–0.9 cm (median) / 1.6 cm
  (p95) of the first real cloud.
- **Particles:** 225 farthest-point particles, as for VR-Folding. "Visible at start" = top surface of the mesh from
  the real camera; 90–98 particles per fold.
- **Video:** point clouds projected into the real camera as an RGB + depth video.
- **Observations:** TAPNext++ on that video, back-projected with the depth.
- **Grippers:** end-effector + arm base offset, attached when closed. At grasp they lie within 0.1–1 cm of the
  cloth, so the logged position is the fingertip.
- **Filter:** the 672-garment VR model + sceptical filter (GRF), current noise. The depth-based rules (silhouette,
  free space) are OFF: they assume a top-down camera and this one is tilted.
- **Scoring:** no hidden ground truth (one camera), so label-free checks against the baseline "hold last" (an
  unreported particle stays where it was last reported):

| Check | Meaning |
|---|---|
| Re-found | Distance between the estimate and the tracker's report when a particle is reported again after ≥ 2 frames |
| Final | Distance from every estimate to the real last cloud |
| Outside outline | Share of hidden estimates projecting outside the cloth outline (impossible) |
| In front | Share of hidden estimates > 3 cm in front of the observed surface (impossible) |

| Fold (frames) | Re-found (cm) filter / hold | Final median (cm) | Final p90 (cm) | Outside outline | In front |
|---|---|---|---|---|---|
| T-shirt 1 (49) | **5.4** / 6.1 | 1.5 / **0.7** | **7.7** / 9.8 | 24% / 23% | 12% / **4%** |
| T-shirt 2 (53) | **4.4** / 6.8 | **1.4** / 2.6 | **4.6** / 11.0 | **12%** / 22% | 22% / **5%** |
| T-shirt 3 (54) | **5.1** / 7.1 | 0.8 / **0.2** | **3.2** / 4.3 | **18%** / 32% | 16% / **4%** |
| White shirt 1 (56) | **7.3** / 11.0 | **2.2** / 6.2 | **7.4** / 18.2 | **19%** / 43% | 24% / **5%** |
| White shirt 2 (58) | **5.2** / 10.5 | **1.7** / 5.2 | **3.8** / 18.8 | **14%** / 42% | 22% / **2%** |

Particle spacing 4.4 cm (T-shirt) / 5.4 cm (shirt); 72–90% of tracked particles reported per frame.

**Prediction** (written before the run): the filter beats hold-last on reappearance by 20–40%, on the final shape,
and on both violation checks. **Outcome:**
- Reappearance: better on 5/5 folds, by 11–50% ✓.
- Final p90: better on 5/5 ✓; final median better on 3/5.
- Outside outline: better on 4/5, tied on 1 ✓.
- In front: **worse on 5/5** ✗ (12–24% vs 2–5%).

**Verdict:**
- This is the first end-to-end run on real cloth (real camera, real tracker, real robot actions), and the filter
  clearly beats the no-model baseline on the checks that track hidden motion.
- Weakness: hidden estimates often end up in front of the visible surface. The depth rules that prevent this are
  off on this tilted camera; adapting them (a virtual top-down depth image from the real cloud) is the next test.
- **Limits:** 5 folds, 4 fps, one camera, a robot (not hands), no hidden ground truth.

## Real cloth, round 2: a free-space constraint in the real (tilted) camera — closed after two rounds

Hook `ep.meta["constrain"]` in `perception/filters/enkf.py` (applied to hidden particles after each update; None
everywhere except opted-in real episodes). `RealCameraConstraint` (`perception/data/real.py`) uses the observed depth
image of the same frame:
- **(a)** a hidden estimate outside the cloth outline moves sideways, at the same depth, to the nearest cloth pixel;
- **(b)** a hidden estimate in front of the observed surface is pushed back along the camera ray to 1 cm behind it.

Pass rule (written before): reappearance better than round 1 on ≥ 4/5 folds and final p90 not worse on ≥ 4/5.
(Outline / in-front are enforced by construction, so they are no longer independent tests.)

| Fold | Re-found (cm): round 1 / (a)+(b) / (b) only | Final p90 (cm): round 1 / (a)+(b) / (b) only |
|---|---|---|
| T-shirt 1 | **5.4** / 10.8 / 11.9 | 7.7 / 4.5 / **3.6** |
| T-shirt 2 | **4.4** / 4.7 / 6.9 | 4.6 / **2.6** / 2.8 |
| T-shirt 3 | **5.1** / 8.0 / 7.0 | 3.2 / 2.7 / **2.4** |
| White shirt 1 | 7.3 / 6.0 / **5.6** | 7.4 / 3.7 / **3.5** |
| White shirt 2 | 5.2 / **4.6** / 6.2 | **3.8** / **3.8** / 3.9 |

**Both rounds fail the pass rule.**

| Variant | Reappearance better on | Final p90 better on |
|---|---|---|
| (a)+(b) | 2/5 folds | 4/5 (+1 tie) |
| (b) only | 1/5 folds | 4/5 |

**Reading:** the "behind the surface" push (b) is what hurts reappearance. The camera looks ~60° from vertical, so a
push along the camera ray moves a particle mostly sideways over the table, not down. The final shape becomes more
plausible (p90 −40%) but hidden particles drift laterally.
- Idea closed (rule 2). Round 1 stays the default for real data.
- Backlog: push along gravity / the local surface normal instead of the camera ray.

## Real cloth, all garments: 36 RGBench folds, 9 garments — the T-shirt model does not transfer (2 Dec 2026)

`studies/real/run_all.py` (round-1 settings, no depth rules), table in `studies/results/real_all.json`.
- All 36 folds register well (mesh vs first cloud 0.4–1.0 cm median).
- 34 folds have ≥ 5 reappearance events.
- Prediction (written before): filter beats hold-last on reappearance on ≥ 70% of folds; T-shirt/shirt/tops better
  than skirts/dresses.

| Garment | Folds | Reappearance: filter better on (median change) | Final p90: filter better on |
|---|---|---|---|
| white shirt | 3 | **100%** (−51%) | **100%** |
| green T-shirt | 3 | **100%** (−27%) | **100%** |
| white cake skirt | 5 | 60% (−26%) | 100% |
| blue dress | 7 | 43% (+3%) | 86% |
| khaki blazer | 3 | 33% (+49%) | 100% |
| beige hoodie | 3 | 33% (+37%) | 0% |
| brown coat | 4 | 0% (+51%) | 75% |
| grey pleat skirt | 3 | 0% (+38%) | 33% |
| grey sunwear | 3 | 0% (+146%) | 33% |
| **all** | **34** | **41%** | **74%** |

**Outcome:** prediction ✗ (41%, not ≥ 70%).
- On the garment types the motion model was trained on (T-shirt; the shirt is close), the filter wins every fold.
- On other garments it mostly loses to "stay where last seen". It predicts T-shirt motion for cloth that moves
  differently.
- The final shape is still better in 74% of folds (the filter keeps the cloth together).

**Consequence for the SDK:** one T-shirt model is not a general garment model. Next test: a model trained on
VR-Folding's Tops category, evaluated on the top-like real garments (hoodie, coat, blazer, sunwear).

## Real cloth: Tops model, and reappearance on MOVED points (2 Dec 2026)

**Tops-only motion model** (`studies/real/train_tops.py`: 613 VR-Folding Tops videos, same recipe, 22 min; val
0.421 on held-out Tops) on the 13 top-like real folds (hoodie, coat, blazer, sunwear).
- Prediction: beats the T-shirt model on reappearance on ≥ 8/13 and hold-last on ≥ 50%.
- Outcome: 5/13 and 2/13 ✗. Final p90 better than the T-shirt model on 10/13.

**Rescoring (post hoc, decided after seeing the results).** The plain reappearance check counts every point the
tracker reports again after ≥ 2 frames. Many of these are tracker drop-outs of cloth that never moved; "stay where
last seen" is trivially right there (the same free-credit effect as the static baseline in Step 2). Counting only
reappearances where the point moved ≥ 1 spacing while unreported (32–73% of events per garment;
`studies/results/real_moved_reappear.json`):

| Garment | Folds | Filter (T-shirt model) better than hold-last | Tops model better than hold-last |
|---|---|---|---|
| green T-shirt | 3 | 100% | — |
| white shirt | 3 | 100% | — |
| blue dress | 7 | 100% | — |
| white cake skirt | 4 | 100% | — |
| grey pleat skirt | 2 | 100% | — |
| grey sunwear | 3 | 100% | 100% |
| khaki blazer | 2 | 100% | 100% |
| brown coat | 3 | 67% | 100% |
| beige hoodie | 3 | 33% | 0% |
| **all** | **30** | **90%** | **73% (11 folds)** |

**Reading:**
- For cloth that really moves while hidden, the T-shirt-trained filter beats the no-model baseline on almost every
  garment. The 41% overall figure was dominated by drop-outs of static cloth, where the filter lets a still point
  drift.
- The Tops category model does not help.
- Next idea (new evidence): hold a dropped point still while its observed neighbours are still (drop-out vs
  occlusion).

## Real cloth: drop-out pseudo-observations — closed after two rounds (2 Dec 2026)

`Replay` option `dropout`: a particle reported at t−1 but not at t, whose cloth neighbours are mostly reported and
still (< 0.5 spacings), gets a pseudo-observation = its last report + the neighbours' median displacement.
- Pass rule (written before): plain reappearance better than hold-last on ≥ 70% of folds, moved ≥ 85%.
- Scored with `studies/real/compare.py`; 34 / 30 folds.

| Variant | Pseudo-observations | Plain | Moved | Final p90 / outline / in-front vs round 1 |
|---|---|---|---|---|
| round 1 filter | — | 44% | 90% | — |
| drop-out, round 1 (radius 2.5, ≥ 50% neighbours reported at t−1 and t, after scepticism) | 0.4% of particle-frames | 41% | 90% | better on 50% / 33% / 39% |
| drop-out, round 2 (radius 3, ≥ 30%, raw tracker reports) | 3.8% (sunwear fold) | 38% | 90% | better on 41% / 48% / 34% |

**Fails both rounds; idea closed (rule 2).** Holding a lost point to its neighbours' motion does not recover the
plain score. The drop-outs that cost the filter are evidently not isolated points inside a still, well-tracked patch.

---

# Step 4: where the remaining error lives — wrong-layer diagnostic on today's best setup (2 Dec 2026)

`studies/step4_layers.py`: dev set (70 garments), 672-garment model, current noise. Read-only `inspect` hook in
`perception/filters/enkf.py` gives the 48 analysis members after each update. A hidden particle is on the WRONG
LAYER when the member mean's nearest true particle is > 3 spacings away on the cloth and nearer than its own truth.

| Protocol | Tracker | Hidden error | Wrong-layer share of hidden particle-frames | Share of the hidden ERROR | Error right / wrong layer | All members on other part | Split | Some members right (≥ 10% within 1 spacing) |
|---|---|---|---|---|---|---|---|---|
| VR-mid | simulated | 0.664 | 37% | **57%** | 0.45 / 1.05 | 62% | 38% | 58% |
| VR-mid | TAPNext++ + sceptical | 0.672 | 38% | **61%** | 0.42 / 1.10 | 66% | 34% | 53% |
| VR start | simulated | 0.587 | 34% | **53%** | 0.43 / 0.99 | 58% | 42% | 69% |
| VR start | TAPNext++ + sceptical | 0.640 | 39% | **61%** | 0.43 / 1.15 | 62% | 38% | 57% |

**Prediction** (written before): wrong-layer rate 30–40% ✓, 50–65% of the error ✓, "all on other" 55–65% ✓ (58–66%).

**Decision** (plan rule, written before Phase 5):
- Wrong-layer error is 53–61% of the hidden error: the dominant problem, far above the 30% stop line.
- The members are all on the other part in 58–66% (> 50%) of wrong-layer events: **the motion model lacks
  information.** Plan action: give it information it does not have today (garment/template coordinates, i.e. which
  panel and where on the garment each particle is; the gripped vertex), and test the template surface graph for
  localisation.
- **Second reading:** in 53–69% of wrong-layer events at least 10% of members ARE essentially right but outvoted.
  A cheaper complement is to report the dominant member cluster instead of the mean.
- Right-layer error (~0.43) is close to the noise floor; nearly all room left is wrong-layer error.

## Step 4 follow-up 1: report the dominant member cluster instead of the mean (3 Dec 2026)

`studies/step4_mode.py`: real tracker (TAPNext++ + sceptical, current noise), 70 dev garments. Reporting only (the
filter is unchanged); both reports are scored on the same members in one run. Dominant cluster = mean of the members
within r of the member with most neighbours within r.

| Protocol | Mean (today) | Dominant r = 0.75 | Dominant r = 1.5 |
|---|---|---|---|
| VR-mid | 0.672 | 0.822 (+22.3%, better on 0%) | 0.739 (+9.9%, better on 1%) |
| VR start | 0.640 | 0.749 (+17.0%, better on 0%) | 0.691 (+7.9%, better on 6%) |

**Prediction** (written before): −2% to −5%. **Result: worse on every garment at both radii; fails, idea closed.**
When the members disagree, the larger group is more often the wrong one, and averaging hedges between the two
candidates, which beats committing to either. The mean is the right report.

## Step 4 follow-up 2, round 1: give the motion model flat-garment (rest) coordinates (3 Dec 2026)

`studies/step4_rest.py`: same data, recipe and validation as the 672-garment model; the only change is an extra
input per particle, its frame-0 position minus the garment centroid, scaled by 0.1 (`PFS(rest=True)`).

Open loop: validation 0.2726 vs 0.2745 (−0.7%); hidden err after 5 steps 0.3759 vs 0.3767 (−0.2%).
Predicted −3% to −10%: **the model barely uses the new input.**

| Protocol | Tracker | Rest input | Reference | Change | Better on | p |
|---|---|---|---|---|---|---|
| VR-mid | simulated | 0.657 | 0.670 | −2.0% | 63% | 0.07 |
| VR-mid | TAPNext++ + sceptical | 0.649 | 0.672 | −3.5% | 50% | 1.0 |
| VR start | simulated | 0.607 | 0.589 | +3.0% | 39% | 0.06 |
| VR start | TAPNext++ + sceptical | 0.660 | 0.640 | +3.1% | 40% | 0.04 |

**Round 1 fails** the pass rule: the median gain with the real tracker is not reliable (better on exactly half the
garments, p = 1.0) and VR start is reliably worse. The changes look like retraining noise; the open-loop numbers say the
input was mostly ignored. Checked afterwards: frame 0 IS a flat layout (spread ~5 and ~4 spacings in-plane, ~0.33
through the thickness), but a flat T-shirt lies front panel on back panel, so two particles on opposite panels have
nearly the same rest position; the one coordinate that separates them is ~0.03 after the 0.1 scale. The input
carries least information exactly where wrong-layer errors happen.

## Step 4 follow-up 2, round 2: in-plane rest coordinates + explicit layer label (3 Dec 2026)

`REST_V2=1 studies/step4_rest.py`: height replaced by clamp(3·(z − median z), −1, 1) (upper panel ≈ +1, lower ≈ −1).
Open loop: validation 0.2728 (−0.6%), hidden err5 0.3756 (−0.3%). Predicted −2% to −6%: again barely used.

| Protocol | Tracker | Round 2 | Reference | Change | Better on | p |
|---|---|---|---|---|---|---|
| VR-mid | simulated | 0.653 | 0.670 | −2.5% | 50% | 0.96 |
| VR-mid | TAPNext++ + sceptical | 0.659 | 0.672 | −2.0% | 39% | 0.29 |
| VR start | simulated | 0.588 | 0.589 | −0.2% | 54% | 0.39 |
| VR start | TAPNext++ + sceptical | 0.637 | 0.640 | −0.4% | 54% | 0.39 |

**Fails round 2; idea closed (rule 2).** Even an explicit upper/lower-panel label does not change open-loop
prediction or filter error. Reading: one-step motion of a particle is already determined by its neighbours' current
positions; knowing which panel it belongs to does not help the model place it when the observations that would
anchor it are missing. Wrong-layer errors are therefore not fixed by richer per-particle identity in the motion model.

## Step 4 option 1: tell the motion model which particle each gripper holds (3 Dec 2026)

`studies/step4_held.py`: extra input per particle and gripper, exp(−along-cloth distance to the held particle / 2),
0 when not holding. Held particle = nearest particle to the gripper when the grasp starts (training: truth; filter:
ensemble mean). Gripper-to-nearest-particle distance at grasp onset: median 0.22 spacings (well defined).
Open loop: validation 0.2754 (+0.3%), hidden err5 0.3761 (−0.2%). Predicted −3% to −8%.

| Protocol | Tracker | Held input | Reference | Change | Better on | p |
|---|---|---|---|---|---|---|
| VR-mid | simulated | 0.702 | 0.670 | +4.7% | 31% | 0.004 |
| VR-mid | TAPNext++ + sceptical | 0.699 | 0.672 | +4.0% | 27% | 0.0001 |
| VR start | simulated | 0.616 | 0.589 | +4.6% | 24% | 3e-5 |
| VR start | TAPNext++ + sceptical | 0.670 | 0.640 | +4.7% | 29% | 3e-5 |

Diagnostic (`studies/step4_held_oracle.py`, held particle chosen from the TRUE positions): VR-mid real tracker
**0.675** vs reference 0.672. Even perfect held-particle knowledge gives nothing; the filter's own choice is sometimes
wrong and that costs ~4%. **Fails; closed after one round** (the oracle shows a second round has no headroom).

### What Step 4 established (3 Dec)
Three different ways of giving the system more about WHICH part of the cloth a particle is (rest coordinates, an
upper/lower panel label, the held particle; plus dominant-cluster reporting) all fail, and open-loop prediction does
not move with any of them (±0.3%). The plan's reading "members all wrong together → the motion model lacks
information" is not supported: the model's short-term prediction is already as good as these inputs allow. The
wrong-layer error comes from long hidden stretches where nothing observed anchors a particle; the remaining lever is
the observation / constraint side (template-graph localisation that ties hidden particles to the visible cloth they
connect to), not motion-model inputs.

## Step 4 option 2: headroom check for "cloth does not stretch" tethers to visible particles (3 Dec 2026)

`studies/step4_tether.py` (read-only, real tracker, current noise, dev 70). For each hidden particle, project the
member mean onto |x_i − x_j| ≤ G_ij for every visible particle j (TRUE visible positions: an upper bound; a filter
only has noisy tracker positions). Truth satisfies the tethers (p99 violation 0.14–0.17 spacings).

| Protocol | Hidden err (mean over particle-frames) | Projected (upper bound) | Change | Wrong-layer / right-layer | Wrong-layer means violating > 0.5 |
|---|---|---|---|---|---|
| VR-mid | 0.818 | 0.782 | −4.4% | −5.0% / −3.4% | 6% |
| VR start | 0.878 | 0.813 | −7.4% | −8.9% / −5.1% | 10% |

**Prediction** (written before): violations in 30–50% of wrong-layer events; −5% to −12%. **Go rule: ≥ 6% on VR-mid
→ not met (−4.4% upper bound); not built.** Wrong-layer estimates almost always already obey the tethers: a particle
placed on the other layer of a fold is about as close to the visible cloth as its true position, so distance limits
cannot tell the layers apart (the PBD blend already enforces the near ones).

## Research follow-up: multi-model forecast ensemble (3 Dec 2026)

`studies/research_mix.py` (from the deep research program, `research_notes/DEEP_RESEARCH_REPORT.md`). Member i is
moved by model i % 3: the reference 672-garment model + the two rest-coordinate models trained today (each alone
was within noise of the reference). Real tracker (TAPNext++ + sceptical), current noise, dev 70.

| Protocol | 3-model ensemble | Reference (1 model) | Change | Better on | p |
|---|---|---|---|---|---|
| VR-mid | **0.620** | 0.672 | **−7.7%** | 67% | 0.0005 |
| VR start | **0.612** | 0.640 | **−4.4%** | 71% | 7e-7 |

**Prediction** (written before): −1% to −4%. **PASSES** the rule (≥ 3% on VR-mid, p < 0.05, VR start not worse).
Different models' systematic drift errors partly cancel in the ensemble mean, which single-model changes cannot do.
Note (verification.md): the bias formula often quoted for this is not in Hagedorn et al. 2005; the result is empirical.
Next: confirm on the 208-garment test sets; try more / more diverse members (different seeds, data orders).
