# HANDOFF: start here in a new session

Last updated: 16 Dec 2026 (SDK v0.2 section below); body from 8 Dec 2026 onward. Written so a fresh session (or the user) can continue without the chat history. When anything changes, update this file; the daily audits (`reports/AUDIT_<date>.md`) hold the day-by-day story.

## ★ 16 Dec 2026 (evening): SDK v0.2 — read this first
**The SDK now ships the best realistic pipeline, streaming, and the product pieces around it.** Uncommitted (commit when asked; main only).
- **Engine (`perception/sdk/`):**
  - preset `tshirt` = official-train hand-noise models (`models/tshirt_v2_motion.pt` = pfvr_officialN; `hidden_tshirt_v3.pt` = acc_A1offN; `hidden_tshirt_v3_wg.pt` = acc_A1offN_wg);
  - hidden model ON by default (`hidden_model="auto"`); silhouette free-space constraint (`wholegarment.SilhouetteConstraint`);
  - `whole_object=True` = live late tracks: TAPNext++ reserve query slots activated by birth rule A (`wholegarment.BirthRule`, `TAPNextTracker.activate`);
  - `tr.advance(rgb)` (tracker only, between filter frames); `tr.mesh(out)` (skinning = `geometry.Skinning`, equal to research LBS to 1e-16); welded geodesics;
  - TAPNext checkpoint memory-mapped (`load_tapnextpp`; the plain load failed on the commit limit);
  - `LEGACY_V1` restores the 8 Dec pipeline (tests/test_sdk equivalence uses it).
- **Acceptance (`studies/sdk_v2_val.py`, pre-set ≤ +3% vs research, official_val20 14 videos):** whole garment SDK 2.01 vs research 2.06 cm (−2.5%), start 2.42 vs 2.50 (−3.3%): ACCEPTED. Official test NOT reopened.
- **Speed (`studies/sdk_v2_timing.py`):** TAPNext++ ~60 ms/frame, filter step 105–130 ms → ~13–15 camera fps, filter ~3 Hz at 5:1. Not real time at 30 fps; the tracker is the bottleneck.
- **New packages (built by sub-agents, each with tests):**
  - `perception/io` (FrameSource: recording, image folder, RealSense, Orbbec; ChArUco table calibration; record; flat template / registration). tests/test_io 23/23. Cameras untested on hardware. Docs: docs/CAMERAS_AND_CALIBRATION.md.
  - `perception/tasks` (T-shirt keypoints, layer map, coverage, flatness, fold line, predicates, grasp candidates, conformal handoff monitor, task_report). tests/test_tasks 37/37. Docs: docs/TASK_OUTPUTS.md. Keypoints median 1.8 cm (hidden 5.0); keypoint 95% coverage 0.85 (under-covers); monitor false alarms match alpha but it does not beat "time into the fold".
  - `perception/export` (Rerun .rrd, MCAP/Foxglove, LeRobot features) + `perception/ros2` (Jazzy node, untested on a live graph). tests/test_export 46/46. Docs: docs/EXPORT_AND_ROS2.md.
- **CLI:** `perception doctor | calib | record | sources | track | tasks | monitor | export` (+ the old run/batch/live/compare/convert). Run configs: `perception/sdk/runconfig.py` (YAML). Testbench runs now also write `tasks.json`.
- **Docs:** `perception/sdk/README.md` rewritten (v0.2); old one in `docs/history/SDK_README_v1_2026-12-09.md`. Example: `examples/sdk_v2_quickstart.py`. pyproject 0.2.0 with extras.
- **Known gaps / next:** vision hand tracker for REAL cameras (the research one works on renders only; no hands = 6.16 cm); real-camera depth noise; tracker speed; keypoint covariance inflation (needs held-out data); VR converter W2C has det −1 (Foxglove can't draw TF for simulated recordings).

## 0. What this project is
- **Goal:** a **deformable-object manipulation (DOM) SDK.** It estimates where every point of a deformable object is, including parts hidden under folds, hands or other items, with **calibrated per-point uncertainty**. Inputs: one RGB-D camera, gripper/hand positions and a template mesh. The goal is a product, not papers.
- **Cloth (T-shirts) is only the first validated case,** because public data with hidden-point truth exists for cloth (VR-Folding). The user said: "it is not cloth perception, we are using cloths because that is the only available shit we have." Never frame the company as a cloth-perception company.
- **The core pipeline:**
  - an ensemble Kalman filter (48 members, hybrid learned + physics forecast);
  - the TAPNext++ point tracker with a "sceptical" observation gate;
  - online uncertainty calibration;
  - since 7 Dec, a **learned hidden-state model** plugged into the filter.
- **The SDK:** `perception/sdk/` (`DeformableTracker`); research scripts are in `studies/`.

## 1. Working rules the user set (also in memory)
- Frequent time estimates; plain explanations; label every metric.
- No "proxy" experiments presented as the real thing: test the real version first and validity-check simulators against real data.
- **Pre-set win rule** for any change, fixed before running: wrong layer ≤ −10%; VR-mid hidden error ≤ −3% (paired Wilcoxon p < 0.05); VR start ≤ +2%; cover95 drop ≤ 0.03.
- A held-out test is opened once per finalist; tune and select on val/dev only.
- **VR-mid on real folding garments with the real tracker (TAPNext++ + sceptical) is the headline.**
- Machine: 15 GB RAM, RTX 4050 laptop GPU. At most about 2 heavy jobs at once (long renders ran out of RAM on 7 Dec). `tools/gpu_guard.py` pauses jobs if the GPU is hot.
- Every evening write `reports/AUDIT_<YYYY-MM-DD>.md` (found / lost / improving / state).
- Commit only when the user asks; work on branch `hidden-state-model` (not `main`). Never act externally as the user. Licence emails are drafts only.

## 2. Results so far (all under the pre-set rule)

| Test | Model | Hidden error | Wrong layer | cover95 | Verdict |
|---|---|---|---|---|---|
| **test_all, 208 reserved folding garments, TAPNext++** (now SPENT) | R + resample 0.5 | 0.667 → **0.610 (−8.6%, p = 7e-5)** | 38.5% → **32.9% (−14.5%)** | 0.82 → 0.85 | **WIN** |
| dev, 70 folding garments, TAPNext++ | R + resample 0.5 | −8.1% (p = 0.009) | −14.8% | 0.83 → 0.85 | WIN |
| fresh flattening, 90 clips, simulated tracker | Rf + resample 0.5 | −22.4% | −28.3% | 0.41 → 0.62 | WIN |

**No extra gain** from any of these, each tested against its pre-set rule:
- the user's sim (C, CRf);
- reverse playback (RfRev);
- 5 camera views (Rf5);
- folding + flattening mixed (RF). Specialised models win.

**Robustness:** `tests/test_robustness.py` passes 24/24 fault runs (broken depth, tracker garbage, missing or teleporting hands, frozen camera, everything hidden) plus the capacity check. Step time is ~55–66 ms.

## 2b. ⚠ CRITICAL FINDING (8 Dec, 09:30): the hidden-state model has heavy-tail failures
The pre-set rule judged only the MEDIAN garment, so it missed this.

| Test | Median | MEAN | Garments >50% worse | Worst |
|---|---|---|---|---|
| test_all 208, mid | −8.6% | **+1.8%** | 18/208 | +270% |
| test_all 208, start | −6.8% | **+15.9%** | 33/208 | +276% |
| dev 70, start | −0.1% | **+31.1%** | 20/70 | +249% |
| test_fold2 R0, mid | −5.6% (p = 0.92) | **+10.6%** | 4/70 | +193% |

- **R0 on test_fold2:** NO WIN (start +8.2%).
- **Benchmark** (test_fold2, mean over all tracked points):
  - no model 2.66 cm, 88.2% of frames < 5 cm;
  - R0 2.99 cm, 84.5%;
  - published: EPFL 2.36 cm / 97.9%, GarmentTracking 3.88 cm / 85.8%.
- **Consequences**
  - The SDK README now says "not recommended yet".
  - The 7 Dec "WIN" claims must be read as median-only.
- **Proposed stricter rule** (awaiting the user's OK): the median rule AND mean error not worse AND at most 5% of garments more than 50% worse.
- **Priority is now fixing the tail:**
  - C1: pull only where the hypotheses agree;
  - A1: train on real tracker errors;
  - A2: veto bad reappearances.

**Diagnosis** (`studies/tail_diag.py`, log `studies/tail_diag_log.txt`). All 8 worst dev blow-ups began when the tracker had (almost) **no observed points** (obs 0, 100% hidden). With no anchor, the model proposed 2–3.5 spacing moves every frame (top probability ~0.3, i.e. unsure), and the error grew 4 → 20 cm. The plain tracker held ~4 cm.

**Fix being tested** (`studies/tail_fix.py`, log `studies/tail_fix_log.txt`)
- **Gates** in `hidden_model.make_constrain`:
  - `GATE_MIN_OBS`: skip the model on frames with fewer used observations than this;
  - `GATE_GAP`: skip points the model would move more than G spacings in one frame.
- **Tuning:** on dev, model R, grid N ∈ {10, 25} × G ∈ {inf, 1.0}. Pick the lowest median among settings that pass the tail guard on dev.
- **Test:** once on test_fold2 with R0, full rule plus the tail guard.
- **After that,** the same command re-runs `tools/acc_chain.sh` (A1 data → A1 → verdict). Note: A1's verdict should also use the chosen gates. DONE: `acc_plan.verdict` reads the "chosen" gates from `studies/results/tail_fix.json` (for every arm except R0).
- **Not yet ported to the SDK** (`perception/models/hidden_state.py`); do that if it wins.

**Tail-fix status (stopped by the user, 8 Dec ~10:00):** 6 of 8 dev runs saved in `studies/results/tail_fix.json`. All six pass the tail guard. Before the fix, dev was: mid median −8.1% / mean +0.9%; start median −0.1% / mean +31.1%, with 20/70 garments more than 50% worse.

| dev setting | median | MEAN | >50% worse | worst | wrong layer (none: mid 38.3%, start 38.8%) |
|---|---|---|---|---|---|
| N10_G1.0_vr_mid | -10.1% | -8.5% | 0% | +12% | 33.5% |
| N10_G1.0_vr_start | -15.7% | -13.5% | 0% | +26% | 32.2% |
| N10_Ginf_vr_mid | -10.4% | -8.3% | 0% | +22% | 33.6% |
| N10_Ginf_vr_start | -15.1% | -12.4% | 0% | +41% | 32.4% |
| N25_Ginf_vr_mid | -8.7% | -5.3% | 0% | +9% | 35.6% |
| N25_Ginf_vr_start | -14.0% | -11.9% | 0% | +45% | 33.7% |

**Tail-fix RESULT (8 Dec, 12:05)**
- **Dev:** all 4 gate settings pass the tail guard. **Chosen: min_obs 10, gap 1.0.**
- **One-shot test on test_fold2** (R0 + resample 0.5 + gates, TAPNext++ + sceptical):

| | Mid | Start |
|---|---|---|
| Median | −8.2% (p = 3e-4) | −5.3% (p = 7e-7) |
| MEAN | −4.7% | −8.4% |
| Garments >50% worse | 0% | 0% |
| Worst garment | +36% | +35% |
| Wrong layer | **−8.3%** (bar −10%) | −14.3% |
| cover95 | +0.03 | +0.05 |
| All-point mean | 2.60 cm (none 2.66) | 2.14 cm (none 2.26) |
| Frames < 5 cm | 88.5% (none 88.2%) | 93.3% (none 91.7%) |

- **Verdict: NO WIN** (median rule fails only on mid wrong layer, −8.3% vs −10%; the tail guard PASSES).
- **Meaning:** the blow-ups are fixed and every accuracy measure improves significantly, but it is not a formal win.
- **SDK:** the gates are NOT yet ported to `perception/models/hidden_state.py`. The README still says "not recommended".
- **The A1 chain resumed after this** (`tools/acc_chain.sh`); A1's verdict uses the same gates.

**Remaining:**
- N25_G1.0 (2 runs), then the automatic choice, then the one-shot test of R0 on test_fold2 (~45 min in total);
- then the A1 chain: A1 tracker outputs 72/600 done, then train A1, then the A1 verdict (~6.5 h).

**Resume commands:** `python -I studies/tail_fix.py` (skips saved runs), then `bash tools/acc_chain.sh`.

**A1 RESULT (8 Dec, 16:09): WIN.** Strict rule plus tail guard, test_fold2, TAPNext++ + sceptical, A1 + resample 0.25 + gates (min_obs 10, gap 1.0).

| | Mid | Start |
|---|---|---|
| Median | −8.1% (p = 1.4e-7) | −11.0% |
| Wrong layer | −10.2% (bar −10%, a thin pass) | |
| MEAN | −5.8% | −9.7% |
| Garments >50% worse | 0 | 0 |
| cover95 | better | better |
| All-point mean (benchmark) | 2.57 cm | 2.09 cm |
| Frames < 5 cm | 88.1% | 93.3% |

- **vs R0 (no gates):** mid −2.7% (p = 3e-4).
- **vs R0 + gates:** mid +0.1% (n.s.), start −6.1% (p = 0.04). Most of the gain is the gates; A1 adds a little, mainly at clip start.
- **Model file:** `experiments/results/acc_A1.pt`.

**SDK updated (8 Dec, 16:35; committed 090657f on hidden-state-model, not pushed).**
- `hidden_model="tshirt"` now uses `perception/sdk/models/hidden_tshirt_v2.pt` (= `acc_A1.pt`). Defaults: pull 0.25, resample, `hidden_min_obs=10`, `hidden_gap=1.0`; still OFF by default.
- Gates are in `perception/models/hidden_state.py`. The README has been updated: the v2 evidence plus the tail guard; the licence warning is unchanged.
- **Tests all PASS** (log `studies/tests_2026-12-08_log.txt`):
  - hidden-state (packaged = research, incl. gates, diff 0.0);
  - SDK equivalence;
  - robustness 24/24 + capacity;
  - testbench;
  - acceptance 9/9.

**9 Dec, IMPORTANT, leak found and fixed by a clean re-test.**
- **The leak:** the motion model `pfvr_p5_train_tshirt_nodev.pt` (672 garments) was trained on ALL 70 test_fold2 garments. The test_fold2 numbers are therefore not fully held out, and their benchmark is withdrawn.
- **Clean re-test** (`studies/ens_combo.py test`; test_all 208, unseen by every model): v2 + gates vs none.
  - VR-mid **−10.0%** (p = 2e-27, better on 86%); start **−17.5%** (p = 2e-33, 95%).
  - Wrong layer **−13.0% / −18.5%**; mean −9.6% / −14.4%; 1/208 garments > 50% worse; cover95 better.
  - **WIN.**
- **Clean benchmark:** 2.53 / 2.21 cm all-point mean; < 5 cm 88.2% / 91.2%. The README is updated.
- **Clean splits now:** dev 70 and test_all 208 are clean for the motion model; test_all has been used twice (v1 on 7 Dec, v2 on 9 Dec). **New honest test data is needed for any future final claim.**

**Also 9 Dec:**
- **v2 + 3-model ensemble:** dev −1.6% / −3.3%, misses the −3% bar → not adopted.
- **Licence-clean data:**
  - Style3D garments downloaded to `data_dl/style3d/` (BSD-3); usd-core installed;
  - `experiments/style3d_mesh.py` (decimated to ~5.6k vertices, one sewn piece);
  - `garment_sim.load_rest("style3d:Female_T_Shirt")` works; smoke OK (no NaN, stretch median 1.007);
  - **BUT the crumple sim failed its realism check on 6 Dec** (sim wrong layer 52% vs real 29%). A licence-clean generator needs a sim that passes a real-cloth check first, ~2–3 days.

**Next (awaiting the user's go):**
1. (DONE) Port A1 + gates into the SDK (`perception/models/hidden_state.py` gates; weights; README; tests).
2. **A2 DONE, NOT ADOPTED (8 Dec 19:51): `studies/a2_veto.py`, `studies/results/a2_veto.json`, log `studies/a2_veto_log.txt`.**
   - **Diag (dev 70):** only 4.2% (mid) / 3.6% (start) of reappearance claims are bad (> 1.5 spacings). The model separates them well (median distance to the nearest hypothesis 1.11 vs 0.27 spacings).
   - **Tune:** the pre-set pick was T = 0.5 (it vetoes 93% of bad claims but also 28% of good ones).
     - model-only: median +10% / +8%, wrong layer +6% / +10%, both WORSE;
     - with the ensemble check: +7% / +5%, wrong layer +5% / +5%, WORSE.
   - **Stopped on dev; test_fold2 NOT opened for A2.**
   - **Lesson:** bad reappearances are not what drives wrong layer. Wrong layer comes from hidden points drifting while unseen.
   - **Code kept:** the enkf `veto` hook (a no-op when absent; `tests.test_sdk` PASS after it); `VETO_*` in `hidden_model`.
3. **C1 DONE, NOT ADOPTED by the pre-set rule (8 Dec 20:07): `studies/c1_confidence.py`, `studies/results/c1_confidence.json`, log `studies/c1_confidence_log.txt`.**
   - **Setup:** dev 70, hidden point-frames. Fit on half the garments, score on the other half.
   - **Sharpness:** adding the model's hypothesis spread (Ce + 4·Ch) gives about 10% tighter 95% regions than the ensemble alone (EH vs E). Duration-shaped: only 4–5% tighter (EHD vs ED; the bar was 5%).
   - **AUROC (bad-point ranking):**
     - EH vs E: +0.016 mid (needed +0.02), +0.029 start;
     - EHD vs ED: +0.020 / +0.032.
   - **Verdict:** near misses on 2 of 3 bars → NOT adopted. The best a = 4 sat at the grid edge, but half B has now been seen, so a larger-a retry needs fresh data.
   - **Flag finding (information only):** hypothesis spread ranks bad points (error > 1.5 spacings) with AUROC 0.82 / 0.83, against 0.76 / 0.74 for the ensemble spread. It is a useful per-point "layer-ambiguity" score.
   - **Confirmed:** duration shaping (as in the SDK) flattens coverage across hidden duration (0.95–0.98 in every quartile, against 0.88–1.00 without).
   - **Shipped as information:** `out.ambiguity` (m, per predicted point; NaN on observed points and on gated frames). Code: `HiddenStateConstraint.ambiguity`. Tests PASS (hidden-state, SDK, robustness).
4. **C4 DONE: NO CHANGE (8 Dec 20:19).** `CAL_HIDDEN_MODEL=tshirt python -I studies/sdk_calib_tau.py simlog|collect|analyse`; results `studies/results/sdk_calib_tau_hm.json`, log `studies/c4_calib_log.txt`.
   - **Current claims defaults, model ON, simulated truth coverage:** 0.98 / 0.97 whole run on the two scoring halves. Slightly too WIDE (conservative), not overconfident. Strictly it fails the [0.90, 0.98] band in a few cells.
   - **Retuned:** fails too. It has a lower objective on only one of the two scoring halves (0.030 vs 0.036; 0.033 vs 0.016), so it is not adopted under the pre-set rule.
   - **Real folds (honesty, no truth):** current median 0.90, against 0.87 retuned.
   - **Decision:** keep the current calibration with the model on.
5. **Motion ceiling test DONE (8 Dec 22:23): `studies/ceiling_motion.py`, `studies/results/ceiling_motion.json`, log `studies/ceiling_motion_log.txt`.**
   - **Setup:** dev 70, real tracker. The learned transition is replaced by the TRUE displacement; everything else unchanged.

     | Arm | Median hidden vs base, mid / start | Wrong layer |
     |---|---|---|
     | base (A1 + gates) | — | 33.5% / 31.8% |
     | P0 (perfect motion) | **−36% / −36%** | **20.2% / 20.5%** |
     | P1 (perfect + noise 0.1) | −35% / −32% | 21% / 22% |
     | P0M (perfect motion + hidden model) | −30% / −30% (the model slightly HURTS when motion is perfect) | — |
     | none (no model, learned motion) | +15% / +16% | — |

   - **Reading (pre-set):** ceiling ≥ 25% → **a better motion model is worth pursuing.** A very good but imperfect model (noise 0.1) keeps almost all of it.
   - **Wrong-layer floor:** even with perfect motion it stays ~20%; that remainder is observations, tracker claims and the start state.
   - **Ceiling breakdown + research DONE (9 Dec 00:07): see `reports/Motion model decision 2026-12-09.md`.**
     - **EARLY / LATE motion oracles:** 34% / 41% of the ceiling.
     - **RIGID (6 numbers):** 41%. **LAP6 (18 numbers):** 79%. Both are state-correction oracles.
     - **LAP6V (fitted on visible cloth): +24% / +38% WORSE.** The global low-mode correction from visible cloth is ruled out.
     - **No published model is better on buried cloth.**
     - **Decision: keep + augment.**
     - **Non-crossing constraint RULED OUT (9 Dec):** even with true sides it is worse on 8/8 garments (+3.5% / +12.7%). See decision doc §5 and `studies/noncross.py`.
     - **Learned low-dimensional corrector STOPPED (9 Dec 08:08):** go-check R² 0.12 / 0.07 (needed 0.30). Motion-model round closed; see decision doc §6–7. Accuracy now needs new information: real camera, licence-clean data, task-level outputs.
     - (old) **Next builds:**
       1. non-crossing constraint (~1 day);
       2. learned low-dimensional corrector (~1–2 days);
       3. learned-target-then-physics;
       4. licence-clean data (Style3D T-shirt in Newton, BSD).

## 3. Code map (what lives where)
- `perception/models/hidden_state.py`: the network (K = 4 whole-garment hypotheses + probabilities), `features()`, and `HiddenStateConstraint`, the enkf "constrain" hook. Modes:
  - **resample (default):** each member draws a hypothesis by probability and moves halfway toward it, keeping its own deviation;
  - shift;
  - pull (collapses the ensemble; reference only).
- `perception/sdk/tracker.py`: `DeformableTracker(..., hidden_model=None | "tshirt" | path, hidden_pull=0.25, hidden_mode="resample", hidden_min_obs=10, hidden_gap=1.0)`. **Off by default.** Weights: `perception/sdk/models/hidden_tshirt_v2.pt` (= `experiments/results/acc_A1.pt`; v1 = `hidden_R.pt` kept).
- `studies/hidden_model.py`: research version (training, `tracker_run`, `PLUG_MODE` global). Used by every study script.
- `studies/flat_model.py`: flattening arms and the plug-in tuning (`tune_plugin`).
- `studies/fold_verdict.py`: dev headline test.
- `studies/final_test.py`: test_all one-shot.
- `studies/combo_model.py`: RF.
- `studies/flat_verdict2.py`: fresh flattening test.
- `studies/acc_plan.py`: **the current plan** (R0 / A1 training, test_fold2 verdict).
- `studies/make_test2_split.py`: builds test_fold2.
- **Simulation:** `studies/garment_sim.py` (Newton VBD with sewn seams via `experiments/mesh_weld.py`), `studies/crumple_sim.py`, `studies/sim_validate.py`.
- **Tracker outputs:**
  - `studies/step2_render.py` + `studies/step2_trackers.py` render VR-Folding clips and run TAPNext++; outputs go to `studies/results/step2/` (git-ignored, regenerable).
  - Set `STEP2_SPLIT=<split>` and `STEP2_TEXTURES=pattern`, then `run tapnextpp <n>` and `obs`.
- **Tests:**
  - `tests/test_sdk.py` (SDK = research pipeline);
  - `tests/test_hidden_state.py`;
  - `tests/test_robustness.py`;
  - `tests/test_testbench.py`;
  - `tests/acceptance.py` (run with `python -m tests.X`, not `-I`).
- **Tools:**
  - `tools/gpu_guard.py` (temperature / RAM guard);
  - `tools/render_views.py` (5-camera GIF of an episode);
  - `tools/a1_tracks.sh` (A1 tracker chain).

## 4. Data splits (folding T-shirts, VR-Folding, `experiments/vr/*.npz`, git-ignored)

| Split | Videos | Status |
|---|---|---|
| `train_tshirt_big_nodev` | 672 | R was trained on this |
| `val` | 20 | tuning (no TAPNext replays) |
| `dev` | 70 | headline benchmark, **used many times** |
| `test_all` (= test 20 + test_extra 188) | 208 | **SPENT** on 7 Dec (one-shot WIN) |
| **`test_fold2`** | 70 garments | **NEW (8 Dec), untouched.** Taken out of the 672 |
| **`train_nodev_v2`** | 602 | the 672 minus test_fold2. **All new models train on this** |
| `train_a1_subset` | 300 of train_nodev_v2 | gets real TAPNext++ outputs for A1 |

**Flattening** (`flat_*`): train 313 / val 102 / test 89 (seen) / test2 90 (seen). About 212 more test-garment clips can be downloaded (`experiments/vrf_fetch_test2.py`).

All 970 folding T-shirt clips in VR-Folding are already in use; there is no more folding data.

> **13 Dec:** NEDO assessed and tested (`reports/NEDO assessment 2026-12-13.md` §13).
> - **E0 FAIL:** VBD physics is 5x worse than ParticleFormer as a forecast; VR-Folding/Obi layers sit ~2 cm apart. Stopped at 9/70 garments by the user.
> - **E1:** NEDO runs (triton-windows in the scratchpad, not .venv) and is 4-5x faster than our VBD.
> - **E2:** physics completion +15% worse than skinning; skinning adopted. **Official whole-garment number: 2.81 cm / A3 64.2% / A5 87.6%** (EPFL 2.36 cm).
> - **Whole-garment go-check GO** (`studies/wg_check.py`, val20, simulated tracker for late particles): whole surface 2.50 -> 1.77 cm (−29.5%) in the pessimistic variant. Next: the real build (TAPNext++ queries for late particles).
> - **Whole-garment build (true-pixel queries):** val20 real tracker 2.50 -> 1.73 cm (−30.6%). Chain finished 14 Dec 08:18. Retrained model `acc_A1offN_wg.pt` chosen on val (1.52 cm, −11.5% vs current model). **Official test, opened once: whole garment 1.78 cm / A3 87.1% / A5 98.0%; start-tracked points 1.73 cm** (was 2.81 / 2.35; EPFL 2.36). Upper bound: late queries use the true first-appearance pixel. The official test set is now used for this arm.
> - **Realistic version (filter-placed late queries, no true pixels; `studies/wg_fp.py`, `studies/wgfp_chain.sh`, report §13.8):** val 2.50 -> 2.06 cm (−18%, GO, rule A). **Official test, opened once: 2.32 cm whole garment** (−19.5% vs 2.81); start-visible points mean 2.08 cm but A3 ~76% vs EPFL 84.7%: mixed vs EPFL, not a win. Lever: birth quality (19% good).
> - **Learned birth detector (15 Dec, `studies/wg_birth.py`, report §13.9):** val AUC 0.905, cleaner births, but val whole 2.09 vs rule A 2.06 (+0.6%, p 0.76): NOT adopted, test not opened. Official realistic number stays 2.32 cm. Query snapping (§13.10): val 2.02 vs 2.06 (−1.7%, p 0.042), below the 3% bar: not adopted, test not opened. Oracle ablation DONE (16 Dec, report §13.11): true query PIXEL alone recovers 78% of the rule-A -> bound gap (val 2.06 -> 1.64 cm); timing 2%, which-particles 4%, both 7%. Then re-labelling (no gain, §13.12) and the surface-only update (val 2.08, not adopted, §13.13). ROUND CLOSED 16 Dec: official realistic number 2.32 cm whole garment / start-visible 2.18 / 77.0% / 94.6% (EPFL 2.36 / 84.7 / 97.9). Summary: `reports/Whole-garment tracking 2026-12-16.md`. Next lever needs garment-surface identity (pattern or markers) or a better whole-garment estimate.
> - **16 Dec Beat-EPFL round (`reports/Beat EPFL plan 2026-12-16.md`):** official frame rule = grip intervals; official test re-scored 2.11 / 81.1 / 96.2 vs EPFL 2.36 / 84.7 / 97.9. Cheap filter levers (gate, median, hypothesis persistence), the depth-only garment-coordinate net (`studies/gcoord_*.py`, NO-GO), the owner check (tie) and the fold-outcome render-and-compare (`studies/fold_check.py`, NO-GO, depth choice +24% worse) all failed. Conclusion: single-view tail is not recoverable with the tested methods; recommended next is real-camera depth. Also: the §13.11 true-pixel oracle leaked hidden positions, so its 78% is not attainable by identification.
> - Scripts: `studies/e0_physics_forecast.py`, `studies/e2_completion.py`, `studies/wg_check.py`, `studies/wg_tracks.py`, `studies/wg_train.py`. Uncommitted.

## 5. Current plan (user-approved order, 8 Dec): improve accuracy and confidence

> **10 Dec status (read first).**
> - **Audit:** `reports/AUDIT official benchmark 2026-12-10.md`. No leaks. The official 2.21 cm uses GT grasp points + start-visible points + ideal depth; no hands = 6.16 cm.
> - **With estimated hands + hand-noise-trained models** (`acc_A1offN.pt`, `pfvr_officialN.pt`): official start **2.35 cm**, which ties EPFL's 2.36 cm on mean error. EPFL leads on A3 / A5.
> - **Plain camera:** 3.13 / 3.67 cm (test_all).
> - **Technical record:** `docs/WINNING_MODEL_TECHNICAL_DOCUMENTATION.md`.
> - **Next:** the real-world plan (`reports/Real-world plan - test then fine-tune 2026-12-10.md`) — stage A phone + marker shirt, then the stereo rig — and the camera software.

> **DONE 9 Dec 15:53, official head-to-head:** +model 2.21 cm (start) / 2.36 cm (mid), A5 92.7 / 91.6%; no model 2.55 / 2.57; model −12.8% / −9.5% (p < 1e-12). EPFL 2024 2.36 cm / 97.9%, GarmentTracking 3.88 / 85.8%. Full table: `reports/AUDIT_2026-12-09.md` section 5.
> **Task #3, the official-split head-to-head (user-approved):**
> - **Official split reproduced exactly:** `experiments/vrf_official_split.py`, 989 instances / 66,830 samples. Our old splits shared 61 of the 98 official test garments with the motion model's training set.
> - **Data files:** `experiments/vrf_official_data.py` builds `official_train` (781 videos / 779 garments), `official_val20` (20 videos, model selection) and `official_test` (95 / 98 garments).
> - **Replays:** TAPNext++ replays exist for all 95 test videos.
> - **DONE:** motion model on official train only → `experiments/results/pfvr_official.pt` (42 min).
> - **TODO** (both runs were stopped twice for low memory, so free RAM first):
>   - `python -I studies/official_bench.py a1` (~1 h, checkpoints every 4,000 steps);
>   - then `run` (~1 h; prints the table with their metric: moving frames, mean cm, A3 / A5).
>   - Or just run `sh studies/official_bench_chain2.sh`, optionally with DEADLINE_AT=HH:MM.
> - **Settings were fixed beforehand:** shipped resample 0.25, gates 10 / 1.0, TAPNext++ + sceptical.
> - **Caveats to state with the result:** 225 tracked points vs their ~6,000; 1 camera vs 4; scalar settings were tuned on dev, which includes 10 official-test garments (no learned weights saw them).
Details: `reports/Plan 2026-12-08 - accuracy and confidence.md`. Baseline numbers: section 2.

1. **New untouched test set.** DONE (split).
   - Running: TAPNext++ outputs for test_fold2 (log `studies/test_fold2_tracks_log.txt`).
   - Running: retrain baseline **R0** on train_nodev_v2 (`python -I studies/acc_plan.py train R0`, log `studies/acc_plan_log.txt`).
   - Then `python -I studies/acc_plan.py verdict R0` gives R0 vs no model on test_fold2. That is the reference for everything below.
2. **A1: train on the real tracker's mistakes.**
   - **Why:** the model gains −22% with the simulated tracker but only −8% with real TAPNext++. TAPNext++ reports 15–34% of hidden points as "visible" and re-identifies only 30–60% of reappearing points correctly. The model never saw such errors in training.
   - **Design (fixed before training):** for the 300 garments in `train_a1_subset`, model INPUTS come from TAPNext++'s claims (position where it claims visible; last claimed position and age), TARGETS are truth, and the loss weights use TRUE visibility. Each batch is half tracker-claim samples and half standard samples (all 602). Code: `acc_plan.sample_replay` / `a1_batch` / `train_a1`. A dry run on dev passed.
   - Tracker outputs for the 300 garments run automatically after test_fold2's (`tools/a1_tracks.sh`, log `studies/a1_tracks_log.txt`), ~5.5 h.
   - **Then:** `python -I studies/acc_plan.py train A1`, then `verdict A1`. A1 is "better" only if it WINS vs no model AND beats R0 on test_fold2 VR-mid (paired p < 0.05).
3. **C1 + C4: confidence** (not written yet).
   - **C1:** per-point uncertainty and a "may be on the other layer" probability from disagreement between the model's 4 hypotheses; report it in the SDK output.
   - **C4:** re-tune the online calibration (`perception/sdk/tracker.py` CAL, target) toward truth cover95 = 0.95 with the model on.
   - Tune on val/dev, test once on test_fold2.
2b. **Published-metric benchmark (added 8 Dec, runs alongside A1).**
   - **Metrics:** VR-Folding-style. Mean error over ALL tracked points (cm), plus % of frames under 3 cm and under 5 cm, plus hidden-only error.
   - **How:** recorded per frame in the same test_fold2 runs as the R0 / A1 verdicts, so test_fold2 is not opened extra times. Code: `hidden_model.BENCH` (filled by `tracker_run`'s inspect hook) and `acc_plan.summ`.
   - **Table:** `python -I studies/acc_plan.py bench` prints ours next to GarmentTracking (3.88 cm, 85.8% < 5 cm) and EPFL 2024 (2.36 cm, 97.9% < 5 cm).
   - **Caveats:** our split, not theirs; one camera + real tracker vs multi-view point clouds; 225 points, no Chamfer.
   - A smoke test on 2 val garments (no model, simulated tracker) gave 2.91 cm, 84.7% < 5 cm. Plumbing check only.
4. **A2: the model vetoes bad reappearances** (not written yet). When the tracker claims a hidden point reappeared, check the claim against the model's hypotheses and reject implausible ones in the sceptical gate (`perception/filters/observe.py`). Targets wrong re-identification, the main source of wrong-layer errors.
5. **Other ideas** in reserve (`reports/AUDIT_2026-12-07.md` and the 8 Dec brainstorm):
   - A3: give the model memory of recent frames;
   - A4: mirror/rotate augmentation;
   - A5: bigger model;
   - A6: per-point pull by hidden age;
   - C3: two-place answers for ambiguous points.

## 6. Open issues and risks
- **LICENCE (blocks any sale):** VR-Folding (MIT on Hugging Face) takes its garments from CLOTH3D, which the ChaLearn challenge terms call non-commercial. **Both shipped SDK models** (`tshirt_v1.pt` motion model, `hidden_tshirt_v1.pt`) are treated as research-only. Draft emails for the USER to send: `reports/Licence request drafts 2026-12-08.md`. The fallback is retraining on commercially licensed garments plus own recordings. Noted in the SDK README.
- **Untracked / uncommitted** (commit only when asked):
  - `tests/test_robustness.py`, `tools/gpu_guard.py`, `tools/a1_tracks.sh`, `tools/render_views.py`;
  - `studies/make_test2_split.py`, `studies/acc_plan.py`;
  - the 8 Dec plan, this handoff, the licence drafts.
  - Earlier untracked study files from 1–5 Dec also exist and were never asked to be committed.
- **Live camera path in the SDK is stubbed** (replay works); it is needed for a real demo.
- **Business:** `reports/Deformable object SDK market study.md`. In short:
  - garments first, cables second;
  - sell an evaluation tool first;
  - not VC-ready yet;
  - next real step is a ~$150–400 depth camera plus hand-folding recordings.

## 7. How to check what is running / resume after a crash
- **The whole remaining plan runs as ONE sequential chain:** `bash tools/acc_chain.sh` (R0 verdict → A1 tracker outputs → train A1 → verdict A1 → benchmark table).
  - Re-run it after any interruption; every step resumes or skips if done.
  - Heavy jobs must NOT run in parallel: on 8 Dec a render plus a tracker run exhausted the 15 GB RAM.
- **Running processes** (PowerShell):
  `Get-CimInstance Win32_Process -Filter "name='python.exe'" | % { $_.ProcessId, $_.CommandLine }`
- **Progress:**
  - `grep -c "tapnextpp Tshirt" studies/test_fold2_tracks_log.txt` (target 140 runs);
  - `studies/a1_tracks_log.txt` (target 600 runs);
  - `studies/acc_plan_log.txt` (training checkpoints every 4,000 steps).
- **Everything resumes:** tracker runs per garment and protocol (skips finished ones); training from `.ckpt` every 4,000 steps; verdict results per key in `studies/results/acc_plan.json`. Just re-run the same command.
- **Resume commands:** `reports/Plan 2026-12-08 - accuracy and confidence.md`.
