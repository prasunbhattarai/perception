# Pick-up and reverse: learning hidden cloth state from simulation

Owner of the idea: the user (5 Dec 2026). This document states the idea as proposed, what was tested so far and what that does and does not show, and a build plan for the version that was not tested.

## 1. The idea

1. Scatter garments (T-shirts, hoodies, more) randomly in a simulator.
2. Pick a garment up at a grab point until a stop point. Then play the same clip **in reverse**, like sliding a video left and right. The reversed clip is the "put down".
3. Do this for **many grab points**, **many camera angles** and **many garments**.
4. Record every point (visible and hidden) at every frame.
5. Train on this data, so the system learns how the hidden parts of the cloth sit, given what the camera sees.

Why it should help: the real tracker loses hidden cloth mostly by putting it on the **wrong layer** (about 38% of hidden points on real VR garments). Simulation gives perfect ground truth for every hidden point from every angle. That is exactly the supervision real data cannot provide.

## 2. What was tested (5 Dec), and why it does not settle the idea

| Test | Setup | Result |
|---|---|---|
| Stage 0 | Where does real-garment error come from? | Carrying adds ~50% of hidden error; wrong-layer cases start mostly while carrying or lowering |
| Stage 1 | Is the right layer predictable from what's visible? | **Yes, partly**: 30.4% of the uncertainty is predictable (CI 24.9–35.9%) |
| 2a | Is the grabbed point the problem? | No: the tracker's guesses include the right point in 77–86% of grasps |
| rev1 | Is the reversed clip the same as a real put-down? | No: 1–2.3 spacings off; 68% new folds when the cloth is moved while lifted |
| rev2 B / C | Motion model + 2,000 sim pick-up (and reversed) clips | No win on real garments (VR-mid +4.1% / +2.6% worse) |
| Stage 2 S1 | Motion model that outputs a spread of guesses | No win (wrong layer −1.1% at best; −10% needed) |
| Stage 2 S2 | S1 + sim clips | Running; result ~18:00 |

**What the tests did NOT test**
- **Garments.** The simulator (`experiments/cloth_sim.py`) is a flat 15×15 square sheet. In it only 1–5% of hidden points end up on the wrong layer, against 30–48% on real garments. So the hard case was barely in the data.
- **Learning hidden state.** The simulated data trained the **motion model**, which only predicts next-frame movement. No model was trained to infer hidden state from what's visible.
- **Camera angles.** The motion model has no camera input, so multi-view data was never used for training.

**Conclusion:** the idea as proposed (garments + angles + a model that learns hidden state) is **untested**.

## 3. How to build it properly

### 3.1 Simulator (the main cost)
- It needs real garment meshes with layers: T-shirt front and back, sleeves, hood. Options:
  - Blender cloth or ClothSim / PyFlex / ARCSim with self-collision;
  - Isaac Sim / Genesis (GPU);
  - existing garment-sim datasets (ClothesNet, GarmentLab, Cloth3D meshes).
- **Check before scaling:** measure the wrong-layer rate in the sim with the existing tracker. It should land near real VR (30–48%). If it stays near 1–5%, the sim is too easy and the data won't transfer.

### 3.2 Data recording
- Random garment, random rest state (drop / fold / crumple), random grab point, lift to a random stop height, optional move, then reverse playback.
- **Also record a real put-down along the same path** (rev1 showed the two differ). Train on both, label which is which, and measure which helps.
- Per frame, record:
  - all mesh vertex positions (ground truth);
  - for each of N cameras (e.g. top view + 4–8 tilted views): depth image and per-vertex visibility;
  - grab point and hand position.
- Randomise material (stiffness, friction, thickness), lighting/noise on depth, and camera pose.

### 3.3 Model: hidden-state estimator (not a motion model)
- **Input:** visible points (positions, from 1+ cameras) over the last k frames, plus the hand/grab point.
- **Output:** the full garment, including hidden vertices. Ideally several plausible configurations, since stage 1 showed only ~30% of the layer uncertainty is predictable; the rest needs alternatives.
- Architectures to consider: point-cloud transformer / graph network over the mesh; GarmentNets-style canonical-space completion; diffusion over vertex positions for multiple hypotheses.

### 3.4 Plugging into the tracker
- Use the estimator's output as a **shape prior / measurement for hidden points** in the EnKF, not as the motion model.
- Or re-seed ensemble members from its multiple hypotheses when points go hidden.

### 3.5 Evaluation (same yardstick as everything else)
- Dev set: 70 VR-Folding garments, protocols VR-mid and VR start.
- Metrics:
  - median hidden error (spacings);
  - wrong-layer rate (estimate nearer to a true point more than 3 geodesic spacings away than to its own truth);
  - truth-based 95% coverage.
- Pass rule used so far: wrong layer ≤ −10% **and** VR-mid hidden error ≤ −3% (p < 0.05); VR start no more than 2% worse; coverage drops no more than 0.03.
- Also report the estimator alone on held-out sim garments, and on VR without the tracker.

## 4. Reusable pieces in this repo

| What | Where |
|---|---|
| Square-sheet simulator (PBD) | `experiments/cloth_sim.py` |
| Multi-view visibility and reverse-vs-put-down check | `studies/rev1_reversibility.py` |
| Predictability of hidden state | `studies/stage1_spread.py` |
| Wrong-layer metric (inspect hook) | `studies/stage2_spread.py` `evaluate()` |
| Tracker harness and configs | `perception/harness/runner.py`, `studies/step4_layers.py` |
| Real garment data (VR-Folding) | `experiments/vr/`, `perception/data/vr.py` |
| Earlier plan and full results | `reports/Sim pick-place for hidden cloth - plan.md` |

## 5. Progress (5 Dec 2026)

- **Simulator built:** `studies/garment_sim.py`.
  - Newton VBD with self-contact, on real VR-Folding T-shirt meshes (6–7k vertices); about 60 s per episode on an RTX 4050.
  - Writes the raw VR-Folding format, so it uses the same converter and tracker as the real data.
  - A floor clamp stops points sinking through the table; a grasp is a pinch about 3 cm across.
- **Reverse vs real put-down** (smoke test, one shirt): final states 16.5 cm apart on average. The real put-down piles up; the reverse returns flat.
- **Validity check:** reference tracker = simulated-tracker setup, model A. Pass = simulated wrong-layer rate 0.5–1.5× real. Each round used 16 fresh, non-dev T-shirts.

| Round | Handling | Wrong layer, VR-mid (real 37%) | Wrong layer, VR start (real 34%) | Hidden error, mid / start (real 0.66 / 0.59) | Verdict |
|---|---|---|---|---|---|
| 1 | one hand, random top grasp, lift 20–45 cm, short rests | 41.7% | 52.1% | 1.15 / 1.47 | FAIL |
| 2 | + longer rests (hand on cloth 53%, real 50%) | 39.4% | 52.3% | 1.01 / 1.22 | FAIL |
| 3 | two hands 70%, edge grasps 65%, lift 10–30 cm (measured from real dev) | **36.7%** | **41.3%** | 0.70 / 0.94 | **PASS** |

- **Remaining gaps:**
  - The VR-start hidden error is 1.6× real.
  - Real folding ends with fewer points visible (17% in the last quarter, sim 29%): real folds stack more layers by the end.
  - Three calibration rounds slightly tune the simulator to the check (each round used fresh garments).
- **Next:**
  1. 400 training episodes (seed 10, running);
  2. multi-view visibility and reversed clips derived from the raw meshes;
  3. the hidden-state model;
  4. plug it into the tracker;
  5. dev-70 test with the pre-set rule.

### 5.1 Gap between the idea and the current data (noted by the user, 6 Dec)

The data being generated now is **not** the data the user had in mind.

| | User's intended data | Current run (seed 10, 400 episodes) |
|---|---|---|
| Start state | fully crumpled cloth on the ground | VR-Folding garment states (mostly flat / mid-fold) |
| Lift | the **entire** garment off the ground and hanging in the air, so all of it is seen; no part on the table | partial lift 10–30 cm, edge grasps, often two hands; most of the cloth stays on the table |
| Put down | the same clip played in reverse (video-reverse concept) | reversed clips made from the partial lifts (RSr arm) |
| Recording | the whole pick-up and its reverse, from five camera angles | five camera angles (same) |

Why the current version was used: it was tuned to match real VR-Folding handling, so that the validity check (wrong-layer rate) would pass against the dev test set.

The user's version is a separate dataset to build later:
1. crumple generator;
2. full lift-off;
3. its own validity check, against a real task that looks like it (picking from a pile, not folding).

Do not count the current run as a test of that version.

## 6. Hidden-state model: pre-set test (written 5 Dec, before results)

Script: `studies/hidden_model.py`.

**Model.** A transformer over the tracked points.
- **Input:** the template (frame-0 shape), the noisy points observed now, each point's last-seen position and age, and the hands.
- **Output:** K = 4 whole-garment hypotheses plus their probabilities, trained winner-takes-all.

**How it enters the tracker.** It uses the enkf `constrain` hook, which now also receives this frame's observations. After each update, every member's hidden points are pulled toward the nearest hypothesis by beta. beta is chosen per arm from {0.1, 0.25, 0.5} on the real VR val split (20 garments, simulated tracker).

**Arms:**

| Arm | Training data |
|---|---|
| R | real VR train only |
| S | sim only (400 episodes × 5 camera views) |
| RS | real + sim |
| RSr | real + sim + reversed sim clips |
| SR | sim first (start from S), then fine-tune on real only: 15k steps, lr 2e-4. Added 6 Dec after the preview, before any full result |

**Preview** (6 Dec, 8k steps, model alone on real VR val, not evidence):

| Arm | Hidden error, top guess | Wrong layer |
|---|---|---|
| R (real only) | 0.698 | 16.8% |
| RS (real + 259 sim episodes) | 0.726 | 18.4% |

Sim mixed in did not help at preview scale. The gap halved between steps 4k and 8k.

30k steps each (SR 15k fine-tune). The best checkpoint is picked on real VR val hidden error.

**Test.** Dev 70 garments, TAPNext++ + sceptical gate, VR-mid and VR start, against the same tracker without the model.

**WIN rule:** wrong layer ≤ −10% **and** VR-mid hidden ≤ −3% (p < 0.05), VR start ≤ +2%, coverage drop ≤ 0.03.

**Does the sim data help?** YES only if RS, RSr or SR WINS **and** beats R on VR-mid hidden error (paired Wilcoxon, p < 0.05).

**Smoke test** (not evidence; 2 val garments, R trained for 4k steps, beta 0.25): hidden error 0.99/0.65 → 0.63/0.53, wrong layer 46% → 33%.

## 7. Seam bug in the garment simulator (found 6 Dec, 09:50)

**The bug.** VR-Folding T-shirt meshes are 2+ separate pieces: front and back panels, about 50/50 of the vertices. The seam vertices of the pieces coincide. The dataset's own simulator keeps the seams closed. `studies/garment_sim.py` simulated the pieces separately, so the panels slid apart.

| Data | Seam gap p95 over the clip | Max |
|---|---|---|
| Real folding | 0.1 cm | 5.7 cm |
| Real flattening | 0.3 cm | 14.8 cm |
| Our sim, seed 10 (Run 1's 312 episodes) | **20.9 cm** | **38.7 cm** |

**Consequences**
- All garment_sim data so far is physically wrong: the shirt behaves like two loose sheets. That covers the realism-check rounds 1–3 and the 312 training episodes. The arms S, RS, RSr and SR, and the RS preview, were built on it. Their results do not test the idea.
- R (real only, hidden error 0.600 / wrong layer 14.1% on VR val) is unaffected.
- Generation, prep and the Run 1 chain were stopped at 09:50.

**Fix.** `weld_map` merges seam vertices across pieces (within 0.4 cm in the rest shape); saved files keep the original vertex indexing. The realism check and the data must be redone.

**Also found the same day**
- The crumple/full-lift sim tore because collisions were missed in piles. The fix is contact buffers 64 + margin 0.6 / gap 0.2: max edge stretch 17× → 2.9×.
- Real flattening clips start with the shirt already hanging in the air. They contain no crumpled pile.

## 8. Independent code review before generating (6 Dec, ~10:45) and fixes

A separate reviewer read the new sim, converter and validator code.

**Bugs found and fixed**

| # | Bug | Fix |
|---|---|---|
| 1 | Seam sewing at 0.4 cm also glued panel interiors and closed openings: ~54 extra vertices per shirt, ~25 dropped faces | Exact seams only (0.05 cm, `experiments/mesh_weld.py`). Verified on 12 real shirts: one piece, 0 dropped faces, real seam gap 0.0–0.4 cm over whole videos |
| 2 | "Stay above the pile" counted the shirt hanging below the hand, so the hand stopped at ~28 cm and dropped the shirt | Only still cloth counts as the pile. The release height is now 6 cm |
| 3 | Cloth above the virtual camera was marked visible | Points behind or above the camera are not visible. Hand height capped at 110 cm |

**Other issues fixed**
- Geodesics on the unsewn mesh were 50% infinite; they now use the sewn mesh (100% finite). This also changes the wrong-layer metric.
- Duplicate garment names in the pool are removed.
- The rest-shape contact exclusion is cut from 0.5 to 0.1 cm.
- The reversed clip now returns to the still pile.
- New validator checks: the hand really lowers; height is under the camera; seams are checked at the exact tolerance.

**Validator note.** The virtual camera sits at 30 spacings, which is 66–111 cm above the table depending on the shirt. Real flattening cloth also goes above it (10 of 30 clips), so a few empty frames are allowed (≤ 10%, as in real data).

The stretch threshold was kept strict (max 6×; real clips reach 12.7×). Episodes over it are rejected, not used.

## 9. Realism check for the main plan, and the decision to run anyway (6 Dec, 12:40)

**One more sim fix first.** Lowering the rest-shape contact exclusion to 0.1 cm (a review suggestion) made the flat front and back panels start in contact and lock. 12 of 16 episodes tore at frame 0. Restored to 0.5: **11 of 16 episodes pass every validator check.** Seams, the hand lowering and the camera height are clean. The 2 torn and 2 too-long-to-lift episodes are rejected automatically.

**Tracker realism check** (pre-set pass: sim wrong-layer rate within 0.5–1.5× of real; 24 real flattening clips, 11 sim episodes):

| Protocol | Wrong layer, real | Wrong layer, sim | Ratio | Median hidden, real / sim |
|---|---|---|---|---|
| VR-mid | 29.3% | 52.3% | 1.78× **FAIL** | 1.28 / 2.69 |
| VR start | 54.2% | 65.0% | 1.20× pass | 2.44 / 3.21 |

**Why it fails.** The sim is harder: 10% of points visible against 28%. Real flattening clips are mostly the shirt being laid flat; the sim is mostly pile and hanging. No real recording of the exact idea (crumpled pile, full lift, reverse) exists. The closest real task is flattening, a different motion.

**Decision.** The user chose to generate anyway: 290 attempts, about 200 usable.

**Consequence for reading the result.** A gain from the sim arms counts. No gain is inconclusive: the cause could be the idea or the sim/test mismatch.

**Fallback if inconclusive.** Add a spread-flat phase after the reverse, so the sim matches the real test better.

**Real flattening splits:** train 313 clips, val 102, test 89 (by garment instance; test untouched).

## 10. First tracker result: Rf (real flattening only, no sim), 6 Dec 17:00

**Setup.** Pull strength tuned on 30 VAL clips: chosen 0.5, the largest of {0.1, 0.25, 0.5}. Then TEST: 89 clips at VR-mid, 87 at VR start. Simulated tracker.

| TEST | Median hidden | Wrong layer | cover95 |
|---|---|---|---|
| VR-mid, no model | 1.030 | 28.0% | 0.44 |
| VR-mid, **Rf** | **0.868 (−15.8%, p = 3.7e-9)** | **21.8% (−22.1%)** | **0.08** |
| VR start, no model | 2.124 | 47.3% | 0.18 |
| VR start, **Rf** | **1.530 (−28.0%)** | **35.7%** | **0.02** |

**Pre-set rule: NO WIN.** Accuracy passes every bar by a wide margin. Coverage drops 0.36 (mid) and 0.16 (start); the limit is 0.03. The pull collapses the 48-member ensemble onto the model's hypotheses, so the tracker becomes overconfident.

**Meaning**
- The hidden-state model clearly improves *where* the tracker puts hidden points on real flattening.
- As plugged in, it destroys the tracker's honest uncertainty.

**Follow-up (not part of tonight's run).** A spread-preserving plug-in:
- shift each member by the pull applied to the ensemble mean, so the spread is kept;
- or re-sample members around the K hypotheses with the model's own spread.

**Rule for the follow-up.** It must be designed and tuned on VAL only. This TEST set has now been seen for Rf, so the follow-up should be judged on TEST with that caveat stated. Better: also hold out a fresh test batch (unused flattening clips can be downloaded).

**RfRev (reverse trick on real clips), model alone on VAL:** 1.292 vs Rf 1.246, i.e. 4% worse.

## 11. 7 Dec: overconfidence fixed, first pre-set WIN (real flattening)

**Plug-in variants** (`hidden_model.PLUG_MODE`) tuned for Rf on 30 VAL clips only. Pre-set selection: the lowest mid + start hidden error among variants with cover95 drop ≤ 0.03.

| Variant | What it does | Kept coverage? |
|---|---|---|
| pull | the 6 Dec plug-in | no (0.08 / 0.02) |
| shift | move every member by beta × (nearest hypothesis − mean) | yes |
| **resample** | each member draws a hypothesis by the model's probabilities, keeping its own deviation | yes |
| inflate | pull, then restore the per-point spread | 0.25 and 0.5 only |

**Chosen: resample, beta 0.5.** VAL: mid 1.128 → 0.838, cover95 0.43 → 0.60; start 2.294 → 1.451, cover95 0.15 → 0.48.

**Verdict on a FRESH test batch** (`flat_test2`: 90 clips of test garments, downloaded 7 Dec, never seen):

| | No model | Rf + resample 0.5 |
|---|---|---|
| VR-mid hidden | 1.151 | **0.894 (−22.4%, p = 2.7e-11)** |
| VR-mid wrong layer | 30.5% | **21.9% (−28.3%)** |
| VR start hidden | 2.207 | **1.465 (−33.6%)** |
| cover95, mid / start | 0.41 / 0.18 | **0.62 / 0.47** |

**WIN under the pre-set rule.** The old TEST (89 clips, already seen) also gives a **WIN**: −14.1% / −19.8% / −30.4%, coverage better.

**Rf5** (5 camera views for the real train clips): WIN vs no model, but vs Rf it is a tie (mid −0.9%, p = 0.92; start +2.1%, p = 0.41). **Training on more angles does not help.**

**Status of the user's idea**

| Part | Result |
|---|---|
| A hidden-state learner | **works** (pre-set WIN) |
| Sim training data | no gain |
| Reverse playback | no gain |
| Many camera angles | no gain |

**Next:** the folding headline (dev 70, TAPNext++ + sceptical, model R), `studies/fold_verdict.py`.
