# Simulated pick-up / put-down to learn hidden cloth — research and plan

**Date:** 5 December 2026 · **Status:** planning only, nothing built or run.
**Inputs:** three new literature notes in `research_notes/Sim pick-place for hidden cloth/` (`datasets_and_scale.md`, `bidirectional_and_cycle.md`, `stochastic_and_multiview.md`) and the project's own earlier results, cited by file. Literature numbers come from those notes; each note marks what was read in full and what was abstract-only. I did not re-check them line by line.

## 1. The idea

The idea has three parts:
- **(a) Big simulation:** simulate many garments, such as hoodies, scattered at random. A gripper picks each one up and puts it back down, again and again, and every point is tracked, including buried ones.
- **(b) Scrubbing:** treat each recording like a video scrubbed forwards and backwards, and learn from both directions.
- **(c) Many angles:** render everything from many camera angles to get the full picture.

## 2. Short answer

| Part | Done before? | What we already know in this project | Verdict |
|---|---|---|---|
| (a) Big simulated pick-up/put-down sets | **Partly.** VR-Folding (9,767 videos, 4 views), GarmentNets (lift-and-hang), ClothAtlas (1,800 lifts, 221 garments), ClothCastBench (10,000 episodes, preprint, not released). **None has hoodies, repeated cycles, or hidden-point error split by lift vs lower.** | Sim pre-training made VR-mid **worse** (+5% / +10%, `docs/history/PROJECT_REVIEW.md`). More data gives only about 1.5% per doubling. | Size alone won't help. The useful new parts are listed in section 4. |
| (b) Forwards + backwards | **Yes**, widely (CoTracker3 offline, smoothers). Offline tracking gains only about 1–2 points on occluded points. | Smoother at reappearance: −0.1% realistic, **−1.9% even with perfect information**, because **only 19% of hidden point-frames ever reappear** (`research_notes/DEEP_RESEARCH_REPORT.md` §4, #7–8). | **Ruled out** as a fix for buried cloth. There is a small side use: labels from the 19% that reappear (section 4, C). |
| (c) Many angles | Yes, as a training trick for robustness to where the camera sits (PGND, MV-MWM). **No paper shows lower hidden-point error at a fixed single camera.** | In simulation every point's truth is already known from the mesh, whatever the camera. | Use one randomly placed camera per episode, not many cameras per frame. |

**Bottom line:** the idea as stated has mostly been done or ruled out. One reshaped version is new and fits our main weakness: **learning the *range* of things hidden cloth can do when lifted or lowered, instead of one average guess.**

## 3. Why the reshaped version targets the real problem

- **53–61% of hidden error is "wrong layer"** (`studies/step4_layers_log.txt`). The members are almost never sitting in the gap between layers (0%, `studies/diag_layers_log.txt`). Instead, in **58–66% of wrong-layer events all 48 members are on the wrong layer**, and in the rest they are split. So the problem is mainly **too little variety among the members**: the forecast sends every member the same way. A forecast that produces a realistic *range* of outcomes is the direct fix.
- **Hidden motion comes in discrete types.** Our own check N8 (`research_notes/Cloth state estimation new directions/own_diagnostics.md`) found that while a hand moves the cloth, hidden points are mostly **left behind** (44–56%), **carried along** (15–17%), or **dragged partway** (27–36%). A model that knows those three outcomes exist could keep its 48 ensemble members split between them instead of averaging.
- **Repeating the same action from exactly the same simulated state teaches nothing**, because our simulator is deterministic. The repeats must start from **slightly different states**, perturbed by about the filter's own uncertainty (layer arrangement, grasp point, material). Then the model learns what *could* happen given what the camera can't see. The closest evidence is from weather forecasting (SEEDS), where training on several forecast runs from one start made generated ensembles better calibrated. **No cloth paper has tested this.**
- **The model must be trained to output a spread** (a CRPS loss, or flow-matching/diffusion). With an ordinary loss, more outcomes per input just give a cleaner average. A noise-input model trained with CRPS costs the same per frame as today's forecast. Diffusion-style models cost about 100× more.
- **Swapping the filter's update step won't help buried points.** A score-based filter (EnSF) was shown never to correct unobserved variables. Any gain has to come from better forecast samples.

## 4. What is new and worth testing

- **A. Perturbed-start lift/lower rollouts plus a forecast that outputs a spread.** This is the main bet.
- **B. Hidden error split by phase (lift / carry / lower / settle).** No paper reports it, and lowering is the least-studied half. Cheap, and it tells us where the error actually comes from.
- **C. Two-ended labels from real recordings.** For the 19% of hidden stretches where a point is seen both before and after, the start and end are known. That is the only real-cloth check on hidden motion that needs no ground truth. It is a validation tool, not a fix.
- **D. Hoodies and other thick, multi-layer garments.** No dataset has them. ClothAtlas names "thin shells without the volume of stacked layers" as its main failure, which is the same gap as our wrong-layer error. Worth building only if A works.

## 5. Plan (proposed; go/no-go rules to be set before each run)

| Stage | What | Cost (estimate) | Go rule (proposal) |
|---|---|---|---|
| **0** | **Diagnostic, no new data.** Hidden error and wrong-layer rate split by phase (lift / carry / lower / settle) on VR-mid and our simulator. (Whether the members split across layers is already answered: all on the wrong layer in 58–66% of events, split in 34–42%, never in the gap.) | ½ day, CPU + existing runs | Tells us which phase stage 1 should focus on. No go/no-go rule. |
| **1** | **Outcome spread in our own simulator** (`experiments/cloth_sim.py`, T-shirt). For about 200 start states, run 16 repeats each with perturbed starts. Measure whether buried points end up in clearly separate places (several modes). | 1–2 days; runs in about 1–3 h on CPU | Go if at least 30% of buried points show 2 or more separate outcomes more than 1 spacing apart. |
| **2** | **Train the forecast to output a spread** (noise input, CRPS loss), trained on VR and stage-1 data together (not pre-trained on sim first). Test inside the filter on VR-mid and VR start. | 2–4 days; retrains of about 10–30 min on GPU | Wrong-layer rate −10% **and** VR-mid hidden error −3% (p < 0.05), with coverage not worse. |
| **3** | **Hoodies and thick garments** in simulation, with material, grasp and one camera randomised per episode, trained together with VR. Needs layer thickness added to the simulator. | 1–2 weeks | Only if stage 2 passes. Same rules, plus no worse on the real folds. |
| **Side** | **Two-ended real labels** (C) to check any new forecast on real folds without ground truth. | 2–3 days | Used as a guard, not a goal. |

Resource limits: one heavy job at a time on the GPU, and at most 2 jobs together (15 GB RAM).

## 6. Dropped, with reasons

- **Whole-video forwards/backwards smoothing for buried points:** ceiling −1.9% even with perfect information (19% reappear).
- **Many cameras per frame:** simulated truth doesn't need them, and no evidence shows a single-camera gain.
- **Sim pre-training then fine-tuning:** already made VR worse here. Train on sim and VR together instead. Robot-learning work shows too much sim, 99.5% or more, also hurts, so keep a measured ratio.
- **Bigger dataset alone:** about 1.5% per doubling.

## 7. Risks

- **The simulation-to-real gap is largest exactly here.** Four simulators, each calibrated per cloth, all got real repeat-trial spread wrong (cloth-var study, 269 real trials: spread 1.2–118 mm). A simulated outcome range can be wrong in size *and* in order. Stage 2 must be judged on VR and the real folds, not on simulation.
- **Spread alone doesn't pick the right layer.** The camera still can't see buried cloth. The best case is members that stay honestly split across layers, giving better uncertainty and fewer midpoint answers, not a precise answer.
- Several key sources are recent preprints (ClothCastBench, ClothAtlas, cloth-var), some read from abstracts only. See the notes for which.

## 8. Results

### Stage 0 — where hidden error is created, by phase (5 Dec 2026)

Script: `studies/stage0_phases.py` (offline, from stored runs). Log: `studies/stage0_phases_log.txt`. Full test sets: simulator 217 episodes, VR 208 + 208.

Each frame gets a phase from the hand's step: **lift** (mainly up), **lower** (mainly down), **carry** (mainly sideways), **hold** (gripping, barely moving), **settle** (≤ 5 frames after release), **rest**. Columns:
- **"Error added"** = how much a hidden point's error grows from one frame to the next, summed per phase.
- **"WL onsets"** = points that newly land on the wrong layer, per 100 hidden point-frames.

Realistic tracker (tracks + 80% re-ID):

| Phase | VR-mid: frames / error added / WL onsets | VR start: frames / error added / WL onsets | Simulator: frames / error added / wrong-layer rate |
|---|---|---|---|
| lift | 13% / 6% / 8.1 | 13% / 10% / 6.5 | 5% / 17% / 1.3% |
| carry | 27% / **50%** / **10.2** | 27% / **50%** / **8.1** | 39% / **94%** / 2.1% |
| lower | 5% / 7% / 8.4 | 4% / 4% / 7.7 | 5% / 5% / 5.1% |
| hold | 5% / 2% / 6.3 | 5% / 3% / 4.8 | 25% / −3% / 2.0% |
| settle | 25% / 19% / 6.8 | 21% / 19% / 6.0 | 18% / −13% / 2.5% |
| rest | 25% / 16% / 4.7 | 29% / 13% / 3.6 | 8% / 0% / 2.2% |

The oracle (perfect labels) shows the same pattern, within a few points.

- **Carrying is where hidden error is made.** It is 27% of VR frames but adds about half of all hidden error, and it has the highest rate of new wrong-layer cases. Lowering is a close second per frame but short.
- **Prediction (written before the run): half right.** Lift + carry ≥ 50% of the error added: yes (VR 56–62%). Most new wrong-layer cases in lower/settle: no, carry is highest. Lower is ≥ 1.5× rest (1.8–2.2×), settle is borderline (1.4–1.7×).
- **Warning for stage 1:** our own simulator almost never produces wrong-layer errors (1–5% of hidden points, against 30–48% on VR), and its hidden error is about half of VR's. Its cloth is much easier than VR-Folding's. A stage-1 result in our simulator can only show whether outcome spread *exists* in this kind of physics. It cannot show that the spread matches VR.
- **Consequence for stage 2:** a spread-producing forecast should be judged first on **carry** frames.

### 2a — does the tracker hold the right cloth point in the hand? (5 Dec 2026)

Script: `studies/grasp2a.py`. Log: `studies/grasp2a_log.txt`. Setup: dev set (70 garments), realistic tracker (TAPNext++ with the sceptical gate). Today's hybrid motion step has no explicit grasp assignment, so a member's "held point" is its tracked particle nearest the hand. The "true grasp" is the tracked particle truly nearest the hand at grasp onset. "Right" means within 1 spacing along the cloth.

| | VR-mid (266 grasps) | VR start (390 grasps) |
|---|---|---|
| Distinct held points across 48 members (median) | 3 | 3 |
| Grasps covered (≥ 10% of members right on ≥ half of held frames) | **86%** | **77%** |
| Grasps with the majority wrong | 45% | 53% |
| Hidden error on held frames, majority right → wrong | 0.50 → 0.72 (1.43×) | 0.54 → 0.79 (1.48×) |
| Wrong-layer rate, majority right → wrong | 20% → 31% | 20% → 34% |
| Hidden error, 10 frames after release, right → wrong | 0.71 → 0.99 | 0.62 → 1.02 |

- **Rule (written before): STOP.** Members already cover the true grasp in ≥ 50% of grasps, so 2b (more grasp variety) is not run.
- **Prediction:** distinct choices (3) and majority-wrong (45–53%, predicted 15–30%) came out higher than predicted. The error link (1.4–1.5×, predicted < 1.2×) was stronger than predicted.
- **Reading:** the filter has members holding the right point but often does not favour them. The open question is *selection*, not variety. This is a correlation, though: majority-wrong frames may simply be harder frames. On 3 Dec the true held particle as a model input gave no gain (0.675 vs 0.672).
- **Possible next test (not started):** an oracle that pins the true grasp particle to the hand in every member, run on dev. It measures the causal headroom of choosing the grasp correctly, in about 1 h.

### Reverse-video Step 1 — is a pick-up clip played backwards a real put-down? (5 Dec 2026)

This is the user's actual idea: lift the cloth, stop, then play the clip backwards as the put-down. Script: `studies/rev1_reversibility.py`. Log: `studies/rev1_log.txt`.
- 100 trials per cell, random grab point anywhere on the cloth.
- (a) The reversed clip is compared with (b) the simulator really lowering the cloth along exactly the reverse path at the same pace, then releasing and settling.
- Hidden points are judged from 5 camera views (top, and 45° tilts at 4 azimuths). Distances are in spacings (1 ≈ 2 cm).

| Start | Path | Hidden-point gap, (a) vs (b), median / p90 | End state vs true start: mean / share > 1 spacing | New fold left | Verdict |
|---|---|---|---|---|---|
| flat | lift | 0.67 / 1.01 | 1.09 / 53% | 14% | PARTIAL |
| flat | lift + carry | **2.05** / 3.42 | 3.52 / 88% | **68%** | POOR |
| folded | lift | 1.05 / 1.73 | 1.81 / 62% | 0% | POOR |
| folded | lift + carry | **2.31** / 4.03 | 3.70 / 90% | 3% | POOR |

- **Prediction (written before):** flat + lift GOOD (< 0.3), which was wrong: it came out PARTIAL (0.67). The other three were predicted partial-to-poor and were POOR.
- **Reading:** cloth does not retrace its path when lowered the same way, especially after a sideways carry. In 68% of flat carries the real put-down leaves a fold that the reversed clip never shows. Reversed clips are therefore not physically correct put-downs in this simulator. Whether they still help as *training data* is tested directly in Step 2 (`studies/rev2_train.py`: A = VR only, B = VR + forward clips, C = VR + forward + reversed, same simulated amount).

### Stage 1 — outcome spread from perturbed starts (5 Dec 2026, final)

Script: `studies/stage1_spread.py`. Log: `studies/stage1_spread_log.txt`. Setup: 150 once-folded start states, 16 repeats per condition. "Multi" = a buried point's 16 end positions form at least 2 groups more than 1 spacing apart.

| Condition | Multi at end of carry / settle | Median spread at settle (spacings) |
|---|---|---|
| tiny (control) | 0.1% / 1.2% | 0.005 |
| hidden-point noise | 3.5% / 6.5% | 0.20 |
| material ±20% | 4.3% / 8.7% | 0.19 |
| action ±10% | 4.8% / 12.6% | 0.31 |
| **grasp off by one** | **44.7% / 41.8%** | 0.59 |
| **all combined** | 31.8% / **30.4%** | 0.76 |

- **Rule (≥ 30%, "all", settle): GO, but at the bar.** The 95% interval from resampling start states is 24.9–35.9%, and the chance the true value is ≥ 30% is 55%. This should be read as **borderline**, not a clear pass.
- **Prediction (written before):** tiny < 5% was right; hidden 15–35% was wrong (6.5%); all 30–50% was right, at the bottom edge; "spread grows mostly during carry" was right.
- The grasp point dominates. 2a then showed the real tracker's members already cover the true grasp in 77–86% of grasps.
- The "layers" column is unreliable (11% even under tiny noise) and is not used.
- The mean of the outcomes rarely lands where no repeat went (≤ 2%), so "averaging into empty space" is not the main failure in this simulator.

### Reverse-video Step 2 — train on pick-up clips and reversed clips, test on VR (5 Dec 2026)

Script: `studies/rev2_train.py`. Logs: `studies/rev2_log.txt` (first attempt, out-of-memory bug in windowing, fixed) and `studies/rev2_log2.txt`.
- Data: 2,000 simulated pick-up clips (flat or folded start, random grab point, lift, half also carried sideways).
- Recipe: the same as the reference model (672 VR garments, 20 epochs).
- B and C get the same amount of simulated data (about 25,700 windows, 38% of the mix).
- Tracker test: dev 70 garments, TAPNext++ with the sceptical gate.

| Model | VR validation error (motion model alone) | VR-mid hidden error (tracker) | VR start hidden error (tracker) |
|---|---|---|---|
| A — VR only (reference) | 0.274 | 0.672 | 0.640 |
| B — + 2,000 forward clips | 0.268 (−2.4%) | 0.700 (**+4.1%**, p = 3e-5, better on 29%) | 0.635 (−0.8%, p = 0.94) |
| C — + 1,000 forward + the same 1,000 reversed | 0.267 (−2.5%) | 0.690 (**+2.6%**, p = 4e-6, better on 20%) | 0.654 (+2.1%, p = 0.31) |

- **Rule (written before: VR-mid ≥ 3% better, p < 0.05): NO WIN for B and C.** Both are significantly *worse* on VR-mid. VR start shows no significant change.
- **Prediction (written before):** B within ±2% of A was wrong (+4.1% on VR-mid); C no better than B was right on VR start, but on VR-mid C was less bad than B.
- **Main lesson:** the motion model got about 2.5% better at predicting VR motion on its own, yet the tracker got worse. That is the same pattern as the earlier sim pre-training. Simulated cloth habits seem to hurt over the long open-loop chains used for hidden points, mostly mid-fold, where the cloth is layered and our simulator is weakest (stage 0: 1–5% wrong-layer in sim against 30–48% on VR).
- **Arm D** (2,000 forward + the same 2,000 reversed, double the simulated data) was added, then skipped at the user's decision after B and C, because more simulated data moved results the wrong way. A low-ratio variant (about 10% simulated) remains untested.

### Stage 2 — a motion model that outputs a spread of guesses (5 Dec 2026, closed)
Energy-score PFS (`PFS(stoch=True)`, 4-dim noise per step), 20 epochs. S1 = VR data only; S2 = VR + simulated
sheet clips (300 starts x 8 repeats). Script `studies/stage2_spread.py`, log `studies/stage2_log.txt`.

Motion model alone, VR validation windows, 5-step error (`studies/stage2_s1_compare.py`):

| Model | Single prediction | S1 mean of 16 samples | Energy score |
|---|---|---|---|
| A / B / C | 0.270 / 0.262 / 0.261 | — | = error |
| S1 | — | 0.300 (+11.5% vs A) | **0.208** |

Tracker, dev 70, TAPNext++ + sceptical gate:

| | VR-mid hidden | VR-mid wrong layer | VR start hidden | Coverage (VR-mid) |
|---|---|---|---|---|
| A | 0.682 | 38.1% | 0.640 | 0.83 |
| S1 noise x1.0 | −0.9% (p = 7e-4, better on 26%) | +5.6% | +4.1% | 0.88 |
| S1 noise x0.5 | −5.4% (p = 0.52, better on 54%) | −1.1% | +2.5% | 0.84 |

- **S1: NO WIN.** Spread does not move members onto the right layer.
- **S2:** stopped by the user at epoch 17/20; best val energy 0.207 (= S1), so the same outcome was expected. The checkpoint `pfvr_stage2_S2_es_sim.pt.ckpt` is resumable.
- **Stage 3 (sheet-sim hoodies): dropped.** Replaced by the proper build: real garment meshes + self-contact simulation, plus a validity check against real wrong-layer rates. See `reports/Pick-up and reverse - the idea and how to build it.md`.
