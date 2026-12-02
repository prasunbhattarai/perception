# Next steps plan: what to do after the project review

Written 1 Dec 2026, in response to `PROJECT_REVIEW.md`. **Status (2 Dec): Step 0 done; Step 1a (Tops) failed and dropped; Step 2 (real trackers) done: best tracker costs the filter +20% to +75%. Results in `NEXT_STEPS_RESULTS.md`.** Steps 1b, 3 onward not started.
The only thing that was run is half of one small diagnostic (section 2.1).

Sources: `PROJECT_REVIEW.md`, `PHASE5_PLAN.md`, `ROADMAP_TO_PHASE7.md`, `RESEARCH_BACKLOG.md`, `reports/`, a read of
the code in `perception/`, and two web-research rounds done today (section 3). Research items marked
**[unverified]** were seen only in a search summary or could not be opened.

**Metric used throughout:** hidden error = median distance between estimated and true position of hidden points,
in particle spacings. **Lower is better.** cov95 = how often the truth falls inside the 95% range; target 0.95.

---

## 1. Summary

1. **The review's "floor" is misread.** With perfect motion the filter still shows 0.32–0.38 hidden error, and the
   review attributes it to the starting state and proposes shape priors. A diagnostic shows it is the filter's own
   added noise. The real floor is about 0.15. So about 80% of the VR half-folded error is motion-model error, not 50%.
2. **The main accuracy bet is "see this frame", done properly:** more data, tracker-like observation errors,
   long closed-loop training, used as the motion step itself, with the filter noise re-tuned for each model.
3. **The 80% re-identification assumption has no published support.** It can be measured without hardware by
   running real trackers on rendered VR-Folding video. This should happen before the real rig is built.
4. **Model selection has been done on test data.** A larger development set is needed first.
5. **Order:** fix the measuring stick → see-this-frame → real tracker measurement → DOT honesty → wrong-layer
   leftovers → real rig. About 8–10 working days.

---

## 2. Corrections to the review

### 2.1 The floor after perfect motion comes from the filter's own noise

**What the review says (P1, direction D):** even with perfect motion 0.32–0.38 remains; "it comes from the starting
state (layers already folded when tracking starts) and needs shape/fold priors".

**Why that cannot be right (from the code):** `perception/data/vr.py` tracks only the points that are visible at the
first filtered frame (`nodes = flatnonzero(vis[t0])`), and the filter starts them at truth + 0.1 noise
(`enkf.py`: `ens = Z[t0] + r_obs * noise`). No tracked point starts hidden or on an unknown layer.

**Diagnostic** (`studies/diag_floor.py`, first 12 episodes of the VR half-folded pilot subset, every member moved
by the TRUE displacement; log in `studies/diag_floor_log.txt`):

| Setting (perfect motion in all rows) | Hidden error (median) | Mean |
|---|---|---|
| A. Default filter | 0.390 | 0.406 |
| B. A without the physics blend | 0.408 | 0.420 |
| C. B with small plain process noise (q 0.12 → 0.01, no growth for hidden parts) | **0.148** | 0.146 |
| D. No filter at all, oracle observations | 0.157 | 0.159 |
| G. C without the silhouette rule and the reach caps | 0.148 | 0.146 |

**Reading:**
- The physics blend, the silhouette rule and the caps are not the cause (B and G change almost nothing).
- The process noise is the cause: reducing it takes 0.39 to 0.15.
- 0.15 is the observation noise level (0.1 per coordinate is about 0.16 in 3-D).
- The filter adds noise of q = 0.12 per step on VR half-folded, multiplied by up to 3 for far-hidden points.

**What it means:**
- The true floor on tracked points is about 0.15, not 0.38. About 80% of today's 0.69 is motion-model error.
- Shape priors are not needed for tracked points. Direction D loses its main reason.
- **It does not mean "turn the noise down now".** The noise is there to cover the model's bias; the Phase 5
  re-tune already showed less spread gives no VR gain with today's model.
- Noise and model quality are coupled. A better model evaluated at the old noise setting hides part of its gain.
  This is a likely reason the see-this-frame gain of −44% (model alone) became 2–15% in the filter.

**Limits of this diagnostic:**
- 12 episodes, VR half-folded only.
- The VR flat-start half did not run.
- The two oracle-observation variants (E, F) did not run, so the tracker's share of the floor is not separated.
- Finishing it takes about 20 minutes (step 0).

### 2.2 The 80% re-identification rate is an assumption without published support

- The only published "re-detection after occlusion" score (AJ_RD, TAPNext++ paper, arXiv 2604.10582) on the
  synthetic PointOdyssey set: TAPNext++ 23.3, CoTracker3 online 21.8, Track-On v1 9.9.
- AJ_RD is not the same quantity as our re-ID rate, so the numbers cannot be compared directly. But nothing
  published supports 80%, and it is probably optimistic for long occlusions.
- No paper measures any point tracker on folding cloth. A fold reappearing with the other face up is untested.
- Phase 4 showed accuracy depends on this rate (50% is clearly worse). It is the largest untested assumption.

### 2.3 Model selection has used test data

- The 60-episode "pilot" subsets are part of the test sets. Choosing on them and then reporting the full test
  set gives optimistic numbers.
- Validation is 8 + 8 episodes. Retraining alone moves results by about 3% (`PHASE5_PLAN.md` §11), so most
  screening differences were inside the noise.
- Examples: velocity model −11% on validation, −3% on the larger set; more data −4% and −1.4%.

### 2.4 Parts hidden at the first frame are not estimated or scored

- Follows from 2.1: only points visible at the first filtered frame are in the state.
- The SDK goal is "every part of the object". This gap should be stated in the SDK contract, with a
  "never seen: prior only" flag. It is the one place where a shape prior is still the right tool.

### 2.5 Two smaller observations from the code

- **The motion model has no garment identity input.** Tokens are position, type, hand motion, grasp flag,
  velocity (`particleformer.py`). Two points 0.16 spacings apart on different layers look almost the same to it.
  Geodesic attention was tested and gave no VR gain, so this is a low-priority add-on, not a main bet.
- **Localisation and correlated noise use a kNN graph built from the first frame's 3-D positions**
  (`runner.py`: `graphs.build(cfg.graph, P0, ...)`), while the true garment surface distances are available in the
  template and already used by the reach cap. On half-folded starts a kNN graph can link points across layers.
  Cheap to test (step 4).

---

## 3. What today's research adds

### 3.1 Dynamics, filters and priors

| Topic | Finding | Consequence |
|---|---|---|
| Data | VR-Folding **flattening** has 2,145 shirt videos, 243,460 frames (folding: 993 videos, 66,830 frames). Same hands, same mesh ground truth. Other categories: pants 1,551 folding videos, tops 889, skirts 463 (GarmentTracking, arXiv 2303.13913, Table 4) | About 3.6× more shirt frames, never used. Flattening has fewer stable stacked layers, so its value for wrong-layer error is uncertain |
| Score-based filters (EnSF, arXiv 2309.00983) | Partial observation is listed as future work; tuned EnKF variants beat the score filter on Lorenz-96 (arXiv 2409.14300) | Do not replace the EnKF |
| Mixture filters | Plain ensemble Gaussian mixture filters do not beat a no-filter baseline when members < state dimension (arXiv 2604.23060) | A Fold-Grammar Bank with 12 members per hypothesis is risky |
| Learning through the filter (AD-EnKF, arXiv 2107.07687) | A learned model correction trained through the EnKF recovers near-true-model error with partial observation, at dimension 40 | Supports closed-loop training (step 1c). Evidence is small-scale only |
| Multi-model ensembles (arXiv 2202.02272) | Adaptive weights beat the best single model and an unweighted mix | Our fixed 60/40 blend is the unweighted case; low priority |
| Shape prior (Li et al., NeurIPS 2024, arXiv 2405.10934) | Best VR-Folding numbers: 2.36–2.69 cm correspondence error, no initialisation needed. Uses 4 fused camera views. The code link returned 404 **[unverified release]** | Only relevant for never-seen parts (2.4). Parked |
| Stochastic dynamics (UniClothDiff, ClothCode arXiv 2610.14200, MeshPriorDiT) | Better average accuracy in simulation. None tests whether samples cover both layer hypotheses. No confirmed code | Not now |
| Amortised filters (KalmanNet and similar) | No evidence they beat predict-then-correct under systematic bias with partial observation | Keep predict-then-correct |

### 3.2 Trackers, hands, ground truth and calibration

| Topic | Finding | Consequence |
|---|---|---|
| Track-On2 (arXiv 2509.19115) | Causal, per-frame; 1,024 points about 20 fps in about 1.2 GB on an A100; MIT licence. Authors state drift on textureless or repetitive regions | First choice for a 6 GB laptop. Speed on the RTX 4050 is not measured |
| TAPNext++ (arXiv 2604.10582) | Best published re-detection score; Apache-2.0; 256×256 input | Second choice and comparison |
| CoTracker3 | Sliding window or offline; non-commercial licence | Offline labelling only |
| TAPIP3D (arXiv 2504.14717) | Uses sensor depth; names depth flicker and wrong surface connections as failure modes | Folds produce exactly those; not first choice |
| Printed coded patterns (Liu et al., SIGGRAPH 2026) | Identity encoded in the print; 1 mm resolution with 16 cameras; code public | The principle transfers to one camera; gives identity and visible ground truth |
| UV-fluorescent markers (LUV, IROS 2022) | Invisible paint + UV lights, setup about $282; static configurations only | Ground truth at pauses without changing what the tracker sees |
| Real datasets with hidden-layer ground truth | None found for 2022–2026. ClothCast states its real hidden layers "have no ground truth" | The rig has to produce its own |
| Hands (WiLoR, HaMeR) | About 11 mm whole-hand error **[unverified]**; 22–34 mm on hand-object sets; no pinch benchmark under cloth | Expect centimetre-level hand error; pinch detection must be validated by us |
| Calibration with missing feedback (Tu & Giesecke, arXiv 2605.17705) | ACI-style coverage is guaranteed only if reveals are random. Misses on unrevealed points "leave no trace" | No online method can certify coverage for never-revealed points |
| Inverse-propensity update (IQT, arXiv 2410.08852) | q ← q + (γ / p) × (error − α) on revealed points, p = reveal probability; bound covers unrevealed steps too | About 20 lines; matches the planned 5c idea |
| Statistics | With about 20 reveals per sequence, per-sequence coverage has a standard error of about 0.05 | DOT 0.61–0.81 is a real shortfall, but per-sequence coverage cannot be judged tighter than about ±0.1 |

---

## 4. The plan

Time estimates are padded ×1.5, since earlier estimates ran short.

### Step 0. Fix the measuring stick (about half a day)

| # | What | Why | Time |
|---|---|---|---|
| 0a | Finish `studies/diag_floor.py`: VR flat start, and the oracle-observation variants E and F | Confirms 2.1 on both protocols and separates the tracker's share | ~20 min compute |
| 0b | Development set: hold out 60–80 of the 581 new T-shirt garments (never trained on), both protocols. All screening and tuning happens there. Test sets are touched only for finalists | Fixes 2.3. With 60+ paired episodes a difference of about 3% becomes detectable | ~2 h, plus one retrain of the 742 model without the held-out garments (~40 min) |
| 0c | Run episodes in parallel worker processes (12 CPU cores; the model is small; runs are already resumable per episode) | Cuts the ~1 h per configuration per VR set | ~2–3 h build |
| 0d | Rule: every model is evaluated at 2–3 process-noise settings (q and growth), chosen on the development set | Fixes the coupling found in 2.1 | no build |

**Done when:** the floor table is complete, the development set exists, and one reference run of the current
default is stored on it.

### Step 1. "See this frame", done properly (2–3 days): the main accuracy bet

**Why this one:** it is the only change with a large measured effect on hidden motion (−44% for the model alone;
−7.5% / −15.4% in the filter with perfect observations, even with crude plumbing). With the floor at 0.15, the
headroom is larger than the review assumed.

| # | What | Addresses |
|---|---|---|
| 1a | Train on the 742 T-shirts; add Tops and flattening shirts as separate, measured additions (one at a time) | Data (P3) |
| 1b | Train with tracker-like observation errors: misses, wrong matches, noise. First with the simulated tracker's error pattern, later with the measured one from step 2 | Tracker errors cost about half of the oracle gain |
| 1c | Closed-loop training over 20–40 steps: hidden points are never reset to truth and are fed their own predictions; observations are fed every step; the loss is on hidden points | Accumulated drift (the systematic bias). Filter-state training failed because the model had no information to recover from a wrong layer; with the current frame as input it has |
| 1d | Use the model as the motion step itself (inside the physics blend), not as a correction added afterwards | The post-correction plumbing limits the gain even with perfect observations |
| 1e | Re-tune q and growth for each candidate (rule 0d) | 2.1 |

**Order inside the step:** 1a + 1b first (one retrain, about 1 h), evaluate; then 1d (code change, no retrain);
then 1c (longer retrain, about 2–3 h). Each is one hypothesis with a predicted number written before the run.

**Pass rule:** at least −10% hidden error on VR half-folded on the development set, cov95 within 0.93–0.97,
no blow-ups; then finalists on the full test sets.

**Risks:**
- Closed-loop training can be unstable early; warm-start from the current model and grow the horizon (5 → 10 → 20 → 40).
- Flattening data may not help folded layers; that is why it is added separately.
- If the gain stays under 10% after 1a–1e, stop this line (two rounds at most) and go to step 4.

### Step 2. Measure a real tracker without hardware (2–3 days, alongside step 1)

| # | What |
|---|---|
| 2a | Render VR-Folding test garments as textured RGB (+ depth) video from the existing meshes, with two textures: a plain fabric and a patterned one |
| 2b | Run Track-On2 and TAPNext++ (online) and CoTracker3 (offline reference) on those videos |
| 2c | Measure, against the mesh ground truth: re-ID rate by frames hidden, miss rate, wrong-match rate and where wrong matches land (same layer or another layer); speed and memory on the RTX 4050 |
| 2d | Replace the "80%" parameter with the measured error model; re-run the current default with it; feed it to step 1b |

**Gate:**
- Re-ID at or above about 70% on patterned cloth: the label-free chain holds; continue as planned.
- Between 50% and 70%: usable, with the accuracy loss reported.
- Under 50%: identity must come from a printed coded cloth, and the SDK states that requirement.

**Limit:** rendered video is still not a real camera (no motion blur, clean lighting). It gives an upper bound on
real tracker quality, which is what is needed to decide whether to build the rig around a coded cloth.

### Step 3. DOT honesty (about 1 day)

1. Starting interval per "frames hidden" bin, fitted offline on sim and VR and pooled over sequences.
2. Online: the IQT inverse-propensity update instead of plain ACI. The reveal probability comes from an
   empirical curve over frames hidden and distance to visible cloth; 1/p is clipped.
3. Pool reveal events across sequences instead of a cold start per sequence.
4. "Prior only" flag for points with a very low reveal probability.

**Pass rule:** DOT cov95 at or above 0.85 with intervals at most 1.5× today's; sim and VR stay within 0.93–0.97.

**What will be stated in the SDK contract:** coverage for points that are never revealed cannot be verified from
data alone; it can only be audited with ground truth (step 5).

### Step 4. Wrong-layer leftovers (decide after step 1; 1–3 days)

Re-run `studies/diag_layers.py` with the step 1 model, then choose:

| What the diagnostic shows | Action |
|---|---|
| All 48 guesses still on the wrong layer together in more than half of the cases | The model still lacks information: add the gripped vertex and garment (template) coordinates as inputs; test the template surface graph for localisation and noise (2.5) |
| Guesses mostly split between right and wrong layer | Report the dominant cluster instead of the mean; only then consider a small mixture (2 hypotheses, not 4) |
| Wrong-layer share of error has dropped under about 30% | Stop; the remaining error is not worth a new mechanism |

The full Fold-Grammar Bank (6–8 h build + 1 day compute) is built only in the second case.

### Step 5. Real rig, sized by step 2 (hardware track)

- **Cloth:** printed coded pattern if step 2 says the tracker needs it; otherwise a normal patterned garment.
- **Hidden ground truth:** glass or acrylic table with a second phone below (bottom layer); UV-fluorescent dots at
  pauses for the other layers. Ground truth will be sparse and pause-only, and is reported as such.
- **Hands:** WiLoR or MediaPipe lifted with sensor depth; pinch from thumb–index distance plus cloth motion at the
  fingertip, validated on our own recordings.
- **Software** (video ingest, two-camera calibration, tracker, actions): about 2–3 days, can start during step 3.
- **Purpose:** the first end-to-end number on real folds, and the only audit of honesty on never-revealed points.

### Step 6. Close-out

- Phase 6 factorial confirmation on fresh seeds, once the dynamics have settled (about 1.5 days).
- SDK packaging: presets per situation, honesty report, "prior only" and "never seen" flags.

---

## 5. Parked, with reasons

| Item | Reason |
|---|---|
| Shape prior for tracked points | The floor is filter noise, not the start state (2.1) |
| Shape prior for never-seen parts | Real need (2.4), but code release unverified and 4-view numbers; revisit after step 5 |
| Replacing the EnKF (score, particle-flow, mixture filters) | No support under partial observation (3.1) |
| Bigger model | Only after the fit check shows underfitting, with all data in |
| Stochastic / diffusion dynamics | No evidence the samples cover both layers; weeks of work |
| Sim-only features (geodesic attention, sim re-tune) | VR is the headline metric |
| Multi-model ensemble | Low priority; revisit if step 4 shows all-wrong-together persists |

---

## 6. Working rules (from P8 in the review)

1. One hypothesis per run, with the predicted number and the pass rule written before it starts.
2. At most two rounds per idea. A third needs new evidence, not a new variant.
3. Screening on the development set only; test sets for finalists only.
4. Every model evaluated at 2–3 noise settings.
5. Time estimates padded ×1.5 and compared with actuals in the write-up.
6. New ideas go to `RESEARCH_BACKLOG.md`, not into the running step.

---

## 7. Time overview

| Step | Build | Compute | Total |
|---|---|---|---|
| 0. Measuring stick | ~5 h | ~1.5 h | ~half a day |
| 1. See-this-frame | ~1 day | ~1–1.5 days | 2–3 days |
| 2. Real tracker on rendered video | ~1.5 days | ~half a day | 2–3 days (alongside step 1) |
| 3. DOT honesty | ~4 h | ~2 h | ~1 day |
| 4. Wrong-layer leftovers | depends on the diagnostic | | 1–3 days |
| 5. Real rig software | 2–3 days | none | plus capture time |
| **Total before real captures** | | | **about 8–10 working days** |

---

## 8. Open decisions

1. Is this order right, or should the real rig (step 5) come before step 1?
2. Finish the floor diagnostic (about 20 minutes on the GPU)?
3. Keep `studies/diag_floor.py` and its results in the repo?
4. Which garments to hold out for the development set: a random 60–80 of the 581 new T-shirts, or a fixed list?

---

## 9. Files

| What | File |
|---|---|
| Floor diagnostic (half run) | `studies/diag_floor.py`, `studies/diag_floor_log.txt`, `harness_results/diagfloor_*` |
| The review this plan answers | `PROJECT_REVIEW.md` |
| Earlier plans and results | `PHASE5_PLAN.md`, `ROADMAP_TO_PHASE7.md`, `RESEARCH_BACKLOG.md` |
