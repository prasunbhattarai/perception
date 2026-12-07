# Plan for 7 Dec 2026: bring the hidden-state model into the SDK

Written 6 Dec, 17:10, before tonight's results. **Change, 6 Dec 17:15 (user):** tonight ends when the sim data finishes (~22:40). The overnight training was cancelled,
so step 0 now **trains and tests the sim arms first**.

**Update 6 Dec 20:05 (user):** overnight, once 200 usable sim episodes exist (~21:10), generation stops and the
following runs:
1. **C** trains;
2. C gets its own tracker test: beta on 30 VAL clips, then the 89 TEST clips. Written to
   `studies/results/flat_model_early_C.json`, log `studies/flat_early_log.txt`, including C vs Rf on the same clips;
3. then `flat_model.py all` (RfC, RfCnoRev, CRf, tuning, TEST). Expected end ~06:30.

So in the morning, **0a is probably done**: check `studies/flat_log.txt` for "FULL RUN end".
If the session died overnight, rerun `python -I studies/flat_model.py all`; it resumes.

**0a. Finish the sim comparison (~7–8 h of compute)**
- `python -I studies/flat_model.py all`. Rf and RfRev already exist and are skipped.
- It trains C, RfC, RfCnoRev and CRf (~3.2 h), tunes beta for all 6 arms on 30 VAL clips (~2.5 h), then tests on the 89
  TEST clips (~2.5 h).
- **Check first:** `studies/flat_prep_log.txt` ends with `SIM PREP COMPLETE` and ≥ 160 usable sim episodes.
- **Option to save time:** step 1 (plug-in design on VAL with Rf) can run in parallel while the sim arms train.

## Where we are

Rf is the hidden-state model trained on real flattening clips only. Inside the tracker on 89 held-out real flattening clips (simulated tracker, pull 0.5):

| Measure | Change with Rf |
|---|---|
| Hidden error, mid | **−15.8%** (p = 3.7e-9) |
| Hidden error, start | **−28%** |
| Wrong layer, mid | **−22%** |
| cover95, mid | 0.44 → **0.08** |

Pre-set rule: **NO WIN**, because of coverage. The pull collapses the 48-member ensemble onto the model's 4 hypotheses, so the tracker becomes overconfident. See `reports/Pick-up and reverse - the idea and how to build it.md`, section 10.

## Steps

**0b. Read the sim comparison (after 0a)**
- Does the sim help? RfC or CRf vs Rf on accuracy. Does the reverse trick help? RfRev vs Rf, RfC vs RfCnoRev.
- Take the most accurate arm forward as "the model". If no sim arm beats Rf, use Rf.
- Report to the user before step 1.

**0c. Rf5: real flattening clips with 5 camera views (user, 6 Dec 22:10) (~1 h)**
- **Why:** this tests the user's "many angles" idea on real motion, separate from the sim. Rf only ever used the top view.
- **Data:** convert the 313 train clips with `hidden_model.convert_multiview`: top + 4 tilted views, the same as the sim (~20 min, CPU).
- **Training:** a new arm `Rf5`, 30k steps. The sampler picks a random view; VAL and TEST stay top view.
- **Compare with Rf:**
  - model alone on VAL (Rf 1.246 / 17.8%);
  - then in the tracker on 30 VAL clips (tuning) and on the 89 TEST clips, Wilcoxon vs Rf.
- **"Angles help" = Rf5 beats Rf on TEST VR-mid hidden (p < 0.05).** Written before running.

**Overnight 6 Dec, actual**
- **C (sim only):** NO WIN. VR-mid hidden +3.0% (worse, p = 2e-5); start −2.3%; 21–36% worse than Rf.
- **CRf (sim first, then real):** model alone on VAL 1.258 vs Rf 1.246, a tie, reached with half the real steps. Its tracker test ran at ~22:40; see `studies/flat_early_log.txt`.
- **RfC and RfCnoRev:** not trained (user). They can train tomorrow if still wanted, but they are now low priority.

**1. Spread-keeping plug-in (~2 h).** Tuned on the VAL clips only; TEST is not touched.

Candidates, all inside the enkf `constrain` hook:
- **A. Mean shift:** move every member by the same vector, beta × (nearest hypothesis − ensemble mean). The spread is unchanged.
- **B. Hypothesis-mixture resample:** members are redrawn around the K hypotheses, weighted by the model's probabilities, keeping each member's own deviation scaled by the current spread.
- **C. Pull + inflation:** today's pull, then the hidden-point spread is inflated back to its pre-pull size.

**Selection on VAL:**
- the best VR-mid + VR start median hidden error,
- among candidates with cover95 drop ≤ 0.03 versus no model on VAL.

**2. Fresh real test batch (~1 h, network only; can run during step 1)**
- The 89 flattening TEST clips have been looked at for Rf. Download about 80 flattening clips not used yet (TEST garments only, instance id % 5 == 0).
- Convert them into `flat_test2`. Untouched until step 3.

**3. Flattening verdict on `flat_test2`.** Pre-set rule, unchanged:
- wrong layer ≤ −10%;
- VR-mid hidden ≤ −3% (Wilcoxon p < 0.05);
- VR start ≤ +2%;
- cover95 drop ≤ 0.03.

Also report on the old TEST, flagged as already seen.

**4. SDK headline benchmark: 70 real folding dev clips (~2 h)**
- **Tracker:** TAPNext++ + sceptical gate (the VR headline; folding has the replay files).
- **Model:** R (trained on real folding, best val 0.600) with the chosen plug-in, beta tuned on folding VAL.
- **Optional, if time:** one model trained on folding + flattening, compared on both.
- **Rule:** the same pre-set rule. **VR-mid on real garments is the headline:** a flattening-only win does not count for the SDK.

**5. If it wins on both: SDK integration (~1–2 h)**
- Add it as an option in the SDK tracker config (for example `hidden_model="path.pt"`, `hidden_pull=…`). **Off by default** until reviewed.
- Ship the model weights and keep the plug-in code in `perception/` (not `studies/`).
- Run the tests (29 + SDK equivalence) and add a test for the option.
- Write it up; commit only if the user asks.

**6. If it does not win**
- Report which bar failed: accuracy, coverage or folding.
- Keep the model and code in `studies/`; nothing goes into the SDK.

## Open housekeeping
- `perception/camera.py` got a guard (empty depth buffer → no IndexError). `perception/filters/enkf.py` and `perception/data/vr.py` were changed earlier. Run the test suite before any commit.
- Real flattening split: train 313 / val 102 / test 89 (by garment instance). Sim: `data_dl/vrfolding/sim_crumple/*_h400.npz`, validated by `studies/sim_validate.py`.

## Outcome, 7 Dec 2026 (~11:30)

| Step | Result |
|---|---|
| 0c Rf5 (5 views) | WIN vs no model, but **no better than Rf** (mid −0.9%, p = 0.92): angles do not help |
| 1 Plug-in | **resample 0.5** chosen on VAL (Rf): mid 1.128 → 0.838, cover95 0.43 → 0.60 |
| 2–3 Fresh flattening test (90 clips) | **WIN**: −22.4% hidden (p = 3e-11), −28.3% wrong layer, start −33.6%, cover95 0.41 → 0.62. Old TEST: WIN as well |
| 4 Folding headline, dev 70, TAPNext++ + sceptical (R + resample 0.5) | **WIN**: VR-mid −8.1% (p = 0.009, better on 74%), wrong layer −14.8%, start −0.1%, cover95 0.83 → 0.85 |

**5. SDK integration (done)**
- `DeformableTracker(..., hidden_model="tshirt", hidden_pull=0.5, hidden_mode="resample")`. **Off by default.**
- Code `perception/models/hidden_state.py`; weights `perception/sdk/models/hidden_tshirt_v1.pt` (= `experiments/results/hidden_R.pt`).
- **Tests**
  - New `tests/test_hidden_state.py`: PASS. The packaged plug-in is identical to the research one (diff 0.0); the real fold runs finite; misuse is rejected.
  - Testbench: ALL PASS.
  - SDK equivalence: PASS (strict 1.8e-15, native 0.004).
  - Acceptance: 9/9 PASS.
- **Real robot fold (honesty report)**, with the model vs default: median re-observation error 2.98 vs 3.32 cm; raw 95% coverage 0.73 vs 0.66.
- **Not committed** (user decides).

**FINAL one-shot test (test_all, 208 reserved garments; 21:00):** VR-mid −8.6% (p = 7e-5), wrong layer −14.5%, start −6.8% (n.s.), cover95 0.82 → 0.85 → **WIN**. Default-on is pending the licence check of the training data (CLOTH3D-derived meshes?) and the user's decision.
