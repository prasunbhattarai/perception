# Roadmap: finish Phases 5, 6 and 7, then plan what comes next

Written 1 Dec 2026. Decision: stop iterating on the learned dynamics (it was turning in circles) and complete the
phases as planned. New ideas go to `RESEARCH_BACKLOG.md`, not into the running phase.

## Freeze rule

- **Dynamics are frozen** after the 742-T-shirt model's finalists.
  - No more model variants in Phases 5–6 (Tops retrain, see-this-frame v2, bigger model, multi-model ensemble).
  - These all move to the backlog, together with their measured results so far.
- Each remaining step follows the same ladder: validation, then pilot, then finalists. **A step is done when its result is written up and pushed, win or lose.**
- VR is the headline metric (VR-mid first). Per-dataset presets are allowed.

## Phase 5: remaining

| # | Step | What | Est. time |
|---|---|---|---|
| 5d-final | **More-data model finalists** | The 742-garment VR velocity model on the full VR test sets (208 + 208), paired with the current default (stored). Adopt it if it passes. | ~1 h compute |
| 5b | **Fold-Grammar Bank** (PHASE5_PLAN.md §3) | Fold-event detection, ≤ 4 hypotheses per fold, mechanics template for the hidden flap, sub-ensembles weighted by ≤ 6 summary measurements, wrong-layer metric. Validation tuning, then pilot, then finalists. | build 6–8 h + compute ~1 day |
| 5c | **DOT calibration** (PHASE5_PLAN.md §3) | Reveal model fitted in sim, 1/π-weighted ACI, "prior only" flag. | ~half a day |
| 5-end | **Phase 5 write-up** | PLAN.md section: all Phase 5 tables in run order, hypotheses H5.1–H5.6 pass/fail, final default and presets, scorecard Phase 0 → now. IMPLEMENTATION_PLAN status. Push. | ~1 h |

**Phase 5 total: about 3 days, about half of it unattended compute.**

## Phase 6: integration and confirmation (IMPLEMENTATION_PLAN.md §5)

- **Full factorial** over the surviving switches from Phases 2–5 (at most 2^5 = 32 configurations) on **fresh test seeds** never used before.
- **Output:**
  - the final configuration per dataset;
  - effect sizes with confidence intervals;
  - the interaction map;
  - the Pareto front of accuracy vs honesty vs runtime.
- **Not in scope:** new methods (LETKF, learned physics correction). These stay in the backlog.
- **Time:** about 10 h compute plus about half a day of setup and write-up, so about 1.5 days.

## Phase 7: real-world validation (hardware track)

**Rig (from IMPLEMENTATION_PLAN.md):**
- patterned cloth on a glass table;
- a phone above (RGB + depth: LiDAR, or Video-Depth-Anything);
- a phone below the glass, which sees the hidden underside and gives hidden ground truth;
- MediaPipe hands for the actions.

| # | Step | Who | Est. time |
|---|---|---|---|
| 7a | Capture protocol + rig checklist (what to buy/set up, camera sync, calibration target) | me | ~2 h |
| 7b | Software: video ingest, two-camera calibration, hand tracking → actions, real point tracker, ground truth from the under-table view | me | ~2–3 days |
| 7c | Pipeline test on a short dummy recording before the real capture | you + me | ~half a day |
| 7d | Real captures (~20–40 folds) | you | depends on the rig |
| 7e | Runs: final configuration + 3 key ablations, honest report | me | ~1 day |

**Only Phase 7 validates the full honest-perception chain on real cloth.** It needs your hardware; the software can be built in parallel with Phase 6.

## After Phase 7: plan the next stage

Planning starts from the backlog and the measured results:
- **Dynamics:** see-this-frame with tracker-like errors, Tops data, bigger model, multi-model ensemble, shape prior.
- **SDK packaging.**

## Status

| Step | Status |
|---|---|
| 5a quick fixes | ✅ done |
| 5d dynamics (velocity model adopted; more-data model pilot passed) | finalists pending |
| 5b Fold-Grammar Bank | 📋 next after 5d-final |
| 5c DOT calibration | 📋 |
| Phase 6 | 📋 |
| Phase 7 | 📋 |
