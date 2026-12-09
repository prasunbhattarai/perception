# Motion model: keep, replace or augment? (9 Dec 2026)

**In one line:** keep the motion model and augment it. No published model is better on buried cloth. The hidden error turns out to be **smooth** (a few numbers per frame describe most of it), but the **visible cloth cannot tell us those numbers.** The next builds are therefore:
1. the **non-crossing constraint** (passed its go-check on 3 Dec, never built);
2. a **learned low-dimensional corrector** that predicts those few numbers from the gripper motion and the filter's state.

---

## 1. What was measured (dev 70, real tracker TAPNext++ + sceptical)

### 1.1 Ceiling: perfect motion (`studies/ceiling_motion.py`)

| Run | Median hidden error, mid / start (spacings) | Wrong layer |
|---|---|---|
| none (learned motion, no hidden model) | 0.672 / 0.649 | 38% / 39% |
| shipped SDK (v2 + gates) | 0.583 / 0.560 | 33.5% / 31.8% |
| **perfect motion** (true displacement) | **0.373 / 0.359**: −36% vs shipped | **20%** |
| perfect + noise 0.1 | 0.381 / 0.382 | 21% / 22% |
| perfect + v2 | 0.406 / 0.395 (v2 slightly hurts) | 21% / 22% |

### 1.2 Where the gap is (`studies/ceiling_parts.py`; no hidden model)
"Share" = (none − arm) / (none − perfect motion).

| Oracle | What it gets from the truth | Share, mid / start | Wrong layer |
|---|---|---|---|
| EARLY | true motion during a point's first 5 hidden frames only | 34% / 30% | 33% / 35% |
| LATE | true motion after 5 hidden frames only | 41% / 45% | 32% / 30% |
| RIGID | one rigid transform of the hidden set per frame, fitted to the TRUE positions (6 numbers) | 41% / 44% | 31% / 32% |
| **LAP6** | the hidden position error projected on the 6 smoothest cloth modes (18 numbers) | **79% / 79%** | 23% / 24% |
| LAP24 | the same with 24 modes (72 numbers) | 137% / 136% | 9% / 10% |
| **LAP6V** | as LAP6, but fitted on the **visible** particles (what a real system can do) | **−55% / −85% (worse than none: +24% / +38%)** | 47% / 52% |

**How to read it (care needed):**
- **EARLY / LATE are motion oracles.** Error is created throughout a hidden stretch, not at one moment.
- **RIGID / LAP6 / LAP24 are state-correction oracles.** They fit the truth *positions* each frame, so they also remove drift that has already built up. That is why LAP24 beats perfect motion. They show the **shape of the hidden error**: it is smooth along the cloth, and 18 numbers per frame describe most of it.
- **LAP6V failed its go-check** (pre-set: ≥ 50% of LAP6's gain; got −55% / −85%). The smooth correction that fits the visible top layer pushes the buried layer the wrong way, because the buried layer is far away along the cloth (other panel, across a fold).
  - The "global low-mode analysis" step proposed by the research note (`research_notes/Motion model for hidden cloth/low_dim_model_error.md`, Algorithm 1) is therefore **ruled out**. Its low-mode bias-memory variant (Algorithm 2) is too, since it relies on the same visible fit.
  - This matches the 3 Dec finding: the camera carries almost no information about buried-cloth motion.

## 2. What the literature offers (three research notes, 8 Dec, in `research_notes/Motion model for hidden cloth/`)

**Models 2025–26** (`dynamics_2025_2026.md`)
- **No published model forecasts buried, carried cloth better than ours, and none measures it with particle identity.** The closest, ClothCast (arXiv 2611.29369), reports drift "along the surface over long horizons", our failure mode.
- **Newer general models barely beat ParticleFormer on cloth** (PointCast, Deform360). Replacing the model will not recover the 36%.
- **Useful ideas:**
  - a structured base plus a learned correction (MoRE rigid patches, PIEGraph "learned target, then physics");
  - per-member stochastic forecasts;
  - a fitted physics model as an extra ensemble member.
- Most of these papers have no public code.

**Low-dimensional model error** (`low_dim_model_error.md`)
- In data assimilation, model error is corrected in a low-dimensional, larger-scale subspace. Per-grid-point biases fail where there is no data (Li et al. 2009; ECMWF weak-constraint 4D-Var).
- Our EnKF localisation (cut-off 3 spacings) gives **zero update to 42% of hidden particle-frames.**
- The visible-fit version is now ruled out by LAP6V.

**Licence-clean data** (`licence_clean_data.md`)
- **Usable commercially:**
  - the Style3D T-shirt in newton-assets (BSD-3; already one sewn mesh);
  - GarmentCode patterns (MIT);
  - GarmentCodeData (CC BY 4.0);
  - the ClothTransformer robot subset (CC BY 4.0; no folding);
  - Flat'n'Fold and RGBench Sim2Real (CC BY 4.0; real, no hidden truth).
- **Not usable:** anything built on CLOTH3D, including VR-Folding until the authors reply.
- **Trap:** GarmentCode's own simulator is non-commercial.
- **Own generation:** about 17 h per 1,000 episodes on this laptop.

## 3. Decision

| Option | Verdict | Why |
|---|---|---|
| **Replace** with a published model | **No** | none is better on buried cloth; no code for most |
| Global low-mode correction from visible cloth | **No (ruled out today)** | LAP6V +24% / +38% worse |
| **Keep + augment** | **Yes** | see the ranked builds below |

### Ranked next builds (all untested; pass rules written before running)

| Rank | Build | Why now | Prediction | Pass rule (dev 70, real tracker, stacked on v2 + gates) | Cost |
|---|---|---|---|---|---|
| 1 | **Non-crossing constraint** (CDCPD2 side memory: each member keeps a hidden particle on the side of a nearby other-layer surface it was on) | go-check passed 3 Dec (crossed estimates = 22–23% of all hidden error); no training; independent of everything else | −5 to −10% hidden, wrong layer down | VR-mid median ≤ −3% vs v2 + gates (p < 0.05); start not worse; tail guard; wrong layer not worse | ~1 day |
| 2 | **Learned low-dimensional corrector**: a v2-style network that outputs K = 6–24 cloth-mode coefficients of the hidden error, from the filter state, last-seen positions, the gripper trajectory history and the template | LAP6 shows 18 numbers per frame would carry ~79% of the possible correction; a low-dimensional output is a strong regulariser against the blow-ups v1 had; reuses the A1 training pipeline | −3 to −8% vs v2 (low confidence; v2 alone gives ~13% vs none) | as rank 1, vs v2 + gates; open-loop check first (predicted coefficients vs truth, R² ≥ 0.3 on val) | ~1–2 days |
| 3 | **"Learned target, then physics"** in place of the fixed 60/40 blend (PIEGraph / PGRD) | strongest literature numbers for structured base + learned correction | −5 to −15% (literature, not hidden-specific) | as above | ~1 week |
| 4 | **Licence-clean data**: swap `studies/garment_sim.py` to the Style3D T-shirt, add GarmentCode variants, generate in Newton | needed for any commercial model regardless; more varied data | — (enabler) | existing sim-vs-real validity check before training | 1–2 days setup + ~17 h per 1,000 episodes |
| 5 | **Camera / observation side** (real camera, point tracker) | the ~20% wrong-layer floor remains even with perfect motion | — | — | camera purchase |

**Recommended order:** rank 1 (one day, no training) → rank 2. Start rank 4's mesh swap when the GPU is free, and keep to one heavy job at a time.

## 4. Caveats
- All runs are on dev 70, and its garments have now been used heavily for selection. Final claims need test data (test_fold2 is used once; new data needed).
- The oracle arms run without the hidden-state model. Gains on top of v2 will be smaller.
- The LAP oracles use truth positions, so 79% is the ceiling for a perfect low-dimensional *state* correction, not a forecast.
- Literature claims are as read by the research agents. Each note marks what was read in full and what was abstract only.

**Files:**
- `studies/ceiling_motion.py` and `studies/ceiling_parts.py`, with their results in `studies/results/` and logs in `studies/`;
- the three research notes in `research_notes/Motion model for hidden cloth/`.

## 5. Update 9 Dec (morning): rank 1, the non-crossing constraint, is RULED OUT
Built as an enkf `noncross` hook (`studies/noncross.py`) and stacked on v2 + gates. Results on dev VR-mid:
- **Smoke test, 3 garments:** worse (+0% to +10% gentle setting, +4% to +46% strong setting).
- **Side memory:** the remembered side matches the truth 84% of the time (1,261 pairs, 8 garments).
- **Upper bound with the TRUE side remembered (8 garments):** median +3.5% (thickness 0.1) and +12.7% (thickness 0.3) WORSE. Better on 0 of 8 garments; wrong layer up.

**Why it fails.** The error is mostly sliding along the cloth. Pushing a point to its side of the *estimated* other layer (which is itself wrong) does not move it toward the truth.

The 3 Dec go-check measured how much error sits in crossed estimates. It did not test whether un-crossing them helps. **Lesson: go-checks must test the fix, not only the error share.**

The pre-set dev grid was not run (the oracle bound made it pointless); test_fold2 was not opened. The `noncross` hook stays in enkf as a no-op when absent.

**Next:** rank 2, the learned low-dimensional corrector. Its go-check must test the fix itself: open-loop, predicted mode coefficients vs truth on val, R² ≥ 0.3, then in-filter.

## 6. Update 9 Dec (08:10): rank 2, the learned low-dimensional corrector, STOPPED at its go-check
Script `studies/lowdim_corrector.py`; log `studies/lowdim_corrector_log.txt`; results `studies/results/lowdim_corrector.json`.

**Setup**
- The network sees the filter's estimate, the used observations, last-used positions and their age, the grippers and the template.
- It predicts the K = 6 smooth (18-number) part of the hidden error.
- Training data: base filter (learned motion, no v2) on 300 training garments with real TAPNext++ replays; 14,006 frames.

**Results**
- **Held-out training garments:** R² peaked at **0.07**. Training loss fell from 0.45 to 0.01, so it memorised and did not generalise.
- **Dev 70 go-check** (pre-set GO if R² ≥ 0.30 on both): **R² 0.12 (mid) / 0.07 (start) → STOP.**
- **Hidden squared error removed:** predicted 6.6% / 4.1%, against 56% for the true smooth part. Median per-frame hidden error if applied once: −0.0% / −1.2%.

**Reading.** Together with LAP6V (the visible-cloth fit made it worse), the smooth part of the hidden error is predictable neither from the camera nor, at this data scale, from the filter state, the history and the grippers.
- That matches the 3 Dec information analysis.
- The shipped v2 model (~13% vs no model) already extracts most of what the available inputs carry.
- Caveat: 300 garments / 14k frames is small, and v2 trained on far more samples. A larger log would help somewhat, but an R² of 0.07 rising to 0.30 is unlikely.

## 7. Overall conclusion of the motion-model round (9 Dec)
- The perfect-motion ceiling (−36%) is real, but it is built from information the system does not have.
- **Four ways to get at it have now failed with data:**
  - global low-mode correction from the visible cloth (LAP6V);
  - non-crossing constraint (even with true sides);
  - learned low-dimensional corrector (R² 0.07–0.12);
  - and, from 29 Nov–3 Dec, extra motion-model inputs, smoothing, and rigid / ARAP geometry.
- Rank 3 (learned target, then physics) would use the same information, so it is not expected to break this wall. Not recommended without new information.

**Where accuracy can still come from:** new INFORMATION, not better processing of the same inputs.
1. **A real camera:** different noise and viewpoints; the ~20% wrong-layer floor is on the observation side.
2. **More, and licence-clean, training data:** Style3D / GarmentCode in Newton (needed for commercial use anyway).
3. **Task-level choices that avoid relying on buried cloth:** the ambiguity score, decide-in-sim.
