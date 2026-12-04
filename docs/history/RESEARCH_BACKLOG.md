# Research backlog

Ideas from the two research rounds that are **not** in the Phase 5 plan, parked here so they are not lost.
Nothing in this file is scheduled or committed to. When a phase starts, its section is reviewed and items are pulled
into that phase's plan or left parked.

- **Source:** `reports/Hidden state of deformable objects research synthesis.md`. Numbers (#) are the ranks in its
  table of 44 ideas; the full mechanism, evidence and test are there.
- **Status:** all items are untested proposals.
- **Created:** 29 Nov 2026.
- **Problem codes:**
  - WL = wrong layer;
  - RID = re-identification after occlusion;
  - CAL = calibration / honest uncertainty on real cloth;
  - SL = in-plane sliding;
  - NS = never-seen inner layers.

## Parked from Phase 5d (dynamics frozen 1 Dec 2026, see `ROADMAP_TO_PHASE7.md`)

Measured results are in `PHASE5_PLAN.md` §11.

| Idea | Measured so far | Next step when resumed |
|---|---|---|
| "See this frame" (current-frame observations as model input) | open-loop hidden −44%; in filter −2.5% / −10.5% (tracker), −7.5% / −15.4% (oracle obs) on validation | train with tracker-like errors on the big data; feed it inside the hybrid blend instead of a post-correction |
| Tops as extra training data (673 videos downloaded to `data_dl/vrfolding/videos_top`) | not trained | convert with `experiments/vrf_convert_train_more.py`, retrain, compare with the 742-T-shirt model |
| Bigger VR model (`studies/phase5_bigvr.py`) | not run | fit check (train vs new garments) first; only if it underfits |
| Multi-model ensemble (`model_mix`, `studies/phase5_mix.py`) | 1-episode smoke only | run the validation screen |
| Geodesic attention | sim −11.9%, VR none | sim-only preset candidate |
| Sim uncertainty re-tune (growth b ×0.25–0.5) | sim up to −8.5% on validation | sim/VR-mid preset candidate (Phase 6) |
| Remaining VR error with perfect motion (0.32–0.38) | floor test | shape prior (UV diffusion, #9) / fold reasoning |

## Already taken into Phase 5 (`PHASE5_PLAN.md`)

| # | Idea | Phase 5 package |
|---|---|---|
| 1 | Prior-only flag for never-seen layers | 5c |
| 2 | Fold-grammar hypothesis bank | 5b |
| 4 | Gate-independent calibration labels | 5a |
| 5 | 1/π-weighted conformal + ACI (reveal propensity fitted in sim) | 5c |
| 9 | Fold-edge reflection + elastica template for the hidden flap | 5b |
| 10 | Tangential null-space guard | 5a |
| 12 | Revised uncertainty-growth law σ² = σ_b² + σ₀²d² + κd³ | 5a |
| 18 | Covering-number / parity / area checks on hypotheses | 5b |
| 19 | Hypothesis-weight hygiene (≤ 6 dims per decision) | 5b |
| 33 | Self-intersection validity filter | 5b |
| 37 | Finite-ensemble reference for NEES (3.347, 92.3% at nominal 95%) | reporting fix, applied in Phase 5 tables |

## For Phase 6 (integration and confirmation)

These change the core filter or the dynamics blend, so they belong where all winners are combined and confirmed
on fresh seeds.

| # | Idea | Problem | Chance (research) | Why Phase 6 |
|---|---|---|---|---|
| 14 | Deterministic filter (LETKF/ETKF) instead of the stochastic EnKF | CAL | small–moderate | core filter change; removes about 21% extra sampling noise at 48 members |
| 13 | Fixed-lag smoother reusing transform weights | RID, WL | moderate (lagged output) | needs #14; corrects a point's hidden path once it reappears |
| 15 | Localisation radius from measured correlation length (≈ 1.9ℓ) | CAL, WL | small–moderate | retune after #14 |
| 16 | Constraint projection with covariance metric (P⁻¹) instead of mass metric | CAL | small–moderate | PBD correction currently shrinks spread in the wrong directions |
| 17 | Contact as a discrete in-contact / free variable | CAL | small–moderate | calibration near the table |
| 20 | Learned or annealed blend weight / residual in place of the fixed 60/40 | all | small–moderate | the literature prefers learned residuals; needs training |
| 26 | Physics-structured hybrid covariance | CAL | small | together with #14 |
| 27 | Per-mode relaxation-to-prior-spread instead of pooled inflation | WL, CAL | small | together with the fold bank |
| 28 | Reach cap as intersection of all visible balls, (1+ε) from measured strain | NS | small | tightens the safety cap; cheap |
| 38 | Proper-score suite (stratified rank histograms, CRPS, energy score) | CAL | enabling | better honesty diagnostics for the final confirmation |
| 6 | Symmetry-group enumeration of one-spacing shifts per patch | SL | large near edges/anchors | mainly helps plain-point (L1) settings; revisit if the tracker is weak |
| 7 | Anchors (gripper-held corner) as association-cost terms | SL, RID | moderate–large | same as #6 |
| 8 | Ensemble-as-multi-hypothesis re-ID (each member samples its own match) | RID, WL | moderate–large | could close the 1.19× → 1.01× gap between our tracker model and a perfect one |

## For Phase 7 (real-world validation)

**Plan early.** These need hardware or real data, and the rig needs lead time.

| # | Idea | Problem | Chance (research) | Note |
|---|---|---|---|---|
| 39 | Hidden-layer ground-truth rig: sewn fibre-optic shape thread, EM coils, projected dots | CAL, NS | enabling | no real dataset with hidden-layer ground truth exists; without it, honesty on real cloth cannot be proven |
| 3 | Printed coded texture (random-colour pattern) | RID, CAL | could solve RID in the rig | ≥ 3 bits per patch is enough after physics gating |
| 11 | Tactile / ultrasonic / capacitive layer counting | WL | large, needs hardware | outside camera-only SDK; can be simulated first as a noisy layer-count channel |
| 21 | Tracker forward–backward error as per-track noise; soft visibility flag | RID | small–moderate | comes for free with a real tracker (CoTracker / TAPNext) |
| 22 | Information-value query placement (where to spend tracker queries) | RID, NS | small–moderate | tracker budget near folds and inside hidden regions |
| 23 | Self-supervised cycle-consistency descriptor for re-ID | RID | moderate, high risk | needs real video for training |
| 24 | Permutation synchronisation with the template as a node | RID | small–moderate | re-ID after long occlusions |
| 25 | Windowed integer program over identities (Ultrack-style) | RID | small–moderate | fixes identity swaps after fold events |

## After Phase 7 (revisit with real-data results)

| # | Idea | Problem | Chance (research) |
|---|---|---|---|
| 29 | Boundary heading from depth normals near the visibility edge | NS | small–moderate |
| 30 | Bending-to-weight ratio from visible fold-loop height (material seed) | all | small |
| 31 | "Freeze before cover": low relative noise for layers under contact | NS, SL | small |
| 32 | Hanging-cloth preset (shape nearly fixed by grasps + material) | NS | small–moderate (hanging tasks) |
| 34 | Learned pairwise "above/below" network as hypothesis proposal | WL | small–moderate; only if fold-grammar enumeration gets too large |
| 35 | Spectral matching on gated candidates | RID, SL | small |
| 36 | Tempered / flow-based updates for depth observations | WL | small |
| 40 | Non-Gaussian marginal filters, PMBM / BP-JPDA association | WL, RID | small |
| 41 | Score-based / Stein / mapping particle filters | WL | tiny–small |

## Rejected by the maths (kept for the record)

| # | Idea | Why rejected |
|---|---|---|
| 42 | Pure / partial / semi-relaxed Gromov–Wasserstein matching for slips | provably zero cost difference between the right answer and a slip |
| 43 | Functional maps / heat- and wave-kernel descriptors | flat cloth has no curvature, so the interior is featureless; only edges carry information |
| 44 | mmWave or terahertz see-through sensing | about 1 cm depth resolution vs 0.1–1 mm fabric layers |

- (2 Dec 2026, real data) Free-space constraint for tilted cameras: push hidden particles that are in front of the
  observed surface DOWN (gravity / local surface normal) instead of along the camera ray. The ray version
  (perception/data/real.py RealCameraConstraint) improved the final shape (p90 -40%) but hurt reappearance on 4/5
  RGBench folds because on a ~60 deg camera the ray is mostly horizontal. Closed after two rounds; needs new evidence.
