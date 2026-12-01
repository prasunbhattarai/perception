# Phase 5 plan: layer hypotheses and honest calibration

Written 29 Nov 2026, after Phase 4. Status: **plan only, nothing run yet.**

The original Phase 5 in IMPLEMENTATION_PLAN.md ("F11: up to 4 layer hypotheses, crossed with F1 and F5") is
replaced by this plan. The change follows two research rounds
(`reports/Hidden state of deformable objects research synthesis.md`), which showed *why* each remaining error
exists and therefore which fixes can work.

## 1. Starting point

**Default after Phase 4** (the honest-perception default):

- the Phase 2 features: silhouette, uncertainty growth, auto graph;
- the Phase 3 hybrid backbone (ParticleFormer + physics, 60/40) with the reach cap;
- point tracks with 80% re-identification after occlusion;
- the safety net (observed-particle cap + repair of broken members), if the Phase 4 check confirms it.

**Full-set results of that default** (median hidden error; × the labelled oracle; ACI 95% coverage):

| Dataset | Error | × oracle | Coverage: all hidden | Coverage: reappearing | Coverage: never reappearing |
|---|---|---|---|---|---|
| Sim | 0.274 | 1.19× | 0.96 | 0.94 | 0.97 |
| VR flat start | 0.693 | 1.08× | 0.95 | 0.93 | 0.96 |
| VR half-folded | 0.746 | 1.09× | 0.94 | 0.92 | 0.95 |
| DOT (4 sequences) | 0.354 | 1.25× | 0.66 | 0.66 | 0.21 |

These stored runs are the **reference** for every Phase 5 comparison. They are not re-run.

## 2. What is left, and why (from the research)

| # | Remaining problem | Size today | Cause (research) | What can fix it | What cannot |
|---|---|---|---|---|---|
| P1 | **Wrong layer** for hidden parts of folded cloth | 15–19% of VR association errors land on another layer; largest remaining error on folded shirts | A discrete ambiguity: several layer stackings explain the same image. It is decided by the fold *history*, not by the current image | Hypotheses over fold sequences, weighted by evidence; fold-mechanics shape of the hidden flap | A single Gaussian filter (it averages two layers into an impossible middle sheet); robust/Student-t updates (F5) |
| P2 | **Mild overconfidence on reappearing points** | coverage 0.92–0.94 (0.89 with weaker re-ID) | Geometric re-matches go through a gate centred on the filter's own prediction, so large errors are never labelled; the calibration then learns from a biased sample | Calibrate only on gate-free (appearance) re-identifications | More calibration data through the same gate |
| P3 | **Sliding along the sheet is unobservable by depth/silhouette** | patch slips; tangential uncertainty can collapse falsely | Proven: depth and silhouette carry zero information along the surface | Block their tangential corrections; keep tangential spread unless an identity, edge or seam is seen | Better matching cost alone (Gromov–Wasserstein is blind to slips) |
| P4 | **Uncertainty growth law has the wrong shape** | linear g = 1 + b·d/d0 | Error grows like d^1.5 (strip) to d² (sheet), plus a linear lever-arm term | σ(d)² = σ_b² + σ_0²·d² + κ·d³, fitted on simulated hidden truth | — |
| P5 | **DOT calibration** | 0.66 vs 0.95 target; never-reappearing points 0.21 | Which points get re-observed is a biased sample (selection bias); points never revealed cannot be checked from data at all | Weight re-observations by inverse reveal probability; a "prior only" flag with simulation-calibrated intervals for points that cannot be revealed | Bigger ensembles (the 48-member effect explains only ~3 points of the gap) |

## 3. Work packages

### 5a. Quick fixes (low risk, from the maths)

Each fix is a separate switch, off by default (stored run IDs unchanged, as in Phases 3–4).

| Switch | What it does | Tuned on | Expected effect |
|---|---|---|---|
| `growth_law="cubic"` | Process-noise growth σ(d)² = σ_b² + σ_0²·d² + κ·d³ in place of the linear rule; σ_0, κ fitted by regression of hidden error on geodesic distance d on the **sim validation** split | sim validation | small accuracy gain, better coverage far from visible cloth |
| `tangent_guard="on"` | Silhouette corrections and geometric (non-re-ID) matches may move a particle only along the surface normal until the match is confirmed for N frames; tangential spread is not shrunk by them | sim + VR-mid validation | fewer slips, honest tangential uncertainty |
| `calib_labels="appearance"` | ACI learns only from re-identifications by appearance (the 80% re-ID channel), not from geometric matches | — (no tuning) | reappearing-point coverage up from 0.92–0.94 towards 0.95 |
| `reach_observed="on"` | Safety net from Phase 4 (cap on observed particles + repair of broken members) | — | removes rare blow-ups (Phase 4 check: 1 of 1 fixed, no healthy episode changed > 5%) |

Each switch is accepted into the default only if, on the paired pilot subsets, it does not make median hidden error worse
by more than 1% on any dataset, and it improves either accuracy or calibration.

### 5b. Fold-Grammar Bank (the main experiment, problem P1)

**Idea.** Every fold is an event the system sees happening: in our data a gripper (sim) or hand (VR) grasps,
lifts, moves and releases cloth, and these actions are known (F8 = ground truth, as in all phases). A fold
creates a small, *countable* set of possible outcomes. The filter keeps one sub-ensemble per outcome and lets the
camera decide between them.

**Mechanism.**

1. **Fold event detection.** A grasp-move-release cycle whose release point is over cloth (from the filter's own
   rendering) starts a fold event. No ground-truth state is used.
2. **Hypothesis generation**, at most K = 4 per event. Candidates come from the fold grammar:
   - crease line position (the predicted crease, and one particle spacing either side);
   - how many existing layers the flap carries (1, or 2 when folding already-folded cloth);
   - for sim drag actions (kind 1): flap folded over vs dragged flat.

   Each candidate fixes the layer order deterministically. Candidates failing exact checks are dropped:
   - covering-number parity;
   - area conservation;
   - no self-intersection.
3. **Hidden flap shape per hypothesis** from the mechanics template:
   - the folded layer is the mirror image of the hidden pattern region across the crease;
   - the fold loop rises at most 0.91·ℓ_eg;
   - the layers touch down by about 3.24·ℓ_eg behind the fold edge;
   - beyond that, the layer lies one fabric thickness above the layer below;
   - ℓ_eg is the elasto-gravity length, estimated per member from visible loop heights.
4. **Sub-ensembles.** 48 members are split into K groups (e.g. 4 × 12), so the total cost of the filter update
   stays close to today's. Physics and learned prediction run on all 48 as now.
5. **Weighting.** Each hypothesis k gets weight w_k ∝ w_k · N(d_k; 0, S_k), evaluated in ensemble space
   (Woodbury identity). It uses **at most 6 summary measurements per decision** (beyond that, 48 members give
   unreliable weights):
   - top-layer identity at the fold edge;
   - covering count where measurable;
   - fold edge vs free edge;
   - silhouette area.
6. **Re-seeding.** A hypothesis whose weight stays below 0.05 for 5 frames is re-seeded from the strongest
   one (members copied, own seeded generator), so all 48 members stay useful.
7. **Output.** The mixture mean and mixture covariance, including the spread *between* hypotheses, so
   honesty covers the layer ambiguity.

**New metric: wrong-layer rate.** A hidden particle is "on the wrong layer" when its estimate is closer to a
part of the true cloth that is far from it along the cloth (surface distance > 3 spacings) than to its own true
position. Reported alongside hidden error. The Brier score of the hypothesis weights is reported where the true
outcome is known (sim).

**Data.**

- Sim protocol B: 2-action episodes; filtering starts after the first release.
- VR half-folded: real folding motions.
- Optional: generate 200 three-action sim episodes (the original plan's multi-fold set) if 2-action episodes have
  too few fold events to judge.

### 5c. DOT calibration (problem P5)

1. **Reveal model.** Fit, on simulation, the probability π that a hidden particle is re-observed later, as a
   function of features the filter has without ground truth:
   - frames hidden (τ);
   - surface distance to the nearest visible particle;
   - predicted depth below the visible surface;
   - distance to the occluder edge.
2. **Weighted calibration.** ACI updates on re-observation events are weighted by 1/π (weighted conformal,
   covariate-shift form). This assumes reveal depends only on these features (missing at random); that
   assumption is checked in sim, where all hidden truth is known.
3. **"Prior only" flag.** Particles with π below a threshold get intervals calibrated in simulation instead, and
   are flagged in the output. The SDK reports them as "physics prior, not validated by data".

**Risk:** DOT occlusions are synthetic patches, so their reveal mechanism differs from folding. The reveal model
may need DOT-specific features (patch motion) or may not transfer. That outcome would be reported as it is.

## 4. Hypotheses (written before running)

| # | Statement | Passes if |
|---|---|---|
| H5.1 | The Fold-Grammar Bank reduces wrong-layer errors | wrong-layer rate at least halved on VR half-folded; hidden error ≥ 5% better than the Phase 4 default on VR half-folded (the keep-it rule) |
| H5.2 | The bank does not hurt where there is no fold ambiguity | sim and VR flat start median hidden error not worse by > 1% |
| H5.3 | The mixture keeps honesty | ACI cov95 within 0.93–0.97 on sim and VR, including reappearing points |
| H5.4 | Gate-free calibration labels remove the reappearing-point overconfidence | reappearing coverage ≥ 0.94 on all three sim/VR sets |
| H5.5 | Selection-corrected calibration improves DOT | DOT cov95 ≥ 0.85 (from 0.66), with interval width ≤ 1.5× today's |
| H5.6 | The cubic growth law fits hidden error better than the linear rule | lower validation error of the fitted σ(d), and coverage of far-hidden points (d > 6) closer to 0.95 |

## 5. Experiments

Same protocol as Phases 3–4: tune on the validation split → pilot on the fixed 60-episode subsets (paired,
common random numbers, medians, Wilcoxon, blow-up counts) → finalists on full test sets. Resumable at episode level.

| Stage | Runs | Data |
|---|---|---|
| 5a tuning | growth-law fit (offline regression, no filter run); tangent guard N ∈ {3, 5, 10} | sim + VR-mid validation |
| 5a pilot | each switch alone, then all accepted switches together: about 5 configurations × 3 datasets | pilot subsets |
| 5b tuning | K ∈ {2, 4}; crease jitter ∈ {0, ±1 spacing}; weighting dims ∈ {3, 6} | sim + VR-mid validation |
| 5b pilot | bank on vs off (on the 5a default); bank without the mechanics template; bank with K = 1 (control: same code, no alternatives) | 3 datasets |
| 5c | reveal-model fit (sim, offline); weighted ACI and prior-only flag re-scored from **stored event logs** where possible, plus DOT runs | sim, VR, DOT |
| Finalists | the final Phase 5 default vs the Phase 4 default | full sim / VR sets, DOT 4 sequences |

## 6. Decision rules

- 5a switches: accepted per the rule in 5a.
- Fold-Grammar Bank: kept only if it passes H5.1 (≥ 5% better on VR half-folded, wrong-layer rate at least halved)
  and H5.2, H5.3, within a runtime of ≤ 2× the Phase 4 default. Otherwise it is reported as measured and dropped,
  or kept as a preset for fold-heavy tasks only, if it wins there alone (per-situation presets are allowed).
- DOT calibration: adopted if H5.5 passes and sim/VR coverage stays within 0.93–0.97. The prior-only flag is
  adopted regardless as an honesty feature, if the sim check shows its intervals are calibrated.

## 7. Compute and time (laptop RTX 4050)

Estimates use measured Phase 4 speeds (sim ~8 s, VR flat start ~8.5 s, VR half-folded ~4 s per episode) and
are padded, since earlier estimates ran 1.5–2× short.

| Package | Build | Compute | Wall-clock |
|---|---|---|---|
| 5a quick fixes | 2–3 h | 2–3 h | ~half a day |
| 5b Fold-Grammar Bank | 6–8 h | tuning ~2 h, pilot 5–7 h, finalists 5–7 h | ~1.5–2 days |
| 5c DOT calibration | ~2 h | 1–2 h | ~half a day |
| Write-up and push | 30 min | — | 30 min |
| **Total** | | | **≈ 2.5–3.5 days**, about half of it unattended compute |

If the bank needs a redesign round (as L1 and L3 did in Phase 4), add half a day to a day.

## 8. Risks

| Risk | Likelihood | What we do |
|---|---|---|
| Fold events too few or too simple in 2-action sim episodes | medium | VR half-folded is the main test; generate 3-action sim episodes if needed |
| Hypothesis weights noisy with 12 members per hypothesis | medium | ≤ 6 summary measurements per decision; shared forecast where hypotheses only differ in visibility; K = 2 fallback |
| The mechanics template does not match VR garments (sleeves, seams, creased fabric) | medium | template only initialises and regularises the flap; physics and observations dominate; ablation run measures its value |
| Reveal model does not transfer to DOT's synthetic patches | medium–high | reported honestly; the prior-only flag is still useful |
| Tangent guard slows down legitimate corrections | low–medium | confirmation after N frames; N tuned on validation |
| Old results shift | low | all switches off by default; run-ID check (122/122) and oracle reproduction (0.0 difference) as in Phase 4 |

## 9. Out of scope (deliberately)

- **Deterministic filter (LETKF) and fixed-lag smoothing:** cleaner statistics for 48 members per the research,
  but a change of the core filter. Candidate for Phase 6 integration.
- **Learned correction in place of the fixed 60/40 blend:** needs training; candidate for Phase 6.
- **Estimated actions (F8)**, real trackers and real sensors: Phase 7.
- **Cloth found already folded** (no fold history): fallback via the Flat-Folder enumeration is noted in the
  research but not built in Phase 5.

## 10. Deliverables

- Code:
  - switches in `perception/harness/config.py` (all off by default);
  - growth law and tangent guard in `perception/filters/enkf.py`;
  - `perception/filters/foldbank.py` (fold events, hypothesis generation, mechanics template, weighting);
  - reveal model and weighted ACI in `perception/calibration.py`;
  - wrong-layer metric in `perception/metrics.py`.
- Studies:
  - `studies/phase5_tune.py`, `phase5_pilot.py`, `phase5_final.py`, `phase5_dot_calibration.py`;
  - logs and JSON results under `studies/`.
- PLAN.md section with the full table in run order, hypotheses marked pass/fail, the decision and presets;
  IMPLEMENTATION_PLAN.md status; pushed to GitHub.

## 11. Results so far (29 Nov 2026)

### 5a quick fixes

Tuning on the validation split (`studies/phase5_tune.py`): the tangent guard made VR-mid 4% worse (3, 5 and 10 frames) and is **rejected**.

Pilot on the 60-episode subsets (`studies/phase5_pilot_a.py`), paired with the Phase 4 default + safety net. Each cell gives median hidden error and change, then ACI cov95:

| # | Setting | Sim | VR flat start | VR half-folded |
|---|---|---|---|---|
| — | Phase 4 default + safety net | 0.299 / 0.951 | 0.686 / 0.948 | 0.789 / 0.935 |
| 1 | Growth p = 2 | −0.7% (n.s.) / 0.954 | −0.7% (p = 0.017) / 0.950 | −1.5% (p = 0.008) / 0.941 |
| 2 | Appearance-only calibration | ±0% / 0.954 | ±0% / 0.950 | ±0% / 0.936 |
| 3 | Both | −0.7% / **0.957** | −0.2% (p = 0.037) / **0.953** | −1.5% (p = 0.007) / **0.944** |

**Decision: the Phase 5 default** = Phase 4 default + safety net + growth exponent p = 2 + appearance-only calibration labels.

- The gains are small but statistically real on VR.
- Honesty improves slightly everywhere.
- Appearance-only labels change nothing measurable at 80% re-identification, but they are the theoretically correct choice, so they are kept.

### Error breakdown (`studies/error_breakdown.py`, full test sets, stored runs)

The hidden-error share per category, for the labelled oracle and the label-free default:

| Category | Sim | VR flat start | VR half-folded |
|---|---|---|---|
| Wrong layer: estimate nearer another part of the garment (surface distance > 3) than its own truth | 10% / 14% of error (2% of points) | 58% / 60% (37–39% of points) | 62% / 67% (39–42% of points) |
| Covered, right layer | 57% / 54% | 20% / 19% | 19% / 17% |
| Uncovered, right layer | 33% / 32% | 22% / 21% | 19% / 17% |

**Error growth.** Error grows with frames hidden: VR-mid oracle 0.44 at 1–5 frames, 1.48 at 31+ frames. It also grows with surface distance to the nearest visible particle: 0.40 at 0–2, 1.13 at 6+; 40% of VR-mid hidden points are 6+ away.

**Is the wrong-layer category real?** On VR, the median gap to the nearest other part of the garment is 0.78. Wrong-layer estimates sit 0.67 off their own surface on average, against 0.24 for right-layer estimates. They have genuinely drifted towards another layer. Part of the category is still "error larger than the layer gap" in tightly stacked regions, rather than a clean discrete mix-up.

**Consequences:**

1. On real garments the dominant error is wrong-layer (about 60%). This is the same with and without labels, so it is a weakness of the estimator, not of Phase 4. It explains why VR barely moved through Phases 2–4 while sim improved a lot (only 10–14% there).
2. 5b has real headroom on VR: halving the wrong-layer error would be worth roughly 25–30% (upper bound). The bank is not expected to help sim much.
3. The second factor is the motion model, since error triples with time hidden and with distance from visible cloth. A targeted research round on learned dynamics for hidden cloth (ParticleFormer architecture and training) was started for a possible later package.

### Wrong-layer follow-ups (29 Nov 2026)

**Under-surface depth constraint** (`studies/phase5_under_surface.py`, validation): **rejected**.
- Forcing covered hidden particles at least h below the visible surface made results worse, more so the deeper the push:
  - VR-mid: +7% at h = 0.2, +20% at h = 0.6;
  - VR start: +5% / +24%;
  - sim: +9% at h = 0.2.
- Switching the depth rule on at all did not help either: mode `both` with margin +0.25 vs silhouette only.
- Reason: wrong-layer error is mostly sideways (≈ 1.1 along the surface vs ≈ 0.67 across it), so a depth rule cannot fix it.

**Wrong-layer diagnostic** (`studies/diag_layers.py`, labelled oracle hybrid, 15 + 15 VR pilot episodes):

| | VR start | VR-mid |
|---|---|---|
| Wrong-layer events with all members on the wrong part | 60% | 61% |
| … members split between the right and the wrong part | 40% | 39% |
| … members in the gap between layers | 0% | 0% |
| Motion error per step for hidden particles: ParticleFormer only | 0.180 | 0.210 |
| … physics only | 0.533 | 0.623 |
| … blend (current hybrid) | 0.182 | 0.212 |

**Consequences**
- Wrong-layer error is mainly **gradual drift** of hidden particles under the learned dynamics (about 0.2 per step, accumulating over 20–30 hidden frames). In most cases the whole ensemble ends up confidently on the wrong part.
- Physics adds almost nothing on VR: the blend ≈ ParticleFormer alone.
- The Fold-Grammar Bank's hypothesis selection addresses only the split cases (about 40%), so its expected gain is revised down.
- **Order changed:**
  - **5d (dynamics: retrain ParticleFormer) now runs before 5b.**
  - Variants: input noise 0.05 / 0.1, 10-step unroll, hidden-weighted loss, velocity input (the deployed model sees only current positions), against a retrained baseline and the deployed model.
  - Each is tested inside the Phase 5 default filter on VR validation (`studies/phase5_dynamics.py`).

### 5d results: velocity-input ParticleFormer adopted for VR (30 Nov 2026)

**Validation screen** (`studies/phase5_dynamics.py`, 8 + 8 VR val episodes, inside the 5a default; median hidden error, lower is better):

| # | Variant | Open-loop hid_err5 | VR start | VR-mid | cov95 start / mid |
|---|---|---|---|---|---|
| 1 | deployed model | 0.452 | 0.699 | 0.761 | 0.93 / 0.94 |
| 2 | retrained baseline | 0.449 | 0.675 | 0.736 | 0.94 / 0.93 |
| 3 | input noise 0.05 | 0.442 | 0.657 | 0.771 | 0.94 / 0.94 |
| 4 | input noise 0.1 | 0.440 | 0.644 | 0.737 | 0.94 / 0.94 |
| 5 | 10-step unroll, noise 0.05 | 0.449 | 0.697 | 0.771 | 0.94 / 0.93 |
| 6 | hidden-weighted loss, noise 0.05 | 0.444 | 0.644 | 0.797 | 0.94 / 0.94 |
| 7 | **velocity input, noise 0.05** | **0.424** | **0.624** | **0.718** | 0.96 / 0.94 |

- Retraining alone moves results by about 3% (row 2 vs row 1), so smaller differences are noise.
- Only the velocity input helped VR-mid; it won on 6 of 8 episodes on both datasets vs the retrained baseline.
- Bug found on the way: the PFS filter transition never passed velocity (only PF2 did). Fixed in `perception/filters/transitions.py`; no effect on models without velocity.

**Pilot** (`studies/phase5_pilot_d.py`, 60-episode test subsets, paired vs the stored 5a default): VR start −3.1% (wins 67%, p = 0.0007, cov95 0.962); VR-mid −8.4% (wins 72%, p = 0.001, cov95 0.952); no blow-ups.

**Finalists** (`studies/phase5_final_d.py`, full VR test sets, 208 episodes each, paired vs the 5a default):

| Dataset | System | Median hidden | Mean | Wins vs 5a | p | cov95 | cov95 reappearing / never | Blow-ups |
|---|---|---|---|---|---|---|---|---|
| VR start | Phase 4 finalist (reference) | 0.693 | 0.710 | 41% | 0.019 | 0.954 | 0.930 / 0.961 | 0 |
| | 5a default | 0.691 | 0.708 | | | 0.960 | 0.936 / 0.965 | 0 |
| | **5a + velocity model** | **0.659 (−4.7%)** | **0.671** | **71%** | 2.1e-12 | 0.966 | 0.938 / 0.972 | 0 |
| VR-mid | Phase 4 finalist (reference) | 0.746 | 0.866 | 43% | 0.037 | 0.943 | 0.920 / 0.949 | 1 |
| | 5a default | 0.742 | 0.773 | | | 0.953 | 0.931 / 0.959 | 0 |
| | **5a + velocity model** | **0.693 (−6.7%)** | **0.733** | **72%** | 5.5e-12 | 0.957 | 0.931 / 0.963 | 0 |

**Decision:** the velocity-input model (`experiments/results/pfvr_p5_velocity_input_noise_005.pt`, `model_use_vel=True`) is the new VR default.
- It is the largest real-garment gain since Phase 0.
- Coverage stays honest; it is slightly conservative on VR start (0.966).
- The full-set run also confirms that 5a itself is significant but small on VR (−0.3% / −0.5% median vs the Phase 4 finalist; the mean on VR-mid drops 0.866 → 0.773, mostly from the removed blow-up).

**Follow-ups (30 Nov 2026)**

- **VR velocity + input noise 0.1:** no gain over velocity + noise 0.05 on validation (open-loop 0.428 vs 0.424; VR start 0.626 vs 0.624; VR-mid 0.727 vs 0.718). Rejected.
- **Sim velocity model** (`studies/phase5_dynamics_sim.py`, same recipe as `experiments/pf_sim.py` + velocity input): open-loop hid_err5 0.309 → 0.234 (noise 0.05) / 0.244 (noise 0.1).
- **Sim pilot** (`studies/phase5_pilot_d.py`, 62 episodes, paired vs the 5a default):
  - noise 0.05: −16.6% (wins 82%, p = 1.3e-7, cov95 0.971);
  - noise 0.1: −12.4% (wins 82%, cov95 0.968).
- **Sim finalists** (`studies/phase5_final_d.py`, full sim test set, 217 episodes):

| System | Median hidden | Mean | Wins vs 5a | p | cov95 | cov95 reappearing / never | Blow-ups |
|---|---|---|---|---|---|---|---|
| Phase 4 finalist (reference) | 0.274 | 0.324 | 43% | 0.24 | 0.956 | 0.943 / 0.969 | 0 |
| 5a default | 0.273 | 0.308 | | | 0.962 | 0.948 / 0.976 | 0 |
| **5a + velocity model** | **0.232 (−14.8%)** | **0.264** | **76%** | 4.7e-18 | 0.973 | 0.963 / 0.982 | 0 |

**VR floor test** (`studies/phase5_floor.py`, 60-episode VR pilot subsets, current default filter, only the learned
transition replaced; median hidden error, change vs the current velocity model):

| Motion step | VR start | VR-mid | cov95 start / mid |
|---|---|---|---|
| hold still (no motion model) | 1.337 (+102%) | 1.370 (+92%) | 0.897 / 0.898 |
| **velocity model (current default)** | **0.663** | **0.712** | 0.962 / 0.952 |
| perfect motion + random noise 0.1 per step | 0.352 (−47%) | 0.402 (−44%) | 0.981 / 0.975 |
| perfect motion + random noise 0.05 per step | 0.327 (−51%) | 0.384 (−46%) | 0.982 / 0.975 |
| perfect motion (true displacement) | 0.320 (−52%) | 0.381 (−46%) | 0.986 / 0.973 |

- **The motion model is the VR bottleneck:** with the true hidden motion, the same filter halves VR error. The rest of the system (observation, re-ID, physics blend, guards, calibration) is good enough to get there.
- **The remaining error is systematic, not random:** unbiased per-step noise of 0.1 (about half of the model's measured per-step hidden motion error, ≈ 0.2) costs only 2–5 points. So the model's errors must be correlated over steps (a bias), and training must target that bias, not only average accuracy.
- **Today's model does real work:** it halves the error of "hold still" and covers about two-thirds of the gap from hold still to perfect.
- **About 0.32–0.38 remains even with perfect motion** (initial positions, layer assignment at the start, physics blend). That part needs shape or fold priors, not better dynamics.
- **Inference, not yet measured:** the step-to-step correlation of the model's errors.

**Filter-state (data-assimilation) training** (`studies/phase5_assim.py`, 1 Dec 2026): **rejected**.
- Recorded 18,043 filter steps (6 prior members each) on the 161 VR train garments, both protocols.
- Fine-tuned the VR velocity model, 4 epochs: (filter member state → true displacement) + clean 5-step windows.
- It learned the task (filter-state loss 0.064 → 0.056) without forgetting (clean val 0.314 vs 0.313).
- But inside the filter on VR validation: VR start −1.5% median (mean +2%, wins 38%); VR-mid +3.1% (wins 38%); open-loop hidden 0.433 vs 0.424.
- Likely reason: the floor test's "perfect motion" moves a member by the TRUE displacement of the particle, which depends on where the particle REALLY is. From a member that is already on the wrong layer, no model can infer that from the state alone. The bias is missing information, not missing training.
- This points to inputs that carry the missing information: the current frame's visible positions ("see this frame"), the gripped vertex, and more data.

**More VR training data** (`studies/phase5_data.py`, 1 Dec 2026): **wins on validation, pilot queued.**
- Downloaded 581 more VR-Folding T-shirt videos (`experiments/vrf_fetch.py`, byte ranges).
- Converted them leak-checked (`experiments/vrf_convert_train_more.py`: no garment from val/test/test_extra) into `experiments/vr/train_tshirt_big.npz`: 742 videos, 45,904 windows (×4.4).
- Same recipe as the VR velocity model, only the data changed. Results against the 161-garment velocity model:

| | 161 garments | 742 garments |
|---|---|---|
| clean val err (5-step, all particles) | 0.313 | **0.271 (−13%)** |
| open-loop hidden err5 (test windows) | 0.424 | **0.386 (−9%)** |
| VR start, in filter (8 val episodes) | 0.624 (mean 0.668) | **0.592 (−5.0%), mean 0.595 (−11%), wins 7/8**, cov95 0.96 |
| VR-mid, in filter (8 val episodes) | 0.718 (mean 0.737) | **0.687 (−4.2%), mean 0.706 (−4%), wins 6/8**, cov95 0.95 |

- The first VR change that improves BOTH the model alone and the filter, on both protocols.
- **Pilot** (`studies/phase5_pilot_data.py`, 60-episode VR test subsets, paired vs the current default): **passes on both.**
  - VR start: 0.663 → **0.600 (−9.6%)**, mean 0.665 → 0.604, wins **90%**, p = 8.7e-10, cov95 0.967, no blow-ups.
  - VR-mid: 0.712 → **0.702 (−1.4%)**, mean 0.750 → 0.722 (−3.8%), wins 65%, p = 0.018, cov95 0.952, no blow-ups.
  - The smaller VR-mid gain matches the floor test: more of VR-mid's error comes from the start state (layers at the half-way point), which better dynamics cannot fix.

**"See this frame"** (`studies/phase5_see.py`, 1 Dec 2026, 161 garments): **promising, mixed in the filter.**
- Model: the current frame's observed positions are an input (seen flag + observed minus state).
- Filter: the step is re-predicted after the observations and only hidden particles are moved by the difference (`perception/filters/enkf.py`).
- Warm start from the VR velocity model; 20 epochs.
- Open-loop hidden err5 on test windows: **0.238 with observations** vs 0.422 without (velocity model 0.424): **−44%**, the information is in the current frame.
- In filter (8 val episodes each), against the velocity model:
  - VR start: 0.608 (−2.5%), mean −1.4%, wins 6/8, cov95 0.95;
  - VR-mid: 0.642 (**−10.5%** median), mean −3.3%, wins 4/8, cov95 0.95.
- Most of the open-loop gain is lost in the filter. Likely causes:
  - the filter observations come from the label-free tracker (re-ID errors, misses), while training used clean labels;
  - the correction is applied after the physics blend and is not re-blended.
- Next:
  - retrain on the 742-garment set;
  - train with tracker-like observation errors (wrong matches, drop-outs);
  - test it with oracle observations to separate the two causes.

**"See this frame" with ORACLE observations** (`studies/phase5_see_oracle.py`, 8 + 8 val episodes, against the velocity model with the same oracle observations):
- VR start: 0.563 → **0.521 (−7.5%)**, mean −11.6%, wins 7/8.
- VR-mid: 0.651 → **0.551 (−15.4%)**, mean −5.9%, wins 7/8.
- With the tracker: −2.5% / −10.5% median, wins 6/8 and 4/8.
- **Both causes matter:**
  - tracker errors cost part of the gain (wins drop from 7/8 to 4–6/8);
  - even with perfect observations the gain is far below the open-loop −44%, so the hidden-only post-correction (physics not re-blended) also limits it.
- Next:
  - retrain on the big data with tracker-like observation errors (wrong matches, misses);
  - then try applying the see-model's prediction inside the hybrid blend instead of as a post-correction.

**Bigger VR model (decision 1 Dec 2026):** deferred until ALL new data is in (T-shirts + Tops). First run a fit check on the
more-data model (error on training garments vs new garments). Only if it UNDERFITS (training error also high) train
the wider/deeper versions (`studies/phase5_bigvr.py`).

**Rejected on VR validation (30 Nov 2026):**
- geodesic attention: VR start +0.3%, VR-mid +2.2%; sim −11.9%, kept as a sim candidate;
- sim pre-training + VR fine-tune: lr 1e-3 VR-mid +5%, lr 3e-4 +10%.

**Decision:** velocity input (noise 0.05) is the dynamics default on **sim and VR**:
- sim: `experiments/results/pfsim_p5_velocity_input_noise_005.pt`;
- VR: `experiments/results/pfvr_p5_velocity_input_noise_005.pt`;
- both with `model_use_vel=True`.

Coverage is now slightly conservative (0.957–0.973), so a re-tune of the growth exponent and coefficient on validation is a cheap follow-up.

**Next:**
- surface-aware (geodesic) attention against the wrong-layer drift;
- then 5b on top of the better dynamics.
