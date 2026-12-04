# Implementation and Experiment Plan: Next-Generation Hidden-State Estimation

*Plan only; nothing here is implemented yet. It builds on `INNOVATION_ROADMAP.md` (the ideas) and `PLAN.md` / `REPORT.md` (today's evidence).
All runtimes are **measured** on the RTX 4050 laptop on 26 Nov 2026, unless marked "est."*

---

## 0. The core difficulty in one paragraph

We have about 12 candidate features, and many have 2–4 variants, giving **> 10,000 possible configurations**. Features **interact**:
- some are useless alone but powerful together (**synergy**, "A and B is a killer");
- some are good alone but redundant or harmful together (**redundancy / antagonism**, "A or B, never both");
- some only make sense when another is present (**prerequisites**).

Testing one feature at a time misses all of this, and testing everything is impossible. This plan solves it in four steps:
1. **Structure:** dependency rules shrink the space before any run.
2. **Prediction:** an explicit, written interaction hypothesis matrix says which pairs to watch.
3. **Statistical design:** fractional-factorial screening estimates main effects *and* two-way interactions with about 5% of the full runs.
4. **Engineering:** a plug-in harness with common random numbers and cached outputs, so each extra configuration is cheap and comparisons are low-noise.

---

## 1. Factors: the candidate features

Each factor gets an ID, variants (levels) and a module. **Bold** marks the baseline level, which is today's best system: ParticleFormer + EnKF + kNN localisation.

| ID | Factor | Levels | Module | Source idea |
|---|---|---|---|---|
| **F1** | Free-space constraints for hidden particles | **off** / per-member projection / hinge pseudo-observation | Measurement | O1 |
| **F2** | Depth-order (layer) graph | **off** / on | Measurement / Topology | O4 |
| **F3** | Calibration | **offline quantile** / online ACI (global) / online ACI (τ-binned) / conformal PID | Uncertainty (post-hoc) | O5 |
| **F4** | Process noise | **scalar q** / heteroscedastic q(τ, d, ‖u‖) | Uncertainty (in-filter) | O6 |
| **F5** | Update rule | **Gaussian EnKF** / Student-t ensemble (EnRF-style) | Uncertainty (in-filter) | O7 |
| **F6** | Transition backbone | **learned only (PF)** / physics only (PBD) / physics + learned residual | Dynamics | O10 |
| **F7** | Material-parameter state augmentation | **off** / on | Dynamics | O10 |
| **F8** | Action source | **ground truth** / none / estimated from video (hand pinch) | Dynamics / Perception | O11 |
| **F9** | Observation model | **oracle IDs** / one-sided Chamfer / rendered depth / rendered depth + sparse anchors | Perception | O2, O3 |
| **F10** | Topology | **static kNN** / static CČC / auto-select (gap vs noise) / online pruning | Topology | O14, O15 |
| **F11** | Fold-hypothesis mixture | **K = 1** / K ≤ 4 | Uncertainty / Topology | O9 |
| **F12** | Inextensibility pseudo-observations | **off** / on | Measurement | measured today |

**Full space:** 3·2·4·2·2·3·2·3·4·4·2·2 = **110,592 configurations.**

---

## 2. Step 1: structural rules (shrink the space before running anything)

### 2.1 Hard prerequisites (a combination is invalid without its prerequisite)

| Rule | Reason |
|---|---|
| F2 = on ⇒ F1 ≠ off | The depth-order graph is built from the same free-space test |
| F7 = on ⇒ F6 ≠ learned-only | Material parameters only exist in a physics model |
| F10 = online-pruning *with depth-order edges* ⇒ F2 = on | Pruning uses layer evidence |
| F11 = K ≤ 4 ⇒ (F1 ≠ off) **or** (F9 ≠ oracle) | Without discriminating evidence, all hypotheses get equal weight, so the mixture is pure cost (see §3) |
| F8 = estimated ⇒ dataset has video (DOT, phone) | No images in our simulator; VR-Folding has hand poses instead |
| F9 = rendered depth ⇒ dataset provides or can render depth | Simulator and VR-Folding: yes (mesh); DOT: needs camera depth or a reconstruction |

### 2.2 Separable factors: evaluate "for free"

**F3 (calibration) is post-hoc.** It only reads the filter's outputs (errors, covariances, re-observation events). It does not change the filter, so:
- every F3 level can be evaluated on **stored logs** of every other configuration at near-zero cost;
- F3 never needs to be in the expensive factorial design. We cross it with *all* runs offline.
- **Requirement:** every run must log, per hidden particle, the time-ordered (estimate, covariance, τ, re-observation event) stream. Today's cache has no time order, so this logging must be added.

### 2.3 Dataset applicability (not every factor can be tested everywhere)

| Dataset | Testable factors | Not testable |
|---|---|---|
| Own simulator | all except F8 = estimated | F8 from video (no images) |
| VR-Folding | all except F8 = estimated | (hand poses exist, so F8 = GT is fine) |
| DOT (real) | all; F9 rendered depth needs a depth source | F11 (no folds) |
| Phone capture (Phase F) | all | — |

### 2.4 Effective space after the rules

Invalid combinations are removed and F3 is moved offline. About **9,000** in-filter configurations remain, still far too many. Hence the statistical design (§4).

---

## 3. Step 2: the predicted interaction matrix (written *before* testing)

**Legend:**
- **S+** synergy: the combination beats the sum of the parts. "A and B is a killer."
- **R** redundancy: either is good, both ≈ one. "A or B."
- **A−** antagonism: the combination is worse than one alone.
- **P** a prerequisite (from §2).
- **·** no strong expectation.

Stating these in advance makes the analysis confirmatory rather than a fishing trip.

| | F1 free-space | F2 depth-order | F4 hetero q | F5 Student-t | F6 physics | F7 params | F8 actions | F9 obs model | F10 topology | F11 mixture | F12 inext |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **F1** | — | P | S+ | · | · | · | · | **S+** | S+ | **S+** | **A−?** |
| **F2** | | — | · | · | · | · | · | S+ | **S+ / R** | **S+** | · |
| **F4** | | | — | R | S+ | S+ | · | · | · | R | · |
| **F5** | | | | — | · | · | · | S+ | · | **R** | · |
| **F6** | | | | | — | P / S+ | **S+** | · | · | A−(cost) | **R** |
| **F7** | | | | | | — | · | · | · | · | · |
| **F8** | | | | | | | — | · | · | · | · |
| **F9** | | | | | | | | — | · | · | · |
| **F10** | | | | | | | | | — | · | · |
| **F11** | | | | | | | | | | — | · |

### 3.1 Why each important cell is expected

| Pair | Predicted | Mechanism (hypothesis) | What would show it |
|---|---|---|---|
| **F1 × F11** | **S+ (strongest)** | Mixture hypotheses (which layer is on top) are only told apart by evidence. Free-space violations are exactly the evidence a wrong layer order produces. F11 alone has uniform weights, so its cost is wasted. | F11 alone ≈ baseline; F1 alone helps; F1 + F11 helps by more than F1 alone |
| **F1 × F9** | S+ | With oracle IDs, visible particles are already pinned, so F1 adds only hidden-layer constraints. Without IDs (Chamfer / depth), *every* particle is weakly constrained, so free space matters much more. | F1 gain larger when F9 ≠ oracle |
| **F1 × F12** | **A−?** | Both project members. The free-space push (along the view ray) and edge-length projections can fight, leading to oscillation or collapse of ensemble spread. Accuracy may still improve while calibration worsens (today, F12 alone: error 0.438 → 0.417 but coverage 0.50 → 0.36). | The combination has worse calibration than either alone. Mitigation: fixed projection order, inflation |
| **F1 × F10** | S+ | Correct layers in the state help online topology pruning. Pruning stops localisation from coupling layers, which makes F1's effect cleaner. | Gain over static topology appears only with F1 |
| **F2 × F10** | S+ *or* R | If F10 = online pruning uses F2's layer edges: synergy. If F10 = CČC (which also tries to separate layers): redundancy, as CČC becomes unnecessary once F2 exists. | CČC's benefit vanishes when F2 = on |
| **F4 × F5** | R | Both target over-confidence and heavy tails in-filter; one may suffice | Joint ≈ the better single one |
| **F4 × F3** | R (masking) | Post-hoc calibration hides in-filter calibration gains. **Judge F4 on raw calibration and sharpness, not on post-hoc coverage.** | Post-hoc coverage equal; raw calibration and sharpness better with F4 |
| **F5 × F11** | **R** | Both address multi-modality and heavy tails. A single Student-t filter may get most of the mixture's benefit at 1/K of the cost. | Mixture gain small given F5 |
| **F6 × F8** | **S+** | Physics converts *any* action, even a noisy estimated hand pinch, into plausible whole-cloth motion. A learned model given noisy actions extrapolates badly. Without actions, physics still gives gravity and inertia. | F8 = estimated hurts PF a lot, physics less; physics alone beats PF alone on DOT |
| **F6 × F7** | P + S+ | Parameter estimation adapts physics per sequence, aimed at the DOT transfer problem | Gain concentrated on DOT and cross-sequence |
| **F6 × F12** | **R** | PBD already enforces edge lengths, so F12 duplicates it, and double-counting makes the filter over-confident | F12 gain ≈ 0 with physics; calibration worse |
| **F4 × F6** | S+ | Physics' model error is structured (bending and friction mismatch). A learned heteroscedastic q can capture it. | F4 gain larger with physics |
| **F6 × F11** | A− (compute) | Physics × 48 members × K hypotheses can exceed the time budget | Runtime guardrail (§6) |

### 3.2 Three-way interactions we explicitly care about

- **F1 × F9 × F11:** the full "honest perception + occlusion evidence + layer hypotheses" chain. Expected to be the strongest combination on folded data.
- **F6 × F7 × F8:** the "physics-first dynamics" chain. Expected to fix DOT.
- **F1 × F12 × F3:** an accuracy-versus-calibration trade-off. Watch for "more accurate but dishonest".

All higher-order interactions are assumed negligible (the sparsity-of-effects principle) and are checked only in the final confirmation (§5, Phase 6).

---

## 4. Step 3: statistical design (finding interactions without testing everything)

### 4.1 Principles

1. **Common random numbers.** Every configuration sees the *same* test episodes, observation noise, occlusion masks and ensemble seeds. Differences are then paired per episode, which cuts variance several-fold. Today's paired tests already used this.
2. **Hierarchical, module-wise screening.** Interactions are expected mostly *within* modules or along the couplings in §3. So: screen within modules first, then cross only the survivors.
3. **Fractional factorial designs** (Box, Hunter & Hunter):
   - A 2^(k−p) design with **resolution V** estimates all main effects and all two-factor interactions, aliased only with 3-way and higher terms.
   - A **resolution IV** design gives clean main effects, with two-factor interactions aliased in pairs; the pairs are resolved by a small follow-up "fold-over".
4. **A fair tuning rule.** A feature can look bad only because the shared hyperparameters (q, c) were tuned for the baseline. So each configuration gets the **same tuning budget**: the same small grid on validation data. The cost is included in §6.
5. **Pre-registered primary metric, guardrails and decision rules** (§4.4).

### 4.2 Analysis model

For each dataset, per test episode e and configuration x:

  y(e, x) = μ + Σ_i β_i x_i + Σ_{i<j} β_ij x_i x_j + u_e + ε

where u_e is a random episode effect (absorbed by pairing). Estimation:
- **Main effect of A:** mean over the design of (y | A on) − (y | A off).
- **Interaction A × B,** per episode: (y_AB − y_A) − (y_B − y_0), "the extra gain of A when B is present". Tested with a Wilcoxon signed-rank test on the per-episode contrasts, plus a bootstrap 95% confidence interval.
- **Classification:**
  - S+ if the interaction is significantly beneficial;
  - R if both single effects are beneficial but the interaction is significantly *harmful*, so the combination is roughly equal to the better single one;
  - A− if the combination is worse than the better single one.
- **Multiple comparisons:** Benjamini–Hochberg at a false discovery rate of 10% for screening, and Holm at α = 0.05 for confirmatory tests.

### 4.3 Sample-size calculation (how many episodes do we need?)

From today's paired results (simulator, CČC vs kNN): mean per-episode difference 0.065, wins in 81%, so the per-episode standard deviation of the difference is roughly **σ_d ≈ 0.08** (est.).

- To detect a **main effect of 5%**, about 0.022 on a 0.44 baseline, with α = 0.05 and 80% power:
  n ≈ (1.96 + 0.84)² σ_d² / δ² = 7.84 × 0.0064 / 0.00048 ≈ **105 paired episodes**.
- An **interaction contrast** is a difference of differences, so its variance is roughly 2× (est.). Detecting a 5% interaction therefore needs about **210 episodes**, or a minimum detectable interaction of about 7% with 105.
- **Today's test set is too small:** 50 usable simulator episodes, 20 VR garments, 4 DOT sequences.
  - **Simulator:** generate **400 test episodes** (≈ 200 usable two-action folds). Cheap: about 5 minutes of generation.
  - **VR-Folding:** the 20 test garments are fixed by the split. Add **200 more videos** (≈ 1 hour of byte-range download, ≈ 0.9 GB) for 40 test garments. Treat VR as the *confirmation* dataset, where only large effects (≥ 10%) can be detected, with about 40 paired garments × 2 protocols.
  - **DOT:** only 4 test sequences, so effects are measurable per sequence and time window, but not generalisable. Use leave-one-sequence-out over all 24 clean sequences for DOT-specific factors (F6–F8).

### 4.4 Metrics and decision rules (pre-registered)

| Role | Metric | Rule |
|---|---|---|
| **Primary** | Mean hidden-particle error (folded protocols) | Keep a factor if the improvement is ≥ 5% with Holm-adjusted p < 0.05 |
| Guardrail 1 | Raw calibration error (before post-hoc) | Must not worsen by > 20% relative, unless F3 restores it on held-out data |
| Guardrail 2 | Post-hoc 95% coverage (with the chosen F3) | ∈ [0.93, 0.97] on test |
| Guardrail 3 | Runtime per frame | ≤ 2× baseline (≈ 0.1 s/frame on VR); hard cap 0.5 s/frame |
| Secondary | Hidden Hausdorff, visible error, layer-order accuracy, sharpness | Reported, not decisive |

When metrics conflict, keep the **Pareto front** (accuracy × calibration × runtime) rather than a single winner.

### 4.5 Sequential stopping

A configuration is stopped early if, after 25% of its episodes, its error is > 15% worse than baseline with p < 0.01. This saves compute on obviously bad variants.

---

## 5. Step 4: phased experiments

Each phase has **hypotheses → design → data → runs → cost → decision**. Costs use measured runtimes (§6).

### Phase 0: Infrastructure (prerequisite for everything)

**Goal:** make each new configuration cheap and every comparison fair. **No new science.**

**1. Plug-in harness.** One configuration file selects:
- the transition (PF / PBD / PBD + residual / Hu WRM);
- the observation model (oracle / Chamfer / rendered depth / + anchors);
- the constraints (free space, inextensibility);
- the localiser (graph type, taper);
- the noise model (scalar / heteroscedastic);
- the update (EnKF / Student-t / mixture);
- the calibrator (offline / ACI / PID).

The existing `p6_combined.py` functions become the first plug-ins.

**2. Common random numbers.** Seeds are fixed per (dataset, episode, role): noise, masks, ensemble. Shared by all configurations.

**3. Event logging.** Per hidden particle, the time-ordered (estimate, covariance, τ, distance to evidence, re-observation). This enables F3 offline.

**4. Result store.** One row per (configuration, dataset, episode). Columns: metrics, runtime, seed, git commit. Stored as Parquet or JSON lines.

**5. Vectorised PBD over ensemble members** (needed for F6). NumPy batching (est. 50–100 ms/frame for 48 members), or Warp/Newton on the GPU (est. ≤ 10 ms).

**6. Bigger test sets:** 400 simulator test episodes; 200 extra VR videos.

**Acceptance tests** (the harness must reproduce today's numbers within ±1%):
- simulator P6: CČC + PF + EnKF = 0.438;
- VR start: kNN = 0.712;
- DOT: Hu = 0.247.

**Effort:** about 1–2 weeks of implementation. Compute: about 1 hour, for re-running the acceptance tests.

### Phase 1: Calibration, factor F3 (offline, near-free)

**Hypothesis H1.** Online ACI driven by re-observation events reaches 95% ± 3% coverage on DOT after warm-up. Offline quantile got only 0.74.

**Design:** all 4 F3 levels × every configuration from later phases, evaluated on logs.
- Warm-up analysis: coverage as a function of the number of re-observation events.
- Bias check: compare re-observed particles against particles still hidden at the end of an episode, using simulator ground truth.

**Data:** simulator, VR, DOT.

**Cost:** minutes per configuration, offline.

**Decision:**
- Adopt the best F3 as the default calibrator for all later phases.
- If ACI fails on DOT, try per-sequence warm-start and score functions conditioned on τ and on distance to evidence.

### Phase 2: Measurement and uncertainty screening (F1, F2, F4, F5, F10-auto, F12)

**Six binary factors.** F1 = per-member projection versus off; F10 = auto-select versus static kNN.

**Design:** 2^(6−1) **resolution VI** half-fraction, **32 configurations**.
- Generator: F12 = F1·F2·F4·F5·F10.
- All 15 two-factor interactions are estimable, clear of everything except 4-way terms.
- **Constraint fix:** F2 = on with F1 = off is invalid (§2.1). Treat F2 as "nested within F1 = on". In practice that gives 24 valid runs plus 8 runs where F2 is forced off, and F2's effect is analysed only within F1 = on.

**Data:** simulator (≈ 200 usable folded test episodes) + VR (40 garments × 2 protocols).

**Key hypotheses tested:**

| Hypothesis | Statement |
|---|---|
| H2.1 | F1 main effect ≥ 15% (a strong claim) |
| H2.2 | F1 × F12 is antagonistic on calibration |
| H2.3 | F4 × F5 redundant |
| H2.4 | F2 × F10 redundant or synergistic |
| H2.5 | F10 auto-select ≥ max(kNN, CČC) on each dataset |

**Cost:** see §6, about **11 hours of compute**, one or two overnight runs.

**Decision:** keep the factors and interactions that pass §4.4. Typically 2–4 survive.

### Phase 3: Dynamics module (F6, F7, F8)

**Valid cells:**
- F6 ∈ {PF, PBD, PBD + residual};
- F7 ∈ {off, on}, only with PBD variants;
- F8 ∈ {GT, none, estimated}, with "estimated" only on DOT and phone data.

**Design:** a full factorial on the valid cells (cheap to enumerate):
- simulator: 3 × (1 or 2) × 2 (GT, none) = **10 configurations**;
- DOT: 3 × (1 or 2) × 3 = **15 configurations**.

**Prerequisites:**
- training the PBD residual model on simulator data (est. 20–30 min);
- training DOT residuals (est. 15 min);
- implementing the hand-pinch estimator from DOT images (MediaPipe on cam001; DOT hands are visible).

**Key hypotheses tested:**

| Hypothesis | Statement |
|---|---|
| H3.1 | PBD + residual beats Hu WRM on DOT (< 0.247), the current failure |
| H3.2 | F6 × F8 synergy: estimated actions hurt PF more than PBD |
| H3.3 | F7 gains concentrate on DOT across sequences (transfer) |
| H3.4 | F6 × F12 redundant; re-test F12 under physics |

**Data:** simulator + DOT (leave-one-sequence-out on 24 clean sequences for F7 and F8).

**Cost:** about 8 hours compute (est.; PBD vectorised), plus training.

**Decision:** pick the dynamics default, which may differ per scenario: hanging versus manipulated cloth.

### Phase 4: Perception module (F9) crossed with the Phase 2 winners

**Design:** F9 (4 levels) × F1 (off / on) × best-of-Phase-2 = **8 configurations**, plus an oracle-ID reference.

**Data:** simulator (rendered depth from the mesh) and VR (rendered depth from full meshes). Point-track anchors are *simulated* from ground truth with realistic dropout and noise first; real trackers come in Phase 7.

**Key hypotheses tested:**

| Hypothesis | Statement |
|---|---|
| H4.1 | The oracle → rendered-depth accuracy drop is ≤ 20% with anchors |
| H4.2 | F1 × F9 synergy: free space matters more without IDs |

**Cost:** rendered-depth likelihood per member est. 1–5 ms on the GPU with torch scatter-min, so about 6–8 hours compute.

**Decision:** the honest-perception default.

### Phase 5: Multi-modality (F11) where evidence exists

**Design:** F11 (K = 1 / K ≤ 4) × F1 (off / on) × F5 (EnKF / Student-t) = **8 configurations**, on simulator episodes with **multiple folds** (generate 200 three-action episodes) and on VR mid.

**Key hypotheses tested:**

| Hypothesis | Statement |
|---|---|
| H5.1 | F1 × F11 strong synergy; F11 alone ≈ useless |
| H5.2 | F5 × F11 redundant: Student-t gets ≥ 70% of the mixture gain |
| H5.3 | Layer-order accuracy ≥ 80% with F1 + F11 |

**Cost:** K = 4 gives a 4× filter cost, so about 6 hours.

**Decision:** keep F11 only if > 5% over F5 alone, given the cost guardrail.

### Phase 6: Integration and confirmation

**Design:** a **full factorial** over the 3–5 surviving factors from Phases 2–5, i.e. 2^5 = 32 runs at most, on **fresh test seeds** (not used in any earlier phase). Includes the best F3. This tests all 2-, 3-, 4- and 5-way interactions among the winners.

**Output:** the final configuration, a Pareto front, effect sizes with confidence intervals, and an interaction map.

**Cost:** about 10 hours.

### Phase 7: Real-world validation (separate hardware track)

**Rig:** patterned cloth, a phone above, a phone below a glass table, phone depth (LiDAR or Video-Depth-Anything), MediaPipe hands.

**Runs:** the final configuration plus the 3 ablations that matter most, on real folds, with hidden ground truth from the under-table camera.

**This is the only phase that can validate the "honest perception" chain end to end.**

---

## 6. Compute budget (what everything costs on this laptop)

### 6.1 Measured unit costs (26 Nov)

| Item | Measured |
|---|---|
| EnKF (48 members) + PF transition, simulator folded protocol | ≈ 5 s per episode (50 episodes: 250 s) |
| EnKF + PF, VR start / mid | ≈ 4.7 / ≈ 1.8 s per garment |
| EnKF + PF, DOT (300 frames, 225 particles) | ≈ 45 s per sequence |
| + inextensibility (F12) | × 1.7–2.4 |
| Hu WRM + KF | ≈ 0.2–0.5 s per episode |
| Hyperparameter tuning (6 q×c combinations on validation) | ≈ 2–4 min per configuration |
| PF training: simulator 15 epochs / VR 20 / DOT 25 | 16 / 9 / 11 min |
| Simulator data generation | ≈ 1.4 s per episode |
| VR byte-range download | ≈ 16 s per video |

### 6.2 Estimated multipliers for new features

| Feature | Extra cost per frame (est.) | Basis |
|---|---|---|
| F1 free space | +2–5 ms (48 × 225 projections + one observed-depth lookup) | trivial arithmetic |
| F2 depth order | +5 ms | sorting per pixel |
| F4 heteroscedastic q | +1 ms inference; training est. 10 min per dataset | tiny MLP |
| F5 Student-t | +10–20% (EnRF iteration) | literature |
| F6 PBD (vectorised NumPy) | +50–100 ms; Warp GPU: +5–10 ms | today's PBD at ≈ 22 ms/frame for 1 member |
| F9 rendered depth | +50–250 ms (48 renders; torch scatter) | today's z-buffer ≈ 5–10 ms/render (NumPy) |
| F11 mixture K | × K | — |

### 6.3 Phase budgets (compute hours, est.)

| Phase | Configurations | Per-configuration cost | Total |
|---|---|---|---|
| 0 Acceptance tests | 3 | 20 min | 1 h |
| 1 Calibration | offline | minutes | < 1 h |
| 2 Screening | 32 | simulator 200 episodes × 5 s ≈ 17 min + VR 80 × 3.3 s ≈ 4.5 min + tuning 3 min ≈ 25 min (+ F12 multiplier on half) | ≈ 11 h |
| 3 Dynamics | 25 | ≈ 15–25 min + training | ≈ 8 h |
| 4 Perception | 9 | ≈ 40 min (rendering) | ≈ 6 h |
| 5 Multi-modality | 8 | ≈ 45 min (K = 4) | ≈ 6 h |
| 6 Confirmation | ≤ 32 | ≈ 20 min | ≈ 10 h |
| **Total** | | | **≈ 43 h compute** ≈ 6 overnight runs |

**Comparison:**
- **naive "test everything":** ≈ 9,000 configurations × 25 min ≈ **3,750 h ≈ 156 days**;
- **one factor at a time:** ≈ 25 runs, but it misses every interaction.
- **This plan: ≈ 43 h, with all two-way interactions among the important factors measured.**

---

## 7. Engineering plan for Phase 0 (design, not code)

```
perception/
  core/
    state.py         # ensemble container: positions, (velocities), params, hypothesis weights
    transitions/     # pf.py, pbd.py, pbd_residual.py, hu_wrm.py   (interface: step(ens, action, ctx))
    observations/    # oracle.py, chamfer.py, render_depth.py, anchors.py (interface: h(ens), y, R)
    constraints/     # free_space.py, depth_order.py, inextensibility.py (interface: project(ens, obs))
    localisation/    # graphs: knn.py, ccc.py, auto.py, online_prune.py; taper.py
    noise/           # scalar.py, hetero.py
    updates/         # enkf.py, student_t.py, mixture.py
    calibration/     # offline_quantile.py, aci.py, pid.py   (operate on event logs only)
  data/              # adapters: dot.py, sim.py, vrfolding.py, coltraro.py (common episode schema)
  harness/
    config.py        # YAML/JSON config -> pipeline
    seeds.py         # common random numbers
    runner.py        # runs (config, dataset, episodes) -> result rows + event logs
    design.py        # factorial / fractional designs, validity rules from Section 2
    analysis.py      # main effects, interaction contrasts, Wilcoxon/bootstrap, BH/Holm, Pareto
  experiments/       # (existing scripts, kept for provenance)
```

**Interface contract (the key to cheap combinations):**
- Every plug-in reads and writes the same ensemble object.
- The step order is fixed: **predict → constraints → update → constraints → log**.
- The order of constraint projections is itself a recorded configuration field, because it matters for F1 × F12.

**Validity rules** from §2 live in `design.py`, so invalid combinations are never scheduled.

---

## 8. Risk register

| Risk | Phase | Probability | Impact | Mitigation |
|---|---|---|---|---|
| Harness refactor changes results | 0 | med | high | Acceptance tests at ±1%; keep old scripts |
| Re-observation bias makes ACI under-cover the permanently hidden | 1 | med | med | Bias check with simulator ground truth; score conditioned on τ |
| F1 weak because simulator depth is too clean | 2 | med | med | Add realistic depth-noise model (smoothing at folds) before Phase 2 |
| Constraint projections collapse spread (F1 × F12) | 2 | high | med | Projection order and inflation as recorded settings |
| PBD backbone too slow | 3 | med | high | Warp/Newton GPU; fewer members; modal state (O17) as fallback |
| Hand-pinch estimation fails on dark DOT images | 3 | med | med | Fall back to corner pseudo-actions; phone capture with good lighting |
| Rendered-depth likelihood too slow or too multimodal | 4 | med | med | Pixel subsampling; Chamfer fallback |
| Mixture hypothesis explosion | 5 | med | med | K ≤ 4; spawn only at detected fold events |
| Underpowered conclusions | all | med | high | §4.3 sample sizes; report confidence intervals, not just p-values |
| Overfitting to the test set through many comparisons | 6 | med | high | Fresh confirmation seeds; pre-registered rules |
| Licence problems for an SDK | 4, 7 | med | high | Permissive tools only (TAPIP3D, MediaPipe, Depth Anything, gsplat) |

---

## Status (27 Nov 2026)

| Phase | Status |
|---|---|
| 0 Harness | ✅ done; acceptance exact (0.000%) |
| 1 Calibration | ✅ done; online ACI calibrates SIM and VR without ground truth; fails on DOT (label starvation + drift) |
| 2 Screening | ✅ 96 runs + trio follow-up. Default = silhouette + uncertainty growth + auto graph (sim −12.9%, VR −3.3/−3.7%, calibrated cov95 0.96); simple-fold preset adds can't-stretch (sim −21.9%). Layer order and robust update dropped (PLAN.md §7a) |
| 3 Dynamics | ✅ GPU physics + hybrid (ParticleFormer + physics referee) + reach cap + F7 material estimation. Hybrid beats the Phase 2 default everywhere: sim −42.5%, VR −6.7/−4.0% (87–88% wins), DOT −24.8%; zero blow-ups; ACI cov95 0.96–0.97. Physics+F7 preset for calibratable cloth (DOT mean 0.300 vs Hu 0.297). Learning curve flattens in-filter after ~80 garments (PLAN.md §8) |
| 4 Perception | ✅ labels removed. Default = point tracks + 80% re-identification + safety net: 1.19× / 1.08× / 1.09× of the labelled oracle (sim / VR start / VR mid), ACI cov95 0.94–0.96; depth-only, sparse anchors, plain points rejected; perfect tracker 1.01–1.03× (PLAN.md §9) |
| 5 Layer hypotheses + calibration | 📋 planned in detail: PHASE5_PLAN.md (replaces the original F11 design; Fold-Grammar Bank, quick fixes from the research maths, DOT selection-corrected calibration) |
| 6–7 | ⏳ |

## 9. Timeline (indicative)

| Week | Work | Compute |
|---|---|---|
| 1–2 | Phase 0 harness + bigger test sets + logging | 1 h |
| 2 | Phase 1 calibration (offline) | < 1 h |
| 3 | Phase 2 screening (2 overnight runs) + analysis | 11 h |
| 4–5 | Phase 3 dynamics (PBD vectorisation, residual training, hand pinch) | 8 h |
| 6–7 | Phase 4 perception (rendered depth, anchors) | 6 h |
| 8 | Phase 5 multi-modality | 6 h |
| 9 | Phase 6 confirmation + report | 10 h |
| 10+ | Phase 7 real capture rig | — |

---

## 10. What "success" looks like at the end

1. **Interaction map:** a figure showing, for every tested pair, synergy, redundancy or antagonism, with effect sizes and confidence intervals. That answers "which combinations are killers and which cancel out" with evidence.
2. **A default configuration per scenario:** hanging cloth, manipulated cloth, folded garments. Each has measured accuracy, calibration and runtime.
3. **An SDK harness** where adding the next paper's idea means writing one plug-in and one config line. The design and analysis tools then measure its interactions with everything already there.
