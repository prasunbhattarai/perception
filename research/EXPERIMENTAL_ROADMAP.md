# Experimental roadmap: prioritised experiments for hidden folded-cloth estimation

**Bottom line first.** The next week should be spent on experiments that cost hours, not on builds that cost weeks. Each one has a pass rule written before any run.

The first five experiments settle most of the open questions in `POTENTIAL_SOLUTIONS.md`:

| ID | Experiment | Direction | Effort |
|---|---|---|---|
| S2-01 | Whole garment in the filter state | D2a | hours |
| S2-02 | Task metrics and gating curves | D5 | hours |
| S1-02 | Ensemble-member drift correlation, which predicts the multi-model ceiling | D1 | hours |
| S2-03 | cov95 of the current best | – | hours |
| S4-01 | Test-set confirmation of the 3-model ensemble | D1 | ~2 h of compute |

Several experiments are designed to *disprove* our own claims:
- the second-simulator re-run of the "buried cloth is not carried" findings (S3-01);
- the oracle mode-label headroom for D9 (S2-05);
- the simple-fold residual for D3b (S1-04);
- the arithmetic check that non-crossing gives less than claimed (S2-06 mechanism check);
- the swap-the-state experiment that ties our metric to task success (S6-02).

Every number quoted as a fact comes from the notes in `research_notes/Cloth state estimation new directions/` or from the named project file. Everything labelled **Prediction** is a forecast written now, before the run.

Sibling documents: `POTENTIAL_SOLUTIONS.md` (the directions D1–D14 tested here), `MASTER_RESEARCH_REPORT.md`, `MATHEMATICAL_ANALYSIS.md`, `RESEARCH_EVIDENCE.md`, `LITERATURE_DATABASE.md`, `RESEARCH_LANDSCAPE.md`, `PRIOR_RESEARCH_REEVALUATION.md`, `RESEARCH_INDEX.md`.

---

## 0. Ground rules, metrics and costs

### 0.1 Pre-registration rules (apply to every experiment)

1. **Write it down before the first run.** The prediction, pass rule and analysis go into the script header, as the `studies/nd_*.py` scripts already do. The inventory found that pass rules were "not applied as written" before (contradiction 19) and once changed silently (contradiction 23). Neither may happen again.
2. **Dev first.** The dev set is 70 held-out T-shirts. The test set (208 garments per VR protocol) is used only for confirmation (Stage 4).
3. **Statistic and test.** The default statistic is HE (below). Use the paired Wilcoxon test over episodes, and report the share of episodes that improved. "Better" means p < 0.05 *and* the pre-registered effect size.
4. **Realistic setting.** The real tracker is TAPNext++ with the sceptical gate (gate k = 3, r_obs 0.2, front 0.5; current noise), on both protocols:
   - **VR-mid:** tracking starts at 40% of the video;
   - **VR start:** tracking starts at the flat garment.
5. **Hardware.** RTX 4050 laptop (6 GB) with 15 GB RAM. Never run more than 2 heavy jobs at once. Count a filter run and a training job as heavy.
6. **Thresholds.** A change that is small relative to retrain noise (~3% per P5 §11, inventory D8–D10) is not a result. The default effect threshold is therefore 3%.

### 0.2 Metrics (dependent variables)

| Name | Definition | Better | Where |
|---|---|---|---|
| **HE (headline)** | Median over episodes of the per-episode hidden error. In `perception/metrics.py` the per-episode value is the time-average of the per-frame mean hidden-particle Euclidean error, in particle spacings (1 spacing ≈ 4 cm). The task brief calls it "median of per-episode medians"; the code uses per-frame means, and all historical numbers use the code, so this roadmap does too | lower | existing |
| HE-med | Median over episodes of the per-episode *median* hidden error (the brief's wording), reported alongside HE for transparency. `studies/nd_revealed_log.txt` already prints it for N7 | lower | new, trivial |
| Mean-PF | Mean over hidden particle-frames (diagnostics N1–N8). Runs ~0.1–0.15 above HE | lower | existing |
| **cov95** | Per frame, the share of hidden particles whose truth lies inside the 95% ellipsoid (NEES ≤ χ²₃,₀.₉₅), averaged over frames. Target 0.95; acceptable ≥ 0.90 | → 0.95 | existing |
| **NGE (next-grasp-point error)** | At each grasp onset t_g, ‖x̂_{i*}(t_g − 1) − x_{i*}(t_g − 1)‖ for the particle about to be grasped (VR-Folding `grip_vertex_id`). Report the median over grasp onsets, all of them and hidden-only. N4 baseline (rollout): hidden median 0.48 / 0.47 | lower | new (extend `studies/nd_task.py`) |
| AURC | Area under the risk–coverage curve when acting only where the predicted spread ≤ κ. Risk is P(error > 2 cm) among the cases acted on | lower | new |
| **LOA (layer-order accuracy)** | For hidden-particle pairs (i, j) whose true positions lie on the same camera ray (lateral distance < 0.5 spacing) on different layers, the share whose estimated depth order matches the true order | higher | new |
| LCA | Layer-count accuracy at grasp points: estimated number of layers within the pinch radius against the truth | higher | new |
| **IFR (in-front rate)** | Share of hidden estimates whose camera depth is in front of the observed depth at their pixel by more than 0.1 spacing. Computable on real data. RGBench: filter 12–24% vs hold-last 2–5% (inventory §5.6) | lower | new |
| **Dcorr / A3cm** | GarmentTracking definitions on all particles. Dcorr is the per-vertex L2 error in cm via correspondence. A3cm is the share of frames with Dcorr < 3 cm. Report the simulated and real trackers separately (fixes inventory contradiction 31) | lower / higher | new |
| Crossed share | Share of hidden error carried by estimates on the wrong side of the other layer's surface (`studies/research_cross.py`). Today 22% / 23% | lower | existing |
| ρ (drift correlation) | Pearson correlation between two forecast models' hidden-particle error vectors (per particle-frame, 3-D), in the N3 semi-closed-loop rollout | lower | new |

### 0.3 Measured costs used for effort estimates

| Item | Cost | Source |
|---|---|---|
| Filter, per episode | 4–22 s (`PROJECT_REVIEW.md` P7); ~2–10 s (`SDK_DESIGN.md` §4) | the two figures disagree |
| Dev run, 70 episodes, one protocol | ≈ 5–26 min, derived from the per-episode cost | derived |
| Full VR test set, 208 garments | ~1 h per configuration per VR set | `PROJECT_REVIEW.md` P7 |
| New motion-model member (training) | ~2–4 h | `DEEP_RESEARCH_REPORT.md` §10 |
| Learned-corrector pipeline | ~4 h | `DEEP_RESEARCH_REPORT.md` §7 |
| Rollout diagnostics (`studies/nd_*.py`) | Not logged. Estimate: about an hour each on dev | estimate |

### 0.4 Baselines used throughout

| Name | Definition | HE, VR-mid | HE, VR start | Source |
|---|---|---|---|---|
| **B0** | Single reference model (672-garment velocity ParticleFormer) | 0.672 | 0.640 | `DEEP_RESEARCH_REPORT.md` §5 |
| **B1** | 3-model ensemble (current best) | 0.620 | 0.612 | same |
| **B-hold** | Hold last seen | +379% vs filter | – | DRR §4 #10 |
| **B-sota** | Guided Deformation Prior, all-surface Dcorr | 2.36 cm | – | inventory §5.7 |

All B0 and B1 numbers are on dev with the real tracker.

---

## Stage 1 — Theoretical verification

These experiments check the assumptions behind a direction before anything is built. They run on ground truth, rollouts or existing runs.

### S1-01 — Metric suite on existing runs (D8a, D5)

| Field | Content |
|---|---|
| Question | Do the new metrics (LOA, IFR, Dcorr/A3cm, NGE, HE-med) tell us something HE does not? |
| Hypothesis | B1 improves HE but not LOA (the gain is in-plane drift) |
| Independent variables | System: B0, B1 |
| Dependent variables | HE, HE-med, LOA, IFR, Dcorr, A3cm, NGE (all and hidden-only) |
| Data | Dev 70, both protocols, cached runs |
| Baselines | B0 |
| **Prediction** | B1 vs B0: LOA changes by < 2 points; IFR (sim) < 5% for both |
| Pass rule | Instrumentation: all metrics computed for 70/70 episodes and reproducible to 1e-6 on a rerun. Scientific: none |
| If it fails | Metric code bug, or VR visibility includes the hand (N4 caveat). Check before using NGE |
| Effort | 2–3 h code, plus minutes of scoring |

### S1-02 — Member-correlation measurement that predicts the multi-model ceiling (D1; falsification)

| Field | Content |
|---|---|
| Question | Does the √(ρ + (1−ρ)/M) model explain the measured −7.7%, and so predict the ceiling? |
| Hypothesis | Drift errors of the three existing models correlate at ρ ≈ 0.78 (mid) / 0.87 (start), the values implied by C1 (`own_diagnostics.md`) |
| Independent variables | Model pair (ref, rest, rest_v2); protocol |
| Dependent variables | Pairwise ρ of hidden error vectors; σ per model; predicted gain at M = 3 and M = 6 |
| Data | Dev 70; the N3 semi-closed-loop rollout (`studies/nd_shrink.py`) run per model |
| Baselines | Measured −7.7% / −4.4% |
| **Prediction** | ρ in 0.70–0.85 (mid); predicted M = 3 gain within ±3 points of 7.7% |
| Pass rule | The model passes if the gain predicted from the measured ρ and σ_j (unequal-variance formula, `POTENTIAL_SOLUTIONS.md` D1 8.3) is within ±3 points of the measured gain on both protocols. **If it fails, do not use the −10 to −12% ceiling for planning** |
| If it fails | Gains come from the analysis step (better P_hv), not from mean-error averaging. Or the rollout ρ differs from the in-filter ρ. Then measure ρ inside the filter (S2-03) |
| Effort | 3–4 h (3 rollouts plus analysis); 1 heavy job at a time |

### S1-03 — Empirical observability Gramian (D10c)

| Field | Content |
|---|---|
| Question | Does the in-plane drift lie in directions that leave no trace on visible particles? |
| Hypothesis | Most of the hidden error energy lies in near-null directions of W, so observation-side fixes cannot reach it |
| Independent variables | Model (ParticleFormer deterministic; PBD); window length (10, 30 frames); perturbation basis (particle, patch-rigid) |
| Dependent variables | Share of ‖e‖² in eigen-directions with λ < 10⁻³ λ_max; unobservability index 1/λ_min |
| Data | Dev, 20 windows sampled from long hidden stretches |
| Baselines | None (diagnostic) |
| **Prediction** | ≥ 70% of in-plane hidden error energy lies in near-null directions for ParticleFormer; PBD gives a different share (model dependence) |
| Pass rule | "Observation-side limit confirmed" if ≥ 70% for both models. If < 40%, observation-side work (D2b, D7b, D13) is upgraded |
| If it fails | The model couples hidden to visible more than expected, so better observations could help. If the two models disagree, the Gramian reflects model artefacts (expected pitfall, `distributional_dynamics_hybrid_filters.md` (C)) |
| Effort | ~1 day (`data_assimilation_model_error.md` §6) |

### S1-04 — Simple-fold model residual on VR-Folding ground truth (D3b; falsification)

| Field | Content |
|---|---|
| Question | Can (fold sequence, fold lines, pose) plus a small residual describe folded T-shirts in VR-Folding? |
| Hypothesis | The residual is large: slack, sleeves, and N1/N6 decoupling |
| Independent variables | Number of folds k (1–3); fit method (exhaustive over lines, then least squares) |
| Dependent variables | Hidden-particle residual RMS and median after the best fit, per frame |
| Data | Dev ground truth, frames after each completed fold |
| Baselines | Today's hidden error 0.62–0.67 |
| **Prediction** | Median hidden residual > 0.5 spacings on most frames → D3b fails |
| Pass rule | Go if the median hidden residual ≤ 0.35 spacings on ≥ 60% of frames |
| If it fails | D3b dropped; keep D3a (side memory only) |
| Effort | 1–2 days (extend `studies/nd_fold_grid.py`) |

### S1-05 — Context-conditioned bias go-check (D10b; falsification)

| Field | Content |
|---|---|
| Question | Is there a learnable conditional bias b(c) in hidden forecast errors, which N3's global rescaling could not see? |
| Hypothesis | No. Errors are unbiased given context too |
| Independent variables | Context set c (time hidden, distance to hand, hand speed, depth in stack) |
| Dependent variables | Cross-validated change in hidden rollout Mean-PF after subtracting b̂(c) |
| Data | Training-episode rollouts to fit; dev to test |
| Baselines | N3 rescaling +0.0% / +0.4% |
| **Prediction** | < 2% improvement |
| Pass rule | ≥ 3% on both protocols → build D10b |
| If it fails | Confirms N3: the error is information-limited scatter, so drop D10b |
| Effort | Half a day |

### S1-06 — Are hidden-patch ensemble clouds arc-shaped? (D12)

| Field | Content |
|---|---|
| Question | Does Cartesian averaging of members cut chords through arc-shaped spreads on carried patches? |
| Hypothesis | Only for long-hidden carried patches |
| Independent variables | Time hidden (bins 11–20, 21–40, 41+) |
| Dependent variables | Ratio R = (Cartesian ensemble-mean error) / (error of the SE(3)-mean reconstruction) |
| Data | Dev, B1 member dumps (`enkf.py` `inspect` hook) |
| Baselines | R = 1 |
| **Prediction** | R ≤ 1.05 in all bins |
| Pass rule | R ≥ 1.10 in any bin with ≥ 10% of hidden error → build D12 |
| If it fails | Spread is not rotational; drop D12 |
| Effort | Half a day |

### S1-07 — Does today's spread grow with carried distance as the error does? (D4 target check)

| Field | Content |
|---|---|
| Question | Is B1's spread already proportional to carried distance (error ≈ 14% of it, N3)? |
| Hypothesis | Spread grows more slowly than error for long carries (under-dispersion) |
| Independent variables | Carried-distance bin |
| Dependent variables | Spread/error ratio per bin, before ACI |
| Data | Dev, B1 runs |
| Baselines | DRR §2.1: error/spread 0.94 at wrong-layer events |
| **Prediction** | Ratio spread/error falls from ≈ 1 (short carries) to ≈ 0.6–0.8 (longest carries) |
| Pass rule | If the ratio is in [0.8, 1.25] in every bin, D4's calibration motive is void and D4 must justify itself by decorrelation alone (S2-11) |
| If it fails | – |
| Effort | 2 h |

### S1-08 — How often is the grasp point in a multi-layer stack? (D5, D7a task relevance of L2)

| Field | Content |
|---|---|
| Question | Is layer count at the grasp a frequent issue in VR-Folding? |
| Hypothesis | A sizeable share of grasps land on ≥ 2 layers |
| Independent variables | Protocol; fold index |
| Dependent variables | Share of grasp onsets with ≥ 2 layers within pinch radius (0.5 spacing) in ground truth |
| Data | Dev ground truth, grasp onsets (202 mid / 390 start, N4) |
| Baselines | None |
| **Prediction** | 20–50% of grasps on second and later folds |
| Pass rule | If < 10%, deprioritise LCA and D7a for VR-Folding |
| If it fails | – |
| Effort | 2–3 h |

### S1-09 — When do crossings happen? (D3a assumption check)

| Field | Content |
|---|---|
| Question | Do estimates cross a layer during the hidden stretch, or already at the moment of hiding? |
| Hypothesis | Mostly during the hidden stretch (otherwise the side memory stores the wrong side) |
| Independent variables | Time since hiding |
| Dependent variables | Share of crossed estimates whose side was correct at hiding |
| Data | Dev, B1 member dumps |
| Baselines | DRR §6 caveat |
| **Prediction** | ≥ 60% were on the correct side at hiding |
| Pass rule | < 40% → the side memory must be initialised from ground-truth-free evidence (D2b panel labels) before D3a is worth building |
| If it fails | – |
| Effort | 3 h |

---

## Stage 2 — Minimal prototypes (ordered by cost and value; hours first)

### S2-01 — Whole garment in the filter state, template initialisation (D2a) ★ first

| Field | Content |
|---|---|
| Question | Does putting all 225 particles in the state reproduce N7's rollout gain inside the real-tracker filter? |
| Hypothesis | Yes on VR start, where the template initialisation is realistic |
| Independent variables | State set (tracked subset V₀ vs all 225); protocol |
| Dependent variables | HE on the *same tracked particles* as B0; HE on never-seen particles (new output); cov95; runtime |
| Data | Dev 70, real tracker |
| Baselines | B0. Then repeat on B1 as S2-04 |
| **Prediction** | VR start −3% to −6%; VR-mid −1% to +1% (template initialisation of half-folded cloth is wrong) |
| Pass rule (pre-registered in `own_diagnostics.md` N7) | ≥ 3% HE on VR start, p < 0.05; VR-mid not worse (≤ +1%) |
| If it fails | The rollout gain came from the oracle-perfect observations or overlaps the EnKF's localisation gain (N3 side result: localisation is worth ~11%). Keep D2a for SDK coverage only, and fall back to S3-02 (completion prior) only if VR-mid shows a gain with oracle initialisation |
| Effort | 2–4 h code + 2 dev runs (≈ 10–50 min) |

### S2-02 — Task metrics and gating curves (D5)

| Field | Content |
|---|---|
| Question | Is the ensemble spread a usable confidence for the task variables? |
| Hypothesis | Spread ranks next-grasp-point error well enough to gate |
| Independent variables | System (B0, B1); threshold κ |
| Dependent variables | NGE (median, all and hidden), AURC, Spearman(spread, error) on grasp targets |
| Data | Dev 70, cached runs |
| Baselines | N4 rollout NGE 0.48 / 0.47 (hidden) |
| **Prediction** | Spearman 0.3–0.5; B1 NGE ≤ B0 NGE |
| Pass rule (falsification) | Spearman ≥ 0.3 → gating is viable. Otherwise gating with today's spread is not useful, and D4 or calibration must come first |
| If it fails | Spread reflects long-hidden drift while NGE is dominated by briefly hidden points |
| Effort | 3–4 h |

### S2-03 — cov95 of the 3-model ensemble, plus in-filter member drift logging (D1)

| Field | Content |
|---|---|
| Question | Is B1 still calibrated, and what is ρ between model groups *inside* the filter? |
| Hypothesis | cov95 ≥ 0.90; in-filter ρ close to the rollout ρ (S1-02) |
| Independent variables | System B1 |
| Dependent variables | cov95 (hidden), in-filter between-group ρ |
| Data | Dev 70 |
| Baselines | P5 finals cov95 0.957 (VR-mid), 0.966 (VR start); real trackers at face value 0.74–0.93 |
| **Prediction** | cov95 0.90–0.96 |
| Pass rule | cov95 ≥ 0.90 on both protocols (also the S4-01 condition) |
| If it fails | Re-tune ACI before any further ensemble work |
| Effort | 1–2 h (rerun with the `inspect` hooks) |

### S2-04 — Full state × multi-model (D2a × D1)

| Field | Content |
|---|---|
| Question | Do D2a and D1 add up? |
| Hypothesis | Roughly additive |
| Independent variables | 2×2: state set × ensemble (B0/B1) |
| Dependent variables | HE, cov95 |
| Data | Dev 70 |
| Baselines | B1 |
| **Prediction** | VR start ≈ −3% to −5% vs B1 |
| Pass rule | ≥ 2% vs B1 on VR start, p < 0.05, VR-mid not worse |
| If it fails | The models' context failure was what made them diverse (ρ rises with D2a). Check ρ |
| Effort | 1 h once S2-01 passes |

### S2-05 — Oracle mode-label headroom (D9; falsification)

| Field | Content |
|---|---|
| Question | If we knew each hidden particle's mode (left behind / carried / intermediate), how much would the forecast improve? |
| Hypothesis | Little, because a third of the mass is intermediate and the model already uses hand inputs |
| Independent variables | Forecast for hidden particles: model only vs mode-conditional with TRUE mode label (static → zero step; carried → nearest-hand step; intermediate → model step) |
| Dependent variables | Mean-PF in the N3 semi-closed-loop rollout |
| Data | Dev 70; labels as in `studies/nd_modes.py` |
| Baselines | Rollout reference 0.948 / 0.901 (N3, N7 A0) |
| **Prediction** | −3% to −8% |
| Pass rule (pre-registered) | ≥ 10% on both protocols → build the learned switching prior, which must then recover ≥ 1/3 of the headroom |
| If it fails | Drop D9. Modes exist but do not carry forecast value beyond the model's inputs |
| Effort | Half a day |

### S2-06 — Non-crossing side memory (D3a)

| Field | Content |
|---|---|
| Question | Does per-member side memory reduce hidden error? |
| Hypothesis | Yes, but by less than the crossed share. Our arithmetic gives ~2.4% if only the normal component is fixed (`POTENTIAL_SOLUTIONS.md` §8) |
| Independent variables | Constraint on/off; thickness h (0.02, 0.05 spacings); r_near (1.0, 1.5) |
| Dependent variables | HE, crossed share, LOA, cov95 |
| Data | Dev 70, real tracker, on B1 (and with D2a if S2-01 passed) |
| Baselines | B1 |
| **Prediction** | HE −2% to −6% (DRR §10 predicted −5% to −10%); crossed share −50% or more; LOA +5 to +15 points |
| Pass rule | ≥ 3% HE on VR-mid, p < 0.05, VR start not worse, cov95 ≥ 0.90. **Mechanism check:** the crossed share must fall by ≥ 50% |
| If it fails | Crossed share falls but HE does not → in-plane error dominates (the own inference is confirmed); keep D3a only for LOA. Crossed share does not fall → wrong side memory (see S1-09) or projection bug |
| Effort | 0.5–1 day + 2–4 dev runs |

### S2-07 — Diverse ensemble members screened by correlation (D1, D11 as candidate)

| Field | Content |
|---|---|
| Question | Which new members decorrelate, and does M = 6 beat M = 3? |
| Hypothesis | Members trained on different data or representation have ρ < 0.78; seed-only members have ρ > 0.85 |
| Independent variables | Candidate: seed, disjoint-data half A/B, blend 80/20 and 30/70, ClothCast-style rigid + residual, PBD-only |
| Dependent variables | Rollout ρ vs reference; individual Mean-PF; then HE of the chosen 6-model ensemble |
| Data | Dev 70; training on the 672 training garments |
| Baselines | B1 |
| **Prediction** | Under the ρ model (C1), M = 6 gives about −2 points further (−9.7% vs B0) if the new members match ρ = 0.78. Disjoint-data members show the lowest ρ |
| Pass rule | Admit a member only if ρ < 0.85 and individual error ≤ 1.05 × B0. The ensemble passes if ≥ 1.5% better than B1 on VR-mid, p < 0.05, cov95 ≥ 0.90 |
| If it fails | All candidates have ρ ≈ 0.8 or more → the shared component b dominates (same Obi data). Diversity then needs new data (Stage 3 second simulator) |
| Effort | Each new model ~2–4 h training (one training job at a time, plus at most one filter run); correlation screen ~1 h per candidate; 1–2 days total |

### S2-08 — Learned corrector, open-loop (D10a)

| Field | Content |
|---|---|
| Question | Is there a learnable systematic residual in the filter output? |
| Hypothesis | Small (N3: unbiased on average) |
| Independent variables | Corrector on/off (reporting only) |
| Dependent variables | HE, cov95 |
| Data | Out-of-fold filter outputs on training garments; dev to test (`studies/refine_pipeline.py`) |
| Baselines | B1 (or the configuration current at run time) |
| **Prediction** | −2% to −8% (DRR §7) |
| Pass rule | ≥ 3% HE on VR-mid dev, p < 0.05 |
| If it fails | Confirms N3. Close D10a |
| Effort | ~4 h compute (resumable) |

### S2-09 — Oracle association headroom (D13)

| Field | Content |
|---|---|
| Question | How much of the real-tracker penalty would perfect rejection of wrong identities remove? |
| Hypothesis | Most of the +7% / +16% that remains after the gate |
| Independent variables | Gate: sceptical gate vs oracle (drop exactly the tracks whose identity is wrong); cloth pattern vs plain |
| Dependent variables | HE |
| Data | Dev 70, cached tracker outputs |
| Baselines | B1 with the sceptical gate |
| **Prediction** | −4% (pattern) to −10% (plain) |
| Pass rule | ≥ 3% on the pattern cloth → build soft association. Otherwise drop D13 |
| If it fails | The remaining penalty comes from missed points (no tracks), not wrong ones |
| Effort | Half a day |

### S2-10 — Re-open confounded closures (D14)

| Field | Content |
|---|---|
| Question | Were "see-this-frame", training input noise and geodesic attention rejected because of the test setup? |
| Hypothesis | At least one gives ≥ 3% under fair conditions |
| Independent variables | (a) see-this-frame retrained with realistic noise σ ≈ 0.18 on moving points (vs 0.029 before) and fixed post-correction plumbing; (b) training input noise 0.1; (c) geodesic attention on the 672-garment velocity model |
| Dependent variables | HE |
| Data | Dev 70 |
| Baselines | B1 |
| **Prediction** | (a) −2% to −6%; (b) −1% to −4%; (c) ±2% (noise) |
| Pass rule | ≥ 3% HE, p < 0.05, either protocol not worse |
| If it fails | The original closure is confirmed under fair conditions |
| Effort | Each: one retrain (~2–4 h) + dev runs; 1–2 days total |

### S2-11 — Distributional (CRPS) retrofit of ParticleFormer (D4)

| Field | Content |
|---|---|
| Question | Do sampled forecasts decorrelate members and calibrate spread? |
| Hypothesis | Two samples' drift correlation ρ_s < 0.78; spread tracks error by carried distance |
| Independent variables | Noise placement (global 32-d vs per-patch); AR(1) φ (0, 0.9, 0.99); unroll k (1, 5) |
| Dependent variables | Train-time: spread/error per carried-distance bin, ρ_s. In-filter: HE, cov95 |
| Data | 672 training garments; dev 70 |
| Baselines | B1 |
| **Prediction** | ρ_s 0.6–0.85; HE −1% to −5%; cov95 closer to 0.95 before ACI |
| Pass rule | Train-time: spread/error in [0.8, 1.25] in every bin and ρ_s < 0.78. In-filter: ≥ 3% HE on VR-mid, p < 0.05, cov95 ≥ 0.90 |
| If it fails | ρ_s ≥ 0.9 → samples are noise around the same drift; D4 reduces to inflation. Drop it |
| Effort | 1–2 days (training at halved batch to fit 6 GB) |

---

## Stage 3 — Controlled evaluation

### S3-01 — Second-simulator re-run of N1, N3, N6 and the floor test (D8b; falsification of "buried cloth is not carried")

| Field | Content |
|---|---|
| Question | Are our "fundamental" findings about buried motion Obi artefacts? |
| Hypothesis | Under normal gravity and stronger contact iterations, buried cloth follows the covering layer more than in VR-Folding |
| Independent variables | Simulator: VR-Folding (Obi) vs own GPU PBD (`perception/filters/pbd.py`, 217 sim episodes, square cloth) with (i) default settings and (ii) high friction (µs 1.0) and more contact iterations; a non-PBD simulator (Newton VBD / Genesis, inventory J9) if it runs |
| Dependent variables | N1 relative/own motion ratio and cover-transfer error; N3 β; N6 slip ratio vs acceleration; perfect-motion floor share |
| Data | Own-simulator folds with hidden ground truth |
| Baselines | VR-Folding values: N1 ratio 0.81 / 0.77; N3 β 0.988; N6 slip 0.63 → 0.57 |
| **Prediction** | Own PBD reproduces decoupling (ratio > 0.5) because it shares the PBD family. A non-PBD simulator shows a lower ratio (< 0.5) |
| Pass rule (falsification) | If any second simulator gives a cover-transfer error *below* its filter error (the reverse of N1), the claim "buried cloth is not carried" is simulator-conditional. Then the friction-slaving prior (not recommended on VR) must be re-tested as a D1 member |
| If it fails | Results are the same everywhere → the findings are more general, though still unvalidated on real cloth |
| Effort | 1–3 days (own simulator); a non-PBD simulator adds days |

### S3-02 — Completion-prior initialisation for mid-manipulation starts (D2a)

| Field | Content |
|---|---|
| Question | Can never-seen particles in a half-folded start be initialised well enough to keep N7's VR-mid gain? |
| Hypothesis | A learned completion prior recovers ≥ half the gap between template initialisation and oracle initialisation |
| Independent variables | Initialisation: template-unfold / completion prior (one draw per member) / oracle truth |
| Dependent variables | HE on tracked particles; never-seen error; cov95 |
| Data | Train the prior on VR-Folding training episodes; test on dev VR-mid |
| Baselines | S2-01 configuration |
| **Prediction** | Oracle −8% to −12%; completion prior −3% to −6%; unfold ±1% |
| Pass rule | Completion prior ≥ 3% better than template-unfold, p < 0.05, cov95 ≥ 0.90 |
| If it fails | Mid-manipulation never-seen cloth stays "prior only" in the SDK contract |
| Effort | 2–4 days |

### S3-03 — Robustness of winners to tracker and cloth texture

| Field | Content |
|---|---|
| Question | Do Stage 2 winners hold for plain cloth and the simulated tracker? |
| Hypothesis | Forecast-side gains (D1, D2a, D3a) are tracker-independent |
| Independent variables | Tracker (simulated / TAPNext++), cloth (pattern / plain), winner on/off |
| Dependent variables | HE |
| Data | Dev 70 |
| Baselines | Plain + gate: 0.761 / 0.718 (inventory §5.1) |
| **Prediction** | Relative gains within ±2 points across conditions |
| Pass rule | A winner is "robust" if it is ≥ 2% better in all four conditions |
| If it fails | The gain depends on the observation regime; the SDK presets must differ (user-approved per-scenario presets) |
| Effort | 4 conditions × 2 protocols × dev ≈ 1.5–7 h |

### S3-04 — Oracle canonical observations with the real tracker (D2b; settles the disagreement over its size)

| Field | Content |
|---|---|
| Question | Does drift-free identity on revealed surface help under the real tracker, as DRR predicted (−5% to −15%)? |
| Hypothesis | Gain under the real tracker is larger than N7's perfect-observation −3% |
| Independent variables | Canonical pixel observations off / on (true NOCS + 0.2-spacing noise + 5% random panel flips); K pixels per frame (100, 200) |
| Dependent variables | HE, never-seen error, LOA |
| Data | Dev 70, real tracker |
| Baselines | Best configuration so far |
| **Prediction** | −3% to −7% |
| Pass rule | ≥ 5% HE on VR-mid → train the canonical network. Otherwise drop D2b except for never-seen coverage |
| If it fails | Identity is not the bottleneck under the real tracker; the remaining penalty is forecast-side |
| Effort | 1 day |

### S3-05 — Oracle oblique view (D7b)

| Field | Content |
|---|---|
| Question | Does a second, oblique camera reduce hidden error, not only coverage? |
| Hypothesis | Small HE gain; N5 coverage +~7 points per oblique view |
| Independent variables | Views: top / top + 1 oblique (45°) / top + 4 obliques; re-ID rate for oblique tracks (44%) |
| Dependent variables | HE, IFR |
| Data | Dev 70; visibility from the renderer (`perception/render.py`), or VR-Folding's 4-view renders |
| Baselines | Best configuration |
| **Prediction** | One oblique view −2% to −5%; four views −4% to −8% |
| Pass rule | One oblique view ≥ 5% → plan hardware. Otherwise extra views are an identity aid only |
| If it fails | Mid-stack burial (N5) dominates |
| Effort | 2–3 days |

### S3-06 — Simulated tactile layer count at grasps (D7a)

| Field | Content |
|---|---|
| Question | Does a ReSkin-accuracy layer-count observation at grasps improve layer metrics? |
| Hypothesis | LCA improves strongly; HE barely |
| Independent variables | Tactile on/off; confusion matrix (ReSkin Table I / DenseTact-like 98%) |
| Dependent variables | LCA, LOA near the grasp, HE |
| Data | Dev 70, grasp onsets |
| Baselines | Best configuration |
| **Prediction** | LCA errors −40% to −60%; HE change < 1% |
| Pass rule | LCA errors halved → keep D7a in the sensing plan. HE is not the criterion |
| If it fails | Member reweighting degenerates with 48 members → use a constraint instead of weights |
| Effort | Half a day to 1 day |

### S3-07 — Value of a "peek" in the own simulator (D6; falsification of EIG usefulness)

| Field | Content |
|---|---|
| Question | Does an information-gain score predict which reveal action reduces hidden error most? |
| Hypothesis | Predicted EIG correlates with realised error drop |
| Independent variables | Action at a fixed time: none / random corner lift (5 cm) / EIG-chosen lift among 8 candidates |
| Dependent variables | Hidden error after the action on the revealed region and overall; Spearman(EIG, realised drop) |
| Data | Own PBD simulator with robot actions (square cloth; T-shirt if a mesh is added) |
| Baselines | No action; random action of equal cost |
| **Prediction** | Spearman 0.3–0.6; EIG-chosen drop 1.2–2× random |
| Pass rule | Spearman ≥ 0.4 **and** EIG-chosen drop ≥ 1.5× random |
| If it fails | The forecast cannot predict post-action visibility → use hand-designed reveal primitives with D5 gating only |
| Effort | 2–4 days |

### S3-08 — Cross-category check (generalisation, W9)

| Field | Content |
|---|---|
| Question | Do winners carry over to other VR-Folding categories (Tops, Pants, Skirts)? |
| Hypothesis | Relative gains hold; absolute errors are worse |
| Independent variables | Category; winner on/off |
| Dependent variables | HE |
| Data | VR-Folding other categories (dev-sized subsets) |
| Baselines | B1 on each category |
| **Prediction** | Relative gains within ±3 points of T-shirts |
| Pass rule | ≥ 2% in ≥ 2 of 3 categories |
| If it fails | Gains are T-shirt-specific; the SDK needs per-category models (D17 history) |
| Effort | 1 day |

---

## Stage 4 — Comparative evaluation

### S4-01 — Test-set confirmation of the 3-model ensemble (D1)

| Field | Content |
|---|---|
| Question | Does −7.7% / −4.4% on dev hold on the 208-garment test sets? |
| Hypothesis | Yes, slightly smaller (dev selection) |
| Independent variables | B0 vs B1 |
| Dependent variables | HE, HE-med, cov95, NGE, LOA, IFR |
| Data | VR-Folding test, 208 per protocol, real tracker (and simulated tracker where available) |
| Baselines | B0 |
| **Prediction** | −4% to −8% (DRR §10 rank 1) |
| Pass rule (DRR §10) | ≥ 3% on VR-mid test, p < 0.05, VR start not worse, cov95 ≥ 0.90 |
| If it fails | Dev selection effect: re-select members by ρ (S1-02/S2-07) rather than by dev HE |
| Effort | ~1 h per configuration per VR set → ~4 h (2 configurations × 2 sets), one heavy job at a time |

### S4-02 — Factorial of the passed components (combinations)

| Field | Content |
|---|---|
| Question | Which combination of the passed components is best, and do they interact? |
| Hypothesis | D1 × D2a additive; D1 × D4 sub-additive (spread overlap); D3a independent |
| Independent variables | 2^k design over the passed components (expected: D1, D2a, D3a; plus D4 / D13 / D14 items if they pass), via the harness factorial support (`perception/harness/design.py`) |
| Dependent variables | HE, cov95, LOA, NGE; interaction terms |
| Data | Dev first; then test for the top 2 configurations |
| Baselines | B1 |
| **Prediction** | Best combination −8% to −15% vs B1 on VR start (D2a-driven), −4% to −10% on VR-mid |
| Pass rule | The best configuration on dev is confirmed on test with ≥ 3% vs B1 (VR-mid or VR start), the other protocol not worse, cov95 ≥ 0.90 |
| If it fails | Interactions cancel (for example, D2a raises ρ): keep the simpler configuration |
| Effort | Dev: 2^k × 2 protocols × 5–26 min (k = 3 → ~1.5–7 h). Test: ~4 h |

### S4-03 — Calibration and task comparison across configurations

| Field | Content |
|---|---|
| Question | Do HE winners also win on calibration and task metrics? |
| Hypothesis | Not always: D3a helps LOA most, D1 and D2a help HE most |
| Independent variables | Configurations from S4-02 |
| Dependent variables | cov95 (split: reappearing / never-reappearing), AURC, NGE, LOA, LCA, IFR |
| Data | Dev and test runs from S4-02 |
| Baselines | B1 |
| **Prediction** | Rank correlation between HE and NGE across configurations 0.3–0.7 |
| Pass rule | Descriptive. The SDK default is the configuration that is not worse than B1 on any metric and best on HE. A different preset is allowed per situation (user-approved per-scenario presets) |
| If it fails | – |
| Effort | 2–3 h analysis |

### S4-04 — VR-Folding-compatible SOTA recomputation (D8a)

| Field | Content |
|---|---|
| Question | Where do we stand against published VR-Folding results, without double-counting the tracker penalty? |
| Hypothesis | All-particle Dcorr is near the best published 2.36 cm with the simulated tracker, and worse with the real tracker |
| Independent variables | Tracker (simulated / real); system (B1, best S4-02) |
| Dependent variables | Dcorr (cm), A3cm, A5cm on all particles; the same on hidden only |
| Data | VR-Folding test, Shirt folding |
| Baselines | GarmentNets 6.40, GarmentTracking 3.88, GaPT-DAR 3.85, Guided Deformation Prior 2.36 cm (inventory §5.7) |
| **Prediction** | Simulated tracker 1.8–2.3 cm (DRR §8.1 estimate); real tracker 2.2–3.0 cm |
| Pass rule | Reporting experiment. It must state protocol differences explicitly (start frame, particle subset, tracker) |
| If it fails | – |
| Effort | 1–2 h of code plus reuse of test runs |

---

## Stage 5 — Real-world validation

### S5-01 — RGBench checks for every Stage 4 winner

| Field | Content |
|---|---|
| Question | Do the winners help on real robot folds, where no hidden ground truth exists? |
| Hypothesis | D1 and D2a improve moved-point reappearance; D3a lowers the in-front rate |
| Independent variables | Configuration (B1 vs winners) |
| Dependent variables | IFR; moved-point reappearance vs hold-last; final p90 |
| Data | RGBench, 36 folds / 9 garments (inventory §5.6) |
| Baselines | B1. Hold-last: moved reappearance better on 90% of 30 folds (post hoc); IFR filter 12–24% vs hold 2–5% |
| **Prediction** | IFR falls to 8–15% with D3a; reappearance share unchanged ±10 points |
| Pass rule | A winner must not worsen moved-point reappearance (sign test over folds, p ≥ 0.05 for worse) **and** must not raise IFR |
| If it fails | Sim gains do not transfer: flag the component as "sim-only" in the SDK |
| Effort | ~half a day (`studies/real/run_all.py`) |

### S5-02 — Invisible-marker endpoint ground-truth pilot (D8c)

| Field | Content |
|---|---|
| Question | Can we measure real hidden-cloth endpoint positions after folds, STIR-style? |
| Hypothesis | UV-fluorescent markers, invisible under normal light and read under toggled UV at the start and after unfolding, give endpoint ground truth to < 1 cm |
| Independent variables | Marker ink (UV / IR); marker density; garment (T-shirt, towel) |
| Dependent variables | Marker localisation error (repeat measurements); filter hidden-endpoint error on real folds; leakage of markers into the RGB tracker (does TAPNext++ see them?) |
| Data | Own capture with the existing RealSense rig and printed garments |
| Baselines | Hold-last; B1 |
| **Prediction** | Localisation error 2–5 mm (cloth-var mocap floor 2–4 mm without regrasp); real hidden endpoint error larger than the VR-Folding error |
| Pass rule | Pilot passes if the marker error is ≤ 0.25 spacing (~1 cm) and the markers are invisible to the tracker (tracker error with and without markers within 5%) |
| If it fails | Ink visible in RGB → switch to IR ink with a filter camera. Markers lost under folds → endpoint-only scoring after an unfold |
| Effort | Weeks, plus hardware (UV light, ink) |

### S5-03 — Repeatability floor on our own folds (D8d)

| Field | Content |
|---|---|
| Question | How large is the run-to-run spread of real folding outcomes for our garments and motions? |
| Hypothesis | Quasi-static folding gives a much smaller spread than cloth-var's dynamic folds (55–118 mm for light cloth) |
| Independent variables | Garment; speed |
| Dependent variables | Dispersion of marker endpoints over 10 repeats |
| Data | Robot repeats with markers (needs a robot) |
| Baselines | cloth-var: 1.2–118 mm |
| **Prediction** | 5–30 mm for quasi-static folds |
| Pass rule | Descriptive. It sets the error floor σ_rep; report repeatability-normalised error ẽ = e/σ_rep |
| If it fails | – |
| Effort | Days, if a robot is available |

### S5-04 — Flat'n'Fold cross-view hidden check (if access is granted)

| Field | Content |
|---|---|
| Question | On real multi-view folds, does the single-view filter predict points that another view sees? |
| Hypothesis | Error on cross-view-visible points tracks the VR-Folding hidden error |
| Independent variables | Configuration |
| Dependent variables | Error on points hidden in the input view and visible in another |
| Data | Flat'n'Fold (request pending; `research_notes/flatnfold_data_request.md`) |
| Baselines | Hold-last, B1 |
| **Prediction** | Not made (no data yet) |
| Pass rule | Written when the data arrive, before running |
| If it fails | – |
| Effort | Days after access |

---

## Stage 6 — Integrated system

### S6-01 — SDK integration, latency and equality test

| Field | Content |
|---|---|
| Question | Does the integrated winner run as a streaming SDK on the laptop, with outputs equal to the research pipeline? |
| Hypothesis | Yes, within the measured per-episode costs |
| Independent variables | Configuration (B1, best S4-02) |
| Dependent variables | Per-frame latency, GPU memory, numerical equality with the research pipeline |
| Data | Dev episodes; one RGBench fold end to end |
| Baselines | `SDK_DESIGN.md` §5 build plan |
| **Prediction** | ≤ 1.5× today's per-episode cost; < 6 GB GPU together with TAPNext++ |
| Pass rule | Outputs identical to the research pipeline (same seeds); no out-of-memory error on 6 GB |
| If it fails | Drop the most expensive component (likely M > 3 models or D2b's network) from the default preset |
| Effort | ~1–2 days (`SDK_DESIGN.md` §5) |

### S6-02 — MEDOR-style "swap the state, keep the planner" (D5; the missing link between our metric and task success)

| Field | Content |
|---|---|
| Question | How much does hidden-state quality change task success with a fixed planner? |
| Hypothesis | A success ladder like MEDOR's: visible-only < estimated < ground truth |
| Independent variables | State fed to a fixed fold planner: visible-only / B1 estimate / best estimate / ground truth / ground truth + injected noise at 0.25, 0.5, 1.0 spacings (on hidden particles only, and on all particles) |
| Dependent variables | Fold success (every corner pair within 2 cm, as in 2606.24552), final-shape error, grasp-layer errors |
| Data | Own PBD simulator with robot actions; scripted planner choosing grasp and place from the state |
| Baselines | Ground-truth state |
| **Prediction** | Success: ground truth ≥ 80%; estimate 50–70%; visible-only 30–50%. The noise sweep shows a knee between 0.25 and 0.5 spacings |
| Pass rule | Descriptive, plus a pre-registered test: success(estimate) − success(visible-only) ≥ 10 points, which shows that hidden estimation matters for this planner. If < 10 points, the SDK's value lies in task metrics and gating, not in hidden geometry |
| If it fails | The planner uses only visible keypoints. Rerun with a planner that needs hidden geometry (folds over hidden sleeves) |
| Effort | 3–5 days |

### S6-03 — Gated closed-loop folding with reveal actions (D5 × D6 × D4)

| Field | Content |
|---|---|
| Question | Does a gate-or-reveal loop raise success at equal action budget? |
| Hypothesis | Yes, mainly by avoiding grasps on uncertain multi-layer points |
| Independent variables | Policy: act always / act-if-confident else rotate (CoRL 2025 style) / act-if-confident else EIG reveal (S3-07) |
| Dependent variables | Success, actions per success, grasp-layer errors |
| Data | Own simulator |
| Baselines | Act always |
| **Prediction** | +5 to +20 points of success for the gated policies |
| Pass rule | Gated policy ≥ 10 points better than act-always, at ≤ 1.5× the actions |
| If it fails | Spread is not informative enough (go back to S2-02 / S2-11) |
| Effort | 1–2 weeks |

### S6-04 — Honesty report on real data

| Field | Content |
|---|---|
| Question | Do the truth-free checks (IFR, reappearance vs hold-last, cov95 on re-observations) flag the real failures? |
| Hypothesis | IFR and reappearance flag the episodes with the worst real endpoint error (S5-02) |
| Independent variables | Episode |
| Dependent variables | Correlation between truth-free flags and marker endpoint error |
| Data | S5-02 captures |
| Baselines | – |
| **Prediction** | Spearman 0.3–0.6 |
| Pass rule | ≥ 0.3 → ship the honesty report as the SDK's real-data quality signal |
| If it fails | The honesty report must say "uncertified" for never-revealed points (W6 / L4) |
| Effort | 1 day after S5-02 |

---

## 7. Schedule at a glance (cost-ordered; ≤ 2 heavy jobs at once)

| Day | Heavy job A | Heavy job B / analysis |
|---|---|---|
| 1 | S2-01 (code + 2 dev runs) | S1-01 metrics, S2-02 gating (cached runs) |
| 1–2 | S1-02 rollouts (3 models) | S2-03 cov95 + logging; S1-07, S1-08, S1-09 |
| 2 | S4-01 test-set confirmation (~4 h) | S2-04 if S2-01 passed |
| 3 | S2-08 corrector (~4 h) | S2-05 oracle modes; S2-09 association headroom |
| 3–4 | S2-06 non-crossing | S1-05 bias check; S1-06 arc check |
| 4–6 | S2-07 diverse members (training) | S1-03 Gramian; S1-04 fold residual |
| 6–8 | S2-10 re-opens; S2-11 CRPS (training) | S3-01 second simulator |
| Week 2–3 | S3-02 … S3-08; S4-02 factorial; S4-04 | S5-01 RGBench |
| Week 3+ | S6-01 SDK; S6-02 swap-the-state | S5-02 marker pilot (hardware) |

---

## 8. Dependency graph (text)

`A → B` means B needs A's result first. `⇢` means a soft dependency: B is informed by A but can run without it.

```
S1-01 metrics ──────────────┬──► S2-02 gating ──► S6-02 swap-the-state ──► S6-03 gated loop
                            ├──► S2-06 (LOA, crossed share)            ▲
                            └──► S4-03, S4-04, S5-01 (IFR)             │
S1-02 ρ model ─► S2-07 diverse members ─► S4-02 factorial              │
S2-03 cov95 ──► S4-01 test confirmation ─► S4-02 ─► S4-03 ─► S6-01 SDK │
S2-01 full state ─► S2-04 (×D1) ─► S4-02                               │
          └──────► S3-02 completion prior (only if VR-mid oracle init shows headroom)
S1-09 crossing timing ⇢ S2-06 non-crossing ─► S4-02 ; S2-06 ⇢ S5-01 (IFR on real)
S1-07 spread/error ⇢ S2-11 CRPS ─► S2-07 (as members) ⇢ S6-03
S2-05 oracle modes ─► (learned D9 prior, only if pass)
S1-04 fold residual ─► (D3b build, only if pass)
S1-05 bias ─► (D10b, only if pass);  S1-06 arc ─► (D12, only if pass)
S2-09 association headroom ─► (D13 build) ─► S3-03
S1-03 Gramian ⇢ S3-04 canonical (D2b) and S3-05 oblique (D7b)
S3-07 peek value ─► S6-03
S3-01 second simulator ─► re-test of the friction-slaving member in S2-07 (only if N1 reverses)
S4-02 winners ─► S5-01 RGBench ─► S6-01 ;  S5-02 markers ─► S5-03, S6-04
```

---

## 9. Decision tree

```
START
│
├─ S2-01 full state passes (≥3% VR start, mid not worse)?
│    ├─ YES → adopt D2a as default; run S2-04 (×D1).
│    │        └─ Does S2-01's VR-mid with ORACLE init show ≥5%?
│    │             ├─ YES → S3-02 completion prior.
│    │             └─ NO  → never-seen cloth stays "prior only" mid-manipulation.
│    └─ NO  → keep D2a only for SDK coverage (SDK limit 1); do not pursue S3-02.
│
├─ S4-01 3-model test confirmation passes?
│    ├─ YES → S1-02 ρ model holds?
│    │        ├─ YES → plan diversity by ρ: run S2-07; expect a ceiling of about −10 to −12%.
│    │        └─ NO  → measure ρ inside the filter (S2-03); select members empirically, not by formula.
│    └─ NO  → dev selection effect; re-select members by low ρ (S2-07) and re-test.
│
├─ S2-02 Spearman(spread, error) ≥ 0.3?
│    ├─ YES → D5 gating is viable → S6-02 swap-the-state → (if hidden state matters, ≥10 pts) S6-03.
│    └─ NO  → calibrate first: S1-07 + S2-11 (D4); re-test S2-02.
│
├─ S2-06 non-crossing: HE ≥3%?
│    ├─ YES → adopt; check IFR on RGBench (S5-01).
│    └─ NO, but crossed share fell ≥50% → in-plane dominates (own inference confirmed):
│             keep D3a for LOA/IFR only; no further layer-identity work on VR-Folding.
│    └─ NO, crossed share did not fall → check S1-09 (wrong side memory) before closing.
│
├─ S2-05 oracle mode headroom ≥10%?
│    ├─ YES → build the learned switching prior (D9); require ≥1/3 of the headroom.
│    └─ NO  → close D9.
│
├─ S2-11 CRPS samples decorrelate (ρ_s < 0.78) and calibrate?
│    ├─ YES → use as D1 members (3 models × 16 samples); filter test.
│    └─ NO  → close D4; rely on D1 diversity by data and representation.
│
├─ S2-09 oracle association headroom ≥3%?   YES → build D13.   NO → close D13.
├─ S2-08 corrector ≥3%?                     YES → add as a reporting layer (retrain per config).   NO → close D10a.
├─ S1-04 fold residual ≤0.35 on ≥60% frames? YES → prototype D3b.  NO → close D3b.
├─ S1-05 conditional bias ≥3%?              YES → D10b.  NO → close (N3 confirmed).
├─ S1-03 Gramian: ≥70% of error in near-null directions?
│    ├─ YES → stop observation-side tuning on VR-Folding; invest in D1/D2a/D4 (prior) and D6/D7 (new information).
│    └─ <40% → upgrade D2b (S3-04), D7b (S3-05), D13.
│
├─ S3-01 second simulator: does buried cloth follow its cover?
│    ├─ YES (N1 reverses) → our "not carried" claim is Obi-specific: add a friction-slaving member to D1,
│    │                      and down-weight VR-Folding conclusions in the SDK contract.
│    └─ NO → findings generalise across simulators (still unvalidated on real cloth → S5-02).
│
├─ S3-07 EIG predicts reveal value (ρ ≥ 0.4, ≥1.5× random)?
│    ├─ YES → S6-03 with EIG reveals.
│    └─ NO  → S6-03 with hand-designed reveal primitives + gating only.
│
└─ S6-02 hidden state matters for the planner (≥10 pts estimate vs visible-only)?
     ├─ YES → continue improving HE and task metrics; S6-03.
     └─ NO  → reposition the SDK around task metrics, gating and honesty (D5, D8), not hidden geometry.
```

---

## 10. Experiments that could disprove our current beliefs

| Belief | Experiment that could disprove it | What disproof would mean |
|---|---|---|
| "Buried cloth is not carried by the layer above" (N1, N6) | S3-01 second simulator; S5-02 real markers | Friction-slaving priors return; VR-Folding conclusions are Obi-specific |
| "Multi-model gains saturate near −10 to −12%" (C1) | S1-02 measured ρ; S2-07 | Planning by the formula is invalid |
| "Whole-garment state helps" (N7, post hoc) | S2-01 pre-registered | The N7 gain was a rollout artefact |
| "Modes are worth modelling" (N8) | S2-05 oracle headroom | Close D9 |
| "Non-crossing is worth −5 to −10%" (DRR) | S2-06 with the mechanism check | In-plane error dominates; gain ≈ 2% |
| "Layer order needs a fold model" (L2) | S1-04 residual | Fold models do not fit real-like garments |
| "Hidden-state error matters for tasks" (MEDOR analogy) | S6-02 swap-the-state | The SDK should be scored on task metrics |
| "The error is unbiased scatter" (N3) | S1-05 conditional bias; S2-08 corrector | A learnable bias exists; D10 returns |
| "Observation side is exhausted" (L1) | S1-03 Gramian; S2-09; S3-04 | Invest in observations again |
