# Re-evaluating 177 earlier ideas against the new evidence

**Date:** 3 Dec 2026. **Scope:** every idea row in `research_notes/Cloth state estimation new directions/prior_ideas_inventory.md` (§1, groups 1A–1J), re-judged against the new evidence in the same folder: own diagnostics N1–N8 and calculations C1–C2 (`own_diagnostics.md`), the literature notes of rounds 1 and 2, and the coordinator's `SYNTHESIS_SPINE.md`. No new runs were made for this document.

**Bottom line.** The new diagnostics settle more than they open. They show that the buried, carried cloth's motion is not recoverable from what the camera sees at the time (N1, N2, N6), that the remaining error is unbiased scatter of about 14% of the distance carried (N3), and that the filter throws away useful context by estimating only the particles visible at the first frame (N7). Read this way, the earlier "identity inputs", "rigid anchors", "constraint" and "update-rule" families fail for a common reason: the hidden motion is not in the observations, so nothing downstream of the observations can fix it. Ideas that change the forecast distribution (the multi-model ensemble, distributional spread), change what is estimated (whole garment, task-relevant quantities) or add new information (touch, views, actions, a second simulator) gain support. Of the 177 rows, **12 are supported by new evidence, 23 remain promising but unverified, 17 need modification, 20 are superseded, 43 are settled by experiment, 16 are disproved, 17 are fundamentally limited and 29 are still unexplored**. Several earlier rejections were confounded, not wrong, and are kept alive here (see-this-frame, geodesic attention, free-space push, Tops data, tangent guard, coded cloth as a hybrid).

**Correction to the inventory.** The inventory states "156 distinct ideas" but its own per-group counts (18 + 19 + 21 + 32 + 6 + 29 + 10 + 14 + 11 + 17) sum to **177**, and the master table has 177 ID rows (counted with grep on 3 Dec). All 177 are re-evaluated below.

## How to read the tables

**Units and metrics.** Errors are in particle spacings (1 spacing ≈ 4.1 cm on VR-Folding T-shirts). Headline numbers (0.672, 0.620 …) are medians over episodes from `NEXT_STEPS_RESULTS.md` (NSR) and `research_notes/DEEP_RESEARCH_REPORT.md` (DRR). Diagnostic numbers N1–N8 are means over hidden particle-frames on the 70-garment dev set and are not directly comparable with headline medians.

**Classification (exactly one per idea).**

| Tag | Meaning |
|---|---|
| **Supported** | Supported by new evidence |
| **Promising** | Still promising but unverified |
| **Modify** | Requires modification |
| **Superseded** | Superseded by a better formulation |
| **Settled** | Already investigated experimentally (settled) |
| **Disproved** | Disproved by evidence |
| **Limited** | Fundamentally limited |
| **Unexplored** | Still unexplored |

**Cause column (only for ideas the project rejected).** *Hyp* = the underlying hypothesis was wrong; *Impl* = the implementation was inadequate; *Cond* = the experimental conditions were insufficient (small validation set, one seed, wrong metric, sim only). "—" = the idea was not rejected.

**Source keys.** N1–N8, C1–C2 = `own_diagnostics.md`; L1–L5 = fundamental limits in `SYNTHESIS_SPINE.md` §A4; D1–D11 = directions in `SYNTHESIS_SPINE.md` §D; PL, P5, NSR, DRR, SFT, MATH, LD, LFT, LCO, SOTA = old files (keys as in the inventory). Literature notes are named by file: `lit_recent_cloth_state`, `lit_recent_sweep_round2`, `physics_mechanics`, `physics_simulators_round2`, `manipulation_task_state`, `manipulation_round2`, `data_assimilation_model_error`, `distributional_dynamics_hybrid_filters`, `cross_domain_deformable_tracking`, `topology_folding_representations`, `datasets_benchmarks`, `learning_world_models`.

## Summary counts

| Group | Rows | Supported | Promising | Modify | Superseded | Settled | Disproved | Limited | Unexplored |
|---|---|---|---|---|---|---|---|---|---|
| 1A Architecture, graph, topology | 18 | 2 | 1 | 1 | 6 | 7 | 0 | 0 | 1 |
| 1B Calibration and honesty | 19 | 3 | 1 | 3 | 3 | 6 | 0 | 1 | 2 |
| 1C Constraints, observation rules | 21 | 1 | 1 | 1 | 1 | 6 | 3 | 3 | 5 |
| 1D Dynamics, motion model | 32 | 1 | 6 | 4 | 4 | 9 | 3 | 1 | 4 |
| 1E Ensemble and point reporting | 6 | 1 | 1 | 0 | 0 | 1 | 3 | 0 | 0 |
| 1F Observations, trackers, re-ID | 29 | 1 | 7 | 3 | 1 | 6 | 0 | 1 | 10 |
| 1G Multi-hypothesis, fold models | 10 | 0 | 2 | 2 | 4 | 0 | 0 | 2 | 0 |
| 1H Smoothing, update families | 14 | 0 | 2 | 0 | 0 | 3 | 1 | 4 | 4 |
| 1I Geometry, SfT, rigidity | 11 | 0 | 0 | 0 | 0 | 0 | 6 | 5 | 0 |
| 1J Evaluation, data, framing | 17 | 3 | 2 | 3 | 1 | 5 | 0 | 0 | 3 |
| **Total** | **177** | **12** | **23** | **17** | **20** | **43** | **16** | **17** | **29** |

## The new evidence in one paragraph

The decisive new facts, each from `own_diagnostics.md`, are these. **N1:** an oracle that moves a buried particle with the visible cloth near it, using true positions of all visible particles, scores **1.25** (VR-mid) against the real-tracker filter's **0.84**; the learned forecast already beats any kinematic transfer. **N2:** a moving hidden particle shares its step's rigid motion with ≥ 3 visible tracked particles in only **1.6–11.0%** of cases (8.3–29.1% with any visible particle). **N3:** the forecast does not shrink hidden motion (β = **0.988 / 0.979**, cross-validated rescaling +0.0% / +0.5%); the error is roughly isotropic scatter (along-track 0.532, across-track 0.695 on VR-mid) growing with carried distance at ~14%. **N4:** **68% / 63%** of hidden particle-frames are garment outline and **47% / 40%** of grasped particles are hidden one frame before the grasp. **N5:** four oblique cameras would add only ~10–12 points of hidden coverage, a below-table camera ~3–6. **N6:** relative motion between a buried particle and the cloth above it is ~60% of its own motion, flat in hand acceleration. **N7:** putting the whole garment in the state cuts hidden-tracked error by **13.8% (VR-mid, partly oracle init) / 6.7% (VR start)** in a perfect-observation rollout, while also observing revealed surface adds only **−3.4% / −2.9%**. **N8:** relative to the moving hand, hidden steps are 44–56% "left behind", 15–17% "carried", 27–36% in between. **C1:** the multi-model ensemble's −7.7% implies a member error correlation ρ ≈ 0.778, saturating near −12% unless members decorrelate. The literature adds L3 (real cloth is not deterministic: 1.2–118 mm repeat spread, cloth-var arXiv 2610.10801) and L5 (VR-Folding's buried-layer physics is Obi PBD and unvalidated).

## 1A. Core architecture, graph and topology

| ID | Idea (short) | Class | Evidence and reasoning | Cause |
|---|---|---|---|---|
| A1 | ParticleFormer learned dynamics as transition | **Supported** | N1: the learned forecast inside the filter (0.84) beats the best oracle kinematic transfer (1.25 VR-mid, 1.32 VR start). N3: no shrinkage (β 0.988 / 0.979), so it is an unbiased forecaster limited by missing inputs, not by a fixable gain error. | — |
| A2 | Hu et al. EKF, faithful reproduction | **Settled** | DOT reference 0.247 (300 frames, PL §5a) / 0.297 full length (PL §8). Nothing new bears on it. | — |
| A3 | Smaller process noise Q for hidden nodes | **Settled** | Accepted after the earlier critique was withdrawn (PL §5a). N3's carried-distance law affects how noise should grow (see B7), not this choice. | — |
| A4 | Hu false-edge detection from motion | **Settled** | "trades away true edges" (PL §5d(b)); moot because kNN wins on VR (A10) and a template graph (A15) gives the true topology without inference. | Hyp/Cond (sim edge recall only) |
| A5 | Pilot constant-velocity KF + graph + inextensibility | **Superseded** | Over-confident (NEES/3 2.14, PL §5a); replaced by the PF + EnKF stack. | Hyp |
| A6 | Damped-velocity transition in the EnKF | **Superseded** | Diverged because member velocities were noisy (PL §5g); velocity as a learned input (D7) later gave −4.7% / −6.7% (P5 §11). | Impl |
| A7 | EKF with autodiff Jacobian | **Superseded** | Worked but 1–2 s/frame; EnKF adopted. | Impl (speed) |
| A8 | Ensemble Kalman filter, 48 members | **Supported** | N3 side result: one member rolled out with perfect visible observations scores 0.948 (VR-mid), worse than the full filter with a real tracker (0.84) — the ensemble update with localisation is worth ~11% (different conditions, so indicative). | — |
| A9 | Graph-geodesic Gaspari–Cohn localisation | **Settled** | Essential: 0.438 vs 0.596, divergence without it (PL §5g). | — |
| A10 | CČC graph vs kNN | **Settled** | Fair retune: kNN better on VR (start 0.709 vs 0.732, p 4e-6; mid 0.819 vs 0.849, p 6e-5; PL §5j). The "gap 0.16" rationale used a different statistic from the later 0.70–0.76 (inventory contradiction 6); the decision rests on the measurement, not on that rationale. | Cond (sim-specific benefit) |
| A11 | F10 automatic graph choice per dataset | **Settled** | Adopted; equals kNN on VR (PL §7a). | — |
| A12 | O15 per-region gap-vs-noise graph | **Superseded** | A graph built on the template's surface (A15) removes the need to infer which links cross layers. | — |
| A13 | O14 online evidence-driven topology | **Superseded** | Same as A12: the template already knows the true topology. | — |
| A14 | Attention weights as localisation graph | **Unexplored** | No new evidence. Prior counter-evidence: distance-based tapering is hard to beat (arXiv 2508.18299, per inventory). | — |
| A15 | Template surface-graph localisation | **Promising** | Untested; NSR called it "the remaining lever". It is the natural graph for D2a (full-garment state), because a template graph covers never-tracked particles that a 3-D kNN at frame 0 cannot place. | — |
| A16 | Geodesic attention bias in ParticleFormer | **Modify** | Rejected on 8 + 8 validation episodes inside the ~3% retrain noise (P5 §11). New evidence argues against a *pure* geodesic bias: 3-D neighbours transfer motion better than geodesic ones (N1: 2.02 vs 2.24 VR-mid), and when moving hidden cloth does share motion with visible cloth, the visible group is > 3 spacings away along the cloth in 62–69% of cases (N2). Retest only as a soft bias that keeps cross-layer attention, on the 672-garment model, several seeds. | Cond |
| A17 | Linear corner model / pseudo-actions (DOT) | **Settled** | Adopted for DOT (R² 0.45–0.91; 5-step 0.278, PL §5b). | — |
| A18 | Chamfer + Hausdorff vs MSE loss | **Superseded** | DOT-only comparison. The loss question is now about distributional training (fair / almost-fair CRPS; `distributional_dynamics_hybrid_filters` §A), see D4. | Cond |

## 1B. Calibration, uncertainty and honesty

| ID | Idea (short) | Class | Evidence and reasoning | Cause |
|---|---|---|---|---|
| B1 | Q calibrated from training residuals (H-CAL) | **Superseded** | Replaced by ACI (B4); N3 now gives the target shape: spread ∝ carried distance (D4, D30). | — |
| B2 | Post-hoc covariance scaling | **Superseded** | Fails on DOT (0.69 / 0.68, PL §5l); replaced by B3/B4. | Cond (DOT leakage) |
| B3 | Quantile recalibration (Kuleshov) | **Settled** | Offline reference; VR calibration error 0.003–0.008 (PL §5l); needs ground truth. | — |
| B4 | Online ACI from re-observation events | **Limited** | Adopted and works on sim/VR (cov95 0.94–0.95, PL §6), but L4: only revealed points can be scored online, and only 19% of hidden particle-frames ever reappear (DRR §4 #8); DOT never-reappearing coverage 0.21 (P5 §1). Keep it as the practical online calibrator; it cannot certify never-revealed cloth. | — |
| B5 | ACI warm-start; ACI-τ | **Settled** | ACI-τ default on VR-mid (.94); warm-start best on DOT but fails (PL §6). | — |
| B6 | Conformal PID | **Unexplored** | No new evidence; it would inherit B4's limit L4. | — |
| B7 | F4 noise growing with geodesic distance to visible cloth | **Modify** | Adopted for honesty (+1.3% / −1.2% / +0.5%, PL §7a). N3 shows hidden error scales with *carried distance* (excess error 0.121–0.164 of carried distance in every hidden-duration bin; growth exponent 0.89 vs motion's 0.80), not with distance to visible cloth. Re-key the noise to carried distance or hand motion. | — |
| B8 | Cubic growth law with hole/flap switch | **Superseded** | Only exponent 2 was built (−0.7% to −1.5%, P5 §11). N3 replaces the hand-chosen polynomial with a measured law (~14% of carried distance), best delivered by a distributional forecast (D4) or structured noise (D30). | — |
| B9 | Gate-independent ("appearance-only") labels | **Settled** | ±0% at 80% re-ID (P5 §11); kept as theoretically correct. | — |
| B10 | 1/π-weighted conformal + reveal model | **Promising** | Corrects selection bias among points that do reappear (MATH note simulation 84.3% → 90.2%, not project data). L4 still applies: no guarantee where π = 0, so never-revealed points need B11. | — |
| B11 | Prior-only flag for never-seen particles | **Supported** | L4 (`SYNTHESIS_SPINE` §A4) states that never-revealed points can only be certified by priors or extra sensors; the flag is the honest SDK contract that follows. Design only. | — |
| B12 | Finite-ensemble NEES/NIS reference | **Settled** | Reporting fix applied (MATH; BL). | — |
| B13 | Proper-score suite (rank histograms, fair CRPS, energy score) | **Supported** | N3: the error is unbiased scatter, so the quality of the spread is what can still improve; testing D4 needs exactly these scores (spread–error by carried distance, fair CRPS as in AIFS-CRPS arXiv 2412.15832). Untested. | — |
| B14 | Surprise-rate, Desroziers, NIS monitors | **Unexplored** | No new evidence. | — |
| B15 | Truth-based raw coverage metric | **Settled** | Adopted (raw coverage 0.53–0.68, NSR Step 2e). | — |
| B16 | Uncertainty re-tune (less spread) | **Modify** | Validation only; "VR flat start no gain" (PR). N3 says the problem is the *shape* of the spread (grows with carried distance; across-track 0.695 > along-track 0.532 on VR-mid), not its global scale. | Cond |
| B17 | Process-noise re-tune per model | **Settled** | Current noise wins with real trackers (VR-mid 0.672 vs 0.702, NSR Step 1). | — |
| B18 | SDK honesty report (truth-free checks) | **Supported** | The "front-of-visible violation rate" is computable on real single-view data without hidden ground truth (`datasets_benchmarks` Q4, metric 2) and is the measured RGBench failure (in front worse on 5/5 folds, 12–24% vs 2–5%, NSR). | — |
| B19 | Tangential null-space guard | **Modify** | Judged on accuracy only (VR-mid 4% worse, validation, P5 §11) although its purpose was honest tangential uncertainty, and built differently from the MATH design. N3 (across-track > along-track, in-plane dominant) supports anisotropic tangential spread. Re-evaluate on tangential coverage. | Cond/Impl |

## 1C. Constraints and observation-side rules

| ID | Idea (short) | Class | Evidence and reasoning | Cause |
|---|---|---|---|---|
| C1 | F1 free-space depth push | **Disproved** | "81% of the hidden-particle squared error is lateral" (PL §7); 79% of wrong-layer squared error in-plane (DRR §2.1); N3's along/across split is in-plane too. A depth push corrects the wrong direction. | Hyp |
| C2 | F1 silhouette rule | **Settled** | Adopted (−2.9% / −2.1% / −1.7%, PL §7a). | — |
| C3 | Free-space hinge / per-member projection | **Unexplored** | The silhouette form (C2) already captures the useful part; low priority. | — |
| C4 | Depth-order graph cut (F2/O4) | **Disproved** | Localisation-cut form: +0.7% / +0.2% / +0.4% (PL §7a); corrects depth while the error is lateral. Its other use, layer-order evidence, lives on in D3. | Hyp |
| C5 | Can't-stretch pseudo-observations (F12) | **Limited** | Hidden cloth is slack (39–43% of near pairs compressed > 10%, SFT Fact 4), so any distance inequality is bounded by the tether oracle (C14: −4.4%). Partly also an untuned σ_l (PL §5a). | Hyp (+Impl) |
| C6 | Simple-fold preset (#22) | **Settled** | Sim-only preset; worse on VR-mid (+5.7%, PL §7a). | — |
| C7 | Phase 2 default trio | **Settled** | Adopted (0.402 / 0.690 / 0.714). | — |
| C8 | F5 robust adaptive inflation | **Settled** | Dropped (+1.9% / +1.0% VR, divergences). It was a stand-in for the planned Student-t update (C9), which remains untested. | Impl |
| C9 | Student-t / heavy-tailed EnRF update | **Unexplored** | N3: the *forecast* error is not heavy-tailed (worst 10% of particle-frames carry 29–30% of error). Its only target would be tracker outliers, where the sceptical gate already rejects 11–21% of claims (NSR 2e). | — |
| C10 | Reachability safety cap | **Settled** | Adopted; GT violations 0.000–0.007%. | — |
| C11 | Exact ball-intersection reach cap | **Limited** | A tighter distance bound is still a distance bound; the tether oracle (−4.4%, C14) caps the whole family on slack cloth. | — |
| C12 | Hu-style inequality constraints (table, no self-intersection) | **Superseded** | The self-intersection part is the non-crossing constraint (C15), and in full form the Akitaya layer-order constraints (D3). | — |
| C13 | Under-surface depth rule | **Disproved** | +7% / +20% VR-mid, +5% / +24% VR start (P5 §11); the error is sideways. | Hyp |
| C14 | Tether-to-visible projection | **Limited** | Oracle upper bound only −4.4% VR-mid / −7.4% VR start against go rules 6% / 10% (NSR Step 4); slack cloth. Safe rejection because the bound used true positions. | Hyp |
| C15 | Side-memory non-crossing constraint | **Supported** | Passed its go-check: crossed estimates carry 36–37% of wrong-layer and 22–23% of all hidden error (DRR §6). New theory: non-crossing is the taco-taco / taco-tortilla condition of flat-folding (Akitaya, Demaine & Ku), and L2 says layer order is fixed by fold *history*, so it must be carried as memory. No counterpart in ClothCast; DefO-Flow (arXiv 2612.03960) has a body/garment ordering penalty (η 1.5 mm). Still unbuilt; DRR §6 caveat that the check attributes crossing to the final state. | — |
| C16 | "Would have been seen" visibility rule | **Settled** | Only 17% / 24% of wrong-layer estimates lie on a visible layer (go ≥ 30%, DRR §4 #15). | Hyp |
| C17 | Real-camera free-space push along the ray | **Modify** | The camera is ~60° from vertical, so a ray push moves points sideways (NSR round 2). Final-shape p90 improved −40%, so the constraint has value; the push direction was wrong. Re-run as C18. | Impl |
| C18 | Free-space push along gravity / surface normal | **Promising** | Untested. The failure it targets is measured: hidden estimates in front of the visible surface on all 5 round-1 RGBench folds (NSR). | — |
| C19 | Virtual top-down depth from the real point cloud | **Unexplored** | Enabler for C18; no new evidence. | — |
| C20 | P⁻¹-metric constraint projection | **Unexplored** | No new evidence. | — |
| C21 | In-contact / free mixture | **Unexplored** | N8 shows contact-like motion modes exist (44–56% ≈ 0, 15–17% ≈ 1 relative to the hand); this links C21 to D9, but no test was run. | — |

## 1D. Dynamics and the motion model

| ID | Idea (short) | Class | Evidence and reasoning | Cause |
|---|---|---|---|---|
| D1 | F6 physics-only backbone | **Settled** | +66% / +76% worse on VR (PL §8). New: calibrated simulators miss real markers by 37–94 mm (cloth-var, `datasets_benchmarks` Q3), so physics alone cannot be the forecast on real cloth either. Keep only as a diverse ensemble member (D1/D11). | Hyp (for VR) |
| D2 | Hybrid PF + physics blend (α 0.6) | **Settled** | Adopted (sim −42.5%, VR −6.7% / −4.0%, PL §8). New caveat: VR-Folding is itself Obi PBD (`physics_simulators_round2` Q1), so part of the PBD blend's VR gain may be "simulator matching"; confirm on real data. | — |
| D3 | F7 per-member material estimation | **Modify** | Rejected with the hybrid on a 60-episode pilot (40% wins). New: the VR-Garment folding path uses fixed material defaults (no randomisation, `physics_simulators_round2` Q1), so there is nothing to identify on VR-Folding. On real cloth material explains 61% of outcome variance (cloth-var) and matched in-context material is 1.5× better (arXiv 2610.30988). Test on real or multi-material data. | Cond |
| D4 | Learned residual on PBD / learned blend weight | **Promising** | ClothCast: gripper-rigid prior 21.2 mm → 14.5 mm with a learned residual (Table 5, `learning_world_models` Q1). N3 limits a *mean*-correcting residual (no average bias), so the expected gain is small unless it is distributional. Untested. | — |
| D5 | Blend sweep with per-layer gating | **Superseded** | Better expressed as per-member blend diversity inside the multi-model ensemble (`data_assimilation_model_error` §1(v)). | — |
| D6 | More training data | **Settled** | Adopted (VR start −9.4%, VR-mid −2.7%, NSR §6). New: models trained on different data decorrelate most (Gontijo-Lopes et al. 2022), so extra data is also a source of ensemble members. | — |
| D7 | Velocity input | **Settled** | Adopted (−4.7% / −6.7% / −14.8%, P5 §11). | — |
| D8 | Filter-matched training input noise | **Promising** | 8 + 8 validation episodes, one seed; VR start −4.6% (0.644 vs 0.675) is above the ~3% noise floor but was not followed up (inventory §2). The same train/test noise mismatch confounds D14 (σ 0.029 vs real ~0.18). Retest on the 672 model with seeds. | Cond |
| D9 | 10-step unroll curriculum | **Superseded** | Folded into multi-step CRPS fine-tuning (D4): FGN and Kohl et al. find unrolled training stabilises rollouts (`distributional_dynamics_hybrid_filters` §A). | Cond |
| D10 | Occlusion-masked, hidden-weighted loss | **Limited** | N3: the model does not under-transport hidden cloth (β ≈ 0.98); re-weighting a loss cannot add information that the inputs lack (L1). | Cond + Hyp |
| D11 | Sim pre-training + VR fine-tune | **Settled** | VR-mid +5% / +10% (P5 §11). Same pattern as the liver challenge, where the sim-trained V2S-Net (7.55 mm) loses to tuned physics (3.08 mm) (`cross_domain_deformable_tracking` §1). Second-simulator data is better used as a separate ensemble member. | Hyp/Cond |
| D12 | Filter-state (Brajard-loop) training | **Disproved** | "The bias is missing information" (P5 §11) is now measured: N3 finds no average bias (β 0.988 / 0.979; cross-validated rescaling +0.0% / +0.5%). Farchi et al.: increments are ~0 where nothing is observed (`data_assimilation_model_error` §1). | Hyp |
| D13 | "See this frame" post-correction | **Superseded** | Replaced by its tracker-noise version D14. | Cond |
| D14 | Step 1b see-model with tracker-like errors | **Modify** | Open loop −57% but filter +0.7% (NSR Step 1). Two named, untested confounds: training σ 0.029 vs real tracker error ~0.18 on moving points, and post-correction plumbing. With oracle observations the earlier version gave −15.4% VR-mid (P5 §11), so headroom exists with clean inputs. Fix the noise model and use D16 before closing. | Impl/Cond |
| D15 | Closed-loop / train-through-filter (AD-EnKF) | **Promising** | LGT guess 3–8%. Bocquet, Finn & Cheng (arXiv 2610.17333, preprint) report the largest gains of a learned stochastic model-error term "under partial observations and substantial model error". Untested. | — |
| D16 | See-model as the motion step (1d) | **Promising** | The named fix for D14's plumbing confound; untested. | — |
| D17 | Tops as extra training data | **Modify** | One round, one seed (+2.4%, p 0.047, NSR). "Capacity" explanation untested. Gontijo-Lopes et al.: a model trained on different data is most valuable as a *separate, decorrelated member*, not pooled. | Cond |
| D18 | Tops-only model on real tops | **Settled** | Metric-dependent (reappearance 5/13 and 2/13; final p90 better 10/13; moved 73%, NSR). A candidate ensemble member for top-like garments. | Cond |
| D19 | Flattening shirts, other categories, pooled | **Promising** | Data diversity decorrelates members (Gontijo-Lopes); the T-shirt model fails on other garments (41% plain reappearance, NSR). Untested. | — |
| D20 | Bigger / wider VR model | **Unexplored** | N3 suggests the limit is information, not capacity; run the planned fit check first. | — |
| D21 | Rest coordinates as input (2 rounds) | **Settled** | Single-model gain not significant (−3.5% p 1.0; −2.0% p 0.29, NSR) — identity is not the missing information. The same two models then produced the −7.7% ensemble gain (E1). | Hyp |
| D22 | Held-particle distance input | **Disproved** | Oracle held particle 0.675 vs 0.672 (NSR Step 4). N8: only 15–17% of hidden steps move with the hand. | Hyp |
| D23 | Typed "other-layer" contact token | **Unexplored** | Motivation weakened: in VR-Folding the covering layer does not carry buried cloth (N1; N6 relative motion ≈ 60% of own); cross-layer co-motion exists for only 2–11% of moving hidden particles (N2). | — |
| D24 | Heteroscedastic variance head as Q | **Superseded** | Sample-based CRPS training (FGN, AIFS-CRPS) is the better-evidenced way to get state-dependent spread (D4). | — |
| D25 | Stochastic / diffusion / flow-matching dynamics | **Modify** | Keep the goal — N3 says honest scatter is the right target — but use a cheap CRPS noise retrofit of ParticleFormer (Diaconu et al. arXiv 2603.01949: rollout CRPS −20% to −54%) instead of diffusion (20–100× inference cost, Kohl et al.). | — |
| D26 | Particle-grid head (PGND) | **Promising** | PGND cloth MDE 0.045 vs 0.059 m without the grid (−24%), robust to fewer views (`learning_world_models` Q1); thin-cloth caution in follow-ups. Also a representation-diverse ensemble member. | — |
| D27 | Equivariant backbone | **Unexplored** | No new evidence. | — |
| D28 | Hand-as-action from video | **Unexplored** | Needed for real human video in the SDK; no new evidence. | — |
| D29 | Motion-coherence kinematics + rigid carry | **Disproved** | As a predictor: kinematic transfer from tracked visible particles 2.02 / 2.14, geodesic 2.24 / 2.45, vs filter 0.84 (N1); N2 coverage 2–11%. The gripper-rigid part fits only 15–17% of hidden steps (N8). Reusable only as a diverse member (ClothCast-style prior, D1). | Hyp |
| D30 | SPPT / tangential Matérn noise / RTPS | **Supported** | N3: the error is unbiased, roughly isotropic scatter (across 0.695 > along 0.532) proportional to carried distance — structured spread is the right object. LFT's objection ("zero-mean spread around a *biased* forecast does not move the mean") loses force because there is no average bias. Expect better calibration, not a lower median. Analogue: superfloe forcing calibrated from training residuals (`data_assimilation_model_error` §3). | — |
| D31 | Perfect-motion floor test | **Settled** | −52% / −46% (P5 §11): the motion model is the bottleneck. L5: this is an Obi statement; re-run on a second simulator (J9). | — |
| D32 | Process-noise floor diagnostic | **Settled** | Floor 0.07–0.08 with oracle observations; ~80% of error is motion model (NSR §2). | — |

## 1E. Ensemble forecasting and point reporting

| ID | Idea (short) | Class | Evidence and reasoning | Cause |
|---|---|---|---|---|
| E1 | Multi-model forecast ensemble (3 models) | **Supported** | Passed on dev: VR-mid 0.620 vs 0.672 (−7.7%, p 0.0005), VR start 0.612 vs 0.640 (−4.4%, p 7·10⁻⁷) (DRR §5). Independent support: averaging two unrelated liver models 2.93 vs 3.08 mm (Heiselman et al. 2024); multi-scheme ensembles beat every single scheme even when all are wrong (Meng & Zhang 2007, Multi2 ~58% vs 46–55%). C1: implied ρ 0.778. Test-set confirmation and cover95 still pending. | — |
| E2 | More diverse members (4–6 models) | **Promising** | C1: if ρ stays 0.778, M = 6 gives −9.7% and M → ∞ −11.8%. Lowering ρ needs data/representation differences, not seeds (Gontijo-Lopes et al.). Measure pairwise member error correlation first. | — |
| E3 | Report the dominant member cluster | **Disproved** | +22.3% (better on 0%) VR-mid (NSR Step 4); the larger cluster is more often wrong. | Hyp |
| E4 | Geometric median report | **Disproved** | +1.6% (DRR §4). N3's isotropic scatter makes median ≈ mean. | Hyp |
| E5 | Oracle min(filter, hold-last) selector | **Settled** | Ceiling −1.8% (DRR §4 #11). | — |
| E6 | Hold-last and blends | **Disproved** | +379% (DRR); N1 hold-last 3.74 / 4.17. | Hyp |

## 1F. Observation models, trackers and re-identification

| ID | Idea (short) | Class | Evidence and reasoning | Cause |
|---|---|---|---|---|
| F1 | L1 unlabelled points + Hungarian + ICP | **Settled** | 2.2× oracle error on sim, 1.4× on VR (P4 §14); whole patches slip one spacing. Replaced in practice by real trackers. Slip fixes (F15, F16) untested. | Hyp/Cond |
| F2 | L2 rendered-depth residual only | **Limited** | Depth's Fisher information is rank 1 along the normal: provably blind to sliding (MATH). | Hyp |
| F3 | Sparse identity anchors as observations | **Modify** | Entered as ordinary localised observations, so localisation tapered them to zero (MATH, inference). The association-cost form (F15) was never run; only relevant if markers return (F9). | Impl |
| F4 | Simulated 80% re-ID tracks | **Superseded** | Real trackers re-identify only 44% / 35% of moved points (TAPNext++, NSR Step 2). | — |
| F5 | Batched GPU member renderer | **Settled** | Adopted (4.1–11.1 ms; IoU 0.92–0.96). | — |
| F6 | Real point trackers on rendered video | **Settled** | TAPNext++ adopted; penalty +20% to +75% face value (NSR Step 2). | — |
| F7 | Sceptical filter (GRF) | **Settled** | Adopted; cuts the penalty to +7% / +8.7% (pattern). | — |
| F8 | Coded-print cloth instead of a tracker | **Settled** | 38–50% worse than TAPNext++ as a replacement (NSR 2f); single-frame decoding at 1024 px, read rates 12–33% suggest decoding limits. Hybrid (F9) untested. | Impl/Cond |
| F9 | TAPNext++ + markers hybrid | **Unexplored** | No new evidence. (Invisible markers are more valuable as ground truth, J7.) | — |
| F10 | Fine-tune TAPNext++ on rendered cloth | **Promising** | Texture is the largest measured sim-to-real factor for cloth perception (aRTF: uniform colour 35.1 vs random textures 54.3 mAP, `datasets_benchmarks` Q3), and plain cloth costs the filter +44% (NSR). Untested. | — |
| F11 | Drop labels disagreeing with neighbours | **Unexplored** | Partly covered by GRF; no new evidence. | — |
| F12 | Drop-out pseudo-observations | **Settled** | 41% / 38% vs 44% baseline (NSR real data). | Hyp |
| F13 | Per-track R from forward–backward error | **Unexplored** | No new evidence. | — |
| F14 | Heteroscedastic tracker R | **Unexplored** | TAPNext++ outputs no confidence (DRR §8.4). New related prior art: ViTrust learned per-point trust (arXiv 2611.28815, abstract only). | — |
| F15 | Anchors as association costs | **Unexplored** | Moot while trackers are used. | — |
| F16 | Symmetry-group enumeration of one-spacing slips | **Unexplored** | Mainly for plain-point (L1) settings; moot with trackers. | — |
| F17 | Ensemble-as-MHT re-ID | **Unexplored** | A cheaper relative is a probabilistic-data-association likelihood per member (`data_assimilation_model_error` §5). | — |
| F18 | Cycle-consistency, permutation sync, Ultrack | **Unexplored** | No new evidence. | — |
| F19 | Strain / geodesic identity gate | **Unexplored** | No new evidence. | — |
| F20 | Information-value tracker query placement | **Promising** | The empirical observability Gramian is additive over visible points (W = Σ W_o, Qi, Sun & Kang 2015), which gives a principled score for where to spend queries; drifter placement in Lagrangian DA is the analogue (`distributional_dynamics_hybrid_filters` §C). Untested. | — |
| F21 | Per-pixel canonical (panel, u, v) map | **Modify** | N7: on top of a full-garment state, observing revealed surface adds only −3.4% / −2.9% (failed its −10% go rule), though it helps never-seen cloth (0.804 → 0.672 VR-mid, 0.707 → 0.517 VR start). DRR's −5% to −15% prediction is revised down. Reposition as an identity-robustness and never-seen-cloth tool, after D2a. | — |
| F22 | Per-pixel layer-count observation | **Promising** | Layer count/order at the grasp is the hidden-layer failure the manipulation literature names (UniFolding two-layer loop, FlingBot half-fold, DextAIRity multi-layer grasp; `manipulation_round2` Q1); AdaFold layer labels cut fold-state error 0.39 → 0.04 (Q4). Oracle go-check (≥ 6% VR-mid) unrun. | — |
| F23 | Layered depth observation (ClothCast) | **Promising** | ClothCast 4-layer LDI: occluded-cloth Chamfer 14.2 → 9.4 mm, hidden points 15.2 mm (Table 4) — but Chamfer is blind to in-plane drift, and hidden points "do not reliably appear where hidden cloth is revealed". Prior art; untested here. | — |
| F24 | Per-frame completion as a pseudo-observation | **Promising** | Stronger generative estimators now exist (ClothCode T-shirt 1.211 cm all-vertex MDE in its own sim; flow-matching estimator arXiv 2610.30988) but none reports occluded-only error. Go-check unrun. Also the candidate initialiser for D2a at mid-manipulation starts. | — |
| F25 | Per-frame completion as replacement estimator | **Modify** | Rejected by reasoning against GarmentTracking (0.95 spacing all-vertex Dcorr). Newer estimators are stronger in their own simulators, but have no persistence (ClothCode free rollout 0.725 → 1.654 cm). Reconsider as an initialiser or ensemble member, not as a replacement. | Hyp (by reasoning, outdated) |
| F26 | History-window amortised estimator | **Promising** | L2: with the fold history observed, the simple-fold state is unique (own enumeration, `topology_folding_representations` Q2), so a history-conditioned estimator targets the information that decides layer order. Go-check unrun. | — |
| F27 | Tactile / capacitive layer counting | **Supported** | ReSkin: 0 / 1 / 2 / 3 layers correct 1.000 / 0.999 / 0.866 / 0.478; DenseTact rubbing 98.21% (`manipulation_task_state` Q3). Directly observes the discrete layer state at the grasp. Cannot locate buried cloth; needs hardware. | — |
| F28 | Boundary heading from a depth-normal strip | **Unexplored** | No new evidence. | — |
| F29 | Whole depth cloud as evidence | **Promising** | Stack thickness ≈ ply × cloth thickness bounds the number of layers though not their order (`topology_folding_representations` Q2). Untested. | — |

## 1G. Multi-hypothesis and fold models

| ID | Idea (short) | Class | Evidence and reasoning | Cause |
|---|---|---|---|---|
| G1 | Fold-Bank EnKF over origami layer orders | **Superseded** | MATH: wastes the budget (1,392 orders vs 8 at L = 8). Now superseded by the simple-fold family: 3 + 2k continuous dimensions (5 / 7 / 9 / 11 for k = 1–4) and ≤ 4^k discrete choices per sequence (`topology_folding_representations` Q1) — D3. | — |
| G2 | O9/F11 fold-hypothesis mixture filter | **Superseded** | Replaced by G3, now by D3. | — |
| G3 | Fold-Grammar Bank (5b) | **Superseded** | D3 states the same idea in a tractable, provably valid form: fold-sequence code + fold parameters + residual, each hypothesis checked with Akitaya's O(n³) facewise constraints; the non-crossing constraint (C15) is its first instance. The deprioritising statistics were metric-dependent (the wrong-layer test fires at ~0.4 spacing, SFT Fact 10). | (d) unclear |
| G4 | Elastica hidden-flap template | **Limited** | Cotton single jersey bending length ≈ 0.71 cm (KES B 0.0066 gf·cm²/cm, `physics_simulators_round2` Q3), fold loops 0.5–3 cm, below the 4.1 cm particle spacing; friction beats elastic buckling ~7× at that scale (`physics_mechanics` Q2), so loop shape is sub-grid and frozen. | — |
| G5 | Parity / area / GIA checks; weight hygiene | **Superseded** | Akitaya's facewise constraint set is exact (Theorem 1) and cheap for ≤ 16 faces. | — |
| G6 | IMM / GMM-EnKF / RBPF / localised PF weights | **Modify** | In the literature, discrete-mode gains under occlusion come from the mode *prior* (OPF, OPNet), not from observations (`distributional_dynamics_hybrid_filters` §B). N8 shows modes exist, but no observation picks the mode (L1). Use modes to allocate members (D9), not for likelihood weighting. The AUC gate was never run. | — |
| G7 | Generative member seeding | **Promising** | The only route to the right layer when all 48 members are wrong; HuManiFlow best-of-100 is 25–30% better than its point estimate, but samples cannot be selected without observations. Overlaps D4. Go-check (≥ 50% of wrong-layer events with ≥ 1 sample right) unrun. | — |
| G8 | UV-diffusion / panel-chart prior for never-seen parts | **Modify** | N7/D2a: at flat starts the template already supplies never-seen positions; a learned prior is needed only for mid-manipulation starts. Pattern-coordinate diffusion (arXiv 2602.24043) is single-layer. | — |
| G9 | Best-of-S selection by depth fit | **Limited** | Depth carries no in-plane information (F2), so it cannot choose between samples that differ by in-plane drift — the dominant error. | — |
| G10 | CloSE fold parametrisation | **Promising** | CloSE (ICRA 2026) is verified on VR-Folding: T-shirt fold-line RMSE 0.13 (first fold) / 0.20 (second), failure 4% / 10% (`lit_recent_sweep_round2` Q3). Candidate fold-line target for D5 and parametrisation for D3. | — |

## 1H. Smoothing, post-processing and filter-update families

| ID | Idea (short) | Class | Evidence and reasoning | Cause |
|---|---|---|---|---|
| H1 | Fixed-lag / offline EnKS | **Settled** | −0.1% overall (DRR §4 #7). | Hyp |
| H2 | Smoother with oracle truth at reappearance | **Settled** | Ceiling −1.9%; only 19% of hidden particle-frames ever reappear (DRR §4 #8). VR-mid only. | — |
| H3 | Linear-ramp reappearance bridge | **Settled** | −0.1% (DRR). | Hyp |
| H4 | IEnKS / ES-MDA / two-filter smoother | **Limited** | Same reach limit as H2 (19% reappear). | — |
| H5 | Gate-rejection diagnostic, reacquisition rule | **Promising** | Small. Apte & Jones (2013): after long unobserved intervals the prior becomes non-Gaussian (annular "shear"), so reacquisition is a distinct problem. Gains on hidden error are bounded by the smoothing ceiling. | — |
| H6 | Learned corrector / bidirectional refiner | **Promising** | Code ready, not run. N3 removes a global or scalar bias but not a context-dependent one, which is what a corrector would learn; literature gains vs tuned baselines are small (spine D10: 2–3%). Open-loop run ~4 h. | — |
| H7 | Deterministic LETKF / ETKF | **Unexplored** | No new evidence; hidden error is information-limited, so expect little. | — |
| H8 | Localisation radius from measured correlation length | **Unexplored** | No new evidence. | — |
| H9 | Physics-structured hybrid covariance | **Unexplored** | No new evidence. | — |
| H10 | Filter-hygiene bundle | **Unexplored** | No new evidence. | — |
| H11 | Particle flow, EnSF / EnFF, QCEFF, KalmanNet, SVGD | **Limited** | When observations carry no information about the hidden part, any exact update leaves it where the forecast puts it (spine A3). EnSF-LR (arXiv 2606.28264) had to add back an EnKF regression step because score filters leave unobserved variables unconstrained. | — |
| H12 | Score-based data assimilation with trajectory diffusion | **Limited** | As a smoother it is bounded by the −1.9% ceiling; as a multimodal prior it reduces to D4/G7. | — |
| H13 | Learned analysis step (FlowEF / EnFF) | **Limited** | L1: an analysis step can only use observation information, which is absent for buried motion; learned increments are ~0 where nothing is observed (Farchi et al.). | — |
| H14 | Negative information / occlusion likelihood | **Disproved** | Strongest form = C13: +7% to +20% worse. | Hyp |

## 1I. Geometry, Shape-from-Template and rigidity

| ID | Idea (short) | Class | Evidence and reasoning | Cause |
|---|---|---|---|---|
| I1 | Kabsch / ARAP from visible tracked neighbours | **Disproved** | Now confirmed on 70 dev garments: moving hidden particles share a rigid step with ≥ 3 tracked visible particles in 1.6–11.0% of cases (N2); kinematic transfer 2.02 / 2.14 vs filter 0.84 (N1). | Hyp |
| I2 | ARAP with anchors from both panels | **Disproved** | The earlier 3-episode smoke test was weak, but N1 (any visible particle, true positions: 1.25 / 1.32 vs 0.84) and N2 (any visible: 8.3–29.1%) settle it on 70 garments. | Hyp (earlier Cond now resolved) |
| I3 | Front/back twin anchor | **Disproved** | Twin gap 1.2 > filter error 0.84; panels slide > 1 spacing (DRR, SFT). | Hyp |
| I4 | Other-panel particles as rigid anchors | **Disproved** | N2: far, other-layer anchors exist (62–69% of anchored moving cases) but anchored moving particles are only 2–29%; N1 oracle 1.25. | Hyp |
| I5 | Gripper as rigid anchor | **Disproved** | Error rises 0.53 → 0.61 (SFT Fact 9); N8: only 15–17% of hidden steps move with the hand. Note the apparent conflict with ClothCast's useful gripper-rigid prior: ClothCast's simulator uses grasp springs on a whole layer region, VR-Folding pins 8 particles (`physics_simulators_round2` Q1). | Hyp |
| I6 | Developable ruling extension; hole interpolation | **Limited** | Applies to ~1–2% and ~0.3% of hidden particle-frames (SFT Fact 7). | Hyp (reach) |
| I7 | SfT / maximum-depth convex program | **Limited** | Inextensibility inequalities are slack on hidden cloth (39–43% compressed > 10%); "MDH never estimates invisible points" (SFT). | Hyp |
| I8 | Buried cloth is static | **Disproved** | Hold-last 3.74 / 4.17 (N1). N8 refines it: 44–56% of hidden *steps* are near-static relative to the hand, so "static" is one motion mode, not a prior. | Hyp |
| I9 | Layer-index depth placement | **Limited** | It fixes only the out-of-plane part (≤ 21% of wrong-layer squared error, DRR §2.1). | — |
| I10 | History-based hole filling (MeshIK) | **Limited** | Only 19% of hidden particle-frames reappear and buried cloth moves 2.6–5.5 spacings while hidden (DRR §2.2), so past shapes are stale. | — |
| I11 | GW / functional maps / mmWave see-through | **Limited** | Maths: zero cost difference between the right answer and a slip; flat cloth has no curvature; mmWave ~1 cm resolution vs 0.1–1 mm layers (BL). | Hyp |

## 1J. Evaluation, data, infrastructure and framing

| ID | Idea (short) | Class | Evidence and reasoning | Cause |
|---|---|---|---|---|
| J1 | Wrong-layer-rate metric | **Modify** | It fires for errors of ~0.4 spacing (SFT Fact 10), mixing in-plane drift with true layer swaps. Replace by per-ray layer-order accuracy and the front-of-visible rate (`datasets_benchmarks` Q4) and report in-plane drift separately. | — |
| J2 | Development set (70 garments) | **Settled** | Costs nothing measurable (NSP 0b). | — |
| J3 | Parallel episode runner | **Settled** | Slower (156 s vs 108–115 s). | Impl |
| J4 | Moved-point re-ID metric | **Settled** | Adopted. | — |
| J5 | VR-Folding-compatible Dcorr / A3cm + hidden-only score | **Supported** | The SOTA comparison double-counted the real-tracker penalty (inventory contradiction 31; spine C3), so DRR's "about on par" claim must be recomputed. A3cm also counts wrong-layer estimates as correct when stacks are < 3 cm apart (`datasets_benchmarks` Q4). ~1–2 h. | — |
| J6 | RGBench real robot-fold pipeline | **Settled** | Done; moved-point rescoring 90% of 30 folds (post hoc, NSR). | — |
| J7 | Capture rig / hidden-layer GT rig | **Modify** | N5: a below-table camera would add only ~3–6 points of hidden coverage (net of the false-visible floor), four obliques ~10–12; buried cloth is mid-stack. Shift the rig to STIR-style invisible UV/IR markers scored at endpoints (`cross_domain_deformable_tracking` §4) and report against the real repeat spread (cloth-var sensing floor 2–4 mm). | — |
| J8 | Flat'n'Fold multi-view recordings | **Promising** | Still the only real data where another view gives truth for points hidden in the input view (`datasets_benchmarks` Q1); access by request; draft request unsent. | — |
| J9 | Second simulator cross-check | **Supported** | L5: VR-Folding's buried-layer physics (Obi PBD, 8-particle kinematic pinch, plastic bending creep, 3 self-collision iterations) is unvalidated, so N1/N6 are Obi statements. ClothCastBench (mass-spring, layered GT) is the natural second simulator if released. | — |
| J10 | 200 three-action multi-fold sim episodes | **Unexplored** | No new evidence. | — |
| J11 | Phase 6 full factorial | **Modify** | The surviving switches changed (multi-model ensemble, full-garment state, non-crossing); rebuild the factorial around them. | — |
| J12 | Fractional-factorial screening design | **Settled** | Used in Phase 2 (26,112 episodes). | — |
| J13 | Choose presets from observable cues | **Unexplored** | No new evidence. | — |
| J14 | Reduced-order / modal state | **Promising** | N2: 5–9 rigid pieces per step (~30–55 parameters) cover 75–92% of motion vs 675 coordinates; but the hidden moving part is exactly what the visible pieces miss. Lie-algebra patch coordinates for hidden carried patches (`data_assimilation_model_error` §2) are a concrete form. | — |
| J15 | Reframe: estimate grasp points, fold state, layer count | **Supported** | N4: 68% / 63% of hidden cloth is outline; 47% / 40% of grasped particles are hidden just before contact. Literature: hidden-layer manipulation failures are layer count/order at the grasp (`manipulation_round2` Q1); full-state estimates do pay off for model-based folding (MEDOR 0.391 → 0.651 → 0.800). | — |
| J16 | Filter broken VR-Folding clips | **Unexplored** | No new evidence. | — |
| J17 | Protocol A (flat start on own sim) | **Superseded** | The VR start protocol (tracking from a flat frame 0) covers it and is where D2a is realistic. | — |

## What the rejected ideas teach, by cause

Most rejections had a **wrong underlying hypothesis**, and the new diagnostics explain why with one mechanism: the hidden motion is not in the current observations (L1). This covers the depth rules (C1, C4, C13, H14), the rigid-anchor family (I1–I5, D29), identity and held-particle inputs (D21, D22), point-report tricks (E3, E4, E6) and filter-state training (D12). These should stay closed on VR-Folding.

A smaller group was rejected for **inadequate implementation**: the damped-velocity transition (A6, later succeeded as an input), sparse anchors entered as localised observations (F3), the camera-ray free-space push (C17), robust inflation standing in for a Student-t update (C8), coded cloth decoded single-frame (F8), and the see-this-frame post-correction (D14). D14 and C17 are the two with measured headroom (oracle −15.4%; p90 −40%) and a named fix.

The rest were closed under **insufficient experimental conditions**: geodesic attention (A16), training input noise and unroll (D8, D9), Tops data (D17), material estimation (D3), tangent guard (B19), uncertainty re-tune (B16) and Tops-only on real data (D18). For two of these the new evidence changes the case: D3 cannot work on VR-Folding by construction (no material randomisation in the folding path), and A16's pure geodesic bias now looks like the wrong direction (N1, N2). For I2 the condition problem is resolved the other way: N1 and N2 confirm the rejection on 70 garments.

## Overlooked ideas that become relevant now

These ideas were absent, or only implicit, in the old documents; the new evidence makes each worth a test. Each line gives the evidence and the first falsifiable check.

| # | Idea | Why now (evidence) | First test |
|---|---|---|---|
| O1 | **Estimate the whole garment**, not only particles visible at the first frame (D2a) | N7: −6.7% VR start with template initialisation (realistic), −13.8% VR-mid (partly oracle init). Mechanism: the model was trained on whole garments. | Pre-registered filter test on dev: ≥ 3% on VR start, VR-mid not worse; then a completion-prior initialiser for mid starts (F24). |
| O2 | **Task-relevant metrics**: next-grasp-point error, outline error, layer count at the grasp, gating (act/defer) curves | N4 (47% / 40% of grasp targets hidden one frame before grasp; median error then 0.48 / 0.47); manipulation failures are layer count/order at the grasp (`manipulation_round2`). | Add the metrics to the harness; report for the reference and the ensemble. |
| O3 | **"Swap the state, keep the planner"** experiment linking our error to task success | MEDOR ladder 0.391 → 0.651 → 0.800; Cloth-Splatting MPC 7.3 / 1.2 / 0.8 (×10⁻³); no published noise-sweep curve exists (`manipulation_round2` Q3). | Replay a simple MPC fold in sim with ground-truth vs filtered vs perturbed hidden state. |
| O4 | **Benchmark physics validation** (L5) | VR-Folding = Obi PBD; 8-particle kinematic pinch; plastic creep; gravity claim checked and corrected (−9.81 after loading). | Re-run N1, N6 and the floor test on a second simulator; test whether relative motion is larger when the 8 pinned particles sit on another layer (`physics_simulators_round2` go-check). |
| O5 | **Distributional dynamics** (D4) | N3: error = unbiased scatter ~14% of carried distance; CRPS retrofits give −20% to −54% rollout CRPS in PDE surrogates (Diaconu et al.). | Spread–error ratio by carried distance after a CRPS fine-tune; then filter test. |
| O6 | **Determinism floor / repeatability-normalised error** (L3) | cloth-var: repeat spread 1.2–118 mm; light cloth 55–118 mm in dynamic folds; simulators reproduce neither magnitude nor ordering. | Report real-data error relative to measured repeat spread; never claim below it. |
| O7 | **Motion modes as member allocation** (D9) | N8: hidden steps 44–56% ≈ 0, 15–17% ≈ 1, 27–36% intermediate relative to the hand; no observation picks the mode. | Oracle headroom: feed true mode labels to the forecast; build only if the gain is large. |
| O8 | **Observability Gramian diagnostic** | Formula verified against two sources (Boyacıoğlu et al. 2024; Qi et al. 2015); it formalises L1 and ranks visible points for tracking (F20). | Patch-level Gramian on a few dev windows; project filter error onto near-null directions. |
| O9 | **Rigid (Lie-algebra) coordinates for hidden carried patches** | Apte & Jones (2013): EnKF fails on unobserved variables when priors become annular; >90% of hidden motion is locally rigid (SFT Fact 2). | Compare ensemble spread shape in Cartesian vs patch-SE(3) coordinates on long hidden spells. |
| O10 | **Targeted stochastic forcing calibrated from training residuals** | Superfloe recipe: σ̃ = std of the missing-force change over one observation interval (Chen, Deng & Stechmann); fits N3's scatter. | Fit σ̃ per hidden-patch class from dev residuals; check calibration (B13). |
| O11 | **Fold-structured state check: simple-fold residual on GT** (D3) | Simple-fold family has 5–11 dimensions for 1–4 folds; whether real garment residuals are small is unknown. | Fit (fold code, parameters) to VR-Folding GT frames; compare residual RMS on hidden particles with today's error. |
| O12 | **Measure member error correlation before adding members** | C1: ρ ≈ 0.778 implies saturation near −12%. | Pairwise drift correlation of the 3 models on dev. |
| O13 | **Active reveal actions and extra views** (D6, D7) | L1: information is absent passively; N5: obliques +10–12 points; no cloth work plans by expected information gain over hidden geometry (`manipulation_round2` Q2). | In VR replay, value of a "peek" (error drop on revealed region) vs action cost. |
| O14 | **Garment/material latent inferred in context from visible motion** | In-context world model: matched material context 1.5× better (arXiv 2610.30988); material explains 61% of real variance (cloth-var). Not testable on VR-Folding folding data (no material variation). | Real-data or multi-material-sim test only. |
| O15 | **Soft (PDA-style) association likelihood** | Real trackers re-identify only 35–44% of moved points; the hard gate discards information (`data_assimilation_model_error` §5). | Replace the hard gate by per-member association weights on the dev set. |
| O16 | **Invisible-marker endpoint ground truth on real cloth** | STIR uses IR-fluorescent tattoos scored at clip endpoints; DOT uses UV dye. No real dataset has folds + actions + hidden-layer GT. | Pilot: UV ink on a T-shirt, endpoint scoring after unfolding. |
| O17 | **ClothCast-style gripper-rigid member** | ClothCast rigid prior alone 21.2 mm, with residual 14.5 mm; a structurally different member lowers ρ (Gontijo-Lopes). | Add as the 4th ensemble member; measure correlation and gain. |

## Contradictions between documents, and their resolution

### Contradictions listed by the inventory (§4), with the latest position

| # | Topic | Resolution (latest position) |
|---|---|---|
| 1 | Value of more training data | More data helps: −9.4% VR start, −2.7% VR-mid (NSR §6); the early "flattens" reading was wrong at scale. |
| 2 | Floor after perfect motion | The tracked-point floor is process noise, 0.07–0.08 with oracle observations (NSR §2), not 0.32–0.38. |
| 3 | Motion-model share of error | About 80% (NSP §1), not 50%. |
| 4 | Reading of Step 4 | Error is in-plane drift of carried cloth; a better forecast distribution (multi-model) is what passed (DRR). |
| 5 | Nature of wrong-layer error | Mostly sideways: 79% in-plane (DRR §0, §2.1); "misdiagnosed". |
| 6 | Layer gap on VR | Two statistics; the latest measured value is 0.70–0.76 (DRR §2.1, SFT Fact 10). |
| 7 | Multi-model priority | Passed (−7.7%, DRR §5); test-set confirmation pending. |
| 8 | √(ρ + (1−ρ)/M) attributed to Hagedorn 2005 | Not in that paper (VER); now presented as a generic formula (`own_diagnostics` C1). |
| 9 | Smoothing | Ruled out: oracle ceiling −1.9% (DRR §4). |
| 10 | Training-set size | 672 = 742 − 70 dev; the 672 model is the reference. |
| 11 | 580 vs 581 downloaded garments | Unresolved off-by-one (161 + 511 + 70 = 742 implies 581). |
| 12 | Hu DOT reference 0.247 vs 0.297 | Both valid, different protocols. |
| 13 | Our best on DOT | Physics + material estimation 0.278 (PR). |
| 14 | Gain over Hu on VR | Range −61% to −67% (PR). |
| 15 | Gain over Hu on sim | Rounding (23–24%). |
| 16 | Phase 0 VR numbers | Test set and statistic changed; PR median 0.741 is the latest base. |
| 17 | Hu's small hidden Q | Earlier critique withdrawn (PL §5a). |
| 18 | CČC test design | Geodesic attention tested only in Phase 5 (no VR gain). |
| 19 | Pre-registered keep rules | Were not applied as written in Phase 2. |
| 20 | Stale status headers | File bodies (results) supersede their "plan only" headers. |
| 21 | Fold-Grammar Bank expectation | Not built; now superseded by D3. |
| 22 | Geodesic attention rejected vs listed as next | Parked sim-only; this document reclassifies it as "Modify" (A16). |
| 23 | Step 1 pass rule 0.634 vs 0.667 | Changed silently when the reference switched to the real tracker. |
| 24 | VR-mid reference 0.656 / 0.670 / 0.664 / 0.672 | 0.672 is the real-tracker reference (NSR, DRR). |
| 25 | Real-cloth reappearance 41% vs 44% | Unexplained 3-point difference. |
| 26 | Real-garment transfer verdict | SDK quotes the post-hoc moved-point 90%; plain reappearance 41%. Both stand, flagged post hoc. |
| 27 | 80% re-ID assumption | Measured 44% / 35% moved re-ID (NSR Step 2). |
| 28 | Coded cloth | Does not replace a tracker (NSR 2f). |
| 29 | See-this-frame | Closed by NSR; this document reclassifies D14 as "Modify" because of the noise and plumbing confounds. |
| 30 | SfT note completeness | `deep_sft_isometry.md` refers to a §5.5 that does not exist; appears truncated; unresolved. |
| 31 | What "0.67" means in the SOTA comparison | 0.672 is already the real-tracker number; SOTA and DRR §8.1 double-count the tracker penalty. Recompute (J5). |
| 32 | Wrong-layer event split | NSR Step 4: all-wrong 58–66%; LCO's 53–69% and SOTA's 4–7% are inconsistent with it. |
| 33 | Depth-rule penalty | +5% to +24% overall: VR-mid +7 / +20%, VR start +5 / +24% (P5 §11). |
| 34 | Wrong-layer magnitudes | Different quantities; NSR Step 4 error share (53–61%) is the latest. |
| 35 | Growth law | Exponent 2 adopted; N3 now gives a measured carried-distance law (B8). |
| 36 | DOT coverage 0.66 vs 0.61–0.81 | Per-sequence vs aggregate; not reconciled. |
| 37 | Runtime | ~2–10 s per episode (SDK). |
| 38 | Phase 6 scope | Learned physics correction excluded from Phase 6 (RM). |
| 39 | Ensemble size | 48 members. |
| 40 | Unit "T" for per-frame cost | Internal inconsistency in MATH / SYN; unresolved. |
| 41 | Floor-test numbers | Consistent within subsets (60 vs 12 episodes). |
| 42 | Velocity | Velocity transitions diverge; velocity *input* works. Different mechanisms. |
| 43 | Effect shrinkage validation → test | Final full-set numbers are authoritative (−4.7% / −6.7%; −1.4% / −2.7%). |
| 44 | ClothAtlas / ClothCode numbers | Both p90 pairs correct, different protocols (VER). |
| 45 | Six wrong citation identifiers in LFT | Corrected in VER §1a. |

### Contradictions found in this re-evaluation

| # | Earlier statement (file) | Conflicting evidence (file) | Resolution |
|---|---|---|---|
| R1 | "156 distinct ideas" (`prior_ideas_inventory.md`, Totals) | The listed group counts and the table rows sum to 177 | 177 rows; the total line is an arithmetic slip. |
| R2 | VR-Folding gravity is 3 m/s² "for all tasks" (`physics_simulators_round2.md` Q1) | Repo check: −3 m/s² only at loading and in an automatic grasp routine, then "gravity restored" to −9.81 (`own_diagnostics.md`, verification note) | Normal gravity during human folding is most likely; the inference that VR-Folding shows *more* slip than real cotton because of low gravity is unsupported. N6 (slip flat in acceleration) is consistent with normal gravity. |
| R3 | "Headline median ≈ 0.62–0.67 with a simulated tracker; a real tracker adds +20% to +75%" (`00_project_brief.md`) | 0.620 and 0.672 are real-tracker (TAPNext++ + GRF) numbers; the simulated-tracker dev numbers are 0.670 / 0.656 (VR-mid) and 0.589 (VR start) (NSR §5, DRR §5) | Same double count as contradiction 31, repeated in the brief. |
| R4 | An MSE forecast regresses toward the conditional mean and systematically under-transports hidden cloth (`distributional_dynamics_hybrid_filters.md` §A, inference 1) | N3: β = 0.988 / 0.979, no shrinkage in any hidden-duration bin except 41+ (β 0.94–0.95, i.e. over-prediction) | The shrinkage mechanism is disproved. Distributional training is still justified, but for honest spread and member decorrelation, not for removing a bias. |
| R5 | A buried flap is "slaved" to the layer above at human folding accelerations (`physics_mechanics.md` Q1, Q5) | N1: covering cloth does not carry buried particles (relative/own median 0.81 / 0.77); N6: relative motion ≈ 60% of own motion, flat in acceleration | Holds for VR-Folding's Obi physics; untested for real cotton (no measurement exists). Do not build a friction-slaving prior on VR-Folding; re-test on a second simulator or real data. |
| R6 | Carrier / boundary-condition latent ranked first among transfers (`cross_domain_deformable_tracking.md` §4) | N1, N2, N6: the covering layer is not a carrier; N8: hand-relative modes exist but no observation selects them | Spine D9 keeps it as speculative, valued for spreading members across modes rather than identifying them. |
| R7 | Model-space (LDM) bias correction ranked second (`data_assimilation_model_error.md` §6) | N3: no average bias; cross-validated rescaling +0.0% / +0.5% | Only a context-conditional bias could remain; the prepared learned corrector (H6) tests that directly. |
| R8 | Layer order ambiguous "in 13–52% of folded states of a grid sheet with 1–4 simple folds" (`SYNTHESIS_SPINE.md` §A4, L2) | The enumeration table gives 0.00 for k = 1 and 0.13–0.52 for k = 2–4, and the fraction is per *observation*, not per state (`topology_folding_representations.md` Q2) | Wording correction to the spine: "13–52% of observations for 2–4 simple folds (0% for one fold)". The conclusion (history is needed) is unaffected. |
| R9 | Filter reference "0.84" mean over hidden particle-frames, VR-mid, real tracker (`own_diagnostics.md`, from research_diag) | "0.818" mean over particle-frames for the same real-tracker setting (SFT §5.4; NSR tether table) | Two runs of the mean statistic differ by ~0.02; neither is the headline median (0.672). Unreconciled; does not change any conclusion. |
| R10 | arXiv 2608.19490 cited as a laundry-folding failure study (`manipulation_task_state.md` Q1) | It is a VLA fine-tuning paper whose only laundry task is "pick up laundry and place in basket" (`manipulation_round2.md`, corrections) | Do not cite it as folding evidence. |
| R11 | ClothCastBench has "up to 5 layers under each pixel" (`datasets_benchmarks.md`) | ClothCast's method represents 4 surfaces (13% of labelled layer pixels unrepresented); its appendix says 6 surfaces (`lit_recent_sweep_round2.md` Q2; `datasets_benchmarks.md`) | Model output ≤ 4 surfaces; the labels hold 5 (main text) or 6 (appendix). The paper is inconsistent; unresolved until data release. |
| R12 | "We are about on par with the published state of the art" (DRR §0 point 6) | Contradiction 31 / R3 (double-counted tracker penalty); A3cm and Chamfer metrics are blind to wrong-layer and in-plane error (`datasets_benchmarks.md` Q4) | Withdraw "on par" until J5 recomputes a VR-Folding-compatible score. |
| R13 | Canonical (panel, u, v) map predicted −5% to −15% with a real tracker (DRR §10 rank 5) | N7: observing revealed surface on top of a full-garment state gives −3.4% / −2.9% (perfect observations) | Prediction revised down; the full-garment state itself (D2a) carries most of the benefit. |

## Conclusion

Re-reading the project's 177 ideas against N1–N8 shows that most of the closed lines failed for one shared reason rather than for many separate ones: on VR-Folding the motion of buried, carried cloth is not determined by anything visible at the time. That single fact retires the rigid-anchor, identity-input, constraint and update-rule families together, and it tells us not to reopen them with better tuning. It also points where the next gains can come from — a forecast that is better or more diverse on average (E1, E2, D4), a state that includes the whole garment (O1), information created by sensing or action (F27, O13), and metrics that measure what manipulation needs (J15, O2, O3).

Two cautions travel with every conclusion above. The buried-motion findings are statements about Obi physics, not cotton (L5), and VR-Folding is deterministic while real cloth is not (L3). The most valuable "enabling" work is therefore the unglamorous kind: a second simulator, a VR-Folding-compatible score without the double-counted tracker penalty, and endpoint ground truth on real cloth.
