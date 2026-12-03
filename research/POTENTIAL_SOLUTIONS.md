# Potential solutions for hidden folded-cloth estimation: a catalogue of directions

**Bottom line first.** The error that dominates our hidden-cloth estimate is unbiased scatter in where buried, carried cloth ends up. It grows to about 14% of the distance the cloth travels while hidden, and every ensemble member shares it (`own_diagnostics.md` N3). When an error comes from information the camera never had, no update rule can remove it. Only four kinds of change can: a better or more diverse prior, new measurements, actions that reveal the cloth, or estimating something different.

Three cheap moves have direct support in our own data:
- **Put the whole garment in the filter state (D2a).** In a perfect-observation rollout it gave −6.7% on VR start, with realistic initialisation; −13.8% on VR-mid is partly oracle (N7).
- **Confirm and diversify the multi-model ensemble (D1).** It gave −7.7% and −4.4% on dev. A correlation model predicts saturation near −10 to −12% (C1).
- **Build the non-crossing constraint (D3a).** Crossed estimates carry 22–23% of hidden error. Our own arithmetic says that fixing only the side would recover much less than that (§3, D3a).

Two reformulations are the most valuable longer-term bets:
- **Task-oriented estimates with confidence gating (D5).**
- **Actions chosen for information gain (D6).** No prior work on continuous hidden cloth geometry was found.

Two strands are prerequisites rather than solutions, because our headline facts about buried motion are statements about the Obi simulator, not about cotton:
- **Benchmark reform (D8):** new metrics, a second simulator, and real invisible-marker ground truth.
- **New sensing (D7).**

Every number below comes from the notes in `research_notes/Cloth state estimation new directions/` or from the project files named in brackets. Predictions are labelled **Prediction**. Novelty is stated only relative to the searches recorded in those notes.

Sibling documents in this package:
- `MASTER_RESEARCH_REPORT.md`: the overall narrative.
- `MATHEMATICAL_ANALYSIS.md`: derivations behind the bounds used here.
- `RESEARCH_EVIDENCE.md`: our own measurements N1–N8, C1–C2.
- `LITERATURE_DATABASE.md`: all external sources with status.
- `RESEARCH_LANDSCAPE.md`: field map.
- `PRIOR_RESEARCH_REEVALUATION.md`: re-reading earlier rejections.
- `RESEARCH_INDEX.md`: index.
- `EXPERIMENTAL_ROADMAP.md`: the experiments that test each direction here.

---

## 0. How to read this document

**Units.** Errors are in particle spacings. One spacing is the nearest-neighbour distance, about 4 cm on VR-Folding T-shirts (3.2–4.2 cm; `own_diagnostics.md`).

**Two error statistics appear:**
- **Headline (HE):** the project statistic. It is the median over episodes of the per-episode hidden-particle error. In `perception/metrics.py` the per-episode value is the time-average of the per-frame *mean* hidden-particle error (`Metrics.frame` / `summary`). The brief for this package calls it a "per-episode median". The code is what produced every quoted headline, so this document uses the code's definition.
- **Mean over hidden particle-frames:** used by the diagnostics (N1–N8). It runs about 0.1–0.15 higher than HE for the same runs (`DEEP_RESEARCH_REPORT.md` §11).

**Reference numbers** (dev = 70 held-out T-shirts; real tracker TAPNext++ plus the sceptical gate):

| System | HE, VR-mid | HE, VR start | Source |
|---|---|---|---|
| Single model (reference) | 0.672 | 0.640 | `DEEP_RESEARCH_REPORT.md` §5 |
| 3-model ensemble (current best) | **0.620** | **0.612** | `DEEP_RESEARCH_REPORT.md` §5 |

The diagnostics' filter reference on the mean-over-particle-frames statistic is 0.84 on VR-mid (`own_diagnostics.md` header).

**Tiers** (from `SYNTHESIS_SPINE.md` §D):
- **E:** established or measured in our system.
- **P:** promising extension with supporting evidence.
- **S:** speculative hypothesis.
- **F:** fundamentally different formulation.

Directions D1–D11 keep their spine IDs. Where the notes justify it, a direction is split (D2a/D2b, D3a/D3b, D7a/D7b, D8a–D8d, D10a–D10c). Three directions are **added**: D12, D13 and D14. Each is labelled "(added)" with its evidence base.

**Each direction has eleven parts:**

| Part | Content |
|---|---|
| 8.1 | Core idea |
| 8.2 | Scientific foundation |
| 8.3 | Mathematical formulation |
| 8.4 | System architecture |
| 8.5 | Why it could work |
| 8.6 | Failure conditions |
| 8.7 | Compute |
| 8.8 | Data |
| 8.9 | Implementation feasibility |
| 8.10 | Experimental validation |
| 8.11 | Novelty assessment |

The experiment IDs in 8.10 (for example S2-01) refer to `EXPERIMENTAL_ROADMAP.md`.

**Measured costs used throughout:**

| Cost | Value | Source |
|---|---|---|
| Filter, per episode | 4–22 s | `PROJECT_REVIEW.md` P7 |
| Filter, per episode (later figure) | ~2–10 s | `SDK_DESIGN.md` §4 |
| Full VR test set (208 garments) | ~1 h per configuration per VR set | `PROJECT_REVIEW.md` P7 |
| TAPNext++ on the laptop | ~17 fps | `SDK_DESIGN.md` §4 |
| Training a new motion-model member | ~2–4 h | `DEEP_RESEARCH_REPORT.md` §10 |
| Prepared learned corrector | ~4 h | `DEEP_RESEARCH_REPORT.md` §7 |

The two per-episode filter figures disagree; the inventory records this as contradiction 37. The hardware is an RTX 4050 laptop GPU with 6 GB, and the machine has 15 GB RAM. No more than 2 heavy jobs should run at once, because more than that crashed a run on 1 Dec.

---

## 1. The weaknesses the directions are judged against

Each direction's part 8.5 points to one or more of these measured weaknesses.

| ID | Measured weakness | Evidence (file) |
|---|---|---|
| **W1** | Forecast drift of buried, carried cloth: unbiased scatter ≈14% of carried distance, β = 0.98–0.99, across-track > along-track, shared by all members of one model | N3 (`own_diagnostics.md`); `DEEP_RESEARCH_REPORT.md` §2, §5 |
| **W2** | The filter state holds only particles visible at the first frame. This drops the folded-under context the motion model was trained with. Perfect-observation rollout: −13.8% (VR-mid), −6.7% (VR start) when the whole garment is in the state | N7 |
| **W3** | Newly revealed, never-tracked surface (for example the back panel) is discarded. Kinematic transfer from ANY visible surface beats transfer from tracked particles only: 1.25 vs 2.02 | N1, N7 |
| **W4** | Estimates that cross through a layer: 36–37% of wrong-layer error, 22–23% of all hidden error | `DEEP_RESEARCH_REPORT.md` §6 |
| **W5** | Real-tracker penalty. Moved points are re-identified 44% (pattern) / 35% (plain) of the time. The penalty after the sceptical gate is +7% (pattern) / +16% (plain) | `prior_ideas_inventory.md` §5.1, §5.3 |
| **W6** | Uncertainty for never-revealed cloth cannot be certified. Only 19% of hidden particle-frames ever reappear. DOT never-reappearing cov95 was 0.21 | `DEEP_RESEARCH_REPORT.md` §4; inventory §5.2 |
| **W7** | Benchmark validity. VR-Folding is a deterministic Obi PBD simulation with unvalidated buried-layer physics (L5). Real cloth varies 1.2–118 mm between identical repeats (L3, cloth-var 2610.10801) | `SYNTHESIS_SPINE.md` §A4; `physics_simulators_round2.md` |
| **W8** | Our metric is not what fails manipulation. Literature failures are about layer count or order at the grasp point, and grasp precision. 47% (mid) / 40% (start) of grasp targets are hidden one frame before contact | N4; `manipulation_round2.md` Q1 |
| **W9** | No transfer beyond T-shirts on real cloth. Plain reappearance is better than hold-last on 41% of 34 folds; moved-point rescoring (post hoc) on 90% | inventory §5.6 |
| **W10** | On real cloth, hidden estimates end up in front of the visible surface: 12–24% vs 2–5% for hold-last | inventory §5.6 |

**The fundamental limits from the spine** (`SYNTHESIS_SPINE.md` §A4):
- **L1:** information about buried motion is absent from the camera stream.
- **L2:** layer order from a top view is ambiguous in 13–52% of idealised folded states, even with a perfect tracker.
- **L3:** real cloth is non-deterministic.
- **L4:** only revealed points can be certified.
- **L5:** the benchmark's physics is unvalidated.

---

## 2. The current pipeline and where each direction plugs in

```
 RGB-D frames ──► TAPNext++ 2-D tracks ──► back-project with depth ──► SCEPTICAL GATE (k=3 sd, r_obs 0.2, front 0.5)
     │                                                                        │  y_t = 3-D positions of visible tracked particles
     │ [P4: observation model — perception/filters/observe.py]                ▼
 template mesh (t0) ──► STATE INIT [P1: perception/data/vr.py build/_template; enkf.py run()]
                         │  48 members, today: particles visible at t0 only
 grippers u_t ──────────►▼
                  FORECAST [P2: perception/filters/transitions.py — MixTransition: member i ← model (i mod 3);
                            0.6·ParticleFormer + 0.4·PBD; reach cap, repair]
                         │
                  POST-FORECAST CONSTRAINTS [P3: enkf.py]   (today: caps; D3a would go here)
                         │
                  EnKF ANALYSIS, graph-localised [P5: enkf.py]
                         │
                  POST-ANALYSIS / REPORT [P6: enkf.py, metrics]   (D10a corrector, D5 task readout)
                         │
                  CALIBRATION: adaptive conformal inference from reappearing points [P7: perception/calibration.py]
                         │
                         ▼
                  x̂_t (N×3), Σ_t (N×3×3), flags ──► SCORING [P8: perception/metrics.py, harness/analysis.py]
                                                     └──► (new) ACTION SELECTION [P9: outside the filter; D5/D6]
```

---

## 3. Directions

### D1 — Confirm and diversify the multi-model forecast ensemble (tier E→P)

**8.1 Core idea.** Run different motion models for different ensemble members. Each model drifts in its own way when it moves buried cloth, so averaging across models cancels part of the drift that one model's members all share. The aim is to confirm the existing 3-model gain on the full test sets. Then add members that differ in training data or representation, not merely in random seed, so their drifts are less correlated.

**8.2 Scientific foundation.**

*Own result* (`DEEP_RESEARCH_REPORT.md` §5, `studies/research_mix.py`):

| Protocol | 3-model | 1-model | Change | Better on | p |
|---|---|---|---|---|---|
| VR-mid | 0.620 | 0.672 | **−7.7%** | 67% of garments | 0.0005 |
| VR start | 0.612 | 0.640 | **−4.4%** | 71% | 7·10⁻⁷ |

The prediction written before the run was −1% to −4%. The two extra members were each within noise of the reference on their own (inventory D21).

*Correlation model (C1, `own_diagnostics.md`).* Assume the cross-model-mean error scales as √(ρ + (1−ρ)/M). Then the measured gains imply ρ = 0.778 (mid) and 0.871 (start). The predictions that follow are −9.7% at M = 6 and −11.8% as M→∞ (mid), and −5.5% and −6.7% (start). The formula is generic; the verification pass showed it is not in Hagedorn 2005 (inventory contradiction 8).

*External evidence:*
- **Meng & Zhang 2007** (MWR, `data_assimilation_model_error.md` §1). Multi-scheme ensembles in which every scheme was wrong (Multi2, ~58% error reduction) "systematically outperform" any single-scheme ensemble (46–55%), through smaller bias and larger spread.
- **Li et al. 2009** (MWR). An LETKF whose members all use one model is "blind" to model error.
- **Heiselman et al. 2024 liver challenge** (`cross_domain_deformable_tracking.md` §1). Averaging two weakly correlated FEM methods cut error to 2.93 mm, from 3.08 and 3.31 mm alone (p < 0.001).
- **Gontijo-Lopes et al., ICLR 2022** (`learning_world_models.md` Q4). Error correlation falls as training diverges, in the order seed < hyperparameters < architecture < framework < dataset.
- **FGN** (2506.10772, preprint) builds its ensemble from 4 independently trained seeds × 14 samples.

**8.3 Mathematical formulation.**
- **Variables.**
  - Members x⁽ᵏ⁾, k = 1…48.
  - Models M₁…M_J, with member k using model m(k).
  - Per-model hidden forecast error e_j = b + d_j, where b is the part every model shares and d_j the part specific to model j.
  - σ_j² = Var(e_j) and ρ_ij = corr(e_i, e_j), both measured over hidden particle-frames.
- **Forecast.** x⁽ᵏ⁾_{t+1} = M_{m(k)}(x⁽ᵏ⁾_t, x⁽ᵏ⁾_{t−1}, u_t) + η⁽ᵏ⁾, as in `MixTransition`, `perception/filters/transitions.py`.
- **Error of the ensemble mean with weights w_j** (Σ w_j = 1; w_j is the share of members given model j):

  Var(ē) = Σ_i Σ_j w_i w_j ρ_ij σ_i σ_j.

  With equal σ and ρ this reduces to σ²(ρ + (1−ρ)/J).
- **Selection objective.** Choose the model set S and weights w to minimise Var(ē), subject to two constraints:
  - each member is individually no worse than the reference by more than δ (for example δ = 5%), so that a weak member, such as physics-only, which was +66% / +76% worse on VR (inventory D1), cannot drag the mean;
  - w_j · 48 is an integer.
- **Inferring ρ from a measured gain g at J models** (equal-variance case): ρ = ((1−g)²·J − 1)/(J − 1).
- **Assumption.** Drift errors are roughly exchangeable across models. The test in S1-02 checks this.

**Candidate members, ordered by expected decorrelation** (the ordering follows Gontijo-Lopes; whether it holds for regression rollouts is untested here):
1. A model trained on a disjoint half of the 672 garments.
2. A model with a different representation: a PGND-style grid head (inventory D26), or a different history length.
3. A ClothCast-style analytic member. It moves points rigidly with the gripper that holds them, with distance-weighted blending (λ = 0.05 m), plus the learned model as residual (2611.29369 Eq. 1).
4. Members with a different physics blend: 80/20 or 30/70 instead of 60/40 (`data_assimilation_model_error.md` §1(v)).
5. Seeds and data orders.

**8.4 System architecture.** Only plug point P2 changes.

```
 x⁽ᵏ⁾_t ─┬─ k mod J = 0 ─► M_ref (672-garment velocity model) ┐
         ├─ k mod J = 1 ─► M_rest (rest-coord model)          ├─► 0.6·learned + 0.4·PBD ─► x⁽ᵏ⁾_{t+1}
         ├─ …           ─► M_half-B (other data half)         │
         └─ k mod J = J−1 ─► M_rigid+res (ClothCast-style)    ┘
```

- Everything downstream (analysis, localisation, ACI) is unchanged.
- **Uncertainty handling.** Spread now includes between-model disagreement, so the ACI-calibrated cov95 must be re-checked. It was "not checked" for the 3-model ensemble (`DEEP_RESEARCH_REPORT.md` §5).

**8.5 Why it could work.**
- It addresses **W1** directly. The error is shared within a model (N3), so only between-model diversity can decorrelate it.
- It is the only route that has passed a pre-registered filter test so far.

**8.6 Failure conditions.**
- **Too few models to diversify.** ρ stays high because all candidates are trained on the same Obi data. Then the ceiling is about −10 to −12% (C1) and further members add cost for little gain.
- **The dev-set result does not hold on the test sets** (selection risk).
- **Calibration breaks.** Over-dispersion makes cov95 drift.
- **A weak member pulls the mean.** This happens if the accuracy constraint is skipped.
- **It cannot reach the shared part b.** Diversity cannot remove error common to all models, including any Obi-specific bias (W7 / L5).

**8.7 Computational requirements.**
- Each member still makes one model call per step, so the forecast FLOPs are unchanged.
- The work is split into J smaller batches. The overhead is roughly J kernel-launch groups per step, and GPU memory holds J model copies.
- Per-model memory was not measured in the notes, so check that J ≤ 6 fits in 6 GB alongside TAPNext++.
- Runtime per episode is **Prediction:** within the measured 4–22 s, with ≤ 20% overhead.
- Training costs ~2–4 h per new member.

**8.8 Data requirements.**
- None new for seed, data-order or blend members.
- Disjoint-data members use halves of the existing 672 T-shirts.
- More different data could come from Tops (the Tops experiment was judged confounded, inventory D17), own-sim episodes, or ClothCastBench (no release URL found; `datasets_benchmarks.md`).

**8.9 Implementation feasibility.**
- About half a day of code plus training.
- Files:
  - `perception/filters/transitions.py`: `MixTransition` with weights.
  - `perception/harness/config.py`: `model_mix` entries.
  - `studies/research_mix.py`: the driver.
  - The existing training script (`studies/phase5_dynamics.py` lineage).
  - A small module for the ClothCast-style member in `transitions.py`.

**8.10 Experimental validation.**
- **S4-01, test-set confirmation.** Pass rule: ≥ 3% on VR-mid test, p < 0.05, VR start not worse, cov95 ≥ 0.90.
- **S1-02, falsification of the correlation model.** Measure the pairwise ρ of hidden drift between the three existing models in the N3 rollout. If the gain predicted from the measured ρ differs from the measured −7.7% by more than 3 points, the √(ρ+(1−ρ)/M) model is wrong, and the −10 to −12% ceiling should not be used for planning.
- **S2-07, diverse members.** Pass rule: ≥ 1.5% better than the 3-model ensemble on VR-mid dev, p < 0.05.

**8.11 Novelty assessment.**
- **Exists:** multi-model and multi-physics ensembles in data assimilation (Meng & Zhang 2007), seed ensembles in ML weather (FGN), and model averaging in liver registration (Heiselman 2024).
- **Not found:** an ensemble filter for hidden cloth with calibrated per-point uncertainty (`SYNTHESIS_SPINE.md` §B), and therefore multi-model forecasts inside one.
- **Verdict:** an unexplored combination as far as our searches went. The ingredients are standard.

---

### D2a — Estimate the whole garment, not only the particles visible at the first frame (tier P, the strongest cheap lead)

**8.1 Core idea.** Today the filter tracks only the particles that are visible in the first frame. The other particles, those folded under or on the back, are not in the state at all. The motion model was trained on whole garments, so on this subset it loses the context of the folded-under cloth. The fix is to put all 225 template particles into the state from the start. Particles never seen are initialised from the flat template when the garment starts flat. Mid-manipulation, they come from a learned completion prior. This also removes the SDK's stated limit 1, "Points hidden at the first frame are not estimated" (`SDK_DESIGN.md` §4).

**8.2 Scientific foundation.**

*Own measurement* (N7, `studies/nd_revealed.py`): semi-closed-loop rollout, one member, perfect observations of visible tracked particles.

| Variant | VR-mid (mean) | VR start (mean) |
|---|---|---|
| A0, today's state (tracked only) | 0.948 | 0.901 |
| A, all 225 in the state | **0.817 (−13.8%)** | **0.841 (−6.7%)** |

This finding was post hoc, not pre-registered. In VR-mid the never-seen particles start at their *true* t0 positions, so part of the −13.8% is oracle initialisation. In VR start the garment is flat at t0, so the template supplies realistic positions and the −6.7% is realistic.

*External practice:*
- **Full-mesh states are standard in recent estimators.** Examples: the ClothCode fixed-index ~6,000-vertex mesh (2610.14200), the DefO-Flow canonical mesh plus displacements (2612.03960), and GarmentTracking and GarmentNets full-mesh NOCS.
- **Completion from partial views is published:** 2610.30988 (flow-matching full-cloud reconstruction, Table I) and UniClothDiff (2503.11999).

**8.3 Mathematical formulation.**
- **State.** X = {x_i : i ∈ V}, where V is all 225 template nodes. Today it is V₀ = {i : visible at t0}.
- **Initialisation, VR start.** x_i⁽ᵏ⁾(0) = T₀ p_i + ε_i⁽ᵏ⁾, where:
  - T₀ is the rigid registration of the template to the first frame;
  - ε ~ N(0, σ_init² I);
  - σ_init is set from the registration error (0.7–0.9 cm median on RGBench, inventory §5.6).
- **Initialisation, VR-mid.** x_{V∖V₀} ~ p_θ(x_{V∖V₀} | x_{V₀}, D₀, template), a completion prior, with one draw per member, so its spread enters the ensemble. Two baselines bound it:
  - the "unfold" baseline: the template, rigidly placed;
  - the oracle: the truth.
- **Forecast.** Applied to all 225 particles, which is the model's training distribution.
- **Observation.** H selects only the visible tracked particles, as today.
- **Localisation.** Graph distances on the full template graph.
- **Flags.** Never-seen particles are flagged "prior only" until first observed.
- **Mechanism hypothesis.** Let p_train(X_V) be the training input distribution. The filter feeds X_{V₀}, a different distribution, and the missing particles change each visible particle's attention context. The test is whether keeping X_V restores the open-loop accuracy.

**8.4 System architecture.** It touches plug point P1 (state set) and P8 (scoring on the same particle set).

```
 template (225) ─► T₀ registration ─┬─ V₀ (seen at t0): from tracks/depth as today
                                     └─ V∖V₀ (never seen): template (flat) | completion prior p_θ (mid) | oracle (bound)
            ─► 48 members over all 225 ─► forecast (unchanged models) ─► analysis (H unchanged) ─► report:
               tracked-hidden error (comparable to today) + never-seen error (new output)
```

**8.5 Why it could work.**
- It addresses **W2**: the model gets back the full-garment context it was trained on.
- It also makes never-seen cloth part of the estimate, which the SDK needs for manipulation (W8: hidden cloth is 63–68% garment outline, N4).

**8.6 Failure conditions.**
1. **The rollout gain does not survive inside the 48-member EnKF with a real tracker.** N3 shows the EnKF's localisation is already worth ~11% (single-member open-loop 0.95 vs filter 0.84). Part of the A/A0 gap may overlap with what the filter already recovers.
2. **Wrong never-seen initial positions corrupt visible estimates.** In VR-mid this could happen through cross-covariances and localisation.
3. **Real data has template-registration error at t0,** or non-flat starts.
4. **Mismatch on garments unlike the template** (W9).
5. **ACI calibration counts never-seen particles** whose truth is not checkable (W6).

**8.7 Computational requirements.**
- The state grows from |V₀| to 225 particles. ParticleFormer attention is O(n²), so the forecast cost grows by at most (225/|V₀|)².
- |V₀| per episode is not recorded in the notes. Measure it in S2-01.
- Memory: 48 × 225 × 3 floats, which is negligible.
- **Prediction:** per-episode runtime rises by < 2× (VR start, where |V₀| is large) and more in VR-mid.

**8.8 Data requirements.**
- None for VR start.
- For the VR-mid completion prior: VR-Folding training episodes with ground-truth meshes. These exist; the HF card lists `cloth_verts` and `cloth_nocs_verts`.

**8.9 Implementation feasibility.**
- **Hours** for the template-initialised variant.
- **2–4 days** for a completion prior (a small conditional model on 225 particles).
- Files:
  - `perception/data/vr.py`: `build`, `_template`, the node set.
  - `perception/filters/enkf.py`: `run()`, the index set and hidden flags.
  - `perception/metrics.py`: score tracked-hidden and never-seen separately.
  - `studies/nd_revealed.py`: reuse its variant logic.

**8.10 Experimental validation.**
- **S2-01** (pre-registered, from `own_diagnostics.md` N7). Pass rule: ≥ 3% HE improvement on VR start dev, VR-mid not worse (≤ +1%), paired Wilcoxon p < 0.05. Error is scored on the same tracked particles as the reference.
- **Falsification.** If VR start improves by < 1%, the context mechanism does not survive filtering. Drop D2a's accuracy claim and keep only the SDK-coverage benefit.
- **S3-02.** Completion-prior initialisation on VR-mid, bounded by unfold and oracle initialisation.

**8.11 Novelty assessment.** **Exists.** Full-garment state is standard (GarmentTracking, ClothCode, DefO-Flow). This is a fix to a design gap in our filter, not a research contribution. The completion-prior seeding of ensemble members is partially covered by 2610.30988 (deterministic completion, no ensemble).

---

### D2b — Observe the revealed surface (per-pixel canonical correspondence; dynamic tracker queries) (tier P, small)

**8.1 Core idea.** When a fold flips cloth over, surface that was never tracked becomes visible, such as the back panel. Today those pixels are ignored. A small image network can label each cloth pixel with its place on the garment (panel, u, v). Each labelled pixel then becomes an observation of the matching template particle. An alternative is to spawn new tracker queries on newly visible cloth.

**8.2 Scientific foundation.**

*N7 (perfect observations; B = all visible observed, A = full state but tracked visible only):*

| Statistic | VR-mid | VR start |
|---|---|---|
| B vs A, mean error | −3.4% | −2.9% |
| Better on | 73% | 69% |
| Wilcoxon p | 1.3e-4 | 4.2e-4 |
| Median-of-episode-medians, A → B | 0.606 → 0.585 | 0.620 → 0.617 |
| Never-seen hidden particles, A → B | 0.804 → 0.672 | 0.707 → 0.517 |

The median-of-episode-medians values are from `studies/nd_revealed_log.txt`. The pre-registered go rule (B ≤ 0.90·A) failed.

*N1:* kinematic transfer from ANY visible surface gives 1.25, against 2.02 from tracked particles only.

*External:*
- **Per-pixel canonical correspondence:**
  - GarmentNets NOCS;
  - Guided Deformation Prior, the best published VR-Folding Dcorr of 2.36 cm (inventory §5.7);
  - ClothAtlas 2610.16293;
  - the CoRL 2025 in-air system 2509.03889: d = 16 dense descriptors to a canonical template, with confidence heatmaps;
  - the DefO-Flow image U-Net, which predicts canonical coordinates plus depth.
- **Earlier estimate.** `DEEP_RESEARCH_REPORT.md` §10 rank 5 predicted −5% to −15% *with the real tracker*, by literature argument. N7 used perfect observations, so it could not show the benefit of drift-free identity under a real tracker. That gap is the reason the spine still lists D2b.

**8.3 Mathematical formulation.**
- **Canonical network.** For each cloth pixel p with depth d_p, it outputs c(p) = (panel, u, v) and a confidence w_p.
- **Observation equation (barycentric).** z_p = Σ_{j∈tri(c(p))} β_j(c(p)) x_j + v_p, so each kept pixel adds a linear row to H.
- **Noise.** R_p = σ_d² + σ_c²·‖∂x/∂c‖² (canonical error propagated through the local template Jacobian), with R_p inflated when w_p is low.
- **Panel ambiguity.** For a T-shirt, front and back are near-symmetric. Use a two-component likelihood p(z_p | x) = π_f N(z_p; H_f x, R) + π_b N(z_p; H_b x, R), evaluated per member and approximated in the EnKF by member weighting, or by dropping pixels whose panel posterior falls below τ.
- **Constraints.** Pixels are subsampled to K per frame (for example K = 200), with at most one pixel per template triangle, to avoid correlated errors.

**8.4 System architecture.** It adds an observation source at plug point P4.

```
 RGB ─► canonical net ─► (panel,u,v,w) per pixel ─► subsample/gate ─► barycentric rows H_c, R_c ─┐
 RGB ─► TAPNext++ ─► tracks ─► sceptical gate ─► rows H_t, R_t ─────────────────────────────────┴─► EnKF analysis (stacked)
```

**8.5 Why it could work.**
- **W3:** it observes the surface N1 shows is most informative.
- **W5:** canonical labels do not drift across occlusions, while the tracker re-identifies only 35–44% of moved points.
- It is the only direction that estimates never-seen cloth from data: never-seen error improved −16% (mid) and −27% (start) in N7.

**8.6 Failure conditions.**
- **Front/back confusion** gives a catastrophic wrong-layer observation.
- **Sim-to-real texture gap.** aRTF T-shirt keypoints fell from 81.8 to 58.2 mAP sim-to-real (`datasets_benchmarks.md` Q3).
- **Small gain even when perfect** (−3%).
- **Correlated pixel errors** make the filter over-confident.

**8.7 Computational requirements.**
- One small image network per frame. Its fps on the RTX 4050 is not in the notes; measure it, because it shares the GPU with TAPNext++ (~17 fps).
- Analysis cost grows with K extra rows. The EnKF analysis is linear in the number of observations for a fixed ensemble size, so it is modest.

**8.8 Data requirements.** VR-Folding provides per-vertex NOCS and multi-view RGB-D renders (`datasets_benchmarks.md` Q1). The project's own renderer (`perception/render.py`) can produce training pairs. Real fine-tuning would need labelled real images, which do not exist.

**8.9 Implementation feasibility.**
- About **1–2 days** (`DEEP_RESEARCH_REPORT.md` §10).
- Files:
  - `perception/filters/observe.py`: a new `Associator` subclass for canonical pixels.
  - `perception/render.py` and `perception/camera.py`: training data.
  - A new `perception/models/canonical.py`.

**8.10 Experimental validation.**
- **S3-04, oracle canonical observations inside the real-tracker filter.** Use true NOCS on visible pixels plus 0.2-spacing noise and 5% random panel flips. Pass rule: ≥ 5% HE on VR-mid dev.
- **Falsification.** If the oracle variant misses the pass rule, do not train the network.

**8.11 Novelty assessment.**
- **Partially exists.** Per-pixel canonical correspondence is established: GarmentNets, Guided Deformation Prior, ClothAtlas, CoRL 2025, DefO-Flow.
- **Closest assimilation precedent:** recursive assimilation of image evidence into a deformable forecast exists in Cloth-Splatting (2501.01715), as a multi-view render-loss update.
- **Not found:** single-view canonical pixels assimilated into an ensemble filter, alongside point tracks, for hidden-state propagation.

---

### D3a — Non-crossing side-memory constraint (tier P, already go-checked)

**8.1 Core idea.** Each ensemble member remembers, for nearby pairs of particles that lie on different layers, which side of the other layer each particle is on. It is then not allowed to pass through that layer. A buried flap under the body of a shirt stays under it, even when the forecast would push it through.

**8.2 Scientific foundation.**
- **CDCPD2** (arXiv 2011.00627, eq. 23; verified in `DEEP_RESEARCH_REPORT.md` §6).
- **Go-check** (`studies/research_cross.py`). Crossed estimates carry 36% / 37% of wrong-layer error and **22% / 23% of all hidden error** (VR-mid / VR start). The go rule was ≥ 30% of wrong-layer error.
- **Origami theory.** The non-crossing conditions are exactly Akitaya, Demaine & Ku's taco-taco and taco-tortilla constraints (8OSME 2024, Theorem 1; `topology_folding_representations.md` Q1).
- **Layer-order machinery elsewhere:**
  - DefO-Flow's layer-order guidance term (η = 1.5 mm, body/garment);
  - DAMA's positive normal offset (`lit_recent_cloth_state.md` Q2).
- **Projection formula** for equality constraints: x̂ᶜ = x̂ − γ(Ax̂ − b), with γ = W⁻¹Aᵀ(AW⁻¹Aᵀ)⁻¹ (Li, Lyu, Trinkle 2310.04637; `distributional_dynamics_hybrid_filters.md` (B)).

**8.3 Mathematical formulation.**
- **Pairs.** P = {(i, j) : ‖x_i − x_j‖ < r_near, geodesic g_ij > g_far}, for example r_near = 1.5 and g_far = 3 spacings (N1: 86% of covers are > 3 spacings away along the cloth).
- **Normal.** n_j comes from PCA of j's cloth neighbours.
- **Side memory.** s_ij = sign((x_i − x_j)·n_j). It is recorded when the pair first becomes close while i or j is confidently estimated, and reset whenever both are visible.
- **Constraint, per member.** s_ij (x_i − x_j)·n_j ≥ h, with h ≈ cloth thickness. The KES jersey thickness of 0.919 mm (`physics_simulators_round2.md` Q3) is ≈ 0.02 spacings.
- **Projection.** Minimise ‖x − x^f‖² subject to the active set A x ≥ b. Linearise and apply the closed-form projection above, with W = I or the member's localised precision.
- **Own inference on the size of the gain** (not from a source):
  - A side-only projection moves a crossed estimate by its normal component only.
  - 79% of the squared error of wrong-layer estimates is in-plane (`DEEP_RESEARCH_REPORT.md` §2.1).
  - If crossed estimates share that split, the projection removes ≤ 21% of their squared error. That is ≈ 1 − √0.79 ≈ 11% of their error magnitude, or ≈ 0.11 × 22% ≈ **2.4% of hidden error**.
  - A larger gain requires a dynamic effect: keeping the particle on its correct layer would make later forecasts move it with the right context.
  - **This is a tension with the spine's and DRR's −5 to −10% prediction** (§10 rank 3). See §8 of this document.

**8.4 System architecture.** It sits at plug points P3 and P6, after the forecast and after the analysis.

```
 forecast x⁽ᵏ⁾ ─► pair finder (GPU, O(n²)) ─► side memory S⁽ᵏ⁾ (per member) ─► active constraints ─► projection ─► analysis ─► (repeat projection) ─► report
```

**Uncertainty.** Projection shrinks ensemble spread along the normals. Watch cov95 and keep ACI.

**8.5 Why it could work.** It addresses **W4**. Side order is the one local quantity that differs between layers (`DEEP_RESEARCH_REPORT.md` §6), and L2 says it must be carried through history rather than read from a top view.

**8.6 Failure conditions.**
- **The crossing happened at hiding time,** not during the hidden stretch. The go-check cannot tell (DRR §6), and in that case the memory stores the wrong side.
- **Noisy normals on crumpled cloth.**
- **Stacks 0.70 spacings apart** (DRR §2.1) make the constraint rarely active, because h is tiny.
- **Real-tracker errors on visible particles create false sides.**
- **The in-plane share dominates,** giving a gain of ~2%.

**8.7 Computational requirements.**
- 225² ≈ 50k pair checks per member per step, × 48 members ≈ 2.4M distance evaluations per step. Vectorised on the GPU this is trivial.
- Memory: a boolean side matrix of 48 × 225 × 225 ≈ 2.4 MB.

**8.8 Data requirements.** None.

**8.9 Implementation feasibility.**
- **0.5–1 day** (`SYNTHESIS_SPINE.md` §D).
- Files:
  - `perception/filters/enkf.py`: hooks after the forecast and after the analysis.
  - `perception/graphs.py`: geodesic distances.
  - `perception/harness/config.py`: a switch.

**8.10 Experimental validation.**
- **S2-06.** Pass rule: ≥ 3% HE on VR-mid dev, p < 0.05, VR start not worse, cov95 ≥ 0.90.
- **Mechanism check.** The crossed share must fall by ≥ 50%. If the crossed share falls but HE does not, the in-plane share dominates, which confirms the own inference above.

**8.11 Novelty assessment.**
- **Partially exists.** CDCPD2 uses this constraint for deformable tracking; DefO-Flow and DAMA use it for body/garment layers; origami theory formalises it.
- **Not found:** a per-member side memory inside an ensemble filter for folded garments (`lit_recent_cloth_state.md` Q2: "does not appear to have a direct counterpart").

---

### D3b — Fold-structured hybrid state: fold graph, layer order and continuous residual (tier S)

**8.1 Core idea.** Describe a folded garment by a handful of fold lines, which side went over or under, and the resulting stacking order, plus a small per-particle correction for wrinkles and slack. Filter that compact description instead of 675 free coordinates. Buried cloth is then tied geometrically to the visible panel it was folded with.

**8.2 Scientific foundation.**
- **Flat-folding theory.**
  - Akitaya, Demaine & Ku, "Computing Flat-Folded States" (8OSME 2024). Theorem 1 gives the facewise layer-order constraints; Theorem 2 gives O(n³) verification; Theorem 3 enumerates valid states.
  - Bern & Hayes 1996: flat-foldability is NP-hard.
  - Arkin et al. on simple folds (cs/0011026).
  - The OEIS A000136 stamp-folding counts.
- **Own derivations** (`topology_folding_representations.md` Q1–Q2; scripts `studies/nd_fold_grid.py`, `nd_fold_stamps.py`).
  - Continuous dimension 3 + 2k for k all-layers simple folds: 5, 7, 9 and 11 for k = 1–4, against 675.
  - On a 6×6 grid with 1–4 folds, a perfect top view with identities leaves layer order ambiguous in 0–52% of observations, while hidden *positions* are ambiguous in 0–17%.
- **Garment fold models in robotics:**
  - Miller et al. 2011–12: parametrised shape models;
  - CloSE (2504.05033, ICRA 2026): VR-Folding T-shirt fold-line RMSE 0.13 (first fold) and 0.20 (second fold);
  - AdaFold (RA-L 2024);
  - topological dynamics (2504.20720);
  - ClothCode discrete tokens.
- **Hybrid filters:** RBPF, IMM.

**8.3 Mathematical formulation.**
- **State.** x = (s, θ, r).
  - s is the discrete fold-sequence code: per fold, the line, the moving side and over/under.
  - θ ∈ ℝ^{3+2k}, plus one hinge angle for a fold in progress, plus 3 if the base pose is SE(3).
  - r ∈ ℝ^{225×3} is the residual.
- **Positions.** x_i = φ_{s,θ}(p_i) + r_i, with φ = R_k ∘ … ∘ R_1. Here R_ℓ reflects the moving half-plane across line ℓ. The layer index updates as z' = 2z_max + 1 − z (over) or 2z_min − 1 − z (under).
- **Validity.** The facewise order Λ_ij ∈ {±1} must satisfy:
  - transitivity;
  - tortilla-tortilla Λ_ik = Λ_jl;
  - taco-tortilla Λ_ik = Λ_jk;
  - taco-taco Λ_ik + Λ_jk + Λ_il + Λ_jl ≡ 0 (mod 4).

  The cost is O(n³) with n ≤ 2^k faces.
- **Filter: Rao-Blackwellised EnKF.**
  - Hypotheses h = 1…H over s, with weights w_h.
  - Each hypothesis runs an EnKF over (θ, r).
  - Weight update: w_h ∝ w_h · N(y; H x̄_h, H P_h Hᵀ + R).
  - Residual prior: r ~ N(0, Σ_r), with Σ_r patch-smooth.
- **Fold events.** These are birth steps for new s, triggered by gripper events. L2 says an observed fold history makes s unique.

**8.4 System architecture.** It replaces the state representation at plug points P1, P2 and P5, so it is the most invasive direction.

```
 gripper events ─► fold-event detector ─► hypothesis birth/prune (s_h, w_h) ─► per-h EnKF over (θ, r) ─► mixture report
                                                     ▲ Akitaya validity check (O(n³), n ≤ 16)
```

**8.5 Why it could work.**
- It addresses **W4 and L2**: it represents layer order explicitly.
- In the idealised enumeration, visible identities plus fold geometry nearly determine hidden positions (83–100% unique).

**8.6 Failure conditions.**
- **The residual dominates.** Hidden cloth is slack: 39–43% of near pairs are compressed > 10% (inventory §5.5).
- **T-shirt sleeves and the two-panel structure** break the flat-sheet model.
- **N1/N2/N6 show buried cloth does not move with the cover** (median relative motion ≈ 60% of own motion). That contradicts the rigid-face assumption on VR-Folding.
- **Fold-event detection errors.**
- **Hypothesis growth.** Up to ~100 for k = 4 even with perfect identities.

**8.7 Computational requirements.**
- Cost scales roughly linearly with H. With H ≤ 3–5 it is 3–5× today's 4–22 s per episode.
- The validity checks are negligible (n ≤ 16 faces).

**8.8 Data requirements.** VR-Folding ground truth to fit (s, θ) per frame for the go-check. Fold-event labels can be derived from `grip_vertex_id`.

**8.9 Implementation feasibility.**
- The go-check (residual fit) takes 1–2 days. The full filter takes weeks.
- Files:
  - a new `perception/models/foldstate.py`;
  - `perception/filters/enkf.py`;
  - extensions of `studies/nd_fold_grid.py`.

**8.10 Experimental validation.**
- **S1-04, pre-registered.** Fit the simple-fold model to VR-Folding ground-truth frames. Go rule: median hidden-particle residual ≤ 0.35 spacings (about half today's error) on ≥ 60% of frames.
- **Prediction:** fail, because of the slack and the N1/N6 decoupling.

**8.11 Novelty assessment.**
- **Exists in parts:** fold-parameter garment models, origami layer-order theory, and hybrid filters.
- **Unexplored combination as far as our searches went:** a fold graph plus residual inside a recursive filter. The topology note found none after two targeted searches.

---

### D4 — Distributional (CRPS-trained) forecast: members sampled, not copied (tier P/S)

**8.1 Core idea.** Today's motion model predicts one next position per particle. Retrain it, keeping its weights and adding a small noise input, so that it outputs a *spread* of plausible next positions. The size of that spread should match how wrong the model really is. For buried, carried cloth that is about 14% of the distance travelled (N3). Each of the 48 members then draws its own sample, so the members differ for a reason, rather than all drifting the same way.

**8.2 Scientific foundation.**

*Weather ML:*
- **FGN** (2506.10772, preprint). A global 32-d noise vector feeds conditional layer norms, trained with fair CRPS on marginals. Against GenCast it reports CRPS −6.5% on average and ensemble-mean RMSE −5.8% (App. A.5.2), and spread/skill stays near 1.
- **AIFS-CRPS** (2412.15832, preprint). Almost-fair CRPS with α = 0.95. CRPS and ensemble-mean RMSE improve 5–20% against IFS ENS for most upper-air variables. Its MSE-trained counterpart blurs.

*PDE surrogates:*
- **Probabilistic Retrofitting** (2603.01949; listed in PMLR v306) fine-tunes deterministic backbones with fair CRPS and a zero-initialised AdaLN noise branch. Rollout CRPS improves −20% to −54%. Ensemble-mean VRMSE improves by up to 29.6% (Euler), but **VRMSE got worse** on viscoelastic steady regimes.
- **Kohl et al.** (2309.01745): diffusion is 20–100× slower at inference, and an unrolled-trained U-Net is often as good.

*Data assimilation:*
- **Bocquet, Finn, Cheng 2610.17333:** a generative model-error term (IEnKF-G) gives the largest gains under partial observation and large model error (abstract only).
- **Li et al. 2009:** additive noise drawn from real error samples beats white noise.

*Own evidence:*
- **N3:** the hidden error is unbiased scatter. Rescaling gives +0.0% / +0.4%.
- **Earlier diagnostics:** at wrong-layer events, error/spread is 0.94 (`DEEP_RESEARCH_REPORT.md` §2.1).

**Evidence correction.** `distributional_dynamics_hybrid_filters.md` (A) motivated D4 by an "MSE regresses to the conditional mean and under-transports hidden cloth" mechanism. **N3 contradicts that mechanism.** The regression slope is β = 0.988 / 0.979, with no shrinkage. D4's justification is therefore decorrelation and calibration (W1, W6), not bias removal. The spine already words D4 this way.

**8.3 Mathematical formulation.**
- **Model.** x_{t+1} = f_θ(x_t, x_{t−1}, u_t, z_t), with z_t ∈ ℝ^d. Use d = 32 global (FGN) or 6–16 per rigid patch. The noise enters every transformer block through AdaLN, initialised at zero.
- **Loss.** Almost-fair CRPS per coordinate, with M samples per training example (M = 2–4):

  afCRPS = (1/M) Σ_j |x_j − y| − (1−ε)/(2M(M−1)) Σ_j Σ_k |x_j − x_k|, with ε = (1−α)/M and α = 0.95.

  Fine-tune over a k-step unroll, because FGN and Kohl both report that unrolling stabilises rollouts.
- **Temporal correlation (own design suggestion).** The real error is persistent within an episode: shared drift, β ≈ 1, error growing with carried distance. So draw z per member as AR(1):

  z_t = φ z_{t−1} + √(1−φ²) ξ_t, with φ close to 1.

  Each member then follows one plausible drift path rather than white jitter.
- **Calibration target** (from N3): E[spread | carried distance D] ≈ 0.14·D on hidden particles. Check it per bin.
- **In the EnKF.** Member k uses its own z⁽ᵏ⁾. Ad-hoc inflation on hidden particles can then be reduced; keep ACI as the final calibrator.

**8.4 System architecture.** Plug point P2.

```
 x⁽ᵏ⁾_t, u_t ─► ParticleFormer + AdaLN(z⁽ᵏ⁾_t) ─► sample x⁽ᵏ⁾_{t+1}     (z⁽ᵏ⁾_t: AR(1) per member, per patch or global)
                         ▲ fine-tuned from current weights with afCRPS, M=2–4, k-step unroll
```

**8.5 Why it could work.**
- **W1:** members decorrelate by construction. Even when the mean does not improve, analysis gains come from honest spread through better cross-covariances.
- **W6:** the spread becomes state-dependent, so calibration improves.
- **L3:** real cloth is stochastic, so a deterministic forecast cannot be right on real data.

**8.6 Failure conditions.**
- **The mean does not improve.** N3 found no bias to fix, so ensemble-mean gains come only from averaging samples. If samples are noise around the same drift, nothing changes.
- **The model ignores z** (noise collapse).
- **Incoherent samples break local rigidity.** This is why noise should be global or per patch, not per particle.
- **Under- or over-dispersion,** as in AIFS-CRPS.
- **The retrofit worsens deterministic accuracy,** as Diaconu found in steady regimes.

**8.7 Computational requirements.**
- Training memory and time scale with M. M = 2 roughly doubles batch cost, and fits 6 GB if the batch is halved (`distributional_dynamics_hybrid_filters.md` (A) inference 2).
- Inference cost is unchanged: one sample per member.
- Fine-tuning is hours to 1–2 days (estimate).

**8.8 Data requirements.** The existing 672 training T-shirts. No new data.

**8.9 Implementation feasibility.**
- **1–2 days.**
- Files:
  - `perception/models/particleformer.py`: the AdaLN noise branch.
  - The training script in the `studies/phase5_dynamics.py` lineage: the afCRPS loss and unroll.
  - `perception/filters/transitions.py`: per-member z state.

**8.10 Experimental validation.**
- **S2-11 train-time check.** On dev rollouts, spread/error must be in [0.8, 1.25] in every carried-distance bin, and the drift correlation between two samples must be ρ_s < 0.78 (C1's ρ for the 3 models).
- **Filter test.** ≥ 3% HE on VR-mid dev, p < 0.05, cov95 ≥ 0.90.
- **Falsification.** If ρ_s ≥ 0.9, sampling does not decorrelate, and D4 reduces to inflation.

**8.11 Novelty assessment.**
- **Exists:** CRPS-trained and retrofitted stochastic simulators (FGN, AIFS-CRPS, 2603.01949), and generative model error in DA (2610.17333).
- **Unexplored combination as far as our searches went:** applied to cloth or deformable particle dynamics inside an ensemble filter. The distributional note found "no paper ... applies CRPS-trained, diffusion or flow-matching one-step dynamics to cloth or deformable particles with calibration metrics".

---

### D5 — Task-oriented reformulation: estimate and score what manipulation uses, act only when confident (tier F)

**8.1 Core idea.** Stop treating "every hidden particle's position" as the product. Estimate the few quantities a robot needs, each with a calibrated confidence:
- the next grasp point;
- corner and outline positions;
- fold lines;
- how many layers lie under a candidate grasp;
- whether a region is safe to grasp.

Then gate: act only where the confidence is high enough, and otherwise defer or reveal (D6). This fixes what is measured and reported. The estimator underneath stays the same.

**8.2 Scientific foundation.**
- **Own (N4).**
  - Hidden cloth is 68% (mid) / 63% (start) garment outline. Its error equals interior error (median 0.72 / 0.71).
  - 47% / 40% of grasp targets are hidden one frame before the grasp, with median error 0.48 / 0.47 there.
- **Hidden state matters for model-based folding** (`manipulation_round2.md` Q3).

  | Source | Ladder (rest of the pipeline fixed) |
  |---|---|
  | MEDOR (2206.02881) | visible-only 0.391 → estimated full mesh 0.651 → ground-truth mesh 0.800 → GT mesh + GT dynamics 0.870 |
  | Simulator-in-the-loop (2606.24552), single-arm towel | 9/10 → 6/10 with a weaker estimator |
  | Simulator-in-the-loop (2606.24552), dual-arm towel | 8/10 → 3/10 with a weaker estimator |
  | Cloth-Splatting T-shirt half-fold (×10⁻³ MSE) | 7.3 open-loop / 1.2 refined / 0.8 oracle |

- **Confidence gating works in practice.**
  - The CoRL 2025 in-air system (2509.03889) raises "correct or safely low-confidence" from 62.2% to 68.9% (forward) and from 41.7% to 70.8% (inverse).
  - FoldBack retry raises success from 45.7% to 75.2% (2610.10462).
  - Doumanoglou 2014 acts only above 0.9999 confidence.
- **Literature failures are layer count and order at the grasp,** not in-plane drift: FlingBot, UniFolding, SSFold, DextAIRity.

**8.3 Mathematical formulation.**
- **Task variables.** τ = g(x). For example:
  - next-grasp target τ_g = x_{i*}, with i* from VR-Folding `grip_vertex_id`;
  - corner set τ_c = {x_i : i ∈ corners};
  - layer count at a point p: c(p) = #{distinct layers within radius r_p of p along the camera ray}.
- **Estimate.** τ̂ = coordinate-wise median over members of g(x⁽ᵏ⁾).
- **Interval.** Ensemble spread rescaled by ACI on that variable.
- **Gating.** Act if the predicted radius ρ̂_τ ≤ κ.
- **Risk–coverage curve.** coverage(κ) = P(ρ̂ ≤ κ); risk(κ) = P(‖τ − τ̂‖ > δ | ρ̂ ≤ κ), with δ = 2 cm, following the 2606.24552 success criterion.
- **Summary.** Area under the risk–coverage curve (AURC); lower is better.
- **Next-grasp-point error (NGE).** ‖x̂_{i*}(t_g − 1) − x_{i*}(t_g − 1)‖ at each grasp onset t_g.
- **Layer-count accuracy at the grasp (LCA).** P(ĉ = c) at grasp points.

**8.4 System architecture.** Plug points P6 (readout) and P9 (decision).

```
 filter members x⁽ᵏ⁾ ─► task readouts g(·) ─► per-variable spread + ACI ─► gate (κ) ─► act | defer | reveal (D6)
                                                                └──► metrics: NGE, AURC, LCA (P8)
```

**8.5 Why it could work.**
- It addresses **W8**.
- It turns **L4** (uncertainty can't be certified) into a decision rule (defer), instead of a hidden failure.
- Working systems already rely on visible correspondence plus gating.

**8.6 Failure conditions.**
- **Spread does not rank error** (low Spearman correlation), so gating trades coverage for nothing.
- **NGE is dominated by briefly hidden points** (median 0.48). Gains on long-hidden drift would then not show in it.
- **Layer count is ill-defined** for slack, crumpled stacks.
- **Grasp targets may be hidden by the hand.** The VR visibility rule may include the hand (N4 caveat), which would inflate "hidden".

**8.7 Computational requirements.** Negligible: post-processing of existing member states.

**8.8 Data requirements.** VR-Folding `grip_vertex_id` and meshes (exist).

**8.9 Implementation feasibility.**
- **Hours.**
- Files:
  - `perception/metrics.py`: new frame hooks;
  - `perception/harness/analysis.py`;
  - `studies/nd_task.py`: extend.

**8.10 Experimental validation.**
- **S2-02.** Compute NGE, AURC and LCA for the reference and the 3-model ensemble on dev.
- **Falsification rule, pre-registered.** Spearman(spread, error) on grasp targets ≥ 0.3. Otherwise gating is not useful with today's spread.
- **S6-02, MEDOR-style swap-the-state experiment.** Same planner, with estimated, ground-truth and visible-only states fed in.

**8.11 Novelty assessment.**
- **Exists:** gating in manipulation (CoRL 2025, Doumanoglou) and state-quality ladders (MEDOR, 2606.24552).
- **Not found:** a hidden-cloth estimation metric suite with next-grasp error and layer-count-at-grasp, or a success-versus-hidden-error curve. `manipulation_round2.md` Q3 found "no controlled sweep".
- **Verdict:** partially exists (the parts) and unexplored as a combination for evaluating hidden-state estimators.

---

### D6 — Interactive and active perception: choose reveal actions or views by expected information gain (tier F/S)

**8.1 Core idea.** If the camera stream holds no information about buried cloth (L1), the only way to get it is to act. Possible actions:
- lift a corner;
- give a small shake;
- regrasp;
- rotate the garment;
- move a camera.

Score each candidate by how much it would shrink the ensemble's uncertainty about what matters, per unit of cost, and pick the best.

**8.2 Scientific foundation.**
- **Belief-space planning over small discrete cloth states works where measured:**
  - Doumanoglou 2014: recognition 100% active vs ≈90% passive, with 2.4 rotations on average;
  - Monsó (IRI-UPC): POMDP 70% vs MDP 20% under total occlusion;
  - DAVS (2403.05177): 0% → 100% in seen simulation conditions.
- **Learned viewpoint helps folding.** ActiveUMI (2510.01607, shirt folding): 80% with an active head camera, 40% fixed top-down, 10% wrist-only.
- **Information-gain planning with calibrated beliefs:**
  - RSS 2025 map-space belief prediction (2502.20606, rigid clutter). The authors stress that calibration is required.
  - Diffusion-ensemble variance has been used for sensor placement (2603.12635).
- **Hand-designed reveal primitives exist:** Right-Side-Out DRAG/FLING, RotateIt!, SpeedFolding Drag, TCAM flip.
- **What was not found** (`manipulation_round2.md` Q2): EIG or next-best-view over continuous hidden cloth geometry.

**8.3 Mathematical formulation.**
- **Belief.** The ensemble {x⁽ᵏ⁾}.
- **Candidate actions.** a ∈ 𝒜, each with a cost c(a).
- **Expected information gain (Gaussian / ensemble approximation):**

  EIG(a) = ½ log det P_τ − ½ E_{y'|a}[log det P_τ^{+a}],

  where τ is the task variable (D5) or all hidden coordinates.
- **Ensemble estimate** (an "ensemble OSSE"):
  1. For each member j used as pseudo-truth, roll all members forward under a with the forecast model.
  2. Render visibility V_a(x⁽ʲ⁾).
  3. Synthesise observations of the visible particles from member j.
  4. Run the EnKF update and record log det P_τ^{+a}.
  5. Average over j.
- **Cheap proxy.** EIG ≈ Σ_i P(i visible after a) · tr P_ii.
- **Policy.** a* = argmax_a [EIG(a) − λ c(a)]. Repeat until the D5 gate opens.
- **Assumption.** The forecast is good enough to predict visibility after a. This is exactly where the model is weakest.

**8.4 System architecture.** Plug point P9, outside the filter loop.

```
 belief {x⁽ᵏ⁾} ─► for a in candidate primitives: ensemble rollout under a ─► render visibility ─► synthetic update ─► EIG(a)
           ─► choose a* (or act on task if D5 gate open) ─► execute ─► new frames ─► filter
```

**8.5 Why it could work.**
- **L1:** actions are the only source of new information about buried motion.
- **W8:** it reveals exactly the grasp-local layer ambiguity that fails real systems.

**8.6 Failure conditions.**
- **Post-action predictions are poor.** Reveal actions are exactly where the forecast is least reliable.
- **The action changes the state it is measuring.** A peek can disturb the fold.
- **VR-Folding cannot test it.** It is a recording, so no counterfactual action is possible. Testing needs a simulator with actions: the own PBD square-cloth robot simulator, or ClothCastBench (unreleased).
- **Sim-to-real.**

**8.7 Computational requirements.**
- Per decision: |𝒜| × horizon H ensemble forecasts. For example |𝒜| = 8 and H = 10 give 80 ensemble steps (each 48 members) plus 8 renders.
- Measured filter cost per step is not broken out in the notes. Whether this fits a robot decision cycle on the RTX 4050 must be measured; the cheap proxy avoids the synthetic update.

**8.8 Data requirements.** A simulator with actions (own PBD simulator; 217 sim test episodes exist in the project). Real tests need a robot.

**8.9 Implementation feasibility.**
- A value-of-peek study in the own simulator: **2–4 days**.
- A full EIG loop: **weeks**.
- Files:
  - `perception/data/sim.py`: actions;
  - `perception/render.py`: visibility;
  - a new `perception/planning/eig.py`.

**8.10 Experimental validation.**
- **S3-07, falsification.** Spearman(predicted EIG, realised error drop on revealed region) ≥ 0.4.
- **Value test.** EIG-chosen reveals reduce hidden error ≥ 1.5× more than random reveals of equal cost.

**8.11 Novelty assessment.**
- **Exists:** belief-space planning for small discrete cloth states (Doumanoglou, Monsó, DAVS) and EIG for rigid clutter (RSS 2025).
- **Unexplored as far as our searches went:** EIG over continuous hidden cloth geometry, checked in both manipulation rounds.

---

### D7a — Tactile layer count at the grasp as an observation (tier P)

**8.1 Core idea.** Feel how many layers are in the gripper and feed that count to the filter as a measurement of the local stacking.

**8.2 Scientific foundation.**
- **ReSkin kNN** (Tirumala et al. 2207.11196, Table I): 0 layers 1.000, 1 layer 0.999, 2 layers 0.866, 3 layers 0.478 correct.
- **DenseTact rubbing** (2409.09849): 98.21% on cloth.
- **CoRL 2025 tactile grasp check:** 99.7% / 98.8%.
- **Limit:** touch "cannot see the in-plane drift" (`manipulation_task_state.md` Q3).

**8.3 Mathematical formulation.**
- **Observation.** c_obs ∈ {0, 1, 2, 3}, with likelihood C(c_obs | c_true) from the ReSkin confusion matrix.
- **Prediction per member.** c_true(x⁽ᵏ⁾) = the number of layers within pinch radius r_p of grasp point g.
- **Discrete, non-Gaussian update.** Weight members w_k ∝ C(c_obs | c_true(x⁽ᵏ⁾)), then resample or use a weighted EnKF. Alternatively, apply it as a hard constraint when the confidence is high.

**8.4 System architecture.**

```
 gripper closes ─► tactile classifier ─► c_obs ─► member reweighting (P5′) ─► EnKF
```

**8.5 Why it could work.** It addresses **W8 and L2**: it observes the discrete layer state at exactly the point the literature says fails (`SYNTHESIS_SPINE.md` §E, D3 × D7).

**8.6 Failure conditions.**
- **Poor accuracy above 2 layers:** 3-layer accuracy is 0.478.
- **Weight degeneracy** with 48 members.
- **Purely local:** it says nothing about buried cloth away from the gripper.

**8.7 Computational requirements.** Negligible in the filter; the sensor needs real hardware.

**8.8 Data requirements.** For simulation, the true layer count at grasps from VR-Folding meshes plus the ReSkin confusion matrix.

**8.9 Implementation feasibility.**
- Oracle-tactile simulation on VR-Folding: **half a day**.
- Files: `perception/filters/observe.py` and `perception/filters/enkf.py` (weights).

**8.10 Experimental validation.**
- **S3-06.** The simulated tactile observation must halve layer-count-at-grasp errors (LCA).
- **Expectation.** Effect on HE ≈ 0, stated as a prediction.

**8.11 Novelty assessment.**
- **Exists:** tactile layer counting.
- **Not found:** tactile counting as an observation in a hidden-cloth filter.

---

### D7b — Extra views: oblique, wrist or below-table cameras (tier P)

**8.1 Core idea.** Add cameras that see cloth the top camera cannot, and assimilate their tracks as extra observations.

**8.2 Scientific foundation.**
- **N5** (crude splat model):
  - four 45° oblique views add ~10–12 points of hidden-coverage net of the false-visible floor (0.206 any-oblique vs 0.088 floor, mid);
  - a below-table view adds ~3–6 points;
  - folded tracked cloth is buried mid-stack.
- **Cloth-Splatting views** (16.53 / 9.54 / 9.00 / 8.92 mm for 1–4 views): most of the gain comes from the second view.
- **FoldNet++** wrist cameras: 96% vs 58% (sim).
- **AdaFold:** 0.39 → 0.04 with two cameras plus layer labels.
- **Not found:** a below-table camera for cloth.

**8.3 Mathematical formulation.**
- **Stacked observations.** y = [y_top; y_v] with H = [H_top; H_v] and R = blockdiag(R_top, R_v).
- **Visibility.** Per camera, from the renderer.
- **Identity across views.** Comes from either a separate tracker per view or epipolar association.

**8.4 System architecture.**

```
 view v ─► tracker_v ─► back-project ─► gate ─┐
 top    ─► tracker   ─► back-project ─► gate ─┴► stacked analysis
```

**8.5 Why it could work.**
- **W5:** better visible-surface identity.
- **L1, partially:** it sees stack edges.

**8.6 Failure conditions.**
- **The mid-stack stays hidden** (N5).
- **Each extra view adds a tracker stream,** about halving throughput at ~17 fps per stream.
- **Calibration drift.**

**8.7 Computational requirements.**
- Per view: one more TAPNext++ stream.
- **Prediction:** two views fit 6 GB only with sequential processing. Measure this.

**8.8 Data requirements.** VR-Folding ships 4-view RGB-D renders (`datasets_benchmarks.md` Q1). The project renderer can also produce oblique views.

**8.9 Implementation feasibility.**
- **2–3 days.**
- Files: `perception/filters/observe.py`, `perception/camera.py`, `perception/render.py`.

**8.10 Experimental validation.**
- **S3-05.** An oracle oblique view, with true visible-from-oblique tracked particles plus tracker-like noise and a re-ID rate of 44%, inside the filter. Pass rule: ≥ 5% HE on VR-mid dev.

**8.11 Novelty assessment.**
- **Exists:** multi-view cloth tracking (Cloth-Splatting).
- **Not found:** a below-table view, or the effect of extra views on hidden-only error. Cloth-Splatting reports all tracked points.

---

### D8 — Benchmark and ground-truth reform (tier F, enabling)

D8 is split into four parts. None improves the estimator. All decide whether claims about it are true.

| Part | What it is |
|---|---|
| D8a | Metrics |
| D8b | Second-simulator cross-check |
| D8c | Real invisible-marker ground truth |
| D8d | Repeatability-normalised error |

**8.1 Core idea.** Measure what matters and check that our "fundamental" findings are not simulator artefacts. Concretely:
- score layer order, in-front violations and task variables;
- re-run the key diagnostics on a different simulator;
- capture real hidden-cloth endpoints with markers that the tracker cannot see.

**8.2 Scientific foundation.**
- **L3 and L5** (`SYNTHESIS_SPINE.md` §A4).
- **VR-Folding physics (`physics_simulators_round2.md` Q1):**
  - Obi PBD;
  - µs 1.0 / µk 0.6;
  - 8-particle kinematic pinch;
  - plastic bending creep;
  - 1 friction iteration and 3 self-collision iterations at SOR 0.34.
- **Gravity.** The note's claim "gravity 3 m/s² for all tasks" was **checked and is wrong**. Gravity is −3 m/s² only during loading and an automatic grasp routine, then reset to −9.81 (`own_diagnostics.md`, verification note).
- **cloth-var** (2610.10801, preprint):
  - real dispersion between identical repeats is 1.2–118 mm, and 55–118 mm for light cloth in dynamic folds;
  - calibrated simulators miss by 37–94 mm.
- **ClothCastBench** (2611.29369): layered ground truth up to 5 layers per pixel. No release URL was found.
- **Surgical and markerless-tracking precedents:** STIR (IR tattoos, endpoint scoring; 2309.16782) and DOT (UV-fluorescent markers, CC0).
- **Metric blindness** (`datasets_benchmarks.md` Q4): A3cm can count wrong-layer estimates as correct.
- **Comparison problems:**
  - the SOTA comparison double-counts the real-tracker penalty (inventory contradiction 31);
  - the best published VR-Folding Dcorr is 2.36 cm (Guided Deformation Prior).

**8.3 Mathematical formulation.**
- **Layer-order accuracy.**
  - For each camera ray r through ≥ 2 true surfaces, let π_true be the depth order of the particles hit and π̂ the order of their estimates.
  - LOA = (1/|R|) Σ_r 1[π̂(r) = π_true(r)].
  - A pairwise version for robustness: the fraction of hidden-particle pairs (i, j) on one ray whose estimated depth order matches the truth.
- **In-front rate.** IFR = mean_i∈hidden 1[z_cam(x̂_i) < D_obs(π(x̂_i)) − m], with margin m (for example 0.1 spacing).
  - It is computable on real data without hidden ground truth. This is the RGBench failure mode W10.
- **Dcorr / A3cm** (GarmentTracking definitions). Dcorr is the per-vertex L2 error through NOCS correspondence. A3cm is the fraction of frames with Dcorr < 3 cm, computed on all particles, with the simulated *and* the real tracker reported separately to undo contradiction 31.
- **Repeatability-normalised error.** ẽ = e / σ_rep(task, material), where σ_rep is the run-to-run dispersion of real repeats (cloth-var D̄c).
- **Second-simulator re-run.** Repeat N1 (cover transfer), N3 (shrinkage), N6 (slip vs acceleration) and the perfect-motion floor test on a non-Obi simulator.

**8.4 System architecture.** D8a sits at plug point P8. D8b and D8c are data adapters: `perception/data/sim.py`, and a new adapter for marker data.

**8.5 Why it could work.**
- **W7 and W8:** it prevents optimising for Obi artefacts.
- **W10:** it measures the real in-front failure.

**8.6 Failure conditions.**
- ClothCastBench is unavailable.
- The own simulator is also PBD, so a weak cross-check.
- NIR transmission through cotton is unverified.
- Markers are lost under folds; only endpoints can be scored.

**8.7 Computational requirements.**
- D8a: negligible.
- D8b: re-runs of existing diagnostics, hours each.
- D8c: capture hardware.

**8.8 Data requirements.**
- D8b needs a second simulator. Options:
  - the own PBD simulator (217 episodes, square cloth);
  - Newton / Genesis (inventory J9, untested);
  - ClothCastBench if released.
- D8c needs garments printed with UV or IR ink, a toggled light source, and the existing camera.

**8.9 Implementation feasibility.**

| Part | Effort | Where |
|---|---|---|
| D8a | 1–2 h (DRR §10 rank 6) | `perception/metrics.py`, `perception/harness/analysis.py` |
| D8b | 1–3 days | `studies/nd_cover.py`, `nd_shrink.py`, `nd_slip_acc.py`, `phase5_floor.py` |
| D8c | weeks + hardware | new capture code |

**8.10 Experimental validation.**
- **S1-01.** Metric suite on current runs.
- **S3-01.** Second-simulator N1 and N6 re-run; this is a falsification test of "buried cloth is not carried by the cover".
- **S4-04.** VR-Folding-compatible SOTA recomputation.
- **S5-02.** Invisible-marker endpoint capture.

**8.11 Novelty assessment.**
- **Exists:** layered sim ground truth (ClothCastBench), invisible-marker endpoint ground truth (STIR, DOT), and repeatability measurement (cloth-var).
- **Not found:** layer-order and in-front metrics for cloth state estimation (`datasets_benchmarks.md` Q4), and an invisible-marker dataset of *folded* garments.

---

### D9 — Carrier / motion-mode latent state (tier S)

**8.1 Core idea.** Each buried patch is in one of a few motion modes at any moment:
- left behind (static);
- carried with a hand;
- dragged part-way.

Give each patch a discrete mode variable with a learned switching prior, and spread ensemble members across modes in proportion to their probability. This borrows two ideas: liver registration's "estimate the hidden cause", and object-permanence filters' "an occluded object moves with its carrier".

**8.2 Scientific foundation.**
- **Own (N8).** Relative to the nearest moving hand, hidden steps fall into:

  | Mode | VR-mid | VR start |
  |---|---|---|
  | ≈ 0, left behind | 44% | 56% |
  | ≈ 1, carried | 17% | 15% |
  | In between | 36% | 27% |

  The histogram has a sharp peak at 0 and a bump at 0.9–1.0.
- **Against it:**
  - N1/N6: the covering layer is not a carrier;
  - N2: moving hidden particles rarely share a rigid motion with ≥ 3 visible tracked particles (2–11%);
  - SfT Fact 9: a gripper rigid anchor raises error 0.53 → 0.61 (inventory I5).
- **External:**
  - Object Permanence Filter (2403.08231): translation error 0.01138 vs 0.06289 for a plain particle filter;
  - OPNet: carried-object IoU 56.0 vs 28.3;
  - contact-mode RBPF (2310.04637): 0.015 vs 0.031;
  - IMM-MOT: only +0.5 AMOTA for mostly visible targets;
  - rSLDS: state-dependent switching;
  - Heiselman 2024: 20 posterior control points as the hidden cause.

**8.3 Mathematical formulation.**
- **Patches.** p = 1…P (P ≈ 10–20; rigid radius ~4–6 spacings).
- **Modes.** m_p ∈ {S (static), C_L, C_R (carried by left / right hand), F (free: ParticleFormer)}.
- **Switching prior.** P(m_{p,t+1} | m_{p,t}, c_{p,t}) is a small MLP over context c: distance to each hand, grasp state, layer side from D3a, and time hidden.
- **Training labels.** From N8's ratio r: |r| < 0.2 → S; |r − 1| < 0.2 → C_h; else F.
- **Mode-conditional forecast:**
  - S: Δx = 0;
  - C_h: x ← T_h x, the rigid transform of hand h;
  - F: model step.
- **Members.** Stratified allocation: member k's mode for patch p is drawn from μ_p, with no joint enumeration (`distributional_dynamics_hybrid_filters.md` (B) inference 1).
- **Assumption.** The modes are informative given the context. L1 says observations will not identify them, so all the value must come from the prior and the spreading.

**8.4 System architecture.** Plug point P2.

```
 context c_p ─► switching MLP ─► μ_p ─► stratified mode draws per member ─► S / C_h / F forecast ─► EnKF
```

**8.5 Why it could work.**
- **W1:** members on different modes decorrelate.
- **W6:** the spread covers both "left behind" and "carried".

**8.6 Failure conditions.**
- **A third of the mass is intermediate,** so it is not discrete.
- **The mode prior may encode what ParticleFormer already uses** (hand velocity and position inputs).
- **The carried mode may fail like the gripper anchor did** (0.53 → 0.61).
- **Conflict with D3a** if modes move patches through layers.

**8.7 Computational requirements.** One rigid transform per patch-mode plus a tiny MLP: negligible, with no extra model call.

**8.8 Data requirements.** Mode labels from VR-Folding ground truth (as in `studies/nd_modes.py`).

**8.9 Implementation feasibility.**
- **Oracle headroom test:** half a day.
- **Learned prior:** 1–2 days.
- Files: `perception/filters/transitions.py`, `studies/nd_modes.py`.

**8.10 Experimental validation.**
- **S2-05, oracle mode-label headroom.** In the N3 rollout, replace hidden particles' forecast steps with mode-conditional steps that use the *true* mode label (not the true ratio). Pass rule: ≥ 10% lower mean hidden error on both protocols.
- **Realistic version.** It must then recover ≥ 1/3 of that headroom.

**8.11 Novelty assessment.**
- **Exists:** mode-switching filters (IMM, RBPF), OPF, OPNet.
- **Not found:** application to deformable objects, or an EnKF with Rao-Blackwellised discrete regimes (`distributional_dynamics_hybrid_filters.md` (B) gaps).
- **Verdict:** unexplored combination as far as our searches went.

---

### D10a — Learned corrector of the filter output (tier P, small)

**8.1 Core idea.** A small network looks at the filter's estimate of unobserved particles and nudges it towards where the truth tends to be. It is trained on the filter's own outputs on training garments, against the true positions.

**8.2 Scientific foundation.**
- **`DEEP_RESEARCH_REPORT.md` §7.** Literature gains are 10–30% against weak baselines but ~2–3% against well-tuned ones:
  - FlowEF 2609.28015: DEnKF 0.894 → 0.873;
  - Rasp & Lerch 2018: ~3%.
- **Rules** from Farchi 2021, Brajard 2021, Wolpert 1992 and Kwa 2022:
  - evaluate open-loop first;
  - use out-of-fold first-stage outputs;
  - use truth targets;
  - keep the model small.
- **Code is ready:** `studies/refine_pipeline.py`, ~4 h.

**8.3 Mathematical formulation.**
- **Correction.** x̂'_i = x̂_i + g_φ(features_i), applied to hidden particles only.
- **Features.** Member mean and spread, time hidden, distances to hands, and neighbour estimates.
- **Loss.** Σ ‖x̂'_i − x_i‖ (Euclidean, matching the metric).
- **Training data.** Out-of-fold filter runs on training garments.

**8.4 System architecture.** Plug point P6, reporting only, with no feedback into the filter.

**8.5 Why it could work.**
- **W1:** any systematic, state-dependent part of the error.
- **Against it:** N3 found the error unbiased on average.

**8.6 Failure conditions.**
- **No learnable systematic component** (N3).
- **It overfits the specific filter configuration,** so it must be retrained for every combination.
- **Feedback into the filter would move the bias** (Kwa 2022). Keep it open-loop.

**8.7 Computational requirements.** ~4 h total compute for the pipeline; inference is negligible.

**8.8 Data requirements.** Filter runs on training garments.

**8.9 Implementation feasibility.** Ready: run `studies/refine_pipeline.py`.

**8.10 Experimental validation.**
- **S2-08.** Pass rule: ≥ 3% HE on VR-mid dev, reporting-only, p < 0.05.
- **Prediction:** −2% to −8% (DRR §7).

**8.11 Novelty assessment.** **Exists** (learned post-correction of filter output). Not novel.

---

### D10b — Model-space, context-conditioned bias correction plus calibrated additive noise (tier S, added split)

**8.1 Core idea.** Weather centres learned that correcting model bias *in model space* works where there are no observations, while observation-driven methods fail there. Fit a low-dimensional, context-dependent forecast-error model for hidden particles from simulation ground truth. Subtract it inside the forecast. Add noise drawn from real error samples.

**8.2 Scientific foundation.**
- **Li et al. 2009** (MWR).
  - The low-dimensional method (LDM) with additive noise was best everywhere and most robust in data-sparse regions.
  - Pure bias removal did not beat inflation.
  - Damped persistence μ = 0.9 was needed; μ = 1 diverges.
- **Chen–Deng–Stechmann superfloe** (2105.13569): stochastic forcing calibrated from the change in contact force.
- **Farchi:** increments are a proxy and capture little where nothing is observed. Sim ground truth is therefore required.
- **Against it:**
  - N3: β ≈ 1, and cross-validated *rescaling* gives +0.0% / +0.4%;
  - inventory D12: "the bias is missing information, not missing training".

**8.3 Mathematical formulation.**
- **Errors.** e_t = x^true_{t+1} − M(x_t) on hidden particles.
- **Model.** e ≈ b(c) + Σ_n γ_n(c) f_n, with context c = (time hidden, depth in stack, distance to hand, hand velocity).
- **Corrected forecast.** x^f ← M(x^a) − b̂(c).
- **Noise.** q ~ samples of patch-rigid error fields from training.
- **Note.** N3 tested only global *rescaling*, not a context-conditioned additive b(c). This leaves a small untested gap.

**8.4 System architecture.** Plug point P2, after the model step.

**8.5 Why it could work.** It would remove a conditional bias, if one exists.

**8.6 Failure conditions.**
- **No conditional bias** (most likely, given N3).
- **New biases appear,** as in Kwa et al. 2022.

**8.7 Computational requirements.** Negligible.

**8.8 Data requirements.** Training-episode rollouts with truth.

**8.9 Implementation feasibility.**
- **Half a day** for the go-check.
- Files: `studies/nd_shrink.py` (extend) and `perception/filters/transitions.py`.

**8.10 Experimental validation.**
- **S1-05.** The cross-validated b(c) must reduce hidden rollout error by ≥ 3% on dev.
- **Prediction:** < 2%, which would kill D10b.

**8.11 Novelty assessment.** **Exists** in data assimilation (LDM). Not applied to cloth as far as searches went, but the expected value is low.

---

### D10c — Empirical observability Gramian as a diagnostic (tier diagnostic)

**8.1 Core idea.** Calculate, for the model and the camera, which directions of hidden-cloth error leave no trace at all on what the camera sees. Then check whether our actual error lies in those directions. If it does, nothing on the observation side (trackers, gates, localisation) can fix it.

**8.2 Scientific foundation.**
- **The formula is verified in two sources** (`distributional_dynamics_hybrid_filters.md` (C)):
  - Boyacıoğlu et al. 2310.00127, Eq. 5–7;
  - Qi, Sun, Kang, IEEE TPWRS 2015, Eq. 4–7.
- **Krener & Ide's unobservability index** is 1/λ_min(W).
- **Use a deterministic model.** Process noise creates spurious observability.
- **Prior work:** no application to learned neural simulators or deformables was found.

**8.3 Mathematical formulation.**
- **Gramian:**

  W_ij = (1/4ε²) Σ_t (y_t^{+i} − y_t^{−i})ᵀ (y_t^{+j} − y_t^{−j}),

  where y^{±i} are visible-particle outputs of rollouts started from x₀ ± ε e_i, using the logged grippers.
- **JVP limit.** W = Σ_t J_tᵀ J_t, with J_t = ∂y_t/∂x₀.
- **Patch-level.** Directions are rigid in-plane translation and rotation plus normal offset per hidden patch: ~6 × 15 = 90.
- **Decision.** Project the filter's actual hidden error e onto the eigenvectors of W and compute the share of ‖e‖² in directions with λ < λ_thr.
- **Additivity across sensors.** W = Σ_o W_o is additive across visible points, so it ranks which points matter most.

**8.4 System architecture.** Offline diagnostic. No runtime component.

**8.5 Why it could work.** It formalises **L1**, gives a floor, and tells observation-side work (W5, D2b, D7b, D13) whether it can matter.

**8.6 Failure conditions.**
- **The Gramian reflects the model's sensitivity.** A model that ignores hidden-visible coupling declares everything unobservable, so compute it with both ParticleFormer and PBD.
- **Choice of ε.**

**8.7 Computational requirements.**
- n = 675 needs 1350 rollouts per window, or one batched JVP. Patch-level needs 180 rollouts.
- The note estimates "minutes" per window on 6 GB. That is its own extrapolation, not measured.

**8.8 Data requirements.** Dev episodes.

**8.9 Implementation feasibility.**
- **~1 day** (`data_assimilation_model_error.md` §6).
- New script `studies/nd_gramian.py`, using `perception/models/particleformer.py` with dropout off.

**8.10 Experimental validation.**
- **S1-03.** Share of in-plane hidden error in near-null directions.
- **Prediction:** ≥ 70%.

**8.11 Novelty assessment.** The method **exists**. **Not found:** an application to a learned neural simulator or to deformables (unverified, exhaustive search not done).

---

### D11 — Per-garment physics twin (PhysTwin-like) (tier low)

**8.1 Core idea.** Identify a cheap physics model of *this* garment from its visible motion, and use it in the forecast.

**8.2 Scientific foundation.**
- **PhysTwin** (2503.17973): spring-mass identified from one 3-view video. Reconstruction CD 0.005 and tracking 0.009; future 0.012 and 0.022 (units per follow-up: metres). Mostly non-cloth objects.
- **HermiteTwin** (2611.27282): abstract only.
- **Real cloth accuracy of calibrated simulators:** 37–94 mm marker error (cloth-var).
- **Physics-only on VR:** +66% / +76% worse (inventory D1).
- **2610.30988 in-context material inference:** matched context 1.5× better than mismatched.

**8.3 Mathematical formulation.**
- **Parameters.** θ_mat = (spring stiffnesses, bending, friction).
- **Identification.** Minimise Σ_t ‖y_t − H x_t(θ_mat)‖² by CMA-ES, then gradients.
- **Forecast.** The member uses PBD(θ̂_mat).

**8.4 System architecture.** Plug point P2, as one or more members of D1.

**8.5 Why it could work.** It adds a member whose errors are physically different (D1 diversity), and it may help **W9** (non-T-shirt garments).

**8.6 Failure conditions.**
- **Accuracy is far below what a referee needs** (37–94 mm vs our ~2.6 cm).
- **PhysTwin needs multiview video.**
- **Hidden configurations are friction-locked and history-dependent,** so they are weakly identifiable from material parameters (`physics_mechanics.md` Q4).

**8.7 Computational requirements.** CMA-ES identification takes minutes to hours per garment (not measured in the notes). A PBD member is cheap: "1700 particles × 48 members is trivial" (`physics_simulators_round2.md` Q2).

**8.8 Data requirements.** Multi-view video of each garment, or our single view at weaker identifiability.

**8.9 Implementation feasibility.**
- **Days.**
- Files: `perception/filters/pbd.py` and `perception/filters/transitions.py`.

**8.10 Experimental validation.** Only as a D1 member: S2-07 correlation screen first.

**8.11 Novelty assessment.** **Exists** (PhysTwin, HermiteTwin). Using one as a decorrelated filter member is an unexplored combination, but of low expected value.

---

### D12 (added) — Rigid-patch (Lie-algebra) ensemble coordinates for hidden carried patches (tier S)

**Evidence for adding.** `data_assimilation_model_error.md` §2 maps Apte & Jones 2013 (NPG) "shear around a centre" EnKF failure onto carried hidden patches. Our own measurements support the premise:
- > 90% of hidden motion is locally rigid (Kabsch residual 0.245 vs 3.7–4.2 displacement; inventory §5.5);
- 5–9 rigid pieces per step (N2).

**8.1 Core idea.** When a hidden patch is carried with an uncertain rotation, its members spread along arcs. That is a non-Gaussian shape that an EnKF mishandles. Represent each hidden patch per member as a rigid transform (a rotation in the Lie algebra plus a translation) plus a small residual, and do inflation and updates in those coordinates.

**8.2 Scientific foundation.**
- **Apte & Jones 2013:** EnKF failure is driven by time between observations and by prior-to-noise covariance. It concentrates in unobserved variables.
- **Our setting:** for hidden particles the effective observation interval is the whole hidden time. This is the regime they flag.

**8.3 Mathematical formulation.**
- **Patch state.** x_P = exp(ξ^) · x_P^ref + r_P, with ξ ∈ se(3) and a small residual r_P.
- **Ensemble.** Statistics of {ξ⁽ᵏ⁾} are computed in the tangent space at the mean (Fréchet mean on SE(3)).
- **Analysis.** Over (ξ, r) using the cross-covariance with visible observations.
- **Diagnostic for need.** The ratio of the Cartesian ensemble-mean error to the error of the SE(3)-mean reconstruction on long-hidden patches. A ratio ≫ 1 indicates arc-shaped spread.

**8.4 System architecture.** Plug point P5 for hidden patches only: a change of coordinates before and after the analysis.

**8.5 Why it could work.** It addresses W1 and W6 when spread is arc-shaped: a better mean (no chord-cutting) and better calibration.

**8.6 Failure conditions.**
- **The spread is not arc-shaped.** The diagnostic tests this.
- **Patch segmentation errors.**
- **Slack residuals dominate.**

**8.7 Computational requirements.** A Kabsch fit per patch per member: small.

**8.8 Data requirements.** None.

**8.9 Implementation feasibility.**
- **Diagnostic:** half a day.
- **Filter change:** 2–3 days in `perception/filters/enkf.py`.

**8.10 Experimental validation.**
- **S1-06.** The diagnostic ratio must be ≥ 1.10 on hidden patches hidden ≥ 11 frames. Otherwise drop D12.

**8.11 Novelty assessment.** No source in the notes covers Lie-group ensemble filters for deformables. Our searches did not look for them, so make no claim.

---

### D13 (added) — Soft data association instead of the hard sceptical gate (tier P/S)

**Evidence for adding:**
- The real-tracker penalty is the largest gap between simulated and realistic performance: +20% / +32% before the gate and +7% / +16% after it (inventory §5.1).
- Moved re-ID is 44% / 35%.
- `data_assimilation_model_error.md` §5 proposes a PDA-style likelihood.
- The inventory lists ensemble-as-MHT re-ID (F17) and heteroscedastic tracker noise (F14) as untested.

**8.1 Core idea.** Today a track is either accepted or rejected. Instead, keep each track's possible identities and a clutter option, and weight them by how well each member explains the track.

**8.2 Scientific foundation.**
- **PDA-style mixtures** are a standard tracking construction (`data_assimilation_model_error.md` §5, own construction).
- **Lagrangian DA with unknown data locations** (2305.00484; title only).
- **The liver challenge:** physics methods amplify noise (Heiselman +34% under 2 mm noise), which argues for robust observation handling.

**8.3 Mathematical formulation.**
- **Likelihood:**

  p(y_j | x) = π₀ p_clutter + Σ_{i∈N(j)} π_i N(y_j; x_i, R_j),

  where N(j) is the set of candidate identities near the tracker's claimed identity.
- **Per member,** compute responsibilities r_ij⁽ᵏ⁾.
- **EnKF approximation.** Either assimilate y_j to the responsibility-weighted identity with inflated R_j = R / max_i r_ij, or reject y_j when r_0 > 0.5.
- **Heteroscedastic noise.** R_j grows with track age since last confident appearance.

**8.4 System architecture.** Plug point P4, replacing the gate.

**8.5 Why it could work.** It addresses **W5**: wrong identities on moved points are the dominant real-tracker cost.

**8.6 Failure conditions.**
- **All members agree on the wrong identity,** so the responsibilities are useless.
- **Over-soft weighting** loses true information.

**8.7 Computational requirements.** Responsibilities per member per track: O(48 × tracks × |N|), which is small.

**8.8 Data requirements.** Dev tracker runs (cached).

**8.9 Implementation feasibility.**
- **1–2 days.**
- Files: `perception/filters/observe.py` (`Tracks` associator).

**8.10 Experimental validation.**
- **S2-09, oracle headroom first.** Run the filter with the real tracker but drop *only* the tracks whose identity is truly wrong. If the gain over the sceptical gate is < 3%, drop D13.

**8.11 Novelty assessment.** **Exists** as general tracking practice (PDAF, MHT). It is new only as an engineering application here.

---

### D14 (added) — Re-open the confounded closures (tier P, cheap)

**Evidence for adding.** `prior_ideas_inventory.md` §2 lists the "most premature or confounded closures". Three are cheap to redo, and each could give a few percent.

| Closure | Why it looks confounded | What to redo |
|---|---|---|
| D13/D14 "see this frame" | Training noise σ 0.029 vs real tracker error ~0.18 on moving points; untested post-correction plumbing. Open-loop −44% / −57%, filter +0.7% | Retrain at realistic noise and fix the plumbing |
| D8 training input noise | Gave VR start 0.644 vs 0.675 (−4.6%) on 8 + 8 validation episodes, above the 3% noise floor, but was not adopted | Re-test |
| A16 geodesic attention | Was inside the noise of 8 + 8 episodes; never retried on the 742-garment velocity model | Retry |

**8.1 Core idea.** Re-test ideas whose rejection may have come from the test setup, not the idea, under today's protocol (dev 70, real tracker).

**8.2 Scientific foundation.** Inventory §2, with codes (b) and (c), and the rejection evidence quoted in the table above.

**8.3 Mathematical formulation.** As in the original designs (inventory §1). No new mathematics.

**8.4 System architecture.** Existing switches.

**8.5 Why it could work.** These closures never tested the hypothesis under fair conditions.

**8.6 Failure conditions.** The original rejections were right after all.

**8.7 Computational requirements.** Retraining ~2–4 h each, plus dev filter runs.

**8.8 Data requirements.** Existing.

**8.9 Implementation feasibility.** Hours per item; the existing scripts and switches apply.

**8.10 Experimental validation.** **S2-10.** Each item has a pass rule of ≥ 3% HE on dev, p < 0.05.

**8.11 Novelty assessment.** Not applicable (internal re-test).

---

## 4. Combinations

Each combination below is assessed on the same points:
- what each part contributes;
- what information or representation they share;
- how errors propagate;
- the extra cost;
- whether it removes a limitation or only adds complexity;
- whether the parts can be evaluated independently.

### 4.1 D2a × D1: full-garment state under a multi-model ensemble (most promising pair, cheap)

**Contributions.**
- D2a restores the model's training-distribution context (W2).
- D1 decorrelates the drift that remains (W1).

**Shared information.** Both act through the forecast. With D2a, every model sees the full garment, so they become more accurate individually. Whether they also become *more correlated* is unknown. If the context fix removes a shared failure mode, ρ could fall (more gain) or rise (less).

**Error propagation.** Wrong initial positions for never-seen particles (VR-mid) are seen identically by all models, so D1 cannot average them away. They form part of the shared component b.

**Cost.** Additive, within the same order as today.

**Limitation or complexity?** Removes two separate limitations.

**Independent evaluation?** Yes:
- S2-01 tests D2a alone;
- S4-01 tests D1 alone;
- S4-02 runs the 2×2 factorial and tests for interaction.

### 4.2 D1 × D4: diversity by construction

**Contributions.**
- D1 gives between-model diversity, from data and representation.
- D4 gives within-model sampled diversity.

**Shared structure.** The FGN layout: 4 seeds × 14 samples, mapped to 3 models × 16 samples.

**Error propagation.** If D4's sampled spread duplicates the between-model spread, the ensemble is over-dispersed. ACI rescales intervals but not the analysis gain. Too much spread weakens the use of visible observations through larger P_hv noise.

**Cost.** D4 training, plus D1 members.

**Limitation or complexity?** Removes a limitation only if D4's within-model samples have pairwise drift correlation below D1's ρ (S2-11). Otherwise it adds complexity.

**Independent evaluation?** Yes, by measuring ρ for each axis separately.

### 4.3 D2a × D3a: the full state makes the side memory meaningful

**Contributions.**
- D2a puts the folded-under layer into the state.
- D3a needs both members of each other-layer pair to be in the state. Without D2a, many "under" particles are not estimated at all, so the constraint has no partner.

**Shared representation.** Particle pairs on the full template graph.

**Error propagation.** Wrong never-seen positions create wrong side records.

**Cost.** Small.

**Limitation or complexity?** Removes a limitation: D3a's reach grows.

**Independent evaluation?** Partly. D3a can run without D2a, but its gain is then bounded by today's subset.

### 4.4 D2b × D3 (a or b): revealed-surface identity feeds layer bookkeeping

**Contributions.**
- Canonical (panel, u, v) labels tell which panel faces up.
- That is direct evidence for the side variable in D3a, and for s in D3b (`SYNTHESIS_SPINE.md` §E).

**Shared information.** Panel identity of visible pixels.

**Error propagation.** Front/back label errors create wrong side memories, and these persist.

**Cost.** D2b's network.

**Limitation or complexity?** Removes a limitation only if the panel classifier is reliable. On symmetric T-shirts, this needs a check.

**Independent evaluation?** Yes: run with oracle canonical labels first.

### 4.5 D3 × D7a: tactile layer count observes the discrete layer state

**Contributions.**
- D7a measures c at the grasp.
- D3 predicts c from the side memory or from (s, θ).

**Shared variable.** Layer count at the grasp.

**Error propagation.** 3-layer misclassification (0.478 accuracy) would reweight members wrongly.

**Cost.** Hardware.

**Limitation or complexity?** Removes L2 locally.

**Independent evaluation?** Yes: test with simulated tactile on VR-Folding.

### 4.6 D5 × D6 × D4: the belief-space loop

**Contributions.**
- D4 provides calibrated, state-dependent spread.
- D5 turns it into task confidence and a gate.
- D6 chooses a reveal when the gate is closed.

**Shared object.** The ensemble.

**Error propagation.** Mis-calibrated spread mis-ranks actions. That is why the RSS 2025 work stresses calibration.

**Cost.** Dominated by D6's rollouts.

**Limitation or complexity?** Removes L1 and L4 in operation. It is the only combination that does.

**Independent evaluation?**
- D5 can be evaluated offline on VR-Folding.
- D6 needs a simulator with actions.
- D4 has its own train-time check.

### 4.7 D1 × D10a: corrector on top of the ensemble

**Contributions.** D10a corrects any systematic residual left after D1.

**Error propagation.** The corrector is tied to one filter configuration and must be retrained for every combination. That is a maintenance cost.

**Limitation or complexity?** N3 predicts little remaining systematic error, so this mostly adds complexity unless S2-08 surprises us.

### 4.8 D8 × everything

D8a metrics and the D8b second-simulator check are prerequisites for interpreting any gain on W7 and W8. They add little cost.

### 4.9 Conflicts and incompatibilities

| Combination | Conflict | Evidence |
|---|---|---|
| D9 (carried mode) × N2/N6 | The carried-with-carrier rigidity that D9 assumes is contradicted on VR-Folding | N2: 2–11% of moving hidden particles share rigid motion with ≥ 3 tracked visible ones. N6: relative motion ≈ 60% of own. Gripper anchor 0.53 → 0.61 |
| D11 as referee × D1 | Real-cloth simulator accuracy 37–94 mm, far worse than the ~2.6 cm hidden error | cloth-var; `SYNTHESIS_SPINE.md` §E |
| D3a projection × D4 / D1 spread | Projection removes spread along normals → under-dispersion. Keep ACI and check cov95 | Own inference |
| Swapping the EnKF analysis for a score-based filter (EnSF) × hidden particles | EnSF does not constrain unobserved variables; EnSF-LR puts back the EnKF regression | 2606.28264 |
| D10a × any later change | Corrector trained on one configuration; feedback would move the bias | Kwa 2022; `DEEP_RESEARCH_REPORT.md` §7 |
| D3b × D9 | Both claim the hidden-motion latent (fold faces vs carrier modes); running both doubles hypotheses | Own inference |

---

## 5. Comparison table

### 5.1 Criteria and scale

Each criterion is scored 1 (poor) to 5 (strong). Weights sum to 100. The weighted total is Σ w·s / 5, so the maximum is 100.

| Criterion | Weight | What 5 means | What 1 means |
|---|---|---|---|
| Theoretical soundness (TS) | 10 | Mechanism follows from measured anatomy and established theory | Mechanism contradicted by our data |
| Evidence (EV) | 15 | Measured in our filter on dev | Only analogy, or our data argues against |
| Expected gain on headline HE (GAIN) | 15 | ≥ 8% plausible | ≈ 0 on HE (may still matter elsewhere) |
| Hidden-configuration handling (HID) | 10 | Represents layer order and buried geometry explicitly | Does not touch hidden geometry |
| Occlusion robustness (OCC) | 5 | Works when nothing of the region is seen | Needs the region visible |
| Real-world applicability (REAL) | 10 | Directly usable on real cloth / SDK | Simulator-only value |
| Material / garment generalisation (MAT) | 5 | Garment-agnostic | Tied to the T-shirt / Obi training set |
| Compute (COMP) | 5 | Negligible on RTX 4050 | Multiplies runtime or exceeds 6 GB |
| Data needs (DATA) | 5 | None new | New capture or unreleased data |
| Difficulty (DIFF) | 5 | Hours | Weeks |
| Scalability (SCAL) | 5 | Scales to more particles and garments | Combinatorial |
| Novelty (NOV) | 5 | Unexplored as far as searches went | Standard |
| Verifiability (VER) | 5 | Has a cheap pre-registered falsification test | Hard to falsify |

**Uncertainty.** Each direction has an uncertainty level u ∈ {0, 1, 2}. The range shown is the total recomputed with EV, GAIN and REAL each shifted by ±u, clipped to 1–5. Scores are this author's judgments from the cited evidence. They are not measurements. The scoring script is reproducible from the table below.

**Expected gain sources:**
- D1: DRR §5 and C1.
- D2a and D2b: N7.
- D3a: DRR §6, plus the own inference in §3.
- D4: weather/PDE literature, transfer unknown.
- D9: no number; oracle test pending.
- D10a: DRR §7.
- D7b: N5 coverage, not HE.

### 5.2 Scores

| Dir | TS | EV | GAIN | HID | OCC | REAL | MAT | COMP | DATA | DIFF | SCAL | NOV | VER | u | Total [range] | Expected gain on HE (source) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D8a metrics | 5 | 4 | 1 | 3 | 3 | 4 | 4 | 5 | 5 | 5 | 5 | 3 | 5 | 0 | **74** [74–74] | none (enabling) |
| D1 multi-model | 4 | 5 | 3 | 3 | 3 | 3 | 2 | 4 | 4 | 5 | 4 | 2 | 5 | 1 | **73** [65–78] | −7.7% measured; **Prediction** −9.7% at M=6, ceiling −11.8% (C1) |
| D2a full state | 4 | 3 | 3 | 3 | 3 | 4 | 3 | 4 | 5 | 5 | 4 | 1 | 5 | 1 | **70** [62–78] | rollout −6.7% start (realistic), −13.8% mid (part oracle) (N7) |
| D5 task-oriented | 4 | 3 | 1 | 2 | 3 | 5 | 4 | 5 | 5 | 5 | 5 | 3 | 5 | 0 | **69** [69–69] | none on HE; task value (MEDOR ladder) |
| D3a non-crossing | 4 | 3 | 2 | 3 | 3 | 3 | 4 | 5 | 5 | 4 | 4 | 3 | 5 | 1 | **68** [60–76] | DRR **Prediction** −5 to −10%; own static estimate ≈ −2.4% |
| D13 soft association | 4 | 3 | 2 | 2 | 3 | 5 | 4 | 4 | 5 | 3 | 4 | 2 | 4 | 1 | **66** [58–72] | ≤ real-tracker penalty +7% / +16% (inventory §5.1) |
| D8c real GT | 5 | 3 | 1 | 4 | 4 | 5 | 5 | 4 | 1 | 1 | 2 | 4 | 4 | 0 | **65** | none (enabling) |
| D8b 2nd simulator | 5 | 4 | 1 | 2 | 2 | 4 | 4 | 4 | 3 | 3 | 3 | 3 | 4 | 0 | **63** | none (validity) |
| D10c Gramian | 4 | 3 | 1 | 3 | 3 | 3 | 3 | 4 | 5 | 4 | 3 | 3 | 4 | 0 | **61** | none (diagnostic) |
| D6 active perception | 4 | 2 | 3 | 4 | 5 | 3 | 3 | 2 | 2 | 1 | 2 | 5 | 3 | 2 | **60** [47–76] | unknown; large locally if reveals work |
| D4 distributional | 4 | 2 | 2 | 3 | 3 | 3 | 3 | 4 | 4 | 3 | 4 | 3 | 4 | 1 | **60** [52–68] | weather/PDE ens-mean −5.8% to −30%; on cloth unknown, N3 suggests small |
| D7b extra views | 4 | 3 | 2 | 2 | 4 | 3 | 4 | 2 | 4 | 3 | 3 | 2 | 4 | 1 | **59** [51–67] | coverage +10–12 points (N5), HE unknown |
| D9 mode latent | 3 | 2 | 2 | 3 | 3 | 2 | 2 | 5 | 4 | 3 | 4 | 4 | 5 | 2 | **58** [50–74] | unknown; oracle test S2-05 |
| D7a tactile | 4 | 3 | 1 | 3 | 4 | 3 | 3 | 4 | 3 | 2 | 3 | 3 | 3 | 1 | **57** [52–65] | ≈ 0 on HE; layer count at grasp |
| D2b revealed surface | 4 | 3 | 2 | 2 | 4 | 3 | 2 | 3 | 3 | 3 | 3 | 2 | 4 | 1 | **57** [49–65] | −3.4% / −2.9% perfect obs (N7); DRR **Prediction** −5 to −15% real tracker |
| D14 re-open closures | 3 | 2 | 2 | 2 | 2 | 3 | 3 | 4 | 5 | 4 | 4 | 1 | 5 | 1 | **56** [48–64] | e.g. −4.6% (input noise, validation only) |
| D10a corrector | 3 | 3 | 2 | 2 | 2 | 2 | 2 | 4 | 4 | 5 | 3 | 1 | 5 | 1 | **55** [47–63] | **Prediction** −2 to −8% (DRR §7) |
| D3b fold state | 4 | 1 | 2 | 5 | 3 | 2 | 2 | 2 | 3 | 1 | 2 | 4 | 3 | 2 | **51** [46–67] | unknown; go-check S1-04 |
| D12 Lie coords | 3 | 1 | 2 | 2 | 2 | 3 | 3 | 4 | 5 | 2 | 3 | 3 | 4 | 2 | **51** [44–67] | unknown; diagnostic S1-06 |
| D10b bias correction | 3 | 1 | 1 | 2 | 2 | 2 | 2 | 5 | 4 | 4 | 4 | 2 | 5 | 1 | **48** [46–56] | N3: rescaling +0.0% / +0.4% |
| D11 physics twin | 3 | 2 | 1 | 2 | 2 | 2 | 4 | 2 | 2 | 2 | 2 | 2 | 3 | 1 | **42** [37–50] | real-sim 37–94 mm (cloth-var) |

### 5.3 Reading the table

- **The top of the ranking is cheap and well evidenced:** D8a, D1, D2a, D5, D3a.
- **The widest ranges** belong to D6, D9, D3b and D12. Their value hinges on one go-check each, so run those checks before spending more.
- **The low end is consistent with the spine:** D10b and D11 rank lowest.
- **Ranking within the top cluster (65–74) is not meaningful,** because the ranges overlap. Run all of them; they are cheap.

---

## 6. Tiered list

| Tier | Directions |
|---|---|
| **Established (measured in our system)** | D1 multi-model ensemble (test-set confirmation pending). D8a metrics are engineering, not research risk |
| **Promising extensions (supporting evidence, cheap tests)** | D2a full-garment state (strongest cheap lead, N7). D3a non-crossing (go-check passed; size disputed, §3). D13 soft association (W5 is measured and large). D14 re-open closures. D10a corrector (ready to run). D2b revealed surface (small with perfect observations). D7a tactile, D7b extra views (measured in other systems, not on hidden error) |
| **Speculative hypotheses (need a go-check first)** | D4 distributional forecast (literature strong elsewhere; mechanism partly contradicted by N3). D9 carrier modes (N8 modes exist; N1/N2/N6 against). D12 Lie coordinates. D3b full fold state. D10b conditional bias (N3 against) |
| **Fundamentally different formulations** | D5 task-oriented estimation with gating. D6 information-gain reveal actions. D8b/D8c/D8d benchmark and ground-truth reform (changes what counts as success) |
| **Diagnostics** | D10c observability Gramian |
| **Low value** | D11 per-garment physics twin, except as a D1 member |

---

## 7. Not recommended (with evidence)

| Idea | Evidence against | Source |
|---|---|---|
| Covering-layer velocity transfer (buried cloth moves with the layer above) | Oracle upper bound 1.25 (mid) vs filter 0.84; relative/own motion median 0.81 / 0.77 | N1 |
| Friction-slaving prior on VR-Folding | Slip ratio flat in hand acceleration (0.63 → 0.57) | N6. Re-test on real cloth / second simulator (S3-01), because this is Obi-conditional |
| Shrinkage rescaling / global debiasing of the forecast | β = 0.988 / 0.979; rescaling +0.0% / +0.4% | N3 |
| Smoothing / offline mode | Oracle ceiling −1.9%; only 19% of hidden particle-frames reappear | DRR §4 #8 |
| Robust or cluster point reports | Dominant cluster +22%; geometric median +1.6% | DRR §4 #1, #6 |
| Hold-last and blends | +379% (hold) | DRR §4 #10 |
| Local rigid / ARAP / Kabsch / twin / gripper anchors | Kabsch coverage 0.1–14%; twin gap 1.2 > 0.84; gripper anchor 0.53 → 0.61 | DRR §4 #12–17 |
| Tether constraints | Upper bound −4.4% (go 6%); hidden cloth slack (39–43% compressed > 10%) | DRR §4 #5 |
| More identity inputs to the one-step model | Rest coordinates −3.5% p = 1.0 / −2.0% p = 0.29; oracle held particle 0.675 vs 0.672 | DRR §4 #2–4 |
| "Would have been seen" rule | 17% / 24% (go ≥ 30%) | DRR §4 #15 |
| Score-based filters (EnSF) as a swap for the EnKF analysis | They do not constrain unobserved variables; EnSF-LR restores the EnKF regression | 2606.28264; `learning_world_models.md` Q2 |
| Particle flows, QCEFF, KalmanNet as update-rule swaps | Reduce to the EnKF when observations carry no hidden information | DRR §4 (literature exclusions) |
| Video foundation world models as forecasters | IntPhys 2: V-JEPA 2-h 57.5%, Cosmos-4B 49.4%, humans 96.4%. Cosmos failed 24/516 ClothCast episodes | `learning_world_models.md` Q3 |
| Physics simulator alone as the forecast or referee | Physics-only on VR +66% / +76%; real-cloth simulator error 37–94 mm | inventory D1; cloth-var |
| Deformation-graph elastic propagation, splatting inpainting, amodal appearance models | Equivalent to failed tethers/ARAP; amodal tracking "far from good" | `cross_domain_deformable_tracking.md` §3–4 |

---

## 8. Where the evidence disagrees with the synthesis spine (stated explicitly)

1. **D3a expected size.** The spine and DRR §10 expect −5 to −10% from non-crossing, on the strength of crossed estimates carrying 22–23% of hidden error. By our arithmetic (§3, D3a 8.3), fixing only the side of a crossed estimate removes its normal error component. With 79% of wrong-layer squared error in-plane, that is ≈ 2.4% of hidden error, unless keeping the correct side also improves later in-plane forecasts. The pass rule (≥ 3%) stays. The prediction is lowered to −2 to −6%. This does not contradict the go-check; it disputes the extrapolation from it.
2. **D4 mechanism.** `distributional_dynamics_hybrid_filters.md` (A) argues that MSE training under-transports hidden cloth. N3 (β ≈ 0.98–0.99) contradicts this. The spine already frames D4 as scatter and decorrelation, which agrees with N3. The note's mechanism should not be cited.
3. **Gravity in VR-Folding.** `physics_simulators_round2.md` Q1 states gravity 3 m/s² "for all tasks". The spine and `own_diagnostics.md` checked the repository: −3 m/s² only at loading and in an automatic grasp routine, then −9.81. This document follows the spine.
4. **D2b demotion.** The spine marks D2b "small" on the strength of N7. N7 used perfect observations, so it cannot measure D2b's main claimed benefit: drift-free identity under a real tracker (DRR §10 predicted −5 to −15% with the real tracker). The two claims are about different settings. Experiment S3-04 (oracle canonical labels with the real tracker) is designed to settle it.
5. **ClothCast's rigid gripper prior as a D1 member.** ClothCast's rigid prior is strong on its own data (21.2 mm alone vs 14.5 mm with residual). On VR-Folding, a gripper rigid anchor *raised* error (0.53 → 0.61), and only 15–17% of hidden steps move ≈ 1× with the hand (N8). It is therefore proposed only as a *diverse* member, screened by measured ρ, not as a better forecast.

---

## 9. Sources

All external sources cited here, with arXiv IDs, venue status and the sections read, are catalogued in `LITERATURE_DATABASE.md`. Their primary notes are in `research_notes/Cloth state estimation new directions/`:
- `lit_recent_cloth_state.md`
- `lit_recent_sweep_round2.md`
- `data_assimilation_model_error.md`
- `distributional_dynamics_hybrid_filters.md`
- `topology_folding_representations.md`
- `manipulation_task_state.md`
- `manipulation_round2.md`
- `datasets_benchmarks.md`
- `physics_mechanics.md`
- `physics_simulators_round2.md`
- `cross_domain_deformable_tracking.md`
- `learning_world_models.md`

Our own measurements are in `own_diagnostics.md`, `prior_ideas_inventory.md` and `research_notes/DEEP_RESEARCH_REPORT.md`. They are summarised with their scripts in `RESEARCH_EVIDENCE.md`.
