# Learned Particle Dynamics, Ensemble Filtering and Surface Graphs for Estimating Hidden Regions of Cloth

**Investigation report. Status: 26 Nov 2026.** Every number here comes from code in `experiments/`; the run log is in `PLAN.md`.

---

## 1. Executive summary

**The question.** Can three methods, combined, estimate the 3D position of cloth regions the camera cannot see (self-occlusion, folds, hands) and report honest uncertainty?
- **CČC**, the Cylinder-Čech Complex (Hu et al., IJRR 2026).
- **ParticleFormer** (Huang et al., CoRL 2025).
- **A Kalman-type filter.**

**Answer.** Yes, for cloth that is folded or manipulated with known actions. No, for free-hanging cloth. CČC specifically is useful only under narrow conditions.

### Main findings

All are statistically tested, with paired Wilcoxon tests over episodes or garments.

**1. The combined system wins on the target problem.** The combination is ParticleFormer as the transition model, an Ensemble Kalman Filter (EnKF), and a surface graph used for covariance localisation.

| Dataset | Hidden-part error, ours vs prior work (Hu et al.) | Relative gain |
|---|---|---|
| Own simulator (folds, robot gripper) | 0.438 vs 0.567 | −24% |
| VR-Folding (201 T-shirts, human folding) | 0.709 vs 2.16 | −67% |

The combined system beats Hu et al. on 83–100% of episodes, p ≤ 4e-12.

**2. Every component is necessary.** Removing any one significantly increases error:
- the filter: +17–22%;
- the graph: +15–27%;
- the learned dynamics (replaced by Hu's interpolation model): +24–67%.

**3. CČC itself is conditional.** It beats kNN when fold layers are separated by clearly more than the depth noise: −13% error and 8× fewer false cross-layer edges in our simulator. It *loses* to kNN by 3–4% on thin, closely stacked garment layers (VR-Folding), even after fair re-tuning. It fails under steep camera tilt (60°). **Recommendation: kNN by default; CČC only for top-down views of well-separated layers.**

**4. On free-hanging real cloth (DOT), the prior method wins.** Hu et al. scores 0.247; our best is 0.362. Hanging cloth motion is almost exactly "interpolate from the held corners", which is Hu's model, and DOT has no recorded actions.

**5. Calibration.** Raw filters are over-confident: 95% regions cover only 22–74%. **Quantile recalibration fitted on validation data makes every confidence level honest on unseen test data.** In VR-Folding the calibration error falls from 0.16–0.30 to 0.003–0.008; in simulation, from 0.36–0.45 to 0.035–0.040. The cost is error bars 2–4× wider. On real hanging cloth (DOT) calibration did *not* transfer across sequences (95% → 0.74).

**6. Data gap.** No public dataset combines real folded cloth, robot actions and ground truth for hidden regions. That remains the main untested claim.

**Novelty assessment (Section 7).** We found no prior work combining a learned particle world model, an EnKF and surface-geodesic localisation for hidden cloth regions, with calibrated uncertainty. Each ingredient exists separately. The contribution is the combination, the evidence that each part is necessary, and the scope analysis.

---

## 2. Original methods and their mathematical foundations

### 2.1 CČC: Hu, Jones, Loza Galindo, Huang, Valdastri, IJRR 2026

[doi:10.1177/02783649251415415](https://doi.org/10.1177/02783649251415415). Read from J. Hu's PhD thesis, Leeds 2025, chapter 4 and appendix C.

**Definition (thesis Def. 4.4).** The cylinder at a point y has radius r and height h, with its axis along the camera optical axis:

  C_{r,h}(y) = {x : |x₃ − y₃| ≤ h/2, (x₁−y₁)² + (x₂−y₂)² ≤ r²}

A simplex σ belongs to the complex when ⋂_{p∈σ} C_{r,h}(p) ≠ ∅. For two points this means ‖xy_i − xy_j‖ ≤ 2r and |z_i − z_j| ≤ h.

**Assumptions:**
- The observed surface is a **depth map**: the graph of an injective function over the image plane (Def. 4.1).
- The camera looks top-down.
- The object is a 3-ball.

The thesis explicitly says thin cloth may not be reconstructed accurately.

**The surrounding pipeline, which matters as much as CČC itself:**
- **EGD.** Estimated geodesic distance = shortest path on the CČC graph.
- **WRM deformation field.** A moving-least-squares displacement field with compact weights on EGD (Eq. 4.1).
- **EKF for invisible deformation (Eq. 4.11–4.15).**
  - State: node positions and displacements.
  - Control: gripper positions and displacements.
  - Transition: WRM interpolation from visible nodes and grippers.
  - Observation: an observability matrix Γ selects the visible nodes.
  - Inequality constraints: table plane and no self-intersection.
- **Non-manifold edge removal** from displacement discontinuities (Eq. 4.17).

**What CČC does not do.** It does not reconstruct hidden geometry. Hidden motion comes from the EKF and WRM. Edges are *geometric* proximity, filtered anisotropically, not *physical* connectivity.

### 2.2 ParticleFormer: Huang, Chen, Zhang, Sun, Schwager, CoRL 2025

[arXiv:2506.23126](https://arxiv.org/abs/2506.23126). No code or weights are released, so we reimplemented it.

**Model.** x_{t+1} = f(x_t, u_t, M), where:
- tokens are z_i = f_proj([x_i, m_i, u_i]);
- three full self-attention layers follow, with no positional encoding and no graph;
- a shared decoder outputs Δx_i.

End-effector particles carry the action u = x^ee_t − x^ee_{t−1}; object particles have u = 0.

**Training.** Loss is α·Chamfer + (1−α)·Hausdorff over a 5-step autoregressive rollout. No point correspondences are needed.

**Key property found in this study.** The model is **quasi-static and action-driven**: it has no velocity input. It cannot represent swinging cloth without actions (Section 9, DOT).

### 2.3 Kalman-type filtering

**State:** particle positions, plus velocities for the linear and Hu models.

**Variants compared:**
- an exact linear Kalman filter for the Hu and constant-velocity models;
- an iterated EKF for inextensibility pseudo-measurements;
- a **stochastic EnKF** (48 members) for the learned transition.

**Why the EnKF.** The EKF with an autodiff Jacobian of the transformer costs 1–2 s per frame on an RTX 4050. The EnKF needs no Jacobian and batches its members on the GPU.

**What the EnKF requires.** Without **covariance localisation** it diverged (hidden error 1.4) because of spurious long-range correlations from a small ensemble.

---

## 3. Representation compatibility

| Transition | Input | Output | Information lost | Assumptions | Failure mode observed |
|---|---|---|---|---|---|
| Camera → point cloud | RGB-D / stereo | visible points | everything occluded | depth map | — (simulated) |
| Point cloud → CČC graph | visible points | edges (local indices) | layers closer than h | top-down view; gap > h > noise | camera tilt 60°; thin layers (VR) |
| Graph → filter | edges | geodesic distance → localisation ρ_ij; correlated process noise | no physical connectivity, only proximity | graph built at the initial frame | — |
| Particles → ParticleFormer | positions + gripper token | Δx | identity is kept (the model moves its own inputs) | known actions | no actions (DOT) |
| ParticleFormer → filter | ensemble of states | predicted ensemble | model error must be represented by process noise | the q tuned | velocity models diverge in the EnKF |

**Two key compatibilities found while reading the papers:**
- Hu's EKF transition Φ(ξ, g) and ParticleFormer's f(x, u) have the **same signature**: state plus gripper motion → per-node motion. ParticleFormer can therefore replace Hu's WRM directly.
- **CČC's only possible interface to a learned or ensemble filter is through distances.** It works as an EGD-based localisation radius, which is where it helps.

---

## 4. Proposed integrated architecture

```
 camera ──► visible point cloud ──► graph (kNN default | CCC if top-down & layer gap > h > noise)
                │                              │
                │                              ▼
                │                     geodesic distance D_ij
                │                              │
 gripper/hand ──┼──► ParticleFormer f(x,u) ──► EnKF predict (48 members, batched on GPU)
 actions u_t    │                              │   + process noise (graph-correlated)
                │                              ▼
                └──────────── observations ─► EnKF update with localisation ρ(D_ij/c)
                                               │   (+ optional inextensibility pseudo-obs)
                                               ▼
                                   state mean + covariance per particle
                                               │
                                               ▼
                         post-hoc calibration (fitted on held-out data)
                                               │
                                               ▼
                       hidden-region estimate + honest 95 % uncertainty region
```

**Data flow per frame t:**
1. Gripper motion u_t and grasp flag, from forward kinematics or hand tracking.
2. For each ensemble member, x⁻ = x + f_θ(x, u_t) + w, with w ~ N(0, q² K_graph).
3. Multiplicative inflation.
4. From the observation of the visible particles, compute the localised Kalman gain K = (ρ ∘ P Hᵀ)(ρ ∘ H P Hᵀ + R)⁻¹.
5. Update each member with perturbed observations.
6. Read out the mean and covariance, then apply the calibration factor.

---

## 5. Mathematical formulation (as implemented)

**State.** x_t ∈ R^{3Q}, the Q tracked particles. Q = 225 on DOT and in the simulator. On VR-Folding the particles are 225 FPS samples of 4–7k mesh vertices.

**Transition (learned):**

  x_{t+1} = x_t + f_θ(x_t, u_t, g_t) + w_t,  w_t ~ N(0, q² (K ⊗ I₃))

with K = normalise((L_G + αI)⁻¹), the graph Laplacian GMRF, or K = I without a graph.

**Observation:**

  z_t = Γ_t x_t + v_t,  v_t ~ N(0, r² I),  r = 0.1 grid spacings

Γ_t selects the visible particles.

**Localisation:**

  ρ_ij = GC(D_ij / c)

GC is the Gaspari–Cohn 5th-order taper and D is the geodesic distance on graph G (Euclidean distance when there is no graph). It is applied to PHᵀ and HPHᵀ.

**Optional inextensibility:** pseudo-observations ‖x_i − x_j‖ = l_ij (σ_l = 0.15) on graph edges.

**Calibration.**
- NEES_n = d_nᵀ C_n⁻¹ d_n should follow χ²₃.
- Global scaling: C ← sC with s = q₉₅(NEES_val)/χ²₃(0.95).
- Quantile recalibration: the α-region is {NEES ≤ q_α(NEES_val)}.
- Both variants optionally use one factor per occlusion-duration bin τ.

**Why a standard EKF is not justified here, and what we did instead:**
- The transformer Jacobian is dense (675 × 675) and expensive.
- The model is strongly nonlinear around contact.
- Linearisation errors cannot be separated from model errors.
- We therefore use the EnKF and treat model error empirically: q is tuned on validation data, followed by calibration.
- Neither filter is "mathematically justified" for a learned model in the strict sense. The uncertainty is only made *empirically* valid on held-out data.

---

## 6. Partial observability and hidden-state estimation

**Visible vs hidden.** A particle is visible when it is the first surface along its camera ray. This is decided by a z-buffer of the full mesh, plus occlusion by the arm or hand. Hidden particles receive no direct update.

**How hidden particles are estimated:**
1. They are carried forward by the learned dynamics. The gripper action drives the whole cloth through attention.
2. They are corrected through the ensemble cross-covariance with *nearby-on-the-surface* visible particles. This is where the graph matters: localisation by surface distance prevents a visible top layer from "correcting" the layer beneath it.

**Uncertainty growth while hidden.**
- In the raw filter, covariance grows with process noise but too slowly: hidden 95% coverage is only 24–74%.
- On VR-Folding the fitted calibration factor *decreases* with occlusion duration τ (≈ 18 at 1–5 frames, ≈ 1.4 beyond 60 frames). The raw filter's covariance growth is therefore mis-shaped, too small early and roughly right late.

**Re-observation.** Once a hidden particle becomes visible again, its error drops to near observation noise within one frame in all filters. The "error after re-observation" metric was therefore uninformative and was dropped.

**Trust.** After calibration, the per-particle 95% region can be used to detect untrustworthy estimates, with the caveats in Section 10.

---

## 7. Existing research and novelty

| Work | What it does | Relation to this study |
|---|---|---|
| Schulman et al., ICRA 2013, *Tracking deformable objects with point clouds* | Physics simulator prior + EM on point clouds | Same predict/correct idea; hand-built simulator; no covariance |
| Tang & Tomizuka, IJRR 2022 (SPR) | Structure-preserving registration + simulation | Deterministic |
| CDCPD / CDCPD2 (Chi & Berenson 2019; Wang et al. 2021) | Constrained CPD tracking, occlusion-robust | No learned dynamics, no uncertainty |
| TrackDLO (Xiang et al., RA-L 2023) | Rope tracking under occlusion | Rope only |
| Yang, Stork, Stoyanov, RA-L 2022 | Particle filter in a learned latent space (rope) | Closest "learned model + Bayes filter"; latent, rope only |
| Cloth-Splatting (Longhini et al., CoRL 2024, arXiv:2501.01715) | GNN predict + 3DGS-rendering update | Closest in spirit; no covariance |
| Huang, Lin, Held 2023 (arXiv:2302.09502); MEDOR (RSS 2022) | Action-conditioned cloth tracking / occlusion reasoning | Optimisation-based, no calibrated uncertainty |
| Zhang, Zhang, Li, CoRL 2024 (GS-Dynamics); AdaptiGraph 2024 | Graph neural dynamics from tracking | Dynamics only |
| ParticleFormer (CoRL 2025) | Transformer point-cloud world model | Used as our transition model |
| Hu et al., IJRR 2026 (CČC) | CČC + WRM + constrained EKF | **Prior work and baseline**: already "topology + EKF" |
| Tian et al., CoRL 2025 (arXiv:2503.11999) | Diffusion models for cloth state estimation and dynamics | Implicit, sample-based uncertainty |
| GarmentTracking / VR-Folding (Xue et al., CVPR 2023) | Garment pose tracking; dataset | Our main external dataset |
| PiGGO (arXiv:2604.26593) | Learned graph ODE as an EKF transition (structural engineering) | The same idea in another domain |
| DOT (Li et al., TPAMI 2024, arXiv:2308.13678) | Real cloth with invisible-marker ground truth | Our real-cloth dataset |
| Coltraro et al., IJRR 2025 | Motion-capture cloth dataset | Downloaded; not yet used |

**Already established:**
- dynamics prior + observation fusion for deformables;
- learned particle or graph dynamics;
- topology + EKF (Hu et al.);
- learned transitions inside Kalman filters (other domains).

**Apparently open, based on our search, which should be confirmed by a systematic review:**
- a learned particle world model inside an ensemble filter with **surface-geodesic localisation**, for **hidden regions of folded cloth**;
- **calibrated** uncertainty evaluated on held-out garments;
- a quantified analysis of when topology (CČC vs kNN) helps.

---

## 8. Alternative architectures (the five configurations)

Values are hidden-part error (grid spacings), lower is better. Coverage = fraction inside the raw 95% region.

| Configuration | Own simulator (folded start) | VR-Folding (start / mid) | DOT real (no folds) |
|---|---|---|---|
| **A** ParticleFormer alone | 0.559 | 0.863 / 0.988 | 0.827 |
| **B** ParticleFormer + filter (no topology) | 0.596 | 0.852 / 0.966 | 0.693 |
| **C** CČC + ParticleFormer, no filter | *not built*: needs geodesic-biased attention training | — | — |
| **D** kNN + ParticleFormer + EnKF | 0.501 | **0.712 / 0.824** | 0.469 |
| **D** CČC + ParticleFormer + EnKF | **0.438** | 0.757 / 0.867 | 0.456 |
| D+ CČC + PF + EnKF + inextensibility | **0.417** | 0.732 / 0.864 | 0.362 |
| **E1** Hu et al. (WRM on CČC + KF) | 0.567 | 2.40 / 2.40 | **0.247** |
| E1 Hu et al. (kNN graph) | 0.656 | 2.16 / 2.10 | — |
| E Damped velocity + EnKF | 1.632 (diverges) | — | — |

**Verdict.**
- **D with kNN** is the best general choice.
- **D with CČC** is best only for well-separated layers seen top-down.
- **E1 (Hu)** is best for free-hanging cloth with corner actions.
- Configuration C was not implemented. CČC can only enter ParticleFormer through an attention bias, which needs retraining; it is left as future work.

---

## 9. Experimental design (as executed)

| Exp. | Data | What was varied | Key result |
|---|---|---|---|
| Pilot | DOT C06/07/08/10, synthetic 5×5 patch occlusion (60 of 120 frames), noise 0.1 | constant-velocity KF, graph prior, inextensibility | inextensibility −77% error; over-confident |
| P1 | same | Hu EKF; CČC vs Euclidean vs true mesh | Hu 0.247, well calibrated; topology irrelevant on flat cloth |
| P2 | DOT, 5 → 20 training sequences | faithful PF, PF + velocity, baselines | PF does not beat simple models without real actions |
| P4 | own PBD simulator: 1000 episodes, gripper pick-place, top-down z-buffer visibility | — | 90% of episodes fold; 17% hidden |
| P5 | simulator | graph type and parameters; camera tilt; Hu non-manifold detection | CČC: 8× fewer false edges top-down; fails at 60° |
| P6 | simulator, folded start | configurations A–E | full system −24% vs Hu, p < 1e-11 |
| VR | VR-Folding: 201 T-shirts (161/20/20 by garment), byte-range download | configurations A–E, two protocols | full system −67% vs Hu; kNN > CČC |
| CČC retune | VR validation | r, h, k | CČC still 3–4% worse than kNN |
| DOT-20 | DOT, 20 training sequences | configurations | Hu best on hanging cloth |
| Calibration | all | global / τ-bin / quantile | Section 10 |

**Data limitations:**
- DOT ground truth is the authors' own reconstruction.
- 5 DOT sequences are corrupted (C09, C18, C19, C28, C29) and 3 are exact duplicates (C29 = C09, C30 = C16, C28 = C19). We excluded them. Anyone using DOT should check for this.
- The simulator is simple, using position-based dynamics.
- VR-Folding is Unity simulation with real human motion.

---

## 10. Evaluation metrics

**Used:**
- mean hidden-particle error;
- Hausdorff distance on hidden particles (Hu's metric);
- visible error;
- NEES/3;
- coverage at the 50/68/90/95/99% levels;
- calibration error (mean |coverage − nominal|);
- sharpness (median predicted standard deviation);
- false cross-layer edge rate (geodesic distance ≥ 3);
- paired Wilcoxon tests.

**Dropped or caveated:**
- Chamfer distance ignores correspondence and hides errors on hidden particles.
- "Recovery after re-observation" is trivially fast in any filter.
- NEES is dominated by heavy tails, so coverage is the more robust measure.

### Calibration results (95% coverage on held-out test data)

Each cell lists coverage at the 50/68/90/95/99% levels. The last column is the calibration error, the mean |coverage − nominal| after quantile recalibration.

| Setting | Raw | Global scaling | **Quantile recalibration** | Calibration error |
|---|---|---|---|---|
| SIM CČC + PF + EnKF | .27/.35/.48/.52/.60 | .83/.89/.95/.96/.98 | **.58/.75/.93/.96/.99** | 0.36 → **0.040** |
| SIM kNN + PF + EnKF | .21/.28/.38/.42/.50 | .81/.88/.94/.95/.97 | **.59/.75/.92/.95/.99** | 0.45 → **0.035** |
| VR-start kNN | .31/.41/.55/.60/.68 | .82/.87/.93/.95/.97 | **.51/.69/.90/.95/.99** | 0.30 → **0.004** |
| VR-start CČC | .36/.45/.59/.64/.71 | .83/.88/.93/.95/.97 | **.50/.69/.90/.95/.99** | 0.25 → **0.003** |
| VR-mid kNN | .39/.50/.65/.70/.79 | .80/.86/.93/.95/.97 | **.52/.70/.90/.95/.99** | 0.20 → **0.008** |
| VR-mid CČC | .44/.55/.69/.74/.81 | .80/.86/.93/.95/.97 | **.51/.69/.90/.95/.99** | 0.16 → **0.004** |
| DOT, CČC + PF + EnKF + inextensibility (calibrated on 3 held-out sequences) | .06/.09/.18/.22/.31 | .43/.55/.69/.74/.80 | .36/.49/.68/.74/.83 | 0.63 → 0.19 ✗ |

**Interpretation:**
- **Quantile recalibration**, fitted on validation garments or episodes, yields near-exact coverage at every level on unseen test data, in both simulation and VR-Folding. This is a 10–50× reduction in calibration error.
- Global variance scaling fixes only the 95% level and over-covers the lower levels, because the errors are heavy-tailed.
- Binning by occlusion duration adds nothing measurable.
- Cost: predicted error bars widen about 2–4×. The raw filter hid its uncertainty.

**DOT: calibration fails to transfer**, even with sequences the model never saw (95% → 0.74). Possible causes:
- heterogeneity between sequences: different cloth sizes and hand-held vs hanging setups;
- only 3 calibration sequences;
- the inextensibility variant's strongly collapsed covariance (raw NEES/3 = 32).

Calibration therefore needs calibration data from the same distribution as deployment, and enough of it.

---

## 11. Technical risks and failure conditions (observed)

1. **No real actions** (DOT): ParticleFormer cannot model swinging cloth, being quasi-static by design.
2. **Velocity-based transitions inside the EnKF diverge.** Velocity computed from noisy members blows up (damped-velocity EnKF hidden error 1.63).
3. **EnKF without localisation diverges** (error 1.4).
4. **CČC fails** when layer gap ≲ depth noise, under steep camera tilt, and on non-depth-map views.
5. **Inextensibility constraints** improve accuracy but make the filter more over-confident.
6. **Calibration needs validation data the dynamics model has not seen.** Otherwise the factors are too small (DOT, first attempt).
7. **Heavy-tailed errors:** a single Gaussian covariance cannot be calibrated at every level.
8. **Data:** no real folded-cloth dataset with hidden ground truth and actions.

---

## 12. Implementation roadmap (status)

| Step | Status |
|---|---|
| Reproduce Hu EKF, ParticleFormer (no code released) | ✅ |
| Particle representation, correspondence (IDs from DOT/simulator/mesh FPS) | ✅ |
| ParticleFormer predictions (DOT, simulator, VR) | ✅ |
| Partial observability (z-buffer visibility, hand occlusion) | ✅ |
| State estimation (KF, iterated EKF, localised EnKF) | ✅ |
| Topology (CČC vs kNN vs radius vs mesh; tilt; non-manifold detection) | ✅ |
| Combined evaluation + significance | ✅ |
| Calibration (global, τ-bin, quantile) | ✅ SIM and VR; ✗ DOT |
| Real folded-cloth data (e.g. two-phone glass-table capture) | ⏳ future |
| Configuration C (geodesic-biased attention) | ⏳ future |
| Cross-simulator check (NVIDIA Newton) | ⏳ optional |

All scripts are in `experiments/`. Everything runs on an RTX 4050 (6 GB).

---

## 13. Final recommendation

**Pursue it.** The direction is **learned particle dynamics + ensemble Kalman filter + surface-graph localisation + post-hoc calibration** for hidden regions of folded and manipulated cloth. It is supported on two independent datasets with strong statistics.

**Positioning:**
- Use **kNN as the default graph**.
- Present CČC as a condition-dependent option. The evidence says it should not be a core component.
- State the scope honestly: for free-hanging cloth, Hu et al.'s interpolation model suffices.

**Priorities:**
1. Investigate DOT calibration failure (more calibration sequences, non-inextensibility configuration).
2. Run a systematic novelty review (2024–2026).
3. Collect a small real folded-cloth dataset with hidden ground truth.
4. Write a workshop paper or arXiv preprint.

---

## Unresolved research questions

1. Does the advantage hold on **real** folded cloth with real robot actions?
2. Can uncertainty be calibrated *inside* the filter (learned process noise, heavy-tailed noise models) rather than post hoc?
3. Would **geodesic-biased attention** (configuration C) let CČC help ParticleFormer itself?
4. What is the minimum data for ParticleFormer to beat interpolation on hanging cloth: is it a data problem or a model-class problem (no velocity)?
5. Can the graph be **updated online**, using non-manifold detection from motion, when folds form after initialisation?
6. How does performance scale with garment type (trousers, skirts, tops are available in VR-Folding)?

## Papers (with links)

- Hu et al., *Autonomous robotic exploration of unknown soft objects*, IJRR 2026: https://doi.org/10.1177/02783649251415415 (thesis: https://etheses.whiterose.ac.uk/id/eprint/38187/)
- Huang et al., *ParticleFormer*, CoRL 2025: https://arxiv.org/abs/2506.23126
- Li et al., *Textureless Deformable Object Tracking with Invisible Markers* (DOT), TPAMI 2024: https://arxiv.org/abs/2308.13678 — data: doi:10.13021/orc2020/XXLVXM
- Xue et al., *GarmentTracking* (VR-Folding), CVPR 2023: https://arxiv.org/abs/2303.13913 — data: https://huggingface.co/datasets/robotflow/vr-folding
- Coltraro et al., IJRR 2025 (motion-capture cloth): https://doi.org/10.1177/02783649251317617 — data: https://zenodo.org/records/14644526
- Longhini et al., *Cloth-Splatting*, CoRL 2024: https://arxiv.org/abs/2501.01715
- Yang, Stork, Stoyanov, *Particle Filters in Latent Space for Robust DLO Tracking*, RA-L 2022: doi:10.1109/LRA.2022.3216985
- Schulman et al., *Tracking Deformable Objects with Point Clouds*, ICRA 2013: doi:10.1109/ICRA.2013.6630714
- Chi & Berenson, CDCPD: https://arxiv.org/abs/2101.00733 ; Wang et al., CDCPD2: https://arxiv.org/abs/2011.00627
- Zhang, Zhang, Li, *Dynamic 3D Gaussian Tracking for Graph-Based Neural Dynamics*: https://arxiv.org/abs/2410.18912
- Zhang et al., *AdaptiGraph*: https://arxiv.org/abs/2407.07889
- Jiang et al., *PhysTwin*: https://arxiv.org/abs/2503.17973
- Huang, Lin, Held, MEDOR: https://arxiv.org/abs/2206.02881 ; *Self-supervised cloth reconstruction via action-conditioned cloth tracking*: https://arxiv.org/abs/2302.09502
- Lin et al., VCD: https://arxiv.org/abs/2105.10389
- Tian et al., *Diffusion Dynamics Models with Generative State Estimation for Cloth Manipulation*: https://arxiv.org/abs/2503.11999
- Kuleshov, Fenner, Ermon, *Accurate Uncertainties for Deep Learning Using Calibrated Regression*, ICML 2018 (quantile recalibration)
- Gaspari & Cohn, *Construction of correlation functions in two and three dimensions*, QJRMS 1999 (localisation taper)
