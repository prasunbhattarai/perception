# Research Plan: ParticleFormer × CČC-EKF for Hidden-State Estimation of Cloth

*Written 2026-11-26 after reading both papers in full and running the pilot experiments in `experiments/`.*

**Sources read**
- **ParticleFormer.** Huang, Chen, Zhang, Sun, Schwager, *ParticleFormer: A 3D Point Cloud World Model for Multi-Object, Multi-Material Robotic Manipulation*, CoRL 2025, [arXiv:2506.23126](https://arxiv.org/abs/2506.23126). PDF: `papers/dl/particleformer.pdf`.
- **CČC.** Hu, Jones, Loza Galindo, Huang, Valdastri, *Autonomous robotic exploration of unknown soft objects*, IJRR 2026, [doi:10.1177/02783649251415415](https://doi.org/10.1177/02783649251415415). It is read here as Chapter 4 + Appendix C of J. Hu's PhD thesis (Leeds 2025): `papers/dl/hu_thesis.pdf`, extracted to `papers/hu_thesis.txt`.

In this document, "Hu et al." refers to the CČC paper.

---

## 1. What each paper actually is

### 1.1 Hu et al.: a full perception pipeline, not just "CČC"

CČC is one module inside a pipeline for exploring soft objects. The pipeline steps are as follows. Section and equation numbers refer to the thesis.

| # | Module | What it does | Section |
|---|---|---|---|
| H1 | Observation | A top-down RGB-D view of the object, assumed to be a **depth map**: the observed surface is the graph of an injective function over the image plane (Def. 4.1). | 4.5.2 |
| H2 | Nodes | A maximal ε-separated subset of the point cloud, using Chebyshev distance in the image plane. | 4.6.1 |
| H3 | **CČC** | Cylinders of radius r and height h, with their axis along the camera's optical axis. A simplex exists when its cylinders intersect. With r and h scaled to ε, the complex contains only simplices of dimension ≤ 3. | Def. 4.4, Prop. 4.1, Lemma 4.1 |
| H4 | **EGD** | Estimated geodesic distance: the shortest path along CČC edges. | Def. 4.2, App. C.1 |
| H5 | **WRM deformation field** | A moving-least-squares-style displacement field U(x) = Φ(x)·U, interpolated from node displacements. The weights use a compact kernel on **EGD**, not on Euclidean distance. | Eq. 4.1 |
| H6 | Frame-to-frame registration | Landmarks are gripper positions (from forward kinematics) and SURF features, filtered with a confidence score (Eq. 4.6). This is followed by closest-point refinement regularised by the WRM field. | Alg. 4.1, Eq. 4.6–4.10 |
| H7 | **EKF for invisible deformation** | **State** ξ = [node positions; node displacements] ∈ R^{6Q}. **Control** g = [gripper positions; gripper displacements]. **Transition** Φ(ξ, g): WRM interpolation of all node displacements from the *visible* nodes plus the gripper displacements. **Observation** h(ξ) = (I₂ ⊗ Γ ⊗ I₃)ξ, where Γ is the "observability matrix" that selects visible nodes. | Eq. 4.11–4.13, 4.15 |
| H8 | Physical constraints in the EKF | Inequality constraints Cξ ≤ d: the table plane, and no self-intersection between nearby nodes whose normals face opposite ways. They are applied through a constrained Kalman gain (Simon). | Eq. 4.14, App. C.4 |
| H9 | Non-manifold (NM) / false-edge detection | A node is flagged when the displacements of its neighbours show a large *gap* (Euclidean or cosine). The simplices of flagged nodes are removed. This is how false edges across folds are found, and it works **from motion**. | Eq. 4.17, Cor. 4.2.1 |
| H10 | Canonical-model merge | Combines the new observation with the canonical model (MLS smoothing plus a topology merge). | Eq. 4.18–4.19 |
| H11 | Grip-point and motion planning | Plans exploration moves (not relevant to us). | 4.7–4.8 |
| — | Evaluation | Directed Hausdorff distance, relative to object size, for both reconstruction and **prediction of invisible points**. Simulation uses SOFA. | 4.9 |

Stated limits relevant to cloth:
- It assumes a top-down fixed camera, one object on a table, and an object homeomorphic to a 3-ball.
- It "may fail" for objects homeomorphic to a 2-disk, which includes cloth.
- Invisible parts were predicted *below the table* for floppy objects (glove, beanie).
- Its process noise Q is hand-set, and no calibration is reported.

### 1.2 ParticleFormer: an action-conditioned, quasi-static particle world model

- **Model:** x_{t+1} = f(x_t, u_t, M) (Eq. 1).
  - Inputs: the particle positions x_t (object particles plus end-effector particles), a one-hot material code m, and the motion u.
  - u = 0 for object particles; u = x^{ee}_t − x^{ee}_{t−1} for end-effector particles.
- **No velocity and no history.** The model is driven entirely by the gripper's motion.
- **Architecture:**
  - projector f_proj([x, m, u]);
  - L = 3 full self-attention layers, with no positional encoding and no graph;
  - a shared decoder that outputs Δx;
  - x̂_{t+1} = x_t + Δx (Eq. 2–5).
- **Loss:** α·Chamfer + (1−α)·Hausdorff (differentiable approximation), over a k = 5 autoregressive rollout (Eq. 6). **No correspondences are needed for training.** Note, however, that the model *does* move its own input particles, so particle identity is preserved within a rollout.
- **Data:**
  - Simulation: FleX, 1000 episodes per task. One cloth task: a gripper grasps a corner and moves it.
  - Real: one ZED-2i stereo camera, 10 Hz, 500 s of random interaction per task.
- **Gaps:**
  - No uncertainty, no observation model and no occlusion handling.
  - Trained per scene.
  - **No code or weights released**, so we must reimplement it.

---

## 2. Compatibility analysis

### 2.1 The key match: both are gripper-driven transition models

| | Hu et al. transition Φ (Eq. 4.13) | ParticleFormer f (Eq. 1) |
|---|---|---|
| Input state | node positions + displacements | particle positions |
| Driving input | **gripper positions and displacements g** | **end-effector particles with motion u** |
| Output | displacement of *all* nodes, hidden ones included | displacement Δx of *all* particles |
| How the effect spreads | fixed WRM kernel on **CČC geodesic distance** | **learned** attention |
| Needs material parameters | no | no (learned) |

So **ParticleFormer can replace the WRM interpolation as the transition function of Hu et al.'s EKF.** The signatures match: state plus gripper motion in, per-node displacement out. This is a principled integration, not a forced one.

What each side supplies:
- **Hu et al.:** the probabilistic shell. That is the state definition, the observability matrix Γ for visible/hidden nodes, the physical inequality constraints, and false-edge detection.
- **ParticleFormer:** a more expressive transition model than geometric interpolation, which knows nothing about physics.

### 2.2 Where CČC connects to ParticleFormer

In Hu et al., topology enters the dynamics **only through EGD in the WRM kernel**. ParticleFormer's attention carries no geometry, so the natural interface is:

> **Geodesic attention bias.** Add −λ·EGD_ij (or a mask EGD_ij > R → −∞) to the attention logits.

Both ParticleFormer (Fig. 3 heatmaps) and Hu et al. motivate this. The paper shows that learned attention already finds structure, for example the rope's diagonal band. A geodesic bias imposes that structure up front, and in particular blocks attention across a fold, where Euclidean proximity is misleading (Hu Fig. 4.4).

**This is the only place where CČC can add value over "no graph".** It is therefore our test of CČC: biased vs unbiased attention, with the bias built from CČC, kNN, a radius graph, or the true mesh.

### 2.3 Incompatibilities and how we handle them

| Issue | Severity | Resolution |
|---|---|---|
| ParticleFormer has **no velocity input**. On DOT, with no actions, it has nothing to work from. | High | **Pseudo-actions:** the held top corners act as grippers. Verified on DOT: a *linear* map from the displacements of corner vertices 0 and 14 explains R² = 0.45–0.91 of whole-cloth motion. In the simulator, real gripper actions are available. |
| ParticleFormer is trained correspondence-free; the EKF needs node IDs. | Low | The EKF state lives on fixed nodes (as in Hu et al.), and ParticleFormer moves those same nodes. We train with MSE when IDs exist (DOT, simulation) and Chamfer+HD otherwise, and report both. |
| CČC assumes a depth map. | Medium | DOT cam001 looks at the cloth roughly front-on, so the assumption mostly holds (no layer overlap). The test that matters, folded cloth seen top-down, is done in simulation. |
| CČC drops edges on surfaces steep to the camera (pilot: recall fell to 0.44 on a tilted C06 frame). | Medium | Report it as a measured weakness; tune r and h on training data only. |
| Cloth is a 2-disk, not the 3-ball Hu et al. assume. | Low for us | The 3-ball assumption serves "closed canonical model" exploration, which we do not do. The EKF and CČC parts do not need it. |
| Hu et al.'s Q is hand-set: they give invisible nodes a *smaller* covariance (Eq. 4.11 text). | High (scientific) | **Our main contribution target:** a calibrated Q for the learned transition, using training residuals, NEES-matched scaling, and optionally a small ensemble. Our pilot already showed the plain EKF is overconfident (NEES/3 ≈ 2.1). |
| A full-attention Jacobian costs 1–2 s per frame on an RTX 4050. | Medium | Batch the Jacobian; also implement an **EnKF** (no Jacobian needed) as an alternative filter and compare. |
| Hu et al.'s registration (H6) needs SURF on textured objects; DOT cloth has no texture. | — | Out of scope. DOT's ground truth gives the visible-node observations (we simulate noise plus occlusion). Stated as a limitation. |

### 2.4 Not compatible or not needed (dropped)

- H10/H11 (canonical merge, exploration planning) and ParticleFormer's MPPI planning: different goals from ours.
- Betti numbers: we have a single disk, so topology counting tells us nothing.
- ParticleFormer's multi-material code: a single material, so the code is constant.

---

## 3. Theoretical formulation of the integrated system

**Nodes and state.** There are Q nodes (DOT: Q = 225; simulation: same grid). The state is the node positions:

  x_t ∈ R^{3Q}, with visible set V_t and hidden set H_t.

**Control** (gripper / held-corner motion):

  u_t = x^{ee}_t − x^{ee}_{t−1} ∈ R^{3G}

It is observed directly, through forward kinematics or tracking.

**Transition** (ParticleFormer, faithful form):

  x_{t+1} = x_t + f_θ(x_t, u_t; B) + w_t,   w_t ~ N(0, Q_t)

where B is the optional attention bias, B_ij = −λ·EGD_CČC(i, j).

Velocity can optionally be added to the state, ξ = [x; ẋ], as in Hu et al.'s [n; u] state. This is an ablation, because the faithful ParticleFormer has no velocity.

**Linearisation:** F_t = I + ∂f_θ/∂x, obtained by autodiff. EnKF alternative: an ensemble of 32 copies, so no Jacobian is needed.

**Observation:** z_t = Γ_t x_t + v_t, v_t ~ N(0, R), where Γ_t selects the visible nodes (Hu et al.'s observability matrix).

**Constraints:**
- Equality pseudo-measurements: ‖x_i − x_j‖ = l_ij on edges. This is inextensibility; in the pilot it was the strongest single component.
- Inequality constraints (Hu et al. Eq. 4.14): a plane (in simulation) and no self-intersection. Applied by projection, i.e. a constrained Kalman gain.

**Process noise model** (the research question):

  Q_t = σ²(K_graph ⊗ I₃) + diag(per-node learned variance)

Fit on training residuals, then scaled by a single factor so that NEES/3 ≈ 1 on training sequences. The covariance of hidden nodes grows from step to step, and must shrink honestly when they are re-observed.

**Falsifiable hypotheses:**
- **H-PF.** ParticleFormer with corner/gripper actions inside the EKF lowers hidden-node error compared with (a) Hu et al.'s WRM transition and (b) damped velocity, under the same EKF and constraints.
- **H-CČC.** A CČC geodesic attention bias lowers error compared with no bias *and* with kNN/radius bias, specifically on **folded** cloth. On unfolded cloth (DOT) we expect no difference.
- **H-CAL.** Residual-fitted and NEES-scaled Q gives NEES/3 ∈ [0.7, 1.4] and 95% coverage ≥ 0.9 on held-out data, where hand-set Q (Hu et al. style) does not.

---

## 4. Implementation plan

The code stays in `experiments/`, uses plain PyTorch, NumPy and SciPy, and runs on the RTX 4050.

| Phase | Deliverable | Data | Cost |
|---|---|---|---|
| **P1** Hu et al. baseline | `hu_ekf.py`: WRM field (Eq. 4.1) with EGD over CČC edges; EKF with state [x; u] and gripper control (Eq. 4.11–4.15); visible/hidden selection Γ; inextensibility + inequality constraints. Uses the same occlusion protocol as the pilot. | DOT C01–C10, corners 0 and 14 as grippers | ~1 day |
| **P2** Faithful ParticleFormer | Change `pf_dynamics.py`: inputs [x, m, u] with corner particles carrying u; **no velocity**; Chamfer+HD loss *and* an MSE variant; k = 5 rollout. Compare with WRM transition and damped velocity, open loop. | DOT train C01–C05 / test C06–C08, C10 | ~1 day |
| **P3** ParticleFormer in the EKF | Replace Φ with f_θ in the Hu et al. EKF; Jacobian by autodiff (batched) **and** an EnKF variant; calibrated Q. | DOT | ~1–2 days |
| **P4** Cloth simulator | `cloth_sim.py`: position-based-dynamics cloth on a 15×15 grid, with gripper pick-and-drag, table, gravity and self-collision (simple sphere particles). Renders a top-down depth map (z-buffer) to get the visible set. Scripted **folds**. Generates about 1000 episodes. | synthetic | ~1–2 days |
| **P5** CČC test | CČC, kNN, radius and true-mesh graphs: edge precision/recall and *far-edge rate across folds*; NM gap detection (Eq. 4.17) on top. Then the geodesic attention bias inside ParticleFormer. | simulation folds + DOT | ~1 day |
| **P6** Full comparison | Configurations A–E (below) on DOT and simulation; metrics as listed. Written report. | all | ~1 day |

**Configurations.** The filter always includes the inextensibility constraints unless the ablation says otherwise.
- **A.** ParticleFormer alone (open-loop rollout; visible nodes reset to observations).
- **B.** ParticleFormer + EKF.
- **C.** CČC + ParticleFormer (geodesic bias, no filter).
- **D.** CČC + ParticleFormer + EKF.
- **E1.** Hu et al. original (WRM-on-CČC transition + EKF).
- **E2.** Damped velocity + graph + inextensibility EKF (best pilot).
- **E3.** "Hold last".

**Metrics.**
- Hidden-node mean error and **directed Hausdorff on hidden nodes** (Hu et al.'s metric), both relative to grid spacing.
- Visible-node error.
- NEES/3 and 95% coverage on hidden nodes.
- Error-growth curve over occlusion duration.
- Error 1–5 frames after re-observation.
- Far-edge rate (topology).
- Runtime per frame.

**Known risks and decision points.**
- **After P2:** if ParticleFormer with corner actions cannot beat the WRM transition open-loop on DOT, then P3 on DOT is expected to fail. In that case we move the ParticleFormer question to simulation only.
- **After P5:** if the CČC bias ≤ kNN bias on folds, recommend dropping CČC (a measured negative result).
- DOT ground truth comes from the dataset authors' own reconstruction. C09 has outlier frames and is excluded. Template `.ply` files are exactly 2× the `coordinates/3d` scale.

## 5a. P1 results (`experiments/hu_ekf.py`, `results/hu_ekf.json`)

Test set: DOT C06, C07, C08, C10, 300 frames each. Same seeds, noise and occlusion as the pilot. All errors in grid spacings.

| Method | Hidden error | Hidden Hausdorff | NEES/3 | 95% coverage |
|---|---|---|---|---|
| hold (pilot) | 1.141 | – | – | – |
| CV + graph + inextensibility (pilot best) | 0.262 | – | 2.14 | 0.74 |
| **Hu faithful** (CČC-EGD, hidden Q ×0.5) | **0.247** | 0.470 | **0.96** | **0.91** |
| Hu, uniform Q | 0.247 | 0.470 | 0.57 | 0.96 |
| Hu, Euclidean distance (no topology) | 0.248 | 0.462 | 0.57 | 0.96 |
| Hu, true-mesh EGD (oracle) | 0.249 | 0.477 | 0.58 | 0.96 |
| Hu + inextensibility (σ_l = 0.05) | 0.237 | 0.443 | 8.74 | 0.22 |

Findings:
- **The Hu et al. EKF with corner "grippers" is the best and best-calibrated method so far.**
- **Topology adds nothing on unfolded DOT:** CČC, Euclidean distance and the true mesh are all within 0.002.
- **Correction:** Hu et al.'s smaller Q for hidden nodes *improves* calibration here, because uniform Q is under-confident. My earlier claim that this choice was "backwards" was wrong.
- **Inextensibility as specified is badly over-confident.** Rest lengths are measured from a noisy first frame (noise ≈ 0.14), and DOT's ground-truth edge strain has a standard deviation of ≈ 5%, yet σ_l was set to 0.05. This must be fixed in P3, e.g. σ_l ≈ 0.15 or rest-length states.
- The tuned support radius R = 5 sits at the edge of the search grid; widen the grid in P3.

## 5b. P2 results (`experiments/pf2_dynamics.py`, `results/pf2_dynamics.json`)

Open-loop prediction on DOT test windows (C06, C07, C08, C10), with corner motion as the action. Errors are per-vertex ID errors in grid spacings.

| Model | 1-step | 5-step |
|---|---|---|
| hold | 0.111 | 0.488 |
| damped velocity (0.9) | 0.062 | 0.342 |
| **linear corner model** (least squares) | 0.081 | **0.278** |
| **Hu WRM transition** | **0.048** | 0.310 |
| PF faithful (CD+HD, no velocity) | 0.127 | 0.478 |
| PF faithful (MSE, no velocity) | 0.130 | 0.436 |
| PF + velocity (MSE) | 0.071 | 0.331 |

**Decision point reached: ParticleFormer does not beat the Hu transition on DOT.**
- The faithful model, quasi-static with no velocity input, is roughly as good as "hold". DOT cloth swings, so the state needs velocity, which the paper's formulation leaves out.
- Adding velocity helps, but the model still loses to Hu WRM at 1 step (what the EKF uses) and to a linear model at 5 steps.
- Likely contributors: only 5 training sequences (≈2,400 windows, against 1,000 episodes per task in the paper); hand-held swinging instead of slow robot pushes.

Next steps:
- Per the plan, the ParticleFormer question moves to **simulation** (P4), where data is unlimited and actions are exact.
- P3 on DOT goes ahead with the Hu transition, focused on **calibration**.
- One extra cheap config: PF+velocity inside the EKF.

## 5c. P4 simulator (`experiments/cloth_sim.py`, data in `experiments/sim/`)

**Simulator:**
- Position-based-dynamics cloth on a 15×15 grid with structural, shear and bending constraints, gravity, a table with friction, and self-collision (radius 0.45).
- One gripper performs pick-place (folds) or drag; 10 Hz, 10 substeps per frame.
- Top-down pinhole camera with z-buffer visibility and robot-arm occlusion.
- Measured strain: mean ≈ 1%, 99th percentile ≈ 7%, comparable to DOT's ≈ 5% standard deviation.

**Data:**
- Train: 800 episodes (seed 1). Val: 100 (seed 2). Test: 100 (seed 3).
- Mean episode length ≈ 64 frames.
- About 17% of particles are hidden on average.
- About 90% of episodes end folded (closest far pair < 1 grid spacing).

**First CČC signal** (final frames of the 100 test episodes, *all* particles, noise 0.05):

| Graph | Edges | False cross-layer edges | Mesh recall |
|---|---|---|---|
| kNN, k = 6 | 755 | 84.7 | 0.85 |
| radius 1.6 | 981 | 166.9 | 1.00 |
| CČC r = 0.8, h = 1.0 | 986 | 187.6 | 0.99 |
| **CČC r = 0.8, h = 0.5** | 731 | **7.3** | 0.90 |

- With h smaller than the layer gap (≈ 0.9), CČC removes about 90% of the false edges kNN creates, at similar recall. The anisotropy (generous in x and y, strict in depth) is exactly what an isotropic radius cannot do when the layer gap is smaller than the grid spacing.
- **Caveat:** this used all particles. P5 must repeat it on *visible* points only, with matched-recall sweeps, and must check that the advantage holds when folds are not parallel to the image plane.

## 5d. P5 results (`experiments/p5_ccc.py`, `results/p5*.json`, `results_p5_log.txt`)

### (a) Edge quality on visible points

Simulated test set: 1312 frames, noise 0.1. Figures are false cross-layer edges (hop ≥ 3) per frame, using the best setting of each family that reaches recall ≥ 0.80.

| Camera tilt | kNN | Radius | **CČC** |
|---|---|---|---|
| 0° (top-down) | 16.0 | 14.5 | **1.9** (h = 0.5) |
| 30° | 15.8 | 13.6 | **7.9** (h = 0.7) |
| 60° | 13.0 | 14.2 | cannot reach 0.80 recall |

The advantage holds only near top-down viewing. This matches the depth-map assumption in Hu et al.

### (b) Hu et al.'s motion-based false-edge detection (Eq. 4.17) on kNN k = 6

| Variant | Setting | True edges kept | False edges kept |
|---|---|---|---|
| Node-level | a₁ = 0.3 | 73% | 31% |
| Node-level | a₁ = 0.5 | 94% | 55% |
| Edge-level | a₁ = 0.5 | 84% | 28% |

The detection helps, but trades away true edges. It needs motion. Top-down CČC is better without any motion.

### (c) Hu-style EKF from a folded start

50 test episodes that have 2 actions. Graph built from the visible points at the start. q and R tuned on validation episodes.

| Graph | Hidden error | Hidden Hausdorff | NEES/3 | 95% coverage |
|---|---|---|---|---|
| No graph (Euclidean) | 0.671 | 1.965 | 9.9 | 0.55 |
| kNN, k = 6 | 0.656 | 1.942 | 9.4 | 0.55 |
| Radius 1.45 | 0.639 | 1.932 | 9.1 | 0.56 |
| CČC, h = 1.0 | 0.645 | 1.899 | 9.3 | 0.56 |
| **CČC, h = 0.5** | **0.567** | **1.836** | **7.1** | **0.62** |

Paired per-episode comparisons:

| CČC (h = 0.5) vs | CČC better in | Wilcoxon p |
|---|---|---|
| kNN | 74% of episodes | < 1e-4 |
| Radius | 70% | 4e-4 |
| No graph | 72% | < 1e-4 |

### Verdict on CČC

**Supported, with conditions.** On folded cloth viewed roughly top-down, CČC with h below the layer gap gives:
- ≈ 8× fewer false cross-layer edges;
- ≈ 14% lower hidden-node error in the Hu EKF.

It gives no benefit on unfolded cloth (DOT) and fails under steep camera tilt.

### Caveats and next steps

- All filters are badly over-confident on folds (NEES/3 ≈ 7–10). This is the calibration problem, to be addressed in P3.
- Single noise seed. The simulation's layer gap (≈ 0.9) comes from the collision radius, so the h setting depends on it.
- The tuned R = 2 lies at the edge of the grid.

## 5e. Extra DOT data (`data_dl/`, downloaded 2026-11-26)

**Source.** DOT on GMU Dataverse, doi:10.13021/orc2020/XXLVXM, CC0. Downloaded `C11-20.zip` and `C21-30.zip`; extracted only `coordinates/3d` and `cam_info`.

**Data-quality findings across all 30 cloth sequences:**
- **Glitched ground truth** (edge strain up to about 48×): C09, C18, C19, C28, C29.
- **Exact duplicates:** C09 = C29, C16 = C30, C19 = C28.

**Clean set.** 24 sequences: C01–C08, C10–C17, C20–C27. C30 is dropped because it duplicates C16.

**Proposed split.** Keep the test set at C06, C07, C08 and C10, for comparability with P1 and P2. Train on the other 20 clean sequences (C01–C05, C11–C17, C20–C27).

## 5f. ParticleFormer on simulation (`experiments/pf_sim.py`, `results/pfsim_faith_mse.pt`)

**Training.** 23,567 windows from 800 training episodes; real gripper actions plus a grasp flag; faithful model (no velocity input) trained with MSE for 15 epochs. The velocity and CD+HD variants were stopped and not trained (to save time).

**Test results.** 2,917 windows; errors in grid units.

| Model | 1-step | 5-step | Hidden @5 | Folded @5 |
|---|---|---|---|---|
| hold | 0.142 | 0.631 | 0.608 | 0.641 |
| damped velocity (0.8) | **0.072** | 0.495 | 0.465 | 0.492 |
| Hu WRM, Euclidean | 0.076 | 0.608 | 0.657 | 0.618 |
| Hu WRM, mesh geodesic | 0.074 | 0.571 | 0.561 | 0.568 |
| **PF faithful (MSE)** | 0.083 | **0.300** | **0.309** | **0.356** |

- ParticleFormer cuts 5-step error by about 40% compared with the best baseline. At 1 step it is slightly worse.
- The Hu WRM model has no gravity, so it is weak in simulation.

## 5g. P6: combined system on folded cloth (`experiments/p6_combined.py`, protocol B)

**Setup.** 50 test episodes, starting after the first fold. q and the localisation radius were tuned on validation data.

| Configuration | Hidden error | Hidden Hausdorff | NEES/3 | 95% coverage |
|---|---|---|---|---|
| E1 Hu-WRM + KF [kNN] | 0.656 | 1.94 | 9.4 | 0.55 |
| E1 Hu-WRM + KF [CČC] | 0.567 | 1.84 | 7.1 | 0.61 |
| E2 damped + EnKF [CČC] | 1.632 | 8.65 | 33.8 | 0.35 |
| A PF alone (no filter) | 0.559 | 1.52 | – | – |
| B PF + EnKF (no topology, Euclidean localisation) | 0.596 | 1.68 | 6.6 | 0.60 |
| D kNN + PF + EnKF | 0.501 | 1.44 | 15.4 | 0.38 |
| **D CČC + PF + EnKF** | **0.438** | **1.23** | 8.7 | 0.50 |
| D+ CČC + PF + EnKF + inextensibility | 0.417 | 1.16 | 25.0 | 0.36 |

**How CČC enters the EnKF:**
- **Covariance localisation** (Gaspari–Cohn) on the CČC geodesic distance. This is where topology helps an ensemble filter.
- **Process-noise correlation** over the CČC graph.
- **Why localisation matters:** without it the EnKF diverged (hidden error 1.4) because of spurious long-range correlations.

**Findings:**
- **The full combination is the most accurate:** about 23% below the Hu et al. CČC + KF. Every ablation is worse.
- **The graph is essential.** With no topology, PF + EnKF ≤ PF alone.
- **Calibration is still the open problem.** The inextensibility constraint improves accuracy but worsens calibration.
- **The damped-velocity EnKF diverges.** Velocity computed from noisy members blows up; this is a known pitfall.
- **Protocol A** (track from a flat start) was stopped and is deferred.
- **Significance:** `p6_significance.py`, seeds 1 and 2, is running.

## 5h. Data inventory and external datasets (2026-11-26)

### In use

**DOT clean.** `experiments/data/dot_clean.npz`: 24 sequences, 14,230 frames; train 20, test 4. Real cloth with no actions and no folds.

**Own simulation.** `experiments/sim/`: 1000 episodes with folds, gripper actions and hidden-part ground truth.

### Downloaded

**Coltraro et al., IJRR 2025.** [doi:10.1177/02783649251317617](https://doi.org/10.1177/02783649251317617), zenodo 14644526, CC BY-SA 4.0. Saved in `data_dl/coltraro/`.
- **What it is:** *real* motion capture (120 Hz) of cotton and denim cloth (sizes A2, A3).
- **Scenarios:** free-hanging shake and twist; self-collisions (two- and four-corner grasps); hitting; tablecloth full lay and half lay.
- **Coverage:** only about 20–22 markers per cloth. Motion capture fills most gaps (missing 0.1–2%).
- **Use:** a small real check of folding and laying dynamics, with held corners as actions. It is too sparse for dense hidden-part evaluation.

**VR-Folding example.** `data_dl/vrfolding_example/`, 8 MB: a handful of frames from one T-shirt sample. Useful only for writing a loader. The full folding subset is 138 GB, more than the 105 GB of free disk.

### Partial VR-Folding download (byte ranges)

**How it works.** The folding archive is a 138 GB split zip with 269 parts.
- Its central directory (1.8 GB, in parts z265–z268 plus .zip) was downloaded and parsed with `experiments/vrf_index.py`. This gives the byte offset of every file (10.28 M entries) and is saved as `data_dl/vrfolding/index.pkl`.
- `experiments/vrf_fetch.py` then downloads, through HTTP Range requests, only `mesh/cloth_verts`, `grip_vertex_id` and `.zattrs` for each frame, plus the faces once per video.
- Cost is about 3 MB and about 15 s per video. Point clouds are skipped.

**Archive contents.**

| Garment | Videos | Frames per video (median) | Size |
|---|---|---|---|
| Trousers | 1540 | 49 | 47.8 GB |
| Skirt | 463 | 49 | 14.3 GB |
| T-shirt | 992 | 67 | 39.2 GB |
| Top | 892 | 41 | 22.9 GB |

Frames are stored every 5th simulation step. Frames of one video are scattered across about 35 parts, so only the range approach is practical.

**In progress.** 200 T-shirt videos → `data_dl/vrfolding/videos/*.npz`, each holding verts (T, V ≈ 4–7 k, 3), faces, grip (T, 2) with −1 meaning not gripping, and frame_ids.

**Cleanup.** The parts z01, z265–z268 and .zip (about 2.6 GB) are only needed to rebuild the index and can be deleted later.

### Considered, not downloaded

| Dataset | Status |
|---|---|
| ClothTransformer dataset (sim, ≥ 8.6 GB) | Kept as an option |
| PhysTwin (real, 8 GB) | No ground truth |
| Cloth-Splatting, AdaptiGraph (Google Drive, sim, no folds) | Not downloaded |
| Flat'n'Fold | 2 TB, available on request only |
| ClothCastBench | No release yet; worth watching |

### Conclusion

**No public real dataset has folds, actions and hidden-part ground truth.**

**Second simulator for cross-checking.** NVIDIA Newton (`pip install "newton[examples]"`): runs on Windows, has VBD cloth with self-contact, and includes a Franka cloth-folding example.

## 5i. VR-Folding results (201 T-shirt videos; `experiments/vr/`, `results/p6_vr.json`)

### Data

| Split | Garments | Frames |
|---|---|---|
| Train | 161 | 11,436 |
| Val | 20 | 1,395 |
| Test | 20 | 1,465 |

- Splits are by garment instance.
- 225 FPS particles per garment; two hands act as grippers.
- **Only 31% of particles are visible on average.** T-shirts have two layers from frame 0.
- **The closest gap between layers is about 0.16 particle spacings** (own simulation: about 0.9).

### ParticleFormer prediction (test)

| Model | 1-step | 5-step |
|---|---|---|
| hold | 0.258 | 1.057 |
| damped velocity | 0.197 | 0.980 |
| **PF** | **0.147** | **0.432** |

### Combined system (hidden-part error / 95% coverage)

| Configuration | Start | Mid |
|---|---|---|
| Hu-WRM + KF [kNN] | 2.164 / 0.54 | 2.101 / 0.50 |
| PF alone | 0.863 / – | 0.988 / – |
| PF + EnKF (no topology) | 0.852 / 0.66 | 0.966 / 0.75 |
| **kNN + PF + EnKF** | **0.712** / 0.61 | **0.824** / 0.70 |
| CČC + PF + EnKF | 0.757 / 0.64 | 0.867 / 0.73 |
| CČC + PF + EnKF + inextensibility | 0.732 / 0.66 | 0.864 / 0.59 |

kNN + PF + EnKF wins against every alternative in 90–100% of garments (Wilcoxon p ≤ 4e-5):

| vs | Error reduction |
|---|---|
| no topology | 15–16% |
| PF alone | 17% |
| Hu | 61–67% |
| CČC | 5–6% |

### Interpretation

- **PF + EnKF + a surface graph generalises** to independent, more realistic data with human folding.
- **CČC's advantage disappears when the gap between layers (≈ 0.16) is smaller than its depth tolerance** (h = 0.5) and close to the depth noise (0.1). kNN is then better. The CČC benefit is conditional on layer separation ≳ h > noise.
- **Untested so far:** tuning h for VR, e.g. h = 0.2–0.3.
- **Calibration is better than in our own simulation** (coverage 0.6–0.75) but still well below 0.95.

## 5j. Fair CČC retune on VR-Folding (`experiments/vrf_ccc_tune.py`, `results/vr_ccc_tune.json`)

**Setup.** Tuned on 20 validation garments:
- CČC: r ∈ {0.6, 0.8, 1.0}, h ∈ {0.15, 0.25, 0.35, 0.5}
- kNN: k ∈ {4, 6, 8}

Each method's best setting was then evaluated once on the 20 test garments.

**Results.** Hidden error is in grid spacings; p is the paired Wilcoxon test.

| Protocol | Best CČC | Best kNN | CČC better in | p |
|---|---|---|---|---|
| start | r = 1.0, h = 0.5: **0.732** | k = 8: **0.709** | 5% of garments | 4e-6 |
| mid | r = 1.0, h = 0.5: **0.849** | k = 8: **0.819** | 15% of garments | 6e-5 |

**Findings:**
- **Even when tuned fairly, CČC loses to kNN by 3–4% on VR T-shirts.**
- **A smaller h makes CČC worse** (h = 0.15 is the worst setting). When layer gaps are about 0.16 and close to the noise level, CČC cannot separate the layers, and dropping true edges costs more than removing false ones.

**Verdict.** CČC is beneficial only when the layer gap is clearly larger than the depth noise (own simulation: gap ≈ 0.9). For thin, closely stacked garment layers, use kNN.

## 5k. Real cloth (DOT) with 20 training sequences (`experiments/dot_combined.py`, `results/dot20_*.json`)

### Open-loop prediction (test)

| Model | 1-step | 5-step |
|---|---|---|
| Hu WRM | **0.048** | 0.310 |
| damped velocity | 0.062 | 0.342 |
| linear corner model | 0.081 | **0.293** |
| PF faithful | 0.118 | 0.408 |
| PF + velocity | 0.066 | 0.300 |

- More data helped: 5 → 20 sequences improved PF + velocity from 0.331 to 0.300 at 5 steps.
- PF still does not clearly beat the simple models on DOT.

### Combined system

Protocol and observations are identical to P1. Values are hidden error / 95% coverage.

| Configuration | Hidden error / 95% coverage |
|---|---|
| **Hu faithful + KF (P1)** | **0.247** / 0.91 |
| Hu + inextensibility (P1) | 0.237 / 0.22 |
| PF alone | 0.827 / – |
| PF + EnKF (no topology) | 0.693 / 0.42 |
| kNN + PF + EnKF | 0.469 / 0.54 |
| CČC + PF + EnKF | 0.456 / 0.54 |
| CČC + PF + EnKF + inextensibility | 0.362 / 0.24 |

### Findings

- **The ranking of components holds:** filter > none, graph > none, inextensibility helps.
- **On hanging cloth without real actions, the Hu WRM corner-interpolation model is better.** DOT motion is almost exactly corner-driven, so the Hu model fits it well.
- The PF + velocity model inside the EnKF likely suffers from velocity computed on noisy members, the same failure as the damped EnKF.

### Scope statement

| Dataset | Result |
|---|---|
| Own simulation | Our system is +24% better than the prior method |
| VR-Folding | Our system is +61–67% better |
| DOT (no folds, no actions) | The prior method is better |

## 5l. Calibration (`experiments/calibrate.py`, `results/calibration.json`)

**Method.** Post-hoc covariance scaling, fitted on validation data and evaluated on test, in two forms:
- one global factor;
- one factor per bin of occlusion duration τ.

**95% coverage on test:**

| Setting | Before | After (global) | After (τ-bins) | Factor |
|---|---|---|---|---|
| SIM CČC + PF + EnKF | 0.52 | **0.96** | 0.96 | 16.8 |
| SIM kNN + PF + EnKF | 0.42 | **0.95** | 0.95 | 23.5 |
| VR-start kNN | 0.60 | **0.95** | 0.95 | 10.5 |
| VR-start CČC | 0.64 | **0.95** | 0.95 | 9.5 |
| VR-mid kNN | 0.70 | **0.95** | 0.95 | 5.1 |
| VR-mid CČC | 0.74 | **0.95** | 0.94 | 4.3 |
| DOT CČC + PF + EnKF + inextensibility | 0.24 | 0.69 ✗ | 0.68 ✗ | 6.6 |

**Findings:**
- **The 95% level is matched on held-out test data in SIM and VR.**
- **Lower levels over-cover**, e.g. 50% → about 0.8. The errors are heavy-tailed, so a single variance scale cannot match every level.
- **Cost:** the median predicted standard deviation grows about 2–4×.
- **τ-bins help a little on VR** (calibration error 0.117 → 0.101) and not at all on SIM.
- **On VR the fitted factor decreases with τ.** The filter's covariance grows too fast for long occlusions and too slowly for short ones.
- **DOT failed.** The validation sequences (C25–C27) were part of PF's training data, so the errors there were optimistic and the factor came out too small. Calibration needs validation data the dynamics model has not seen. Fix: hold out 2–3 training sequences entirely.

**Next.** Quantile (non-parametric) recalibration (Kuleshov et al., ICML 2018) to match all levels, and a proper DOT held-out split.

**Update — both done.** Results: `results_calibration2_log.txt`. Raw arrays are cached in `results/calib_cache/`.
- **Quantile recalibration** gives near-exact coverage at all levels:
  - VR: calibration error 0.003–0.008, down from 0.16–0.30;
  - SIM: 0.035–0.040, down from 0.36–0.45.
- **DOT with held-out calibration sequences** (C25–C27 excluded from PF training via `dot_combined.py train17`, giving `pfdot17_vel.pt`) still fails: 95% → 0.74. The likely cause is distribution shift between sequences plus the collapsed covariance of the inextensibility variant.

## 5. Already done (pilot, `experiments/`)

- `pilot_filter.py`: constant-velocity / graph / inextensibility KF and EKF under synthetic patch occlusion. Inextensibility gives a 4× lower hidden error; the filter is over-confident.
- `pf_dynamics.py` (velocity-based, **not faithful**): barely beats damped velocity, because there was no action input. This motivates P2's corner-action design.
- `ccc.py`: CČC ≈ radius graph on DOT; no folds in DOT. This motivates P4.
- `pf_ekf.py`: EKF with an autodiff Jacobian of the learned model. It works but takes 1–2 s/frame. It will be reused in P3.

## 6. Phase 1: calibration (F3) on the harness (27 Nov 2026)

**Files:** `studies/phase1_calibration.py`, `perception/calibration.py`, `studies/results/phase1.json`, logs `studies/phase1_*log.txt`.

**Setup:**
- Runs use common random numbers (CRN) and the enlarged test sets:
  - simulator `test_big`: 400 episodes, 217 usable folded starts;
  - VR `test_all`: 208 garment-videos, garments disjoint from train/val;
  - DOT `test`: 4 sequences, full length, model `pfdot17_vel`, calibration split C25–C27.
- New in the filters: logging of re-observation innovations, i.e. the prior prediction versus the observation when a hidden particle reappears. This is the only label available online without ground truth.

**Online ACI (adaptive conformal inference):**
- Updates a per-level covariance scale from re-observation misses.
- γ is tuned on the calibration split only.
- Ground truth is used only for scoring.

### 95% coverage of hidden ground truth (calibration error = mean |coverage − nominal| over 50/68/90/95/99%)

| Setting | Raw | Offline quantile (needs GT) | **Online ACI (no GT)** | ACI warm-start | ACI-τ |
|---|---|---|---|---|---|
| SIM kNN | .44 (err .431) | .96 (.030) | **.94 (.021)** | .94 (.020) | .94 (.026) |
| SIM CČC | .53 (.350) | .96 (.020) | **.96 (.035)** | .96 (.038) | .95 (.036) |
| VR-start kNN | .60 (.295) | .95 (.004) | **.95 (.008)** | .96 (.010) | .96 (.019) |
| VR-start CČC | .64 (.249) | .94 (.004) | **.96 (.017)** | .96 (.019) | .96 (.019) |
| VR-mid kNN | .69 (.208) | .95 (.004) | .94 (.032) | .94 (.031) | **.94 (.009)** |
| VR-mid CČC | .74 (.158) | .95 (.004) | .94 (.017) | .95 (.015) | **.95 (.006)** |
| DOT kNN | .56 (.332) | .70 (.208) | .68 (.221) | .77 (.141) | .63 (.274) |
| DOT CČC + inextensibility | .21 (.641) | .72 (.186) | .43 (.481) | .80 (.126) | .31 (.568) |
| DOT Hu KF | .86 (.096) | .91 (.055) | .88 (.067) | .91 (.055) | .87 (.084) |

### Findings

**SIM and VR: H1 holds there.**
- Online ACI driven only by re-observations reaches 94–96% coverage at 95%, with calibration error 0.006–0.035.
- That is comparable to the offline method that needs ground truth.
- It converges from a cold start: rolling 95% coverage goes from 0.26–0.36 at the start of the stream to ≈ 1.00.
- **Bias check passed:** particles that never reappear are covered as well as (or better than) re-observed ones (e.g. VR-start kNN 0.96 vs 0.93).

**DOT: H1 rejected.** The best is warm-started ACI at 0.77–0.80 (target 0.95 ± 0.03). Diagnosis from the logs:
1. **Label starvation.** About 4 re-observation frames per sequence, about 20 updates in total, against thousands in SIM and VR.
2. **Non-stationary drift.** Rolling coverage falls towards the END of every DOT sequence for every method, including Hu: 0.99 → 0.11–0.31. Filter error grows faster than its covariance over long hanging-cloth sequences. This is a model or process-noise problem (F4), not a calibration problem.

**γ choice.** The tuned γ was often 0.2 (the edge of the grid). It should be widened in the next calibration run.

### New CRN baseline accuracy (hidden error) for Phase 2

| Dataset | kNN + PF + EnKF | CČC + PF + EnKF |
|---|---|---|
| SIM test_big | 0.504 | **0.466** |
| VR-start test_all | **0.742** | 0.790 |
| VR-mid test_all | **0.781** | 0.830 |

**Decision.**
- Adopt **online ACI (aci_tau on VR-mid, aci otherwise) as the default calibrator** for SIM and VR.
- On DOT, report it as "not calibrated".
- Prioritise F4 (heteroscedastic process noise) in Phase 2 to address the drift.

## 7. Phase 2: measurement and uncertainty features (complete, 27–28 Nov 2026)

**Files:** `perception/filters/enkf.py`, `perception/camera.py`, `perception/data/depth.py`, `studies/phase2_tune.py` (results: `studies/results/phase2_tune.json`, logs `studies/phase2_tune_log*.txt`), `studies/phase2_screen.py`.

### Features implemented (switches on the winner; all off reproduces the reference exactly)

| Factor | Feature |
|---|---|
| F1 | Free space. **depth**: hidden particle behind the observed surface at its pixel. **silhouette**: hidden particle cannot lie over empty background, so it is moved sideways to the nearest cloth pixel. **both**. |
| F2 | Depth-order cut: localisation between a hidden particle and the visible particle covering it is set to 0 |
| F4 | Heteroscedastic process noise, growing with geodesic distance to the nearest visible particle |
| F5 | Robust adaptive inflation of the observed components |
| F10 | Auto graph: chosen per dataset on validation (sim: CČC, VR: kNN) |
| F12 | Inextensibility (existing) |

### Key diagnostic (simulator, validation)

- **81% of the hidden-particle squared error is lateral (xy); only 19% is in depth.**
- The first F1 implementation used only the sparse visible TRACKED points as the "camera" (a holed silhouette; on VR, 94% of hidden estimates fell in holes). That is unrealistic.
- It was replaced by a **dense depth camera**: the full visible cloth surface, rendered from the true mesh (full VR garment meshes), with per-pixel noise 0.1 and noise identical across configurations.
- **Truth checks:** the rules hold for 100% of true hidden particles (behind the surface 99.9–100%; over empty background 0.0%). Any gain is therefore legitimate.

### Validation tuning (hidden error; baseline sim 0.484, VR-mid 0.850)

| Setting | Sim | VR-mid | Verdict |
|---|---|---|---|
| F1 sparse depth push (best) | 0.492 | 0.860 | worse |
| F1 dense depth, m = 0.6 | 0.533 | 0.861 | worse (+10% / +1%) |
| **F1 dense silhouette** | **0.468 (−3.4%)** | **0.824 (−3.0%)** | **selected** |
| F1 dense both, m = 0.6 | 0.527 | 0.837 | worse on sim |
| F4 b = 0.5 | 0.491 | 0.833 | accuracy ≈ neutral; **raw 95% coverage 49% → 56% / 67% → 82%**; selected |
| F5 cap = 2 | 0.492 | 0.866 | slightly worse; kept to test for interactions |

**Conclusion so far.** "Occlusion is information" works in its **silhouette** form: it corrects lateral error. The depth-push form hurts, because it corrects the wrong direction.

### Screening (running)

- 2^(6−1) resolution-VI design (F2 nested in F1): 32 configurations × {sim test_big, VR-start test_all, VR-mid test_all} = 96 runs.
- Measured cost: ≈ 1.9 s per simulator episode, ≈ 20–35 min per configuration, **≈ 12–14 h in total**.
- Resumable at episode level: `python -I studies/phase2_screen.py run | status | analyze`.

**Screening progress at pause (27 Nov):** 6/96 runs complete, 2 of 32 design rows. Resume with `python -I studies/phase2_screen.py run`.

| Row | Sim | VR-start | VR-mid | Raw 95% coverage (sim / start / mid) |
|---|---|---|---|---|
| All off (baseline) | 0.5037 | 0.7416 | 0.7811 | 0.39 / 0.59 / 0.69 |
| F10 + F12 (auto graph + inextensibility) | 0.4278 (−15%) | 0.6994 (−5.7%) | 0.8129 (+4.1%) | 0.36 / 0.23 / 0.30 |

On VR, F10 = kNN, the same graph as the baseline, so the VR difference is due to F12 alone. These are single rows; no causal attribution is possible until the design is complete.

**Screening progress at second pause (27 Nov):** 24/96 runs complete, 8 of 32 design rows. All of them are rows with F1 = off.

Cells give the MEDIAN per-episode hidden error, the change vs baseline (median, same episodes) and the raw 95% coverage.

| Features on | Sim | VR-start | VR-mid |
|---|---|---|---|
| baseline | 0.461 / – / 39% | 0.714 / – / 59% | 0.741 / – / 69% |
| F10 + F12 | 0.380 / −17.7% / 36% | 0.680 / −4.7% / 23% | 0.771 / +3.9% / 30% |
| F5 + F12 | 0.604 / +30.9% / 18% | 0.687 / −3.7% / 23% | 0.782 / +5.5% / 30% |
| F5 + F10 | 0.409 / −11.2% / 49% | 0.738 / +3.4% / 57% | 0.752 / +1.4% / 68% |
| F4 + F12 | 0.650 / +41.0% / 22% | 0.681 / −4.6% / 28% | 0.797 / +7.6% / 37% |
| **F4 + F10** | 0.420 / −8.8% / **57%** | 0.699 / −2.0% / **71%** | 0.726 / −2.1% / **83%** |
| F4 + F5 | 0.446 / −3.4% / 43% (one diverged episode, mean 2.315) | 0.722 / +1.2% / 70% | 0.733 / −1.1% / 82% |
| **F4 + F5 + F10 + F12** | **0.368 / −20.1%** / 41% | 0.681 / −4.6% / 28% | 0.801 / +8.1% / 37% |

### Hints at the time (superseded by the final results in section 7a)

- F12 helps on the sim only together with F10 (CČC); with kNN it gives +31% to +41%.
- F12 helps VR-start but hurts VR-mid, and always lowers coverage.
- F4 + F10 is the only row that is better on all three sets, and the most honest.
- F4 × F5 can diverge (one episode reached an error of 395). **Report medians and divergence counts in the final analysis.**

## 7a. Phase 2 final results (28 Nov 2026)

**Files:** `studies/phase2_screen.py analyze` → `studies/phase2_analysis.txt`, `studies/results/phase2_screen.json`; exact default `studies/phase2_trio.py` → `studies/results/phase2_trio.json`, `studies/phase2_trio_log.txt`; animation `studies/visualize_shirts.py` → `media/shirts_F1_F10.gif`.

All 96 runs complete (26,112 episodes). Metric: **median** per-episode hidden error (a few diverged episodes reach errors in the thousands, so means are meaningless for those rows). Raw 95% coverage = filter's own uncertainty; ACI = after Phase 1 online self-calibration (no ground truth).

**Fixes made during the run:**
- In `metrics.frame` and `calibration._nees`, a diverged filter can produce a singular covariance, which crashed NEES. The code now falls back to a pseudo-inverse in that case only, so healthy episodes are bit-identical.
- `cell_rows` aggregates by median over runs, so the effect sizes are robust to divergence. The Wilcoxon tests are rank-based and unaffected.

### All 32 configurations (median hidden error / change vs baseline / raw 95% coverage)

| # | Features on | Sim | VR-start | VR-mid |
|---|---|---|---|---|
| 1 | baseline | 0.461 / – / 39% | 0.714 / – / 59% | 0.741 / – / 69% |
| 2 | F10+F12 | 0.380 / −17.7% / 36% | 0.680 / −4.7% / 23% | 0.771 / +3.9% / 30% |
| 3 | F5+F12 | 0.604 / +30.9% / 18% | 0.687 / −3.7% / 23% | 0.782 / +5.5% / 30% |
| 4 | F5+F10 | 0.409 / −11.2% / 49% | 0.738 / +3.4% / 57% | 0.752 / +1.4% / 68% |
| 5 | F4+F12 | 0.650 / +41.0% / 22% | 0.681 / −4.6% / 28% | 0.797 / +7.6% / 37% |
| 6 | F4+F10 | 0.420 / −8.8% / 57% | 0.699 / −2.0% / 71% | 0.726 / −2.1% / 83% |
| 7 | F4+F5 | 0.446 / −3.4% / 43% (1 div) | 0.722 / +1.2% / 70% | 0.733 / −1.1% / 82% |
| 8 | F4+F5+F10+F12 | 0.368 / −20.1% / 41% | 0.681 / −4.6% / 28% | 0.801 / +8.1% / 37% |
| 9 | F12 | 0.640 / +38.8% / 19% | 0.680 / −4.7% / 23% | 0.771 / +3.9% / 30% |
| 10 | F10 | 0.413 / −10.4% / 50% | 0.714 / 0.0% / 59% | 0.741 / 0.0% / 69% |
| 11 | F5 | 0.444 / −3.8% / 38% | 0.738 / +3.4% / 57% | 0.752 / +1.4% / 68% |
| 12 | F5+F10+F12 | 0.373 / −19.2% / 35% | 0.687 / −3.7% / 23% | 0.782 / +5.5% / 30% |
| 13 | F4 | 0.477 / +3.5% / 44% | 0.699 / −2.0% / 71% | 0.726 / −2.1% / 83% |
| 14 | F4+F10+F12 | 0.383 / −17.0% / 42% (1 div) | 0.681 / −4.6% / 28% | 0.797 / +7.6% / 37% |
| 15 | F4+F5+F12 | 0.608 / +31.8% / 21% | 0.681 / −4.6% / 28% | 0.801 / +8.1% / 37% |
| 16 | F4+F5+F10 | 0.420 / −8.9% / 55% | 0.722 / +1.2% / 70% | 0.733 / −1.1% / 82% |
| 17 | F1+F12 | 0.608 / +31.8% / 20% | 0.669 / −6.3% / 23% | 0.769 / +3.7% / 30% |
| 18 | F1+F10 | 0.391 / −15.2% / 51% | 0.703 / −1.5% / 58% | 0.729 / −1.6% / 69% |
| 19 | F1+F5 | 0.433 / −6.0% / 39% (1 div) | 0.728 / +2.0% / 56% | 0.743 / +0.3% / 68% |
| 20 | F1+F5+F10+F12 | 0.359 / −22.1% / 35% | 0.672 / −5.9% / 23% | 0.765 / +3.2% / 30% |
| 21 | F1+F4 | 0.462 / +0.1% / 45% | 0.690 / −3.3% / 70% | 0.714 / −3.7% / 82% |
| 22 | F1+F4+F10+F12 | 0.360 / −21.9% / 43% | 0.669 / −6.2% / 28% | 0.783 / +5.7% / 37% |
| 23 | F1+F4+F5+F12 | 0.592 / +28.4% / 23% | 0.665 / −6.9% / 28% | 0.788 / +6.4% / 37% |
| 24 | F1+F4+F5+F10 | 0.409 / −11.4% / 56% | 0.707 / −0.9% / 69% | 0.723 / −2.5% / 82% |
| 25 | F1+F2 | 0.452 / −2.1% / 42% | 0.704 / −1.3% / 58% | 0.734 / −1.0% / 69% |
| 26 | F1+F2+F10+F12 | 0.364 / −21.1% / 37% | 0.669 / −6.2% / 23% | 0.775 / +4.5% / 30% |
| 27 | F1+F2+F5+F12 | 0.585 / +26.9% / 21% | 0.672 / −5.8% / 23% | 0.775 / +4.5% / 30% |
| 28 | F1+F2+F5+F10 | 0.402 / −12.7% / 50% | 0.727 / +1.9% / 56% | 0.748 / +0.9% / 68% |
| 29 | F1+F2+F4+F12 | 0.609 / +32.0% / 25% | 0.669 / −6.2% / 28% | 0.787 / +6.1% / 37% |
| 30 | F1+F2+F4+F10 | 0.403 / −12.7% / 60% | 0.691 / −3.2% / 70% | 0.719 / −3.0% / 82% |
| 31 | F1+F2+F4+F5 | 0.437 / −5.2% / 46% | 0.710 / −0.6% / 69% | 0.727 / −1.9% / 82% |
| 32 | all on | 0.357 / −22.5% / 43% (**3 div**, mean 9472) | 0.667 / −6.5% / 28% | 0.790 / +6.5% / 37% |
| — | **Trio F1+F4+F10 (follow-up run)** | **0.402 / −12.9% / 58%** | **0.690 / −3.3% / 70%** | **0.714 / −3.7% / 82%** |

On VR, F10 selects kNN (same as baseline), so pairs differing only in F10 are identical there.

### Main effects (median over the 16 vs 16 design runs per episode; Holm-corrected Wilcoxon)

| Feature | Sim | VR-start | VR-mid | Decision |
|---|---|---|---|---|
| F1 silhouette | −2.9% (win 84%) * | −2.1% (87%) * | −1.7% (84%) * | **keep**: helped in every paired comparison |
| F10 auto graph | −23.2% (86%) * | 0 | 0 | **keep** |
| F4 uncertainty growth | +1.3% * | −1.2% * | +0.5% (n.s.) | **keep** for honesty |
| F12 can't-stretch | +11.2% * (but S+ with F10) | −6.5% * | +5.8% * | **situational** (simple folds, with F10 only) |
| F5 robust inflation | −1.0% * | +1.9% * | +1.0% * | **drop** (also causes divergence) |
| F2 layer order | +0.7% * | +0.2% * | +0.4% * | **drop**: corrects depth, but the error is lateral |

\* = significant after Holm.

**Key interactions:**
- **F10 × F12 synergy on sim (p = 1e-31):** cells none / F10 / F12 / both = 0.496 / 0.467 / 0.661 / **0.417**.
- **F4 × F12 antagonistic on VR-mid:** 0.785 / 0.766 / 0.807 / 0.834.
- **F4 × F10 small synergy on sim.**
- All divergences (7 episodes in total) occurred in configs with F4 and/or F5. Row 32 had 3.

### Calibrated honesty (ACI 95% coverage, target 0.95)

| Group | Sim | VR-start | VR-mid |
|---|---|---|---|
| Configs without F12 | 0.92–0.96 | 0.94–0.97 | 0.93–0.96 |
| F12 with F10 (#20/#22) | 0.91–0.93 | 0.84–0.89 | 0.77–0.82 |
| F12 without F10 | 0.85–0.87 | 0.84–0.89 | 0.77–0.83 |
| **Trio** | **0.96** | **0.96** | **0.96** |

### Decision: presets

| Preset | Features | Sim | VR-start | VR-mid | ACI cov95 | Cost (sim) |
|---|---|---|---|---|---|---|
| **default** (unknown or crumpled cloth) | **F1 silhouette + F4 + F10** | −12.9% | −3.3% | −3.7% | 0.96 everywhere | 3.3 s/ep (baseline 2.7) |
| **simple folds** | default + F12 (= #22) | −21.9% | −6.2% | +5.7% ✗ | 0.93 sim only | 4.6 s/ep |

Selection between presets must use observable cues only (hidden fraction, layer count from depth, hand contact). F2 and F5 are dropped.

### Honest assessment

- **Large win** on simulated folding (−13% default, −22% simple-fold preset).
- **Calibrated uncertainty** is about 95% everywhere for the default.
- **On real-motion multi-layer shirts the gains are small** (−3 to −4%): the remaining error is wrong-layer and wrong-spot *inside* the silhouette, which no Phase 2 feature addresses.

### Carried into Phase 3

1. Physics dynamics for the wrong-layer error.
2. Can't-stretch on true (flat-time / motion-validated) connections only.
3. A divergence safety cap for F4.
4. Per-moment switching of F12.

## 8. Phase 3: physics dynamics (F6, F7) (complete, 28–29 Nov 2026)

Scripts: `studies/phase3_pilot.py` (pilot, 60-episode subsets), `studies/phase3_final.py` (full test sets),
`studies/phase3_learning_curve.py`. Results: `studies/results/phase3_final.json`, `studies/results/phase3_learning_curve.json`,
logs `studies/phase3_*_log.txt`.

### What was added

- **F6 physics backbone** (`perception/filters/pbd.py`): batched GPU position-based dynamics. It holds a full-cloth latent state, so the untracked particles are simulated as well. Each member gets the same treatment:
  - collisions and the table;
  - the grasp offset;
  - strain limiting and a speed limit;
  - a non-finite guard.

  Runtime is 21 ms per frame for 48 members (CUDA graph).
- **Hybrid** (`HybridTransition`): ParticleFormer predicts the motion, physics corrects the prediction for consistency (no stretching, gravity, no passing through), and the two are blended 60/40 (alpha 0.6). Physics acts as a referee on the learned model; it does not replace it.
- **Reachability safety cap** (`reach_guard`): a hidden particle must lie within 1.3 × the cloth surface distance + 1.5 of its nearest visible observation. It was validated against ground truth (0.000–0.007% violations). The cap removes the rare chaotic blow-ups (errors up to 1e18) and leaves healthy episodes unchanged.
- **F7 material estimation** (`param_aug`): each member carries its own stiffness, damping and gravity values. Members are scored on re-observation events, using camera data only, never ground truth. Every 5 frames the worst quarter copies the best quarter, with a small jitter.

### Final results (full test sets, paired by episode, median hidden error)

| # | Run | Episodes | Reference | New | Change | Wins | p (Wilcoxon) | ACI cov95 | Blow-ups |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Sim, hybrid | 217 | 0.402 (Phase 2 default) | 0.231 | **−42.5%** | 100% | 2e-37 | 0.97 | 0 |
| 2 | VR flat start, hybrid | 208 | 0.690 (Phase 2 default) | 0.644 | **−6.7%** | 88% | 2e-30 | 0.96 | 0 |
| 3 | VR half-folded, hybrid | 208 | 0.714 (Phase 2 default) | 0.686 | **−4.0%** | 87% | 4e-29 | 0.96 | 0 |
| 4 | DOT, hybrid | 4 seq | 0.376 (learned base) | 0.283 | **−24.8%** | 3/4 | – | 0.66 | 0 |
| 5 | Sim, physics + F7 | 217 | 0.402 (Phase 2 default) | 0.130 | −67.7%\* | 99% | 9e-35 | 0.97 | 0 |
| 6 | DOT, physics + F7 | 4 seq | 0.376 (learned base) | 0.278 | −26.0% | 2/4 | – | 0.61 | 0 |

\*In the simulator the physics model is the data generator, so this is the upper bound of perfectly matched physics. It is not a real-world claim.
On sim, F7 adds nothing over calibrated physics (51% wins against the pilot's physics-only run on the 61 shared episodes): there is nothing to estimate when the physics is already exact.

On DOT (real cloth), F7 lowers the physics mean from 0.317 to 0.300, against 0.297 for Hu et al. All 4 sequences improved in the F7 check. DOT calibration stays poor for every option (0.61–0.67), a known DOT issue from Phase 1.

### Pilot findings that set the finalists (60-episode subsets)

- **Physics alone** wins only where it matches the cloth. On VR it is +66% / +76% worse, because the real garment physics is unknown.
- **The hybrid** wins everywhere: alpha 0.6 and 1.0 are similar, and 0.6 is better calibrated on VR.
- **Can't-stretch (F12) on top of physics** is redundant and hurts honesty (VR ACI cov95 0.79–0.87). It is dropped when physics is on.
- **F7 with the hybrid on VR** won only 40% of episodes, so it was dropped. **F7 with physics alone on VR** gave −4 to −5% (90% wins), but physics alone is still worse than the hybrid there.

### Learning curve: does more training data help ParticleFormer? (VR T-shirts, nested subsets, same recipe)

| Training garments | Open-loop error, 5-step (test) | In filter, VR flat start | In filter, VR half-folded |
|---|---|---|---|
| 40 | 0.488 | 0.755 | 0.824 |
| 80 | 0.448 | 0.676 | 0.744 |
| 161 | 0.417 | 0.667 (−1.4% vs 80, p=6e-4) | 0.731 (−1.7%, p=0.12) |

- On its own, the model keeps improving by about 7% per doubling of the data.
- Inside the filter the gain flattens after about 80 garments, because the observations correct most model error.
- More data would help only a little (an estimated ~3% for 4× the data). Physics (rows 2–3) gives more.

### Decision: presets after Phase 3

| Situation | Preset |
|---|---|
| Default (unknown cloth, real motion) | Phase 2 default + **hybrid (alpha 0.6)** + reach cap |
| Cloth whose physics can be calibrated (known material, real or simulated) | Phase 2 default + **physics + F7** + reach cap |
| Simple folds without physics (compute-limited) | Phase 2 simple-fold preset (+ can't-stretch) |

### Honest assessment

- **Every dataset improved over Phase 2**, with zero blow-ups across 637 full-set episodes and calibration kept at 0.96–0.97 on sim and VR.
- **Real multi-layer shirts gain 4–7%.** That is a solid and very consistent gain (87–88% wins), but most of the error remains, so hidden-layer ambiguity is still the bottleneck.
- **Cost:** the hybrid is 2–4× slower than learned-only (4–22 s per episode).

### Carried forward

1. Phase 4 perception (F9) on top of the hybrid default.
2. DOT calibration.
3. F7 for the hybrid. It needs a scoring signal that separates the learned error from the physics error.

## 9. Phase 4: honest perception without oracle labels (F9) (complete, 29 Nov 2026)

Plan and step-by-step findings: `PHASE4_PLAN.md` (§13 pre-flight, §14 L1). Scripts: `studies/phase4_preflight.py`,
`phase4_tune_l1.py`, `phase4_tune_depth.py`, `phase4_tune_tracks.py`, `phase4_pilot.py`, `phase4_final.py`,
`phase4_safety_check.py`; results under `studies/results/phase4_*.json`; tables `studies/phase4_pilot_table.txt`,
`studies/phase4_final_table.txt`.

### What changed

Until Phase 3 the camera told the filter which particle is which, and which are visible. Phase 4 removes that shortcut.

- **Renderer** (`perception/render.py`): batched GPU depth rendering of every member's full cloth, 4 ms (sim) / 11 ms (VR) for 48 members. The filter uses it to predict its own visibility.
- **Observation models** (`perception/filters/observe.py`, switch `obs_model`):
  - L1 `assoc`: unlabelled points, matched with non-rigid ICP alignment and gated one-to-one assignment.
  - L2 / L3 `depth`: depth image only, or plus sparse anchors.
  - **`tracks`**: a realistic point tracker. Tracks are labelled while a point stays in view and lost when it is covered. On reappearance a point is re-identified by appearance with probability `reid`; otherwise it is matched geometrically (clear-cut matches only).
- **Safety net** (`reach_observed`): the reach cap also covers observed particles (within 1.5 of their observation), and members with non-finite or absurd coordinates are replaced by healthy ones. A singular-solve fallback is always on and only reached by diverged members.
- **Oracle path unchanged:** 122/122 stored run IDs; oracle re-runs reproduce stored results with 0.0 difference.

### Pilot (60-episode subsets; median hidden error, × labelled oracle, ACI cov95)

| # | Setup | Sim | VR flat start | VR half-folded |
|---|---|---|---|---|
| — | Oracle (labels) | 0.231 / – / 0.96 | 0.634 / – / 0.96 | 0.713 / – / 0.95 |
| 1 | L1 unlabelled points | 0.521 / 2.26× / 0.75 | 0.789 / 1.24× / 0.78 | 0.849 / 1.19× / 0.79 |
| 2 | L2 depth only | 1.067 / 4.62× / 0.32 | 1.110 / 1.75× / 0.46 | 1.259 / 1.77× / 0.56 |
| 3 | L3 depth + 5% anchors | 0.778 / 3.37× / 0.91 | 1.053 / 1.66× / 0.83 | 1.200 / 1.68× / 0.80 |
| 4 | Tracks, geometry only | 0.393 / 1.70× / 0.82 | 0.871 / 1.37× / 0.84 | 0.940 / 1.32× / 0.84 |
| 5 | **Tracks + 80% re-ID** | **0.294 / 1.27× / 0.95** | **0.684 / 1.08× / 0.95** | **0.789 / 1.11× / 0.94** |
| 6 | Tracks + 50% re-ID | 0.305 / 1.32× / 0.94 | 0.730 / 1.15× / 0.93 | 0.818 / 1.15× / 0.91 |
| 7 | #5, perfect tracker | 0.234 / 1.01× / 0.95 | 0.650 / 1.02× / 0.94 | 0.733 / 1.03× / 0.92 |
| 8 | #5, silhouette off | 0.299 / 1.30× / 0.96 | 0.694 / 1.09× / 0.95 | 0.789 / 1.11× / 0.94 |
| 9 | #5, learned backbone (no physics) | 0.502 / 2.17× / 0.94 | 0.763 / 1.20× / 0.95 | 0.850 / 1.19× / 0.94 |

DOT (4 sequences, no depth image): oracle 0.283; L1 0.292 (1.03×, cov95 0.81); tracks + 80% re-ID 0.354 (1.25×, cov95 0.66). DOT's occlusions are synthetic patches without layers, so the tracker's extra noise costs more than it gains there.

### Finalists (full test sets)

| # | Run | Episodes | Oracle | Without labels | × oracle | ACI cov95 | Blow-ups |
|---|---|---|---|---|---|---|---|
| 1 | Sim, tracks + 80% re-ID | 217 | 0.231 | **0.274** | **1.19×** | 0.96 | 0 |
| 2 | Sim, tracks + 50% re-ID | 217 | 0.231 | 0.289 | 1.25× | 0.94 | 1 |
| 3 | VR flat start, 80% | 208 | 0.644 | **0.693** | **1.08×** | 0.95 | 0 |
| 4 | VR flat start, 50% | 208 | 0.644 | 0.733 | 1.14× | 0.93 | 0 |
| 5 | VR half-folded, 80% | 208 | 0.686 | **0.746** | **1.09×** | 0.94 | 1 |
| 6 | VR half-folded, 50% | 208 | 0.686 | 0.781 | 1.14× | 0.92 | 0 |

**Honesty split** (cov95: all hidden / reappearing later / never reappearing):

| Dataset | Oracle | Tracks + 80% re-ID |
|---|---|---|
| Sim | 0.97 / 0.95 / 0.99 | 0.96 / 0.94 / 0.97 |
| VR flat start | 0.96 / 0.94 / 0.97 | 0.95 / 0.93 / 0.96 |
| VR half-folded | 0.96 / 0.94 / 0.96 | 0.94 / 0.92 / 0.95 |
| DOT | 0.66 / 0.66 / – | 0.66 / 0.66 / 0.21 |

Points that are never re-seen are covered honestly on sim and VR. Reappearing points are mildly overconfident (0.92–0.94; 0.89 with 50% re-ID). This is consistent with the gating bias identified by the research, since geometric re-matches can never label a large error.

**Safety-net check** (tracks + 80% on pilot subsets, safety net on vs off):

| Dataset | Median change | Healthy episodes changed > 5% | Blow-up episode (off → on) |
|---|---|---|---|
| Sim | +1.8% (noise level) | none | #190: 3.83 → 0.38 |
| VR flat start | −0.1% | none | – |
| VR half-folded | +0.2% | none | #15: 18.0 → 0.98 |

The safety net is adopted into the default.

### Hypotheses

| # | Statement | Result |
|---|---|---|
| H4.1 | Label-free within 1.2× of the oracle | ✅ with tracks + 80% re-ID on all three full sets (1.19×, 1.08×, 1.09×); ✅ for 50% re-ID on VR (1.14×); ❌ for 50% on sim (1.25×) |
| H4.2 | Silhouette matters more without labels | ❌ no measurable effect |
| H4.3 | Physics matters more without labels | partly: unchanged on sim (×1.71 with and without labels); larger on VR (11.5% vs 8%, 8% vs 3%) |
| H4.4 | A few anchors close most of the gap | ❌ for sparse anchors; ✅ once tracks carry identity |
| H4.5 | Honesty survives | ✅ on sim and VR (0.94–0.96); DOT unchanged (0.66) |

### Decision

- **Honest-perception default:** Phase 3 default + point tracks with 80% re-identification + safety net.
- **Rig requirement for Phase 7:** a point tracker that re-identifies ≥ 50% (preferably ≈ 80%) of points when they reappear, with noise about 2× the observation noise or better. A perfect tracker matches the labelled oracle (1.01–1.03×).
- **Rejected as defaults:** L1 (plain points), L2 (depth only), sparse anchors. L1 remains the best measured option on DOT, where there are no layers.

### Honest assessment

- Removing the labelling shortcut costs 8–19% accuracy. The realistic system still beats labelled Phase 2 (sim 0.27 vs 0.40).
- Depth alone is provably blind to sliding along the sheet, and plain point clouds slip by one particle spacing. Identity information (tracks and re-identification) is what makes label-free estimation work.
- DOT calibration remains unsolved in every phase. It is carried into Phase 5 (`PHASE5_PLAN.md`).
