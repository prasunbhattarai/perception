# Innovation Roadmap: Next-Generation Hidden-State Estimation for Deformable Objects

*Research and brainstorming only. Nothing in the existing system was changed or run for this document. Dated 26 Nov 2026.*

**Evidence labels used throughout:**
- **[P]** shown in *our* experiments today (see `PLAN.md` and `REPORT.md`)
- **[L]** established in published literature, often in another domain (citation given)
- **[H]** our hypothesis: reasoned from evidence, untested
- **[S]** speculative: plausible, but with weak or no evidence

Literature claims come from three verification passes. Items marked "2026 preprint" are recent, unreviewed and usually without code. Treat them as signals, not foundations.

---

## 0. Summary: the five strongest bets

| # | Idea | What it fixes | Evidence | Cost | Why it could be a step change |
|---|---|---|---|---|---|
| 1 | **Visibility-aware ensemble filter.** Treat *not being seen* as a measurement: a hidden particle must lie **behind** the observed depth surface. | Hidden parts currently get no information at all | [L] DART free-space constraints (rigid, optimisation); [L] constrained KF (Simon 2010); **combination not found** for cloth filters | Low | Turns occlusion from missing data into evidence. It is also what makes fold order (which layer is on top) identifiable. |
| 2 | **Self-grading filter.** Every time a hidden particle reappears, its error becomes a free label. Use these labels **online** to (a) recalibrate uncertainty with adaptive conformal inference and (b) fine-tune dynamics and noise. | Calibration that fails to transfer (DOT); over-confidence | [L] ACI (Gibbs & Candès 2021), delayed-feedback ACI (2026 preprint), differentiable filters (Kloss et al. 2021); **re-observation as the label source not found** | Very low | Coverage keeps adapting to each new cloth or video without hand labels. This directly attacks the DOT failure. |
| 3 | **Physics-anchored learned ensemble.** Physics (PBD/VBD) is the transition backbone; ParticleFormer becomes a *residual*; material parameters sit in the filter state. | No actions → failure; velocity models diverge in the EnKF; data hunger | [L] PhysTwin (ICCV 2025), PIEGraph (2026 preprint), AD-EnKF, augmented-state EnKF (Evensen 2009); **our PBD simulator already exists** | Medium | Gravity and inertia come built in. Velocity becomes a physical state rather than a noisy learned input. Material parameters adapt per sequence. |
| 4 | **Fold-hypothesis mixture filter.** Keep a few discrete "which layer is on top" hypotheses, each with its own localised EnKF, weighted by the evidence from bet 1. | Heavy-tailed, multi-modal errors; wrong-layer collapse | [L] Rao-Blackwellised particle filters, adaptive Gaussian-mixture filters; [P] heavy tails measured | Medium | Represents the fold ambiguity a single Gaussian cannot, and becomes cheap once bet 1 gives discriminating evidence. |
| 5 | **Honest perception front-end.** Replace oracle particle IDs with depth-rendering or Chamfer likelihoods, plus sparse identity anchors (NOCS / 3D point tracks), plus hand-derived actions. | Our "cheating" assumption; no actions for hand-held cloth | [L] CDCPD, Cloth-Splatting, GarmentTracking, TAPIP3D, MediaPipe/HaMeR | Medium–High | Required for any real deployment or SDK. Without it every number is optimistic. |

Bets 1 and 2 are cheap, novel as far as we found, and testable on data we already have. **Start there.**

---

## 1. Challenging the current assumptions

| Assumption baked into today's system | Why it may be wrong | Evidence |
|---|---|---|
| A1. Observations come with particle identities | Real cameras see unlabelled points. Every result so far is optimistic. | [P] all experiments used ground-truth IDs |
| A2. Hidden = no information | We know *where hidden particles cannot be* (in front of the visible surface, inside free space) | [L] DART uses exactly this, for rigid objects |
| A3. Uncertainty is Gaussian and unimodal | Measured errors are heavy-tailed. Fold order is discrete. | [P] quantile ≠ Gaussian scaling; global scaling over-covers at 50% |
| A4. Calibration can be fitted once, offline | It failed to transfer across DOT sequences even with held-out data | [P] 95% → 0.74 on DOT |
| A5. A purely learned, quasi-static transition is the right core | It fails without actions, cannot represent inertia, and needs about 800 episodes | [P] DOT and P2; [L] the ParticleFormer formulation |
| A6. The topology graph is built once, at the start | Folds form *after* initialisation, and CČC fails on thin layers and tilted views | [P] P5 and VR retune |
| A7. Process noise is a fixed scalar q | The fitted calibration factor varies strongly with occlusion duration τ (VR: 18 → 1.4) | [P] calibration τ-bins |
| A8. Data has to come from robots or big datasets | Re-observation events in ordinary video are free supervision | [H] |
| A9. An EKF/EnKF over 225 independent particles is the right state | Cloth deformation is low-dimensional and structured | [L] modal / Koopman / latent filters |

---

## 2. Opportunity catalogue

### 2.1 Measurement side: "occlusion is information"

**O1. Free-space inequality constraints for hidden particles** (core of bet 1)
- **Mechanism.**
  - For each ensemble member, project every particle into the depth image.
  - If it lies *in front of* the observed depth (z < D(u,v) − τ_D), outside any hand mask, it violates free space.
  - Fix this per member by projecting onto the constraint set (truncation or projection, Simon 2010), or by a hinge pseudo-observation (DART §3.5).
  - Particles behind the surface or outside the image are unconstrained.
- **Why it could work.**
  - It constrains exactly the particles we currently can't touch.
  - In a fold it forces hidden bottom-layer particles below the top layer.
  - Per-member projection also preserves ensemble diversity better than projecting only the mean. [H]
- **Evidence.**
  - [L] DART (Schmidt, Newcombe, Fox, RSS 2014): free-space SDF penalty kept an occluded arm on track.
  - [L] CDCPD uses free space for priors and failure detection; Schulman 2013 uses z-test gating.
  - **Not found:** applied to hidden cloth particles in a Bayesian or ensemble filter.
- **Feasibility.** One projection per particle per member. Trivial on 6 GB. Our simulator and VR converter already compute z-buffers.
- **Risks.**
  - Monocular or phone depth smooths folds, causing false violations. Fix: τ_D scaled by depth uncertainty.
  - Truncation can collapse spread. Fix: inflation.
- **Experiment.** Simulation and VR-Folding (folded start), with and without O1. **Success = hidden error ↓ ≥ 15% and coverage not worse.** Falsified if the gain is under 5%.

**O2. Correspondence-free likelihoods** (core of bet 5)
- Make the measurement operator h(x) a rendered depth map / silhouette, or a one-sided Chamfer distance, per member. Compare to the observed depth with no identities.
- [L] CDCPD/CPD, Cloth-Splatting (rendering, optimisation-based). [L] GS-Dynamics reports rendering-supervised tracking *fails on textureless objects*, so prefer **depth over RGB** for white cloth.
- [H] In an EnKF, a *rendered-depth* likelihood is still Gaussian-ish per pixel, so the update stays linear-algebraic. Use a sub-sampled pixel set for cost.
- **Experiment.** Replace the ID observations in simulation and VR. Report the drop from oracle-ID performance. That drop is today's hidden optimism.

**O3. Sparse identity anchors**
- Identities only where they are reliable:
  - **NOCS / canonical-coordinate prediction** (GarmentTracking CVPR 2023, UniGarmentManip CVPR 2024), trained on VR-Folding, which we already have;
  - or **3D point tracks with occlusion flags** (TAPIP3D: Apache-2.0, RGB-D).
- [L] CoTracker3 lists featureless surfaces as a failure mode. **For a test rig, print a random pattern on the cloth.** That is legitimate for an SDK and fixes the textureless problem cheaply.
- Use as *gated, robust* observations (Student-t or outlier-gated), because the errors are not Gaussian.

**O4. Occlusion-ordering constraints** [H, novel]
- Free space gives more than "particle i is hidden". It says particle i lies *behind the visible particle j at the same pixel*. Those pairwise ordering relations form a **depth-order graph**.
- They are evidence for fold order (feeds O9) and for topology, because i and j are on different layers (feeds O11).
- Not found in the literature as a filter input.

### 2.2 Uncertainty side: "the cloth grades its own homework"

**O5. Delayed-feedback adaptive conformal calibration** (core of bet 2)
- **Mechanism.**
  - Score = Mahalanobis NEES of a hidden particle's estimate at the moment it reappears, or the NEES trajectory over its hidden period.
  - Update the coverage threshold online: α_{t+1} = α_t + γ(α − err_t), with τ-delayed feedback.
  - Optionally keep separate α per occlusion-duration bin or per geodesic-distance-to-evidence bin.
- **Evidence.**
  - [L] ACI (Gibbs & Candès, NeurIPS 2021); conformal PID (Angelopoulos et al., NeurIPS 2023, with code).
  - Delayed-feedback ACI (El Halabi & Brandt, 2026 preprint).
  - Conformal ellipsoids from filter moments (Weisman et al. 2026; Limmer 2026; preprints).
  - **Re-observation events as the label stream: not found.**
- **Why.** [P] offline quantile maps work in-domain (VR calibration error 0.004) but fail across sequences (DOT). ACI is designed for exactly that shift.
- **Risks.**
  - Re-observed particles are a *biased* sample: they reappear when the cloth unfolds, so permanently hidden ones are never graded.
  - The guarantee is long-run and marginal, not per particle.
  - Events are sparse, so pool them across particles.
- **Experiment.** On DOT, run online ACI from cold start. **Success = 95% coverage within ±3% after N re-observation events**, against 0.74 today.
- **Cost.** Negligible. It can be prototyped on stored filter outputs, provided the event order is recorded.

**O6. Evidence-distance heteroscedastic process noise** [H]
- Replace scalar q with q_i(t) = f(τ_i, d_i, ‖u_t‖):
  - τ_i: time hidden;
  - d_i: geodesic distance to the nearest visible particle ("how far from evidence");
  - ‖u_t‖: action magnitude.
- f is a tiny learned head trained by maximising the innovation likelihood (AD-EnKF; Kloss et al. 2021: heteroscedastic noise helps).
- [P] motivation: the fitted calibration factor on VR falls from about 18 (just hidden) to about 1.4 (hidden > 60 frames). The current noise model has the **wrong shape over time**, not just the wrong scale.
- Fixes the *cause* of over-confidence that O5 corrects as a symptom.

**O7. Heavy-tailed ensemble update**
- [L] EnRF (Le Provost et al., arXiv 2310.08741) is a Student-t ensemble filter with tuning-free inflation and localisation, and reduces to the EnKF.
- [L] Student-t KF (Huang et al. 2017).
- Directly targets [P] heavy tails. Low cost.

**O8. Generative ensembles: score / flow filters** [S for cloth]
- [L] EnSF (Bao et al. 2024, with code), EnFF (flow matching, 2025, with code), SDA (NeurIPS 2023).
- **Known weakness:** they degrade with sparse observations, because the likelihood score vanishes in unobserved components, and our hidden particles are exactly those. That makes this a **later bet**, unless combined with O1, which supplies "observations" (constraints) for hidden components.
- [H] **O1 + O8 is synergistic.** Free-space constraints give a non-vanishing guidance signal for hidden particles inside a diffusion or flow filter.

**O9. Fold-hypothesis mixture filter** (core of bet 4)
- K discrete hypotheses (layer order or fold side). One localised EnKF per hypothesis, Rao-Blackwellised. Weights come from the likelihood, including the O1 free-space consistency and the O4 ordering graph.
- Optionally adaptive mixture: EnKF ↔ particle filter by effective sample size (Stordal et al. 2011).
- Hypotheses are generated at fold events, which are detectable from gripper lift/place or from dGLI sign flips (Coltraro et al. 2022).
- **Risks:** hypothesis explosion with many folds (cap K ≤ 4); K× cost.

### 2.3 Dynamics side

**O10. Physics backbone + learned residual + parameter estimation** (core of bet 3)
- **Mechanism.**
  - Each ensemble member is propagated by a *physics* step: our own PBD (`cloth_sim.py`), or Newton/Warp VBD.
  - It is driven by gripper or hand kinematic attachment.
  - A ParticleFormer-style network adds a residual Δx.
  - Global parameters (stiffness, bending, damping, friction) are appended to the state with small random-walk noise, and the EnKF estimates them online.
- **Evidence.**
  - [L] PhysTwin (ICCV 2025; spring-mass + Gaussians, MIT code).
  - PIEGraph (2026 preprint; physics + equivariant GNN, few interactions; cloth on hardware).
  - MeshPriorDiT (2026 preprint; GNN prior + flow residual, −43% rollout MSE).
  - Augmented-state and dual EnKF (Evensen 2009; Moradkhani et al. 2005).
- **Why it fixes today's failures:**
  - [P] no actions → the learned model fails, whereas physics gives gravity and inertia for free;
  - [P] velocity-based learned transitions diverge in the EnKF, whereas physics treats velocity as a state with constraint projection;
  - [P] about 800 episodes needed, whereas a residual needs far less [H];
  - parameter estimation gives per-sequence adaptation, aimed at the DOT transfer failure [H].
- **Risks.** Identifiability of parameters under heavy occlusion; physics cost × 48 members (PBD on GPU via Warp is cheap; ours is NumPy and must be vectorised over members).

**O11. Hand-as-action from video**
- Pinch detection from thumb–index fingertip distance (MediaPipe: Apache-2.0, real-time on a phone; HaMeR: MIT code, MANO licence).
- Attach the nearest particles behind the fingertip as kinematic constraints.
- The hand mask is excluded from free-space evidence: "behind the hand" ≠ "behind cloth".
- **Not found** for cloth in the literature. Turns any phone video into action-conditioned data, which directly fixes [P] the DOT weakness.

**O12. Equivariant / data-efficient backbone** [L elsewhere, H for cloth]
- EGNN, SEGNN, GMN, with gravity as an input vector (gravity breaks full SE(3)).
- No cloth paper quantifies the data savings; this is an open gap. Medium priority.

**O13. Train *through* the filter on real partial video** [L method, H here]
- A differentiable EnKF (AD-EnKF), with loss = innovation likelihood plus re-observation error on previously hidden particles (masked loss).
- Learns a transition that is *filter-stable*, aimed at [P] divergence, from real video with no hidden ground truth.
- Kloss et al.: long sequences matter. 6 GB requires truncated windows or a frozen backbone with a small trainable head.

### 2.4 Topology side

**O14. Online, evidence-driven topology** [H]
- Replace the build-once graph with one that is maintained online:
  - (i) prune edges whose endpoints move discontinuously (Hu et al. Eq. 4.17, motion-based non-manifold detection);
  - (ii) prune edges contradicting the O4 depth-order graph (particles on different layers);
  - (iii) optionally add learned edges (VCD-style edge classifier, CoRL 2021).
- Localisation uses geodesics on the current graph.
- [P] motivation: CČC fails when the layer gap is at or below the depth noise, but *motion and occlusion order* still separate layers.

**O15. Automatic graph selection** [H, cheap]
- Estimate the local layer gap versus depth noise; use the CČC anisotropic filter where gap ≫ noise and kNN elsewhere.
- [P] direct consequence of P5 (CČC +13% when the gap is 0.9) and the VR retune (CČC −4% when the gap is 0.16).

**O16. Model attention as localisation** [S]
- Use the dynamics transformer's symmetrised attention as a learned interaction graph for localisation.
- **Not found** in the literature.
- Counter-evidence [L]: distance-based tapering is hard to beat (arXiv 2508.18299). Test only as an ablation against O14.

### 2.5 State representation

**O17. Reduced-order / modal state** [S for folds]
- Filter in a low-dimensional deformation basis: PCA, autoencoder, Koopman. Ensembles become far more effective with fewer degrees of freedom.
- [L] particle filter in a latent space for rope (Yang et al., RA-L 2022); Koopman cloth MPC (2026 preprints).
- Risk: folds are nonlinear and change topology, so a global latent may blur layers. Possible hybrid: latent for the global shape, particles for the residual.

### 2.6 Data and SDK side

**O18. Hidden-ground-truth capture rig**
- Patterned cloth (fixes textureless tracking, O3).
- Two phones: top and **under a glass table**, so the bottom camera sees hidden layers. LiDAR phone depth where available, Video Depth Anything / Depth Anything 3 (Apache-2.0) otherwise.
- Hand pinch actions (O11).
- Produces the **missing real folded-cloth dataset**: the biggest external gap we found [P].

**O19. Benchmark harness as the SDK core**
- Standard adapters: DOT, VR-Folding (byte-range loader), Coltraro, own simulator, Newton.
- Standard protocols: hidden error, Hausdorff, coverage curves, online-calibration convergence, layer-order accuracy, runtime.
- Paired significance tests built in.
- Every new paper plugs into the same harness. This aligns with the stated goal of a testing SDK.

**O20. Licence hygiene for an SDK** [L]
- Many strong tools are non-commercial:
  - CC-BY-NC: CoTracker3, SpatialTrackerV2, DELTA, MASt3R/MonST3R, WiLoR, and the Inria Gaussian rasteriser (used by Cloth-Splatting).
- Prefer the permissive ones:
  - Apache/MIT: TAPIP3D, tapnet, the Depth Anything family, MoGe, MediaPipe, PhysTwin, gsplat.
- Decide early.

---

## 3. Novel architecture proposals (combinations)

### N1. "See-Through" filter: visibility-aware, self-calibrating ensemble (O1 + O4 + O5 + O6 + O7) [H]

```
depth image ─┬─► visible-surface likelihood (Chamfer / rendered depth, O2)
             ├─► free-space constraints for ALL particles (O1) ──► depth-order graph (O4)
hand mask ───┘                                                     │
                                                                   ▼
ensemble (48) ─► dynamics ─► + heteroscedastic noise q(τ, d, |u|) (O6) ─► Student-t / EnKF update (O7)
                                                                   │
re-observation events ─► online conformal radius (O5) ─────────────┴─► calibrated hidden-region estimate
```

- **Core claim:** hidden particles become *constrained* (by free space) and their uncertainty becomes *self-correcting* (by re-observation).
- Each piece is cheap. The combination is not found in the literature.
- **Kill criterion:** if O1 gives < 5% hidden-error gain in simulation, VR-Folding and DOT, drop the measurement half.

### N2. "Physics-first, learning-second" ensemble (O10 + O11 + O13) [H]

- Physics PBD/VBD members with hand- or gripper-attached particles, plus a learned residual, plus online material parameters. Trained through the filter on real video with re-observation losses.
- **Core claim:** fixes all three measured dynamics failures (no actions, velocity divergence, data hunger) at once.
- **Kill criterion:** if on DOT it can't beat the Hu WRM model (0.247), it adds nothing over interpolation for hanging cloth.

### N3. "Layer-aware" mixture filter (O9 + O1/O4 + O14) [H/S]

- Fold events spawn K layer-order hypotheses. The free-space and ordering evidence weights them. The surviving hypothesis's graph is updated online.
- **Core claim:** represents the multi-modality behind today's heavy tails. Free-space evidence is exactly what discriminates the hypotheses.
- **Kill criterion:** if a single heavy-tailed EnKF (O7) gets within 5% of it, the complexity isn't worth it.

### N4. Diffusion/flow filter with free-space guidance (O8 + O1) [S]

- Score- or flow-based ensemble filter where hidden components get guidance from the free-space constraints. This sidesteps the documented sparse-observation weakness.
- High novelty, high risk, higher compute. A long-term research bet.

---

## 4. Evaluation matrix

Impact is the expected effect on the weaknesses below.

| Idea | Correspondence | Hidden info | Calibration transfer | No actions / velocity | Static topology | Multi-modal | Real data | Novelty | Cost | Risk |
|---|---|---|---|---|---|---|---|---|---|---|
| O1 free space | – | ●●● | ● | – | ● | ●● | – | high | low | med |
| O2 correspondence-free likelihood | ●●● | ● | – | – | – | – | ● | low | med | med |
| O3 identity anchors | ●● | – | – | – | – | – | ● | low | med | med (textureless) |
| O4 ordering graph | – | ●● | – | – | ●● | ●● | – | high | low | med |
| O5 online conformal | – | – | ●●● | – | – | ● | ● | high (application) | very low | low |
| O6 heteroscedastic q | – | ● | ●● | – | – | ● | – | med | low | low |
| O7 Student-t ensemble | – | – | ●● | – | – | ●● | – | low | low | low |
| O8 score/flow filter | – | ● | ● | – | – | ●●● | – | high | high | high |
| O9 fold mixture | – | ● | ● | – | ● | ●●● | – | med–high | med | med |
| O10 physics + residual | – | ● | ● | ●●● | – | – | ●● | med | med | med |
| O11 hand-as-action | – | – | – | ●●● | – | – | ●●● | high (cloth) | low | med |
| O12 equivariant | – | – | – | ● | – | – | ● | low | med | med |
| O13 train through filter | – | ● | ●● | ●● | – | – | ●●● | med | high | med |
| O14 online topology | – | ● | – | – | ●●● | ● | – | med | low–med | med |
| O15 auto graph select | – | – | – | – | ●● | – | – | low | very low | low |
| O16 attention localisation | – | – | – | – | ●● | – | – | high | low | high |
| O17 modal state | – | – | ● | ● | – | – | – | med | med | high |
| O18 capture rig | ● | – | ● | ● | – | – | ●●● | med | med (hardware) | low |
| O19 harness | supports all | | | | | | | — | low | low |

---

## 5. Roadmap: phases, experiments and decision gates

| Phase | Ideas | Data | Key experiment | Gate to continue | Effort |
|---|---|---|---|---|---|
| **A. Cheap wins on existing data** | O5, O6, O7, O15 | own simulator, VR-Folding, DOT (stored outputs need re-observation order logged) | Online ACI from cold start; heteroscedastic q head; Student-t update | DOT 95% coverage within ±3% after warm-up; no accuracy loss | days |
| **B. Occlusion as evidence** | O1, O4 | own simulator + VR-Folding (z-buffers already computed) | ± free-space constraints; depth-order graph | Hidden error ↓ ≥ 15% on folded starts | ~1 week |
| **C. Physics-first dynamics** | O10, O11 | own simulator, DOT, then phone video | Vectorised PBD ensemble + residual + online parameters; hand pinch actions from DOT images | Beats Hu WRM on DOT (< 0.247) *and* keeps the VR-Folding advantage | 2–3 weeks |
| **D. Honest perception** | O2, O3 | simulator rendered depth, VR-Folding, patterned real cloth | Remove oracle IDs; quantify the drop; recover it with anchors | Within 20% of oracle-ID accuracy | 2–4 weeks |
| **E. Multi-modality** | O9, O14 (O16 as ablation) | simulator with multi-fold episodes, VR-Folding | Mixture vs single heavy-tailed EnKF | > 5% better than O7 alone | 2–3 weeks |
| **F. Real hidden ground truth** | O18 | own capture | Two-phone glass-table rig, patterned cloth | First real folded-cloth evaluation | hardware-dependent |
| **G. Long-term bets** | O8 (+O1), O13, O17 | all | Free-space-guided flow filter; end-to-end training through the filter | Research | months |
| **Throughout** | O19, O20 | — | Every result through the same harness, licences checked | — | ongoing |

**Order rationale:**
- A and B are cheap, novel and testable on data we already have. A failure there costs little.
- C fixes the measured real-cloth weakness.
- D is required for any real use, but is expensive.
- E only pays off once B supplies discriminating evidence.

---

## 6. What could kill this roadmap (honest risks)

1. **Free-space evidence is weak with phone depth.** Smoothed folds produce false violations. Mitigation: margin scaled by depth uncertainty; test on the simulator with degraded depth first.
2. **Re-observation bias.** The particles that come back are not representative of the ones that stay hidden. Online calibration may still under-cover permanently hidden regions.
3. **Physics backbone mismatch.** Real cloth (friction, bending, thickness) differs from PBD. The residual has to learn a lot, which re-creates the data-hunger problem.
4. **Compute.** Physics × 48 members × K hypotheses may exceed real-time on an RTX 4050. Mitigation: GPU (Warp) physics, fewer members with better localisation, modal state.
5. **Recent 2026 preprints may not replicate.** Build on established methods (DART, ACI, EnKF, PBD) and treat the preprints as optional accelerators.

---

## 7. Key references (verified by the research passes)

**Free space and constraints**
- Schmidt, Newcombe, Fox, *DART*, RSS 2014 (§3.5 free-space constraints).
- Simon, *Kalman filtering with state constraints*, IET CTA 4(8), 2010.
- Chi & Berenson, *CDCPD*, IROS 2019 (arXiv 2101.00733).
- Wang et al., *CDCPD2*, arXiv 2011.00627.
- Schulman et al., ICRA 2013.

**Calibration**
- Gibbs & Candès, *Adaptive Conformal Inference*, NeurIPS 2021 (arXiv 2106.00170).
- Angelopoulos et al., *Conformal PID*, NeurIPS 2023 (code: aangelopoulos/conformal-time-series).
- El Halabi & Brandt, delayed-feedback ACI, arXiv 2609.07251 (preprint).
- Weisman et al., conformalized Kalman filters, arXiv 2609.27506 (preprint).

**Learned filters**
- Chen, Sanz-Alonso, Willett, *AD-EnKF*, arXiv 2107.07687.
- Kloss, Martius, Bohg, *How to Train Your Differentiable Filter*, Auton. Robots 2021.
- Bach et al., *Learning Enhanced Ensemble Filters*, arXiv 2504.17836.

**Robust and multi-modal filtering**
- Le Provost et al., *EnRF*, arXiv 2310.08741.
- Doucet et al., *RBPF*, UAI 2000.
- Stordal et al., *Adaptive Gaussian mixture filter*, Comput. Geosci. 2011.
- Janjić et al., *Constrained EnKF*, MWR 2014.

**Generative filters**
- Bao et al., *EnSF*, arXiv 2309.00983.
- Transue et al., *EnFF*, arXiv 2508.13313.
- Rozet & Louppe, *SDA*, NeurIPS 2023.

**Physics + learning**
- Jiang et al., *PhysTwin*, ICCV 2025.
- Orozco et al., *PIEGraph*, arXiv 2605.02699 (preprint).
- Stotko et al., *Physics-guided SfT*, CVPR 2024.
- Chen et al., *Vertex Block Descent*, TOG 2024.
- Evensen, *augmented-state EnKF*, IEEE CSM 2009.

**Perception**
- Xue et al., *GarmentTracking / VR-Folding*, CVPR 2023.
- Wu et al., *UniGarmentManip*, CVPR 2024.
- TAPIP3D (NeurIPS 2025, Apache-2.0).
- CoTracker3 (arXiv 2410.11831).
- Depth Anything 3 (arXiv 2511.10647).
- HaMeR (arXiv 2312.05251).
- MediaPipe.

**Topology**
- Lin et al., *VCD*, CoRL 2021.
- Coltraro et al., *dGLI coordinates*, arXiv 2209.09191.
- Hu et al., IJRR 2026 (non-manifold detection, Eq. 4.17).
