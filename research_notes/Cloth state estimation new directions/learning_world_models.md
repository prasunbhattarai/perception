# Learned dynamics, world models, generative priors and video foundation models for hidden deformable state (2024 to Dec 2026)

Scope note: about 18 tool calls. Primary sources were opened for every number below unless marked otherwise. "Preprint" means arXiv only, with no venue found on the page I opened. Papers in the brief's "already covered" list are not repeated. Many requested items could not be opened within the budget; they are listed under Gaps, not guessed.

Most important new find: **ClothCast (arXiv 2611.29369, 22 Nov 2026, preprint)**. It is the closest prior art to our problem: one RGB-D frame plus gripper trajectories, **hypothesised hidden layers**, a **gripper-rigid prior plus a learned residual**, and evaluation of hidden-layer geometry against ground truth. It also benchmarks Cosmos and V-JEPA 2-AC on cloth.

---

## Q1. Which methods give measured gains on long-horizon rollout error for cloth or deformables under partial observation (exact numbers)?

### Takeaway
The best measured recent gains come from three things. One is a structured prior: rigid motion with the grippers, blended by distance. Another is a learned residual on top of that prior (ClothCast: 21.2 to 14.5 mm, about -32%). The third is hybrid particle-grid representations, which make a learned model robust to fewer views (PGND: cloth mean distance error 0.045 m vs 0.077 m for a graph baseline over 3 s). None of these papers reports error on carried, buried layers in the way we measure it. ClothCast's hidden-layer Chamfer gain is small in absolute terms (3.0 mm), and carries are its worst case.

### Cited Findings
**ClothCast: Generative Cloth World Modeling under Partial Observability** (Hu, Song, Zhou, Kushwaha, Chandirasekar, Zhu-Tian; U. Minnesota; arXiv 2611.29369v1, 22 Nov 2026, **preprint**). All values below are from [arXiv HTML](https://arxiv.org/html/2611.29369v1).
- Inputs: one RGB-D frame, camera pose, robot model and planned gripper trajectories. No cloth mesh and no material parameters (abstract, Sec. 3).
- Stage 1 (Sec. 3.2) predicts a **layered depth image**: a surface depth, a "gap tile" for up to 3 hidden layers, and a visible mask. Four layers cover 87% of labelled cloth-layer pixels at t0.
- Rigid prior (Sec. 3.3, Eq. 1): each arm moves points rigidly with its gripper pose. The two arms are blended by distance weights with length scale λ = 0.05 m; when neither arm holds, each gets weight 1/2.
- Stage 2: a video-diffusion "point-flow" model predicts **only the residual over the rigid prior** in 2 s windows (21 frames, 10 Hz) chained over the episode. It uses the Ctrl-World design, initialised from DepthWorld's UNet.
- Post-release "settling" is hand-designed and replaces learned motion.
- Dataset (Sec. 4, App. A): ClothCastBench, 10,000 simulated dual-arm episodes (9,484 train / 516 test). Garments: sheets, T-shirts, shirts, pants. 10 fabric classes, 3 scripted programs, ground-truth mesh and layer labels at every frame. Real data (Sec. 5.5): 418 WidowX episodes with a RealSense D455 (334 train / 84 test).
- Visible-surface Chamfer distance over all frames (Tab. 2, 492 test episodes): ClothCast 14.0 mm (coverage 0.89), Flex-π 35.6 mm, DepthWorld 61.1 mm. By horizon at 1/2/3/4 s and last frame:
  - ClothCast: 8.2 / 14.9 / 17.3 / 16.7 / 16.2
  - Flex-π: 21.1 / 39.6 / 49.3 / 35.0 / 37.4
  - DepthWorld: 17.9 / 48.1 / 77.8 / 70.5 / 88.7
- Occluded geometry (Tab. 4, Sec. 5.3), Chamfer:
  - Surface layer only: full 16.4 mm, occluded 14.2 mm.
  - All four layers: full 13.4 mm, occluded 9.4 mm, hidden points 15.2 mm.
  - Paired gain from adding hidden layers: 3.0 mm (95% interval 2.9 to 3.1).
- Ablation on 50 episodes (Tab. 5, Sec. 5.4):
  - Full model 14.5 mm vs **rigid prior only 21.2 mm**, so the learned residual gives about -32%.
  - Without settling 15.5; without depth repair 14.7; raw outputs 15.8 (prior raw 24.8).
  - Coverage: 0.90 full vs 0.81 prior only.
- Real robot (Sec. 5.5, App. F): 35.3 mm vs 44.9 mm for prior only (paired difference 10.2 mm, 95% interval 7.3 to 13.3), coverage 0.66.
- Stated limitations (Sec. 6):
  - "Carries have the highest error for every item."
  - Hidden-layer points do not reliably appear where hidden cloth is revealed.
  - Points drift over long horizons.
  - One sample per forecast (no multi-hypothesis); minutes per episode.
  - No GNN or particle-dynamics baseline (MeshGraphNets, VCD, PGND and PhysTwin are cited only in related work).

**Particle-Grid Neural Dynamics (PGND)** (Zhang, Li, Hauser, Li; arXiv 2506.15680v2, revised 6 Nov 2025; no venue shown on the arXiv page I opened). Values from [arXiv HTML](https://arxiv.org/html/2506.15680v2).
- 3 s horizon, real RGB-D, Table I. Mean distance error (MDE) for cloth:
  - MPM 0.176 ± 0.107 m
  - Graph-based baseline (GBND) 0.077 ± 0.033 m
  - Particle-only, no grid 0.059 ± 0.039 m
  - PGND 0.045 ± 0.023 m
- Chamfer for cloth: GBND 0.083, particle-only 0.051, PGND 0.043. Earth mover's distance (EMD): GBND 0.035, PGND 0.022.
- The grid alone (particle-only → PGND) gives about -24% MDE on cloth.
- Fewer camera views (Fig. 4, values only in the figure): GBND's cloth error "rises sharply" from 4 views to 1 view, while PGND stays low.
- Unseen cloths (Fig. 5): GBND degrades significantly; PGND does not.
- No explicit occlusion mechanism: a PointNet global encoder is trained with a random number of views. The limitations section says the fixed particle count cannot handle particles appearing or disappearing, and proposes "modeling the per-frame visibility of particles" as future work.

**Particle-grid methods and thin cloth.** A 2026 follow-up (PGRD, physics-guided residual dynamics, arXiv 2607.13451) and DeformMaster (arXiv 2605.09586) both note that particle-grid simulation is less suited to thin, single-layer cloth than spring-mass models. Source: search snippets from [PGRD](https://arxiv.org/pdf/2607.13451) and [DeformMaster](https://arxiv.org/pdf/2605.09586); I did not open the full texts.

**In-Context Learning World Models for dual-arm soft-garment manipulation** (Sim, Rouxel, Hong, Caldwell, Fei Chen; arXiv 2610.30988, 22 Oct 2026, **preprint**). Values from [arXiv HTML](https://arxiv.org/html/2610.30988v1).
- Hidden state: a conditional flow-matching generator turns a partial point cloud into a full point cloud.
- Dynamics: conditioned on a context set of other demonstrations with the same material, with no gradient updates.
- State reconstruction (Table I, average over cloth and shirt; MSE / Chamfer / EMD, all ×10⁻²): flow matching 0.247 / 3.18 / 4.00; MSE-loss model 0.509 / 6.50 / 7.50; UniClothDiff 0.665 / 6.76 / 6.64; PCN 2.28 / 2.91 / 3.68.
- One-step dynamics (Table II, shirt; MSE / Chamfer / EMD): theirs 0.347 / 7.07 / 7.72; AdaptiGraph 0.415 / 8.03 / 8.69.
- Rollout-vs-horizon curves appear only in Fig. 6, with no numbers; the text says the GNN degrades fastest.
- Matched material context is 1.5× better than mismatched context (Fig. 8). There is no no-context baseline.
- Real robot: 55/60 successes (Table III).

### Inferences
- ClothCast independently arrives at our "rigid with the gripper plus learned residual" structure. Its gripper-distance blend (λ = 5 cm) is a cheap candidate forecast prior or extra ensemble member for carried hidden cloth. Our own data say more than 90% of hidden motion is locally rigid but rarely anchored to a visible patch; ClothCast's rigid anchor is the gripper, not visible cloth. This addresses the "only 4% have a visible part of their rigid patch" finding directly.
- ClothCast's worst case (carries) and its long-horizon point drift match our failure mode, so it is not a solution. It is evidence that a single-sample generative model does not remove the problem either.
- A layered-depth "hidden layer hypothesis" representation is prior art (ClothCast, Nov 2026). Do not call layer-indexed hidden state novel.
- PGND's result that a grid representation cuts error and especially reduces sensitivity to missing views is the most direct published evidence that representation (not just training data) controls robustness to partial observation. It has no cloth-under-fold test, and the authors caution about thin cloth.

### Gaps
- I did not open HOOD, ContourCraft, GausSim, PhysTwin, AdaptiGraph, 3D-IntPhys, DINO-WM, "Dynamic 3D Gaussian Tracking for graph-based neural dynamics", or MeshGraphNets successors, so I report no numbers for them.
- I found no paper reporting error specifically on **buried, carried layers over long horizons** besides ClothCast's "hidden points" Chamfer (15.2 mm), which is a set metric, not per-particle correspondence error.
- ClothCast's last 13.5k characters (appendix tables S6 to S9) were not read.

---

## Q2. Which methods estimate a distribution (multi-modal) over hidden configurations, and how well calibrated?

### Takeaway
Generative state estimators (flow matching, diffusion) are now common for completing occluded garments. However, none of the papers I opened reports a calibration metric for the hidden part: no coverage, CRPS or NLL. ClothCast explicitly draws a single sample. In data assimilation, the 2026 literature identifies the same failure we would face: a score-based filter fixes observed variables but leaves unobserved ones uncorrected. The proposed fix puts back an EnKF-style regression step.

### Cited Findings
- ClothCast: "each forecast is a single sample"; planning with multiple samples is left to future work. No calibration or predictive-uncertainty metric is reported; only bootstrap confidence intervals on paired differences (Sec. 5.3 to 6, [arXiv 2611.29369](https://arxiv.org/html/2611.29369v1)).
- The In-Context World Models paper uses a conditional flow-matching generator for the full garment point cloud but reports only MSE, Chamfer and EMD, with no calibration ([arXiv 2610.30988](https://arxiv.org/html/2610.30988v1), Table I).
- **Two-step Ensemble Score Filter, EnSF-LR** (Xiong, Bao, Chipilski, Liang, Tang, Zhang; arXiv 2606.28264, 26 Jun 2026, **preprint**). Source: [arXiv abstract](https://arxiv.org/abs/2606.28264).
  - Problem: in EnSF, "unobserved state variables are not directly constrained by observations".
  - Fix: run EnSF on the observed components, then map the observed increments to unobserved components through the ensemble prior covariance (EnKF linear regression).
  - Results (abstract, qualitative only; Lorenz-63 and Lorenz-96 with 40 variables): with linear observations, EnSF-LR is comparable to EnKF and substantially better than EnSF. With nonlinear observations, its full-state RMSE is lower than both EnSF and EnKF.
- Other EnSF successors, seen only in search snippets: IEnSF (iterative, arXiv 2510.20159, "submitted to J. Comput. Phys."), EnJoi (joint past-future score model, arXiv 2609.35944), and EnSF with image inpainting for partial observations (arXiv 2501.12419). Sources: [IEnSF](https://arxiv.org/html/2510.20159v1), [EnJoi](https://arxiv.org/pdf/2609.35944), [EnSF + inpainting](https://arxiv.org/html/2501.12419v1).

### Inferences
- For our setting (hidden = unobserved variables), EnSF-LR suggests that replacing the EnKF analysis with a score/diffusion analysis would lose the cross-covariance transfer that currently updates hidden particles, unless a regression step like this is kept. Moving from EnKF to EnSF is therefore not an obvious win for hidden-cloth error.
- Calibrated multi-modal hidden-cloth posteriors appear to be an open gap in the published literature as of Dec 2026, at least among the papers I could open. Our adaptive conformal inference calibration from reappearing points is not matched by anything I found. Prior-art search was limited, so do not claim novelty without a further check.

### Gaps
- I did not open Score-based Data Assimilation (SDA, Rozet & Louppe 2023) or its successors, "diffusion as a filter", trajectory diffusion, or amodal completion via diffusion, so I have no numbers for them.
- I have no calibration numbers for any deformable-object generative estimator.

---

## Q3. Is there evidence that video foundation models or world models understand occluded deformable motion? Exact numbers.

### Takeaway
No. On occlusion-only intuitive-physics tests (IntPhys 2), every model, including V-JEPA 2 and Cosmos, is near chance (49 to 58%), while humans score about 96%. On Physics-IQ the best video generator reaches 29.5 out of 100. On cloth specifically, ClothCast reports Cosmos-Predict2.5 and V-JEPA 2-AC with clearly worse cloth image quality than a structured model, and Cosmos failed to produce output for 24 of 516 test episodes.

### Cited Findings
**IntPhys 2** (Bordes, Garrido, Kao, Williams, Rabbat, Dupoux; arXiv 2506.09849, **preprint**). The benchmark "exclusively considers occlusions" (Sec. 2). Source: [arXiv HTML](https://arxiv.org/html/2506.09849).
- Main-set accuracy (Table 2):

  | Model | Main-set accuracy |
  |---|---|
  | V-JEPA 2-h | 57.51% (held-out 56.40%) |
  | Gemini 2.5 Flash | 55.63% |
  | GPT-4o | 53.75% |
  | VideoMAEv2-g | 53.75% |
  | V-JEPA-h + RoPE | 53.75% |
  | Gemini 1.5 Pro | 52.27% |
  | Qwen-VL 2.5 | 52.27% |
  | Cosmos-4B | 49.41% |
  | Humans | 96.44% (held-out 92.44%) |

- Object permanence (Table 3, fixed / moving camera): V-JEPA 2-h 59.62 / 57.35; Cosmos-4B 51.92 / 41.18; humans 100.00 / 99.26.

**Physics-IQ** (Motamed, Culp, Swersky, Jaini, Geirhos; arXiv 2501.09038v3, **preprint**). Source: [arXiv HTML](https://arxiv.org/html/2501.09038v3).
- Score out of a physical-variance bound of 100 (Table 1):
  - VideoPoet multiframe 29.5
  - Lumiere multiframe 23.0
  - Runway Gen 3 (i2v) 22.8
  - VideoPoet (i2v) 20.3
  - Lumiere (i2v) 19.0
  - Stable Video Diffusion 14.8
  - Pika 1.0 13.0
  - Sora 10.0
- Conclusion: "visual realism does not imply physical understanding."
- Occlusion and object permanence are among the scenario types, but no separate occlusion score is reported. There are no cloth scenarios.

**Video models on cloth** ([ClothCast](https://arxiv.org/html/2611.29369v1), Table 3; cloth-region PSNR / SSIM / LPIPS):
- ClothCast 20.93 / 0.456 / 0.076
- Cosmos-Predict2.5 17.21 / 0.381 / 0.114
- V-JEPA 2-AC 17.11 / 0.393 / 0.130

Caveat: ClothCast receives the arm silhouette and the baselines do not (Sec. 5.1).

**Conflicting secondary report.** A press article says V-JEPA 2 scores "44.5% paired accuracy" against 39.9% for InternVL-2.5 ([The Decoder](https://the-decoder.com/metas-latest-model-highlights-the-challenge-ai-faces-in-long-term-planning-and-causal-reasoning/)). That figure most likely refers to the MVPBench benchmark, not IntPhys 2, but I did not verify it in the V-JEPA 2 paper (arXiv 2506.09985). Treat it as unverified.

### Inferences
- There is no published evidence that video foundation models track occluded deformable material. Using one as a forecast or prior for buried cloth would be a research bet with negative prior evidence. Their best use is probably as one decorrelated ensemble member or as a source of visual features, not as the hidden-state predictor.

### Gaps
- I found no benchmark of occluded deformable or cloth motion for foundation models other than ClothCast's image-quality comparison.
- I did not open the per-category numbers for Physics-IQ solid mechanics (they are in Fig. 6 only) or V-JEPA 2's own IntPhys, MVPBench and CausalVQA numbers.

---

## Q4. What is known about ensemble diversity (different inputs or architectures vs different seeds)?

### Takeaway
Models that differ more in their training setup make less correlated errors. Divergence factors ordered from least to most decorrelating: reinitialisation, hyperparameters, architecture, framework, dataset. Ensembling such dissimilar models gives larger gains, even when one member is weaker. Random seeds already give different function-space modes, but more divergent training gives more decorrelation.

### Cited Findings
- **Gontijo-Lopes, Dauphin, Cubuk, "No One Representation to Rule Them All: Overlapping Features of Training Methods"** (ICLR 2022, **peer-reviewed**; [arXiv 2110.12899](https://www.arxiv.org/pdf/2110.12899); [ICLR page](https://iclr.cc/virtual/2022/poster/6754)). Read via search summary of the abstract and paper, not the full PDF.
  - 82 models were compared.
  - Error correlation drops as training methodology diverges, with the categories ordered reinit < hyperparameters < architecture < framework < dataset.
  - Example: a ResNet-50 (76.5%) ensembled with ALIGN-ZS (75.5%) reaches 83.4%.
  - A high-accuracy model paired only with lower-accuracy but differently trained models reached up to 86.7%.
- **Fort, Hu, Lakshminarayanan, "Deep Ensembles: A Loss Landscape Perspective"** (arXiv 1912.02757, **preprint** per the arXiv page; [abstract](https://arxiv.org/abs/1912.02757)).
  - Independently initialised networks reach "entirely different modes" in function space.
  - Snapshots along one trajectory and subspace samples stay in one mode.
  - Random initialisation decorrelates predictions better than subspace sampling (diversity-accuracy plane).
  - The abstract gives no numbers.

### Inferences
- Our multi-model forecast ensemble (-7.7% on VR-mid) is consistent with this literature. The most decorrelating axis is a different **dataset or input representation**, which maps to members trained on different data (sim vs VR, different garments) or different representations (particle vs grid as in PGND, or a gripper-rigid prior as in ClothCast).
- These are classification results. Transferring them to regression rollout error is an assumption; measure the pairwise error correlation of our members directly.

### Gaps
- Exact correlation numbers per divergence category were not extracted (they are in Gontijo-Lopes' figures).
- No paper found on negative-correlation learning or diversity for **dynamics or rollout** ensembles.

---

## Q5. Online or test-time adaptation of dynamics models to a specific garment from its visible motion: any evidence?

### Takeaway
The evidence is thin and indirect. The recent approaches infer a material or dynamics embedding from context, without gradient updates: In-Context World Models (matched context 1.5× better than mismatched), AdaptiGraph (online physical-property estimation, 2024) and RAPID (March 2026, adapts a dynamics embedding from visual observations and actions). None reports adaptation that reduces hidden-region error.

### Cited Findings
- In-Context World Models: the context is L = 4 demonstrations with the same material, and material is inferred with no fine-tuning. Matched vs mismatched context gives a 1.5× improvement (Fig. 8) ([arXiv 2610.30988](https://arxiv.org/html/2610.30988v1)).
- AdaptiGraph (arXiv 2407.07889, 2024): a property-conditioned graph dynamics model plus online estimation of physical properties from a few interactions ([arXiv](https://arxiv.org/html/2407.07889v1)). Description from search snippet only; no numbers opened.
- RAPID (Wu, Martín-Martín, Fei-Fei; arXiv 2603.18246, 18 Mar 2026, preprint): learns a dynamics embedding in simulation, then a module that predicts it at test time from recent visual observations and actions ([arXiv](https://arxiv.org/html/2603.18246v1)). Description from search snippet only; I did not verify whether the objects are deformable.

### Inferences
- A cheap test for us is a material or garment latent inferred from the first N frames of visible motion and fed to ParticleFormer. This is similar to our failed "identity inputs" (rest coordinates, panel labels), but it is inferred from motion rather than labels. The literature gain (1.5× matched vs mismatched) concerns material parameter variation, which VR-Folding's simulator may barely vary. The expected benefit is uncertain.

### Gaps
- I found no study of gradient-based test-time adaptation of a learned cloth simulator from visible points, or its effect on occluded regions.
