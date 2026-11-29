# Priors for Occluded Garment Regions (shape, motion, layer) as Proposals for an Ensemble Filter

Scope: methods (2018–2026, mostly 2021–2026) that predict the shape/motion of hidden garment regions from visible parts plus learned or geometric priors, judged as candidate priors, pseudo-observations or ensemble members for an EnKF tracking 225 particles of VR-Folding T-shirts. ~20 tool calls; several items seen only via abstract/summary pages are flagged [ABSTRACT ONLY].

## 1. Canonical-space garment methods and generative shape completion: how do they handle hidden/inner layers, and can their output serve as prior or ensemble members?

### Takeaway
The strongest verified number on VR-Folding shirts comes from the EPFL pattern-space diffusion prior (Li et al., NeurIPS 2024). It gets A3cm 84.7% vs 29.8% for GarmentTracking on Shirt folding and needs no initialisation, which makes it the best candidate for a per-frame "full-garment pseudo-observation". Newer generative estimators (UniClothDiff, ClothAtlas, ClothCode, DMap) are stochastic samplers, so they can directly produce ensemble members. None of them explicitly models multi-layer fold order: they handle layers only implicitly, through a template or pattern prior.

### Cited Findings
**GarmentTracking / VR-Folding (Xue et al., CVPR 2023)**
- Three-stage pipeline: NOCS predictor, NOCS refiner, and a warp-field mapper from canonical to task space. It outputs the full garment configuration *including occluded parts*. It runs at about 15 FPS on an RTX 3090, which the authors say is 5x faster than the baseline. Code and data are at garment-tracking.robotflow.ai. — [arXiv 2303.13913](https://arxiv.org/html/2303.13913v2); [CVPR paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Xue_GarmentTracking_Category-Level_Garment_Pose_Tracking_CVPR_2023_paper.pdf)
- VR-Folding has 9,767 manipulation videos and 790K multi-view RGB-D frames across 4 categories, with full garment and hand pose annotations. — [arXiv 2303.13913](https://arxiv.org/html/2303.13913v2); [HF dataset card](https://huggingface.co/datasets/robotflow/vr-folding/blob/main/README.md)
- Shirt **Folding**, VR-Folding:
  - GarmentNets: A3cm 0.8%, A5cm 21.5%, Dcorr 6.40 cm, Chamfer 1.58 cm.
  - GarmentTracking (GT init): A3cm 29.8%, A5cm 85.8%, Dcorr 3.88 cm, Chamfer 1.16 cm.
  - GarmentTracking (perturbed init): A3cm 29.0%, Dcorr 3.88 cm.
  — [arXiv 2303.13913](https://arxiv.org/html/2303.13913v2)
- Shirt **Flattening**:
  - GarmentNets: A5 13.2%, Dcorr 10.54 cm.
  - GarmentTracking: A5 30.7%, Dcorr 8.63 cm.
  — [arXiv 2303.13913](https://arxiv.org/html/2303.13913v2)
- The paper does not explicitly address multi-layer ambiguity. It notes that GarmentNets "suffers from ambiguity brought by symmetry (e.g. take a front side as a back side)". GarmentTracking fixes this with a NOCS positional embedding from the previous frame, and removing it brings the ambiguity back. Removing the refiner drops Shirt Folding A3cm from 29.0% to 4.1%. — [arXiv 2303.13913](https://arxiv.org/html/2303.13913v2)

**GarmentNets (Chi & Song, ICCV 2021)**
- Canonical-space (NOCS) shape completion. MEDOR's authors argue it "by itself is not robust enough for a robot cloth manipulation system", because self-occlusion leaves many errors in the reconstructed mesh. — [MEDOR arXiv 2206.02881](https://arxiv.org/abs/2206.02881)

**Reconstruction of Manipulated Garment with Guided Deformation Prior (Ren Li, Corentin Dumery, Zhantao Deng, Pascal Fua; NeurIPS 2024)**
- Builds on Implicit Sewing Patterns (ISP):
  - Each observed point is mapped to a front or back panel in UV (pattern) space, which gives sparse UV maps.
  - A *guided reverse diffusion* fills the large holes, i.e. the occluded regions.
  - ISP lifts the completed maps to a 3D mesh.
  - Panel shapes are fitted once, on the least-occluded frame.
  — [arXiv 2405.10934](https://arxiv.org/html/2405.10934v2)
- VR-Folding Shirt **Folding**:
  - A3: 84.7%, vs 29.8% for GarmentTracking (GT init) and 0.8% for GarmentNets.
  - Chamfer: 0.77 cm, vs 1.16 cm and 1.58 cm.
  — [arXiv 2405.10934](https://arxiv.org/html/2405.10934v2)
- Shirt **Flattening**: A5 78.8% vs 30.7% (GarmentTracking) and 13.2% (GarmentNets); Chamfer 1.08 vs 1.78 vs 3.54 cm. One flattening value in the paper's text (78.0 vs 24.5) differs from its table. — [arXiv 2405.10934](https://arxiv.org/html/2405.10934v2)
- It needs no initialisation, whereas GarmentTracking degrades substantially with network-predicted initialisation. It works frame by frame; the authors list temporal accumulation as future work. Multi-layer folds are not discussed. Code: github.com/liren2515/GarmentFolding. — [arXiv 2405.10934](https://arxiv.org/html/2405.10934v2)

**DMap, spatio-temporal extension (Yingxuan You, Ren Li, Corentin Dumery, Cong Cao, Hao Li, Pascal Fua; arXiv Feb 2026, journal extension)**
- The spatio-temporal UV diffusion uses a projection constraint:
  - Observed UV pixels are kept consistent with the observation.
  - The prior fills the unobserved pixels.
  - Velocity and acceleration guidance from previous frames keeps the completed regions temporally smooth.
  — [arXiv 2602.24043](https://arxiv.org/html/2602.24043v1)
- It targets *worn* garments on CLOTH3D/SMPL, not manipulated or folded ones. T-shirt CD is 0.76. It does not address inner or stacked layers. Code: github.com/kasvii/DMap. — [arXiv 2602.24043](https://arxiv.org/html/2602.24043v1)

**MEDOR (Zixuan Huang, Xingyu Lin, David Held; CMU, 2022)**
- Reconstructs the full cloth mesh from one depth image, refines it with test-time self-supervised fine-tuning, then plans with a mesh GNN dynamics model. Its predecessor VCD modelled only visible points. — [arXiv 2206.02881](https://arxiv.org/abs/2206.02881); [Huang CMU thesis](https://www.ri.cmu.edu/app/uploads/2022/08/zixuan_thesis.pdf)
- The thesis reports a large sim-to-real gap. — [thesis](https://www.ri.cmu.edu/app/uploads/2022/08/zixuan_thesis.pdf)

**Self-supervised Cloth Reconstruction via Action-conditioned Cloth Tracking (Huang, Lin, Held; ICRA 2023)** [ABSTRACT ONLY]
- Uses action-conditioned, model-based cloth tracking to generate real-world pseudo-labels for fine-tuning the reconstruction model. — [arXiv 2302.09502](https://arxiv.org/abs/2302.09502)
- A search snippet says the dynamics model estimates the motion of occluded regions while the visible mesh is matched to the point cloud. I did not verify this in the full text. — [arXiv 2302.09502](https://arxiv.org/pdf/2302.09502)

**UniClothDiff, "Diffusion Dynamics Models with Generative State Estimation for Cloth Manipulation" (Tian, Li, Ai, Yuan, Huang, Su; UCSD/Hillbot; CoRL 2025)**
- The Diffusion Perception Model (DPM) takes a fused partial point cloud plus a canonical template mesh. It denoises the vertex positions from random noise over K steps. — [arXiv 2503.11999](https://arxiv.org/html/2503.11999v2)
- Simulated T-shirt state estimation, CD:

  | Method | CD |
  |---|---|
  | DPM | 3.22 |
  | TRTM | 5.15 |
  | Transformer | 5.56 |
  | GarmentNets | 6.23 |
  | MEDOR | 6.87 |

  — [arXiv 2503.11999](https://arxiv.org/html/2503.11999v2)
- The Diffusion Dynamics Model (DDM) gives T-shirt MSE ×10⁻³ of 0.35 from GT input and 0.55 from perception input, vs 3.22 for a Transformer and 6.36 for a GNN. Its long-horizon error grows much more slowly. — [arXiv 2503.11999](https://arxiv.org/html/2503.11999v2)
- Multi-hypothesis use is not discussed, and the paper does not say whether code is released (project page: uniclothdiff.github.io). — [arXiv 2503.11999](https://arxiv.org/html/2503.11999v2)

**ClothAtlas (Jens Lundell, Alberta Longhini, Lei Shu, … Mårten Björkman, Jeannette Bohg; arXiv Oct 2026)** [ABSTRACT ONLY]
- Takes a partial point cloud and a library of canonical meshes. A graph-conditioned **flow-matching** model *samples* configurations for each candidate mesh, and the samples are ranked by how well they fit the observation. — [arXiv 2610.16293](https://arxiv.org/abs/2610.16293)
- Garment identification from a single self-occluded view: 15/22 correct, vs 8/22 for a deterministic graph estimator. — [arXiv 2610.16293](https://arxiv.org/abs/2610.16293)
- Localising occluded grasp targets: mean error 8.3 cm, vs 17.0 cm for dense descriptor matching. It is evaluated on DexGarmentLab, not VR-Folding. Project page: clothatlas.github.io. — [arXiv 2610.16293](https://arxiv.org/abs/2610.16293)

**ClothCode (Yingdong Ru, … Gerardo Aragon Camarasa; arXiv Oct 2026)** [ABSTRACT ONLY]
- Uses residual vector-quantised patch tokens and Masked Generative Transformers, for both state estimation and action-conditioned dynamics. — [arXiv 2610.14200](https://arxiv.org/abs/2610.14200)
- Reported gains: 26.6% lower mean displacement error for state estimation and 37.0% lower for dynamics, vs the strongest baselines. — [arXiv 2610.14200](https://arxiv.org/abs/2610.14200)
- Dynamics inference: 16.7 ms per window vs 556.2 ms for diffusion. Real-world fold/flatten success rises from 56.7% to 78.9%. — [arXiv 2610.14200](https://arxiv.org/abs/2610.14200)
- Its baselines include UniClothDiff, GarmentNets and MEDOR. — [ClothCode PDF](https://arxiv.org/pdf/2610.14200)

**RaggeDi (2024)** [ABSTRACT ONLY]
- Diffusion-based state estimation for rags, sheets and towels, framed as image generation. — [arXiv 2409.11831](https://arxiv.org/abs/2409.11831)

**UniGarmentManip (Ruihai Wu, Haoran Lu, Yiyan Wang, Yubo Wang, Hao Dong; CVPR 2024)**
- Learns self-supervised, category-level dense point correspondence across deformations (from self-play) and across garments (from skeleton keypoints). Its output is correspondence for visible points, not a completion of hidden ones. Project page: warshallrho.github.io/unigarmentmanip. — [arXiv 2405.06903](https://arxiv.org/html/2405.06903v1)

**Cloth Funnels (Alper Canberk, Cheng Chi, Huy Ha, Benjamin Burchfiel, Eric Cousineau, Siyuan Feng, Shuran Song)**
- A canonicalised-alignment policy that reduces the configuration space before folding. It is a manipulation policy, not a state estimator. — [arXiv 2210.09347](https://arxiv.org/abs/2210.09347); [code](https://github.com/real-stanford/cloth-funnels)
- Venue: listed as ICRA 2023 (pp. 5872–5879) in BibTeX; I found no evidence for CoRL. — [researchr](https://researchr.org/publication/CanberkCHBCFS23)

### Inferences
- **Best ensemble-member source:** methods that *sample*, i.e. UniClothDiff's DPM, ClothAtlas's flow matching and the EPFL guided diffusion.
  - Several samples per frame could be drawn and mapped to the 225 particles through canonical/UV coordinates. They could then be injected as replacement ensemble members, or used to inflate the ensemble along directions the prior considers plausible.
  - That would target the "wrong layer" failure: if layer-swap modes appear among the samples, the filter's likelihood can choose between them. A single mean completion cannot do that.
- **Pseudo-observation for far-hidden particles:** the EPFL UV-diffusion output looks the most usable. Its 0.77 cm Chamfer on Shirt folding is smaller than typical particle spacing.
  - Feed it into the EnKF as a pseudo-observation only for particles more than k spacings from visible cloth, with a large, learned observation noise.
  - Chamfer and A3cm do not measure layer correctness directly, so its benefit for layer assignment needs testing.
- **Mapping to particles:** GarmentTracking's per-point NOCS gives a natural particle-to-canonical index map. The ISP UV front/back panel assignment is effectively a *side label*, a cue that could seed layer hypotheses (front panel vs back panel).
- **Caveat:** all these numbers are on VR-Folding *sim* or CLOTH3D. The user's "real-motion" data may show a gap like the one MEDOR reports.

### Gaps
- None of the verified papers reports a metric for layer or z-order correctness of hidden regions.
- Code or weights not confirmed for: UniClothDiff, ClothAtlas, ClothCode (only an anonymous supplement link).
- Full method details of ClothAtlas and ClothCode were not read (abstracts only).
- No VR-Folding numbers found for UniClothDiff, ClothAtlas or ClothCode.

## 2. Garment-specific structure: sewing-pattern coordinates, symmetry, category templates

### Takeaway
Sewing-pattern (UV panel) coordinates are the most mature structured prior: they turn completion into 2D inpainting, and they come with a front/back panel label per point. Symmetry is mainly documented as a *source* of error (front/back flips, rotational symmetry of skirts) that temporal context removes. I found no work that uses left/right sleeve symmetry as an explicit hard constraint for hidden parts.

### Cited Findings
- **ISP-based methods** assign each observed point to a front or back panel and complete the panels in 2D UV space with a diffusion prior. — [arXiv 2405.10934](https://arxiv.org/html/2405.10934v2); [arXiv 2602.24043](https://arxiv.org/html/2602.24043v1)
- **Symmetry as a failure mode:**
  - GarmentNets confuses the front side with the back. GarmentTracking resolves this with the previous frame's NOCS as a positional embedding. — [arXiv 2303.13913](https://arxiv.org/html/2303.13913v2)
  - Correspondence metrics are unreliable for skirts because of rotational symmetry. — [arXiv 2405.10934](https://arxiv.org/html/2405.10934v2)
- **Category templates:**
  - UniClothDiff conditions on a canonical template mesh. — [arXiv 2503.11999](https://arxiv.org/html/2503.11999v2)
  - ClothAtlas conditions on a library of canonical meshes with persistent vertex IDs, and supports new meshes without retraining. — [arXiv 2610.16293](https://arxiv.org/abs/2610.16293)
  - UniGarmentManip uses skeleton keypoints for cross-garment correspondence. — [arXiv 2405.06903](https://arxiv.org/html/2405.06903v1)

### Inferences
- For the fold-grammar bank, the front/back panel label is a cheap, verifiable layer cue. Under a single fold, a hidden flap lying on the "back panel" side of the crease (in UV) should be on the opposite layer from its visible mirror partner. That is consistent with the planned reflection template.
- Temporal identity (previous-frame canonical coordinates) is what removed symmetric flips in GarmentTracking. The EnKF's own particle identities play the same role, so it is the *long-hidden* regions, where identity information decays, that need the prior.

### Gaps
- No source found that uses left/right sleeve mirror symmetry explicitly to constrain an occluded sleeve during tracking.

## 3. Inferring hidden motion from visible motion (deformation propagation, motion fields, non-rigid SLAM)

### Takeaway
OcclusionFusion (CVPR 2022) is the closest precedent. It is a learned LSTM-GNN that infers motion for occluded nodes from visible-node motion and history, and it outputs a per-node *confidence*. That maps almost directly onto an EnKF: the mean becomes a forecast or pseudo-observation, and the confidence becomes its variance. Classical embedded deformation / ARAP is only a local-rigidity regulariser, and it is weak far from data, which matches the user's distance-dependent error.

### Cited Findings
- **OcclusionFusion (Wenbin Lin, Chengwei Zheng, Jun-Hai Yong, Feng Xu; CVPR 2022)**
  - Visible-region motion is estimated first. An LSTM-involved GNN then uses it plus temporal information to infer motion in occluded regions.
  - A probabilistic output model gives a per-motion confidence, which is used to filter untrustworthy motion.
  - It is reported to beat single-view real-time methods "by a large margin" on long sequences, and it cannot handle topology change.
  - Project page: wenbin-lin.github.io/OcclusionFusion; no code link seen.
  — [arXiv 2203.07977](https://arxiv.org/abs/2203.07977); [CVPR paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Lin_OcclusionFusion_Occlusion-Aware_Motion_Estimation_for_Real_Time_Dynamic_3D_Reconstruction_CVPR_2022_paper.pdf)
- **Embedded deformation (DynamicFusion lineage):** nodes are sampled on the surface, each with an affine transform. ARAP-inspired rigidity is used only as a regulariser, so occluded regions get no motion observations. — [arXiv 1905.10290](https://arxiv.org/pdf/1905.10290); [OcclusionFusion](https://arxiv.org/pdf/2203.07977)
- **Action-conditioned tracking** (Huang et al., ICRA 2023) uses a dynamics model to carry occluded regions forward. This is from a snippet only and was not verified. — [arXiv 2302.09502](https://arxiv.org/pdf/2302.09502)
- **DMap** propagates visible-to-hidden consistency over time with velocity and acceleration guidance inside the diffusion sampler. — [arXiv 2602.24043](https://arxiv.org/html/2602.24043v1)

### Inferences
- An OcclusionFusion-style learned propagator could be trained on VR-Folding: the input would be visible-particle displacements plus particle history, and the output a mean and variance for each hidden particle. This is a direct, testable way to get distance-aware uncertainty, which the EnKF currently lacks.
- ARAP or embedded deformation alone will not fix wrong-layer errors, because two layers of a fold are each locally rigid. The prior has to carry discrete layer information.

### Gaps
- No quantitative OcclusionFusion numbers were captured.
- I found no cloth-specific learned hidden-motion propagator evaluated on VR-Folding.

## 4. Folding-specific predictors: can action-conditioned or fold-outcome models predict hidden layer order?

### Takeaway
Action-conditioned cloth dynamics models (UniClothDiff's DDM, ClothCode, MeshPriorDiT, MEDOR/VCD) predict the full mesh after an action, so they implicitly predict which part ends up on top. Policy papers (FabricFlowNet, SpeedFolding, Cloth Funnels) do not output a hidden-state prediction. Layer-order errors are explicitly documented as a known failure in mesh/voxel predictors.

### Cited Findings
- **UniClothDiff DDM:** about 10x lower long-horizon error than GNN baselines on T-shirts. — [arXiv 2503.11999](https://arxiv.org/html/2503.11999v2)
- **MeshPriorDiT (Zihang Wang et al., arXiv Aug 2026)** [ABSTRACT ONLY]
  - An action-conditioned mesh GNN predicts a reference trajectory, and a residual DiT trained with flow matching adds the corrections.
  - Global MSE over 15-step rollouts is 43.42% lower than GNN-only.
  - No code link was found.
  — [arXiv 2608.26766](https://arxiv.org/abs/2608.26766)
- **ClothCode** predicts action-conditioned dynamics in token space (16.7 ms per window) and is used in MPC for folding. [ABSTRACT ONLY] — [arXiv 2610.14200](https://arxiv.org/abs/2610.14200)
- **Documented layer-order failures:**
  - A voxel-to-mesh estimator sometimes predicts the wrong layer order. Because cloth is thin, shapes that differ only in layer order have very similar vertex positions. — [arXiv 2103.08137](https://arxiv.org/pdf/2103.08137)
  - PointNet++ could not tell whether a fold was above or below the rest of the cloth. The authors switched to a high-resolution image network, because the cue is a subtle depth change where layers meet. — [NSF PAR 10400253](https://par.nsf.gov/servlets/purl/10400253)
- **FabricFlowNet (Weng et al., CoRL 2021):** a goal-conditioned flow-based policy, with no hidden-state prediction. — [arXiv 2111.05623](https://arxiv.org/pdf/2111.05623)
- **SpeedFolding (Avigal et al., 2022):** 93% folding success, 30–40 folds per hour. It is a policy, not a state estimator. — [arXiv 2208.10552](https://arxiv.org/pdf/2208.10552)
- **Tactile layer counting** (DenseTact, ReSkin) classifies the number of grasped layers, not visual depth order. — [arXiv 2409.09849](https://arxiv.org/pdf/2409.09849); [arXiv 2207.11196](https://ar5iv.labs.arxiv.org/html/2207.11196)

### Inferences
- **Layer-swap hypotheses are near-degenerate in position space.** Shapes with different layer order are close in vertex positions (arXiv 2103.08137), so a Gaussian EnKF update on positions alone will struggle to separate them.
  - This argues for discrete fold or layer hypotheses, i.e. the fold-grammar bank run as a multiple-model or mixture filter, scored by edge or depth-discontinuity cues where layers meet.
  - This is the cue the NSF PAR paper found necessary.
- **Hand pose as an action:** VR-Folding records hand poses, so an action-conditioned dynamics model (DDM / MeshPriorDiT style) could be conditioned on grasp points to forecast which flap goes on top. That gives a prior on layer order per fold event.

### Gaps
- No paper found that predicts or evaluates hidden layer order (z-order) as an explicit output.
- No fold-outcome classifier for VR-Folding found.

## 5. Combining a learned shape prior with a Bayesian filter (proposal, pseudo-observation, initialisation): precedents

### Takeaway
There are general precedents for learned proposals in particle filters: conditional normalising-flow proposals, and learned priors in annealed particle filters for body tracking. In cloth, the closest analogues are deterministic: MEDOR's test-time optimisation and action-conditioned tracking. ClothAtlas's "sample-then-score" is effectively an importance-sampling scheme. I found no published cloth work that injects a generative garment prior into a Kalman or ensemble filter.

### Cited Findings
- **Conditional normalising-flow proposals for differentiable particle filters (Chen & Wen, arXiv 2107.00488)**
  - The authors argue that proposals built only from the dynamic model ignore the latest observation and risk weight degeneracy.
  - They test on visual tracking.
  — [arXiv 2107.00488](https://arxiv.org/pdf/2107.00488)
- **Gall et al. (2006)** learn a prior over body-pose state (with correlations) from training samples and integrate it into an annealed particle filter for multi-view body tracking (18 DOF). — [Gall AVC 2006](https://cvai.cit.tum.de/_media/spezial/bib/gall_avc06.pdf)
- **Normalising-flow pose priors** are used in optimisation-based body fitting, not filters. — [Neural Human Pose Prior, arXiv 2507.12138](https://arxiv.org/html/2507.12138v1); [Zanfir et al., arXiv 2003.10350](https://arxiv.org/pdf/2003.10350); [HuProSO3, arXiv 2404.05675](https://arxiv.org/html/2404.05675v1)
- **ClothAtlas** samples many completions per candidate mesh with flow matching and scores each by fit to the visible observation. [ABSTRACT ONLY] — [arXiv 2610.16293](https://arxiv.org/abs/2610.16293)
- **OcclusionFusion's** per-node confidence filters unreliable hidden-region motion. — [arXiv 2203.07977](https://arxiv.org/abs/2203.07977)

### Inferences
Concrete options for the user's EnKF, from cheapest to most involved:
- **(a) Pseudo-observation:** EPFL/DMap-style UV-diffusion completion is applied only to far-hidden particles, with noise that grows with distance and time hidden.
- **(b) Ensemble refresh:** replace the worst-weighted or most-diverged members with samples from a generative estimator (UniClothDiff, ClothAtlas style) conditioned on the current partial cloud.
- **(c) Mixture or multiple-model EnKF:** one sub-ensemble per fold-grammar or layer hypothesis, weighted by observation likelihood. This mirrors ClothAtlas's sample-and-rank.
- **(d) Proposal:** a learned propagator (OcclusionFusion style) supplies the forecast mean and spread for hidden particles in place of the generic dynamics.

These are design inferences, not results from the literature.

### Gaps
- No precedent found for a generative garment or cloth prior inside an EnKF or particle filter specifically.
- No hand-tracking-filter-with-learned-prior paper was retrieved in this pass.

## 6. Reported accuracy on VR-Folding and code availability (summary)

### Takeaway
Only three methods have verified VR-Folding Shirt-folding numbers: GarmentNets, GarmentTracking and Li et al. 2024. Li et al. leads by a wide margin and has public code.

### Cited Findings
- **Shirt Folding, VR-Folding:**

  | Method | A3cm | Chamfer |
  |---|---|---|
  | GarmentNets | 0.8% | 1.58 cm |
  | GarmentTracking | 29.8% | 1.16 cm |
  | Li et al. 2024 | 84.7% | 0.77 cm |

  — [arXiv 2405.10934](https://arxiv.org/html/2405.10934v2); [arXiv 2303.13913](https://arxiv.org/html/2303.13913v2)
- **Code:**
  - GarmentTracking: [garment-tracking.robotflow.ai](https://arxiv.org/html/2303.13913v2)
  - Li et al.: github.com/liren2515/GarmentFolding ([source](https://arxiv.org/html/2405.10934v2))
  - DMap: github.com/kasvii/DMap ([source](https://arxiv.org/html/2602.24043v1))
  - Cloth Funnels: [github.com/real-stanford/cloth-funnels](https://github.com/real-stanford/cloth-funnels)
  - SpeedFolding: pantor.github.io/speedfolding ([source](https://arxiv.org/pdf/2208.10552))
  - UniClothDiff: project page only ([source](https://arxiv.org/html/2503.11999v2))
  - ClothAtlas: project page only ([source](https://arxiv.org/abs/2610.16293))

### Inferences
- A3cm (fraction of points within 3 cm) on VR-Folding is a good proxy for comparing against the user's hidden-particle error, after converting particle spacing to cm.

### Gaps
- No per-visibility (hidden-only) breakdown is reported by any of these papers. Their metrics are over the whole garment, so their hidden-region accuracy is unknown.
