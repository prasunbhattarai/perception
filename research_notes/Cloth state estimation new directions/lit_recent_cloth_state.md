# Recent work (2024 – Dec 2026) on full 3-D cloth / garment state estimation under folding and self-occlusion

Scope note: written 3 Dec 2026. About 17 tool calls (searches plus primary-source fetches). Every number below was read from
the arXiv abs or HTML page given. Where only the abstract page was read, this is stated. Papers in the brief's
"already covered" list (ClothAtlas, Guided Deformation Prior, GaPT-DAR, GarmentTracking, etc.) are only mentioned
when there is a new fact. All 2026 items below are **arXiv preprints with no peer-reviewed venue stated**, unless
marked otherwise.

Correction to the assignment: VR-Folding was introduced in **"GarmentTracking: Category-Level Garment Pose Tracking"**
(Xue et al., CVPR 2023), not in a paper titled "Unifying Correspondence, Pose and NeRF…". The GarmentTracking paper says:
"We propose a large-scale garment manipulation dataset named VR-Folding for pose tracking"; 9,767 videos, 790K
multi-view RGB-D frames, from CLOTH3D garments — [CVPR open access](https://openaccess.thecvf.com/content/CVPR2023/papers/Xue_GarmentTracking_Category-Level_Garment_Pose_Tracking_CVPR_2023_paper.pdf); [arXiv 2303.13913](https://arxiv.org/abs/2303.13913v2).
I did not verify the other title.

## Q1. What are the newest methods, and which handle folded or self-occluded states?

### Takeaway
Five new lines appeared between Jun and Dec 2026:
- **Generative full-mesh state estimators**: ClothCode (Oct 2026), which builds on UniClothDiff (2025).
- **A generative layered world model**: ClothCast (22 Nov 2026).
- **Monocular 4-D garment flow on a body**: DefO-Flow (2 Dec 2026).
- **Simulator-in-the-loop real-to-sim**: 2606.24552.
- **Shell or spring-mass digital twins from multiview video**: HermiteTwin (20 Nov 2026), PhysTwin follow-ups.

All of them handle occlusion only through learned priors or simulation. None reports a filtered, calibrated estimate of
hidden cloth over a long manipulation sequence on VR-Folding.

### Cited Findings

**ClothCode** (arXiv 2610.14200, v1 9 Oct 2026, Univ. Glasgow; Ru, Zhuang, Fan, He, Audonnet, Aragon-Camarasa; preprint) — [arXiv HTML](https://arxiv.org/html/2610.14200)
- **Representation.** The garment is split into 128 fixed material-aligned patches. Each patch is tokenised with two-level residual VQ (512 codes per level, 64-D latent).
- **State estimation.** A masked generative transformer takes a partial point cloud and predicts all patch tokens plus a centroid residual. It refines over 4 confidence-guided iterations.
- **Dynamics.** A second masked transformer uses 3 context frames plus the end-effector trajectory and predicts 10 future frames in one pass. Planning is CEM-MPC.
- **Data.** Own Isaac Sim data: fabric sheet, T-shirt and sweater templates; 16,800 action instances; 134,400 trajectories. Occlusion is simulated by rendering the gripper and forearm, plus depth noise and point dropout.
- **State estimation, Table II (in-distribution split, mean distance error in cm).** ClothCode vs UniClothDiff:

  | Garment | ClothCode | UniClothDiff |
  |---|---|---|
  | Fabric | 0.890 | 1.384 |
  | T-shirt | 1.211 | 1.973 |
  | Sweater | 1.452 | 1.665 |

  Action-OOD split: ClothCode 1.104 / 1.173 / 1.902 vs UniClothDiff 1.624 / 1.956 / 1.913. GarmentNets, MEDOR and a Transformer were also compared. The paper claims a 26.6% average reduction.
- **Dynamics, Table I (ID split, cm).** ClothCode 0.730 / 0.674 / 0.653 vs UniClothDiff 1.172 / 1.014 / 0.979. Speed: 16.7 ms vs 556.2 ms per window.
- **Real Baxter MPC, Table III.** 78.9% overall success vs 56.7% when both modules come from UniClothDiff.
- **No error is reported on occluded vertices.** No VR-Folding, ClothesNet or GarmentLab results.
- **Code.** Anonymous project page (anonymous.4open.science/r/ClothCode-DE32) with "further results and videos" and the dataset. A code release is not stated.

**UniClothDiff / "Diffusion Dynamics Models with Generative State Estimation for Cloth Manipulation"** (arXiv 2503.11999, Mar 2025; Tian, Li, Ai, Yuan, Huang, Su, UCSD/Hillbot; the HTML v1 page names no venue) — [arXiv HTML](https://arxiv.org/html/2503.11999v1)
- **Method.** A conditional DDPM (ViT with cross-attention to point-cloud patch tokens) outputs full mesh vertex positions. It is conditioned on the canonical template mesh and a single-view partial point cloud.
- **How hidden parts are recovered.** By the learned prior only ("imagines" unobserved geometry). The perception model uses no temporal history. The dynamics model uses 3 past states plus the action to predict 5 future frames.
- **Table I (units ×10⁻¹).**
  - T-shirt, sim: DPM MSE 2.76±0.19, CD 3.22±0.41, EMD 1.95±0.56. TRTM: MSE 6.30±0.45, CD 5.15±0.96. GarmentNets: MSE 18.6±1.35.
  - Real T-shirt: CD 2.17±0.28, EMD 1.88±0.61.
- **Inconsistency.** The dataset size is given as 200K in the introduction and 500K in Sec. IV-C.
- **Code.** None linked on that page.

**ClothCast: Generative Cloth World Modeling under Partial Observability** (arXiv 2611.29369, v1 22 Nov 2026, Univ. Minnesota; Hu, Song, Zhou, Kushwaha, Chandirasekar, Zhu-Tian; preprint) — [arXiv HTML](https://arxiv.org/html/2611.29369)
- **Inputs.** One RGB-D frame at t0, the camera pose, the robot model, and planned gripper trajectories. No mesh and no material parameters.
- **Stage 1.** A generative model predicts a **layered depth image with up to 4 cloth surfaces** at t0, plus a visible-cloth mask. The prediction is scale-aligned to observed depth by least squares.
- **Stage 2.** Point motion = a blended rigid prior (points move with the gripper that holds them) + a residual from a video-diffusion point-flow model. Windows are 21 frames (2 s), and each chains from the previous window's predicted points.
- **Memory.** No persistent belief over the cloth.
- **After release.** A hand-designed settling step replaces learned motion.
- **Uncertainty.** Each forecast is a single diffusion sample. There is no uncertainty or calibration analysis.
- **Data.** ClothCastBench: 10,000 simulated dual-arm episodes (PhysTwin-derived kernels; sheets, T-shirts, shirts, pants; split 9,484/516). Real: 418 episodes with WidowX arms and a D455 camera, with no hidden ground truth.
- **Table 2 (visible-geometry Chamfer, mm, 492 test episodes).** ClothCast 14.0 overall (8.2 at 1 s, 16.2 at the last frame) vs Flex-π 35.6 vs DepthWorld 61.1. Coverage 0.89.
- **Table 4 (occluded / hidden-layer evaluation).** This is one of the few papers that reports one:
  - Full-geometry Chamfer: 16.4 mm with the surface layer only, 13.4 mm with all 4 layers.
  - Occluded cloth to nearest predicted point: 14.2 mm (surface only) vs 9.4 mm (all layers).
  - Hidden-layer points to nearest ground-truth cloth: 15.2 mm.
  - Paired difference: 3.0 mm (95% CI 2.9–3.1).
- **Authors' caveat.** Hidden-layer points "do not reliably appear where hidden cloth is revealed".
- **Ablation (Table 5).** The rigid prior alone gives 21.2 mm vs 14.5 mm for the full model, on 50 episodes.
- **Real data (Table S8).** 35.3 mm vs 44.9 mm for the rigid prior alone, measured against sensor depth.
- **Code.** The paper says ClothCastBench is released. I found no URL in the text I could read.

**DefO-Flow: Monocular 4D Garment Reconstruction with Shape and Deformation Flows** (arXiv 2612.03960, 2 Dec 2026, EPFL; You, Welschinger, Li, Stella, Heinimann, Fua; preprint) — [arXiv HTML](https://arxiv.org/html/2612.03960)
- **Scope.** Worn garments on a body, not tabletop folding.
- **Shape flow.** Uses a TRELLIS.2-based flow to produce a canonical A-pose mesh, from normals of selected frames fused onto canonical canvases.
- **Deformation flow.** A mesh U-Net propagates *partial displacement constraints* (from pixel-to-surface correspondences and depth) to unseen regions. It is conditioned on the posed body mesh.
- **Temporal handling.** Frames are solved independently. Temporal coherence comes only from a guidance term that penalises abrupt vertex motion. There is also a geometric term that penalises wrong layer ordering.
- **Data.** Own synthetic DefO-Garment: 4,522 sequences, about 9.6M frames.
- **Table 1 (Chamfer mm / normal consistency).** T-shirt 7.71/0.881, trousers 7.98/0.891. Runtime 35 s/frame.
- **Occluded-region error.** Only *relative* changes, in Fig. 8(b). Removing body conditioning "especially increases occluded-region error".
- **Code.** Not stated in the part I read.

**Enabling Robust Cloth Manipulation via Inference-Time Simulator-in-the-Loop Refinement** (arXiv 2606.24552, v1 23 Jun 2026, v2 24 Sep 2026; Liu, Li, …, Shi; preprint; abstract only read) — [arXiv abs](https://arxiv.org/abs/2606.24552)
- A real-to-sim module, trained only on synthetic FLASH-simulator data, maps a **single RGB image** to a simulation-ready cloth state using learnable canonical tokens.
- MPPI planning runs on a sparse-mesh rollout backend.
- No state-estimation numbers in the abstract.

**HermiteTwin** (arXiv 2611.27282, 20 Nov 2026; Zhang, Huang, Shen, Liu, Ren; preprint; abstract only read) — [arXiv abs](https://arxiv.org/abs/2611.27282)
- A bicubic Hermite shell digital twin built from **multiview video** of robot manipulation.
- Parameters are fitted with CMA-ES, then adjoint refinement. A Gaussian appearance model sits on top.
- The abstract claims it beats a spring-mass twin (PhysTwin-type) on real cloth and foam. No numbers or code in the abstract.

**PhysTwin** (arXiv 2503.17973, Jiang et al.; listed in the literature as ICCV 2025) — [arXiv](https://arxiv.org/abs/2503.17973)
- A spring-mass + 3DGS twin from **three-view** RGB-D video. Cloth is among its objects.
- Follow-ups use its data (AIM, arXiv 2610.07116; Agentic Real2Sim, 2607.19190). Of these, only the titles and search snippets were seen.

**CloDS** (arXiv 2602.01844 v3, Mar 2026; Zhan, Li et al., Renmin Univ.; the page refers to the ICLR Code of Ethics, but the HTML I read does not confirm acceptance) — [arXiv HTML](https://arxiv.org/html/2602.01844)
- **Method.** Mesh-attached "Spatial Mapping Gaussian Splatting" from **multiview video**. Self-occlusion is handled by "dual-position opacity modulation": an MLP sets opacity from both world and mesh positions, so regions unseen in frame 0 do not become transparent. A MeshGraphNet is then trained on the recovered meshes.
- **Table 2 (node RMSE).**

  | Model | Viewed interp. | Unviewed interp. |
  |---|---|---|
  | CloDS | 0.1321 | 0.1399 |
  | Mesh-supervised MGN | 0.1286 | 0.1358 |

- **No occluded-region metric.**
- **Code.** [github.com/whynot-zyl/CloDS](https://github.com/whynot-zyl/CloDS).

**Cloth-Splatting** (arXiv 2501.01715; CoRL 2024; Longhini et al.; abstract only read) — [arXiv abs](https://arxiv.org/abs/2501.01715)
- A prediction–update loop: an action-conditioned dynamics forecast, corrected by gradient-based RGB rendering loss through mesh-attached 3DGS.
- Code at [kth-rpl.github.io/cloth-splatting](http://kth-rpl.github.io/cloth-splatting).

**Spatio-Temporal Garment Reconstruction Using Diffusion Mapping via Pattern Coordinates** (arXiv 2602.24043, v1 27 Feb 2026, v2 25 Aug 2026; You, Li, Dumery, Cao, Li, Fua; preprint; abstract only read) — [arXiv abs](https://arxiv.org/abs/2602.24043)
- A UV / sewing-pattern diffusion prior with spatio-temporal test-time guidance.
- "Analytic projection-based constraints" keep visible geometry and enforce "coherent completion in occluded areas over time".
- Worn garments. The representation is single-layer: per the search snippet, multi-layer is listed as a limitation.

**Robustness without Wrinkles** (arXiv 2606.14188; search snippet only) — [arXiv](https://arxiv.org/html/2606.14188v1)
- Perception fits a spline to the visible boundary and extends it into the occluded part using the known cloth length. Not verified beyond the snippet.

### Inferences
- The field is converging on: **canonical template + generative prior (diffusion / masked tokens / flow) + action-conditioned dynamics**. That is structurally our system's forecast step, but most of these methods are single-shot estimators, not recursive filters.
- **ClothCode** is the most direct new competitor for a T-shirt state estimator. Its T-shirt error (about 1.2 cm mean distance error on all vertices, in its own simulator) is not comparable with our hidden-only median of about 2.6 cm on VR-Folding.
- **PhysTwin / HermiteTwin / CloDS** all need multiview video. Our setting has a single camera.

### Gaps
- I could not confirm code release for ClothCode, ClothCast or DefO-Flow.
- I did not open the full texts of HermiteTwin, 2606.24552, 2602.24043, AIM or EgoPhys (2606.16202), so their numbers are missing.

## Q2. Which papers explicitly model layers, layer order or fold structure?

### Takeaway
**ClothCast** is the only new robot-cloth paper I found with an explicit multi-layer representation: a layered depth image with up to 4 surfaces. It is also the only one that reports hidden-layer error, and its own analysis says the hidden layers it predicts are not well placed.

Layer-order machinery otherwise lives in clothed-human work (DefO-Flow's ordering penalty, DAMA, ReMu, ReLoo), where the layers are body / garment, not folds of one garment.

### Cited Findings
- **ClothCast: layered depth image with up to 4 cloth surfaces, Table 4 numbers above** — [arXiv 2611.29369](https://arxiv.org/html/2611.29369)
- **DefO-Flow: a geometric guidance term penalising incorrect layer ordering** — [arXiv 2612.03960](https://arxiv.org/html/2612.03960)
- **Clothed-human layer methods** (from the search snippet; abstracts not opened) — [DAMA 2605.21001](https://arxiv.org/pdf/2605.21001), [ReMu 2508.01381](https://arxiv.org/pdf/2508.01381), [ReLoo 2409.15269](https://arxiv.org/html/2409.15269v2)
  - DAMA enforces layer order by construction with a positive normal offset.
  - ReMu removes penetrations after the fact.
  - ReLoo sorts samples by depth in a multi-layer volume render.
- **MEDOR (2022)** found that PointNet++ struggles to tell whether a fold lies above or below, and that this depends on subtle depth changes at layer boundaries — [arXiv 2206.02881](https://arxiv.org/pdf/2206.02881)
- **ClothCode does not model folds explicitly.** Fold preservation is shown only qualitatively (Fig. 4) — [arXiv 2610.14200](https://arxiv.org/html/2610.14200)

### Inferences
- Our non-crossing (layer-side memory) constraint does not appear to have a direct counterpart in recent robot-cloth estimators.
- ClothCast's DefO-Flow-style ordering penalty and DAMA's normal-offset construction are the closest prior art and should be cited.

### Gaps
- I did not find a paper that tracks the layer order of a single folded garment over time, with ground-truth evaluation. Absence from about 10 searches is not proof that none exists.

## Q3. Which use temporal history to infer hidden cloth, and how?

### Takeaway
The main approaches are:
- **Short-window context**: ClothCode (3 frames), UniClothDiff (3 states).
- **Chained diffusion windows**: ClothCast.
- **Test-time guidance for smoothness**: DefO-Flow, 2602.24043.
- **Predict-then-correct by render loss**: Cloth-Splatting.
- **Fitting simulation parameters to whole videos**: PhysTwin, HermiteTwin, CloDS.
- **Multi-hypothesis weighting over a garment library**: ClothAtlas, already covered.

None uses an ensemble or Bayesian filter with calibrated uncertainty for hidden particles over long sequences.

### Cited Findings
- **ClothCode**: 3 context frames + end-effector trajectory → 10 future frames — [arXiv 2610.14200](https://arxiv.org/html/2610.14200)
- **ClothCast**:
  - Uses a rigid gripper-carried prior plus a diffusion residual, chained over 2 s windows, with no persistent belief.
  - The rigid prior alone gives 21.2 mm vs 14.5 mm for the full model (Table 5).
  - [arXiv 2611.29369](https://arxiv.org/html/2611.29369)
- **DefO-Flow**: frames solved independently, plus a guidance term for temporal coherence — [arXiv 2612.03960](https://arxiv.org/html/2612.03960)
- **Cloth-Splatting**: action-conditioned forecast + 3DGS RGB correction — [arXiv 2501.01715](https://arxiv.org/abs/2501.01715)
- **ClothAtlas (new detail from the search snippets)**:
  - Approximates the joint posterior over garment identity and configuration with weighted candidate configurations, and reports the highest-weight one.
  - States that once a point is occluded "nothing in the observation determines where it went".
  - [arXiv 2610.16293](https://arxiv.org/abs/2610.16293v1); [project page](https://clothatlas.github.io/)

### Inferences
- ClothCast's finding that a **gripper-carried rigid prior** gets you most of the way (21.2 mm alone vs 14.5 mm) agrees with our finding that hidden cloth is carried and locally rigid.
- Its learned residual over that prior is a candidate forecast design for us.

### Gaps
- I found no recent paper reporting calibrated uncertainty (coverage) for hidden cloth vertices.

## Q4. Results on VR-Folding, ClothesNet, GarmentLab, Flat'n'Fold, RGBench

### Takeaway
None of the new 2026 papers I opened reports VR-Folding, ClothesNet, GarmentLab or Flat'n'Fold numbers. Each uses its own simulator benchmark:
- ClothCode: Isaac Sim.
- ClothCast: ClothCastBench.
- DefO-Flow: DefO-Garment.
- UniClothDiff: SAPIEN.

### Cited Findings
- **ClothCast** cites VR-Folding only in related work, not in experiments — [arXiv 2611.29369](https://arxiv.org/html/2611.29369)
- **ClothCode** does not mention VR-Folding, ClothesNet or GarmentLab — [arXiv 2610.14200](https://arxiv.org/html/2610.14200)
- **GarmentTracking (CVPR 2023)**: A3cm on Shirt Folding is 29.0% vs 0.8% for GarmentNets — [CVPR paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Xue_GarmentTracking_Category-Level_Garment_Pose_Tracking_CVPR_2023_paper.pdf)
- **SOTA2 aggregator** lists top VR-Folding folding entries of A3 84.7 (shirt) / 75.9 (pants), tagged 2024.05 and probably Guided Deformation Prior. This is **unverified secondary data** — [SOTA2](https://www.sota2.com/research/sota/folding-on-vr-folding-1-0-test)
- **Flat'n'Fold**:
  - 1,212 human and 887 robot demonstrations, 44 garments, 8 categories.
  - Benchmarks only grasp-point prediction and subtask decomposition. No hidden-geometry ground truth.
  - About 2 TB, released on request.
  - No 2026 papers reporting results on it were found.
  - [arXiv 2409.18297](https://arxiv.org/abs/2409.18297v1); [Glasgow repository](https://researchdata.gla.ac.uk/1881/)
- **New 2026 datasets**:
  - **FoldNet++** (arXiv 2609.12433, CoRL 2026 per the arXiv comment): 120K synthetic T-shirt episodes, 1K T-shirts, 6 embodiments, semantic keypoints. Whether full mesh / hidden ground truth is released is not stated on the abs page — [arXiv abs](https://arxiv.org/abs/2609.12433)
  - **ClothCastBench**: simulated, with multi-layer ground truth; real part has no hidden ground truth — [arXiv 2611.29369](https://arxiv.org/html/2611.29369)
  - **ClothDojo** (arXiv 2611.01190): a bimanual flattening/folding benchmark with a fold-quality score. Not opened — [arXiv](https://arxiv.org/pdf/2611.01190)

### Inferences
- The brief's claim still stands as far as I found: no public **real** dataset has folds + actions + hidden-layer ground truth.
- FoldNet++ and ClothCastBench add large **simulated** sources with full meshes.

### Gaps
- GaPT-DAR's exact VR-Folding numbers were not re-fetched (it is already covered).
- No RGBench, GarmentLab or ClothesNet state-estimation numbers were found in 2026 papers.

## Q5. Oct–Dec 2026 arXiv work, and code status of the top candidates

### Takeaway
Oct–Dec 2026 items found:
- ClothCode (9 Oct)
- ClothAtlas (Oct, already covered)
- AIM (2610.07116)
- ClothDojo (2611.01190)
- HermiteTwin (20 Nov)
- ClothCast (22 Nov)
- DefO-Flow (2 Dec)

Code is confirmed only for CloDS (GitHub) and Cloth-Splatting (project page).

### Cited Findings
- Dates and links are under Q1–Q4 above.
- **Code / release status:**

  | Method | Status |
  |---|---|
  | CloDS | [github.com/whynot-zyl/CloDS](https://github.com/whynot-zyl/CloDS) |
  | Cloth-Splatting | [kth-rpl.github.io/cloth-splatting](http://kth-rpl.github.io/cloth-splatting) |
  | ClothCode | Anonymous page with dataset; code not stated ([arXiv 2610.14200](https://arxiv.org/html/2610.14200)) |
  | ClothCast | "ClothCastBench is released"; no URL found in the readable text ([arXiv 2611.29369](https://arxiv.org/html/2611.29369)) |
  | HermiteTwin | No repository linked ([arXiv 2611.27282](https://arxiv.org/abs/2611.27282)) |

### Inferences
**What these methods solve that our system cannot:**
- (a) **Generating plausible full layered geometry from a single frame with no template**: ClothCast, ClothCode, 2606.24552. Our system needs the frame-0 template and history.
- (b) **Cross-garment generalisation via generative priors or garment libraries**: ClothCode covers T-shirt, sweater and sheet; ClothAtlas covers 22 real garments. This matches our RGBench failure on non-T-shirt garments.
- (c) **Identifying physical parameters from video**: PhysTwin, HermiteTwin, CloDS. Only with multiview capture.

**What our system does that none of them report:**
- Recursive filtering over long horizons.
- Per-particle calibrated uncertainty.
- Hidden-only error on VR-Folding real human motions.

### Gaps
- Search coverage of Oct–Dec 2026 is limited to about 10 web searches. arXiv listing pages were not browsed directly, so late-November / December papers may be missing.
- Maintenance status (commit activity) of the repositories was not checked.
