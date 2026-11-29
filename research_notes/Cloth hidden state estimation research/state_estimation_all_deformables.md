# Full-State Estimation and Tracking of Deformable Objects under (Self-)Occlusion, 2015-2026

Scope: methods that reconstruct or track the full configuration of deformable objects, including hidden or occluded parts. Covers cloth and garments, DLOs (rope and cable), bags, elastoplastics, surgical tissue, and general non-rigid SLAM. Each method is assessed on four axes: (a) hidden regions, (b) layer and crossing ambiguity, (c) correspondence and identity over time, (d) uncertainty.

Provenance note: items marked [BK] come from background knowledge, and their URLs were not re-fetched this session. Everything else was checked against the cited page during this session (Nov 2026).

---

## Cloth / garment full-state estimation (GarmentNets, GarmentTracking, MEDOR, ClothFunnels, ClothPose, UniGarment, newer generative methods) and their accuracy

### Takeaway
The dominant approach is a category-level canonical representation, either NOCS (Normalized Object Coordinate Space) or a template mesh. A network predicts the full garment, including occluded parts, from a partial point cloud, and the result is often refined at test time or tracked over frames. Accuracy is still modest: GarmentTracking gets about 3-5 cm correspondence error on folding and 8-16 cm on flattening. Since 2025 the field has moved to generative models (diffusion, flow-matching) that sample plausible hidden geometry. No vision-only method was found that explicitly estimates the layer stack of folded cloth.

### Cited Findings
**GarmentNets (Chi & Song, ICCV 2021)**
- Frames garment pose estimation as shape completion in a category-level canonical space (NOCS plus a canonical-space volumetric completion). This recovers the full configuration from a partial view and targets "extreme cases of self-occlusion, especially when folded or crumpled." — [GarmentNets arXiv 2104.05177](https://arxiv.org/abs/2104.05177); [project PDF](https://garmentnets.cs.columbia.edu/garmentnets.pdf)
- (c) Correspondence: NOCS coordinates give dense correspondence to the canonical garment. — [GarmentNets](https://ar5iv.labs.arxiv.org/html/2104.05177)
- Known weaknesses: symmetry ambiguity (front confused with back) and unstable per-frame predictions over long sequences, as reported by the GarmentTracking authors. — [GarmentTracking arXiv 2303.13913](https://arxiv.org/html/2303.13913v2)

**GarmentTracking and the VR-Folding dataset (Xue et al., CVPR 2023)**
- Dataset: 9,767 manipulation videos, 790K multi-view RGB-D frames, with full garment-pose and hand-pose annotation. It was collected in VR, with volunteers manipulating simulated garments. — [arXiv 2303.13913](https://arxiv.org/abs/2303.13913)
- Pipeline: NOCS predictor, then NOCS refiner, then warp-field mapper. The warp field outputs "the full configuration of the garment, including the occluded parts." Runs at 15 FPS on an RTX 3090, about 5x faster than GarmentNets. — [arXiv html](https://arxiv.org/html/2303.13913v2); [CVPR paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Xue_GarmentTracking_Category-Level_Garment_Pose_Tracking_CVPR_2023_paper.pdf)
- Folding results, GarmentTracking (GT init) vs GarmentNets. A3cm/A5cm are the fraction of frames under a 3 or 5 cm threshold; Dcorr and Dchamf are in cm.
  - Shirt: A3cm 29.8% vs 0.8%; A5cm 85.8% vs 21.5%; Dcorr 3.88 vs 6.40; Dchamf 1.16 vs 1.58
  - Pants: A5cm 94.0% vs 69.5%; Dcorr 3.26 vs 4.43
  - Top: A5cm 85.9% vs 53.8%; Dcorr 3.75 vs 5.19
  - Skirt: A5cm 71.3% vs 30.3%; Dcorr 4.61 vs 6.95 — [arXiv html](https://arxiv.org/html/2303.13913v2)
- Flattening is much harder. A10cm is the fraction of frames under 10 cm.
  - Shirt: A10cm 83.4% vs 59.4%; Dcorr 8.63 vs 10.54
  - Pants: Dcorr 8.97 vs 12.54
  - Skirt: A5cm 5.4% vs 0.1%; A10cm 39.4% vs 7.9%; Dcorr 16.09 vs 18.48
  - Initializing from a perturbed first frame (instead of GT) degrades results only slightly. — [arXiv html](https://arxiv.org/html/2303.13913v2)
- Limitations: no occlusion-specific experiments, real-world results are qualitative only, and the method needs first-frame initialization. — [arXiv html](https://arxiv.org/html/2303.13913v2)
- Code and data: https://garment-tracking.robotflow.ai — [arXiv](https://arxiv.org/abs/2303.13913)

**MEDOR (Huang, Lin, Held, RSS 2022), "Mesh-based Dynamics with Occlusion Reasoning for Cloth Manipulation"**
- Reconstructs the full cloth mesh, including self-occluded regions, from a single depth image. A GarmentNets-style canonical prediction is refined by test-time fine-tuning with self-supervised losses, because "GarmentNets alone was not robust enough." The mesh is then used by a learned mesh-based dynamics model for planning. — [arXiv 2206.02881](https://arxiv.org/abs/2206.02881)
- Outperforms methods that don't explicitly account for occlusion on flattening and canonicalization. — [arXiv 2206.02881](https://arxiv.org/abs/2206.02881)
- Follow-up "Seeing the Unseen: Closed-loop Occlusion Reasoning for Cloth Manipulation" (CMU) extends this to closed loop. — [CMU RI](https://publications.ri.cmu.edu/seeing-the-unseen-closed-loop-occlusion-reasoning-for-cloth-manipulation)
- A further follow-up fine-tunes on real data using pseudo-labels from a cloth tracker. — [NSF PAR](https://par.nsf.gov/servlets/purl/10433356); [Huang thesis](https://www.ri.cmu.edu/app/uploads/2022/08/zixuan_thesis.pdf)
- Project page: https://sites.google.com/view/occlusion-reason/home — [arXiv](https://arxiv.org/pdf/2206.02881)

**ClothPose (Xu et al., ICCV 2023)**
- Real-world garment-pose benchmark: 30K RGB-D frames from 2,400 clips of 600 garments in 10 categories. Ground truth comes from tracked markers. Prior baselines "struggle with highly large non-rigid deformation." — [ICCV 2023 paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Xu_ClothPose_A_Real-world_Benchmark_for_Visual_Analysis_of_Garment_Pose_ICCV_2023_paper.pdf)

**UniGarment / UniGarmentManip (Wu et al., CVPR 2024)**
- No perception paper titled "UniGarment" was found. UniGarmentManip learns category-level dense visual correspondence between garments to drive manipulation from few demonstrations. That gives (c) correspondence, but it is not a full-state reconstruction. — [arXiv 2405.06903](https://arxiv.org/abs/2405.06903); [CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_UniGarmentManip_A_Unified_Framework_for_Category-Level_Garment_Manipulation_via_Dense_CVPR_2024_paper.html)
- A separate "UniGarment" simulation benchmark appeared as an ICRA 2024 deformable-workshop spotlight. — [workshop PDF](https://deformable-workshop.github.io/icra2024/spotlight/01_09_wdo_lu_unigarment.pdf)

**ClothFunnels (Canberk et al., ICRA 2023) [BK]**
- Canonicalizes the garment with manipulation, then aligns it to a canonical pose, so the robot reduces state ambiguity by acting instead of estimating. — [arXiv 2210.09347 [BK]](https://arxiv.org/abs/2210.09347)

**Cloth-Splatting (Longhini et al., KTH/CMU, arXiv Jan 2025)**
- An explicit Bayesian-filter-style prediction-update loop. The prediction step is a GNN dynamics model on the mesh, conditioned on the action. The update step is mesh-constrained 3D Gaussian Splatting, with a residual optimized against RGB images (SSIM plus an ARAP regularizer). Hidden regions are filled by the dynamics prior and regularization; there is no dedicated occlusion module. The method uses 3-4 sparse views, needs an occlusion-free initial mesh, and self-occluded configurations are its hardest case. — [arXiv 2501.01715](https://arxiv.org/html/2501.01715v1)
- Results on 75 synthetic scenes (MTE = mean trajectory error, mm):

  | Method | MTE (mm) | Survival rate |
  |---|---|---|
  | Cloth-Splatting | 3.28 | 0.910 |
  | MD-Splatting | 3.64 | 0.887 |
  | GNN only | 13.85 | — |
  | DynaGS | 10.92 | — |
  | RAFT-Oracle | 18.32 | — |

  — [arXiv 2501.01715](https://arxiv.org/html/2501.01715v1)
- Code: kth-rpl.github.io/cloth-splatting — [arXiv](https://arxiv.org/html/2501.01715v1)

**Diffusion dynamics with generative state estimation (Tian, Li, Ai, Yuan, Huang, Su, CoRL 2025)**
- A transformer diffusion model reconstructs the full cloth state from sparse RGB-D, conditioned on a canonical mesh. A second diffusion model predicts dynamics, and the pair is used in MPC for real-robot folding. The abstract claims long-horizon prediction error is reduced "by an order of magnitude." No state-estimation numbers were extracted. — [arXiv 2503.11999](https://arxiv.org/abs/2503.11999); project https://uniclothdiff.github.io/

**2026 preprints (unverified beyond the search snippet)**
- ClothAtlas: joint garment identification and state estimation under self-occlusion, using a library of canonical meshes plus flow-matching. The correct mesh ranks first among 221 candidates for all 22 test garments from a single flat observation. — [arXiv 2610.16293](https://arxiv.org/pdf/2610.16293)
- ClothCode: generative garment state estimation and dynamics. Reports lower error than GarmentNets, MEDOR and a Transformer baseline on partial point clouds, and "better preserves global garment shape and folded structure under partial observation and self-occlusion." — [arXiv 2610.14200](https://arxiv.org/pdf/2610.14200)

**Layers and fold direction (axis b)**
- PointNet++ "is not able to distinguish whether a piece of cloth is folded above or folded below." That requires the subtle depth discontinuity where two layers meet, so the authors switched to HRNet. — [NSF PAR 10400259](https://par.nsf.gov/servlets/purl/10400259)
- Layer counting is mostly done with touch. ReSkin tactile classifiers estimate how many layers a gripper holds. A DenseTact course project classifies 0/1/2 layers and struggles beyond one. — [CS231n 2024 report](https://cs231n.stanford.edu/2024/papers/manipulation-of-soft-cloths-using-densetact-optical-tactile-sens.pdf)
- Heuristic hidden-length inference: if the fitted spline's arclength is shorter than the known cloth length, the missing length is treated as occluded, and grid points are added behind the visible cloth. Source is a 2026 preprint and was not checked further. — [arXiv 2606.14188](https://arxiv.org/pdf/2606.14188)

**Early tracking baseline**
- Schulman et al. (ICRA 2013) do MAP tracking of rope and cloth with a physics simulator in the loop, under arbitrary manipulation (knot tying, folding). — [paper](https://rll.berkeley.edu/tracking/paper.pdf)

### Inferences
- Every learned garment method gets (a) hidden regions from a learned category prior (NOCS, template or diffusion). None represents (b) layer order explicitly. Fold or layer structure is implicit in the predicted mesh, and front/back symmetry is a known failure mode.
- (c) Identity comes for free from the canonical space (NOCS or mesh vertex index). That is why these methods track hidden points: a hidden point keeps its canonical identity.
- (d) Uncertainty is mostly ignored. The 2025-26 generative methods could in principle sample multiple hypotheses, but the verified sources do not report calibrated uncertainty or multi-hypothesis evaluation.
- Accuracy ceiling: even the best tracker misses 5 cm on about 15% of folding frames and is far worse on flattening.

### Gaps
- UniGarment as a perception method could not be confirmed. ClothFunnels details were not re-verified. MEDOR's exact numbers were not extracted.
- No vision-only, explicit layer-order estimator for folded cloth was found.
- No head-to-head real-world benchmark comparing all garment methods on ClothPose was found.

---

## DLO / rope tracking under occlusion (CDCPD, CDCPD2, TrackDLO, mBEST, UniStateDLO) and crossing / knot resolution

### Takeaway
DLO tracking has evolved in three steps. First came registration-based trackers (CPD/GMM with geometric constraints: CDCPD, CDCPD2, TrackDLO). Then occluded-segment prediction (UPETrack). Then generative diffusion estimators (UniStateDLO, 2025), which degrade more gracefully at 30-50% occlusion. Crossings are handled by separate topology-aware tracing modules (mBEST, HANDLOOM), not by the trackers.

### Cited Findings
**Occlusion handling in the registration trackers (axis a)**
- CDCPD (Chi & Berenson, "Occlusion-robust deformable object tracking without physics simulation"): Coherent Point Drift plus a constrained optimization step to stay robust to occlusion. — [arXiv 2101.00733](https://arxiv.org/pdf/2101.00733)
- CDCPD2 (Wang, McConachie, Mitrano, Berenson, ICRA 2021): enforces geometric constraints (stretch limits, gripper constraints) while tracking partially occluded objects. "Able to estimate the state of the object much better than the previous methods under severe occlusion" in simulation. Code is open source. — [arXiv 2011.00627](https://arxiv.org/pdf/2011.00627)
- TrackDLO (Xiang, Dinkel, Zhao, Lin, Bretl, RA-L 2023):
  - Handles tip occlusion, mid-section occlusion and self-occlusion.
  - Reports the lowest node-to-piecewise-linear-curve error and second-fastest runtime against CDCPD2, with and without gripper info.
  - [TrackDLO PDF](https://jingyi-xiang.github.io/assets/pdf/trackdlo.pdf); [ICRA 2024 WDO spotlight](https://deformable-workshop.github.io/icra2024/spotlight/02_07_wdo_xiang_trackdlo.pdf)
- Wang & Yamakawa (Frontiers Neurorobotics 2022): GMM tracking regularized by a physics model to estimate occluded parts in real time. — [Frontiers](https://www.frontiersin.org/articles/10.3389/fnbot.2022.886068/full)
- UPETrack (Dec 2025):
  - GMM-EM fits the visible segments, and a "unidirectional position estimation" step predicts the occluded region.
  - Self-reports beating TrackDLO and CDCPD2 in accuracy and speed.
  - [arXiv 2512.09283](https://arxiv.org/html/2512.09283v1)

**UniStateDLO (Lv, Yu, Wang, Ji, Li, Tsinghua, arXiv Dec 2025)**
- Single-frame estimation uses PointNet++ with regression and point-to-point voting branches, fused by a diffusion model. Cross-frame tracking uses KNN node features plus diffusion-predicted motion, and reinitializes when displacement is large.
- Occluded nodes are generated by conditional sampling from a learned DLO configuration distribution. Trained on about 300K synthetic frames, with zero-shot sim-to-real transfer. — [arXiv 2512.17764](https://arxiv.org/html/2512.17764)
- Tracking results after 30 frames, GT init. MPNE is mean per-node error; PCN is the percentage of correct nodes.

  | Occlusion | CDCPD2 | TrackDLO | UniStateDLO |
  |---|---|---|---|
  | 0% | 11.18 mm / 50.9% | 5.76 mm / 86.9% | 2.92 mm / 95.7% |
  | 30% | 19.35 mm / 33.9% | 6.94 mm / 85.1% | 3.89 mm / 92.2% |
  | 50% | 28.31 mm / 26.3% | 11.64 mm / 64.0% | 7.24 mm / 80.6% |

  — [arXiv 2512.17764](https://arxiv.org/html/2512.17764)
- Project page: https://unistatedlo.github.io/ (no code link in the paper) — [arXiv](https://arxiv.org/html/2512.17764)

**Probabilistic and filtering methods for DLOs (axis d)**
- Lai, Poon, Paul, Han, Matsubara (UTS), "Probabilistic Pose Estimation of Deformable Linear Objects": probabilistic online node tracking. For occlusion it builds two GP-Bayesian Committee Machines that accumulate data over time to model a node as a function of its neighbours. Year not confirmed. — [UTS PDF](https://opus.lib.uts.edu.au/bitstream/10453/128550/1/Probabilistic_Pose_Estimation_of_Deformable_Linear_Objects.pdf)
- DLO-Splatting (Dinkel, Büsching et al., 2025): estimates 3D DLO shape from multi-view RGB plus gripper state using prediction-update filtering with Gaussian splatting. — [arXiv 2505.08644](https://arxiv.org/pdf/2505.08644v1.pdf)

**Crossings, the rope analogue of layers (axis b)**
- mBEST (Choi et al., 2023): detects DLOs by traversing skeleton pixels while minimizing bending energy. It resolves intersections by choosing the lowest-bending-energy continuation, and baselines mishandled several intersections. More than two DLOs intersecting at one point is out of scope. — [arXiv 2302.09444](https://arxiv.org/pdf/2302.09444)
- ISCUTE (2024) reports that RT-DLO and mBEST are sensitive to occlusions, intersections near image edges, and small cables. — [arXiv 2402.11996](https://arxiv.org/pdf/2402.11996)
- HANDLOOM (Berkeley, CoRL 2023): learned tracing of long cables through many crossings, where earlier tracers handled at most 3. Achieves 80% accuracy on state-based imitation of knot tying and untangles 64% of configurations across 3 difficulty levels. — [HANDLOOM PDF](https://autolab.berkeley.edu/assets/publications/media/2023-11-CoRL-HANDLOOM-camera_ready_v6.pdf); [arXiv 2303.08975](https://www.arxiv.org/pdf/2303.08975)
- Earlier Berkeley untangling work (BRUCE, and the IROS 2021 multi-cable detangling paper) represents knots as a crossing graph. BRUCE assumes a known graph structure and undoes one crossing at a time. — [IROS 2021 PDF](https://goldberg.berkeley.edu/pubs/2021-IROS_Multi_Cable_Detangling_submitted.pdf); [Disentangling dense multi-cable knots arXiv 2106.02252](https://ar5iv.arxiv.org/html/2106.02252)
- KnotDLO (2025): represents knot state through Reidemeister moves, i.e. primitives that add or remove crossings in a knot projection. It uses real-time DLO tracking to get an occlusion-robust topological representation. — [arXiv 2506.22176](https://arxiv.org/html/2506.22176v1)
- RoboHitch (2026): names tracking drift and topology mismatch under repeated self-crossing as key failure modes. It sidesteps ordering by using disordered 3D keypoints. — [arXiv 2605.24394](https://arxiv.org/pdf/2605.24394)

### Inferences
- (c) Identity: the trackers keep node identity by temporal coherence plus a chain prior. Topology-aware tracers recover ordering from scratch each frame. Combining them, with the tracker giving identity and the tracer giving the crossing graph, seems to be how knot-tying systems work in practice.
- (b) The over/under sign at each crossing is the rope analogue of cloth layer order. It is resolved by depth (in RGB-D trackers) or by learned tracing classifiers, not by probabilistic inference over crossing sequences.
- (d) Only the GP-BCM line and the filtering approaches model uncertainty explicitly. Diffusion methods are implicitly multimodal but evaluated deterministically.

### Gaps
- TrackDLO's exact numbers were not extracted from its own paper. RT-DLO details are thin.
- No verified method was found that does Bayesian inference over crossing sign or knot type, for example a filter over Gauss codes.

---

## Surgical / tissue tracking and non-rigid SLAM (SuPer, EndoNeRF, EndoGaussian, DefSLAM, NR-SLAM, DynamicFusion, KillingFusion, SurfelWarp, NRSfM)

### Takeaway
These methods model the scene as a canonical model plus a time-varying deformation field: warp graphs in DynamicFusion and SuPer, displacement fields in NeRF and Gaussian methods. They recover geometry only for regions seen at some point. A region never observed has no prior, unlike category-level garment methods. In surgery, "occlusion" mostly means instruments, which are masked out and in-painted.

### Cited Findings
- SuPer (Li et al., 2019/RA-L 2020): model-based tool tracking with a kinematic prior, plus model-free deformable tissue tracking and mapping. The tissue tracker is a DynamicFusion-style surfel and embedded-deformation-graph method. — [arXiv 1909.05405](https://arxiv.org/pdf/1909.05405)
- SuPerPM replaces point-plane ICP association with learned non-rigid point matching (Lepard) for large deformation. It notes that performance degrades under poor lighting, frequent occlusions and large deformation. — [arXiv 2309.13863](https://arxiv.org/html/2309.13863v3)
- Semantic-SuPer adds semantics to the tracking and reconstruction. — [NSF PAR](https://par.nsf.gov/servlets/purl/10535389)
- EndoNeRF (Wang et al., MICCAI 2022) [BK]: canonical radiance field plus time-dependent displacement field, with tool masks. — [arXiv 2206.15255 [BK]](https://arxiv.org/abs/2206.15255)
- EndoGaussian: real-time 3D Gaussian Splatting with canonical Gaussians plus a deformation field. — [arXiv 2401.12561](https://arxiv.org/pdf/2401.12561v1)
- SurgicalGaussian lists occluding instruments as a key challenge and aims to remove them. — [arXiv 2407.05023](https://arxiv.org/html/2407.05023v1)
- DefSLAM (Lamarca et al., T-RO 2020): monocular tracking and mapping of deforming scenes. SD-DefSLAM added optical flow for data association. — [arXiv 1908.08918](https://arxiv.org/pdf/1908.08918)
- NR-SLAM (Rodríguez et al., 2023): monocular non-rigid SLAM with deformable tracking, a map representation and deformable mapping, without restrictive topology or deformation assumptions. Outperforms ORB-SLAM3 and SD-DefSLAM on simulated colonoscopy (Endomapper) and works on Hamlyn. — [arXiv 2308.04036](https://arxiv.org/pdf/2308.04036)
- NRGS-SLAM (Shan et al., Feb 2026): 3D Gaussian Splatting with a per-primitive deformation probability, to separate camera ego-motion from tissue deformation. Reports up to 50% lower pose RMSE. — [arXiv 2602.17182](https://arxiv.org/abs/2602.17182)
- NRSfM with recoverable conformal scale (2025): differential-geometry NRSfM. — [arXiv 2510.01665](https://arxiv.org/pdf/2510.01665)
- Classic RGB-D non-rigid fusion [BK]:
  - DynamicFusion (Newcombe, Fox, Seitz, CVPR 2015): canonical TSDF plus a sparse embedded deformation warp field. — [CVPR 2015 [BK]](https://openaccess.thecvf.com/content_cvpr_2015/html/Newcombe_DynamicFusion_Reconstruction_and_2015_CVPR_paper.html)
  - KillingFusion (Slavcheva et al., CVPR 2017): dense SDF-to-SDF flow with an approximately-Killing regularizer, which handles topology changes. [BK, URL not given]
  - SurfelWarp (Gao & Tedrake, RSS 2019): surfel-based, no volume. — [arXiv 1904.13073 [BK]](https://arxiv.org/abs/1904.13073)

### Inferences
- (a) In fusion and SLAM, hidden regions are kept from the last observation and moved by the interpolated warp field. That works for brief occlusion but drifts for long occlusion, and there is no generative prior.
- (c) Identity is canonical-model-based: each surfel or Gaussian keeps an ID. This is the same idea as NOCS in garments.
- (d) Uncertainty is largely absent, apart from NRGS-SLAM's per-primitive deformation probability, which is a soft rigid/deformable labelling.

### Gaps
- Quantitative occlusion-specific results for SuPer, EndoNeRF and EndoGaussian were not retrieved. KillingFusion was not verified this session.

---

## Bayesian / filtering approaches (Kalman, particle, ensemble, factor graphs, GPs) and multimodality

### Takeaway
Explicit probabilistic filters for deformables are rare and mostly unimodal. The common pattern is a "prediction-update" loop: a learned or physics dynamics model makes the prediction, and an optimization against observations does the update (MAP, not a full posterior). GP committee machines model occluded DLO nodes. No verified work was found that runs a particle filter over multimodal cloth-layer or crossing hypotheses.

### Cited Findings
- Schulman et al. 2013: MAP estimation with simulation as the motion model. Their related work cites EKF approaches on other deformable models. — [paper](https://rll.berkeley.edu/tracking/paper.pdf)
- Cloth-Splatting: framed explicitly as Bayesian filtering, with GNN prediction and Gaussian Splatting render-and-compare update. — [arXiv 2501.01715](https://arxiv.org/html/2501.01715v1)
- DLO-Splatting: the same prediction-update filtering idea for DLOs. — [arXiv 2505.08644](https://arxiv.org/pdf/2505.08644v1.pdf)
- GP-BCM for occluded DLO nodes. — [UTS PDF](https://opus.lib.uts.edu.au/bitstream/10453/128550/1/Probabilistic_Pose_Estimation_of_Deformable_Linear_Objects.pdf)
- Particle filtering on proprioceptive and tactile data to localize features in flexible materials. — [Platt et al. bumpfinder T-RO](https://cse.buffalo.edu/~robplatt/papers/bumpfinder_tro_4.pdf)
- Generative estimators (UniStateDLO, the cloth diffusion model) sample hidden states conditioned on observations, so they are implicitly multimodal. Their evaluation reports a single estimate. — [UniStateDLO](https://arxiv.org/html/2512.17764); [arXiv 2503.11999](https://arxiv.org/abs/2503.11999)

### Inferences
- An opening exists for a particle or ensemble filter whose hypotheses differ discretely (layer order, crossing sign, fold side), with continuous geometry per hypothesis. None was found in the verified literature.
- Diffusion samples could serve as proposal distributions for such a filter.

### Gaps
- Searches for factor-graph or ensemble-Kalman deformable estimators returned nothing verifiable this session.

---

## Topological / symbolic state representations used for estimation

### Takeaway
Symbolic state is mainly used for rope: crossing graphs, Reidemeister moves, and crossing-by-crossing untangling. Cloth has no verified equivalent fold graph used for estimation; layer and fold structure stays implicit in meshes.

### Cited Findings
- Crossing-graph knot representations: BRUCE and IRON-MAN at Berkeley; HANDLOOM traces through many crossings. — [IROS 2021](https://goldberg.berkeley.edu/pubs/2021-IROS_Multi_Cable_Detangling_submitted.pdf); [HANDLOOM](https://autolab.berkeley.edu/assets/publications/media/2023-11-CoRL-HANDLOOM-camera_ready_v6.pdf)
- Reidemeister-move knot state in KnotDLO. — [arXiv 2506.22176](https://arxiv.org/html/2506.22176v1)
- Topology mismatch as a failure mode. — [RoboHitch](https://arxiv.org/pdf/2605.24394)
- Fold direction (above/below) needs explicit depth-boundary cues. — [NSF PAR 10400259](https://par.nsf.gov/servlets/purl/10400259)

### Inferences
- A combined system could track geometry continuously (TrackDLO or GarmentTracking style) and keep a discrete topological state alongside it. The discrete state would be crossing signs for rope and layer order or fold graph for cloth, checked for consistency each frame.

### Gaps
- No verified "fold graph" estimator for cloth. Knot-invariant-based estimation was not found.

---

## Other object types: bags, elastoplastics (dough/clay), soft bodies

### Takeaway
For bags, the field avoids full-state estimation and estimates only the task-relevant structure: rim, handles, top layer. For elastoplastics, the standard is to convert point clouds into particles, fill occluded volume with a surface-reconstruction or SDF prior (or multi-view capture), then simulate with GNN or MPM.

### Cited Findings
- AutoBag (Chen et al., ICRA 2023): self-supervised rim and handle segmentation, using UV labels only during training. Bags are hard to perceive because of specularity, translucency and occlusion. 16/30 insertion success. — [arXiv 2210.17217](https://arxiv.org/abs/2210.17217)
- SLIP-Bagging (Berkeley, 2025): separates the top bag layer with iterative visual feedback; 67-81% success. — [EECS-2025-111](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/EECS-2025-111.html)
- GMM-based rim estimation for fabric bags argues that "complete state estimation … is not essential." — [arXiv 2403.10309](https://arxiv.org/html/2403.10309v1); [BagIt! arXiv 2509.09484](https://arxiv.org/html/2509.09484v1)
- RoboCraft (Shi, Xu et al., RSS 2022 / IJRR 2023): RGB-D to particles. Occluded surfaces are smoothed by Poisson reconstruction, then particles are sampled inside the mesh SDF. Uses GNN dynamics with MPC on plasticine. — [arXiv 2205.02909](https://arxiv.org/pdf/2205.02909); [IJRR](https://journals.sagepub.com/doi/10.1177/02783649231219020)
- Differentiable-physics system identification for play dough: multi-view point clouds to minimize occlusion, MPM initialization, and estimation of Young's modulus, Poisson's ratio, yield stress and friction. — [arXiv 2411.00554](https://arxiv.org/abs/2411.00554)
- Occlusion-aware elastoplastic manipulation: a learned 3D occupancy prediction model for self-occlusion, feeding dynamics and MPC (abstract only). — [arXiv 2505.16249](https://arxiv.org/pdf/2505.16249v1)

### Inferences
- Elastoplastics need no identity tracking (axis c): particles are resampled each step. Hidden volume is completed geometrically, not probabilistically.

### Gaps
- No food-specific full-state estimator was verified. Bag full-state methods (as opposed to rim-only) were not found.
