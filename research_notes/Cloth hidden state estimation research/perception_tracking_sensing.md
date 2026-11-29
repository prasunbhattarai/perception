# Perception for deformables: long-term point tracking, foundation correspondence, dynamic reconstruction, other sensing (2019-2026)

How to read the sources: items marked **[fetched]** were checked in this session against the primary page or a search result. Items marked **[prior knowledge, not re-verified]** list well-known papers from memory with their usual arXiv IDs. Check those IDs and numbers before you quote them. The research budget was about 15 tool calls.

## Q1: How good is state-of-the-art point re-identification after occlusion on TAP-Vid, and which models predict positions through occlusion?

### Takeaway
On TAP-Vid-DAVIS (first-query mode), the best online and offline 2-D point trackers in 2025 reach about AJ 63-65, δavg 76-79 and OA (occlusion accuracy) 90-91. AJ is Average Jaccard, which combines position and visibility. δavg is the share of visible points within 1-16 px. OA is the accuracy of the visible/occluded flag. Kinetics is harder, at about AJ 53-58. These benchmarks only score positions on frames where the point is visible. Every modern tracker does output a position for occluded frames, but no headline metric scores that estimate. The scores therefore show how well a tracker re-identifies a point after it reappears, not how accurate it is while the point is hidden. 3-D tracking (TAPVid-3D) is far weaker, with 3-D AJ of only about 8-13.

### Cited Findings
**Main TAP-Vid table, from the TAPNext paper (Zholus, Doersch, Yang, Koppula, Patraucean, He, Rocco, Sajjadi, Chandar, Goroshin; arXiv 2504.05579, Apr 2025). Values are AJ / δavg / OA [fetched]:** [TAPNext arXiv HTML](https://arxiv.org/html/2504.05579v2)

Models evaluated at 256x256:

| Method | DAVIS first | DAVIS strided | Kinetics first |
|---|---|---|---|
| TAPNet | 33.0 / 48.6 / 78.8 | 38.4 / 53.1 / 82.3 | 38.5 / 54.4 / 80.6 |
| TAPIR | 58.5 / 70.0 / 86.5 | 61.3 / 73.6 / 88.8 | 49.6 / 64.2 / 85.0 |
| Online TAPIR | 56.2 / 70.0 / 86.5 | - | 51.5 / - / - |
| BootsTAP (BootsTAPIR) | 61.4 / 74.0 / 88.4 | 66.2 / 78.5 / 90.7 | 54.6 / 68.4 / 86.5 |
| Online BootsTAP | 59.7 / 72.3 / 86.9 | - | 55.1 / 67.5 / 86.3 |
| Track-On (online) | 65.0 / 78.0 / 90.8 | - | 53.9 / 67.3 / 87.8 |
| TAPTR / v2 / v3 | 63.0 / 76.1 / 91.1 ; 63.5 / 75.9 / 91.4 ; 63.2 / 76.7 / 91.0 | 66.3-66.4 | 49.0 ; 49.7 ; 54.5 / 67.5 / 88.2 |
| OmniMotion (per-video optimisation) | - | 51.7 / 67.5 / 85.3 | - |
| DINO-Tracker (per-video, DINOv2 features) | - | 62.3 / 78.2 / 87.5 | - |
| LocoTrack-B | 63.0 / 75.3 / 87.2 | 67.8 / 79.6 / 89.9 | 52.9 / 66.8 / 85.3 |
| TAPNext-B (online, per frame) | 62.4 / 76.6 / 90.5 | 65.4 / 79.7 / 88.9 | 53.3 / 67.9 / 87.0 |
| **BootsTAPNext-B** | **65.2 / 78.5 / 91.2** | **68.9 / 82.4 / 91.6** | **57.3 / 70.6 / 87.4** |

Models evaluated at 384x512:

| Method | DAVIS first | Kinetics first |
|---|---|---|
| PIPs | 42.2 / 64.8 / 77.7 | - |
| CoTracker2 | 62.2 / 75.7 / 89.3 | 48.8 / 64.5 / 85.8 |
| CoTracker3 (online) | 64.4 / 76.9 / 91.2 | 54.7 / 67.8 / 87.4 |
| CoTracker3 (offline) | 63.8 / 76.3 / 90.2 | 55.8 / 68.5 / 88.3 |
| LocoTrack-B | 64.8 / 77.4 / 86.2 | 52.3 / 66.4 / 82.1 |

- The table does not mark best values; the bold row above is our reading of it. All numbers come from one table in one paper. The CoTracker3 and LocoTrack rows are numbers that TAPNext quotes from those papers. — [TAPNext](https://arxiv.org/html/2504.05579v2)
- **Runtime, on an H100 / V100 with a 1000-frame video [fetched]:**
  - With 256 queries: TAPNext-B runs at 197 / 70 fps with 5.05 / 14.2 ms worst-case latency. CoTracker3 online runs at 102 / 33 fps with 80 / 240 ms latency. LocoTrack-B runs at 452 / 150 fps, but its latency is 2210 / 6600 ms because it processes the whole video.
  - With 1024 queries: TAPNext-B runs at 187 / 42 fps, CoTracker3 online at 45 / 14 fps, and LocoTrack-B at 124 / 43 fps. — [TAPNext](https://arxiv.org/html/2504.05579v2)
- **How TAPNext handles occlusion [fetched]:** each query keeps its own recurrent state (an SSM, or state-space model). This state carries track information through occluded frames, and a separate visibility head predicts the occluded flag. The authors claim qualitatively that TAPNext handles occlusion and fast motion better than BootsTAPIR and CoTracker3. They also report a limitation: "significant failure" in long-term tracking beyond about 150 frames, because training used 48-frame clips. — [TAPNext](https://arxiv.org/html/2504.05579v2); code and project page at [tap-next.github.io](https://tap-next.github.io/)
- **CoTracker3 (Karaev et al., ICCV 2025; arXiv 2410.11831) [fetched, partly third-party]:** the supplement's ablations, averaged over the TAP-Vid datasets, give AJ 64.0, δavg 76.8 and OA 90.2. The supplement also includes a DAVIS occlusion study in which circles cover all tracked points for about half of each video. That study tests tracking through full occlusion, but I could not extract its numbers. — [CoTracker3 ICCV supplemental](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Karaev_CoTracker3_Simpler_and_ICCV_2025_supplemental.pdf); [ICCV paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Karaev_CoTracker3_Simpler_and_Better_Point_Tracking_by_Pseudo-Labelling_Real_Videos_ICCV_2025_paper.pdf); code at [github.com/facebookresearch/co-tracker](https://github.com/facebookresearch/co-tracker)
- **Third-party CoTracker3 numbers [fetched, not primary]:** a Hugging Face port reports offline AJ ≈65.0 / OA 88.2 and online AJ ≈70.3 / OA 94.3 under a different protocol (query-first, every 3rd video). These numbers are not comparable with the table above. — [HF fastforks/cotracker](https://huggingface.co/fastforks/cotracker)
- **CoTracker design for occlusion:** CoTracker (v1, ECCV 2024, arXiv 2307.07635) tracks points jointly, with attention across tracks. Its main argument is that hidden points can be inferred from the motion of correlated visible points, so it keeps outputting positions for occluded points. — [CoTracker arXiv](https://arxiv.org/pdf/2307.07635.pdf) [the link was fetched in search; the design claim is prior knowledge]
- **3-D point tracking on TAPVid-3D (Koppula et al., NeurIPS 2024 D&B; arXiv 2407.05921) [fetched via search snippets]:**
  - SpatialTracker with UniDepth depth: 3-D AJ 10.0, APD3D 16.8, OA 83.0, as re-run in the DELTA paper. — [DELTA arXiv 2410.24211](https://arxiv.org/pdf/2410.24211)
  - With ZoeDepth: SpatialTracker AJ 8.3 / APD3D 14.3, and DELTA AJ 9.4 / APD3D 15.6. — [DELTAv2 arXiv 2508.01170](https://arxiv.org/pdf/2508.01170)
  - SpatialTracker with MegaSAM depth: average AJ about 13.0. SpatialTrackerV2 (arXiv 2507.12462) claims the best results across settings. — [SpatialTrackerV2](https://arxiv.org/pdf/2507.12462)
  - The numbers depend heavily on which monocular depth model is used. — same sources
  - TAPVid-3D paper: [arXiv 2407.05921](https://arxiv.org/html/2407.05921v2)
- **Event-camera point tracking [fetched]:**
  - ETAP (Hamann, Gehrig, Febryanto, Daniilidis, Gallego; CVPR 2025; arXiv 2412.00133) is the first event-camera TAP method. It reports +20% over the previous best event-only method on a feature-tracking benchmark. — [ETAP](https://arxiv.org/pdf/2412.00133v2.pdf)
  - MATE reports +17.9% on Survival50. — [MATE](https://arxiv.org/html/2412.01300v2)
  - Frame-event fusion TAP: [arXiv 2409.11953](https://arxiv.org/pdf/2409.11953)
- **Lineage [prior knowledge, not re-verified]:**
  - PIPs (Harley, Fang, Fragkiadaki; ECCV 2022; arXiv 2204.04153): 8-frame windows, chained.
  - TAP-Vid (Doersch et al., NeurIPS 2022 D&B; arXiv 2211.03726): defines AJ / δavg / OA, with real data from DAVIS, Kinetics and RGB-Stacking and synthetic data from Kubric.
  - TAPIR (Doersch et al., ICCV 2023; arXiv 2306.08637).
  - BootsTAP (Doersch et al., arXiv 2402.00847).
  - LocoTrack (Cho et al., ECCV 2024; arXiv 2407.15420).
  - SpatialTracker (Xiao et al., CVPR 2024; arXiv 2404.04319).
  - DINO-Tracker (Tumanyan et al., ECCV 2024; arXiv 2403.14548).
  - RoboTAP (Vecerik et al., ICRA 2024).
  - Official code: TAPIR, BootsTAP and TAPNext at github.com/google-deepmind/tapnet; CoTracker at github.com/facebookresearch/co-tracker; LocoTrack at github.com/cvlab-kaist/locotrack; SpatialTracker at github.com/henry123-boy/SpaTracker; DELTA at snap-research.github.io/DELTA.

### Inferences
- OA of about 90-91% means roughly 1 in 10 visibility flags is wrong. For cloth that folds over itself, false "visible" flags on a point that is actually under a fold are the dangerous error. A downstream filter should treat the tracker's visibility output as noisy and soft, not as ground truth.
- Re-identification after reappearance is decent, with δavg about 77-82 on DAVIS. Accuracy during occlusion is not benchmarked, so a tracker's output for hidden points should be treated as a prior that decays over time. CoTracker3 extrapolates from correlated visible points, and TAPNext carries recurrent state. Neither should be treated as a measurement.
- For an online SDK, TAPNext-B (about 5 ms latency, per-frame) and CoTracker3-online (about 80 ms) are the practical choices. LocoTrack is fast in throughput but needs the whole video before it outputs anything.
- Cloth is low-texture and self-similar, which differs from DAVIS. Expect lower numbers on cloth, and validate in-domain.

### Gaps
- I did not extract any benchmark that scores positions during occlusion. Kubric and PointOdyssey have ground truth for occluded points, but I could not find their numbers in this session.
- I could not extract the numbers from CoTracker3's occlusion study (circles covering points for about half of each video).
- I found no cloth-specific point-tracking benchmark.
- I did not verify RoboTAP results or TAPNext's RoboTAP row.

## Q2: Has anyone combined a point tracker with a physics or ensemble filter for cloth? How do dense correspondence and dynamic reconstruction handle occluded regions?

### Takeaway
The closest existing work is PhysTwin (ICCV 2025), which fits a spring-mass physics model to CoTracker3 tracks lifted to 3-D. Its fitted physics model ends up tracking better than the raw CoTracker3 tracks it was fit to. However, it is an offline optimisation, not a recursive filter. Cloth-Splatting (CoRL 2024) is a Bayesian-style prediction-update loop for cloth: an action-conditioned dynamics model predicts the state, and Gaussian-splatting rendering corrects it. I found no published paper that feeds a learned point tracker into a particle or ensemble filter with a cloth simulator. That combination appears open.

### Cited Findings
- **PhysTwin** (Hanxiao Jiang, Hao-Yu Hsu, Kaifeng Zhang, Hsin-Ni Yu, Shenlong Wang, Yunzhu Li; Columbia / UIUC; ICCV 2025; arXiv 2503.17973) [fetched]:
  - Inputs are three RealSense D455 RGB-D views. It uses CoTracker3 tracks unprojected with depth, and Grounded-SAM2 hand masks to define control points.
  - The object is modelled as a spring-mass system combined with Gaussian splats, with a complete mesh generated by TRELLIS from one view.
  - For occluded regions it relies on generative shape completion plus registration (SuperGlue, PnP, ARAP, ray-casting). It has no explicit occlusion-reasoning step.
  - Track error (units not stated; ground truth is 9 hand-annotated points per video): reconstruction 0.009 versus 0.022 for GS-Dynamics and 0.050 for Spring-Gaus; future prediction 0.022 versus 0.070 and 0.094. The authors note PhysTwin tracking ends up better than raw CoTracker3.
  - The simulator runs in Warp in real time. — [PhysTwin arXiv HTML](https://arxiv.org/html/2503.17973v1); [ICCV page](https://openaccess.thecvf.com/content/ICCV2025/html/Jiang_PhysTwin_Physics-Informed_Reconstruction_and_Simulation_of_Deformable_Objects_from_Videos_ICCV_2025_paper.html); [project page](https://jianghanxiao.github.io/phystwin-web/)
  - A GitHub repo states that first-order optimisation takes about 5 min with Warp. — [github.com/CAN-Lee/PhysTwin](https://github.com/CAN-Lee/PhysTwin) (this looks like a fork; the official repo is linked from the project page)
- **Follow-ups to PhysTwin:** BendTwin adds bending constraints, arguing that axial springs alone are not enough for cloth. — [BendTwin arXiv 2608.06164](https://arxiv.org/pdf/2608.06164). NeuSpring proposes a neural spring field. — [arXiv 2511.08310](https://www.arxiv.org/pdf/2511.08310) [both from search snippets]
- **Cloth-Splatting** (Longhini et al., CoRL 2024; arXiv 2501.01715) [fetched snippet]: estimates 3-D cloth state from RGB with a prediction-update framework. A GNN dynamics model predicts the next state, and a 3DGS render-and-compare step updates it. The mesh is coupled to the Gaussians, which gives a differentiable map from cloth state to image. The authors report better accuracy and faster convergence than the baselines. The authors frame it as a 3-D tracker that addresses occlusion better than 2-D trackers. — [Cloth-Splatting](https://arxiv.org/html/2501.01715v1)
- **MD-Splatting** (Duisterhof, Mandi, Yao, Liu, Shou, Song, Ichnowski; arXiv 2312.00583) [fetched snippet]: metric deformation from 4-D Gaussians with physics-inspired regularisers. Median tracking error is 3.39 mm on a 1x1 m cloth in its best scene, an improvement of about 16.7% (23.9% in a later version) over prior work. — [arXiv](https://arxiv.org/abs/2312.00583v1); [code](https://github.com/momentum-robotics-lab/md-splatting)
- **Dynamic 3D Gaussians** (Luiten, Kopanas, Leibe, Ramanan; 3DV 2024; arXiv 2308.09713) [fetched snippet]: multi-view setup. Persistent Gaussians with local-rigidity constraints give dense 6-DoF tracking with an average 3-D L2 error of 2.21 cm over 150 timesteps. It needs no correspondence or flow input. — [arXiv](https://arxiv.org/abs/2308.09713); code at github.com/JonathonLuiten/Dynamic3DGaussians. Shape of Motion (arXiv 2407.13764) does the same from monocular video. — [arXiv](https://arxiv.org/pdf/2407.13764)
- **Older physics-in-the-loop trackers [fetched snippets]:**
  - Schulman et al. (ICRA 2013) track deformables from point clouds by running MAP updates through Bullet physics. — [paper](https://rll.berkeley.edu/tracking/paper.pdf)
  - A Birmingham ICRA 2011 paper embeds a rigid-body simulator inside a particle filter under occlusion. — [paper](https://research.birmingham.ac.uk/files/17828125/ICRA2011CameraVCuteLetter.pdf)
  - CDCPD2 tracks partially occluded deformables with geometric constraints, and notes that a motion model is needed to prevent large erroneous jumps under occlusion. — [arXiv 2011.00627](https://ar5iv.labs.arxiv.org/html/2011.00627)
- **Occlusion reasoning for cloth** (Huang, Lin, Held; RSS 2022, "Mesh-based Dynamics with Occlusion Reasoning for Cloth Manipulation"; arXiv 2206.02881): reconstructs the full cloth mesh, including occluded parts, and uses test-time self-supervised fine-tuning. The follow-up (arXiv 2302.09502) is self-supervised cloth reconstruction via action-conditioned cloth tracking. — [2206.02881](https://arxiv.org/pdf/2206.02881); [2302.09502](https://arxiv.org/pdf/2302.09502)
- **Differentiable-sim state and parameter estimation:**
  - DiffCP (RA-L): cloth parameters plus pose from RGB-D via a differentiable simulator. — [arXiv 2311.05141](https://arxiv.org/pdf/2311.05141)
  - DiffCloud: real-to-sim from point clouds. — [arXiv 2204.03139](https://arxiv.org/html/2204.03139v2)
  - DiffCloth (dry frictional contact). — [arXiv 2106.05306](https://arxiv.org/pdf/2106.05306)
- **Dense correspondence for garments [fetched snippets]:**
  - UniGarmentManip (arXiv 2405.06903): self-supervised category-level dense point correspondence between garments. — [arXiv](https://arxiv.org/html/2405.06903v1)
  - Reactive In-Air Clothing Manipulation (CoRL 2025; arXiv 2509.03889): a confidence-aware dense-correspondence model (ResNet-34 with a distributional loss that models cloth symmetries) plus visuotactile affordance. Its supplement reports that **a DINOv2 backbone "performed significantly worse" given their limited dataset**. — [arXiv](https://arxiv.org/abs/2509.03889); [supplement](https://mhtippur.github.io/inairclothmanip/static/pdfs/CoRL2025_Supplemental_InAirReactiveManipulation.pdf)
- **[prior knowledge, not re-verified]:**
  - Dense Object Nets (Florence, Manuelli, Tedrake; CoRL 2018; arXiv 1806.08756).
  - Ganapathi et al., "Learning Dense Visual Correspondences in Simulation to Smooth and Fold Real Fabrics" (ICRA 2021): dense object net descriptors trained in simulation and transferred to real fabric.
  - DINOv2 (Oquab et al., 2023).
  - SAM2 (Ravi et al., 2024): video mask propagation with memory, which re-acquires objects after occlusion at mask level, not point level.
  - Diffusion-feature correspondence (DIFT, Tang et al., NeurIPS 2023).
  - 4DGS (Wu et al., CVPR 2024; arXiv 2310.08528).
  - PhysGaussian (Xie et al., CVPR 2024; arXiv 2311.12198): MPM-simulated Gaussians, generative rather than an estimator.
  - Spring-Gaus and GS-Dynamics: PhysTwin baselines.

### Inferences
- Dynamic NeRF and 4-D Gaussian methods do not observe occluded regions. They fill them with a regulariser (local rigidity or ARAP), a physics prior (spring-mass or MPM), or a generative shape prior (TRELLIS in PhysTwin). Any hidden-state estimate they give is therefore really a prior.
- PhysTwin's result, physics-fit tracks beating raw CoTracker3, is direct evidence that a physics model can clean up point-tracker noise. A recursive version (ensemble or particle filter over spring-mass states, with CoTracker3 or TAPNext tracks plus visibility as the measurement) is a natural extension that I found no paper doing.
- Foundation features (DINOv2) are not automatically better for cloth correspondence. One CoRL 2025 paper found task-trained descriptors better when data is limited, and handling symmetry is the key cloth-specific issue.

### Gaps
- I did not check whether Cloth-Splatting or MD-Splatting code uses a point tracker. I also did not extract PhysTwin's exact runtime for tracking online.
- I did not verify PhysGaussian's cloth results or any "Gaussian splatting + cloth simulator filter" paper beyond those above.
- I did not verify that SAM2 re-identifies cloth after occlusion.

## Q3: What methods exist to count or order cloth layers, by vision or touch, and what other sensing is used for deformables?

### Takeaway
Layer counting is solved mainly by touch, and only for small counts (0-3 layers). A ReSkin magnetometer fingertip classifier (Tirumala et al., IROS 2022) is one approach. A DenseTact optical-tactile "rubbing" gripper (2024) reaches 98.2% accuracy on cloth layers. I found no vision-only layer-counting or layer-ordering method. Ordering layers, meaning which layer is on top, appears to be handled only implicitly through mesh or occlusion reasoning. I found nothing for polarisation, thermal or through-fabric sensing.

### Cited Findings
- **Learning to Singulate Layers of Cloth using Tactile Feedback** (Tirumala, Weng, Seita, Kroemer, Temel, Held; IROS 2022; arXiv 2207.11196): a ReSkin magnetometer sensor on a Franka fingertip, with a classifier for the number of layers grasped. The policy re-grasps until the requested count is reached, with no vision. Over 180 physical trials it beat baselines without tactile feedback and generalised to unseen cloth better than image classifiers. — [arXiv](https://arxiv.org/pdf/2207.11196); [CMU news](https://www.cmu.edu/news/stories/archives/2022/november/robots-folding-laundry.html) (author list from prior knowledge)
- **Dynamic layer detection by rubbing** (Dhawan et al.; arXiv 2409.09849, 2024): a DenseTact 2.0 optical tactile gripper rubs the material, and a transformer classifies the count from optical flow, wrench and joint data. It reached 98.21% test accuracy on cloth layers and 81.25% on paper, with classes of 0-3 layers. It does this in a single dynamic grasp rather than sequential counting. — [arXiv](https://arxiv.org/pdf/2409.09849)
- A Stanford CS231n project used the same DenseTact approach for 0/1/2 layers. — [report](https://cs231n.stanford.edu/2024/papers/manipulation-of-soft-cloths-using-densetact-optical-tactile-sens.pdf)
- **Visuotactile cloth manipulation:**
  - Sunkara et al., "Visuotactile Affordances for Cloth Manipulation with Local Control" (CoRL 2022; arXiv 2212.05108): slides along a cloth edge by touch to find a second corner that is not visible. — [arXiv](https://arxiv.org/pdf/2212.05108)
  - The CoRL 2025 in-air paper combines dense correspondence with visuotactile affordance. — [arXiv](https://arxiv.org/abs/2509.03889)
- **Active and interactive perception:**
  - Weng et al., "Interactive Perception for Deformable Object Manipulation" (RA-L 2024; arXiv 2403.05177): framed as a POMDP, it learns an active camera viewpoint subspace (DAVS) for bags. Simulation and dual-arm experiments show an active camera is necessary. — [arXiv](https://arxiv.org/html/2403.05177v1)
  - Willimon, Birchfield, Walker (2011): interactive perception for unfolding laundry by pulling at points. — [Clemson page](https://cecas.clemson.edu/~stb/research/laundry_unfolding)
- **Event cameras:** general TAP methods (ETAP, MATE; see Q1). None apply them to cloth. — [ETAP](https://arxiv.org/pdf/2412.00133v2.pdf)
- **GelSight:** search results describe it as used for texture or material recognition by squeezing, not for counting cloth layers. — [arXiv 2207.11196](https://ar5iv.labs.arxiv.org/html/2207.11196) (related-work section)

### Inferences
- For hidden-layer state, touch at the grasp point is the only demonstrated reliable signal, and only up to about 3 layers. A filter could use a tactile layer-count classifier as a discrete measurement at grasp time.
- Moving the camera or the cloth to reveal hidden parts (active perception) is supported in principle (Weng 2024), but I found no paper on choosing actions specifically to reduce uncertainty in cloth layer or point identity.

### Gaps
- I found no vision-only cloth layer counting or ordering paper, though a dedicated search might find one; for example, depth-edge-based layer detection may exist.
- I found no sources on polarisation, thermal, or through-fabric sensing (RF, X-ray, ultrasound) for cloth.
- I found no GelSight-specific layer-counting paper.
- I did not verify runtimes for the tactile classifiers.
