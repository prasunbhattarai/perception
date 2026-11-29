# Learned and Physics-Based Dynamics for Deformables: State Estimation and System Identification (2015-2026)

Scope note: about 16 tool calls of web research (searches plus abstract and HTML fetches). Items marked **[verified]** were checked against the paper's abstract or HTML in this session. Items marked **[bib]** are standard references cited from bibliographic knowledge; their URLs are canonical arXiv IDs, but their content was not re-fetched this session. Several 2026 preprints (arXiv 26xx IDs) are very recent, and only their abstracts were checked.

### Quick catalogue (titles, authors, venue, links)

**Learned dynamics**
- Interaction Networks. Battaglia et al., NeurIPS 2016. https://arxiv.org/abs/1612.00222 [bib]
- DPI-Net (Learning Particle Dynamics for Manipulating Rigid Bodies, Deformable Objects, and Fluids). Li, Wu, Tedrake, Tenenbaum, Torralba, ICLR 2019. https://arxiv.org/abs/1810.01566 [bib]
- GNS (Learning to Simulate Complex Physics with Graph Networks). Sanchez-Gonzalez et al., ICML 2020. https://arxiv.org/abs/2002.09405 [bib]
- MeshGraphNets (Learning Mesh-Based Simulation with Graph Networks). Pfaff et al., ICLR 2021. https://arxiv.org/abs/2010.03409 [bib]
- AdaptiGraph (Material-Adaptive Graph-Based Neural Dynamics for Robotic Manipulation). UIUC and Columbia (Kaifeng Zhang, Yunzhu Li et al.), RSS 2024. https://arxiv.org/abs/2407.07889, project https://robopil.github.io/adaptigraph [verified]
- Dynamic 3D Gaussian Tracking for Graph-Based Neural Dynamics Modeling ("GS-Dynamics"). Mingtong Zhang, Kaifeng Zhang, Yunzhu Li, arXiv Oct 2024. https://arxiv.org/abs/2410.18912, https://gs-dynamics.github.io [verified]
- ParticleFormer (A 3D Point Cloud World Model for Multi-Object, Multi-Material Robotic Manipulation). Suning Huang, Qianzhong Chen, Xiaohan Zhang, Jiankai Sun, Mac Schwager, CoRL 2025 (PMLR v305). https://arxiv.org/abs/2506.23126, https://particleformer.github.io. Code was listed as "coming soon" [verified]
- Diffusion Dynamics Models with Generative State Estimation for Cloth Manipulation ("UniClothDiff"). Tongxuan Tian, Haoyang Li, Bo Ai, Xiaodi Yuan, Zhiao Huang, Hao Su, CoRL 2025. https://arxiv.org/abs/2503.11999, https://uniclothdiff.github.io [verified]
- GraphGarment (Learning Garment Dynamics for Bimanual Cloth Manipulation). arXiv 2025. https://arxiv.org/abs/2503.05817 [search snippet only]
- Leads with only bibliographies seen: In-Context Learning World Models for Dual-Arm Garment Manipulation (https://arxiv.org/abs/2610.30988), PointWorld (https://arxiv.org/abs/2601.03782), DefFlow (https://arxiv.org/abs/2610.22827), "From Generation to Simulation: How Far Are World Models from Being True Simulators?" (https://arxiv.org/abs/2608.23070), Real-to-Sim Policy Evaluation with Gaussian Splatting Soft-Body Simulation (https://arxiv.org/abs/2511.04665) [unverified]

**Simulators**
- XPBD (Position-Based Simulation of Compliant Constrained Dynamics). Macklin, Müller, Chentanez, MIG 2016. https://matthias-research.github.io/pages/publications/XPBD.pdf [bib]
- DiffTaichi. Hu et al., ICLR 2020. https://arxiv.org/abs/1910.00935, https://github.com/taichi-dev/difftaichi [bib]
- PlasticineLab (differentiable MPM, elastoplastic). Huang et al., ICLR 2021. https://arxiv.org/abs/2104.03311 [bib]
- DiffCloth (Differentiable Cloth Simulation with Dry Frictional Contact). Li et al., ACM TOG 2022. https://arxiv.org/abs/2106.05306. Projective Dynamics on a C++/Eigen CPU backbone [verified]
- DaXBench (Benchmarking Deformable Object Manipulation with Differentiable Physics). ICLR 2023 oral. JAX-based, covers rope, cloth, liquid, and elastoplastic. Apache 2.0. https://arxiv.org/abs/2210.13066, https://daxbench.readthedocs.io [verified]
- DiffCloud (Real-to-Sim from Point Clouds with Differentiable Simulation and Rendering of Deformable Objects). https://arxiv.org/abs/2204.03139 [search snippet]
- NVIDIA Warp: https://github.com/NVIDIA/warp. NVIDIA Newton, built on Warp, with XPBD, VBD, Style3D, Semi-Implicit, and Implicit MPM solvers: https://developer.nvidia.com/blog/train-a-quadruped-locomotion-policy-and-simulate-cloth-manipulation-with-nvidia-isaac-lab-and-newton/ [verified via search snippets]
- RGBench / GarmentDynamics, a GPU but non-differentiable garment simulator. https://arxiv.org/abs/2511.06434 [snippet]

**Hybrid and real-to-sim**
- PhysTwin. Hanxiao Jiang, Hao-Yu Hsu, Kaifeng Zhang, Hsin-Ni Yu, Shenlong Wang, Yunzhu Li, ICCV 2025. https://arxiv.org/abs/2503.17973, code https://github.com/Jianghanxiao/PhysTwin (a fork at https://github.com/CAN-Lee/PhysTwin appeared in search) [verified]
- Follow-ups: BendTwin, a bending-aware differentiable spring-mass model (https://arxiv.org/abs/2608.06164), and PhySPRING, a GNN-reduced PhysTwin (https://arxiv.org/abs/2605.07687) [titles only]
- PGRD (Learning Physics-Guided Residual Dynamics for Deformable Object Simulation). Shivansh Patel, Kaifeng Zhang, Sanjay Pokkali, Svetlana Lazebnik, Yunzhu Li, arXiv Jul 2026. https://arxiv.org/abs/2607.13451, https://pgrd-robot.github.io [verified abstract]
- PhysCoRe (Physics-Corrected Residual World Models for Material-Aware Deformable Dynamics). Haocheng Yin, Shuohan Tao, Yongsheng Chen, Lu Gan, CoRL 2026. https://arxiv.org/abs/2607.20653, https://lunarlab-gatech.github.io/PhysCoRe-website/ [verified abstract]
- Sim-to-Real of Soft Robots with Learned Residual Physics. Gao et al., 2024. https://arxiv.org/abs/2402.01086. RAFL (residual acceleration fields): https://arxiv.org/abs/2603.22039 [snippet]
- Enabling Robust Cloth Manipulation via Inference-Time Simulator-in-the-Loop Refinement. Xin Liu et al., arXiv Jun 2026. https://arxiv.org/abs/2606.24552, https://silr-cloth.github.io [verified abstract]

---

## Q1. Which methods achieve the best long-horizon prediction on real cloth and rope, and what are their failure modes?

### Takeaway
On real rope and cloth, recent evidence points to physics-structured models fitted per object (a PhysTwin-style spring-mass model) or physics plus learned residual (PGRD, PhysCoRe). Both beat pure GNN particle models on future prediction, mainly because GNNs trained on few real trajectories drift or freeze. For cloth from partial views, a diffusion dynamics model (UniClothDiff) claims about 10x lower long-horizon error than prior learned models. There is no common benchmark, so cross-paper rankings are not reliable.

### Cited Findings
- PhysTwin's future prediction on real rope, cloth, plush, and packages, on held-out frames: Chamfer distance (CD) 0.012, tracking error 0.022, IoU 72.5%. GS-Dynamics (GNN) scored CD 0.041, tracking 0.070, IoU 49.8%, and Spring-Gaus scored CD 0.062, tracking 0.094, IoU 46.4%. Videos are 1-10 s, and there are 22 scenarios split 7:3 into train and test. — [PhysTwin HTML](https://arxiv.org/html/2503.17973v1)
- On unseen interactions, PhysTwin scored CD 0.013, tracking 0.018, IoU 72.2%, versus GS-Dynamics at CD 0.029, tracking 0.038, IoU 63.4%. — [PhysTwin](https://arxiv.org/html/2503.17973v1)
- Failure modes reported in PhysTwin: GS-Dynamics "tended to remain static in future prediction", and Spring-Gaus optimization was unstable and its physics crashed in several cases. PhysTwin itself needs 3 RGB-D views and handles a single interaction type. Sparser inputs and single RGB video are left to future work. — [PhysTwin](https://arxiv.org/html/2503.17973v1)
- PhysTwin is data-efficient: it uses one interaction trial. In the supplement, GS-Dynamics trained with 30 trials still did not improve. — [PhysTwin](https://arxiv.org/html/2503.17973v1)
- PGRD (spring-mass backbone, learned residual, velocity formulation, sliding-window transformer) is reported in the abstract as more accurate than both purely physics-based and purely learned methods on diverse real deformables. The abstract gives no numbers. — [PGRD](https://arxiv.org/abs/2607.13451)
- UniClothDiff, a transformer diffusion model used for both state estimation and dynamics, "reduces long-horizon dynamics prediction errors by an order of magnitude" compared to prior approaches. It runs inside MPC for real cloth folding. The abstract gives no specific numbers. — [Tian et al. 2025](https://arxiv.org/abs/2503.11999)
- ParticleFormer (Transformer over point clouds, trained with Chamfer plus a differentiable Hausdorff loss directly on stereo point clouds) reports better dynamics accuracy and MPC rollout error than baselines in 6 simulated and 3 real experiments. It notes that prior 3D world models are mostly single-material GNNs that need costly 3D reconstruction for particle tracks. — [ParticleFormer](https://arxiv.org/abs/2506.23126)
- GS-Dynamics trains a GNN on sparse control particles taken from dense 3D Gaussian tracking of multi-view RGB video. Demonstrations include rope straightening and cloth relocating. — [GS-Dynamics](https://arxiv.org/abs/2410.18912)

### Inferences
- The main failure mode of learned particle GNNs on real data is too little training data. With few real trajectories they collapse toward "static" predictions or drift. Physics backbones avoid this collapse but carry systematic bias, which is why residual methods appeared in 2026.
- Horizons in these papers are short, about 1-10 s of video. "Long-horizon" here means seconds, not minutes.

### Gaps
- No shared real-cloth benchmark with the same metric across PhysTwin, PGRD, PhysCoRe, UniClothDiff, and ParticleFormer.
- I did not get numeric results for PGRD, PhysCoRe, or UniClothDiff, since only abstracts were fetched.
- Video world models as simulators for deformables: I found only titles (e.g., arXiv 2608.23070, 2610.30988). There is no verified evidence that they beat 3D particle models on physical accuracy.

## Q2. What are the proven ways to blend learned and physical predictions? (Context: we blend learned with PBD projection at 60/40.)

### Takeaway
The dominant pattern in the literature is the residual: the physics sim acts as the backbone, and a network predicts a correction to its state, velocity, force, or internal dynamics. Next is physics as the parameter source for a learned model (property-conditioned GNNs), and then physics-structured models whose parameters are fitted from data (PhysTwin). I found no paper that uses a fixed convex weighting between a learned prediction and a constraint projection, such as 60/40.

### Cited Findings
- Residual on top of a spring-mass simulator: PGRD pairs an optimizable spring-mass simulator with a network that predicts residual corrections. It uses a velocity-based formulation for stability and a sliding-window transformer for temporal context. — [PGRD](https://arxiv.org/abs/2607.13451)
- Residual inside a differentiable MPM: PhysCoRe has a "Material from Motion" network that infers per-particle elasticity and a "Residual from Dynamics" network that predicts corrections to the simulator's internal dynamics, to absorb systematic bias. — [PhysCoRe](https://arxiv.org/abs/2607.20653)
- Residual force on a soft-robot mesh, learned from sparse markers: [Gao et al. 2024](https://arxiv.org/abs/2402.01086). Residual acceleration fields over material space (independent of mesh topology): [RAFL](https://arxiv.org/abs/2603.22039)
- Learned sim dynamics plus a real-data residual: GraphGarment uses a GNN for garment dynamics in sim plus a PointNet residual for per-point offsets, learned from a small amount of real data. — [GraphGarment](https://arxiv.org/abs/2503.05817)
- Physics fitted, no network: PhysTwin fits topology and homogeneous stiffness with zero-order optimization (CMA-ES), then dense per-spring stiffness and collision parameters by gradient descent through a Warp spring-mass sim. In the ablation, zero-order only scored CD 0.007, first-order only 0.008, and both 0.005. — [PhysTwin](https://arxiv.org/html/2503.17973v1)
- Property-conditioned learned model: AdaptiGraph conditions one GNN on a continuous physical variable (stiffness for deformables). — [AdaptiGraph](https://arxiv.org/abs/2407.07889)

### Inferences
- A fixed 60/40 blend of a learned prediction with a PBD projection is closest in spirit to a residual. It is not adaptive, though: the literature learns the correction, or lets the physics have the final say through a projection after the network step. A cheap upgrade path would be to learn or anneal the blend weight per particle or per scenario, or to replace it with a learned residual applied before the PBD projection, so the constraints still hold at the end of the step.
- Physics-last ordering (network, then constraint projection) guarantees constraint satisfaction. Network-last ordering (PGRD-style residual on the sim output) can absorb bias but may violate constraints.

### Gaps
- No paper found that evaluates fixed-weight convex blending against residual learning.
- I could not confirm whether PGRD applies its residual before or after the physics step without the full paper.

## Q3. How is material identification done online, and with what accuracy and data requirements?

### Takeaway
There are three families. (a) Gradient-based or CMA-ES fitting through a differentiable sim from a single recorded interaction (PhysTwin, DiffCloud, DiffCP). This is accurate but offline, taking minutes. (b) Inverse optimization of a latent property through a learned model after a few interactions (AdaptiGraph, parametric-bias models). (c) Amortized feed-forward inference with uncertainty that drives exploration (PhysCoRe MfM). Published absolute accuracy for real stiffness or bending values is scarce. Most papers report prediction error, not parameter error, because real ground-truth parameters are rarely available.

### Cited Findings
- PhysTwin: data is 3 RealSense D455 RGB-D views and one interaction, 1-10 s. It estimates spring stiffness (homogeneous, then per-spring), collision parameters, damping, and topology (connection radius, max neighbours). Shape comes from a TRELLIS prior. The code reports first-order optimization of roughly 5 minutes with the Warp simulator. — [PhysTwin HTML](https://arxiv.org/html/2503.17973v1); [search summary of the code repo](https://github.com/CAN-Lee/PhysTwin)
- AdaptiGraph estimates stiffness through inverse optimization through the learned GNN, minimizing Chamfer distance between predicted and observed graph states over a few interactions. It favours actions that move the object, so the data is more informative. — [AdaptiGraph](https://arxiv.org/abs/2407.07889); action-selection detail from a [secondary summary](https://www.themoonlight.io/review/adaptigraph-material-adaptive-graph-based-neural-dynamics-for-robotic-manipulation)
- PhysCoRe MfM: feed-forward per-particle elasticity from visual observations. It supports online identification on novel objects from limited interactions, and its predictive uncertainty steers exploration toward low-confidence regions. — [PhysCoRe](https://arxiv.org/abs/2607.20653)
- Kawaharazuka et al. 2024: a deep predictive model with a parametric bias, updated online. Holding a new cloth, the robot identifies its properties "by manipulating the cloth several times". — [arXiv 2409.15635](https://arxiv.org/abs/2409.15635)
- DiffCP: vision-guided differentiable MPM (anisotropic elastoplastic, A-EP, constitutive model) estimates cloth constitutive parameters during manipulation and then uses them for trajectory generation. — [arXiv 2311.05141](https://arxiv.org/abs/2311.05141)
- DiffCloud: stiffness and mass from point clouds of a robot lifting and folding cloth. Results on real data are comparable to or better than baselines, with a smaller compute footprint. — [DiffCloud](https://arxiv.org/abs/2204.03139)
- Earlier cloth parameter estimation for manipulation: Anatoliotakis et al., ICCVW 2021. — [paper](https://openaccess.thecvf.com/content/ICCV2021W/CVinHRC/papers/Anatoliotakis_Cloth_Mechanical_Parameter_Estimation_and_Simulation_for_Optimized_Robotic_Manipulation_ICCVW_2021_paper.pdf)

### Inferences
- For an SDK, the natural online scheme is amortized inference (fast prior) followed by a few steps of sim-in-the-loop refinement, with uncertainty-driven action selection. This combines PhysCoRe-style and AdaptiGraph-style estimation with PhysTwin-style fitting.
- Data requirements typically fall in this range: 1 to a few interactions, several seconds each, multi-view RGB-D or tracked point clouds.

### Gaps
- No verified numbers for relative parameter error on real cloth (stiffness, bending, friction, anisotropy), because papers report downstream prediction error.
- No source found that estimates friction or anisotropy online in a filter loop.

## Q4. Which differentiable simulators are open-source and GPU-fast enough for 48-member ensembles? (Plus filters and MPC.)

### Takeaway
Warp-based tools are the most practical fit for GPU ensembles of differentiable cloth and rope: PhysTwin's spring-mass sim and NVIDIA Newton (XPBD, VBD, MPM). Others are DiffTaichi or Taichi MPM (PlasticineLab) and JAX's DaXBench, which batches through vmap. DiffCloth is CPU (C++/Eigen) and a poor fit. A 48-member ensemble is small compared with the "4096+ envs" Newton targets, but I found no cloth-specific ensemble throughput benchmark. Simulator-plus-filter work for cloth is mostly classical (EKF, CPD with physics priors) or sampling-based MPC (MPPI). I found no published EnKF or particle filter that uses a full cloth simulator as the process model.

### Cited Findings
- DiffCloth runs Projective Dynamics with dry frictional contact, on a C++/Eigen CPU backbone, with L-BFGS-B optimization. — [DiffCloth](https://arxiv.org/abs/2106.05306)
- DaXBench is a JAX differentiable framework (rope, cloth, liquid, elastoplastic) with a Gym API, Apache 2.0. — [DaXBench docs](https://daxbench.readthedocs.io/en/latest/); [ICLR 2023](https://iclr.cc/virtual/2023/oral/12570)
- PhysTwin's Warp spring-mass sim supports real-time simulation and rendering, plus teleoperation and MPC. The paper gives no step timings. — [PhysTwin](https://arxiv.org/html/2503.17973v1)
- Newton targets massive parallelism (4096+ envs on one GPU) and differentiable simulation. It includes the XPBD, VBD, Style3D, Semi-Implicit, and Implicit MPM solvers. — [GitHub issue describing Newton](https://github.com/strands-labs/robots/issues/96); [NVIDIA blog](https://developer.nvidia.com/blog/train-a-quadruped-locomotion-policy-and-simulate-cloth-manipulation-with-nvidia-isaac-lab-and-newton/)
- One cloth paper reports Newton 2.5-3.5x slower per step than Isaac Sim, and Genesis failing the towel-fold task. It chose the FLASH simulator instead for sim-in-the-loop MPPI refinement, with state from a single RGB image through a learned real-to-sim module. — [Liu et al. 2026](https://arxiv.org/abs/2606.24552)
- Genesis headline throughput comes from near-contactless rigid scenes. One benchmark used PBD for Genesis cloth and VBD for Newton cloth. — [Pebblous GAUGE blog](https://blog.pebblous.ai/report/physics-engine-reality-gap-gauge/en/) (secondary source)
- Filtering: CDCPD2 tracks occluded rope and cloth with geometric and physics constraints, at 26 ms/frame for rope and 193 ms/frame for cloth. — [arXiv 2011.00627](https://arxiv.org/abs/2011.00627). An EKF cloth tracker runs at 4-20 Hz, limited to small deformations. — [arXiv 1403.1653](https://arxiv.org/abs/1403.1653). An ensemble particle filter (EnPF, an EnKF/BPF hybrid) handles joint state and parameter tracking, but is not tested on cloth. — [arXiv 2504.07515](https://arxiv.org/abs/2504.07515)
- Learned dynamics plus generative state estimation in MPC: UniClothDiff. — [arXiv 2503.11999](https://arxiv.org/abs/2503.11999). ParticleFormer and AdaptiGraph also plan with MPC over learned models. — [ParticleFormer](https://arxiv.org/abs/2506.23126), [AdaptiGraph](https://arxiv.org/abs/2407.07889)

### Inferences
- For 48 members with gradients, Warp-based kernels (a PhysTwin-style spring-mass sim or Newton XPBD/VBD) are the best fit. Batching members as separate worlds in one kernel launch is the usual pattern. JAX vmap over DaXBench is an alternative if the stack is JAX.
- Generative state estimation (diffusion) is emerging as an alternative to explicit Bayesian filtering for partially observed cloth. It could supply proposal distributions for an ensemble filter.

### Gaps
- No measured steps per second for 48-member cloth ensembles on any engine. This needs an in-house benchmark at matched mesh resolution and contact load.
- No paper found that combines EnKF or a particle filter with a differentiable cloth sim for joint state and parameter estimation. This appears to be an open niche.
- Code release status for PGRD, PhysCoRe, UniClothDiff, and ParticleFormer was not confirmed. ParticleFormer was "coming soon" at the snapshot found.
