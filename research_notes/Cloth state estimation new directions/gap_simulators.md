# Round 3 (gap closing): cloth simulators and learned cloth simulators not opened in rounds 1–2

Scope note (3 Dec 2026). About 27 tool calls. Built on `physics_mechanics.md` and `physics_simulators_round2.md`;
results already recorded there (cloth-var, PhysTwin/Spring-Gaus Table 1, GausSim, Obi/VR-Garment) are not repeated.
**Gravity correction:** round 2 said VR-Folding used g = 3 m/s² throughout. That is wrong. The coordinator's check in
`own_diagnostics.md` found the script restores −9.81 after loading, and N6 shows slip does not depend on acceleration.
Treat VR-Folding as normal-gravity Obi PBD with µs 1.0 / µk 0.6.

Labels: [PR] peer-reviewed, [PP] preprint, [repo] code/README/GitHub API, [Inf] my inference.
GitHub activity comes from the GitHub REST API, queried 3 Dec 2026.

## Q1. Per simulator: real-cloth accuracy, stacked-layer contact/friction, speed, differentiability, code, EnKF suitability

### Takeaway
None of the ten target systems reports a measured accuracy against **real** cloth, except DiffCloth, and its real case is
one flag-in-wind mocap fit with no stacking. Most validation is either qualitative ("intersection-free", perceptual
studies) or against another simulator.
- **Stacked layers are modelled explicitly** by C-IPC (barrier + smoothed Coulomb, thickness via d̂; 10-cloth stacks),
  OGC/VBD (50-layer drop) and ContourCraft (multi-garment outfits). None of these validates inter-layer behaviour
  against real cloth.
- **Too slow for 48 members:** C-IPC runs at minutes per CPU step, and DiffCloth at tens of seconds per iteration.
- **Fast:** VBD/OGC (ms per step on GPU; maintained in NVIDIA Newton), the HOOD/ContourCraft GNNs (3.7–13.6 fps for
  12k–36k nodes on one GPU), and Holden-style subspace models (µs per frame, but no code).

### Cited findings

**C-IPC** — Li, Kaufman, Jiang, ACM TOG 40(4) art. 170, SIGGRAPH 2021 [PR]
- **(a) Real accuracy: none.** All examples are simulated. Real measured cotton parameters (Penava et al. 2014:
  density 472.6 kg/m³, thickness 0.318 mm, membrane E 0.8–32.6 MPa) were used only to show membrane locking.
  - Even the smallest measured E (0.8 MPa) gives "severe locking artifacts" at standard mesh resolution.
  - 0.01× E removes locking but is "much too stretched".
  - The fix is strain limiting to the measured cotton range (stretch ≤ 6.08%) (Sec. 6.1).
- **(b) Contact and friction:** log-barrier contact plus IPC's "smoothed, semi-implicit discretization of maximal
  dissipation" friction with lagged iterations (default 1). The paper says it "accurately captures correct stick-to-slip
  thresholds with convergent lagging" in a cloth-sliding benchmark (sim-only).
  - **Stacks:** ten 8K-node panels dropped on a board (µ = 0.1). Thickness is controlled by d̂ = 1/5/10 mm, and pile
    height varies with d̂ (Figs. 17–18).
  - ARCSim fails at 5 mm thickness (h = 0.001 s) and shows artifacts at 10 mm.
  - ARGUS fails at 1 mm (Fig. 17 caption).
  - Multi-layer skirt (30.5K nodes) and knife pleats preserve "layering order" (Sec. 6.7). Validation is visual and
    against other simulators only.
- **(c) Speed (Fig. 24, "avg. t (min)" per time step, 4–8 CPU cores, i9-9900K / i7-8700K / i7-9700K):**
  - cloth on sphere 10.0K nodes: 0.1 min/step (12.2 Newton iterations)
  - sphere on cloth stack 85.0K nodes: 2.0 / 2.3 / 4.7 min/step for d̂ 1/5/10 mm (0.5–2.8M contacts)
  - table-cloth pull 57.1K: 0.7 min
  - garments (Fig. 20): Arabesque 31.9K nodes 0.32 min, Kick Layer 43.3K 2.2 min
  - CPU only; no GPU memory reported.
- **(d) Differentiability:** listed as future work ("we look forward to leveraging the differentiability", Sec. 8).
- **(e) Code:** `ipc-sim/Codim-IPC`, Apache-2.0, 250 stars; last commit 1 Nov 2022 (dormant) [repo].
- Sources: [paper PDF](https://ipc-sim.github.io/C-IPC/file/paper_small.pdf) (text extracted locally);
  [project page](https://ipc-sim.github.io/C-IPC/); [Codim-IPC](https://github.com/ipc-sim/Codim-IPC)

**DiffCloth** — Li, Du, Wu, Xu, Matusik, ACM TOG 2022 (arXiv 2106.05306v3) [PR]
- **(a) Real case (Sec. 6.4, Table 5):** fit to a real flapping flag captured by White et al. 2007.
  - 540 vertices, 100 steps; L2 node-position loss.
  - L-BFGS-B final loss: min 0.137, mean 0.819, median 0.862, i.e. 19.6% of initial. CMA-ES mean 0.864.
  - Units are not stated in the extract. The authors call the match imperfect (simplistic wind model).
  - No folded or stacked real case.
- **(b) Contact:** projective dynamics with Signorini–Coulomb dry friction (stick/slip/take-off). **Self-collision is
  node–node only; "edge-edge collisions or vertex-face collisions" are not handled** (Sec. 4.2; Sec. 7 limitation 2).
  The paper flags sim-to-real as open (limitation 5).
- **(c) Speed (Table 4, 80-core CPU workstation):** seconds per optimisation iteration (whole rollout):
  - T-shirt 4278 DoF × 250 steps: forward 141.5 s, backward 13.2 s
  - flag 1620 DoF × 100 steps: 13.7 s / 1.6 s
  - C++/Eigen, CPU.
- **(d)** Fully differentiable, but gradients are bumpy under contact-set changes (limitation 3).
- **(e)** `omegaiota/DiffCloth`, MIT, 437 stars; last commit 10 May 2024 (README) [repo].
- Sources: [arXiv 2106.05306](https://arxiv.org/html/2106.05306v3); [repo](https://github.com/omegaiota/DiffCloth)

**VBD (Vertex Block Descent)** — Chen, Liu, Yang, Yuksel, ACM TOG (SIGGRAPH 2024), arXiv 2403.06321v4 [PR]
- **(a)** No real-world validation.
- **(b) Contact:** quadratic penalty E_c = ½k_c d² (not a barrier). Friction uses IPC's smooth model (µ_c, ε_v)
  (Sec. 3.5–3.6). "Penetrations are almost never completely resolved"; no penetration-free guarantee (Sec. 7).
  Cloth self-contact for codimensional objects is called "a challenge". No stacked-cloth test.
- **(c) Speed (Table 1; RTX 4090 + Ryzen 5950X; collisions on CPU via Embree):**
  - tearing cloth 2,500 vertices: 11.2 ms/step (CPU)
  - 230K-vertex volumetric balls: 15 ms/step
  - No memory figures.
- **(d)** Not differentiable (not discussed in the paper; Newton marks VBD ❌).
- Source: [arXiv 2403.06321](https://arxiv.org/html/2403.06321)

**OGC (Offset Geometric Contact)** — Chen, Hsu, Liu, Macklin, Yang, Yuksel, ACM TOG 44(4), SIGGRAPH 2025 [PR]
- Successor contact model for VBD-style cloth: penetration-free codimensional contact via per-vertex displacement
  bounds, no CCD.
- **50 layers of cloth (246K vertices, 475K triangles) dropped on a cylinder: 6.3 ms average / 11.5 ms max per step on
  an RTX 4090.** CPU: 0.21 s / 0.55 s.
- No real validation. Friction model not stated on the page. No official code link on the project page; a community
  CUDA re-implementation exists (`mmtmn/OGC`, unverified).
- Sources: [project page](https://graphics.cs.utah.edu/research/projects/ogc/);
  [paper PDF](https://graphics.cs.utah.edu/research/projects/ogc/Offset_Geometric_Contact-SIGGRAPH2025.pdf) (not opened)

**NVIDIA Warp / Newton** [repo/docs]
- Newton solvers: VBD, Style3D (projective-dynamics cloth), XPBD, SemiImplicit, ImplicitMPM, MuJoCo, Featherstone,
  Kamino, Steel.
- Solver feature table:

  | Solver | Cloth support | Friction | Differentiable |
  |---|---|---|---|
  | VBD | ✅ | sliding, torsional and rolling | ❌ |
  | Style3D | ✅ | sliding only | ❌ |
  | XPBD | 🟨 "no self-collision" | — | ❌ |
  | SemiImplicit | 🟨 "no self-collision" | — | 🟨 "basic" |
  | ImplicitMPM | ❌ | — | ❌ |

- **No Newton solver offers differentiable cloth with self-contact.**
- Activity: `newton-physics/newton` last commit 3 Dec 2026, 6,038 stars, Apache-2.0. `NVIDIA/warp` last commit
  3 Dec 2026, 7,392 stars. Actively maintained.
- `AnkaChan/Gaia` (VBD authors' code), last commit 4 Oct 2025, 878 stars.
- Sources: [Newton solvers API](https://newton-physics.github.io/newton/latest/api/newton_solvers.html);
  [Newton solvers guide](https://newton-physics.github.io/newton/latest/solvers/index.html);
  [newton repo](https://github.com/newton-physics/newton); [warp](https://github.com/NVIDIA/warp)
- Real accuracy: Newton VBD calibrated marker error 79–94 mm in cloth-var [PP] (round 2; not re-opened).

**ARCSim** — Narain et al. 2012 [PR], evidence via C-IPC only
- C-IPC Sec. 6.4 / Fig. 16 compares strain limiting:
  - pinned hanging cloth at h = 0.04 s: ARCSim max stretch 2.13 vs C-IPC 1.10
  - ARCSim needs h = 0.001 s and 87 min to bring max stretch to 1.11
  - ARCSim fails on 5 mm-thick 10-cloth stacks (Fig. 17)
- Real-data heritage: Wang et al. 2011 measured materials (cited by C-IPC). Not opened here.
- Miguel et al. 2012 (CGF 31(2), Eurographics): fits spring, soft-constraint and StVK models to 3-D captured
  deformation and tests on unseen motions. Error magnitudes not obtained (PDF not opened).
- Sources: [C-IPC paper](https://ipc-sim.github.io/C-IPC/file/paper_small.pdf);
  [Miguel 2012 PDF](https://cdfg.mit.edu/assets/files/DataDrivenCloth-EG2012.pdf) (search-level only)

**HOOD** — Grigorev, Thomaszewski, Black, Hilliges, CVPR 2023 [PR]
- Self-supervised hierarchical GNN.
- **(a)** No quantitative comparison with captured cloth. Evaluation is a perceptual study against SNUG, SSCH and ARCSim.
- **(b)** Body–cloth friction is a loss penalising tangential motion over the body (Sec. 3.3). **"Does not handle
  garment-garment interactions"**, i.e. no cloth self-collision (Sec. 5).
- **(c)** 12K-vertex dress: 7.27 fps (dress-only training) / 13.6 fps (all garments) (Table 1). GPU and memory not
  stated.
- **(d)** Differentiable network, but trained only on body-driven garments.
- **(e)** `Dolorousrtur/HOOD`, MIT, last commit 20 May 2025 (README).
- Sources: [arXiv 2212.07242](https://arxiv.org/html/2212.07242v3); [repo](https://github.com/Dolorousrtur/HOOD)

**ContourCraft** — SIGGRAPH 2024, arXiv 2405.09522 [PR]
- **(a)** No comparison to real cloth. Perceptual realism (1–5): CLO3D 4.29, ContourCraft 4.15, LBS 3.04, HOOD 2.78
  (Sec. 5.3).
- **(b) Contact:** cloth–cloth contact via a repulsion loss (fabric thickness ξ = 1 mm) plus an Intersection Contour
  Loss that untangles existing intersections.
  - Penetrating triangle pairs per frame, all outfits: HOOD 8796 → ContourCraft 150 (Table 1).
  - Five-garment outfit: 38480 → 481.
  - **Friction for cloth–cloth contact is not described.** Only HOOD's body friction term is used.
  - Fails when entanglement order cannot be inferred (Sec. 7).
- **(c)** RTX 4090, Δt = 1/30 s (Table 2): 2 garments, 12,030 nodes 10.49 fps; 36,515 nodes 3.66 fps. Some outfits
  had to be downsampled to fit one GPU.
- **(e)** `Dolorousrtur/ContourCraft`, MIT, last commit 2 Aug 2025.
- Sources: [arXiv 2405.09522](https://arxiv.org/html/2405.09522); [repo](https://github.com/Dolorousrtur/ContourCraft)

**arXiv 2610.33492** — Truong, Tran, Huang, "Explicit Frictional Contact Modeling in Neural Garment Simulation"
[PP, submitted 24 Oct 2026; comment says WACV 2027, acceptance not confirmed]
- A "Modular Contact Operator" bolted onto a frozen GNN (HOOD, ContourCraft). It estimates normal load, applies a
  closed-form Coulomb correction, and propagates the induced motion as a linearised membrane wave.
- Sticking rises and slip falls monotonically with µ, whereas retrained GNNs stay flat. Runs at "an eighth of the
  solver's runtime".
- **Body–garment friction only.** Evaluated against a reference solver, **not real cloth**. No code link.
- Abstract page only (full text not opened). — [arXiv 2610.33492](https://arxiv.org/abs/2610.33492)

**Spring-Gaus** — Zhong, Yu, Wu, Li; arXiv 2403.09434 v3 (ECCV 2024 per my recollection, **not confirmed** on the
arXiv page) [PP]
- Spring-mass Gaussians. The abstract mentions "elastic objects" only, not cloth.
- Cloth-relevant real numbers exist only via PhysTwin Table 1 (round 1).
- Code moved to `Colmar-zlicheng/Spring-Gaus` (123 stars), last commit 14 Nov 2026.
- Sources: [arXiv 2403.09434](https://arxiv.org/abs/2403.09434); [repo](https://github.com/Colmar-zlicheng/Spring-Gaus)

**Reduced-order / neural subspace**
- **Holden et al. 2019, "Subspace Neural Physics"** (SCA 2019) [PR]: cloth and deformables, "300 to 4000 times"
  faster, budgets of "tens to hundreds of micro-seconds per frame, per object". No code release mentioned. Accuracy and
  self-collision not covered on the author page. —
  [author page](https://theorangeduck.com/page/subspace-neural-physics-fast-data-driven-interactive-simulation)
- **Sharp et al. 2023, "Data-Free Learning of Reduced-Order Kinematics"** (SIGGRAPH 2023) [PR]: learns a
  latent→configuration map from an energy plus one seed, without trajectories. Includes "cloth subspaces". Self-contact
  not mentioned in the abstract.
  - Code `nmwsharp/neural-physics-subspaces`, MIT, last commit 5 May 2023.
  - Sources: [arXiv 2305.03846](https://arxiv.org/abs/2305.03846); [repo](https://github.com/nmwsharp/neural-physics-subspaces)

**MPM cloth / PhysGaussian**
- Jiang et al. 2017 ("Anisotropic elastoplasticity for cloth, knit and hair frictional contact"): the PDF URL returned
  404, so it was **not opened**.
- PhysGaussian code: `XPandora/PhysGaussian`, 1,447 stars, last commit 7 Apr 2025. Thin-shell/cloth capability was not
  verified.

### Inferences
- [Inf] **Budget arithmetic.** 48 × 225 = 10,800 tracked particles. Even at Obi resolution (~1700 mesh vertices per
  garment), that is about 82K vertices in total.
  - **OGC/VBD** handles 246K vertices of 50-layer stacked cloth in 6.3 ms/step on a 4090. A 6 GB laptop GPU is
    perhaps 5–10× slower (not measured), so all 48 members at 1700 vertices each (batched as one scene) would plausibly
    run in tens of ms per step.
  - VBD/OGC is the **only physically-contacting, stack-capable candidate that fits the budget**. It is maintained
    (Newton), so it is a plausible **diverse physics member** to replace or supplement the PBD step. Caveat: Newton
    VBD's real marker error is 79–94 mm (cloth-var).
- [Inf] **C-IPC** costs 6 s per step for 10K nodes on 4 CPU cores, and **2–4.7 min/step** for 85K-node stacks. Even
  at 1700 vertices it is ≥ 10³× over budget for 48 members. It could only serve as an **offline referee**: generating
  ground-truth stack behaviour (thickness-controlled, intersection-free) to test whether Obi-trained models
  mis-predict buried-layer drift.
- [Inf] **DiffCloth** is unsuitable as a member (CPU, node–node self-contact only, which is exactly the failure mode
  for stacks). Its only role is offline material identification.
- [Inf] **HOOD/ContourCraft** are body-driven (garment on SMPL), not gripper/hand-pinch-driven, and have no cloth–cloth
  friction. Using them as members would require retraining on manipulation. Their unsupervised physics-loss training
  is, however, a recipe to train a forecast member **without** Obi ground truth, giving model diversity that does not
  share Obi's biases.
- [Inf] **Subspace models** (Holden, Sharp) give µs-scale forecasts and would make 48 members trivial. A low-dim
  subspace is also a natural EnKF state, but none handles self-contact in stacks per their abstracts.
- [Inf] **Ensemble referee role.** Since no simulator is validated on stacked real cloth, none can legitimately act
  as a "referee" of buried-layer truth. Simulator disagreement (Obi vs VBD/OGC vs C-IPC) on buried-layer drift could
  serve as an estimate of **model-structure uncertainty** for inflating hidden-particle covariance.

### Gaps
- C-IPC "cloth sliding benchmark" stick-slip numbers: not extracted.
- VBD paper read only to 100k characters. OGC full timing table and friction model not opened.
- Whether Newton's VBD cloth uses OGC contact: not verified.
- MPM cloth (Jiang 2017) not opened (404). PhysGaussian thin-shell capability not checked.
- ARCSim maintenance/repo not checked. Miguel 2012 error numbers not obtained.
- 2610.33492 full text not opened. Holden 2019 accuracy numbers not obtained (paper PDF not opened).
- No laptop-GPU (6 GB) memory or timing figure for any of these. All GPU timings are on RTX 4090.

## Q2. Any study comparing simulated multi-layer / folded cloth with real measurements?

### Takeaway
Still **none found** that measures hidden or buried layers of folded garments against simulation. The nearest items:
- Coltraro et al.'s Clothilde-family collision model: Coulomb friction with self-collision, validated with mocap at
  0.5–1 cm, but only single cloth on table or tablecloth.
- A 2025 real-to-sim folding paper: corner folds compared by **one-sided Chamfer on the visible point cloud** only.
- Composite/woven-textile draping studies: validated against scans of the outer surface, and qualitative about fold
  compaction.

### Cited findings
- **Coltraro, Amorós, Alberich-Carramiñana, Torras**, "A novel collision model for inextensible textiles and its
  experimental validation" (arXiv 2303.14437; listed for Applied Mathematical Modelling) [PP version read].
  - Model: Signorini contact plus Coulomb friction cone, solved jointly with inextensibility; edge-edge/node-face
    self-collision.
  - Validation: OptiTrack, 20 markers, four A2 fabrics; tablecloth scenario mean error (Table 2, Sec. 7.4):

    | Fabric | Low friction | High friction |
    |---|---|---|
    | polyester | 0.95 cm | 0.84 cm |
    | wool | 0.58 cm | 0.52 cm |
    | stiff-cotton | 0.60 cm | 0.58 cm |
    | denim | 0.77 cm | 0.61 cm |

  - "High friction" = cloth on a tablecloth, modelled as an obstacle friction µ (1–2), **not a second simulated
    layer**. The shorts-folding sequence is qualitative only. The model runs about 2× faster than real time on a 7×9 mesh.
  - Source: [arXiv 2303.14437](https://arxiv.org/html/2303.14437)
- **Yoon & Lim 2025**, J. Comput. Design Eng. 12(8) [PR]: Taichi mass-spring 80×80 with acceleration-based Coulomb
  friction and particle self-collision.
  - Real corner folds captured by two RealSense L515 cameras; one-sided Chamfer.
  - Seen tasks: 0.049–0.079 (vs DiffCloud 0.225–0.258, Table 2). Unseen drape: 0.151 (Table 3).
  - Units not confirmed in the extract.
  - No separate evaluation of the hidden layer. 282 FPS on an RTX 4090.
  - Source: [JCDE](https://academic.oup.com/jcde/article/12/8/29/8206149)
- **Woven-fabric draping-induced folding** (Textiles 2025/2026, doi 10.3390/textiles6040123): laser-scan comparison is
  mainly visual. The model lacks through-thickness compaction of folded layers, so "this interpretation remains
  qualitative" (search snippet, not opened). — [doi](https://doi.org/10.3390/textiles6040123)
- **Multi-layer woven prepreg preforming** (Composites A, 2025): <3% part-profile and <4% yarn-angle error. This is
  industrial composite forming under pressure, not garments (snippet only). —
  [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S1359835X25003264)
- **RGBench** (Hu et al., arXiv 2511.06434, AAAI 2026) [PR per comment]: claims a sim quality protocol with "carefully
  measured real garment dynamics", "20%" lower error and 3× faster. Metric, baseline and any multi-layer case are not
  on the abstract page. — [arXiv 2511.06434](https://arxiv.org/abs/2511.06434)

### Inferences
- [Inf] The Coltraro numbers (0.5–1 cm on single cloth) are about 5–8× better than cloth-var's calibrated
  general-engine errors. That makes Clothilde-family models the best-validated real-cloth friction physics found. They
  are still unvalidated for cloth-on-cloth stacks and are CPU, small-mesh.
- [Inf] The empirical gap (real hidden-layer ground truth for folded garments) persists after three rounds. A small
  in-house measurement (markers or coded print on the underside of a folded T-shirt, or a transparent table seen from
  below) would be novel. It is the only way to tell whether Obi's buried-layer drift resembles real cloth.
- [Inf] RGBench's real-garment dynamics protocol is the closest available real yardstick and is already in the
  project's data. Its full paper should be read for the metric (the round-2 AAAI page was blocked; same paper).

### Gaps
- Textile-engineering searches ("fabric stack", "multi-layer fabric simulation validation", "folded fabric
  experiment") returned composites and draping only. Only two queries were run in this area, so a deeper search
  (e.g. Textile Research Journal, Journal of the Textile Institute) is still outstanding.
- RGBench full text not opened this round.
- Rasheed et al. TPAMI cloth–cloth µ table: still not accessed.
