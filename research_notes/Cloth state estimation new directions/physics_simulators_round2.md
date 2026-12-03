# Round 2: cloth simulation for hidden-state estimation — how VR-Folding was simulated, other simulators, measured jersey data

Scope note (3 Dec 2026). About 22 tool calls in total; part (A) took most of them because the primary source is code.
- (A) is answered from the CVPR paper (arXiv 2303.13913 v2, read as extracted PDF text) **and** the public Unity project
  `github.com/xiaoxiaoxh/VR-Garment`. The repo files are quoted by path.
- (B) is only partly covered. GausSim was opened. C-IPC, DiffCloth, Warp/Newton, ARCSim, MPM cloth, Spring-Gaus and
  reduced-order models were **not** opened this round; they are listed under Gaps.
- (C) one KES-FB table for single jersey was opened.

Labels: [PR] peer-reviewed, [PP] preprint, [repo] code or config file, [Inf] my inference.

## Q1. What simulator and parameters produced VR-Folding ground truth, and how realistic is its inter-layer friction?

### Takeaway
VR-Folding is Unity + **Obi**, a position-based-dynamics (PBD/XPBD) particle cloth plugin.
- **Hands:** the hand is effectively kinematic. On a pinch, the **8 nearest cloth particles are pinned** with infinite
  stiffness to the fingertip collider.
- **Friction:** one collision material with **µs = 1.0, µk = 0.6**, used for both cloth-cloth and cloth-table contact.
- **Gravity:** reduced to **3 m/s²** (not 9.81).
- **Solver:** fixed step 0.02 s with 4 substeps. Self-collision is particle-based with few iterations.
- **Plasticity:** bending is set with a "max bending" dead-zone plus plastic creep.

The paper itself documents none of these parameters. They come from the public repo, whose last commit (Nov 2023)
post-dates CVPR 2023 and whose hardware differs from the paper. So they are the best available evidence, **not
verified to be the exact settings used for the released dataset**. The inter-layer friction is nominally high, close
to the measured cotton µs. But Obi's PBD friction is applied per contact by position correction under reduced
gravity, so "how well buried layers stick" is a property of that solver, not a validated property of cotton.

### Cited findings
- **Paper (Sec. 3.1):** "We developed our VR recording framework based on Unity [7] ... The cloth physics simulation in
  Unity is achieved by Obi [4]."
  - The grasping system lets users "grasp or release any point on the garment surface when two virtual fingertips
    make contact with the garment."
  - Hardware: HTC Vive Pro + **Noitom Hi5** gloves.
  - Per-frame "deformed garment mesh and hand poses" are saved, then **re-rendered** offline as multi-view RGB-D. So the
    ground truth is the Obi mesh as recorded live, not a re-simulation.

  [PR, CVPR 2023] — [arXiv 2303.13913](https://arxiv.org/abs/2303.13913)
- **Supplement A.2:** frames are captured "in Unity at the speed of 10 FPS". Table 4 gives Shirt Folding as 989
  instances / 993 videos / 66,830 frames. The paper gives **no** solver, friction, mass, stiffness or time-step values,
  and no realism-limitation discussion beyond the Supp. C real-data demo. Supp. C: to narrow the sim-to-real gap they
  retrain on depth only. — [arXiv 2303.13913](https://arxiv.org/abs/2303.13913)
- **Repo identity and caveat.** The GarmentTracking README states that "The dataset is collected by VR-Garment recording
  system" and links `github.com/xiaoxiaoxh/VR-Garment`. — [GarmentTracking README](https://github.com/xiaoxiaoxh/GarmentTracking)

  The VR-Garment README lists **VIVE Tracker 3.0 + VRTRIX data gloves** and Unity 2021.3 LTS
  (`ProjectSettings/ProjectVersion.txt`: 2021.3.19f1c1). The last commits ("update project", "update doc") are dated
  1 Nov 2023. The grasp code also contains a robot-reachability check (`IsGraspPointValid`, `robotMaxRange` 0.84 m),
  which suggests this is the later UniFolding-era version. **Hardware differs from the paper (Hi5 vs VRTRIX).** —
  [VR-Garment repo](https://github.com/xiaoxiaoxh/VR-Garment) [repo]
- **Time step** (`ProjectSettings/TimeManager.asset`): Fixed Timestep 0.02 s. In `Assets/Scenes/Imitation2/ClothImitation2.unity`
  the Obi updater has `substeps: 4`, i.e. a **5 ms substep**. Solver backend `m_Backend: 1`; `continuousCollisionDetection: 1`;
  `collisionMargin: 0.0005`; `damping: 0`; `sleepThreshold` overridden to 0 in the script. [repo]
- **Solver iterations** (scene file):

  | Constraint | Iterations | SOR |
  |---|---|---|
  | distance | 12 | 1.0 |
  | bending | 1 | 0.7 |
  | particle-collision (self-collision) | 3 | 0.34 |
  | particle-friction | 1 | 1.0 |
  | collider collision / friction | 1 / 1 | — |
  | pin | 5 | — |

  Tether, volume, shape-matching and skin constraints are disabled. The "flattening2" branch of the script raises
  distance iterations to 15, particle-collision iterations to 12 (SOR 0.8) and particle-friction iterations to 2.
  The plain folding path keeps the scene defaults. [repo]
- **Friction material.** `Assets/Resources/HighStaticFriction.asset` sets `dynamicFriction: 0.6`, `staticFriction: 1`,
  `stickiness: 0`, `frictionCombine: 1`, `rollingFriction: 0.002`. Its GUID (166e0005...) equals the `collisionMaterial`
  wired into `ObiSceneManager` in the scene. The script assigns it to every garment (`actor.collisionMaterial =
  collisionMaterial; actor.selfCollisions = true;`, `ObiSceneManagerImitation2.cs` L297–298). The table is a separate
  Obi collider. [repo]
- **Cloth model** (`ObiSceneManagerImitation2.cs` L282–405):
  - Each garment is a pre-built Obi cloth blueprint `remesh_{1700}_tshirt` (`particleCount: 1700`), loaded from
    AssetBundles.
  - Constraint settings: `stretchCompliance 0` (inextensible up to iteration convergence); `maxBending = 0.005`;
    `plasticYield 0`; `plasticCreep 100`; aerodynamics on (drag 0.05 in scene, overridden per task).
  - Every particle's inverse mass is multiplied by `inverseMassScale`: default 0.3, or random 0.2–0.5 / 0.05–0.2 in the
    flattening branches.
  - `solver.parameters.gravity = (0, −3, 0)` for **all** tasks (L404).
  - Flattening branches randomise `maxBending` (0.02–0.05 or 0.1–0.8) and `stretchingScale` (0.9–1.1). The folding
    path uses the fixed defaults.

  [repo]
- **Hand–cloth interaction** (`Assets/Scripts/Imitation2/ObiCollisionEventHandler2.cs`): on a contact within 3 cm
  (`Mathf.Abs(contact.distance) > 0.03` is skipped) by a finger collider while the glove reports a pinch,
  `FindVertices` selects the **`maxPinnedVertexNum = 8`** nearest particles. They are added to an
  `ObiPinConstraintsBatch` attached to the fingertip collider with stiffness `float.PositiveInfinity`. So grasped
  particles follow the tracked hand **kinematically** (attachment, not friction grasp). Release removes the batch.
  The other finger and hand colliders also collide with the cloth. [repo]
- **Related, not opened.** An Oct 2026 preprint on explicit frictional contact in neural garment simulation appeared in
  search results. [PP, not opened] — [arXiv 2610.33492](https://arxiv.org/pdf/2610.33492)

### Inferences
- [Inf] **Gravity 3 m/s² matters for our "buried layers don't move with the cover" diagnostic.** In Coulomb terms the
  friction a buried layer can resist scales with normal load. Reducing g by 3.3× (with particle mass scaled up 3.3× via
  invMass × 0.3, which cancels in PBD position corrections) lowers the available sticking traction relative to inertial
  and pin-driven forces.
  - The "accelerations below µs·g" stick rule in physics_mechanics.md Q1 becomes µs·3 = **3 m/s²**, not about 10 m/s².
    That is close to normal human hand accelerations (about 2–9 m/s² by our earlier minimum-jerk estimate). So
    VR-Folding probably shows **more** inter-layer slip than real cotton would at the same hand motion.
  - The measured 0.81× relative step motion may therefore overstate real-world decoupling.
  - This is testable in-dataset: compare relative motion against hand acceleration around 3 m/s².
- [Inf] **PBD friction realism.** Obi applies friction as a per-contact tangential position correction bounded by µ
  times the normal correction, with only **1 friction iteration and 3 self-collision iterations at SOR 0.34**. With
  under-converged contacts, static friction in stacks is effectively weaker than µs = 1.0 implies: contacts pop in and
  out, and normal corrections are small when layers are separated by a collision margin. Stacks "about 0.7 spacing
  apart" (several mm–cm) may simply not be in contact in Obi terms. Obi particle cloth needs particle radius ≥ half
  the separation to register contact, and the radius in the blueprints was not checked.

  **I did not verify Obi's internal friction formulation or the blueprint particle radius in this pass.**
- [Inf] **Bending model.** Obi "max bending" is a slack threshold before the bend constraint engages (compliance 0).
  Combined with `plasticYield 0, plasticCreep 100`, the bend rest shape creeps toward the current shape. Simulated
  folds therefore have **strong memory/plasticity**, which mimics the frozen-wrinkle behaviour argued in
  physics_mechanics.md Q2, but for solver reasons. (Semantics from Obi documentation knowledge, not re-verified.)
- [Inf] **Kinematic pinning of 8 particles** (about 1700/225 ≈ 7.6 mesh particles per tracked particle, so roughly one
  tracked particle) means grasped regions are exactly rigidly attached. Real pinch grasps slip and also pinch several
  layers. In VR-Folding a pinch on a stack pins only the nearest 8 particles, which may belong to one layer. **The other
  layers under a pinch are not clamped.** This would directly produce "buried layer not carried with the cover" during
  carries, unlike the real pinch analysis (physics_mechanics.md Q5.1).

  Go-check: for carried hidden particles, measure whether relative motion is larger when the pinned 8 particles are on a
  different layer.
- [Inf] Net: VR-Folding ground truth is a single-simulator, single-parameter-set world (folding path: no material
  randomisation) with reduced gravity, kinematic grasps and weak self-contact convergence. Statements like "buried
  layers move 0.81× own motion relative to the covering layer" should be reported as **Obi-specific**.

### Gaps
- Not verified that the released VR-Folding data used the repo's settings. The repo is a later version (different
  gloves, robot-reach check), and the folding-task tag's exact branch was not traced through `actionTag` values.
- Obi package version, particle radius / thickness in the `remesh_1700` blueprints (binary AssetBundles), and Obi's
  exact friction/collision algorithm were not inspected.
- No documented realism validation of VR-Garment against real cloth exists in the paper. Only qualitative real-world
  tracking demos (Supp. C, Figs. 10–11).

## Q2. Which simulator has the best documented real-cloth accuracy, at what cost?

### Takeaway
No simulator in this round has documented accuracy on **stacked or buried** real cloth.
- On visible real cloth, prior notes give tuned Chamfer of about 6–17 cm for MuJoCo/Bullet/Flex/SOFA (Blanco-Mulero).
- cloth-var (preprint) gives calibrated marker errors of Clothilde 37–48 mm < Isaac Lab PhysX 70–78 mm < Genesis PBD
  82–90 mm ≈ Newton VBD 79–94 mm.
- PhysTwin is sub-cm on visible surfaces but has no cloth breakdown.
- GausSim, checked this round, does **not** evaluate cloth at all.

The best-documented real-cloth accuracy found so far is still about 4–9 cm marker error after calibration. That is
larger than our 2.6 cm hidden error measured against Obi.

### Cited findings
- **GausSim** (Shao, Huang, Loy, Dai; ICCV 2025) [PR] is a neural Gaussian-kernel simulator for **elastic objects**.
  - Real dataset READY: moth orchids, carnation, pudding, duck. No cloth, thin-shell or self-contact evaluation.
  - Table 1, ℓ2 error ×10⁻³, seen/unseen: Mothorchids 1.78/1.85, Carnation 3.69/6.02, Pudding 1.12/1.16,
    Duck 2.21/2.36. The authors caution that low unseen errors can come from fast-dissipating or static predictions.
  - Table 2 (A100, Mothorchids): 0.13 s/frame, 2.1 GB GPU memory.

  — [arXiv 2412.17804v3](https://arxiv.org/html/2412.17804v3); [ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/html/Shao_GausSim_Foreseeing_Reality_by_Gaussian_Simulator_for_Elastic_Objects_ICCV_2025_paper.html)
- **cloth-var** [PP] (collected in round 1, datasets_benchmarks.md): calibrated marker error on held-out rollouts is
  Clothilde 37–48 mm, Isaac Lab PhysX 70–78 mm, Genesis PBD 82–90 mm, Newton VBD 79–94 mm. "No simulator reproduces
  real variability magnitude or ordering." Real dispersion between repeats ranges 1.2–118 mm. — [arXiv 2610.10801](https://arxiv.org/html/2610.10801)
- **Rasheed et al.** (CVPR 2020) [PR] trained a vision network on synthetic data from a frictional-contact cloth
  simulator "calibrated and validated against real experiments". 93.6% of real cloth-on-substrate static-friction
  measurements fell within 0.1 of bench values. The extended TPAMI 2022 version ("A Visual Approach to Measure
  Cloth-Body and Cloth-Cloth Friction") covers cloth-cloth friction on several hundred real videos. Numbers per fabric
  were not accessed. — [CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Rasheed_Learning_to_Measure_the_Static_Friction_Coefficient_in_Cloth_Contact_CVPR_2020_paper.html); [TPAMI version record](https://aminer.org/pub/60f3fc9d5244ab9dcb53319c/a-visual-approach-to-measure-cloth-body-and-cloth-cloth-friction)
- An AAAI 2026 paper surfaced in search claims a cloth simulator with "20% reduction in simulation error while running
  3× faster", with a garment sim-to-real benchmark. The page was blocked by bot protection, so title and numbers are
  unverified. — [AAAI OJS 38894](https://ojs.aaai.org/index.php/AAAI/article/view/38894/42856)

### Inferences
- [Inf] **As an EnKF referee or ensemble member on a 6 GB GPU.** Calibrated general engines sit at 4–9 cm error on real
  cloth, about 2–3× our current hidden error. Their value would be as a **diverse** ensemble member (the multi-model
  ensemble gave −7.7%), not as an accurate referee.
  - Cheap PBD/spring-mass (Obi-like, Genesis PBD, PhysTwin-style Warp spring-mass) fits easily: 1700 particles × 48
    members is trivial on a laptop GPU.
  - An IPC-class solver per member would not fit the time budget (not measured here; see Gaps).
- [Inf] Because VR-Folding itself is Obi/PBD, a PBD forecast member tuned to Obi parameters (g = 3, µs 1.0 / µk 0.6,
  8-particle pins) would be **closer to the dataset's ground truth than to real cloth**. Any gains from it on
  VR-Folding are partly "simulator matching" and must be confirmed on real data (RGBench).

### Gaps
- Not opened this round: C-IPC (Li, Kaufman, Jiang, SIGGRAPH 2021), DiffCloth (TOG 2022), NVIDIA Warp/Newton cloth
  (VBD) papers, Genesis docs, ARCSim real-data papers (e.g. Wang et al. 2011 data-driven cloth; Miguel et al. 2012),
  MPM cloth (e.g. Jiang et al. 2017 anisotropic MPM), Spring-Gaus (only round-1 numbers via PhysTwin Table 1), and
  neural-subspace cloth. No real-cloth accuracy numbers, speed or stacked-layer friction fidelity are recorded for
  them here. I have training-knowledge impressions (for example, C-IPC is far from real-time) but deliberately did not
  record them as facts.

## Q3. Measured knit-jersey properties, and does any work validate simulated stacked layers against real measurements?

### Takeaway
One opened KES-FB table gives a 100% cotton single jersey **B = 0.0066 gf·cm²/cm, 2HB = 0.0081 gf·cm/cm, MIU = 0.205**
(probe-on-fabric). A cotton/PU jersey gives B 0.0162, 2HB 0.0432, MIU 0.280. These sit at the low end of round 1's
patent ranges and **bending hysteresis is as large as or larger than the elastic term**. No fabric-on-fabric knit
friction at 1–5 Pa, no fabric-on-table value, and no study of slip between stacked garment layers during handling was
found. Composite-forming literature measures inter-ply slip at much higher pressures.

### Cited findings
- **Ramaiah, Radhalakshmi & Nachane**, "Comparative Analysis of Low-Stress Mechanical Properties of Woven and Knitted
  Apparel Fabrics" (fibre2fashion technical article; trade publication, not peer-reviewed). Table 3 is KES-FB, mean of
  10 tests on 5 specimens.
  - Fabric A: single jersey, 100% cotton, unfinished. B 0.0066, 2HB 0.0081, G 0.47, MIU 0.205, MMD 0.0100,
    thickness 0.919 mm.
  - Fabric B: single jersey, 95/5 cotton/PU. B 0.0162, 2HB 0.0432, MIU 0.280, thickness 0.943 mm.
  - Woven shirting C: B 0.0270, MIU 0.191. Woven suiting D: B 0.1249.
  - The text notes "Higher value of MIU ... is observed in knitted fabrics."
  - Units are not printed in the table; standard KES units are gf·cm²/cm (B) and gf·cm/cm (2HB).

  — [fibre2fashion PDF](https://static.fibre2fashion.com/articleresources/PdfFiles/60/5963.pdf)
- KES B definition (bending rigidity per unit width, gf·cm²/cm). — [NCSU TPACC Kawabata page](https://textiles.ncsu.edu/tpacc/comfort-performance/kawabata-evaluation-system)
- **Inter-ply friction in composites** (dry and prepreg fabrics): measured with clamped-platen or sled rigs. The
  coefficient depends on normal pressure and relative fibre orientation, and is highest for parallel fibres. Inter-ply
  sliding causes out-of-plane wrinkling during forming. These pressures are far above garment self-weight. —
  [Nottingham repository (Lawrence et al.)](https://nottingham-repository.worktribe.com/output/15929997);
  [Lawrence PhD thesis](https://eprints.nottingham.ac.uk/79892/1/Lawrence_Guy_4227730_final.pdf);
  [Appl. Compos. Mater. s10443-020-09846-y](https://link.springer.com/article/10.1007/s10443-020-09846-y) (search-summary level)

### Inferences
- [Inf] Bending length for Fabric A: 1 gf·cm²/cm = 9.81×10⁻⁵ N·m, so B ≈ 6.5×10⁻⁷ N·m. With ρ_A g ≈ 1.8 N/m²,
  c = (B/ρ_A g)^(1/3) ≈ **0.71 cm**. This confirms round 1's sub-spacing estimate.
- [Inf] 2HB ≥ B means a large fraction of bending moment is frictional hysteresis. Real jersey folds therefore hold
  shape (memory), consistent with friction-locked slack. Obi's plastic-creep bending reproduces this qualitatively.
- [Inf] Our tuned Obi µs = 1.0 is in the measured woven cotton range (0.57–1.14, round 1). The **reduced gravity**,
  not µ, is the main departure from real friction physics in VR-Folding.

### Gaps
- No fabric-on-fabric µs/µk for cotton **knit** jersey at 1–5 Pa. KES MIU (0.205–0.280) is a steel-wire probe on
  fabric at about 50 gf, not fabric-on-fabric.
- No fabric-on-table (wood/laminate) friction value found.
- No experimental study of slip between stacked garment layers during handling, and no work validating simulated
  buried/stacked layers against real measurements. Not found in round 1 or round 2.
- Rasheed et al. TPAMI cloth-cloth µ table: not accessed (best lead for real cloth-cloth static friction from video).
