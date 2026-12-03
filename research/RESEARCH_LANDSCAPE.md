# Eight fields converge on hidden folded cloth

**Date:** 3 Dec 2026. **Built from:** the notes in `research_notes/Cloth state estimation new directions/` (literature rounds 1–2, own diagnostics N1–N8, the prior-idea inventory, `SYNTHESIS_SPINE.md`) and the older project documents they cite. Sources are named by the identifier recorded in those notes (arXiv id, venue and year, or project file); no new searching was done for this map.

**Bottom line.** Hidden-state estimation of folded cloth sits where eight fields meet, and no single field owns it. Computer vision supplies trackers and canonical correspondence but stops at the visible surface. Geometry and topology explain *why* the problem is hard (layer order is not identifiable from a top view without the fold history) but their rigidity and distance constraints are slack on real hidden cloth. Physics predicts friction-locked, history-dependent hidden layers — yet the benchmark's own physics is an unvalidated PBD solver. Robotics shows that working folding systems avoid the problem by making cloth visible first, and fail on layer count at the grasp, not on in-plane drift. Estimation theory and data assimilation give the sharpest diagnosis: when observations carry no information about the hidden part, no update rule helps; only a better or more diverse forecast, new sensing, actions, or a change in what is estimated can. Machine learning offers the forecast improvements (diverse ensembles, distributional training) and warns that video foundation models fail object permanence. Adjacent domains (liver surgery, sea ice, object permanence) independently confirm the "multi-model helps, estimate the hidden cause" pattern. Benchmarks are the weakest link: no public real dataset has folds, actions and hidden-layer ground truth, and common metrics cannot see wrong-layer error. In our project, the combinations that passed or look strongest are **DA multi-model ensembles × ML diversity** (passed, −7.7%), **topology × filtering** (non-crossing memory, passed go-check), and **full-garment state** (N7, post hoc, −6.7% / −13.8% in rollout).

## How the fields connect to the problem

The diagram shows each field, the part of the problem it speaks to, and what it has given the project so far (✔ tested and helps, ✘ tested or reasoned out, ○ untested).

```
                          HIDDEN STATE OF FOLDED CLOTH
          (buried, carried cloth; motion not visible at the time it happens)
                                       |
   +-----------------+-----------------+------------------+------------------+
   |                 |                 |                  |                  |
 OBSERVE           FORECAST          REPRESENT           ACT / SENSE       EVALUATE
 (what is seen)    (how hidden       (what the state     (create new       (what counts
                    cloth moves)      is)                 information)      as right)
   |                 |                 |                  |                  |
 Computer vision   Physics &         Geometry &          Robotics          Benchmarks &
  - trackers ✔      mechanics         topology            - task-state ○    datasets
  - canonical       - PBD hybrid ✔    - SfT/ARAP ✘        - active/EIG ○    - VR-Folding ✔
    corresp. ○      - physics-only ✘  - layer order /     - tactile ○       - 2nd sim ○
  - generative      - friction          non-crossing ○✔   - extra views ○   - real endpoint
    completion ○      slaving ✘(Obi)   (go-check passed)                     GT ○
  - amodal ✘        - material ID ✘  - simple-fold                         - metrics:
                  ML                    family ○                              layer order,
                    - ParticleFormer ✔ - full-garment                         next-grasp ○
                    - more data ✔        state ○ (N7)
                    - multi-model ✔  
                    - distributional ○
                    - video WMs ✘
   |                 |                 |                  |                  |
   +--------+--------+--------+--------+---------+--------+---------+--------+
            |                 |                  |                  |
     Estimation theory / data assimilation (the glue):
       EnKF + localisation ✔ | model-error: multi-physics ✔, bias correction ✘(no bias, N3)
       observability (Gramian) ○ | hybrid modes (IMM/RBPF) ○ | smoothing ✘ | score filters ✘
            |
     Adjacent domains (evidence by analogy):
       liver surgery (estimate hidden cause; averaging models helps) | sea ice (carried floes)
       object permanence (carrier prior) | human mesh recovery (multi-hypothesis, no calibration)
       non-rigid SLAM (negative transfer) | composites (inter-ply friction at high pressure)
```

**Evidence-strength scale used in the tables.** *Own-measured*: measured in our system or on VR-Folding ground truth (N1–N8, NSR, DRR). *Strong*: peer-reviewed with numbers in a closely matching setting. *Moderate*: peer-reviewed or preprint numbers in an adjacent setting, or verified full text. *Weak*: abstract or search snippet only, or our own reasoning. **Status** is one of *tested*, *untested* or *ruled out* (with a short qualifier).

## Computer vision: strong on the surface, silent below it

| Subfield | Research direction | What it offers our problem | Evidence | Key sources (as recorded) | Status in project |
|---|---|---|---|---|---|
| Point tracking | Long-term 2-D point trackers as observations | Label-free identity for visible cloth | Own-measured | TAPNext++ (2604.10582), CoTracker3, Track-On2 — moved re-ID 44% / 35% (pattern / plain), filter penalty +20% to +75% (NSR Step 2) | **Tested** — TAPNext++ + sceptical gate adopted |
| Point tracking | Tracker fine-tuning on rendered cloth; self-training | Close the plain-cloth gap | Moderate | BootsTAP, AnthroTAP (gain overstated per VER); aRTF texture ablation 35.1 vs 54.3 mAP | **Untested** (F10) |
| Point tracking | Per-point learned trust / uncertainty | Heteroscedastic R | Weak | ViTrust (2611.28815, abstract only) | **Untested** (F14) |
| Point tracking | Coded / printed markers | Drift-free identity | Own-measured | ArUco cloth 38–50% worse than TAPNext++ (NSR 2f) | **Ruled out** as replacement; hybrid untested |
| Canonical correspondence | Per-pixel canonical (panel, u, v) / NOCS maps | Non-drifting identity incl. back panel | Own-measured (N7) + Strong lit | GarmentNets, GarmentTracking (CVPR 2023), Guided Deformation Prior (2405.10934, best VR-Folding Dcorr 2.36 cm), ClothAtlas (2610.16293), CoRL 2025 in-air system (2509.03889), DefO-Flow per-pixel canonical coordinates (2612.03960) | **Untested** as a filter observation; N7 bounds its add-on value at −3.4% / −2.9% |
| Generative full-state estimation | Diffusion / masked-token / flow-matching completion from a partial cloud | Single-frame prior for never-seen cloth; initialiser for mid starts | Moderate (no occluded-only error reported anywhere) | ClothCode (2610.14200; T-shirt MDE 1.211 cm, own sim; free rollout 0.725 → 1.654 cm), UniClothDiff (2503.11999), ICL world model (2610.30988), ClothAtlas | **Untested** (F24, F25) |
| Layered representation | Layered depth image with hidden-layer hypotheses | Explicit hidden layers per pixel | Moderate | ClothCast (2611.29369): occluded Chamfer 14.2 → 9.4 mm, hidden points 15.2 mm; layers "not reliably where revealed" | **Untested** (F23) |
| Layer segmentation | Upper/lower layer labels; occlusion-level segmentation | Layer count and fold state | Moderate | AdaFold (2403.06210; MAE 0.39 → 0.04), topological-dynamics jacket graph (2504.20720), MEDOR (2206.02881) | **Untested** (F22) |
| 4-D reconstruction | Mesh-attached Gaussian splatting / render-loss filtering | Predict-and-correct for visible surface | Moderate | Cloth-Splatting (2501.01715; 16.5 → 9.5 mm from 1 to 2 views), CloDS (2602.01844), DefO-Flow, PhysTwin (2503.17973) | **Untested**; all need multiview or worn-garment setting |
| Amodal perception | Learned amodal completion / tracking | Fill occluded objects from appearance | Strong (negative) | TAO-Amodal (+3.3% / +1.6% only); IntPhys 2 (2506.09849; V-JEPA 2 57.5% vs humans 96.4%) | **Ruled out** as a hidden-state predictor |

**Searched and deprioritised.** Clothed-human layered reconstruction (DAMA 2605.21001, ReMu 2508.01381, ReLoo 2409.15269, AvatarAnyone, TERZI, MagicGarment): worn garments, body-garment layers rather than folds of one garment, so they contribute only the idea of a layer-order penalty. Spline extension of occluded boundaries ("Robustness without Wrinkles" 2606.14188): snippet only. Endoscopic Gaussian splatting: masks tools rather than modelling hidden tissue (see adjacent domains).

## Geometry and topology: they explain the ambiguity, not the motion

| Subfield | Research direction | What it offers our problem | Evidence | Key sources | Status in project |
|---|---|---|---|---|---|
| Shape-from-Template / isometry | Inextensibility cones, maximum-depth heuristics, tethers | Place hidden points from visible ones | Own-measured (negative) | SfT literature (`deep_sft_isometry.md`); tether oracle −4.4% VR-mid / −7.4% VR start (NSR Step 4); 39–43% of hidden near pairs compressed > 10% (SFT Fact 4) | **Ruled out** (slack cloth) |
| Local rigidity | Kabsch / ARAP / twin / gripper anchors | Propagate visible rigid motion to hidden cloth | Own-measured (negative) | DRR §4; N1 (any-visible oracle 1.25 vs filter 0.84); N2 (moving hidden share rigid motion with ≥ 3 tracked visible in 1.6–11.0%) | **Ruled out** |
| Developable surfaces | Ruling extension, hole interpolation | Fill near curved visible cloth | Own-measured | Applies to ~1–2% and ~0.3% of hidden particle-frames (SFT Fact 7) | **Ruled out** (reach) |
| Origami layer order | Facewise layer-order constraints (antisymmetry, transitivity, taco-taco, taco-tortilla) | Exact validity check of a layer hypothesis; the non-crossing rule | Strong (theory) + Own-measured | Akitaya, Demaine & Ku (8OSME 2024), Flat-Folder; non-crossing side memory carries 22–23% of hidden error (DRR §6) | **Tested** as a go-check (passed); not built |
| Fold families | Simple-fold parametrisation: 3 + 2k continuous dims + ≤ 4^k discrete choices | Compact fold-structured hybrid state | Weak (own derivation) | `topology_folding_representations.md` Q1; Arkin et al. (cs/0011026) | **Untested** (residual on GT not measured) |
| Identifiability of layer order | Counting states consistent with a top view | Fundamental limit L2 | Own-measured (enumeration) | Stamp counts match OEIS A000136; with perfect visible identities, layer order ambiguous in 13–52% of observations for 2–4 folds, unique given fold history | **Tested** (enumeration) |
| Fold-line descriptors | Border-based fold-state vectors | Fold-line targets for task metrics | Moderate | CloSE (2504.05033, ICRA 2026): VR-Folding T-shirt RMSE 0.13 / 0.20 (first / second fold) | **Untested** (G10) |
| Rope crossing topology | Over/under crossing lists with Reidemeister simplification | Template for discrete-label consistency | Moderate | HANDLOOM (CoRL 2023), KnotDLO (2506.22176) | **Untested** (template only) |
| Intrinsic matching | Gromov–Wasserstein, functional maps | Label-free correspondence | Strong (theory, negative) | MATH #42–44: zero cost difference to a one-spacing slip; flat cloth has no curvature | **Ruled out** by maths |

**Searched and deprioritised.** Persistent homology and Morse cell decompositions (2011.11693, 2405.17257) and homotopy-class grasp planning (Grasp Loop Signature, 2403.01611): describe openings and loops, not buried layers; search summaries only. General NP-hardness results for flat foldability (Bern & Hayes 1996): true but irrelevant for ≤ 4 human folds, where the fold sequence certifies validity. Robertson's isometric folding theorem: not read in the original.

## Physics and mechanics: right about real cloth, unverified for the benchmark

| Subfield | Research direction | What it offers our problem | Evidence | Key sources | Status in project |
|---|---|---|---|---|---|
| Textile friction | Fabric-on-fabric static / kinetic friction | Stick vs slide of buried layers | Strong (wovens), Weak (knits) | Sülar et al. 2013: µs 0.57–1.14, µk 0.12–0.72 (woven cotton); no knit-on-knit data at 1–5 Pa | **Tested indirectly**: friction slaving does not hold in VR-Folding (N1, N6) |
| Bending mechanics | KES bending rigidity, bending length, friction-locked slack | Why hidden wrinkles are history-dependent and sub-grid | Moderate | KES single jersey B 0.0066 gf·cm²/cm → bending length ≈ 0.71 cm (`physics_simulators_round2` Q3); friction ~7× the buckling load at 4 cm (`physics_mechanics` Q2) | **Untested** as a model component |
| Stick-slip / regimes | Discrete stick/slip regime per patch | Mode latent for the forecast | Weak (hypothesis) + Own-measured | `physics_mechanics` Q1.6; N6: slip ratio flat in hand acceleration (0.63 → 0.57); N8: modes relative to the hand exist | **Tested** (N6, N8): not friction-limited; modes exist |
| Simulators (benchmark) | What produced VR-Folding's ground truth | Validity of all buried-motion conclusions (L5) | Strong (code read) | VR-Folding = Unity + Obi PBD (CVPR 2023 §3.1); VR-Garment repo: µs 1.0 / µk 0.6, 8-particle kinematic pinch, plastic creep, 3 self-collision iterations; gravity −9.81 after loading (own verification) | **Tested** (repo audit); physics never validated against real layers |
| Simulators (general) | Calibrated engines' real-cloth accuracy | Whether physics can referee | Strong | Blanco-Mulero (RA-L): Chamfer ~0.06–0.17 (units likely m); cloth-var (2610.10801): calibrated marker error 37–94 mm | **Tested**: physics-only ruled out on VR; PBD blend adopted |
| Physics twins | Per-object spring-mass / shell twins from video | Diverse ensemble member | Moderate | PhysTwin (2503.17973; sub-cm visible, needs 3 views, no cloth breakdown), HermiteTwin (2611.27282, abstract), MorphTwin (2611.25963, listing) | **Untested** (D11, low priority) |
| Real-to-sim | Single-image real-to-sim + simulator-in-the-loop MPC | Closed-loop correction from an estimated state | Moderate | 2606.24552 (FLASH; towel folding 9/10 vs 3/10 without MPPI; open-loop replay 13.6 mm vs 5.2 mm floor) | **Untested** |
| Material identification | Online or in-context material inference | Garment-specific forecast on real data | Moderate | ICL world model (2610.30988; matched context 1.5×), AdaptiGraph (2407.07889), RAPID (2603.18246), DiffCP (2311.05141); cloth-var: material explains 61% of variance | **Ruled out on VR-Folding** (no material variation in the folding path); untested on real data |
| Determinism | Repeat-variability of real cloth | Irreducible forecast floor (L3) | Moderate (preprint) | cloth-var: repeat spread 1.2–118 mm; 55–118 mm light cloth in dynamic folds | **Untested** in project (no real hidden GT) |

**Searched and deprioritised.** C-IPC, DiffCloth, Warp/Newton VBD, ARCSim, MPM cloth, Spring-Gaus, neural subspace cloth: not opened, no real-cloth or stacked-layer accuracy found. GausSim (ICCV 2025): elastic objects, no cloth. Composite inter-ply friction (Lawrence et al.): pressures far above garment self-weight. Air drag: matters for exposed flaps in fast swings, not for buried layers (`physics_mechanics` Q1.5).

## Robotics: working systems sidestep hidden state, and fail at the grasp

| Subfield | Research direction | What it offers our problem | Evidence | Key sources | Status in project |
|---|---|---|---|---|---|
| Manipulation state representations | Make cloth visible first, act on visible correspondence / keypoints / point cloud | What "state" manipulation needs | Strong | SpeedFolding (2208.10552), Cloth Funnels (2210.09347), FlingBot (2105.03655), UniFolding (2311.01267), GarmentLab (2411.01200), FoldBack (2610.10462), pi0 / pi0.6 (2410.24164, 2511.14759) | **Untested** as a reformulation (D5); N4 sized it |
| Failure analysis | Which perception errors break folding | Task-relevant targets | Strong | Grasp failures dominate (FlingBot 100% of real failures; Doumanoglou 68%); hidden-layer failures = layer count/order at the grasp (UniFolding, FlingBot, SSFold 100% → 83% / 67%) | **Untested** (metrics O2) |
| Task sensitivity to state error | Swap estimated vs true state, keep the planner | Link our metric to success | Moderate | MEDOR 0.391 → 0.651 → 0.800 → 0.870; Cloth-Splatting MPC 7.3 / 1.2 / 0.8 (×10⁻³); 2606.24552 9/10 vs 6/10 | **Untested** (O3) |
| Confidence gating and retry | Act only above confidence; rotate/retry | Use calibrated uncertainty for decisions | Moderate | CoRL 2025 in-air system (68.9–80% "correct or safely deferred"), FoldBack 45.7% → 75.2% | **Untested** |
| Active / interactive perception | POMDP over small discrete states; reveal primitives | Create the information that is absent passively | Moderate | Doumanoglou ICRA 2014 (100% vs ≈90%), Monsó POMDP (70% vs 20% under total occlusion), DAVS (2403.05177), RSS 2025 map-space belief (2502.20606), RotateIt! (2609.19817), Right-Side-Out (2509.15953) | **Untested** (D6); no EIG over continuous cloth geometry exists |
| Tactile sensing | Layer counting in the gripper | Direct observation of the discrete layer state | Strong | ReSkin (2207.11196): 1.000 / 0.999 / 0.866 / 0.478 for 0–3 layers; DenseTact rubbing 98.21% (2409.09849); visuotactile grasp check 99.7% (2509.03889) | **Untested** (needs hardware); cannot locate buried cloth |
| Extra views | Second / wrist / active / below-table cameras | Hidden coverage, grasp-local layer info | Own-measured + Moderate | N5: 4 obliques +10–12 points, below-table +3–6; Cloth-Splatting 1 → 2 views 16.5 → 9.5 mm; FoldNet++ wrist 96% vs 58%; ActiveUMI 80% vs 40% | **Tested** (N5 crude splat model) |

**Searched and deprioritised.** End-to-end VLAs as estimators (pi0, Gemini Robotics 2503.20020): keep no explicit cloth state and report no hidden-layer failure category. Active touch for texture and edge following (Sunil et al. CoRL 2022; 2209.13042; 2602.12918): identifies material, not configuration. Below-table cameras: no robot cloth system uses one, and N5 shows little gain for mid-stack layers.

## Estimation theory and data assimilation: the diagnosis that unifies the failures

| Subfield | Research direction | What it offers our problem | Evidence | Key sources | Status in project |
|---|---|---|---|---|---|
| Ensemble Kalman filtering | 48-member EnKF with graph localisation | Scalable recursive estimation | Own-measured | PL §5g (localisation essential); N3 side result (~11% from the ensemble update) | **Tested**, adopted |
| Model error: multi-physics ensembles | Members run different models | Bias diversity + spread | Strong + Own-measured | Meng & Zhang 2007 (Multi2 ~58% vs single 46–55%); our multi-model −7.7% / −4.4% (DRR §5); C1 ρ ≈ 0.778 | **Tested**, passed on dev |
| Model error: bias correction | Dee & da Silva, low-dimensional model-space bias (LDM) | Correct systematic drift | Strong (geoscience) / Own-measured (negative) | Li et al. 2009 (LDM best in data-sparse regions); N3: β 0.988 / 0.979, no average bias | **Ruled out** for average bias; context-conditional bias untested (H6) |
| Model error: inflation / stochastic forcing | Additive noise from real error samples; superfloe forcing | Honest, physically targeted spread | Strong | Li et al. 2009 (additive beats multiplicative); Chen, Deng & Stechmann superfloe (2105.13569) | **Untested** (D30, O10) |
| Learned model error | Increment learning; generative model error in 4D-Var | Learn what the model misses | Moderate | Farchi et al. 2021 (increments capture ~31% of true error; ~0 where unobserved); Chen et al. 2022 FV3; Bocquet, Finn & Cheng (2610.17333) | **Ruled out** (filter-state training D12); generative variant untested (D15) |
| Lagrangian DA | Tracer positions in the state; saddle / shear failures | Explains why unobserved variables fail; drifter-placement analogue | Strong | Apte & Jones 2013 (NPG); Kuznetsov et al. 2003; Salman et al. | **Untested** (O9 Lie-algebra coordinates; F20 query placement) |
| Observability | Empirical observability Gramian, unobservability index | Formal statement of L1; ranks visible points | Strong (formula verified) | Krener & Ide 2009 (via Boyacıoğlu et al. 2310.00127); Qi, Sun & Kang 2015 (TPWRS) | **Untested** (O8) |
| Hybrid discrete–continuous filters | IMM, RBPF, object-permanence filter, contact-mode RBPF | Motion-mode latent per patch | Moderate | OPF (2403.08231; 0.0114 vs 0.0629), OPNet (carried 56.0 vs 28.3 IoU), contact RBPF (2310.04637), IMM-MOT (+0.5 AMOTA only); N8 | **Untested** (D9; modes exist, unobservable) |
| Smoothing | EnKS, bridges, IEnKS | Use reappearance to fix the past | Own-measured (negative) | Oracle ceiling −1.9%; 19% of hidden particle-frames reappear (DRR §4) | **Ruled out** |
| Score / particle-flow filters | EnSF, EnFF, particle flow, KalmanNet | Non-Gaussian updates | Moderate (negative for us) | EnSF-LR (2606.28264): unobserved variables unconstrained, EnKF regression re-added | **Ruled out** as a swap |
| Calibration | Adaptive conformal inference; weighted conformal | Honest coverage online | Own-measured | ACI cov95 0.94–0.96 sim/VR (PL §6); DOT never-reappearing 0.21; L4 | **Tested**, adopted (limited to revealed points) |
| Association | Probabilistic data association per member | Soft use of unreliable tracks | Weak (standard construction) | `data_assimilation_model_error` §5; sequential MCMC for unknown tracer locations (2305.00484, title only) | **Untested** (O15) |

**Searched and deprioritised.** SPPT / SKEB / RTPS and Houtekamer et al. model-error comparisons: not opened (gaps). Particle filters over full configurations: dimension 675 makes them impractical without strong structure. Deterministic LETKF: removes sampling noise, but hidden error is information-limited.

## Machine learning: better and more diverse forecasts, not smarter updates

| Subfield | Research direction | What it offers our problem | Evidence | Key sources | Status in project |
|---|---|---|---|---|---|
| Learned simulators | Transformer particle dynamics (ParticleFormer) | The forecast backbone | Own-measured | ParticleFormer (CoRL 2025, 2506.23126); velocity input −4.7% / −6.7%; more data −9.4% / −2.7% | **Tested**, adopted |
| Learned simulators | Particle-grid hybrids; generic particle world models | Robustness to fewer views; representation diversity | Moderate | PGND (2506.15680; cloth MDE 0.045 vs 0.059 m), GPWM (2611.08338, abstract), PointCast (2609.28393, listing) | **Untested** (D26) |
| Cloth world models | Layered generative forecasting with rigid gripper prior + learned residual | Closest prior art; a structurally different ensemble member | Moderate (preprint) | ClothCast (2611.29369): rigid prior 21.2 mm → 14.5 mm; carries hardest; single sample, no persistent state | **Untested** (O17) |
| Cloth world models | Token / flow-matching world models with short history | Full-state forecasting and planning | Moderate | ClothCode (2610.14200), ICL world model (2610.30988), LaGarNet (2611.37632) | **Untested** |
| Video foundation models | Video generation / JEPA world models | General physical prior | Strong (negative) | IntPhys 2 (V-JEPA 2 57.51%, Cosmos 49.41%, humans 96.44%); Physics-IQ best 29.5/100; Cosmos and V-JEPA 2-AC worse than ClothCast on cloth (17.21 / 17.11 vs 20.93 dB PSNR) | **Ruled out** as forecaster |
| Distributional dynamics | Fair / almost-fair CRPS training, noise retrofits, diffusion surrogates | Honest spread ∝ carried distance; member decorrelation | Strong (weather/PDE), none on cloth | FGN (2506.10772; −6.5% CRPS, −5.8% ens-mean RMSE vs GenCast), AIFS-CRPS (2412.15832), Diaconu et al. retrofit (2603.01949; −20% to −54% rollout CRPS), Kohl et al. (2309.01745; diffusion 20–100× slower) | **Untested** (D4); its "under-transport" motivation disproved by N3 |
| Ensembles | Diversity from data / representation vs seeds | Lower member correlation ρ | Strong (classification) | Gontijo-Lopes et al. ICLR 2022; Fort et al. (1912.02757); NCL (Brown et al. JMLR 2005) | **Tested** (3 models); diverse members untested (E2) |
| Test-time adaptation | In-context material / dynamics embedding | Garment-specific forecasts on real data | Moderate | ICL world model (2610.30988), AdaptiGraph (2407.07889), RAPID (2603.18246) | **Untested** (needs real or multi-material data) |
| Training for filtering | Input noise, unrolling, hidden-weighted loss, filter-state training, train-through-filter | Match training to filter use | Own-measured | P5 §11 (no VR gain on 8 + 8 episodes); D12 rejected; AD-EnKF untested | **Ruled out** (mostly, on small validation); D8 and D15 untested |
| Human-style multi-hypothesis priors | Normalising-flow / diffusion pose priors with guidance | Multimodal hidden configurations | Moderate | HuManiFlow (CVPR 2023; invisible-joint spread 2.7–3.2×; best-of-100 25–30% better), ScoreHMR (CVPR 2024), ProHMR | **Untested** (G7); no calibration reported in that field |

**Searched and deprioritised.** HOOD, ContourCraft, MeshGraphNets successors, DINO-WM, 3D-IntPhys: not opened, no occluded-cloth numbers. Equivariant backbones (EGNN, SEGNN): no evidence for occlusion. Score-based data assimilation with trajectory diffusion (SDA): bounded by the smoothing ceiling for accuracy. Negative-correlation learning formulas: could not be extracted, not cited.

## Adjacent domains: the same pattern, found independently

| Domain | Direction | What transfers | Evidence | Key sources | Status in project |
|---|---|---|---|---|---|
| Surgical / liver registration | Estimate the hidden *cause* (boundary forces on the unseen face) with FEM; average unrelated models | Carrier/cause latent; multi-model averaging; sim-trained learners lose | Strong | Heiselman et al. 2024 sparse-data challenge (JMI): best 3.08 mm vs rigid oracle 3.77 mm; averaging two models 2.93 mm; V2S-Net 7.55 mm; coverage plateau above ~20% | **Tested by analogy** (multi-model passed); cause latent untested |
| Surgical ground truth | Invisible IR / UV markers scored at endpoints | Real hidden-motion ground truth | Strong | STIR (2309.16782), STIR Challenge 2024 (2503.24306); DOT UV dye (ICCP 2024) | **Untested** (O16) |
| Soft-tissue filtering | EKF / UKF + FEM | Precedent for physics-model filters | Weak (paywalled) | IEEE Access 2020; IJCARS 2020 UKF (search level) | Not pursued (no EnKF found in tissue) |
| Non-rigid SLAM / endoscopy | Deformation graphs, sliding-window BA, Gaussian-splat inpainting | Visible-surface tracking | Moderate (negative) | NR-SLAM (2308.04036), DefSLAM, EndoGS, SurgicalGaussian | **Ruled out** by equivalence (elastic propagation = tethers/ARAP) |
| Human mesh recovery | Probabilistic pose under occlusion | Multi-hypothesis outputs; occlusion spread | Moderate | HuManiFlow, ScoreHMR, ProHMR; none reports calibration | **Untested** |
| Sea ice | Superfloes and calibrated stochastic forcing for unresolved carried floes | Targeted inflation for carried hidden cloth | Moderate (figures only) | Chen, Deng & Stechmann (2105.13569); Li, Taylor & Deng (2602.17971) | **Untested** (O10) |
| Object permanence | Occluder/carrier prior, multiple hypotheses | Mode prior for hidden patches | Moderate | OPF (2403.08231), OPNet (2003.10469), TCOW (CVPR 2023) | **Untested** (D9) |
| Sliding-interface registration | Piecewise-diffeomorphic deformation with discrete sliding boundary | Layers as sliding interfaces | Weak (summary) | Pace et al. (MIT) | **Untested** |
| Cloth psychophysics | Humans use folds and motion to judge material | Material-from-motion | Weak | Xiao et al. J. Vision 2016; Bi et al. | Not pursued |

**Searched and deprioritised.** Cell tracking with diffeomorphic Kalman priors (2611.40878, listing only) and surgical 3-D point tracking (SurgTAP-3D 2611.11697): visible tracking. Composite-forming inter-ply friction: wrong pressure regime. Animal and soft-robot proprioception: not opened.

## Benchmarks and datasets: the weakest link

| Category | Resource | What it offers | Evidence | Key sources | Status in project |
|---|---|---|---|---|---|
| Sim, human motion | VR-Folding / GarmentTracking | Our ground truth (sim mesh, real VR hand motion) | Strong | CVPR 2023 (2303.13913); HF `robotflow/vr-folding`, 9,767 videos | **Tested** (main benchmark); physics unvalidated (L5), deterministic (L3) |
| Sim, robot, layered GT | ClothCastBench | Second simulator with per-layer GT | Moderate | 2611.29369: 10,000 episodes, mass-spring, layered labels; no release link found | **Untested** (J9) |
| Sim, large-scale | FoldNet++, ClothesNet, GarmentLab, SoftGym, DaXBench, FabricBench | Training diversity; policies | Moderate | 2609.12433 (mesh release not stated), ICCV 2023, NeurIPS 2024, 2611.31577 | **Untested** |
| Real, no hidden GT | RGBench | Real robot folds, single view | Strong | AAAI 2026 (2511.06434) | **Tested** (36 folds; moved-point 90%, plain 41%) |
| Real, partial hidden GT | Flat'n'Fold (multi-view) | Cross-view truth for points hidden in one view | Moderate | 2409.18297; request only | **Untested** (J8) |
| Real, markers | DOT (UV), Coltraro (mocap), cloth-var (mocap + sim twins) | Real dynamics and repeat variability | Strong / Moderate | ICCP 2024; IJRR 2025; 2610.10801 | **Tested** (DOT); others untested |
| Real, grasp-level | ICRA 2024 Cloth Competition, Household Cloth Object Set, aRTF | Grasp and keypoint evaluation | Moderate | 2508.16749; RA-L 2022; 2401.01734 | Not used |
| Metrics | Dcorr / A3cm, Chamfer, coverage; proposed layer-order accuracy, front-of-visible rate, next-grasp error, repeat-normalised error | What counts as "right" | Moderate | `datasets_benchmarks` Q4: no published metric penalises wrong layer; A3cm counts wrong-layer as correct below 3 cm | **Untested** (J5, J1 modified, O2) |

**Searched and deprioritised.** Human-body datasets (4D-DRESS, CLOTH4D, ActorsHQ): even 106 cameras cannot label inner layers; no manipulation. Action-only robot datasets (LeRobot sets, Open X-Embodiment, DROID): no cloth state. HOI4D, ARCTIC, DexYCB: rigid or articulated objects. Hidden-layer capture by CT, EM trackers or RFID: static or distorted, no cloth-manipulation use found.

## Relationships: which fields combine, and where their assumptions clash

| Combination | Relationship | Why | Project evidence |
|---|---|---|---|
| Data assimilation (multi-physics) × ML (ensemble diversity) | **Complementary** | Both say error falls through bias diversity; ML says *how* to make members differ (data, representation) | Multi-model −7.7% (passed); C1 predicts saturation unless members decorrelate |
| ML (distributional dynamics) × Data assimilation (stochastic forcing) | **Complementary** | Both replace ad-hoc inflation with state-dependent spread; N3 says spread, not bias, is the target | Untested (D4, D30) |
| Topology (layer order) × Estimation (hybrid filters) | **Complementary** | Discrete layer state as a mode with continuous residual; Akitaya constraints give a cheap validity check | Non-crossing passed go-check |
| Topology (layer order) × Robotics (tactile) | **Complementary** | Touch observes exactly the discrete state topology says is unobservable from above | Untested (D3 × D7) |
| Computer vision (canonical correspondence) × Topology | **Complementary** | Per-pixel panel/side identity feeds layer-order bookkeeping | Untested (D2 × D3) |
| Robotics (active perception) × Estimation (observability, EIG) × ML (calibrated distributions) | **Complementary** | Belief-space loop: calibrated spread → task confidence → act or reveal | Untested (D5 × D6 × D4) |
| Adjacent (liver: estimate hidden cause) × Estimation (mode latents) | **Complementary in form, conflicting in fact** | The cause is identifiable in liver (boundary forces fitted to surface); in our data no observation picks the mode (N8, L1) | D9 kept speculative |
| Physics (friction slaving) × Own diagnostics (N1, N6) | **Conflicting** | Mechanics predicts buried flaps ride with the cover at human accelerations; Obi ground truth shows relative motion ≈ 60–81% of own motion | Unresolved for real cloth (no measurement) |
| Geometry (isometry / rigidity) × Physics (slack, friction-locked wrinkles) | **Conflicting** | SfT assumes taut inextensible surfaces; hidden cloth is compressed and history-dependent | Data side with physics: tethers −4.4% bound |
| Benchmarks (deterministic simulator) × Physics (real variability) | **Conflicting** | A deterministic benchmark has no aleatoric floor; real repeats spread 1.2–118 mm | L3; repeat-normalised error proposed |
| ML (single-frame generative estimators) × Estimation (recursive filters) | **Complementary with a conflict** | Generators supply priors and initialisers; but they have no persistence (ClothCode free rollout doubles error) and score analyses lose cross-covariance transfer (EnSF-LR) | Use as initialiser / member, not as update |
| Benchmarks (Chamfer metrics) × Our correspondence metric | **Conflicting** | Chamfer ignores material identity, so in-plane drift and wrong-layer error are nearly invisible to it | ClothCast's hidden 15.2 mm is not comparable with our ~2.6 cm |
| Video world models × Object permanence | **Conflicting** | Foundation models are near chance on occlusion tests; explicit carrier/permanence priors work | Video models ruled out as forecasters |
| Robotics (what fails) × Our metric (in-plane drift) | **Partly conflicting** | Manipulation fails on layer count/order at the grasp; our headline scores buried in-plane position | SDK should score both (spine C7) |

## Conclusion

The map changes where effort should go. The three fields that dominate the old documents — geometry, filtering update rules and learned identity inputs — are now the best-explored and least promising, because on VR-Folding the buried motion is not in the observations. The under-explored fields are the ones that add information or change the question: robotics (task-relevant state, active reveal, touch), benchmarks (a second simulator, real endpoint ground truth, metrics that see layers), and the ML/DA overlap that makes forecasts honest and diverse. The most useful single insight from the relationships table is that the clashes are mostly between real-world physics and the benchmark, which means several "settled" conclusions about buried motion are only settled for Obi, and the cheapest way to find out whether they hold for cloth is a second simulator before any hardware.
