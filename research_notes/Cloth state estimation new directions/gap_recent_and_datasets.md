# Research round 3 (gap closing): Sep–Dec 2026 arXiv sweep, full reads of five papers, dataset availability

Written 3 Dec 2026, about 30 tool calls. This file extends `lit_recent_cloth_state.md`, `lit_recent_sweep_round2.md` and `datasets_benchmarks.md`, and does not repeat them. All 2026 arXiv items are **preprints** unless a venue is stated.

**Method.** I read arXiv advanced-search listings directly, newest first, filtered by submission date, 1 Sep – 4 Dec 2026:

| Query | Field | Date range | Results |
|---|---|---|---|
| `cloth` | all fields | 1 Sep – 8 Oct | 32 (read in full) |
| `cloth OR garment(s) OR fabric(s) OR textile OR laundry OR folding OR clothes` | title | 1 Sep – 4 Dec | 334 (entries 1–123 read, down to 26 Oct) |
| same title query | title | 1 Sep – 26 Oct | 181 (read down to 8 Sep) |
| `deformable` | title | 1 Sep – 4 Dec | 576 (read to about 4 Nov) |
| `deformable` | title | 1 Sep – 4 Nov | 374 (read to 29 Sep) |
| `deformable` | title | 1 Sep – 29 Sep | 163 (read in full) |
| `deformable` AND (tracking OR occlusion OR occluded OR manipulation) | all fields | 1 Sep – 4 Dec | 328 (first 37 read) |
| `fabric OR textile OR laundry` | all fields | 1 Sep – 4 Dec | 1,150 (first 36 read; not useful) |
| "point tracking" OR "track any point" OR "occluded points" OR "cloth state" OR "garment state" | all fields | 1 Sep – 4 Dec | 70 (read in full) |

I got abstracts for 15 new candidates in one batch through the arXiv API ([export.arxiv.org query](https://export.arxiv.org/api/query?id_list=2609.10308,2609.16686,2611.11242,2611.35306,2611.27136,2609.19142,2611.41415,2612.04049,2611.34894,2610.33492,2611.39972,2610.41702,2612.02443,2609.37071,2611.32152)). Where a fact below cites "API abstract", it comes from that page.

---

## Q1. Sweep 1 Sep – 3 Dec 2026: which relevant papers were missed by rounds 1–2?

### Takeaway
The sweep found **no new paper that reports hidden- or occluded-region error with calibrated uncertainty for cloth.** Three new items matter most:
1. **2609.10308** (cRVAE, 9 Sep): real-time full-shape estimation of rope and **fabric** from partial (corner-node) observations, used for control. It is a direct but simple competitor.
2. **2609.19142, PointZero** (16 Sep): completes partial 3-D point tracks into future tracks for all observed points. Its 2.9M-frame synthetic data and checkpoints are promised.
3. **2611.35306, RoboTrack** (25 Nov): the first point-tracking benchmark for real robot manipulation. The best baseline scores **63.9 AJ**, against 85.5 on RGB-Stacking, which is direct evidence that trackers degrade in manipulation scenes. This matches our real-tracker penalty.

The early-September gap ("cloth", 1–4 Sep) contained **nothing relevant**. The only cloth-titled items there are a mathematics paper and a fashion/vector-search pun title.

### Cited Findings

**A. New and relevant to cloth state estimation or hidden geometry (not in earlier notes)**

| arXiv id | Date (v1) | Title | One-line contribution | Hidden/occluded error or uncertainty? | Code/data |
|---|---|---|---|---|---|
| 2609.10308 | 9 Sep | Deformable Object Manipulation under Partial Observability via Real-Time Full-Shape Estimation (Behnia, Kyrki, Alcan) | cRVAE estimates full rope/fabric state from partial corner-node observations. "≈350× faster on the rope and over 1500× faster on the fabric" than XPBD, inside a 100 ms control budget | Full-shape estimate of unobserved nodes. No uncertainty stated in the abstract | None stated. [API abstract](https://export.arxiv.org/api/query?id_list=2609.10308) / [abs](https://arxiv.org/abs/2609.10308) |
| 2609.16686 | 15 Sep | Differentiable Mesh State Estimation via Factor Graph Inference for Deformable Object Reconstruction (Al-Zogbi et al.) | Tetrahedral-mesh state estimated as a probabilistic factor graph (physics prior + noisy sensing + temporal smoothness), solved by Levenberg–Marquardt. Tested on ex vivo airway and simulated cubes | Probabilistic formulation. No occlusion analysis or numbers in the abstract | None. [abs](https://arxiv.org/abs/2609.16686) |
| 2609.19142 | 16 Sep (v3 later) | PointZero: 3D Point Track Completion for Learning Transferable 3D Dynamics (Duisterhof et al.) | From one RGB-D frame plus sparse partial 3-D tracks, predicts future tracks for **all observed points**. Trained on 2.9M synthetic frames. Matches or beats baselines on "6/7" robot tasks | Completes partial tracks. Uncertainty not discussed | Project page [pointzero-wm.github.io](https://pointzero-wm.github.io/). Data and checkpoints "to be released" |
| 2611.11242 | 8 Nov | DeepSoMo: deformable object motion estimation under proprioceptive partial observability | Estimates motion, orientation, shape and contact of deformable bodies from proprioception, using self-supervised latent prediction | Partial observability (proprioceptive). No numbers in the abstract | None. [abs](https://arxiv.org/abs/2611.11242) |
| 2611.35306 | 25 Nov (v2) | RoboTrack: Point Tracking for Real-World Robotic Manipulation (Shao, Argus, Han, …; AI2) | Benchmark of 307 real clips and 2,522 annotated tracks, plus the 15M-track synthetic set RoboTrack-15M. Best baseline 63.9 AJ (vs 85.5 RGB-Stacking, 70.5 RoboTAP). Fine-tuning reaches 66.0 AJ | Not cloth-specific. Liquid-transfer test succeeded "in 17 of 20 trials despite occlusions" | [robotrack.allen.ai](https://robotrack.allen.ai) |
| 2611.27136 | 20 Nov | TrajRealm: a large-scale point-tracking dataset with diverse dynamics | Synthetic (games and embodied sims) RGB, depth, camera, and persistent 2-D/3-D trajectories. TrajRealm-Bench has 8 sub-categories | Occlusion handling not stated in the abstract | [purplehihi.github.io/TrajRealm](https://purplehihi.github.io/TrajRealm/) |
| 2611.41415 | 30 Nov | StreamTAP3D: streaming 3-D point tracking with hybrid memory | Causal 3-D tracking from monocular RGB with zero lookahead: 256 points at 17 FPS at 384×512, under 10 GB VRAM | Occlusion and uncertainty not in the abstract | None. [abs](https://arxiv.org/abs/2611.41415) |
| 2612.02443 | 1 Dec | 4DAnything: feed-forward 4-D reconstruction in the wild | Canonical 4-D object (geometry, deformation, camera motion) from monocular video. Cross-frame attention lets regions "visible in one frame inform those occluded in others" | Occlusion via cross-frame attention. No numbers in the abstract | [GitHub nathalie000/4DAnything](https://github.com/nathalie000/4DAnything) |
| 2612.04049 | 2 Dec | PhysVerse: deformable simulation-ready 4-D world modelling from monocular video | Predicts depth, dynamic Gaussians and dense E/ν/ρ maps to initialise MPM | Not stated | None. [abs](https://arxiv.org/abs/2612.04049) |
| 2611.34894 | 25 Nov | What a Drop Reveals: sim-to-real material estimation from video (PhysReader) | Estimates E/ρ and σY/ρ from a single drop video. PhysReader-Real benchmark: 16 objects × 5 drops. Optimiser 49 min vs 12 s per video | No (not cloth) | [bjxdw.github.io/PhysReader](https://bjxdw.github.io/PhysReader/) |
| 2610.33492 | 24 Oct | Explicit Frictional Contact Modeling in Neural Garment Simulation (**WACV 2027**) | A plug-in Coulomb-friction contact operator for frozen neural garment simulators (HOOD, ContourCraft), at "an eighth of the solver's runtime" | No | None. [abs](https://arxiv.org/abs/2610.33492) |
| 2609.37071 | 29 Sep | Context without Commitment (CoCo-Reg): dense correspondence under non-rigid deformation | 726 ModelNet10 objects × 9 deformation levels; mean error 0.0547 vs 0.1993 / 0.1921 | No | "Code will be made publicly available" |
| 2611.32152 | 24 Nov (v2) | RoboProbe: physical-plausibility benchmark for robot world models | 5 metrics including object persistence; AUROC "above 0.85" on 761 generated videos | Object-persistence metric (relevant to a "hidden cloth must still exist" check) | [project](https://harvard-ai-and-robotics-lab.github.io/roboprobe/) |

**B. New cloth / garment items found in the title sweep (lower relevance; titles from listings only, not opened)**

All links go to the arXiv abs page.

*Manipulation and dynamics*
- [2610.41982](https://arxiv.org/abs/2610.41982) (30 Oct): Suspended-fabric robotic manipulation surfaces. Fabric as an actuator surface, not a manipulated object.
- [2610.07372](https://arxiv.org/abs/2610.07372) (5 Oct): Mechanics of a model frictional knitted fabric.
- [2610.40260](https://arxiv.org/abs/2610.40260) (29 Oct): Unweaving the mechanics of woven fabrics through automated model discovery.

*Perception and sensing*
- [2609.21377](https://arxiv.org/abs/2609.21377) (18 Sep): AVT-Fabric, active visuo-tactile fabric comparison.
- [2609.13774](https://arxiv.org/abs/2609.13774) (12 Sep): Shift-robust fabric recognition.
- [2609.10065](https://arxiv.org/abs/2609.10065) (9 Sep): VLM arbitration for fabric structure recognition.
- [2609.08214](https://arxiv.org/abs/2609.08214) (7 Sep): TacClip, a fingernail fibre-optic contact sensor tested on cloth handling.
- [2611.13200](https://arxiv.org/abs/2611.13200) (9 Nov): Fabric thread density from smartphone photos.

*Garment generation, avatars and reconstruction*
- [2610.20651](https://arxiv.org/abs/2610.20651) (12 Oct): Automatic digital garment assembly.
- [2610.21865](https://arxiv.org/abs/2610.21865) (15 Oct): Relightable garment reconstruction from marked sketches.
- [2609.30234](https://arxiv.org/abs/2609.30234) (24 Sep): OmniFabric, UV texture synthesis.
- [2611.40830](https://arxiv.org/abs/2611.40830) (30 Nov): Proteus, template-aligned clothed humans.
- [2611.32034](https://arxiv.org/abs/2611.32034) (24 Nov): BodyWeave, garment generation.
- [2611.18253](https://arxiv.org/abs/2611.18253) (13 Nov): Pose-based neural clothing.
- [2611.02902](https://arxiv.org/abs/2611.02902) (5 Nov): TailorRig, garment rigging.
- [2611.02393](https://arxiv.org/abs/2611.02393) (1 Nov): IMUdrape, virtual garment IMU data from cloth simulation.
- [2612.00627](https://arxiv.org/abs/2612.00627) (30 Nov): Animatable-PIFu.
- [2611.35962](https://arxiv.org/abs/2611.35962) (26 Nov): Review of cloth-aware 2D-to-3D human reconstruction.

*Other*
- [2611.04734](https://arxiv.org/abs/2611.04734) (3 Nov): TEXMET, archaeological textile reconstruction.
- [2609.22315](https://arxiv.org/abs/2609.22315) (15 Sep) and [2609.36991](https://arxiv.org/abs/2609.36991) (29 Sep): Yarn tracking in 3-D textile composites (CT).

**C. Policy / benchmark papers that include a cloth task**

Listing summary only:
- [2610.06090](https://arxiv.org/abs/2610.06090): asynchronous replanning.
- [2609.39018](https://arxiv.org/abs/2609.39018): code-as-policy agents.
- [2609.12316](https://arxiv.org/abs/2609.12316): DATAFARM.
- [2609.36593](https://arxiv.org/abs/2609.36593): Text2Sim, simulation generation including cloth scenes.

From the deformable title sweep:
- [2609.23103](https://arxiv.org/abs/2609.23103): DiagGen, deformable asset generation.
- [2609.18620](https://arxiv.org/abs/2609.18620): DeformSmith.
- [2611.41530](https://arxiv.org/abs/2611.41530): morphological symmetries of deformable objects.
- [2610.40559](https://arxiv.org/abs/2610.40559) and [2611.03825](https://arxiv.org/abs/2611.03825): shape-servoing tutorial, parts I and II.
- [2610.35103](https://arxiv.org/abs/2610.35103): semantic failure analysis for deformable manipulation.
- [2610.14142](https://arxiv.org/abs/2610.14142): contact-adaptive meshing.

**D. Point-tracking methods and benchmarks, Sep–Dec 2026 (from the 70-result query)**

- [TAPVid-MV 2609.01899](https://arxiv.org/abs/2609.01899) (1 Sep): multi-view 3-D TAP benchmark.
- [3D point tracking with state-space models 2609.34035](https://arxiv.org/abs/2609.34035) (27 Sep).
- [TrackEverything 2609.30222](https://arxiv.org/abs/2609.30222) (24 Sep): long-horizon dense tracking.
- [TAP-Out 2611.00406](https://arxiv.org/abs/2611.00406) (30 Oct): 360° tracking via outpainting.
- [Tracktail 2611.26779](https://arxiv.org/abs/2611.26779) (19 Nov): multi-view 3-D tracking without depth.
- [3D TAP with events and frames 2611.32883](https://arxiv.org/abs/2611.32883) (24 Nov).
- [Tracking Any Point with agentic visual reasoning 2611.34943](https://arxiv.org/abs/2611.34943) (25 Nov).
- [EDMTracker 2612.03628](https://arxiv.org/abs/2612.03628) (2 Dec): event-based dense 3-D TAP.
- [Track4D 2611.15287](https://arxiv.org/abs/2611.15287) (11 Nov).

None was opened.

### Inferences
- **2609.10308 (cRVAE)** is the closest new estimator. It learns full-shape completion of *fabric* from sparse observed nodes, for control rather than benchmarking. If it reports per-node error on unobserved nodes, it is a baseline family to cite (an amortised VAE posterior, against our EnKF). Its abstract states no uncertainty evaluation, even though a VAE can sample.
- **RoboTrack** gives outside, quantified support for our "real tracker adds +20% to +75%" finding. Manipulation scenes cost about 20 AJ relative to the easier robot benchmark, and fine-tuning on 15M synthetic manipulation tracks recovers only 2.1 AJ. It is also a possible fine-tuning source for TAPNext++, but it has no cloth breakdown in the abstract.
- **PointZero, TrackCast and 4DAnything** together show a 2026 trend toward learned *track completion and forecasting of unobserved points*. None of them uses a recursive filter or reports calibrated uncertainty, so our combination of filter plus conformal calibration remains distinct.

### Gaps
- **Listing truncation.** Every listing page returned only its first ~100k characters, so the 334-result title query (26 Oct – 4 Dec) and the 576-result deformable query were sampled, not exhaustively read beyond the visible ranges.
  - Coverage of titles: 1 Sep – 4 Dec for cloth-type titles (in two overlapping windows); 29 Sep – 4 Dec and 1–29 Sep for "deformable" titles, with a possible gap around 4 Nov – 9 Nov in the deformable window.
  - All-field queries for `fabric OR textile OR laundry` (1,150 hits) and `deformable AND (tracking|occlusion|manipulation)` (328 hits) were only read for their first ~36 entries.
  - Papers whose relevant keyword appears only in the abstract (e.g. 2609.13707, persistent wrinkles, found in round 2) can therefore still be missed.
- Not opened beyond the abstract: 2609.10308, PointZero, RoboTrack, DeepSoMo. Their numbers on unobserved parts are unknown.

---

## Q2. Full reads: TrackCast, ViTrust, GPWM, PointCast, LaGarNet

### Takeaway
None of the five gives calibrated uncertainty or hidden-region error for cloth under folds.
- **TrackCast** is the only one that splits error by **seen vs unseen** points (Table S2). Its unseen-point gain over persistence equals its seen-point gain, about 0.3–0.6 voxels. Its "unseen" ground truth is a SAM 3D *completion*, not a measurement. Its robot data (DROID folding, hanging, curtains) has no hidden ground truth.
- **GPWM** and **PointCast** assume full tracked particle states (no occlusion). They give useful **cloth forecast baselines that include ParticleFormer.** PointCast beats ParticleFormer on simulated cloth (31.90 vs 38.26 mm) but loses to it on real PGND cloth (32.20 vs 31.65 mm) and zero-shot cloth (42.20 vs 32.43 mm).
- **ViTrust** is the closest to our "sceptical gate". It learns per-point observation weights for physical-twin fitting (cloth included, −12.6% track error on cloth). The authors explicitly say the weights are **not** calibrated variances.
- **LaGarNet** is a pixel-latent RSSM planner with no explicit hidden-state output.

### Cited Findings

**TrackCast** (arXiv 2611.37954v1, 27 Nov 2026; Lin, Weber, Clark; Oxford; preprint, cs.CV) — [HTML](https://arxiv.org/html/2611.37954)

*Method and state.*
- Flow-matching DiT: 380M parameters, 20 blocks, width 1024, 16 Euler steps.
- M = 2048 tracks, one token per track. Context is N = 4 frames, forecast is T = 12 frames at 0.2 s (0.6 s context, 2.4 s forecast).
- Each token jointly denoises **canonical-space** displacements (pose removed, deformation only) and world-space displacements.
- Optional conditioning on world and canonical motion magnitudes.

*Unseen points.*
- Surfaces come from SAM 3D, which completes the full shape. "Unseen" tracks are therefore plausible completions, supervised like all other tracks; there is no separate supervision for them.

*Uncertainty.*
- Multiple samples, reported as 1-sample and best-of-5 (the latter is oracle-selected).
- Bootstrap 95% CIs over sequences (Table S1). No calibration analysis.

*Data.*
- AiM-Track (released): 7,130 training sequences, 528k frames, 23 animal categories; 233 test sequences.
- DT4D: 1,486 / 167 sequences.
- DAVIS: 24 windows.
- **DROID deformable manipulation**: 1,564 train / 81 test clips (folding, hanging, cloth cleaning, curtains). Robot actions are **not** used as conditioning.

*Metrics.* EPE in voxels of SAM 3D's 64³ grid. Canonical EPE uses a similarity alignment and counts moving tracks only.

*Table 1, canonical / world EPE.*

| Method | AiM | DT4D | DAVIS |
|---|---|---|---|
| Persistence | 5.05 / 20.03 | 7.03 / 36.30 | 5.95 / 22.61 |
| PointWorld | 5.30 / 14.62 | 8.37 / 14.01 | 6.43 / 18.67 |
| TrackCast (1 sample) | 4.74 / 14.76 | 3.40 / 8.96 | 5.34 / 17.94 |
| TrackCast (best of 5) | 4.56 / 14.11 | 3.20 / 8.34 | 5.11 / 17.20 |

*Table 2, DROID cloth and deformables, canonical / world EPE.*

| Method | Canonical | World |
|---|---|---|
| Persistence | 2.78 | 19.64 |
| Rigid CV | 2.78 | 18.28 |
| PointWorld | 2.93 | 13.81 |
| TrackCast (1 sample) | **2.79** | 12.81 |
| TrackCast (best of 5) | 2.58 | 12.05 |

On robot deformables, single-sample TrackCast does **not** beat persistence on deformation (2.79 vs 2.78).

*Table S2, seen / unseen / static canonical EPE.*

| Dataset | Persistence | TrackCast (1 sample) |
|---|---|---|
| AiM | 5.15 / 4.96 / 2.11 | 4.85 / 4.66 / 2.18 |
| DAVIS | 6.11 / 5.85 / 2.40 | 5.48 / 5.25 / 2.43 |

*Limitations (stated).*
- One object at a time; no contacts or scene conditioning.
- Ground truth is reconstructed (SAM 3D, Depth Anything 3, deformation fit), not measured, so errors can affect both training and evaluation.

*Code.* Project page [trackcast.jacob-lin.com](https://trackcast.jacob-lin.com/). The AiM-Track release is stated; no repository link is in the text.

*Relevance.*
- The canonical/world split is analogous to our "rigid carry + local deformation" decomposition. It shows that separating the two gives most of the gain on synthetic data (DT4D canonical 6.05 world-only vs 3.40 joint).
- On real cloth manipulation it gives essentially zero deformation gain over persistence, which warns against expecting learned forecasters to beat "hold-last" on real cloth deformation.

**ViTrust** (arXiv 2611.28815v1, 21 Nov 2026; Guo et al.; preprint, cs.CV) — [HTML](https://arxiv.org/html/2611.28815)

*Method.*
- CoTracker3 2-D tracks are lifted to 3-D.
- Per-point 6-D evidence: depth consistency, VideoMAE appearance similarity to frame 0, depth residual, a Kalman acceptance cue, motion magnitude, time.
- Contact graph: ≤512 FPS patches with fixed membership, 8-NN patch edges, and hand–patch edges to 4 of 30 controller points, recomputed each frame. A GRU carries patch history.
- Weights: tanh-bounded, mapped to [0.5, 2] and renormalised to mean 1 over visible points (Eqs. 12–14).
- Anti-collapse: a KL term toward uniform, temporal smoothness, and an effective-sample-size floor of 0.7 (Eqs. 16, 34).
- Trained jointly with PhysTwin spring–mass parameters (per-spring stiffness plus 4 collision scalars). The adapter is not used at test time.

*Occlusion and uncertainty.*
- Occluded points get **zero weight**; there is no hidden-state estimation.
- Authors: the weight is "observation trust", **not** inverse noise variance or a correctness probability.

*Data.* 22 PhysTwin real sequences (8 plush, **8 cloth**, 5 rope, 1 package), 3 views at 30 FPS, 70/30 temporal split (1,688 / 735 frames).

*Metrics.* CD is one-sided from visible GT, in mm. Track error is in mm.

*Table 1, future prediction, CD / Track.*

| Method | CD (mm) | Track (mm) |
|---|---|---|
| PhysTwin (ICCV 2025) | 13.11 | 26.40 |
| DeformMaster (NeurIPS 2026) | 19.95 | 38.49 |
| ViTrust | **12.37** | **24.70** |

- Calibration-prefix track error is slightly worse than PhysTwin: 9.80 vs 9.36.
- Cloth subset vs PhysTwin: CD −10.10%, track −12.61% (text).

*Table 2 ablations, future CD / Track.*

| Variant | CD (mm) | Track (mm) |
|---|---|---|
| Full | 12.37 | 24.70 |
| CoTracker confidence as weight | 12.91 | 25.32 |
| Residual weighting | 13.11 | 25.52 |
| No weight regularisation | 13.08 | 26.10 |

- **Internal inconsistency:** a matched comparison in the text gives 12.66 / 24.81 for the full model.

*Limitations.* No limitations section. Only 22 scenes, per-scene fitting, and measured future controls are used.

*Code.* None in the first 100k characters (the last 36k were unread).

*Relevance.*
- It is a published counterpart of our sceptical gate: learned, context-dependent observation down-weighting beats both tracker confidence and residual weighting.
- Not novel for us to claim "learned observation trust". It is, however, used for **parameter identification**, not for a sequential state filter with calibrated R.

**GPWM** (arXiv 2611.08338v1, 5 Nov 2026; Ren, Bronars, …, Fragkiadaki; preprint, cs.RO) — [HTML](https://arxiv.org/html/2611.08338)

*Method.*
- Flow matching with diffusion forcing (a per-frame noise level) and endpoint parameterisation.
- U-shaped multi-resolution DiT with factorised temporal and 3-D-relative spatial attention (RoPE).
- Specialist model 103.1M parameters; unified model 502.2M.
- 4 context frames, 16 predicted. Streaming rollouts commit near frames while far frames stay noisy.

*State.* 256–12,000 tracked particles plus rigid-body poses.
- Cloth: an FPS subset at 8 mm spacing, ≤10,000 points, plus 1,000 points per gripper.
- Training adds context jitter σ = 0.05 (normalised units).

*Cloth data.* SIM1 simulator, 988 garments, 10 categories, about 900 states per clip at 30 Hz, 4,068,020 frames. The authors call these "numerically screened … not verified successful folds".

*Partial observability.* The model "assumes access to complete, temporally tracked 3D scene state". There are **no occlusion experiments**.

*Uncertainty.* Stochastic, but evaluated with one sample. The authors note that deterministic metrics do not capture multimodality. No calibration.

*ParticleWorlds.* 25,463,677 frames over 267,864 episodes.

*Table 1, error in mm; Garment column is symmetric Chamfer over 898 frames, 20 held-out garments.*

| Method | Garment |
|---|---|
| Graph/grid-based | 20.5 |
| PointWorld | 10.6 |
| PhysCtrl | 10.7 |
| GPWM Specialist | **10.0** |
| GPWM Unified | 10.8 |

- **My recomputation:** the "31% lower error" headline is the mean over 6 domains of best GPWM vs best baseline, ≈31.6%. **On cloth the gain is only 6% (10.6 → 10.0)**, and the unified model is worse than PointWorld there.

*Limitations (stated).*
- Needs a full tracked state.
- The unified model trails the specialists.
- Planning by latent-noise optimisation is costly.
- Cloth trajectories are unverified.

*Code.* Project page [robertren1122.github.io/gpwm](https://robertren1122.github.io/gpwm/); no repository in the text.

**PointCast** (arXiv 2609.28393v1, 23 Sep 2026; Ye, Worobel, Xie, Li, Yu, Hong, Choi; Univ. Minnesota; preprint, cs.RO) — [HTML](https://arxiv.org/html/2609.28393)

*Method.*
- K = 128 FPS object points with persistent identity (simulator, or CoTracker3 tracks on real data) plus M = 16 actor points.
- Input: geometry, one-step displacement, and the commanded actor trajectory for F = 5 frames. Predicts 5 frames jointly.
- DiT, 8 blocks, 19.8M parameters, alternating kNN-local (k = 16) and global attention.
- Loss: flow + 0.1 × velocity + 0.01 × a distance-preservation prior to 6 nearest neighbours.
- 1 Euler step, 16.2 ms on an RTX 4090.

*Occlusion.* Not discussed; points are given.

*Uncertainty.* None. The noise draw changes outputs by only 2–17% of the model's own error.

*Data.* Newton simulator (10.2k cloth grasp-and-lift interactions) and the real PGND benchmark (multi-view RGB-D).

*Table I, sim rollout error in mm, cloth column.*

| Method | Cloth (mm) |
|---|---|
| PGND | 524.33 |
| AdaptiGraph | 153.14 |
| PTv3 | 42.82 |
| ParticleFormer | 38.26 |
| PointCast | **31.90** |

*Table II, real PGND cloth, mean displacement error at 3 s in mm.*

| Method | Cloth (mm) |
|---|---|
| ParticleFormer | **31.65** |
| PointCast | 32.20 |
| PTv3 | 42.24 |
| PGND | 44.49 |

*Table III, zero-shot real cloth in mm.*

| Method | Cloth (mm) |
|---|---|
| ParticleFormer | **32.43** |
| PointCast | 42.20 |
| PTv3 | 54.77 |
| PGND | 291.12 |

*Table IV ablations, cloth.*
- No distance prior: −3.1%, i.e. slightly *better* without it.
- Block-causal per-frame tokens: +124%.

*Limitations (stated).*
- Window-by-window rollouts compound error.
- One checkpoint per regime.
- Zero-shot cloth transfer gap of 2.0×.
- ParticleFormer was **re-implemented** because its code was not released.
- No occlusion evaluation.

*Code.* Project page [pointcast-wm.github.io](https://pointcast-wm.github.io); no repository.

*Relevance.* This is the only 2026 paper that benchmarks **ParticleFormer (our forecast model) on real cloth**, where it is the best of the methods tested. The distance prior gives nothing on cloth, which matches our "tethers are weak" finding.

**LaGarNet** (arXiv 2611.37632v1, 27 Nov 2026; Kadi, Oyekan, Terzić; preprint, cs.RO; round 2 noted "under review at R-AL") — [HTML](https://arxiv.org/html/2611.37632)

*Method.*
- A goal-conditioned RSSM (PlaNet-based): h = 300-d deterministic state, z = 60-d stochastic state with σ_min = 0.1.
- Planning by MPC-CEM: 5,000 candidates, 100 iterations, horizon 1.
- Reward = 0.3·ΔNC + 0.7·ΔMaxIoU.

*Inputs.* 64×64 **RGB only**, with masks as targets and constraints.

*Hidden cloth.* There is no explicit occlusion mechanism, only a latent belief. The paper contrasts this with MEDOR's mesh recovery of occluded regions.

*Uncertainty.* A stochastic latent, but no calibration reported.

*Data.*
- Sim: SoftGym/PyFlex with Cloth3D longsleeve, trousers, dress, skirt. 5,000 episodes (about 100k transitions); 30 hard initial states per garment for evaluation.
- Real: UR5e + RG2 + D435i, 4 garments × 10 trials.

*Results.*
- Sim longsleeve success within 20 steps: LaGarNet 76.7%, MEDOR 70.0%, behaviour cloning 43.3%, RSSM 23.3%, RL 6.7% (Fig. 3).
- About 17× faster than MEDOR.
- Table I (parameters / inference time): LaGarNet 7.11M / 6 s; MEDOR 37.5M / 103 s. This is the "5× fewer parameters" claim.
- Table II, real-world totals:

  | Method | NC | NI | Max IoU | Success |
  |---|---|---|---|---|
  | LaGarNet | 90.3 | 80.7 | 81.1 | 27/40 |
  | PlaNet-ClothPick | 71.5 | 50.8 | 68.1 | 9/40 |
  | Human | 98.6 | 96.1 | 90.7 | 38/40 |

- Out-of-distribution dress: 0/10.
- Latent prior reconstruction MSE: 1.67 goal-conditioned vs 1.92 unconditioned (Fig. 4f).

*Limitations (stated).*
- No stopping criterion.
- Cannot tell front from back.
- Fails to untwist; may treat trouser legs as sleeves.
- Single arm only.
- 24.5 s per step.

*Code.* Project page [st-cortex-lab.github.io/projects/lagarnet](https://st-cortex-lab.github.io/projects/lagarnet/) only.

*Relevance.* Low. It is evidence that task-level latent beliefs can work for flattening without explicit hidden geometry (the "estimate only what manipulation needs" direction). But its failure modes (front/back confusion, fold-underneath) are exactly the hidden-layer errors it cannot represent.

### Inferences
- PointCast's tables **independently validate ParticleFormer as a strong cloth forecaster on real data**. Switching our forecast backbone to PointCast or GPWM is unlikely to give large gains: GPWM's cloth margin is only 6%, and PointCast is ≈ ParticleFormer on real cloth. This supports the brief's view that the bottleneck is information about hidden cloth, not forecaster architecture.
- TrackCast's DROID result (single sample = persistence on deformation) and Table S2 (unseen gain = seen gain) mirror our finding that hidden motion is mostly carried rigid motion. **Separating rigid from deformation** (canonical space) is the transferable idea.
- ViTrust's ablation (learned trust beats CoTracker confidence by 0.54 mm CD and 0.62 mm track) is a cheap idea to transfer: learn the gate weight from contact-graph context (gripper proximity) plus visual cues. Its authors deliberately avoid calling it calibrated, so our conformal layer would still be needed.

### Gaps
- The ViTrust appendix (last 36k characters, possibly with a code link and the per-category table) and the GPWM tail (19k characters) were not read.
- TrackCast's DROID seen/unseen split was not reported in what I read (Table S2 covers only AiM and DAVIS).

---

## Q3. Dataset availability, checked 3 Dec 2026

### Takeaway
- **ClothCastBench is still not publicly available.** There is no URL in the paper (re-checked to the end of the HTML), no Hugging Face dataset, and no matching GitHub repository.
- **cloth-var** has released **only one sample episode** under CC BY 4.0. The full 269 rollouts are promised "under a persistent identifier".
- **FoldNet++** data is **live on Hugging Face** (224 GB, CC BY-NC 4.0), but neither the card nor the README states that per-frame meshes or depth are included. The card mentions three camera views at 5 Hz plus actions.
- **Flat'n'Fold** is still request-only (~2 TB). The record was last modified 19 Jun 2026; there is no public mirror.
- ClothesNet, 4D-DRESS and ActorsHQ are gated by forms or agreements and are non-commercial or unstated. None has hidden-layer ground truth under manipulation.

### Cited Findings

| Dataset | Link status (3 Dec 2026) | Access | Licence | Size | Ground truth included |
|---|---|---|---|---|---|
| **ClothesNet** (ICCV 2023) | Google Sites page loads | Google Form required to receive the link | Non-commercial scientific research; redistribution prohibited | Not stated; ~4,400 models, 11 categories | Meshes (OBJ+MTL+textures), boundary lines (OBJ), 10 keypoints per garment (PCD), 2,048-point clouds, features, simulated rearrange/fold/hang/dress environments. No trajectories with hidden-layer GT. [Page](https://sites.google.com/view/clothesnet) |
| **4D-DRESS** (CVPR 2024) | ait.ethz.ch/4d-dress redirects to the [project page](https://eth-ait.github.io/4d-dress/); [data site](https://4d-dress.ait.ethz.ch/) loads | Request form with institutional email, detailed usage description, US Entity List check | Non-commercial academic; no redistribution; no commercial AI training; no re-identification | GB not stated; 32 subjects, 64 outfits, >520 sequences, ~78k scans | Textured 4-D scans, vertex semantic labels, multi-view images and rendered labels, garment meshes, SMPL(-X), canonical garment templates. Worn garments, no manipulation, inner layers unseen (see `datasets_benchmarks.md`). No newer version mentioned. Code: [GitHub eth-ait/4d-dress](https://github.com/eth-ait/4d-dress) |
| **ActorsHQ** (HumanRF, TOG 2023) | [actors-hq.com](https://actors-hq.com/) loads | Release form signed by a PI with a permanent position, emailed to dataset@actors-hq.com | Not stated on the page (form not read) | 39,765 frames, 16 sequences; 160 × 12 MP Ximea cameras at 25 fps (the page says 25 fps; our earlier note had no rate) | Per-frame mesh reconstructions, multi-view images. Clothed humans only; no cloth manipulation |
| **cloth-var** (arXiv 2610.10801) | [cloth-var.github.io](https://cloth-var.github.io/) loads | **Sample only:** 1 swing-place episode (red chiffon, medium speed). Core zip 13 MB; lossless stereo MKV 270 MB (GitHub release `sample-v0`); viewing MP4 8 MB. Full release "under a persistent identifier, with a loader": no DOI or link yet | CC BY 4.0 | Full set planned: mocap 0.4 GB, robot logs 2 GB, stereo 62 GB MKV + 161 GB ZED, sim twins ≈3.5 GB | 19 OptiTrack markers at 100 Hz, 2 end-effector rigid bodies, 4 ArUco markers, joint and TCP pose at 1 kHz per arm, stereo 30 Hz, sim twins from Clothilde, Isaac Lab, Genesis and Newton (same marker format), calibration. Some metadata masked for double-blind review |
| **ClothCastBench** (arXiv 2611.29369) | **No release found.** The HTML tail (characters 95k to end) contains no release, licence or URL statement. HF dataset search for "clothcast": no results. GitHub search for "ClothCast": 8 unrelated repositories (clothing-recommender apps) | — | — | (Paper: 10,000 sim episodes + 418 real) | (Paper: mesh + layered depth per frame) — [HTML](https://arxiv.org/html/2611.29369); [HF search](https://huggingface.co/datasets?search=clothcast); [GitHub search](https://github.com/search?q=ClothCast&type=repositories) |
| **FoldNet++** (arXiv 2609.12433, CoRL 2026) | [Project page](https://pku-epic.github.io/FoldNetXX/) loads; [HF dataset](https://huggingface.co/datasets/GalaxyGeneralRobotics/FoldNetXX) live, ungated, viewer disabled, 707 downloads last month; [GitHub](https://github.com/GalaxyGeneralRobotics/FoldNetXX) live | Direct download (tar shards) | **CC BY-NC 4.0** (HF card). Project page's CC BY-SA 4.0 covers the website only. Code licence: LICENSE file not read | **224 GB**; ~120K episodes; also URDFs and checkpoints | HF card: "three camera views at 5Hz", actions as qpos and end-effector pose. **Per-frame meshes, vertex positions, depth and point clouds are not mentioned** on the page, the HF card, or the README. The README gives no field list and points to `example/visualize_data.ipynb`. No data-generation or simulator code mentioned |
| **Flat'n'Fold** (ICRA 2025 per the project page) | [Glasgow record 1881](https://researchdata.gla.ac.uk/1881/) loads; [project page](https://cvas-ug.github.io/flat-n-fold) loads | **Request only.** Glasgow: "The data file associated with this dataset is too large for standard download (~2TB)", plus "request data button". Only readme.txt (1 kB) is downloadable. The project page links only to the Glasgow record. An older search snippet of the project page said "Some samples … can be download"; the current page text does not | CC BY 4.0 (Glasgow) | ~2 TB | Multi-view RGB-D, point clouds, hand/gripper poses (VR trackers for humans, Baxter for robot), grasp-point labels on 6,329 human and 5,574 robot point clouds. No meshes. Published 24 Feb 2025; deposited 28 Apr 2025; **last modified 19 Jun 2026**; no public mirror |

**Also seen in passing:** the [ClothTransformer dataset](https://huggingface.co/datasets/YuCrazing1/ClothTransformer-dataset) (arXiv 2605.27852; a search summary says 2,056 cloth-simulation trajectories) is live on HF. It was not opened, so contents are unverified.

### Inferences
- **The brief's claim still stands:** no public *real* dataset with folds, actions and hidden-layer ground truth. No public *simulated* dataset with layered hidden ground truth beyond VR-Folding is downloadable today either, because ClothCastBench has no link.
- **FoldNet++ is the largest downloadable new folding corpus** (120K T-shirt episodes), but probably image + action only. To use it for hidden-state supervision we would have to (a) inspect one shard for mesh fields (cheap: download one tar shard), or (b) ask the authors. Its CC BY-NC licence restricts any commercial SDK use.
- **cloth-var's single sample** is enough to prototype a loader and a "variance floor" metric now. The full set is needed for any statistics.
- The **4D-DRESS and ClothesNet licences are non-commercial**. That matters for an SDK: they can be used for research evaluation but not shipped.

### Gaps
- **FoldNet++:** I did not open a data shard or the visualisation notebook, so mesh/depth presence is unconfirmed, not ruled out.
- **ActorsHQ:** licence terms are in the unread release form.
- **4D-DRESS:** size in GB not stated.
- **ClothesNet:** download-link liveness is behind the form.
- **ClothCastBench:** authors' personal pages were not searched individually, and a GitHub code search (as opposed to repository search) was not run. A release could exist under a non-obvious name.
- **Flat'n'Fold:** the cause of the 19 Jun 2026 modification is unknown; it is not a public release.
