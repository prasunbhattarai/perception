# Hidden state of deformable objects: research synthesis

**Date:** 29 November 2026
**Scope:** all deformable objects (cloth and garments first; also rope and cables, bags, dough and clay, soft bodies, food, surgical tissue, fabric and material science, and analogous thin-sheet technology).
**Merges:** *Cloth hidden state estimation research* (round 1: literature survey and four proposals) and *Cloth hidden state math deep dive* (round 2: mathematics, calculations, 44 ranked ideas, revised and new proposals). Where round 2 revised or refuted round 1, this document gives the current view and says briefly what changed.

## Summary

Estimating the hidden parts of cloth is held back less by missing data than by **exact symmetries of what cameras measure**, and each symmetry needs its own fix. Depth and silhouette carry no information at all about cloth sliding along its own surface. Matching by pairwise distances (Gromov–Wasserstein) cannot tell a correct placement from a one-spacing slip. Which layer lies on top is a discrete question that local tests cannot even detect. These three facts explain the Phase 4 failures (plain points slip by one spacing, depth-only fails, sparse anchors used as ordinary observations fail) and why identity-carrying point tracks get within 1.01–1.27x of the labelled oracle. The literature from 2015 to 2026 leans on learned category priors that fill in hidden geometry but never name the layer order and almost never report calibrated uncertainty for hidden regions. Rope, tissue, bag and dough research each solve one slice. Data assimilation, multi-target tracking and computational origami hold the missing machinery, and nobody in the searched literature has combined these for cloth. The user's system already occupies two open niches: an ensemble filter with a cloth simulator as its process model, and a learned point tracker as its measurement. The maths also says where fixes work. One known-identity anchor or a real free edge makes a one-spacing slip decisively unlikely. Hypothesising **fold sequences** instead of raw layer orders shrinks an 8-layer stack from 1,392 candidate orders to 8. Most of the 28–34-point calibration shortfall on real cloth (DOT) comes from *which* points get checked and how they were labelled, not from ensemble size. The cheapest high-value next steps are diagnostics on existing logs, selection-corrected calibration, a slip-breaking association term and a fold-grammar hypothesis bank. Points behind a fold that never reopens can only ever carry a simulation-validated "prior-only" uncertainty, and saying so openly is itself a feature no published cloth system offers. **Every proposal in this document is untested.**

## Contents

1. [Conventions](#1-conventions)
2. [Context: the system and its open problems](#2-context-the-system-and-its-open-problems)
3. [State of the field](#3-state-of-the-field)
4. [The mathematics](#4-the-mathematics)
5. [Calibration and honest uncertainty](#5-calibration-and-honest-uncertainty)
6. [Datasets, benchmarks, tools, analogous technology and ground-truth rigs](#6-datasets-benchmarks-tools-analogous-technology-and-ground-truth-rigs)
7. [Open niches the system already occupies](#7-open-niches-the-system-already-occupies)
8. [Proposals 1–7 (all untested)](#8-proposals-17-all-untested)
9. [Ranked table of all ideas and the do-first list](#9-ranked-table-of-all-ideas-and-the-do-first-list)
10. [Caveats](#10-caveats)
11. [References](#11-references)

## 1. Conventions

- A claim with a source link is **cited**.
- **(note derivation)** marks the research team's own maths in the round 2 notes, checked with small CPU numpy scripts.
- **(round 2 calculation)** marks a calculation run while writing the round 2 report.
- **(inference)** marks a conclusion drawn from mechanics or maths that no source tested.
- **From memory** marks a reference the notes did not fetch.
- Units are particle spacings, as in the harness (observation noise r_obs = 0.1 spacing).
- **T** is the current per-frame filter cost: batched PBD for 48 members, the ParticleFormer forward pass and the EnKF analysis, about 5 s per episode in the Phase 4 pilot. All compute figures are engineering or FLOP-count estimates for a laptop RTX 4050 (6 GB VRAM, roughly a quarter to a third of an RTX 3090's throughput). None were measured.
- Open-problem codes: **WL** wrong layer, **RID** re-identification after occlusion, **CAL** calibration on real cloth, **SL** in-plane sliding, **NS** honest uncertainty for never-seen inner layers.

## 2. Context: the system and its open problems

### 2.1 What the system does

- **Filter.** A 48-member stochastic, perturbed-observation ensemble Kalman filter (EnKF) with Schur-product localisation (`perception/filters/enkf.py`). Localisation uses Gaspari–Cohn tapering over **graph-geodesic** distance on the cloth mesh (current loc_c = 3.0). Test cloths are 15×15 particle grids (225 particles, 675 state dimensions).
- **Dynamics.** A hybrid forecast: 60% ParticleFormer (learned) and 40% position-based dynamics (PBD) on the GPU, with a PBD "referee" projection. Free-space clamping (F1) and soft inextensibility pseudo-observations (F12).
- **Reach cap.** A hidden particle may be no farther than 1.3 × surface distance + 1.5 spacings from visible material.
- **Uncertainty growth.** Hidden-point spread grows as g = 1 + b·d/d0 with geodesic distance d to the visible region.
- **Material estimation.** Per-member material parameters, evolved by copying members that score well at re-observation.
- **Observations.** Depth, silhouette, unlabelled points, sparse anchors, and 2D point tracks with re-identification. Track re-ID (`perception/filters/observe.py`) accepts a match only inside a χ² gate of 16.27 around the ensemble prediction, plus a ratio test.
- **Calibration.** Online adaptive conformal inference (ACI) learned from re-observation events, γ = 0.1, with Mahalanobis distances thresholded at χ²₃ quantiles (`perception/calibration.py`, which already reports `cov95_reappearing` and `cov95_never_reappearing`). Rendering checks cost 4–11 ms per 48 members.

### 2.2 Phase 4 results (honest perception without oracle particle labels)

| Configuration | Result |
|---|---|
| Tracks + realistic re-ID (50–80%) | 1.27x oracle error in sim, 1.08x on real VR shirts |
| Perfect tracker (persistent identity) | 1.01–1.02x oracle |
| L1 label-free association (unlabelled points) | Fails by patch slips of one particle spacing; best settings 2.2x sim, 1.4x VR |
| L2 depth-only | Fails; 12–37% of depth readings attach to the wrong layer |
| Sparse anchors (5%) as ordinary observations | Fail |
| Wrong-layer association on VR shirts (tracks) | 15–19% |
| Real-cloth calibration (DOT) | 95% interval coverage 0.61–0.67 against a 0.95 target |

### 2.3 Open problems

1. **WL** — depth and association attach to the wrong layer where cloth folds.
2. **RID** — re-identifying material after it reappears from occlusion.
3. **CAL** — coverage on real cloth falls 28–34 points short.
4. **SL** — unlabelled observations let whole patches slide by one spacing with false confidence.
5. **NS** — honest uncertainty for inner layers that are never seen.

## 3. State of the field

### 3.1 Cloth and garments: learned priors fill hidden geometry but never name the layer

The garment line starts with GarmentNets (ICCV 2021), which treats pose estimation as shape completion in a category-level canonical space and targets "extreme cases of self-occlusion, especially when folded or crumpled" ([GarmentNets](https://arxiv.org/abs/2104.05177)). GarmentTracking (CVPR 2023) chains a NOCS predictor, a refiner and a warp-field mapper that outputs "the full configuration of the garment, including the occluded parts" at 15 FPS on an RTX 3090 ([GarmentTracking](https://arxiv.org/html/2303.13913v2)).

| VR-Folding result ([GarmentTracking](https://arxiv.org/html/2303.13913v2)) | GarmentTracking | GarmentNets |
|---|---|---|
| Shirt folding, A5cm (frames under 5 cm) | 85.8% | 21.5% |
| Shirt folding, mean correspondence error D_corr | 3.88 cm | 6.40 cm |
| Shirt flattening, D_corr | 8.63 cm | — |
| Skirt flattening, D_corr / A5cm | 16.09 cm / 5.4% | — |

The authors ran no occlusion-specific experiments, reported real-world results only qualitatively, and need first-frame initialisation. GarmentNets' known failures are front/back symmetry confusion and unstable per-frame predictions. MEDOR (RSS 2022) found GarmentNets "not robust enough" for planning and added test-time self-supervised fine-tuning ([MEDOR](https://arxiv.org/abs/2206.02881)). Later work fine-tuned on real data using tracker pseudo-labels ([CMU RI](https://publications.ri.cmu.edu/seeing-the-unseen-closed-loop-occlusion-reasoning-for-cloth-manipulation); [NSF PAR](https://par.nsf.gov/servlets/purl/10433356)).

**Identity comes free from the canonical space.** A hidden vertex keeps its NOCS or mesh index, which is why these methods can "track" points they cannot see ([GarmentNets](https://ar5iv.labs.arxiv.org/html/2104.05177)). The same principle explains why a perfect tracker matches the oracle at about 1.01x: it supplies persistent identity. The trade-off is that hidden geometry is a category prior, not an inference.

Since 2025 the field has moved to generative estimators. Cloth-Splatting (CoRL 2024) runs a prediction-update loop: a GNN predicts the mesh and a mesh-constrained 3D Gaussian Splatting render-and-compare step corrects it, reaching **3.28 mm mean trajectory error against 13.85 mm for GNN-only** on 75 synthetic scenes. It needs an occlusion-free initial mesh, and self-occlusion is its hardest case ([Cloth-Splatting](https://arxiv.org/html/2501.01715v1)). UniClothDiff (CoRL 2025) uses one diffusion transformer to reconstruct the full state from sparse RGB-D and another for dynamics, claiming long-horizon errors lower "by an order of magnitude" ([Tian et al.](https://arxiv.org/abs/2503.11999)). Two October 2026 preprints, **unverified beyond search snippets**, extend this: ClothAtlas jointly identifies the garment and its state by flow-matching over 221 canonical meshes ([ClothAtlas](https://arxiv.org/pdf/2610.16293)), and ClothCode reports better preservation of "folded structure under partial observation and self-occlusion" than GarmentNets and MEDOR ([ClothCode](https://arxiv.org/pdf/2610.14200)).

None of these methods represents layer order explicitly, and none reports calibrated or multi-hypothesis evaluation; generative models can sample hidden states, but the verified papers score a single estimate ([UniStateDLO](https://arxiv.org/html/2512.17764); [Tian et al.](https://arxiv.org/abs/2503.11999)). On layers, one group found PointNet++ "is not able to distinguish whether a piece of cloth is folded above or folded below", because that needs the depth discontinuity where layers meet, and switched to HRNet ([NSF PAR 10400259](https://par.nsf.gov/servlets/purl/10400259)). Layer *counting* is done by touch: a ReSkin fingertip classifier counts 0–3 grasped layers and beat vision baselines over 180 trials ([Tirumala et al.](https://arxiv.org/abs/2207.11196v1)), and a DenseTact rubbing gripper reaches **98.21% layer-count accuracy** for 0–3 layers ([Dhawan et al.](https://arxiv.org/pdf/2409.09849)). The Phase 4 wrong-layer rate (12–37% of depth readings) fits this field-wide blind spot: vision gives layer evidence only at depth edges, and touch only at the grasp point.

Classical simulator-plus-tracker work for cloth is either an EKF limited to small deformations or MAP estimation with physics priors ([EKF cloth tracker](https://arxiv.org/abs/1403.1653); [Schulman et al.](https://rll.berkeley.edu/tracking/paper.pdf)). Robotics already parameterises fold sequences per garment category ([Miller et al.](https://goldberg.berkeley.edu/pubs/miller-folding-IJRR-2011.pdf)) and uses HMMs over garment configuration ([eScholarship, attribution unverified](https://escholarship.org/uc/item/31z2p72k)), but the notes found no explicit probability distribution over layer orders anywhere.

### 3.2 Rope and deformable linear objects (DLOs)

DLO tracking went through three generations. Registration trackers built on Coherent Point Drift with geometric constraints came first: CDCPD, CDCPD2 with stretch and gripper constraints, then TrackDLO ([CDCPD](https://arxiv.org/pdf/2101.00733); [CDCPD2](https://arxiv.org/pdf/2011.00627); [TrackDLO](https://jingyi-xiang.github.io/assets/pdf/trackdlo.pdf)). Then came explicit occluded-segment prediction ([UPETrack](https://arxiv.org/html/2512.09283v1)), then diffusion-based estimation. UniStateDLO, trained on about 300K synthetic frames and transferred zero-shot to real rope, shows the value of graceful degradation ([UniStateDLO](https://arxiv.org/html/2512.17764)):

| At 50% occlusion | Mean per-node error | Nodes correct |
|---|---|---|
| UniStateDLO | 7.24 mm | 80.6% |
| TrackDLO | 11.64 mm | 64.0% |
| CDCPD2 | 28.31 mm | 26.3% |

Crossings, the rope analogue of layers, are resolved by separate topology modules. mBEST picks the lowest-bending-energy continuation at intersections ([mBEST](https://arxiv.org/pdf/2302.09444)). HANDLOOM traces cables through many crossings and reaches 80% on state-based knot-tying imitation ([HANDLOOM](https://autolab.berkeley.edu/assets/publications/media/2023-11-CoRL-HANDLOOM-camera_ready_v6.pdf)). KnotDLO encodes the knot as Reidemeister moves on a tracked curve ([KnotDLO](https://arxiv.org/html/2506.22176v1)). RoboHitch names "topology mismatch under repeated self-crossing" as a key failure ([RoboHitch](https://arxiv.org/pdf/2605.24394)). The notes found **no Bayesian inference over crossing sign or knot type**; over/under is decided by depth or a classifier. The only explicitly probabilistic DLO lines are GP Bayesian Committee Machines, which model an occluded node from its neighbours ([Lai et al., UTS](https://opus.lib.uts.edu.au/bitstream/10453/128550/1/Probabilistic_Pose_Estimation_of_Deformable_Linear_Objects.pdf)), and DLO-Splatting's prediction-update loop ([DLO-Splatting](https://arxiv.org/pdf/2505.08644v1.pdf)). Open code exists for TrackDLO, CDCPD and DLOFTBs ([DLOFTBs](https://arxiv.org/pdf/2302.13694)).

### 3.3 Surgical tissue and non-rigid SLAM

These use a canonical model plus a time-varying deformation field: a warp graph in DynamicFusion and SuPer, displacement fields in EndoNeRF and EndoGaussian ([SuPer](https://arxiv.org/pdf/1909.05405); [EndoGaussian](https://arxiv.org/pdf/2401.12561v1)). Every surfel or Gaussian keeps an ID, which is NOCS identity by another name. A region never observed has no prior, and long occlusions drift ([SuPerPM](https://arxiv.org/html/2309.13863v3)). NRGS-SLAM's per-primitive deformation probability, a soft rigid/deformable label, **cut pose RMSE by up to 50%** ([NRGS-SLAM](https://arxiv.org/abs/2602.17182)). Medical registration of sliding organs uses direction-dependent regularisation, the closest precedent for treating in-plane cloth sliding separately ([Schmidt-Richberg et al.](https://research.uni-luebeck.de/en/publications/estimation-of-slipping-organ-motion-by-registration-with-directio/); [Pace et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4112204); [Papież et al.](https://iacl.ece.jhu.edu/proceedings/miccai2013/pdf/8151/81510025.pdf)).

### 3.4 Bags

Bag work deliberately avoids full-state estimation. AutoBag segments only the rim and handles (16/30 insertions) ([AutoBag](https://arxiv.org/abs/2210.17217)), and a GMM rim-estimation paper argues that "complete state estimation … is not essential" ([arXiv 2403.10309](https://arxiv.org/html/2403.10309v1)).

### 3.5 Dough and elastoplastics

RoboCraft fills occluded plasticine volume by Poisson reconstruction and samples particles inside the resulting SDF for GNN dynamics ([RoboCraft](https://arxiv.org/pdf/2205.02909)). Differentiable MPM identifies Young's modulus, Poisson's ratio, yield stress and friction of dough from multi-view clouds ([arXiv 2411.00554](https://arxiv.org/abs/2411.00554)). No food-specific full-state estimator was verified.

**What each domain contributes.** Rope: a discrete topological state kept alongside continuous geometry. Tissue: persistent canonical identity under a deformation field. Bags: estimate only the task-relevant sub-state when the rest is unobservable. Dough: volumetric completion as an explicit prior. No domain yet attaches a calibrated posterior to the hidden part.

### 3.6 Dynamics, simulation and materials

**Physics fitted to tracks.** PhysTwin (ICCV 2025) fits a Warp spring-mass model plus Gaussian splats to CoTracker3 tracks lifted with three RGB-D views. **The fitted physics tracks better than the raw tracker it was fitted to**: tracking error 0.009 against 0.022 for GS-Dynamics, and 0.022 against 0.070 on future prediction. It is an offline optimisation of about 5 minutes, not a recursive filter, and fills occlusions with TRELLIS shape completion plus registration ([PhysTwin](https://arxiv.org/html/2503.17973v1); [repo note](https://github.com/CAN-Lee/PhysTwin)). It also found GNN dynamics trained on little real data "tended to remain static". BendTwin argues axial springs alone are insufficient for cloth and adds bending ([BendTwin](https://arxiv.org/pdf/2608.06164)).

**Blending learned and physical prediction.** The literature uses residuals, not fixed convex weights: PGRD learns a residual on a spring-mass backbone ([PGRD](https://arxiv.org/abs/2607.13451)); PhysCoRe learns per-particle elasticity plus a residual inside differentiable MPM and uses predictive uncertainty to steer exploration ([PhysCoRe](https://arxiv.org/abs/2607.20653)); GraphGarment adds a PointNet residual from little real data ([GraphGarment](https://arxiv.org/abs/2503.05817)). No paper evaluates a fixed 60/40-style blend against residual learning, so the hybrid is **unbenchmarked rather than wrong**. The cheapest upgrade is a per-particle learned or annealed weight applied before the PBD projection so constraints still hold.

**Material identification** splits three ways: offline differentiable-simulation fitting from one interaction, taking minutes (PhysTwin, [DiffCloud](https://arxiv.org/abs/2204.03139), [DiffCP](https://arxiv.org/abs/2311.05141)); inverse optimisation through a property-conditioned GNN ([AdaptiGraph](https://arxiv.org/abs/2407.07889)); and amortised feed-forward inference ([PhysCoRe](https://arxiv.org/abs/2607.20653)). Material ID ([Bouman 2013](https://people.csail.mit.edu/klbouman/pw/papers_and_presentations/iccv2013_bouman.pdf); [Feng 2022](https://wanghmin.github.io/publication/feng-2022-lbb)) and state estimation are separate lines; **no source estimates friction or anisotropy online in a filter loop**. Priors from materials science:

| Quantity | Value | Source |
|---|---|---|
| Fabric behaviour | Nonlinear, anisotropic, hysteretic | [Wang, O'Brien, Ramamoorthi 2011](https://wanghmin.github.io/publication/wang-2011-dde/Wang-2011-DDE.pdf) |
| Area density, ten garments | 0.113–0.324 kg/m² | same |
| Fit residual floor | 1–3 mm, partly cloth "memory" | same |
| KES bending, light cotton knits | ≈ 0.002–0.050 gf·cm²/cm (patent claim) | [USPTO 5427156](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/5427156) |
| Woven-cotton bending rigidity B | ≈ 1.8·10⁻⁶ to 1.2·10⁻⁵ N·m (search summary) | [core.ac.uk study](https://core.ac.uk/download/297998452.pdf) |
| Skin–textile friction | 0.27–0.78 depending on study | [Tribology Letters 2021](https://link.springer.com/article/10.1007/s11249-021-01560-5) |

These support wide, log-scaled, per-category priors with a separate damping or plasticity parameter.

**Simulators.** Warp-based tools suit a 48-member GPU ensemble: PhysTwin's spring-mass model, or NVIDIA Newton with XPBD, VBD and MPM solvers aimed at 4096+ parallel environments ([Newton blog](https://developer.nvidia.com/blog/train-a-quadruped-locomotion-policy-and-simulate-cloth-manipulation-with-nvidia-isaac-lab-and-newton/)). One 2026 cloth paper measured Newton at 2.5–3.5x slower per step than Isaac Sim ([Liu et al.](https://arxiv.org/abs/2606.24552)). DiffCloth is CPU-bound ([DiffCloth](https://arxiv.org/abs/2106.05306)). No measured steps-per-second for 48-member cloth ensembles on any engine was found. Graphics supplies global intersection analysis for detecting and repairing meshes that pass through themselves ([Untangling Cloth](https://graphics.pixar.com/library/UntanglingCloth/paper.pdf)).

### 3.7 Point tracking, correspondence, splatting and sensing

**2D point trackers** re-identify points well after reappearance but are not benchmarked during occlusion ([TAPNext](https://arxiv.org/html/2504.05579v2)):

| Tracker (TAP-Vid-DAVIS, first-query) | AJ | δavg | Occlusion accuracy | Worst-case latency, 256 queries |
|---|---|---|---|---|
| BootsTAPNext-B | 65.2 | 78.5 | 91.2 | 5 ms H100 (14 ms V100) |
| CoTracker3-online | 64.4 | 76.9 | 91.2 | 80 / 240 ms |
| LocoTrack | — | — | — | 2.2–6.6 s (needs whole video) |

Kinetics is harder (AJ 53–57). An occlusion accuracy of about 91% means roughly one visibility flag in ten is wrong; a false "visible" flag under a fold is the dangerous error, so the flag should enter a filter as a soft, noisy measurement. TAPNext reports "significant failure" beyond about 150 frames because it trained on 48-frame clips. **3D tracking** is much weaker, TAPVid-3D AJ about 8–13 depending on the monocular depth model ([DELTA](https://arxiv.org/pdf/2410.24211); [SpatialTrackerV2](https://arxiv.org/pdf/2507.12462)). No cloth-specific point-tracking benchmark exists; cloth is low-texture and self-similar, consistent with the harness's 50–80% re-ID assumption.

**Descriptors.** For cloth correspondence, a DINOv2 backbone "performed significantly worse" than a task-trained ResNet-34 with a symmetry-aware distributional loss, given limited data ([In-air cloth manipulation supplement](https://mhtippur.github.io/inairclothmanip/static/pdfs/CoRL2025_Supplemental_InAirReactiveManipulation.pdf)). Label-free correspondence can be learned by temporal cycle-consistency ([Wang, Jabri & Efros](https://arxiv.org/abs/1903.07593v2); [contrastive random walk](https://ar5iv.arxiv.org/html/2006.14613)). Intrinsic shape descriptors (functional maps, HKS, WKS) are covered in §4.1, where the maths shows they fail on flat-cut cloth.

**Splatting** appears in Cloth-Splatting, DLO-Splatting, EndoGaussian and PhysTwin above, always as a MAP-style render-and-compare update rather than an ensemble.

**Sensing** for layers is covered in §3.1 (touch) and §6.4 (ultrasonic, capacitive, fibre-optic, mmWave).

### 3.8 Filtering, association and calibration machinery from other fields

**Why a plain EnKF fails on layers.** A plain EnKF or LETKF cannot represent "on layer A or on layer B" honestly: its linear-Gaussian analysis averages the modes into a sheet floating between layers, with too-broad covariance. Mapping categorical variables to continuous values and back is ad hoc ([Loe & Tjelmeland](https://arxiv.org/pdf/1904.05107)), and EnKFs need not converge to the Bayesian posterior for nonlinear, non-Gaussian systems ([Grooms review](https://ar5iv.labs.arxiv.org/html/2107.07475)). The honest options, cheapest first:

1. A bank of mode-conditioned filters with innovation-likelihood weights and Markov mode switching (IMM), about r filters for r modes ([Blom & Bar-Shalom, from memory](https://doi.org/10.1109/9.1299)).
2. Gaussian-mixture ensemble filters: Reich's EGMF tracks multimodal Lorenz-63 and Langevin dynamics ([Reich](https://arxiv.org/abs/1102.3089)); GMM-plus-EnKF beat both EnKF and a particle filter on a multimodal polymer process ([Li et al. 2016](https://www.mdpi.com/2227-9717/4/2/9)); see also [Stordal et al., from memory](https://doi.org/10.1007/s10596-010-9207-1).
3. A non-Gaussian marginal update (rank histogram filter or QCEFF) on a few ambiguous variables; QCEFF Part III covers mixed discrete/continuous distributions ([QCEFF III](https://ntrs.nasa.gov/api/citations/20250006923/downloads/Anderson_etal_QCEFF_accepted.pdf)).
4. Local particle filters or the Ensemble Score Filter, reported on Lorenz-96 at up to 10⁶ dimensions, beating the LETKF ([EnSF](https://arxiv.org/abs/2309.00983); [Bao et al.](https://arxiv.org/abs/2309.00983v2)). Plain particle filters suffer weight collapse that grows exponentially with effective dimension ([van Leeuwen et al. review](https://arxiv.org/abs/1807.10434v2)).

*Round 2 re-ranked these* (§4.5): with 48 members and mostly discrete multimodality, enumerated local hypotheses beat EnSF/SVGD, which come last.

**Localisation, inflation and hybrid covariance.** Graph-geodesic localisation is the right choice and probably explains why the oracle runs work (inference): two touching layers are far apart geodesically, so Euclidean localisation would let a top-layer observation update the bottom one ([Gaspari–Cohn, from memory](https://doi.org/10.1002/qj.49712555417)). Global multiplicative inflation on a pooled bimodal ensemble disguises bimodality as Gaussian spread; relaxation-to-prior-spread (RTPS) within each mode is safer ([Whitaker & Hamill, from memory](https://doi.org/10.1175/MWR-D-11-00276.1)). Hybrid covariance from weather prediction blends a static covariance with the ensemble's ([Hamill & Snyder, from memory](https://doi.org/10.1175/1520-0493(2000)128<2905:AHEKFV>2.0.CO;2)); round 2 adds that the static part must be physics-structured, not the identity (§4.5).

**Association.** Exact JPDA is #P-hard. Loopy belief propagation over the bipartite association graph gives accurate marginals at roughly linear cost ([Williams & Lau, from memory](https://doi.org/10.1109/TAES.2014.120568); [Meyer et al., from memory](https://doi.org/10.1109/JPROC.2018.2789427)). PMBM filters are conjugate priors for sets of trajectories ([García-Fernández et al.](https://arxiv.org/pdf/1703.04264); [trajectory PMBM](https://arxiv.org/html/1912.08718v2)). Multiple-hypothesis tracking dates to [Reid](https://ieeexplore.ieee.org/document/1102177), with mode banks scaling additively over independent components ([Blackman, from memory](https://doi.org/10.1109/MAES.2004.1263228)). Rao–Blackwellised Monte Carlo data association samples associations while marginalising the continuous state ([Särkkä et al.](https://users.aalto.fi/~ssarkka/pub/rbmcda.pdf)). In vision, Sinkhorn soft assignment with a "dustbin" gives an explicit no-match option ([SuperGlue, from memory](https://arxiv.org/abs/1911.11763)). When identities are near each other, averaged JPDA estimates "coalesce", the failure Set JPDA was built to avoid ([Svensson et al., from memory](https://doi.org/10.1109/TSP.2011.2161294)); two coinciding cloth layers create exactly that. SLAM's switchable constraints let a robust back-end turn off bad loop closures ([Sünderhauf & Protzel](https://nikosuenderhauf.github.io/assets/papers/IROS12-switchableConstraints.pdf)). There is **no benchmark of PMBM, BP-JPDA or Sinkhorn on dense self-occluding deformable point sets, and no paper coupling OT soft association with an EnKF for deformables** ([Corenflos et al.](https://proceedings.mlr.press/v139/corenflos21a.html)).

**Calibration without hidden labels** (detail in §5). Innovation-consistency tools need only observations: NIS χ² tests, Desroziers diagnostics (E[d_b d_bᵀ] ≈ HBHᵀ + R), rank histograms and adaptive inflation ([Tandeo et al. review](https://arxiv.org/pdf/1807.11221); [Anderson 2009](https://www.cisl.ucar.edu/opensky-publications/articles%3A17973/spatially-and-temporally-varying-adaptive-covariance-inflation-for-ensemble-filters)). They test only the observed subspace, and Desroziers estimates depend on assumed inflation and localisation, so start with an overestimated R ([NSF PAR 10657255](https://par.nsf.gov/biblio/10657255)). Online conformal methods (ACI, DtACI, conformal PID) guarantee long-run coverage under arbitrary shift but need a realised label per step ([Gibbs & Candès](https://arxiv.org/abs/2106.00170v3); [Angelopoulos et al., from memory](https://arxiv.org/abs/2307.16895)). Latent-state conformal work (2024–2026) is partial: ACI-by-particle-filtering uses weighted particles as a stand-in posterior ([Su et al.](https://arxiv.org/html/2411.01558v1)); conformalised Kalman filters, including a Gaussian-mixture variant, still calibrate on a labelled simulated set and call online conformal "generally incompatible" with latent-state tracking ([Weisman et al., abstract level](https://arxiv.org/abs/2609.27506)); filtered conformal ellipsoids are limited to the "observable quotient" of the state ([arXiv 2606.17014, abstract level](https://arxiv.org/html/2606.17014)).

## 4. The mathematics

### 4.1 Three measurement symmetries

**Symmetry 1 — isometry identifies nothing unseen; the reach cap is correct.** Shape-from-Template theory proves an isometric surface matched to a known template is uniquely recoverable from one perspective image, and up to discrete ambiguities under affine imaging ([Bartoli et al. TPAMI 2015, record](https://repository.mdx.ac.uk/item/z8098); [Chhatkuli et al. CVPR 2014](https://openaccess.thecvf.com/content_cvpr_2014/papers/Chhatkuli_Stable_Template-Based_Isometric_2014_CVPR_paper.pdf)), but only for points both seen and matched. Local isometric non-rigid structure-from-motion has **two closed-form normal solutions per point**, so discrete ambiguity is generic ([Parashar et al.](https://arxiv.org/abs/2011.11567)). Classical rigidity needs closed convex surfaces with positive Gauss curvature ([Pogorelov survey](https://arxiv.org/pdf/0810.3844)); a flat-cut sheet has K = 0, stays developable under every isometric fold, and can bend about any family of straight rulings (note derivation). For a hidden patch isometry gives only a reachable set, |p_h − p_v| ≤ d_geo for every visible point v, the geodesic upper bound used by inextensible-surface reconstruction ([Perriollat, Hartley & Bartoli](https://users.cecs.anu.edu.au/~hartley/Papers/PDF/Perriollat:BMVC08.pdf); [Brunet et al.](https://users.cecs.anu.edu.au/~hartley/Papers/PDF/Brunet:ACCV-2010.pdf)). The reach cap (1.3 × surface distance + 1.5) is therefore a **correct, conservative necessary condition**. The factor 1.3 allows 30% stretch along the path, against the 20% strain ceiling of VFX cloth capture ([White, Crane & Forsyth 2007](https://www.cs.cmu.edu/~kmcrane/Projects/ClothCapture/paper.pdf)). The exact form is an **intersection of balls over all visible points**, not a test against the nearest one (note derivation).

**Symmetry 2 — depth is provably blind to sliding (note derivation).** A surface point moving by δp changes depth along camera ray v by

  δz = (n·δp)/(n·v),  so one depth pixel's Fisher information is F = n nᵀ / ((n·v)² σ_z²), which has **rank 1**.

Any tangential δp gives zero information, for every shape and viewing angle. With σ_z = 0.01, tilts of 0°, 30° and 60° give eigenvalues {0, 0, 1.0·10⁴}, {0, 0, 1.33·10⁴}, {0, 0, 4·10⁴}: tilt only rescales normal information. A silhouette sample is also rank 1 (normal to the contour) and exists only on the rim. Tracked points with identity are rank 2 in the image, rank 3 with depth. **Only identity-carrying observations pin material coordinates.** For a flat patch the unobservable family is a **3-parameter gauge per patch** (two translations, one rotation), the same structure as SLAM's global gauge. In SLAM an EKF linearisation that loses a gauge direction "shrinks covariance in directions where no information is available" and becomes inconsistent; first-estimates Jacobians and observability-constrained filters fix this ([Huang, Mourikis & Roumeliotis](https://intra.ece.ucr.edu/~mourikis/papers/HuangMourikisRoumeliotis2008.pdf)). The L1 one-spacing slips are this failure in cloth form: the update picks an arbitrary point on a flat likelihood ridge and reports it with false confidence. *Plain words:* a camera seeing depth can tell how far the cloth is, never which bit of cloth it is looking at.

**Symmetry 3 — layer order is a discrete, globally unobservable ambiguity (note derivation).** Formal observability tests help little here. A 12-mass transverse spring chain observed at one end passes the Hermann–Krener rank test in exact arithmetic ([Hermann & Krener 1977](https://www.fs.isy.liu.se/Edu/Courses/ObserversPhD/CourseMaterial/Hermann_Krener_1977.pdf)), but its 24×24 observability matrix has numerical rank 13 and **condition number 2.1·10²⁷**; the steady-state Kalman prediction s.d. rises from 0.009 at the observed node to 0.208 at node 11. The useful diagnostic is the per-node Riccati covariance or Gramian spectrum. Layer order differs in kind: "A on top" and "B on top" can give identical depth and silhouette while being isolated states a finite distance apart. Local observability holds around each; global observability fails; only history or appearance can separate them.

**Gromov–Wasserstein cannot break a slip (note derivation, checked numerically).** *This refutes the round 1 hope that better label-free matching could fix sliding.* GW scores an association σ by distance preservation, L(σ) = Σ_{k,l} (C_obs(k,l) − d_T(σk, σl))² ([Mémoli 2011](https://link.springer.com/article/10.1007/s10208-011-9093-5); [Peyré, Cuturi & Solomon 2016](https://proceedings.mlr.press/v48/peyre16.html)). Any partial isometry of the template leaves it unchanged, and shifting a visible window within the sheet is one. On a 10-node chain and an 8×8 grid, pure GW cost is **exactly 0** for the correct assignment, ±1 and diagonal slips and mirror images, *even when the window contains a real free edge*. An entropic semi-relaxed GW solver returned a zero-cost shifted or mirrored placement from each of three random starts. What does break the symmetry:

| Slip breaker (note derivation) | 1-D chain, slip +1 | 2-D interior patch, slip (1,0) | Comment |
|---|---|---|---|
| Pure GW, visible pairs only | 0 | 0 | Blind, whatever the window position |
| Binary "on free edge" feature (FGW) | 0.20 if edge visible, else 0 | 0 | Detects *that* a slip happened, not its size |
| Continuous distance-to-free-edge feature | grows with slip size | 0 unless an edge is in range | Recommended form ([Vayer et al. FGW](https://proceedings.mlr.press/v97/titouan19a.html)) |
| One anchor of known identity | raw cost 5.0 | raw cost 6.85 | Hinge max(0, ‖x_k − x_a‖ − d_T)² if the path to the anchor is hidden |
| Visible seam of a local slip | raw cost 6.0 | n/a | Stretched pairs across the seam |
| Free-space / silhouette term | n/a | n/a | Penalises a predicted edge over empty background |

With Gaussian pairwise-distance error of s.d. s spacings, log[p(correct)/p(slip)] = raw/(2s²). With an anchor this gives **250 (1-D) and 342 (2-D) at s = 0.1, and 10.0 and 13.7 at s = 0.5**. Pair errors sharing a point are correlated, so these are optimistic by roughly M/2; still, a one-spacing slip is decisive at s ≤ 0.5 once any anchor exists. **Why Phase 4 anchors failed (inference):** they entered the EnKF as ordinary position observations, and Gaspari–Cohn tapers their influence to zero beyond a few spacings. An anchor breaks slips as **a term in the association cost of every point in its connected visible patch**, not as a localised Kalman observation. *Also changed from round 1:* occlusion boundaries carry no slip information; only real free edges, anchors, seams, free space and appearance do.

**Intrinsic descriptors are a dead end for flat-cut cloth (note derivation).** HKS(x,t) = Σ e^{−λ_i t} φ_i(x)², whose small-t correction is proportional to Gaussian curvature ([Sun, Ovsjanikov & Guibas](https://geometry.stanford.edu/lgl_2024/papers/sog-hks-09/sog-hks-09.pdf)). With K ≡ 0, every interior point has the same small-t HKS. Functional maps, HKS and WKS ([Ovsjanikov et al.](https://people.csail.mit.edu/jsolomon/assets/fmaps.pdf); [Aubry et al.](https://cvai.cit.tum.de/_media/spezial/bib/aubry-et-al-4dmod11.pdf); [Rodolà et al. partial maps](https://arxiv.org/pdf/1506.05274v2.pdf)) can only encode distance to edges and corners, and inherit the rectangle's 4-fold (D2) symmetry. Geodesic distance to each free edge, computed from the template, gives the same information more cheaply.

**Appearance bits needed for re-ID.** VFX capture budgets marker identity as I = (N+1)·C + S − A against log₂ M bits needed (N observed neighbours, C colour bits per marker measured at 4.5–6.4, S strain-gating bits about 7–11, A ambiguity loss); on printed random-colour cloth it recovered 56–96% of markers per frame ([White, Crane & Forsyth](https://www.cs.cmu.edu/~kmcrane/Projects/ClothCapture/paper.pdf)). For a 15×15 grid, log₂ 225 = 7.8 bits; once the ensemble prediction has gated, the residual ambiguity is roughly the 9-element group of one-spacing shifts, log₂ 9 = 3.2 bits (round 2 calculation). **A descriptor needs only about 3 reliable bits per reappearing patch**, not a global identity.

### 4.2 Error growth with distance and the reach cap

**Chain bound (note derivation, exact closed form plus Monte Carlo).** A hidden point n links of length l past the last visible point, per-joint bending i.i.d. N(0, σ²), ρ = e^{−σ²/2}:

  E|x_n − Ex_n|² = l²[ n + 2Σ_{m=1}^{n−1}(n−m)ρ^m − (ρ(1−ρⁿ)/(1−ρ))² ].

Small-angle limit: **RMS ≈ σ l √(n³/3) = σ d^{1.5}/√(3l)**, accurate within 5% while σ²n ≲ 0.4, i.e. well below the persistence length l_p = 2l/σ² ([Yale notes](https://www.eng.yale.edu/polymers/docs/classes/polyphys/lecture_notes/2/handout2_wsu4.html); [arXiv cond-mat/9705200](https://arxiv.org/pdf/cond-mat/9705200) frame the same quantity about the origin rather than the conditional mean).

| σ (rad) | d = n (spacings) | Exact MSE | RMS | RMS/d |
|---|---|---|---|---|
| 0.05 | 5 | 0.137 | 0.37 | 0.074 |
| 0.10 | 5 | 0.539 | 0.73 | 0.147 |
| 0.10 | 10 | 3.70 | 1.92 | 0.192 |
| 0.10 | 20 | 26.6 | 5.16 | 0.258 |
| 0.20 | 10 | 13.2 | 3.63 | 0.363 |
| 0.20 | 40 | 503.8 | 22.4 | 0.561 |

Over all n the bending-prior RMS/d peaks at **0.618–0.640** near n ≈ 1.9 l_p. A uniform prior over the reachable ball gives RMS = 0.707 d in 2-D and **0.775 d in 3-D** (E|e|² = 3d²/5). So a random-bending prior always beats inextensibility alone, and **the reach cap truncates the tail rather than describing typical error**. For this linear-Gaussian chain the posterior covariance *is* the Bayesian (van Trees) bound, reproduced by the recursive PCRB ([Tichavský et al. 1998](https://dblp.uni-trier.de/rec/journals/tsp/TichavskyMN98.html)); a hard ball constraint violates van Trees regularity, needing a Ziv–Zakai or Weiss–Weinstein bound (no source fetched).

**The linear growth law is the lever-arm regime (note derivation).** With heading uncertainty σ₀ at the visibility boundary, MSE = l²σ²n³/3 + d²σ₀² (checked: σ = 0.1, σ₀ = 0.2, n = 5/10/20 gives 1.55/7.85/44.7 against Monte Carlo 1.49/7.41/40.1). For d < 3lσ₀²/σ² the s.d. grows **linearly in d**, exactly g = 1 + b·d/d0 with b/d0 ≈ σ₀/σ_base. Further out bending dominates (∝ d^1.5), and beyond l_p growth is sub-linear (∝ √d). Suggested replacement:

  **σ(d)² = σ_base² + σ₀² d² + (σ²/3l) d³**,  with σ₀ ≈ √2 σ_p / l from two adjacent visible points.

Depth normals over a visible boundary strip remove the lever-arm term, the one way depth helps hidden points despite carrying no tangential information.

**Sheets are kinder than chains, holes kinder than flaps (note derivation).** A Gaussian thin-plate bending prior on a 41×41 grid gives a centre variance of about **0.022–0.03 R²** for a hidden disc of radius R surrounded by observations; a flap hanging off an observed band grows as about **0.10–0.11 d²**. Sideways plate coupling turns the chain's d³ into d². Folds, which a Gaussian prior cannot represent, dominate real error, so these are lower bounds. Rule: per hidden particle, compute geodesic distance to the visible boundary *and* whether the boundary surrounds it (hole) or lies on one side (flap).

**Information is extremely local (note derivation).** 20-link chain, hidden target at link 10, prior variance 3.85:

| Extra exact observation | Posterior variance | Reduction |
|---|---|---|
| None | 3.85 | 1× |
| Point at link 5, between | 0.777 | 5.0× |
| Point at link 20, far side ("bridge") | 0.804 | 4.8× |
| Links 19 and 20, far side with heading | 0.416 | 9.3× |
| Neighbouring point, link 11 | 0.024 | **160×** |

Variance scales roughly with d_eff³ (1-D) and d_eff² (2-D), d_eff being distance to the nearest constraint. Tracker queries, re-ID effort and active-perception moves pay most in the **interior of large hidden regions and near fold lines**.

### 4.3 Sheet mechanics: where a folded layer can be

The governing length is the elasto-gravity length **ℓ_eg = (B/(ρ_s g))^{1/3}**, B the bending rigidity per unit width (N·m), ρ_s the areal density. (The notes corrected a square-root form in the round 2 research brief, which is dimensionally inconsistent; [Marzin et al. 2026, preprint](https://arxiv.org/html/2602.15574v1); [Yoshida & Wada 2026](https://arxiv.org/abs/2601.00313).) For T-shirt jersey (B ≈ 3·10⁻⁶ to 1·10⁻⁵ N·m, an estimate; ρ_s ≈ 0.15 kg/m²), ℓ_eg ≈ **12.7–18.9 mm**. Solving the heavy inextensible elastica for a fold lying on a table by RK4 shooting from 125 starts, all converged to one solution (note derivation):

| Quantity | × ℓ_eg | T-shirt (mm) | Published check |
|---|---|---|---|
| Loop height above lower layer | 0.907 | 11.5–17.1 | H ≈ 0.93 ℓ_eg ([Marzin et al.](https://arxiv.org/html/2602.15574v1)) |
| Fold edge beyond lower layer's lift-off | 0.757 | 9.6–14.3 | — |
| Top layer touches down behind fold edge | 3.24 | 41–61 | — |
| Loop arc length | 4.683 | 59–89 | b₊ = 4.68 ℓ_eg (experiment 4.69 ± 0.29) |

Priors that follow:
1. Beyond about 3.2 ℓ_eg from a visible fold edge, the hidden layer lies parallel to the one above at one fabric thickness: x_hidden ≈ x_visible − h·n, h ≈ 0.5–1 mm, below consumer depth noise.
2. For a straight crease, the hidden footprint is the **mirror image of the missing pattern part across the visible fold line** (classical geometry, stated but not sourced in the notes).
3. Visible loop height gives ℓ_eg, hence B/ρ_s = g·ℓ_eg³. Statics identifies only that ratio; dynamics separates B and ρ_s.
4. With friction μ ≈ 0.28 (measured on PET and elastomer, not fabric), folds hold history-dependent shapes, and statics leaves in-plane sliding between stacked layers undetermined ([Marzin et al.](https://arxiv.org/html/2602.15574v1)).
5. **Hanging garments:** a strain-limited model without bending has a unique minimum-energy configuration once grasp points are fixed ([Cusumano-Towner et al. ICRA 2011](https://escholarship.org/content/qt56k3j5pz/qt56k3j5pz.pdf?t=rbsh48)). A T-shirt's (length/ℓ_eg)³ ≈ 10⁵ puts it deep in that membrane regime (note derivation), so coarse hanging shape is nearly fixed by the grasps. Fold positions, at a few-cm scale ((BL²/T)^{1/4} ≈ 2–6 cm, unverified prefactor; [Cerda & Mahadevan](https://link.aps.org/doi/10.1103/PhysRevLett.90.074302)), are not.

### 4.4 Fold-sequence combinatorics: the right hypothesis space

**Checking is easy, finding is NP-hard, garment folds sit on the easy side.** Finding a valid layer order is NP-hard even with the mountain/valley assignment given ([Bern & Hayes, OSTI](https://www.osti.gov/biblio/416799); [Arkin et al.](https://arxiv.org/abs/cs/0011026)). Akitaya, Demaine and Ku write the order as one ±1 variable Λ_ij per overlapping face pair, with constant-size constraints (antisymmetry, transitivity, taco-taco, taco-tortilla, tortilla-tortilla). Verifying a proposed order costs **O(n³)**; solving by propagation, splitting into components and brute-forcing each costs O(n³ + Σ t_i³ 2^{t_i}). On a 5,773-face pattern, 248 components produced about 9.18·10⁸⁴ states stored implicitly, and component sizes "turn out to be relatively small" in practice ([Akitaya, Demaine & Ku](https://erikdemaine.org/papers/FlatFolder_OSME2024/paper.pdf); [Flat-Folder](https://github.com/origamimagiro/flat-folder)). Orthogonal map folds with given mountain/valley assignments are decidable in linear time by simple folds ([Arkin et al.](https://arxiv.org/abs/cs/0011026)).

**Counting hierarchy (note derivation, validated against OEIS).** The checker first reproduced OEIS A000136 (1, 2, 6, 16, 50, 144, 462, 1392, 4536; [OEIS](https://oeis.org/A000136)), then counted orders reachable by k all-layers half-folds:

| k folds | Layers L | Raw binary assignments 2^{L(L−1)/2} | Total orders L! | Valid strip foldings A000136(L) | Orders from k half-folds (up to flip) |
|---|---|---|---|---|---|
| 1 | 2 | 2 | 2 | 2 | 2 |
| 2 | 4 | 64 | 24 | 16 | 4 |
| 3 | 8 | 2.68·10⁸ | 40,320 | 1,392 | **8** |
| 4 | 16 | 1.33·10³⁶ | 2.09·10¹³ | 16,861,984 | 16 |

In 2-D, two perpendicular half-folds of a 2×2 map reach all **8** valid foldings (OEIS A001418(2) = 8); four folds of a 4×4 map reach **96** of 300,608 valid foldings ([OEIS A001418](https://oeis.org/A001418)). A sleeve tucked onto a shirt folded in half has at most **3** slots (above, between, below). For all-layers folds the fold sequence determines the order, so the realistic bank size is set by fold-line placement and direction, (2m)^k: 1,000 for m = 5 candidate lines and k = 3, and 8,000–64,000 with some-layers choices, before deduplication. **A uniform prior over valid orders is badly miscalibrated for robot or human folding** (1,392 vs 8 at L = 8); the prior belongs on a fold grammar.

**Cheap topological checks (note derivation).** For a disk-like sheet mapped to the image, the covering number c(y) (layers over pixel y) and signed degree deg(y) (face-up minus face-down layers = winding number of the projected boundary) satisfy **c(y) ≥ |deg(y)| and c(y) ≡ deg(y) mod 2**. Area conservation, Σ c(y)·pixel area = garment area, is a hard check. On 1-D strips with a uniform prior over flat states:

| Cells N | States | Prior bits | Bits from covering | Worst-case states sharing covering | Bits from covering + top cell | Worst case sharing both |
|---|---|---|---|---|---|---|
| 4 | 35 | 5.13 | 2.17 | 16 | 4.10 | 4 |
| 6 | 387 | 8.60 | 3.18 | 144 | 6.10 | 24 |
| 7 | 1,319 | 10.37 | 3.52 | 462 | 6.95 | 66 |

What survives is the order among *hidden middle* layers, which no external camera sees. Only fold history, touch, or the visible fold edge resolves it (the edge says which side the crease is on; taco-tortilla then constrains the order). Fabric thickness 0.5–1 mm against 1–2 mm depth noise (both assumed) makes a single-layer step marginal, so tactile counting ([Dhawan et al.](https://arxiv.org/pdf/2409.09849), 98.21%) or ultrasonic double-sheet sensing ([Pepperl+Fuchs](https://www.pepperl-fuchs.com/nl-be/ga3189)) is the reliable direct channel. Global intersection analysis flags self-penetrating hypotheses for zero weight ([Baraff, Witkin & Kass](https://graphics.pixar.com/library/UntanglingCloth/paper.pdf)).

### 4.5 Filter statistics at 48 members

**Hypothesis weights are noisy (note derivation).** Under hypothesis k:

  log w_k = log w_prev + log p(k | k_prev) − ½ d_kᵀ S_k⁻¹ d_k − ½ log det S_k,  S_k = Y_kY_kᵀ/(Ne−1) + R_k.

Woodbury and the determinant lemma make each term O(m Ne² + Ne³), independent of state size: the particle-Kalman-filter construction ([Hoteit et al.](https://arxiv.org/pdf/1108.0168); [Doucet et al. RBPF](https://arxiv.org/abs/1301.3853)). Hypotheses claiming different pixel sets need an explicit clutter likelihood for unexplained observations, or weights are not comparable. With S estimated from 48 members (worst case, no known R):

| Innovation dims per decision m | Mean log-lik error | s.d. | Multiplicative weight noise |
|---|---|---|---|
| 2 | −0.04 | 0.30 | 1.3× |
| 6 | −0.30 | 0.92 | 2.5× |
| 20 | −5.6 | 6.2 | ~500× |
| 40 | −122 | 114 | meaningless |

A known R dominating HPHᵀ shrinks this a lot. Rule: **≤ about 6 innovation dimensions per discrete decision**, or an R-dominated, diagonal or localised S, plus common random numbers across hypotheses. Real evidence concentrates fast: with 16 hypotheses, m = 10 innovations each 1σ wrong already gives ESS 1.2. The danger is collapse onto a *wrong* mode when spread is underestimated; weight noise grows like exp(τ²/2) with log-likelihood variance ([Snyder et al., from memory](https://doi.org/10.1175/2008MWR2529.1)). Hypotheses must be local per fold region and enumerated, never sampled jointly over all 225 points. Calibration must use the mixture covariance Σ w_k[P_k + (μ_k − μ)(μ_k − μ)ᵀ], with mode probabilities scored by reliability diagrams and the Brier score.

**Localisation cutoff from sampling error (note derivation).** At Ne = 48 the sample covariance has rank 47. Independent pairs show spurious correlations of s.d. 0.146 (= 1/√47); 5% exceed |r| = 0.283. Shrinking r = ρ + e by c* ≈ ρ²/(ρ² + (1−ρ²)²/Ne) minimises error; Monte Carlo gives c* = 0.11, 0.32, 0.68, 0.84, 0.96 at ρ = 0.05, 0.1, 0.2, 0.3, 0.5, the idea behind Anderson's sampling-error-correction table ([Anderson 2012](https://impacts.ucar.edu/en/publications/localization-and-sampling-error-correction-in-ensemble-kalman-fil/)). c* drops below ½ at |ρ| < 1/√Ne ≈ 0.145. For correlations decaying as exp(−δ/ℓ) over geodesic distance δ, the Gaspari–Cohn half-width should be **≈ ½ ln(Ne)·ℓ ≈ 1.9ℓ** (2.28ℓ at Ne = 96): logarithmic in ensemble size, consistent with [Ying et al.](https://adapt.psu.edu/ZHANG/papers/Yingetal2018MWR.pdf). loc_c = 3.0 should be checked against ℓ measured from about 500 offline rollouts. Ledoit–Wolf shrinkage toward the identity would discard **96%** of the ensemble covariance at n = 675; if shrinking, target a physics-structured matrix, (L + εI)⁻¹ from the mesh Laplacian or a climatological rollout covariance ([Nino-Ruiz & Sandu](https://arxiv.org/pdf/1502.00301); [Popov & Sandu](https://arxiv.org/pdf/2003.00354)).

**The stochastic EnKF adds avoidable noise (note derivation).** Perturbed observations make the analysis covariance right only in expectation ([Burgers et al., from memory](https://doi.org/10.1175/1520-0493(1998)126<1719:ASITEK>2.0.CO;2)). With 48 perturbations each diagonal entry of R̂ has relative s.d. √(2/47) ≈ 0.21, with cross terms of the same order. The LETKF removes this, solving J(w) = ½(Ne−1)wᵀw + ½(d − Yw)ᵀR⁻¹(d − Yw) in ensemble space, one 48×48 eigenproblem per vertex (~225 per step, milliseconds) ([Hunt et al.](https://arxiv.org/abs/physics/0511236)). The same weights give a **fixed-lag smoother for free**: since H_z = [H, 0, …, 0], every past state updates as x^s_{t−j} = x̄_{t−j} + A_{t−j}(w̄ + W^a_{:,i}). Storing 30 lags costs about 1M floats. When a hidden point reappears, members whose hidden paths end near it are upweighted along their whole trajectory ([Evensen & van Leeuwen, from memory](https://doi.org/10.1175/1520-0493(2000)128<1852:AEKSFN>2.0.CO;2); [Bocquet & Sakov IEnKS](https://researchportal.ip-paris.fr/en/publications/an-iterative-ensemble-kalman-smoother/)). The discrete analogue is a forward–backward pass over per-region mode weights ([Lindsten et al.](https://arxiv.org/pdf/1505.06357)).

**PBD projection uses the wrong metric for calibration (note derivation).** Projecting each member onto Dx = e in the P⁻¹ metric, x_i ↦ x_i − PDᵀ(DPDᵀ)⁻¹(Dx_i − e), yields exactly the constrained Gaussian posterior P̃ = ΠP (ΠPΠᵀ = ΠP because ΠPDᵀ = 0), consistent with Simon's results ([Simon & Chia](https://engagedscholarship.csuohio.edu/enece_facpub/14/); [Simon survey](https://arxiv.org/pdf/0709.2791)). PBD projects with the mass metric, pushing violations onto lighter vertices rather than uncertain ones, so spread shrinks in the wrong directions. F12 soft pseudo-observations are calibration-preserving; the PBD referee step in the forecast is not. **Non-penetration is an inequality:** truncating N(μ, σ²) at a boundary 1σ below the mean shifts the mean by 0.29σ and keeps 63% of variance; at the mean, 0.80σ and 36%. Clamping (F1) instead creates a point mass on the surface, physically right for cloth on a table. The honest model is an "in contact / free" mixture with separate normal and tangential calibration.

**Finite-ensemble NEES offset (note derivation; coverage is a round 2 calculation).** If truth is one more exchangeable draw, (Ne/(Ne+1))·NEES follows Hotelling T²(3, Ne−1), so

  **E[NEES] = (1 + 1/Ne)·n(Ne−1)/(Ne−n−2) = (49/48)(3·47/43) = 3.347** (Monte Carlo 3.344), not 3.

A perfect ensemble would fail the naive N = 1000 χ² test (upper bound 3.154). A 200,000-draw Monte Carlo shows **a perfectly calibrated 48-member ensemble covers only 92.3% at nominal 95%** (86.5% at 90%, 97.8% at 99%) when thresholded at χ²₃ quantiles.

**Beyond-Gaussian filters are not the bottleneck (re-ranked from round 1).** First: LETKF with geodesic localisation, P⁻¹ projection, adaptive inflation, enumerated local hypotheses, fixed-lag smoother. Second: tempered ES-MDA or Daum–Huang flow for strongly nonlinear depth likelihoods ([Emerick & Reynolds, from memory](https://doi.org/10.1016/j.cageo.2012.03.011); [Daum & Huang](https://electronicimaging.spiedigitallibrary.org/conference-proceedings-of-spie/6969/696918/Particle-flow-for-nonlinear-filters-with-log-homotopy/10.1117/12.764909.full)). Last: EnSF and SVGD. EnSF reaches 10⁶ dimensions on Lorenz-96 ([Bao et al.](https://arxiv.org/abs/2309.00983v2)) but with 48 members its prior score is rank-poor, and SVGD tends to underestimate variance in high dimensions, the very honesty failure to avoid ([MPF localisation preprint](https://egusphere.copernicus.org/preprints/2025/egusphere-2025-2420/egusphere-2025-2420.pdf)). The exact Daum–Huang flow for a linear-Gaussian measurement equals a square-root update (note derivation). The multimodality here is mostly discrete (layer, contact, association) and is better handled by enumeration.

## 5. Calibration and honest uncertainty

### 5.1 What explains the DOT shortfall (0.61–0.67 against 0.95)

| Candidate cause | Size | Status |
|---|---|---|
| Finite-ensemble offset (92.3% perfect-ensemble coverage at nominal 95%) | ~2.7 points | Real but small; ACI's scale already absorbs it (round 2) |
| ACI failing to converge | ≤ ~1 point | Ruled out by the theorem below (round 2) |
| Selection bias: re-observed points are not a random sample | Likely large | Flagged in round 1; demonstrated in a simulation in round 2 |
| Gating selects on the outcome (MNAR) | Likely large | New in round 2 |
| Wrong-layer association producing small innovations | Unknown | Round 1: NIS looks healthy while the state is wrong |

**ACI's guarantee covers the events it sees, not hidden points (cited theorem; application round 2).** ACI updates α_{t+1} = α_t + γ(α − err_t), and with probability 1, |(1/T)Σ err_t − α| ≤ (max{α₁, 1−α₁} + γ)/(γT) with no data assumption ([Gibbs & Candès 2021](https://arxiv.org/abs/2106.00170v3)). At γ = 0.1 and 95% the bound is **10.5/T**, about 1% after 1,000 update frames. So the shortfall must come from the gap between *re-observation events* and *all hidden points at all times*.

**Selection bias and the 1/π fix (note derivation).** Parts become visible because motion revealed them; long-hidden points have large error and rarely reappear. If reappearance probability depends only on observed episode features z (missing at random, MAR), weighting calibration scores by 1/π(z) turns the problem into covariate shift, where weighted conformal prediction is valid ([Tibshirani et al.](https://arxiv.org/abs/1904.06019); [Lei & Candès](https://arxiv.org/abs/2006.06138); [Barber et al., from memory](https://arxiv.org/abs/2202.13415)). In the note's simulation: **unweighted coverage 84.3% ± 0.6% at a 90% target; 1/π-weighted 90.2% ± 0.5%**. Validity needs MAR given z, overlap (π > 0) and exchangeable *sequences*, all testable in sim where every hidden truth is known.

**Gating breaks MAR by construction.** Re-ID that accepts a match only inside a χ² gate around the filter's own prediction (16.27 here) can never label a large error: selection on the outcome. Mis-associations also correlate with error. **Labels used for calibration must not come from the gate**; use appearance, a separate tracker, or sim IDs. Smoothed past states must not be used as labels without accounting for their own error.

**What remains unproven.** Weighting the ACI update by w(z_t) has no proof the notes could find; treat it as a heuristic and report a Jin–Ren–Candès Γ-sensitivity curve, which bounds coverage when selection may depend on unobservables ([Jin, Ren & Candès](https://arxiv.org/abs/2111.12161)). With AR(1) error correlation along trajectories, effective sample size is N(1−ρ)/(1+ρ). Clip extreme weights and report weight ESS (Σw)²/Σw².

### 5.2 Diagnostics to run alongside

- Finite-Ne references: E[NEES] = 3.347; perfect-ensemble 95% NEES band at N = 1000 is [3.17, 3.57]; 92.3% coverage at nominal 95%.
- Stratify by occlusion age τ, distance d, hole/flap, layer depth, and normal vs tangential components.
- Fast innovation loop: per-region adaptive inflation, Desroziers R estimates started high, NIS monitors ([Anderson 2009](https://www.cisl.ucar.edu/opensky-publications/articles%3A17973/spatially-and-temporally-varying-adaptive-covariance-inflation-for-ensemble-filters); [NSF PAR 10657255](https://par.nsf.gov/biblio/10657255)), plus a **re-observation surprise rate** to catch wrong-layer associations that keep NIS deceptively healthy.
- Proper scores: stratified rank histograms, fair CRPS, energy and variogram scores ([Gneiting et al., from memory](https://doi.org/10.1111/j.1467-9868.2007.00587.x)); Hamill's rank-histogram pitfalls apply.

### 5.3 What can and cannot be promised

- **Points near observations, or bridged between two observed regions,** can carry calibrated intervals validated on real data through selection-corrected re-observations.
- **Points that are never re-observed (π = 0)** get no guarantee from any observation-only test. Their uncertainty is a propagated physics prior, and can only be validated in simulation.
- **SDK contract:** publish a per-particle **prior-only flag** for such points; calibrate their intervals only in simulation, binned by d, hole/flap and layer depth; state that their coverage is a simulation claim. Expose a hidden-only error metric, which no published benchmark provides.

## 6. Datasets, benchmarks, tools, analogous technology and ground-truth rigs

### 6.1 Datasets

| Resource | Object | Hidden-part ground truth | How obtained | Notes |
|---|---|---|---|---|
| VR-Folding ([arXiv](https://arxiv.org/html/2303.13913v2); [HF](https://huggingface.co/datasets/robotflow/vr-folding)) | 4 garment categories | Full mesh | Unity/Obi sim driven by VR volunteers | 9,767 videos, 790K RGB-D frames, no visibility flag |
| DOT ([arXiv](https://arxiv.org/html/2308.13678v2)) | Rope, paper, cloth, hands | Surface correspondences "even in case of heavy occlusion" | Invisible markers, 33 UV cameras | Public release unconfirmed; no folded inner layers; few deep-fold events |
| Coltraro et al. IJRR 2025 ([IRI](https://www.iri.upc.edu/publications/show/2996)) | 4 fabrics, dynamic | MoCap keypoints | Motion capture | 120 recordings; sim-to-real gap metric |
| RGBench ([arXiv](https://arxiv.org/pdf/2511.06434); [HF](https://huggingface.co/datasets/RGBench/RGBench-Cloth-Sim2Real-v1)) | 9 real garments | Visible point clouds | Grasp/fold/fling with D455 | CC-BY 4.0; ~100 eval samples |
| ClothPose ([ICCV](https://openaccess.thecvf.com/content/ICCV2023/papers/Xu_ClothPose_A_Real-world_Benchmark_for_Visual_Analysis_of_Garment_Pose_ICCV_2023_paper.pdf)) | 600 garments, 10 categories | Tracked markers | 30K RGB-D frames | GT details not extracted |
| Blanco-Mulero sim-to-real ([arXiv](https://arxiv.org/pdf/2310.09543)) | 3 cloths | Visible clouds | RGB-D + extrinsics | Fidelity benchmark |
| TrackDLO data ([Illinois](https://experts.illinois.edu/en/datasets/data-for-trackdlo-tracking-deformable-linear-objects-under-occlus/)) | Rope | Marker centroids | Tip, mid and self-occlusion | CC-BY |
| Event-camera DLO ([Zenodo](https://zenodo.org/records/20509480)) | Rope | Per-frame polylines | Event + frame camera | 2026 |
| STIR ([arXiv](https://arxiv.org/html/2309.16782v1)) | Surgical tissue | Start/end points | Infrared ICG tattoos | >3,000 points; challenges in 2024 and 2025 |
| Bouman fabrics ([page](https://people.csail.mit.edu/klbouman/pw/projects/materialproperties/dataset.html)) | 30 fabrics | Material properties | Measured stiffness, density | Material-ID ground truth |

**No real dataset in either round provides a dense ground-truth mesh of fully self-occluded, folded garment layers.** Full hidden truth exists only in simulation. The cleanest real-world trick is invisible markers (UV ink in DOT, IR dye in STIR) that do not leak into RGB.

### 6.2 Metrics and benchmarks

Metrics follow GarmentTracking: Chamfer (cm), D_corr (cm), A3/A5/A10 and NOCS error ([GarmentTracking](https://arxiv.org/html/2303.13913v2)). **No source reports error separately for occluded and visible vertices**, so a hidden-only D_corr is itself a contribution. Simulators and benchmarks are policy-centric: SoftGym, DaXBench, PlasticineLab, GarmentLab and DexGarmentLab, with comparison tables written by each paper's own authors ([GarmentLab](https://arxiv.org/html/2411.01200v3); [DaXBench](https://arxiv.org/abs/2210.13066)). Surveys from 2018–2026 frame the field without filling the gap ([Longhini et al. review](https://arxiv.org/html/2407.01361v2); [Gu et al.](https://arxiv.org/pdf/2312.10419); [McKenna & Oyekan](https://arxiv.org/html/2602.22998v1)).

### 6.3 Tools

- **Open perception code:** TrackDLO, CDCPD, DLOFTBs for rope; GarmentNets and GarmentTracking for garments.
- **Simulators:** Warp spring-mass (PhysTwin), NVIDIA Newton (XPBD/VBD/MPM), Isaac Sim, DiffCloth (CPU) — §3.6. 2025–26 SDK-style frameworks (Genesis, Isaac Lab deformables, MuJoCo flex) were not inventoried.
- **Layer-order solver:** [Flat-Folder](https://github.com/origamimagiro/flat-folder) (Akitaya–Demaine–Ku).
- **Intersection repair:** global intersection analysis ([Untangling Cloth](https://graphics.pixar.com/library/UntanglingCloth/paper.pdf)).

### 6.4 Analogous technology

| Field | What it does with hidden layers | Lesson |
|---|---|---|
| VFX cloth capture | Fills holes covering ~22% of the surface per frame (up to 73% in an extreme frame) by blending other frames with MeshIK; 56–96% marker recovery from printed random colour ([White et al.](https://www.cs.cmu.edu/~kmcrane/Projects/ClothCapture/paper.pdf)) | No system observes hidden layers; they are filled from priors. Appearance bits can be budgeted |
| Composite layup (AFP) | Inspects each ply by laser-line triangulation *before it is covered* ([DLR](https://core.ac.uk/download/483447513.pdf)) | "Freeze before cover" |
| Paper feeders | Count sheets with ultrasonic through-beams ([Pepperl+Fuchs](https://www.pepperl-fuchs.com/nl-be/ga3191)) | Layers measured in one dimension |
| Cell tracking | Best results by keeping many segmentation hypotheses and selecting jointly over time ([Ultrack, Nature Methods 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12615266/)) | Windowed multi-hypothesis identity selection |
| Protein structure | Pairwise distance maps as structure proposals ([AlphaFold2](https://pmc.ncbi.nlm.nih.gov/articles/PMC8371605/)) | A pairwise above/below "stacking distogram" as a mode proposal |
| Weather / ocean DA | Mixture filters, RTPS, adaptive inflation, hybrid covariance (§3.8) | Honest-uncertainty toolkit |

### 6.5 Ground-truth rig options

| Option | Performance | Verdict |
|---|---|---|
| Printed random-colour coded pattern | Dense visible labels; 56–96% marker recovery ([White et al.](https://www.cs.cmu.edu/~kmcrane/Projects/ClothCapture/paper.pdf)) | Cheapest; also a re-ID training set |
| Fibre-optic (FBG) shape threads | 0.35–1.15 mm mean error over 38 cm ([Jäckle et al.](https://arxiv.org/pdf/1908.02120)) | Feasible for hidden-layer truth; stiffens cloth along the fibre |
| Capacitive fold sensing | About 1 cm error on 22.5 cm patches ([Capafoldable](https://arxiv.org/html/2307.05370v2)) | Feasible, coarse |
| Ultrasonic double-sheet sensor | Detects layer count ([Pepperl+Fuchs](https://www.pepperl-fuchs.com/nl-be/ga3189)) | Layer-count pad |
| Tactile (ReSkin, DenseTact) | 98.21% for 0–3 layers ([Dhawan et al.](https://arxiv.org/pdf/2409.09849)) | Layer count at the grasp point |
| Small EM coils | Not researched | Needs verification |
| Projected dots (NASA) | ~1 mm (item 39 of the ranked table; no link in the inputs) | Visible-surface truth |
| mmWave | ~1.5 cm range resolution ([PNNL](https://www.pnnl.gov/millimeter-wave)) | Cannot separate touching layers |
| Invisible UV / IR markers | DOT, STIR (§6.1) | Visible-surface truth without RGB leakage |

## 7. Open niches the system already occupies

Searches were budgeted at roughly 15–20 tool calls per topic and were not exhaustive. "No source found" means not found in those searches, not proven absent; each niche needs a targeted check before any publication.

1. **An ensemble or particle filter with a cloth simulator as process model.** No published EnKF or particle filter uses a full cloth simulator as its process model. Cloth simulator-plus-filter work is classical or MAP ([EKF cloth tracker](https://arxiv.org/abs/1403.1653); [Schulman et al.](https://rll.berkeley.edu/tracking/paper.pdf)); an EnPF hybrid does joint state-parameter estimation but was never tested on cloth ([EnPF](https://arxiv.org/abs/2504.07515)); Cloth-Splatting and DLO-Splatting are MAP-style loops with no ensemble. **The 48-member EnKF with a GPU PBD referee and per-member material evolution occupies this niche.**
2. **A learned point tracker as the measurement of a recursive cloth filter.** PhysTwin is the offline analogue ([PhysTwin](https://arxiv.org/html/2503.17973v1)). **The Phase 4 tracks result (1.08x oracle on real VR shirts) is, as far as the notes show, the first quantitative evidence for the recursive version.**
3. **Online material estimation coupled to state tracking.** Material ID and state estimation are separate lines; nobody estimates friction or anisotropy online in a filter loop. The evolutionary per-member copying is an ensemble-native version.
4. **Still open, including in this system:** a layer-hypothesis filter (no mixture EnKF, RHF or EnSF on cloth; no origami solver in cloth perception; no vision-only layer-order estimator; no probability distribution over layer orders).
5. **Smaller niches:** no hidden-only error metric; no analysis of selection bias in re-observation-based calibration; graph-geodesic Gaspari–Cohn localisation has no published cloth precedent; no finite-ensemble-corrected NEES reporting for cloth; no prior-only contract for never-seen regions.

**Cautions.** The fixed 60/40 blend is unbenchmarked and the field prefers learned residuals, which deflates rather than confirms the design. The two 2026 garment preprints (ClothAtlas, ClothCode) were seen only as snippets.

## 8. Proposals 1–7 (all untested)

All seven are **untested proposals**. They combine verified mechanisms in ways no source has tried. Costs are estimates relative to T (§1). They are designed to fail informatively: if fold modes do not separate on VR-Folding, the bottleneck is evidence, not representation; if re-ID does not close the 1.08–1.27x gap, the bottleneck is descriptors on textureless fabric, and touch or active perception become the next investment.

### Proposal 1: Fold-Grammar Bank (WL)

*Revised from round 1:* the round 1 "Fold-Bank EnKF" enumerated Flat-Folder layer-order components directly. The fold-sequence counts (§4.4) show that wastes almost all of the hypothesis budget on orders real folding never produces (1,392 vs 8 at L = 8), so the hypothesis space is now the fold grammar, with raw enumeration kept only as a fallback.

**Mechanism.**
1. Detect fold events from gripper or hand motion and from crease edges in depth.
2. For each event, enumerate fold-grammar choices: crease line from a garment template with continuous jitter, side moved, over/under, number of layers folded. Each choice fixes the order deterministically (k half-folds → 2^k orders; a sleeve tuck → at most 3).
3. Build each mode's hidden geometry from the reflection-and-elastica template (Proposal 5). Reject modes that fail covering parity, area conservation or self-intersection checks ([Baraff, Witkin & Kass](https://graphics.pixar.com/library/UntanglingCloth/paper.pdf)).
4. Give each surviving fold mode its own sub-ensemble (K ≤ 4 × 12 members). Pure visibility modes can share one forecast. Assign each depth reading to the surface uppermost *under that member's hypothesis*, so wrong-layer readings become evidence for or against a mode instead of corrupting one mean.
5. Weight modes with **≤ 6 innovation dimensions per decision** (top-layer identity at the fold edge, covering count, edge type: fold edge or free edge), with R dominating and common random numbers across modes. Add a small Markov switching probability so a down-weighted mode can recover, as in IMM ([Blom & Bar-Shalom, from memory](https://doi.org/10.1109/9.1299)). Use per-mode RTPS instead of pooled inflation ([Whitaker & Hamill, from memory](https://doi.org/10.1175/MWR-D-11-00276.1)).
6. Report the mixture covariance; run forward–backward smoothing over mode weights so later reveals fix earlier mistakes ([Lindsten et al.](https://arxiv.org/pdf/1505.06357)).
7. Optional discrete measurements prune modes directly: a tactile layer count at grasp ([Tirumala et al.](https://arxiv.org/abs/2207.11196v1); [Dhawan et al.](https://arxiv.org/pdf/2409.09849)) or a depth-edge "layers end here" detector ([NSF PAR 10400259](https://par.nsf.gov/servlets/purl/10400259)).
8. **Fallback** when fold history is unknown (cloth found folded): Flat-Folder component enumeration with a cap ([Akitaya, Demaine & Ku](https://erikdemaine.org/papers/FlatFolder_OSME2024/paper.pdf)); a stacking-distogram network as mode proposal only if enumeration is too large ([AlphaFold2](https://pmc.ncbi.nlm.nih.gov/articles/PMC8371605/)).

**Evidence.** Wrong layer is a discrete ambiguity that a Gaussian update can only average (§3.8). Fold sequences determine the order (§4.4). Geodesic localisation keeps distinct folds roughly independent, so cost grows additively across components ([Blackman, from memory](https://doi.org/10.1109/MAES.2004.1263228)). Rope practice keeps a discrete topological state alongside geometry ([KnotDLO](https://arxiv.org/html/2506.22176v1)). Mixture ensemble precedents: [Reich](https://arxiv.org/abs/1102.3089), [Stordal et al., from memory](https://doi.org/10.1007/s10596-010-9207-1).

| Element | Specification |
|---|---|
| Data | Scripted 1–3-fold sim with oracle layer labels; VR-Folding folded shirts (current wrong-layer association 15–19% on VR) |
| Baseline | Phase 4 tracks + re-ID 80%; depth-only L2 |
| Metrics | Wrong-layer rate; hidden-only error in fold regions; Brier score and reliability of mode weights; mixture coverage |
| Pass | Wrong-layer rate halved; mode reliability within ±0.1 of the diagonal; no rise in visible error |
| Cost (estimate) | Enumeration on CPU; sub-ensembles keep total members at 48, so forecast ≈ T; rendering checks 4–11 ms per 48 members. (Round 1 estimate for the Flat-Folder fallback: overlap detection, enumeration and repair add about 0.2–0.5T; K full 48-member banks cost about K×T) |
| Risks | Human VR folds are not clean half-folds; with 12 members per mode the covariance has rank 11; crumpled states fall outside any grammar; real cloth has thickness; mode collapse if the switching prior is too small |

### Proposal 2: Sampled-association re-ID ensemble with a symmetry group (RID, WL)

*Revised from round 1 ("Switchable Re-ID Ensemble"):* Sinkhorn marginals are replaced by noise-calibrated Gumbel-perturbed Hungarian sampling, the shift group is marginalised exactly, and the descriptor target is sized at about 3 bits.

**Mechanism.**
1. At a re-ID event (a track reappears, or a new track starts where the filter believes seen material lies), build a cost matrix between reappearing observations and hidden material points: each member's predicted position (Mahalanobis under the ensemble), an appearance descriptor, and a dustbin for "new / unknown" ([SuperGlue, from memory](https://arxiv.org/abs/1911.11763)).
2. Each member draws its own hard association by **Gumbel-perturbed Hungarian matching**, temperature set from measurement noise (cost/2s²), not tuned. The ensemble becomes a sampled multiple-hypothesis tracker: identity doubt shows as spread across members rather than a wrong mean ([Reid](https://ieeexplore.ieee.org/document/1102177)). Entropic-OT marginals are maximum-entropy couplings, not calibrated identity probabilities, which is why Sinkhorn is no longer the sampler ([Peyré & Cuturi](https://arxiv.org/abs/1803.00567); [Mena et al.](https://arxiv.org/abs/1802.08665)).
3. Marginalise the dominant ambiguity — the one-spacing shift group plus flips — exactly by enumeration, as in RBMCDA ([Särkkä et al.](https://users.aalto.fi/~ssarkka/pub/rbmcda.pdf)); sample the full permutation only for residual mismatches.
4. Size the appearance channel by the White budget: about 3 bits per reappearing patch (§4.1). A descriptor can be learned label-free by cycle-consistency ([Wang, Jabri & Efros](https://arxiv.org/abs/1903.07593v2); [contrastive random walk](https://ar5iv.arxiv.org/html/2006.14613)) or supplied by printed texture in a rig (Proposal 7).
5. Check cycle consistency by permutation synchronisation across {template, t−k, t−1, t} ([Pachauri et al.](https://proceedings.neurips.cc/paper/2013/hash/3df1d4b96d8976ff5986393e8767f5b2-Abstract.html)).
6. Keep switchable re-ID edges with a prior near "on"; members whose re-ID makes physics and other tracks inconsistent turn the edge off, and evolutionary copying resamples toward consistent identity branches ([Sünderhauf & Protzel](https://nikosuenderhauf.github.io/assets/papers/IROS12-switchableConstraints.pdf)).
7. Set each track's observation noise from its forward–backward return error, and treat the tracker's visibility flag as a soft probability given its ~9% error rate ([TAPNext](https://arxiv.org/html/2504.05579v2)).
8. Labels used for *calibration* come from the appearance path, never from the gate (§5.1).

**Evidence.** Phase 4 isolates the bottleneck: tracks plus 50–80% re-ID reach 1.08–1.27x oracle, perfect identity 1.01–1.02x. Physics cleans tracker noise ([PhysTwin](https://arxiv.org/html/2503.17973v1)). Splitting associations between two coincident layers is what Proposal 1's modes absorb, avoiding JPDA coalescence ([Svensson et al., from memory](https://doi.org/10.1109/TSP.2011.2161294)).

| Element | Specification |
|---|---|
| Data | Sim with occlusion schedules; VR-Folding shirts (Phase 4 L3 setup); DOT for descriptor transfer |
| Baseline | Tracks + re-ID 50–80% (1.27× sim, 1.08× VR); perfect tracker (1.01–1.02×) |
| Metrics | Error ratio to oracle (all and hidden-only); re-ID precision/recall; swap rate; spread–error ratio at re-observation |
| Pass | ≤ 1.12× sim, ≤ 1.04× VR (closing at least half the gap to the perfect tracker); with a randomised descriptor, no worse than no-re-ID (a check that the switches work) |
| Cost (estimate) | Hungarian ≲ 1 ms × 48 per re-ID frame on CPU; shift enumeration negligible; descriptor ~5–15 ms per frame; descriptor training hours, offline |
| Risks | Descriptors fail on textureless, self-similar cloth (DINOv2 warning); layer-invariant descriptors cannot separate front from back panels; many simultaneous reappearances under-sample the branch space |

### Proposal 3: Gauge-aware update with explicit slip breakers (SL, CAL)

*Revised from round 1 ("Gauge-Aware Tangential Update"):* the rank-1 Fisher proof confirms the tangential/normal split. The GW analysis corrects one assumption: round 1 let the tangential "anchor field" grow near observed edges in general, but occlusion boundaries carry **no** slip information; only real free edges, anchors, seams, free space and appearance do.

**Mechanism.**
1. Decompose each analysis increment into normal and two tangential components in the member's local surface frame.
2. Unlabelled depth, silhouette and point-cloud increments update **only the normal component**, as in observability-constrained SLAM ([Huang, Mourikis & Roumeliotis](https://intra.ece.ucr.edu/~mourikis/papers/HuangMourikisRoumeliotis2008.pdf)). They can enter through a symmetric, permutation-invariant likelihood such as CPD with an outlier component, constraining shape without claiming identity ([CPD](https://arxiv.org/abs/0905.2635); [Kamen, from memory](https://doi.org/10.1109/9.119635)).
3. Tangential increments come only from the slip-breaker cost (ranked items 6 and 7): continuous distance-to-free-edge, anchor hinge with known-ID gripper points, seam stretch, free-space terms, and appearance.
4. Across layers, couple normal increments strongly and tangential increments weakly (bilateral weighting on layer ID; [Papież et al.](https://iacl.ece.jhu.edu/proceedings/miccai2013/pdf/8151/81510025.pdf)) — carried over from round 1.
5. Tangential-only RTPS keeps null-space spread from collapsing without anchor evidence; monitor with rank histograms on held-out edge and corner positions.

**Evidence.** Depth and silhouette Fisher information is rank 1 (§4.1); losing a gauge direction makes SLAM filters inconsistent; one anchor gives LLR 250–342 against a slip at s = 0.1. Closest precedent: direction-dependent regularisation in sliding-organ registration ([Schmidt-Richberg et al.](https://research.uni-luebeck.de/en/publications/estimation-of-slipping-organ-motion-by-registration-with-directio/); [Pace et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4112204)).

| Element | Specification |
|---|---|
| Data | Phase 4 L1 and L2 configurations; uniform-texture sim sheet; VR-Folding with tracks removed |
| Baseline | L1 best settings (#5 sim, #6 VR; 2.2× / 1.4× oracle); tracks condition as reference |
| Metrics | Tangential vs normal error; patch-slip count (connected regions displaced ≥ 0.8 spacing); tangential 90% coverage; rank-histogram flatness for edges and corners |
| Pass | Slip events reduced ≥ 70% where an edge or anchor is within the patch; tangential coverage 0.85–0.95 elsewhere; normal error not worse than L1 |
| Cost (estimate) | Local frames from mesh normals plus masking ~0.1–0.2T; a CPD-style soft likelihood on a 2–5K-point subsampled cloud adds about 0.2–0.5T (round 1 estimate) |
| Risks | On a featureless interior the method makes uncertainty honest but cannot make it small, which may disappoint on accuracy metrics; a fold edge mistaken for a free edge injects false tangential certainty |

### Proposal 4: Selection-corrected calibration with a stated contract (CAL, NS)

*Revised from round 1 ("SCRC"):* assumptions are now explicit; the χ² gate is removed from the label path; diagnostics use the finite-ensemble reference; weighted ACI is labelled a heuristic and paired with a Γ-sensitivity curve.

**Mechanism.**
1. Score each re-observation by the nonconformity (Mahalanobis under the ensemble) of the hidden prediction made at occlusion onset and propagated to now. Bin by occlusion age τ, distance d, hole/flap, layer depth (under Proposal 1's modes or the current estimate) and material class.
2. In sim, fit a propensity model π̂(z) = P(re-observed | z) on the full hidden population (z = occlusion age, d, hole/flap, layer depth, predicted spread, distance to an edge, predicted motion). Check MAR there. Weight each real re-observation score by 1/π̂ in a weighted-conformal ACI or conformal-PID update ([Tibshirani et al.](https://arxiv.org/abs/1904.06019); [Barber et al., from memory](https://arxiv.org/abs/2202.13415); [Angelopoulos et al., from memory](https://arxiv.org/abs/2307.16895)). Clip weights; report ESS.
3. Take labels only from gate-independent sources (appearance, a separate tracker, sim IDs).
4. Start bin quantiles from an offline Gaussian-mixture conformalised-filter calibration on simulated truth ([Weisman et al.](https://arxiv.org/abs/2609.27506)), so the online loop corrects only the sim-to-real gap.
5. Run the fast innovation loop of §5.2 in parallel, including the re-observation surprise rate.
6. Use finite-Ne references (E[NEES] = 3.347; 92.3% at nominal 95%), AR(1) effective sample size N(1−ρ)/(1+ρ), and a Jin–Ren–Candès Γ-sensitivity curve ([Jin, Ren & Candès](https://arxiv.org/abs/2111.12161)).
7. Never-seen particles get the prior-only flag (ranked item 1) and sim-only intervals; the SDK states that their coverage is a simulation claim ([Grooms](https://ar5iv.labs.arxiv.org/html/2107.07475)).

**Evidence.** ACI's bound rules out non-convergence (§5.1); 1/π weighting moved coverage from 84.3% to 90.2% at a 90% target in the note simulation; a single pooled ACI controller converges only on the events it sees, which are biased toward easy reveals.

| Element | Specification |
|---|---|
| Data | DOT real cloth (primary); sim and VR for propensity and MAR checks; Coltraro MoCap if available ([IRI](https://www.iri.upc.edu/publications/show/2996)) |
| Baseline | Current online ACI (DOT cov95 0.61–0.67) |
| Metrics | cov95 per τ and d bin; interval width; fair CRPS / energy score ([Gneiting et al., from memory](https://doi.org/10.1111/j.1467-9868.2007.00587.x)); weight ESS (Σw)²/Σw²; sim never-seen coverage |
| Pass | 0.90–0.97 in every bin with ≥ 30 events; width ≤ 1.5× current; sim weighted-vs-true gap ≤ 0.03; sim never-seen coverage within ±0.05 of nominal |
| Cost (estimate) | Negligible online (<0.05T); propensity fit and offline calibration minutes to an hour on sim logs |
| Risks | Sim-fitted π may not transfer to real reveal patterns; DOT has few deep-fold events, so layer-depth bins may stay data-starved; weights explode for rare reveals; coverage can be bought with uselessly wide intervals (hence the width cap) |

### Proposal 5 (new in round 2): Mechanics-informed hidden-layer template (WL, NS)

**Mechanism.** When a straight fold edge is detected, initialise and regularise each member's hidden flap as the reflection of the unseen pattern region across the crease line, swept with the elastica cross-section: the loop rises at most 0.91 ℓ_eg, layers touch down at 3.24 ℓ_eg, and the stacked region is offset by x_visible − h·n with no-penetration at signed distance ≥ h. Estimate per-member ℓ_eg from visible loop heights, giving B/ρ_s = g·ℓ_eg³ as a seed for material evolution. The template also supplies the covering map and edge types that Proposal 1 uses to weight modes.

**Evidence.** The elastica shooting solution matches published values (0.93 ℓ_eg height, 4.68 ℓ_eg arc length; [Marzin et al.](https://arxiv.org/html/2602.15574v1)). Creased real fabric makes smaller loops than elastic theory predicts, so 0.91 ℓ_eg is an upper bound.

| Element | Specification |
|---|---|
| Data | VR folded shirts; scripted sim folds with known B, ρ_s |
| Baseline | Current hybrid prior in fold regions |
| Metrics | Hidden-only error within 3 ℓ_eg of fold edges vs beyond; ℓ_eg estimate error in sim |
| Pass | ≥ 20% hidden-error reduction in fold regions; ℓ_eg within 25% in sim |
| Cost (estimate) | Crease-line fit plus reflection ~0.1T |
| Risks | Curved or soft creases break the reflection assumption; ℓ_eg must be converted to spacings via the per-episode spacing |

### Proposal 6 (new in round 2): Filter hygiene bundle (CAL)

**Mechanism.** Bundle ranked items 13–17 into one change, because each alters the covariance and calibration must be measured after all of them: swap the stochastic update for an LETKF with geodesic localisation; set the half-width from a measured correlation length (≈ 1.9ℓ); project inextensibility in the P⁻¹ metric, or keep F12 soft pseudo-observations and drop mass-metric corrections in the analysis; replace clamping by an in-contact/free mixture; expose an optional fixed-lag smoothed output for SDK users who can tolerate latency.

**Evidence.** §4.5: R̂ relative s.d. 0.21 at Ne = 48; ½ ln(Ne)·ℓ cutoff; ΠPΠᵀ = P̃ exactly; truncation vs clamp; H_z = [H, 0, …] smoother identity.

| Element | Specification |
|---|---|
| Data | Oracle path first (isolates filter effects), then tracks configs |
| Baseline | Current stochastic EnKF, same seeds |
| Metrics | Hidden error; finite-Ne-corrected NEES; stratified rank histograms; smoothed vs filtered error |
| Pass | No accuracy loss; NEES within the perfect-ensemble 95% band [3.17, 3.57] at N = 1000; smoothed hidden error ≥ 10% lower at lag 30 |
| Cost (estimate) | ~225 × 48×48 eigenproblems per step (milliseconds); smoother ~1M floats |
| Risks | Changes the random-number order that reproduces earlier results; with nonlinear lag windows the linear smoother needs IEnKS iterations |

### Proposal 7 (new in round 2): Hidden-layer ground-truth rig (CAL, NS, RID)

**Mechanism.** Print a random-colour coded pattern on test garments for dense visible labels ([White et al.](https://www.cs.cmu.edu/~kmcrane/Projects/ClothCapture/paper.pdf)); sew in one or two fibre-optic shape threads ([Jäckle et al.](https://arxiv.org/pdf/1908.02120)) or small EM coils (not researched) for hidden-layer truth; add an ultrasonic or capacitive pad for layer count ([Pepperl+Fuchs](https://www.pepperl-fuchs.com/nl-be/ga3189); [Capafoldable](https://arxiv.org/html/2307.05370v2)).

**Evidence.** No real dataset provides dense ground truth for self-occluded folded layers (§6.1). The rig turns "honest uncertainty for never-seen inner layers" from a simulation-only claim into one testable on real cloth, and gives Proposal 2 a real re-ID training set.

| Element | Specification |
|---|---|
| Metrics | Real hidden coverage; layer-count accuracy; re-ID ratio vs perfect tracker |
| Cost | Fabric printing and sensors; no GPU burden |
| Risks | Fibres stiffen the cloth along their length; EM tracking needs verification |

## 9. Ranked table of all ideas and the do-first list

All entries are **untested proposals**, sorted from "could solve" to "tiny". Costs are engineering estimates for a laptop RTX 4050 (6 GB). "R1" marks ideas from round 1, "R2" from round 2. Problem codes are defined in §1.

| # | Idea | Problem | Mechanism (one line) | Evidence / maths | Chance | Cost (dev; runtime on RTX 4050) | Harness test |
|---|---|---|---|---|---|---|---|
| 1 | Prior-only contract for never-seen layers (R1, sharpened R2) | NS | Flag particles with π̂ ≈ 0; report the propagated physics prior; calibrate those intervals only in sim, binned by d, hole/flap and layer depth | Weighted conformal gives no guarantee where π = 0; observation-only tests cannot validate them | **Could solve (the honesty contract, not accuracy)** | 1 day; ~0 | Sim: coverage of never-re-observed hidden truth within ±0.05 of nominal per bin |
| 2 | Fold-grammar hypothesis bank (R2; revises R1 Fold-Bank) | WL | Enumerate (line, side, over/under, #layers) fold sequences; each fixes the layer order deterministically; weight by covering/top-layer/edge evidence | 8 orders vs 1,392 at L = 8; 3 slots for a sleeve tuck; (2m)^k ≈ 10³–10⁴ before dedup | **Large; could solve when fold history is observed** | 1–2 weeks; bank on CPU, K sub-ensembles ≈ K·T or shared forecast | Scripted 1–3-fold sim plus VR folded shirts: wrong-layer rate (now 15–19% on VR) and Brier score of mode weights |
| 3 | Printed coded texture in a real test rig (R2) | RID, CAL | A random-colour pattern gives ≥ 3 bits per patch, enough after physics gating | White budget (N+1)C + S − A; 56–96% marker recovery | **Could solve RID in the rig only** | Printing plus 1–2 cameras; descriptor ~5–15 ms per frame | Real rig: re-ID precision and error ratio vs perfect-tracker run (1.01×) |
| 4 | Gate-independent calibration labels (R2) | CAL | Never take labels from the χ² gate; use appearance, a separate tracker, or sim IDs | Gating selects on the outcome (MNAR), so coverage is optimistic | Large (correctness prerequisite) | 1 day; ~0 | Sim: compare gated vs ID-labelled ACI against true hidden coverage |
| 5 | 1/π-weighted conformal + ACI, propensity fitted in sim (R1 SCRC, revised R2) | CAL | Reweight re-observation scores by inverse reveal propensity; check MAR in sim, where all hidden truth is known | 84.3% → 90.2% in note simulation; Tibshirani covariate-shift theorem | Large | 2–3 days; minutes offline, ~0 online | DOT: cov95 per τ bin ≥ 0.90; sim: weighted vs all-hidden coverage gap ≤ 0.03 |
| 6 | Symmetry-group enumeration per visible patch (R2) | SL | Score the 9 one-spacing shifts (plus flips) with continuous edge-distance, anchor hinge, seam and free-space terms; Rao–Blackwellise | Pure GW = 0 on slips; with anchor LLR 250–342 at s = 0.1 | Large where an edge or anchor lies within reach; small on interior uniform patches | 2–3 days; \|S\|·M² ≈ 4·10⁵ per member, negligible | Phase 4 L1 sim/VR: patch-slip count (≥ 0.8 spacing), hidden error vs 2.2×/1.4× oracle |
| 7 | Anchors as association-cost terms, not localised observations (R2) | SL, RID | Put the known-ID gripper or corner point into every match cost via the hinge ‖x_k − x_a‖ ≤ d_T | One anchor resolves all slips in the GW example; explains Phase 4 "sparse anchors fail" | Moderate–large | 1–2 days; negligible | L3 "5% anchors" config re-run with anchors in L1 cost |
| 8 | Ensemble-as-MHT re-ID: Gumbel-perturbed Hungarian per member, τ from noise (R1, sharpened R2) | RID, WL | Each member samples its own association; spread across members encodes identity doubt | RBMCDA precedent; Gumbel-Sinkhorn; perfect-tracker gap 1.27×→1.01× | Moderate–large | 3–5 days; Hungarian 225×225 ≲ 1 ms CPU × 48 | Tracks + re-ID 50/80%: error ratio, swap rate, spread–error ratio at re-observation |
| 9 | Fold-edge reflection + elastica template for hidden layer (R2) | WL, NS | Hidden footprint = mirror of pattern across the visible crease; loop ≤ 0.91 ℓ_eg; parallel at −h·n beyond 3.24 ℓ_eg | Elastica shooting matches published 4.68 ℓ_eg, 0.93 ℓ_eg | Moderate–large for flat folds on a table | 1 week; ~0.1T | VR folded shirts: hidden-only D_corr and wrong-layer rate in fold regions |
| 10 | Tangential null-space guard (gauge-aware update) (R1, confirmed R2) | SL, CAL | Zero tangential gain from depth/silhouette/unlabelled points; tangential-only RTPS | Depth Fisher rank 1; SLAM FEJ/OC-EKF consistency lesson | Large for honesty, small for accuracy | 2 days; ~0.1–0.2T | L1/L2: tangential 90% coverage 0.85–0.95; normal error not worse |
| 11 | Tactile / ultrasonic / capacitive layer counting (R1, R2) | WL | Direct c(y) measurement prunes modes | 98.21% layer count; 2.2–3.5 bits per strip | Large, but needs hardware outside camera-only SDK | Hardware; negligible compute | Sim: simulated noisy c(y) channel; measure wrong-layer drop |
| 12 | Revised uncertainty-growth law σ² = σ_b² + σ₀²d² + κd³, with hole/flap switch (R2) | CAL, NS | Replace g = 1 + b·d/d0 with the derived form, fitted on sim hidden truth | Lever-arm regime gives linear; bending gives d^1.5; 2-D gives d² | Moderate | ½ day; ~0 | Sim/VR: hidden NEES/coverage per d bin; DOT ACI coverage |
| 13 | Fixed-lag ensemble smoother reusing transform weights (R2) | RID, WL | Re-observation corrects the whole hidden path; forward–backward for mode weights | H_z = [H, 0…] identity; ~1M floats for 30 lags | Moderate for lagged SDK output; small for real-time | 2–3 days after LETKF; ~0.1T | Hidden error at lag L vs lag 0; swap corrections after reveal |
| 14 | Switch to LETKF/ETKF (deterministic) (R2) | CAL | Remove perturbed-observation noise; per-vertex 48×48 analysis | R̂ relative s.d. 0.21 at Ne = 48; Whitaker & Hamill | Small–moderate | 2–3 days; ms per step | Oracle path: hidden error and NEES vs stochastic EnKF, same seeds |
| 15 | Localisation radius from measured ℓ (≈ 1.9ℓ), or Anderson SEC (R2) | CAL, WL | Set GC half-width from correlation decay vs geodesic distance | c* formula; ½ ln Ne rule | Small–moderate | 1 day; 500 offline rollouts | Sweep loc_c around 1.9ℓ̂; hidden error and coverage |
| 16 | P⁻¹-metric constraint projection (R2) | CAL | Replace mass-metric PBD correction in the analysis with covariance-metric projection | ΠPΠᵀ = P̃ exactly for linear constraints | Small–moderate | 2 days; tens of ms on CPU | NEES before/after projection on oracle runs |
| 17 | In-contact / free mixture for table and layer contact (R2) | CAL | Replace clamp with a discrete contact variable; separate normal/tangential diagnostics | Truncation shift 0.29–0.80σ vs clamp point mass | Small–moderate | 2–3 days; ~0.05T | Calibration near the table, normal vs tangential |
| 18 | Covering/parity/area checks as likelihood or rejection (R2) | WL | Reject hypotheses violating c ≡ deg mod 2, silhouette or area | Exact degree-theory identities; 2–3.5 bits | Small–moderate | 2 days; render already batched (4–11 ms per 48 members) | With item 2: fraction of modes pruned, false-prune rate |
| 19 | Hypothesis-weight hygiene: ≤ 6 dims, R-dominant S, CRN, tempering floor (R2) | WL | Keep 48-member likelihoods from spurious collapse | Table: 1.3× noise at m = 2, ~500× at m = 20 | Enabling (small alone) | 1 day; ~0 | Mode-weight reliability diagram |
| 20 | Per-particle learned or annealed blend weight / residual (R1) | All | Replace fixed 60/40 with residual on PBD before projection | Literature prefers residuals (PGRD, PhysCoRe) | Small–moderate | 1 week; training hours | Phase 3 hybrid configs: hidden error and blow-ups |
| 21 | Track forward–backward error as per-track R; soft visibility flag (R1) | RID | Free per-track reliability; ~9% visibility-flag error | TAPNext occlusion accuracy 91.2 | Small–moderate | 2 days; tracker cost | Tracks configs with jump/drift noise |
| 22 | Information-value query placement (R2) | RID, NS | Spend tracker queries and re-ID effort in hidden-region interiors and near folds | Variance ∝ d_eff³ (1-D), 160× for a neighbour | Small–moderate | 2 days; ~0 | Fixed query budget: hidden error vs uniform queries |
| 23 | Self-supervised cycle-consistency descriptor (R1) | RID | Learn ~3 bits per patch label-free | Needed bits computed above; DINOv2 underperforms on cloth | Moderate, high risk | 1–2 weeks; hours of training | Descriptor shuffle control must not beat no-re-ID |
| 24 | Permutation synchronisation with the template as a node (R2) | RID | Cycle-consistent maps among template, t−k, t−1, t | Pachauri et al. robustness to wrong pairwise matches | Small–moderate | 3 days; small eigenproblems | Re-ID precision after long occlusions |
| 25 | Ultrack-style windowed integer program over identities (R2) | RID | Keep several association hypotheses; pick a time-consistent set in a lag window | Multi-hypothesis selection in cell tracking | Small–moderate | 1 week; ILP on CPU | Swap rate fixed after fold events |
| 26 | Physics-structured hybrid covariance (Laplacian or climatological) (R1, R2) | CAL | Blend a static GMRF covariance with the ensemble | Ledoit–Wolf identity target says shrink 96%: wrong target | Small | 2 days; ~0 | Hidden error and coverage on oracle path |
| 27 | Per-mode RTPS instead of pooled multiplicative inflation (R1) | WL, CAL | Avoid disguising bimodality as Gaussian spread | DA practice | Small | 1 day | With item 2 |
| 28 | Reach cap as intersection of all visible balls with (1+ε), ε from PBD strain (R2) | NS | Exact inextensibility set, tighter than nearest-point test | Ball bound 0.775 d (3-D); 1.3 ≈ 30% stretch vs 20% | Small | ½ day; O(hidden × visible) | Reach-guard trigger count and tail error |
| 29 | Boundary heading from depth-normal strip (R2) | NS | Kills the σ₀·d lever-arm term near the visibility edge | MSE = l²σ²n³/3 + d²σ₀² | Small–moderate | 2 days; ~0.05T | Hidden error for d < 3lσ₀²/σ² |
| 30 | ℓ_eg from visible loop height (material ID) (R2) | All | Closed-form B/ρ_s = g·ℓ_eg³ seeds per-member material | Elastica height 0.91 ℓ_eg | Small | 2 days; ~0 | Material-estimate error in sim; downstream hidden error |
| 31 | "Freeze before cover": low relative noise for layers under contact (R2) | NS, SL | Under friction, hidden layer moves with the layer on top | AFP inspect-before-cover; μ-limited sliding | Small | 1 day | Hidden error in stacked regions |
| 32 | Hanging preset: unique strain-limited shape from grasps; sample fold modes only (R2) | NS | Coarse hidden shape determined by grasps | Cusumano-Towner uniqueness; (L/ℓ_eg)³ ≈ 10⁵ | Small–moderate (hanging scenarios) | 3 days | Per-scenario preset in hanging episodes |
| 33 | GIA self-intersection validity filter (R2) | WL | Zero weight for meshes passing through themselves | Baraff–Witkin–Kass | Small | 3 days; ~0.1T | With item 2 |
| 34 | Stacking distogram network as mode proposal (R1) | WL | Learn pairwise above/below from sim labels | AlphaFold analogy | Small–moderate | 2+ weeks; training | Only if item 2 enumeration is too large |
| 35 | Spectral matching on gated candidates (R2) | RID, SL | Principal eigenvector of GW-affinity | ~4·10⁶-entry affinity at k = 10 | Small | 2 days | L1 association accuracy |
| 36 | Tempered ES-MDA / Daum–Huang flow for depth updates (R2) | WL | Small steps where linearisation is poor | ES-MDA Σ1/α = 1 equivalence | Small | 3 days; N_a × observation cost | L2 depth-only error |
| 37 | Finite-Ne reference for NEES/NIS (expect 3.347; 92.3% at nominal 95%) (R2) | CAL | Correct diagnostics, not the filter | Hotelling T² law | Tiny for accuracy, needed for honest reporting | 1 hour | Re-score existing logs |
| 38 | Proper-score suite: stratified rank histograms, fair CRPS, energy and variogram scores (R2) | CAL | Detect miscalibration pooled tests hide | Hamill pitfalls; Gneiting & Raftery | Enabling | 1 day | All configs |
| 39 | Hidden-layer GT rig: FBG thread, EM coils, projected dots (R2) | CAL, NS | Real hidden truth for validation | FBG 0.35–1.15 mm; NASA dots ~1 mm | Enabling (hardware) | Weeks; hardware | Real-cloth hidden coverage |
| 40 | QCEFF/RHF, PMBM or BP-JPDA association (R1) | WL, RID | Non-Gaussian marginals; set-based tracking | No deformable benchmarks | Small | 1–2 weeks | — |
| 41 | EnSF / SVGD / mapping particle filter (R1, R2) | WL | Non-Gaussian continuous posteriors | Rank-poor score at 48 members; variance collapse | Tiny–small | 2+ weeks; tens–hundreds of steps × 48 | Only if PIT stays skewed after items 2, 14 |
| 42 | Pure GW / partial / semi-relaxed GW for slips (R2) | SL | Distance-preserving matching | Provably zero cost on slips; solver picks random shift | **Tiny** | — | — |
| 43 | Functional maps / HKS / WKS descriptors (R2) | SL, RID | Intrinsic descriptors | K ≡ 0 makes interior featureless; D2 symmetry | **Tiny** | — | — |
| 44 | mmWave or THz see-through sensing (R2) | WL | Through-cloth imaging | ~1 cm range resolution vs 0.1–1 mm layers | **Tiny** | — | — |

### Do first: five cheap experiments

1. **Re-score existing logs (about 1 hour, no new runs).** `perception/calibration.py` already reports `cov95_reappearing` and `cov95_never_reappearing`. If reappearing points sit near 0.92 on DOT while never-reappearing points sit far lower, selection is confirmed as the main cause. Use the finite-Ne reference (92.3% at nominal 95% is the perfect-ensemble target). Stratify by τ bin and by normal vs tangential components.
2. **Gate-independent labels plus 1/π weighting (about 2–3 days).** In sim, fit π̂(z) on the full hidden population (z = occlusion age, d, hole/flap, layer depth, predicted spread). Check that weighted re-observed coverage matches true all-hidden coverage within 0.03. Apply the weights to DOT ACI. Run once with labels from the χ² gate and once from IDs, to measure the gating bias directly.
3. **Symmetry-group slip test on L1 (about 2–3 days).** Per visible patch and member, score the 9 one-spacing shifts with continuous distance-to-free-edge, free-space, seam and anchor-hinge terms. Sample the shift with temperature 2s² (s = 0.1). Count patch-slip events against the L1 baseline (2.2× sim, 1.4× VR).
4. **Tangential null-space guard (about 2 days).** Project depth, silhouette and unlabelled-point increments onto the local normal and apply tangential-only RTPS. Success is tangential coverage of 0.85–0.95 on L1/L2 runs, even if mean error barely moves.
5. **Fit the new growth law (about half a day).** Fit σ(d)² = σ_b² + σ₀²d² + κd³ with a hole/flap indicator to sim hidden truth, then compare hidden coverage per d bin against g = 1 + b·d/d0 on sim and DOT.

The two ideas that could close whole open problems are the fold-grammar bank (WL) and the prior-only contract (NS).

## 10. Caveats

**Unverified or snippet-level sources.** ClothAtlas and ClothCode (October 2026 preprints, search snippets only). Weisman et al. and arXiv 2606.17014 (abstract level). The Bartoli et al. TPAMI theorem hypotheses (full text not read). The Bern–Hayes full text. The exact Discrete Shells normalisation (secondary source). The Cerda–Mahadevan prefactor. The crêpe-folding paper (Marzin et al., a 2026 preprint, not peer reviewed). The dGLI paper's exact title and authors. The HMM garment paper's attribution and arXiv 2009.14681. Ultrack's accuracy numbers. Halimi's 8 mm patch claim. EnSF ensemble sizes and likelihood mechanism. The MNAR-conformal papers (Statistica Sinica SS-2025-0156, arXiv 2505.04733, arXiv 2512.14221), seen as snippets only. KES fabric values from search summaries; the KES knit range comes from a patent claim. The cotton-jersey B range and thickness are estimates, not measurements. The friction coefficient 0.28 was measured on PET and elastomer, not fabric. DOT's public release is unconfirmed. The NASA projected-dots figure (~1 mm) has no link in the inputs.

**Cited from memory, not fetched.** Gaspari–Cohn; Whitaker–Hamill (EnSRF and RTPS); Hamill & Snyder; Burgers et al.; Bishop et al.; Sakov & Oke; Hamill et al. localisation; Ledoit–Wolf; Snyder et al.; Chen & Liu; Evensen & van Leeuwen; Emerick & Reynolds; Desroziers; Hersbach; Ferro; Scheuerer & Hamill; Bar-Shalom et al.; Blom & Bar-Shalom IMM; Stordal et al.; Blackman; Williams & Lau; Meyer et al.; Svensson et al.; SuperGlue; Kamen; Gibbs & Candès (round 1 citation); Angelopoulos et al.; Barber et al.; Gneiting et al.; the semi-relaxed GW citation; Valiant's permanent hardness; the Tibshirani weighted-quantile form (recalled); the Daum–Huang EDH equations; Baraff & Witkin 1998; Bridson et al. 2002.

**Own derivations and their assumptions.** The chain bound assumes small-angle, i.i.d. Gaussian bending and inextensible links. The 2-D numbers use a linear Gaussian thin-plate surrogate that ignores developability and folds (lower bounds). The GW worked example uses exact flat geodesics with no folding, depth noise or edge mis-segmentation, and its likelihood ratios treat pair errors as independent (optimistic by about M/2). Layer-order counts use idealised half-folds at grid positions and 1-D strips; the bits-of-evidence table assumes a uniform prior over flat states. The elastica solution assumes zero thickness, no adhesion or friction, and isotropic bending. The selection-bias demonstration is missing-at-random by construction. The 1.9ℓ localisation rule assumes exponential correlation decay. The 48-member likelihood-noise table is the no-R worst case. The 92.3% perfect-ensemble coverage assumes Gaussian members with truth as an exchangeable extra draw. Inferences such as "graph-geodesic localisation explains the oracle's success" and "anchors failed because localisation tapered them" are drawn from mechanics, not tested.

**Compute.** All compute figures are FLOP-count or engineering estimates; none were measured on the RTX 4050. The batched-GW timing (0.05–0.5 s per frame) is the most uncertain. No source reports steps-per-second for 48-member cloth ensembles.

**Scope.** Each research topic was budgeted at about 15–20 tool calls. "No source found" means not found in those searches. The niche claims in §7 need targeted literature checks before any publication.

## 11. References

Deduplicated across both rounds and grouped by topic. "From memory" marks references not fetched by the notes.

### Cloth and garment state estimation

- GarmentNets (ICCV 2021): https://arxiv.org/abs/2104.05177 (also https://ar5iv.labs.arxiv.org/html/2104.05177)
- GarmentTracking (CVPR 2023), incl. VR-Folding: https://arxiv.org/html/2303.13913v2
- MEDOR (RSS 2022): https://arxiv.org/abs/2206.02881
- Seeing the unseen: closed-loop occlusion reasoning (CMU RI): https://publications.ri.cmu.edu/seeing-the-unseen-closed-loop-occlusion-reasoning-for-cloth-manipulation
- Closed-loop real-data fine-tuning (NSF PAR 10433356): https://par.nsf.gov/servlets/purl/10433356
- PointNet++ vs HRNet for fold above/below (NSF PAR 10400259): https://par.nsf.gov/servlets/purl/10400259
- Cloth-Splatting (CoRL 2024): https://arxiv.org/html/2501.01715v1
- UniClothDiff, Tian et al. (CoRL 2025): https://arxiv.org/abs/2503.11999
- ClothAtlas (preprint, unverified): https://arxiv.org/pdf/2610.16293
- ClothCode (preprint, unverified): https://arxiv.org/pdf/2610.14200
- EKF cloth tracker: https://arxiv.org/abs/1403.1653
- Schulman et al., tracking deformable objects with point clouds: https://rll.berkeley.edu/tracking/paper.pdf
- Cusumano-Towner et al., ICRA 2011: https://escholarship.org/content/qt56k3j5pz/qt56k3j5pz.pdf?t=rbsh48

### Rope / deformable linear objects

- CDCPD: https://arxiv.org/pdf/2101.00733
- CDCPD2: https://arxiv.org/pdf/2011.00627
- TrackDLO: https://jingyi-xiang.github.io/assets/pdf/trackdlo.pdf
- UPETrack: https://arxiv.org/html/2512.09283v1
- UniStateDLO: https://arxiv.org/html/2512.17764
- mBEST: https://arxiv.org/pdf/2302.09444
- HANDLOOM (CoRL 2023): https://autolab.berkeley.edu/assets/publications/media/2023-11-CoRL-HANDLOOM-camera_ready_v6.pdf
- KnotDLO: https://arxiv.org/html/2506.22176v1
- RoboHitch: https://arxiv.org/pdf/2605.24394
- Lai et al., probabilistic pose estimation of DLOs (UTS): https://opus.lib.uts.edu.au/bitstream/10453/128550/1/Probabilistic_Pose_Estimation_of_Deformable_Linear_Objects.pdf
- DLO-Splatting: https://arxiv.org/pdf/2505.08644v1.pdf
- DLOFTBs: https://arxiv.org/pdf/2302.13694

### Tissue, non-rigid SLAM, sliding organs, bags and dough

- SuPer: https://arxiv.org/pdf/1909.05405
- EndoGaussian: https://arxiv.org/pdf/2401.12561v1
- SuPerPM: https://arxiv.org/html/2309.13863v3
- NRGS-SLAM: https://arxiv.org/abs/2602.17182
- Schmidt-Richberg et al., slipping organ motion with direction-dependent regularisation: https://research.uni-luebeck.de/en/publications/estimation-of-slipping-organ-motion-by-registration-with-directio/
- Pace et al.: https://pmc.ncbi.nlm.nih.gov/articles/PMC4112204
- Papież et al. (MICCAI 2013): https://iacl.ece.jhu.edu/proceedings/miccai2013/pdf/8151/81510025.pdf
- AutoBag: https://arxiv.org/abs/2210.17217
- GMM bag-rim estimation (arXiv 2403.10309): https://arxiv.org/html/2403.10309v1
- RoboCraft: https://arxiv.org/pdf/2205.02909
- Differentiable MPM dough identification (arXiv 2411.00554): https://arxiv.org/abs/2411.00554

### Dynamics, simulation and materials

- PhysTwin (ICCV 2025): https://arxiv.org/html/2503.17973v1 ; repo note: https://github.com/CAN-Lee/PhysTwin
- BendTwin: https://arxiv.org/pdf/2608.06164
- PGRD: https://arxiv.org/abs/2607.13451
- PhysCoRe: https://arxiv.org/abs/2607.20653
- GraphGarment: https://arxiv.org/abs/2503.05817
- DiffCloud: https://arxiv.org/abs/2204.03139
- DiffCP: https://arxiv.org/abs/2311.05141
- AdaptiGraph: https://arxiv.org/abs/2407.07889
- DiffCloth: https://arxiv.org/abs/2106.05306
- NVIDIA Newton / Isaac Lab cloth blog: https://developer.nvidia.com/blog/train-a-quadruped-locomotion-policy-and-simulate-cloth-manipulation-with-nvidia-isaac-lab-and-newton/
- Liu et al., Newton vs Isaac Sim timing: https://arxiv.org/abs/2606.24552
- Baraff, Witkin & Kass, Untangling Cloth: https://graphics.pixar.com/library/UntanglingCloth/paper.pdf
- Wang, O'Brien & Ramamoorthi 2011, data-driven cloth: https://wanghmin.github.io/publication/wang-2011-dde/Wang-2011-DDE.pdf
- Bouman et al. 2013, fabric material properties from video: https://people.csail.mit.edu/klbouman/pw/papers_and_presentations/iccv2013_bouman.pdf
- Feng et al. 2022: https://wanghmin.github.io/publication/feng-2022-lbb
- USPTO 5427156 (KES knit bending): https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/5427156
- Woven-cotton KES study (core.ac.uk, search summary): https://core.ac.uk/download/297998452.pdf
- Skin–textile friction, Tribology Letters 2021: https://link.springer.com/article/10.1007/s11249-021-01560-5
- Marzin et al. 2026, crêpe folding / heavy elastica (preprint): https://arxiv.org/html/2602.15574v1
- Yoshida & Wada 2026: https://arxiv.org/abs/2601.00313
- Cerda & Mahadevan, wrinkling: https://link.aps.org/doi/10.1103/PhysRevLett.90.074302
- Persistence length lecture notes (Yale): https://www.eng.yale.edu/polymers/docs/classes/polyphys/lecture_notes/2/handout2_wsu4.html
- Kratky–Porod chain (arXiv cond-mat/9705200): https://arxiv.org/pdf/cond-mat/9705200

### Point tracking, correspondence and descriptors

- TAPNext / BootsTAPNext: https://arxiv.org/html/2504.05579v2
- DELTA: https://arxiv.org/pdf/2410.24211
- SpatialTrackerV2: https://arxiv.org/pdf/2507.12462
- In-air reactive cloth manipulation supplement (CoRL 2025): https://mhtippur.github.io/inairclothmanip/static/pdfs/CoRL2025_Supplemental_InAirReactiveManipulation.pdf
- Wang, Jabri & Efros, cycle-consistency of time: https://arxiv.org/abs/1903.07593v2
- Contrastive random walk: https://ar5iv.arxiv.org/html/2006.14613
- SuperGlue (from memory): https://arxiv.org/abs/1911.11763
- Coherent Point Drift: https://arxiv.org/abs/0905.2635
- Kamen, symmetric measurement equations (from memory): https://doi.org/10.1109/9.119635
- Ovsjanikov et al., functional maps: https://people.csail.mit.edu/jsolomon/assets/fmaps.pdf
- Aubry et al., wave kernel signature: https://cvai.cit.tum.de/_media/spezial/bib/aubry-et-al-4dmod11.pdf
- Rodolà et al., partial functional maps: https://arxiv.org/pdf/1506.05274v2.pdf
- Sun, Ovsjanikov & Guibas, heat kernel signature: https://geometry.stanford.edu/lgl_2024/papers/sog-hks-09/sog-hks-09.pdf
- Pachauri et al., permutation synchronisation (NeurIPS 2013): https://proceedings.neurips.cc/paper/2013/hash/3df1d4b96d8976ff5986393e8767f5b2-Abstract.html

### Optimal transport and matching

- Mémoli 2011, Gromov–Wasserstein: https://link.springer.com/article/10.1007/s10208-011-9093-5
- Peyré, Cuturi & Solomon 2016, GW averaging: https://proceedings.mlr.press/v48/peyre16.html
- Vayer et al., Fused Gromov–Wasserstein: https://proceedings.mlr.press/v97/titouan19a.html
- Peyré & Cuturi, Computational Optimal Transport: https://arxiv.org/abs/1803.00567
- Mena et al., Gumbel-Sinkhorn: https://arxiv.org/abs/1802.08665
- Corenflos et al., differentiable particle filtering via OT: https://proceedings.mlr.press/v139/corenflos21a.html

### Geometry, isometry and observability

- Bartoli et al. TPAMI 2015, Shape-from-Template (record): https://repository.mdx.ac.uk/item/z8098
- Chhatkuli et al. CVPR 2014: https://openaccess.thecvf.com/content_cvpr_2014/papers/Chhatkuli_Stable_Template-Based_Isometric_2014_CVPR_paper.pdf
- Parashar et al., local isometric NRSfM: https://arxiv.org/abs/2011.11567
- Pogorelov rigidity survey: https://arxiv.org/pdf/0810.3844
- Perriollat, Hartley & Bartoli (BMVC 2008): https://users.cecs.anu.edu.au/~hartley/Papers/PDF/Perriollat:BMVC08.pdf
- Brunet et al. (ACCV 2010): https://users.cecs.anu.edu.au/~hartley/Papers/PDF/Brunet:ACCV-2010.pdf
- Hermann & Krener 1977, nonlinear observability: https://www.fs.isy.liu.se/Edu/Courses/ObserversPhD/CourseMaterial/Hermann_Krener_1977.pdf
- Huang, Mourikis & Roumeliotis 2008, EKF-SLAM consistency: https://intra.ece.ucr.edu/~mourikis/papers/HuangMourikisRoumeliotis2008.pdf
- Tichavský et al. 1998, recursive PCRB: https://dblp.uni-trier.de/rec/journals/tsp/TichavskyMN98.html

### Folding, origami and layer order

- Akitaya, Demaine & Ku, Flat-Folder (OSME 2024): https://erikdemaine.org/papers/FlatFolder_OSME2024/paper.pdf
- Flat-Folder code: https://github.com/origamimagiro/flat-folder
- Bern & Hayes, flat-folding complexity (OSTI): https://www.osti.gov/biblio/416799
- Arkin et al., map folding: https://arxiv.org/abs/cs/0011026
- OEIS A000136 (strip foldings): https://oeis.org/A000136
- OEIS A001418 (map foldings): https://oeis.org/A001418
- Miller et al., garment folding (IJRR 2011): https://goldberg.berkeley.edu/pubs/miller-folding-IJRR-2011.pdf
- HMM over garment configuration (eScholarship, attribution unverified): https://escholarship.org/uc/item/31z2p72k
- AlphaFold2: https://pmc.ncbi.nlm.nih.gov/articles/PMC8371605/

### Data assimilation and ensemble filtering

- Loe & Tjelmeland, categorical EnKF: https://arxiv.org/pdf/1904.05107
- Grooms, review of non-Gaussian ensemble filters: https://ar5iv.labs.arxiv.org/html/2107.07475
- Reich, ensemble Gaussian mixture filter: https://arxiv.org/abs/1102.3089
- Li et al. 2016, GMM + EnKF: https://www.mdpi.com/2227-9717/4/2/9
- Stordal et al., Bridging EnKF and PF (from memory): https://doi.org/10.1007/s10596-010-9207-1
- QCEFF Part III (Anderson et al.): https://ntrs.nasa.gov/api/citations/20250006923/downloads/Anderson_etal_QCEFF_accepted.pdf
- Ensemble Score Filter (Bao et al.): https://arxiv.org/abs/2309.00983 ; v2: https://arxiv.org/abs/2309.00983v2
- van Leeuwen et al., particle filters review: https://arxiv.org/abs/1807.10434v2
- Mapping particle filter localisation preprint: https://egusphere.copernicus.org/preprints/2025/egusphere-2025-2420/egusphere-2025-2420.pdf
- EnPF hybrid: https://arxiv.org/abs/2504.07515
- Gaspari & Cohn (from memory): https://doi.org/10.1002/qj.49712555417
- Whitaker & Hamill, RTPS (from memory): https://doi.org/10.1175/MWR-D-11-00276.1
- Hamill & Snyder, hybrid EnKF (from memory): https://doi.org/10.1175/1520-0493(2000)128<2905:AHEKFV>2.0.CO;2
- Burgers et al., perturbed observations (from memory): https://doi.org/10.1175/1520-0493(1998)126<1719:ASITEK>2.0.CO;2
- Hunt et al., LETKF: https://arxiv.org/abs/physics/0511236
- Evensen & van Leeuwen, ensemble smoother (from memory): https://doi.org/10.1175/1520-0493(2000)128<1852:AEKSFN>2.0.CO;2
- Bocquet & Sakov, IEnKS: https://researchportal.ip-paris.fr/en/publications/an-iterative-ensemble-kalman-smoother/
- Anderson 2009, adaptive inflation: https://www.cisl.ucar.edu/opensky-publications/articles%3A17973/spatially-and-temporally-varying-adaptive-covariance-inflation-for-ensemble-filters
- Anderson 2012, localisation and sampling-error correction: https://impacts.ucar.edu/en/publications/localization-and-sampling-error-correction-in-ensemble-kalman-fil/
- Ying et al. 2018, localisation radius vs ensemble size: https://adapt.psu.edu/ZHANG/papers/Yingetal2018MWR.pdf
- Nino-Ruiz & Sandu, shrinkage EnKF: https://arxiv.org/pdf/1502.00301
- Popov & Sandu: https://arxiv.org/pdf/2003.00354
- Tandeo et al., review of Q and R estimation: https://arxiv.org/pdf/1807.11221
- Desroziers-type diagnostics and overestimated R (NSF PAR 10657255): https://par.nsf.gov/biblio/10657255
- Hoteit et al., particle Kalman filter: https://arxiv.org/pdf/1108.0168
- Doucet et al., Rao–Blackwellised particle filter: https://arxiv.org/abs/1301.3853
- Lindsten et al., forward–backward smoothing: https://arxiv.org/pdf/1505.06357
- Snyder et al. 2008, particle-filter collapse (from memory): https://doi.org/10.1175/2008MWR2529.1
- Simon & Chia, constrained Kalman filtering: https://engagedscholarship.csuohio.edu/enece_facpub/14/
- Simon, constrained Kalman filtering survey: https://arxiv.org/pdf/0709.2791
- Emerick & Reynolds, ES-MDA (from memory): https://doi.org/10.1016/j.cageo.2012.03.011
- Daum & Huang, particle flow with log-homotopy: https://electronicimaging.spiedigitallibrary.org/conference-proceedings-of-spie/6969/696918/Particle-flow-for-nonlinear-filters-with-log-homotopy/10.1117/12.764909.full

### Multi-target tracking and association

- Blom & Bar-Shalom, IMM (from memory): https://doi.org/10.1109/9.1299
- Reid, multiple hypothesis tracking: https://ieeexplore.ieee.org/document/1102177
- Blackman, MHT review (from memory): https://doi.org/10.1109/MAES.2004.1263228
- Williams & Lau, BP data association (from memory): https://doi.org/10.1109/TAES.2014.120568
- Meyer et al., message passing for MTT (from memory): https://doi.org/10.1109/JPROC.2018.2789427
- García-Fernández et al., PMBM: https://arxiv.org/pdf/1703.04264
- Trajectory PMBM: https://arxiv.org/html/1912.08718v2
- Svensson et al., Set JPDA (from memory): https://doi.org/10.1109/TSP.2011.2161294
- Särkkä et al., RBMCDA: https://users.aalto.fi/~ssarkka/pub/rbmcda.pdf
- Sünderhauf & Protzel, switchable constraints: https://nikosuenderhauf.github.io/assets/papers/IROS12-switchableConstraints.pdf
- Ultrack (Nature Methods 2025): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12615266/

### Conformal prediction, calibration and scoring

- Gibbs & Candès 2021, adaptive conformal inference: https://arxiv.org/abs/2106.00170v3 (round 1 cited https://arxiv.org/abs/2106.00170)
- Angelopoulos et al., conformal PID (from memory): https://arxiv.org/abs/2307.16895
- Barber et al., conformal beyond exchangeability (from memory): https://arxiv.org/abs/2202.13415
- Tibshirani et al., conformal under covariate shift: https://arxiv.org/abs/1904.06019
- Lei & Candès, conformal counterfactual inference: https://arxiv.org/abs/2006.06138
- Jin, Ren & Candès, sensitivity analysis: https://arxiv.org/abs/2111.12161
- Su et al., ACI by particle filtering: https://arxiv.org/html/2411.01558v1
- Weisman et al., conformalised Kalman filters (abstract level): https://arxiv.org/abs/2609.27506
- Filtered conformal ellipsoids (arXiv 2606.17014, abstract level): https://arxiv.org/html/2606.17014
- Gneiting et al., probabilistic forecasts and calibration (from memory): https://doi.org/10.1111/j.1467-9868.2007.00587.x

### Datasets, benchmarks and surveys

- VR-Folding (Hugging Face): https://huggingface.co/datasets/robotflow/vr-folding
- DOT: https://arxiv.org/html/2308.13678v2
- Coltraro et al., IJRR 2025 (IRI): https://www.iri.upc.edu/publications/show/2996
- RGBench: https://arxiv.org/pdf/2511.06434 ; data: https://huggingface.co/datasets/RGBench/RGBench-Cloth-Sim2Real-v1
- ClothPose (ICCV 2023): https://openaccess.thecvf.com/content/ICCV2023/papers/Xu_ClothPose_A_Real-world_Benchmark_for_Visual_Analysis_of_Garment_Pose_ICCV_2023_paper.pdf
- Blanco-Mulero et al., sim-to-real cloth benchmark: https://arxiv.org/pdf/2310.09543
- TrackDLO dataset (Illinois): https://experts.illinois.edu/en/datasets/data-for-trackdlo-tracking-deformable-linear-objects-under-occlus/
- Event-camera DLO dataset (Zenodo): https://zenodo.org/records/20509480
- STIR: https://arxiv.org/html/2309.16782v1
- Bouman fabric dataset: https://people.csail.mit.edu/klbouman/pw/projects/materialproperties/dataset.html
- GarmentLab: https://arxiv.org/html/2411.01200v3
- DaXBench: https://arxiv.org/abs/2210.13066
- Longhini et al., review: https://arxiv.org/html/2407.01361v2
- Gu et al., survey: https://arxiv.org/pdf/2312.10419
- McKenna & Oyekan, survey: https://arxiv.org/html/2602.22998v1

### Sensing, analogous technology and ground-truth rigs

- Tirumala et al., ReSkin layer counting: https://arxiv.org/abs/2207.11196v1
- Dhawan et al., DenseTact layer counting: https://arxiv.org/pdf/2409.09849
- White, Crane & Forsyth 2007, cloth capture: https://www.cs.cmu.edu/~kmcrane/Projects/ClothCapture/paper.pdf
- DLR, AFP ply inspection: https://core.ac.uk/download/483447513.pdf
- Pepperl+Fuchs ultrasonic double-sheet sensors: https://www.pepperl-fuchs.com/nl-be/ga3189 ; https://www.pepperl-fuchs.com/nl-be/ga3191
- Jäckle et al., fibre-optic shape sensing: https://arxiv.org/pdf/1908.02120
- Capafoldable, capacitive fold sensing: https://arxiv.org/html/2307.05370v2
- PNNL millimetre-wave imaging: https://www.pnnl.gov/millimeter-wave
