# Literature database: hidden-state estimation of folded cloth

Compiled 3 Dec 2026 from the research notes of the "new directions" investigation and the earlier project notes. It is
a deduplicated bibliography: each paper appears once, under one ID, even if several notes cite it under different
names. Nothing here was looked up again; every title, author list, identifier and number is copied from the notes.
Where a note did not record something, the entry says so ("authors not recorded", "venue unconfirmed").

**Sibling files in this package.** MASTER_RESEARCH_REPORT.md (the narrative report), POTENTIAL_SOLUTIONS.md (solution
directions D1–D11), MATHEMATICAL_ANALYSIS.md (derivations and limits), EXPERIMENTAL_ROADMAP.md (ordered tests),
RESEARCH_LANDSCAPE.md (field map), RESEARCH_INDEX.md (entry point), RESEARCH_EVIDENCE.md (claim-to-evidence ledger;
claim IDs there cite the source IDs used here).

## How to read an entry

**Status of the publication.** PEER-REVIEWED = a peer-reviewed venue is recorded in a note. PREPRINT = arXiv (or
similar) with no venue recorded. "venue unconfirmed" = a note names a venue from memory, from a search snippet or from
an arXiv comment, without confirming it. Venues such as "CoRL 2026 per arXiv comment" are recorded as given.

**Verification status** (how the citing note itself read the source):

| Code | Meaning |
|---|---|
| FT | full text read (HTML or PDF), tables quoted |
| PT | relevant sections of the full text read |
| AB | abstract or landing/project page only |
| LS | arXiv listing summary only |
| SN | search snippet only |
| MEM | from memory in an earlier note, not re-checked |
| SEC | cited through another paper, original not opened |
| REPO | code or configuration files read |
| VER | identifier and/or claim checked in `research_notes/verification.md` (verdict given) |

**Note keys** (which note cites the entry). New-directions folder (`research_notes/Cloth state estimation new
directions/`): BRIEF = 00_project_brief.md; SPINE = SYNTHESIS_SPINE.md; OD = own_diagnostics.md; LRC =
lit_recent_cloth_state.md; LRS2 = lit_recent_sweep_round2.md; PM = physics_mechanics.md; PS2 =
physics_simulators_round2.md; MTS = manipulation_task_state.md; MR2 = manipulation_round2.md; DA =
data_assimilation_model_error.md; DDH = distributional_dynamics_hybrid_filters.md; XD =
cross_domain_deformable_tracking.md; TOP = topology_folding_representations.md; DS = datasets_benchmarks.md; LWM =
learning_world_models.md; INV = prior_ideas_inventory.md. Earlier notes (`research_notes/`): VER = verification.md;
LCO = lit_cloth_occlusion.md; LFT = lit_filtering_theory.md; LGT = lit_generative_and_trackers.md; SOTA =
deep_vrfolding_sota.md; SFT = deep_sft_isometry.md; DRR = DEEP_RESEARCH_REPORT.md.

**Entry layout.** The most decision-relevant papers have a full block. All others are one table row with the same
fields: problem and method, findings (numbers exactly as recorded, with the table or section the note gave), limits,
relevance to our problem (hidden, carried, folded cloth estimated by a 48-member EnKF), verification, and citing notes.

**Group index.** 1 Cloth / garment / deformable state estimation · 2 Point tracking and vision (incl. Shape-from-Template)
· 3 Learned dynamics, world models and probabilistic forecasting · 4 Generative priors and generative assimilation ·
5 Physics and simulation · 6 Textile mechanics · 7 Robotics manipulation and tactile sensing · 8 Estimation theory and
data assimilation · 9 Observability · 10 Computational origami and topology · 11 Medical / surgical, human mesh recovery
and clothed humans · 12 Datasets and benchmarks · 13 Entries where notes disagree · 14 Sources searched but not
accessible · 15 Named in a brief but never opened.

---

## 1. Cloth, garment and deformable-object state estimation

### CS-01 GarmentTracking: Category-Level Garment Pose Tracking (introduces the VR-Folding dataset)
- **Authors / year / venue:** Xue et al.; 2023; CVPR 2023 (PEER-REVIEWED). arXiv 2303.13913 (v2, 15 Apr 2025);
  CVPR open-access PDF; code github.com/xiaoxiaoxh/GarmentTracking (README: data on Hugging Face `robotflow/vr-folding`;
  T-shirt checkpoint on Google Drive).
- **Problem:** category-level garment pose tracking: full geometry including occluded parts, with dense
  correspondence (NOCS coordinates), from point-cloud sequences.
- **Method:** NOCS predictor (sparse ResUNet3D + one-layer self/cross attention, previous-frame NOCS as positional
  embedding, 64-bin classification per axis), PC refiner and mesh refiner (global scale + offset only), then a warp
  field (features scattered into a 32³ canonical volume, 3-D UNet, implicit MLP). Hidden vertices come only from the
  warp field; "no explicit layer reasoning, no physics, no uncertainty" (SOTA §1.2). Two frames per step.
- **Findings:** Shirt folding A3cm 29.8%, A5cm 85.8%, Dcorr 3.88 cm, Chamfer 1.16 cm (GT init); Pert. init
  29.0/85.9/3.88/1.18; GarmentNets init Dcorr 4.04, A3cm 25.4% (Tab. 3); Top 37.9/85.9/3.75; Pants 3.26; Skirt 4.61
  (Tab. 1). Without PC refiner Shirt Dcorr 7.76, A3cm 4.1% (Tab. 2). 15 FPS; 150 epochs, 1–3 days on one RTX 3090.
  Dataset facts are under DB-01.
- **Limitations:** Dcorr averages all surface points (visible + hidden); input is the union of 4 coloured views;
  front/back and left/right symmetry flips; error accumulation over long sequences; retrains on depth only for the
  real demo (Supp. C.3).
- **Relevance:** the dataset's own baseline; per-frame completion could be a non-accumulating pseudo-observation (LCO
  rank 2); its all-vertex Dcorr 0.95 spacings implies hidden-only error worse than ours (SOTA §6.2b).
- **Verification:** FT (SOTA, LCO, LRC); numbers CONFIRMED exactly in VER §2.
- **Cited in:** BRIEF, LRC, LRS2, PS2, DS, SOTA, LCO, LGT, SFT, VER, DRR, INV.
- **Note disagreement:** the assignment that produced LRC named VR-Folding's paper as "Unifying Correspondence, Pose
  and NeRF…"; LRC corrected this to GarmentTracking and did not verify the other title.

### CS-02 Reconstruction of Manipulated Garment with Guided Deformation Prior ("Guided Deformation Prior", Li et al.)
- **Authors / year / venue:** Li, Dumery, Deng, Fua; 2024; NeurIPS 2024 (PEER-REVIEWED). arXiv 2405.10934; code link
  github.com/liren2515/GarmentFolding returned 404 on 3 Dec 2026 (SOTA).
- **Problem:** reconstruct manipulated garments from a single-frame partial point cloud, no template, no first-frame
  initialisation.
- **Method:** Implicit Sewing Patterns (front + back 2-D panels); a UV mapper predicts per observed point a front/back
  panel probability and (u, v) as 128-bin classification; ISP latent fitted once per sequence at the least-occluded
  frame; a diffusion prior over UV position maps in-paints unseen pixels with manifold guidance; an optional term pulls
  unobserved pixels toward the previous frame (Eq. 14).
- **Findings:** Shirt folding A3cm 84.7%, A5cm 97.9%, Dcorr 2.36 cm, Chamfer 0.77 cm; Flattening Dcorr 4.19; Pants
  2.69; Top 2.65 (A3 71.2%); Skirt 4.70. Ablation (App. A.4, Top): sparse-UV guidance 3.55 → + panel mask 2.81 → +
  previous frame 2.62 cm (history ~7%, panel/shape term ~21%). Self-intersection 2.2% of faces (GarmentTracking 1.6%).
- **Limitations:** UV mapper is single-frame; self-intersections; scripted data protocol; ISP and diffusion prior are
  trained per category on CLOTH3D (VER); 4 coloured views (VR-Folding garments are two-tone, a free side cue, see
  CS-36 BiFold).
- **Relevance:** best published VR-Folding Dcorr; its per-pixel canonical (panel, u, v) labelling is SPINE C.2 / D2b
  and DRR rank 5.
- **Verification:** FT incl. NeurIPS appendix (SOTA), PT (SFT), CONFIRMED exactly in VER §2.
- **Cited in:** BRIEF, SPINE, LCO, LGT (as UV-diffusion prior), SOTA, SFT, VER, DRR, INV.
- **Note disagreement:** text vs table 78.0% vs 78.8% for Shirt A5 flattening (LCO); its table quotes GarmentTracking
  Top-flattening numbers (54.6/82.8/6.59) that differ from the GarmentTracking paper (36.5/69.0/9.41) (SOTA).

### CS-03 GaPT-DAR: Category-level Garments Pose Tracking via Integrated 2D Deformation and 3D Reconstruction
- **Authors / year / venue:** Zhang et al.; 2025; CVPR 2025 (PEER-REVIEWED); no arXiv; CVPR open-access PDF.
- **Problem / method:** same inputs and protocol as GarmentTracking; learned projection plane, thin-plate-spline warp
  in 2-D, per-point depth regression back to 3-D.
- **Findings:** Shirt folding A3cm 32.3%, A5cm 89.3%, Dcorr 3.85 cm, Chamfer 1.03, Dnocs 0.044; Top 3.59, Pants 3.15,
  Skirt 4.55; its own GarmentTracking re-run 3.88 / 3.26 / 3.75 / 4.61. "≈1% tie" with GarmentTracking.
- **Limitations:** "under severe self-occlusion ... degraded performance"; code not found.
- **Relevance:** SOTA reference point only.
- **Verification:** FT (SOTA); CONFIRMED in VER §2.
- **Cited in:** BRIEF (covered list), SOTA, SFT, VER, DRR, INV.

### CS-04 GarmentNets: Category-Level Pose Estimation for Garments via Canonical Space Shape Completion
- **Authors / year / venue:** Chi & Song; 2021; ICCV 2021 (PEER-REVIEWED). arXiv 2104.05177.
- **Problem / method:** single-frame pose of a hanging garment; NOCS classification (64 bins), canonical-space
  winding-number completion, implicit warp field.
- **Findings:** completion in canonical space beats task space (Dn Shirt 4.94 vs 43.43 cm, Tab. 1); own dataset Shirt
  Dc 1.63, Dn 4.94 cm. On VR-Folding Shirt folding: Dcorr 6.40 cm, A3 0.8%, A5 21.5%. In UniClothDiff's comparison
  T-shirt MSE 18.6 (×10⁻¹); ClothCode comparison MDE 2.87 cm.
- **Limitations:** confuses front and back sides; not a folding dataset.
- **Relevance:** classification keeps left/right ambiguity bimodal (an idea for our per-pixel map).
- **Verification:** FT (SOTA), AB (LCO); id resolves (VER §2).
- **Cited in:** BRIEF, LRC, SOTA, LCO, LGT, SFT, VER, DRR, INV.

### CS-05 ClothCast: Generative Cloth World Modeling under Partial Observability
- **Authors / year / venue:** Hu, Song, Zhou, Kushwaha, Chandirasekar, Zhu-Tian (LRC, LWM) / Zhu-Tian Chen (LRS2);
  Univ. Minnesota; 22 Nov 2026; PREPRINT (arXiv 2611.29369 v1).
- **Problem:** forecast full cloth geometry, including hidden layers, from one RGB-D frame, camera pose, robot model and
  planned gripper trajectories; no mesh, no material parameters.
- **Method:** Stage 1 predicts a layered depth image (surface depth, a "gap" tile with depth offsets for up to 3 hidden
  layers, i.e. up to 4 surfaces, plus a visible mask), scale-aligned to depth by least squares. Stage 2: each point
  moves with a rigid prior from the gripper(s) (Eq. 1; arms blended by distance, λ = 0.05 m; 1/2 each when neither
  holds) plus a residual from a video-diffusion point-flow model in 21-frame (2 s, 10 Hz) windows chained from
  predicted points; hand-designed settling after release; points beyond layer 4 move with the prior alone.
- **Findings:** visible-surface Chamfer 14.0 mm (coverage 0.89) vs Flex-π 35.6 vs DepthWorld 61.1 (Tab. 2, 492 test
  episodes); by horizon 1/2/3/4 s/last frame: 8.2/14.9/17.3/16.7/16.2. Occluded geometry (Tab. 4): full Chamfer 16.4
  (surface only) vs 13.4 (all layers); occluded GT → nearest predicted 14.2 vs 9.4; hidden-layer points → nearest GT
  15.2; paired gain 3.0 mm (95% CI 2.9–3.1); cloth hidden at t0 9.1 vs 14.3. Ablation (Tab. 5, 50 episodes): full
  14.5 mm (coverage 0.90) vs rigid prior only + post-processing 21.2 (0.81), rigid prior raw 24.8; residual cuts error
  at 2 s from 31.1 to 15.7 mm; removing settling raises last-frame error 15.8 → 20.8. Real robot (Tab. S8): 35.3 vs
  44.9 mm (prior only), paired diff 10.2 mm (95% 7.3–13.3), coverage 0.66, measured against sensor depth. Cloth PSNR
  20.93 vs Cosmos-Predict2.5 17.21 vs V-JEPA 2-AC 17.11 (Tab. 3; ClothCast gets the arm silhouette, baselines do not).
  4 layers leave 13% of labelled layer pixels at t0 unrepresented (87% covered). 20% of hidden-layer points come to
  the front; 17% of cloth hidden at t0 becomes visible.
- **Limitations (stated):** "Carries have the highest error for every item"; hidden-layer points "do not reliably
  appear where hidden cloth is revealed"; "points drift along the surface over long horizons"; single diffusion sample,
  no uncertainty or calibration; minutes per episode; no persistent belief (a forecaster, not a filter); "preliminary
  benchmark"; no GNN or particle-dynamics baseline. All metrics are nearest-point (Chamfer), blind to in-plane drift
  (LRS2). Release URL for ClothCastBench not found anywhere in the HTML.
- **Relevance:** closest prior art (SPINE B); gripper-rigid prior + learned residual is a candidate ensemble member
  (D1); layer-indexed hidden state is not novel; its rigid prior is assumed by construction, not measured (LRS2).
- **Verification:** FT (LRS2, LWM; LWM did not read the last 13.5k characters, appendix S6–S9), PT (SFT, SOTA), AB
  (LCO); id resolves (VER §2).
- **Cited in:** SPINE, LRC, LRS2, LWM, DS, PS2 (indirectly), SOTA, LCO, SFT, VER, INV.
- **Dataset:** ClothCastBench, see DB-02.

### CS-06 ClothCode
- **Authors / year / venue:** Ru, Zhuang, Fan, He, Audonnet, Aragon-Camarasa (LRC; TOP: "Ru et al."); Univ. Glasgow;
  v1 9 Oct 2026; PREPRINT, cs.RO, no venue. arXiv 2610.14200; anonymous page anonymous.4open.science/r/ClothCode-DE32
  (results, videos, dataset; code release not stated). Full title not recorded in the notes.
- **Problem / method:** fixed-index mesh (~6,000 vertices), 128 material-aligned FPS patches, each tokenised by
  2-level residual VQ (512 codes, 64-D latent); a masked generative transformer predicts all tokens from a partial
  point cloud with 4 confidence-guided iterations; a second masked transformer does dynamics (3 context frames + end
  effector trajectory → 10 future frames); CEM-MPC. Own Isaac Sim data: 16,800 action instances, 134,400 trajectories;
  occlusion simulated by rendering gripper/forearm, depth noise σ = 3 mm, 10–20% dropout.
- **Findings:** state estimation Tab. II (ID, MDE cm): fabric 0.890 / T-shirt 1.211 / sweater 1.452 vs UniClothDiff
  1.384 / 1.973 / 1.665; action-OOD 1.104/1.173/1.902 vs 1.624/1.956/1.913; claims 26.6% average reduction; T-shirt
  MDE/EMD/Chamfer ID 1.211/0.966/1.518. Dynamics Tab. I (ID, cm): 0.730/0.674/0.653 vs 1.172/1.014/0.979; T-shirt
  Oracle 0.725 vs Free (autoregressive) 1.654 cm. Ablation Tab. IV (T-shirt MDE dyn/state): RVQ + masked iterative
  0.674/1.211; discrete one-shot 1.300/1.996; continuous patch + diffusion 1.014/2.105. 16.7 ms vs 556.2 ms per
  window. Real Baxter MPC 78.9% vs 56.7% (Tab. III). vs GarmentNets 2.87 cm (LGT).
- **Limitations:** no occluded/visible breakdown in any table; fold preservation only qualitative (Fig. 4); no
  limitations section; only token-confidence uncertainty; no VR-Folding results.
- **Relevance:** most direct new T-shirt state-estimation competitor; free rollout more than doubles error (same drift
  issue as ours); numbers not comparable with our hidden-only error.
- **Verification:** FT (LRC, LRS2), V (LGT), AB (TOP).
- **Cited in:** SPINE, LRC, LRS2, TOP, LCO, LGT, SOTA, INV.
- **Note disagreement:** LCO reports free rollout "1.822 vs 0.730 cm" (garment not stated) while LRS2 reports
  T-shirt "0.725 Oracle vs 1.654 Free"; the T-shirt dynamics value is 0.674 in Tab. I/IV (LRC, LRS2) but 0.725 as the
  Table I "Oracle" value (LRS2). The 26.6% claim does not match the fabric pair 0.890 vs 1.384 (≈36%) (INV
  contradiction 44).

### CS-07 UniClothDiff / Diffusion Dynamics Models with Generative State Estimation for Cloth Manipulation (DPM + DDM)
- **Authors / year / venue:** Tian, Li, Ai, Yuan, Huang, Su (UCSD / Hillbot); Mar 2025; PREPRINT (HTML v1 names no
  venue). arXiv 2503.11999.
- **Problem / method:** conditional DDPM (ViT, cross-attention to point-cloud patch tokens) outputs full mesh vertices
  from template + single-view partial cloud (DPM); diffusion dynamics over 3 past states + action → 5 future frames
  (DDM); SAPIEN projective-dynamics data; 4 H100s.
- **Findings:** Table I (×10⁻¹) T-shirt sim: DPM MSE 2.76±0.19, CD 3.22±0.41, EMD 1.95±0.56; TRTM MSE 6.30±0.45, CD
  5.15±0.96; GarmentNets MSE 18.6±1.35; MEDOR 21.0; Transformer 9.12. Real T-shirt CD 2.17±0.28 (TRTM 3.18), EMD
  1.88±0.61; real T-shirt task success DDM+DPM 8/10. Dynamics MSE with GT input 0.35e-3 vs 3.22e-3 for a deterministic
  transformer (~10×); with perceived input ~2× (LGT).
- **Limitations:** hidden parts from the learned prior only ("imagines"); perception uses no history; no uncertainty;
  no code linked.
- **Relevance:** closest analogue of "generative state estimation + generative dynamics" for a T-shirt; hints that
  deterministic one-step models lose multimodality (open-loop only).
- **Verification:** FT (LRC, LCO), V (LGT, SOTA); id resolves (VER §2, as "DDM/generative state estimation").
- **Cited in:** SPINE, LRC, LRS2 (as baseline), LCO (A10), LGT (A1), SOTA, INV.
- **Note disagreement:** dataset size 200K in the introduction vs 500K in Sec. IV-C (LRC); LGT says "about 500K".

### CS-08 ClothAtlas
- **Authors / year / venue:** Lundell et al.; Oct 2026; PREPRINT. arXiv 2610.16293 (v1); project page
  clothatlas.github.io; separate note `research_notes/clothatlas_2610.16293.md`.
- **Problem / method:** joint garment identity and configuration from 1 depth camera; graph-conditioned flow matching
  samples configurations for each of 221 canonical meshes (30 Euler steps, S = 4); candidates ranked by fit and
  accumulated over frames; 1,800 DexGarmentLab episodes.
- **Findings:** occluded Chamfer 12.0 mm median; vertex p90 25.6 vs 36.1 mm (main evaluation, Fig. 4 text) and 24.8
  vs 35.5 mm (Table I, clean condition); garment ID 15/22 vs 8/22; grasp error 15.4 → 6.4 cm, occluded grasp targets
  17.0 → 8.3 cm. States that once a point is occluded "nothing in the observation determines where it went" (LRC,
  snippet).
- **Limitations:** per-frame, not a temporal filter; "not actionable now" (no code, INV G7).
- **Relevance:** clearest evidence that sample-then-rank beats deterministic estimation under self-occlusion; supports
  generative member seeding (DRR rank 7).
- **Verification:** CONFIRMED in VER §2 (both p90 pairs correct, different protocols); V (LGT, SOTA), AB (LCO), SN
  (LRC).
- **Cited in:** BRIEF, SPINE, LRC, LCO, LGT, SOTA, SFT, VER, DRR, INV.

### CS-09 DefO-Flow: Monocular 4D Garment Reconstruction with Shape and Deformation Flows
- **Authors / year / venue:** You, Welschinger, Li, Stella, Heinimann, Fua (EPFL / SUSTech); 2 Dec 2026; PREPRINT.
  arXiv 2612.03960 v1.
- **Problem / method:** worn garments on a body from monocular video; TRELLIS.2-based shape flow to a canonical A-pose
  mesh; image U-Net predicts per-pixel canonical coordinates and depth → partial displacement constraints (Eq. 6); a
  mesh U-Net flow propagates them to unobserved regions (Eq. 7), conditioned on the posed body; inference guidance
  (Eqs. 8–10) with image, geometric (penetration, over-stretch, two-piece layer-order term, η = 1.5 mm, Table E) and
  temporal terms; frames solved independently.
- **Findings:** Table 1 CD mm / NC: T-shirt 7.71/0.881, trousers 7.98/0.891; 35 s/frame. Table 2 ablation (CD mm,
  without guidance): full 10.39, without posed body 15.68, without partial displacement 14.44, direct regression 12.20,
  direct per-frame generation 22.97. DefO-Garment: 7,708 assets, 915 AMASS clips, 4,522 sequences, 8,154 pairs, ~9.6M
  frames, split 4,165/200/157.
- **Limitations:** occluded-region error only graphically (Fig. 8(b)), no numbers; no recursive state; no physical
  properties (Sec. G); no code statement.
- **Relevance:** closest published layer-order machinery (body/garment), to cite as prior art for our non-crossing
  constraint.
- **Verification:** FT (LRC, LRS2).
- **Cited in:** SPINE, LRC, LRS2.

### CS-10 Cloth-Splatting
- **Authors / year / venue:** Longhini et al.; CoRL 2024 (PEER-REVIEWED, per footer). arXiv 2501.01715; project
  kth-rpl.github.io/cloth-splatting.
- **Problem / method:** prediction–update loop: action-conditioned GNN mesh forecast corrected by gradient-based RGB
  rendering loss through mesh-attached 3DGS; multi-view RGB.
- **Findings:** synthetic 75 scenes (Table 1): mean 3-D MTE 3.28 mm vs MD-Splatting 3.64, GNN only 13.85; shorts 4.93,
  towel 1.70, T-shirt 3.16. View ablation (Table 2, shorts): 1 view 16.53, 2 views 9.54, 3 views 9.00, 4 views 8.92 mm.
  MPC half-fold final MSE ×10⁻³ (Table 3): towel fixed 2.2 / MPC-OL 1.8 / MPC-CS 0.6 / oracle 0.4; T-shirt 2.4 / 7.3 /
  1.2 / 0.8.
- **Limitations:** not real-time; needs a calibrated multi-camera setup; single estimate, no hypotheses; photometric
  update reaches only the top layer.
- **Relevance:** architecture closest to ours (Bayesian-filter framing); evidence that a better state estimate improves
  MPC folding; second view gives most of the multi-view gain.
- **Verification:** FT (MR2), AB (LRC, LCO).
- **Cited in:** LRC, MR2, MTS (gap list), LCO, INV.

### CS-11 to CS-49: further cloth and deformable state-estimation papers

| ID | Title · authors · year | Venue / status · identifier | Problem and method | Findings as recorded | Limitations | Relevance | Verification | Cited in |
|---|---|---|---|---|---|---|---|---|
| CS-11 | MEDOR · Huang, Lin & Held · 2022 | PEER-REVIEWED but venue disputed (see §13): CoRL 2022 (LCO) vs RSS 2022 (MR2, SFT) · arXiv 2206.02881 | full mesh from one depth image, test-time self-supervised refinement, then mesh-based dynamics for planning | Table I normalised improvement: GarmentNets 0.320, visible-only VCD 0.391, full MEDOR 0.651, GT mesh + learned dynamics 0.800, GT mesh + GT dynamics 0.870; visible-only reward 0.462 (−29%); VCD rollout error 64.2% higher on partial mesh. UniClothDiff Tab. I: MEDOR MSE 21.0. Found PointNet++ struggles to tell whether a fold is above or below (LRC) | GarmentNets "not robust enough"; single view | step from visible-only to full estimated state matters for planning (MR2 Q3) | FT (MR2), AB (LCO, LGT), PT (SFT), SN (LRC); id resolves (VER §2) | LRC, MR2, LCO, LGT, SFT, VER, SPINE |
| CS-12 | TRTM · Wang, Li, Zamora & Coros · 2024 | ICRA 2024 (PEER-REVIEWED) · arXiv 2308.04670; code github.com/ligengen/TRTM | template GNN reconstructs crumpled cloth mesh from top-view depth; outputs vertex positions and visibility; >120K sim images | baseline in UniClothDiff: T-shirt MSE 6.30 vs DPM 2.76 (×10⁻¹); real CD 3.18 | single view, single frame | per-frame pseudo-observation candidate | AB (LCO, secondary source) | LCO, LRC |
| CS-13 | CloSE: A Geometric Shape-Agnostic Cloth State Representation · Kamat, Borràs, Torras · 2025 | accepted at ICRA 2026 per arXiv comments (venue unconfirmed in text) · arXiv 2504.05033 (v1 7 Apr 2025, v3 29 May 2026); close-representation.github.io | dGLI disk from topological (Gauss linking) indices on border segments → corner angles + 2 fold-line endpoints | Table I fold-curve RMSE/Fréchet (mean/var): VR-Folding first folds T-shirts 0.13/0.07, 0.21/0.08; second folds T-shirts 0.20/0.10, 0.29/0.12; Clothilde 0.05/0.03, 0.09/0.05; Napkin 0.07/0.02, 0.11/0.04; failures 4% (first) / 10% (second folds). VR-Folding 5,336 samples (3,083 first, 2,253 second) | units not confirmed (probably normalised); needs flat-state border; no hidden parts; multi-fold preliminary | coarse task-level fold descriptor (D5); warns ~10% of VR-Folding second folds are "improper" | FT (LRS2, TOP), V-text (LCO) | LRS2, TOP, LCO, SOTA, INV |
| CS-14 | Enabling Robust Cloth Manipulation via Inference-Time Simulator-in-the-Loop Refinement · Liu, Li, …, Shi · 2026 | PREPRINT · arXiv 2606.24552 (v1 23 Jun, v2 24 Sep 2026) | real-to-sim module (synthetic FLASH data, learnable canonical tokens) maps one RGB image to a sim-ready cloth state; prior-guided MPPI over sparse-mesh rollouts | Table 2: long-sleeve per-vertex MSE 24.23 mm² vs DPM 45.74, DeFM 43.52 (~4.9 vs 6.8 mm RMS); towel 2.33 mm² (DPM 7.17 tentative). Table 3 real towel: single-arm full 9/10, DPM estimator 6/10, Isaac Sim backend 5/10, no MPPI 3/10; dual-arm 8/10, 3/10, 4/10, 1/10. Table 4: long-sleeve 8/10, shorts 7/10, reverse towel 8/10, mid-fold disturbance 8/10. App. C.3: sim keypoint error 42.2 cm at grasp → 0.8 ± 0.1 cm in 22–31 steps (18/20 seeds). Open-loop FLASH replay 13.6 mm median vs 5.2 mm floor | flat, mostly visible states | success sensitive at few-mm RMS scale for 2 cm criteria; ladder linking state error to success | AB (LRC, PM), FT (MR2), SN (MTS, later confirmed by MR2) | LRC, PM, MTS, MR2, SOTA |
| CS-15 | CloDS · Zhan, Li et al. (Renmin Univ.) · 2026 | PREPRINT (page refers to ICLR Code of Ethics; acceptance not confirmed) · arXiv 2602.01844 v3; code github.com/whynot-zyl/CloDS | mesh-attached "Spatial Mapping Gaussian Splatting" from multiview video; dual-position opacity modulation for self-occlusion; MeshGraphNet trained on recovered meshes | Table 2 node RMSE viewed/unviewed interp.: CloDS 0.1321/0.1399; mesh-supervised MGN 0.1286/0.1358 | needs multiview; no occluded-region metric | identifies physics from video; not our single-camera setting | FT (LRC) | LRC |
| CS-16 | Spatio-Temporal Garment Reconstruction Using Diffusion Mapping via Pattern Coordinates · You, Li, Dumery, Cao, Li, Fua · 2026 | PREPRINT · arXiv 2602.24043 (v1 27 Feb, v2 25 Aug 2026) | UV/sewing-pattern diffusion prior with spatio-temporal test-time guidance; projection constraints keep visible geometry, "coherent completion in occluded areas over time" | no numbers recorded | worn garments; single-layer (multi-layer a limitation per snippet) | test-time guidance for occluded regions | AB (LRC), V partial (SOTA) | LRC, SOTA |
| CS-17 | Robustness without Wrinkles · authors not recorded · 2026 | PREPRINT · arXiv 2606.14188 | spline fitted to visible boundary, extended into occluded part using known cloth length | none | not verified beyond snippet | — | SN (LRC) | LRC |
| CS-18 | Tracking Deformable Objects with Point Clouds · Schulman, Lee, Ho & Abbeel · 2013 | ICRA 2013 (PEER-REVIEWED) · rll.berkeley.edu/tracking/paper.pdf; doi 10.1109/ICRA.2013.6630714 (LFT) | EM over a physics simulation; per-node visibility by ray-casting or depth ≥ 3 cm in front; occluded nodes get zero responsibility; infinite energy for disallowed states | 2–3 cm mean error on human towel folding; deviations only "when one region of the cloth occluded another region in the single-camera mode"; rope failures were wrong over/under crossings | visibility + physics alone does not solve layer ambiguity | documents our failure mode in 2013 | V-text (LCO), MEM (SFT) | BRIEF (covered list), LCO, LFT, SFT, DRR |
| CS-19 | CDCPD: Occlusion-robust Deformable Object Tracking without Physics Simulation · Chi & Berenson · 2019 | IROS 2019 (PEER-REVIEWED) · arXiv 2101.00733; doi 10.1109/IROS40897.2019.8967827 (LFT, "id unverified") | CPD + LLE regularisation + visibility prior + stretching constraints | — | structure regulariser, cannot separate layers | none beyond what we have | AB (LCO), V partial (SFT); id resolves (VER) | BRIEF, LCO, LFT, SFT, VER |
| CS-20 | CDCPD2: Tracking Partially-Occluded Deformable Objects while Enforcing Geometric Constraints · Wang, McConachie & Berenson · 2021 | ICRA 2021 (PEER-REVIEWED) · arXiv 2011.00627 | adds motion model, convex non-penetration constraints and gripper constraints; eq. 23 non-crossing (side-memory) constraint with s ≈ thickness, candidate pairs within s_check (eqs. 19–22) | rope free end keeps length under occlusion; cloth on cylinder does not penetrate; cloth runtime 193 ms/frame; cloth results qualitative/plots | one estimate, not per member | basis of our non-crossing constraint (go-check passed, D3) | V-text (LCO), V partial (SFT); eq. 23 CONFIRMED (VER §2) | BRIEF, LCO, SFT, VER, DRR, INV |
| CS-21 | TrackDLO · Xiang, Dinkel et al. · 2023 | RA-L 2023 (PEER-REVIEWED) · preprint jingyi-xiang.github.io/assets/pdf/trackdlo.pdf; code github.com/RMDLO/trackdlo | occluded-node velocities by motion coherence from visible nodes; geodesic kernels for self-crossing ropes | — | does not decide crossing order | drift-free kinematic prior for long-hidden particles (LCO rank 4) | AB (LCO) | BRIEF, LCO, DS |
| CS-22 | GLTP and MultiDLO · Xiang, Dinkel et al. | venue unconfirmed · arXiv 2310.13245 | CPD + LLE topology preservation; geodesic distance keeps entangled ropes distinct | — | family (b) structure regulariser | nothing new for us | AB (LCO) | LCO |
| CS-23 | Structure Preserved Registration (SPR) · Tang & Tomizuka | IJRR 2018/2019 (as cited) · no id recorded | CPD with LLE and global coherence | — | family (b) | none | SEC via CDCPD2 refs (LCO), MEM (SFT); not opened | LCO, SFT |
| CS-24 | UPETrack · authors not recorded · 2025 | PREPRINT · arXiv 2512.09283 | unidirectional position estimation for occluded rope nodes, no physics | — | ropes have no layers | none | AB title/snippet (LCO) | LCO |
| CS-25 | UniStateDLO (and predecessor by Lv et al.) · authors not recorded / Lv et al. · 2025 / 2022 | PREPRINT · arXiv 2512.17764; predecessor arXiv 2210.01433 | diffusion-based rope state estimation from partial clouds, self-occlusion and self-intersection, sim-to-real zero shot | — | crossing representation unknown | rope analogue of generative per-frame estimation | AB (LCO) | LCO |
| CS-26 | DeformGS (MD-Splatting) · Duisterhof et al. · 2023/24 | venue unconfirmed · arXiv 2312.00583 | 4-D Gaussian deformation field with isometry and momentum regularisers, multiview, shadows | 3.3 mm median tracking error on 1.5 × 1.5 m textured cloth; MD-Splatting 3.64 mm in Cloth-Splatting Table 1 | multiview, texture, offline | none for hidden layers | AB (LCO) | LCO, MR2 |
| CS-27 | DLO-Splatting · authors not recorded · 2025 | PREPRINT · arXiv 2505.08644 | predict–update scheme like Cloth-Splatting for ropes | — | — | — | AB mention (LCO) | LCO |
| CS-28 | Self-supervised Cloth Reconstruction via Action-conditioned Cloth Tracking · Huang, Lin & Held · 2023 | ICRA 2023 (PEER-REVIEWED) · arXiv 2302.09502 | action-conditioned model-based tracker produces pseudo-labels to fine-tune a mesh reconstructor in the real world | — | — | dual of our setup; useful for real data | AB (LCO) | LCO |
| CS-29 | Beyond Static Perception: temporal VLMs for cloth folding state · authors not recorded · 2025 | PREPRINT · arXiv 2505.07600 | temporal context resolves fold-state ambiguity; extracts discrete actions from VR-Folding | — | not an estimator we can use | evidence that layer decisions live in history | AB (LCO), V grep (SOTA) | LCO, SOTA |
| CS-30 | GarmentPile · Wu et al. · 2025 | PREPRINT · arXiv 2503.09243 | point-level affordance for retrieving one garment from piles | — | no hidden-layer estimation | none | AB (LCO) | LCO, SOTA |
| CS-31 | UniGarmentManip · Wu et al. · 2024 | CVPR 2024 (PEER-REVIEWED) · arXiv 2405.06903 | self-supervised dense point-level correspondence between garments of a category | as "UGM" in GarmentLab: sim folding 61.5/62.1/59.8; real T-shirt 10/15 (see RM-11) | visible points only | identity check on tracker claims | AB (LCO); id resolves (VER) | LCO, SOTA, SFT, VER, MR2 |
| CS-32 | RaggeDi · Ye et al. · 2024 | PREPRINT · arXiv 2409.11831 | diffusion model outputs per-pixel displacement map for flat-ish rags | — | not fold/layer aware | low | SN (LGT), A (SFT); id resolves (VER) | LGT, SOTA, SFT, VER |
| CS-33 | Semantic State Estimation in Cloth Manipulation Tasks · authors not recorded | venue unconfirmed · arXiv 2203.11647 | cloth state as discrete semantic labels; notes persistent homology for deformables | — | not opened | task-level state precedent | SN (MTS, TOP), A (SFT) | MTS, TOP, SFT |
| CS-34 | Differentiable cloth parameter identification and state estimation (DiffCP) · Zheng et al. | venue unconfirmed · arXiv 2311.05141 | fits a differentiable simulator with anisotropic elasto-plastic model to RGB-D; real-to-sim-to-real | numbers not extracted; "improved pose-estimation accuracy" | no occlusion treatment found (SFT) | improves physics prior, not layer state | AB (PM, LCO, SFT) | PM, LCO, SFT, SOTA |
| CS-35 | Hu et al. "CČC" EKF cloth tracker · Hu et al. · 2026 | IJRR 2026 (as given in BRIEF) · no id recorded | EKF with corner "grippers"; CČC graph; small hidden process noise | project reproduction: DOT 0.247 (300 frames), mean 0.297 full length; VR 2.164 / 2.101 (kNN) (INV §5.1) | — | the project's reference filter on DOT | MEM / earlier notes only; not in new-directions notes beyond BRIEF and INV | BRIEF, INV |
| CS-36 | BiFold: bimanual folding with language · Barbany, Colomé & Torras · 2025 | PREPRINT · arXiv 2501.16458 | uses ~4k VR-Folding folding demos → ~7k language-segmented actions | "All garments in VR-Folding have a green pattern for the exterior of the mesh and an orange color for the interior"; filters unstable sims by edge-length z-score (e.g. 00156_Top_000013) | — | two-tone texture gives published VR-Folding methods a free side cue; broken clips exist | V (SOTA); CONFIRMED (VER §2) | BRIEF, SOTA, VER, DRR |
| CS-37 | Learning a General Model: Folding Clothing with Topological Dynamics · Liu, Han, Gu, Wang · 2025 | PREPRINT · arXiv 2504.20720v1 | heterogeneous graph (region vertices, crease endpoints, sleeve nodes); Mask2Former segments "no / one-layer / two-layer occlusion"; CoTracker3 tracks visible nodes; two GNNs | qualitative only; jackets; 280 labelled images | no explicit layer order | only garment paper observing per-pixel layer count (LCO rank 3) | FT (TOP), V-text (LCO) | TOP, LCO, SOTA |
| CS-38 | Seam-to-Graph · authors not recorded · 2026 | PREPRINT · arXiv 2606.15171 | — | no numeric sim-vs-real comparison; real GT is a pseudo-reference (multi-frame mean) | — | — | FT-level mention (DS) | DS, SOTA |
| CS-39 | White, Crane & Forsyth, capturing occluded cloth · 2007 | SIGGRAPH 2007 (PEER-REVIEWED) · no id recorded | colour-coded triangle prints; strain gating of identities; history-based hole filling | — | — | strain/geodesic identity gate (INV F19) | V (SFT); prior notes (DS) | SFT, DS, INV |
| CS-40 | Bradley et al., markerless garment capture · 2008 | SIGGRAPH 2008 · no id recorded | multiview; holes filled by smoothing | — | — | — | MEM (SFT) | SFT |
| CS-41 | VCD: Visible Connectivity Dynamics · Lin, Wang, Huang & Held · 2021 | CoRL 2021 (PEER-REVIEWED) · arXiv 2105.10389 | dynamics on visible points only; edge model infers which visible points are connected along the mesh | MEDOR: visible-only mesh (VCD) 0.391 | sidesteps hidden particles | its connectivity classifier is the visible-point version of the layer problem | AB (LCO), FT via MEDOR (MR2) | LCO, MR2 |
| CS-42 | Dynamic 3D Gaussian Tracking for Graph-Based Neural Dynamics (GBND) · Zhang, Zhang & Li · 2024 | venue unconfirmed · arXiv 2410.18912 | dense multiview Gaussian tracking → particle trajectories for GNN dynamics | GBND cloth MDE 0.077 ± 0.033 m in PGND Table I | occlusion not mentioned | — | AB (LCO); not opened (LWM) | LCO, LWM |
| CS-43 | Lattice-based shape tracking · authors not recorded | venue unconfirmed · arXiv 2209.01832 | — | — | "Not relevant to hidden geometry" | none | A (SFT) | SFT |
| CS-44 | TieBot · authors not recorded | venue unconfirmed · arXiv 2407.03245 | cites GarmentTracking; no VR-Folding results | — | — | none | V grep (SOTA) | SOTA |
| CS-45 | CART-MPC · authors not recorded | venue unconfirmed · arXiv 2501.11149 | cites GarmentTracking; no VR-Folding results | — | — | none | V grep (SOTA) | SOTA |
| CS-46 | GraphGarment · authors not recorded | venue unconfirmed · arXiv 2503.05817 | VIVE controller teleop; cites the VR idea | — | — | none | V grep (SOTA) | SOTA |
| CS-47 | ClothPose / GarmentTwin (paper) · Xu et al. · 2023 | ICCV 2023 (PEER-REVIEWED) · no arXiv; project sites.google.com/view/clothpose | real RGB-D manipulation replayed in sim and fitted by optimisation | no accuracy number on page; a search summary quoted ~0.2 cm (could not confirm) | fitted, not measured GT; dataset "Coming soon" | see DB-09 | AB (DS, SOTA) | DS, SOTA |
| CS-48 | Unnamed further VR-Folding citers with no VR-Folding results (articulated-object pose and others) | various · arXiv 2611.30646, 2602.19565 (DICArt), 2506.05719, 2504.11230, 2607.13479, 2504.08353, "Language-4D cross-boosting" (no arXiv), "UniGarment" (no arXiv, appears to be an unarXived GarmentLab variant) | — | no VR-Folding tracking results | — | confirms only three VR-Folding tracking results exist | V grep / A (SOTA) | SOTA |
| CS-49 | AdaFold · authors not recorded · 2024 | RA-L 2024 (PEER-REVIEWED, per header) · arXiv 2403.06210 | splits the cloth mask into upper/bottom layer halves with a fold segment; feedback MPC; two D435s with semantic upper/lower layer labels | Table V MAE of estimated fold IoU (front/back/both): no labels 0.39/0.15/0.21; VLM labels 0.39/0.15/0.23; AdaFold labels 0.09/0.09/0.04 | — | layer labels + a second view sharply reduce fold-state error | FT (MR2), V (TOP) | TOP, MR2 |

---

## 2. Point tracking and vision

### PT-01 TAPNext++
- **Authors / year / venue:** Jung et al.; Apr 2026; PREPRINT (no venue recorded). arXiv 2604.10582.
- **Problem / method:** online point tracker (TAPNext fine-tuned from BootsTAPNext-B); data Kubric-1024 (10K × 1024
  frames), DynHumans (10K × 240), PointOdyssey (131 videos); roll augmentation; occluded in-frame loss weight 0.2; lr
  2e-5; 20K steps per dataset; 8 H100s.
- **Findings:** re-detection AJ_RD PointOdyssey 23.3 vs CoTracker3 21.8 vs Track-On 9.9; RoboTAP 52.4 vs 51.8 vs
  44.4; DAVIS AJ 66.6; 5.23 ms worst-case latency (191 FPS) at 1024 queries on H100; BootsTAPNext-B AJ_RD on
  PointOdyssey only 0.6. No confidence output.
- **Limitations:** no cloth in training; re-detection is weak even at state of the art.
- **Relevance:** our adopted tracker; our measured moved-point re-ID 44% (pattern) / 35% (plain) is consistent with
  the literature (LGT).
- **Verification:** V (LGT); CONFIRMED in VER §2.
- **Cited in:** BRIEF, LGT, VER, DRR, INV.

| ID | Title · authors · year | Venue / status · identifier | Problem and method | Findings as recorded | Limitations | Relevance | Verification | Cited in |
|---|---|---|---|---|---|---|---|---|
| PT-02 | TAPNext · authors not recorded · 2025 | venue unconfirmed · arXiv 2504.05579 | base of TAPNext++ | — | — | — | V via link (LGT); id resolves (VER) | LGT, VER |
| PT-03 | BootsTAP · Doersch et al. · 2024 | venue unconfirmed · arXiv 2402.00847 | teacher–student self-training on unlabelled real video (~15M 24-frame clips) | TAP-Vid-DAVIS 61.3 → 67.4 (+6.1 AJ), Kinetics 57.2 → 62.5 (+5.3) as reported vs previous best; same-architecture ablation (Table 3c) shows self-training adds only +1.2 AJ (DAVIS), ≈+2 AJ (Kinetics) | gain includes added capacity and training length | sets expectations for fine-tuning TAPNext++ on cloth (R3) | V (LGT); **PARTLY — gain attribution wrong** (VER §2, §4.1) | BRIEF, LGT, VER, DRR |
| PT-04 | CoTracker3 · authors not recorded · 2024 | venue unconfirmed · arXiv 2410.11831 | pseudo-labels real video with an ensemble of teachers; online/offline variants; visibility and per-point confidence (confidence [M]) | claims gains with ~1000× less data than BootsTAP; filter VR-mid with CoTracker3 1.119 (+71%), VR start 1.104 (+87%); moved re-ID 30% / 17% (project, INV §5.3) | — | worse than TAPNext++ for us | V (LGT); id resolves (VER) | BRIEF, LGT, VER, INV |
| PT-05 | CoTracker · authors not recorded · 2023 | venue unconfirmed · arXiv 2307.07635 | — | — | — | — | M (LGT); id resolves (VER) | LGT, VER |
| PT-06 | Track-On · authors not recorded · 2025 | venue unconfirmed · arXiv 2501.18487 | online memory-based tracker | AJ_RD PointOdyssey 9.9 (in TAPNext++ table) | poor re-detection | not preferred | V (LGT); id resolves (VER) | LGT, VER |
| PT-07 | Track-On2 · authors not recorded · 2025 | venue unconfirmed · arXiv 2509.19115 | merged single memory, synthetic training only, >30 FPS | claims SOTA on 5 benchmarks; project: filter VR-mid 1.162 (+85%), VR start 0.992 (+71%), moved re-ID 28% / 23% (INV §5.3) | — | not preferred | V (LGT); id resolves (VER) | BRIEF, LGT, VER, INV |
| PT-08 | AnthroTAP · Kim et al. · 2025 | venue unconfirmed · arXiv 2507.06233 | pseudo-GT tracks from SMPL fits on real human video; ray-cast visibility; flow-consistency filtering | ~1 day on 4 GPUs; beats self-training on much larger data (abstract verbatim) | — | template for cloth-render tracker fine-tune with exact visibility labels | V abstract (LGT); CONFIRMED (VER §2) | BRIEF, LGT, VER, DRR |
| PT-09 | TAPIR · authors not recorded · 2023 | venue unconfirmed · arXiv 2306.08637 | per-frame matching + temporal refinement; occlusion and uncertainty logit per point [M] | — | binary-ish confidence, not covariance | cheapest per-point R source | V via link / M (LGT); id resolves (VER) | LGT, VER |
| PT-10 | GenPT · authors not recorded · 2025 | venue unconfirmed · arXiv 2510.20951 | generative flow-matching point tracker, multimodal trajectories | claims SOTA on occluded points (no numbers read) | probably too slow per frame (unverified) | multimodal observation model / per-point spread | AB (LGT) | LGT |
| PT-11 | SynthVerse · authors not recorded · 2026 | venue unconfirmed · arXiv 2602.04441 | synthetic tracking set incl. ~6K deformable sequences [S] | claims generalisation gains, no numbers read | — | mixing set for a cloth fine-tune | AB / S (LGT); id resolves (VER) | LGT, VER |
| PT-12 | LocoTrack · authors not recorded · 2024 | venue unconfirmed · arXiv 2407.15420 | 4-D local correlation, fast offline | — | — | — | M (LGT); id resolves (VER) | LGT, VER |
| PT-13 | TAP-Vid · authors not recorded · 2022 | venue unconfirmed · arXiv 2211.03726 | point-tracking benchmark | — | — | — | V via link (LGT); id resolves (VER) | LGT, VER |
| PT-14 | Kubric · authors not recorded · 2022 | venue unconfirmed · arXiv 2203.03570 | synthetic data generator; rigid-object dominated (per AnthroTAP) | — | — | — | M (LGT); id resolves (VER) | LGT, VER |
| PT-15 | SpatialTracker · authors not recorded · 2024 | venue unconfirmed · arXiv 2404.04319 | monocular 3-D tracking | — | — | low priority with known depth | M (LGT); id resolves (VER) | LGT, VER |
| PT-16 | SpatialTrackerV2 · authors not recorded · 2025 | venue unconfirmed · arXiv 2507.12462 | joint depth, camera and 3-D tracks | TAPVid-3D AJ 21.2 vs DELTA 13.1 (+61.8%) | absolute 3-D AJ low | low | V (LGT); id resolves (VER) | LGT, VER |
| PT-17 | DELTA / DELTAv2 · authors not recorded · 2024 / 2025 | venue unconfirmed · arXiv 2410.24211 / 2508.01170 | dense 3-D tracking | DELTA TAPVid-3D AJ 13.1 | — | low | V title (LGT); ids resolve (VER) | LGT, VER |
| PT-18 | TAPVid-3D · authors not recorded · 2024 | venue unconfirmed · arXiv 2407.05921 | 3-D tracking benchmark | — | — | — | M (LGT); id resolves (VER) | LGT, VER |
| PT-19 | SurgTracker · authors not recorded · 2025 | venue unconfirmed · arXiv 2505.05722 | self-distillation with cycle consistency on CoTracker for surgery | Kubric trackers struggle on homogeneous low-texture tissue [S] | — | same failure as our plain-cloth penalty | S (LGT); id resolves (VER) | LGT, VER |
| PT-20 | Endo-TTAP · authors not recorded · 2025 | venue unconfirmed · arXiv 2503.22394 | fine-tunes on synthetic flow plus real endoscopy | as PT-19 [S] | — | — | S (LGT); id resolves (VER) | LGT, VER |
| PT-21 | SurgTAP-3D · authors not recorded · 8 Nov 2026 | accepted to IEEE T-RO (per listing) · arXiv 2611.11697 | surgical 3-D point tracking under occlusion | — | — | transferable ideas only | LS (LRS2) | LRS2 |
| PT-22 | TrackCast · Lin, Weber, Clark · 27 Nov 2026 | PREPRINT · arXiv 2611.37954 | flow-matching diffusion transformer forecasting 3-D tracks of all surface points, "seen and unseen", in canonical and world space; releases AiM-Track (>7,000 animal sequences); also evaluated on robot deformable manipulation | no numbers in abstract | not opened in full | only new work found that forecasts unseen surface-point tracks | AB (LRS2) | LRS2 |
| PT-23 | XM4D · authors not recorded · 5 Nov 2026 | PREPRINT · arXiv 2611.07902 | certifiable embedded-deformation-graph 4-D reconstruction | — | — | — | LS (LRS2) | LRS2 |
| PT-24 | FlowSurf4D · authors not recorded · 27 Nov 2026 | PREPRINT · arXiv 2611.37461 | multiview dense correspondences | — | — | — | LS (LRS2) | LRS2 |
| PT-25 | PoinTr / AdaPoinTr / SnowflakeNet · authors not recorded · 2021 / 2023 / 2021 | venues unconfirmed · arXiv 2108.08839 / 2301.04545 / 2108.04444 | single-frame point-cloud completion, no per-point identity | — | no correspondence | low priority (our error is identity, not missing surface) | M (LGT); ids resolve (VER) | LGT, VER |
| PT-26 | DiffusionNOCS · authors not recorded · 2024 | venue unconfirmed · arXiv 2402.12647 | diffusion over dense canonical coordinates; samples spread when ambiguity (hidden mug handle) | — | different domain | evidence a sampling model expresses symmetric ambiguity instead of averaging | AB (LGT); id resolves (VER) | LGT, VER |
| PT-27 | TAO-Amodal · Hsieh et al. · 2023 (v3 Apr 2024) | venue unconfirmed (treat as PREPRINT) · arXiv 2312.12433 | amodal tracking dataset | 332k amodal boxes, 2,907 videos, 833 categories (one version 880); fine-tuning on amodal labels +3.3% detection, +1.6% tracking; "far from good" under heavy occlusion | — | appearance-only amodal completion stays weak | AB / v3 page (XD) | XD |
| PT-28 | TCOW: Tracking Through Containers and Occluders in the Wild · Van Hoorick et al. · 2023 | CVPR 2023 (PEER-REVIEWED) · CVF open access | video transformers track through containment/occlusion | "reasonably in some settings" but far from object permanence | — | — | AB (DDH) | DDH |
| PT-29 | Learning Object Permanence from Video (OPNet) · Shamsian et al. · 2020 | ECCV 2020 "by my knowledge" (venue unconfirmed) · arXiv 2003.10469 | LSTM "who to track" attends to the carrier | LA-CATER mean IoU (Table 2) visible/occluded/contained/carried: OPNet 88.9/78.8/76.8/56.0; Transformer+LSTM 90.8/80.4/70.7/28.3; baseline LSTM carried 21.5; detector + heuristic carried 55.9 | failure: switched to wrong container | carried is hardest; a carrier heuristic ≈ learned model | FT via ar5iv (DDH) | DDH |
| PT-30 | Non-cloth texture randomisation proxy (cube localisation) · authors not recorded | venue unconfirmed · arXiv 2307.15320 | texture randomisation for sim-to-real | error 7.55 → 2.52 cm; lighting randomisation added nothing | non-cloth | texture is the largest perception gap | SN (DS) | DS |
| PT-31 | Matas et al. · 2018 | venue unconfirmed · arXiv 1806.07851 | deformable sim-to-real | uniformly sampled texture colours hurt transfer | — | — | SN (DS) | DS |

### PT-SfT: Shape-from-Template and non-rigid reconstruction (from the SFT screening log; SFT read 26 of 63 in full or in part)

| ID | Paper (as recorded in SFT) | Venue / id | Read | SFT verdict / finding |
|---|---|---|---|---|
| PT-40 | Pizarro, Bartoli, Collins, Isowarp/Conwarp | BMVC 2013 (bmva-archive) | V | isometric SfT PDE; 2^{N_r} sign (flip) ambiguity under weak perspective |
| PT-41 | Bartoli et al., Shape-from-Template | TPAMI 2015, DOI 10.1109/TPAMI.2015.2392759 | A/M (paywalled) | well-posedness for visible points only |
| PT-42 | Fuentes-Jimenez, Pizarro, Casillas-Perez, Collins, Bartoli, Deep Shape-from-Template | arXiv 1811.07791 (IJCV 2021) | V | hidden part = ARAP completion; not measured |
| PT-43 | Kairanda, Tretschk, Elgharib, Theobalt, Golyanik, φ-SfT | CVPR 2022, arXiv 2203.11938 | V | physics prior "reasonable" for self-occlusion; visible-only metric |
| PT-44 | Stotko, Wandel, Klein, Physics-guided SfT (PGSfT) | CVPR 2024, arXiv 2311.12796 | V | neural surrogate; visible-only metric |
| PT-45 | Salzmann & Fua, Reconstructing Sharply Folding Surfaces: A Convex Formulation | CVPR 2009, DOI 10.1109/CVPR.2009.5206759 | V | inequality (short) constraints + max depth; hidden = local PCA prior |
| PT-46 | Salzmann, Hartley, Fua, Convex Optimization for Deformable Surface 3-D Tracking | ICCV 2007 | A | SOCP tracking |
| PT-47 | Salzmann & Fua, Linear local models | TPAMI 2011 | A | local PCA modes fill untextured parts |
| PT-48 | Chhatkuli et al., Inextensible NRSfM by SOCP | CVPR 2016 / TPAMI 2018 | V | invisible points explicitly not reconstructed; MDH never estimates invisible points |
| PT-49 | Özgür & Bartoli, Particle-SfT | IJCV 123:184–205, 2017, DOI 10.1007/s11263-016-0968-4 | A | PBD-like SfT, convergent |
| PT-50 | Ngo, Park, Jorstad, Crivellaro, Yoo, Fua, dense registration with occlusions | ICCV 2015, arXiv 1503.03429 | V partial | "Shape in self-occluded areas is undefined" |
| PT-51 | Tran, Chen, Parashar, Image-Guided SfT Using Mesh Inextensibility Constraints | arXiv 2507.22699 | V partial | self-occlusion claims judged on visible cloud |
| PT-52 | Barbany, Colomé, Torras, Deformable Surface Reconstruction via Riemannian Metric Preservation | arXiv 2212.11596 | V partial | metric loss over whole domain; no hidden numbers |
| PT-53 | Manogue et al., Generalizing SfT to Topological Changes | STAG 2025, arXiv 2511.03459 | V partial | assumes no occlusion |
| PT-54 | Kairanda et al., Thin-Shell-SfT | arXiv 2503.19976 | V partial | "reasonable prior for occluded regions", qualitative |
| PT-55 | Bednařík, Fua, Salzmann, texture-less surfaces | 3DV 2018, arXiv 1803.08908 | A | learned depth/normals; folds |
| PT-56 | Casillas-Perez et al., The Isowarp | IJCV 2021, DOI 10.1007/s11263-021-01472-w | A | visible-region theory |
| PT-57 | Gallardo, Collins, Bartoli, creased surfaces SfT | ECCV 2016 | A | creases via robust bending term |
| PT-58 | Tan et al., SfT for disappearing features | Complex Intell. Syst. 2024 | A | physics + view-frustum (silhouette) constraint |
| PT-59 | Shetab-Bushehri et al., ROBUSfT | arXiv 2301.04037 | A | real-time SfT library |
| PT-60 | Tretschk et al., STAR dense monocular non-rigid 3D | arXiv 2210.15664 | V partial | survey; occluded parts "mostly" from priors |
| PT-61 | Kairanda et al., NeuralClothSim | arXiv 2308.12970 | A | thin-shell neural field |
| PT-62 | Lin, Zheng, Yong, Xu, OcclusionFusion | CVPR 2022, arXiv 2203.07977 | V; **CONFIRMED (VER §2)** | only hidden-node numbers found: occluded-node EPE rigid 15.47, ARAP 4.39, w/o temporal 4.02, w/o log-lik 4.07, full 3.75, + ARAP post-processing 3.28 mm (Table 1, DeformingThings4D, 100 unseen sequences) |
| PT-63 | Innmann et al., VolumeDeform | ECCV 2016, arXiv 1603.08161 | V partial | "Occluded regions cannot be reconstructed" |
| PT-64 | Božič et al., DeepDeform | CVPR 2020, arXiv 1912.04302 | V skim | drops occluded correspondences |
| PT-65 | Božič et al., Neural Non-Rigid Tracking | NeurIPS 2020, arXiv 2006.13240 | V skim | ARAP with geodesic K = 8; filters > 30% occlusion |
| PT-66 | Newcombe, Fox, Seitz, DynamicFusion | CVPR 2015 | M | ED + TSDF |
| PT-67 | Sumner, Schmid, Pauly, Embedded deformation | SIGGRAPH 2007 | M (form verified via NNT) | ED regulariser |
| PT-68 | Sorkine & Alexa, ARAP | SGP 2007 | M (form verified via VolumeDeform) | ARAP |
| PT-69 | Slavcheva et al., KillingFusion / SobolevFusion | CVPR 2017 / 2018 | M | Killing regulariser |
| PT-70 | Tsoli & Argyros, topological changes RGB-D | 3DV 2016 | A | dynamic template |
| PT-71 | Pumarola et al., geometry-aware network | CVPR 2018 | M | learned SfT (visible) |
| PT-72 | Golyanik et al., HDM-Net | 3DV 2018 | M | learned SfT (visible) |
| PT-73 | NR-SLAM · Gómez Rodríguez, Montiel, Tardós | IEEE T-RO 2024, arXiv 2308.04036 | AB + secondary (XD) | dynamic deformation graph, visco-elastic model, sliding-window deformable BA; mm accuracy on medical data (tables not opened) |
| PT-74 | DefSLAM | arXiv 1908.08918 | AB (XD) | monocular deforming-scene SLAM on Hamlyn endoscopy |
| PT-75 | Sumner et al. 2005 MeshIK | — (cited in SFT §4.2) | M | history-based hole filling |

PT-62 to PT-72 are also cited by DRR §8.5 collectively; all PT-40–PT-72 rows are cited only in SFT unless noted.

---

## 3. Learned dynamics, world models and probabilistic forecasting

### LD-01 In-Context Learning World Models for Robot Dual-Arm Manipulation of Soft Garment with Partial Observations ("Soft-Object World Model")
- **Authors / year / venue:** Sim, Rouxel, Hong, Caldwell, (Fei) Chen; v1 22 Oct, v2 28 Oct 2026; PREPRINT. arXiv
  2610.30988; project 1am5hy.github.io/ICL_soft_object_world_model.
- **Method:** conditional flow-matching ViT reconstructs the full point cloud from partial views (FPS + Voronoi patches,
  PointNet); deterministic MSE transformer dynamics with history H, a context demonstration of matched material, grasp
  mask; material inferred in context, no weight updates. Isaac Lab, 100,000 folding demos per garment, 110 steps each.
- **Findings:** Table I (×10⁻², 100 trials) shirt: flow matching MSE 0.150 / CD 1.91 / EMD 2.95; UniClothDiff 0.648 /
  5.76 / 6.10; PCN 2.48 / 1.56 / 2.42 (LRS2). Average over cloth and shirt: flow matching 0.247/3.18/4.00, MSE-loss
  model 0.509/6.50/7.50, UniClothDiff 0.665/6.76/6.64, PCN 2.28/2.91/3.68 (LWM). One-step dynamics Table II shirt:
  0.347/7.07/7.72 vs AdaptiGraph 0.415/8.03/8.69. Matched material context 1.5× better than mismatched (Fig. 8; no
  no-context baseline). Real 55/60 (Table III).
- **Limitations:** quasi-static only; deterministic dynamics; long-horizon error accumulation; no occluded/visible
  breakdown, no history-length ablation, no uncertainty.
- **Relevance:** closest new competitor to "history → hidden state"; in-context material inference makes "separate
  material from geometry" not novel.
- **Verification:** FT (LRS2, LWM).
- **Cited in:** LRS2, LWM.
- **Note disagreement:** the text says PCN's MSE is "approximately 20 times" flow matching's; the table gives 16.5×
  (LRS2). LRS2 and LWM quote different aggregations (shirt vs cloth+shirt average), not a conflict.

### LD-02 Particle-Grid Neural Dynamics (PGND)
- **Authors / year / venue:** Zhang, Li, Hauser, Li; arXiv 2506.15680v2 revised 6 Nov 2025. Venue: RSS 2025 per LCO;
  "no venue shown on the arXiv page I opened" per LWM (see §13).
- **Findings:** Table I, 3 s horizon, real RGB-D, cloth MDE: MPM 0.176 ± 0.107 m, GBND 0.077 ± 0.033, particle-only
  0.059 ± 0.039, PGND 0.045 ± 0.023; Chamfer GBND 0.083, particle-only 0.051, PGND 0.043; EMD 0.035 vs 0.022; grid alone
  −24% MDE. Fig. 4: GBND error "rises sharply" from 4 views to 1, PGND stays low. Fig. 5: unseen cloths GBND degrades.
- **Limitations:** no explicit occlusion mechanism; fixed particle count cannot handle appearing/disappearing particles;
  follow-ups (PGRD 2607.13451, DeformMaster 2605.09586, snippets) say particle-grid suits thin cloth less than
  spring-mass.
- **Relevance:** representation controls robustness to partial observation; candidate decorrelated ensemble member.
- **Verification:** FT (LWM), AB (LCO).
- **Cited in:** LWM, LCO, INV (D26).

### LD-03 ParticleFormer
- **Authors / year / venue:** Huang et al.; CoRL 2025 (PEER-REVIEWED as cited). arXiv 2506.23126.
- **Method:** transformer over points, trained with Chamfer + Hausdorff approximation on point-cloud streams.
- **Relevance:** our motion-model backbone (trained with MSE in our project); Chamfer training ignores identity.
- **Verification:** AB (LCO). **Cited in:** BRIEF, LCO, DA, DDH, INV.

| ID | Title · authors · year | Venue / status · identifier | Problem and method | Findings as recorded | Limitations | Relevance | Verification | Cited in |
|---|---|---|---|---|---|---|---|---|
| LD-04 | GPWM: generative particle world model · Ren, Bronars, …, Fragkiadaki · 5 Nov 2026 | PREPRINT · arXiv 2611.08338 | flow matching + diffusion forcing over particles; rigid, deformable, cloth, granular; 25.5M frames ("ParticleWorlds") | claims 31% lower prediction error than best prior learned baseline across 6 domains | occlusion not mentioned; abs only | generic particle world model incl. cloth | AB (LRS2) | LRS2 |
| LD-05 | PointCast · authors not recorded · 23 Sep 2026 | PREPRINT · arXiv 2609.28393 | single point-set world model for rigid, articulated, rope and cloth | — | listing only | — | LS (LRS2) | LRS2 |
| LD-06 | LaGarNet · Kadi, Oyekan, Terzic · 27 Nov 2026 | under review at R-AL per comments (PREPRINT) · arXiv 2611.37632 | goal-conditioned recurrent state-space latent world model for flattening | claims matches mesh planners with 5× fewer parameters | no hidden-state metric | — | LS (LRS2) | LRS2 |
| LD-07 | Simulator-as-Proxy World Model · authors not recorded · 24 Nov 2026 | PREPRINT · arXiv 2611.32786 | tracks simulated state alongside a video model to check consistency | — | — | — | LS (LRS2) | LRS2 |
| LD-08 | ContinuousCloth · authors not recorded · 9 Oct 2026 | PREPRINT · arXiv 2610.14342 | continuous-time physics-informed neural cloth solver | — | — | — | LS (LRS2) | LRS2 |
| LD-09 | DefFlow · authors not recorded · 15 Oct 2026 | PREPRINT · arXiv 2610.22827 | goal-conditioned deformable manipulation via 3-D point flows | — | — | — | LS (LRS2) | LRS2 |
| LD-10 | PGRD (physics-guided residual dynamics) · authors not recorded · 2026 | PREPRINT · arXiv 2607.13451 | particle-grid follow-up | particle-grid less suited to thin cloth than spring-mass (snippet) | not opened | — | SN (LWM) | LWM |
| LD-11 | DeformMaster · authors not recorded · 2026 | PREPRINT · arXiv 2605.09586 | — | same remark as LD-10 (snippet) | not opened | — | SN (LWM) | LWM |
| LD-12 | AdaptiGraph · Zhang et al. · 2024 | RSS 2024 (LCO) · arXiv 2407.07889 | property-conditioned graph dynamics with online physical-property estimation | baseline in LD-01 Table II: 0.415/8.03/8.69 | no hidden-region adaptation result | test-time material inference | AB (LCO), SN (LWM) | LCO, LWM |
| LD-13 | RAPID · Wu, Martín-Martín, Fei-Fei · 18 Mar 2026 | PREPRINT · arXiv 2603.18246 | learns a dynamics embedding in sim and predicts it at test time from observations and actions | — | not verified whether objects are deformable | — | SN (LWM) | LWM |
| LD-14 | IntPhys 2 · Bordes, Garrido, Kao, Williams, Rabbat, Dupoux · 2025 | PREPRINT · arXiv 2506.09849 | intuitive-physics benchmark that "exclusively considers occlusions" | Table 2 main-set accuracy: V-JEPA 2-h 57.51% (held-out 56.40%), Gemini 2.5 Flash 55.63%, GPT-4o 53.75%, VideoMAEv2-g 53.75%, V-JEPA-h + RoPE 53.75%, Gemini 1.5 Pro 52.27%, Qwen-VL 2.5 52.27%, Cosmos-4B 49.41%, humans 96.44% (held-out 92.44%); Table 3 object permanence fixed/moving camera V-JEPA 2-h 59.62/57.35, Cosmos-4B 51.92/41.18, humans 100.00/99.26 | — | negative prior evidence for video foundation models as hidden-cloth forecasters | FT (LWM) | LWM, SPINE |
| LD-15 | Physics-IQ · Motamed, Culp, Swersky, Jaini, Geirhos · 2025 | PREPRINT · arXiv 2501.09038v3 | physical-understanding benchmark for video generators | Table 1 score (/100): VideoPoet multiframe 29.5, Lumiere multiframe 23.0, Runway Gen 3 22.8, VideoPoet i2v 20.3, Lumiere i2v 19.0, SVD 14.8, Pika 1.0 13.0, Sora 10.0; "visual realism does not imply physical understanding" | no separate occlusion score; no cloth | as LD-14 | FT (LWM) | LWM |
| LD-16 | V-JEPA 2 · authors not recorded · 2025 | venue unconfirmed · arXiv 2506.09985 | — | a press article (The Decoder) gives "44.5% paired accuracy" vs 39.9% for InternVL-2.5, most likely MVPBench, unverified | not opened | — | not opened (LWM) | LWM |
| LD-17 | Diffusion Forcing · authors not recorded · 2024 | venue unconfirmed · arXiv 2407.01392 | causal sequence diffusion with per-token noise; stabilises long rollouts | — | — | "fill hidden particles from history" | V snippet (LGT); id resolves (VER) | LGT, VER |
| LD-18 | MP-PDE (message-passing PDE solvers, pushforward training) · Brandstetter et al. · 2022 | venue unconfirmed · arXiv 2202.03376 | unrolled training through 1–2 extra steps reduces drift | — | — | — | M (LGT); id resolves (VER) | LGT, VER |
| LD-19 | PETS · Chua, Calandra, McAllister, Levine · 2018 | NeurIPS 2018 (PEER-REVIEWED) · arXiv 1805.12114 | probabilistic ensembles of Gaussian-output dynamics nets with trajectory sampling | half-cheetah ~8× fewer samples than SAC, ~125× fewer than PPO (abstract) | no prob-vs-deterministic ablation in abstract | — | AB (DDH) | DDH |
| LD-20 | GenCast · Price et al. · 2023 | PREPRINT on the page read; later Nature (as stated) · arXiv 2312.15796 | diffusion ensemble weather model | skill > ENS on 97.4% of 1320 targets; 15-day 0.25° member in 8 minutes | — | diffusion ensemble reference | AB (DDH) | DDH |
| LD-21 | FGN: Skillful joint probabilistic weather forecasting from marginals · Alet, Price, El-Kadi, …, Battaglia · 12 Jun 2025 | PREPRINT · arXiv 2506.10772 | weight perturbation θ = θ* + Δ·ε from a global 32-D noise vector via conditional layer norm; deep ensemble J = 4 seeds × 14 = 56 members; fair CRPS (N = 2) on marginals | vs GenCast marginal CRPS better on 99.9% of targets, −6.5% average (up to 18%); ensemble-mean RMSE better on 100%, −5.8% (App. A.5.2); spread/skill ≈ 1; pooled CRPS −8.7% / −7.5%; ~8× faster than GenCast | honeycomb artifacts; one seed unstable; single-step variant unstable in ~0.1% of 15-day forecasts | recipe for a CRPS-noise retrofit of ParticleFormer (D4) | FT (DDH) | DDH |
| LD-22 | AIFS-CRPS · Lang et al. (ECMWF) · 20 Dec 2024 | PREPRINT · arXiv 2412.15832 | ensemble CRPS (Eq. 1), fair CRPS (Eq. 2, degenerate), almost-fair CRPS (Eq. 3, α = 0.95); training ensemble 4 (O96) or 2 (N320), inference 50 | CRPS and ensemble-mean RMSE better than IFS ENS for most upper-air variables by 5–20%; MSE-trained AIFS loses high-wavenumber energy (Fig. 4) | spread/skill worse than IFS (over-dispersive extratropics z500, under-dispersive tropics) | loss choice for D4 | FT (DDH) | DDH |
| LD-23 | NeuralGCM · Kochkov et al. · 2024 | Nature 2024 (PEER-REVIEWED) · arXiv 2311.07222 | hybrid physics core + learned components with stochastic ensembles | "competitive with ECMWF ensemble prediction for 1–15 day forecasts" | no CRPS numbers in abstract | hybrid model precedent | AB (DDH) | DDH |
| LD-24 | Probabilistic Retrofitting of Learned Simulators · Diaconu, Cranmer, Turner, Marwah, Mukhopadhyay · 2 Mar 2026 | arXiv v1 no venue; a search result lists PMLR v306 ("probably peer-reviewed", unconfirmed) · arXiv 2603.01949; proceedings.mlr.press/v306/diaconu26a.html | global noise via MLP into AdaLN, zero-initialised, fine-tune deterministic backbone with fair CRPS | rollout CRPS −20% to −54%; ensemble-mean VRMSE up to −21.5% (Rayleigh–Bénard), −29.6% (Euler), −10.1% (shear flow); HalfWalrus CRPS −34 to −40%, VRMSE > 13% better; viscoelastic steady regimes VRMSE worse; Poseidon/Walrus CIs often overlap zero | marginals only; dispersion depends on backbone; can amplify instabilities; Table 7 compute and spread/skill not read | direct template for D4 | FT (DDH, partly cut off) | DDH |
| LD-25 | Benchmarking autoregressive conditional diffusion models for turbulent flow simulation · Kohl, Chen, Thuerey · v3 Dec 2024 | no venue shown · arXiv 2309.01745 | ACDM vs U-Net vs unrolled U-Net vs PDE-Refiner | Table 1 Iso MSE ×10⁻²: ACDM 3.7 ± 0.8, U-Net 26 ± 35, U-Net_ut 4.5 ± 2.8, PDE-Refiner 121 ± 200; Inc-high/Tra-ext U-Net_ut best (0.2, 1.6) vs ACDM (0.8, 2.3); ACDM 20–100× slower, PDE-Refiner 2–8× | spread vs error not quantified | diffusion heads too costly for 48 members | FT (DDH) | DDH |
| LD-26 | PDE-Refiner · Lippe et al. · 2023 | NeurIPS 2023 (PEER-REVIEWED) · arXiv 2308.05732 | — | claims stable accurate rollouts; unstable on Iso in LD-25 | — | — | AB (DDH) | DDH |
| LD-27 | Diffusion surrogates with uncertainty for sensor placement and assimilation · Chakraborty, Kim, Maulik · v2 30 Nov 2026 | PREPRINT · arXiv 2603.12635 | multi-step autoregressive diffusion; ensemble variance for adaptive sensor placement; posterior sampling for DA | no numbers in abstract | — | ensemble variance as observability proxy | AB (DDH) | DDH |
| LD-28 | Diffusion Graph Networks · Lino, Pfaff, Thuerey · 2025 | ICLR 2025 (PEER-REVIEWED) · proceedings.iclr.cc | mesh simulator with diffusion | — | snippets only | — | SN (DDH) | DDH |
| LD-29 | ROBIN · authors not recorded · 2025 | NeurIPS 2025 poster · arXiv 2506.06045 | mesh simulator with diffusion | — | snippets only | — | SN (DDH) | DDH |
| LD-30 | No One Representation to Rule Them All: Overlapping Features of Training Methods · Gontijo-Lopes, Dauphin, Cubuk · 2022 | ICLR 2022 (PEER-REVIEWED) · arXiv 2110.12899 | 82 models; error correlation vs divergence of training | correlation falls in order reinit < hyperparameters < architecture < framework < dataset; ResNet-50 (76.5%) + ALIGN-ZS (75.5%) → 83.4%; up to 86.7% | classification, not regression rollouts | the most decorrelating axis is data/representation (D1) | search summary of abstract and paper (LWM) | LWM, SPINE, OD |
| LD-31 | Deep Ensembles: A Loss Landscape Perspective · Fort, Hu, Lakshminarayanan · 2019 | PREPRINT per arXiv page · arXiv 1912.02757 | independent inits reach different function-space modes | no numbers in abstract | — | seeds decorrelate less than data | AB (LWM) | LWM |
| LD-32 | Negative correlation learning: bias–variance–covariance decomposition · Brown et al. · 2005 | JMLR 2005 (PEER-REVIEWED) · jmlr.org/papers/volume6/brown05a | NCL as a penalty pushing members from the ensemble mean | per-member loss form ½(f_i − y)² − λ(f_i − f̄)² recalled but **unverified, do not cite** | PDF not extracted | cheaper diversity option, expected inferior to CRPS | search summary (DDH) | DDH |
| LD-33 | Generalized NCL for deep ensembles; tuning NCL via degrees of freedom · authors not recorded | venues unconfirmed · arXiv 2011.02952; arXiv 1803.00314 | — | — | PDFs not extracted | — | not extracted (DDH) | DDH |
| LD-34 | Deep ensembles (Lakshminarayanan et al. 2017) and MC dropout (Gal & Ghahramani 2016) | arXiv 1612.01474; arXiv 1506.02142 | learned epistemic uncertainty | — | — | member diversity | MEM (LFT); ids/titles CONFIRMED (VER §1b) | LFT, VER |
| LD-35 | MeshGraphNets, HOOD, ContourCraft, 3D-IntPhys, DINO-WM · authors not recorded | no ids recorded | — | — | not opened | — | named only (LWM, LRC) | LWM |

---

## 4. Generative priors and generative assimilation

| ID | Title · authors · year | Venue / status · identifier | Problem and method | Findings as recorded | Limitations | Relevance | Verification | Cited in |
|---|---|---|---|---|---|---|---|---|
| GP-01 | Score-based Data Assimilation (SDA) · Rozet & Louppe · 2023 | NeurIPS 2023 (PEER-REVIEWED) · arXiv 2306.10574; follow-up arXiv 2310.01853 | learns a score over short trajectory windows composed into a trajectory score; likelihood N(y; A(x̂), Σ_y + (σ(t)²/μ(t)²) A Γ Aᵀ); predictor–corrector | finds 4 posterior modes on Lorenz-63; Γ = 10⁻² I | weeks of work; sim-to-VR gap | smoother + multimodal prior (LFT rank 6; INV H12) | MEM (LFT), V snippet (LGT); **PARTLY** — LFT wrote Γ instead of A Γ Aᵀ (VER §1b) | LFT, LGT, VER, DRR, LWM |
| GP-02 | DPS posterior sampling · Chung et al. · 2023 | venue unconfirmed · arXiv 2209.14687 | diffusion posterior sampling | — | — | — | MEM (LFT) | LFT |
| GP-03 | DiffDA · Huang et al. · 2024 | ICML 2024 (VER) · arXiv 2401.05932 | diffusion DA | — | — | — | MEM (LFT); id CONFIRMED (VER) | LFT, VER |
| GP-04 | FlowDAS: A Stochastic Interpolant-based Framework for Data Assimilation · Chen, Jia, Qu, Sun & Fessler · 2025 | NeurIPS 2025 (VER) · **arXiv 2501.16642** (LFT wrote 2501.16316, WRONG ID) | stochastic-interpolant transition + guided sampling | — | — | — | MEM (LFT); corrected in VER §1a | LFT, VER, DRR, INV |
| GP-05 | Appa · Andry et al. · 2025 | venue unconfirmed · arXiv 2504.18720 | latent-diffusion DA | — | — | — | MEM (LFT); id CONFIRMED (VER) | LFT, VER |
| GP-06 | Sparse-station generative DA · Manshausen et al. · 2024 | JAMES (VER) · arXiv 2406.16947 | — | — | — | — | MEM (LFT); id CONFIRMED (VER) | LFT, VER |
| GP-07 | Guided-diffusion / flow members for cloth (concept) · see CS-02, CS-07, CS-08, PT-26 | — | — | ClothAtlas sampled p90 25.6 vs 36.1 mm deterministic is the evidence cited | — | R2 / G7 / D1×D4 | — | LGT, SOTA, DRR |

---

## 5. Physics and simulation

### PH-01 VR-Garment recording system (public Unity + Obi project) — the simulator behind VR-Folding ground truth
- **Source:** github.com/xiaoxiaoxh/VR-Garment (code repository, not a paper); linked from the GarmentTracking README
  ("The dataset is collected by VR-Garment recording system"). Paper side: GarmentTracking Sec. 3.1 ("cloth physics
  simulation in Unity is achieved by Obi") and Supp. A.2 (10 FPS).
- **Findings (REPO, PS2 Q1):** Unity 2021.3.19f1c1; last commits 1 Nov 2023; fixed timestep 0.02 s, Obi substeps 4
  (5 ms); iterations distance 12 (SOR 1.0), bending 1 (0.7), particle-collision 3 (SOR 0.34), particle-friction 1, pin
  5; friction asset `HighStaticFriction.asset` staticFriction 1, dynamicFriction 0.6, assigned to every garment; cloth
  blueprint `remesh_{1700}_tshirt` (1700 particles); stretchCompliance 0, maxBending 0.005, plasticYield 0,
  plasticCreep 100; inverseMassScale default 0.3; hand pinch pins the `maxPinnedVertexNum = 8` nearest particles with
  infinite stiffness (kinematic attachment). Gravity: see disagreement.
- **Limitations:** hardware in README (VIVE Tracker 3.0 + VRTRIX gloves) differs from the paper (HTC Vive Pro + Noitom
  Hi5); `IsGraspPointValid` robot-reach check suggests a later UniFolding-era version; not confirmed as the recorder of
  the released data; Obi package version, particle radius and friction algorithm not inspected.
- **Relevance:** the benchmark's buried-layer physics is Obi-specific and unvalidated (SPINE L5).
- **Verification:** REPO (PS2); gravity lines re-checked by the coordinator (OD verification note).
- **Cited in:** PS2, OD, SPINE, DS.
- **Note disagreement (important):** PS2 states `solver.parameters.gravity = (0, −3, 0)` "for all tasks" (L404) and
  infers more inter-layer slip than real cotton. OD re-checked `ObiSceneManagerImitation2.cs`: −3 m/s² at actor loading
  (line 401), reset to −9.81 after 7.5 s with the log message "object randomisation finished, gravity restored" (line
  439), −3 again inside `UpdateGraspPosition()` (line 596) and −6 after it (line 628); the scene file lists −9.81. So
  "gravity 3 m/s² for every task" is NOT supported. SPINE A4 adopts the correction.

### PH-02 Benchmarking the Sim-to-Real Gap in Cloth Manipulation
- **Authors / year / venue:** Blanco-Mulero et al.; IEEE RA-L 2024 (PEER-REVIEWED). arXiv 2310.09543; benchmark site
  sites.google.com/view/cloth-sim2real-benchmark.
- **Method:** MuJoCo, Bullet, Flex, SOFA; 50×70 cm towel, linen and chequered rags; dynamic fling and quasi-static drag;
  per-fabric BO and CMA-ES tuning (500 sweeps each) minimising Chamfer; Azure Kinect 1280×720 30 FPS; MiVOS segmentation.
- **Findings:** Table III (mean ± sd over 20 seeds) chequered rag CDd/CDq: MuJoCo 0.067/0.076, Bullet 0.119/0.094, Flex
  0.164/0.072, SOFA 0.068/0.102; towel MuJoCo 0.079/0.079, Flex 0.168/0.080 (PM); towel dynamic MuJoCo 0.079, Bullet
  0.155, Flex 0.168, SOFA 0.078, quasi-static 0.072–0.102, Flex largest variance (±0.13) (DS); Hausdorff 0.14–0.28;
  "All engines perform similarly for the quasi-static task"; only MuJoCo "closely follows the dynamic trajectory".
- **Limitations:** units not stated on the page; PM, PS2 and DS treat them as metres (an assumption); single-layer,
  visible cloth.
- **Relevance:** tuned engines are several cm off on real cloth (if metres, ~6–17 cm), so a physics simulator is not a
  credible replacement for the learned forecast on real cloth.
- **Verification:** FT HTML (PM, DS). **Cited in:** PM, PS2, DS.

### PH-03 PhysTwin
- **Authors / year / venue:** Jiang et al.; 2025; "listed in the literature as ICCV 2025" (LRC), "I believe ICCV 2025,
  not verified" (PM) — venue unconfirmed. arXiv 2503.17973.
- **Method:** spring-mass + dashpots, explicit Euler, Warp; zero-order (CMA-ES) then first-order identification from
  one interaction video (3 RGB-D views) per object; 22 scenarios incl. cloth, split 7:3.
- **Findings:** Table 1 PhysTwin recon CD 0.005, track 0.009, future CD 0.012, track 0.022, IoU 72.5%; GS-Dynamics
  0.014/0.022/0.041/0.070; Spring-Gaus (successful cases) 0.041/0.050/0.062/0.094; Table 2 unseen interactions CD 0.013,
  track 0.018; Table 3 zero-order only future CD 0.014, first-order only 0.019; one video vs GS-Dynamics 30 (App. C).
  PhysReal (arXiv 2609.07532) reports these metrics in metres.
- **Limitations:** no cloth-specific numbers; needs multiview.
- **Relevance:** per-garment twin only as a diverse ensemble member (D11).
- **Verification:** FT (PM), AB (LCO). **Cited in:** LRC, PM, PS2, LCO, LWM (not opened), SPINE.

### PH-04 cloth-var — see DB-12 (dataset and fundamental-limit study; also the main simulator-accuracy source).

| ID | Title · authors · year | Venue / status · identifier | Problem and method | Findings as recorded | Limitations | Relevance | Verification | Cited in |
|---|---|---|---|---|---|---|---|---|
| PH-05 | GausSim: Foreseeing Reality by Gaussian Simulator for Elastic Objects · Shao, Huang, Loy, Dai · 2025 | ICCV 2025 (PEER-REVIEWED) · arXiv 2412.17804v3 | neural Gaussian-kernel simulator for elastic objects; READY dataset | Table 1 ℓ2 ×10⁻³ seen/unseen: Mothorchids 1.78/1.85, Carnation 3.69/6.02, Pudding 1.12/1.16, Duck 2.21/2.36; 0.13 s/frame, 2.1 GB (A100) | no cloth, thin-shell or self-contact evaluation; low unseen errors can come from static predictions | not a cloth simulator | FT (PS2) | PS2 |
| PH-06 | Spring-Gaus · Zhong et al. · 2024 | ECCV 2024 (PEER-REVIEWED) · arXiv 2403.09434 | spring-mass 3-D Gaussians, system ID from multiview | PhysTwin Table 1 numbers above | — | low | AB (LCO) | LCO, PM, PS2 |
| PH-07 | PhysGaussian · Xie et al. · 2024 | CVPR 2024 · arXiv 2311.12198 | MPM in 3-D Gaussians (forward simulation) | — | not estimation | not relevant | U (LCO) | LCO |
| PH-08 | Dynamic 3D Gaussians · Luiten et al. · 2024 | 3DV 2024 · arXiv 2308.09713 | persistent per-Gaussian identity, local rigidity, dense rigs | — | layers hidden from all cameras unconstrained | no | U (LCO) | LCO |
| PH-09 | DiffCloud · authors not recorded | venue unconfirmed · arXiv 2204.03139 | differentiable-simulation real-to-sim from point clouds | — | tunes parameters, not layer state | no | AB (LCO) | LCO |
| PH-10 | DiffCloth · Li et al. · 2022 | TOG 2022 · arXiv 2106.05306 | differentiable cloth simulator with dry frictional contact | — | costly | contact-aware sim would preserve layer order | U (LCO); not opened (PM, PS2) | LCO, PM, PS2 |
| PH-11 | Bayesian real-to-sim · Antonova et al. | venue unconfirmed · arXiv 2112.05068 | joint posterior over bending, elastic stiffness, friction and scale | low bending + high friction makes simulated cloth "crumble" | — | material ID as a distribution | PDF cited (PM) | PM |
| PH-12 | PhysReal · authors not recorded · 2026 | PREPRINT · arXiv 2609.07532 | PhysTwin follow-up | reports PhysTwin metrics in metres | — | units for PH-03 | cited (PM) | PM |
| PH-13 | AIM · authors not recorded · Oct 2026 | PREPRINT · arXiv 2610.07116 | uses PhysTwin data | — | titles/snippets only | — | SN (LRC) | LRC |
| PH-14 | Agentic Real2Sim · authors not recorded · 2026 | PREPRINT · arXiv 2607.19190 | uses PhysTwin data | — | titles/snippets only | — | SN (LRC) | LRC |
| PH-15 | EgoPhys · authors not recorded · 2026 | PREPRINT · arXiv 2606.16202 | — | — | full text not opened | — | named (LRC) | LRC |
| PH-16 | HermiteTwin · Zhang, Huang, Shen, Liu, Ren · 20 Nov 2026 | PREPRINT · arXiv 2611.27282 | bicubic Hermite shell twin from multiview video; CMA-ES then adjoint; Gaussian appearance | claims to beat spring-mass (PhysTwin-type) on real cloth and foam; no numbers | no repository | multiview only | AB (LRC) | LRC |
| PH-17 | MorphTwin · authors not recorded · 19 Nov 2026 | PREPRINT · arXiv 2611.25963 | video-based physical twin | lower future tracking error than PhysTwin | — | — | LS (LRS2) | LRS2 |
| PH-18 | ViTrust · Guo et al. · 21 Nov 2026 | PREPRINT · arXiv 2611.28815 | learns time-varying per-point observation weights (visual-contact trust adapter on a persistent contact graph) jointly with physical parameters | no numbers; cloth inclusion not stated | abs only | learned observation trust (related to our sceptical gate) | AB (LRS2) | LRS2 |
| PH-19 | Learnable persistent wrinkles · authors not recorded · 12 Sep 2026 | SIGGRAPH Asia 2026 (per listing) · arXiv 2609.13707 | differentiable elasto-plastic simulator fitted to 101 fabrics; bending, friction, plasticity in stages | — | not opened | frozen-wrinkle memory | LS (LRS2), cited (PM) | PM, LRS2 |
| PH-20 | Explicit frictional contact in neural garment simulation · authors not recorded · Oct 2026 | PREPRINT · arXiv 2610.33492 | — | — | not opened | — | search result (PS2) | PS2 |
| PH-21 | Learned drape-tester bending estimation · Feng et al. · 2022 | venue unconfirmed · wanghmin.github.io PDF | — | parameter acquisition 15 min → under 3 min | — | — | cited (PM) | PM |
| PH-22 | Estimating cloth simulation parameters from video · Bhat et al. · 2003 | SCA 2003 (PEER-REVIEWED) · cs.cmu.edu PDF | fold-based perceptual metric | — | — | classic | cited (PM) | PM |
| PH-23 | Learning to Measure the Static Friction Coefficient in Cloth Contact · Rasheed et al. · 2020; extended TPAMI 2022 "A Visual Approach to Measure Cloth-Body and Cloth-Cloth Friction" | CVPR 2020 (PEER-REVIEWED); TPAMI 2022 · CVF open access; aminer record | vision network trained on a frictional-contact simulator "calibrated and validated against real experiments" | 93.6% of real cloth-on-substrate static-friction measurements within 0.1 of bench values | per-fabric cloth-cloth table not accessed | best lead for real cloth-cloth µ from video | AB/record (PS2) | PS2 |
| PH-24 | Unnamed AAAI 2026 cloth simulator paper | AAAI 2026 · ojs.aaai.org/index.php/AAAI/article/view/38894/42856 | garment sim-to-real benchmark | claims "20% reduction in simulation error while running 3× faster" | page blocked by bot protection; title and numbers unverified | — | SN (PS2) | PS2 |
| PH-25 | FLASH simulator; Isaac Sim / Isaac Lab PhysX; Genesis PBD; Newton VBD; Clothilde; Obi | software, no papers recorded | — | cloth-var calibrated marker error: Clothilde 37–48 mm, Isaac Lab PhysX 70–78, Genesis PBD 82–90, Newton VBD 79–94 (DB-12); SimWeaver: Isaac Sim 0% and Newton VBD 0% (77.5% penetration) on bimanual garment grasping (DB-19) | — | candidate second simulators (J9, D8) | via DB-12, DB-19, CS-14 | PS2, DS, LRC, MR2 |
| PH-26 | C-IPC (Li, Kaufman, Jiang, SIGGRAPH 2021), ARCSim real-data papers (Wang et al. 2011; Miguel et al. 2012), MPM cloth (Jiang et al. 2017), neural-subspace cloth, NVIDIA Warp/Newton cloth papers | various | — | none recorded ("training-knowledge impressions ... deliberately not recorded as facts") | not opened | — | not opened (PS2, PM) | PM, PS2 |

---

## 6. Textile mechanics

| ID | Title · authors · year | Venue / status · identifier | Problem and method | Findings as recorded | Limitations | Relevance | Verification | Cited in |
|---|---|---|---|---|---|---|---|---|
| TX-01 | Fabric-on-fabric friction of woven cotton fabrics · Sülar, Öner & Okur · 2013 | Indian J. Fibre & Textile Research 38:349–356 (PEER-REVIEWED) · nopr.niscpr.res.in PDF | Ajayi-type sled (7.9×4.9 cm) on tensile tester, 50 mm/min, 1.2 g/cm², 20 °C, 65% RH; 9 woven 100% cotton fabrics (148–190 g/m²) | Table 4: plain weave µs 0.74/1.02/1.14 (tight/medium/loose), µk 0.39/0.65/0.70; 2/1 twill µs 0.72/0.98/1.04, µk 0.21/0.50/0.55; 3/1 twill µs 0.67/0.72/0.74, µk 0.18/0.15/0.17; friction falls as weft density rises; industry wants high ply friction "to hold fabric layers together" | wovens at ~118 Pa, not jersey at 1–20 Pa | source of the friction-slaving prediction (later falsified for VR-Folding by N1/N6) | FT (PM) | PM, PS2, OD |
| TX-02 | Friction of cotton and viscose wipes vs normal load · Ramamurthy et al. · 2017 | Fibres & Textiles 2017 · yadda.icm.edu.pl PDF | — | static and kinetic µ decrease as normal load increases | search-result summary; PDF not opened | real low-load µ probably ≥ test values | SN (PM) | PM |
| TX-03 | Knitted fabric friction · Kilic & Okur · 2019 | Textile Research Journal · doi 10.1177/0040517518797337 | — | yarn friction and hairiness explain ~80–85% of fabric-to-fabric friction | abstract only | — | AB (PM) | PM |
| TX-04 | 1×1 rib cotton knits friction · authors not recorded · 2000 | J. Textile Inst. 91(3) · doi 10.1080/00405000008659514 | — | loop length and yarn linear density change friction (no numbers) | abstract only | — | AB (PM) | PM |
| TX-05 | Fabric friction behaviour by capstan equation · authors not recorded | ResearchGate record | — | tension 29.4 → 196 N substantially increased static and dynamic friction | — | load dependence | cited (PM) | PM |
| TX-06 | Ijaz et al. · 2023 | Proc. Pakistan Acad. Sci. A 60(3):57–61 (PEER-REVIEWED) · paspk.org PDF | jersey knits, Shirley stiffness tester (ASTM D1388); BR(µN·m) = W × BL³ × 9.807×10⁻⁶ (Eq. 1) | Table 1 areal densities: cotton jersey 229, cotton/polyester jersey 185, viscose rib 137 g/m² | bending-length chart axis implausible ("cm", 0–70); values not extracted | areal density for force budgets | FT (PM) | PM |
| TX-07 | IS 6490:1971; ASTM D1388 cantilever standards | standards · archive.org; iust.ac.ir copy | bending length = cube root of flexural rigidity / weight per area; 41.5° deflection, l = 2c | — | — | definitions | cited (PM) | PM |
| TX-08 | US 5,427,156; JPH073590A; PolyU TRJ accepted manuscript (PHBV/PLA/cotton co-knit) | patents; TRJ manuscript · USPTO, Google Patents, ira.lib.polyu.edu.hk | KES-FB2 bending rigidity B | patent preferred 0.002–0.050 gf·cm²/cm (narrower 0.003–0.045); 0.005–0.100 for flexible cotton knit; co-knit 0.0181 (wale), 0.0133 (course) | search-summary level | bending length 0.5–1.4 cm, below particle spacing | SN (PM) | PM |
| TX-09 | Herath & Kang · 2012 | Fibers and Polymers · doi 10.1007/s12221-012-1341-z | — | single jersey stiffer in wale than course; lower flexural rigidity than interlock | abstract level | anisotropic bending | AB (PM) | PM |
| TX-10 | Comparative Analysis of Low-Stress Mechanical Properties of Woven and Knitted Apparel Fabrics · Ramaiah, Radhalakshmi & Nachane | fibre2fashion technical article (trade publication, NOT peer-reviewed) · static.fibre2fashion.com PDF | KES-FB Table 3, mean of 10 tests on 5 specimens | single jersey 100% cotton: B 0.0066, 2HB 0.0081, G 0.47, MIU 0.205, MMD 0.0100, thickness 0.919 mm; 95/5 cotton/PU: B 0.0162, 2HB 0.0432, MIU 0.280, 0.943 mm; woven shirting B 0.0270, MIU 0.191; suiting B 0.1249 | units not printed (standard KES units assumed); MIU is probe-on-fabric | bending length ≈ 0.71 cm (PS2 calculation); hysteresis ≥ elastic term → frozen folds | FT (PS2) | PS2 |
| TX-11 | NCSU TPACC Kawabata evaluation system page | web page | KES B definition (gf·cm²/cm) | — | — | definitions | cited (PS2) | PS2 |
| TX-12 | Inter-ply friction in composites · Lawrence et al.; Lawrence PhD thesis; Appl. Compos. Mater. s10443-020-09846-y | Nottingham repository; thesis; journal | clamped-platen / sled rigs | coefficient depends on pressure and fibre orientation; inter-ply sliding causes out-of-plane wrinkling | pressures far above garment self-weight; search-summary level | no garment-scale data | SN (PS2) | PS2 |
| TX-13 | Single-jersey comfort paper, Fig. 5 (best lead for jersey bending) | T&F 2024 · doi 10.1080/15440478.2024.2436054 | — | — | not opened | — | named as lead (PM) | PM |
| TX-14 | X-ray CT of stacked woven composite plies · authors not recorded | venue unconfirmed · arXiv 2508.10943 | ~20 µm voxels, nesting, 3-D U-Net segmentation | — | static, not garments | endpoint-only GT option | cited (DS) | DS |
| TX-15 | Micro-CT fabric appearance models · Zhao et al. · 2011 | SIGGRAPH 2011 · Cornell PDF | — | — | — | — | cited (DS) | DS |

---

## 7. Robotics manipulation and tactile sensing

### RM-01 Reactive In-Air Clothing Manipulation (confidence-aware in-air system)
- **Authors / year / venue:** authors not recorded; CoRL 2025 (PEER-REVIEWED as cited). arXiv 2509.03889.
- **Method:** dense pixel-wise descriptors (ResNet34, d = 16) mapping pixels to a canonical shirt template, output as a
  confidence-weighted heatmap over canonical regions; grasps executed only above confidence/affordance thresholds (real
  threshold 6×10⁻⁶; peak ~9×10⁻⁶); otherwise rotate 30° and re-evaluate; visuotactile grasp check.
- **Findings:** forward correspondence 62.2% correct, 68.9% "correct or safely low-confidence"; inverse 41.7% / 70.8%;
  table scenes 70% / 80% over 20 trials; folding 6/10, hanging 7/10 (3/10 without affordance fine-tuning); tactile
  grasp check 99.7% (right) / 98.8% (left), trained on 350 grasps over ~20 shirts; failures: folding 1 incorrect
  correspondence, 2 diagonal grasps, 1 excess layers; hanging 3 incorrect correspondence.
- **Limitations:** no task-level ablation of gating alone.
- **Relevance:** "act on visible correspondence with confidence gating" (SPINE B, D5).
- **Verification:** FT HTML (MTS). **Cited in:** MTS, MR2, SPINE.

### RM-02 Learning to Singulate Layers of Cloth using Tactile Feedback
- **Authors / year / venue:** Tirumala et al.; 2022; "IROS 2022 per my recollection, not confirmed in the PDF text"
  (venue unconfirmed). arXiv 2207.11196.
- **Findings:** ReSkin + kNN, 100-fold CV, Table I: 0 layers 1.000; 1 layer 0.999; 2 layers 0.866 (0.100 → 3, 0.030 →
  0); 3 layers 0.478 (0.256 → 1, 0.138 → 2, 0.128 → 0); balanced accuracy 0.84 ± 0.06. Table II 1-layer grasp (10
  trials): Feedback-Tactile 10/10, Feedback-Image 8/10, Fixed-Open-Loop 6/10, Random-Tactile 6/10, Random-Image 5/10;
  unseen cloth tactile 8/10 and 7/10 vs image 3/10 and 2/10. Table III 2-layer: grey towel tactile 7/10 vs image 9/10;
  unseen tactile 4/10, 1/10 vs image 0/10, 0/10. Stack height varies up to 1.5 mm; cloths 3–5 mm thick; ~2/3 of tactile
  2-layer failures are grasp failures (gripper pushes layers apart).
- **Relevance:** touch counts layers in the gripper; does not locate buried cloth (D7).
- **Verification:** FT PDF (MTS). **Cited in:** MTS, SPINE.

### RM-03 pi0, pi0.6 / RECAP, Gemini Robotics (end-to-end VLA laundry results)
- **pi0** (Physical Intelligence; PREPRINT; arXiv 2410.24164): 2–3 RGB images + language + proprioception; action
  chunks H = 50; laundry scored 0–4, 5 items × 2 trials, ≤15,000 steps (~5 min). Text: "more than 50% of the maximum
  score across all of the tasks". Fig. 13 (read from figure, ±0.02): laundry folding fine-tuned ≈0.83, scratch ≈0.22,
  out-of-box ≈0.30; mobile laundry ≈0.93/0.32/0.55; dryer unloading ≈0.72/0.38/0.16. Crumpled start "a major
  challenge"; does "not reliably recover from mistakes" without recovery data. FT (MTS, MR2).
- **pi0.6 / RECAP** (PREPRINT; arXiv 2511.14759): success = folded and stacked within 200 s; Fig. 10 ≈76% → 90% → 93%
  → 96%; Fig. 12 strict criterion ≈31% → 23% → 77% → 97%; throughput ≈7 → ≈54 per hour (read from figure). SN (MTS),
  FT (MR2).
- **Gemini Robotics** (technical report; arXiv 2503.20020): Table 6 "Fold Dress" 0% zero-shot, 44% with in-context
  learning (9 trials); "unable to perform dress folding, mostly due to its inability to generate precise enough grasps".
  SN (MTS), FT (MR2).
- **Relevance:** working systems keep no explicit hidden cloth state; failures reported are grasp precision and
  recovery. **Cited in:** MTS, MR2, SPINE.

| ID | Title · authors · year | Venue / status · identifier | Problem and method | Findings as recorded | Limitations | Relevance | Verification | Cited in |
|---|---|---|---|---|---|---|---|---|
| RM-04 | Fine-tuning VLAs with self-demonstrated generative control for multi-task manipulation (the "pi0.5 fine-tuning study") · authors not recorded · v2 3 Nov 2026 | PREPRINT (under review) · arXiv 2608.19490 | — | only "laundry" task is "Pick up laundry and place in basket" | **not a laundry-folding study** (MR2 correction of MTS) | do not cite as folding evidence | SN (MTS) → FT (MR2) | MTS, MR2 |
| RM-05 | UniFolding · authors not recorded · 2023 | CoRL 2023 (PEER-REVIEWED, footer) · arXiv 2311.01267 | UFONet on partial point cloud; VR human demos + human-in-the-loop fine-tuning; Photoneo + RGB overhead | Table 1: long-sleeve 73±13% vs ClothFunnels 24±21%; short-sleeve 60±18% (0/10 to 8/10 per garment); App. E: folded-in-half garment → "always grasp two layers ... stuck in a loop forever" | no failure counts | names layer ambiguity as a failure; used VR-Garment recorder | AB (MTS), FT (MR2), V grep (SOTA) | MTS, MR2, SOTA, PS2 |
| RM-06 | FoldBack · authors not recorded · 7 Oct 2026 | PREPRINT · arXiv 2610.10462 | editable full-trajectory masked generative policy on single ZED2 point cloud (4,096 pts) trained on Flat'n'Fold; local grasp verification (threshold 0.50); retry/regeneration | 33 real garments, 6 categories: 75.2% success, IoU 0.837 vs MGP-Long 45.7% / 0.689; KAAI alone 53.3%; structured repair 62.9% → 75.2% | occlusion never mentioned; failures modelled as grasp miss/slip | gating + retry works with cheap confidence | AB (MTS), FT (MR2) | MTS, MR2, LRS2, SPINE |
| RM-07 | SpeedFolding · authors not recorded · 2022 | IROS 2022 per arXiv v2 page · arXiv 2208.10552 | BiMaMa-Net on overhead PhoXi grayscale + depth; template mask affine registration; Drag fixes sleeves folded below | Table I (15 trials/row): instruction fold 93%, Max Value Map 80%, "2-Second" 53%, fling-to-fold 93%, unseen towel 87%, unseen T-shirt 80%; grasp success >96% | failures not counted; none attributed to hidden layers | "make it visible first" | FT (MR2) | MR2, MTS (gap) |
| RM-08 | Cloth Funnels · Canberk et al. · 2023 | commonly cited ICRA 2023 (not printed in v1) · arXiv 2210.09347; github real-stanford/cloth-funnels | canonicalise garment + SE(2) alignment, then 6 keypoints | keypoint error 5/128 px; sim fold success (Table V) Random 2.1%, FlingBot 19.6%, R_Unf 84.9%, R_CA 87.8%; real IoU/coverage FlingBot 0.489/0.709, Aligned-Fling 0.558/0.735, P&P 0.433/0.507, Aligned-Fling+P&P 0.648/0.806 | no failure counts | high-visibility canonical states | FT (MR2), U (LCO) | MR2, LCO, DS, MTS (gap) |
| RM-09 | FlingBot · authors not recorded · 2021 | CoRL 2021 (footer) · arXiv 2105.03655 | top-down D415 + frontal D415 | real coverage (Table 2): Normal Rect 81.9%, Large 88.5%, Shirt 89.2% vs P&P 43.2/38.4/42.7%; "All failure cases ... due to failed grasps"; grasp success 78.0/45.0/75.8%; sim: large cloths fold in half "appearing completely unfolded" | — | hidden-layer failure described qualitatively | FT (MR2) | MR2, MTS (gap) |
| RM-10 | DextAIRity · authors not recorded · 2022 | RSS 2022 per Cloth-Splatting refs · arXiv 2203.01197 | top-down Azure Kinect + front and side D415; air blowing | Table II coverage DextAIRity/FlingBot/P&P: Large Rect 95.2/61.4/36.2; X-Large 90.2/56.1/38.0; Shirt 86.6/65.1/40.2; Dress 89.6/60.9/41.4; bag opening 88% after 4 blows | failures qualitative (multiple layers grasped) | — | FT (MR2) | MR2 |
| RM-11 | GarmentLab · authors not recorded · 2024 | NeurIPS 2024 Datasets & Benchmarks (footer) · arXiv 2411.01200; garmentlab.github.io | Isaac Sim PBD + FEM; UGM/DIFT/Affordance vs PPO on GT state or partial cloud | sim fold Tops/Trousers/Skirts: UGM 61.5/62.1/59.8; RL-State 14.8/12.5/9.8; RL-Vision 6.7/8.2/3.2; real T-shirt (Table 6): UGM 10/15, DIFT 8/15, Affordance 6/15; UGM w/o alignment 2/15, w/o noise aug 8/15, w/o keypoint alignment 7/15 | no hidden-layer failure analysis; code "as soon as possible" | perception step changes success strongly | FT (MR2); see DB-15 | MR2, DS, SOTA |
| RM-12 | SSFold · authors not recorded | IEEE RA-L (header) · arXiv 2411.02608 | top-down RGB + voxelised cloud with hidden mesh edges by an edge GNN | 100% single-layer; 83.3% DTF and ShF ("multi-layer cloth"); 66.7% TSF (6 trials/task); errors compound (snippet, MTS) | — | multi-layer lowers success | SN (MTS), FT (MR2) | MTS, MR2 |
| RM-13 | Right-Side-Out · authors not recorded | PREPRINT · arXiv 2509.15953 | one overhead D415; keypoint-conditioned primitives; DRAG/FLING expose hem | 16 trials × 10 garments, success 25–100% (Table IV) | "occasional perception UNet misprediction under severe self-occlusion" | — | FT (MR2) | MR2 |
| RM-14 | RotateIt! · authors not recorded · 17 Sep 2026 | PREPRINT · arXiv 2609.19817 | single arm, D435 + D405; rotation | S@3 75.6% on 8 unseen garments (+44.4 pp over pick-and-place); rotation tension "promotes the separation of overlapping layers" | — | reveal primitive | LS (LRS2), FT (MR2) | LRS2, MR2 |
| RM-15 | Instant-Fold · authors not recorded | CoRL 2026 (footer) · arXiv 2606.04269 | one overhead RGB-D; synthetic gripper occlusions in training | failure modes (no counts): robot occluding overhead camera, slip, segmentation, calibration drift | — | — | FT (MR2) | MR2 |
| RM-16 | FoldNet++ (policy results) · Chen, Wei, Xiao, Zhang, He Wang · 11 Sep 2026 | CoRL 2026 per arXiv comment · arXiv 2609.12433 | head + two wrist D405 | wrist cameras 96% vs 58% sim (App. Table 10); real 9/10 sim-only; ">90% real-world end-to-end success claimed"; failure "repeated grasp attempts around similar garment regions" | — | see DB-18 for dataset | FT (LRS2, MR2), AB (LRC) | LRC, LRS2, MR2, DS |
| RM-17 | Lips et al. (synthetic keypoints for towel folding) · 2022 | ICRA 2022 workshop · arXiv 2205.06714 | synthetic-data keypoint detector | grasp 51/66 (77%), fold 35/66 (53%); non-uniform texture 26/54 (48%), 20/54 (37%); "Most grasp failures ... inaccurate or incomplete keypoint detection"; ~80% of fold failures from corner misalignment during the fold | — | perception dominates grasp failures | SN (MTS) → FT confirmed (MR2) | MTS, MR2 |
| RM-18 | Autonomous active recognition and unfolding of clothes · Doumanoglou et al. · 2014 | ICRA 2014 (PEER-REVIEWED) · labicvl.github.io PDF; follow-ups ECCV 2014 "Active Random Forests", T-RO 2016 (downloaded, not mined) | two POMDPs (SARSOP): 6 garment classes, rotate 10° or decide; 8×8 grasp grid + "invisible"; threshold 0.9999 | Table I (120 trials): recognition active 100% vs passive ≈90% (2.4 rotations; T-shirts 5); unfolding 112/120 (93.3%); 22 errors: 15 (68%) gripper, 7 (32%) point estimation; 14 detected and recovered; no grasp > 10 cm from GT | small discrete belief | belief-space active perception works when belief is small | FT (MR2) | MR2 |
| RM-19 | POMDP Approach to Robotized Clothes Separation · Monsó, Alenyà, Torras · ~2012 | venue not confirmed · UPC PDF; IRI PDF | symbolic state (counts per area); measured confusion matrix | count correct 48% with 3 objects; goal reached 3 objects partial occlusion POMDP 90% vs MDP 80%; total occlusion 70% vs 20%; 5 objects partial 40% | trial counts not visible | — | FT (MR2), cited (MTS) | MTS, MR2 |
| RM-20 | Interactive Perception for Deformable Object Manipulation (DAVS) · Weng et al. · v2 Jun 2024 | venue not printed · arXiv 2403.05177 | POMDP, actor arm + active-camera arm, PPO; Dynamic Active Vision Space | Table I: without DAVS 0% → with 100% (seen dynamics, fixed starts); random starts 49% → 61%; new shapes 58.8% → 80.6% | bag task | — | references only (MTS) → FT (MR2) | MTS, MR2 |
| RM-21 | ActiveUMI · authors not recorded | PREPRINT · arXiv 2510.01607 | active head camera on 6-DoF arm, imitated from human head motion; pi0 policy | shirt folding in-domain: wrist-only 10%, + fixed top-down 40%, active 80%; new env 0/20/80%; 5-task avg in-domain 26/42/70%, new env 6/16/56% | trials per cell not stated (multiples of 10%) | camera placement matters | not opened (MTS) → FT (MR2) | MTS, MR2 |
| RM-22 | Map-space belief prediction / CNABUs · authors not recorded · 2025 | RSS 2025 · arXiv 2502.20606 | POMDP with metric-semantic grid; calibrated belief updates; information-gain views and pushes | no numbers in abstract; calibration needed for information-gain analysis | rigid shelf clutter | precedent for EIG planning (D6) | AB (MTS), re-checked (MR2) | MTS, MR2 |
| RM-23 | SLIP · authors not recorded · 2023 | IROS 2023 · arXiv 2303.16898 | interactive perception, vision + parallel-jaw, top-layer singulation of bags | 67%–81% bagging success | — | — | AB (MTS) | MTS |
| RM-24 | DenseTact dynamic layer detection · authors not recorded · 2025 | IROS 2025 · arXiv 2409.09849; arm.stanford.edu project | DenseTact 2.0 + rubbing motion; optical flow + wrench + joints → transformer | 98.21% test accuracy on number of grasped cloth layers; 81.25% on paper; 568 trials (368 cloth, 200 paper), open-source | class range and per-class breakdown not verified | layer count at grasp as an observation (D7) | AB (MTS) | MTS, SPINE |
| RM-25 | RoTipBot · authors not recorded | IEEE T-RO 2025 (per snippet) · arXiv 2406.09332 | rotatable tactile fingertips count/grasp thin layers (mostly paper) | — | not opened | — | SN (MTS) | MTS |
| RM-26 | Active/interactive touch on fabric: Sunil et al. (CoRL 2022); self-supervised visuo-tactile pretraining; in-gripper sliding edge-pose estimation; Andrussow et al.; Böhm et al. | CoRL 2022; arXiv 2209.13042; arXiv 2603.10609; Humanoids 2025 arXiv 2602.12918; arXiv 2403.13701 | edge grasping/following, fabric classification | grasp net 90%; edge following 73–100% over 5 tasks; folds block camera during edge tracing; up to 97% over 20 fabrics; exploration strategy has "only a minor influence" | abstracts / snippets only | touch is for material and edges, not hidden configuration | SN/AB (MR2) | MR2 |
| RM-27 | TCAM (WBCD 2026 Track 4 champion) · authors not recorded | PREPRINT · arXiv 2608.10718 | Velcro-assisted gripper flips top layer; four wrist cameras (upper fisheye + lower close-range per arm) | lower wrist views "improved top-layer picking and reduced double-picking failures" — no controlled ablation | — | wrist views target layer-count ambiguity | FT (MR2) | MR2 |
| RM-28 | Parametrized Shape Models for Clothing · Miller, Fritz, Darrell, Abbeel · 2011; A geometric approach to robotic laundry folding · Miller et al. · IJRR 31(2) 2012 | ICRA 2011; IJRR 2012 (PEER-REVIEWED) · rll.berkeley.edu project; goldberg.berkeley.edu PDF | per-category parametrised polygon fitted to silhouettes during folds; facets + mirror products + stack heights | survey quote of 30–150 s fitting with occasional non-convergence (snippet, not opened) | silhouette only | fold-parameter state precedent | A (TOP), V (SFT) | TOP, SFT |
| RM-29 | Gravity-Based Robotic Cloth Folding (g-folds) · van den Berg, Miller, Goldberg, Abbeel · 2010 | WAFR 2010 (PEER-REVIEWED) | infinite-friction polygon fold model ("buried cloth stays still") | — | wrong for VR-Folding (hidden cloth moves 3.7/4.2 spacings) | — | V (SFT) | SFT, DRR |
| RM-30 | Other manipulation items from listings: 6-DoF grasp for unfolding (IEEE Trans. Cybernetics, arXiv 2609.31452); simple gripper interface (ICINCO 2026, arXiv 2609.29340); human–robot cloth co-transport (arXiv 2610.06641); "Look Before You Act" (arXiv 2610.23378, no cloth task); AVT-Fabric (arXiv 2609.21377, not mined); De Gusseme et al. 2025 IJARS 22(2) (blocked, see §14) | various | — | De Gusseme: snippet says "flawless in 28% of runs", **not verified** | not opened / not mined | — | LS / downloaded (LRS2, MR2) | LRS2, MR2 |
| RM-31 | Systematic review of 41 cloth folding/unfolding studies (2019–2024) · authors not recorded | PMC article PMC12921407 | — | grasp failures and prediction errors among common failure modes (snippet) | — | — | SN (MTS) | MTS |
| RM-32 | Survey citing "Dynamic Active Vision Space" · authors not recorded | arXiv 2602.22998 | — | — | not opened | — | named (MTS) | MTS |
| RM-33 | DexGarmentLab, MetaFold · authors not recorded | no ids recorded | simulators / policies | no VR-Folding state benchmark | — | ClothAtlas data source (DexGarmentLab) | M (SOTA) | SOTA |

---

## 8. Estimation theory and data assimilation

### ET-01 Li, Kalnay, Miyoshi, Danforth 2009 — model-error methods compared in an LETKF
- **Venue / id:** Monthly Weather Review 137 (PEER-REVIEWED); cdanfort.w3.uvm.edu PDF.
- **Findings:** Dee & da Silva two-stage bias estimation Eqs. 10–19 (Sec. 3c); damped persistence μ < 1 (μ = 1
  diverges); pure DdSM 33.9–37.1 m, pure additive inflation (r = 1.5) 23.8 m, best DdSM + additive noise (μ = 0.9, α =
  0.5, r = 0.6) 17.3 m (Table 1, 500-hPa height RMSE); additive inflation from samples of real 6-h tendency fields beat
  multiplicative (worst of four); LDM (Danforth et al. 2007: offline mean error + EOFs + SVD modes, online amplitudes) +
  additive noise best "in all the fields throughout all pressure levels"; DdSM and additive inflation "perform poorly in
  regions with sparse upper-air observations, while the LDM1 is more robust"; LETKF was "blind" to model error.
- **Relevance:** the most transferable result for model error in unobserved regions; but OD N3 found no average bias
  in our hidden forecast, which removes the premise for bias correction (see §13).
- **Verification:** FT (DA). **Cited in:** DA, SPINE.

### ET-02 Meng & Zhang 2007 — multi-physics ensembles in the EnKF
- **Venue / id:** Monthly Weather Review 135, Part II (PEER-REVIEWED); adapt.psu.edu PDF.
- **Findings (Sec. 4a):** error reduction after 24 h: perfect-model 73%; single wrong cumulus scheme 46–55% (KFens 52%,
  2.1 m/s); Multi1 (incl. true scheme) ~67% (1.3 m/s); Multi2 (all wrong) ~58% (1.8 m/s), "systematically outperforms
  any of the single-scheme experiments"; multi-scheme has "significantly smaller bias … and bigger spread"; with extra
  PBL/microphysics error single-scheme 36%; "the larger the mean bias … or the smaller the ensemble spread, the larger
  the degradation of the EnKF".
- **Limitations:** no head-to-head against tuned additive inflation.
- **Relevance:** independent support for our multi-model ensemble (D1).
- **Verification:** FT (DA). **Cited in:** DA, OD (C1), SPINE.

### ET-03 Farchi, Laloyaux, Bonavita, Bocquet 2021 — learning model error from analysis increments
- **Venue / id:** QJRMS, doi 10.1002/qj.4116 (VER); arXiv 2010.12605 (DA read the May 2021 arXiv version; "venue was
  not shown on the page read").
- **Findings:** hybrid resolvent M = M^o + M^ml; two-layer QG, 1600 variables, 50 obs every 2 h; analysis RMSE up to
  ~25% lower; hybrid better up to ~16 days; baseline analysis RMSE 0.24 vs weak-constraint 4D-Var ≈0.07; normalised
  test MSE 17.4% vs increments but 68.5% vs true model error (Sec. 5.3); increments "can be small because of a lack of
  observations" (Sec. 5.4); 1 train / 1 validation / 16 test trajectories; small nets (1 layer, 8 nodes) suffice.
- **Relevance:** increment-learning cannot see hidden drift; train on simulator truth.
- **Verification:** FT (DA), VER §3. **Cited in:** DA, VER, DRR, SPINE.

### ET-04 Bocquet, Finn, Cheng 2026 — learned stochastic model error in ensemble-variational DA (IEnKF-G)
- PREPRINT, arXiv 2610.17333 (12 Oct 2026); abstract only: generative p(x_{k+1} | x_k) replaces additive Gaussian model
  error; "generally more accurate" than EnKF with adaptive mitigation and IEnKF-Q; largest gains "under partial
  observations and substantial model error"; no numbers. Cited in DA.

### ET-05 Apte & Jones 2013 — Lagrangian data assimilation failure modes
- Nonlinear Processes in Geophysics 20:329 (PEER-REVIEWED); npg.copernicus.org PDF. Augmented state with drifter
  positions, h(x) = [0 I] x (Sec. 3, Remark 1); EnKF failure controlled by "time between observations, and covariance
  of the prior relative to covariance of the observational noise"; observed marginals can match the posterior while
  unobserved ones are badly wrong (Sec. 1, 6); shear around a centre spreads the prior into an annulus, "one of the main
  causes of EnKF failure" (Sec. 6). FT (DA). Cited in DA. Relevance: suggests rigid/Lie-algebra coordinates for carried
  hidden patches (untested).

### ET-06 Chen, Deng, Stechmann — superfloe model with calibrated noise inflation
- arXiv 2105.13569 (preprint version read; venue not shown). Small floes merged into "superfloes" (Sec. 3, Eqs.
  3.2–3.7); inflation σ̃ = std(f_{t+M} − f_t) added to velocity and angular-velocity equations (Sec. 5.1, Algorithm 2);
  without it the filter blames missing contact forces on ocean drag; 24 large floes + superfloes with inflation beat all
  72 floes (Fig. 15); numbers only in figures. FT (DA). Cited in DA. Closest structural analogue of carried buried
  patches.

### ET-07 Ensemble and model-error post-processing papers (from VER §3, all ids resolved)

| ID | Paper | Venue / id | Finding as recorded | Verification | Cited in |
|---|---|---|---|---|---|
| ET-07a | FlowEF "Improving Ensemble Filters with Flow Matching" · Chen & Thiéry · 2026 | PREPRINT · arXiv 2609.28015 | conditional flow from forecast to analysis ensemble; L96 d = 40, N = 30 RMSE EnKF 1.42 → 1.25, ETKF 1.41 → 1.24, LETKF 1.32 → 1.18, best-tuned DEnKF 0.894 → 0.873 (−2%); d = 100 EnKF 2.94 → 2.23, DEnKF 2.15 → 1.89 (−12%); one-step evaluation framework (Remark 2); 10 seeds; coverage below nominal | CONFIRMED (VER) | BRIEF, LGT, VER, DRR |
| ET-07b | Farchi, Bocquet, Laloyaux, Bonavita & Malartic 2021 | J. Comput. Sci. · arXiv 2107.11114 | resolvent vs tendency correction; in cycled DA tendency correction "significantly" beats resolvent; online beats offline after 128–256 cycles | VER §3; SN (DA) | DA, VER, DRR |
| ET-07c | Brajard, Carrassi, Bocquet & Bertino 2021 | Phil. Trans. A · doi 10.1098/rsta.2020.0086; arXiv 2009.04318 | hybrid trained on perfect observations significantly better than on DA output | VER §3 | VER, DRR |
| ET-07d | Bonavita & Laloyaux 2020; Farchi et al. 2025 IFS hybrid | JAMES doi 10.1029/2020MS002232; QJRMS doi 10.1002/qj.4934, arXiv 2403.03702 | offline pre-train then online inside 4D-Var; "reliable model error correction" (abstract only) | VER §3 (abstract level); SN (DA) | DA, VER |
| ET-07e | Watt-Meyer et al. 2021; Kwa et al. 2022 | GRL doi 10.1029/2021GL092555; arXiv 2211.11820 | ML nudging correction: time-mean pattern errors −6 to −25% (land temperature), −9 to −25% (precipitation, DA); ML runs develop "other biases ... of comparable amplitude" | VER §3; AB (DA) | DA, VER, DRR |
| ET-07f | Gregory et al. 2023 | JAMES doi 10.1029/2023MS003757; arXiv 2304.03832 | CNN predicts sea-ice DA increments; offline only | VER §3 | VER |
| ET-07g | Rasp & Lerch 2018 | MWR doi 10.1175/MWR-D-18-0187.1; arXiv 1805.09091 | NN post-processing trained with CRPS: raw ensemble CRPS 1.16 → 0.82 / 0.78 (−29% / −33%); ~3% over best boosted EMOS; temporal hold-out year 2016 | VER §3 | BRIEF, VER, DRR |
| ET-07h | Grönquist et al. 2021 | Phil. Trans. A · arXiv 2005.08748 | CRPS improved > 14% (abstract) | VER §3 | VER |
| ET-07i | Learning Enhanced Ensemble Filters (MNMEF) · Bach, Baptista, Calvello, Chen & Stuart | accepted J. Comput. Phys. · arXiv 2504.17836 | set-transformer analysis map; lower RMSE than leading methods on L96 and KS (L63 not in abstract) | **PARTLY** (VER §2; LGT said L96, KS and L63) | LGT, VER |
| ET-07j | Wolpert 1992, stacked generalisation | doi 10.1016/S0893-6080(05)80023-1 | second stage must be trained on out-of-fold first-stage outputs | VER §3 | VER, DRR |
| ET-07k | NOAA FV3-GFS correction from analysis increments · Chen, Penny, Whitaker, Frolov, Pincus, Tulich 2022 | JAMES (PEER-REVIEWED) · NOAA repository | column-local net beat linear baseline; horizontal CNN context did not help; online use improved DA and 10-day skill | AB / repository summary (DA) | DA |

### ET-08 Score / flow filters

| ID | Paper | Venue / id | Finding as recorded | Verification | Cited in |
|---|---|---|---|---|---|
| ET-08a | EnSF, Ensemble Score Filter · Bao, Zhang & Zhang 2024 | CMAME (VER) · arXiv 2309.00983 | training-free Monte-Carlo score from forecast members; h(τ) = 1 − τ; obs arctan(X) + ε, σ = 0.05; d up to 1,000,000; 20 members; mini-batch N = 1; partial observations listed as **future work** | CONFIRMED (VER §1b); V (LGT) | BRIEF, LFT, LGT, VER, DRR, SPINE |
| ET-08b | Score-based filter · Bao, Zhang & Zhang | arXiv 2306.09282 | — | id CONFIRMED (VER) | LFT, VER |
| ET-08c | Latent-EnSF · Si & Chen 2024 | ICLR 2025 · arXiv 2409.00127 | EnKF and EnSF "face significant challenges ... with sparse observations" | CONFIRMED (VER) | LFT, LGT, VER |
| ET-08d | EnSF-LR (Two-step Ensemble Score Filter) · Xiong, Bao, Chipilski, Liang, Tang, Zhang · 26 Jun 2026 | PREPRINT · arXiv 2606.28264 | in EnSF "unobserved state variables are not directly constrained by observations"; fix = EnSF on observed + EnKF regression to unobserved; L63, L96 (40 var): linear obs comparable to EnKF, much better than EnSF; nonlinear obs lower RMSE than both | AB (LWM) | LWM, SPINE |
| ET-08e | IEnSF · EnJoi · EnSF with image inpainting | "submitted to J. Comput. Phys." · arXiv 2510.20159; arXiv 2609.35944; arXiv 2501.12419 | EnSF successors | SN (LWM) | LWM |
| ET-08f | EnFF, ensemble flow filter · Transue, Chen, Takao & Wang | arXiv 2508.13313; code Utah-Math-Data-Science | training-free flow matching generalising bootstrap PF and EnKF; F2P = "filtering-to-predictive" path | CONFIRMED (VER §2); V snippet (LGT) | LGT, VER |
| ET-08g | AD-EnKF, autodifferentiable EnKF | arXiv 2107.07687 | learns dynamics by backpropagating EnKF likelihood | M (LGT); id resolves (VER) | LGT, VER, INV |
| ET-08h | KalmanNet · Revach et al. 2022; RTSNet · Revach, Ni, Shlezinger, van Sloun | IEEE TSP doi 10.1109/TSP.2022.3158588, arXiv 2107.10043; IEEE TSP arXiv 2110.04717 | RNN outputs KF gain / RTS smoother gains | CONFIRMED (VER §1b) | LFT, VER |

### ET-09 Hybrid discrete–continuous filters and object permanence

| ID | Paper | Venue / id | Finding as recorded | Verification | Cited in |
|---|---|---|---|---|---|
| ET-09a | Object Permanence Filter (OPF) · Peng, Wang, Shah, Figueroa · Mar 2024 | listed as ICRA 2024 by search; arXiv page names no venue · arXiv 2403.08231 | static/moving mode over H = 50 frames (δT 0.01, δR 0.5); occluder found by Bhattacharyya distance (Eq. 13) gives a virtual measurement; virtual copies per candidate occluder; Q̃ = κ^v·Q, κ = 1.03; 5000 particles/object; Table I: general translation 0.01138 vs 0.06289 (standard PF), rotation 0.06869 vs 0.3870; sugar-drop 0.02129 vs 0.05018; hardware 8/10; no explicit "carried" state | FT HTML (DDH) | DDH |
| ET-09b | Constrained Rao-Blackwellised PF with contact modes · Li, Lyu, Trinkle | no venue shown · arXiv 2310.04637 (predecessor Lyu ICRA 2013) | particles sample contact state (out / stick / slide), per-particle KF on LCP-linearised dynamics; box pose RMSE 0.015 ± 0.004 vs 0.0314 ± 0.01; velocity 0.35 vs 2.02 (20 runs); not real-time; stick/slide hard to observe | FT ar5iv (DDH) | DDH |
| ET-09c | Manifold particle filter · Koval, Pollard, Srinivasa | IJRR 2015 · personalrobotics PDF | PFs starve on contact manifolds; sample on the manifold | search summary (DDH) | DDH |
| ET-09d | IMM-MOT · Liu et al. | PREPRINT · arXiv 2502.09672 | {CV, CA, CTRA, CTRV}; nuScenes val AMOTA 73.6 vs 73.1 (Table IV), 73.59 vs 73.08 module ablation | FT PDF (DDH) | DDH |
| ET-09e | Recurrent SLDS · Linderman et al. | AISTATS 2017 "by my knowledge" (unconfirmed) · arXiv 1610.08466 | switching probability depends on the continuous state | AB (DDH) | DDH |
| ET-09f | Mixture KF / RBPF for Markov-switching systems | arXiv 1311.6486 | regime sampled, continuous state analytic; no EnKF + RB discrete-regime paper found | SN (DDH) | DDH |
| ET-09g | IMM (Blom & Bar-Shalom 1988), MHT (Reid 1979), MKF (Chen & Liu 2000), RBPF (Doucet et al. 2000), RBMCDA (Särkkä, Vehtari & Lampinen 2007) | doi 10.1109/9.1299; doi 10.1109/TAC.1979.1102177; doi 10.1111/1467-9868.00246; arXiv 1301.3853; **doi 10.1016/j.inffus.2005.09.009** (LFT wrote 10.1016/j.cogsys.2006.09.004, WRONG ID) | standard hybrid filters; IMM equations in DDH are "from my own knowledge", not re-verified against Bar-Shalom 1988 | MEM (LFT, DDH); VER §1a | LFT, DDH, VER |
| ET-09h | Stano MIT thesis; offline hybrid estimation; IMM-feedback PF | Stano thesis PDF; arXiv 1905.09169; arXiv 1305.5977 | RBPF for hybrid systems; filter banks only for small spaces; MHE becomes mixed-integer | cited (TOP) | TOP |

### ET-10 Lagrangian / sea-ice DA (snippet-level or cited through Apte & Jones)

| ID | Paper | Id | Finding / status | Cited in |
|---|---|---|---|---|
| ET-10a | Kuznetsov et al. 2003 | NCEP seminar abstract (page now 404) | scheme "prone to abrupt divergence caused by the passage of tracers through the neighborhoods of saddle-points" (snippet) | DA |
| ET-10b | Salman et al. 2006 / 2008 | cited via Apte & Jones | drifter placement near saddles; "a judicious mix" | DA |
| ET-10c | Ide seminar abstract | NCEP page (snippet) | drifters near the Lagrangian saddle "enhance the information content" | DA |
| ET-10d | Spiller, Budhiraja, Ide, Jones 2008 | Physica D, PDF (snippet) | Lagrangian/Eulerian observability on point-vortex models | DA |
| ET-10e | Majda group, Information Barriers for Noisy Lagrangian Tracers | NYU PDF (snippet) | conditionally Gaussian filters; "information barriers" | DA |
| ET-10f | Chen & Fu | arXiv 2210.16432 (snippet) | linear stochastic forecast models tame nonlinearity | DA |
| ET-10g | Chen, Fu, Manucharyan 2021 | JAMES (DOAJ entry, snippet) | O(100) floes in 50 km × 50 km for high accuracy; daily obs sufficed | DA |
| ET-10h | Li, Taylor, Deng, Feb 2026 | PREPRINT arXiv 2602.17971 (abstract only) | domain-decomposed Lagrangian DA for floes | DA |
| ET-10i | Sequential MCMC for Lagrangian DA with Unknown Data Locations | arXiv 2305.00484 (title only) | pointer for soft association | DA |
| ET-10j | Diffeomorphic motion priors for cell tracking · 30 Nov 2026 | PREPRINT arXiv 2611.40878 (listing) | Kalman filter + diffeomorphic flow prior | LRS2 |

### ET-11 Estimation-theory references from lit_filtering_theory.md (LFT was written from memory; VER §1a resolved all 92 identifiers: 84 correct, 6 wrong IDs corrected, 2 confirmed via Crossref)

Only the identifier-level verdict is known for most of these; claim-level checks are in VER §1b where stated.

| ID | Reference (as in LFT) | Identifier (corrected where VER found an error) | VER verdict / note |
|---|---|---|---|
| ET-11a | Evensen & van Leeuwen 2000, An Ensemble Kalman Smoother for Nonlinear Dynamics, MWR 128 | **doi 10.1175/1520-0493(2000)128<1852:AEKSFN>2.0.CO;2** (LFT: …AIEKSF…, WRONG ID) | EnKS formula CONFIRMED (standard) |
| ET-11b | Evensen 2003 | doi 10.1007/s10236-003-0036-9 | title confirmed |
| ET-11c | Raanes 2016, ensemble RTS ≡ EnKS (linear) | doi 10.1002/qj.2728 | CONFIRMED |
| ET-11d | Khare et al. 2008 | doi 10.1111/j.1600-0870.2007.00281.x | PARTLY (lag fall-off not in abstract; paywalled) |
| ET-11e | Bocquet & Sakov 2014, IEnKS | doi 10.1002/qj.2236 | UNVERIFIABLE (paywalled); "30–50% lower" marked unverified |
| ET-11f | Chen & Oliver 2012 (IES); Evensen et al. 2019 (IES); Evensen 2019 (IES model error) | doi 10.1007/s11004-011-9376-z; doi 10.3389/fams.2019.00047; doi 10.1007/s10596-019-9819-z | ids correct |
| ET-11g | Emerick & Reynolds 2013, ES-MDA | doi 10.1016/j.cageo.2012.03.011 | id correct |
| ET-11h | Briers, Doucet & Maskell 2010, two-filter smoother | doi 10.1007/s10463-009-0236-2 | id correct |
| ET-11i | Bengtsson, Snyder & Nychka 2003; Anderson & Anderson 1999 kernel filter; Stordal et al. 2011 adaptive GM filter | doi 10.1029/2002JD002900; doi 10.1175/1520-0493(1999)127<2741:AMCIOT>2.0.CO;2; doi 10.1007/s10596-010-9207-1 | ids correct |
| ET-11j | Frei & Künsch 2013 EnKPF; Smith 2007 cluster EnKF; Sondergaard & Lermusiaux 2013 GMM-DO; Hoteit et al. 2008 particle KF; Robert & Künsch 2017 | doi 10.1093/biomet/ast020; doi 10.1111/j.1600-0870.2007.00246.x; doi 10.1175/MWR-D-11-00295.1; doi 10.1175/2007MWR1927.1; doi 10.1080/16000870.2017.1282016 | ids correct |
| ET-11k | Snyder et al. 2008, weight collapse unless N ≳ exp(τ²/2) | doi 10.1175/2008MWR2529.1 | CONFIRMED |
| ET-11l | Poterjoy 2016 LPF | doi 10.1175/MWR-D-15-0163.1 | PARTLY (LFT drops the constant α in the weight product) |
| ET-11m | Farchi & Bocquet 2018 LPF review | doi 10.5194/npg-25-765-2018 | CONFIRMED |
| ET-11n | Reich 2013 ETPF; Penny & Miyoshi 2016; Rebeschini & van Handel 2015; van Leeuwen et al. 2019 | doi 10.1137/130907367; doi 10.5194/npg-23-391-2016; arXiv 1301.6585; doi 10.1002/qj.3551 | ids correct |
| ET-11o | Daum & Huang 2007, Nonlinear filters with log-homotopy, SPIE 6699 | **doi 10.1117/12.725684** (LFT: 10.1117/12.753793, WRONG ID); exact-flow formula is from Daum, Huang & Noushin 2010 (SPIE 7697) | corrected |
| ET-11p | Li & Coates 2017; Bunch & Godsill 2016; Hu & van Leeuwen 2021 PFF; Pulido & van Leeuwen 2019 MPF | arXiv 1607.08799; arXiv 1406.3183; doi 10.1002/qj.4028; doi 10.1016/j.jcp.2019.06.060 | ids correct |
| ET-11q | Anderson 2003 two-step view; Anderson 2010 rank histogram filter | doi 10.1175/1520-0493(2003)131<0634:ALLSFF>2.0.CO;2; doi 10.1175/2010MWR3253.1 | ids correct |
| ET-11r | Anderson QCEFF | **Part I doi 10.1175/MWR-D-21-0229.1 (2022); Part II doi 10.1175/MWR-D-23-0065.1 (2023)** (LFT: 10.1175/MWR-D-22-0065.1, WRONG ID) | corrected |
| ET-11s | Weiszfeld 1937 / Weiszfeld & Plastria 2009; Vardi & Zhang 2000; Cohen et al. 2016; Milasevic & Ducharme 1987; Lopuhaä & Rousseeuw 1991; Minsker 2015 | doi 10.1007/s10479-008-0352-z; doi 10.1073/pnas.97.4.1423; arXiv 1606.05225; doi 10.1214/aos/1176350511; doi 10.1214/aos/1176347978; arXiv 1308.1334 | CONFIRMED (standard results) |
| ET-11t | Hamill 2001 rank histograms; Gneiting & Raftery 2007 proper scores; Hamill, Whitaker & Snyder 2001 | doi 10.1175/1520-0493(2001)129<0550:IORHFV>2.0.CO;2; doi 10.1198/016214506000001437; doi 10.1175/1520-0493(2001)129<2776:DDFOBE>2.0.CO;2 | ids correct |
| ET-11u | Koch 2007 negative information; Wyffels & Campbell 2015, Negative Information for Occlusion Reasoning in Dynamic Extended Multiobject Tracking, IEEE T-RO | doi 10.1016/j.inffus.2005.09.002; **doi 10.1109/TRO.2015.2409413** (LFT: 10.1109/TRO.2015.2414171, WRONG ID) | corrected |
| ET-11v | Thrun, Burgard & Fox, Probabilistic Robotics 2005 ch. 6; DART (Schmidt, Newcombe & Fox, RSS 2014); Simon 2010 constrained KF survey | book; doi 10.15607/RSS.2014.X.030; doi 10.1049/iet-cta.2009.0032 | DART CONFIRMED; others ids correct |
| ET-11w | Houtekamer & Zhang 2016 review; Houtekamer et al. 2009; Gottwald & Majda 2013; Anderson 2009 adaptive inflation; El Gharamti 2018 | doi 10.1175/MWR-D-15-0440.1; doi 10.1175/2008MWR2737.1; doi 10.5194/npg-20-705-2013; doi 10.1111/j.1600-0870.2008.00361.x; doi 10.1175/MWR-D-17-0187.1 | Anderson 2009 and H&Z 2016 CONFIRMED via Crossref |
| ET-11x | Buizza, Miller & Palmer 1999 SPPT; Leutbecher et al. 2017; Whitaker & Hamill 2012 RTPS; Zhang, Snyder & Sun 2004 RTPP; Lindgren, Rue & Lindström 2011 SPDE-Matérn; Hamill & Snyder 2000; Lorenc 2003; Gilks & Berzuini 2001 | doi 10.1002/qj.49712556006; doi 10.1002/qj.3094; doi 10.1175/MWR-D-11-00276.1; doi 10.1175/1520-0493(2004)132<1238:IOIEAO>2.0.CO;2; doi 10.1111/j.1467-9868.2011.00777.x; doi 10.1175/1520-0493(2000)128<2905:AHEKFV>2.0.CO;2; doi 10.1256/qj.02.132; doi 10.1111/1467-9868.00280 | CONFIRMED (ids and titles); RTPP introduced inside Zhang, Snyder & Sun 2004 |
| ET-11y | SVGD (Liu & Wang 2016); Stein Newton (Detommaso et al. 2018); MP-SVGD (Zhuo et al. 2018); Ba et al. 2022 SVGD variance collapse | arXiv 1608.04471; arXiv 1806.03085; arXiv 1711.04425; ICLR 2022 | CONFIRMED |
| ET-11z | Differentiable PFs: Jonschkowski, Rastogi & Brock 2018; Karkus, Hsu & Lee 2018; Corenflos et al. 2021; Chen & Li 2023 survey; Haarnoja et al. 2016 backprop KF; Krishnan, Shalit & Sontag 2015 deep KF | arXiv 1805.11122; 1805.08975; 2102.07850; 2302.09639; 1605.07148; 1511.05121 | ids correct |
| ET-11aa | Hagedorn, Doblas-Reyes & Palmer 2005, multi-model seasonal ensembles (DEMETER) | doi 10.1111/j.1600-0870.2005.00103.x (redirects to 10.3402/tellusa.v57i3.14657) | id CONFIRMED; **claim "ρ + (1−ρ)/M" NOT IN PAPER**; paper attributes gains to "greater consistency and reliability" (VER §1b, §4.2) |
| ET-11ab | Bar-Shalom, Li & Kirubarajan 2001 (χ² gating) | ISBN 0-471-41655-X | book |
| ET-11ac | Kuleshov 2018 quantile recalibration | no id in notes (INV B3) | adopted offline reference in project |
| ET-11ad | Hamill & Whitaker 2005; Whitaker et al. 2008; Danforth et al. 2007; Dee & da Silva | cited inside Li et al. 2009 | SEC (DA) |

### ET-12 Soft-tissue Kalman filtering (cited in XD)
FEM + Kalman filtering for real-time soft-tissue deformation (IEEE Access 2020, DOAJ record; PMC6004955); EKF with
nonlinear FEM (PolyU PDF); UKF data assimilation for augmented liver surgery with boundary conditions as uncertainty
(IJCARS 2020, doi 10.1007/s11548-020-02188-x; paywalled, search-level only). No EnKF applied to tissue was found. XD.

---

## 9. Observability

| ID | Title · authors · year | Venue / status · identifier | Content as recorded | Verification | Cited in |
|---|---|---|---|---|---|
| OB-01 | Measures of unobservability · Krener & Ide · 2009 | Proc. 48th IEEE CDC, pp. 6401–6406 (PEER-REVIEWED) · DOI 10.1109/CDC.2009.5400067 | unobservability index ν = 1/λ_min(W_o); estimation condition number κ = λ_max/λ_min; 1/κ "does not necessarily increase as new information" is added | SEC (via OB-02, OB-03); original not opened | DA, DDH, SPINE |
| OB-02 | Sensor placement for flapping wing model using stochastic observability Gramians · Boyacıoğlu, Babaei, Mamo, Bergbreiter, Daniel, Morgansen · v2 Jul 2024 | PREPRINT · arXiv 2310.00127 | symmetric central-difference empirical Gramian W = (1/4ε²)∫Φ_εᵀΦ_ε dt (Eqs. 5–7); suits "a data-based model with high dimensions"; stochastic caveat: process noise gives non-zero eigenvalues for unobservable systems (Sec. 2.4, citing Powel & Morgansen 2020); [det W]^{1/n} concave (citing Singh & Hahn 2005) | FT PDF (DDH); cited (DA) | DA, DDH |
| OB-03 | Optimal PMU placement for power system dynamic state estimation by using empirical observability Gramian · Qi, Sun, Kang · 2015 | IEEE Trans. Power Systems (PEER-REVIEWED) · DOI 10.1109/TPWRS.2014.2356797; arXiv 1405.6412 | discrete form with perturbation directions T_l and sizes c_m (Eq. 5); W = Σ_o W_o (Eq. 7) — per-sensor contributions additive; trace "cannot tell the existence of a zero eigenvalue"; check λ_min; applied to NPCC 48-machine system (n = 150) | FT (DDH) | DDH |
| OB-04 | Empirical model reduction of controlled nonlinear systems · Lall, Marsden & Glavaški · 1999 | IFAC 1999 | origin of continuous empirical Gramian | SEC; not opened | DDH |
| OB-05 | Hahn & Edgar 2002; Singh & Hahn 2005; Powel & Morgansen 2020 | — | discrete form; determinant measure; stochastic Gramian | SEC; not opened | DDH |
| OB-06 | emgr toolbox · Himpe · 2018 | Algorithms 11(7):91 · arXiv 1611.00675; v5.99 arXiv 2209.03833 | empirical Gramian implementation | cited (DA, DDH) | DA, DDH |
| OB-07 | Kang & Xu, unobservability index for PDEs | ar5iv 1111.5846 | observability preserved only by consistent discretisations (snippet) | SN (DA) | DA |
| OB-08 | Individual-state empirical observability | ar5iv 2304.14313 | per-state observability (snippet) | SN (DA) | DA |
| OB-09 | Unnamed paper citing Krener & Ide | arXiv 2006.07451 | used as a secondary source | cited (DA) | DA |
| OB-10 | Liu, Slotine, Barabási 2013 "observability of networks"; Lie-derivative rank conditions | — | not opened | named in gaps (DA) | DA |

DA wrote the Gramian formula from memory; DDH verified it against OB-02 and OB-03 (consistent up to normalisation).
No published application to a learned neural simulator or deformable objects was found (DDH, not exhaustive).

---

## 10. Computational origami and topology

| ID | Title · authors · year | Venue / status · identifier | Content as recorded | Verification | Cited in |
|---|---|---|---|---|---|
| OR-01 | Computing Flat-Folded States · Akitaya, Demaine, Ku · 2024 | 8OSME 2024 proceedings (PEER-REVIEWED) · erikdemaine.org/papers/FlatFolder_OSME2024/paper.pdf | isometric flat folding; facewise layer order Λ with transitivity, tortilla-tortilla, taco-tortilla, taco-taco (Λ_ik + Λ_jk + Λ_il + Λ_jl ≡ 0 mod 4) constraints, Theorem 1 equivalence to pointwise order; Thm 2 verification O(n³); Thm 3 implicit enumeration O(n³ + Σ t_i³ 2^{t_i}); Thms 4–6 ≤ 2^{n(n−1)} states, convex paper 2^{Ω(n²)} (exactly 2^{k²} with n = 4k), square 2^{Ω(n log n)}, 1×n stamps 2^{Θ(n)}; Ryujin 2.1 (5,773 faces) 453,998 variables, > 9·10⁸⁴ valid states, solved "within seconds or minutes"; Kawasaki–Justin (Sec. 2) | FT (TOP) | TOP |
| OR-02 | The Complexity of Flat Origami · Bern & Hayes · 1996 | SODA 1996, pp. 175–183 (PEER-REVIEWED) · researchr bib; OSTI 416799 | deciding flat foldability NP-hard (strongly NP-hard per Arkin et al.); layer order NP-hard | A (TOP, SFT) | TOP, SFT, INV |
| OR-03 | When Can You Fold a Map? · Arkin, Bender, E. Demaine, M. Demaine, Mitchell, Sethia, Skiena | arXiv cs/0011026 | one/some/all-layers simple folds; 1-D O(n) (Thm 3.5, Cor 3.6, Thm 3.7); orthogonal maps linear (Thm 5.2); orthogonal polygon weakly NP-complete (Thm 6.3); 45° creases weakly NP-complete (Thm 6.4) | FT ar5iv (TOP) | TOP |
| OR-04 | Box pleating is hard · authors not recorded · 2016 | LNCS 2016 · scripts.mit.edu PDF | NP-complete with gadgets of ≤ 25 layers | cited (TOP) | TOP |
| OR-05 | An Algebraic Approach to Layer Ordering Constraints · Ku, Terao & Terao; A Parameterized Algorithm for Flat Folding · Eppstein | 8OSME 2024; CCCG 2023 | linear-system variable fixing; FPT in ply and treewidth | SEC via OR-01 (not opened) | TOP |
| OR-06 | Flat-Folder (Ku 2022); Oripa / Orihime / Oriedita (Mitani 2008 algorithm) | github.com/origamimagiro/flat-folder; oriedita.github.io | solvers | cited (TOP) | TOP |
| OR-07 | Demaine & O'Rourke, Geometric Folding Algorithms, Ch. 11; Uehara [10]; Akitaya et al. 2015 | book; cited via OR-01 | pointwise layer order conditions; stamp counts; NP-hardness of finding a layer order | SEC (TOP) | TOP |
| OR-08 | Isometric folding of Riemannian manifolds · Robertson · 1977 | Proc. Roy. Soc. Edinburgh A 79, 275–284 (PEER-REVIEWED) · Cambridge record; MIT 6.849 L20 slides | fold set is an embedded even-valency graph; alternate angle sums π | search summary (TOP); M (SFT) | TOP, SFT |
| OR-09 | OEIS A000136 (stamp foldings), citing Koehler, J. Combin. Theory 5 (1968) 135–152 | oeis.org/A000136 | 1, 2, 6, 16, 50, 144, 462, 1392, 4536, 14060, 46310, 146376, 485914, 1557892, 5202690; no growth constant on the page | V (TOP); reproduced by own enumeration n = 1–9 | TOP, SPINE |
| OR-10 | FoldingAgent · Moriya, Raab, Vinker, Dekel · 2026 | "Accepted to SIGGRAPH Asia 2026" · arXiv 2609.00377 | infers parametric origami folding programs from video; PurelandFold benchmark; no numbers | AB (TOP) | TOP |
| OR-11 | Akitaya, Demaine, Ku, "simple folding is really hard" | no id | simple-fold hardness | A (SFT) | SFT |
| OR-12 | Kawasaki and Maekawa theorems | textbook (GFA) | |#M − #V| = 2 | M (TOP, SFT) | TOP, SFT |
| OR-13 | Wallner, Ruled and developable surfaces (TU Graz notes); Stein, Grinspun, Crane 2018 developability; Perriollat & Bartoli 2007 (BenCOS) / 2012 (CAVW, DOI 10.1002/cav.1478); Solomon et al. 2012 (SGP); Hua & Bo (arXiv 2004.09038); Fernández-Jambrina (arXiv 1904.04603); Kilian et al. 2008 (SIGGRAPH); Nash–Kuiper; Burago–Zalgaller / Krat | various | ruling theorem; developability; guiding rules; in-plane bunching explained by sub-resolution folds | V / A / M (SFT) | SFT |
| OR-14 | HANDLOOM · Viswanath et al. · 2023 | CoRL 2023 (PEER-REVIEWED, TOP) · arXiv 2303.08975 | learned tracer + over/under classifier (threshold 0.275); Reidemeister simplification | TOP: tracing unseen cables 40/48 (≈83%; abstract 85%), knot detection 69/90 (77%) vs SGTM 2.0 42/90 (Table 3), untangling 29/45 vs 19/45 (Table 5), knot tying 12/15 (Table 4); LCO: tracing 80% per cable with identical cables, 77% trace + knot detection (see §13) | FT ar5iv (TOP), AB (LCO) | TOP, LCO |
| OR-15 | Untangling Dense Knots by Learning Task-Relevant Keypoints (HULK) · 2020 | CoRL 2020 · arXiv 2011.04999 | full state estimation can be skipped | search summary (TOP) | TOP |
| OR-16 | KnotDLO | PREPRINT · arXiv 2506.22176 | knot tying planned in Reidemeister moves | search summary (TOP) | TOP |
| OR-17 | RoboHitch | PREPRINT · arXiv 2605.24394 | trackers drift once repeated crossings form | search summary (TOP) | TOP |
| OR-18 | Grasp Loop Signature · Mitrano & Berenson | arXiv 2403.01611 | topological loop signature reduces grasp search | search summary (TOP) | TOP |
| OR-19 | Sequential persistent homology (seqPH) | arXiv 2011.11693 | topology changes of deformable point clouds (apron case) | search summary (TOP) | TOP |
| OR-20 | Morse-theory cell decomposition of textile point clouds | arXiv 2405.17257 | topological-disk patches (5 clouds) | search summary (TOP) | TOP |

---

## 11. Medical / surgical registration, human mesh recovery and clothed humans

### MD-01 Image-to-Physical Liver Registration Sparse Data Challenge
- **Authors / year / venue:** Heiselman, Collins, Ringel, Kingham, Jarnagin, Miga; 2024; J. Medical Imaging 11(1):015001
  (PEER-REVIEWED). PMC10773576; doi 10.1117/1.jmi.11.1.015001.
- **Setup:** silicone phantom, 159 subsurface bead targets; 4 deformed states; 112 scenarios (28 patterns × 4 states;
  84 with 2 mm sinusoidal noise); coverage 20–44% (mean 31.7 ± 6.4%); largest target displacement after rigid removal
  11.9 ± 3.7 mm (max 15.5).
- **Findings (Table 2, TRE mm):** optimal rigid (oracle) 3.77 ± 2.40 (3.16); manual ICP 5.53; weighted ICP 7.73;
  V2S-Net 7.55 ± 5.28 (6.37); Jia 4.29; Heiselman FEM 3.08 ± 1.80 (2.72); Mestdagh 3.31; Ringel Kelvinlet 4.61. Only
  Heiselman beat the rigid oracle significantly (p = 0.048; Mestdagh p = 0.81). Coverage did not matter (p = 0.88;
  plateau beyond ~20%). Noise: Heiselman 2.50 → 3.34, Mestdagh 2.56 → 3.56, Ringel 4.02 → 4.80 (Table 3). Averaging
  Heiselman + Mestdagh fields 2.93 ± 0.75 (p < 0.001) (Sec. 4.7). Peripheral segments worst (Heiselman S6 4.19 vs ~2.5).
  Best methods reconstruct ~20 boundary control points on the unseen posterior surface (App. 7.6).
- **Relevance:** "estimate the hidden cause, not hidden points"; multi-model averaging helps; sim-trained learner loses
  (SPINE B). XD computes liver residual ≈ 26% of displacement (3.08/11.9).
- **Verification:** FT (XD). **Cited in:** XD, SPINE.

| ID | Title · authors · year | Venue / status · identifier | Content as recorded | Verification | Cited in |
|---|---|---|---|---|---|
| MD-02 | V2S-Net · Pfeiffer et al. · 2020 | MICCAI 2020 (PEER-REVIEWED) · arXiv 2005.14695 | CNN trained on ~80k FEM sims (~460k with flips); up to 3 forces ≤ 1.5 N, E = 2–5 kPa; validation error ~6 mm; in vivo patient 1 displacement 21.4 / error 5.7 mm, patient 2 28.3 / 4.8; most pose-sensitive in the challenge (p < 10⁻⁵) | FT ar5iv (XD) | XD |
| MD-03 | PIVOTS · authors not recorded · 2025 | PREPRINT · arXiv 2507.20337 | point-cloud net with deformation-aware cross attention; snippet lists V2S-Net 6.25–9.03 (column unverified) | AB (XD) | XD |
| MD-04 | Boundary-constraint-free liver model · Yang, Simon, Merrell, Linte · 2024 | PREPRINT · arXiv 2403.09964 | avoids specifying zero-displacement BCs and force locations | cited (XD) | XD |
| MD-05 | Automatic liver FEM boundary-condition identification · authors not recorded | Springer chapter doi 10.1007/978-3-319-46726-9_9 | search snippet only | SN (XD) | XD |
| MD-06 | Sliding-motion registration · Pace et al. (MIT) | csail PDF | piecewise-diffeomorphic deformation; alternates discrete sliding-boundary segmentation and continuous deformation | search summary (XD) | XD |
| MD-07 | EndoGaussian; EndoGS; SurgicalGaussian; JHU tool-occlusion paper | arXiv 2401.12561; 2401.11535; 2407.05023; 2503.04079 | tools masked; fill from other frames or regularise; EndoGS fails under "dramatic non-topological" changes | AB (XD) | XD |
| MD-08 | STIR · Schmidt et al.; STIR Challenge 2024; 2025 edition | arXiv 2309.16782; arXiv 2503.24306; arXiv 2607.12939 | ICG IR tattoos invisible in visible light; IR frames at start and end of clips; 2024 challenge 60 sequences × ~8 points, 2-D/3-D endpoint error; labels not dense in time | ar5iv (XD); prior notes (DS) | XD, DS, SPINE |
| MD-09 | ScoreHMR · Stathopoulos, Han, Metaxas · 2024 | CVPR 2024 (PEER-REVIEWED) · arXiv 2403.09623 | guided diffusion over pose; PA-MPJPE 3DPW 54.3 → 51.1 (classical 55.1), EMDB 78.7 → 76.6 (Table 2); acceleration error 3DPW 17.3 → 10.7–11.1, EMDB 23.7 → 11.9 (Table 4); H36M multiview MPJPE 52.8 → 44.7 (Table 3); no occlusion-specific numbers or calibration | FT (XD) | XD |
| MD-10 | HuManiFlow · Sengupta, Budvytis, Cipolla · 2023 | CVPR 2023 (PEER-REVIEWED) · ar5iv 2305.06968 | sample spread visible/invisible joints 3DPW 42.8/116.0 mm, 50% cropped 40.0/128.5; MPJPE-PA point → best of 100: 53.4 → 39.9, cropped 78.2 → 54.9; no calibration metric | FT (XD) | XD |
| MD-11 | ProHMR · Kolotouros et al. · 2021 | ICCV 2021 · arXiv 2108.11944 | conditional normalising flow; struggles under ambiguity (per ScoreHMR, not quantified) | cited (XD) | XD |
| MD-12 | CQF-HMR; ADHMR; DIMR | arXiv 2609.00995 (PREPRINT); arXiv 2505.10250; snippet only | probabilistic HMR not opened | not opened (XD) | XD |
| MD-13 | Clothed-human layer methods: DAMA; ReMu; ReLoo | arXiv 2605.21001; 2508.01381; 2409.15269 | DAMA layer order by positive normal offset; ReMu removes penetrations; ReLoo sorts samples by depth | SN (LRC) | LRC |
| MD-14 | AvatarAnyone; TERZI; single-camera try-on avatars (accepted TVCG); Inverse Garment Design with Visual Agents; MagicGarment; DiT-Garment | arXiv 2611.30777; 2611.38028; 2610.34223; 2610.15582; 2610.19623; 2609.18510 | worn-garment reconstruction / dynamics, listing summaries | LS (LRS2) | LRS2, SOTA (DiT-Garment) |
| MD-15 | Can you see what you feel? · Xiao, Bi, Jia, Wei, Adelson · 2016; Bi, Jin, Nienborg, Xiao | J. Vision 16(3):34 (PEER-REVIEWED); J. Vision | humans use folding and colour cues to match fabric appearance to feel; multi-frame motion matters for stiffness judgement; no work on human estimation of hidden folded layers | PDF / search-level (XD) | XD |
| MD-16 | ClothCap · Pons-Moll et al. · 2017 | SIGGRAPH 2017 | multiview 4-D clothing, layered body + cloth | M (SFT) | SFT |
| MD-17 | EM sensors under clothing vs Vicon · authors not recorded · 2025 | 3DBODY.TECH 2025 abstract | spatially varying EM distortion hurts calibration | AB (DS) | DS |

---

## 12. Datasets and benchmarks

### DB-01 VR-Folding (from GarmentTracking, CS-01)
- CVPR 2023 (PEER-REVIEWED); Hugging Face `robotflow/vr-folding`, MIT licence, 501 GB, zarr per-frame fields
  `cloth_verts (4434,3)`, `cloth_nocs_verts`, `grip_vertex_id`, `hand_pose (25,3)`, 30,000-point clouds; 3,327 downloads
  last month (DS, 3 Dec 2026).
- Humans in VR (HTC Vive Pro + Noitom Hi5 per paper) drive Unity + Obi; 4-view RGB-D re-rendered offline; 9,767 videos,
  ~790K frames; flattening 5,871 videos / 585K frames, folding 3,896 / 204K; Shirt folding 989 instances / 993 videos /
  66,830 frames (Supp. Tab. 4); 10 FPS; split 0.8/0.1/0.1 by instance; static frames removed at inference; no per-vertex
  visibility label; two-tone texture (CS-36); some clips unstable (CS-36).
- Simulator settings: PH-01. Project usage: 225-particle FPS subsample; median spacing 0.0396 m (dev), 0.0436 (test),
  0.0409 (test_all) (SOTA). Hidden ground truth: yes (simulated).
- Verification: FT (SOTA, LCO), HF card (DS). Cited in: nearly every note.

### DB-02 ClothCastBench (from CS-05)
- PREPRINT; 10,000 simulated dual-arm Franka episodes (2,500 each sheets, T-shirts, shirts, pants; "T-shirt,
  long-sleeve, pants, square sheet" in DS); 10 fabric classes; 3 scripted programs; mass-spring (PhysTwin kernels) +
  Blender EEVEE; 256×256 RGB-D at 10 Hz; mesh and layered labels every frame (face id + barycentric coordinates);
  9,484 / 516 split; real part 418 WidowX + D455 episodes (334/84) with no mesh; no arm–cloth contact (grasp springs).
- **Disagreement:** layered GT depth is "up to 5 layers below each pixel" in the main text and 6 surfaces in the
  appendix (DS); the model's own LDI represents up to 4 surfaces (LRC, LRS2, LWM).
- **Release:** "ClothCastBench is released" but no URL in the text (LRC, LRS2, DS); licence not stated.
- Verification: FT (LRS2, DS). Cited in: SPINE, LRC, LRS2, LWM, DS.

| ID | Dataset (venue, status) | Capture / GT | Hidden-layer GT? | Size / access (as recorded, checked 3 Dec 2026) | Verification | Cited in |
|---|---|---|---|---|---|---|
| DB-03 | ClothesNet (ICCV 2023, PR) · arXiv 2308.09987 | 3-D garment model repository + sim envs; meshes, boundary lines, keypoints | sim only | ~4,400 models, 11 categories (CVF HTML abstract says ~4,000); site not opened | abstract (DS) | DS |
| DB-04 | CLOTH3D (ECCV 2020, PR) | synthetic clothed humans | sim (worn) | mesh source for VR-Folding / GarmentNets; prior knowledge, not re-verified | MEM (DS) | DS, SOTA |
| DB-05 | CLOTH4D (CVPR 2023, PR) · GitHub AemikaChow/CLOTH4D | CLO + Mixamo | sim (worn) | 1,000 outfits, >100,000 meshes, 289 actions; 30k subset; sources on request | CVF page (DS) | DS |
| DB-06 | 4D-DRESS (CVPR 2024, PR) · arXiv 2404.18630 | real 106-camera dome (53 RGB + 53 IR, 12 MP, 30 FPS); 80k-face scans; 6-class vertex labels | **No** — inner layers "always hidden"; eval counts visible vertices only | 64 outfits, 520 sequences × 150 frames, 78k frames; 96.8% frames need no manual fix | FT HTML (DS) | DS |
| DB-07 | ActorsHQ / HumanRF (ACM TOG 2023, PR) · arXiv 2305.06356 | real 160 cameras × 12 MP | No | 8 actors, 16 sequences, 39,765 frames | PDF (DS) | DS |
| DB-08 | Flat'n'Fold · arXiv 2409.18297 (PP); Glasgow research data 1881 | real synchronized MV RGB-D, humans and robot; point clouds, actions; GT for grasp points and subtasks; no mesh | partial (cross-view) | 1,212 human + 887 robot demos, 44 garments, 8 categories, ~2 TB, CC BY 4.0, published 24 Feb 2025; **request only** (only readme.txt downloadable) | page + abstract (DS, LRC) | DS, LRC, INV (J8: request draft unsent, link expired) |
| DB-09 | ClothPose / GarmentTwin (ICCV 2023, PR) | real RGB-D manipulation replayed in sim and fitted | indirect (fitted) | 600 garments, 10 categories, 30K frames, 2K clips; GitHub README "Dataset: Coming soon" | page (DS) | DS, SOTA |
| DB-10 | RGBench (AAAI 2026, PR per BRIEF) · arXiv 2511.06434; HF `RGBench/RGBench-Cloth-Sim2Real-v1` | real Piper bimanual + 1 RealSense D455; segmented world-frame point clouds, calibration, joint/EE CSVs, sim meshes | No | ~100 eval samples, 9 garments (2 excluded), 7.11 GB, 6,000+ meshes, CC BY 4.0 data / MIT code; live (viewer errors on images); argues particle simulators can explode for garments | HF card (DS), SN (PM) | BRIEF, PM, DS, SPINE, INV |
| DB-11 | DOT (ICCP 2024 / TPAMI special issue, PR) · arXiv 2308.13678; GMU Dataverse doi 10.13021/orc2020/XXLVXM | real time-multiplexed MV with UV cameras (prior notes: 33 UV cameras); UV-fluorescent dye invisible in normal light | No hidden layers in folds (white silk swung/shaken/blown/stretched) | ~200 sequences (TrackDeform3D counts 220, 20 min); CC0 1.0, v29; C01–C30 archives (802.8 + 656.9 + 687.3 MB) added 21 Jan 2025, H01–H60 Aug 2024; project banner still says "Cloth will be ready soon" — C = cloth unconfirmed | Dataverse + page (DS) | BRIEF, DS, INV |
| DB-12 | cloth-var: "Same Action, Different Outcome: Variability in Dynamic Cloth Manipulation" · Dadgostar, Alenyà, Borràs (IRI) · 7 Oct 2026 · PP · arXiv 2610.10801; cloth-var.github.io (not opened) | real OptiTrack 100 Hz, 19 markers per cloth, ZED 2i 30 Hz, 2 Franka FR3; sim twins for 4 simulators | No | 269 rollouts, 27 configs; wool 400 g/m², satin 100, chiffon 76 (0.7 × 0.5 m); 4 tasks (swing-place, dynamic fold, linear join, swing join) × 10 repeats; real dispersion 1.2–118 mm (96×); variance share cloth 61%, task 10%, speed 6%; task 2 dynamic fold: brown wool 7–12 mm, light cloths 55–118 mm, landing error 7–41 cm; sensing floor 2–4 mm (no regrasp), 12–27 mm (regrasp), task floors ≤ 2.1 mm and < 1 mm; robot repeatability < 0.4 mm; calibrated marker error Clothilde 37–48 mm, Isaac Lab PhysX 70–78, Genesis PBD 82–90, Newton VBD 79–94; "No simulator reproduces real variability magnitude or ordering"; variability "in most cases 1 to 3 orders of magnitude" above robot repeatability and sensing noise | AB (LRS2), FT HTML (DS, PS2) | SPINE, LRS2, DS, PS2 |
| DB-13 | Coltraro et al., Tracking cloth deformation (IJRR 2025, PR) · DOI 10.1177/02783649251317617; Zenodo 14644526 | real mocap keypoints | No | 120 recordings; cotton, denim, wool, polyester; A2 and A3 sizes; shaking, twisting, collisions, hits, self-collision; live | page (DS) | DS |
| DB-14 | TrackDeform3D (PP) · arXiv 2603.17068; roahmlab GitHub | real 1 RGB-D 30 Hz, 2 Franka, markerless; keypoints from own pipeline (no independent GT); assumes no occlusion | No | ~110 min, 1,320 sequences of ~5 s; Table I fabric edge error 2.99 mm, Chamfer 7.52 mm; part of data "future release" | FT HTML (DS) | DS |
| DB-15 | GarmentLab (NeurIPS 2024, PR) · garmentlab.github.io | Isaac Sim, PBD + FEM; real-to-sim asset pipeline | sim | ClothesNet garments; 20 tasks in 5 groups [prior notes]; real benchmark page gives no GT | page (DS); FT (MR2) | DS, MR2 |
| DB-16 | ICRA 2024 Cloth Competition (IJRR 2026 per MBZUAI record / arXiv comments) · arXiv 2508.16749; airo.ugent.be | real ZED 2i 2208×1242, 2× UR5e | No | 679 episodes, 34 garments; coverage metric; winner 0.60 average coverage; 11 teams, 176 live trials; coverage 0.35–0.60; grasp success 0.70 shirts, 0.53 towels; 71 of 505 dataset trials have grasp failures | FT HTML (DS, MR2) | DS, MR2 |
| DB-17 | Household Cloth Object Set (Garcia-Camacho et al., RA-L 2022, PR) · arXiv 2111.01527 | real object set + RGB-D scans | No | 27 objects | abstract (DS) | DS |
| DB-18 | FoldNet++ dataset (CoRL 2026 per arXiv comment) · arXiv 2609.12433; pku-epic.github.io/FoldNetXX (not opened) | synthetic, Style3D physics, Blender rendering; 3 views (head + 2 wrists, simulated D405 320×240 / 320×180); 24-D actions; vertex-indexed semantic keypoints | not stated (meshes/depth not stated as released) | 120K episodes, 1K T-shirts, 1K environment assets, 6 embodiments | FT HTML (LRS2) | LRC, LRS2, DS, MR2 |
| DB-19 | aRTF Clothes (Lips et al., PP) · arXiv 2401.01734; github tlpss/synthetic-cloth-data | real images in 14 household scenes; 2-D keypoints | No | 1,896 images (Table I sums to 1,886); sim-to-sim 82.1 mAP / 6.8 px vs sim-to-real 64.3 / 18.1; T-shirt 81.8 → 58.2, towel 84.7 → 83.2, shorts 79.8 → 51.4; real-only 59.8/16.8; sim + real 74.2/8.7; T-shirt meshes: Cloth3D 43.4 vs procedural 54.3 vs undeformed 53.8; textures: PolyHaven 54.3, procedural 49.0, uniform 35.1 | FT HTML (DS) | DS |
| DB-20 | SimWeaver (PP) · arXiv 2606.15338; simweaver.github.io | sim pipeline for zero-shot RGB sim-to-real | sim | 6,000+ assets, 5 tasks; authors' claims: silk grasp real-data baseline vs SimWeaver texture shift 13.0% vs 100%, lighting 69.6% vs 100%, rotation 8.7% vs 100%; without sensor-aware augmentation 0% on all 5 tasks; DP3 0/5; Isaac Sim 0%, Newton VBD 0% (77.5% penetration); "Code & Assets: coming soon" | project page (DS) | DS |
| DB-21 | FabricBench · arXiv 2611.31577 (23 Nov 2026, PP) | 6 bimanual tasks, 10,000 sim assets, contact-driven simulator | policy benchmark only | best policy 77% average; ≤ 36% long-horizon T-shirt folding; 6–14% under most deformed starts | LS (LRS2) | LRS2 |
| DB-22 | RoboFolDeX · arXiv 2609.10243 (PP) | real robot, 2,000+ h, 20+ tasks, 10+ embodiments | none stated | — | LS (LRS2) | LRS2 |
| DB-23 | RFW-S · arXiv 2611.23056 (PP) | 83k simulation-verified deformable assets | assets, not trajectories | — | LS (LRS2) | LRS2 |
| DB-24 | ClothDojo · arXiv 2611.01190 (31 Oct 2026, PP) | sim bimanual flattening/folding generation; fold-quality score | not stated | not opened | LS (LRS2, LRC) | LRC, LRS2 |
| DB-25 | RoboCloth · arXiv 2610.21090 (PP) | 500 real cloth materials × ~580 camera-light configurations (reflectance) | appearance only | not a manipulation dataset | LS (LRS2, DS) | LRS2, DS |
| DB-26 | SoftGym (CoRL 2020, PR) | NVIDIA FleX | sim | [prior notes] | MEM (DS) | DS |
| DB-27 | DaXBench (ICLR 2023 oral, PR) · arXiv 2210.13066; GitHub AdaCompNUS/DaXBench | JAX differentiable sim | sim | 9 tasks (rope, cloth, liquid); Apache 2.0; some algorithms "pending" | page (DS) | DS |
| DB-28 | Cloth Funnels data (ICRA 2023) · github real-stanford/cloth-funnels | SoftGym PyFlex fork; HDF5 | sim | 200-instance long-sleeve eval set; script URLs not checked | GitHub (DS) | DS |
| DB-29 | LeRobot `unitreeh1_fold_clothes`; `aloha_static_towel` (HF) | real teleop; joints only | No | 38 episodes / 19,000 frames, 50 FPS, 2 × 1280×720, Apache-2.0; 50 episodes / 25,000 frames, 4 × 640×480 | HF (DS) | DS |
| DB-30 | Open X-Embodiment cloth subsets (UTokyo PR2 tabletop; `usc_cloth_sim`) | mixed; actions only | No | 192 train / 48 val; ~250 MB sim | TFDS / HF (DS) | DS |
| DB-31 | DROID (RSS 2024, PR) · arXiv 2403.12945 | real Franka, 564 scenes, 86 tasks | No | 76k trajectories, 350 h; laundry room one example scene | page (DS) | DS |
| DB-32 | HOI4D (CVPR 2022) · arXiv 2203.01577; ARCTIC (CVPR 2023); DexYCB | egocentric / mocap; rigid + articulated | No cloth | not relevant | page / prior knowledge (DS) | DS |
| DB-33 | TrackDLO / CDCPD data | rope; marker centroids / Blender sim | — | CC BY (TrackDLO) [prior notes] | MEM (DS) | DS |
| DB-34 | Clothilde and Napkin datasets (CloSE evaluation) | — | — | Clothilde 46, Napkin 204 samples | FT (LRS2) | LRS2 |
| DB-35 | Other benchmark sets named with numbers: LA-CATER (OPNet), 3DPW / EMDB / H36M (HMR), nuScenes val (IMM-MOT), PointOdyssey / RoboTAP / DAVIS / Kinetics (trackers), DeformingThings4D (OcclusionFusion), Hamlyn (DefSLAM), AiM-Track (TrackCast), ParticleWorlds (GPWM), DefO-Garment (DefO-Flow), PurelandFold (FoldingAgent), READY (GausSim) | see the method entries | — | — | — | various |
| DB-36 | SOTA2 aggregator, "folding on VR-Folding 1.0 test" | sota2.com | lists top VR-Folding folding A3 84.7 (shirt) / 75.9 (pants), tagged 2024.05, "probably Guided Deformation Prior" — **unverified secondary data** | web (LRC) | LRC |

---

## 13. Entries where notes disagree

| # | Entry | Disagreement (both versions recorded) | Notes |
|---|---|---|---|
| 1 | PH-01 VR-Garment gravity | "gravity 3 m/s² for all tasks" (PS2, L404) vs −3 only during loading and an automatic grasp routine, then −9.81 "gravity restored" (OD verification note, lines 401/439/596/628; scene file −9.81) | OD and SPINE A4 adopt the correction; PS2's inference that VR-Folding over-states slip loses its main premise |
| 2 | PH-01 / DB-01 hardware | paper: HTC Vive Pro + Noitom Hi5; repo README: VIVE Tracker 3.0 + VRTRIX gloves | PS2; repo not confirmed as the recorder of the released data |
| 3 | CS-11 MEDOR venue | CoRL 2022 (LCO) vs RSS 2022 (MR2, SFT) | unresolved in notes |
| 4 | LD-02 PGND venue | RSS 2025 (LCO) vs "no venue shown on the arXiv page" (LWM) | unresolved |
| 5 | CS-05 ClothCast authors | last author "Zhu-Tian" (LRC, LWM) vs "Zhu-Tian Chen" (LRS2) | likely the same person; recorded as given |
| 6 | CS-05 / DB-02 ClothCast layers | model LDI up to 4 surfaces / 3 hidden layers (LRC, LRS2, LWM, SOTA) vs GT "up to 5 layers below each pixel" (main text) and 6 surfaces (appendix) (DS) | model capacity vs GT labels; DS flags the paper's own 5 vs 6 inconsistency |
| 7 | CS-06 ClothCode rollout and gain | LCO: free rollout 1.822 vs 0.730 cm (oracle); LRS2: T-shirt 0.725 Oracle vs 1.654 Free; T-shirt dynamics 0.674 (Tab. I/IV per LRC/LRS2) vs 0.725 (Tab. I Oracle per LRS2); 26.6% claim vs fabric pair 0.890/1.384 (≈36%) | INV contradiction 44; LGT uses the T-shirt pair 1.21 vs 1.97 cm |
| 8 | CS-07 UniClothDiff dataset size | 200K (introduction) vs 500K (Sec. IV-C) in the paper (LRC); LGT "about 500K" | inconsistency inside the source |
| 9 | LD-01 In-Context WM ratio | text "approximately 20 times" vs table 16.5× (LRS2) | inside the source |
| 10 | OR-14 HANDLOOM numbers | TOP: tracing unseen cables 40/48 (≈83%; abstract 85%), knot detection 69/90 (77%); LCO: tracing 80% per cable with identical cables, 77% trace + knot detection | different experiments or readings; TOP read full text |
| 11 | CS-08 ClothAtlas p90 | 25.6 vs 36.1 mm (main evaluation) vs 24.8 vs 35.5 mm (Table I clean) | VER: both correct, different protocols |
| 12 | CS-02 Guided Deformation Prior | 78.0% vs 78.8% Shirt A5 flattening (text vs table); its table's GarmentTracking Top-flattening numbers differ from the original paper | inside the sources (LCO, SOTA) |
| 13 | PT-03 BootsTAP | "+5 to +6 AJ" domain gain (LGT) vs same-architecture ablation +1.2 AJ DAVIS / ≈+2 AJ Kinetics (VER) | VER verdict PARTLY |
| 14 | ET-11aa Hagedorn 2005 | LFT attributes the √(ρ + (1−ρ)/M) formula to Hagedorn; VER: CLAIM NOT IN PAPER | OD C1 states the formula is generic, "not from Hagedorn 2005" |
| 15 | ET-07i MNMEF | LGT: beats LETKF on L96, KS and L63; VER: abstract names L96 and KS only | PARTLY |
| 16 | GP-01 SDA likelihood | LFT: Σ_y + (σ²/μ²)Γ; VER: Σ_y + (σ(t)²/μ(t)²) A Γ Aᵀ | PARTLY |
| 17 | ET-11l Poterjoy LPF | LFT drops the constant α in the local weight product (VER) | PARTLY |
| 18 | Six LFT identifiers | EnKS 2000 DOI, QCEFF DOI, Daum–Huang 2007 DOI, Wyffels & Campbell DOI, RBMCDA DOI, FlowDAS arXiv id were WRONG; corrected values given in ET-11a, ET-11r, ET-11o, ET-11u, ET-09g, GP-04 | VER §1a |
| 19 | ET-03 Farchi et al. 2021 venue | DA: "later published in QJRMS — venue not shown on the page read"; VER: QJRMS doi 10.1002/qj.4116 | resolved by VER |
| 20 | RM-04 arXiv 2608.19490 | MTS: pi0.5 laundry study with cloth dropped at basket edge (snippet); MR2: title is "Fine-tuning VLAs with self-demonstrated generative control…", only task "Pick up laundry and place in basket" | MR2 correction 1 |
| 21 | RM-17 Lips et al.; CS-14 simulator-in-the-loop | MTS quoted from snippets; MR2 confirmed from the PDF (Lips Table I; 42.2 → 0.8 cm in App. C.3, 18/20 seeds) | resolved by MR2 |
| 22 | RM-03 Gemini Robotics | MTS snippet "could not fold a dress"; MR2: 0% zero-shot, 44% with in-context learning (9 trials) | resolved by MR2 |
| 23 | DB-03 ClothesNet size | ~4,400 models vs ~4,000 (CVF HTML) | inside sources |
| 24 | DB-19 aRTF size | 1,896 images vs Table I sum 1,886 | inside source |
| 25 | DB-11 DOT cloth archives | Dataverse lists C01–C30 archives; project banner "Cloth will be ready soon" | unresolved |
| 26 | PT-27 TAO-Amodal | 833 vs 880 categories (two versions) | inside source |
| 27 | PH-02 Blanco-Mulero units | not stated on page; PM, PS2, DS assume metres (→ "6–17 cm") | assumption flagged in all three notes |
| 28 | PH-03 PhysTwin venue | "listed ... as ICCV 2025" (LRC) / "I believe ICCV 2025, not verified" (PM) | unconfirmed |

---

## 14. Sources searched but not accessible

| Source | What happened | Note |
|---|---|---|
| De Gusseme et al. 2025, IJARS 22(2) (competition-winning towel folding with vision + touch) | SAGE returned 403; repository page gave only the abstract; "28% flawless" snippet unverified | MR2 |
| arXiv author page for P. Fua (arxiv.org/a/fua_p_1) | returned 404 | LRS2 |
| AAAI 2026 OJS article 38894 (cloth simulator, "20% reduction ... 3× faster") | blocked by bot protection | PS2 |
| UKF data assimilation for augmented liver surgery, IJCARS 2020 (doi 10.1007/s11548-020-02188-x) | full text paywalled | XD |
| Kuznetsov et al. NCEP seminar abstract | page now returns 404 (seen as snippet) | DA |
| Bartoli et al., Shape-from-Template, TPAMI 2015 | paywalled / closed access | SFT |
| Bocquet & Sakov 2014 (IEnKS); Khare et al. 2008 (full text) | paywalled | VER |
| Guided Deformation Prior code github.com/liren2515/GarmentFolding | 404 on 3 Dec 2026 | SOTA |
| ClothCastBench release | paper says released; no URL anywhere in the HTML incl. references | LRC, LRS2, DS |
| Rasheed et al. TPAMI 2022 cloth-cloth friction table | not accessed | PS2 |
| RGBench Hugging Face viewer | dataset viewer errors on images (data itself live) | DS |
| Flat'n'Fold data | request only; earlier project draft request unsent because the "SharePoint link ... has expired" | DS, INV |
| Ijaz et al. 2023 bending-length chart | values not extractable (implausible axis) | PM |
| Neural-correlation PDFs (Brown 2005, arXiv 2011.02952, 1803.00314) | binary PDF, text not extractable | DDH |
| Probabilistic Retrofitting Table 7 and spread/skill appendix | fetch cut off | DDH |
| Gontijo-Lopes et al. per-category correlation numbers | only in figures | LWM |
| DefO-Flow Fig. 8(b) occluded-region error | values only graphical | LRS2 |
| Superfloe paper gains; Physics-IQ solid-mechanics categories; pi0 Fig. 13 (read approximately from the rendered figure in MR2) | numbers only in figures | DA, LWM, MTS/MR2 |
| KalmanNet table dimensions | PDF not text-extractable | VER |
| ClothCast appendix tables S6–S9 (last 13.5k characters) | not read in LWM and DS | LWM, DS |

## 15. Named in a brief but never opened

These were named in an assignment brief, in the project brief, or as requested items in a note, and the note records
that they were not opened (so no facts about them are in this database beyond their names).

| Item | Where named / reported unopened |
|---|---|
| "Unifying Correspondence, Pose and NeRF…" (title given in an assignment as VR-Folding's source) | LRC: corrected to GarmentTracking; other title not verified |
| DiffCloth, C-IPC, Genesis, GausSim, Spring-Gaus, neural subspaces (simulators named in the PM brief) | PM: not checked; PS2 later opened GausSim only; C-IPC, DiffCloth, Warp/Newton, ARCSim, MPM cloth, Spring-Gaus, reduced-order not opened |
| KES-FB4 MIU values for jersey; cloth–table friction; inter-layer slip measurements | PM, PS2: not found |
| SPPT/SKEB, RTPS, Houtekamer et al. 2009 comparison, Brajard et al. 2020/2021, Gottwald & Reich 2021, Bonavita & Laloyaux 2020 numbers, original Kuznetsov/Ide/Jones and Salman papers, Liu–Slotine–Barabási 2013 | DA gaps (some later covered at abstract level in VER §3) |
| "Lagrangian flow matching", "probabilistic graph network simulator" (exact names requested) | DDH: no paper with that exact name found |
| HOOD, ContourCraft, GausSim, PhysTwin, AdaptiGraph, 3D-IntPhys, DINO-WM, Dynamic 3D Gaussian Tracking for GBND, MeshGraphNets successors | LWM gaps |
| Score-based Data Assimilation successors, "diffusion as a filter", trajectory diffusion, amodal completion by diffusion | LWM gaps |
| SpeedFolding, ClothFunnels, FlingBot, DextAIRity, Cloth-Splatting, GarmentLab policies | MTS (round 1) did not open them; MR2 later opened all six |
| pi0.5 paper; Gemini Robotics 1.5 | MTS, MR2: not opened |
| Doumanoglou T-RO 2016 and ECCV 2014 Active Random Forests | MR2: downloaded / not mined |
| "Garment tracking with diffusion", "GaussianGarment", "UniGarment" (names in the SOTA brief) | SOTA: no paper with VR-Folding results under these names; "UniGarment" appears to be an unarXived GarmentLab variant |
| DynamicFusion, VolumeDeform (partly), SurfelWarp, Endo-Depth, Deform3DGS limitations, Haouchine and Suwelack liver papers, statistical shape model + Kalman | XD gaps |
| Tang & Tomizuka SPR, ClothFunnels (LCO round), PhysGaussian, Dynamic 3D Gaussians, DiffCloth | LCO gaps |
| Discrete-shell shape spaces (Heeren / Rumpf / Wardetzky) and latent garment spaces | TOP gaps |
| HermiteTwin, 2606.24552 (round 1), 2602.24043, AIM, EgoPhys full texts | LRC gaps |
| TrackCast, ViTrust, GPWM, PointCast, LaGarNet, MorphTwin, FabricBench full texts; cloth-var dataset URL | LRS2 gaps |
| FoldNet++ project page; ClothCode anonymous repository | LRS2 gaps |
| ClothesNet, 4D-DRESS, ActorsHQ, cloth-var, Blanco-Mulero sites | DS: links not opened |
| V-JEPA 2 paper (arXiv 2506.09985) | LWM: not opened |
| ParticleFormer full text, Hu et al. (CČC, IJRR 2026) | covered only in earlier project notes; not re-opened in this round (BRIEF "already covered" list) |
