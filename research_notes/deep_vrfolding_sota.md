# VR-Folding / GarmentTracking: deep state-of-the-art study

Written 3 Dec 2026 (research agent). Written incrementally; sections marked (in progress) were not finished.

Tags: **[V]** read in full text (PDF/HTML), **[A]** abstract / landing page only, **[M]** from memory, not
checked. Local repo facts are marked **[repo]** with the file.

---

## 1. GarmentTracking (Xue et al., CVPR 2023, arXiv 2303.13913) [V]

Source: https://arxiv.org/abs/2303.13913 (v2, 15 Apr 2025, 18 pages incl. supplement), read in full.

### 1.1 Dataset (VR-Folding) and recording system (VR-Garment)
- VR headset (HTC Vive Pro) + Noitom Hi5 gloves; Unity + **Obi** particle cloth simulation. Volunteer grasps/releases any
  surface point when two virtual fingertips touch the cloth. Deformed mesh + hand poses saved every frame, then
  **re-rendered offline as 4-view RGB-D** with masks and meshes carrying NOCS labels (Sec. 3.1, Fig. 1). [V]
- Garments from **CLOTH3D**; 4 categories: Shirt, Pants, Top, Skirt. "Shirt" here is CLOTH3D's *Tshirt* category
  (GarmentNets shows instance `00557_Tshirt_5897` under the label "Shirt", 2104.05177 Fig. 5) and contains short- and
  long-sleeve garments (folding rules in Supp. A.1.2). [V]
- Totals: 9,767 videos, 790K frames; Flattening 5,871 videos / 585K frames, Folding 3,896 videos / 204K frames. [V]
- Per category (Supp. Tab. 4), **Shirt Folding: 989 instances, 993 videos, 66,830 frames** (~67 frames/video);
  Shirt Flattening 1,037 inst / 2,145 videos / 243K frames. Pants folding 1,551 videos; Top 889; Skirt 463. [V]
- **10 FPS** rendering. Split 0.8/0.1/0.1 **by instance** (test garments unseen). [V]
- Folding protocol for Shirt: 2 bimanual pick-and-place actions (short sleeve: fold in half left-right, then
  up-down) or 3 (long sleeve: two sleeves in, then trunk). [V]
- Static frames (no garment movement) are **removed at inference**; only moving frames are tracked (Supp. B.4). [V]
- Visibility: the paper defines no per-vertex visibility label. Input is the **union of 4 camera views** (masked
  RGB-D back-projected and merged), so their "observed" set is much larger than one top-down camera. Hidden parts in
  their setting are essentially only the inner layers of folds (and cloth under hands / against the table). [V]
- Units: metres (errors reported in cm). Our converter confirms this: median nearest-neighbour spacing of 225 FPS
  particles on frame 0 is **0.0396 m dev / 0.0436 m test / 0.0409 m test_all** (range 2.4-5.6 cm), computed with
  `experiments/vrf_convert.py` [repo]. So **1 spacing ~= 4.1 cm** and our hidden median 0.67 spacings ~= **2.7 cm**.
- Mesh resolution: not stated in the paper. The method samples **6,000 points** from the canonical mesh and **4,000
  points** from the partial cloud per frame (Sec. 5.1). Our 225 particles are an FPS subsample of mesh vertices. [V][repo]

### 1.2 Task and method
- Task: **category-level garment pose tracking**: given a point-cloud sequence, output full garment geometry
  including occluded parts, with dense correspondence (NOCS coordinate per point) in every frame. Online. [V]
- Init: first-frame per-point NOCS of the partial cloud + a "rough canonical shape" (mesh points in NOCS). Two
  settings: **GT** (ground-truth first frame and GT canonical mesh) and **Pert.** (global NOCS scale [0.8,1.2]^3,
  offset [0,0.1]^3, per-point Gaussian 0.05, mesh scale [0.8,1.2]^3). [V]
- Stage 1, NOCS predictor: sparse ResUNet3D (FCGF / MinkowskiEngine) per-point features on the raw coloured point
  cloud of the current and previous frame; one-layer self- and cross-attention (PTTR "RAM"); **previous-frame
  predicted NOCS used as positional embedding** of previous-frame points (Eq. 1); per-axis 64-bin classification of
  NOCS (cross-entropy). Only **two frames** are seen per step (no longer history). [V]
- Stage 2, NOCS refiner: PC refiner refines NOCS logits per point; Mesh refiner predicts only a **global scale +
  offset** of the canonical mesh (enabled only for frame 1 in Folding, first 15 frames in Flattening). [V]
- Stage 3, warp field: per-point features **scattered into a 32^3 canonical-space volume** at the predicted NOCS
  position (max-pool), 3-D UNet, then an implicit MLP w(p; V) maps any canonical query point p to its task-space
  position. **This is the whole occlusion mechanism**: a hidden vertex is a canonical query point whose task-space
  position is regressed from the volume features of *visible* points that landed nearby in canonical space (and
  the UNet's receptive field). There is no explicit layer reasoning, no physics, no uncertainty. [V]
- Training: L2 on warp field, CE on NOCS; two consecutive frames; 150 epochs, 1-3 days on one RTX 3090. 15 FPS. [V]

### 1.3 Metrics (Sec. 5.2) [V]
- **D_nocs**: per-point L2 between predicted and GT NOCS of the *observed* points (unit-cube canonical space).
- **D_chamf**: Chamfer distance (cm) between reconstructed and GT mesh points in task space.
- **D_corr**: per-point L2 distance (cm) in task space between predicted mesh and GT mesh, where correspondence is
  **nearest neighbour in NOCS** (each predicted point finds the GT point with the closest NOCS label). Averaged
  per frame, then over frames. Covers **all** surface points (visible + hidden), not hidden only.
- **A_d**: share of **frames** whose D_corr < d (A3cm, A5cm for Folding; A5cm, A10cm for Flattening). Introduced
  because the per-frame D_corr distribution has very large variance; the mean is dominated by worst frames.

### 1.4 Numbers (Tab. 1, VR-Folding test, unseen instances) [V]

| Category | Method | Fold A3cm | Fold A5cm | Fold Dcorr (cm) | Fold Dchamf (cm) | Fold Dnocs | Flat A5cm | Flat A10cm | Flat Dcorr | Flat Dchamf | Flat Dnocs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Shirt | GarmentNets (per frame) | 0.8% | 21.5% | 6.40 | 1.58 | 0.221 | 13.2% | 59.4% | 10.54 | 3.54 | 0.135 |
| Shirt | GT-Tracking, GT init | 29.8% | 85.8% | **3.88** | 1.16 | 0.051 | 30.7% | 83.4% | 8.63 | 1.78 | 0.105 |
| Shirt | GT-Tracking, Pert. init | 29.0% | 85.9% | 3.88 | 1.18 | 0.052 | 25.4% | 81.6% | 8.94 | 1.85 | 0.109 |
| Pants | GarmentNets | 16.2% | 69.5% | 4.43 | 1.30 | 0.162 | 1.5% | 42.4% | 12.54 | 4.19 | 0.185 |
| Pants | GT-Tracking GT | 47.3% | 94.0% | 3.26 | 1.07 | 0.039 | 31.3% | 78.2% | 8.97 | 1.64 | 0.113 |
| Pants | GT-Tracking Pert. | 42.8% | 93.6% | 3.35 | 1.10 | 0.039 | 30.7% | 76.9% | 9.55 | 2.71 | 0.143 |
| Top | GarmentNets | 10.3% | 53.8% | 5.19 | 1.51 | 0.148 | 21.6% | 57.6% | 9.98 | 2.13 | 0.174 |
| Top | GT-Tracking GT | 37.9% | 85.9% | 3.75 | 0.99 | 0.051 | 36.5% | 69.0% | 9.41 | 1.59 | 0.113 |
| Top | GT-Tracking Pert. | 36.6% | 86.1% | 3.76 | 1.00 | 0.051 | 33.5% | 68.1% | 9.61 | 1.62 | 0.116 |
| Skirt | GarmentNets | 1.1% | 30.3% | 6.95 | 1.89 | 0.239 | 0.1% | 7.9% | 18.48 | 5.99 | 0.287 |
| Skirt | GT-Tracking GT | 23.5% | 71.3% | 4.61 | 1.33 | 0.060 | 5.4% | 39.4% | 16.09 | 2.02 | 0.199 |
| Skirt | GT-Tracking Pert. | 22.8% | 70.6% | 4.72 | 1.36 | 0.060 | 2.3% | 35.5% | 16.55 | 2.15 | 0.207 |

- Ablations, Shirt Folding (Tab. 2): w/o PC refiner Dcorr 7.76 (A3cm 4.1%); w/o Mesh refiner 3.92; PointNet++
  backbone 6.53. GarmentNets prediction as first frame (Tab. 3): Shirt Dcorr **4.04**, A3cm 25.4%. [V]
- Robustness (Fig. 6): Folding much less sensitive to dropped frames than Flattening. [V]
- Reported failure modes: front/back and left/right **symmetry flips** in NOCS (GarmentNets; GarmentTracking
  without the NOCS positional embedding falls into the same failure), error accumulation over long sequences
  (motivating the PC refiner), large frame intervals in Flattening. [V]

**Reading of the Shirt-Folding number:** mean per-frame correspondence error over the whole garment ~3.9 cm
~= 0.95 spacings, and only ~29% of frames have whole-garment mean error under 3 cm (~0.73 spacings).

---

## 2. GarmentNets (Chi & Song, ICCV 2021, arXiv 2104.05177) [V]

Source: https://arxiv.org/abs/2104.05177, read in full (15 pages).
- Single frame, garment **grasped by one point and hanging** (gravity), coloured point cloud from rendered RGB-D;
  CLOTH3D, 6 categories, each instance simulated 21 times (Blender). Not a folding dataset. [V]
- Pipeline: (a) PointNet++ per-point NOCS classification (64 bins/axis; classification models the bimodal
  left/right-sleeve ambiguity, regression collapses to the mean, Fig. 7); (b) features scattered to a canonical
  volume -> **generalized winding-number field** for shape completion in canonical (T-pose) space (128^3 volume,
  then marching cubes); (c) implicit **warp field** maps the completed canonical mesh back to task space. [V]
- Canonical space: garment worn by SMPL T-pose body; per-category bounding box scaled into the unit cube. [V]
- Key ablation: completion **in canonical space** beats completion directly in task space by a huge margin
  (Dn Shirt 4.94 vs 43.43 cm, Tab. 1) - the canonical shape prior is what makes occluded parts tractable. Learned
  warp field beats "physics simulation from the completed mesh". [V]
- Numbers (own dataset, hanging garments): Shirt Dc 1.63 cm, Dn 4.94 cm; Pants Dn 4.37; Top 4.47. [V]
- Correspondence metric Dn uses nearest NOCS label (same definition later adopted by GarmentTracking). [V]

### 2.1 Two details that matter when comparing with VR-Folding numbers
- **The published simulation numbers use colour.** GarmentTracking re-trains "with pure depth information (i.e. no
  RGB in point cloud)" only for its real-world demo (2303.13913 Supp. C.3) [V], so the Table 1 models take a
  coloured point cloud. VR-Folding garments are rendered **green on the exterior and orange on the interior**
  (BiFold, 2501.16458 Sec. III-B, which re-renders to remove it) [V]. A folded-over flap shows its orange inside, so
  the published models get a free per-point "which side faces up" cue. Real cloth does not have it. Our renders
  (`studies/step2_render.py`) use our own textures [repo].
- **Some VR-Folding clips are broken.** BiFold filters sequences where "the simulator became unstable and yielded
  unrealistic clothes, resulting in sharp and spiked meshes" (edge-length z-score test) [V]. None of the tracking
  papers say they filter these.

---

## 3. Every paper that cites GarmentTracking or uses VR-Folding

Method: Semantic Scholar citations API for arXiv:2303.13913 (24 citing papers, 3 Dec 2026), for arXiv:2405.10934
(11) and for GarmentNets arXiv:2104.05177 (~70; 2023+ screened by title). Plus web searches for "VR-Folding". Each
candidate's PDF was downloaded and searched for "VR-Folding" / "GarmentTracking".

### 3.1 Papers with results on VR-Folding garment tracking / reconstruction (only three exist)

**GaPT-DAR (Zhang et al., CVPR 2025; no arXiv; https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_GaPT-DAR_Category-level_Garments_Pose_Tracking_via_Integrated_2D_Deformation_and_CVPR_2025_paper.pdf)** [V]
- Same inputs and protocol as GarmentTracking (two consecutive partial clouds, previous-frame PC NOCS, canonical
  mesh NOCS; 4,000 / 6,000 points; GT init). Same metrics.
- Mechanism: ResUNet3D two-frame fusion + GarmentTracking's refiner -> learned **projection plane** (voting for a
  normal and pivot) -> project canonical mesh and observed points to 2-D -> **thin-plate-spline warp** regressed by
  a correlation network -> per-point **depth regression** back to 3-D (log-L1 + Sobel-gradient losses).
- Occlusion: still implicit (the TPS warp of the full canonical mesh fills hidden parts). Limitation section: "under
  severe self-occlusion ... where occluded parts are imperceptible ... our method results in degraded performance."
- Shirt Folding: **A3cm 32.3%, A5cm 89.3%, Dcorr 3.85 cm, Dchamf 1.03, Dnocs 0.044** (vs GarmentTracking 29.8 /
  85.8 / 3.88 / 1.16 / 0.051). Top 3.59; Pants 3.15; Skirt 4.55. A **1% Dcorr** gain - essentially a tie.
- Code "will be made publicly available"; not found.

**Reconstruction of Manipulated Garment with Guided Deformation Prior (Li, Dumery, Deng, Fua; NeurIPS 2024;
arXiv 2405.10934)** [V, incl. NeurIPS appendix]
- Input: single-frame partial point cloud (same 4-view VR-Folding clouds). **No template, no first-frame init.**
- Representation: Implicit Sewing Patterns (ISP): each garment = front + back 2-D panels (SDF in UV space) + a
  learned UV->3-D map. Garments cut into front/back and flattened by ARAP to make the training panels.
- Pipeline: (1) **UV mapper**: sparse 3-D CNN (as GarmentTracking) + 6-layer transformer + MLP predicting, per
  observed point, **front/back panel probability sigma** and (u, v) as K = 128-bin classification. (2) Scatter
  observed points into sparse UV maps (each pixel = a 3-D position). (3) Fit the ISP latent (panel shape) once per
  sequence at the frame with the **largest point-cloud volume** (least occluded). (4) **Diffusion prior over UV
  position maps** (U-Net on 128x256x4: front+back position maps + panel masks), sampled with **manifold guidance**
  to match observed pixels and fitted panel mask; with a sequence, an extra term pulls **unobserved pixels toward
  the previous frame's estimate** (Eq. 14).
- Occlusion mechanism: hidden surface = in-painting of the UV position map by a learned deformation prior,
  conditioned on what is visible. The panel label makes "front vs back layer" an explicit classification per point.
- Shirt Folding: **A3cm 84.7%, A5cm 97.9%, Dcorr 2.36 cm, Dchamf 0.77 cm**; Flattening Dcorr 4.19. Pants 2.69,
  Top 2.65, Skirt 4.70 (skirt Dcorr inflated by rotational symmetry, App. A.8).
- Ablation (App. A.4, Top): sparse-UV guidance only 3.55 cm -> + panel mask 2.81 -> + previous frame **2.62**
  (the history term is worth ~7%; the panel/shape term ~21%).
- Self-intersection ratio 2.2% of faces for Shirt (GarmentTracking 1.6%) (App. A.3).
- Stated limitations: UV mapper is single-frame; self-intersections; data follow a scripted protocol.
- Caveat: their table quotes GarmentTracking Top-Flattening numbers (54.6/82.8/6.59) that differ from the
  GarmentTracking paper (36.5/69.0/9.41); Shirt numbers match.
- Code link https://github.com/liren2515/GarmentFolding returns **404** (checked 3 Dec 2026).

**GarmentTracking itself** (Section 1). GarmentNets is only the per-frame baseline there.

### 3.2 Citing papers that use VR-Folding for something else
| Paper | arXiv | What they use VR-Folding for | Tag |
|---|---|---|---|
| BiFold: bimanual folding with language | 2501.16458 | ~4k folding demos -> ~7k segmented actions with language; pick/place policy. Notes the two-tone texture and unstable sims | [V] |
| Beyond Static Perception: temporal VLMs for folding | 2505.07600 | Extracts discrete actions from VR-Folding demos, canonical alignment for instructions | [V, grep] |
| CloSE: shape-agnostic cloth state | 2504.05033 | 5,336 start/end fold pairs to test a fold-line descriptor (dGLI disk) | [V, grep] |
| UniFolding | 2311.01267 | Uses the VR-Garment recorder to collect its own (private) demos | [V, grep] |
| Flat'n'Fold dataset | 2409.18297 | Related-work comparison only | [V, grep] |

### 3.3 Citing papers with no VR-Folding results (checked)
RaggeDi 2409.11831 (diffusion state estimation of rags; own data), Differentiable cloth parameter ID 2311.05141,
UniGarmentManip 2405.06903, GarmentLab 2411.01200, GraphGarment 2503.05817 (VIVE controller for teleop, cites the
VR idea), TieBot 2407.03245, topological-dynamics folding 2504.20720 (layer-count segmentation; see
`lit_cloth_occlusion.md`), CART-MPC 2501.11149, ClothPose (no arXiv; real-world garment pose benchmark from the same
group) [A], articulated-object pose papers (2611.30646, 2602.19565 DICArt, 2506.05719, 2504.11230), "Language-4D
cross-boosting" (no arXiv) [A]. All [V, grep] unless marked.

### 3.4 Closely related 2025-2026 occluded-garment estimators NOT evaluated on VR-Folding
| Paper | arXiv | Input / data | Occlusion mechanism | Numbers (not comparable) | Tag |
|---|---|---|---|---|---|
| UniClothDiff (DPM) | 2503.11999 | 4-view cloud + known template mesh; own SAPIEN data | Transformer diffusion over full vertex state conditioned on cloud; single frame | T-shirt sim MSE 2.76e-1 vs TRTM 6.30e-1 (units not cm) | [V] |
| ClothCode | 2610.14200 | Partial cloud + one of 3 templates; Isaac Sim, 134k trajectories | Residual-VQ patch tokens + masked generative transformer | T-shirt mean displacement error **1.21 cm** (UniClothDiff 1.97, GarmentNets 2.87) | [V] |
| ClothAtlas | 2610.16293 | 1 depth camera + library of 221 canonical meshes; DexGarmentLab lift/spread | Graph flow matching samples configs, best-of-4 by point-to-surface fit; ranks meshes over time | Occluded Chamfer **12.0 mm** median; vertex p90 24.8 mm; real occluded grasp target 8.3 cm | [V] |
| ClothCast | 2611.29369 | 1 RGB-D + robot model, no mesh | **Layered depth image**: predicts up to 3 hidden-layer depth offsets per pixel; video-diffusion point flow | Occluded Chamfer 14.2 -> **9.4 mm** with hidden layers; no correspondence metric | [V] |
| Spatio-temporal DMap (on-body) | 2602.24043 | Monocular video of a person | ISP + spatio-temporal diffusion; **test-time guidance** for long-range temporal consistency in occluded regions | On-body only | [V, partial] |
| Simulator-in-the-loop refinement | 2606.24552 | Single RGB -> sim state | Real-to-sim estimate + MPPI with simulator | Manipulation success only | [V, abstract+intro] |
| GarmentLab / DexGarmentLab / GarmentPile / MetaFold | 2411.01200 / [M] | Simulators, policies | No state-estimation benchmark on VR-Folding | - | [V grep]/[M] |

"Garment tracking with diffusion", "GaussianGarment", "UniGarment" as named in the brief: no paper with VR-Folding
tracking results under these names was found; "UniGarment" in the S2 list appears to be an unarXived variant of
GarmentLab [A].

---

## 4. SOTA table: VR-Folding, Shirt (T-shirt) category, Folding task

1 spacing ~= 4.1 cm (our 225-particle FPS spacing on VR-Folding T-shirts, `experiments/vr/test_all.npz`) [repo].

| Method | Input | Occlusion mechanism | A3cm | Dcorr cm (spacings) | Dchamf cm | Comparable to our metric? |
|---|---|---|---|---|---|---|
| GarmentNets 2104.05177 (per frame) [V] | 4-view coloured cloud, 1 frame | Canonical-space winding-number completion + warp field | 0.8% | 6.40 (1.56) | 1.58 | Partly: Dcorr is all-vertex mean, not hidden-only |
| GarmentTracking 2303.13913, GT init [V] | 4-view coloured cloud, 2 frames + prev. NOCS + GT canonical mesh | NOCS scatter to 32^3 volume -> implicit warp of canonical mesh | 29.8% | 3.88 (0.95) | 1.16 | Partly |
| GarmentTracking, perturbed init [V] | same, noisy init | same | 29.0% | 3.88 (0.95) | 1.18 | Partly |
| GarmentTracking, GarmentNets init [V] | same, predicted init | same | 25.4% | 4.04 (0.99) | 1.18 | Partly |
| GaPT-DAR (CVPR 2025) [V] | as GarmentTracking (GT init) | 2-D projection + TPS warp + depth regression | 32.3% | 3.85 (0.94) | 1.03 | Partly |
| Guided Deformation Prior 2405.10934 [V] | 4-view coloured cloud, per frame (+ prev. frame), **no template** | Front/back panel + UV classification, UV-map diffusion in-painting with guidance | **84.7%** | **2.36 (0.58)** | **0.77** | Partly |
| **Ours** (EnKF + tracker + learned motion + PBD) [repo] | Tracked 3-D points of the top layer (1 top-down camera), GT frame-0 template, hands | Ensemble forecast by learned one-step model + physics; depth as free-space bound | not measured | hidden-only median **0.67 sp (~2.7 cm)**; est. all-state-particle mean **~0.45-0.55 sp (~1.8-2.3 cm)**, see Sec. 5 | not measured | - |

Metric notes:
- **Dcorr** = per-frame mean over ~6,000 surface points of the distance to the GT point with the nearest canonical
  (NOCS) label, averaged over moving frames (static frames removed). It includes visible points and parts that are
  never seen. **A3cm** = share of frames whose Dcorr < 3 cm (~0.73 spacings).
- **Dchamf** ignores identity. A particle on the wrong layer still lies on the surface, so Chamfer barely sees
  wrong-layer error. Only Dcorr is relevant to our failure mode. The ClothAtlas / ClothCast "occluded Chamfer" numbers
  (9-12 mm) are therefore not evidence of good hidden correspondence.
- **No VR-Folding paper reports a hidden-only error.** The literature number closest to ours does not exist.

---

## 5. How our numbers compare (what can and cannot be converted)

### 5.1 Protocol differences [repo: `perception/data/vr.py`, `experiments/vrf_convert.py`]
| | VR-Folding papers | Ours |
|---|---|---|
| Views | 4 RGB-D cameras merged | 1 top-down camera (z-buffer visibility + hand cylinders) |
| Colour | yes (two-tone inside/outside texture) | tracker on our own textures, or simulated tracker |
| Template | GarmentTracking/GaPT-DAR: GT (or perturbed) canonical mesh; Li et al.: none | exact frame-0 flat garment (known template) |
| Identity of visible points | predicted every frame (NOCS / UV classification) | from the tracker (simulated 80% re-ID, or a real tracker) |
| Points scored | all surface points incl. never-seen back panel | only particles visible at t0 ("start": frame 0; "mid": 40% of the clip); never-seen parts are not estimated (`NEXT_STEPS_PLAN.md` 2.4) |
| Hidden share | not reported | **57-60%** of state particles hidden per frame (computed on test_all: start 0.57, mid 0.60); **70%** of all 225 particles |
| Frames | moving frames only, 10 FPS | all frames |
| Split | official 80/10/10 by instance | our own instance split (742 train / 70 dev / 208 test) |
| Statistic | mean of per-frame means; A_d over frames | median over hidden particle-frames, then over episodes |

### 5.2 Conversion
- Hidden-only: our median 0.67 sp ~= **2.7 cm**; hidden mean 0.75-0.82 sp (`studies/results/step0_reference.json`,
  `diag_layers.json`) ~= **3.1-3.4 cm**.
- All-state-particle mean per frame (the closest analogue of Dcorr) ~= 0.58 x (0.75 to 0.82) + 0.42 x (visible error,
  assumed 0.05-0.15 sp, R_OBS = 0.1) ~= **0.45-0.55 sp ~= 1.8-2.3 cm**. **This is an estimate, not a measurement.**
- So on the part of the garment we estimate, we are probably **on par with or slightly better than the best
  published Dcorr (2.36 cm)** and clearly better than GarmentTracking / GaPT-DAR (3.85-3.88 cm). But:
  1. we do not estimate the never-seen back panel, which they must;
  2. we get visible identity from a (simulated) tracker; the real tracker costs +20% to +75% on the filter
     (project memory, Step 2), which would put us at ~2.2-4.0 cm;
  3. they use 4 views and the inside/outside colour cue, which should favour them on hidden layers.
- Their hidden-only error is certainly **above** their all-vertex mean, because visible points are easy. So
  GarmentTracking's hidden error is > 3.9 cm (> 0.95 sp), likely worse than our 0.67 sp median. For Li et al. it is
  probably ~0.6-0.9 sp, similar to ours. Neither has been measured.

### 5.3 Cheap action: report a VR-Folding-compatible number
Add to the evaluation harness (no new model): per frame, mean error over all state particles; frame-level A3cm /
A5cm; skip static frames; also a variant over all 225 particles with never-seen ones filled by the frame-0 template
moved rigidly (a crude prior). This makes our results quotable next to Section 4. ~1-2 h.

---

## 6. What the strongest methods do that we do not, and how to import it

### 6.1 What actually makes the best method (2405.10934) strong
Ranked by its own ablation and by mechanism:
1. **Per-point canonical labelling of the observed surface, including which panel (front/back) it is.** Every frame,
   each visible point gets (panel, u, v). This is a non-drifting identity that also says which layer is on top. Our
   identities come only from the tracker and get lost or swapped at folds.
2. **A learned prior over complete deformed garments, filled in conditioned on the visible part** (UV diffusion +
   guidance). Panel-shape guidance alone took Top Dcorr 3.55 -> 2.81 cm (-21%).
3. **The whole depth cloud as evidence** (fold edges, silhouette, stack thickness), every frame. We use depth only as
   a free-space bound.
4. **History only as a weak regulariser**: previous-frame estimate for unobserved pixels, -7% (2.81 -> 2.62). Full
   history is NOT what makes these methods good; GarmentTracking sees two frames. Our filter already carries full
   history in its state, so this is the one thing we already do better.
5. Test-time fitting of the garment shape latent once per sequence, at the least-occluded frame.

GarmentTracking/GaPT-DAR add: NOCS classification with 64 bins per axis (keeps the left/right-sleeve ambiguity
bimodal instead of averaging, 2104.05177 Fig. 7), and the previous frame's NOCS as positional embedding (removes
front/back flips, 2303.13913 Fig. 4).

### 6.2 Import options

**(a) As an extra EnKF observation**

a1. **Per-pixel canonical-coordinate + panel map from the top-down image (the top 3 pick).**
- Train a small 2-D network on our moderngl renders of VR-Folding training clips. Target per pixel: the visible
  surface point's frame-0 flat (x, y) and its panel (front/back). The frame-0 flat layout is already a UV map
  (`step2_render.py` builds uv from frame-0 xy). Use classification bins (GarmentNets) to keep ambiguity bimodal.
- In the filter it gives two things: (i) a dense, drift-free identity observation of the visible surface, which
  re-anchors tracker IDs after folds; (ii) for a hidden particle, the information that its (panel, u, v) is NOT on top
  at its pixel, and which panel is on top. That is layer-order evidence. Implement (ii) as member re-weighting or
  as a gate on members that would be the visible top surface.
- Not the same as the closed "rest-coordinate input to the motion model" test (Step 4): there, rest coordinates
  were an input to dynamics. Here they are predicted from pixels, i.e. new information.
- Expected gain: mainly on wrong-layer events where some members are right (4-7% of wrong-layer events per
  `diag_layers.json`) and on tracker re-ID after folds (real-tracker cost +20-75%). Estimate **5-15% hidden error on
  the real-tracker settings, 2-5% on the simulated-tracker settings**. Cost: render labels exist; ~1 day to train.

a2. **Layered depth observation (ClothCast 2611.29369).** Predict per pixel the depths of up to 3 hidden layers
  under the visible surface. A hidden particle must lie on one of them; members between or beyond layers are
  penalised. Ground truth is free (ray-cast the VR-Folding meshes). Direct layer-order evidence; ClothCast's hidden
  layers cut occluded Chamfer 14.2 -> 9.4 mm (-34%). Expected **5-10%**, mostly on "covered, right layer" error;
  it cannot say which particle ID belongs to which layer, so it helps wrong-layer only together with a1.

**(b) As a replacement estimator for hidden particles**
- A per-frame completion model (GarmentTracking checkpoints are released; Li et al. code is 404) would replace our
  hidden estimates. Not recommended:
  - GarmentTracking's all-vertex Dcorr is 0.95 sp, so its hidden-only error is worse than our 0.67 sp median.
  - Li et al.'s best guess is ~0.6-0.9 sp hidden-only: no better than ours.
- Use it instead as a pseudo-observation with large R, or as a source of rejuvenated members (R1/R2 in
  `lit_generative_and_trackers.md`, Rank 2 in `lit_cloth_occlusion.md`). The value is only error independence:
  it does not accumulate. Expected **5-15%** if its wrong-layer events are not the same as ours; first measure the
  overlap (go rule in `lit_cloth_occlusion.md` Rank 2).
- Fastest test: GarmentTracking's released Tshirt checkpoint on the official zarr data, predictions mapped to our
  225 particles by NOCS nearest neighbour. Caveat: it expects 4-view coloured clouds; on our single top-down view it
  would need retraining.

**(c) As a prior**
- c1. **Panel-structured shape prior in the motion model / PBD**: ISP-style front/back panels sewn at seams. Our
  template already has this geometry (frame-0 flat mesh), so the gain is small unless the panel identity enters the
  update as in a1.
- c2. **Generative full-garment prior for member sampling** (UV diffusion as in 2405.10934, or graph flow matching
  as in ClothAtlas): conditioned on the tracked points + depth, sample complete garments to seed members on both
  layers. This attacks "all 48 members wrong together" (58-66% of wrong-layer events), which no observation can fix
  because the ensemble has no support there. Expected 10-25% if coverage is good; cost several days. Same as R2.
- c3. **Best-of-S by depth fit (ClothAtlas)**: sample S configurations, keep the one that best fits the observed
  surface. A cheap selection rule for the Phase 5b fold-hypothesis bank.

### 6.3 Expected-gain reasoning in one place
- Our hidden error = ~60% wrong-layer. Both a1 and c2 give information about layer order that our pipeline lacks;
  a2 gives layer depth but not identity.
- Information the best VR-Folding methods use that we do not: (1) per-point canonical/panel labels from appearance
  and geometry every frame; (2) a learned prior over complete garments; (3) the full depth cloud. Information we use
  that they do not: full history in a filter state, physics, tracked identity, calibrated uncertainty (cov95 ~0.95).
- Their weakness is ours inverted: no accumulation but no memory. A filter that assimilates their per-frame output
  should beat both, provided the two error sources are not correlated.

---

## 7. Sources
- [V] GarmentTracking, https://arxiv.org/abs/2303.13913 (v2 PDF incl. supplement); code + checkpoints
  https://github.com/xiaoxiaoxh/GarmentTracking (README: data on Hugging Face `robotflow/vr-folding`, zarr; Tshirt
  checkpoint on Google Drive).
- [V] GarmentNets, https://arxiv.org/abs/2104.05177
- [V] GaPT-DAR, CVPR 2025 open access PDF (link in 3.1)
- [V] Guided Deformation Prior, https://arxiv.org/abs/2405.10934 + NeurIPS 2024 version with appendix
  (proceedings.neurips.cc ... 6bbda0824bcc20749f21510fd8b28de5-Paper-Conference.pdf)
- [V] BiFold https://arxiv.org/abs/2501.16458; ClothAtlas https://arxiv.org/abs/2610.16293; ClothCast
  https://arxiv.org/abs/2611.29369; UniClothDiff https://arxiv.org/abs/2503.11999; ClothCode
  https://arxiv.org/abs/2610.14200; spatio-temporal DMap https://arxiv.org/abs/2602.24043 (partial)
- [V grep for VR-Folding usage only] 2505.07600, 2504.05033, 2311.01267, 2409.18297, 2409.11831, 2311.05141,
  2405.06903, 2411.01200, 2503.05817, 2504.20720, 2606.24552, 2606.15171, 2509.03889, 2607.13479, 2609.18510,
  2504.08353, 2611.30646
- [A] ClothPose, Language-4D cross-boosting, UniGarment (no arXiv, titles from Semantic Scholar only)
- Semantic Scholar citation lists queried 3 Dec 2026: 2303.13913 (24), 2405.10934 (11), 2104.05177 (~70).
