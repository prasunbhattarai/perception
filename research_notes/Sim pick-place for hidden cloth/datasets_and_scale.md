# Sim pick-place for hidden cloth: has it been done, how big, what result?

Written 5 Dec 2026. Literature only (no code, no experiments). About 35 tool calls.

The question: the user's idea is a large simulated dataset of many garments (hoodies included), randomly scattered, picked up and put down again and again by a robot, with every point tracked and rendered from many cameras, used to learn how hidden points behave during lift and lower. Has this been done, at what scale, and what did it achieve on hidden points and on real cloth?

**Tags.** **[FT]** = full text read this session (HTML, or PDF text extracted). **[P]** = partial full text (page truncated; the part read is stated). **[A]** = abstract or project page only. **[N]** = taken from existing project notes, not re-read this session (file named). **[M]** = from memory, not verified. PP = preprint.

This file does not repeat details already in:
- `Cloth state estimation new directions/datasets_benchmarks.md` (VR-Folding HF card, ClothCastBench, cloth-var, Flat'n'Fold, RGBench, ClothPose, DOT)
- `.../learning_world_models.md` (ClothCast results)
- `.../lit_recent_cloth_state.md` (ClothCode, UniClothDiff)
- `clothatlas_2610.16293.md`

It adds what those files lack and answers the question directly.

---

## 1. Short answer

- **Parts of the idea exist; the whole does not.** No published dataset combines all of: many categories including hoodies, cluttered or scattered starts, *repeated* pick-up/put-down cycles, per-vertex truth, many camera views per frame, and an evaluation of hidden points split by lift versus lower.
- **Closest prior work:**
  1. **ClothCastBench** (PP, Nov 2026): 10,000 sim episodes, 4,000 of them "lift–swivel–carry–drop". Gives per-frame mesh plus up to 5 hidden layers per pixel. But it has **one camera per episode**, is **not released**, and covers sheets, T-shirts, shirts and pants only.
  2. **ClothAtlas** (PP, Oct 2026): 1,800 DexGarmentLab episodes of a gripper lifting a flat garment, one fixed depth camera. It reports occluded-region error in sim and an **occluded grasp-target test on real garments after lifting**: 8.3 cm mean error, 85.1% within 10 cm.
  3. **VR-Folding**: 9,767 videos with 4 rendered views, but human VR hands, folding and flattening only, and **no hidden-vertex metric** in the paper.
  4. **GarmentNets**: lift a garment by a random point and let it hang, 21 grasps per CLOTH3D instance, 4 views made by rotating the gripper. Real results are qualitative only.
- **No paper reports hidden-point error split by lift versus lower.** The nearest is ClothCast's ablation: the learned residual helps most *while cloth is manipulated* (31.1 → 15.7 mm at 2 s) and barely at all after release and settling (15.9 vs 15.8 mm at the last frame). ClothCast also reports that **carries are the worst case for every item** on real data.
- **Repeated-outcome distributions:** only **cloth-var** (real, 269 rollouts, 10 repeats per configuration) measures them. Its finding works *against* learning outcome spread from simulation: four calibrated simulators "can[not] reproduce the variability magnitude we observed in real cloth, nor its ordering". No simulated dataset repeats the same action from perturbed start states to learn a spread.
- **Hoodies:** absent everywhere I checked. ClothesNet treats "hooded" only as an attribute of tops, and DexGarmentLab lists "coats". No paper evaluates hoodies.
- **Multi-view privileged supervision for a single-view model** has been tried only once for cloth dynamics (VCD's "graph imitation"). The authors deployed the model *without* it on the real robot.

---

## 2. Per-work table

Column definitions:
- **Lift/lower?** says whether the actions include grasp–lift–move–lower.
- **Hidden truth** says whether per-vertex truth for occluded parts exists (provided) and whether the paper scores it (used).

| Work | Garments / categories | Scale | Views | Actions | Sim | Hidden truth | Hidden-point metric | Real result | Tag |
|---|---|---|---|---|---|---|---|---|---|
| **VR-Folding / GarmentTracking** (CVPR 2023) | CLOTH3D Shirt, Pants, Top, Skirt. Folding instances 989/1,538/903/461; flattening 1,037/1,631/1,040/467 ("one instance could occur in multiple videos") | 9,767 videos (5,871 flattening, 3,896 folding), ~790K frames, 10 FPS | **4 RGB-D views** per frame | Human VR hands: fold, flatten (no robot pick-place cycles) | Unity + Obi | Full mesh every frame; supervised | **None separate**: Chamfer, D_corr, A_d, NOCS over the whole mesh | 4 L515 cameras, **qualitative only**, trained on sim only | [FT] |
| **GarmentNets** (ICCV 2021) | CLOTH3D, 6 categories (Dress, Jumpsuit, Skirt, Top, Pants, Shirt) | Each instance simulated **21 times** with a random grip point; total count not given in text | **4 RGB-D views made by rotating the gripper** | Single-point **lift then hang** (gravity settles) | Blender | Full mesh plus a winding-number field; occluded surface supervised (Fig. 8 colours occluded GT) | None separate. D_c on the whole mesh, e.g. Shirt 1.63 | UR5 + iPhone 12 Pro, **qualitative only** | [FT] (PDF text) |
| **MEDOR** (RSS 2022) | CLOTH3D Trousers 1,691, Shirt 1,111, Dress 2,037, Skirt 468, Jumpsuit 2,279 | Reconstruction: 4,000 train trajectories of length 5 per category. Dynamics: 5,000 pick-place actions (500K steps), Trousers only | **1 top-down** camera at 0.65 m | Random **pick-and-place** (90% corner-biased), 25–150 px | FleX / SoftGym | Full shape supervision implied, not stated | None; task metric only (normalised improvement) | Trousers 0.647 vs VCD 0.562; Dress 0.468 vs 0.361 (3 + 2 garments, 5 trajectories each) | [FT] |
| **VCD** (CoRL 2021) | Square cloth (train); rectangle and T-shirt (test) | **2,000 trajectories × 1 pick-place** (60 steps move, 40 settle) | 1 (partial point cloud) | Pick-place with lift (Δy ∈ [0, 0.5]) | FleX / SoftGym | Teacher sees all particles incl. occluded ("graph imitation") | None | Real NI after 20 actions: cotton square 0.941, silk 0.952, T-shirt 0.502 (12 trajectories each). Real used VCD **without** graph imitation ("works more stably") | [FT] (PDF text) |
| **Cloth Funnels** (ICRA 2023) | CLOTH3D shirt, pants, skirt, dress, jumpsuit | 2,000 train / 400 test tasks per category; 12,500 training episodes | 1 top-down RGB, 128² | Fling + pick-place | Not named in text ([N]: PyFlex fork) | Per-vertex mesh used **for reward only** | None | Long-sleeve: IoU 0.648, coverage 0.806 (trial count not stated) | [FT] |
| **ClothesNet** (ICCV 2023) | ~4,400 models, 11 categories. Hood is a tops attribute, **no hoodie category** | Asset repository, no trajectory set | — | Envs: rearrange, fold, hang, dress (DiffClothAI) | DiffClothAI | — | None (classification, boundary, keypoints) | 3D classification 98% on 50 real clouds | [FT] |
| **GarmentLab** (NeurIPS 2024) | ClothesNet 11 categories | 20 tasks / 5 groups; no released per-vertex trajectory set stated | Multi-view supported (eye-on-hand, eye-on-base) | Many | Isaac Sim (PBD + FEM) | Particle positions available as observation | None | T-shirt fold 10/15, hat hang 10/15 | [P] (first 100K chars) |
| **DexGarmentLab** (NeurIPS 2025) | >2,500 garments, 8 categories ("tops, coats, trousers, dresses…") | 15 tasks, **100 demos per task**, auto-generated from 1 expert demo | Not specified | Fling, fold, hang, wear, store | Isaac Sim 4.5 PBD/FEM | Saves a 2,048-pt cloud, **no per-vertex state stated** | None | Fold tops HALO 13/15 | [P] |
| **GarmentPile** (CVPR 2025) | 126 ClothesNet garments, 9 categories, up to **5 garments per scene** (washer, basket, sofa) | 20K retrieval samples, 8K pick/place samples | 1 (front or top-down) | **Pick-place from piles** | GarmentLab / Isaac | Binary success labels only | None | 12/15, 13/15, 12/15 | [FT] |
| **ClothCastBench** (PP 2611.29369) | Sheets, T-shirts, shirts, pants × 10 fabric classes | 10,000 episodes: 4,000 sync fold, 2,000 staggered fold, **4,000 lift–swivel–carry–drop** (text counts inconsistent) | **1 camera per episode**, drawn from 18 candidate viewpoints | Dual-arm scripted, crumpled start | Mass-spring (PhysTwin kernels), EEVEE | Mesh + **up to 5 hidden layers per pixel** | Yes: occluded Chamfer 9.4 mm, hidden points 15.2 mm (all-layer model) | Real WidowX 35.3 mm (visible geometry); **carries worst for every item** | [P] + [N] |
| **ClothAtlas** (PP 2610.16293) | 221 garments: 26 dresses, 95 tops, 100 trousers | **1,800 episodes**: one gripper lifts a flat garment, a second grasps and spreads it | **1 fixed depth camera** | **Lift** (and spread) | DexGarmentLab | Full mesh | Yes: occluded CD median 12.0 mm; vertex p90 25.6 vs 36.1 mm | **Real lift test**: 6 garments, 2 FR3, ZED 2, 109 trajectories, 47 occluded endpoints; occluded error **8.33 ± 9.27 cm**, 85.1% < 10 cm (descriptors 16.99 cm / 36.2%; BootsTAPIR returns a prediction for only 10/47) | [FT] (PDF text) |
| **UniClothDiff** (PP 2503.11999) | Cloth, T-shirt | 500K (Sec. IV-C) or 200K (intro) transitions, inconsistent | Sim: **up to 4 randomised depth cameras**; real: 1 | Random pick-place, fold, relocate, pairwise | SAPIEN, projective dynamics | Full mesh | None separate (overall MSE/CD/EMD) | Real CD 1.13 (cloth, ×10⁻¹); MPC 9/10 | [FT] |
| **ClothCode** (PP 2610.14200) | Sheet, T-shirt, sweater | 16,800 action instances, 134,400 trajectories | — | Robot actions | Isaac Sim | Full mesh | None on occluded vertices | Baxter MPC 78.9% | [N] lit_recent_cloth_state.md |
| **Sim-in-the-loop refinement** (PP 2606.24552) | Towel, long-sleeve top, pants | Episode count not stated; 20 seeds × 4 K for the simulator comparison | Camera matched to the real ZED 2i | Fold | FLASH (data); Newton/Isaac as MPPI backends | Per-vertex positions logged per frame | None | 9/10 single-arm | [FT] |
| **SIM1** (PP 2604.08544) | T-shirt (+ towel, shorts, polo) | 10K synthetic trajectories (~710/day on 8×4090) | — | Fold | AVBD on Warp | — | None (policy only) | ~1 real ≈ 15 synthetic in-domain; zero-shot 90% | [FT] |
| **cloth-var** (PP 2610.10801) | 3 flat cloths (wool, satin, chiffon) | 27 configurations × 10 **identical repeats** = 269 rollouts (real) | Mocap 19 markers + ZED | 4 dynamic tasks | Sim twins: Clothilde, Isaac Lab, Genesis, Newton | Sparse markers | — | Spread 1.2–118 mm; sims miss magnitude and ordering | [FT] |
| **GarmentCodeData** (3DV 2024) | 115,000 sewing-pattern designs, 5,000 body shapes | Draped on bodies | Renders not specified | **None (no manipulation)** | Warp XPBD | — | — | — | [A] |
| **CLOTH3D** (ECCV 2020) | Garments on SMPL bodies; 6 categories per GarmentNets | "Thousands" of pose sequences | — | Body motion only | (Marvelous-style sim, [M]) | — | — | — | [A] + [M] |
| **DeformGS** (WAFR 2024, 2312.00583) | 6 synthetic cloth scenes; Robo360 duvet and cloth | 40 time steps × **100 views** per synthetic scene; 17–20 real views | Dense multi-view, offline | Drop on balls / pin; human fold | Blender | — | None separate; 3D MTE 27.8 mm mean | Qualitative on Robo360 | [FT] |
| **PhysTwin** (ICCV 2025) | 22 real scenarios, mixed objects | 3 D455 cameras, 1–10 s videos | 3 | Hand interactions | Spring-mass fit per object | Shape completion via TRELLIS | None separate; tracking on 9 annotated points | Average over all objects: CD 0.012, tracking 0.022 (future prediction) | [FT] |
| **MD-Splatting** | — | — | — | — | — | — | — | — | Covered in `perception_tracking_sensing.md` [N]; not re-read |
| **Recent policy benchmarks:** ClothDojo (2611.01190), FabricBench (2611.31577) | Hundreds of garments; 10,000 assets | ~8,000 kept trajectories (ClothDojo) | Not stated | Flatten/fold; 6 tasks | ClothDojo: not named; FabricBench: Newton | Not stated | None stated | FabricBench sim-real rank ρ 0.94 | [A] |

---

## 3. What the evidence says about the user's idea

### 3.1 Scale is not the novel part
- Sim cloth sets with 10⁴ episodes or 10⁵–10⁶ transitions already exist: VR-Folding 790K frames; ClothCastBench 10K episodes; UniClothDiff 200K–500K transitions; ClothCode 134K trajectories; SIM1 10K trajectories. [FT/N]
- None of them reports a hidden-point **scaling curve**. SIM1's curve is for policy success, not state, and gives ~15 synthetic samples per real one. [FT]
- This matches the project's own measurement of +1.4–1.7% per data doubling. More of the *same kind* of data is unlikely to be the lever.

### 3.2 Lift/hang data does exist, and the real hidden-point evidence comes from lifting
- GarmentNets (lift-and-hang, 21 grasps per garment) and ClothAtlas (lift) both train on lifting. [FT]
- ClothAtlas is the only paper found with a **quantitative real hidden-point result**: 47 occluded endpoints, 8.3 cm mean error.
  - It did this with **one fixed depth camera** in training.
  - Real ground truth came from a second "auxiliary" RealSense view.
  - The authors name a failure mode that matters directly here: the sim prior "models garments as thin shells without the volume of stacked fabric layers, so real deformation in hidden regions can depart from what the model predicts and mislocalize an occluded target." [FT]
  - This is the same physics gap as our wrong-layer error (~60% of hidden error).
- **Lowering and putting down is the less-studied half.** ClothCast lumps it into "drop" plus a hand-designed settling step. Its learned residual adds almost nothing after settling (15.9 vs 15.8 mm). [FT]
  - Inference (not a paper claim): put-down outcomes may be dominated by contact and friction physics that sims get wrong.

### 3.3 Repeated-outcome distributions: the gap is real, but simulators may not fill it
- cloth-var is the only work that repeats the same action. It is real data, 10 repeats per configuration. Spread ranges 96× (1.2–118 mm), and **cloth explains 61% of log-spread**. [FT]
- All four calibrated simulators failed to match real spread magnitude *and* ordering. Engine noise in Isaac Lab and Newton is "not a replacement for the real variability". [FT]
- So a sim set of repeated lift/lower outcomes would be novel. The risk is that its spread is a property of the simulator, not of cloth.
- Any such set would need cloth-var-style real repeats (or our own) to check spread calibration.

### 3.4 Multi-view privileged supervision
- VCD trained a full-particle teacher and a partial-view student (graph imitation). It noted that full-mesh models "converge faster and obtain better asymptotic performance". But it used the plain model on the real robot because that "works more stably in simulation". [FT]
- No cloth paper trains a single-view hidden-state model with a **multi-view teacher** (as opposed to full-state).
- Multi-view in sim is common:
  - VR-Folding: 4 views.
  - UniClothDiff: up to 4 randomised cameras, as *input* fusion.
  - DeformGS: 100 views, offline reconstruction.
  - ClothCastBench: viewpoint varied *across* episodes, not within one.
- Note from 4D-DRESS (106 cameras, [N] datasets_benchmarks.md): inner layers stay unlabelled even with domes. Multi-view helps for "hidden from *this* view" points, not for buried layers. In sim, layers are free from the mesh anyway.

### 3.5 Hoodies and cluttered piles
- **Hoodies:** no dataset or paper found. CLOTH3D categories (per GarmentNets) have no hood. ClothesNet has "hooded" only as an attribute of tops. DexGarmentLab lists "coats". [FT]
- **Piles:** GarmentPile has up to 5 garments in a basket, washer or sofa. But its labels are binary success, with no per-vertex tracking and no hidden-point metric. [FT]

---

## 4. Gaps the idea could fill (ranked by how directly they address our known failure modes)

1. **Hidden-point error split by phase: lift, carry, lower, settle.** No paper reports this. It is cheap to add to any sim set, and it would show where our 60% wrong-layer error arises.
2. **Layer-resolved truth under put-down.** Measure which layer each buried point ends in after lowering, plus a wrong-layer rate. ClothCastBench has the labels but is unreleased, single-view, and has no hoodies or thick garments.
3. **Repeated outcomes from perturbed starts in sim, checked against real repeats** (cloth-var data, or our own). It would be new, but cloth-var shows the simulator spread may be wrong. It is only useful as an ensemble-spread prior after real calibration.
4. **Multi-layer, thick garments** (hoodies, with hood, pocket and cuffs). ClothAtlas names the thin-shell, no-volume assumption as a real failure cause. All current sets are thin shells.
5. **Multi-view privileged teacher → single-view student for hidden state.** Untested for cloth state. VCD's version (a full-state teacher) was not deployed.
6. **Cluttered or scattered multi-garment starts with per-vertex tracking.** GarmentPile has the scenes but no per-vertex truth.

**Caution from our own results.** Sim pre-training followed by VR fine-tuning made results worse. Only 19% of hidden point-frames reappear. Buried cloth gets <1% information in 98% of directions.
- So a sim-learned prior would carry most of the hidden estimate unchecked.
- Its value depends on sim-to-real fidelity for *buried* cloth. No paper has measured that directly: ClothAtlas's 47 real occluded endpoints are the only real number, and they cover lifted, mostly hanging cloth, not buried layers.

---

## 5. Not checked / open
- GarmentNets total sample count (text says only "21 times" per instance). VR-Folding unique mesh total not stated.
- ClothAtlas baseline occluded-CD numbers appear only in a log-scale figure. Code release not found.
- ClothCastBench release: still none found ([N] gap_recent_and_datasets.md).
- DexGarmentLab full category list (last 43K chars unread). GarmentLab last 56K chars unread.
- ClothDojo and FabricBench: abstracts only.
- MD-Splatting not re-read. CLOTH3D full paper not read (category list from GarmentNets).
- Did not search Chinese-language venues or 2026 conference proceedings beyond arXiv.

## Links
- VR-Folding / GarmentTracking: https://arxiv.org/html/2303.13913v2
- GarmentNets: https://arxiv.org/abs/2104.05177
- MEDOR: https://arxiv.org/html/2206.02881
- VCD: https://arxiv.org/abs/2105.10389 (PDF)
- Cloth Funnels: https://arxiv.org/html/2210.09347v1
- ClothesNet: https://arxiv.org/html/2308.09987
- GarmentLab: https://arxiv.org/html/2411.01200v3
- DexGarmentLab: https://arxiv.org/html/2505.11032v3
- GarmentPile: https://arxiv.org/html/2503.09243
- ClothCast: https://arxiv.org/html/2611.29369v1
- ClothAtlas: https://arxiv.org/abs/2610.16293 (PDF read)
- UniClothDiff: https://arxiv.org/html/2503.11999v1
- Sim-in-the-loop: https://arxiv.org/html/2606.24552v1
- SIM1: https://arxiv.org/html/2604.08544v2
- cloth-var: https://arxiv.org/html/2610.10801
- GarmentCodeData: https://arxiv.org/html/2405.17609
- CLOTH3D: https://arxiv.org/abs/1912.02792
- DeformGS: https://arxiv.org/html/2312.00583
- PhysTwin: https://arxiv.org/html/2503.17973
- MV-Fashion (worn garments, real, 68 cameras; not manipulation): https://arxiv.org/html/2603.08147v1
- ClothDojo: https://arxiv.org/abs/2611.01190 ; FabricBench: https://arxiv.org/abs/2611.31577
