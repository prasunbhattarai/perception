# Datasets, benchmarks, evaluation environments and hidden-layer ground-truth capture for full-state cloth estimation

Written 3 Dec 2026. Every link below was opened or returned by search this session unless marked **[prior notes]** (taken
from `research_notes/Cloth hidden state estimation research/materials_datasets_tools.md`, verified on 26 Nov) or
**[prior knowledge, not re-verified]**. PR = peer-reviewed, PP = preprint.

---

## Q1. Which datasets/benchmarks exist, what ground truth do they give, and are they accessible?

### Takeaway
The 26 Nov conclusion still holds on 3 Dec 2026. **No public real-world dataset has garment folding + actions + dense
hidden-layer ground truth.** Full hidden-state ground truth exists only in simulation. The one directly useful new item
is **ClothCastBench** (arXiv 2611.29369, Nov 2026, PP): 10k simulated dual-arm episodes with **layered ground truth (up to
5 layers under each pixel) and occluded-cloth error reported separately**. Its real split (418 episodes) has no
hidden ground truth. The best real data for hidden parts are still indirect: multi-view RGB-D (Flat'n'Fold, 2 TB, access
on request only), mocap keypoints (Coltraro IJRR 2025; the new cloth-var set, arXiv 2610.10801) and UV-marker data (DOT,
cloth archives now on GMU Dataverse, CC0).

### Comparison table

Abbreviations: GT = ground truth; MV = multi-view; HL = hidden-layer GT.

| Dataset (venue, status) | Captured how | GT type | HL GT? | Materials / objects | Actions / deformation | Occlusion | Temporal | Size | Licence | Access (checked 3 Dec 2026) |
|---|---|---|---|---|---|---|---|---|---|---|
| **VR-Folding / GarmentTracking** (CVPR 2023, PR) | Humans in VR (Vive Pro + Hi5 gloves) drive Unity/Obi sim; 4-view RGB-D rendered | Full sim mesh (4,434 verts/frame), NOCS, grasp vertex ids, hand pose (25 joints) | **Yes (sim)** | CLOTH3D garments: Shirt, Pants, Top, Skirt | Flattening 5,871 videos / folding 3,896 videos | Self-occlusion and hand (no explicit visibility flag) | 10 FPS | 9,767 videos, ~790K frames, 501 GB | MIT | **Live**, HF `robotflow/vr-folding`, 3,327 downloads last month |
| **ClothCastBench** (arXiv 2611.29369, Nov 2026, PP) | Mass-spring sim (PhysTwin kernels), Blender EEVEE render, 2 Franka arms | Mesh + **layered depth: nearest surface + up to 5 layers below each pixel**, each with face id + barycentric coords | **Yes (sim), explicit per-layer** | Square sheet, T-shirt, long-sleeve, pants × 10 fabric classes | Page folds (sync/staggered), lift-swivel-carry-drop; scripted open-loop | Robot and self-occlusion, masks given | 10 Hz, 256×256 RGB-D | 10,000 episodes (9,484/516 split) + 418 real episodes (WidowX, D455) with no mesh | Not stated | **No release link found** in the paper text |
| **ClothesNet** (ICCV 2023, PR) | 3D garment model repository + simulated envs | Meshes with features, boundary lines, keypoints | Sim only | ~4,400 models, 11 categories (CVF HTML says ~4,000) | Rearrange, fold, hang, dress (sim) | n/a | n/a | ~4,400 models | Not checked | Via sites.google.com/view/clothesnet (**not opened**) |
| **CLOTH3D** (ECCV 2020, PR) | Synthetic clothed humans (sim) | Garment meshes on bodies | Sim | Body-worn garments | Body motion, no manipulation | n/a | Sequences | **[prior knowledge, not re-verified]** | — | Mesh source for VR-Folding / GarmentNets |
| **CLOTH4D** (CVPR 2023, PR) | CLO design + sim, Mixamo animation | Clothed meshes + paired unclothed bodies | Sim (worn) | 1,000 outfits | 289 body actions, no hand manipulation | Body | 4D sequences | >100,000 meshes; 30k-mesh subset ready to use | Outfit sources on request, academic agreement | GitHub AemikaChow/CLOTH4D |
| **4D-DRESS** (CVPR 2024, PR) | **Real**, 106-camera volumetric dome (53 RGB + 53 IR, 12 MP, 30 FPS) | 80k-face textured scan per frame, vertex semantic labels (6 classes), garment templates, SMPL(-X) fits | **No.** Inner layers are never visible; their eval counts only visible vertices | 64 outfits (32 inner, 32 outer) | Worn garments on moving people, no manipulation | Body and outer layer | 30 FPS, 150-frame sequences | 520 sequences, 78k frames | Not stated on paper page | Project ait.ethz.ch/4d-dress (not opened) |
| **ActorsHQ** (HumanRF, ACM TOG 2023, PR) | Real, 160 cameras × 12 MP, LED array | Per-frame meshes (RealityCapture) | No | 8 actors, casual clothing | Body motion | Body | 39,765 frames, 16 sequences | — | — | Not opened |
| **ClothPose / GarmentTwin** (ICCV 2023, PR) | Real RGB-D manipulation replayed in physics sim, then optimisation fit to observations | **Fitted** (not measured) garment pose | Indirect (sim-fitted) | 600 garments, 10 categories | Real manipulation | Real | — | 30K RGB-D frames, 2K clips | Not stated | **Not released:** GitHub README "Dataset: Coming soon"; project-page links are generic |
| **Flat'n'Fold** (arXiv 2409.18297, PP; data record Univ. Glasgow) | **Real**, synchronized MV RGB-D, humans and robot | Point clouds, hand/gripper actions; GT for grasp-point and subtask labels, **no mesh** | Partial: a point hidden in one view may be seen in another | 44 garments, 8 categories | Crumpled → flattened → folded | Hands + self-occlusion | Video | 1,212 human + 887 robot demos; ~2 TB | CC BY 4.0 | **Request only.** Glasgow page: "Please use the request data button"; only readme.txt is downloadable; published 24 Feb 2025 |
| **RGBench** (AAAI 2026, PR) | Real Piper bimanual robot + 1 RealSense D455 | Segmented real cloth point clouds (world frame), calibration, joint/EE CSVs, sim meshes | No | 9 garments (2 excluded as non-manifold) | Grasp, fold, fling | Single view | — | ~100 eval samples; 7.11 GB; 6,000+ meshes | CC BY 4.0 data, MIT code | **Live**, HF `RGBench/RGBench-Cloth-Sim2Real-v1` (dataset viewer errors on images) |
| **DOT** (ICCP 2024 / TPAMI special issue, PR) | Real, time-multiplexed MV with UV cameras + reference camera; UV-fluorescent dye invisible in normal light | 2D/3D correspondences from invisible markers | No hidden layers in folds (white silk swung/shaken/blown/stretched) | Rope, paper, cloth (white silk), hands | Swing, shake, blow, stretch | Claimed robust to heavy occlusion | — | ~200 sequences (TrackDeform3D counts 220 seqs, 20 min) | **CC0 1.0** | **Live**, GMU Dataverse doi:10.13021/orc2020/XXLVXM, v29; C01–C30 archives (likely cloth, ~2.1 GB) added 21 Jan 2025 |
| **Coltraro et al. "Tracking cloth deformation"** (IJRR 2025, PR) | Real, mocap keypoints on cloth | Sparse 3D keypoints | No | Cotton, denim, wool, polyester; A2 & A3 | Shaking, twisting, collisions, hits, self-collision; several speeds | Marker dropout unknown | Mocap rate not on page | 120 recordings | — | **Live**, Zenodo 14644526 + zip on fcoltraro.github.io |
| **cloth-var "Same Action, Different Outcome"** (arXiv 2610.10801, Oct 2026, PP) | Real, OptiTrack 100 Hz, 19 markers per cloth, ZED 2i 30 Hz, 2 Franka FR3 | Sparse 3D markers, robot logs, **sim twins for 4 simulators** | No | Wool 400 g/m², satin 100 g/m², chiffon 76 g/m² (0.7×0.5 m) | Swing-place, dynamic fold, linear join, swing join; repeated ×10 | Some | 100 Hz | 269 rollouts, 27 configs | Not stated ("open-source") | cloth-var.github.io (not opened) |
| **Blanco-Mulero sim-to-real benchmark** (RA-L 2024, PR) | Real, Azure Kinect 1280×720 30 FPS; MiVOS segmentation | Real point clouds + calibration | No | Towel, chequered, linen | Dynamic fling + quasi-static table contact | Single view | 30 FPS | 3 cloths | — | sites.google.com/view/cloth-sim2real-benchmark |
| **TrackDeform3D** (arXiv 2603.17068, PP) | Real, 1 RGB-D 30 Hz, 2 Franka arms, markerless | Pipeline-fitted keypoints (**no independent GT**) | No; method **assumes no occlusion** | Rope, wire, branched rope, harness, rectangular fabric, T-shirt | Pre-recorded robot trajectories | None | 30 Hz | ~110 min, 1,320 sequences of ~5 s | — | roahmlab GitHub; part of the data described as future release |
| **ICRA 2024 Cloth Competition** (IJRR 2026 per MBZUAI record, PR) | Real, ZED 2i 2208×1242 stereo + depth, 2× UR5e | Grasp poses (human-labelled for 503), success flag, final mask → coverage | No | 34 garments (T-shirts, towels; 10 towels from Household Cloth Object Set) | Grasp for in-air unfolding | Crumpled | Start/end observations + video | 679 episodes | Data licence not stated | airo.ugent.be/cloth_competition; github Victorlouisdg/cloth-competition |
| **Household Cloth Object Set** (Garcia-Camacho et al., RA-L 2022, PR) | Real object set + RGB-D scans | Object specs, scans | No | 27 household cloth objects | Benchmark protocols (fold, pile, pick-place) | — | — | 27 objects | — | iri.upc.edu/groups/perception/ClothObjectSet |
| **aRTF Clothes** (arXiv 2401.01734, PP on arXiv) | Real images, 14 household scenes | 2D keypoints | No | T-shirt, towel, shorts | Almost-flattened | — | Images | 1,896 images (Table I sums to 1,886) | — | github tlpss/synthetic-cloth-data |
| **GarmentLab** (NeurIPS 2024, PR) | Isaac Sim, PBD + FEM; real-to-sim asset pipeline | Sim meshes | Sim | ClothesNet garments (11 categories) | 20 tasks in 5 groups **[prior notes]** | — | — | — | — | garmentlab.github.io links GitHub; paper says code "as soon as possible"; real benchmark page gives no GT |
| **SoftGym** (CoRL 2020, PR) | NVIDIA FleX (PyFleX) | Sim particles | Sim | Cloth, rope, fluid | Policy tasks | — | — | — | — | **[prior notes]** |
| **DaXBench** (ICLR 2023 oral, PR) | JAX differentiable sim | Sim state | Sim | Rope, cloth, liquid | 9 tasks, incl. fold cloth/T-shirt | — | — | — | Apache 2.0 | GitHub AdaCompNUS/DaXBench (some algorithms still "pending") |
| **Cloth Funnels data** (ICRA 2023, PR) | SoftGym PyFlex fork | Sim tasks (HDF5) | Sim | CLOTH3D garments | Canonicalised alignment, fling | — | — | 200-instance long-sleeve eval set | — | Download scripts in github real-stanford/cloth-funnels; script URLs not checked |
| **FoldNet++** (CoRL 2026 per arXiv comment) | Synthetic sim, 6 embodiments | Semantic keypoints | Mesh release not stated | 1K T-shirts | Fold + unfold | — | — | 120K episodes | — | pku-epic.github.io/FoldNetXX |
| **SimWeaver** (arXiv 2606.15338, PP) | Sim pipeline for zero-shot RGB sim-to-real | Sim | Sim | 6,000+ assets | 5 deformable tasks | — | — | — | — | "Code & Assets: coming soon" |
| **LeRobot unitreeh1_fold_clothes** | Real teleop | Joints only, no cloth state | No | Clothes | Folding | — | 50 FPS, 2 cams 1280×720 | 38 episodes, 19,000 frames | Apache-2.0 | Live on HF |
| **LeRobot aloha_static_towel** | Real ALOHA | 14-D joints + effort, no cloth state | No | Towel | — | — | 50 FPS, 4 cams 640×480 | 50 episodes, 25,000 frames | Apache-2.0 (card) | Live on HF |
| **Open X-Embodiment cloth subsets** | Mixed | Actions only | No | e.g. UTokyo PR2 tabletop (fold cloth, pick; 192 train / 48 val), `usc_cloth_sim` (~250 MB, simulated) | — | — | — | — | — | TFDS catalog / HF mirror |
| **DROID** (RSS 2024, PR) | Real Franka, 564 scenes, 86 tasks | Actions | No | Laundry room is one example scene; no cloth breakdown found | — | — | — | 76k trajectories, 350 h | — | Not useful for cloth state |
| **HOI4D** (CVPR 2022, PR) | Egocentric RGB-D | Object pose, hand pose | — | 16 (v4) / 20 (v2) categories, described as **rigid + articulated**; no cloth found | — | — | — | 2.4M frames, 4,000 seqs | — | Not relevant |
| **ARCTIC** (CVPR 2023, PR) | Mocap + MV | 3D hand + articulated object meshes, contact | — | Articulated objects (scissors, laptop, …) | — | — | — | 2.1M frames | — | Not relevant (no cloth) |
| **DexYCB** | — | — | — | Rigid YCB objects **[prior knowledge]** | — | — | — | — | — | Not relevant |
| **TrackDLO, CDCPD** | Rope; CDCPD evaluated on Blender sim rope | Marker centroids / sim GT | — | DLO | — | Tip, mid, self-occlusion | — | — | CC BY (TrackDLO) | **[prior notes]** |

### Cited Findings
- VR-Folding HF card: MIT licence, 501 GB, zarr per-frame fields `cloth_verts (4434,3)`, `cloth_nocs_verts`, `grip_vertex_id`, `hand_pose (25,3)`, 30,000-point clouds with `nocs`/`cls`; 3,327 downloads last month — [HF robotflow/vr-folding](https://huggingface.co/datasets/robotflow/vr-folding)
- VR-Folding totals (9,767 videos, ~790K frames, 4 CLOTH3D categories, 10 FPS, Obi physics) — **[prior notes]** [arXiv 2303.13913](https://arxiv.org/html/2303.13913v2)
- ClothCastBench: 10,000 sim episodes; T-shirt, long-sleeve, pants, square sheet × 10 fabric classes; layered depth with up to 5 layers under each pixel, face index + barycentric coords so each pixel maps to a cloth point known at all later frames. Appendix says 6 surfaces, main text 5. No arm-cloth contact (grasp springs only). Real set: 418 WidowX episodes, D455, no mesh. No release link or data licence in the text — [arXiv 2611.29369](https://arxiv.org/html/2611.29369v1)
- Flat'n'Fold: 1,212 human + 887 robot demos, 44 garments, 8 categories, MV RGB-D + point clouds + actions; ~2 TB; CC BY 4.0; published 24 Feb 2025; "Please use the request data button to arrange alternative access"; only readme.txt is downloadable — [Glasgow record](https://researchdata.gla.ac.uk/1881/); [arXiv 2409.18297](https://arxiv.org/abs/2409.18297)
- ClothPose: GarmentTwin replays real RGB-D manipulation in physics sim, then fits pose by optimisation; 30K frames, 2K clips, 600 garments, 10 categories. Page gives no accuracy number. GitHub README "Dataset: Coming soon" — [project](https://sites.google.com/view/clothpose); [GitHub](https://github.com/robotflow-initiative/ClothPose/blob/main/README.md); [ICCV paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Xu_ClothPose_A_Real-world_Benchmark_for_Visual_Analysis_of_Garment_Pose_ICCV_2023_paper.pdf)
- RGBench HF: CC BY 4.0, 7.11 GB, ~100 eval samples, 9 garments, grasp/fold/fling, D455, segmented world-frame point clouds as "real-world ground truth"; viewer fails on images — [HF RGBench](https://huggingface.co/datasets/RGBench/RGBench-Cloth-Sim2Real-v1)
- DOT: ICCP 2024 (TPAMI special issue); UV-fluorescent dye invisible under normal light; ~200 sequences; GMU Dataverse doi:10.13021/orc2020/XXLVXM, CC0 1.0, v29. Archives C01–C30 (802.8 + 656.9 + 687.3 MB) added 21 Jan 2025 and H01–H60 (Aug 2024). The project page banner still says "Cloth will be ready soon", so the C-prefix = cloth reading is unconfirmed — [project](https://fluorescentdot.github.io); [Dataverse](https://dataverse.orc.gmu.edu/dataset.xhtml?persistentId=doi:10.13021/orc2020/XXLVXM); [arXiv 2308.13678](https://arxiv.org/html/2308.13678v2)
- Coltraro et al. IJRR 2025 (DOI 10.1177/02783649251317617): 120 mocap recordings; cotton, denim, wool, polyester; 2 sizes; motions include shaking, twisting, collisions, hits, self-collisions — [project page](https://fcoltraro.github.io/projects/dataset); [Zenodo 14644526](https://zenodo.org/records/14644526)
- cloth-var (Dadgostar, Alenyà, Borràs, arXiv 2610.10801, 7 Oct 2026, PP): 269 rollouts; OptiTrack 100 Hz; 19 markers per cloth; robot repeatability <0.4 mm; dataset + sim twins at cloth-var.github.io — [arXiv HTML](https://arxiv.org/html/2610.10801)
- 4D-DRESS: 106 cameras (53 RGB + 53 IR), 12 MP, 30 FPS; 64 outfits, 520 sequences × 150 frames, 78k frames; 80k-face meshes; 96.8% of frames need no manual fix. Synthetic validation counts only vertices visible from 24 views, "because inner body and cloth vertices are always hidden" — [arXiv 2404.18630](https://arxiv.org/html/2404.18630v1)
- CLOTH4D: 1,000 subjects/outfits, >100,000 clothed meshes, 289 actions, CLO + Mixamo; 30k subset; sources on request — [CVF](https://openaccess.thecvf.com/content/CVPR2023/html/Zou_CLOTH4D_A_Dataset_for_Clothed_Human_Reconstruction_CVPR_2023_paper.html); [GitHub](https://github.com/AemikaChow/CLOTH4D)
- ActorsHQ: 160 cameras × 12 MP, 8 actors, 16 sequences, 39,765 frames, per-frame meshes — [HumanRF arXiv 2305.06356](https://arxiv.org/pdf/2305.06356)
- TrackDeform3D: one RGB-D camera, 30 Hz, 1,320 sequences (~110 min); keypoints come from its own pipeline; it assumes no occlusion. Table I: fabric edge error 2.99 mm, Chamfer 7.52 mm — [arXiv 2603.17068](https://arxiv.org/html/2603.17068)
- ICRA 2024 Cloth Competition: 679 episodes, 34 garments, ZED 2i 2208×1242, 2× UR5e; metrics are coverage (current/max projected area), grasp success, coverage given success; winner 0.60 average coverage — [arXiv 2508.16749](https://arxiv.org/html/2508.16749v2)
- Household Cloth Object Set (RA-L 2022): 27 objects, RGB-D data and scans public — [arXiv 2111.01527](https://arxiv.org/abs/2111.01527); [IRI page](https://www.iri.upc.edu/groups/perception/ClothObjectSet)
- ClothesNet ~4,400 models, 11 categories (CVF HTML abstract says ~4,000) — [arXiv 2308.09987](https://arxiv.org/pdf/2308.09987)
- GarmentLab NeurIPS 2024: project page links GitHub and a "real-world benchmark" page, but gives no GT, garment list or numbers for it — [garmentlab.github.io](https://garmentlab.github.io/)
- DaXBench ICLR 2023 oral: 9 tasks across rope, cloth and liquid; JAX; Apache 2.0 — [arXiv 2210.13066](https://www.arxiv.org/abs/2210.13066); [GitHub](https://github.com/AdaCompNUS/DaXBench)
- Cloth Funnels data via download scripts, 200-instance long-sleeve eval HDF5, PyFlex fork — [GitHub](https://github.com/real-stanford/cloth-funnels)
- FoldNet++: 1K T-shirts, 120K episodes, 6 embodiments, keypoints, CoRL 2026; >90% real success claimed — [arXiv 2609.12433](https://arxiv.org/abs/2609.12433)
- LeRobot `unitreeh1_fold_clothes`: 38 episodes, 19,000 frames, 50 FPS, 2 × 1280×720, Apache-2.0, state 19-D / action 40-D — [HF](https://huggingface.co/datasets/lerobot/unitreeh1_fold_clothes)
- LeRobot `aloha_static_towel`: 50 episodes, 25,000 frames, 50 FPS, 4 × 640×480 — [HF](https://huggingface.co/datasets/lerobot/aloha_static_towel)
- OXE: UTokyo PR2 tabletop (fold cloth, pick) 192 train / 48 val — [TFDS](https://www.tensorflow.org/datasets/catalog/utokyo_pr2_tabletop_manipulation_converted_externally_to_rlds); `usc_cloth_sim` ~250 MB — [HF mirror](https://huggingface.co/datasets/jxu124/OpenX-Embodiment/tree/7655894e7457130bdae6694f475c9c3cc98ad254/usc_cloth_sim_converted_externally_to_rlds)
- DROID: 76k trajectories, 564 scenes, 86 tasks; a laundry room is one example scene; no cloth task count found — [arXiv 2403.12945](https://arxiv.org/html/2403.12945)
- HOI4D categories are described as rigid and articulated — [arXiv 2203.01577](https://arxiv.org/html/2203.01577v4). ARCTIC uses articulated objects — [MPI](https://is.mpg.de/ps/en/publications/arctic)

### Inferences
- **What each dataset can validate for this project:**
  - Hidden-particle error, layer order, identity drift: VR-Folding (current) and ClothCastBench, both sim only. ClothCastBench's per-pixel layer labels would allow a direct **"wrong-layer rate"** metric and a second simulator/renderer (mass-spring + EEVEE vs Obi/Unity) for a cross-simulator check of the 0.7-spacing stacking finding.
  - Real hidden parts: Flat'n'Fold, if access is granted. Cross-view visibility gives GT for points hidden in the input view but seen by other views. Folded inner layers are still not covered.
  - Real dynamics / forecast-model fidelity: Coltraro, cloth-var, Blanco-Mulero, RGBench.
  - Real point re-identification / tracking without texture leakage: DOT (if the C archives are cloth).
  - Grasp/coverage tasks only: ICRA 2024 competition, LeRobot/OXE.
- cloth-var's run-to-run spread is directly relevant to forecast limits. Repeating the same action gives dispersions of 55–118 mm for light cloths in dynamic folding. A deterministic forecast cannot beat that spread, so ensemble spread should be calibrated against it.
- Human-body datasets (4D-DRESS, CLOTH4D, ActorsHQ) do not help with manipulation. Even 4D-DRESS with 106 cameras cannot label inner layers. That is strong evidence that multi-view domes alone do not solve hidden-layer GT.

### Gaps
- ClothCastBench release status and licence: not found (no link in text; the last 13.5k characters of the HTML were not read).
- DOT C01–C30 contents unconfirmed (README not read); project banner contradicts Dataverse file list.
- ClothesNet, 4D-DRESS, ActorsHQ, cloth-var and Blanco-Mulero sites were not opened, so "link alive" is unverified for them.
- RoboCloth (arXiv 2610.21090) turned out to be a **material reflectance** dataset (500 cloth materials × ~580 camera-light configurations), not manipulation. No manipulation dataset named "RoboCloth" was found.
- No full OXE cloth subset list found (spreadsheet not retrievable). DROID cloth episode count unknown.
- Cloth3D numbers and SoftGym/PlasticineLab details were not re-verified (PlasticineLab is plasticine only; no cloth).

---

## Q2. How can real hidden cloth layers be captured, and with what accuracy?

### Takeaway
No cloth-manipulation dataset found uses X-ray/CT, EM trackers, RFID or fibre-optic sensing for hidden-layer GT. The
methods actually used are:
- invisible UV/IR markers + multi-view (DOT; STIR in surgery);
- mocap markers (Coltraro; cloth-var, 19 markers, 100 Hz);
- sim replay-and-fit (ClothPose/GarmentTwin);
- multi-view cross-visibility (Flat'n'Fold, 4D-DRESS).

None measures folded inner layers densely. The measured noise floors from cloth-var (2–4 mm without regrasp, 12–27 mm
with regrasp) are the best real numbers for what "GT accuracy" means in a manipulation rig.

### Cited Findings
- DOT: UV-fluorescent dye visible only under UV light; time-multiplexed MV UV + reference cameras; prior notes say 33 UV cameras. No accuracy figure on project page — [fluorescentdot.github.io](https://fluorescentdot.github.io); [arXiv 2308.13678](https://arxiv.org/html/2308.13678v2)
- STIR (surgery): ICG IR tattoos invisible to visible-light algorithms; only start/end points labelled — **[prior notes]** [arXiv 2309.16782](https://arxiv.org/html/2309.16782v1)
- cloth-var mocap rig: OptiTrack 100 Hz, 19 markers per cloth. Sensing floor ε is 2–4 mm without regrasp and 12–27 mm with regrasp; task floors ≤2.1 mm and <1 mm; robot repeatability <0.4 mm — [arXiv 2610.10801](https://arxiv.org/html/2610.10801)
- ClothPose: GT is a sim-replay pose fitted by optimisation, not a measurement; the page gives no accuracy number. A search summary quoted ~0.2 cm, but I **could not confirm it** on the page — [project](https://sites.google.com/view/clothpose)
- 4D-DRESS (106 cameras) still cannot see inner layers; its accuracy evaluation is restricted to visible vertices — [arXiv 2404.18630](https://arxiv.org/html/2404.18630v1)
- ClothCast real split explicitly has no hidden-layer GT ("real data has no cloth mesh") — [arXiv 2611.29369](https://arxiv.org/html/2611.29369v1)
- EM tracking: a 3DBODY.TECH 2025 abstract tracks Polhemus EM sensors hidden under clothing against Vicon GT. It reports spatially varying EM distortions that hurt calibration; no cloth-deformation use — [3DBODY.TECH 2025 abstract](https://www.proc.3dbody.tech/papers/2025/2533abs.pdf)
- X-ray CT is used for stacked woven composite plies (~20 µm voxels, nesting of layers, 3D U-Net segmentation), not for folded garments; static only — [arXiv 2508.10943](https://web3.arxiv.org/pdf/2508.10943); micro-CT fabric appearance models — [Zhao et al. SIGGRAPH 2011](https://research.cs.cornell.edu/ctcloth-sg11/download/ctcloth-sg11.pdf)
- Transparent UV-fluorescent paint with programmable UV LEDs gives paired normal/UV images for label collection (NSF-hosted paper) — [par.nsf.gov 10400253](https://par.nsf.gov/servlets/purl/10400253) (search snippet only)
- Earlier session numbers: capacitive folding textiles ~1 cm error on 22.5 cm patches; FBG fibre-optic shape sensing ~0.35–1.15 mm mean error along a fibre; White et al. 2007 colour-coded triangle prints for occluded-cloth capture — **[prior notes]** `Cloth hidden state math deep dive/analogous_tech_sensing.md`
- No source found for an under-table (transparent acrylic) camera for cloth manipulation — search, 3 Dec 2026

### Inferences
- The cheapest real hidden-layer GT rig consistent with the literature combines:
  - DOT-style UV ink on both garment faces;
  - a transparent table with a camera below, which sees the bottom layer (not sourced as used for cloth; novel as a GT method as far as searched);
  - sparse mocap markers sewn between layers. Markers are lost under folds unless EM sensors are used, and EM has distortion problems.
  This still leaves middle layers of 3+ layer stacks unobserved. Those would need sewn-in fibre-optic/EM sensors or a post-hoc static CT scan of the final folded state (endpoint GT only).
- An **endpoint-only** GT (static scan or careful unfold-and-measure after the episode) would test the brief's key claim directly: hidden cloth is carried 2.6–5.5 spacings and sits in 0.7-spacing stacks. STIR uses the same start/end-only labelling.

### Gaps
- No numbers found for EM-tracker accuracy inside folded fabric, RFID thread localisation, or CT of folded garments.
- DOT reconstruction accuracy numbers were not retrieved (not on project page).

---

## Q3. What does the evidence say about the sim-to-real gap for cloth perception and dynamics?

### Takeaway
Texture/appearance is the factor with the largest measured effect on visual perception:
- aRTF uniform-colour vs random-texture synthetic training: 35.1 vs 54.3 mAP;
- SimWeaver real-data baseline under texture shift: 13.0% success vs 69.6% under lighting shift.

The visual sim-to-real gap for cloth keypoints is ~18 mAP / 11 px overall, and largest on T-shirts (81.8 → 58.2 mAP).
For dynamics, calibrated simulators still miss real markers by 37–94 mm in dynamic tasks and cannot reproduce run-to-run
variability. Cloth material explains 61% of variance.

### Cited Findings
- aRTF Clothes (Lips et al., arXiv 2401.01734 v2, PP on arXiv):
  - Sim-to-sim 82.1 mAP / 6.8 px AKD vs sim-to-real 64.3 / 18.1; per category, T-shirt 81.8 → 58.2, towel 84.7 → 83.2, shorts 79.8 → 51.4.
  - Real-only 59.8 / 16.8; sim + real fine-tune 74.2 / 8.7.
  - Ablations (T-shirt):
    - Meshes: Cloth3D subset 43.4 mAP vs single-layer procedural 54.3 vs undeformed 53.8.
    - Materials: random PolyHaven textures 54.3 vs cloth-tailored procedural 49.0 vs uniform colour 35.1.
  - No numeric lighting or distractor ablation — [arXiv 2401.01734](https://arxiv.org/html/2401.01734)
- SimWeaver (arXiv 2606.15338, PP), project page:
  - Silk-grasp robustness, real-data baseline vs SimWeaver: texture shift 13.0% vs 100%, lighting 69.6% vs 100%, rotation 8.7% vs 100%.
  - Removing sensor-aware image augmentation → 0% real success on all 5 tasks.
  - Point-cloud DP3 baseline on the same 200 sim demos → 0/5 real tasks.
  - Isaac Sim 0% and Newton VBD 0% (77.5% penetration) on bimanual garment grasping.
  - These are the authors' own claims. Code "coming soon" — [simweaver.github.io](https://simweaver.github.io/)
- Non-cloth proxy (cube localisation): texture randomisation cut error from 7.55 to 2.52 cm; lighting randomisation added nothing — [arXiv 2307.15320](https://arxiv.org/pdf/2307.15320) (search snippet)
- Matas et al. 2018: uniformly sampled texture colours hurt deformable sim-to-real transfer — [arXiv 1806.07851](https://arxiv.org/pdf/1806.07851) (search snippet)
- Blanco-Mulero (RA-L 2024), unidirectional L1 Chamfer between sim mesh and real point cloud:
  - Towel dynamic CD: MuJoCo 0.079, Bullet 0.155, Flex 0.168, SOFA 0.078.
  - Quasi-static CD is 0.072–0.102 for all simulators.
  - Flex has the largest variance in dynamic tasks (±0.13). Units are not given in the extracted text (likely metres) — [arXiv 2310.09543 HTML](https://arxiv.org/html/2310.09543)
- cloth-var (arXiv 2610.10801, PP):
  - Calibrated marker error on held-out rollouts: Clothilde 37–48 mm, Isaac Lab PhysX 70–78 mm, Genesis PBD 82–90 mm, Newton VBD 79–94 mm.
  - No simulator reproduces real variability magnitude or ordering.
  - Real dispersion ranges from 1.2 mm to 118 mm (96×). Variance share: cloth 61%, task 10%, speed 6%.
  - Task 2 dynamic fold: brown wool 7–12 mm, light cloths 55–118 mm; landing error 7–41 cm — [arXiv 2610.10801](https://arxiv.org/html/2610.10801)
- ClothCast real transfer: 35.3 mm vs sensor depth (coverage 0.66) on real vs 14.0 mm visible-surface Chamfer in sim — not the same metric, so not a clean gap — [arXiv 2611.29369](https://arxiv.org/html/2611.29369v1)
- Seam-to-Graph (arXiv 2606.15171, PP): no numeric sim-vs-real comparison; real GT is a pseudo-reference (multi-frame mean) — [arXiv 2606.15171](https://arxiv.org/html/2606.15171)
- Brief's own measured fact (for comparison): a real tracker adds +20% to +75% to hidden error on VR-Folding — `00_project_brief.md`

### Inferences
- For the project's perception input (TAPNext++ tracks), garment texture is the highest-risk gap. Garments with little texture (T-shirts, uniform colours) are both the largest keypoint-gap category in aRTF and the case where point trackers lose identity. This matches the brief's finding that coded-print cloth helps re-ID but did not suffice alone.
- For the forecast model: material explains most real variability (61%) and simulators are off by 4–9 cm in dynamic tasks. That suggests:
  - online material/parameter identification, or material-conditioned ensembles, should matter more than more garment geometry;
  - evaluation should report error relative to the real run-to-run spread, not only absolute cm.
- Hands: no measured number found for hand-occlusion-specific sim-to-real effects on cloth perception.

### Gaps
- No cloth study isolates lighting vs texture vs sensor noise vs motion blur vs hands with numbers in one controlled ablation.
- Blanco-Mulero units not confirmed.

---

## Q4. Which evaluation metrics are used, and do they penalise physically meaningful errors?

### Takeaway
The common metrics are visible-surface Chamfer, Dcorr / A3cm / A5cm, keypoint error/mAP, coverage and IoU. None
explicitly penalises a **wrong layer** or **layer-order inversion**. Only per-vertex correspondence metrics (Dcorr, the
project's particle error) penalise identity drift. Only ClothCastBench (2026) reports occluded-cloth error separately.
Threshold metrics like A3cm can count wrong-layer estimates as correct, because stack spacing (3 mm–3 cm per the brief)
is within the 3 cm threshold.

### Cited Findings
- GarmentNets/GarmentTracking metrics: Chamfer (cm); Dcorr = per-vertex L2 via NOCS correspondence (cm); A3cm/A5cm/A10cm = fraction of frames with Dcorr under the threshold; NOCS error. Best VR-Folding folding Dcorr ~3.3–4.6 cm — **[prior notes]** [arXiv 2303.13913](https://arxiv.org/html/2303.13913v2)
- ClothCast: headline is visible-surface Chamfer. Table 4 separates occluded-cloth error: 14.2 mm (surface-only supervision) → 9.4 mm (4 layers); full-geometry CD 16.4 → 13.4 mm. Also PSNR/SSIM/LPIPS and coverage — [arXiv 2611.29369](https://arxiv.org/html/2611.29369v1)
- ICRA 2024 competition: coverage = current / max projected area; grasp success; scored on all trials — [arXiv 2508.16749](https://arxiv.org/html/2508.16749v2)
- 4D-DRESS: CD, normal consistency, IoU, stretching energy E_str (simulation benchmark), mIoU for parsing — [arXiv 2404.18630](https://arxiv.org/html/2404.18630v1)
- Blanco-Mulero: unidirectional CD and Hausdorff (L1), sim → real — [arXiv 2310.09543](https://arxiv.org/html/2310.09543)
- TrackDeform3D: edge-length RMSE, Chamfer, F-score, % frames under thresholds — [arXiv 2603.17068](https://arxiv.org/html/2603.17068)
- aRTF: mAP at 2/4/8 px and average keypoint distance — [arXiv 2401.01734](https://arxiv.org/html/2401.01734)
- cloth-var: dispersion D̄c across repeated rollouts and speed contrast ΓD; reports variability relative to a measured sensing floor — [arXiv 2610.10801](https://arxiv.org/html/2610.10801)

### Inferences
How each metric handles the error types that matter here:

| Metric | Wrong layer (same xy, other side of stack) | Identity drift (right surface, wrong particle) | Hidden-only error | Physically implausible (interpenetration, in front of visible surface) |
|---|---|---|---|---|
| Chamfer (sym/unidir) | Barely: penalty ≈ stack gap (mm) | **No** (no correspondence) | Only if computed on hidden points | No |
| Dcorr (per-vertex) | Yes, but only by the gap distance (small) | **Yes** | Only if split by visibility | No |
| A3cm / A5cm | **Usually not** (gap < 3 cm) | Partly | No | No |
| Keypoint error / mAP | No (2D) | For keypoints only | No | No |
| Coverage / IoU | No | No | No | No |
| ClothCast occluded-cloth CD | Partly (layer-aware GT, but still Chamfer) | No | **Yes** | No |
| E_str stretching energy (4D-DRESS) | No | No | No | Partly (strain plausibility) |

- Proposed SDK metrics, none found in any benchmark:
  1. **Layer-order accuracy**: for each pixel ray, is the predicted depth order of particles the same as GT? ClothCastBench's layered labels or VR-Folding meshes allow this.
  2. **Front-of-visible violation rate**: fraction of hidden estimates that lie in front of the observed depth surface. This is the RGBench failure mode in the brief, and it is computable on real data without hidden GT.
  3. Hidden error reported **relative to stack spacing and to the real run-to-run spread** (cloth-var).
  4. Calibration metrics (coverage of conformal intervals) split by visible / hidden / reappeared.
- Metric 2 and reappearance-based checks are the only hidden-state checks that real single-view data (RGBench, Flat'n'Fold single view) can support without new capture.

### Gaps
- I did not find any published benchmark metric for layer order, penetration, or "in front of visible surface" for cloth state estimation. Absence was checked only via the datasets reviewed here, not a dedicated metric search.
