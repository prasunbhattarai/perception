# Licence-clean training data for cloth motion and hidden-state models (8 Dec 2026)

Checked on 8 Dec 2026, mostly against the primary pages (dataset cards, LICENSE files, papers).
"Unverified" marks claims I could not check at the source. This is not legal advice.

## Summary

1. The only public garment data with **full 3-D state over time** (every vertex, hidden ones included) that is **licensed for commercial use** is the robot-manipulation subset of the ClothTransformer dataset (CC BY 4.0, 1,000 sim trajectories × 240 frames). It contains no folding or flattening.
2. VR-Folding is labelled MIT, but its paper says "All the garment meshes used in our system are from CLOTH3D", and the CLOTH3D challenge rules say "The dataset can not be used for commercial purposes". Treat it as non-commercial until the authors answer.
3. CLOTH3D taints most robot-cloth data: FlingBot shirts, Cloth Funnels, UniGarmentManip and GarmentLab (which also uses ClothesNet, "For non-commercial and scientific research purposes only").
4. Real datasets with a commercial licence exist (Flat'n'Fold, RGBench Sim2Real, both CC BY 4.0). They give point clouds and hand/robot actions, **not** hidden 3-D state.
5. Commercially usable garment meshes exist: the Style3D garments shipped with Newton (BSD-3-Clause, includes `Female_T_Shirt`, already sewn), GarmentCode patterns (MIT), GarmentCodeData and the 2021 sewing-pattern dataset (CC BY 4.0), FoldNet meshes (CC BY 4.0).
6. Trap: GarmentCode's own simulator is a Warp fork under the NVIDIA Source Code License, "allows only non-commercial use". Use the patterns, but sew and simulate in Newton (Apache-2.0).
7. Trap: our own `garment_sim.py` runs on VR-Folding T-shirt meshes, so its output inherits CLOTH3D's terms. Swap the meshes.
8. Motion: scripted policies are ours. Flat'n'Fold gives 1,212 real human and 887 robot folding demonstrations under CC BY 4.0, which can drive the simulator.
9. Cheapest clean plan: Newton + Style3D/GarmentCode T-shirts + scripted and Flat'n'Fold-driven motions, gated by the existing sim-vs-real check. About 60 s per episode on the RTX 4050: 1,000 episodes in about 17 h, VR-Folding scale (about 10k) in about 4–7 days. Cost: electricity.
10. Precedent is strong: FlingBot, Cloth Funnels, FoldNet/FoldNet++ (a company, Galaxy General Robotics, hosts FoldNet++) trained on sim only and worked on real garments.

## 1. Datasets

"Hidden GT" = every vertex position known each frame, including parts that are buried or covered.

| Dataset | Licence (verbatim) + URL | Built on | Ground truth | Size | Commercial? |
|---|---|---|---|---|---|
| VR-Folding (GarmentTracking, CVPR 2023) | Card: "license: mit" — https://huggingface.co/datasets/robotflow/vr-folding . Paper: "All the garment meshes used in our system are from CLOTH3D" — https://arxiv.org/html/2303.13913 | CLOTH3D meshes, Unity + Obi sim, human VR hands | Full mesh per frame (hidden GT), NOCS, hand poses, 4-view RGB-D | 9,767 videos, 790K frames, 4 categories; 501 GB | **Unclear → treat as No.** MIT label does not clear CLOTH3D. |
| CLOTH3D / CLOTH3D++ | "The dataset can not be used for commercial purposes." — https://chalearnlap.cvc.uab.cat/challenge/40/description/ . Dataset page states no licence, only "you must register" — https://chalearnlap.cvc.uab.cat/dataset/38/description/ | SMPL bodies + mocap | Full mesh per frame (on bodies, not manipulation) | >2M frames, 8K+ sequences | **No** |
| GIM3D | "Any other use, in particular any use for commercial purposes, is prohibited." "The original unmerged 3D models come from the CLOTH3D dataset" — https://github.com/PietroMsn/GIM3D | CLOTH3D | Static meshes | — | **No** |
| ClothesNet (ICCV 2023) | "For non-commercial and scientific research purposes only." "You are not allowed to forward or distribute the data." — https://sites.google.com/view/clothesnet | Unknown source | Static meshes + keypoints, boundary lines | ~4,000–4,400 models, 11 categories | **No** |
| GarmentLab (NeurIPS 2024) | No licence shown on repo — https://github.com/GarmentLab/GarmentLab . Assets "from ... ClothesNet, Cloth3D, ShapeNet" | ClothesNet, CLOTH3D | Sim environment, no fixed dataset | 9,000+ objects | **No** (inherits ClothesNet/CLOTH3D) |
| DexGarmentLab (NeurIPS 2025) | No licence shown; "based on 2500+ garments", source not stated — https://github.com/wayrise/DexGarmentLab | Unverified (likely ClothesNet) | Sim environment | 2,500+ garments | **Unclear** |
| UniGarmentManip | No licence found. Paper uses CLOTH3D assets — https://arxiv.org/pdf/2405.06903 | CLOTH3D | Sim | — | **No** (CLOTH3D) |
| FlingBot | No licence shown on repo; shirt set uses "Cloth3D meshes" — https://github.com/real-stanford/flingbot | Squares (ours to remake) + CLOTH3D shirts | Sim tasks (PyFlex) | hdf5 task files | Squares: unclear; shirts: **No** |
| Cloth Funnels | Repo "MIT license" (code). Paper: "a filtered subset of meshes from Cloth3D" — https://github.com/real-stanford/cloth-funnels , https://arxiv.org/html/2210.09347 | CLOTH3D, PyFlex | Sim tasks | — | Code yes; data **No** |
| **ClothTransformer dataset** (2026) | "Released under CC BY 4.0." Robot subset meshes: "Dataset of 3D Garments with Sewing Patterns (CC BY 4.0)" — https://huggingface.co/datasets/YuCrazing1/ClothTransformer-dataset | Korosteleva 2021 garments, GIPC solver | **Full vertex positions every frame (hidden GT)**, topology, UVs, collider | Robot subset: 1,000 seq × 240 frames, 1k–4k verts. Whole set 2,056 seq, 33.7 GB | **Yes** (robot subset). Body subset lists "SMPL-Body (CC BY 4.0)" — unverified; SMPL is usually non-commercial, avoid that subset. Gripper motion not described (not folding). |
| FoldNet (2025) | "cc-by-4.0" — https://huggingface.co/datasets/Bowie375/FoldNet | Hand-made templates + Bezier curves (paper), PyFlex | Static meshes + keypoints, UVs | >4,000 meshes, 4 categories incl. T-shirt; 6.36 GB | **Yes** (meshes). No trajectories released here. |
| FoldNet++ (CoRL 2026) | "cc-by-nc-4.0" — https://huggingface.co/datasets/GalaxyGeneralRobotics/FoldNetXX | FEM sim, T-shirts | RGB views, actions; per-frame mesh not mentioned | 120K episodes, 224 GB | **No** |
| GarmentCodeData (ECCV 2024) | "Creative Commons Attribution 4.0 International" — https://www.research-collection.ethz.ch/entities/researchdata/d9df8fe3-2add-49a2-bb58-21750ca7970c | GarmentCode, CAESAR-based body model, XPBD Warp fork | Patterns + static drapes on bodies | 115,000 samples | **Yes** for data as licensed. Bodies come from a CAESAR-based model (provenance unverified); we only need the garments. |
| Dataset of 3D Garments with Sewing Patterns (2021) | "Creative Commons Attribution 4.0 International" — https://zenodo.org/records/5267549 | Garment Pattern Generator | Patterns + static drapes | >23,500 garments, 19 base types | **Yes** |
| Flat'n'Fold (2024) | "This dataset is licensed with a Creative Commons Attribution CC-BY 4.0 license." — https://researchdata.gla.ac.uk/1881/ | Real garments | Multi-view RGB-D, point clouds, human + robot actions. **No hidden GT.** | 1,212 human + 887 robot demos, 44 garments, 8 categories; ~2 TB, on request | **Yes** |
| RGBench Sim2Real (AAAI 2026) | Data: "CC-BY 4.0 — attribution required, commercial use permitted." — https://huggingface.co/datasets/RGBench/RGBench-Cloth-Sim2Real-v1 . Full asset library: "RGBench Project-Specific **Non-Commercial** Research License" — https://github.com/hwk0809/RGBench | Real captures + a few meshes | Segmented point clouds, robot joints; meshes are sim inputs. No hidden GT. | 98 sessions, 9 garments, 7.1 GB | Capture data **yes**. Meshes inside it: **unclear** (library is NC). |
| ICRA 2024 Cloth Competition | No dataset licence found (arXiv "CC BY 4.0" label covers the paper) — https://arxiv.org/html/2508.16749v2 | Real | Stereo RGB-D, grasp pose, masks. No mesh. | 679 attempts, 34 garments | **Unclear** |
| Coltraro cloth tracking | "Creative Commons Attribution Share Alike 4.0 International" — https://zenodo.org/records/14644526 | Real flat textiles | Mocap keypoints only | 120 recordings, 27 MB | Yes (share-alike) — useful only for checking sim material |
| ClothDojo, ClothAtlas, Deform360, RGBench sim | No data licence stated on any page — https://clothdojo.github.io/ , https://clothatlas.github.io/ , https://arxiv.org/abs/2607.05390 , https://rgbench.github.io/ | — | — | — | **Unclear** / not released |
| "DeformNet" | No garment dataset of that name found. DeformNet is a 2018 method paper — https://arxiv.org/pdf/1809.10305 | — | — | — | n/a |
| "UniGarment" | No dataset of that name found; closest is UniGarmentManip (above) | — | — | — | n/a |

## 2. Garment meshes and pattern tools

| Source | Licence (verbatim) + URL | What you get | Sewn? Works in Newton? | Commercial? |
|---|---|---|---|---|
| **Style3D garments in newton-assets** | "BSD 3-Clause license", "Copyright (c) 2025 Style3D" — https://raw.githubusercontent.com/newton-physics/newton-assets/main/style3d/LICENSE | `Female_T_Shirt`, `Women_Sweatshirt`, `Women_Skirt`, `h1_jacket`, `h1_cake_skirt` (USD). Merged 3-D mesh plus 2-D pattern (UV) per garment | Already merged (sewn). Loaded by Newton's `cloth_style3d` example with `SolverStyle3D` | **Yes** (keep the notice) |
| GarmentCode (pattern language + configurator) | "MIT License", "Copyright (c) 2024 Maria Korosteleva" — https://github.com/maria-korosteleva/GarmentCode/blob/main/LICENSE | Parametric patterns: T-shirts, shirts, pants, dresses; JSON panels + stitches | Yes, but its draping sim is the fork below. Re-implement stitching in Newton (panel mesh + merge stitched edge vertices). | **Yes** |
| NvidiaWarp-GarmentCode (GarmentCode's simulator) | "the license currently allows only non-commercial use of this code" (NVIDIA Source Code License, forked from Warp v1.0.0-beta.6) — https://github.com/maria-korosteleva/NvidiaWarp-GarmentCode | XPBD draping | — | **No.** Do not use it to make training data. Current Warp is Apache-2.0 (https://github.com/NVIDIA/warp). |
| GarmentCodeData / 2021 pattern dataset | CC BY 4.0 (see table 1) | 115K / 23.5K patterns with rest meshes | Patterns can be re-sewn in Newton | **Yes** |
| FoldNet meshes | "cc-by-4.0" | 4K+ T-shirt, vest, hoodie, trousers meshes with keypoints | Template meshes for PyFlex; should load in Newton as triangle meshes (untested) | **Yes** |
| FreeSewing | "License: MIT" — https://codeberg.org/freesewing/freesewing | Made-to-measure 2-D patterns (SVG/PDF) | 2-D only; we would triangulate and sew. Tee design in repo unverified. | **Yes** |
| Marketplace assets (CLO/Marvelous/ArtStation, Sketchfab CC) | Per asset; not checked | Single garments | Varies | Check each; many marketplace licences now restrict AI training |
| Objaverse | Per object CC licences (as noted by ClothTransformer card) | Few clean garments | — | Per object |

## 3. Motion sources

| Source | Licence | Use |
|---|---|---|
| Our own scripted policies (grasp, lift, drag, place, fold along keypoint lines) | Ours | Main driver. FoldNet's keypoint policies are the model to copy (method, not code). |
| Flat'n'Fold human + robot actions | CC BY 4.0 | Real folding/flattening hand trajectories. Retarget grasp points onto sim T-shirts. Note: the GitHub SharePoint link has expired; access is by request (see `research_notes/flatnfold_data_request.md`). |
| RGBench Sim2Real robot joints | CC BY 4.0 | Small set of real bimanual motions; good for checking sim realism. |
| VR-Folding hand trajectories | Card says MIT; recorded on CLOTH3D garments | Grey. Use only statistics (lift heights, grasp counts, rest times), which we already measured, unless the authors confirm. |
| CMU Graphics Lab mocap | Widely reported as free for all uses but no resale; primary page failed TLS check — **unverified** | Whole-body motion, not folding. Low value. |
| AMASS / SMPL-based mocap | Non-commercial (not re-checked today) | Avoid. |

## 4. Recommended data plan

Goal: replace every CLOTH3D-derived input with clean ones, then rebuild a VR-Folding-like set.

| Step | What | Time | Cost |
|---|---|---|---|
| 0 | Send the two licence emails already drafted (`reports/Licence request drafts 2026-12-08.md`). If CLOTH3D says yes, most of this plan becomes optional. | 1 h | 0 |
| 1 | Swap meshes in `studies/garment_sim.py`: load Style3D `Female_T_Shirt` (already sewn, so no seam bug). Remesh to 6–7k vertices to match today's speed. | 1–2 days | 0 |
| 2 | Add T-shirt variety: 50–200 GarmentCode T-shirt patterns (sleeve length, width, length). Sew in Newton by merging stitched edge vertices; drape flat on the table. | 3–5 days | 0 |
| 3 | Motions: reuse the round-3 handling that passed the sim-vs-real check (two hands 70%, edge grasps 65%, lift 10–30 cm). Add scripted fold lines. Later add Flat'n'Fold-retargeted grasps. | 2–3 days | 0 |
| 4 | Validity gate (as before): wrong-layer rate in sim within 0.5–1.5× real on fresh T-shirts. Do not train before it passes. | 1 day | 0 |
| 5 | Generate 1,000 episodes, train, compare with the VR-trained model on VR-mid (headline). | ~17 h compute + 1 day | Electricity |
| 6 | If it holds, scale to ~10k episodes (VR-Folding size). | 4–7 days compute | Electricity |
| Optional | Pre-train the motion model on ClothTransformer robot subset (1,000 × 240 frames, CC BY). | 1–2 days | 0 |

Compute estimate (RTX 4050, 6 GB, 15 GB RAM):
- Measured: about 60 s per episode, Newton VBD with self-contact, 6–7k vertices (`reports/Pick-up and reverse - the idea and how to build it.md`).
- 1,000 episodes ≈ 17 h. 10,000 ≈ 7 days on one process, about 3.5–4 days with 2 processes (the RAM limit allows 2 heavy jobs).
- Storage: 10k episodes × ~80 frames × 7k verts × 3 floats × 2 bytes (fp16) ≈ 35 GB for vertex data alone; depth renders add more. Store renders at low resolution or render on the fly.
- Optional cloud GPU to go faster: not needed for 1,000 episodes.

Evaluation data: keep VR-Folding only as an internal research benchmark until licence is clear. Use Flat'n'Fold (CC BY) as the clean real test set for visible points.

## 5. Risks

- **Licence of trained weights.** Models trained on VR-Folding today are research-only. Clean models need clean retraining, not fine-tuning from the old weights.
- **Sim-to-real gap.** Our 5 Dec check showed sim can mismatch real (rounds 1–2 failed). The gate in step 4 is required. LeHome 2026 also reported failed zero-shot transfer (search result, not read in full).
- **Fewer garment shapes.** CLOTH3D has thousands of T-shirts. Clean T-shirts will start at a few dozen. GarmentCode variation must make up the gap.
- **Sewing in Newton.** New code; seam bugs happened before. Style3D garments avoid it because they are already merged.
- **Attribution duties.** CC BY and BSD need credits in the SDK docs. CC BY-SA (Coltraro) would make derived data share-alike; use it only to tune material.
- **Unverified items:** ClothTransformer's "SMPL-Body (CC BY 4.0)" claim; CMU mocap terms; FreeSewing tee design; DexGarmentLab asset source; ICRA cloth competition data licence; RGBench Sim2Real mesh licence.
- **GarmentCodeData bodies** come from a CAESAR-based model. We do not need bodies for table-top folding, so drop them.

## 6. Precedent: sim-only training that worked on real cloth

| Work | What was trained in sim | Real result | Source |
|---|---|---|---|
| FlingBot (CoRL 2021) | Dynamic flinging policy, PyFlex, squares + CLOTH3D shirts | Transferred to real cloth (from memory; exact numbers not re-checked) | https://github.com/real-stanford/flingbot |
| Cloth Funnels (ICRA 2023) | Canonicalisation policy, CLOTH3D in sim | Real garments (from memory) | https://arxiv.org/abs/2210.09347 |
| FoldNet (2025) | Folding policy on procedural meshes, PyFlex | Paper says it transfers to real | https://arxiv.org/abs/2505.09109 |
| FoldNet++ (CoRL 2026), Galaxy General Robotics | 120K synthetic T-shirt episodes | "over 90% end-to-end success" on unseen real environments and T-shirts | https://arxiv.org/abs/2609.12433 |
| Right-Side-Out (2025) | Garment reversal, MPM sim | "trained entirely in simulation deploy zero-shot ... up to 81.3% success" (search snippet) | https://arxiv.org/pdf/2509.15953 |
| RotateIt! (2026) | Unfolding + folding, sim only | 75.6% S@3 on eight unseen real garments (search snippet) | https://arxiv.org/pdf/2609.19817 |

None of these predict hidden 3-D state; they train policies. Sim-only training for hidden-state estimation on real garments (e.g. GarmentNets, MEDOR) was done on CLOTH3D; not re-checked today.

## 7. Sources

- VR-Folding card: https://huggingface.co/datasets/robotflow/vr-folding
- GarmentTracking paper: https://arxiv.org/html/2303.13913
- CLOTH3D challenge rules: https://chalearnlap.cvc.uab.cat/challenge/40/description/
- CLOTH3D dataset page: https://chalearnlap.cvc.uab.cat/dataset/38/description/
- GIM3D: https://github.com/PietroMsn/GIM3D
- ClothesNet: https://sites.google.com/view/clothesnet
- GarmentLab: https://github.com/GarmentLab/GarmentLab
- DexGarmentLab: https://github.com/wayrise/DexGarmentLab
- UniGarmentManip: https://arxiv.org/pdf/2405.06903
- FlingBot: https://github.com/real-stanford/flingbot
- Cloth Funnels: https://github.com/real-stanford/cloth-funnels , https://arxiv.org/html/2210.09347
- ClothTransformer dataset: https://huggingface.co/datasets/YuCrazing1/ClothTransformer-dataset , paper https://arxiv.org/abs/2605.27852
- FoldNet: https://huggingface.co/datasets/Bowie375/FoldNet , https://arxiv.org/html/2505.09109v4
- FoldNet++: https://huggingface.co/datasets/GalaxyGeneralRobotics/FoldNetXX , https://pku-epic.github.io/FoldNetXX/
- GarmentCodeData: https://www.research-collection.ethz.ch/entities/researchdata/d9df8fe3-2add-49a2-bb58-21750ca7970c , https://igl.ethz.ch/projects/GarmentCodeData/
- 2021 sewing-pattern dataset: https://zenodo.org/records/5267549
- GarmentCode: https://github.com/maria-korosteleva/GarmentCode
- NvidiaWarp-GarmentCode: https://github.com/maria-korosteleva/NvidiaWarp-GarmentCode
- Newton: https://github.com/newton-physics/newton ; assets https://github.com/newton-physics/newton-assets
- Warp: https://github.com/NVIDIA/warp
- FreeSewing: https://codeberg.org/freesewing/freesewing
- Flat'n'Fold: https://researchdata.gla.ac.uk/1881/ , https://arxiv.org/abs/2409.18297
- RGBench: https://github.com/hwk0809/RGBench , https://huggingface.co/datasets/RGBench/RGBench-Cloth-Sim2Real-v1
- ICRA 2024 Cloth Competition: https://arxiv.org/html/2508.16749v2
- Coltraro tracking dataset: https://zenodo.org/records/14644526
- ClothDojo: https://arxiv.org/abs/2611.01190 ; ClothAtlas: https://arxiv.org/abs/2610.16293 ; Deform360: https://arxiv.org/abs/2607.05390
