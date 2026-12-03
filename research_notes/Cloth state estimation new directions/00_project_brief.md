# Project brief (shared by all researchers) — written 3 Dec 2026

Read this before searching. It states the problem and what has already been measured, so that your search looks
for things we do NOT already know. Do not assume our conclusions are right; challenge them if the literature does.

## Problem
Estimate the full 3-D configuration of a garment (T-shirts first; 225 tracked "particles" on the cloth, spacing
~4.1 cm) during folding/manipulation by human hands or a robot, INCLUDING parts hidden under folds, plus calibrated
uncertainty. End goal: an SDK/testing system for deformable-object manipulation. Inputs: one RGB-D camera
(top-down in simulation, tilted ~60° on real data), gripper/hand positions (given), a template mesh at frame 0.

## Current system
48-member ensemble Kalman filter (EnKF) with localisation along the cloth graph. Forecast = learned particle dynamics
(ParticleFormer, a transformer over particles, trained on ~670 VR-Folding T-shirt videos) blended 60/40 with a
position-based-dynamics physics step. Observations = 2-D point tracks (TAPNext++) back-projected with depth, plus a
"sceptical" gate. Uncertainty calibrated online (adaptive conformal inference) from points that reappear.

## Data
- VR-Folding (Xue et al., CVPR 2023): real human hand motion from VR, cloth simulated (ground truth for hidden parts).
- Own PBD simulator (square cloth, robot). DOT (real hanging cloth, synthetic occlusions). RGBench (AAAI 2026, real
  robot folds, one RealSense, no hidden ground truth).
- No public real dataset has folds + actions + hidden-layer ground truth (our 26 Nov survey; please re-check).

## Measured facts (VR-Folding dev set, our ground truth analysis)
- Headline: median hidden-particle error ≈ 0.62–0.67 spacings (~2.6 cm) with a simulated tracker; a real tracker
  (TAPNext++) adds +20% to +75%. Real trackers re-identify only 35–44% of points that moved while hidden.
- Replacing the learned motion model by TRUE motion halves the error → the forecast (motion model) is the bottleneck.
- ~60% of hidden error was labelled "wrong layer", but 79% of it is IN-PLANE drift: hidden cloth sits in stacks only
  ~0.7 spacings (~3 mm–3 cm) apart, and is CARRIED (moves 2.6–5.5 spacings while hidden).
- >90% of hidden motion is locally rigid (patch radius ~4–6 spacings), but only 4% of hidden particle-frames have a
  visible part of their own rigid patch. 78% have none.
- Only 19% of hidden particle-frames ever reappear → smoothing/offline gives ≤ 2%.
- Hidden cloth is slack (39–43% of neighbour pairs compressed >10%) → distance/tether constraints are weak.
- Things that failed: more identity inputs to the motion model (rest coordinates, panel labels, gripper id), tethers,
  ARAP/Kabsch extrapolation, robust/cluster point estimates, smoothing, "would have been seen" rule, sim pretraining,
  geodesic attention, training on filter states, Tops data, coded-print cloth alone.
- Things that worked: velocity input, more data (161→742 garments), multi-model forecast ensemble (−7.7%),
  sceptical gating of tracker output. A non-crossing (layer-side memory) constraint passed a go-check (22% of error).
- Real robot data (RGBench): filter beats "hold last seen" for moving cloth on 90% of folds, but the T-shirt model
  does not transfer to other garment types; hidden estimates often end up in front of the visible surface.

## What the user wants now
An independent, broad investigation for NEW viable directions, including from other fields, alternative problem
formulations (e.g. estimate only what manipulation needs; distributions over configurations; manipulation as a
source of information; separate material configuration from geometry), fundamental limits, datasets/benchmarks, and
sim-to-real. Prior-art checks matter: do not call something novel without searching. Current date: 3 Dec 2026 —
recent work (2025–2026, especially Oct–Dec 2026) matters. Open primary sources; record exact numbers with
section/table; mark preprint vs peer-reviewed; never invent citations or numbers.

## Citations already covered in our earlier notes (do not spend time re-summarising these unless you find new facts)
GarmentNets, GarmentTracking, GaPT-DAR, Guided Deformation Prior (2405.10934), ClothAtlas (2610.16293), CDCPD2,
TrackDLO, TAPNext++ (2604.10582), CoTracker3, Track-On2, BootsTAP, AnthroTAP, FlowEF (2609.28015), EnSF, Hu et al.
(CČC, IJRR 2026), ParticleFormer (CoRL 2025), BiFold (2501.16458), Schulman et al. 2013, OcclusionFusion, SfT/isometry
literature, Hagedorn 2005, Rasp & Lerch 2018.
