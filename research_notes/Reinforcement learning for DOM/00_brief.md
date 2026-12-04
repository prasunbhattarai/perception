# Brief: reinforcement learning (RL) for this project (4 Dec 2026)

## The project (read before searching)
D:\Perception estimates the full 3-D state of a garment (225 points) during folding — including parts hidden under
folds — with calibrated uncertainty, from one RGB-D camera, a point tracker (TAPNext++), gripper/hand positions and a
template mesh. Core: 48-member ensemble Kalman filter (EnKF) + learned particle dynamics (ParticleFormer, SUPERVISED on
~670 VR-Folding T-shirt videos) + physics referee (PBD). End goal: a deformable-object-manipulation (DOM) testing system.
Hardware: one laptop (RTX 4050 6 GB, 15 GB RAM); NO robot; no sensors. Data: VR-Folding (simulated cloth around
recorded human hands — fixed recordings, actions cannot be changed), own simple PBD simulator (square cloth, robot
gripper; interactive), RGBench (36 real robot folds, recorded).

## Measured facts that any RL proposal must face
- Buried-cloth motion is almost unobservable from the camera (98% of hidden directions get < 1% of a direct
  observation's information). Hidden error ≈ random scatter of ~14% of the distance carried. No update rule fixes this.
- Largest error source on realistic input: the REAL point tracker (+20% to +75% hidden error; it re-identifies only
  35–44% of points that moved while hidden). A fixed "sceptical" gate (reject observations > 3 sd from the ensemble or
  in front of it) recovers part of it (+20% -> +7% patterned, +44% -> +16% plain).
- Model does not transfer to real non-T-shirt garments (RGBench).
- Reveal actions (lay the garment flat) would be needed ~every 2 s to hold buried error under ~4 cm.
- No RL has ever been tried in this project.
- From earlier notes: GarmentLab (NeurIPS 2024) PPO on true state 14.8 vs on point clouds 6.7, both far below
  correspondence methods (~60); pi0.6 RECAP (preprint) laundry ≈76% -> ≈96% (figure); LeHome 2026 winner pi0.5 + RL.

## What the user wants
Deep, critical research: where could RL (incl. offline RL, model-based RL, RL fine-tuning, bandits, RL for active
perception, RL-trained filters/trackers) genuinely improve THIS system — estimation accuracy, tracker robustness,
uncertainty, or the manipulation side — and by how much, compared with supervised / classical alternatives? Include
negative evidence. Exact numbers with sources (table/section), preprint vs peer-reviewed marked, never invented.
Current date 4 Dec 2026; include 2024–2026 work.

Save notes as Markdown in D:\Perception\research_notes\Reinforcement learning for DOM\ (file name given in your task).
