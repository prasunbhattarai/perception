# Reinforcement learning (RL) for cloth and garment manipulation, 2018 – Dec 2026: what it achieved, how, and where it fails

Researcher notes, 4 Dec 2026. These notes extend `Cloth state estimation new directions/manipulation_round2.md` and do not repeat it. Round 2 already holds FlingBot, DextAIRity and Cloth Funnels real coverage tables, the GarmentLab table and the pi0.6 figure readings.

**How the sources were read**
- I downloaded 33 primary PDFs from arXiv and converted them with `pdftotext` (`-layout` and `-raw`). Every number below comes from that text, with its table or section.
- Where a table's columns were scrambled by extraction (VCD Supp. Table 4, DMfD Table I), I re-extracted in a second mode and checked the column order against the header. Where I am still unsure, the entry says so.
- Values that exist only as bars or curves in figures are marked "figure only". I could not render figures on this machine (no `pdftoppm` or PyMuPDF).
- The pi0.6 bar readings below are round 2's. I did not re-read them.
- Venue labels:
  - **PR** means peer-reviewed, as printed in the PDF header or footer, or in the arXiv comment.
  - **preprint** means no venue is printed.
  - "venue not printed" means the paper is commonly cited at a venue that I could not confirm from the PDF.

**Correction to the brief.** "LeHome 2026 winner pi0.5 + RL" needs splitting:
- The RL-based pi0.5-derived system (Larchenko) won the **online simulation round** with 79.63%.
- It came **2nd in the real-world final**: 865 of 1080 points, against 895 for team "sZs".
- I could not find the method of the real-world winner, sZs.
- The RL loop ran only in simulation. The real-round model was fine-tuned with supervised learning plus DAgger, and its sim-only RL heads were frozen or removed (report Sec. 9.5).

---

## Q0. What kind of learning is each named system? (Classification, so that "RL on cloth" is not over-counted)

### Takeaway
Many results usually filed as "RL for cloth" are not multi-step RL:
- **FlingBot** is a greedy value map regressed onto one-step change in coverage. The discount is 0, so it is in effect a contextual bandit.
- **DextAIRity** and **Cloth Funnels** use the same one-step, self-supervised scheme.
- **VCD** and **MEDOR** are planning with a learned dynamics model, not RL.
- The **tactile layer-singulation** work is a supervised classifier.

Genuine multi-step RL on cloth falls into four groups:
1. Model-free RL in simulation: Matas, Jangir, Wu/MVP, Hietala, ClothPPO, the SoftGym, DaXBench and GarmentLab baselines.
2. Offline RL on real data: Lee 2020 and 2601.21713.
3. Model-based RL with latent world models: PlaNet, Dreamer-unfold, LaGarNet.
4. RL fine-tuning of large imitation-pretrained policies (2025–26): pi0.6 RECAP, ARM, RL-100, the LeHome solution.

### Cited Findings
- **FlingBot** (CoRL 2021, PR) is "self-supervised":
  - Each fling step is labelled with its normalised change in coverage (delta coverage), and the policy acts greedily on the predicted value maps (Sec. 3.4).
  - Training takes "around 150,000 simulation steps, or 6 days on a machine with a GTX 1080 Ti" (Sec. 3.4).
  - The real policy is fine-tuned on 150 real Normal-Rect episodes, 257 steps in total (Sec. 4.2).
  - Two ablations use DDPG "to maximize single-step returns (discount factor γ is set to 0)":
    - FlingBot-S adds a learned fling speed. Gain is negligible: 92.6/63.8 vs 91.9/63.1 final/delta coverage on Normal Rect.
    - Fling-Reg, plain DDPG regression of the action parameters, "completely fails": 29.1 / 0.3 (Table 1, sim).
  - [FlingBot arXiv 2105.03655](https://arxiv.org/abs/2105.03655)
- **DextAIRity** (RSS 2022, PR):
  - The grasp and blowing networks are "trained via self-supervised epsilon-greedy exploration". Each action is labelled with the coverage that follows it, using an MSE loss (Sec. IV-C).
  - Heuristic policies pre-train each module separately because "this coupling can make training unstable".
  - Bag opening was trained directly on real data: 4,400 interactions over 10 hours, with a binary reward (Sec. IV-D).
  - [DextAIRity arXiv 2203.01197](https://arxiv.org/abs/2203.01197)
- **Cloth Funnels** (arXiv v1; venue not printed): value maps are supervised by the change in a factorised canonicalisation-plus-alignment reward, with decaying ε-greedy exploration. Training is 12,500 episodes, "2 days on 4 NVIDIA RTX3090s" (Sec. IV-C). [Cloth Funnels arXiv 2210.09347](https://arxiv.org/abs/2210.09347)
- **VCD** (CoRL 2021, PR) learns a GNN dynamics model on the visible point cloud and plans pick-and-place by sampling. It is not RL. Its model-free RL baseline is MVP (Wu et al.). [VCD arXiv 2105.10389](https://arxiv.org/abs/2105.10389)
- **Tactile layer singulation** (Tirumala et al., arXiv 2207.11196; venue not confirmed in the PDF text): "train a classifier to determine whether the robot is grasping a specific number of cloth layers" and use it inside a feedback grasp policy. It is not RL (abstract, Sec. IV). [arXiv 2207.11196](https://arxiv.org/abs/2207.11196)
- **pi0.6 RECAP** (preprint) calls itself offline-RL-style. It trains a distributional value function from episode success labels, then conditions the VLA on a binarised advantage indicator. It explicitly avoids "on-policy PPO or REINFORCE" (Sec. II, IV). [arXiv 2511.14759](https://arxiv.org/abs/2511.14759)
- **ARM** (preprint, arXiv 2604.03037 v2) learns an advantage reward model and trains GR00T-N1.5 by advantage-weighted behaviour cloning (AW-BC). This is offline-RL-style reweighting of demonstration data, not online RL (Sec. 4.5). [arXiv 2604.03037](https://arxiv.org/abs/2604.03037)

### Inferences
- When the literature says "RL works on cloth", the most robust examples are one-step value regression over a hand-designed primitive (fling, blow, pick-and-place). The hard multi-step credit assignment is avoided by the primitive design. This makes them bandits over primitives, which matters for whether "RL" is the right tool to borrow.

### Gaps
- I did not find the training method of team sZs, the LeHome real-world winner.

---

## Q1. Where does RL beat imitation learning (IL), supervised learning or model-based planning on cloth, by how much, and with what data and compute?

### Takeaway
**Before about 2024**, RL rarely beats the alternatives on cloth:
- In every controlled comparison found, model-free RL from images loses to model-based planning (VCD, VSF, CEM-MPC), to correspondence or affordance methods (GarmentLab), and to demonstration-augmented methods (DMfD, ILD).
- RL is competitive only when the action space is a primitive with dense geometric structure (pick-place with a conditioned place, fling), or when the input is privileged low-dimensional state.

**In 2025–26** the picture changes for **RL fine-tuning on top of large imitation policies** with sparse success labels. Real-world gains on towel and laundry folding are large:

| System | Task | Before RL | After RL |
|---|---|---|---|
| ARM (GR00T-N1.5) | Towel folding | 62.1% | 99.4% |
| RL-100 | Towel folding | 46–68% (IL) | 94% (offline RL), then 100% (online RL) |
| pi0.6 RECAP | Laundry (T-shirts and shorts) | ≈76% | ≈96% |
| pi0.6 RECAP | Strict-criterion T-shirt | ≈31% | 97% |

These gains need:
- hundreds to thousands of real robot episodes per task;
- a good IL starting point;
- an episode-level success label.

They do not estimate hidden cloth state.

### Cited Findings

**A. Model-free RL against model-based planning and other learned methods**

**SoftGym** (CoRL 2020, PR; Sec. 6.2)
- Image-based RL (PlaNet, SAC-CURL, SAC-DrQ) "is far below the optimal performance on many tasks … especially … SpreadCloth, and FoldCloth". The learning curves "imply that even with more training time, performance would still not improve".
- The Full State Oracle (all particle positions into an MLP with SAC) "performs poorly on all tasks".
- The Reduced State Oracle (4 cloth corners) does well on FoldCloth but poorly on SpreadCloth, "where the positions of the four cloth corners are not sufficient".
- The per-task bars are figure only (Fig. 2); no numeric table is printed.
- [SoftGym arXiv 2011.07215](https://arxiv.org/abs/2011.07215)

**VCD** (CoRL 2021, PR), Supp. Table 4, simulated square cloth, normalised improvement (NI) after 5 / 10 / 20 / 50 pick-and-place actions:

| Method | 5 | 10 | 20 | 50 |
|---|---|---|---|---|
| VCD (learned-model planning) | 0.624 | 0.778 | 0.968 | 1.000 |
| VSF (visual model-based) | 0.321 | 0.561 | 0.767 | 0.968 |
| CFM (contrastive model) | 0.053 | 0.077 | 0.109 | 0.105 |
| MVP (model-free RL) | 0.399 | 0.435 | 0.421 | 0.307 |

- MVP's performance falls as more actions are allowed.
- MVP was trained on 8,000 trajectories of 50 pick-and-place actions each. "The Q function starts to diverge after 5000 trajectories and the performance starts to drop", so the best checkpoint (5,000 trajectories) is reported (App. B.3).
- [VCD arXiv 2105.10389](https://arxiv.org/abs/2105.10389)

**DaXBench** (ICLR 2023, PR), App. Table 4 (RL) and Table 3 (planning and IL)
- Final normalised reward, mean ± SE.
- Columns: RL is PPO and APG; IL is Transporter on particles, Transporter on RGB, and ILD; planning is CEM-MPC.
- Rows (5 cloth tasks):

  | Task | PPO | APG | Transporter (particles) | Transporter-RGB | ILD | CEM-MPC |
  |---|---|---|---|---|---|---|
  | Fold-Cloth-1 | 0.40 | 0.36 | 0.19 | 0.86 | 0.76 | 0.74 |
  | Fold-Cloth-3 | 0.21 | 0.19 | 0.40 | 0.56 | 0.82 | 0.62 |
  | Fold-T-shirt | 0.61 | 0.40 | 0.46 | 0.83 | 0.59 | 0.58 |
  | Unfold-Cloth-1 | 0.72 | 0.42 | 0.48 | 0.76 | 0.64 | 0.57 |
  | Unfold-Cloth-3 | 0.56 | 0.39 | 0.30 | 0.70 | 0.52 | 0.57 |

- PPO beats the differentiable-physics RL methods (APG, SHAC) on macro-action cloth tasks. The authors blame "the lack of exploration": "if the randomly initialized policy never touches the cloth, the local simulation gradients cannot guide the agent" (Sec. 4.2).
- [DaXBench arXiv 2210.13066](https://arxiv.org/abs/2210.13066)

**DMfD** (IEEE RA-L 2022, PR), Table I, SoftGym Cloth Fold, normalised performance (mean of 100 evaluations × 5 seeds)

| Method | Cloth Fold, image input | Cloth Fold, state input |
|---|---|---|
| SAC-DrQ | −0.530 | — |
| SAC-CURL | −0.021 | — |
| SAC-LfD | 0.000 | −0.154 |
| SAC-BC | −0.632 | — |
| BC | 0.137 | 0.212 |
| SAC | — | −0.277 |
| AWAC | — | 0.599 |
| DMfD (RL plus 8k expert demonstrations) | 0.395 | 0.771 |
| Expert (state oracle) | — | 0.706 |

- Pure RL (SAC, DrQ, CURL) is below zero on cloth folding: the cloth ends worse than if the policy did nothing.
- Compute: "34 hours to run 1M steps on the image-based version, and 39 hours to run 3M steps on the state-based version" (Sec. IV-A; RTX 2080 Ti, 16 CPUs).
- Column order was checked against the layout extraction.
- [DMfD arXiv 2207.10148](https://arxiv.org/abs/2207.10148)

**GarmentLab** (NeurIPS 2024, PR; re-verified, Table 5)
- Fold scores for Tops / Trousers / Skirts:
  - UGM (correspondence): 61.5 / 62.1 / 59.8
  - Affordance: 53.2 / 51.8 / 56.9
  - DIFT: 32.7 / 36.7 / 31.2
  - RL-State (PPO on ground-truth state): 14.8 / 12.5 / 9.8
  - RL-Vision (PPO on partial point cloud): 6.7 / 8.2 / 3.2
- RL is also last on Unfold and Hang.
- App. B gives three details about the RL setup:
  - They "replac[ed] the value net of PPO with the success information from the simulation ground-truth".
  - They "primarily used RL for selecting points and adopted a scripted policy for the trajectory", because "directly using RL to train the trajectory is particularly unstable".
  - Failures (see Q4) were nevertheless blamed on abnormal arm trajectories. This is an unresolved inconsistency in the paper.
- The meaning of the "score" unit was not found in the sections I read.
- [GarmentLab arXiv 2411.01200](https://arxiv.org/abs/2411.01200)

**ClothPPO** (IJCAI 2024, PR per the ijcai.org proceedings listing; arXiv v1 prints no venue), Table 1, sim only
- Final coverage % per garment (Shirt / Pants / Jumpsuit / Skirt / Dress):
  - PPO from scratch: 50.5 / 52.3 / 50.2 / 49.1 / 52.5. Delta coverage is near 0 or negative, for example −18.91 on dress.
  - Cloth Funnels: 86.9 / 70.8 / 73.1 / 78.0 / 79.2
  - Cloth Funnels pick-place-only pretrain: 73.1 / 71.8 / 73.8 / 69.7 / 76.4
  - ClothPPO (that pretrain plus PPO fine-tuning): 80.2 / 80.6 / 83.0 / 85.7 / 86.6
  - FlingBot: 53.6 / 65.7 / 53.2 / 56.3 / 66.4
- Here RL helps only as fine-tuning of a supervised value-map pretrain: +7 to +16 points over that pretrain on four of five garments. It still loses to full Cloth Funnels on shirts (80.2 vs 86.9).
- [ClothPPO arXiv 2405.04549](https://arxiv.org/abs/2405.04549); [IJCAI 2024 listing](https://ijcai.org/proceedings/2024/762.md)

**LaGarNet** (preprint, arXiv 2508.17070 v1): model-based RL (goal-conditioned RSSM with planning)
- Sim, long-sleeve, 20 steps (Table 1), NI % / success rate:
  - LaGarNet all-garments: 79.5 / 18/30
  - Diffusion Policy (50 human demonstrations): 68.2 / 5/30
  - JA-TN: 50.2 / 3/30
  - Cloth Funnels pick-place: 48.6 / 0/30
  - PlaNet-ClothPick: 49.0 / 3/30
  - Human: 89.1 / 22/30
- Real, 4 garments × 10 trials, 20 steps (Table 2), NC % / SR90/80:
  - LaGarNet: 87.7 / 17/40
  - PlaNet-ClothPick: 68.7 / 3/40
  - Human: 94.2 / 31/40
  - LaGarNet scores 0/10 on dresses.
- A world-model RL method here beats behaviour cloning trained on 50 demonstrations, at flattening.
- [LaGarNet arXiv 2508.17070](https://arxiv.org/abs/2508.17070)

**Dreamer-based in-air unfolding** (preprint, arXiv 2602.16675), Table II, sim, 250 trials per agent
- "Normals (ours)" success rate vs the scripted pick/place benchmark:
  - Long-sleeve 72.0% vs 64.2%
  - Short-sleeve 100% vs 64.0%
  - Plane cloth 84.8% vs 28.8%
  - Shorts 17.6% vs 55.2%
  - Unbuttoned shirt 42.4% vs 3.2%
- Vanilla DreamerV2 on RGB is much worse: 2.0–64.8%.
- SAC baselines are figure only (Fig. 5).
- [arXiv 2602.16675](https://arxiv.org/abs/2602.16675)

**2601.21713** (preprint; offline-pretrained Double DQN on SoftGym cloth flatten), Table I
- Interquartile mean (IQM) NI: ours fine-tuned 0.913; VCD 0.632; Deformable Affordance 0.756.
- Mean NI: ours 0.846; MVP 0.3.
- Real (Table II): ours 0.523 ± 0.289 vs Deformable Affordance 0.683 (value taken from that paper) vs Random 0.349.
- So it leads in simulation but trails a non-RL method on the real robot.
- [arXiv 2601.21713](https://arxiv.org/abs/2601.21713)

**B. Real-robot RL results where RL is the main learner (older)**

**Wu et al. / MVP** (arXiv v2; venue not printed in the PDF, commonly cited as RSS 2020), Table I
- Real PR2 cloth spreading, 150 actions, 4 start configurations.
- Coverage: MVP 0.84; random 0.59; independent policy 0.32; conditional with uniform pick 0.34.
- Training: about 4–6 h of compute per task on one TitanX GPU (Sec. V-C).
- [arXiv 1910.13439](https://arxiv.org/abs/1910.13439)

**Lee et al., "one hour of real robot experience"** (arXiv v1; venue not printed)
- Offline batch RL (DQN with hindsight relabelling) on 1 h of random real interaction, 30 cm towel, Franka with a wrist RGB camera.
- Table 1, successes out of 10:
  - Ours: 10 on each single-layer goal; Double Straight 6; Double Triangle 1.
  - Random: 0–2.
  - Ganapathi et al. (YuMi; dense descriptors trained on synthetic data plus a demonstration): Double Inward 8, Triangle 8, Double Triangle 6.
- [arXiv 2010.03209](https://arxiv.org/abs/2010.03209)

**C. RL fine-tuning of large IL policies (2025–26): where RL clearly wins**

**pi0.6 RECAP** (preprint)
- Text claims:
  - On diverse laundry, "throughput more than doubles … and the rate of failure reduces by about a factor of two" (Sec. VI-B1).
  - On T-shirts and shorts, "the first iteration already raises the success rate to over 90%". Two iterations give "an overall 50% improvement in throughput" (Sec. VI-B2).
  - The strict collar-up T-shirt reaches 97% after two iterations of 600 trajectories each (Sec. VI-B4).
- Figure readings from round 2: 76% → 90% → 93% → 96% (Fig. 10); strict criterion 31% → 97% (Fig. 12).
- Against other policy-extraction methods on the same data (Fig. 11, figure only): "both AWR and PPO … fall far short of our method, and struggle to improve over the offline RL + SFT model". PPO needed a trust region ε = 0.01 to be stable. AWR gave "much slower policies".
- [arXiv 2511.14759](https://arxiv.org/abs/2511.14759)

**ARM** (preprint), Table 2, real bimanual towel folding (AgileX ALOHA)

| Method | Success | Throughput |
|---|---|---|
| GR00T-N1.5 behaviour cloning | 62.1% | 18 episodes/h |
| Reward-aligned BC (SARM) | 78.5% | 24 episodes/h |
| AW-BC with ARM advantages | 99.4% | 32 episodes/h |

- Data: 972 episodes (20 h): 809 expert demonstrations plus 163 DAgger corrections (Sec. 4.1).
- [arXiv 2604.03037](https://arxiv.org/abs/2604.03037)

**RL-100** (preprint, "Submitted manuscript"), Table 1, real dual-arm soft-towel folding, point-cloud input

| Policy | Success |
|---|---|
| Diffusion Policy, 2-D (DP-2D) | 46% (23/50) |
| 3-D Diffusion Policy (DP3) | 68% (34/50) |
| Iterative offline RL | 94% (47/50) |
| Online RL (DDIM) | 100% (50/50) |
| Consistency-model variant | 100% (250/250) |

- 80% on an unseen towel shape (Sec. results, Fig. 3E).
- [arXiv 2510.14830](https://arxiv.org/abs/2510.14830)

**LeHome 2026 solution** (preprint engineering report, arXiv 2606.27163)
- Sim online round: 79.63% overall vs 73.50% for 2nd place, across 62 teams (Table 5).
- Per type: long top 74.5%, short top 70.0%, long pants 80.5%, short pants 93.5%.
- The author: "an engineering case study, not a controlled experiment … with little formal ablations". **No IL-only baseline number is reported.**
- Compute: a single H200, about 300k training steps, batch 192; rollouts on RTX PRO 6000 GPUs (Sec. 2.6). The retained data is about 12,500 rollout episodes (4.3M frames), and the total generated was "a few times larger" (Sec. 8.2).
- [arXiv 2606.27163](https://arxiv.org/abs/2606.27163)

**Negative or neutral 2024–26 evidence: what I searched for and did not find**
- **Gemini Robotics:** no RL-on-cloth result. Round 2 has the Gemini Robotics-ER dress-fold numbers (0% zero-shot, 44% in-context), which are not RL.
- **GR00T:** the only RL-style cloth result is ARM's offline advantage weighting. The public GR00T cloth checkpoints found are supervised fine-tunes: [deformable-bench flatten_tshirt](https://huggingface.co/deformable-bench/groot-flatten-tshirt) and [fold_tea_towel](https://huggingface.co/pravsels/groot1.7_fold_tea_towel).
- **HIL-SERL** (arXiv 2410.21845): its only deformable task is timing-belt assembly; no cloth. [arXiv 2410.21845](https://arxiv.org/abs/2410.21845)

### Inferences
- **Classical sim RL on cloth loses** to planning with learned particle dynamics (VCD: 0.97 vs 0.42 NI) and to correspondence methods (GarmentLab: ≈60 vs ≈15). The failure is not fixed by giving RL the full state (SoftGym Full State Oracle; GarmentLab RL-State).
- **Modern RL wins at the margin.** It turns a 60–80% IL policy into a 95–100% one on a fixed task and setup, mostly by:
  - removing specific failure modes (collar facing down);
  - speeding up execution (throughput +50% to ×2).
- The common recipe has three parts:
  - a sparse success label;
  - a learned value or advantage;
  - advantage-weighted or advantage-conditioned imitation.
  PPO-style on-policy RL was worse in the one head-to-head comparison (RECAP Fig. 11).
- None of these RL fine-tuning results involves explicit cloth state. The improvement lives inside the policy.

### Gaps
- Numeric SoftGym baselines exist only as bars (Fig. 2). I could not render them.
- pi0.6 Fig. 11 (AWR / PPO / RECAP) is figure only.
- ARM does not state its number of evaluation trials in the text I read.
- RL-100's per-task data budget (demonstrations, offline iterations, online episodes) was not found in the main text.
- The LeHome report gives no BC-only success rate, so the RL contribution in simulation is not isolated.

---

## Q2. What state or observations do successful RL cloth policies use? Do any estimate hidden layers, or do they avoid them?

### Takeaway
**No RL cloth policy found estimates hidden layers.** Successful ones use one of three inputs:
- **(a)** RGB, depth, normal maps or point clouds of the visible surface, often from several cameras including wrist cameras;
- **(b)** privileged low-dimensional simulation state (corners, keypoints) that does not exist at deployment;
- **(c)** visual input plus proprioception, in large VLAs.

Hidden cloth enters in only two ways:
- **Asymmetric or privileged training:** a critic or teacher sees the full simulated state (VCD graph imitation; DMfD state critic; LeHome sim-only keypoint heads; 2601.21713 sim-state agent distilled into a vision agent).
- **Auxiliary prediction heads.**

The best real results avoid hidden layers by task design: flat starts, canonicalisation, in-air hanging.

### Cited Findings
**Observations of RL cloth policies, as reported**

| System | Policy input | Privileged / hidden-state use |
|---|---|---|
| Matas 2018 (CoRL, PR) | RGB from a low-cost webcam plus joint angles in the actor | Auxiliary MSE prediction of low-dimensional state (positions of cloth and targets). "Removing joint angles … was detrimental", so "the agent cannot infer gripper position accurately from images only" (Sec. 5.2) |
| Wu/MVP | 64×64 RGB (head camera); pick sampled on the segmented cloth | None |
| Jangir 2020 (ICRA, PR) | Positions and velocities of a few selected cloth points (sim only) | Full state; "a reduced observation space" suffices in sim (abstract) |
| Hietala 2022 (IEEE 2022 per the PDF notice; venue not printed) | Image, goal and previous action; outputs action plus a cloth-corner prediction | Sim state-based policy: "corners error … approximately 50% less than the visual feedback-based methods" (Sec. VI-A) |
| Lee 2020 | Wrist RGB 200×200 plus goal image | None. Self-occluding goals are the failures (Q4) |
| DMfD | RGB (actor); critic ablated as image, state, or image+state (Fig. 4f) | Expert state demonstrations; state-aware critic |
| GarmentLab RL | GT state (RL-State) or partial point cloud (RL-Vision) | GT value from the simulator (App. B) |
| ClothPPO | RGB-D value maps | None |
| Dreamer-unfold | Surface-normal images derived from depth (64×64×3), from side and wrist stereo cameras | Demonstration episodes preloaded in replay |
| LaGarNet | RGB-to-mask, top-down | Learned latent state (RSSM) |
| pi0.6 RECAP | Robot camera images, language, proprioception (VLA) | Value function on the same inputs |
| LeHome | 3 RGB cameras (overhead and two wrists). "Depth is available … but I did not use it" (Sec. 1.1) | Sim-only heads predict keypoint distances and future keypoint distances; these were "Removed entirely" for real (Sec. 9.5) |
| RL-100 | 3-D point clouds (real); RGB supported | None reported |
| ARM | GR00T-N1.5 vision + proprioception | Advantage model on the same video |

Sources:
- [Matas arXiv 1806.07851](https://arxiv.org/abs/1806.07851)
- [Wu arXiv 1910.13439](https://arxiv.org/abs/1910.13439)
- [Jangir arXiv 1910.14475](https://arxiv.org/abs/1910.14475)
- [Hietala arXiv 2109.04771](https://arxiv.org/abs/2109.04771)
- [Lee arXiv 2010.03209](https://arxiv.org/abs/2010.03209)
- [DMfD arXiv 2207.10148](https://arxiv.org/abs/2207.10148)
- [GarmentLab arXiv 2411.01200](https://arxiv.org/abs/2411.01200)
- [ClothPPO arXiv 2405.04549](https://arxiv.org/abs/2405.04549)
- [Dreamer-unfold arXiv 2602.16675](https://arxiv.org/abs/2602.16675)
- [LaGarNet arXiv 2508.17070](https://arxiv.org/abs/2508.17070)
- [pi0.6 arXiv 2511.14759](https://arxiv.org/abs/2511.14759)
- [LeHome arXiv 2606.27163](https://arxiv.org/abs/2606.27163)
- [RL-100 arXiv 2510.14830](https://arxiv.org/abs/2510.14830)
- [ARM arXiv 2604.03037](https://arxiv.org/abs/2604.03037)

**Does more state help RL?** The evidence is mixed:
- **Yes, a lot**, for low-dimensional task-relevant state:
  - SoftGym's Reduced State Oracle on FoldCloth (Sec. 6.2).
  - Hietala: about 50% lower corner error in sim.
  - GarmentLab: RL-State is about 2× RL-Vision (14.8 vs 6.7).
- **No**, for raw high-dimensional full state: SoftGym's Full State Oracle "performs poorly on all tasks … [deformables] have a variable size and high dimensional state representation" (Sec. 6.2).
- **Not enough when corners cannot describe the configuration:** "the positions of the four cloth corners are not sufficient to reason about the configuration of the cloth" in SpreadCloth (Sec. 6.2).
- [SoftGym arXiv 2011.07215](https://arxiv.org/abs/2011.07215)

**Privileged hidden-state transfer** (closest to our problem)
- **VCD's "graph imitation":** a teacher sees all particles, "including the occluded ones", and a student matches its node features from a partial point cloud.
  - Result: "marginal improvement" on rectangles; "does not lead to much improvement and has larger variance" on the two-layer T-shirt (Sec. 4.2, App.).
  - Sim T-shirt NI at 20 actions: 0.838 with graph imitation vs 0.738 without (Supp. Table 4).
  - The authors also note that a dynamics model "trained on full mesh … converges faster and obtains better asymptotic performance … incomplete information caused by self-occlusion results in ambiguity of state estimation" (App.).
  - [VCD arXiv 2105.10389](https://arxiv.org/abs/2105.10389)
- **2601.21713:** "we distill the knowledge from the state-based simulation agent to a vision-based real world agent" ("Q-level sim-to-real transfer"). The real result is 0.523 NI (Table II).
  - It warns that a coverage reward is "a very lossy representation of the state", risking "mode collapse in the latent vector of the Q-network", because different states give "identical coverage" (Sec. III).
  - [arXiv 2601.21713](https://arxiv.org/abs/2601.21713)

### Inferences
- In RL work, hidden layers are handled the way the manipulation literature handles them in round 2: avoid them.
  - Fold from a flat start, as in LeHome ("the competition rules assumed flat initial garment state", Sec. 9.10) and RECAP's strict task.
  - Hang the cloth in the air (Dreamer-unfold).
  - Use coverage, which is blind to layers.
- No paper conditions an RL policy on an estimated belief over hidden cloth, such as an ensemble or particle belief. This is a real gap, but the evidence above, VCD's graph imitation in particular, suggests that the marginal value to a policy of approximate hidden-state information is small on smoothing tasks. It may be larger on multi-layer folding, which is exactly where evidence is missing.

### Gaps
- No RL paper reports an ablation that adds or removes estimated hidden-layer state for a folding policy.
- Matas's exact critic inputs (asymmetric or not) were not confirmed in the text I extracted.

---

## Q3. How many environment steps or real hours do they need, and which simulators?

### Takeaway
- **Sim model-free RL on cloth:** typically 10⁵–10⁶ steps and tens of GPU-hours per task. In SoftGym, 1M steps is about 6 h wall-clock on a 2080 Ti and corresponds to "at least 35 hours" of real-robot time.
- **Real-robot RL:** small, and only feasible with strong structure: 1 h of random data (Lee), 10 h for bag blowing (DextAIRity), 150 real episodes of fine-tuning (FlingBot).
- **2025–26 VLA RL:** 300–1,000 real episodes per iteration, on top of a pretrain of "tens of thousands of hours" of demonstrations.
- **Simulators:** mostly NVIDIA FleX through SoftGym/PyFleX. Others are MuJoCo, Isaac Sim / PhysX 5 (GarmentLab, LeHome), JAX differentiable (DaXBench), ClothesNet's DiffClothAI, and custom simulators.

### Cited Findings

**Simulation budgets**

| System | Simulator | Steps / data | Compute |
|---|---|---|---|
| SoftGym baselines | FleX | 10⁶ steps (PlaNet 5×10⁵). 1M steps ≈ 6 h wall-clock ≈ ≥35 h of real-robot collection (Sec. 4) | 2080 Ti. PlaNet 1M steps ≈ 120 h (App. B.4) |
| DMfD | SoftGym | 1M image steps | 34 h; 3M state steps 39 h (Sec. IV-A) |
| Matas | — | ≈80k transitions, 20 demonstrations | ≈24 h on one GTX TITAN (Sec. 5.2) |
| Jangir | — | 3 tasks; demonstrations essential; "DDPG+Demo … without HER is always at around 0%" (Fig. caption) | — |
| Hietala | MuJoCo | 100 epochs × 10⁴ steps = 10⁶; 1 demonstration plus about 10% real demonstrations in replay (Sec. V-B) | — |
| Wu/MVP | — | Horizon 120 for cloth | 4–6 h on TitanX + 4 CPUs (Sec. V-C) |
| FlingBot | FleX / PyFleX | ≈150k sim steps | 6 days on a GTX 1080 Ti (Sec. 3.4) |
| Cloth Funnels | FleX | 12,500 episodes | 2 days on 4× RTX 3090 (Sec. IV-C) |
| Dreamer-unfold | custom cloth simulator | 1M timesteps per agent, 20 agents (Sec. IV-A) | — |
| 2601.21713 | SoftGym | 190k sim steps in the ablation; 2,000 transitions collected before updates | — |
| LeHome | Isaac Sim | ≈12,500 retained episodes / 4.3M frames | 1× H200 training, RTX PRO 6000 rollouts |
| Bodies Uncovered (RA-L 2022, PR; blanket uncovering) | — | PPO 5,000 sim rollouts with 32 concurrent | ≈26 h per policy (Sec. III-D) |

Sources:
- [SoftGym](https://arxiv.org/abs/2011.07215)
- [DMfD](https://arxiv.org/abs/2207.10148)
- [Matas](https://arxiv.org/abs/1806.07851)
- [Jangir](https://arxiv.org/abs/1910.14475)
- [Hietala](https://arxiv.org/abs/2109.04771)
- [Wu](https://arxiv.org/abs/1910.13439)
- [FlingBot](https://arxiv.org/abs/2105.03655)
- [Cloth Funnels](https://arxiv.org/abs/2210.09347)
- [Dreamer-unfold](https://arxiv.org/abs/2602.16675)
- [2601.21713](https://arxiv.org/abs/2601.21713)
- [LeHome](https://arxiv.org/abs/2606.27163)
- [Bodies Uncovered arXiv 2109.04930](https://arxiv.org/abs/2109.04930)

**Real-robot budgets**
- **Lee 2020:** "an hour of experience on the real robot, full self-supervised, with only random interactions", then offline training (Fig. 1). [arXiv 2010.03209](https://arxiv.org/abs/2010.03209)
- **DextAIRity bag opening:** 4,400 real interactions in 10 h. [arXiv 2203.01197](https://arxiv.org/abs/2203.01197)
- **FlingBot:** 150 real fine-tuning episodes. [arXiv 2105.03655](https://arxiv.org/abs/2105.03655)
- **pi0.6 RECAP:**
  - Pretrain: "tens of thousands of hours of demonstrations" (Sec. IV).
  - Laundry, T-shirts and shorts: "300 trajectories on four robots in each iteration", autonomous only.
  - Diverse laundry: 450 evaluation plus 287 correction episodes.
  - Failure-mode removal: about 1,000 autonomous plus 280 + 378 correction episodes on 3 robots (App. data composition).
  - Main text vs appendix: the main text says the strict-task gain came "entirely via RL without any intervention data" (Sec. VI-B4), while the appendix lists correction episodes for that ablation. The paper is internally inconsistent here.
  - [arXiv 2511.14759](https://arxiv.org/abs/2511.14759)
- **ARM:** 972 episodes, 20 h (offline). [arXiv 2604.03037](https://arxiv.org/abs/2604.03037)
- **RL-100:** "only 1-3 hours of additional training on each variation" for the generalisation variants. Base budgets not found. [arXiv 2510.14830](https://arxiv.org/abs/2510.14830)

### Inferences
- On our hardware (RTX 4050, 6 GB, 15 GB RAM, no robot), classical SoftGym-scale RL (10⁶ steps, about 6 h+ per run on a 2080 Ti class GPU) is feasible only in our own PBD simulator. The 2025–26 recipe that actually wins needs a robot and hundreds of real episodes per iteration, so it is not reproducible here.

### Gaps
- No paper reports real-robot RL hours for garment folding (as opposed to towels or bags) from scratch. Every real garment RL result starts from an IL or VLA prior.

---

## Q4. Documented failure modes, especially multi-layer or occluded cloth, and sim-to-real gaps with numbers

### Takeaway
RL cloth failures fall into five groups:
- **Grasp failures** dominate in every real study that counts failures.
- **Irrecoverable crumpling** from imprecise or fast motion.
- **Multi-layer folds** whose effect cannot be seen. Lee: Double Triangle 1/10, "folding two layers at once", "grasping multiple layers".
- **Reward and observation aliasing:**
  - coverage and IoU cannot tell layered from flat states;
  - near-threshold keypoint misses;
  - crumpling to game a corner reward.
- **Training instability and divergence:** the Q function diverges; arm trajectories tangle the cloth.

Sim-to-real drops range from small (DMfD: 91% → 86% accuracy) to severe (Matas diagonal fold: 90% sim success vs 20% within 5 cm real). Dynamic tasks are the most fragile.

### Cited Findings

**Multi-layer and occlusion failures**
- **Lee 2020** (Sec. 5.5), quoted:
  - The policy succeeds "at all folds which do not involve self-occlusion of the fabric".
  - "the double triangle … often fails due to the complexity of folding two layers at once".
  - "The challenges of grasping multiple layers of fabric in the double straight and double triangle folds impacted performance".
  - The policy "is sensitive to the overlapping top layer". IoU was rejected as a metric because of "the deformable, self-occluding nature of the fabric".
  - [arXiv 2010.03209](https://arxiv.org/abs/2010.03209)
- **VCD:** graph imitation helps least on the two-layer T-shirt (see Q2). VSF "completely fails" on the T-shirt (NI −0.009 to 0.219, Supp. Table 4). [arXiv 2105.10389](https://arxiv.org/abs/2105.10389)
- **SoftGym:** "PlaNet fails to predict … the shape of the cloth" in open-loop rollouts (Sec. 6.3, Fig. 3). [arXiv 2011.07215](https://arxiv.org/abs/2011.07215)
- **Tactile layer counting** (supervised, not RL; the only quantified layer-ambiguity data with a policy). Successes out of 10:
  - Grasp the top 1 layer (Table II):
    - gray towel: tactile feedback 10/10, image feedback 8/10, fixed open-loop 6/10;
    - unseen white towel: tactile 8/10, image 3/10;
    - patterned cloth: tactile 7/10, image 2/10.
  - Grasp the top 2 layers (Table III): gray towel 7/10 (tactile) vs 9/10 (image); white towel 4/10 vs 0/10.
  - The k-NN classifier's balanced accuracy is 0.84 ± 0.06. 3-layer recall is 0.478 (Table I).
  - [arXiv 2207.11196](https://arxiv.org/abs/2207.11196)
- **LeHome:**
  - Remaining failures are "a keypoint distance lands just the wrong side of its threshold".
  - "Simulation physics … occasionally produces a failed grasp or a garment slipping".
  - "No recovery … once it makes a mistake … it tends to fail outright" (Sec. 8.2).
  - No layer-specific analysis.
  - [arXiv 2606.27163](https://arxiv.org/abs/2606.27163)

**Other RL-specific failures**
- **Matas:**
  - Sim: "most likely failure case … failure to grasp the cloth"; then "too fast or inaccurate motion … crumple the towel after which it is no longer able to achieve the task".
  - Real: "the most prominent failure case is failed grasping"; the z margin is "roughly 1 cm"; "The real cloth was much stiffer" (Sec. 5.2–5.3).
  - Reward design: success requires adjacent corners to stay more than ¾ of the side length apart, "to prevent the robot simply crumpling the cloth to align corners, which we have observed before" (Sec. 5.1).
  - [arXiv 1806.07851](https://arxiv.org/abs/1806.07851)
- **GarmentLab PPO** (App. B):
  - "abnormal trajectories … collisions and pushed the clothes far away";
  - "Large reward fluctuations in long-horizon tasks";
  - abnormal trajectories "interfering with the sleeves during the folding task";
  - clothes "wrap around" the arm.
  - [arXiv 2411.01200](https://arxiv.org/abs/2411.01200)
- **MVP divergence** inside VCD's baseline: Q-function divergence after 5,000 trajectories (App. B.3). [arXiv 2105.10389](https://arxiv.org/abs/2105.10389)
- **Wu/MVP:** factored and joint image-based baselines "perform worse than random, suggesting mode collapse" (Sec. V-D). [arXiv 1910.13439](https://arxiv.org/abs/1910.13439)
- **Dreamer-unfold:**
  - Shorts are the outlier: 17.6% vs 55.2% for pick/place, attributed to fewer pixels.
  - Real: "struggle to grasp the cloth when the corners have curled around" (Sec. IV).
  - [arXiv 2602.16675](https://arxiv.org/abs/2602.16675)
- **pi0.6 RECAP:** the targeted failure was "placing the collar facing down rather than up" (Sec. VI-A). For box assembly, "the majority of failures … happen because the policy runs out of time" (Sec. VI-B1). [arXiv 2511.14759](https://arxiv.org/abs/2511.14759)

**Sim-to-real gaps with numbers**
- **Matas** (Table 1 sim vs Table 2 real; 30 real trials per task, zero-shot):

  | Task | Sim success | Real |
  |---|---|---|
  | Diagonal fold | 90% | grasp 66.6%; corners d ≤ 0.15 m 53.3%; ≤ 0.10 m 40%; ≤ 0.05 m 20% |
  | Hanging | 77% | full success 46.6% |
  | Tape fold | 86% | edge d ≤ 0.15 m 90%; ≤ 0.05 m 43% |

  [arXiv 1806.07851](https://arxiv.org/abs/1806.07851)
- **DMfD:** sim mean accuracy 91.28% vs real 85.58% over 10 rollouts (Sec. IV-C). [arXiv 2207.10148](https://arxiv.org/abs/2207.10148)
- **Dreamer-unfold:** zero-shot real (25 attempts per cloth): towel 72%, dishcloth 68%, facecloth 76% (74% overall). This is close to its sim plane-cloth 84.8%. [arXiv 2602.16675](https://arxiv.org/abs/2602.16675)
- **Jangir** (sim robustness to dynamics; Table I, success under randomisation of speed and trajectory):
  - Dynamic sideways fold: 0.99 → 0.08.
  - Dynamic placing: 0.52 → 0.14.
  - Static diagonal fold unaffected: 1.0.
  - [arXiv 1910.14475](https://arxiv.org/abs/1910.14475)
- **Hietala:** fixed sim trajectories "present a significantly higher error compared to simulation for all the cloth types". Visual feedback without randomised dynamics is "comparable or worse" except on one cloth. With dynamics randomisation, the policy is significantly better than both baselines (Mann-Whitney p ≤ 9×10⁻³, Table II). The real errors are figure only (Fig. 5). [arXiv 2109.04771](https://arxiv.org/abs/2109.04771)
- **VCD real** (12 trajectories per cloth, Table 1): NI at 20 actions is 0.941 cotton square, 0.952 silk square, 0.502 cotton T-shirt. The authors could not run the RL or RGB baselines on the real robot "due to the difficulties of transferring their RGB-based policies" (Sec. 4.3). [arXiv 2105.10389](https://arxiv.org/abs/2105.10389)
- **LeHome:**
  - 1st in sim (79.63%) became 2nd in real (865/1080 vs 895).
  - The author's transfer was "sim → my robot → their robot".
  - A joint-units bug skewed "every joint by roughly 10%" until two days before the deadline.
  - The sim garments turned out to be kids' clothes.
  - [arXiv 2606.27163](https://arxiv.org/abs/2606.27163)

**Reward design for folding, as used** (summary across papers)
- **Coverage, or change in coverage:**
  - FlingBot, DextAIRity, Wu, ClothPPO. ClothPPO's reward: −1 if coverage decreases, ×20 dense if it increases, +5 above 0.9 coverage, scaled by the reward standard deviation (Sec. 4).
  - It is lossy: 2601.21713's mode-collapse warning; round-2 FlingBot shows that a cloth folded in half "appear[s] completely unfolded".
  - [ClothPPO](https://arxiv.org/abs/2405.04549); [2601.21713](https://arxiv.org/abs/2601.21713)
- **Keypoint or particle distance:**
  - Matas: sparse corner thresholds plus an anti-crumple condition.
  - Hietala: −1 if unsuccessful; dense distance-scaled reward if successful; threshold 4 cm.
  - ClothesNet: 20 vertices within 3 cm (TD3, full mesh state, vertex-displacement actions; sim only; learning curves only).
  - DaXBench: exp(−particle distance) plus a contact auxiliary term.
  - LeHome: the challenge's keypoint pair conditions, densified into checkpoints with "all reward withdrawn on failure".
  - Sources: [Hietala](https://arxiv.org/abs/2109.04771); [ClothesNet arXiv 2308.09987](https://arxiv.org/abs/2308.09987); [DaXBench](https://arxiv.org/abs/2210.13066); [LeHome](https://arxiv.org/abs/2606.27163)
- **Factorised canonicalisation plus alignment** (Cloth Funnels). [arXiv 2210.09347](https://arxiv.org/abs/2210.09347)
- **Learned success or value models:**
  - RECAP: reward of −1 per step and −C_fail at a failed end; values normalised to (−1, 0); the advantage threshold set so that about 30% of the pretraining data is positive, about 10% for laundry (Sec. IV-C, App.).
  - LeHome: the policy's own success head as a CUPED-style baseline.
  - ARM: a learned advantage model.
  - Sources: [RECAP](https://arxiv.org/abs/2511.14759); [ARM](https://arxiv.org/abs/2604.03037)

### Inferences
- The multi-layer failures in RL are the same "layer-count and layer-order" ambiguity named in round 2 (UniFolding, DextAIRity): grasping several layers, folding two layers at once, not seeing a fold's effect.
- No RL paper turns this into a counted failure category.
- The only quantified evidence on layer ambiguity is a supervised tactile classifier, whose 3-layer recall is 0.478.
- **Reward aliasing is the RL-specific face of the hidden-state problem.** Coverage and IoU rewards cannot separate flat from layered states. So an RL agent trained on them cannot learn to care about hidden layers, even in principle, unless the reward reads hidden state. In simulation it can; real rewards cannot.

### Gaps
- No RL paper counts failures as hidden/occluded versus other. Lee gives only qualitative attributions on 2 of 6 goals.
- No sim-to-real numbers exist for RL garment folding from scratch. Real garment results are either IL-pretrained VLAs or flattening.
- I found no residual-RL-on-cloth paper. Searches for "residual reinforcement learning cloth/garment/towel" returned only pretrain-then-PPO (ClothPPO) and demonstration-seeded methods.
- I found no RL method trained with tactile input on cloth. The tactile cloth works found are supervised (layer singulation; Sunil et al., per round 2).
- I found no RL agent that actively reveals hidden cloth layers. The nearest are:
  - Bodies Uncovered: PPO blanket uncovering around a person; sim F1 0.86–0.96 for most targets but 0.35 for the left arm (Table I, RA-L 2022). [arXiv 2109.04930](https://arxiv.org/abs/2109.04930)
  - Weng et al.'s POMDP-PPO active camera for bags (in round 2).

**Not opened or not fully mined:**
- Physical Intelligence pi0.5 paper.
- Gemini Robotics 1.5.
- PLaW-VLA (arXiv 2610.12285; CoRL 2026, accepted): towel-folding numbers not extracted.
- DeMaVLA (arXiv 2605.31286; supervised, 100% vs pi0 55% towel per search snippet, **not verified**).
- DeformNet (arXiv 2402.07648): downloaded, not mined.
- VSF and CFM: classified only. VSF claims it outperforms an IL baseline by 2% in physical smoothing (abstract).
- Seita et al. 2020 imitation fabric smoothing: v2 has no RL baseline. It says "We plan to apply state-of-the-art deep reinforcement learning".
- The LeHome real-final winner sZs: method not found.
- SoftGym Fig. 2, pi0.6 Fig. 11 and Hietala Fig. 5: figure-only values not rendered.

**Overall inference for this project** (labelled as inference, not a finding)
- The evidence does **not** support RL as a way to improve hidden-state *estimation*:
  - No RL cloth system estimates hidden layers.
  - Privileged-teacher transfer of hidden state into a policy gave marginal gains (VCD).
  - Raw full state does not even help RL (SoftGym).
- Where RL clearly works in 2025–26, it is advantage-weighted refinement of a strong IL policy on a robot. The project has no robot.
- The forms of "RL" that fit the project's constraints are narrow:
  - **(a) One-step value regression or a bandit over a few reveal or regrasp primitives**, trained in our own PBD simulator. FlingBot-style (γ = 0) is the proven form. The reward could be the drop in EnKF hidden-particle spread, which is readable in sim and, in principle, at test time.
  - **(b) Offline advantage weighting** of a supervised component, if success-labelled data existed. VR-Folding has fixed actions, so there is no action choice to learn from.
- Neither has published cloth evidence for an estimation objective. Any gain would have to be measured against the brief's fixed "reveal every ~2 s" baseline.
