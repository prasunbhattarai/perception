# Manipulation round 2: primary sources for folding/unfolding systems, active and interactive perception, perception-error sensitivity, and multi-camera setups

Researcher notes, 3 Dec 2026. This file extends `manipulation_task_state.md` (round 1) and does not repeat it.

**How the sources were read**
- Every number below comes from the full PDF text. The PDFs were downloaded from arXiv or the author pages and converted with `pdftotext`.
- pi0 Fig. 13 and pi0.6 Figs. 10 and 12 hold their values only as bars. I rendered those pages and read the bar heights off the y-axis, so they are approximate (±0.02, or ±2 percentage points). They are marked "read from figure".
- Venue labels come from the PDF header or footer where one is printed. Otherwise the paper is marked "preprint" or "venue not printed".

**Corrections to round 1**
1. arXiv 2608.19490 is not a laundry-folding study. Its title is "Fine-tuning VLAs with self-demonstrated generative control for multi-task manipulation" (preprint, under review, v2 3 Nov 2026). Its only "laundry" task is "Pick up laundry and place in basket". The round-1 snippet about cloth dropped at the basket edge should not be cited as folding evidence.
2. The Lips et al. numbers that round 1 took from a search snippet are now confirmed from the PDF (see Q3).
3. The simulator-in-the-loop numbers (42.2 cm → 0.8 cm) are now confirmed: Appendix C.3, 18/20 sim seeds.

## Q1. Named systems: state representation, perception error they tolerate, failure analysis, and failures caused by occluded or buried cloth

### Takeaway
None of the named systems tracks hidden cloth. All of them act on visible features of a garment that has first been made visible: a canonicalised or smoothed garment, or a garment held in the air.

Where failures are counted, **grasp failures dominate**:
- FlingBot: 100% of real failures were grasp failures.
- Doumanoglou: 68% of errors were gripper errors.
- SpeedFolding, FoldBack and FoldNet++ also name grasping as the main problem.

Several papers do name **hidden or multi-layer cloth** as a failure cause, but always qualitatively or as a share of a task's success rate. None reports it as a separate count:
- FlingBot (sim): a cloth folded exactly in half looks unfolded.
- UniFolding: a garment folded in half causes an endless two-layer grasp loop.
- SSFold: success drops on multi-layer tasks.
- DextAIRity: several layers grasped at once.
- Right-Side-Out: perception errors under severe self-occlusion.
- Instant-Fold: the robot occludes the overhead camera.

### Cited Findings

**SpeedFolding** (IROS 2022 per the arXiv v2 page; arXiv 2208.10552)
- State: an overhead Photoneo PhoXi grayscale and depth image, 256×192×2. A separate 1080p webcam computes coverage because the garment often leaves the PhoXi field of view (Sec. V-A).
- Network: BiMaMa-Net predicts primitive type and bimanual pick poses. A learned "Sufficiently Smoothed" classifier replaces coverage thresholds, because "even a high coverage is prone to wrinkles or faults" (Sec. IV-A).
- Folding: a template mask is registered to the image with an affine transform (particle-swarm optimiser), and fold lines are given relative to that template (Sec. IV-E). The Drag primitive exists to fix "sleeves folded below the garment" (Sec. IV-A).
- Results (Table I, 15 trials per row, fold success):
  - BiMaMa-Net, instruction-based fold: 93%.
  - Max Value Map baseline: 80%.
  - "2-Second" fold: 53%.
  - Fling-to-fold: 93%.
  - Unseen towel: 87%. Unseen T-shirt: 80%.
- Grasp success on known garments: >96%.
- Limitations (Sec. V-E): "most grasp failures happen due to losing the grip during the stretching motion prior to a fling". Patterned textiles are harder. Failures are not counted by category, and none is attributed to hidden layers.
- Source: [arXiv 2208.10552](https://arxiv.org/abs/2208.10552)

**Cloth Funnels** (arXiv 2210.09347 v1; venue not printed in v1, commonly cited as ICRA 2023)
- State: the garment is first funnelled to a canonical pose plus an SE(2) alignment. The authors' stated goal is "a small set of states with high visibility". The folding heuristic then uses 6 keypoints, depth-projected to 3-D.
- Keypoint detector (DeepLabv3, trained on 200 sim configurations with coverage ≥60%): average error 5/128 pixels on held-out instances (Sec. III-D).
- Sim folding success (Table V): Random 2.1%, FlingBot 19.6%, R_Unf 84.9%, R_CA 87.8%. Their point: high coverage alone does not give the structured, high-visibility state the heuristic needs.
- Real canonicalisation (Table IV, IoU / coverage):
  - FlingBot: 0.489 / 0.709
  - Aligned-Fling: 0.558 / 0.735
  - P&P: 0.433 / 0.507
  - Aligned-Fling+P&P: 0.648 / 0.806
- Hard tasks are defined as "low coverage and severe self-occlusion" (Sec. IV-B). No failure counts are given.
- Source: [arXiv 2210.09347](https://arxiv.org/abs/2210.09347)

**FlingBot** (CoRL 2021; footer "5th Conference on Robot Learning"; arXiv 2105.03655)
- State: a top-down RGB-D image (RealSense D415). A second, frontal D415 checks stretching and detects grasp failure (Sec. 3).
- Real final coverage (Table 2, 10 test episodes per cloth, grasp-failure episodes filtered out): Normal Rect 81.9%, Large Rect 88.5%, Shirt 89.2%. Pick&Place: 43.2%, 38.4%, 42.7%.
- Real failures: "All failure cases in our real world experiment were due to failed grasps" (Sec. 6.4). Grasp success was 78.0% (normal rect), 45.0% (large rect) and 75.8% (shirt).
- **Hidden-layer failure (sim, Sec. 6.2):** large cloths "could fold in half almost perfectly, thus appearing completely unfolded, causing the policy to terminate". Shirts fail when sleeves get stuck in the collar, or when one grasp is on the inner surface and the other on the outer surface. No counts are given.
- Source: [arXiv 2105.03655](https://arxiv.org/abs/2105.03655)

**DextAIRity** (RSS 2022 per its citation in Cloth-Splatting's reference list; arXiv 2203.01197)
- State: a top-down colour image for both the grasp network and the blowing network. Three cameras in total: top-down Azure Kinect, front D415 and side D415 (Sec. III).
- Real final coverage (Table II):

  | Cloth | DextAIRity | FlingBot | Pick&Place |
  |---|---|---|---|
  | Large Rect | 95.2% | 61.4% | 36.2% |
  | X-Large Rect | 90.2% | 56.1% | 38.0% |
  | Shirt | 86.6% | 65.1% | 40.2% |
  | Dress | 89.6% | 60.9% | 41.4% |

- Bag opening reached 88% final success after 4 blows. The edge-coincident grasp was added because grasping several layers is "a typical failure case for Flingbot".
- Failures (Fig. 10), qualitative only: corner rolled up by eddies; multiple fabric layers grasped by mistake; bag layers stuck together.
- Source: [arXiv 2203.01197](https://arxiv.org/abs/2203.01197)

**UniFolding** (CoRL 2023, per PDF footer; arXiv 2311.01267)
- State: a partial point cloud. The masked depth comes from Grounded-SAM. Cameras: Photoneo MotionCam3D M+ plus an RGB camera, both overhead.
- Table 1 (10 trials per garment):
  - Long-sleeve: UniFolding 73±13% vs ClothFunnels 24±21%.
  - Short-sleeve (UniFolding only): 60±18%. Per-garment results range from 0/10 to 8/10.
- ClothFunnels' failures had two causes: (1) abnormal fling grasps, such as two points on one sleeve; (2) "non-ideal keypoint prediction" on textured garments. Garment #7 had high IoU and coverage but low folding success.
- **Hidden-layer failure (App. E):** "if the grasping point on the garment has multiple layers, the robot gripper can NOT only grasp a single layer". When "the garment is folded in half", most attempts "always grasp two layers of cloth, which may be stuck in a loop forever". Self-entanglement, and front and back separating, also cause failures. No counts are given.
- Source: [arXiv 2311.01267](https://arxiv.org/abs/2311.01267)

**GarmentLab** (NeurIPS 2024, Datasets & Benchmarks, per footer; arXiv 2411.01200)
- Benchmarks two kinds of policy: dense-correspondence policies on point clouds (UniGarmentManip "UGM", DIFT, Affordance), and PPO trained either on ground-truth state ("RL-State") or on a partial point cloud ("RL-Vision").
- Sim folding score, Tops / Trousers / Skirts (Table 5):
  - UGM: 61.5 / 62.1 / 59.8
  - RL-State: 14.8 / 12.5 / 9.8
  - RL-Vision: 6.7 / 8.2 / 3.2
- The authors blame part of the RL-Vision gap on "partial point clouds, which can confuse the model, especially for thin objects like clothing" (App. B).
- Real T-shirt folding, out of 15 trials (Table 6):
  - UGM 10/15, DIFT 8/15, Affordance 6/15.
  - UGM without point-cloud alignment: 2/15. Without noise augmentation: 8/15. Without keypoint-embedding alignment: 7/15.
- There is no hidden-layer failure analysis.
- Source: [arXiv 2411.01200](https://arxiv.org/abs/2411.01200)

**Cloth-Splatting** (CoRL 2024, per footer; arXiv 2501.01715)
- State: a mesh tracked by a GNN forecast plus a Gaussian-splatting update from **multi-view RGB**. It is a Bayesian-filter-style predict-and-update loop.
- Synthetic results over 75 scenes (Table 1):
  - Mean 3-D median trajectory error (MTE): Cloth-Splatting 3.28 mm, MD-Splatting 3.64 mm, GNN only 13.85 mm.
  - Per class: shorts 4.93 mm, towel 1.70 mm, T-shirt 3.16 mm.
- Real demo: 3 calibrated D435 cameras, RGB only, qualitative results.
- Limitations: not real-time, and "the need for a calibrated multi-camera setup". View-count ablation: see Q4. Manipulation use: see Q3.
- Source: [arXiv 2501.01715](https://arxiv.org/abs/2501.01715)

**FoldBack** (preprint, 7 Oct 2026; arXiv 2610.10462)
- State: a single ZED2 RGB-D point cloud, cropped and downsampled to 4,096 points, plus proprioception. The 16-D action is predicted by a masked generative policy trained on Flat'n'Fold (Sec. IV-a).
- A grasp is verified by a local point-cloud classifier: it compares the cloud below the fingertips before the grasp and after the lift, with threshold 0.50 (Sec. III-B).
- Results (Table I): 75.2% final success and 0.837 IoU, against 45.7% for MGP-Long. Inference-aligned refinement (KAAI) alone gives 53.3%. Adding structured repair raises success from 62.9% to 75.2%.
- Every failure mode modelled is a grasp miss or slip. Occlusion is never mentioned.
- Source: [arXiv 2610.10462](https://arxiv.org/abs/2610.10462)

**pi0** (preprint; arXiv 2410.24164)
- Scoring: laundry is scored 0–4 (App. E): pick from bin, flatten, fold, stack. Each eval uses 5 items × 2 trials, capped at 15,000 steps (about 5 min).
- **Fig. 13 values (read from figure, average task progress normalised to 1.0, 10 trials):**

  | Task (robot) | Fine-tuned | Scratch | Out-of-box |
  |---|---|---|---|
  | Laundry folding (Bi-ARX) | ≈0.83 | ≈0.22 | ≈0.30 |
  | Mobile laundry (Fibocom) | ≈0.93 | ≈0.32 | ≈0.55 |
  | Dryer unloading | ≈0.72 | ≈0.38 | ≈0.16 |

- The paper gives no failure taxonomy.
- Source: [arXiv 2410.24164](https://arxiv.org/abs/2410.24164)

**pi0.6 / RECAP** (preprint; arXiv 2511.14759)
- Laundry (T-shirts and shorts): success means the item is folded and stacked within 200 s (Sec. V).
- Fig. 10, laundry success (read from figure): ≈76% (offline-RL pretrain) → ≈90% (i=0) → ≈93% (i=1) → ≈96% (i=2).
- Fig. 12, strict-criterion variant (collar centred and facing up, adversarial initial placement; read from figure): ≈31% → ≈23% → ≈77% → ≈97%. Throughput rises from ≈7 to ≈54 successes per hour.
- No failure is attributed to hidden cloth state.
- Source: [arXiv 2511.14759](https://arxiv.org/abs/2511.14759)

**Gemini Robotics** (technical report; arXiv 2503.20020)
- Section 2, Table 6 (real ALOHA 2, Gemini Robotics-ER): "Fold Dress" success is 0% zero-shot and 44% with in-context learning (9 trials).
- The authors say Gemini Robotics-ER "is currently unable to perform dress folding, mostly due to its inability to generate precise enough grasps".
- Source: [arXiv 2503.20020](https://arxiv.org/abs/2503.20020)

**Other 2024–2026 systems (opened)**
- **SSFold** (IEEE RA-L, per header; arXiv 2411.02608):
  - Input: a top-down RGB stream, plus a voxelised point cloud whose hidden mesh edges are inferred by an edge GNN.
  - Success (6 trials per task): 100% on single-layer tasks; 83.3% on DTF and ShF, "primarily due to the increased complexity of handling multi-layer cloth"; 66.7% on TSF, "multi-layer and irregularly shaped cloth".
  - Source: [arXiv 2411.02608](https://arxiv.org/abs/2411.02608)
- **Right-Side-Out** (preprint; arXiv 2509.15953):
  - Input: one overhead D415 depth camera. Policies use keypoint-conditioned primitives.
  - Results: 16 trials on each of 10 garments, final success 25–100% (Table IV).
  - Failures: an undersized hem opening; DRAG/FLING failing to expose an upper-side single-layer hem; "occasional perception UNet misprediction under severe self-occlusion" (qualitative).
  - Source: [arXiv 2509.15953](https://arxiv.org/abs/2509.15953)
- **RotateIt!** (preprint; arXiv 2609.19817):
  - Single arm. Two RGB-D cameras (D435 and D405).
  - Success within 3 attempts (S@3) on 8 unseen real garments: 75.6%, which is +44.4 percentage points over pick-and-place.
  - The authors argue that rotation-induced tension "promotes the separation of overlapping layers".
  - Source: [arXiv 2609.19817](https://arxiv.org/abs/2609.19817)
- **Instant-Fold** (CoRL 2026, per footer; arXiv 2606.04269):
  - One overhead RGB-D camera. Synthetic gripper occlusions are applied in training.
  - Real failure modes (list, no counts): "severe overhead-camera robot occlusions during second-stage folding, causing out-of-distribution observations", gripper slip, segmentation failure, and calibration drift.
  - Source: [arXiv 2606.04269](https://arxiv.org/abs/2606.04269)
- **FoldNet++** (preprint; arXiv 2609.12433):
  - Three views: head camera plus two wrist D405s.
  - Real: 9/10 success with sim-only training. The dominant real failure is "repeated grasp attempts around similar garment regions" (Table 1).
  - Source: [arXiv 2609.12433](https://arxiv.org/abs/2609.12433)
- **ICRA 2024 Cloth Competition** (IJRR per arXiv comments; arXiv 2508.16749):
  - 11 teams, 176 live trials, in-air unfolding by regrasping.
  - Average coverage ranged from 0.35 to 0.60. Grasp success was 0.70 on shirts and 0.53 on towels. 71 of the 505 dataset trials contain grasp failures.
  - Annotators differed in how much risk they took by "grasp[ing] partially occluded semantic locations".
  - Source: [arXiv 2508.16749](https://arxiv.org/abs/2508.16749)

### Inferences
- The "make it visible first" design is universal. Canonicalise, fling, rotate or hang the garment, then act on visible keypoints, a template or a point cloud. The systems avoid the hidden-state problem rather than solving it.
- The hidden-layer failures that do appear all come from one ambiguity: **how many layers are under the gripper, and which one is on top**. Examples: folded-in-half garments, two-layer grasps, inner versus outer surface, a single-layer hem not exposed. This is the layer-index part of our "wrong layer" error, not the in-plane drift that dominates our measured error.
- SDK angle: a "layer-count under the grasp point" check, and a "garment folded on itself but looks flat" detector, would target failures the literature names but does not quantify.

### Gaps
- No named paper reports failure *counts* split into "hidden/occluded" versus "other". UniFolding, FlingBot, SSFold and DextAIRity describe these failures only qualitatively or through per-task success rates.
- The full text of De Gusseme et al. 2025 (IJARS 22(2); competition-winning towel folding with visual and tactile input) was not accessible: SAGE returned 403, and the repository page gave only the abstract. A search snippet says the system ran flawlessly in 28% of runs; that figure is **not verified**.
- I did not open the pi0.5 paper or Gemini Robotics 1.5 for laundry-specific numbers.

## Q2. Active and interactive perception for cloth state: next-best-view, manipulate-to-reveal, belief-space planning, information gain, active touch

### Takeaway
Belief-space (POMDP) active perception for cloth exists, but only over **small discrete state spaces**:
- garment class and a quantised grasp-point cell (Doumanoglou 2014);
- object counts in a pile (Monsó 2012);
- a learned camera subspace for bags (DAVS, 2024).

Where it is measured, it helps a lot: recognition went from about 90% to 100%, and pile separation under occlusion from 20% to 70% versus a fully-observable MDP planner.

I found **no** method that plans viewpoints or reveal actions by expected information gain over a *continuous hidden cloth geometry*. This matches round 1, and the extra searches this round did not change it.

Active touch for fabric is about material or texture identification and edge following, not hidden configuration.

### Cited Findings

**Doumanoglou et al., ICRA 2014** ("Autonomous active recognition and unfolding of clothes using random decision forests and probabilistic planning")
- Setup: the garment hangs from one gripper. Two POMDPs, solved with SARSOP:
  - Recognition: 6 garment classes as states. The action is rotate by 10°, or decide.
  - Grasp-point estimation: an 8×8 image grid, plus an "invisible" state.
- Observation models were measured from data. A confidence threshold of 0.9999 decides when to act.
- Results (Table I, 120 trials):
  - Recognition: active 100% vs passive single-frame ≈90%, with 2.4 rotations on average (T-shirts need 5).
  - Unfolding: 112/120 (93.3%) succeeded.
  - Of 22 errors, 15 (68%) were gripper errors and 7 (32%) were point-estimation errors. The robot detected 14 of them and recovered.
- Source: [ICRA 2014 PDF](https://labicvl.github.io/docs/pubs/Andreas_ICRA_2014.pdf). An ECCV 2014 "Active Random Forests" paper and a T-RO 2016 full pipeline follow from it; I downloaded the T-RO PDF but did not extract its numbers.

**Monsó, Alenyà, Torras, "POMDP Approach to Robotized Clothes Separation"** (IRI-UPC; venue not confirmed in the PDF text, about 2012)
- The state is symbolic (how many clothes are in each table area). There is no deformable model.
- The observation model is a measured confusion matrix (Table II). For example, when 3 objects are present, the count is correct only 48% of the time.
- Goal reached (Table III):
  - 3 objects, partial occlusion: POMDP 90%, MDP 80%.
  - 3 objects, total occlusion: POMDP 70%, MDP 20%.
  - 5 objects, partial occlusion: POMDP 40%.
- Trial counts are not visible in the extracted text.
- Source: [UPC PDF](https://upcommons.upc.edu/server/api/core/bitstreams/29615845-ab96-4797-9c0a-e870945dc7b5/content)

**Weng et al., "Interactive Perception for Deformable Object Manipulation"** (arXiv 2403.05177 v2, Jun 2024; venue not printed)
- Setup: a POMDP with one actor arm and one active-camera arm, on a task of finding an object inside a bag. "Dynamic Active Vision Space" (DAVS) restricts camera actions to a manifold built from the structure of interest; the policy is PPO.
- Sim success (Table I; "seen" dynamics, fixed camera and fixed end-effector start):
  - Without DAVS: 0%.
  - With DAVS: 100%.
  - Random camera and random end-effector start: 49% → 61%.
  - New shapes: 58.8% → 80.6%.
- A real UR10e demonstration is included.
- Source: [arXiv 2403.05177](https://arxiv.org/abs/2403.05177)

**Confidence-gated rotate-and-retry (round 1, CoRL 2025, 2509.03889)**
- The robot rotates the hanging garment by 30° until correspondence confidence passes a threshold. This is the modern, non-POMDP version of Doumanoglou's loop.
- Source: [arXiv 2509.03889](https://arxiv.org/abs/2509.03889)

**ActiveUMI** (preprint; arXiv 2510.01607)
- A learned, imitation-trained active head camera on a 6-DoF arm, with a pi0 policy.
- Shirt folding: 80% with the active head camera, against 40% with a fixed top-down camera and 10% with wrist cameras only (Table 1, in-domain). Full numbers are in Q4.
- The viewpoint is imitated from human head motion, not chosen by information gain.
- Source: [arXiv 2510.01607](https://arxiv.org/abs/2510.01607)

**Manipulate-to-reveal primitives in recent systems** (none is information-driven; all are designed by hand)
- Right-Side-Out: DRAG exposes a single-layer hem, and FLING brings that single layer to the top. Success is reported per stage, as conditional rates S1/S2/S3 (Table IV).
- RotateIt!: rotation separates overlapping layers.
- SpeedFolding: Drag fixes sleeves folded underneath.
- TCAM (WBCD 2026 champion, preprint arXiv 2608.10718): a Velcro-assisted gripper side "flip[s] open the top layer of the stack, exposing a graspable region". No ablation is given.
- Sources: [2509.15953](https://arxiv.org/abs/2509.15953), [2609.19817](https://arxiv.org/abs/2609.19817), [2608.10718](https://arxiv.org/abs/2608.10718)

**Map-space belief prediction** (RSS 2025; arXiv 2502.20606)
- Re-checked. The objective is an occlusion-aware volumetric information gain. Pushes are interleaved with views, and baselines push every 5 steps.
- The domain is rigid shelf clutter. I did not extract a cloth-transferable number.
- Source: [arXiv 2502.20606](https://arxiv.org/pdf/2502.20606)

**Active and interactive touch on fabric** (from search results; abstracts only, not opened)
- Sunil et al. (CoRL 2022): visuotactile edge grasp then slide to a corner; the grasp network is reported at 90% success.
- Self-supervised visuo-tactile pretraining (arXiv 2209.13042): edge following, 73–100% success across 5 tasks.
- In-gripper sliding with edge-pose estimation (arXiv 2603.10609): notes that gripper and fabric folds block the camera during edge tracing, which often causes open-loop failure.
- Andrussow et al. (Humanoids 2025, arXiv 2602.12918): fingertips fold and rub fabric; up to 97% classification over 20 fabrics.
- Böhm et al. (arXiv 2403.13701): the choice of active exploration strategy has "only a minor influence" on texture-recognition accuracy.
- Sources: [2603.10609](https://arxiv.org/abs/2603.10609), [2209.13042](https://arxiv.org/abs/2209.13042v2), [2602.12918](https://arxiv.org/abs/2602.12918), [2403.13701](https://arxiv.org/pdf/2403.13701)

### Inferences
- The POMDP results show the mechanism works when the belief is small and the observation model is measured. Our EnKF already supplies a calibrated, though high-dimensional, belief.
- A tractable bridge is to compress the hidden state to a few task-relevant discrete variables, and plan a reveal or rotate action only over those. Examples: the layer order at the next grasp point; whether a sleeve is under the body.
- Hand-designed reveal primitives (drag, fling, rotate, flip the top layer) are the action set that working systems already have. Scoring them by the expected drop in ensemble spread over hidden particles is, as far as I can find, unpublished. Novelty is not proven; it rests on searches that came back empty.

### Gaps
- No next-best-view or expected-information-gain method over continuous cloth configuration was found.
- No active tactile method that localises *buried* layers away from the gripper was found.
- I did not extract numbers from Doumanoglou T-RO 2016 or the ECCV 2014 Active Random Forests paper (T-RO 2016 was downloaded but not mined).

## Q3. Studies that link cloth manipulation success to perception error

### Takeaway
I still found no controlled sweep of folding success against injected keypoint or correspondence noise. But four primary sources give **ladders that hold the rest of the pipeline fixed and vary only perception quality**, and every one shows large task effects:
- **MEDOR:** going from visible-only state to an estimated full mesh to a ground-truth mesh raises normalised improvement from 0.39 to 0.65 to 0.80.
- **Simulator-in-the-loop:** a better state estimator raises towel folding from 3/10 to 8/10. Its per-vertex error is lower by a few millimetres RMS on the shirt; the towel's exact baseline error is uncertain.
- **Cloth-Splatting:** MPC with the refined state roughly halves the final shape error versus open-loop MPC, and comes close to an oracle.
- **GarmentLab:** removing one perception alignment step drops real T-shirt folding from 10/15 to 2/15.

### Cited Findings

**MEDOR** (RSS 2022; arXiv 2206.02881)
- Table I: normalised improvement for flattening and canonicalisation, averaged over 3/5/10 picks and 5 garment categories.

  | Variant | Normalised improvement |
  |---|---|
  | GarmentNets | 0.320 |
  | Visible-only mesh (VCD) | 0.391 |
  | No fine-tuning, no relative prediction | 0.560 |
  | No fine-tuning | 0.585 |
  | No consistency loss | 0.623 |
  | Full MEDOR | 0.651 |
  | Ground-truth mesh + learned dynamics | 0.800 |
  | Ground-truth mesh + ground-truth dynamics | 0.870 |

- Scoring reward on the visible part only drops performance to 0.462, a 29% fall.
- VCD's open-loop rollout error on the partial mesh is 64.2% higher than on the reconstructed mesh.
- Source: [arXiv 2206.02881](https://arxiv.org/abs/2206.02881)

**Simulator-in-the-loop refinement** (preprint v2, 24 Sep 2026; arXiv 2606.24552)
- State-estimation error (Table 2, validation split):
  - Long-sleeve shirt, per-vertex MSE: ours 24.23 mm², DPM 45.74 mm², DeFM 43.52 mm². That is about 4.9 vs 6.8 mm RMS.
  - Towel: ours 2.33 mm². DPM appears to be 7.17 mm², but the column layout of the extracted table is ambiguous, so treat that value as tentative.
- Real towel tasks (Table 3, 10 trials each; success means every corner pair aligned within 2 cm):
  - Single-arm diagonal: full 9/10; DPM estimator 6/10; Isaac Sim backend 5/10; base policy without MPPI 3/10.
  - Dual-arm symmetric: 8/10, 3/10, 4/10, 1/10 in the same order.
- Generalisation (Table 4): long-sleeve 8/10, shorts 7/10, reverse-diagonal towel 8/10, mid-fold disturbance 8/10.
- Open-loop FLASH replay against the real cloth gives a 13.6 mm median error, against a 5.2 mm measurement floor.
- Source: [arXiv 2606.24552](https://arxiv.org/abs/2606.24552)

**Cloth-Splatting** (CoRL 2024)
- Table 3, half-fold final MSE to goal (×10⁻³):

  | Method | Towel | T-shirt |
  |---|---|---|
  | Fixed trajectory | 2.2 | 2.4 |
  | Open-loop MPC (MPC-OL) | 1.8 | 7.3 |
  | MPC with Cloth-Splatting state (MPC-CS) | 0.6 | 1.2 |
  | Oracle-state MPC | 0.4 | 0.8 |

- Source: [arXiv 2501.01715](https://arxiv.org/abs/2501.01715)

**GarmentLab** (NeurIPS 2024)
- Real UGM T-shirt folding (Table 6): 10/15 full; 2/15 without point-cloud alignment; 8/15 without noise augmentation; 7/15 without keypoint-embedding alignment.
- Sim (Table 5): PPO on ground-truth state roughly doubles PPO on partial point clouds (Tops 14.8 vs 6.7). Both are far below correspondence-based methods (≈60).
- Source: [arXiv 2411.01200](https://arxiv.org/abs/2411.01200)

**Lips et al.** (ICRA 2022 workshop; arXiv 2205.06714; now verified in the PDF, Table I and Sec. IV)
- Towel corners from a synthetic-trained detector: grasp success 51/66 (77%), fold success 35/66 (53%).
- Non-uniformly textured towels: 26/54 (48%) and 20/54 (37%).
- "Most grasp failures are due to inaccurate or incomplete keypoint detection". About 80% of fold failures come from corner misalignment during the fold motion, not from perception.
- Source: [arXiv 2205.06714](https://arxiv.org/abs/2205.06714)

**Doumanoglou 2014**
- Errors: 68% gripper, 32% point estimation.
- No grasp was more than 10 cm from ground truth. The success criterion was the grasp landing within 10 cm of the desired point.
- Source: [ICRA 2014 PDF](https://labicvl.github.io/docs/pubs/Andreas_ICRA_2014.pdf)

**UniFolding**
- Garment #7 had high IoU and coverage but low folding success under ClothFunnels, because of keypoint errors. Flatness metrics and task success can disagree.
- Source: [arXiv 2311.01267](https://arxiv.org/abs/2311.01267)

**Cloth Funnels**
- Keypoint error of 5/128 pixels on canonicalised garments was enough for 84.9–87.8% sim folding success.
- Source: [arXiv 2210.09347](https://arxiv.org/abs/2210.09347)

### Inferences
- Two papers show that the step from "visible-only" to "full estimated geometry" matters for planning-based manipulation, even when the reconstruction is imperfect: MEDOR, with a +66% relative gain over VCD, and the simulator-in-the-loop work.
- The remaining gap to ground-truth state is also large: 0.65 vs 0.80 in MEDOR, and 1.2 vs 0.8 in Cloth-Splatting on the T-shirt. This is direct evidence that better hidden-state estimation would still pay off for model-based folding.
- The simulator-in-the-loop comparison suggests success is sensitive at the **few-millimetre RMS** scale for a 2 cm alignment criterion on flat towels and shirts. That scale is far below our ≈2.6 cm hidden error, though those are flat-cloth, mostly visible states.
- An SDK experiment is still open and novel by this search: sweep injected hidden-particle noise, or swap our EnKF state for ground truth, inside an MPC folding loop, and plot success against error.

### Gaps
- No paper sweeps keypoint or hidden-state noise against folding success. The ladders above use a few discrete estimator variants, not curves.
- No study measures sensitivity specifically to *occluded-region* error, as opposed to overall error.

## Q4. Multi-camera, wrist-camera and below-table setups that reduce occlusion, with measured benefit

### Takeaway
Measured gains from more or better-placed views are large where they are reported:
- Wrist cameras: 96% vs 58% sim success (FoldNet++).
- Active head camera: 80% vs 40% (fixed top-down) vs 10% (wrist-only) on shirt folding (ActiveUMI).
- A second view: tracking error 16.5 mm with 1 view vs 9.5 mm with 2 (Cloth-Splatting).
- Two cameras plus layer labels: fold-state estimation error falls from 0.39 to 0.04 (AdaFold).

I found **no** robot cloth system that uses a below-table or transparent-table camera.

### Cited Findings

**Cloth-Splatting** (CoRL 2024), Table 2, view-count ablation on a SHORTS scene, 3-D MTE:

| Views | 3-D MTE |
|---|---|
| 1 | 16.53 mm |
| 2 | 9.54 mm |
| 3 | 9.00 mm |
| 4 (full) | 8.92 mm |

Most of the gain comes from the second view. Source: [arXiv 2501.01715](https://arxiv.org/abs/2501.01715)

**FoldNet++** (preprint; arXiv 2609.12433, App., Table 10)
- Sim success with wrist cameras 96%, without 58%: "wrist cameras substantially improve grasping accuracy".
- Setup: head camera plus two wrist D405s.
- Source: [arXiv 2609.12433](https://arxiv.org/abs/2609.12433)

**ActiveUMI** (preprint; arXiv 2510.01607; pi0 policy; rows are wrist-only (UMI) / UMI + fixed top-down head camera / ActiveUMI)

| Shirt folding | Wrist-only | + Fixed top-down | Active head camera |
|---|---|---|---|
| In-domain (Table 1) | 10% | 40% | 80% |
| New environment (Table 2) | 0% | 20% | 80% |
| 5-task average, in-domain | 26% | 42% | 70% |
| 5-task average, new environment | 6% | 16% | 56% |

- The percentages are multiples of 10%, which suggests 10 trials per cell; this is not confirmed in the text.
- The authors: "the fixed top-down camera reliably outperforms wrist-only".
- Source: [arXiv 2510.01607](https://arxiv.org/abs/2510.01607)

**AdaFold** (IEEE RA-L, per header; arXiv 2403.06210)
- Setup: two D435s, front and back. The point cloud carries semantic upper-layer and lower-layer labels.
- Table V, MAE of the estimated fold IoU (front / back / both cameras):
  - No semantic labels: 0.39 / 0.15 / 0.21
  - VLM labels: 0.39 / 0.15 / 0.23
  - AdaFold labels: 0.09 / 0.09 / 0.04
- The paper argues that plain point clouds are ambiguous under self-occlusion because "different layers of the cloth cannot be distinguished".
- Source: [arXiv 2403.06210](https://arxiv.org/abs/2403.06210)

**TCAM** (WBCD 2026 Track 4 champion, preprint; arXiv 2608.10718)
- Four wrist cameras: an upper fisheye and a lower close-range RGB on each arm. The motivation: "A single camera is insufficient … whether the gripper has contacted only the top layer … difficult to infer from a fixed external camera".
- The authors "observed that the lower wrist views improved top-layer picking and reduced double-picking failures", but they state they ran no controlled ablation.
- Source: [arXiv 2608.10718](https://arxiv.org/abs/2608.10718)

**Other camera setups noted (no ablation)**
- FlingBot: a front camera for stretch and grasp-failure checks.
- DextAIRity: three cameras (top, front, side).
- MEDOR: notes that GarmentNets needs the cloth lifted and 4 views to limit occlusion; MEDOR itself works from a single top-down depth image.
- Instant-Fold: lists overhead-camera occlusion by the robot as a failure mode, and trains with synthetic gripper occlusion.
- Sources: [2105.03655](https://arxiv.org/abs/2105.03655), [2203.01197](https://arxiv.org/abs/2203.01197), [2206.02881](https://arxiv.org/abs/2206.02881), [2606.04269](https://arxiv.org/abs/2606.04269)

**Below-table or transparent-table cameras**
- The extended search returned no robot cloth work with an under-table camera. The only transparent-surface hit was an HCI multitouch "information cloth".
- Source: [search hit](https://www.researchgate.net/publication/221540057_Exploring_physical_information_cloth_on_a_multitouch_table)

### Inferences
- Extra views help mainly with **grasp-local** information (contact, top-layer separation) and with tracking the visible surface. None of these papers shows that extra views recover cloth buried *between* layers. A below-table camera would see only the bottom layer, which would still leave the middle of a 3-layer stack hidden.
- For our project, the cheapest testable additions are:
  - a second, oblique view, which Cloth-Splatting shows takes most of the multi-view gain;
  - a wrist or close-range view at the grasp, which directly observes the layer-count ambiguity behind the Q1 failures.
- Both can be simulated on VR-Folding before buying hardware.

### Gaps
- No measured benefit of a below-table or transparent-table camera for cloth.
- No ablation of extra views on *hidden-layer* estimation error. Cloth-Splatting's error is over all tracked points, in synthetic scenes.
- ActiveUMI's trials per cell are not stated in the extracted text.

**Not opened or not fully mined (all questions):**
- De Gusseme et al. 2025, IJARS: full text blocked (403).
- Doumanoglou T-RO 2016 and ECCV 2014.
- Sunil et al. CoRL 2022 and the other tactile papers (abstracts and search snippets only).
- Gemini Robotics 1.5 and the pi0.5 paper.
- "Look Before You Act" (arXiv 2610.23378): downloaded; it contains no cloth task.
- AVT-Fabric (arXiv 2609.21377): downloaded but not mined.
