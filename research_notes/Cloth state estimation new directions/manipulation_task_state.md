# What state does cloth manipulation actually need, and how can interaction / extra sensing supply it?

Researcher notes, 3 Dec 2026. Scope: task-relevant state representations, interactive/active perception, tactile layer
sensing, closed-loop folding under uncertainty, and how state error turns into manipulation failure.
Budget: about 18 tool calls. Primary sources opened: arXiv 2207.11196 (full PDF text, tables), 2509.03889 (full HTML),
2410.24164 (full HTML). For the rest only the abstract or arXiv page was opened, as marked. "Preprint" = arXiv only, no venue listed.

## Q1. Which state representations do the best 2023–2026 folding systems use? Do end-to-end policies avoid hidden-state estimation, and how do they fail?

### Takeaway
No successful folding system I checked estimates the full hidden 3-D configuration. Modular systems use small, visible,
task-specific states: a partial point cloud (UniFolding), dense correspondence to a canonical template with a confidence
value (CoRL 2025 in-air system), or keypoints and fold lines. End-to-end vision-language-action (VLA) models (pi0, pi0.6,
Gemini Robotics) keep no explicit cloth state at all. Their reported failures are about grasp precision, release and
recovery, not about hidden layers. The evidence is indirect, though: none of these papers measures hidden-state
error against task success.

### Cited Findings
- **pi0** (Physical Intelligence, arXiv 2410.24164, preprint):
  - Inputs are only 2–3 RGB images per robot, a language command and proprioceptive joint state. The paper describes no separate state estimator.
  - Actions come in chunks of H = 50 that run open-loop. Inference runs every 0.8 s (after 16 actions) on 20 Hz robots and every 0.5 s (after 25 actions) on 50 Hz robots (Sec. IV, App. A-B).
  - Laundry folding is scored 0–4: pick from bin, flatten, fold, stack (App. A-E). Each eval uses 5 items × 2 trials, with a cap of about 5 minutes.
  - Laundry scores appear only in Fig. 13. The text says only that the full model "attains more than 50% of the maximum score across all of the tasks".
  - The paper names the crumpled starting state as "a major challenge". It also says that a model trained only on high-quality data "does not reliably recover from mistakes".
  - Source: [pi0 paper](https://arxiv.org/html/2410.24164)
- **Gemini Robotics** (arXiv 2503.20020, technical report): according to the search-result snippet, Gemini Robotics-ER could not yet fold a dress, mostly because it could not generate grasps precise enough. I did not open the PDF to confirm the section. — [Gemini Robotics report](https://arxiv.org/pdf/2503.20020)
- **pi0.6 / RECAP** (arXiv 2511.14759, preprint): includes a strict T-shirt folding criterion (collar centred and facing up). According to the search snippet, targeted RL removes specific failure modes. I did not open the PDF for numbers. — [pi*0.6](https://arxiv.org/pdf/2511.14759)
- **pi0.5 fine-tuning study** (arXiv 2608.19490, preprint "under review"): according to the search snippet, the most common laundry failure was loosening the grasp and dropping cloth outside the basket at its edge. Some rollouts also failed to release above the basket. Not opened in full. — [2608.19490](https://arxiv.org/pdf/2608.19490)
- **UniFolding** (CoRL 2023): its single unfolding-plus-folding policy (UFONet) works on the garment's *partial point cloud*. The authors chose this to reduce sensitivity to texture and shape. Training uses VR human demonstrations, then human-in-the-loop fine-tuning on a real robot. Tested on 20 shirts. The abstract gives no success numbers. — [UniFolding arXiv](https://arxiv.org/abs/2311.01267)
  - According to a search snippet of the PDF, UniFolding names "non-ideal keypoint prediction" during the heuristic folding stage, on garments with complex textures, as one main source of failure. — [UniFolding PDF](https://arxiv.org/pdf/2311.01267)
- **Reactive In-Air Clothing Manipulation** (CoRL 2025, arXiv 2509.03889): the state is a set of dense pixel-wise descriptors (ResNet34, d = 16), each mapping a pixel to a canonical shirt template. They are output as a *confidence-weighted probability heatmap* over canonical regions (shoulder, sleeve, bottom, collar). The system does not use skeleton keypoints. — [arXiv HTML](https://arxiv.org/html/2509.03889)
- **FoldBack** (arXiv 2610.10462, preprint, 7 Oct 2026): an "editable full-trajectory" policy. On 33 real garments from 6 categories it reaches 75.2% final folding success and 0.837 final-mask IoU. The strongest prior baseline reaches 45.7% and 0.689. The abstract does not state the observation representation. — [FoldBack](https://arxiv.org/abs/2610.10462)
- **Simulator-in-the-loop refinement** (arXiv 2606.24552, preprint, v2 Sep 2026):
  - Maps a single RGB image to a simulation-compatible cloth state, using pretrained features plus learnable canonical tokens trained on synthetic data.
  - Plans with prior-guided MPPI on a sparse mesh in the FLASH simulator.
  - The abstract gives no numbers.
  - According to the search snippet, the planner reduces the sim keypoint error from 42.2 cm at grasp to 0.8 ± 0.1 cm in 22–31 steps.
  - Sources: [abstract](https://arxiv.org/abs/2606.24552), [PDF](https://arxiv.org/pdf/2606.24552)
- **Earlier semantic-state work:** "Semantic State Estimation in Cloth Manipulation Tasks" (arXiv 2203.11647) frames the cloth state as discrete semantic labels. It came up in search; I did not open it. — [2203.11647](https://arxiv.org/pdf/2203.11647)

### Inferences
- Successful systems control what they can see, and they choose actions that make it visible: hanging the garment in the air, rotating it, flinging it, flattening it. They do not track buried layers. Folding scripts, or a VLA's short open-loop action chunks, then assume the hidden layers moved as intended.
  - For our SDK, this means a "hidden state needed" signal at test time can be narrow: which layer is grasped, where the canonical landmarks are, and whether the fold is aligned. A full 225-particle hidden configuration is not needed for that.
- End-to-end VLAs avoid explicit hidden-state estimation. Their reported failures are release/grasp precision and recovery from mistakes. I found no VLA paper that reports a failure category of "hidden layer was in a different place than assumed". This is absence of reporting, not evidence that such failures do not happen.
- An evaluation SDK could still add value here: it could measure, after the fact, how far the true hidden state drifted from what the policy implicitly assumed.

### Gaps
- I did not open primary sources for SpeedFolding, ClothFunnels, FlingBot, DextAIRity, Cloth-Splatting or GarmentLab policies in this session, so I cite no numbers for them.
  - From background knowledge, to verify: FlingBot optimises coverage, ClothFunnels canonicalises to a template using keypoints, and SpeedFolding uses a learned bimanual-primitive policy on images.
- I did not extract the pi0 laundry scores from Fig. 13 (they are only in the figure).
- I found no Gemini Robotics 1.5 laundry-specific results.

## Q2. Interactive / active perception for deformables (manipulate to reveal, inspect, rotate, regrasp)

### Takeaway
Interactive perception for cloth in the recent literature is mostly simple and rule-based: rotate the hanging garment and
look again, lift and check, or retry when a grasp check fails. Expected-information-gain planning with a calibrated belief
exists for rigid clutter (RSS 2025) but not yet for cloth configuration. I found no cloth POMDP that plans over a belief
about hidden cloth geometry. This is an open niche.

### Cited Findings
- **Confidence-aware in-air system** (CoRL 2025):
  - A grasp is executed only if correspondence confidence, and affordance for in-air grasps, are above thresholds. The real-image confidence threshold is 6×10⁻⁶; peak pixel confidence is about 9×10⁻⁶.
  - If no point passes, the robot rotates the garment 30° and re-evaluates. After a full rotation it grasps the lowest high-affordance point to encourage the garment to unfurl.
  - A failed grasp (empty, or excess fabric) triggers rotate-and-retry without releasing the garment.
  - Source: [arXiv HTML](https://arxiv.org/html/2509.03889)
- **SLIP** (IROS 2023): uses interactive perception with only vision and parallel-jaw grippers to singulate the top layer of a bag. It achieves 67%–81% bagging success across bags of various materials. — [SLIP arXiv](https://arxiv.org/abs/2303.16898)
- **FoldBack** (preprint 2026): grasp verification runs at pick-and-place events. When a grasp fails, the robot returns to a retryable pre-grasp pose, keeps the successful grasps, regenerates the failed segment, and avoids previously failed grasp locations. — [FoldBack](https://arxiv.org/abs/2610.10462)
- **Map-space belief prediction** (RSS 2025):
  - A POMDP whose belief is a metric-semantic grid. Calibrated Neural-Accelerated Belief Updates (CNABUs) give confidence-calibrated predictions for unseen regions.
  - Viewpoints and manipulation actions are chosen for information gain. The authors stress that calibrated uncertainty is needed so information gain can be analysed accurately.
  - Domain is rigid shelf clutter, not cloth. The abstract gives no numbers.
  - Source: [2502.20606](https://arxiv.org/abs/2502.20606)
  - According to the search snippet, a manipulation action yields no immediate observation, so at least one observation after it must be considered.
- **ActiveUMI** (arXiv 2510.01607, preprint): a data-collection framework with a head-mounted active camera. It evaluates shirt folding against a fixed top-down camera and a wrist-camera-only setup. I did not open it for numbers. — [ActiveUMI](https://arxiv.org/pdf/2510.01607)
- **"Interactive Perception for Deformable Object Manipulation"** (arXiv 2403.05177) exists. Search showed only its references, so I did not verify its content. — [2403.05177](https://arxiv.org/pdf/2403.05177)
- **Cloth POMDP (older):** a POMDP approach to robotic clothes separation (IRI-UPC) plans in belief space over discretised states, without an explicit deformable model. — [IRI paper](http://www.iri.upc.edu/files/scidoc/1365-POMDP-approach-to-robotized-clothes-separation.pdf)

### Inferences
- Our filter already produces calibrated uncertainty (adaptive conformal inference, ACI). Calibration is exactly what the RSS 2025 work says information-gain planning needs.
- A natural extension: score candidate "reveal" actions (lift a corner, small rotation, peel) by the expected drop in ensemble spread of hidden particles. I found no prior cloth work doing this (subject to Gaps).
- The cheap pattern that works in practice is "act only when confident, otherwise change the view". An SDK could test the same idea by checking whether low-confidence states are the states where policies fail.

### Gaps
- I did not find an expected-information-gain or next-best-view method for hidden *cloth configuration*; one search does not settle this.
- I did not open the paper on active camera tracking of deformables ("Dynamic Active Vision Space", cited in survey 2602.22998).

## Q3. Tactile / force sensing for layer counting: measured accuracy

### Takeaway
Tactile sensing reliably tells 0 layers from 1 layer (about 100%). It tells 2 layers less well (87%) and 3 layers poorly
(48%) with a static magnetometer skin. A 2025 optical sensor that rubs the cloth reaches 98% overall on cloth. Real
grasp success for a 2-layer target is much lower than the classifier accuracy suggests, especially on unseen cloth.

### Cited Findings
- **Tirumala et al., "Learning to Singulate Layers of Cloth using Tactile Feedback"** (arXiv 2207.11196; IROS 2022 per my recollection, not confirmed in the PDF text):
  - **Setup:** ReSkin tactile sensor, k-nearest-neighbour (kNN) classifier over classes 0/1/2/3 layers, 100-fold cross-validation.
  - **Confusion matrix (Table I), true class → prediction:**
    - 0 layers → 1.000 correct
    - 1 layer → 0.999 correct
    - 2 layers → 0.866 correct (0.100 called 3 layers, 0.030 called 0)
    - 3 layers → 0.478 correct (0.256 called 1 layer, 0.138 called 2, 0.128 called 0)
  - Balanced accuracy is 0.84 ± 0.06.
  - **1-layer grasp** (Table II, 10 trials per method), on the training gray towel:
    - Feedback-Tactile 10/10
    - Feedback-Image (ResNet-18) 8/10
    - Fixed-Open-Loop 6/10
    - Random-Tactile 6/10
    - Random-Image 5/10
  - **1-layer grasp on unseen cloth:** Feedback-Tactile 8/10 (white towel) and 7/10 (patterned), versus Feedback-Image 3/10 and 2/10.
  - **2-layer grasp** (Table III): gray towel Feedback-Tactile 7/10 vs Feedback-Image 9/10. Unseen cloth: tactile 4/10 and 1/10, image 0/10 and 0/10.
  - **Causes of 2-layer failure:** about 2/3 of the tactile method's failures are grasp failures. The gripper pushes layers apart, which creates air gaps, and the top layer presses down and closes the gap below it (Fig. 7).
  - The cloth stack height varies by up to 1.5 mm between trials. That is enough to break open-loop grasping. Cloths were 3–5 mm thick.
  - Source: [arXiv PDF](https://arxiv.org/pdf/2207.11196v1)
- **DenseTact dynamic layer detection** (IROS 2025, arXiv 2409.09849):
  - Uses DenseTact 2.0 optical tactile sensors plus an "anthropomorphic rubbing motion". Inputs are optical flow, 6-axis wrench and joint states, fed to a transformer.
  - Accuracy: 98.21% test accuracy on the number of grasped cloth layers; 81.25% on paper.
  - Data: 568 trials (368 cloth, 200 paper), open-source.
  - The abstract does not give the class range or a static-vs-rubbing comparison.
  - Sources: [arXiv](https://arxiv.org/abs/2409.09849), [project page](http://arm.stanford.edu/dynamic-cloth-detection)
- **Visuotactile grasp validation** (CoRL 2025, 2509.03889): the tactile grasp-check classifier reaches 99.7% (right arm) and 98.8% (left arm). It was trained on 350 grasps across about 20 shirts. Shear detection is used to confirm tensioning. — [arXiv HTML](https://arxiv.org/html/2509.03889)
- **RoTipBot** (IEEE T-RO 2025, per search snippet): rotatable tactile fingertips count and grasp multiple thin layers, with examples mostly of paper. I did not open it for numbers. — [search result pointed to arXiv 2406.09332](https://arxiv.org/pdf/2406.09332.pdf)

### Inferences
- Touch can resolve *how many layers are in the gripper*, which is exactly the local "wrong layer" ambiguity. It cannot see the in-plane drift of buried, carried cloth (79% of our wrong-layer error).
  - A grasp-layer count could still serve as a hard observation on the grasped patch's layer index in the EnKF, and as a test signal in the SDK.
- Static 3-layer accuracy (48%) is poor; rubbing or dynamic probing appears necessary beyond 2 layers.

### Gaps
- No tactile paper reports locating the *position* of buried layers away from the gripper.
- I did not verify the DenseTact per-class breakdown.

## Q4. Closed-loop folding with uncertainty

### Takeaway
Closed-loop behaviour in current systems means thresholded confidence plus retry/regrasp loops. One 2026 preprint uses
simulator-in-the-loop MPC from an estimated state. Calibrated confidence turns some wrong actions into "deferrals",
which measurably raises the fraction of safe decisions.

### Cited Findings
- **Effect of confidence gating** (2509.03889):
  - Combined network, forward correspondence: 62.2% correct region, and 68.9% "correct or safely low-confidence".
  - Inverse direction: 41.7% correct, 70.8% safe.
  - Table scenes: 70% correct, 80% safe over 20 trials.
  - Task results: folding 6/10 and hanging 7/10. Without affordance fine-tuning, folding drops to 3/10.
  - The paper reports no task-level ablation of confidence gating alone.
  - Source: [arXiv HTML](https://arxiv.org/html/2509.03889)
- **Inference-time retry** (FoldBack, preprint 2026): retry and regeneration take success from 45.7% (best prior baseline) to 75.2% on 33 garments, with no recovery demonstrations. — [FoldBack](https://arxiv.org/abs/2610.10462)
- **Simulator-in-the-loop MPPI** (2606.24552, preprint): the abstract claims closed-loop correction under mid-fold perturbations but gives no numbers. — [abstract](https://arxiv.org/abs/2606.24552)

### Inferences
- Gating plus retry is the dominant pattern, and it works with *cheap* confidence. Our calibrated uncertainty is a richer signal than these systems use. A testable SDK claim: "a manipulation policy that defers when the filter's hidden-particle confidence interval exceeds X fails less."

### Gaps
- I found no work that propagates a full distribution over cloth configuration into the fold planner.

## Q5. How state-estimation error translates into manipulation failure; benchmarks with partial observability

### Takeaway
No source I found gives a curve of success versus keypoint (or hidden-state) error. The evidence is failure attribution:
perception errors dominate *grasp* failures, while *fold* failures are dominated by execution and deformation. Millimetre
stack-height variation is already enough to break open-loop layer grasping.

### Cited Findings
- **Lips et al.** (ICRA 2022 workshop, arXiv 2205.06714): synthetic-data keypoints for towels give 77% grasp success and 53% fold success. — [arXiv](https://arxiv.org/abs/2205.06714)
  - According to the search snippet of the PDF (not verified in the full text): most grasp failures come from inaccurate or incomplete keypoints; grasp success falls to 48% on towels with untrained non-uniform textures; and about 80% of fold failures come from corner misalignment as corners bend during the fold motion. — [PDF](https://arxiv.org/pdf/2205.06714)
- **Grasp-validation study** (2509.03889): failure breakdown over 10 trials each:
  - Folding: 1 incorrect correspondence, 2 diagonal grasps, 1 excess layers.
  - Hanging: 3 incorrect correspondence.
  - Source: [arXiv HTML](https://arxiv.org/html/2509.03889)
- **Tirumala et al. 2022:** up to 1.5 mm stack-height variation causes open-loop failures; Fixed-Open-Loop achieves 6/10 vs closed-loop tactile 10/10. — [PDF](https://arxiv.org/pdf/2207.11196v1)
- **Error compounding:** SSFold (arXiv 2411.02608) notes, according to the search snippet, that a small error at any step can trigger re-flattening and that errors compound over steps. — [SSFold](https://arxiv.org/pdf/2411.02608)
- **Survey:** a systematic review of 41 cloth folding/unfolding studies (2019–2024) lists grasp failures and prediction errors among the common failure modes (search snippet). — [PMC review](https://pmc.ncbi.nlm.nih.gov/articles/PMC12921407/)

### Inferences
- In these sources, the precision that matters is *grasp-location* precision for visible landmarks. For layer grasps it is millimetre-scale and vertical.
- Our hidden-particle error of about 2.6 cm is in-plane and on buried cloth. Current systems do not act on that cloth directly, so the link from our error to task failure is unmeasured.
- An SDK experiment could fill this gap: replay a policy with oracle versus estimated hidden state and measure the success gap.

### Gaps
- I found no success-versus-state-error sensitivity curve for cloth.
- I found no benchmark that scores manipulation under partial observability of hidden cloth layers.
- I did not check GarmentLab for partial-observability tasks in this session.
