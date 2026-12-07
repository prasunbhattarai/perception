# Competing technical approaches to robotic cloth perception (late 2026), from the view of a cloth hidden-state estimation SDK

Researched 2026-12-07. About 18 tool calls. Numbers are as the authors report them unless marked otherwise. "Self-reported" means no independent check was found.

## 1. End-to-end VLA / imitation policies for cloth: success rates, data needs, failure modes, and whether explicit garment state helps

### Takeaway
Big end-to-end policies (pi0 / pi0.5, ALOHA Unleashed, Dyna) fold real laundry, but published success rates are modest or self-reported, and they need about 20 to 10,000+ hours of demonstrations. The main known failure modes are crumpled starts, grasp-point errors, dead loops, and unseen garment shapes. The best 2026 evidence that explicit garment state helps comes from two sources. ClothDojo's canonical-coordinate (NOCS) input raised simulated flattening success from 24.8% to 62.9%. ClothCode's mesh state estimation plus MPC raised real fold/flatten success from 56.7% to 78.9%. I found no paper that adds a tracked mesh to a VLA and shows a gain on real robots.

### Cited Findings
**pi0 (Physical Intelligence, Oct 2024)**
- Pre-training used more than 10,000 hours of robot data (903M own timesteps; open-source data is 9.1% of the mix). Task fine-tuning ranges from 5 hours for simple tasks to 100+ hours for the most complex. No laundry-specific hour count is given. — [pi0 paper, arXiv 2410.24164](https://arxiv.org/html/2410.24164)
- Out-of-the-box shirt folding is "near perfect" over 10 episodes (5 t-shirts × 2 trials). Laundry folding (3 shirts + 2 shorts, 10 trials, score out of 4): the full model gets "more than 50% of the maximum score" across tasks. Exact values are only in bar charts (Figs 7 and 13). — [arXiv 2410.24164](https://arxiv.org/html/2410.24164)
- Acknowledged failure modes: randomly crumpled starts are "a major challenge"; training only on high-quality data makes a brittle model that doesn't recover from mistakes; not all evaluated tasks work reliably. ACT and Diffusion Policy were not compared on laundry. — [arXiv 2410.24164](https://arxiv.org/html/2410.24164)
- openpi (the pi0 / pi0.5 code) is Apache-2.0 on GitHub. I did not confirm the licence terms of the weights (they may carry PaliGemma/Gemma terms). — GitHub API licence field for [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi)

**pi0.5 (2025)**
- The pi0.5 blog says it does laundry folding, but its headline success rates come from a general evaluation mix, not a laundry-specific number. (This is from a search-engine summary; I did not verify it on the page.) — [PI blog pi0.5](https://www.pi.website/blog/pi05)

**chi0 / kai0 (OpenDriveLab, arXiv 2602.09021, 2026)**
- Setup: two dual-arm ALOHA-style robots (Agilex Piper, ARX X5) with 3× RealSense D435i each. Tasks: T-shirt flatten+fold, retrieve/sort, and hanging. About 20 hours of demos per task (2,668 / 3,519 / 2,988 episodes). Training on 8×A100 (the abstract says "88", which conflicts). — [arXiv 2602.09021](https://arxiv.org/html/2602.09021v1)
- Claims "nearly 250%" higher success than pi0.5. Absolute rates are only in figures. The paper says pi0 and pi0.5 were "the only two open-source policies capable of viable performance". X-VLA, GO-1, UniVLA and OpenVLA got "negligible success rates across 30 distinct trials". — [arXiv 2602.09021](https://arxiv.org/html/2602.09021v1)
- Named failure modes: spatial misalignment (fails to find the right grasp point), "dead-loop" repeated actions, failure cascades after small perturbations, and stage confusion where visually similar states lead to the wrong behaviour. — [arXiv 2602.09021](https://arxiv.org/html/2602.09021v1)

**ClothDojo (arXiv 2611.01190, Nov 2026; simulation only, Newton SolverStyle3D cloth + MuJoCo)**
- RGB policies trained on about 4k auto-generated trajectories per task, averaged over four garment/appearance conditions with 400 rollouts each. Flatten / fold success: pi0.5 30.4% / 59.0%; GR00T 14.1% / 36.9%; Diffusion Policy (from scratch) 3.1% / 8.6%. — [arXiv 2611.01190](https://arxiv.org/html/2611.01190)
- Unseen garment shapes hurt every model more than unseen appearance does. A joint flatten-then-fold policy reached only 49.4% flatten and 20.0% fold. — [arXiv 2611.01190](https://arxiv.org/html/2611.01190)
- **Explicit state evidence:** giving the data-generation policy canonical garment coordinates (NOCS rendered as a texture) raised flattening success from 24.8% to 62.9% (seen garments 26.3→66.3%, unseen 23.3→59.5%). Folding rose only from 55.1% to 57.6%, with the gain on unseen garments (44.3→51.1%). The ablation is cumulative, so the gain is not NOCS alone. NOCS came from simulator ground truth; at deployment it would need a perception system. — [arXiv 2611.01190](https://arxiv.org/html/2611.01190)

**ClothCode (Univ. Glasgow, arXiv 2610.14200, Oct 2026)**
- Template-based garment mesh state estimation from a single RGB-D view, plus a dynamics model, used inside CEM-MPC. Real Baxter robot with one ZED 2i, 10 trials × 3 garments per category. Fold / flatten success: fabric 90 / 80%, T-shirt 80 / 80%, sweater 66.7 / 76.7%. Overall success went from 56.7% (UniClothDiff for both state and dynamics) to 78.9%. — [arXiv 2610.14200](https://arxiv.org/html/2610.14200)

**ALOHA Unleashed (Google DeepMind, Oct 2024)**
- About 26,000 real demos across 5 tasks, including shirt hanging. A search summary found no shirt-hanging success rate; I did not verify this in the paper's table. — [arXiv 2410.13126](https://arxiv.org/html/2410.13126v1), [project page](https://aloha-unleashed.github.io)

**Dyna Robotics DYNA-1 (Apr 2025; commercial)**
- Claims 99.4% napkin-folding success over 24 hours with no intervention, at 60% of human throughput. Reports of the napkin count vary from 700 to 900+. Self-reported, with no independent check found. Robots are said to be deployed in hotels and laundries. — [Robotics & Automation News](https://roboticsandautomationnews.com/2025/05/01/dyna-robotics-unveils-breakthrough-in-robust-real-world-embodied-ai/90152), [SiliconANGLE](https://siliconangle.com/2025/04/29/dyna-robotics-debuts-dyna-1-foundation-model-powering-robots)
- A later Dyna release (search summary, Sept 2026, DYNA 2.1) reportedly argues that per-episode success on isolated tasks does not show commercial viability. Not verified on a primary page. — [Sacra profile](https://sacra.com/research/dyna-robotics)

### Inferences
- The strongest buyer alternative is "collect 20+ hours of teleop and fine-tune pi0.5", which needs no state estimator. The SDK must win where those policies are weakest: crumpled/flattening starts, unseen garment shapes, recovering from dead loops, and checking each stage. ClothDojo's NOCS result points the same way: canonical correspondence helps most on flattening and unseen garments.
- The available evidence for "state helps" uses either simulator ground truth (ClothDojo) or a classical planner (ClothCode MPC). An SDK pitch to VLA users would need its own experiment: a VLA conditioned on estimated (not ground-truth) state, on real robots.
- Failure detection is a natural add-on to a policy. The named failure modes (dead loops, stage confusion, failure cascades) are state-level events that a tracker with calibrated uncertainty could flag.

### Gaps
- Exact pi0 / pi0.5 / chi0 laundry percentages are in figures I could not read as text.
- I did not verify the pi0.5 weights licence (possible Gemma terms) or ALOHA Unleashed's shirt-hanging number.
- Gemini Robotics (DeepMind 2025–26) folding numbers were not checked.
- FoldBack ([arXiv 2610.10462](https://arxiv.org/pdf/2610.10462)) and FoldNet++ ([arXiv 2609.12433](https://arxiv.org/pdf/2609.12433)) appeared in search but were not read.

## 2. Academic state of the art in garment tracking / reconstruction under occlusion

### Takeaway
On VR-Folding, the best published numbers I found are from the EPFL guided deformation-prior method (2024). On Shirt folding it gets A5 97.9%, mean correspondence distance 2.36 cm, Chamfer 0.77 cm, against GarmentTracking's 85.8% / 3.88 cm. In 2026, ClothCode (template + masked generative transformer) reaches 1.2 cm mean vertex error on simulated T-shirts against UniClothDiff's 1.97 cm. None of the methods found reports calibrated per-point uncertainty, and most repos have no clear commercial licence.

### Cited Findings
- **GarmentTracking / VR-Folding (CVPR 2023, background):** category-level garment pose tracking from point-cloud sequences, 15 FPS on an RTX 3090, 5× faster than the baseline. — [arXiv 2303.13913](https://arxiv.org/html/2303.13913v2)
- **Guided deformation prior (EPFL, arXiv 2405.10934, 2024).** VR-Folding Table 1 results:

  | Method | Shirt folding A3 / A5, D_cr / D_cf (cm) | Shirt flattening A5 / A10, D_cr (cm) |
  |---|---|---|
  | This method | 84.7% / 97.9%, 2.36 / 0.77 | 78.8% / 95.2%, 4.19 |
  | GarmentTracking (GT init) | 29.8% / 85.8%, 3.88 / 1.16 | 30.7% / 83.4%, 8.63 |
  | GarmentNets | 0.8% / 21.5%, 6.40 / 1.58 | — |

  Pants folding A5 is 97.9% against 94.0%. Skirt is the weakest category (folding A5 76.5%; flattening A10 33.1%). The text cites 78.0% against 24.5% for Shirt flattening A5, which conflicts with the table. VR-Folding's category names are Shirt / Pants / Top / Skirt. The code is said to be at github.com/liren2515/GarmentFolding, but the GitHub API returned "Not Found" (the repo may have moved or been removed). — [arXiv 2405.10934v2](https://arxiv.org/html/2405.10934v2)
- **UniClothDiff (arXiv 2503.11999, 2025):** a diffusion perception model that estimates the cloth mesh from multi-view RGB-D. It beats GarmentNets and TRTM on state estimation (search summary). — [arXiv 2503.11999](https://arxiv.org/pdf/2503.11999)
- **ClothCode (arXiv 2610.14200, Oct 2026):** mean vertex displacement error (MDE, in-distribution sim) on T-shirt is 1.211 cm, against UniClothDiff 1.973, GarmentNets 2.868 and MEDOR 2.998. Sweater is 1.452 against 1.665. On average it improves MDE, EMD and Chamfer by 26.6%, 36.8% and 29.2% over UniClothDiff. It needs a known template mesh (about 6k vertices). Training data is 134,400 simulated trajectories from Isaac Sim. Real-world use goes through OWLv2 + SAM2 segmentation and ICP. Dynamics take 16.7 ms per window; state-estimation runtime is not reported. **No calibrated uncertainty**: softmax confidence is used only for re-masking. Code and data are on an anonymous page with no licence stated. It does not compare against GarmentTracking. — [arXiv 2610.14200](https://arxiv.org/html/2610.14200)
- **Cloth-Splatting (KTH, CoRL 2024):** mesh + Gaussian splatting state estimation with an action-conditioned dynamics prior. The authors claim it is 57% more accurate and about 85% faster than the best baseline, mainly in simulation, and list real-time performance and robust initialisation as future work. The repo licence shows as NOASSERTION (a custom or unrecognised licence; not checked). — [arXiv 2501.01715](https://arxiv.org/html/2501.01715v1), [GitHub kth-rpl/cloth-splatting](https://github.com/kth-rpl/cloth-splatting)
- **MD-Splatting / DeformGS (2023–24, background):** 3.3–3.4 mm median tracking error on 1–1.5 m cloth in simulation, but they need dense multi-camera capture (about 50 cameras, according to a later paper). — [arXiv 2312.00583](https://arxiv.org/html/2312.00583v2)
- **GarmentNets (2021, background):** used as the base in a 2026 dressing paper ([arXiv 2607.10999](https://arxiv.org/pdf/2607.10999)). The real-stanford/garmentnets repo has no licence on GitHub. — GitHub API for [real-stanford/garmentnets](https://github.com/real-stanford/garmentnets)

### Inferences
- Accuracy alone is not a moat. The 2024 EPFL method's VR-Folding Shirt numbers (2.36 cm D_cr folding) are likely competitive with or better than a typical EnKF tracker's error on visible + hidden points. The SDK team should compare on identical metrics (A3/A5, D_cr, D_cf) before claiming state of the art.
- The open slot is **calibrated per-point uncertainty + online filtering + gripper-conditioned prediction + a licence-clean product**. None of the found methods offers calibrated uncertainty, and the best academic code is unlicensed or missing.

### Gaps
- I found no 2025–26 paper reporting better VR-Folding numbers than 2405.10934, but my search was not exhaustive. UniGarment and ClothesNet were not checked.
- Diffusion-based reconstruction papers other than UniClothDiff and ClothCode were not covered.
- Real-world (non-simulated) hidden-point accuracy is rarely reported anywhere.

## 3. Commercial perception products / foundation trackers and their licences

### Takeaway
General-purpose trackers and segmenters can be used commercially if chosen carefully. TAPNext / TAPNext++ (code and checkpoints) and SAM2 are Apache-2.0. CoTracker is CC-BY-NC 4.0, so it is non-commercial. SAM3 uses Meta's custom "SAM License". None of these estimate hidden cloth geometry. They track visible points (TAP models do re-detect after occlusion) or segment masks.

### Cited Findings
- google-deepmind/tapnet: code is Apache-2.0. "All pre-trained model checkpoints released in this repository and linked from this README... are also licensed under Apache 2.0", naming TAP-Net, TAPIR, BootsTAPIR, TAPNext, TAPNext++ and TRAJAN. TAP-Vid annotations and RoboTAP videos are CC-BY 4.0. DAVIS and Kinetics source videos keep their own licences, and TAPVid-3D has a separate licence. TAPNext++ (256 and 512 resolution) is the newest tracker, with occlusion and re-detection support. — [github.com/google-deepmind/tapnet](https://github.com/google-deepmind/tapnet)
- CoTracker (facebookresearch/co-tracker) is under the LICENSE.md "Attribution-NonCommercial 4.0 International", so it is **not usable commercially** without a separate agreement. — [co-tracker LICENSE.md](https://github.com/facebookresearch/co-tracker/blob/main/LICENSE.md)
- SAM2 is Apache-2.0 (GitHub licence field). SAM3 uses the custom "SAM License" (last updated 19 Nov 2025). It grants a non-exclusive, worldwide, royalty-free licence to use, reproduce, distribute and modify, subject to its terms (including trade-control clauses). I did not read the full restrictions. — [sam2](https://github.com/facebookresearch/sam2), [sam3 LICENSE](https://github.com/facebookresearch/sam3/blob/main/LICENSE)
- Diffusion Policy code is MIT. — [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy)

### Inferences
- A commercial SDK can use TAPNext++ and SAM2 as front-end components. CoTracker would need to be replaced or licensed.
- The commercial competitors are the generalist robot-policy companies (Physical Intelligence, Dyna, DeepMind), not perception vendors. I found no vendor selling garment hidden-state estimation.

### Gaps
- Industrial vision vendors (e.g. Photoneo, Zivid, Mech-Mind, Cognex) and any deformable-object offerings were not searched.
- Laundry automation firms (e.g. Weave, Jenson, Inwatec) were not covered.

## 4. Is uncertainty-aware / calibrated state estimation valued (safety, failure detection)?

### Takeaway
Academic activity is strong: 2025–26 work on runtime failure detection for imitation/VLA policies uses conformal calibration (FIPER at NeurIPS 2025, FAIL-Detect, SAFE). This shows the community values calibrated uncertainty to catch failures, but it works at the policy/action level, not the garment-state level. Industry's public messaging has moved towards whole-workflow reliability (Dyna). I found no direct evidence of buyers paying for calibrated state uncertainty.

### Cited Findings
- FIPER (NeurIPS 2025): predicts failures from out-of-distribution embeddings plus action-chunk uncertainty, with thresholds conformally calibrated on a small set of successful rollouts. — [NeurIPS 2025 paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/0b7cb3b8cc44e652761245537027db44-Paper-Conference.pdf)
- FAIL-Detect: learns failure signals without failure data and uses conformal prediction for a time-varying threshold with false-positive guarantees. — [arXiv 2503.08558](https://arxiv.org/html/2503.08558v1)
- SAFE: a multitask failure detector for VLAs using functional conformal prediction. — [arXiv 2506.09937](https://arxiv.org/pdf/2506.09937v1.pdf)
- A world-model monitor uses VAE uncertainty as a non-conformity score, tested on bimanual cable manipulation (a deformable object). — [arXiv 2603.06987](https://arxiv.org/pdf/2603.06987)
- Coherent Moment Propagation (2026) adds epistemic uncertainty to pre-trained robot policies, following FIPER's protocol with 20 calibration rollouts per task. — [arXiv 2611.26855](https://arxiv.org/pdf/2611.26855)
- Dyna (Sept 2026, search summary, not verified on the primary page) says per-episode success rates don't show commercial viability, which emphasises long-run reliability. — [Sacra](https://sacra.com/research/dyna-robotics)

### Inferences
- The best pitch for calibrated per-point uncertainty is as a failure/stage detector and monitor for any policy, VLA included. It fits the conformal failure-detection trend but adds interpretable geometry (e.g. "sleeve location uncertain >5 cm, re-grasp").
- The evidence that industry values this is indirect: academic momentum plus vendors stressing reliability. It should be validated in customer interviews.

### Gaps
- No safety standard was found that requires deformable-object state uncertainty (ISO 10218 / ISO/TS 15066 were not checked).
- No industry survey on willingness to pay for uncertainty was found.

## 5. Licence status: TAPNext/TAPNext++, VR-Folding, NVIDIA Newton / Warp

### Takeaway
TAPNext / TAPNext++ checkpoints, Newton and Warp are all Apache-2.0, so commercial use is fine with attribution and a NOTICE file. The VR-Folding dataset is tagged MIT on Hugging Face. The GarmentTracking code repo has **no licence file**, which by default means all rights are reserved. The upstream garment meshes may carry their own terms.

### Cited Findings
- TAPNext / TAPNext++ / BootsTAPIR / TAPIR checkpoints and code: Apache-2.0 (explicit README statement). — [tapnet README](https://github.com/google-deepmind/tapnet)
- VR-Folding dataset: the Hugging Face card metadata says `license: mit` (robotflow/vr-folding, last modified 2023-06-21). The card points to cloning `robotflow/garment-tracking`, a second HF repo whose licence I did not check. — [HF API robotflow/vr-folding](https://huggingface.co/api/datasets/robotflow/vr-folding), [dataset page](https://huggingface.co/datasets/robotflow/vr-folding)
- GarmentTracking code (xiaoxiaoxh/GarmentTracking, branch master): the GitHub API reports no licence, and the LICENSE paths return 404. — [GitHub repo](https://github.com/xiaoxiaoxh/GarmentTracking)
- Newton: Apache-2.0 code, CC-BY-4.0 docs. A Linux Foundation project started by Disney Research, Google DeepMind and NVIDIA, built on Warp. It includes cloth examples, and ClothDojo uses its SolverStyle3D cloth solver. — [newton-physics/newton](https://github.com/newton-physics/newton), [ClothDojo](https://arxiv.org/html/2611.01190)
- NVIDIA Warp: Apache-2.0 (GitHub licence field). — [NVIDIA/warp](https://github.com/NVIDIA/warp)

### Inferences
- The SDK can ship TAPNext++ weights and build on Newton/Warp commercially, keeping Apache NOTICE obligations.
- A model trained on VR-Folding looks commercially OK under MIT, with one caveat: the garment meshes in VR-Folding are believed to come from CLOTH3D, whose licence may be research-only. This is unverified; neither the HF card nor the GarmentTracking README mentions CLOTH3D. Get legal review before selling a model trained on this data.
- Do not copy GarmentTracking code into the product.

### Gaps
- I did not verify the licence of the second HF repo (`robotflow/garment-tracking`) or whether VR-Folding's meshes come from CLOTH3D, or under what terms.
- Third-party licences bundled inside Newton (`newton/licenses`) were not reviewed.
