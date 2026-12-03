# Cross-domain deformable tracking under occlusion: techniques that might carry over to hidden folded cloth

Scope: surgical / liver registration from partial surfaces, non-rigid SLAM and endoscopic reconstruction, probabilistic human mesh recovery (HMR) under occlusion, amodal tracking, and cloth-perception psychophysics. Researched 3 Dec 2026 with about 20 tool calls. Primary sources were opened where a number is given. The paper behind every number is named, and status is marked as PR (peer-reviewed) or PP (preprint).

Reference facts from our project (00_project_brief.md):
- Hidden error is about 0.62–0.67 spacings (about 2.6 cm).
- Hidden cloth is carried 2.6–5.5 spacings while hidden.
- 79% of the "wrong layer" error is in-plane drift.
- 78% of hidden particle-frames have no visible member of their rigid patch.
- Only 19% of hidden points ever reappear.
- A multi-model ensemble gave −7.7%.
- A real tracker adds +20% to +75% error.

## 1. How do surgical systems estimate tissue that is out of view or under instruments, and how accurate are they for hidden points?

### Takeaway
The best liver systems do not move hidden points by interpolating the visible surface. They fit a physics (FEM) model whose few unknowns are the forces or boundary conditions on the unseen back surface, using about 20 control points. On a common benchmark with only 20–44% of the surface visible, this gives a mean error at subsurface targets of about 3.1 mm. The deformation itself was 11.9 ± 3.7 mm (the largest target displacement once rigid motion is removed). But optimal rigid alignment alone already gets 3.8 mm. Adding more visible surface beyond about 20% did not help. Averaging two different models' displacement fields helped.

### Cited Findings

**Image-to-Physical Liver Registration Sparse Data Challenge** (Heiselman, Collins, Ringel, Kingham, Jarnagin, Miga; J. Medical Imaging 11(1):015001, 2024, PR) — [PMC10773576](https://pmc.ncbi.nlm.nih.gov/articles/PMC10773576/), [DOI](https://doi.org/10.1117/1.jmi.11.1.015001)

Setup (Sec. 2.1):
- Silicone liver phantom with 159 implanted bead targets. The targets are subsurface, so every reported error is a "hidden point" error.
- Deformation was made by placing laparotomy pads under the posterior (back) face. There were 4 deformed states.
- 112 scenarios: 28 sparse-surface patterns × 4 states. 84 of them had 2 mm sinusoidal noise added.
- Surface coverage was 20–44%, mean 31.7 ± 6.4%.

Deformation size (Sec. 5): largest target displacement after removing rigid motion was 11.9 ± 3.7 mm (max 15.5 mm).

Target registration error (TRE) by method, all 112 scenarios, mean ± SD (median), in mm (Table 2):

| Method | Type | TRE (mm) |
|---|---|---|
| Optimal point-based rigid (uses the true targets; an oracle) | Rigid | 3.77 ± 2.40 (3.16) |
| Manually initialised ICP | Rigid | 5.53 ± 3.43 |
| Salient-feature weighted ICP | Rigid | 7.73 ± 4.48 |
| Pfeiffer V2S-Net | Deep learning | 7.55 ± 5.28 (6.37) |
| Jia | Deep learning | 4.29 ± 3.27 |
| Heiselman, linearised iterative boundary reconstruction | FEM | 3.08 ± 1.80 (2.72) |
| Mestdagh, adjoint boundary reconstruction | FEM | 3.31 ± 1.86 |
| Ringel, regularised Kelvinlet | Biomechanical | 4.61 ± 2.48 |

- Only Heiselman's method beat the optimal rigid oracle significantly (p = 0.048). Mestdagh's did not (p = 0.81) (Sec. 4.1).

How the best methods are parameterised (appendix Sec. 7.6–7.8):
- Heiselman reconstructs boundary conditions with 20 control points on the posterior (unseen) surface. The anterior surface, which is stress-free, gets no reconstructive degrees of freedom. Rigid and non-rigid parameters are optimised jointly.
- Mestdagh uses force-based reconstruction on the posterior surface, with a small patch near the portal vein fixed.
- Ringel uses 160 control points over the whole surface and assumes an infinite elastic medium.

Other results from the same paper:
- **Coverage did not matter.** TRE did not differ significantly with coverage (p = 0.88). Errors plateaued beyond about 20% extent (Sec. 4.2, Fig. 5).
- **Noise hurts the physics methods most** (Table 3):
  - Heiselman: 2.50 → 3.34 mm with 2 mm noise (p < 0.001).
  - Mestdagh: 2.56 → 3.56 mm.
  - Ringel: 4.02 → 4.80 mm.
  - Rigid and deep-learning methods were not significantly affected (p > 0.14).
- **Averaging two models helps.** Methods were weakly correlated with each other. Averaging the Heiselman and Mestdagh displacement fields cut TRE to 2.93 ± 0.75 mm (p < 0.001) (Sec. 4.7, Fig. 10).
- **Errors are worst at the edges.** Peripheral liver segments (S2, S6, S7) had the highest TRE. Heiselman's S6 was 4.19 mm vs about 2.5 mm centrally (Table 2, Sec. 4.3).
- The authors conclude that biomechanical models with task-specific boundary-condition insight perform best ([abstract](https://pubmed.ncbi.nlm.nih.gov/38196401/)).

**V2S-Net** (Pfeiffer et al., MICCAI 2020, PR; [arXiv 2005.14695](https://ar5iv.labs.arxiv.org/html/2005.14695))

Training data (Sec. 2.1):
- A CNN is trained purely on about 80k FEM simulations of random organ-like shapes, expanded to about 460k with flips.
- Each simulation has up to 3 random forces of at most 1.5 N, zero-displacement boundary conditions on random surface areas, and neo-Hookean material with E = 2–5 kPa.
- Samples with less than 10% visible surface were rejected.

Results:
- Validation mean error converged to about 6 mm (Sec. 2.2).
- In vivo breathing test, measured at vessel bifurcations (Table 1):
  - Patient 1: mean displacement 21.4 mm, mean error 5.7 mm.
  - Patient 2: mean displacement 28.3 mm, mean error 4.8 mm.
- The authors say errors above 1 cm occur mostly when very little surface is visible or the visible patch has no distinct features. Hidden-side ambiguity and dependence on the prior rigid alignment are stated limitations (Sec. 3.1, Fig. 3–4).
- No error split between hidden and visible points is reported.

In the common challenge above, V2S-Net was among the worst (7.55 mm). It was the method most sensitive to the initial pose (p < 10⁻⁵, Sec. 4.5) ([PMC10773576](https://pmc.ncbi.nlm.nih.gov/articles/PMC10773576/)).

**Recent follow-up:** PIVOTS (arXiv 2507.20337, 2025, PP) is a point-cloud network with "deformation-aware cross attention", trained on biomechanical simulations. The abstract page gives no TRE numbers. A search snippet lists V2S-Net at 6.25–9.03 in its table, but the column was not verified ([arXiv](https://arxiv.org/abs/2507.20337)).

**Kalman-type filters are prior art in soft-tissue modelling:**
- FEM plus Kalman filtering for real-time soft-tissue deformation from local displacement measurements ([IEEE Access 2020](https://doaj.org/article/40446c3689954cb7bd28e62a89cfe49d); [PMC6004955](https://pmc.ncbi.nlm.nih.gov/articles/PMC6004955)).
- An extended Kalman filter with nonlinear FEM ([PolyU](https://ira.lib.polyu.edu.hk/bitstream/10397/103777/1/Gu_Extended_Kalman_Filter.pdf)).
- Unscented Kalman filter (UKF) data assimilation for augmented liver surgery, where boundary conditions are named as a source of uncertainty ([IJCARS 2020, 10.1007/s11548-020-02188-x](https://dx.doi.org/10.1007/s11548-020-02188-x)). The full text was paywalled, so I only have search-level detail.
- I found no ensemble Kalman filter applied to tissue.

### Inferences

**1. Estimate the hidden cause, not the hidden points (mapping to our system).**
- What surgery does: the liver winners estimate a low-dimensional hidden cause (support forces on the unseen face), then let physics propagate it to unseen points.
- Cloth analogue: hidden carried cloth moves because it is pinned, by friction or by being in the gripper, to whatever carries it. That carrier is the gripper, or the layer directly above it, which is usually visible or known.
- Concrete transfer: add a few "attachment" parameters per hidden patch to the EnKF state, for example "attached to carrier k" plus a slip vector, and estimate them as parameters (state augmentation), instead of letting each hidden particle drift on its own.
- Why this suits our measured facts: 78% of hidden particles have no visible member of their own rigid patch, so propagating rigidity from visible members of the same patch cannot work. That is consistent with Kabsch/ARAP having failed. A carrier is a different object (the visible cloth above, or the hand), so it does not need a visible member of the same patch.
- Overlap with existing work: this is close to the non-crossing / layer-side memory idea that passed the go-check. The surgical evidence suggests parameterising the hidden motion by a few support variables rather than adding it as a constraint.

**2. How big is the hidden-point gain over rigid motion in each field?**
- Liver: the best deformable method beats the rigid oracle by only about 18% (3.08 vs 3.77 mm).
- Interpretation: most of the hidden-target accuracy comes from getting the rigid or low-dimensional motion right. That matches our ">90% locally rigid" finding.
- Size comparison:
  - Liver: residual is about 26% of the largest displacement once rigid motion is removed (3.08 / 11.9).
  - Ours: 0.62–0.67 spacing error against 2.6–5.5 spacings of carried motion, about 12–25%.
- So our hidden accuracy relative to the motion is already in the same range as the best surgical systems. Large further gains from physics refinement alone should not be expected.

**3. Coverage plateaus above about 20%.** This parallels our "only 4% have a visible patch member" fact. Once some surface is seen, the prior (boundary conditions or motion model) dominates. That agrees with our finding that the forecast is the bottleneck.

**4. Physics inverse methods amplify noise.** The physics methods' error rose 25–39% (Heiselman +34%) under 2 mm noise, while learned methods were unaffected. This mirrors our real-tracker penalty (+20–75%). It supports keeping and strengthening the sceptical gate, and suggests mixing learned and physics forecasts, which the challenge shows are weakly correlated.

**5. Averaging different models helps in both fields.** Averaging two weakly correlated methods improved both the mean and the spread (SD 1.80 → 0.75 mm). This is independent evidence for our multi-model ensemble (−7.7%). Diversity of model type, physics vs learned, may matter more than more members of the same model.

**6. A warning against sim-only training.** V2S-Net, trained on random synthetic physics, transfers but underperforms task-specific physics and is pose-sensitive. This is consistent with our failed "sim pretraining".

### Gaps
- No liver paper found reports surface-vs-subsurface error separately on the same case. In the challenge all targets are subsurface. Exact visible/hidden ratios are therefore not available.
- The IJCARS 2020 UKF liver paper was paywalled. Its exact estimated variables and errors were not verified.
- PIVOTS (2025) numbers were not verified from the full text.
- Suwelack and Haouchine were not opened (tool budget).

## 2. Is there a principled treatment of "the hidden part moves with something we cannot see" (sliding interfaces)?

### Takeaway
Yes, in two forms:
- **Boundary-condition reconstruction:** the unknown support or contact on the unseen side is estimated as an explicit low-dimensional variable (the liver work above).
- **Sliding-motion registration:** the motion field may jump across an organ interface. The method alternates between a discrete segmentation of the sliding boundary and a smooth per-region deformation.

Both map directly onto cloth layers sliding over each other.

### Cited Findings
- **Liver boundary conditions:** the best liver methods put all non-rigid degrees of freedom on the posterior support surface (20 control points) and none on the free anterior surface (Heiselman, Sec. 7.6) ([PMC10773576](https://pmc.ncbi.nlm.nih.gov/articles/PMC10773576/)).
- **Getting boundary conditions wrong is the known weak point:**
  - Yang, Simon, Merrell, Linte (arXiv 2403.09964, 2024, PP) propose a boundary-constraint-free model to avoid specifying zero-displacement boundary conditions and force locations ([arXiv](https://arxiv.org/pdf/2403.09964v1)).
  - Other work automatically identifies and parameterises liver FEM boundary conditions instead of using a ligament atlas ([Springer](https://link.springer.com/doi/10.1007/978-3-319-46726-9_9)). Only the search snippet was seen.
- **Sliding-motion registration** (Pace et al., MIT): a piecewise-diffeomorphic deformation allows sliding at organ boundaries. Optimisation alternates between a discrete segmentation of the sliding boundary and continuous deformation ([PDF](https://people.csail.mit.edu/dfpace/assets/publications/slidingRegistration.pdf)). This was taken from the search summary; the PDF was not opened.
- Liver sliding during breathing violates the usual smoothness assumption in non-rigid registration (search-level source, same query).

### Inferences
**Mapping: layers as sliding interfaces.**
- In a fold, each layer is a region with its own smooth, mostly rigid motion, with a motion discontinuity at the layer contact. The graph-localised EnKF and the learned forecast smooth across neighbours in the cloth graph. But the graph does not cross layers, so the main problem is that a hidden layer is not tied to the layer that carries it. The sliding-registration view therefore suggests:
  - a discrete latent per hidden patch: which carrier is it "stuck" to (upper layer A, gripper, table), or is it sliding;
  - a continuous low-dimensional motion per carrier;
  - an EM / alternating estimation of the two.
- Fit to our facts:
  - in-plane drift is 79% of the error, which is exactly the "which carrier" error;
  - the cloth is slack, so tethers are weak, which is why a contact or carrier assignment beats distance constraints.
- Novelty: I found no cloth work using this sliding-boundary formulation. That was not exhaustively checked; a prior-art search on "layered cloth" / "multi-layer garment tracking" is needed.

**Why it might fail:**
- The carrier of a hidden bottom layer may itself be hidden (the middle layer of a triple stack).
- Friction in VR-Folding's simulator may let layers slip, making "stuck" wrong.
- Both can be checked cheaply on ground truth. Measure what fraction of hidden particle-frames move rigidly with (a) the nearest overlying visible cloth and (b) the gripper, within a tolerance of 0.3 spacings. This is a go-check analogous to the 4% / 78% analysis.

### Gaps
- I did not find a surgical paper that reports hidden-target error with versus without explicit sliding interfaces on the same data. Quantitative benefit of sliding modelling is not established here.

## 3. What does human mesh recovery do for occluded parts (multi-hypothesis, diffusion priors), and how calibrated is it?

### Takeaway
Probabilistic HMR methods (ProHMR, HuManiFlow, diffusion-based ScoreHMR) use a learned pose prior plus observation guidance. They do predict much larger spread for invisible joints: about 2.7–3.2× in HuManiFlow. "Best of 100 samples" is about 25–30% better than the single estimate. But none of the opened papers reports calibration (coverage or reliability). ScoreHMR returns a single deterministic estimate.

In amodal vision tracking, heavily occluded objects remain "far from good". Fine-tuning on amodal labels gives only a few percent.

### Cited Findings

**ScoreHMR** (Stathopoulos, Han, Metaxas; CVPR 2024, PR) — [arXiv HTML](https://arxiv.org/html/2403.09623v1), [CVF](https://openaccess.thecvf.com/content/CVPR2024/papers/Stathopoulos_Score-Guided_Diffusion_for_3D_Human_Recovery_CVPR_2024_paper.pdf)

Method:
- A diffusion model over pose, conditioned on image features.
- At test time it does DDIM inversion of the regressor's estimate, then guided DDIM sampling. The gradient of an observation loss (keypoint reprojection weighted by detection confidence) acts as guidance. No retraining is needed per task.

Results (PA-MPJPE in mm):
- Fitting (Table 2):
  - 3DPW: HMR 2.0 54.3 → ScoreHMR-b 51.1, vs 55.1 for classical fitting.
  - EMDB: 78.7 → 76.6.
- Video (Table 4):
  - acceleration error on 3DPW 17.3 → 10.7–11.1 mm/s²;
  - on EMDB 23.7 → 11.9.
- Multi-view, H36M (Table 3): MPJPE 52.8 → 44.7.

Occlusion and calibration:
- Occluded joints are handled only implicitly, through confidence weighting.
- No occlusion-specific numbers, no multi-hypothesis evaluation, no calibration analysis.
- Stated failure mode: wrong keypoint detections.

**HuManiFlow** (Sengupta, Budvytis, Cipolla; CVPR 2023, PR) — [ar5iv 2305.06968](https://ar5iv.labs.arxiv.org/html/2305.06968)

A normalising-flow distribution over SMPL pose.

| Metric | 3DPW | 3DPW, 50% cropped |
|---|---|---|
| 3D keypoint sample spread, visible / invisible joints (mm) | 42.8 / 116.0 | 40.0 / 128.5 |
| MPJPE-PA, point estimate → best of 100 samples (mm) | 53.4 → 39.9 | 78.2 → 54.9 |

- Spread numbers are from Tables 1/2/5/8; the 70% crop is in Tables 8/9.
- Sample 2-D keypoint error is slightly worse than the point estimate (6.2 vs 5.1 px).
- No calibration error, coverage or reliability diagram is reported.

**ProHMR** (Kolotouros et al., ICCV 2021, PR) is the conditional normalising-flow baseline ([arXiv 2108.11944](https://arxiv.org/pdf/2108.11944)). The ScoreHMR authors note ProHMR-fitting struggles when image evidence is ambiguous, for example under occlusion; this was not quantified ([arXiv](https://arxiv.org/html/2403.09623v1)). Newer probabilistic HMR work exists but was not opened: CQF-HMR (arXiv 2609.00995, 2026, PP) ([arXiv](https://arxiv.org/pdf/2609.00995)) and ADHMR (arXiv 2505.10250) ([arXiv](https://arxiv.org/html/2505.10250v2)).

**TAO-Amodal** (Hsieh et al., arXiv 2312.12433, latest v3 Apr 2024) — [arXiv](https://arxiv.org/html/2312.12433v3)
- Status: the search did not confirm a peer-reviewed venue; treat as PP unless verified.
- Size: 332k amodal boxes, 2,907 videos, 833 categories (one version says 880).
- Fine-tuning trackers on amodal labels improved detection and tracking of occluded objects by only 3.3% and 1.6% (v3).
- The authors state performance is "far from good" in heavy occlusion.

### Inferences
**Diffusion prior with observation guidance (mapping to our system).**
- What it would look like:
  - Train a diffusion or flow model over full cloth configurations (225 particles), conditioned on gripper path and recent history.
  - At each step, draw ensemble members by guided sampling, with tracked visible points and depth as the guidance loss. This would replace or seed the EnKF forecast.
  - The appeal: it can represent multimodal hidden states, such as which layer a patch went with. The EnKF's Gaussian update cannot represent those.
- Why it may not help much:
  - Our measured bottleneck is the forecast. A diffusion prior is still a learned forecast trained on the same 742 garments. Without new information about the carrier it can only spread mass across modes.
  - HuManiFlow shows best-of-N is much better than the point estimate, but you cannot pick the best sample without observations. Only 19% of our hidden points ever reappear.
- So the realistic gain is better-shaped uncertainty, not lower median error. It would most likely improve the calibrated-uncertainty half of the SDK goal.

**Calibration.** HMR does not demonstrate calibrated occlusion uncertainty. Our online adaptive conformal calibration from reappearing points is, as far as these sources show, ahead of HMR practice. It is not novel in general, since conformal methods exist elsewhere.

**Lesson from amodal tracking.** Purely appearance-learned amodal completion stays weak under long full occlusion. This supports keeping explicit state, physics, carrier reasoning and memory rather than hoping a bigger perception model fills hidden layers.

### Gaps
- No probabilistic HMR paper among those opened reports coverage or calibration of predicted distributions for occluded joints.
- Diffusion-HMR multi-hypothesis papers with occlusion-specific metrics were not opened: for example 3DPW-OC / 3DPW-PC results from occlusion-robust methods such as DIMR, mentioned in a search snippet only.
- TAO-Amodal's venue is unconfirmed.

## 4. Are there transferable "deformation graph with uncertainty", "population deformation prior", or "shape model + Kalman" approaches with demonstrated benefit under heavy occlusion? (Also non-rigid SLAM, endoscopic reconstruction, datasets, perception)

### Takeaway
I found no approach in these fields that demonstrates a real benefit for long-duration, fully occluded, carried tissue.
- Non-rigid SLAM and endoscopic Gaussian splatting reconstruct what is seen. Occluded tissue is either held, regularised elastically, or filled in from other frames. Those are the same strategies we have already ruled out (hold-last, tethers/ARAP, smoothing).
- Population priors trained on random simulations (V2S-Net) transfer but are beaten by task-specific physics with the right boundary conditions.
- The most transferable non-algorithmic idea is surgical STIR-style ground truth: markers that are invisible to the tracker but visible in another spectrum. That is a route to a real hidden-layer dataset.

### Cited Findings
- **NR-SLAM** (Gómez Rodríguez, Montiel, Tardós; IEEE T-RO 2024, PR):
  - a dynamic deformation graph with a visco-elastic deformation model;
  - sliding-window deformable bundle adjustment;
  - millimetre reconstruction accuracy on medical datasets.
  - Source: [arXiv 2308.04036](https://arxiv.org/pdf/2308.04036). Taken from the abstract and secondary summaries; the tables were not opened.
- **DefSLAM**: monocular deforming-scene SLAM tested on Hamlyn endoscopy ([arXiv 1908.08918](https://arxiv.org/pdf/1908.08918)).
- **Endoscopic Gaussian splatting.** All of these handle tools by masking. The ideas are filling in from other frames or adding regularisation; there is no dynamic model for occluded tissue.
  - EndoGaussian takes per-frame tool-occlusion masks ([arXiv 2401.12561](https://arxiv.org/pdf/2401.12561v1)).
  - EndoGS uses spatio-temporal weight masks and admits failure under "dramatic non-topological deformable tissue changes" ([arXiv 2401.11535](https://arxiv.org/html/2401.11535v3)).
  - SurgicalGaussian argues that tissue hidden in one frame is visible in others ([arXiv 2407.05023](https://arxiv.org/html/2407.05023v1)).
  - A JHU paper says existing methods "still struggle with artifact-free tool occlusions" and adds regularisation in occluded regions ([arXiv 2503.04079](https://arxiv.org/html/2503.04079v1)).
- **STIR** (Schmidt et al., arXiv 2309.16782):
  - Tissue points are labelled with infrared-fluorescent ICG tattoos that are invisible in visible-light video.
  - IR frames are captured at the start and end of each clip, and trackers run on the visible video are scored on the IR endpoints.
  - Hundreds of in-vivo and ex-vivo stereo clips ([ar5iv](https://ar5iv.labs.arxiv.org/html/2309.16782)).
  - The 2024 STIR Challenge used 60 sequences with about 8 points each, scoring end-point error in 2D or 3D ([arXiv 2503.24306](https://arxiv.org/html/2503.24306v1)).
  - A 2025 edition added an efficiency track ([arXiv 2607.12939](https://arxiv.org/pdf/2607.12939)).
  - Limitation: labels are not dense in time ([arXiv 2503.24306](https://arxiv.org/html/2503.24306v1)).
- **Kalman plus physics in tissue:** EKF/UKF + FEM exists (see Q1 citations). No ensemble Kalman filter found.
- **Cloth psychophysics:**
  - Xiao, Bi, Jia, Wei, Adelson (J. Vision 16(3):34, 2016, PR): humans use folding and colour cues when matching how fabrics look to how they feel ([PDF](https://persci.mit.edu/pub_pdfs/can-you-see-what-you-feel.pdf)).
  - Bi, Jin, Nienborg, Xiao (J. Vision, PR): multi-frame motion matters for judging bending stiffness of animated cloth ([search-level](https://independent.academia.edu/WenyanBi)).
  - No psychophysics work found on how humans estimate the configuration of hidden folded layers.

### Inferences
**Deformation graphs and non-rigid SLAM: a negative transfer.**
- Unobserved nodes in DynamicFusion-style or NR-SLAM graphs are driven by elastic or ARAP regularisation towards observed neighbours. That is equivalent to our failed tether/ARAP approach. It also cannot help the 78% of hidden particles with no visible patch member.
- These fields have not solved carried, fully occluded tissue, because surgical tissue under a tool mostly does not travel far. That is the key difference from our problem (2.6–5.5 spacings of carried motion).

**STIR-style dataset (high value for the "no real hidden ground truth" gap).**
- Print a garment with markers in an ink that is invisible to the RGB camera but visible under UV or NIR: fluorescent or IR-absorbing ink, toggled lighting or a filter camera.
- Evaluate real trackers and filters on visible-light video, with marker ground truth at start, end, and any frame where the light is toggled.
- Hidden layers would still be occluded at fold time. But STIR-style endpoint scoring after an unfold (or a top-down plus side camera rig) gives real-data, hidden-motion ground truth for the "moved while hidden" points. Only 35–44% of those are re-identified by trackers today.
- This would directly address the brief's dataset gap and the real-tracker penalty. Feasibility of near-IR transmission through thin cotton is unverified.

**Separating material from geometry.** Human perception uses fold shape and multi-frame motion to infer stiffness. Estimating per-garment stiffness or slack online from visible motion, and conditioning the forecast on it, could help the observed cross-garment transfer failure on RGBench. This is speculative; I found no evidence linking it to hidden-state accuracy.

**Overall ranking of transfers for our problem:**
1. Carrier / boundary-condition latent variables with EM-style sliding-interface assignment (Q1–Q2). This is the strongest analogue, and it can be go-checked on VR-Folding ground truth.
2. Diverse-model ensembles: physics and learned errors are weakly correlated (liver challenge Sec. 4.7). This is consistent with our −7.7%.
3. STIR-style invisible-marker real dataset.
4. A guided-diffusion prior for multimodal hidden states, mainly to improve uncertainty, not median error.
5. Not recommended: deformation-graph elastic propagation, Gaussian-splatting inpainting, or amodal appearance models. They match approaches already ruled out or are reported as weak under long occlusion.

### Gaps
- Not opened (tool budget): DynamicFusion, VolumeDeform, SurfelWarp, Endo-Depth, Deform3DGS limitations, soft-robot or animal proprioception, hand tracking under occlusion, Haouchine and Suwelack liver papers, and statistical shape model + Kalman under occlusion.
- I found no source that demonstrates "embedded deformation graph with uncertainty" giving gains under heavy, long occlusion. This is absence of evidence from a limited search.
- No ensemble Kalman filter + biomechanics in surgery was found (one query only).
- NR-SLAM's exact accuracy table numbers were not verified.
