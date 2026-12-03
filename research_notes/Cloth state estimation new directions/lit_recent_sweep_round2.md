# Research round 2: sweep of Sep–Dec 2026 cloth/garment state-estimation work and verification read of ClothCast, ClothCode, DefO-Flow, CloSE, FoldNet++

Written 3 Dec 2026, about 24 tool calls. **Method:** I read the arXiv search listings directly, sorted newest first:
- "cloth": 1,876 hits; I read about the first 300k of 530k characters, which reaches back to about 5 Oct 2026, with gaps.
- "garment": read down to 30 Aug 2026.
- "deformable tracking", "garment world model", "soft-object world model", "occluded cloth".

I fetched the full HTML for ClothCast, ClothCode, DefO-Flow, CloSE, FoldNet++ and 2610.30988. The other items were read from their abs page or from the listing summary only; each is marked. The arXiv author page for Fua (arxiv.org/a/fua_p_1) returned 404.

Unless marked otherwise, every 2026 item is an **arXiv preprint with no venue stated**. This file extends `lit_recent_cloth_state.md`. It does not repeat facts from it unless correcting or sharpening them.

## Q1. What is new in Sep–Dec 2026 that our previous notes do not contain?

### Takeaway
**Most important new paper:** 2610.30988, a "Soft-Object World Model" (Oct 2026).
- It does generative full-state estimation from a *variable-length partial point-cloud history*, plus in-context inference of material properties.
- It is the closest new competitor to our "history → hidden state" setting.
- It reports no occluded-region error and no uncertainty.

**Other new items:**
- An empirical study showing real cloth is intrinsically stochastic beyond what simulators reproduce (2610.10801).
- Full-surface (seen and unseen) 3-D point-track forecasting (TrackCast, 2611.37954).
- Learned per-point observation trust for deformable physical twins (ViTrust, 2611.28815).
- Generic particle world models that include cloth (GPWM 2611.08338, PointCast 2609.28393).
- New benchmarks with no hidden-geometry ground truth released for estimation (FabricBench, RoboFolDeX, ClothDojo, RFW-S).

**Still true:** no new paper reports calibrated uncertainty for hidden cloth, or results on VR-Folding hidden regions.

### Cited Findings

**A. Directly relevant: state estimation / world models for cloth under partial observation**

**2610.30988, "In-Context Learning World Models for Robot Dual-Arm Manipulation of Soft Garment with Partial Observations"** (Sim, Rouxel, Hong, Caldwell, Chen; v1 22 Oct, v2 28 Oct 2026; preprint) — [abs](https://arxiv.org/abs/2610.30988), [HTML](https://arxiv.org/html/2610.30988)
- **Method:**
  - A conditional flow-matching ViT state estimator reconstructs the full point cloud from partial views. Tokens are FPS plus Voronoi patches encoded by PointNet (§III, §IV-A).
  - A deterministic, MSE-trained transformer dynamics model takes a history of length H, a context demonstration of length L with matched material, and a grasp mask. It infers material in context, with no weight updates (§IV-B, §V-C).
- **Data:** Isaac Lab, 100,000 folding demos per garment, 110 steps each.
- **Table I (state reconstruction, ×10⁻², 100 trials):**
  - Shirt, flow matching: MSE 0.150 / CD 1.91 / EMD 2.95.
  - Shirt, UniClothDiff: 0.648 / 5.76 / 6.10.
  - Shirt, PCN: 2.48 / 1.56 / 2.42. PCN is better on CD and EMD, worse on MSE.
- **Real world (Table III):** 55/60 successes.
- **What it does not report:** an occluded-vs-visible breakdown, a history-length ablation, or an uncertainty estimate.
- **Stated limits:** quasi-static only; deterministic dynamics; error accumulates over long horizons.
- **Inconsistency:** the text says PCN's MSE is "approximately 20 times" flow matching's, but the table gives 16.5×.
- **Code:** project site only ([1am5hy.github.io/ICL_soft_object_world_model](https://1am5hy.github.io/ICL_soft_object_world_model/)).

**2611.37954, TrackCast** (Lin, Weber, Clark; 27 Nov 2026; abs only) — [abs](https://arxiv.org/abs/2611.37954)
- A flow-matching diffusion transformer that forecasts 3-D tracks of *all* surface points, "seen and unseen", in a canonical (deformation) space and a world space.
- Releases AiM-Track: more than 7,000 animal sequences.
- Also evaluated on "robotic manipulation of deformable objects". The abstract gives no numbers.

**2611.28815, ViTrust** (Guo et al.; 21 Nov 2026; abs only) — [abs](https://arxiv.org/abs/2611.28815)
- Learns time-varying per-point observation weights for tracked 3-D points, using a "visual-contact trust adapter" on a persistent contact graph.
- The weights are learned jointly with physical parameters, with anti-collapse constraints.
- The abstract does not say whether cloth is included and gives no numbers.

**2611.08338, GPWM** (Ren, Bronars, …, Fragkiadaki; 5 Nov 2026; abs only) — [abs](https://arxiv.org/abs/2611.08338)
- A generative particle world model (flow matching + diffusion forcing) covering rigid, deformable, cloth and granular materials, trained on 25.5M frames ("ParticleWorlds").
- Claims 31% lower prediction error than the best prior learned-dynamics baseline across 6 domains.
- Occlusion is not mentioned.

**2609.28393, PointCast** (23 Sep 2026; listing summary only) — [arXiv](https://arxiv.org/abs/2609.28393)
- A single point-set world model for rigid, articulated, rope and cloth objects.

**2611.37632, LaGarNet** (Kadi, Oyekan, Terzic; 27 Nov 2026; under review at R-AL per the comments; abs summary only) — [arXiv](https://arxiv.org/abs/2611.37632)
- A goal-conditioned recurrent state-space latent world model for pick-and-place flattening.
- Claims it matches mesh-based planners with 5× fewer parameters.
- No hidden-state metric.

**2611.25963, MorphTwin** (19 Nov 2026; listing summary only) — [arXiv](https://arxiv.org/abs/2611.25963)
- Video-based physical twin. Reports lower future tracking error than PhysTwin.

**2611.32786, Simulator-as-Proxy World Model** (24 Nov 2026; listing summary only) — [arXiv](https://arxiv.org/abs/2611.32786)
- Tracks simulated object state alongside a video model, to check whether the generated video follows that state.

**2610.14342, ContinuousCloth** (9 Oct 2026; listing summary only) — [arXiv](https://arxiv.org/abs/2610.14342)
- A continuous-time, physics-informed neural cloth solver.

**2610.22827, DefFlow** (15 Oct 2026; listing summary only) — [arXiv](https://arxiv.org/abs/2610.22827)
- Goal-conditioned deformable manipulation (rope, granular, cloth) via 3-D point flows.

**B. Fundamental-limit evidence**

**2610.10801, "Same Action, Different Outcome: Variability in Dynamic Cloth Manipulation"** (Dadgostar, Alenyà, Borràs, IRI; 7 Oct 2026; abs only) — [abs](https://arxiv.org/abs/2610.10801)
- **Setup:** the same trajectory repeated 10 times, across 4 dynamic tasks, 3 cloths and up to 3 speeds, for 269 rollouts. Marker tracking with OptiTrack plus stereo.
- **Findings:**
  - Outcome variability was significant in all conditions. It was "in most cases 1 to 3 orders of magnitude" above robot repeatability and sensing noise.
  - Variability rises with speed and depends on the material.
  - None of 4 calibrated simulators reproduced its magnitude or its ordering.
- **Data:** the dataset is stated as published; no URL on the abs page.

**C. New datasets and benchmarks (none provide hidden-layer ground truth on real data)**

| Item | Date / status | Contents | Hidden ground truth / estimation benchmark | Source |
|---|---|---|---|---|
| FabricBench (2611.31577) | 23 Nov | 6 bimanual tasks, 10,000 sim assets, contact-driven simulator. Best policy 77% average success; ≤36% on long-horizon T-shirt folding; 6–14% under the most deformed starts | Policy benchmark only | [arXiv](https://arxiv.org/abs/2611.31577) (listing summary) |
| RoboFolDeX (2609.10243) | v1 9 Sep, v2 18 Sep | Real robot, 2,000+ hours, 20+ tasks, 10+ embodiments, mostly folding | Real, so no hidden ground truth stated | [arXiv](https://arxiv.org/abs/2609.10243) (listing summary) |
| RFW-S (2611.23056) | 17 Nov | 83k simulation-verified deformable assets (cloth, garments, bags) | Assets, not trajectories | [arXiv](https://arxiv.org/abs/2611.23056) (listing summary) |
| ClothDojo (2611.01190) | 31 Oct | Simulated bimanual flattening/folding trajectory generation | Not stated | [arXiv](https://arxiv.org/abs/2611.01190) (listing summary) |
| RoboCloth (2610.21090) | 14 Oct | 500 real cloth materials for reflectance capture | Appearance only | [arXiv](https://arxiv.org/abs/2610.21090) (listing summary) |

**D. Clothed-human / worn-garment work (lower relevance)**

All are listing summaries only. Each title links to its arXiv page.

| Paper | Date | Status | What it does |
|---|---|---|---|
| [AvatarAnyone (2611.30777)](https://arxiv.org/abs/2611.30777) | 23 Nov | — | Layered mesh avatars from monocular YouTube video |
| [TERZI (2611.38028)](https://arxiv.org/abs/2611.38028) | 24 Nov | — | Single-image collision-aware garment meshes |
| [Single-camera try-on avatars (2610.34223)](https://arxiv.org/abs/2610.34223) | 25 Oct | Accepted at TVCG | Double-layer Gaussian-mesh avatars |
| [Inverse Garment Design with Visual Agents (2610.15582)](https://arxiv.org/abs/2610.15582) | 11 Oct | — | Multi-layer simulation-ready garments from a single image |
| [MagicGarment (2610.19623)](https://arxiv.org/abs/2610.19623) | 14 Oct | — | Single-image garment reconstruction benchmark |
| [DiT-Garment (2609.18510)](https://arxiv.org/abs/2609.18510) | 16 Sep | — | Garment dynamics with diffusion transformers |

**E. Policy / manipulation items mentioning cloth (not perception)**

All listing summaries only. Each name links to its arXiv page.
- [FoldBack (2610.10462)](https://arxiv.org/abs/2610.10462), 7 Oct: self-correcting masked generative folding policy.
- [RotateIt! (2609.19817)](https://arxiv.org/abs/2609.19817), 17 Sep: single-arm unfolding.
- [6-DoF grasp for unfolding (2609.31452)](https://arxiv.org/abs/2609.31452), 25 Sep: stated as published in IEEE Trans. Cybernetics.
- [Simple gripper interface (2609.29340)](https://arxiv.org/abs/2609.29340), 24 Sep: accepted at ICINCO 2026.
- [Human–robot cloth co-transport (2610.06641)](https://arxiv.org/abs/2610.06641), 5 Oct.
- [Learnable persistent wrinkles (2609.13707)](https://arxiv.org/abs/2609.13707), 12 Sep: SIGGRAPH Asia 2026; differentiable elasto-plastic simulator fit to 101 fabrics.

**F. Deformable tracking outside cloth (for transferable ideas)**

All listing summaries only. Each name links to its arXiv page.
- [XM4D (2611.07902)](https://arxiv.org/abs/2611.07902), 5 Nov: certifiable embedded-deformation-graph 4-D reconstruction.
- [FlowSurf4D (2611.37461)](https://arxiv.org/abs/2611.37461), 27 Nov: multiview dense correspondences.
- [SurgTAP-3D (2611.11697)](https://arxiv.org/abs/2611.11697), 8 Nov: accepted to IEEE T-RO; surgical 3-D point tracking under occlusion.
- [Diffeomorphic motion priors for cell tracking (2611.40878)](https://arxiv.org/abs/2611.40878), 30 Nov: Kalman filter plus a diffeomorphic flow prior.

### Inferences
- 2610.30988 shares our structure (history → full state, then action-conditioned dynamics) but uses one deterministic forecast and no filter. Its in-context material inference is a direct, published counterpart to the "separate material from geometry" direction. That idea is not novel any more; cite it.
- 2610.10801 adds outside evidence for a fundamental limit: real cloth outcomes vary 10–1000× beyond actuation noise for dynamic motions. A deterministic forecast of hidden cloth therefore has an irreducible error floor, and ensembles / distributional forecasts are justified. Caveats: it covers *dynamic* manipulation, and VR-Folding is quasi-static human folding, so the size of the effect for our setting is unknown.
- TrackCast is the only new work found that explicitly forecasts *unseen* surface-point tracks. It is worth a full read if a learned track-forecast prior is considered.

### Gaps
- **Listing coverage is incomplete.** For "cloth", 1–4 Sep 2026 was not reached. All listing reads were truncated pages, so a few items may be missing. Search phrasings not tried: "fabric", "deformable object" alone, "fold" alone, and the cs.RO/recent listing pages.
- **Opened at abs or listing level only.** Full texts of TrackCast, ViTrust, GPWM, PointCast, LaGarNet, MorphTwin and FabricBench were not opened, so I have no numbers for them.
- **2610.10801:** its dataset URL and per-task variability numbers were not read.

## Q2. Verification read: ClothCast, ClothCode, DefO-Flow (exact method, hidden-region numbers, limits)

### Takeaway
- **ClothCast** is the only one of the three that reports hidden-region numbers. All of its metrics are **Chamfer-type (nearest-point, no material identity)**, so they cannot see in-plane drift, which is our dominant error mode.
- **ClothCode** and **DefO-Flow** report **no numeric occluded-region error at all**.
- **None** of the three gives calibrated uncertainty.
- Our previous notes were accurate. A few corrections and additions follow.

### Cited Findings

**ClothCast** (arXiv 2611.29369v1, 22 Nov 2026; Hu, Song, Zhou, Kushwaha, Chandirasekar, Zhu-Tian Chen; Univ. Minnesota; preprint, no venue) — [HTML](https://arxiv.org/html/2611.29369)

*State and hidden layers (§3.2).* The state is a 3-D point set.
- Stage 1 generates three tiles: surface depth, a "gap" tile with depth offsets for up to 3 hidden layers (each beneath the one above), and a visible-cloth mask.
- The output is scale-aligned to observed depth by least squares.
- Stage 2 "never creates points".
- 4 layers leave **13% of labelled layer pixels at t0 unrepresented** (limitations).

*Motion (Eq. 1).* Each arm's gripper motion is a rigid transform applied to every point. Arms are blended by distance weights.
- With one arm holding, "the whole point set moves as a rigid body with that gripper". With neither holding, the two motions are averaged.
- The residual flow is learned per layer. Only the **surface** layer is pulled toward the prior near a holding gripper.
- Points beyond layer 4 or outside the image "move with the prior alone".
- After release, a hand-designed settling step takes over.

*History.* 21-frame (2 s) windows. Each window's first frame is the history frame, and windows chain from predicted points. There is no persistent belief and no re-observation update during the rollout. It is a forecaster, not a filter.

*Uncertainty.* One diffusion sample per forecast ("takes minutes per episode"). No calibration. Bootstrap intervals are used only for paired ablation differences.

*Data.*
- ClothCastBench: 10,000 simulated dual-arm Franka episodes (2,500 each of sheets, T-shirts, shirts, pants). 256×256 RGB-D at 10 Hz, with a mesh and layered labels every frame. 9,484 train / 516 test. 10 fabric classes.
- Real: 418 episodes (WidowX, D455, 7 items; 334 train / 84 test), with no mesh.

*Table 4 (occluded geometry, mm, all frames, 492 test episodes):*

| Predicted points | Full Chamfer | Occluded GT → nearest predicted | Hidden-layer points → nearest GT |
|---|---|---|---|
| Surface layer only | 16.4 | 14.2 | – |
| All four layers | 13.4 | 9.4 | 15.2 |

- The paired full-Chamfer difference is 3.0 mm (95% CI 2.9–3.1).
- For cloth hidden at t0: 9.1 mm with all layers vs 14.3 mm with the surface only.
- 20% of hidden-layer points come to the front over all frames. 17% of cloth hidden at t0 becomes visible in the ground truth.
- The comparison is the same model with layers dropped. No separate model was trained without hidden layers.
- Authors: hidden-layer points come to the front "in about the right amount but not reliably where hidden cloth is revealed".

*Visible vs hidden magnitude.*
- Visible-surface Chamfer is 14.0 mm overall (Table 2).
- Hidden-layer point precision is 15.2 mm (Table 4).
- So the hidden-layer error is only **about 1.1× the visible error** by their metric.
- Their occluded-recall number (9.4 mm) is even *lower* than the visible Chamfer.

*Table 5 (50 episodes, mean Chamfer mm, coverage):*

| Variant | Chamfer (mm) | Coverage |
|---|---|---|
| Full model | 14.5 | 0.90 |
| No settling | 15.5 | 0.90 |
| No depth repair | 14.7 | 0.87 |
| Raw points | 15.8 | 0.76 |
| Rigid prior only + post-processing | 21.2 | 0.81 |
| Rigid prior only, raw | 24.8 | 0.72 |
| Camera pose from t0 | 14.3 | 0.90 |

- Text: the residual cuts error at 2 s from 31.1 to 15.7 mm, and at 3 s from 28.2 to 19.1 mm. At the last frame it is ≈ equal (15.9 vs 15.8).
- Removing settling raises last-frame error from 15.8 to 20.8 mm.

*Other results.*
- Real robot: 35.3 mm vs 44.9 mm for the rigid prior, against sensor depth, coverage 0.66. No hidden numbers on real data.
- Table 3 (cloth PSNR): ClothCast 20.93 dB vs Cosmos 17.21 dB.

*Limitations (stated).*
- A "preliminary benchmark, not a deployment-ready one".
- 3 scripted programs; the robot acts only via grasp springs.
- Hand-designed settling, gap fill and depth repair.
- "Points drift along the surface over long horizons".
- Single sample.

*Code and data.* The paper says ClothCastBench is released. **No URL appears anywhere in the HTML, including the references.**

*Motion statistics.* The paper gives no displacement statistics for hidden cloth. The Fig. 2 numbers (≈5 mm residual within 3 cm of a holding gripper, 18 mm at 1 s, 73 mm at 2 s for points 10–15 cm away) are for the **front-most visible surface** residual.

**ClothCode** (arXiv 2610.14200v1, 9 Oct 2026; Univ. Glasgow; preprint, cs.RO, no venue) — [HTML](https://arxiv.org/html/2610.14200)

*Representation.*
- A fixed-index mesh of about 6,000 vertices, so vertex identity equals material point.
- Centred and scale-normalised; translation is predicted separately.
- 128 FPS patch centres; each vertex joins its nearest centre.
- 64-D patch latent with 2-level RVQ (K = 512, shared). The tokenizer is frozen after training.

*How hidden parts are estimated.*
- The masked generative transformer starts from all tokens masked, conditioned on prepended partial point-cloud tokens.
- Confidence-guided iterative re-masking on a cosine schedule. Temperature τ is not given.
- Occlusion is simulated by rendering the gripper and forearm, with depth noise σ = 3 mm and 10–20% point dropout.
- **No occluded/visible breakdown in any table.** Fold preservation is shown only qualitatively (Fig. 4).

*History.* Dynamics uses C = 3 context frames and predicts H = 10 frames. Rollouts are reported as "Oracle" vs "Free" (autoregressive).
- T-shirt MDE: 0.725 Oracle vs 1.654 cm Free (Table I).
- The free rollout more than doubles the error. **This is a correction/addition to the previous notes.**

*State estimation, Table II (MDE / EMD / Chamfer, cm):*
- T-shirt ID: 1.211 / 0.966 / 1.518.
- T-shirt Action-OOD: 1.173 / 0.915 / 1.427.

*Table IV ablation (T-shirt MDE, cm, dynamics / state):*

| Representation and prediction | Dynamics | State |
|---|---|---|
| Discrete RVQ + masked iterative | 0.674 | 1.211 |
| Discrete one-shot | 1.300 | 1.996 |
| Continuous patch + diffusion | 1.014 | 2.105 |

*Uncertainty.* Only token-confidence re-masking. No calibration or sample spread.

*Limitations.* No limitations section. Future work: cross-topology transfer and longer horizons.

*Code and data.* One anonymous link (anonymous.4open.science/r/ClothCode-DE32) for results, videos and dataset. Code release is not stated.

**DefO-Flow** (arXiv 2612.03960v1, 2 Dec 2026; You, Welschinger, Li, Stella, Heinimann, Fua; EPFL / SUSTech; preprint) — [HTML](https://arxiv.org/html/2612.03960)

*Representation ("DefO-Voxel").* A canonical mesh plus per-frame displacements d_{i,t}, with shared connectivity. Vertex correspondence holds by construction.

*How unseen regions are handled.*
- An image U-Net predicts per-pixel canonical coordinates and depth. These give partial displacement constraints A_t D_t ≈ Q_t − A_t V^can (Eq. 6).
- A mesh-U-Net flow "propagates the conditions across the surface to unobserved regions" (Eq. 7), conditioned on the posed body.
- Inference guidance (Eqs. 8–10) has three terms:
  - an image term;
  - a geometric term covering body penetration, over-stretching, and a two-piece **layer-order** term with η = 1.5 mm (Table E);
  - a temporal term penalising abrupt vertex motion.

*Temporal handling.* Per-frame solving plus temporal guidance. No recursive state.

*Uncertainty.* Only per-pixel confidence weights in multi-frame canonical fusion.

*Data.*
- DefO-Garment: 7,708 assets, 915 AMASS clips.
- 4,522 sequences, 8,154 garment–motion pairs, about 9.6M frames.
- Split: 4,165 / 200 / 157.

*Table 1 (CD mm / NC).* T-shirt 7.71 / 0.881; trousers 7.98 / 0.891; 35 s/frame.

*Table 2 ablation (CD mm, without guidance).*
- Full 10.39.
- Without posed body 15.68.
- Without partial displacement 14.44.
- Direct regression 12.20.
- Direct per-frame generation 22.97.

*Occluded-region error.* Fig. 8(b) shows visible vs occluded error, but **no numbers are given in the text**. The qualitative statements are: removing partial estimates "mainly harms visible geometry"; removing body conditioning "especially increases occluded-region error".

*Limitations (Sec. G).* Does not estimate physical properties; re-animation uses common material parameters.

*Code.* No code or data statement in the HTML.

### Inferences
- **No contradiction with our measured facts.**
  - ClothCast's rigid gripper-carried prior is *assumed* by construction for every point, including hidden layers. Its 21.2 vs 14.5 mm ablation is consistent with our "carried and locally rigid" finding, but it is not an independent measurement of hidden motion.
  - ClothCast's own limitation, "points drift along the surface over long horizons", is the same in-plane-drift failure we diagnose.
- **The hidden error ratio is not comparable to ours.**
  - ClothCast's hidden-vs-visible ratio (15.2 vs 14.0 mm, about 1.1×) comes from **nearest-point metrics**. A hidden point that drifted in-plane but stays on the correct sheet scores near zero, so in stacks ~3 mm–3 cm apart a Chamfer metric is nearly blind to the error we measure.
  - Our ~2.6 cm hidden median is a **correspondence (same-particle)** error.
  - The appropriate comparison would be ClothCode-style MDE on hidden vertices, which none of the three reports.
- **Layer representation.** ClothCast uses a per-pixel LDI capped at 4 layers, with no material identity and no persistence. Ours is identity-preserving particles plus a side-of-layer memory. These do not contradict; they differ in kind.
- **Prior art on layer order.** The closest published layer-order machinery is DefO-Flow's guidance term (body/garment, η = 1.5 mm). ClothCast has no explicit non-crossing constraint.

### Gaps
- DefO-Flow Fig. 8(b) values exist only graphically; I could not read numbers from the HTML text.
- ClothCode's anonymous repository was not opened.
- ClothCast's dataset release location was not found.

## Q3. Verification of CloSE (2504.05033) on VR-Folding and FoldNet++ (2609.12433) dataset contents

### Takeaway
- **CloSE** (ICRA 2026) does evaluate on VR-Folding, but only for **fold-line prediction**, not 3-D state. It has no hidden-region numbers.
- **FoldNet++** (CoRL 2026) releases multi-view images, actions and keypoints. The paper does **not** state that per-frame full meshes or depth are released, so it is not confirmed as a hidden-ground-truth source.

### Cited Findings

**CloSE: "A Geometric Shape-Agnostic Cloth State Representation"** (Kamat, Borràs, Torras; v1 7 Apr 2025, v3 29 May 2026; **accepted at ICRA 2026** per the arXiv comments) — [abs](https://arxiv.org/abs/2504.05033), [HTML](https://arxiv.org/html/2504.05033)
- **Representation:** a dGLI disk computed from topological indices on border segments, abstracted to a circle.
- **Datasets:** Clothilde (46), Napkin (204), and VR-Folding (5,336 samples: 3,083 first folds, 2,253 second folds).
- **Table I (fold-curve prediction, RMSE mean / var; Fréchet mean / var):**

  | Dataset | Fold | Garment | RMSE (mean / var) | Fréchet (mean / var) |
  |---|---|---|---|---|
  | VR-Folding | First | T-shirts | 0.13 / 0.07 | 0.21 / 0.08 |
  | VR-Folding | First | Tops | 0.17 / 0.07 | 0.26 / 0.09 |
  | VR-Folding | First | Trousers | 0.11 / 0.04 | 0.17 / 0.05 |
  | VR-Folding | First | Skirts | 0.12 / 0.05 | 0.18 / 0.06 |
  | VR-Folding | Second | T-shirts | 0.20 / 0.10 | 0.29 / 0.12 |
  | VR-Folding | Second | Tops | 0.25 / 0.10 | 0.33 / 0.11 |
  | VR-Folding | Second | Trousers | 0.22 / 0.08 | 0.29 / 0.09 |
  | VR-Folding | Second | Skirts | 0.24 / 0.08 | 0.33 / 0.10 |
  | Clothilde | – | – | 0.05 / 0.03 | 0.09 / 0.05 |
  | Napkin | – | – | 0.07 / 0.02 | 0.11 / 0.04 |

- **Failures (§V-A):** 4% on first folds and 10% on second folds, from border-estimation errors or multiple detected fold curves.
- **Units:** not captured in my extraction; probably normalised.
- **Code and data:** [close-representation.github.io](https://close-representation.github.io/)

**FoldNet++** (Chen, Wei, Xiao, Zhang, He Wang; 11 Sep 2026; **CoRL 2026** per the comments) — [abs](https://arxiv.org/abs/2609.12433), [HTML](https://arxiv.org/html/2609.12433v1)
- **Scale:** 120K episodes, 1K T-shirts, 1K environment assets, 6 embodiments.
- **Cameras:**
  - Three views (head plus two wrists) (Fig. 1, §3.1).
  - Simulated RealSense D405: 320×240 head, 320×180 wrists (App. B.2).
- **Actions:** 24-D (App. C.1).
- **Keypoints and annotations:** semantic keypoints mapped to vertex indices, with 3-D coordinates "accessible at any time during simulation" (§3). Subtask annotations.
- **Simulation:** Style3D physics, Blender rendering (§3.4).
- **Not stated:** depth, point clouds, per-frame full mesh, license or format.
- **Evaluation:** policy success only (>90% real-world end-to-end success claimed). No state-estimation benchmark.
- **Project page:** [pku-epic.github.io/FoldNetXX](https://pku-epic.github.io/FoldNetXX/)

### Inferences
- **CloSE** is a fold-structure descriptor based on the cloth border. It could serve as a coarse "what manipulation needs" target (fold lines) on VR-Folding. Its second-fold error roughly doubles that of first folds, which mirrors our multi-layer difficulty.
- **FoldNet++** would only be useful for hidden-geometry supervision if the released files include meshes. Because the keypoints are vertex-indexed, the simulator clearly has full meshes, but the paper does not state that they are released.
- The brief's claim still holds after this sweep: no public **real** dataset with folds, actions and hidden-layer ground truth was found.

### Gaps
- The FoldNet++ project page was not opened, so the release contents (mesh / depth) are unverified.
- CloSE RMSE units were not confirmed.
