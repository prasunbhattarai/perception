# Literature: how deformable-object, cloth and garment perception handles self-occlusion and hidden layers

**Date:** 3 Dec 2026. **Scope:** 39 papers screened, 2013–2026, mostly 2023–2026. **Question:** what in this literature could fix our
**wrong-layer error**? That error is about 60% of hidden error: the estimate lands on another layer of the fold, and in 58–66% of
events all 48 members are wrong together.

**Already ruled out by our own tests (Step 4 in `NEXT_STEPS_RESULTS.md`):**
- motion-model identity inputs (rest coordinates, panel label, held vertex);
- reporting the dominant member cluster instead of the mean;
- distance tethers to visible points.

**Already planned:** the Phase 5b fold-grammar bank (`PHASE5_PLAN.md` §5b) and the history-window estimator and
generative ensemble (R1, R2 in `research_notes/lit_generative_and_trackers.md`). This note tries not to repeat those.
Where it does overlap, it says so.

**Verification tags:**
- **[V-text]** read in the paper's own text (HTML or PDF) this session.
- **[V-abs]** checked against the abstract, project page or search snippet only.
- **[U]** from prior knowledge, not re-checked this session. Treat as unverified.

---

## 1. Analysis: what the literature says about our failure mode

### 1.1 The field knows this failure and has not solved it
- The first physics-based cloth tracker hit the same failure. Schulman et al. 2013 report that "significant deviations
  between the state estimate and reality" occurred only "when one region of the cloth occluded another region in the
  single-camera mode, making the state ambiguous". On ropes, their failures were "an incorrect over- or
  under-crossing" when a hand hid a critical part. [V-text]
- No paper since then reports a layer-specific metric. GarmentTracking and its successors report per-vertex
  correspondence error over all vertices, which mixes visible and hidden.
- **Our "wrong-layer rate" is therefore a metric the literature lacks.** Nobody has published a number we could
  compare it to.

### 1.2 Five ways the literature handles occlusion
Our pipeline already has some form of most of them. The table shows which ones still apply to the wrong-layer problem.

| Family | Representative papers | What it does for hidden parts | Already in our pipeline? | Can it separate two layers that are near in 3-D? |
|---|---|---|---|---|
| (a) **Visibility-aware likelihood** | Schulman 2013; CDCPD 2019; CDCPD2 2021 | Hidden nodes get no data attraction, so they are not pulled onto visible points | Yes: hidden particles are not observed, plus the free-space/depth rule | Only when the wrong position sits *on the visible surface*. It cannot tell two hidden layers apart. |
| (b) **Structure regularisers** (LLE/topology, isometry, geodesic kernels) | Tang & Tomizuka SPR; GLTP; TrackDLO; DeformGS | Hidden nodes follow visible neighbours through a smooth, length-preserving deformation | Yes: geodesic localisation, PBD, tethers (tested) | **No.** The two layers satisfy the same length limits, which is exactly why our tether test failed. |
| (c) **Non-penetration with memory of which side** | CDCPD2 eq. 23; Schulman's infinite-energy prior | Layers cannot pass through each other from one frame to the next | **Partly.** PBD has particle-pair collisions (`pbd.py`, `coll_ok`), but nothing remembers sides, and the EnKF analysis step and the learned 40% blend bypass PBD collisions | **Yes, in principle.** It is the only *local* constraint that encodes layer order. |
| (d) **Learned whole-shape completion from the current frame** | GarmentNets, GarmentTracking, Guided Deformation Prior, DPM, ClothCode, ClothAtlas, TRTM, MEDOR | A canonical-space prior fills in the hidden mesh from the depth point cloud in every frame | **No.** Our filter uses depth only as a free-space bound | Partly. It sees fold edges, stack thickness and the silhouette, and its error does not build up over time. Front/back symmetry is its known failure mode. |
| (e) **Discrete topology or layer state** | HANDLOOM (crossing over/under classifier); topological folding graph (layer-count segmentation); CloSE; ClothCast (hypothesised occluded layers) | Treats "which layer is on top" or "how many layers are here" as a separate quantity to estimate or observe | Planned in Phase 5b (covering count as a summary measurement) | **Yes.** This is the most direct attack. |

### 1.3 Reading for our case
- **Why our failed tests failed.** Families (a) and (b) are what our pipeline already does. Our failed tether test is
  family (b), and the literature agrees that (b) cannot separate layers. Its strongest form, TrackDLO's geodesic
  kernel, was designed for rope crossings and still gives no ordering.
- **Family (c), side memory.** CDCPD2's constraint keeps two near-touching edges on the same side of each other as
  in the previous frame. It is the cheapest idea here that we have **not** tested.
  - It targets wrong-layer errors that *build up* during long hidden stretches, which is where Step 4 locates the error.
  - It cannot fix a member that was wrong from the moment the fold happened. Phase 5b targets those.
- **Family (d), learned completion.** Since 2024 it has improved a lot on VR-Folding itself.
  - Guided Deformation Prior (2405.10934): correspondence error D_corr on Shirt folding drops from 3.88 to 2.36 cm
    (Top: 3.75 to 2.65 cm), with no tracking at all.
  - Its value to us is that it gives a **non-accumulating** observation of hidden particles. That is the property our
    filter lacks over long hidden stretches.
- **Family (e), discrete layer state.** The rope literature treats crossing state as a separate classification
  problem (HANDLOOM), not a regression.
  - The only garment paper doing the analogue is the 2025 topological-dynamics paper (2504.20720). It segments
    "body with no / one / two layers of occlusion" with Mask2Former.
  - A per-pixel **layer-count map** is a cheap, learnable observation. It is the natural input for 5b's "covering
    count" measurement.

### 1.4 Things the literature does NOT offer
- No paper runs an ensemble or Bayesian filter over cloth hidden layers with an explicit layer-order variable.
- Cloth-Splatting (2501.01715) is the closest. It frames prediction plus render-update as Bayesian filtering, but with
  a single estimate and no hypotheses.
- The 2026 generative estimators (ClothAtlas, ClothCode, ClothCast) sample hypotheses, but frame by frame. None of them
  is a temporal filter.
- **Our "all members wrong together" problem is therefore not addressed anywhere.** The literature fix is generative
  re-sampling from the current observation, which feeds into the existing R2 idea.

---

## 2. Ranked list: the 5 most promising concrete ideas

### Rank 1. Side-memory non-crossing constraint per ensemble member (from CDCPD2 eq. 23)
- **Mechanism.** For every pair of particles that are near in 3-D but far along the cloth:
  1. Store the unit separation direction n_ij from the previous frame, per member.
  2. After each forecast *and* each analysis step, project the members so that (x_i − x_j)·n_ij ≥ s, where s is
     about one fabric thickness (≈ 0.3 spacing; the flat lay is 0.33 thick).
  3. Use particle-to-triangle pairs (or the edge-edge pairs CDCPD2 uses), not particle-particle pairs. Our 225-particle
     mesh is coarse enough for a particle to slip between particles of the other layer.
- **Why it can win where tethers did not.**
  - The tether is an upper bound on distance, and both layers satisfy it.
  - Side order is the one local quantity that differs between two layers.
  - The EnKF analysis increment is a linear jump that can carry a hidden particle straight through a nearby layer.
    So can the 40% learned blend. Today nothing restores side order after either.
- **Expected gain.**
  - Upper bound: the fraction of wrong-layer error from particles that *crossed a layer during the hidden stretch*,
    as opposed to being wrong since the fold event.
  - If half of it is crossing, the bound is about 0.5 × 60% ≈ 30% of hidden error. The realistic figure is 5–15%.
- **Cheap test (read-only, ~2 h, same style as the tether check).**
  1. Use the Step 4 `inspect` hook on dev 70.
  2. For each wrong-layer event, track the member mean from the particle's last visible frame.
  3. Test whether the signed distance to the nearest non-neighbour true triangle changed sign while the particle was
     hidden.
  4. Report the share of wrong-layer error with a sign change.
  - **Go rule:** at least 30% of wrong-layer error comes from crossings. Then build the projection inside `pbd.py`.

### Rank 2. Learned per-frame shape completion from depth as a pseudo-observation (family d)
- **Mechanism.** A canonical-space completion model gives all 225 particles from the current depth point cloud, with
  a variance. Candidates: GarmentTracking's released checkpoints, or a small UV-inpainting or point-to-mesh regressor
  in the style of 2405.10934 and 2503.11999. The EnKF assimilates it for hidden particles with a large R, inflated
  wherever the model is unsure.
- **Why it can win.**
  - It does not accumulate error, while our error does build up over long hidden stretches.
  - It sees fold edges and stack thickness, which tracked points never carry.
  - On VR-Folding it is already about 2.4–2.7 cm D_corr for Shirt and Top folding, per frame (2405.10934).
- **Risk.** Front/back symmetry. GarmentTracking notes that GarmentNets "confuses front and back sides". A
  wrong-layer error made by the completion model could be assimilated confidently.
- **Expected gain.**
  - It depends on its wrong-layer rate compared with ours.
  - If the model is wrong-layer independently of the filter, assimilating it with honest R could remove a large part
    of the "all members wrong" events.
  - A guess: 10–25% of hidden error.
- **Overlap.** Related to R1 in `lit_generative_and_trackers.md`, but the input is different: depth geometry instead of
  the tracked-point history. The two are complementary.
- **Cheap test (~1 day).**
  1. Run GarmentTracking or a small regressor offline on the dev clips.
  2. Map its mesh to our 225 particles by vertex index. VR-Folding gives the meshes.
  3. Score hidden error and wrong-layer rate against the filter's posterior mean, frame by frame. Most important:
     score the frames where the filter is wrong-layer.
  - **Go rule:** in at least 40% of the filter's wrong-layer particle-frames, the completion is on the right layer.

### Rank 3. Per-pixel layer-count observation (family e; topological-dynamics paper 2504.20720, HANDLOOM)
- **Mechanism.**
  1. Train a small segmenter, from VR-Folding renders with exact ray-cast counts, to predict how many cloth layers
     lie under each pixel (0, 1, 2, ≥3).
  2. Each member predicts its own count map by ray-casting its mesh.
  3. Use the mismatch as a nonlinear observation in the EnKF, or as the member/hypothesis weight inside 5b, which
     already lists "covering count where measurable".
- **Why it can win.** A member with a particle on the wrong layer has its mesh folded differently, so its count map
  differs in a band around the flap. That is direct evidence about layer order, which no current observation gives.
- **Expected gain.**
  - It mainly sharpens 5b's hypothesis weights.
  - On its own, as member reweighting, it can only help in the 53–69% of wrong-layer events where some members are
    right.
  - Plausibly 5–15%.
- **Cheap test (~half a day).** An oracle count map from the true mesh, applied as member reweighting before the mean,
  on dev 70.
  - **Go rule:** at least 6% on VR-mid, the same bar as the tether test.
  - Only then train the segmenter. The literature segmenter (Mask2Former, 4 classes) was trained on just 280 real
    images, so a sim-trained one is cheap.

### Rank 4. Motion-coherence kinematics for long-hidden particles (TrackDLO / CDCPD MCT; ClothCast rigid-carry prior)
- **Mechanism.**
  - For a particle hidden for more than about 5 steps, replace (or blend down) the learned prediction with a velocity
    interpolated from visible particles' velocities through a geodesic Gaussian kernel. This is TrackDLO's motion
    coherence step.
  - Within the gripper's reach, add ClothCast's rigid-carry term.
- **Why it can win.**
  - Short-horizon prediction is good and long-horizon drift is the problem. A kinematic rule has zero drift when the
    visible cloth is still, which is the usual state after a fold is laid down.
- **Expected gain.** Small to moderate, 3–8%. It mainly slows down slow migration between layers. It does not decide
  the layer.
- **Cheap test (~2 h).** Swap the transition for particles hidden more than N steps (N ∈ {5, 10}). Run dev 70 with the
  real tracker and report the error by hidden-stretch length.

### Rank 5. Visibility "would-be-seen" rule with a thickness margin (Schulman eq. 14, CDCPD visibility prior, MEDOR/TRTM visibility output)
- **Mechanism.**
  - Schulman marks a node occluded if depth(pixel) < ‖m‖ − 3 cm. Conversely, a hidden particle whose projected depth
    is within one thickness of the observed surface, at a pixel where the tracker reports a *different* particle,
    would have been seen.
  - Push it behind by at least one thickness, along the ray, within the cloth outline.
- **Why it might win.** Our depth rule only forbids being *in front of* the surface. An estimate lying *on* the
  visible top layer passes it.
- **Expected gain.** Bounded by the share of wrong-layer events whose estimate sits on the visible layer, not on
  another hidden one.
- **Cheap test (~1 h, read-only).** Split Step 4's wrong-layer events into "on a visible layer" and "on a hidden
  layer".
  - If the visible share is below 30%, drop the idea.
  - If it is above 30%, implement the rule, which is about 20 lines next to the existing outline and in-front rules.

### Considered and not ranked
- **Gaussian-splatting render-and-compare** (Cloth-Splatting, DeformGS, PhysTwin, Spring-Gaus). Photometric evidence
  only reaches the visible top layer, which the tracker already covers, and the method is slow.
- **Differentiable-simulation parameter fitting** (DiffCP, DiffCloud, PhysTwin). It improves the physics prior, not
  layer identity. Our perfect-motion floor (0.32–0.38) says the motion is not the bottleneck.
- **Visible-only dynamics** (VCD) and **particle-grid dynamics** (PGND). These are motion-model changes, and Step 4
  showed that motion-model inputs do not move wrong-layer error.
- **Fixed-lag smoothing** is already backlog #13. The literature adds nothing new beyond it.

---

## 3. Paper-by-paper notes

Each entry gives a summary, the occlusion mechanism, results and an assessment. Assessments use our terms: WL =
wrong-layer error, EnKF = our filter.

### A. Garment tracking and reconstruction under occlusion

**A1. GarmentTracking / VR-Folding**: Xue et al., CVPR 2023, [arXiv 2303.13913](https://arxiv.org/html/2303.13913v2) [V-text]
- **Summary:** an online tracker from point-cloud sequences.
  - It predicts NOCS (canonical) coordinates for observed points.
  - A transformer fuses features with the previous frame's NOCS as positional embedding.
  - A canonical mesh is warped to task space.
  - A point-cloud refiner and a mesh refiner limit error build-up.
- **Dataset:** 9,767 videos, about 790K 4-view RGB-D frames, 10 FPS, Shirt/Pants/Top/Skirt from CLOTH3D, an 80/10/10
  split by instance.
- **Occlusion mechanism:** shape completion in canonical space. Hidden geometry comes from the canonical mesh plus a
  warp field. Carrying NOCS from the previous frame disambiguates symmetric views.
- **Results:**
  - Folding: Shirt A3 29.8%, A5 85.8%, D_corr 3.88 cm, Chamfer 1.16 cm. Top A3 37.9%, A5 85.9%, D_corr 3.75 cm.
  - The GarmentNets baseline on Shirt folding: A5 21.5%, D_corr 6.40 cm.
  - Removing the point-cloud refiner drops Shirt folding A3 from 29.0% to 4.1%.
  - These use ground-truth first-frame initialisation. With "Pert." initialisation the results are nearly the same;
    with GarmentNets initialisation they degrade (per 2405.10934).
- **Could it fix WL?** Not as a tracker. As an **observation source** (Rank 2), possibly: it is a per-frame shape prior
  from depth.
- **Caveats:** D_corr averages over all vertices including visible ones, so it is not comparable to our hidden-only
  error. The front/back symmetry problem is acknowledged.
- **Cheap test:** run the released model on dev clips (code at garment-tracking.robotflow.ai [V-abs]), map to 225
  particles, and score the WL rate.

**A2. GarmentNets**: Chi & Song, ICCV 2021, [arXiv 2104.05177](https://arxiv.org/abs/2104.05177) [V-abs]
- **Summary:** category-level pose as shape completion in canonical (NOCS) space, using a winding-number field. It is
  explicitly motivated by "extreme cases of self-occlusion, especially when folded or crumpled".
- **Results:** it is the weak baseline on VR-Folding (see A1).
- **Could it fix WL?** No. It is superseded by A1 and A3. GarmentTracking notes that it confuses front and back sides.

**A3. Reconstruction of Manipulated Garment with Guided Deformation Prior**: Li et al. 2024, [arXiv 2405.10934](https://arxiv.org/abs/2405.10934) [V-text]
- **Summary:**
  - Uses an Implicit Sewing Patterns garment model, i.e. 2-D panels.
  - A UV mapper assigns each observed point a **front/back panel label and a UV coordinate**.
  - A diffusion model trained on UV maps of deformed garments inpaints the unseen UV pixels, guided by the observed
    ones.
  - The garment is fitted once per sequence on the least-occluded frame.
- **Occlusion mechanism:** UV-space diffusion inpainting. Panel assignment is explicit, which is a learned
  front/back-layer classifier on visible points. Stacked layers are not modelled explicitly.
- **Results on VR-Folding (D_corr / Chamfer, cm):**

  | Category, task | This paper | GarmentTracking (GT init) |
  |---|---|---|
  | Shirt folding | 2.36 / 0.77 (A3 84.7%) | 3.88 / 1.16 |
  | Top folding | 2.65 / 0.74 (A3 71.2%) | 3.75 / 0.99 |
  | Shirt flattening | 4.19 / 1.08 | 8.63 / 1.78 |

  - It is per frame, with no tracking. A previous-frame regulariser is optional.
  - The text and table disagree on one number: 78.0% vs 78.8% for Shirt A5 flattening.
- **Could it fix WL?** This is the strongest per-frame prior on our exact dataset. Used as a pseudo-observation it
  gives non-accumulating hidden positions (Rank 2).
  - The panel-label head is notable: per-point front/back labels on *visible* points would let the tracker's claims be
    checked for layer consistency.
- **Cheap test:** no code was verified as released [U]. Instead, reproduce a small version (a point-to-UV regressor
  plus masked inpainting) on our 225-particle grid, which acts as a 15×15 "UV map".

**A4. ClothFunnels**: Canberk et al., ICRA 2023, [arXiv 2210.09347](https://arxiv.org/abs/2210.09347) [U]
- **Summary:** canonicalised-alignment of garments for manipulation, using a GarmentNets-style canonical estimate.
- **Could it fix WL?** No. It is a manipulation pipeline, and its perception is A2's.

**A5. UniGarmentManip**: Wu et al., CVPR 2024, [arXiv 2405.06903](https://arxiv.org/abs/2405.06903) [V-abs]
- **Summary:** dense point-level correspondence between garments of a category, learned self-supervised.
- **Could it fix WL?** Not directly. Dense correspondence on *visible* points could serve as an extra identity check
  on tracker claims, but tracker identity is not our bottleneck on VR-mid.

**A6. GarmentPile**: Wu et al. 2025, [arXiv 2503.09243](https://arxiv.org/abs/2503.09243) [V-abs]
- **Summary:** point-level affordance for retrieving one garment from cluttered piles.
- **Could it fix WL?** No. It does no state estimation of hidden layers.

**A7. MEDOR**: Huang, Lin & Held, CoRL 2022, [arXiv 2206.02881](https://arxiv.org/abs/2206.02881) [V-abs]
- **Summary:** reconstructs the full cloth mesh from a single depth image, then plans with a mesh-based learned
  dynamics model.
- **Occlusion mechanism:** reconstruction is refined at test time with self-supervised losses (consistency with the
  observed point cloud and mask) that need no ground-truth mesh. The authors found GarmentNets "not robust enough".
- **Could it fix WL?** Its test-time loss resembles our outline and in-front rules; WL needs evidence about order.
  Moderate relevance as a recipe for Rank 2: test-time refinement of the completion against current depth.

**A8. Self-supervised Cloth Reconstruction via Action-conditioned Cloth Tracking**: Huang, Lin & Held, ICRA 2023,
[arXiv 2302.09502](https://arxiv.org/abs/2302.09502) [V-abs]
- **Summary:** an action-conditioned model-based tracker produces pseudo-labels to fine-tune a mesh reconstructor in
  the real world.
- **Relevance:** the dual of our setup. Filter outputs train a per-frame estimator, which can then be fed back (Rank 2).
  It is useful for Phase 7 real data.

**A9. TRTM**: Wang, Li, Zamora & Coros, ICRA 2024, [arXiv 2308.04670](https://arxiv.org/abs/2308.04670) [V-abs]
- **Summary:** a template-based GNN reconstructs the full crumpled-cloth mesh from top-view depth, trained on more than
  120K simulated images [V-abs, secondary source]. It outputs the positions **and visibility** of every vertex.
- **Results:** it is a baseline in A10 (T-shirt MSE 6.30 vs DPM 2.76, ×10⁻¹).
- **Could it fix WL?** It is another Rank 2 candidate, and code is public (github.com/ligengen/TRTM). It is
  single-view and single-frame.

**A10. Diffusion Dynamics Models with Generative State Estimation (DPM + DDM)**: 2025, [arXiv 2503.11999](https://arxiv.org/html/2503.11999v2) [V-text]
- **Summary:**
  - The state estimator (DPM) is a conditional diffusion transformer that outputs the full mesh, conditioned on the
    partial point cloud and a template.
  - The dynamics model (DDM) is a diffusion model over 3 past states and 5 future states.
- **Occlusion mechanism:** a learned prior "imagines" hidden regions. There is no explicit layer modelling, though
  dual-layer T-shirts are used in planning.
- **Results:**
  - Simulated T-shirt state MSE (×10⁻¹): DPM 2.76, TRTM 6.30, Transformer 9.12, GarmentNets 18.6, MEDOR 21.0.
  - Real T-shirt Chamfer: DPM 2.17 vs TRTM 3.18.
  - Real T-shirt task success with DDM+DPM: 8/10.
  - No uncertainty estimates.
- **Could it fix WL?**
  - As a per-frame estimator, yes, the same as Rank 2.
  - Because it is generative, several samples can seed members on alternative layers. This is the R2 idea in the
    other note.

**A11. ClothCode**: 2026, [arXiv 2610.14200](https://arxiv.org/html/2610.14200) [V-text]
- **Summary:**
  - 128 patch tokens (residual vector quantisation) per garment.
  - Masked generative transformers handle state estimation from a point cloud and dynamics prediction (3 context
    configurations, 10 future).
  - Re-estimated in every closed-loop cycle.
- **Results:**
  - State-estimation error 26.6% lower than UniClothDiff (fabric 0.890 vs 1.384 cm).
  - Real fold/flatten success: 56.7% → 78.9%.
  - Free-rollout error is much larger than with oracle context (1.822 vs 0.730 cm), i.e. error accumulates, as in our
    system.
- **Could it fix WL?** Same role as A10. Its explicit admission of rollout drift supports re-observing from depth every
  frame (Rank 2).

**A12. ClothAtlas**: Lundell et al. 2026, [arXiv 2610.16293](https://arxiv.org/abs/2610.16293) [V-abs; see also `research_notes/clothatlas_2610.16293.md`]
- **Summary:** a graph-conditioned flow-matching model samples full configurations for each canonical mesh in a
  library and ranks them by fit to the observation.
- **Results:**
  - Identifies 15/22 garments from a self-occluded view, against 8/22 for a deterministic estimator.
  - Grasp-target localisation error 17.0 → 8.3 cm on occluded targets.
- **Could it fix WL?** It is the clearest published evidence that **sample-then-rank beats a deterministic estimate
  under self-occlusion**. That supports injecting generative samples into the ensemble rather than more inputs to one
  model. Same role as R2 / Rank 2.

**A13. ClothCast**: Hu et al. 2026, [arXiv 2611.29369](https://arxiv.org/abs/2611.29369) [V-abs]
- **Summary:** one RGB-D frame is lifted to a **layered point set with "hypothesized occluded layers"**.
  - Points move with a blended rigid prior from the gripper poses.
  - A video-diffusion point-flow model predicts the residual.
  - A hand-designed settling step replaces learned motion after release.
- **Results:**
  - Visible-surface Chamfer 14.0 vs 35.6 mm against Flex-π.
  - In the ablation, the rigid prior alone beats both geometry baselines.
- **Could it fix WL?** Two ideas carry over: the rigid-carry prior plus a "settle after release" rule (Rank 4), and
  layers as explicit objects. Our failed held-vertex test was a model *input*. ClothCast instead uses the gripper as a
  *motion prior* on the carried region. This is untested for us, but expected to be small, since short horizons are
  already good.

**A14. CloSE**: 2025, [arXiv 2504.05033](https://arxiv.org/html/2504.05033) [V-text]
- **Summary:** a shape-agnostic fold-state descriptor, using directional Gauss linking integrals between border edges
  arranged on a disk, giving corner positions and fold-line coordinates.
- **VR-Folding:** it uses the dataset (3,083 first folds, 2,253 second folds). Fold detection fails in 4% of first
  folds and 10% of second folds, due to border-extraction failures or poorly executed folds. The paper does not call
  these dataset annotation errors.
- **Could it fix WL?** Not directly, because it is computed from the full mesh. Two uses:
  - as a compact **fold-hypothesis parametrisation** for 5b (fold line plus which side);
  - its failure statistics are a useful warning: about 10% of VR-Folding second folds are "improper". Expect 5b's
    fold grammar to miss those.

**A15. Learning a General Model: Folding Clothing with Topological Dynamics**: 2025, [arXiv 2504.20720](https://arxiv.org/html/2504.20720) [V-text]
- **Summary:** a heterogeneous graph of regions, crease endpoints and sleeve nodes.
  - **Mask2Former segments "body without occlusion / with one layer of occlusion / with two layers"**.
  - Rules join occluded regions through crease nodes.
  - CoTracker3 tracks the visible nodes.
  - Two GNNs give prediction and history-based correction.
- **Results:** qualitative only. Tested on jackets, with 280 labelled images.
- **Could it fix WL?** It is the only garment paper that **observes layer count per pixel**. This is the basis of
  Rank 3. Its "corrective model from history" is the same idea as R1.

**A16. Beyond Static Perception (temporal VLM for cloth folding state)**: 2025, [arXiv 2505.07600](https://arxiv.org/abs/2505.07600) [V-abs]
- **Summary:** temporal context resolves fold-state ambiguity under self-occlusion.
- **Relevance:** supporting evidence that layer decisions live in history (R1). It is not an estimator we can use.

### B. Structure-preserving and physics-based registration

**B1. Tracking Deformable Objects with Point Clouds**: Schulman, Lee, Ho & Abbeel, ICRA 2013, [paper](https://rll.berkeley.edu/tracking/paper.pdf) [V-text]
- **Summary:** EM over a physics simulation.
  - Point-to-node responsibilities are a Gaussian mixture.
  - The prior is exp(−potential energy / η), with infinite energy for disallowed states such as overlapping solids.
- **Occlusion mechanism:** a per-node visibility variable v_k from ray-casting against modelled objects, or when the
  depth image holds a point at least 3 cm in front. Occluded nodes get zero prior responsibility.
- **Results:**
  - 2–3 cm mean error on human towel folding.
  - Failures **only when one cloth region occluded another**.
  - Rope failures were wrong over/under crossings.
- **Could it fix WL?**
  - Its visibility rule is what we already have.
  - Its documented failure is exactly our failure, which confirms that visibility plus physics alone does not solve it.
  - The 3 cm margin idea gives Rank 5.

**B2. CDCPD: Occlusion-robust Deformable Object Tracking without Physics Simulation**: Chi & Berenson, IROS 2019, [arXiv 2101.00733](https://arxiv.org/abs/2101.00733) [V-abs]
- **Summary:** coherent point drift (CPD) plus locally linear embedding (LLE) regularisation, with a visibility prior on
  Gaussian components and stretching constraints.
- **Could it fix WL?** No. It is a structure regulariser (family b).

**B3. CDCPD2: Tracking Partially-Occluded Deformable Objects while Enforcing Geometric Constraints**: Wang,
McConachie & Berenson, ICRA 2021, [arXiv 2011.00627](https://arxiv.org/abs/2011.00627) [V-text]
- **Summary:** adds three things to CDCPD:
  - a user-defined motion model inside the regulariser;
  - convex constraints against self-intersection and obstacle penetration;
  - gripper constraints.
- **The key constraint (eq. 23):** for every pair of non-adjacent edges whose closest points are within s_check in the
  previous estimate, require

  (p_near,i − p_near,j) · (p^prev_near,i − p^prev_near,j) / ‖p^prev_near,i − p^prev_near,j‖ > s

  where s ≈ object thickness.
- **Results:** in simulation the free rope end stays the right length under occlusion, while CDCPD and CPD+Physics
  shrink. Cloth draped on a cylinder does not penetrate it. Quantitative results are given as plots only.
- **Could it fix WL?** **Yes, for errors that build up.** Eq. 23 is a *side-order memory*, exactly what tethers lack.
  This is Rank 1, and the test is given there.
  - Caveat: CDCPD2 applies it to one estimate. We must apply it per member, after both forecast and analysis, using
    each member's own previous state.

**B4. Structure Preserved Registration (SPR)**: Tang & Tomizuka, IJRR 2018/2019 [cited in CDCPD2's references (V-text); not opened]
- **Summary:** CPD with local-structure (LLE) and global coherence terms.
- **Could it fix WL?** No. It is family (b).

**B5. GLTP and MultiDLO**: Xiang, Dinkel et al., [arXiv 2310.13245](https://arxiv.org/abs/2310.13245) [V-abs]
- **Summary:** CPD plus LLE topology preservation. MultiDLO uses **geodesic** distance so that entangled ropes stay
  distinct.
- **Could it fix WL?** We already use geodesic localisation, so there is nothing new here.

**B6. TrackDLO**: Xiang, Dinkel et al., RA-L 2023, [preprint](https://jingyi-xiang.github.io/assets/pdf/trackdlo.pdf), [code](https://github.com/RMDLO/trackdlo) [V-abs]
- **Summary:**
  - Velocities of occluded nodes are inferred from visible nodes by motion coherence theory.
  - Geodesic instead of Euclidean node-influence kernels handle self-crossing ropes, where CDCPD and GLTP failed.
- **Could it fix WL?**
  - The geodesic kernel is already in our localisation.
  - The motion-coherence velocity for hidden nodes is a drift-free kinematic prior (Rank 4).
  - It does not decide crossing order.

**B7. UPETrack**: 2025, [arXiv 2512.09283](https://arxiv.org/html/2512.09283v1) [V-abs title/snippet]
- **Summary:** unidirectional position estimation for occluded rope nodes, with no physics.
- **Could it fix WL?** No. Ropes have no layers in our sense.

**B8. UniStateDLO**: 2025, [arXiv 2512.17764](https://arxiv.org/abs/2512.17764) [V-abs]; predecessor Lv et al., [arXiv 2210.01433](https://arxiv.org/abs/2210.01433) [V-abs]
- **Summary:** diffusion-based state estimation and tracking of ropes from partial point clouds, covering self-occlusion
  and self-intersection. Trained in simulation and transferred zero-shot to real.
- **Could it fix WL?** It is the rope analogue of Rank 2 / R2: a generative estimate per frame rather than filtering.
  The paper text was not read, so how it represents crossing order is unknown.

**B9. HANDLOOM**: 2023, [arXiv 2303.08975](https://arxiv.org/abs/2303.08975) [V-abs]
- **Summary:** autoregressive cable tracing plus a **crossing over/under classifier**. Handles more than 25 crossings.
- **Results:**
  - Tracing accuracy 80% per cable with identical cables.
  - 77% for single-cable trace plus knot detection.
  - No separate crossing-classification accuracy in the abstract.
- **Could it fix WL?**
  - **Conceptual template:** treat layer order as a separate classification read from local image evidence at each
    overlap, not something regressed by the dynamics.
  - For cloth, the equivalents are a layer-count or top-layer-identity classifier at overlaps (Rank 3), feeding 5b.

**B10. DeformGS (MD-Splatting)**: Duisterhof et al. 2023/24, [arXiv 2312.00583](https://arxiv.org/abs/2312.00583) [V-abs]
- **Summary:** a 4-D Gaussian deformation field with isometry and momentum regularisers. Multi-view, with shadow
  modelling.
- **Results:** 3.3 mm median tracking error on a 1.5 × 1.5 m textured cloth.
- **Could it fix WL?** No. It needs multi-view and texture, and it is offline. The isometry regulariser is family (b).

**B11. Cloth-Splatting**: Longhini et al., CoRL 2024, [arXiv 2501.01715](https://arxiv.org/abs/2501.01715) [V-abs]
- **Summary:** prediction (an action-conditioned GNN on a mesh) followed by an update (a Gaussian-splatting RGB render
  loss), framed as Bayesian filtering. It is not real-time.
- **Could it fix WL?**
  - It is the architecture closest to ours, but with a single estimate.
  - A photometric update only constrains the visible top layer. For textured VR-Folding, our tracker already gives that.
  - Low expected gain.

**B12. DLO-Splatting**: 2025, [arXiv 2505.08644](https://arxiv.org/abs/2505.08644) [V-abs mention]
- **Summary:** the same predict-update scheme as B11 for ropes.
- **Could it fix WL?** Not assessed further.

**B13. PhysTwin**: Jiang et al. 2025, [arXiv 2503.17973](https://arxiv.org/abs/2503.17973) [V-abs]
- **Summary:** spring-mass physics plus a generative shape model plus Gaussian splats. It is fitted by inverse
  optimisation from sparse videos and claims high-fidelity reconstruction "even from partial, occluded" views.
- **Could it fix WL?**
  - It improves the physics prior and material parameters. Our perfect-motion floor says the motion is not the
    bottleneck.
  - The generative shape-completion stage is family (d).
  - Low.

**B14. Spring-Gaus**: Zhong et al., ECCV 2024, [arXiv 2403.09434](https://arxiv.org/abs/2403.09434) [V-abs]
- **Summary:** spring-mass 3-D Gaussians for elastic objects; system identification from multi-view video.
- **Could it fix WL?** Low, for the same reasons as B13.

**B15. PhysGaussian**: Xie et al., CVPR 2024, [arXiv 2311.12198](https://arxiv.org/abs/2311.12198) [U]
- **Summary:** MPM simulation embedded in 3-D Gaussians. It is forward simulation, not estimation.
- **Could it fix WL?** Not relevant.

**B16. Dynamic 3D Gaussians**: Luiten et al., 3DV 2024, [arXiv 2308.09713](https://arxiv.org/abs/2308.09713) [U]
- **Summary:** persistent per-Gaussian identity across time with local-rigidity losses. Multi-view, dense camera rigs.
- **Could it fix WL?** No. Layers hidden from all cameras are unconstrained.

**B17. DiffCP and DiffCloud**: [arXiv 2311.05141](https://arxiv.org/abs/2311.05141) [V-abs]; [arXiv 2204.03139](https://arxiv.org/abs/2204.03139) [V-abs]
- **Summary:** differentiable-simulation real-to-sim parameter identification for cloth from RGB-D or point clouds.
  DiffCP also reports improved pose-estimation accuracy.
- **Could it fix WL?** No. They tune physics parameters, not layer state.

**B18. DiffCloth**: Li et al., TOG 2022, [arXiv 2106.05306](https://arxiv.org/abs/2106.05306) [U]
- **Summary:** a differentiable cloth simulator with dry frictional contact.
- **Could it fix WL?** Not directly. A contact-aware simulator would preserve layer order (as in B3) but is costly.

### C. Learned dynamics for deformables with partial observations

**C1. VCD (Visible Connectivity Dynamics)**: Lin, Wang, Huang & Held, CoRL 2021, [arXiv 2105.10389](https://arxiv.org/abs/2105.10389) [V-abs]
- **Summary:** dynamics are learned on **visible** points only, with an edge model that infers which visible points are
  connected along the mesh.
- **Could it fix WL?** No. It sidesteps hidden particles. Its connectivity classifier, which separates "near in 3-D"
  from "connected on the cloth", is the visible-point version of the layer problem. It could flag tracker claims that
  jump layers, but tracker identity is not our main issue.

**C2. Dynamic 3D Gaussian Tracking for Graph-Based Neural Dynamics (GBND)**: Zhang, Zhang & Li 2024, [arXiv 2410.18912](https://arxiv.org/abs/2410.18912) [V-abs]
- **Summary:** dense multi-view Gaussian tracking gives particle trajectories for training a GNN dynamics model.
- **Could it fix WL?** No. The abstract does not mention occlusion handling.

**C3. AdaptiGraph**: Zhang et al., RSS 2024, [arXiv 2407.07889](https://arxiv.org/abs/2407.07889) [V-abs]
- **Summary:** graph-based dynamics conditioned on material properties, with online property fitting.
- **Could it fix WL?** No.

**C4. PGND (Particle-Grid Neural Dynamics)**: Zhang et al., RSS 2025, [arXiv 2506.15680](https://arxiv.org/abs/2506.15680) [V-abs]
- **Summary:** particles plus a fixed grid. Argues graph message passing is fragile under partial observation, and does
  best with limited views.
- **Could it fix WL?** Possibly as a more robust motion model. But Step 4 shows motion-model changes barely move WL.
  Low.

**C5. ParticleFormer**: Huang et al., CoRL 2025, [arXiv 2506.23126](https://arxiv.org/abs/2506.23126) [V-abs]
- **Summary:** our motion-model backbone. A transformer over points, trained with Chamfer loss plus a Hausdorff
  approximation directly on point-cloud streams.
- **Could it fix WL?** Its Chamfer training ignores identity, so it does not care about layer order. That matches our
  finding that the model does not use identity inputs.

---

## 4. Verification gaps
- **Not opened at all:** Tang & Tomizuka SPR, ClothFunnels, PhysGaussian, Dynamic 3D Gaussians and DiffCloth.
- **No checked numbers:** UniStateDLO and HANDLOOM crossing-classifier accuracy.
- **Unclear availability:** whether code or weights for Guided Deformation Prior (2405.10934) are released.
- **Comparison with VR-Folding papers:**
  - Their D_corr is in cm over all vertices. Our 0.67 is in particle spacings over hidden particles only.
  - A comparison needs our spacing in cm and an all-vertex version of our metric. I did not find the spacing in cm in
    the repo docs.
