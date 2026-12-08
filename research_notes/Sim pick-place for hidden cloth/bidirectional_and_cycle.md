# Bidirectional ("scrub the video both ways") tracking and cycle consistency for hidden cloth points

Date: 2026-12-05. Literature only: no code and no experiments were run for this note.

Source tags:
- **[FT]**: read the full text, or the relevant tables, via the arXiv HTML.
- **[ABS]**: abstract, search snippet or catalogue record only.
- **[MEM]**: from memory, not re-checked in this pass.
- **[OWN]**: my own reasoning or derivation.

Earlier notes already cover these topics, so this note does not repeat them:
- TAPNext++ re-detection numbers: `lit_generative_and_trackers.md` B1.
- BootsTAP and CoTracker3 pseudo-label recipes, and their gains: `Reinforcement learning for DOM/rl_trackers_filters.md` Q1.
- OcclusionFusion hidden-node errors: `deep_sft_isometry.md` #23.
- Fixed-lag EnKS derivation: `Cloth hidden state math deep dive/filtering_calibration_math.md` Q3.
- Measured smoother results H1–H3: `Cloth state estimation new directions/prior_ideas_inventory.md`.

## Project fact this note is judged against

- An ensemble smoother at reappearance gave **−0.1%** with realistic observations.
- The same smoother given oracle truth at reappearance gave only **−1.9%**.
- Only **19% of hidden point-frames ever reappear.**
- Any bidirectional method that gets its information from *later camera observations of the same point* is bounded by the same 19% reach.

---

## Q1. What do offline/bidirectional trackers gain on occluded points?

**Short answer.** The gains are small and not consistent, and causal trackers built with better occlusion modelling now match or beat offline ones. No paper reports an online-versus-offline split by occlusion duration.

| Evidence | Occluded-point number | Tag |
|---|---|---|
| CoTracker3 Table 2, Dynamic Replica δ_avg^occ (accuracy on occluded points), Kubric-only training | online **41.0**, offline **41.8** (+0.8) | [FT] [arXiv 2410.11831](https://arxiv.org/html/2410.11831) |
| Same table, Kubric + 15k real videos (pseudo-labels) | online **40.1** (went down), offline **42.3** (+2.2 over online) | [FT] same |
| CoTracker v1, Dynamic Replica δ_avg^occ | TAP-Net 20.0, PIPs 21.0, TAPIR 27.2, PIPs++ 28.5, CoTracker **37.6** | [FT] [arXiv 2307.07635](https://arxiv.org/html/2307.07635) |
| CoTracker v1 ablation: joint tracking (attention across tracks) vs no joint tracking | δ_occ **28.8 → 37.6**; visible δ only 62.4 → 68.9 | [FT] same |
| GenPT (Oct 2025): a **causal**, sliding-window, generative (flow-matching) tracker on TAP-Vid with an added sliding occluder, average δ_occ | GenPT 61.3 (Kubric) / 63.7 (PointOdyssey); CoTracker3 pretrained 52.9 / 53.1 (Kub+15k); best of 10 samples 65.6 (greedy), 71.3 (oracle) | [FT] [arXiv 2510.20951](https://arxiv.org/html/2510.20951v1) |
| Track-On2 (online) vs CoTracker3 offline: OA (occlusion accuracy, i.e. accuracy of the visible/hidden flag) on DAVIS / Kinetics / RoboTAP | Track-On2 92.0 / 89.6 / 93.4; CoTracker3 whole-video, real data 91.2 / 87.4 / 89.4. Track-On2 reports no δ_occ | [FT] [arXiv 2509.19115](https://arxiv.org/html/2509.19115v2) |
| DINO-Tracker (per-video test-time optimisation) | OA 87.5–89.2, "on par". Better "under high occlusion rate" (Fig. 6 shows no numbers). Limitation stated by the authors: "we do not model point trajectories *behind* occluders" | [FT] [arXiv 2403.14548](https://arxiv.org/html/2403.14548) |
| OmniMotion (global canonical volume over the whole video) | Claims to "track through occlusions". DAVIS AJ 51.7 / OA 85.3, from TAPNext's table in our earlier note. I found no occluded-only metric | [ABS] [arXiv 2306.05422](https://arxiv.org/abs/2306.05422) |
| ProTracker (2025): forward pass, then a backward pass that replaces the forward result **only where forward said occluded and backward says visible** | No ablation of the backward pass. Runs per video, about 3 min for 3,000 points over 80 frames | [FT] [arXiv 2501.03220](https://arxiv.org/html/2501.03220v2) |
| TAPNext++ (online) re-detection AJ_RD on PointOdyssey | 23.3 vs CoTracker3 21.8 vs Track-On 9.9 | [FT, earlier note] |

**What the papers say about mechanism.** CoTracker3 says offline mode "processes the entire video as a single sliding window, enabling point tracking in both forward and backward directions… helps to interpolate trajectories behind occlusions" [FT]. The operative word is *interpolate*: it needs an observation on both sides of the gap.

**Inferences [OWN]:**
1. On the one benchmark that scores occluded points directly, bidirectionality is worth about +1 to +2 δ_occ points. Better modelling inside a causal tracker is worth far more: joint tracking gave +9, and GenPT's multimodal sampling +8 to +10. On occluded points the ranking is: how uncertainty and correlation are modelled, then training data, then direction.
2. None of these benchmarks splits occlusions that end before the video does from occlusions that last to the end. For occlusions that last to the end, "offline" has nothing to interpolate towards. DINO-Tracker and ProTracker state this outright: they re-associate points after reappearance and do not estimate positions behind the occluder.

## Q2. Cycle or forward-backward consistency as self-supervision: does it give any signal for long or permanent occlusion?

**Literature:**
- **Wang, Jabri & Efros, "Cycle-consistency of time" (CVPR 2019)** [FT] [ar5iv 1903.07593](https://ar5iv.arxiv.org/html/1903.07593):
  - Cycle consistency "may not be achievable due to sudden changes in object pose or occlusions."
  - The authors add skip-cycles, and say learning can "make correspondences cycle-consistent but wrong". A static track is trivially cycle-consistent.
  - They list occlusion robustness as an open problem.
- **Shrivastava & Owens, GMRW (ECCV 2024), contrastive random walk for any-point tracking** [FT] [arXiv 2409.16288](https://arxiv.org/html/2409.16288v1):
  - Occlusion is *detected* by a forward-backward test with a 3 px threshold.
  - Quote: "It also does not have the capability to track pixels through occlusions."
  - DAVIS AJ 41.8 against TAPIR 61.3; OA 78.3 against 88.8.
- **BootsTAP** [FT, earlier note]:
  - A cycle-consistency mask drops a pseudo-label track if the student's prediction at the teacher's query frame is more than 4 px from the query.
  - Cycle consistency is used as a *filter on labels*, not as the label.
- **CoTracker3** [FT]:
  - Its multi-teacher pseudo-labels raised visible accuracy (RoboTAP δ_vis +5).
  - Occluded accuracy fell for the online student (δ_occ 41.0 → 40.1) and rose slightly for the offline one (41.8 → 42.3).
  - OA fell over repeated rounds (90.2 → 89.7).
- **Kalal, Mikolajczyk & Matas, Forward-Backward Error (ICPR 2010)** [ABS] [CTU DSpace](https://dspace.cvut.cz/handle/10467/9553): introduced forward-backward disagreement as a *failure detector* and trajectory-reliability score; it underlies Median Flow and TLD.
- **Ogawa, An & Yamashita, 3D Point Tracking with SSMs (arXiv 2609.34035, 2026)** [FT, partial]:
  - A latched forward-backward visibility rule "recovers none" of the 52–66% of ground-truth points that reappear after occlusion on the TAPVid-3D minival subsets.
  - The authors replace the rule with a learned visibility head.
  - Their refiners are non-causal and "need the whole clip in hand".

**Theory, the limit [OWN, standard smoothing algebra]:**
- Let point *i* be hidden over frames [t0, T], where T is the end of the recording, with observations y.
- The smoothed estimate is p(x_i,t | y_1:T). Over [t0, T], y contains no direct measurement of x_i.
- The only extra information beyond the filter comes through x_i's statistical coupling to observed quantities: visible neighbours, depth of the top layer, gripper.
- In an RTS/EnKS smoother, the update for x_i,t is K = C(x_i,t, y_s) C(y_s)^-1 for s > t.
- With no direct measurement of point *i*, C(x_i,t, y_s) is only the cross-covariance through the dynamics. That is exactly what the forward filter already used at time s, apart from the time-lag correlation.
- Localisation, plus the weak coupling of buried cloth to the visible surface, makes this small. That matches the measured −0.1%.
- Cycle consistency of a *model* adds nothing here:
  - A deterministic invertible motion model satisfies F⁻¹(F(x)) = x whether or not it is right.
  - Separately trained forward and backward models, both trained on the same simulator, share its bias. A consistency loss between them can only cut their disagreement (variance), not their shared error (bias).
  - The loss has a loop to close only where the point is observed again, which here is the 19% that reappear.
- **Conclusion:** for points that never reappear, forward-backward or cycle signals carry no information beyond what the filter's visible-surface coupling already supplies. I found no paper that claims otherwise. Every self-supervised cycle method I read either drops these tracks (the BootsTAP mask) or explicitly does not track through occlusion (GMRW, DINO-Tracker).

## Q3. Deformable and cloth-specific work

- **OcclusionFusion** (CVPR 2022) [FT, earlier note]:
  - Uses an LSTM-GNN that is **causal** (real-time), with per-node confidence.
  - Hidden-node error: ARAP 4.39, learned 3.75, both 3.28 mm.
  - The paper claims it beats *offline* methods on DeepDeform.
  - It is the closest analogue to our learned motion model, and it gets its hidden-region gain from learned visible→hidden propagation, not from looking ahead.
- **DeformGS (Duisterhof et al., arXiv 2312.00583)** [FT]:
  - Offline, whole-sequence, multi-camera Gaussian optimisation, with isometry and momentum (low-pass) regularisers.
  - Mean over 6 cloth scenes: MTE (mean 3-D trajectory error) 27.8 mm and δ 0.688, against an OmniMotion-oracle 10.7 mm.
  - **No occluded-versus-visible split.** The authors expect real errors to be "much larger due to … more challenging occlusions."
  - Needs multiple calibrated cameras.
- **Dynamic 3D Gaussian tracking → GNN dynamics (Zhang, Zhang & Li, CoRL 2024 [PMLR v270], arXiv 2410.18912)** [ABS/snippet]:
  - **Offline, multi-view** Gaussian tracking produces dense correspondences, which become *training data for an online GNN dynamics model* of rope and cloth.
  - Reported 3-D tracking error on cloth: about 13.1 mm against about 50 mm for CoTracker.
  - The authors note failures on textureless objects.
  - This is the closest precedent for "offline tracking as a label generator for the motion model".
- **GarmentTracking** (CVPR 2023, VR-Folding) [ABS]: online. The authors note that earlier deformable trackers cannot reconstruct occluded parts.
- **DD-AKF** (JFBI) [ABS]: an adaptive Kalman garment tracker with an occlusion reliability score. It is causal, and its venue and date are unconfirmed.
- **Garment tracking with a bidirectional refinement step:** none found in two searches.
- **Cloth fixed-lag smoothing with occluded-region results:** none found.

## Q4. Fixed-lag (delayed) versus real-time trade-offs

- **Linear-Gaussian theory** (Anderson, "Properties of optimal linear smoothing"; Moore 1973; Anderson & Moore 1979) [ABS]:
  - If the filter is exponentially stable, a lag of "several time constants" of the filter yields "practically all" of the smoothing improvement.
  - The H∞ version also saturates at a finite lag (Mirkin & Meinsma) [ABS] [ANU](https://researchportalplus.anu.edu.au/en/publications/properties-of-optimal-linear-smoothing/).
  - For a buried point the relevant "time constant" is effectively infinite, because the point is unobservable. The ceiling is therefore not a lag but the 19% reappearance reach. The oracle result of −1.9% *is* the infinite-lag ceiling.
- **CoTracker3** [FT]:
  - Online: 16-frame windows with a step of 8, so about 8 frames of built-in delay [snippet, repo].
  - Offline: whole video, memory-bound.
  - Occluded-point gap: 0.8–2.2 δ_occ.
- **TAPNext** [FT, earlier note]:
  - TAPNext-B: 5 ms worst-case latency.
  - CoTracker3 online: 80 ms.
  - LocoTrack: 2.2 to 6.6 s, because it needs the whole video.
- **Track-On2** [FT]: argues the online deficit is mostly error accumulation ("mistakes accumulate more severely"), not missing future frames, and closes it with memory.
- No paper found measures accuracy against lag for occluded points.

## Q5. Given 19% reappearance: where forward-backward can still help, and where it provably cannot

**Cannot help, by the bound in Q2 [OWN]:**
- Position estimates for buried points that never reappear (81% of hidden point-frames). Any method, offline or not, conditions on the same camera data.
- Self-supervised cycle losses on the motion model for those points: nothing closes the loop.
- Bigger smoothing windows: the oracle ceiling is already measured at −1.9%.

**Can plausibly help, ranked by evidence:**
1. **Re-identification pseudo-labels on real folds (a teacher-student set-up).**
   - Run an offline, bidirectional teacher (CoTracker3 offline, or TAPNext++ run forward and on the reversed video) on unlabelled real recordings.
   - Keep only labels that pass a forward-backward check (BootsTAP: 4 px), then fine-tune the online tracker.
   - Literature gain: +5 AJ in the manipulation domain, mostly on *visible* points. Occluded-point gain is about 0 to +2 δ_occ (CoTracker3).
   - This fits the tracker's measured weakness (re-ID 35–44%), but expect a small effect on the headline metric.
   - Risk: the 2026 SSM paper shows that a naive forward-backward visibility rule throws away all reappearing points. Use a learned or non-latched check.
2. **Bridge supervision for the motion model on real data (the 19%).**
   - A hidden stretch with an observed start and an observed reappearance gives a two-ended target. Train the motion model so the ensemble rolled out from the start lands on the reappearance point.
   - Shape the loss over the stretch, e.g. as a likelihood of the endpoint only.
   - This is the only real-data supervision for hidden motion that exists without truth. It covers hidden stretches that end, which are probably shorter and shallower than permanent burial, so the mix shifts.
   - Precedent: Zhang et al. 2024, where offline tracking supplies labels for an online GNN.
   - Label noise follows tracker re-ID quality, so filter it with forward-backward error.
3. **Calibration and gating.**
   - Use forward-backward error (Kalal 2010) per observation as a feature for observation noise (R) and for the sceptical gate.
   - Offline reappearance residuals are the only truth-like check of hidden uncertainty on real data. The project already uses them (pre-gate claims). Scrubbing backwards adds more checkpoints only at the same 19% of events.
4. **Offline "best estimate" product mode.** If the SDK offers a post-hoc mode, expect about −0.1% to −1.9% at most. It is not worth building for accuracy, though it is cheap given the EnKS derivation already on file.
5. **Representation over direction.** The bigger occluded-point gains in the literature come from correlated or joint modelling (CoTracker +9 δ_occ) and from multimodal posteriors (GenPT +8 to +10). This points towards a better visible→hidden coupling or a multimodal hidden prior, both causal, not towards scrubbing.

## Gaps and caveats

- No paper reports occluded accuracy split by "occlusion ends before the video does" versus "lasts to the end". This is the split that matters for us.
- OmniMotion was checked at abstract level only.
- The Zhang et al. 2024 figures come from snippets.
- The Anderson/Moore results come from abstracts.
- GenPT's δ_occ uses an *artificial* sliding occluder, not self-occlusion.
- The CoTracker3 δ_occ differences (≤2.2 points) come from one benchmark, Dynamic Replica, with no variance reported.
