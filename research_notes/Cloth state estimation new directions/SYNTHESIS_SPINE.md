# Synthesis spine (coordinator) — the conclusions every deliverable must be consistent with

Written 3 Dec 2026 after round 1 (8 researchers + prior-idea inventory), part of round 2, and own diagnostics N1–N6.
Writers: expand from the notes in this folder; do not contradict this spine without stating the evidence, and if you
find the evidence contradicts it, say so explicitly in your document (that is welcome).
Source files in this folder: 00_project_brief, lit_recent_cloth_state, lit_recent_sweep_round2 (if present),
physics_mechanics, physics_simulators_round2, manipulation_task_state, manipulation_round2 (if present),
data_assimilation_model_error, distributional_dynamics_hybrid_filters (if present), cross_domain_deformable_tracking,
topology_folding_representations, datasets_benchmarks, learning_world_models, prior_ideas_inventory, own_diagnostics.

## A. What the problem actually is (answers to the user's Final Objective Q1–Q2)

1. **Scientific nature.** Recursive estimation of a high-dimensional, partially observed, contact-rich dynamical
   system whose hidden part (buried, carried cloth) is driven by inputs that are themselves unobserved (how each
   buried patch is dragged, slides, buckles). Formally: a hidden Markov model where the hidden sub-state's dynamics
   are under-determined by the observation history — an *identifiability / observability* problem in the forecast,
   not an estimation-algorithm problem.
2. **Measured anatomy (VR-Folding, our GT):** hidden error ≈ isotropic scatter whose size is ~14% of the distance the
   cloth was carried while hidden (N3: β = 0.98–0.99, no bias; growth exponent 0.89 ≈ motion's 0.80; across-track
   error > along-track). All 48 members share it (same model, same inputs) → it looks "systematic" per episode but is
   not a correctable average bias.
3. **What the observations contain about the buried motion: almost nothing at estimation time** (but the filter
   also throws away context it does have: N7 — estimating only the particles visible at the first frame costs
   6.7–13.8% in a perfect-observation rollout). Evidence chain:
   - buried cloth does not move with the cloth on top of it (N1: oracle kinematic transfer 1.25 vs filter 0.84;
     N6: relative motion ≈ 60% of own motion, flat in hand acceleration — not friction slip);
   - moving hidden particles rarely share a rigid motion with ≥ 3 visible particles anywhere on the garment (N2:
     2–11% tracked, 8–29% any visible);
   - earlier: tethers −4.4% bound, ARAP/Kabsch/twins/gripper anchor ≤ few %, identity inputs no gain, oracle
     held-particle input no gain, smoothing ceiling −1.9% (19% ever reappear).
   - consequence: every exact Bayesian update leaves the hidden configuration where the forecast puts it; only the
     forecast/prior, new measurements, or actions can change it.
4. **Fundamental limits (separate from implementation limits):**
   - L1 buried-motion information absent from the camera stream at the time it matters (above);
   - L2 layer order from a top view is ambiguous even with a perfect tracker in 13–52% of folded states of a
     grid sheet with 1–4 simple folds (topology note, own enumeration; stamp-folding counts match OEIS A000136);
     the fold *history*, if observed, makes it unique;
   - L3 real cloth is not deterministic: repeated identical robot actions give 1.2–118 mm spread, 55–118 mm for light
     cloth in dynamic folds (cloth-var, arXiv 2610.10801, preprint); calibrated simulators miss real markers by
     37–94 mm. A deterministic simulator benchmark (VR-Folding) cannot show this floor;
   - L4 certification: only revealed points can be scored online (19%); never-revealed points can only be
     certified by priors or extra sensors;
   - L5 the benchmark's own physics is unvalidated: VR-Folding = Unity + Obi PBD (CVPR 2023 §3.1); public VR-Garment
     code (not confirmed as the released-data recorder): cloth-cloth µs 1.0 / µk 0.6 (verified), 8-particle kinematic
     pinch, plastic bending creep, 1700-particle remesh. The researcher's claim "gravity 3 m/s² for every task" was
     CHECKED and is WRONG: −3 m/s² only during loading/randomisation and an automatic grasp routine, then reset to
     −9.81 ("gravity restored"); see own_diagnostics.md verification note. No study validates simulated buried layers
     against real measurements.
5. **Benchmark vs real problem.** VR-Folding is the best available proxy but (i) deterministic, (ii) unvalidated
   buried-layer physics, (iii) top-down simulated camera; and the project's own sim→real evidence (RGBench) shows the
   T-shirt model does not transfer to other garments (41% plain reappearance; 90% on moved points). Several
   conclusions about *buried motion* (N1, N6) are therefore statements about Obi, not cotton.

## B. What the community knows (Q3) — headline facts to carry
- No published method runs a long-horizon recursive filter with calibrated per-point uncertainty for hidden cloth;
  none reports hidden-only error on real human motion; no public real dataset has folds + actions + hidden-layer GT.
- Closest prior art (must be cited, novelty claims adjusted): ClothCast (2611.29369, Nov 2026, preprint) — layered
  depth image with up to 3–4 hidden layers + gripper-rigid motion prior + learned diffusion residual (rigid prior alone
  21.2 mm → 14.5 mm with residual; hidden-layer points 15.2 mm; carries hardest; no persistent state, no
  uncertainty). ClothCode (2610.14200), UniClothDiff, DefO-Flow (2612.03960, layer-order penalty), ClothAtlas,
  Guided Deformation Prior (best VR-Folding Dcorr 2.36 cm).
- Liver surgery (Heiselman et al. 2024 sparse-data challenge): best methods estimate the hidden *cause* (≈20 boundary
  force controls) not hidden points; 3.08 mm vs rigid 3.77 mm (deformable only ~18% better than rigid); averaging two
  unrelated physics models 2.93 mm; learned V2S-Net 7.55 mm → same pattern as ours (multi-model helps; sim-trained
  learner loses to tuned models).
- Data assimilation: multi-physics ensembles reduce error mostly by bias diversity + spread (Meng & Zhang 2007);
  model-space bias correction wins in data-sparse regions (Li et al. 2009) — but N3 shows we have no average bias to
  correct; learned increment correction fails where nothing is observed (Farchi et al.).
- Video world models fail occlusion permanence (IntPhys 2: V-JEPA 2 57.5%, humans 96.4%).
- Ensemble diversity: data/representation differences decorrelate more than seeds (Gontijo-Lopes et al. 2022).
- Manipulation systems that work do not estimate hidden state; they act on visible correspondence with confidence
  gating and recovery (CoRL 2025 in-air system, FoldBack, pi0). Touch counts layers in the gripper (ReSkin: 1 layer
  0.999, 2 layers 0.866, 3 layers 0.478; DenseTact rubbing 98.2%) but does not locate buried cloth.

- **Does hidden state matter for the task? Yes, for model-based folding** (manipulation_round2.md): MEDOR normalised
  improvement visible-only 0.391 → estimated full mesh 0.651 → GT mesh 0.800 → GT mesh + GT dynamics 0.870;
  simulator-in-the-loop preprint 2606.24552: weaker estimator drops towel folding 9/10 → 6/10 and 8/10 → 3/10;
  Cloth-Splatting half-fold error 7.3 open-loop / 1.2 refined / 0.8 oracle (×10⁻³ MSE). No published noise-sweep curve
  of success vs estimation error exists. Working folding systems avoid hidden state by first making cloth visible
  (canonicalise / fling / rotate / hang); grasp failures dominate their failure counts (FlingBot 100% of real
  failures; Doumanoglou 2014 15/22). Named hidden-layer failures are about LAYER COUNT / ORDER AT THE GRASP POINT
  (FlingBot half-fold looks unfolded; UniFolding endless two-layer grasp loop; SSFold 100% → 83%/67% multi-layer) —
  not the in-plane drift that dominates our metric. Extra views: Cloth-Splatting 16.5 mm (1 view) → 9.5 (2) → 8.9 (4);
  FoldNet++ wrist cameras 96% vs 58% (sim); ActiveUMI active head camera 80% vs 40% fixed. No EIG / next-best-view
  over continuous hidden cloth geometry exists; belief-space planning for cloth exists only over small discrete states
  (Doumanoglou 2014; Monsó POMDP 70% vs 20%).

## C. What we overlooked (Q4)
1. The benchmark's physics (L5) and the determinism gap (L3): our "fundamental" findings about buried motion are
   simulator-conditional; we never checked what produced the ground truth.
2. The state excludes never-tracked surface: N1 shows kinematic transfer from ANY visible surface (incl. the back
   panel revealed by a fold) is 38% better than from tracked particles only (1.25 vs 2.02). The filter discards
   newly revealed surface. Full-garment state + correspondence for revealed surface (per-pixel canonical (panel,u,v)
   as in Guided Deformation Prior / ClothAtlas / the CoRL 2025 in-air system) is the observation we are missing.
3. Our comparison to SOTA double-counts the real-tracker penalty (inventory contradiction list); the "on par with
   SOTA" claim needs recomputation with a VR-Folding-compatible metric.
4. Metrics: no metric penalises layer errors; A3cm counts wrong-layer as correct when stacks are < 3 cm apart.
5. Several rejections were confounded (inventory §2): see-this-frame (training noise 0.029 vs real ~0.18; plumbing),
   geodesic attention (inside retrain noise, small val), free-space push (wrong direction), Tops (one round).
6. Hidden cloth is mostly garment outline (63–68%, N4); ~40–47% of grasp targets are hidden just before contact —
   the task-relevant quantity has never been measured.
7. Our metric (in-plane position of buried particles) is not what fails manipulation in the literature (layer
   count/order at the grasp point, grasp precision). An SDK aimed at manipulation should score both, and the
   MEDOR-style "swap the state, keep the planner" experiment is the missing link between our metric and task success.

## D. Solution directions (Q6–Q8) — ranked, with tier labels
Tier key: E = established/measured in our system; P = promising extension with supporting evidence;
S = speculative hypothesis; F = fundamentally different formulation.

| # | Direction | Tier | Core rationale | First falsification test |
|---|---|---|---|---|
| D1 | **Confirm + diversify the multi-model forecast ensemble** (members differing in data/representation, incl. a ClothCast-style gripper-rigid member and a physics member) | E→P | only passed method (−7.7%); ρ≈0.78 implies saturation −10–12% (M→∞) unless members decorrelate more | test-set confirmation; measure pairwise drift correlation of members; predicted M=6 −9.7% |
| D2a | **Estimate the whole garment, not only the particles visible at the first frame**: filter state = full template particle set; never-seen particles initialised from the flat template (start) or a completion prior (mid-manipulation) | **P (new, strongest cheap lead)** | N7 (perfect-observation rollout): −6.7% VR start (realistic init from template), −13.8% VR-mid (partly oracle init). Mechanism: the model was trained on whole garments; the subset removes the folded-under context | pre-registered filter test on dev: ≥ 3% VR start, mid not worse; then completion-prior init for mid |
| D2b | **Observe the revealed surface** (per-pixel canonical (panel,u,v) correspondence incl. back panel; dynamic tracker queries for newly appearing surface) | P (small) | N7: on top of D2a only −3.4% / −2.9% (p ≈ 1e-4), below its pre-registered go rule (−10%); larger on never-seen cloth itself (−16% / −27%) | only worth it for non-drifting identity / real-tracker robustness, or for estimating never-seen cloth |
| D3 | **Fold-structured hybrid state:** crease/fold graph + layer order (Akitaya constraints) + continuous residual; non-crossing side memory as the first, already go-checked instance (22–23% of hidden error) | P (non-crossing) / S (full) | layer order is the only local quantity that differs between layers; L2 says it must be tracked through history | build non-crossing (0.5–1 day); measure simple-fold model residual on VR GT before the full version |
| D4 | **Distributional forecast**: CRPS/ensemble-trained or flow-matching one-step dynamics that output scatter growing ∝ carried distance; members sampled, not copied | P/S | N3: error is unbiased scatter ~14% of carried distance → honest spread is the right target; may decorrelate members | train-time check: spread–error ratio by carried distance; filter test |
| D5 | **Task-oriented reformulation**: estimate and score what manipulation uses (next-grasp point, outline/corner positions, fold lines, layer count at a grasp, "is this region safe to grasp") with calibrated confidence; act only above confidence (gating) | F | working manipulation systems use visible correspondence + gating; N4 shows ~40–47% of grasp targets hidden just before contact | add next-grasp-point error and coverage metrics; measure gating trade-off curves |
| D6 | **Interactive / active perception**: choose reveal actions (lift a corner, small shake, regrasp, rotate) or views by expected information gain over the ensemble | F/S | information is absent passively (L1); actions create it; no cloth work does EIG over hidden configuration (open niche) | in VR replay/sim: value of a "peek" action = error drop on revealed region vs action cost |
| D7 | **New sensing**: tactile layer count at grasp; wrist camera; oblique views (N5: +10–12 points of hidden coverage from 4 obliques; below-table +3–6) | P | the only way around L1 without priors | N5-style coverage first; tactile as a layer-count observation in sim |
| D8 | **Benchmark and ground-truth reform**: hidden-only + layer-order + in-front-rate + next-grasp metrics; second simulator (ClothCastBench / own) cross-check; real invisible-marker (UV/IR) endpoint ground truth (STIR-style); repeatability-normalised error (cloth-var) | F (enabling) | L3–L5: current claims are simulator-conditional | re-run key diagnostics (N1, N6, floor test) on a second simulator |
| D9 | **Carrier / motion-mode latent state** (liver-challenge idea: estimate the hidden cause; IMM/RBPF over per-patch modes {static, hand-carried, dragged}; members allocated across modes) | S | N8: relative to the nearest moving hand, hidden steps are 44–56% ≈0 (left behind), 15–17% ≈1 (carried), 27–36% intermediate → modes exist; but N1/N2/N6: the covering layer is not a carrier and no observation picks the mode (L1) → value is in spreading members across modes (calibration, decorrelation), not in identifying them | oracle mode-label headroom (truth modes fed to the forecast) before building |
| D10 | Learned corrector (prepared), model-space bias correction, observability Gramian | P (small) / diagnostic | literature: 2–3% vs tuned baselines; N3 shows no average bias; Gramian formalises L1 | run the prepared corrector open-loop (~4 h); Gramian as a diagnostic |
| D11 | Per-garment physics twin (PhysTwin-like) as referee | low | real-cloth sim accuracy 37–94 mm (cloth-var) ≫ our 26 mm; PhysTwin needs multiview | only as a diverse ensemble member (D1) |

Not recommended (with evidence): covering-layer velocity transfer (N1), shrinkage rescaling (N3), friction-slaving
prior on VR-Folding (N6 — but re-test on real/second simulator), score-based filters as a swap (reduce to EnKF when
observations carry no hidden info; EnSF-LR 2606.28264), video foundation world models as forecasters (IntPhys 2),
smoothing/offline (19% reappear), more identity inputs to the one-step model.

## E. Combinations (Q8)
- D1 × D4: diversity by construction (members are samples of a distributional model + different-data models).
- D2 × D3: revealed-surface correspondence supplies panel/side identity → feeds layer-order bookkeeping.
- D3 × D7: tactile layer count at grasp is a direct observation of the discrete layer state.
- D5 × D6 × D4: calibrated distribution → task-confidence → choose to act or to reveal (belief-space loop).
- Conflicts: D9 assumes carried-with-carrier rigidity that N2/N6 contradict on VR-Folding; D11's accuracy is below
  what D1 needs for a referee.

## F. Prioritised next steps (Q12) — order
1. Cheap, decisive checks first (hours): D2a full-garment state inside the filter (pre-registered); D1 test-set
   confirmation + member-correlation measurement; D5 metrics (next-grasp error, gating curves); D3 non-crossing build; simple-fold-model residual on GT.
2. Benchmark validity (days): second-simulator re-run of N1/N6/floor; recompute SOTA comparison without the
   double-counted tracker penalty; VR-Folding-compatible Dcorr/A3cm.
3. Medium builds (1–2 weeks): D2 canonical correspondence net; D4 distributional dynamics; D1 diverse members.
4. Formulation shifts (weeks): D5/D6 task-oriented belief loop in sim; D7 tactile/oblique sensing simulation.
5. Real-world (needs hardware/data): invisible-marker endpoint GT; RGBench moved-point checks for every change.

## G. Honest limits of this investigation
- Most round-1 researchers had ~15–30 tool calls; many named papers were not opened (gaps listed in each note).
- Own diagnostics (N1–N8) are ground-truth / oracle / single-member rollout analyses on VR-Folding dev; none was run
  inside the full 48-member filter with a real tracker. N7's full-garment effect was found post hoc.
- N5 (views) is a crude splat model. N6 assumes 10 fps for acceleration units.
- Novelty claims are bounded by the searches recorded in the notes.
