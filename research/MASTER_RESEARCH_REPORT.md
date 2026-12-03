# Buried cloth hides its own motion: master research report

**Date:** 3 Dec 2026. **Project:** `D:\Perception`: estimating the hidden state of cloth during folding and manipulation. The end goal is a testing SDK for deformable-object manipulation.

**What this is.** This is the main document of the research package. It answers the user's question and the 12 final questions (§13). The detail lives in the sibling files: `RESEARCH_LANDSCAPE.md`, `POTENTIAL_SOLUTIONS.md`, `MATHEMATICAL_ANALYSIS.md`, `LITERATURE_DATABASE.md`, `RESEARCH_EVIDENCE.md`, `EXPERIMENTAL_ROADMAP.md`, `PRIOR_RESEARCH_REEVALUATION.md`, `RESEARCH_INDEX.md` and `CONTINUATION.md`. Some of these may still be in progress.

**Sources.** Every number comes from one of these:
- the research notes in `research_notes/Cloth state estimation new directions/`, cited by file name (for example `own_diagnostics.md` N3);
- the project files `research_notes/DEEP_RESEARCH_REPORT.md` (DRR), `PROJECT_REVIEW.md` and `SDK_DESIGN.md`;
- a paper, cited by arXiv id or venue plus table, with the link the notes give.

No number was produced for this report except simple arithmetic on quoted numbers. Those are marked [D].

**Evidence labels.** Each important number carries one of these:

| Label | Meaning |
|---|---|
| **[M]** | Measured in this project, on our data |
| **[P]** | Published by others. [PR] = peer-reviewed venue; [PP] = arXiv preprint with no venue stated |
| **[D]** | Derived here or in the notes, by calculation or enumeration |
| **[A]** | Assumed, or a proposed rule that has not been tested |

**Units and metrics, defined once.**
- **Hidden error** is the distance between the estimated and true position of hidden particles. It is measured in particle spacings. 1 spacing ≈ 4 cm (3.2–4.2 cm, median ≈ 4 cm; `own_diagnostics.md`). Lower is better.
- **Headline** means the project statistic: the median over episodes of each episode's hidden error. The diagnostics N1–N8 instead use the **mean over hidden particle-frames**. That runs about 0.1–0.15 spacings higher (DRR §11). The two must not be compared directly.
- **cov95** is the share of true positions that fall inside the estimate's 95% range. The target is 0.95.
- **VR start** and **VR-mid** are the two VR-Folding protocols. Tracking starts from the flat garment, or at 40% of the video when the garment is already half folded.
- **dev** is 70 held-out T-shirts.
- **Real tracker** means TAPNext++ point tracks plus our "sceptical" gating layer (GRF).
- A **go rule** is a pass threshold written before the run.
- An **oracle** run uses ground truth somewhere a deployed system could not.

---

## 0. Summary

**The answer in one paragraph.** Estimating hidden cloth is a recursive estimation problem with an identifiability gap. The cloth that matters, buried under folds and carried by the hands, moves 2.6–5.5 spacings while hidden. The camera stream carries almost no information about that motion at the time it happens. So no update rule can fix it. Only a better prior (the forecast), new measurements, or actions that reveal cloth can. Our filter already follows most of the carried motion. What remains is roughly unbiased scatter, about 14% of the distance carried, and all members of the ensemble share it. The wider community has not solved this either. No published method reports calibrated hidden-cloth uncertainty or hidden-only error on long sequences. Systems that fold cloth well avoid hidden state: they first make the cloth visible. Three things now look worth doing:
- **Cheap, measured levers:** a diverse multi-model forecast ensemble, and putting the whole garment in the filter state.
- **One structural lever:** layer-side (non-crossing) memory, which passed its go-check.
- **Reformulations:** task-oriented outputs, active reveal, and new sensing. These change what is possible, not just how well we do the current task.

Two warnings apply to all of it. First, our benchmark's buried-layer physics (Obi PBD) is unvalidated. Second, real cloth is not deterministic. So several of our "fundamental" findings are statements about the simulator. A second simulator and real endpoint ground truth are needed before any of them is called fundamental.

**The numbers that matter most.**

| # | Number | Label, source |
|---|---|---|
| 1 | Best realistic system: 3-model ensemble, **VR-mid 0.620 vs 0.672 (−7.7%, p = 0.0005); VR start 0.612 vs 0.640 (−4.4%, p = 7·10⁻⁷)**; dev only, test set pending | [M] DRR §5 |
| 2 | Hidden error is **unbiased scatter**. The regression slope of true on predicted carried motion is **β = 0.988 / 0.979**. Excess error is **~14% of the distance carried** | [M] `own_diagnostics.md` N3 |
| 3 | The covering cloth does **not** carry buried cloth in VR-Folding. Oracle kinematic transfer from visible cloth scores **1.25 vs filter 0.84**. Moving hidden particles share a rigid motion with ≥ 3 tracked visible ones in only **2–11%** of cases | [M] N1, N2 |
| 4 | Putting the **whole garment** in the state, instead of only the particles visible at frame 0: **−6.7% VR start** (realistic initialisation) / **−13.8% VR-mid** (partly oracle initialisation). Single-member, perfect-observation rollout; found post hoc | [M] N7 |
| 5 | Only **19%** of hidden particle-frames ever reappear. Even an oracle smoother gains only **−1.9%** | [M] DRR §4 #8 |
| 6 | Layer order stays ambiguous in **13–52%** of grid-sheet states with 2–4 simple folds, **even with a perfect tracker**. Seeing the fold history makes it unique | [D] `topology_folding_representations.md` Q2 |
| 7 | Real cloth repeats identical robot actions with **1.2–118 mm** spread. Calibrated simulators miss real markers by **37–94 mm** | [P][PP] cloth-var, arXiv 2610.10801 |
| 8 | Hidden state matters for model-based folding. MEDOR normalised improvement: visible-only **0.391** → estimated full mesh **0.651** → ground-truth mesh **0.800** | [P][PR] MEDOR, RSS 2022, Table I |

**The 12 questions in one line each** (full answers in §13).

| Q | Short answer |
|---|---|
| 1 Nature | Recursive estimation of a high-dimensional, contact-rich, partially observed system. The hidden part is driven by unobserved inputs, so the hard part is an observability problem in the forecast. |
| 2 Obstacles | L1 no buried-motion information at estimation time; L2 layer order is ambiguous from a top view; L3 real cloth is stochastic; L4 never-revealed points cannot be certified; L5 the benchmark's physics is unvalidated. |
| 3 Community | Generative per-frame completers and forecasters exist. None filters hidden cloth with calibrated uncertainty. Working robots avoid hidden state. Surgery estimates hidden causes. Data assimilation (DA) gains come from diverse models. |
| 4 Overlooked | The benchmark's physics; the never-tracked surface (whole-garment state); a double-counted SOTA comparison; metrics blind to layers; confounded rejections; the task relevance of our metric. |
| 5 Formulations | Whole-garment state; distributions or equivalence classes; task-oriented state; fold-structured hybrid state; motion-mode latent; interaction as an information source; benchmark reform. |
| 6 Solutions | D1–D11 (§7). |
| 7 Strong foundations | D1 multi-model ensemble (measured plus DA theory); D3 non-crossing (go-check plus origami theory); D2a whole garment (measured in a rollout); D7 sensing (published gains). |
| 8 Combinations | D1×D4 (diversity by construction), D2×D3, D3×D7, D5×D6×D4 (belief loop), D8 with everything. |
| 9 Realistic | Within days: D1 confirmation, D2a, non-crossing, task metrics, Dcorr score, Gramian. Within weeks: D4, canonical map, second simulator. Hardware needed: real ground truth, tactile. |
| 10 Novelty | Calibrated long-horizon hidden-cloth filtering; hidden-only and layer metrics; expected-information-gain reveal over a cloth belief; a fold-state filter; a success-vs-hidden-error curve. Each comes with its search basis (§11). |
| 11 Discriminating experiments | In-filter D2a; member drift correlation; oracle mode labels; simple-fold residual; second-simulator re-run; Gramian projection; state-swap task test (§12). |
| 12 Next | Cheap decisive checks (hours), then benchmark validity (days), then medium builds (weeks), then formulation shifts, then real ground truth (§12). |

---

## 1. Problem formulation

### 1.1 What is observed and what is hidden

The system sees:
- one RGB-D camera (top-down in simulation, tilted ~60° on real data);
- the hand or gripper positions;
- a template mesh at frame 0.

It must estimate 225 cloth particles (675 coordinates) plus calibrated uncertainty (`00_project_brief.md`). Formally, the state is x = (x_v, x_h), the visible and hidden particles. The observation is y_t = H_t x_t + ε. H_t selects the particles that are visible and tracked; about 40–60% of particles are visible (`data_assimilation_model_error.md`). The hidden marginal is updated **only** through the forecast's coupling between hidden and visible particles (DRR §3.1).

| Quantity | Observable from one top camera? | Needed for manipulation? | In today's filter state? |
|---|---|---|---|
| Observed geometry (top surface) | Yes, up to tracker identity errors (real tracker re-identifies 35–44% of points that moved while hidden [M] NSR Step 2) | Yes: grasp targets on visible cloth | Yes |
| Hidden geometry (buried, folded-under cloth) | No: only stack thickness and outline bound it | Partly: grasp targets are hidden just before contact in **40–47%** of grasps [M] N4; the full mesh helps planners (MEDOR [P]) | Only particles visible at frame 0 (N7) |
| Material configuration (which material point is where: the map φ from garment coordinates to space) | Only for visible, correctly identified cloth | Yes, for correspondence-based folding (canonical-template systems) | Implicitly (particle identity) |
| Layer order (which layer is above which, per overlap) | Top layer only. Lower order is ambiguous in 13–52% of states [D] | Yes: the literature's named hidden-layer failures are layer count or order at the grasp point (`manipulation_round2.md` Q1) | No (side memory proposed) |
| Deformation and slack | Visible part only. Hidden cloth is slack: 39–43% of neighbour pairs compressed > 10% [M] DRR Fact 4 | Weakly (fold quality) | Implicitly |
| Contact state (pinched, stuck, sliding) | Pinch is known from the gripper. Inter-layer stick/slip is not observed | Yes, for predicting the next motion | No |
| Velocity | Visible: yes (tracks). Hidden: no | For the forecast | Yes (velocity input; −4.7% / −6.7% [M] PROJECT_REVIEW 5d) |
| Internal constraints (inextensibility, non-penetration) | Known in principle; slack makes them weak | For plausibility | Partly (reach cap, silhouette) |
| Manipulation history (fold sequence, grasp history) | Yes, if tracked from the start | Yes: history makes simple-fold layer order unique [D] | Implicitly in the ensemble; not explicit |
| Uncertainty | Must be estimated | Yes: confidence gating is how working systems act safely (CoRL 2025 in-air system [P]) | Yes (ACI calibration) |

### 1.2 Four sources of error

| Source | What it is | Measured size |
|---|---|---|
| Sensing | Wrong or lost point identity, depth noise, occlusion by hands | A real tracker adds **+20% to +75%** at face value. With the sceptical layer, +7% (patterned cloth) to +16% (plain) [M] NSR Step 2 / 2e via `prior_ideas_inventory.md` §5 |
| Estimation | The update rule, localisation, report choice | Covariance localisation is worth about **11%** (single member 0.95 vs filter 0.84, mean metric) [M] N3. Report choices (median, dominant cluster, smoothing) are all within ±2%, or worse [M] DRR §4 |
| Prediction | The learned motion model of hidden cloth | About **80%** of error [M] NSR §2. Perfect motion halves the error (0.320 / 0.381 vs 0.66 / 0.71) [M] P5 §11 |
| Physical modelling | The simulator behind the ground truth, and real-world stochasticity | Unvalidated buried-layer physics (L5). Real repeat spread 1.2–118 mm [P][PP] |

### 1.3 Fundamentally unobservable versus practically hard

**Fundamentally unobservable from one top view at one instant** [D]:
- the order of layers strictly below the top layer in each overlap cell;
- the in-plane position of a buried patch whose motion leaves no trace on visible cloth.

`topology_folding_representations.md` Q2 states the first precisely. Two valid states that differ only in sub-top layer order give identical top-view RGB-D, up to thickness effects. So no top-view estimator can beat the prior on them. N1, N2 and N6 show the second empirically for VR-Folding (§3).

**Practically hard but not fundamental:**
- identity of visible cloth (a tracker problem);
- surface revealed by a fold that was never tracked (N7);
- grasp-point layer count, which touch and close-range views can observe (§4).

**Visible geometry versus physical configuration.** The visible surface is a 2.5-D Eulerian object: depth and occupancy per pixel. The physical configuration is a Lagrangian map φ: Ω → R³ from material coordinates to space. It comes with a layer order λ and a slack and contact memory. Our particle filter already uses the Lagrangian description. The new element is λ, which no purely spatial description (depth, occupancy, layered depth image) can represent (`topology_folding_representations.md` Q3).

The physics note adds a third layer of hidden state. Once covered, a compressed patch cannot relax elastically. Friction (~0.044 N/m per unit width) beats the buckling load (~6×10⁻³ N/m) by about 7× at the particle scale [D] `physics_mechanics.md` Q2. So hidden slack is a **memory**, not an equilibrium. The current geometry and current forces do not determine it.

---

## 2. Scientific background and research landscape (summary)

Detail is in `RESEARCH_LANDSCAPE.md` and `LITERATURE_DATABASE.md`. Here is what each field contributes, and its status.

**Cloth and garment state estimation.** The field is converging on a canonical template, a generative prior, and action-conditioned dynamics (`lit_recent_cloth_state.md`). The closest prior art is **ClothCast** ([arXiv 2611.29369](https://arxiv.org/html/2611.29369), [PP], 22 Nov 2026). It predicts a layered depth image with up to 4 surfaces, applies a gripper-rigid motion prior plus a learned diffusion residual, and evaluates hidden-layer geometry:
- the rigid prior alone gives 21.2 mm; the full model gives 14.5 mm (Table 5);
- hidden-layer points score 15.2 mm (Table 4);
- carries are the worst case;
- there is no persistent belief and no uncertainty (single sample).

All its metrics are nearest-point (Chamfer) metrics. They cannot see in-plane identity drift, which is our dominant error (`lit_recent_sweep_round2.md` Q2).

Other recent work:
- **ClothCode** ([2610.14200](https://arxiv.org/html/2610.14200), [PP]): T-shirt state mean distance error 1.211 cm; its free autoregressive rollout more than doubles the error (0.725 → 1.654 cm, Table I). It reports no occluded-vertex error.
- **2610.30988** ([PP]): history → full state, plus in-context material inference.
- **DefO-Flow** ([2612.03960](https://arxiv.org/html/2612.03960), [PP]): a layer-order penalty for worn garments.
- **Guided Deformation Prior** ([2405.10934](https://arxiv.org/abs/2405.10934)): best published VR-Folding Dcorr, 2.36 cm (DRR §8.1, verified).

**None reports calibrated uncertainty for hidden cloth or hidden-only correspondence error on long sequences** (`lit_recent_cloth_state.md` Q3, `learning_world_models.md` Q2, `lit_recent_sweep_round2.md` Q1).

**Physics and simulation.** Measured woven cotton friction is µs 0.57–1.14 and µk 0.12–0.72 ([Sülar et al. 2013](https://nopr.niscpr.res.in/bitstream/123456789/24993/1/IJFTR%2038(4)%20349-356.pdf), [PR], Table 4). Jersey bending length is about 0.71 cm, below one particle spacing [D] from KES B = 0.0066 gf·cm²/cm (`physics_simulators_round2.md` Q3; trade publication). VR-Folding is Unity + Obi PBD ([arXiv 2303.13913](https://arxiv.org/abs/2303.13913) §3.1, [PR]). The public VR-Garment code shows:
- cloth-cloth friction µs 1.0 / µk 0.6;
- an 8-particle kinematic pinch;
- plastic bending creep;
- a 1,700-particle remesh.

That code is not confirmed as the recorder of the released data ([repo](https://github.com/xiaoxiaoxh/VR-Garment)). Tuned general engines miss visible real cloth by roughly 6–17 cm Chamfer ([Blanco-Mulero, RA-L](https://arxiv.org/html/2310.09543); units assumed to be metres). **No study validates simulated buried layers against real measurements** (`physics_simulators_round2.md` Q3).

**Robotics and manipulation.** Working folding systems avoid hidden state. They canonicalise, fling, rotate or hang the garment, and then act on visible features (`manipulation_round2.md` Q1). Grasp failures dominate their failure counts: FlingBot attributes 100% of real failures to grasps ([2105.03655](https://arxiv.org/abs/2105.03655), [PR]). The named hidden-layer failures are about layer count or order at the grasp point:
- a sheet folded in half looks unfolded (FlingBot);
- an endless two-layer grasp loop (UniFolding);
- multi-layer success drops to 83% / 67% (SSFold).

Ladders that vary only perception quality show large task effects:
- MEDOR 0.391 → 0.651 → 0.800;
- simulator-in-the-loop towel folding 9/10 → 6/10 with a weaker estimator ([2606.24552](https://arxiv.org/abs/2606.24552), [PP], Table 3).

**No success-versus-error curve exists.**

**Estimation theory and data assimilation (DA).** Multi-physics ensembles reduce error through bias diversity and spread, even when every scheme is wrong ([Meng & Zhang 2007](https://adapt.psu.edu/enkf/ref/MengZhang2007.pdf), [PR]: Multi2 ~58% error reduction vs 46–55% single-scheme). Model-space bias correction wins in data-sparse regions ([Li et al. 2009](https://cdanfort.w3.uvm.edu/research/2009-li-mwr.pdf), [PR]). Learning corrections from analysis increments fails where nothing is observed. Increments captured only part of the true model error: normalised test MSE 17.4% against increments, 68.5% against truth ([Farchi et al. 2021](https://ar5iv.arxiv.org/html/2010.12605)). Lagrangian DA puts tracer positions in the state, exactly as we do. Its known failure is a non-Gaussian "shear around a centre" prior in unobserved variables ([Apte & Jones 2013](https://npg.copernicus.org/articles/20/329/2013/npg-20-329-2013.pdf), [PR]). Score-based filters leave unobserved variables uncorrected unless an EnKF regression step is added back ([EnSF-LR, 2606.28264](https://arxiv.org/abs/2606.28264), [PP]).

**Distributional ML dynamics.** CRPS-trained models, whose samples are the ensemble, beat MSE and diffusion ensembles:
- FGN vs GenCast: −6.5% CRPS, −5.8% ensemble-mean RMSE ([2506.10772](https://arxiv.org/html/2506.10772), [PP]);
- CRPS retrofits of deterministic PDE surrogates: −20 to −54% rollout CRPS ([2603.01949](https://arxiv.org/html/2603.01949v1), probably PMLR).

**None has been applied to cloth** (`distributional_dynamics_hybrid_filters.md` A).

**Unexpected fields.** In liver surgery, the best methods estimate the hidden *cause* (about 20 boundary-force control points on the unseen face), not the hidden points:
- best 3.08 mm vs a rigid oracle at 3.77 mm, so deformable modelling adds only ~18%;
- averaging two unrelated physics models gives 2.93 mm;
- a sim-trained network gives 7.55 mm.

Source: [Heiselman et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10773576/), [PR], Table 2. This is the same pattern as ours: multi-model averaging helps, and a sim-trained learner loses to tuned models. Object-permanence filters gain large factors when an occluded object follows its carrier ([OPF](https://arxiv.org/html/2403.08231v1): translation error 0.0114 vs 0.0629; [OPNet](https://ar5iv.labs.arxiv.org/html/2003.10469): carried IoU 56 vs 28). Origami theory gives a complete, finite description of flat-folded layer order ([Akitaya, Demaine & Ku](https://erikdemaine.org/papers/FlatFolder_OSME2024/paper.pdf), [PR], Theorem 1). Video foundation models fail occlusion permanence: [IntPhys 2](https://arxiv.org/html/2506.09849) has V-JEPA 2 at 57.5% vs humans at 96.4%.

**Datasets.** No public real dataset has folds, actions and hidden-layer ground truth (`datasets_benchmarks.md` Q1, re-checked 3 Dec 2026). Full hidden ground truth exists only in simulation: VR-Folding (live, MIT licence), and ClothCastBench (up to 5 labelled layers per pixel; no release link found).

---

## 3. What we measured in this investigation

All runs are on VR-Folding dev, against ground truth. Scripts are `studies/nd_*.py`; results are in `studies/results/nd_*.json`. Every prediction and go rule was written before its run, except N7's whole-garment finding, which is post hoc. The **filter reference** is the real-tracker system on VR-mid: mean over hidden particle-frames 0.84. By frames hidden 1–2 / 3–5 / 6–10 / 11–20 / 21–40 / 41+, it is 0.50 / 0.64 / 0.76 / 0.88 / 1.17 / 1.64 [M] (`own_diagnostics.md`).

| ID | Question | Prediction / go rule | Key result [M] | Verdict |
|---|---|---|---|---|
| **N1** | Is buried cloth carried by the cloth on top of it? | Oracle kinematic transfer with noise ≤ 0.65 | Transfer from k = 4 nearest **any** visible particles (true positions): **1.25** mid / **1.32** start. From tracked only: 2.02 / 2.14. With 0.2 noise: 1.81 / 1.86. Filter: **0.84**. Relative step / own step, median **0.81 / 0.77** | **Failed** by a wide margin. The learned model already beats any kinematic transfer |
| **N2** | Do hidden particles share a per-step rigid motion with visible ones? | Anchored moving hidden particles 40–70% | Moving hidden particles in a rigid piece with ≥ 3 tracked visible: **1.6–11%**. With any visible particle: 8–29%. When anchored, 62–69% of anchors are > 3 spacings away along the cloth | **Prediction wrong.** Rarely, and the anchors sit on another layer |
| **N3** | Does the model shrink hidden motion (regression to the mean)? | — | Slope β = **0.988 / 0.979**. Along-track ratio ≈ 1.0. Error is isotropic scatter (across-track 0.695 > along-track 0.532, mid). Cross-validated rescaling +0.0% / +0.5%. Excess error / carried distance ≈ **0.12–0.16** in every time bin | **No shrinkage, no bias.** Unbiased scatter ∝ distance carried |
| **N4** | Is hidden error where manipulation needs it? | — | Hidden particle-frames on the garment outline: **68% / 63%**. Outline error = interior error (median 0.72 / 0.72). Grasp target hidden one frame before grasp: **47% / 40%**. Its error is then median 0.48 | Hidden cloth is mostly outline. Grasp targets are often hidden, but only briefly |
| **N5** | How much buried tracked cloth would extra cameras see? (crude splat model) | — | Net of the 8.8–8.9% false-visible floor: below-table view **+3–6 points**; four 45° obliques **+10–12 points** | Buried cloth sits mid-stack; cameras help little |
| **N6** | Is buried-layer slip friction-limited (triggered by acceleration)? | Slip rises above ~µ·g | Median slip ratio **0.63 → 0.57**, flat or falling across hand-acceleration bins 0 to 14.6 m/s² (assumes 10 fps) | Not friction slip. Buried cloth is a different part of the garment moving differently |
| **N7** | Observe the revealed surface; estimate the whole garment | B ≤ 0.90·A | Whole-garment state (A) vs today (A0): **−13.8% / −6.7%**. Observing all visible surface (B) on top: −3.4% / −2.9% (p 1.3e-4 / 4.2e-4). Never-seen particles: 0.804 → 0.672 / 0.707 → 0.517 | **Go rule failed** for B. **Post-hoc large effect** for A |
| **N8** | Are hidden motions discrete modes relative to the hands? | ≥ 50% within 0.2 of 0 or 1 | Near 0 (left behind) **44% / 56%**; near 1 (carried) **17% / 15%**; intermediate **36% / 27%** | **Met** (61% / 71%). Modes exist; a third of the mass is partial dragging |

Pairs of numbers are VR-mid / VR start.

**Calculation C1 (multi-model saturation)** [D]. Suppose the forecast error is dominated by a component shared within a model and correlated ρ across models. Then the error of the cross-model mean scales as √(ρ + (1−ρ)/M). This formula is generic; verification found it is **not** in Hagedorn 2005 (DRR §3.5). The measured −7.7% at M = 3 implies ρ = 0.778. That predicts −9.7% at M = 6 and −11.8% as M → ∞. VR start gives ρ = 0.871 and a −6.7% limit.

**Calculation C2 (observability)** [D]. N1–N3, together with the earlier tether, ARAP, twin, held-particle and smoothing results, form one picture. On VR-Folding, the motion of buried carried cloth is not a function of current and recent visible geometry plus hand motion, at our resolution.

**Two corrections made during the investigation.**

1. **The N1 direction bug.** The first N1 run coded "above" as larger camera z. But camera z = 30 − height, so this was backwards. The "cover-above" row and the slip statistics were wrong. The corrected run overwrote `nd_cover.json`; the buggy run is kept as `nd_cover_run1_abovebug.json`. Rows that do not use the direction (hold, tracked, any, geodesic) were unaffected.
2. **The gravity claim.** `physics_simulators_round2.md` Q1 states that VR-Garment sets gravity to **3 m/s² "for all tasks"**. It inferred that buried layers would slip more than real cotton. **This was checked and is wrong.** `ObiSceneManagerImitation2.cs` sets −3 m/s² only during actor loading and randomisation (line 401), and an automatic grasp routine (line 596, −6 after at line 628). It then restores −9.81 with the message "gravity restored" (line 439). The scene file lists −9.81. N6's flat slip curve agrees with normal gravity. That note's inference about reduced gravity should not be used. Its other inferences still stand as hypotheses: a single-layer 8-particle pinch, under-converged PBD contact (1 friction iteration, 3 self-collision iterations at SOR 0.34), and plastic creep.

**An explicit tension with the physics note.** `physics_mechanics.md` predicts from measured cotton friction that buried flaps "ride with the layer above" at human folding accelerations. N1 and N6 show they do not in VR-Folding. This is not a contradiction about cotton. It is evidence that VR-Folding's buried-layer behaviour differs from that prediction. Candidate reasons from `physics_simulators_round2.md`:
- the pinch clamps only one layer;
- PBD contact is under-converged;
- stacks 0.7 spacings apart may not be in contact in Obi terms;
- the covering cloth is often a different garment part (N6).

Which reason applies is unknown. N1 and N6 are therefore **statements about Obi, not cotton**.

---

## 4. Fundamental limits

| Limit | Statement | Theoretical or implementation? | Evidence |
|---|---|---|---|
| **L1** | At the time it matters, the camera stream carries almost no information about how buried cloth moves | Theoretical **given this sensor and this benchmark**. If I(x_h; y_t \| y_{1:t−1}) ≈ 0, every exact Bayesian update leaves x_h at the forecast [D] DRR §3.1 | N1, N2, N6; tethers −4.4% (oracle bound); held-particle oracle 0.675 vs 0.672; smoothing ceiling −1.9% [M] |
| **L2** | Layer order from a top view is ambiguous, even with perfect identity | Theoretical (combinatorial) | 13–52% of 2–4-fold grid states ambiguous; stamp strips: a 4-layer stack leaves 4 hidden orders, a 9-layer stack 504 [D] (matches OEIS A000136) |
| **L3** | Real cloth is not deterministic | Physical | Repeat spread 1.2–118 mm, 55–118 mm for light cloth in dynamic folds; no calibrated simulator reproduces its size or ordering [P][PP] 2610.10801 |
| **L4** | Only revealed points can be scored online | Theoretical for a label-free system | 19% of hidden particle-frames reappear [M]. Weighted conformal gives no guarantee where the reveal probability is 0 (inventory B11) |
| **L5** | The benchmark's buried-layer physics is unvalidated | Implementation of the benchmark, but it bounds every claim | Obi PBD; no buried-layer validation study exists [P] |

**What each kind of extra resource can and cannot resolve.**

| Resource | Can resolve | Cannot resolve | Evidence |
|---|---|---|---|
| **Temporal data (history)** | L2 for simple folds, if every fold is seen as it happens [D]. Context: the whole garment in the state (N7) | L1. Future observations reach only the 19% that reappear (oracle smoother −1.9%) | [M] DRR §4 #8; [D] topology Q2 |
| **Physics** | Non-penetration and layer-side order (non-crossing passed its go-check: crossed estimates hold 22–23% of hidden error [M]). A conditional "slaved if horizontal, slow and not on a taut path" rule for real cotton [D] | Slack shape: it is friction-locked memory [D]. Accurate real buried motion: real-sim error of 37–94 mm far exceeds our ~2.7 cm [P] | `physics_mechanics.md` Q2, Q5 |
| **Interaction (actions)** | Creates new information: reveal, rotate, regrasp. Belief-space planning gave 70% vs 20% under total occlusion (Monsó) and 100% vs ~90% recognition (Doumanoglou) [P] | It costs time and changes the state. No EIG method over continuous cloth geometry exists yet | `manipulation_round2.md` Q2 |
| **Extra sensing** | Layer count at the grasp: ReSkin 1 layer 0.999, 2 layers 0.866, 3 layers 0.478 ([Tirumala et al.](https://arxiv.org/pdf/2207.11196v1)); DenseTact rubbing 98.2% ([2409.09849](https://arxiv.org/abs/2409.09849)). A second view: 16.5 → 9.5 mm tracking (Cloth-Splatting) [P] | Buried mid-stack cloth. Four obliques see only +10–12 points of it; a below-table view +3–6 [M] N5. Touch does not locate cloth away from the gripper [P] | N5; `manipulation_task_state.md` Q3 |

**Theoretical versus implementation limits.** These are implementation limits, not fundamental ones:
- the tracker's 35–44% moved re-identification;
- restricting the state to the particles visible at frame 0 (N7);
- the shared drift across members, which comes from using one model (C1);
- the training-set size (more data gave −9.4% on VR start [M] NSR §6).

L1 is fundamental only relative to the sensor and the simulator. A second simulator, or real cotton, may show more coupling between covering and buried cloth (§12).

---

## 5. Alternative problem formulations

Each formulation is compared with the conventional one: estimate 225 particle positions with a Gaussian-ish uncertainty, from tracked visible points.

### 5.1 Whole-garment state (D2a)

| Aspect | Content |
|---|---|
| What changes | The filter state is the full template particle set, not the particles visible at frame 0. Never-seen particles start from the flat template (VR start, real use from flat) or from a completion prior (start mid-manipulation) |
| Information required | The template (the SDK already takes one) and, for mid starts, a learned completion prior |
| What it recovers | Context for the motion model. It was trained on whole garments, so running it on a subset removes the folded-under part from its input. It also gives estimates for never-seen cloth, which the SDK contract now excludes (`SDK_DESIGN.md` §4.1) |
| Assumptions | The template is registered at t0. The completion prior is good enough for mid starts |
| Mathematical framework | Same EnKF. Larger state; never-seen particles have prior-only covariance (L4) |
| Why it might be better | N7: −6.7% (start, realistic initialisation) and −13.8% (mid, partly oracle initialisation) in a single-member, perfect-observation rollout [M] |
| New difficulties | Initialisation error for mid starts; the honesty contract for never-seen points; slightly more compute |
| How to test | Pre-registered filter test on dev with the real tracker: **≥ 3% on VR start, VR-mid not worse** [A] (rule from `SYNTHESIS_SPINE.md` D). Then the completion-prior initialisation for mid starts |

### 5.2 Distribution or equivalence-class output

| Aspect | Content |
|---|---|
| What changes | Output a distribution over configurations, or an equivalence class (for example, "these k layer orders are consistent"), instead of one best guess with a covariance |
| Information required | A generative or ensemble forecast whose spread is honest, plus calibration data (reappearing points) |
| What it recovers | Honest uncertainty where L1 and L2 make a point estimate meaningless. N3 shows the error is irreducible scatter ~14% of carried distance; the spread should grow with carried distance |
| Assumptions | The scatter is learnable as a function of observable context (carried distance, time hidden, mode) |
| Mathematical framework | Proper scores (CRPS, energy score) and conformal calibration. Two-mode lemma: under Euclidean loss with a calibrated posterior, the optimal report is a cluster, not the midpoint [D] DRR §3.3 |
| Why it might be better | It matches what the information supports. The current ensemble is not a calibrated posterior: the geometric median is +1.6% worse, the dominant cluster +22% worse [M]. Raw truth coverage is 0.53–0.68 before ACI [M] NSR 2e |
| New difficulties | Evaluating multi-modal output; L4 (cannot certify never-revealed points); downstream users want one answer |
| How to test | Spread–error ratio binned by carried distance; rank histograms; cov95 split into visible / hidden / reappeared; never-reappearing coverage measured on simulated ground truth |

### 5.3 Task-oriented state

| Aspect | Content |
|---|---|
| What changes | Estimate and score what manipulation uses: next-grasp-point position, outline and corner positions, fold lines, layer count at a grasp, "is this region safe to grasp" — each with calibrated confidence. Act only above a confidence threshold (gating) |
| Information required | Task definitions, and grasp onsets in the data (VR-Folding has grasp vertex ids) |
| What it recovers | The quantities whose errors cause failure in the literature: grasp precision, and layer count or order at the grasp |
| Assumptions | The task-relevant sub-state is more observable or more decision-relevant than the full state. N4 shows it is **not** intrinsically easier: outline error equals interior error |
| Mathematical framework | Decision-theoretic: the loss is task success, not Euclidean error. Selective prediction (coverage vs risk) |
| Why it might be better | Working systems use visible correspondence plus gating. The CoRL 2025 in-air system was 62.2% correct and 68.9% "correct or safely low-confidence" ([2509.03889](https://arxiv.org/html/2509.03889)). 40–47% of grasp targets are hidden just before contact [M] N4 |
| New difficulties | Task-specific; needs a planner in the loop to validate; the hand-occlusion share of N4 is unchecked |
| How to test | Add next-grasp-point error and gating trade-off curves to the harness (hours). Then a MEDOR-style "swap the state, keep the planner" experiment |

### 5.4 Fold-structured hybrid state

| Aspect | Content |
|---|---|
| What changes | State x = (s, θ, r): s is a discrete fold-sequence or per-cell layer-order code; θ ∈ R^{3+2k} are the fold parameters; r is a residual field on the particles. The first instance is per-member non-crossing side memory |
| Information required | Fold events (from the hand trajectories), fold-line geometry, and the visible top face |
| What it recovers | Layer order (L2), via history. It ties buried cloth to the face it rides on |
| Assumptions | Near-flat folds; the residual r is small. Garments break the flat-sheet model (sleeves, two panels, slack) |
| Mathematical framework | Akitaya–Demaine–Ku facewise constraints (transitivity, taco-taco, taco-tortilla, tortilla-tortilla); O(n³) check with n ≤ 16 faces for k ≤ 4. Simple-fold dimension 3 + 2k = 5/7/9/11 for k = 1–4, vs 675 [D]. Rao-Blackwellised EnKF over s |
| Why it might be better | Layer order is the only local quantity that differs between layers. Non-crossing passed its go-check: crossed estimates hold 36–37% of wrong-layer error and 22–23% of all hidden error [M] DRR §6 |
| New difficulties | Fold-event detection; the slack residual (39–43% of pairs compressed); non-simple folds; carried stacks are not folds |
| How to test | Build non-crossing (0.5–1 day; DRR prediction −5 to −10%). Separately, fit (s, θ) to VR-Folding ground-truth frames and measure the residual on hidden particles against today's error |

### 5.5 Motion-mode latent state (carrier variables)

| Aspect | Content |
|---|---|
| What changes | Add a discrete per-patch mode {static, carried by the left/right hand, dragged, free} as a latent. Forecast conditional on the mode. Estimate the hidden *cause* (as the liver winners do), not the hidden points |
| Information required | Gripper geometry, layer memory, and a learned switching prior P(mode \| context) trained on ground-truth labels |
| What it recovers | A forecast spread that matches the real mode mixture: N8 finds 44–56% "left behind", 15–17% "carried", 27–36% intermediate [M] |
| Assumptions | Modes are predictable from context, or at least worth spreading members across |
| Mathematical framework | IMM / RBPF / recurrent switching linear dynamical systems, with switching probabilities that depend on the continuous state; members allocated across modes |
| Why it might be better | OPF and OPNet show large gains when a carrier rule holds ([P]: 5.5× lower translation error; carried IoU 56 vs 28) |
| New difficulties | **N1, N2 and N6 say no observation selects the mode (L1)**, and the covering layer is not a carrier in VR-Folding. So the value is in spreading members (calibration, decorrelation), not in identifying the mode |
| How to test | Oracle mode-label headroom: feed true modes to the forecast in the N3 rollout before building anything. Proposed rule [A]: build only if the oracle gives ≥ 10% |

### 5.6 Interaction as an information source

| Aspect | Content |
|---|---|
| What changes | The estimator may request or plan actions (lift a corner, small shake, regrasp, rotate, change view) chosen by expected information gain (EIG) over the ensemble belief |
| Information required | A calibrated belief (our ACI-calibrated ensemble), an action model, and a cost of acting |
| What it recovers | Information that is absent passively (L1) |
| Assumptions | Reveal actions are cheap enough relative to the task; the belief is calibrated (the RSS 2025 belief-space work stresses this; [2502.20606](https://arxiv.org/abs/2502.20606)) |
| Mathematical framework | POMDP / belief-space planning. EIG ≈ expected drop in ensemble entropy or spread on hidden particles. Tractable bridge: compress to a few discrete task variables (layer order at the next grasp point; is the sleeve under the body) |
| Why it might be better | POMDP 70% vs 20% (Monsó, total occlusion); active recognition 100% vs ~90% (Doumanoglou 2014) [P]. **No cloth work does EIG over hidden geometry** (`manipulation_round2.md` Q2) |
| New difficulties | Needs a manipulation loop (simulation first); the benchmark has fixed human motions; the action changes the state |
| How to test | In simulation or VR replay: value of a "peek" = error drop on the revealed region versus action cost; compare EIG-chosen with random reveal actions |

### 5.7 Benchmark and ground-truth reformulation

| Aspect | Content |
|---|---|
| What changes | What is scored and against what. Metrics: hidden-only correspondence error, layer-order accuracy, in-front-of-visible rate, next-grasp error, error relative to real repeat spread. Truth: a second simulator, plus real invisible-marker endpoint ground truth (STIR-style) |
| Information required | ClothCastBench or our own second simulator; a UV/IR-ink garment rig |
| What it recovers | Validity: whether L1 and N1/N6 hold beyond Obi (L5); whether the metric predicts task failure |
| Assumptions | Endpoint-only truth (after unfold, or by side views) is enough to test the "carried while hidden" claims |
| Mathematical framework | Repeatability-normalised error e / D̄c, using the cloth-var dispersion; layer-order accuracy per pixel ray |
| Why it might be better | Today no metric penalises layer errors; A3cm counts wrong-layer estimates as correct when stacks are < 3 cm apart (`datasets_benchmarks.md` Q4) |
| New difficulties | Hardware; NIR transmission through cotton is unverified; middle layers of 3+ stacks stay unobserved |
| How to test | Re-run N1, N6 and the floor test on a second simulator (days); pilot the UV-ink endpoint rig |

---

## 6. Mathematical derivations and quantitative analysis (summary)

Full derivations are in `MATHEMATICAL_ANALYSIS.md`.

1. **The information bound** [D] (DRR §3.1). With y = Hx + ε and I(L; y_t | y_{1:t−1}) ≈ 0 for a hidden configuration L, every exact Bayesian filter leaves L at its forecast. That covers the EnKF, particle filters, Gaussian mixtures, particle flows and score filters. Only three routes reduce error: future observations, a better forecast, or a learned prior. New measurements and actions are the two routes outside the passive problem.

2. **Error-growth law** [M]/[D] (N3). Fit e(τ) = a + bτ^γ over time hidden τ:
   - filter γ = 0.89 (a 0.49, b 0.035);
   - true carried distance γ = 0.80;
   - hold-last γ = 0.31;
   - a random walk would give 0.5.

   Excess error over the 1–2-frame level, divided by carried distance, is 0.143 / 0.164 / 0.147 / 0.121 / 0.148 across bins. So error ∝ distance carried, with a per-step multiplicative scatter of ~10–15% (mostly direction). DRR §2.2's "roughly 20–30% of the carried motion remains" divides the *total* error by the carried motion. Both describe the same data; the 14% figure excludes the short-hidden baseline.

3. **Multi-model saturation** [D] (C1). √(ρ + (1−ρ)/M) with ρ = 0.778 (mid) gives −9.7% at M = 6 and −11.8% at M → ∞. Lowering ρ is the only way beyond that. The DA (Meng & Zhang) and ML (Gontijo-Lopes et al. 2022, [PR]) literature says data and representation differences decorrelate more than seeds. The model assumes that the whole M = 3 gain comes from averaging a shared component. That is strong; members may also differ in variance.

4. **Smoothing reach** [D] (DRR §9). Reach ≤ (share that reappears) × (gain on it) = 0.19 × 0.26 ≈ 5%. The measured oracle ceiling is 1.9%.

5. **Optimal report** [D] (DRR §3.3). Under Euclidean loss with a calibrated posterior, the geometric median is optimal. With two clusters, the optimum is a cluster, not the midpoint. The measured results (median +1.6%, cluster +22%) mean the ensemble's mode weights are anti-calibrated. So the mean's hedging is the better report today.

6. **Rigidity counting** [D] (DRR §3.2). A hidden triangulated disk has dof = n_F − n_I + 2. Enclosed holes are over-determined; flaps behind a fold form a continuous family. A flat stack is in-plane rigid but out-of-plane flexible to first order. Slack (39–43% of near pairs compressed > 10%) makes distance bounds uninformative.

7. **Friction and bending** [D] (`physics_mechanics.md`). The stick limit for a horizontal flap is a_h < µs·g ≈ 6–11 m/s². A minimum-jerk 0.4 m move in 1 s peaks at ~2.3 m/s². The friction budget of a 10×10 cm buried flap is ~0.02 N, which in-plane tension of 0.1–1 N overwhelms. A pinch with 1 N normal force gives ~0.6 N, so layers inside a real pinch are slaved. Bending length is 0.48–1.4 cm, or 0.71 cm for measured jersey. Friction is ~7× the buckling load per unit width at the 4.1 cm scale, so hidden slack is frozen memory.

8. **Layer-order counting** [D] (`topology_folding_representations.md` Q2). Stamp strips reproduce OEIS A000136 for n = 1–9. Fixing the top stamp leaves 1, 1, 2, 4, 10, 24, 66, 174, 504 orders. A top view removes only about log₂ n bits of about n·log₂(~3.3) bits. For 2-D grid sheets with a perfect top view including identities:
   - hidden positions are unique in 83–100% of observations;
   - layer order is ambiguous in 13–52% (k = 2–4);
   - with silhouette only, there are hundreds to thousands of states per observation.

9. **Simple-fold dimension** [D]. 3 + 2k continuous parameters (5/7/9/11 for k = 1–4), plus at most 4^k discrete choices, ply ≤ 2^k. Given the sequence, the order is unique; no NP-hard search is needed.

10. **Empirical observability Gramian** [P]/[D] (`distributional_dynamics_hybrid_filters.md` C; formula verified against [Boyacıoğlu et al.](https://arxiv.org/pdf/2310.00127) Eq. 5–7 and [Qi et al., TPWRS 2015](https://arxiv.org/pdf/1405.6412) Eq. 4–7):

    W_ij = (1/4ε²) Σ_t (y^{+i} − y^{−i})ᵀ(y^{+j} − y^{−j}).

    The unobservability index is 1/λ_min(W). W/σ² approximates the Fisher information about x₀, so σ²W⁻¹ gives a Cramér–Rao-style floor [D, inference]. It needs 1,350 rollouts (n = 675) or 90 patch directions. It must use a deterministic model, because process noise creates false observability. Per-sensor contributions add, which ranks tracker queries.

11. **Proper scoring for distributional dynamics** [P]. The almost-fair CRPS is

    afCRPS_α = (1/M) Σ_j |x_j − y| − (1−ε)/(2M(M−1)) Σ_j Σ_k |x_j − x_k|, with ε = (1−α)/M and α = 0.95

    ([AIFS-CRPS](https://arxiv.org/html/2412.15832), Eq. 3).

12. **Relative accuracy versus other fields** [D] (`cross_domain_deformable_tracking.md` §1). Liver residual / non-rigid displacement = 3.08 / 11.9 ≈ 26%. Ours is 0.62–0.67 spacings against 2.6–5.5 spacings carried, about 12–25%. Our hidden accuracy relative to the motion is already in the range of the best surgical systems.

---

## 7. Potential solutions: comparison and prioritisation

Detail is in `POTENTIAL_SOLUTIONS.md`.

**Criteria.** Each direction is judged on five things.
- **Evidence:** measured in our filter > measured in an oracle or rollout diagnostic > published analogue > reasoning only.
- **Expected effect on VR-mid hidden error,** with its source. VR is the headline metric; simulation-only wins do not count.
- **Which limit or error source** it addresses (§1.2, §4).
- **Cost to a decision.**
- **Real-world transfer risk** and **SDK value beyond accuracy** (honesty, task relevance).

Priority favours directions that reach a decisive test quickly, with an evidence-backed effect.

| # | Direction | Tier | Evidence | Expected effect | Addresses | Cost to decision | Transfer risk / SDK value |
|---|---|---|---|---|---|---|---|
| D1 | Confirm and diversify the multi-model forecast ensemble (members differing in data or representation; ClothCast-style gripper-rigid member; physics member) | **E→P** | Passed in-filter on dev: −7.7% / −4.4% [M] | M = 6: −9.7%; saturates near −10 to −12% unless ρ drops [D] | Prediction (shared drift) | Test confirmation 1–2 h; diverse members 2–4 h training + 1 h runs (DRR §10) | Medium (all members trained on Obi). Calibration not yet checked |
| D2a | Whole-garment state in the filter | **P (strongest cheap lead)** | Rollout only, post hoc: −6.7% start / −13.8% mid [M] N7 | Unknown inside the filter; go rule ≥ 3% start [A] | Implementation limit (context removed) | Hours | Low (needs template). Adds never-seen estimates |
| D2b | Observe the revealed surface (per-pixel canonical (panel, u, v) map, dynamic tracker queries) | P (small) | −3.4% / −2.9% on top of D2a; failed go rule −10% [M] N7 | Small on tracked particles; −16% / −27% on never-seen cloth [M] | Sensing / identity | 1–2 days | Robust identity on a real tracker; what the best SOTA does |
| D3 | Fold-structured hybrid state; first instance non-crossing side memory | P (non-crossing) / S (full) | Go-check passed: crossed = 22–23% of hidden error [M] | −5 to −10% predicted (DRR §10) | L2, wrong-side drift | 0.5–1 day; residual check hours | Physics-generic; also a layer-order output |
| D4 | Distributional (CRPS / flow) one-step dynamics; members sampled, not copied | P/S | Weather/PDE: −5 to −30% ensemble-mean error [P]; none on cloth | Mainly calibration and decorrelation. **N3 removes the "MSE shrinkage" rationale** (§10) | L3 honesty, C1 ρ | Hours to days of fine-tuning (estimate) | Spread can be over- or under-dispersive; keep ACI |
| D5 | Task-oriented reformulation with gating | F | Working systems use it [P]; 40–47% of grasp targets hidden [M] | Changes the objective | Task relevance (§1.1) | Metrics hours; planner loop weeks | High SDK value |
| D6 | Interactive / active perception by EIG | F/S | POMDP gains on small discrete states [P]; none on cloth geometry | Only route around L1 without new hardware | L1 | Weeks (simulation loop) | Needs an actuator |
| D7 | New sensing: tactile layer count, wrist or oblique views | P | Tactile and view gains [P]; N5 +10–12 points [M] | Large on layer count at the grasp; small on mid-stack drift | L1 (partly), L2 at the grasp | Simulation days; hardware | Hardware outside a camera-only SDK |
| D8 | Benchmark and ground-truth reform | F (enabling) | L3–L5 [P][M] | Decides whether L1 is real | L3, L4, L5 | Days (second simulator); weeks (rig) | Essential for any real claim |
| D9 | Carrier / motion-mode latent (IMM/RBPF across members) | S | Modes exist [M] N8; unidentifiable [M] N1/N2/N6 | Calibration; possibly decorrelation | L1 (prior side) | Oracle headroom hours | Conflicts with N1/N2 on VR-Folding |
| D10 | Learned corrector (prepared); model-space bias correction; Gramian as a diagnostic | P (small) / diagnostic | Literature 2–3% against tuned baselines [P]; N3: no average bias | −2 to −8% (DRR §7) | Prediction | ~4 h (corrector); ~1 day (Gramian) | Gramian formalises L1 |
| D11 | Per-garment physics twin as referee | Low | Real-sim error 37–94 mm ≫ our ~26 mm [P] | Only as a diverse D1 member | — | Days | Needs multiview (PhysTwin) |

**Tiers.**
- **Established:** D1 is the only direction measured inside the full filter, and it passed.
- **Promising:** D2a, D3 (non-crossing), D7, D10, D2b, D4.
- **Speculative:** D9, D3 in full.
- **Different formulations:** D5, D6, D8.

**Recommended order:**
1. D2a, D1 confirmation, and the D5 metrics;
2. D3 non-crossing;
3. D8 second-simulator checks;
4. D1 diverse members and D4;
5. D2b;
6. D6 and D7 in simulation.

**Not recommended, with evidence:**
- covering-layer velocity transfer (N1);
- shrinkage rescaling (N3: +0.0%);
- a friction-slaving prior on VR-Folding (N6; re-test on real cloth or a second simulator);
- score-based filters as a drop-in swap (EnSF-LR);
- video world models as forecasters (IntPhys 2);
- smoothing / offline mode (19% reappear);
- more identity inputs to the one-step model (held-particle oracle 0.675 vs 0.672);
- model-space average-bias correction (N3 finds no average bias to correct).

---

## 8. Combinations

| Combination | Why it could be substantially better | Conflict or risk |
|---|---|---|
| **D2a × D1** | Every member gets whole-garment context, and the members stay diverse. The mechanisms differ: context versus drift averaging | Untested together. Gains need not add [A] |
| **D1 × D4** | Diversity by construction: members are samples of a distributional model, plus models trained on different data. FGN uses 4 seeds × 14 samples | D4 may raise spread without lowering ρ. Measure pairwise drift correlation |
| **D2b × D3** | Canonical (panel, u, v) labels say which panel is on top. That feeds layer-order bookkeeping | Real-image canonical labelling accuracy on plain cloth is unknown |
| **D3 × D7** | Tactile layer count at the grasp directly observes the discrete layer state (ReSkin 2 layers 0.866) | Hardware |
| **D5 × D6 × D4** | Calibrated distribution → task confidence → act or reveal. This is the belief-space loop with the calibration RSS 2025 says EIG needs | Needs a planner and actuator; weeks |
| **D9 × D1** | Allocate members across motion modes: diversity and calibration without identifying the mode | D9 assumes carried-with-carrier rigidity that N2/N6 contradict on VR-Folding |
| **D8 × everything** | Every gain must be re-checked on a second simulator, and moved-point checks on RGBench, before it counts | — |
| D11 as referee | Conflicts with D1's needs: real-cloth accuracy of 37–94 mm is below what a referee needs | Use only as a diverse member |

The two cheapest high-value combinations are D2a × D1 and D1 × D3 (non-crossing applied per member). Both need only existing models and about a day of work [A].

---

## 9. Datasets, benchmarks, metrics and sim-to-real

Detail is in `RESEARCH_EVIDENCE.md` and `datasets_benchmarks.md`.

**What existing data can validate.**

| Data | Can validate | Cannot validate |
|---|---|---|
| VR-Folding ([HF](https://huggingface.co/datasets/robotflow/vr-folding), [PR], MIT) | Hidden error, layer order, N1–N8 diagnostics, task proxies (grasp vertex ids), D2a, D1, D3, D4, D9 headroom | Real buried physics (L5), stochasticity (L3) |
| ClothCastBench (sim, [PP]; release link not found) | Second-simulator cross-check (mass-spring vs Obi); per-layer labels for layer-order accuracy | Real cloth |
| FoldNet++ (sim, CoRL 2026) | Policy-level checks; mesh release unconfirmed | Hidden ground truth (not stated) |
| RGBench (real, [PR], CC BY 4.0) | Reappearance vs hold-last, moved-point reappearance, in-front-of-visible rate, cross-garment transfer | Hidden ground truth |
| DOT (real, CC0) | Real tracking under synthetic occlusion; calibration on real video | Folds and layers |
| cloth-var (real mocap, [PP]) | Real repeat-variability floor; dynamics fidelity | Hidden layers |
| Flat'n'Fold (real multi-view, request only) | Cross-view ground truth for points hidden in one view | Inner layers of folds |

**What needs real experiments:**
- whether buried cotton is carried by the covering layer (the N1/N6 re-test);
- endpoint hidden ground truth via invisible UV/IR markers (STIR-style; [STIR](https://ar5iv.labs.arxiv.org/html/2309.16782));
- tactile layer counting on our garments;
- active reveal;
- task success under estimated versus true state.

Even a 106-camera dome cannot label inner layers: 4D-DRESS evaluates only visible vertices. So multi-view alone does not solve hidden ground truth.

**Metrics.** No published metric penalises wrong layers. A3cm counts wrong-layer estimates as correct when stacks are < 3 cm apart. Chamfer is blind to identity drift.

| Metric | Wrong layer | Identity drift | Hidden-only | Real-data computable |
|---|---|---|---|---|
| Chamfer | barely | no | if split | yes |
| Dcorr / A3cm | small / usually no | yes / partly | if split | no |
| **Proposed: hidden-only correspondence error** (our headline) | by gap | yes | yes | no |
| **Proposed: layer-order accuracy per pixel ray** | yes | no | yes | no |
| **Proposed: in-front-of-visible rate** | partly | no | yes | **yes** |
| **Proposed: next-grasp-point error, gating curves** | at the grasp | yes | yes | partly |
| **Proposed: error / real repeat spread** | — | — | — | with cloth-var |

These proposed metrics were not found in any benchmark reviewed. That absence was checked only across the datasets in `datasets_benchmarks.md`, not by a dedicated metric search.

**Sim-to-real.** Texture is the largest measured visual factor: aRTF T-shirt keypoints 81.8 → 58.2 mAP sim-to-real; uniform colour 35.1 vs random textures 54.3 ([2401.01734](https://arxiv.org/html/2401.01734), [PP]). Material explains 61% of real variability (cloth-var). Our own record has three warnings:
- the T-shirt model's plain reappearance on other real garments is only 41% (34 folds);
- moved-point rescoring gives 90% of 30 folds, but that is post hoc;
- simulation wins repeatedly failed to carry to VR (`PROJECT_REVIEW.md` P2).

---

## 10. Re-evaluation of previous research (summary)

Detail is in `PRIOR_RESEARCH_REEVALUATION.md` and `prior_ideas_inventory.md`, which covers 156 ideas.

**What still stands.**
- The motion model is the bottleneck: perfect motion halves the error [M].
- Identity is needed for label-free estimation.
- Physics helps as a referee, not as the model, on VR.
- ACI calibration works on sim and VR but not on DOT (0.61–0.81).
- The multi-model ensemble passed.
- Smoothing, robust reports, tethers, ARAP/Kabsch, twins and held-particle inputs are closed with oracle-backed evidence.

**What changed or must be corrected.**

1. **"Wrong layer" was misdiagnosed.** 79% of its squared error is in-plane drift of carried cloth in stacks 0.70 spacings apart (DRR §2.1). N3 now sharpens this: the drift is unbiased scatter, not a systematic lag. DRR's phrase "systematic drift shared by every member" is right about *shared* and wrong if read as *biased*.
2. **The SOTA comparison double-counts the real-tracker penalty** (inventory contradiction 31). DRR §0.6 and §8.1 treat 0.67 as a simulated-tracker number and add +20–75%. But 0.672 is already the real-tracker (TAPNext++ + GRF) figure. **The "on par with SOTA" claim must be recomputed** with a VR-Folding-compatible Dcorr/A3cm. The project brief repeats the same framing ("0.62–0.67 with a simulated tracker; a real tracker adds +20% to +75%"). By the inventory's §5.1 table, the dev numbers (VR start / VR-mid) are:
   - simulated tracker: 0.589 / 0.670;
   - real tracker + GRF: 0.640 / 0.672;
   - ensemble: 0.612 / 0.620.
3. **The distributional-dynamics rationale is contradicted.** `distributional_dynamics_hybrid_filters.md` A hypothesised that an MSE model regresses towards the mean and systematically under-transports hidden cloth. **N3 measured β = 0.98–0.99: no shrinkage.** D4 therefore survives only as a calibration and decorrelation tool. Likewise, the model-space bias correction (LDM) that `data_assimilation_model_error.md` ranked second has no average bias to remove (N3).
4. **The carrier and slaving transfers are contradicted on VR-Folding.** `cross_domain_deformable_tracking.md` ranked "carrier = layer above" first. `physics_mechanics.md` predicted slaving. N1/N6 show the covering cloth does not carry buried cloth in Obi. Both stay as hypotheses for real cloth (D8).
5. **The gravity claim was wrong** (§3).
6. **Layer gap.** `PROJECT_REVIEW.md` P2 cites a 0.16-spacing VR layer gap. The latest measurement is 0.70–0.76 (inventory contradiction 6; DRR §2.1). These are different statistics; the latter is current.
7. **The "floor beyond perfect motion needs shape priors" (0.32–0.38)** in `PROJECT_REVIEW.md` P1 is superseded. The tracked-point floor is 0.07–0.08 with oracle observations (inventory contradiction 2).
8. **Spine detail.** "13–52% layer-order ambiguity for 1–4 folds" (`SYNTHESIS_SPINE.md` A4) is exactly 0% for one fold. The 13–52% range is for 2–4 folds (topology table).

**Closures that were premature or confounded and deserve a second look** (inventory §2):
1. see-this-frame (training noise σ 0.029 vs real ~0.18; plumbing);
2. geodesic attention (+0.3% / +2.2% inside the ~3% retrain noise on 8 + 8 episodes);
3. training input noise (−4.6% on VR start in validation, not followed up);
4. the real-camera free-space push (wrong push direction);
5. robust inflation (stood in for the untested Student-t update);
6. the tangent guard (judged on accuracy, although it was built for honesty);
7. sparse anchors (wrong integration);
8. two-panel ARAP (a 3-episode smoke test);
9. Tops data (capacity hypothesis untested).

Also: the two rest-coordinate models were rejected individually but drove the −7.7% ensemble gain. They are useful as diverse members.

**Process lesson.** Pre-registered keep rules were not always applied as written (inventory contradiction 19). The Step 1 pass rule changed silently when the reference changed (contradiction 23). Every rule in §12 is therefore fixed in advance.

---

## 11. Novel research hypotheses and opportunities, with prior-art status

"Not found" means not found in the searches recorded in the named note. It is never proof of absence. Most researchers had 15–30 tool calls.

| # | Opportunity | Prior art found | Search basis | Honest status |
|---|---|---|---|---|
| H1 | Long-horizon recursive filter with **calibrated per-point uncertainty** for hidden cloth | None reports coverage for hidden cloth. ClothCast is a single sample; ClothCode uses token confidence only | `lit_recent_cloth_state.md` (~17 calls), `lit_recent_sweep_round2.md` (arXiv "cloth" listing back to ~5 Oct 2026, with gaps), `learning_world_models.md` Q2 | Open gap; the project already has a working instance (ACI) |
| H2 | **Hidden-only correspondence error and layer-order metrics** as a benchmark (SDK) | ClothCast reports occluded Chamfer; no layer-order or front-of-visible metric | `datasets_benchmarks.md` Q4 (datasets reviewed only) | Likely new as a benchmark; not a dedicated metric search |
| H3 | **EIG-chosen reveal actions** over an ensemble belief of continuous cloth geometry | POMDPs over small discrete cloth states (Doumanoglou 2014, Monsó, DAVS 2024); RSS 2025 belief space for rigid clutter | `manipulation_task_state.md` Q2, `manipulation_round2.md` Q2 (targeted searches in two rounds) | Not found; plausible contribution |
| H4 | **Fold-structured hybrid state** (layer order as a discrete latent) inside a filter | Miller et al. 2011 polygon models; CloSE fold lines; ClothCast layered depth; DefO-Flow and DAMA ordering terms; HANDLOOM rope crossings (not filtered) | `topology_folding_representations.md` Q3 (two targeted searches) | Not found as a filtered latent |
| H5 | **Non-crossing side memory per member** for cloth layers | CDCPD2 eq. 23 (rope); DefO-Flow layer-order penalty | `lit_recent_cloth_state.md` Q2 (~10 searches) | Application to folded cloth not found; the constraint itself is prior art |
| H6 | **Patch-mode Rao-Blackwellised EnKF** (discrete carrier modes) | OPF, OPNet carriers; contact-mode RBPF (Li, Lyu, Trinkle); no EnKF + RB regimes | `distributional_dynamics_hybrid_filters.md` B (one search, 3 Dec) | Not found; weakened by N1/N2 |
| H7 | **Empirical observability Gramian of a learned neural simulator** to certify unobservable hidden directions | Empirical Gramians for nonlinear and power systems | `distributional_dynamics_hybrid_filters.md` C ("not verified exhaustively") | Not found; diagnostic contribution |
| H8 | **Success-versus-hidden-error curve** (inject noise or swap the state, keep the planner) | MEDOR, sim-in-the-loop, Cloth-Splatting and GarmentLab ladders (discrete variants, not curves) | `manipulation_round2.md` Q3 | Not found; directly useful for the SDK |
| H9 | **CRPS-trained cloth dynamics** feeding an EnKF | Weather (FGN, AIFS-CRPS), PDE retrofits; Bocquet et al. IEnKF-G (generic) | `distributional_dynamics_hybrid_filters.md` A | Not found for cloth or deformables |
| H10 | **Invisible-marker endpoint ground truth for folded garments**, plus an under-table camera | STIR (surgery), DOT (UV dye, no folds); no under-table camera in cloth robotics | `datasets_benchmarks.md` Q2, `manipulation_round2.md` Q4 | Not found for folding |
| H11 | Characterisation: hidden error is **unbiased scatter ∝ carried distance**; buried cloth is **not carried by its cover** in VR-Folding | No inter-layer slip measurement in folded garments found | `physics_mechanics.md` Q1, `physics_simulators_round2.md` Q3 | Empirical finding about Obi; publishable only with a second simulator or real check |
| H12 | Whole-garment context matters for learned cloth forecasts (N7 mechanism) | Whole-garment per-frame estimators exist (GarmentTracking, ClothCode); the subset effect was not searched | none specific | Weak novelty; useful engineering |

Already prior art, so **not novel**:
- layered hidden-layer representations (ClothCast);
- material inference from context ("separate material from geometry": 2610.30988);
- a gripper-rigid prior plus a learned residual (ClothCast);
- generative full-state completion (UniClothDiff, ClothCode, 2610.30988).

---

## 12. Experimental roadmap (summary)

Detail, with exact protocols, is in `EXPERIMENTAL_ROADMAP.md`; how to resume is in `CONTINUATION.md`. Every rule below is fixed before its run. Where a rule is new here, it is marked [A]. Run at most two heavy jobs at once (15 GB RAM).

| Stage | Experiment | Distinguishes | Pass / kill rule | Time |
|---|---|---|---|---|
| 1 | **D2a in-filter**, real tracker, dev | Whether N7's rollout effect survives the filter | ≥ 3% VR start, VR-mid not worse (spine) | hours |
| 1 | **D1 test-set confirmation** plus cov95 | Dev selection luck vs a real gain | ≥ 3% VR-mid test, p < 0.05, start not worse, cov95 ≥ 0.90 (DRR §10) | 1–2 h |
| 1 | **Member drift correlation ρ** | Whether more members can pass −12% | New member pairs must show ρ < 0.78 to be worth adding [A] | hours |
| 1 | **D5 metrics**: next-grasp error, gating curves, Dcorr/A3cm | Whether our metric tracks task-relevant error; recompute the SOTA claim | — (measurement) | 1–2 h each |
| 1 | **Non-crossing build** (per member) | Structural layer memory vs nothing | ≥ 3% VR-mid, p < 0.05 [A] (prediction −5 to −10%) | 0.5–1 day |
| 1 | **Simple-fold residual** on ground truth | Full fold-state model worth it? | Build D3-full only if the hidden residual < today's error 0.84 (mean metric) [A] | hours |
| 1 | **Oracle mode-label headroom** (N3 rollout) | D9 identification vs spreading only | Build D9 only if ≥ 10% [A] | hours |
| 2 | **Second simulator re-run of N1, N6 and the floor test** (ClothCastBench, or own mass-spring) | L1 fundamental vs Obi artefact | If the covering cloth carries buried cloth (relative/own median < 0.3 [A]), reopen carrier priors | days |
| 2 | **Observability Gramian projection** | Is the in-plane drift in near-null directions? | If > 50% of the error energy lies in λ ≈ 0 directions [A], stop observation-side work | ~1 day |
| 2 | **Learned corrector, open loop** (prepared) | Learnable residual structure | ≥ 3% [A] (literature range −2 to −8%) | ~4 h |
| 3 | **D4 CRPS retrofit** of ParticleFormer | Calibration and decorrelation from distributional members | Spread/error ≈ 1 by carried-distance bin, and ρ lower than seeds [A] | days |
| 3 | **D2b canonical (panel, u, v) map** | Identity robustness on real cloth | Moved re-ID ≥ TAPNext++ 44% [A] | 1–2 days |
| 4 | **D6 peek value** in simulation | EIG reveal vs random reveal | Error drop per action cost above random [A] | weeks |
| 4 | **D7 sensing in simulation**: oblique and wrist views, tactile layer count as an observation | Which sensor removes which error | — | days–weeks |
| 4 | **State-swap task test** (MEDOR-style) | Does hidden-state error drive task failure? | — (curve) | weeks |
| 5 | **Real endpoint ground truth** (UV/IR ink), RGBench moved-point checks for every change | Real validity | — | hardware |

**What separates promising directions from attractive but ineffective ones.** These have already been shown to be attractive but ineffective:
- friction slaving on VR (N6);
- local rigidity (N2);
- shrinkage correction (N3);
- smoothing (19% reappear);
- identity inputs (held-particle oracle).

The stage-1 and stage-2 rows above are the tests that decide the remaining ones cheaply.

---

## 13. Answers to the 12 questions

**1. What is the scientific nature of the problem?**
It is recursive state estimation for a high-dimensional (675-coordinate), partially observed, contact-rich dynamical system. Formally it is a hidden Markov model whose hidden sub-state (buried, carried cloth) is driven by unobserved inputs: how each buried patch is dragged, slides or buckles. On the measured benchmark, the difficulty is an observability or identifiability gap in the forecast, not a weakness of the update rule (§1, §6.1). The error is unbiased scatter, about 14% of the distance carried [M] N3. All members share it, so it looks systematic within an episode, but it is not a correctable bias. There is a discrete part as well: layer order (λ), which is combinatorial and history-dependent. And there is a memory part: friction-locked slack.

**2. What are the fundamental obstacles?**
L1: buried-motion information is absent from the camera stream when it matters (N1, N2, N6; oracle tethers −4.4%). L2: layer order is ambiguous from a top view in 13–52% of 2–4-fold states, even with perfect identity [D]. L3: real cloth is stochastic, with 1.2–118 mm repeat spread [P]. L4: only the 19% of hidden particle-frames that reappear can be scored online. L5: the benchmark's buried-layer physics is unvalidated. L1 and L2 are fundamental relative to a single top camera and passive observation. L1 may be partly a simulator artefact (L5).

**3. What does the community know?**
- Generative full-state estimators and layered forecasters exist (ClothCast, ClothCode, UniClothDiff, 2610.30988). None filters over long horizons or reports calibrated hidden uncertainty, and none reports hidden-only correspondence error.
- Working manipulation avoids hidden state and fails mostly at grasps. Its named hidden-layer failures concern layer count or order at the grasp.
- Better state estimation still raises model-based task performance (MEDOR 0.391 → 0.651 → 0.800).
- Surgery estimates hidden causes, and multi-model averaging helps (2.93 vs 3.08 mm).
- DA: diverse-physics ensembles help even when every member is wrong; increment-learned corrections fail where nothing is observed.
- Video world models fail occlusion permanence (57.5% vs 96.4%).
- Touch counts layers in the gripper but does not locate buried cloth.

**4. What did we overlook?**
1. The benchmark's physics (L5) and determinism (L3): our "fundamental" findings are simulator-conditional.
2. The never-tracked surface. Today's state excludes it, and putting the whole garment in the state helps much more than expected (N7: −6.7% / −13.8%).
3. A double-counted real-tracker penalty in the SOTA comparison.
4. Metrics that do not penalise layer errors.
5. Several confounded rejections (§10).
6. Our metric (in-plane position of buried particles) is not what the literature says fails manipulation (layer count or order at the grasp; grasp precision). And 40–47% of grasp targets are hidden just before contact (N4).

**5. Which alternative formulations exist?**
Seven are developed in §5:
1. whole-garment state;
2. distribution or equivalence-class output;
3. task-oriented state with gating;
4. fold-structured hybrid state (s, θ, r);
5. motion-mode latent with carrier variables;
6. interaction as an information source (EIG reveal);
7. benchmark and ground-truth reform (second simulator, layer metrics, invisible-marker endpoint truth).

**6. What are the potential solutions?**
D1–D11 in §7:
- D1 diversified multi-model ensemble;
- D2a whole garment; D2b revealed-surface correspondence;
- D3 fold structure / non-crossing;
- D4 distributional dynamics;
- D5 task-oriented gating;
- D6 active reveal;
- D7 sensing;
- D8 benchmark reform;
- D9 mode latent;
- D10 corrector, bias correction and Gramian;
- D11 physics twin.

**7. Which have strong mathematical and experimental foundations?**
- **D1:** measured in-filter (−7.7%, p = 0.0005), with a DA basis (Meng & Zhang) and a quantitative saturation model (C1).
- **D3 non-crossing:** go-check measured (22–23% of hidden error), with complete origami constraints (Akitaya Theorem 1).
- **D2a:** measured in a rollout (N7), but post hoc and not yet in the filter.
- **D7:** published sensing gains (tactile layer counts, view ablations).
- **D10 Gramian:** standard control theory, verified formula; a diagnostic, not an improvement.

D4, D6 and D9 rest on analogues from other fields. N3 and N1 weaken D4's and D9's original rationales.

**8. Which combinations could be substantially better?**
- D2a × D1: different mechanisms, both cheap.
- D1 × D4: diversity by construction.
- D2b × D3: panel identity feeds layer order.
- D3 × D7: touch observes the discrete layer state.
- D5 × D6 × D4: a calibrated belief → confidence → act-or-reveal loop.

D9 × D1 may help calibration. D11 conflicts with a referee role. All combination effects are untested [A].

**9. What can realistically be implemented and validated?**
- **On existing data, within days:** D1 confirmation and diversification, D2a, non-crossing, D5 metrics, Dcorr/A3cm, the simple-fold residual, oracle mode headroom, the Gramian and the prepared corrector.
- **Within weeks:** D4 retrofit, D2b canonical map, second-simulator re-runs, and simulated sensing and reveal studies.
- **Needs hardware or new data:** real endpoint ground truth, tactile layer counting, active reveal on a robot, and task-success curves on real cloth.

**10. Where are genuine opportunities for new contributions?**
H1–H12 in §11. The strongest are:
- calibrated long-horizon hidden-cloth filtering (H1);
- hidden-only and layer-order benchmark metrics (H2);
- EIG reveal over a cloth belief (H3);
- a fold-structured filter state (H4);
- a success-versus-hidden-error curve (H8).

Each is "not found" only within the recorded searches. Layered representations, in-context material inference, and rigid-plus-residual forecasts are already prior art.

**11. Which experiments distinguish genuinely promising from attractive but ineffective directions?**
The stage-1 and stage-2 rows of §12:
- D2a inside the filter;
- D1 test confirmation and member ρ;
- the oracle mode-label headroom (D9);
- the simple-fold residual (D3-full);
- the second-simulator N1/N6 re-run (L1 real or Obi artefact);
- the Gramian projection (whether observation-side work can ever help);
- the state-swap task test (whether our metric matters for manipulation).

Each has a rule fixed in advance.

**12. What should be investigated next, and why?**
1. **Hours:** D2a in-filter, D1 test confirmation plus cov95 and ρ, task metrics plus Dcorr, the non-crossing build, and the simple-fold residual. They are cheap and decisive, and they act on the two measured levers.
2. **Days:** the second simulator and the Gramian. Every L1-based conclusion depends on them.
3. **Weeks:** D4, D2b and diverse members. These are the medium builds whose value the stage-1 results will size.
4. **Then:** the formulation shifts (D5/D6 loop, D7 in simulation).
5. **Finally:** real endpoint ground truth, which is the only way to make any hidden-state claim about real cloth.

---

## 14. Limitations of this investigation

- **Coverage.** Most round-1 researchers had about 15–30 tool calls. Each note lists unopened papers in its Gaps. Notable gaps:
  - simulators: C-IPC, DiffCloth, Warp/Newton VBD, ARCSim, MPM cloth;
  - DA: SPPT/SKEB, RTPS, Brajard, Gottwald and Bonavita numbers;
  - TrackCast, ViTrust, GPWM and FabricBench full texts;
  - Doumanoglou T-RO 2016;
  - DefO-Flow's occluded-error figure (graphic only);
  - the ClothCastBench release location;
  - the arXiv "cloth" listing before ~5 Oct 2026, with gaps.
- **Diagnostics are oracle or ground-truth analyses on simulated data.** N1–N8 ran on VR-Folding dev (70 T-shirts). Most use single-member, perfect-observation rollouts or true visible positions. None ran inside the full 48-member filter with a real tracker. Their mean-over-particle-frames statistic is not the headline median.
- **Post-hoc findings.** N7's whole-garment effect was not pre-registered, and its VR-mid figure is partly oracle initialisation. N3's interpretation was formed after the fact.
- **Crude models.** N5 uses a crude splat-visibility model (treat it as order-of-magnitude). N6 assumes 10 fps for acceleration units. N4's 40–47% may include hand occlusion of the grasp point, which was not checked.
- **Simulator-conditional claims.** VR-Folding's physics settings come from a later public repo, not confirmed as the dataset recorder. N1 and N6 are statements about Obi.
- **Derived formulas carry assumptions.** C1 assumes a shared-error model. The friction numbers are scaling arguments for woven cotton at about 60× our normal load. The Gramian floor is an inference.
- **Pending results.** The multi-model ensemble is dev-only, and its calibration is unchecked.
- **No real hidden ground truth was used anywhere.** All hidden-state numbers are simulated.

---

## 15. Addendum: corrections from the sibling documents (written after this report)

`MATHEMATICAL_ANALYSIS.md` and `POTENTIAL_SOLUTIONS.md` were finished after this report and refine five of its
statements. Where they differ, they take precedence.

1. **Observability, now measured on the learned model** (`MATHEMATICAL_ANALYSIS.md`, `studies/nd_math_gramian.py`,
   70 dev windows of 20 frames). An empirical observability Gramian shows that for 98% of hidden directions the
   visible cloth carries less than 1% of the information a direct observation would. Even with ideal use of the
   visible data, a hidden coordinate could not be pinned down better than ~2.9 spacings (median, observation noise
   0.2); the filter's 0.84–0.95 is already better than that, because it comes from the forecast. In-plane sliding of
   buried cloth is among the least observable motions. This strengthens limit L1 (§4). [D, on M data]
2. **Error growth law** (§3, N3; `nd_math_persistence.py`). The "excess error ≈ 12–17% of the distance carried" ratio
   holds in every bin. But the growth exponent γ = 0.89 is fragile: without the 2% of frames hidden > 40 frames it is
   0.59. Per-step errors are correlated 0.25–0.29 for one step and ~0 beyond two; each step misses the true hidden
   step by ~0.41–0.43 of its size. So the error is best described as a **short-memory random walk in distance
   carried**, not a steady proportional drift. Practical consequence: hidden uncertainty should grow with distance
   carried, not with time hidden.
3. **What β ≈ 1 shows** (§3, N3). It rules out a gain error that rescaling could fix; it does not rule out
   regression to the mean in general (a well-calibrated mean predictor also gives β = 1). On VR-mid, predicted carried
   displacements are ~5% shorter than the truth on average.
4. **Layer-order ambiguity** (§0 number 6, §4 L2). "13–52%" is the share of distinct top VIEWS that are ambiguous for
   2–4 folds (0% for one fold). Weighted by folded STATES it is **26–85%**, with 0.36–2.75 bits unresolved.
5. **Non-crossing constraint gain** (§7). Crossed estimates carry 22–23% of hidden error, but ~79% of wrong-layer
   squared error is in-plane, which side memory does not fix directly. Realistic gain ≈ 2–3% (arithmetic,
   `POTENTIAL_SOLUTIONS.md` D3a) unless correct side memory improves later forecasts. The earlier −5% to −10% (DRR
   §10) is likely optimistic.
6. **Whole-garment mechanism** (§3, N7; `nd_math_subset.py`). Replacing the model's centre point with the true
   whole-garment centre makes errors worse (+3.9% / +4.3%). The N7 benefit therefore comes from the folded-under
   particles themselves, not from a centring artefact, so no cheap "re-centre" fix replaces D2a.
7. **Multi-model ceiling** (C1). Predictions −9.8% / −5.5% at 6 models and −11.9% / −6.6% with unlimited models.
   The measured VR-mid gain has a rough 95% interval of −3.4% to −12.1%, so the unlimited-model limit could be
   anywhere from ~−5% to ~−19%. Measuring member drift correlation directly (roadmap) is required.
8. **Headline metric definition.** The project code (`perception/metrics.py`) takes the median over episodes of each
   episode's time-averaged per-frame MEAN hidden error (`POTENTIAL_SOLUTIONS.md`). All historical numbers use that
   definition. The N1–N8 diagnostics use the mean over hidden particle-frames, as stated in each table.
9. **Detectable effect sizes** (`MATHEMATICAL_ANALYSIS.md` §12). On dev (70 garments), a 3% change is detectable only
   if it acts uniformly across garments; an effect as uneven as the multi-model ensemble needs ~6%. A real-world check
   needs roughly 60–130 paired episodes to confirm a 5% effect. Training-data scaling on VR-mid has largely flattened
   (exponent 0.036).

---

## 16. Gap round (3 Dec 2026, evening): what the further round changed

A further round closed most coverage gaps listed in §14 and `CONTINUATION.md`. Four new notes
(`gap_simulators.md`, `gap_recent_and_datasets.md`, `gap_estimation_learning.md`,
`gap_tactile_friction_vrfolding.md`) and replication runs (`own_diagnostics.md`, "Gap round RESULTS", N9).

**1. Every diagnostic replicates on the 208-garment test set** (all verdicts unchanged; all quantities within ±15%
of dev except the grasp-target error, which is larger on test, median 0.62 / 0.65 vs 0.48 / 0.47):
- whole-garment state vs today: **−13.1% / −5.4%** on test (dev −13.8% / −6.7%); observing the revealed surface
  adds −3.8% / −2.8% (p ≈ 1e-13);
- observability Gramian on 208 test windows: 98% of hidden directions get < 1% of a direct observation's
  information; best possible precision from visible data, median 2.92 spacings; in-plane motions are ~3× less
  observable than vertical ones;
- N1 (covering-layer transfer 1.25 vs filter 0.84), N2, N3 (β 0.97–0.98, rescaling −0.4%), N6, N8 identical within
  noise.
- On 70 Tops (a category the T-shirt model never saw) the model's errors are ~7% SMALLER than on T-shirts and the
  whole-garment benefit is larger (−16.3% / −7.9%). In simulation the model transfers across categories; the failure
  on real RGBench garments is therefore a sim-to-real effect, not a category effect.

**2. Benchmark physics (L5).** The recorder is certainly Unity + Obi, but the public VR-Garment repo is probably a
LATER version than the one that recorded VR-Folding (repo created after the data upload; different gloves; 1,700-
particle blueprints vs 4,434-vertex released meshes). Our own test (N9) of gravity from falling cloth is
inconclusive: consistent with g = 9.81 at 10 fps or g ≈ 3 at 6 fps; hand speeds cannot separate the two. So L5
stands as stated: the buried-layer physics of the benchmark is unknown, not just unvalidated. No simulator in the
literature (C-IPC, DiffCloth, VBD/OGC, HOOD, ContourCraft, ARCSim, reduced-order models) has been validated against
real stacked or folded cloth (`gap_simulators.md`). Newton's VBD/OGC is the only stack-capable, maintained,
GPU-sized option — as a diverse ensemble member, not a referee.

**3. The hidden error is random-type, and the literature now says what to do with that** (`gap_estimation_learning.md`):
- model-error methods split into random-error (SPPT, SKEB, additive inflation, per-member sampled model error) and
  systematic-error (bias models, weak-constraint 4D-Var, increment learning) families. Our error is unbiased and
  forgets itself within ~2 frames, so it belongs to the random family; bias correction has nothing to correct.
- closest precedent: ECMWF's SPPT (tendency × (1 + μr), r a correlated random field), smallest-scale σ 0.52 —
  similar in size to our per-step miss of ~0.4. A Lorenz-96 study (Mitchell & Carrassi 2015) shows per-member sampled
  model error improves unobserved variables only where they are coupled to observations; our Gramian says the coupling
  is tiny, so expect better calibration, not a lower median. Relaxation-to-prior-spread cannot help hidden particles
  at all (it only inflates where observations shrank the spread).
- Krener & Ide 2009 (opened): Gramian formula confirmed; the unobservability index is 1/√λ_min (corrected in
  `MATHEMATICAL_ANALYSIS.md` §5).
- negative-correlation training of the 3 ensemble models is a cheap untested way to lower their correlation ρ ≈ 0.78;
  at ρ = 0.6 the 3-model formula gives −14.4% (arithmetic, not evidence; the gap note's "−17%" is an arithmetic slip).

**4. Recent literature (Sep–Dec 2026, sweep completed but sampled where listings were truncated).** Still no paper
reports calibrated uncertainty or occluded-region error for cloth under folds. Independent support for our design:
PointCast loses to ParticleFormer on real cloth (32.20 vs 31.65 mm) and zero-shot cloth (42.20 vs 32.43 mm);
ViTrust (learned per-point observation trust) is a published counterpart of our sceptical gate (cloth track error
−12.6%); RoboTrack shows real-robot point tracking is hard (best 63.9 AJ vs 85.5 on an easier benchmark), consistent
with our real-tracker penalty. cRVAE (2609.10308) is the closest new full-shape estimator (no uncertainty).

**5. Data.** ClothCastBench is not released; cloth-var has released only one sample episode; FoldNet++ is live
(224 GB, CC BY-NC) but meshes/depth are not confirmed; Flat'n'Fold is request-only. There is still no downloadable
dataset — real or simulated — with layered hidden ground truth other than VR-Folding.

**6. Manipulation and touch.** De Gusseme et al. 2025 (towels): 28% end-to-end success; multi-layer "edge exposure"
failures ≈ 39% of categorised failures — the first counted share of a layer-related failure. DenseTact's 98.2% layer
count was on one silk handkerchief only; RoTipBot fails when layers stick. No tactile method senses cloth away from
the gripper. Real cloth-on-smooth-surface friction (µs ≈ 0.36–0.55 for knits, Rasheed et al. 2020 supplement) is
about half of Obi's cloth µs 1.0 — the benchmark may bias towards layers shearing over a stuck bottom layer
(inference). Sülar 2013 ranges clarified: 0.57–1.14 / 0.12–0.72 are per-direction columns, 0.67–1.14 / 0.15–0.70 the
mean columns.

**Net effect on the conclusions:** none of §0's conclusions changes. Confidence rises in L1 (now replicated on 208
garments and opened at the source), in D2a (whole-garment state holds on test and Tops), and in treating the hidden
error as random-type (calibration, decorrelated members). L5 shifts from "unvalidated" to "unknown".

---

## 17. Interdisciplinary technology round (3 Dec 2026, late): pointer and headline results

A further investigation looked beyond DOM research for technologies, industrial practice and architectures from any
field. Eight documents: `INTERDISCIPLINARY_RESEARCH.md`, `TECHNOLOGY_DISCOVERY.md` (169 technologies),
`TECHNOLOGY_TRANSFER_ANALYSIS.md` (15 transfers), `COMPLETE_DOM_ARCHITECTURE.md` (6 architectures),
`SYSTEM_BOTTLENECKS.md`, `INNOVATION_OPPORTUNITIES.md` (19 hypotheses), `ENGINEERING_FEASIBILITY.md`,
`CROSS_DISCIPLINARY_EXPERIMENTS.md` (25 experiments). Notes: `research_notes/DOM interdisciplinary technology
discovery/`.

Headlines:
1. No non-contact technology in any field examined locates cloth buried under folds at useful speed, cost and safety
   (terahertz ≥ €100k and 6–25 s per garment; CT hours; radar ~3.75 cm; UWB/RFID coarser). Only instrumenting the
   garment does (surgical EM trackers, ~1 mm, up to 32 coils).
2. Every industry that handles cloth reliably removes hidden state instead of estimating it (standardise, singulate by
   hanging, clamp corners, constrain on tables/rollers, temporary stiffening, reject path, human at the hardest step);
   industry runs 600–1,500 items/h vs 30–157/h for research and learned folders.
3. Own experiments (simulation, dev 70): in-garment beacons in the full EnKF give −6.1 / −12.2 / −20.3% (VR-mid) and
   −1.7 / −7.8 / −15.2% (VR start) for 4 / 8 / 16 points — consistent but linear (~1% per point), go rule failed → a
   test-kit / ground-truth instrument, not a deployment fix. A perfect backlit layer-count image makes error worse
   (+3.0 / +6.0%). Holding buried error under ~4 cm would need a reveal about every 2 s → reveals are a between-stroke
   check.
4. Strategic reading: the field's biggest unmet need is REAL hidden-state ground truth; an EM-instrumented test
   garment plus task metrics is a capability nobody offers and fits the project's testing-SDK goal.
5. Engineering: the filter's correction step (float64 CPU, 23–129 ms) dominates its cost; a float32 GPU port would be
   ~16× faster (2.7–7.4 ms), giving tracker + filter 13–14.5 Hz on the laptop; ~150–250 ms per frame in the research
   harness is unprofiled.
