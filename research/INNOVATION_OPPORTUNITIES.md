# Nineteen testable bets beyond better estimation

> **Update after writing (3 Dec 2026, final N10 and N11 results).** This document was written while N10 was still
> running; rows marked "running", "partial" or "pending" are superseded by the final table in
> `research_notes/DOM interdisciplinary technology discovery/own_experiments.md`:
> through-occlusion beacons in the full EnKF, K = 4 / 8 / 16 → VR-mid **−6.1% / −12.2% / −20.3%**, VR start
> **−1.7% / −7.8% / −15.2%** (better on 93–100% of garments at K ≥ 8). The pre-registered go rule (K = 8 ≥ 15% on both
> protocols) **failed**; the gain is roughly linear, ≈ 1% per beacon, so in-garment point sensing is a test-kit /
> ground-truth instrument rather than a cheap fix. N11 (backlit layer-count image) is now recorded there too:
> +3.0% / +6.0% worse, go rule failed.

**Date:** 3 Dec 2026. **Project:** `D:\Perception`, a testing system / SDK for deformable object manipulation (DOM), cloth and garments first.

**What this document is.** A ranked list of 19 potentially unexplored research directions, technology combinations, alternative formulations and experimentally testable hypotheses that came out of the interdisciplinary round. Each item states the hypothesis, its type, its scientific foundation, its prior-art status with the search basis the notes record, what it would change in the system, a minimal falsifying experiment with a pass rule, expected value and risk, and cost. Items are ranked by expected value per unit cost with the method in §1.3, and each is marked for whether it can be tested on existing data without hardware. The estimator directions D1–D14 in `POTENTIAL_SOLUTIONS.md` are not repeated; items that touch them say so and add only what is new. The novel-hypothesis list H1–H12 in MASTER §11 is likewise referenced, not duplicated.

**Sibling documents.** `COMPLETE_DOM_ARCHITECTURE.md` (architectures A1–A6; several items here are the open questions those architectures depend on), `INTERDISCIPLINARY_RESEARCH.md`, `TECHNOLOGY_DISCOVERY.md`, `TECHNOLOGY_TRANSFER_ANALYSIS.md`, `SYSTEM_BOTTLENECKS.md` (bottlenecks B1–B12), `ENGINEERING_FEASIBILITY.md`, `CROSS_DISCIPLINARY_EXPERIMENTS.md` (where the experiments below are to be pre-registered in full), `MASTER_RESEARCH_REPORT.md` (MASTER §n), `POTENTIAL_SOLUTIONS.md`, `EXPERIMENTAL_ROADMAP.md`.

**Sources and labels.** Every number is copied from the notes in `research_notes/DOM interdisciplinary technology discovery/` (cited by note name), from `SYNTHESIS_SPINE.md`, from MASTER §0, §4, §11, §16, from `SDK_DESIGN.md` / `PROJECT_REVIEW.md`, or from the project's result files. Labels: **PUBLISHED** (in the cited source; "search summary" = seen only in a search excerpt), **DERIVED** (calculation shown or referenced), **ASSUMED** (not sourced), **VENDOR CLAIM**, **[M]** (measured in this project). Pass thresholds in the experiments are **proposed decision rules**, not results; they should be frozen before each run, as the project's own N-series did.

**Prior-art rule.** No item claims novelty outright. "No prior art found in the searches recorded in `<note>`" means exactly that: the named note searched (usually 15–30 tool calls in total) and did not find it. Where a note did not run a targeted search for the idea, the item says so.

**Terms.** Buried / hidden cloth: cloth under folds. Spacing: 1 ≈ 4 cm. EnKF: the project's 48-member ensemble Kalman filter over 225 template points. Spread: disagreement between the 48 members, the filter's uncertainty. Innovation / NIS: observed minus predicted, normalised by predicted uncertainty. Reveal: an action that makes buried cloth visible. VR-mid / VR start: the VR-Folding protocols; VR-mid is the headline metric. Stroke: one fold action from grasp to release.

---

**Bottom line.** The interdisciplinary round produced few ideas that see buried cloth and many that change **when the system needs to**: borrow the aerospace runtime-assurance switch to trigger reveals from the filter's own spread, borrow radiotherapy's intermittent re-measurement and planning margins, borrow composites' "log each ply before it is covered" and web handling's "constrain, then sense", and borrow the efference-copy principle to treat innovations as a failure alarm. All of the top nine items can be tested **on existing VR-Folding and RGBench data at zero hardware cost**, mostly within days, and together they decide whether the project's belief-gated architecture (A2) is worth building. The highest-value single item is the **electromagnetic-coil test-kit garment** (I-11): it would give the field its first real hidden-state benchmark and the first validation of any cloth simulator on stacked cloth, but it ranks eleventh because its price is not found and it needs weeks of building. The own experiments already prune the list: reveals belong between strokes (N12), a perfect layer-count image fails as a location constraint (N11), and in-garment beacons help by **−6.1% (K = 4) and −12.2% (K = 8) on VR-mid** [M], below the 15% go threshold for using them as a deployment sensor (N10, partial). Two ideas that sounded strong rank last: VLA gating (no compute, no robot) and wrist force sensing for multi-layer grasps (cloth forces probably sit in the regime where force-anomaly detection fails, AUROC 0.14–0.37).

---

## 1. How the bets are typed, checked and ranked

### 1.1 Types

| Type | Meaning |
|---|---|
| **Entirely new idea** | No instance of the principle applied to this kind of problem was found in the recorded searches |
| **New application** | An established technology or principle from another field, applied to DOM for the first time as far as the recorded searches show |
| **Engineering integration** | Combining known components; no novelty claimed, value is in making the system work |

### 1.2 What "testable on existing data" means

**Yes** = runnable on VR-Folding (dev 70 / test_all 208 T-shirts) or RGBench with the existing code and the laptop. **Own sim** = needs new actions run in the project's GPU PBD simulator (`perception/filters/pbd.py`, `perception/data/sim.py`), no hardware; results inherit that simulator's unvalidated buried-layer physics (MASTER L5). **Partly** = needs new annotation or rendering. **No** = needs hardware.

### 1.3 Ranking method

Each item gets three judgements, made by this writer from the evidence quoted in the item:

| Score | Scale |
|---|---|
| **Value V** (1–5) | Size of the effect on the project's key bottlenecks if the hypothesis holds: buried-cloth unobservability (B1), missing ground truth (B6), grasp and layer control (B3, B2), visible identity (B5). 5 = changes what the SDK can claim or unblocks evaluation; 1 = marginal |
| **Probability P** | Chance the pass rule is met, from the evidence: **L** = 0.25, **M** = 0.5, **H** = 0.75 |
| **Cost C** (1–5) | 1 = hours to a day on existing data; 2 = days of coding and GPU on existing data; 3 = weeks, or new runs in the own simulator, or new annotation; 4 = cheap hardware plus a capture rig; 5 = a robot or hardware whose price was not found |

**Rank score = V × P / C.** Ties are broken by testability on existing data, then by V. The scores are judgements, not measurements; their purpose is to make the ordering explicit and arguable. Expected value per cost is not the same as strategic value: I-11 has the highest V and ranks mid-table only because its cost is unknown.

---

## 2. Ranked summary

| Rank | Item | Type | Existing data? | V | P | C | Score |
|---|---|---|---|---|---|---|---|
| I-1 | Predict-only steps between 5–10 Hz updates lose little accuracy | Engineering integration | Yes | 3 | H | 1 | 2.25 |
| I-2 | The filter's spread is a usable run-time reveal trigger (Simplex-style switch) | New application | Yes | 4 | M | 1 | 2.00 |
| I-3 | Spread-triggered reveals between strokes match every-stroke reveals at half the count (N12 follow-on) | New application | Yes (upper bound) | 4 | M | 1 | 2.00 |
| I-4 | Log-at-covering prior beats the forecast for buried patches that do not move | New application | Yes | 3 | M | 1 | 1.50 |
| I-5 | In-garment point count vs filter gain saturates; placement beats count (N10) | New application | Yes | 3 | M | 1 | 1.50 |
| I-6 | Uncertainty-margin grasp choice (radiotherapy target margins) cuts grasp-target error | New application | Yes | 3 | M | 1 | 1.50 |
| I-7 | Task-relevant observability: task outputs are better observed than generic hidden directions | Entirely new idea | Yes | 4 | L | 1 | 1.00 |
| I-8 | Innovation ("surprise", efference copy) chart detects grasp-state and tracker failures | New application | Yes | 3 | M | 2 | 0.75 |
| I-9 | Tactile layer count at the grasp as a discrete observation of layer count and order | New application | Yes (simulated sensor) | 3 | M | 2 | 0.75 |
| I-10 | Constrain-and-pin folding shrinks carried buried drift | New application | Own sim | 4 | M | 3 | 0.67 |
| I-11 | EM-coil test-kit garment: real hidden ground truth and first simulator validation on stacked cloth | New application | No (N10 simulates part) | 5 | M | 5 | 0.50 |
| I-12 | Sewing-pattern templates give re-identifiable landmarks | New application | Partly | 3 | M | 3 | 0.50 |
| I-13 | Knit/woven and friction-class priors change buried drift; bending does not | New application | Own sim | 3 | M | 3 | 0.50 |
| I-14 | Factor-graph (Theseus) analysis step as a sensor plug-in interface | Engineering integration | Yes | 2 | H | 3 | 0.50 |
| I-15 | Temporary stiffening (PVA) as an evaluation tool | New application | No | 3 | M | 4 | 0.38 |
| I-16 | Per-garment latent updated from visible innovations narrows the real-garment gap | New application | Yes | 3 | L | 2 | 0.38 |
| I-17 | Layer-count changes as fold-history bookkeeping for layer order | New application | Yes (perfect-count upper bound) | 3 | L | 2 | 0.38 |
| I-18 | VLA proposer + estimator gate beats VLA alone | Engineering integration | No | 3 | L | 5 | 0.15 |
| I-19 | Wrist force/torque anomaly detection separates 1-ply from 2-ply grasps | New application | No | 2 | L | 5 | 0.10 |

Items I-1 to I-9 plus I-14, I-16 and I-17 (twelve in all) can be tested without hardware on existing data; I-10 and I-13 need only the own simulator.

---

## 3. The hypotheses

### I-1 — Predict-only steps between 5–10 Hz updates lose little accuracy

| Field | Content |
|---|---|
| **Statement** | Running EnKF predict-only steps (ParticleFormer forecast from the known gripper pose) between tracker updates at 5–10 Hz keeps hidden error within a few percent of updating every frame, so a laptop can run A2 at ≥ 30 Hz prediction and 5–10 Hz correction |
| **Type** | Engineering integration |
| **Foundation** | Multi-rate estimation and action chunking: ~10 Hz inference sustains ~30 FPS execution (PUBLISHED, [NVIDIA GR00T](https://developer.nvidia.com/isaac/gr00t/llm-info.md)). L1: visible updates carry < 1% of the information about buried motion for 98% of hidden directions (MASTER §16), so skipping updates should cost little on hidden error; visible error should grow with the gap |
| **Prior art** | Chunked asynchronous execution is standard practice (`computing_software_systems` Q4). "No published evidence was found that cloth folding needs 30 Hz state estimation" (`computing_software_systems` Q9 Gaps). No novelty claimed |
| **What it changes** | Whether A2 fits the laptop: the serial budget is **87–279 ms per frame, 3.6–11.4 Hz** (DERIVED, `computing_software_systems` Q9); sets the SDK's update-rate preset |
| **Minimal experiment** | Re-run the dev-set filter (the N10 reference configuration) with the analysis applied every 2nd and every 3rd frame and predict-only in between; report VR-mid / VR start hidden median and visible error; profile forecast vs analysis time per step on the RTX 4050 (the split is unmeasured). Caveat: VR-Folding's frame rate is 6 or 10 fps (N9 inconclusive), so "every 2nd frame" means roughly 3–5 Hz |
| **Pass rule** | Every-2nd-frame updating worsens the hidden median by ≤ 3% on both protocols **and** one forecast step takes ≤ 33 ms. Fail → update every frame and accept 3.6–11.4 Hz |
| **Value / risk** | V 3, P H. Risk: the frame-rate ambiguity makes the Hz mapping approximate; the forecast may dominate EnKF cost, making ≥ 30 Hz prediction impossible regardless |
| **Cost** | C 1: hours of GPU on dev (one configuration takes ~1 h per VR set on the full test set, `PROJECT_REVIEW.md` P7) |

### I-2 — The filter's spread is a usable run-time reveal trigger

| Field | Content |
|---|---|
| **Statement** | The EnKF's hidden-region spread, available at run time, identifies stroke ends whose true buried error exceeds a tolerance well enough to replace N12's trigger, which used the **true** carried displacement and is therefore unavailable on a robot |
| **Type** | New application: aerospace runtime assurance (Simplex decision module) + radiotherapy intermittent re-measurement, applied to a cloth belief |
| **Foundation** | Simplex switches from a performant controller to a verified fallback near the edge of the recoverable set ([Hobbs et al.](https://coogan.ece.gatech.edu/papers/pdf/hobbs2022csm.pdf); [Black-Box Simplex](https://arxiv.org/pdf/2102.12981)). Radiotherapy re-images and refits when drift appears; drift 2.4 ± 1.2 → 1.7 ± 0.8 mm with more frequent updates (search summary, `medical_scientific_emerging` Q1). Own: hidden excess error ≈ 0.14 × net carried distance [M] (N3); the filter's spread grows for long-hidden parts (`PROJECT_REVIEW.md` §2) |
| **Prior art** | Confidence-gated reveal exists with a scalar correspondence confidence (CoRL 2025: threshold 6e-6, rotate 30° and retry, [arXiv 2509.03889](https://arxiv.org/html/2509.03889v1)). "No published Simplex or CBF application to deformable-object manipulation was found" (`control_automation_fieldrobotics` Q3 Gaps); "No quantified comparison of confidence gating on vs off" (`complete_systems_bottlenecks` Q5 Gaps); spine §5: no cloth paper found for spread-as-trigger. MASTER H3 (information-gain reveal over a continuous cloth belief): not found |
| **What it changes** | The supervisor of A2; the SDK exposes a calibrated "reveal now" signal, a richer gate than a single confidence scalar |
| **Minimal experiment** | Dev 70, then test_all. Segment strokes by gripper close/release. At each stroke end compute the 90th percentile of per-point spread over hidden particles; label stroke ends whose true 90th-percentile hidden excess error exceeds 2 spacings (~8 cm, the tolerance at which N12 found 80–90% of episodes need no reveal). Compare against a run-time kinematic proxy: 0.14 × the gripper's net displacement during the stroke |
| **Pass rule** | AUROC ≥ 0.75 on both protocols **and** ≥ 0.05 above the kinematic proxy. If the proxy is as good, use it (cheaper) and drop spread from the trigger |
| **Value / risk** | V 4, P M. Risk: the hidden error is shared by all members (MASTER §0), so spread may rank episodes by carried distance only; ACI calibrates the level of uncertainty, not its ranking. Also, the trigger cannot be a certificate: "hidden cloth error below X cannot be certified, because it is unobservable" (`control_automation_fieldrobotics` Block 8) |
| **Cost** | C 1 |

### I-3 — Spread-triggered reveals between strokes match every-stroke reveals at half the count

| Field | Content |
|---|---|
| **Statement** | A policy that reveals after a stroke only when I-2's trigger fires keeps stroke-end buried error within ~8 cm almost as well as revealing after every stroke, with far fewer reveals |
| **Type** | New application: industrial laundry reset (hang, regrasp lowest point, lay flat), STAR's re-image after every stitch with re-plan when tissue moved > 3 mm ([arXiv 2107.01288](https://arxiv.org/pdf/2107.01288)), radiotherapy refit |
| **Foundation** | N12 [M]: holding buried error under ~4 cm needs **29 reveals/min**, impossible mid-stroke; at ~8 cm the median is **0/min** and **80% (VR start) / 90% (VR-mid)** of episodes need none. Industry and working robots verify after each fold |
| **Prior art** | Verify-after-act and reset primitives are prior art (FlingBot, Cloth Funnels, CoRL 2025, laundry separators). Scheduling reveals from a continuous ensemble belief: not found (MASTER H3, searched in `manipulation_task_state.md` Q2 and `manipulation_round2.md` Q2). `POTENTIAL_SOLUTIONS.md` D6 covers expected-information-gain choice of *which* reveal; this item is about *when*, and is cheaper |
| **What it changes** | A2's reveal policy and the tolerance preset; how much robot time reveals cost |
| **Minimal experiment** | On recorded episodes, model a reveal as N12 did: reset hidden particles to truth and re-initialise spread to observation noise at the stroke end. Compare four policies: never; every stroke; spread-triggered (threshold set on dev, frozen for test_all); oracle (N12 rule) |
| **Pass rule** | On test_all, both protocols: the spread-triggered policy's 90th-percentile stroke-end buried error is within 10% of the every-stroke policy's while using ≤ 50% of its reveals |
| **Value / risk** | V 4, P M. Risk: the idealised reveal is an upper bound; real reveals take time, change the state and may not expose all buried cloth (four oblique cameras see only +10–12 extra buried points [M], N5) |
| **Cost** | C 1 (after I-2) |

### I-4 — Log-at-covering prior beats the forecast for buried patches that do not move

| Field | Content |
|---|---|
| **Statement** | Freezing a region's estimate at the moment it becomes covered, and keeping it frozen unless the region is being carried, beats the learned forecast for buried patches that do not move |
| **Type** | New application: composites "inspect each ply before it is covered" |
| **Foundation** | Automated fibre placement profiles each course before the next covers it; one system identifies **92%** of tow ends (search summary, [Electroimpact](https://ei.electroimpact.com/WhitePapers/2015-01-2608.pdf)). It works because covered plies are pinned by tack and vacuum (`control_automation_fieldrobotics` Q2). Own: covering cloth does **not** carry buried cloth in VR-Folding (oracle transfer 1.25 vs filter 0.84) [M] (N1); on real RGBench garments the filter **loses to hold-last on drop-outs of still cloth** [M] (`SDK_DESIGN.md` limit 2), which is exactly the case freezing targets |
| **Prior art** | The control note presents it as "a hypothesis, not a published result" (`control_automation_fieldrobotics` Q2 inferences) and ran no cloth-specific search for it. Hold-last is an existing project baseline; the new part is the run-time selector between frozen and forecast |
| **What it changes** | A per-region switch in the EnKF (frozen prior mean, small process noise); makes A5's pinning directly useful to the estimator |
| **Minimal experiment** | Selector: freeze hidden particles whose geodesic distance to any closed gripper exceeds d (d ∈ {2, 4} spacings, chosen on half of dev); otherwise use the filter. Report hidden median on dev and test_all, stratified by true net displacement while hidden (< 0.5 vs ≥ 0.5 spacing); repeat on RGBench reappearance |
| **Pass rule** | ≥ 3% better hidden median on both protocols on test_all (paired p < 0.01), with the gain coming from the run-time selector rather than only from the oracle "did not move" stratum |
| **Value / risk** | V 3, P M. Risk: on VR-Folding the forecast may already hold unmoved cloth still, leaving no gain in simulation; the real-data gain may be larger but RGBench has no hidden ground truth (only reappearance) |
| **Cost** | C 1 |

### I-5 — In-garment point count vs filter gain saturates; placement beats count (N10)

| Field | Content |
|---|---|
| **Statement** | The filter gain from K always-observed in-garment points (an EM-coil measurement mode) grows with K but saturates, and placing points on the cloth that gets carried matters more than adding points |
| **Type** | New application: surgical EM tracking used as a live measurement inside a cloth EnKF |
| **Foundation** | EM fields pass through fabric; NDI Aurora V3 0.70 / 1.10 mm RMS, up to 32 five-DoF coils, 40 Hz (search summary, [NDI](https://www.ndigital.com/?p=180)). Radiotherapy: correlation between a fiducial and the target "deteriorates with increasing distance" ([PMC2953601](https://pmc.ncbi.nlm.nih.gov/articles/PMC2953601)). A direct observation is fully informative for its own coordinates and reaches neighbours only through the motion model (`sensing_instrumentation` Q1 inference, not computed) |
| **Prior art** | "No published study of EM coils sewn into garments for deformable-object tracking was found" (`sensing_instrumentation` Q1 Gaps); "No published experiment combines any of these instruments with a cloth state estimator" (Q5 Gaps); `medical_scientific_emerging` Q3: not searched in depth |
| **Results so far** [M] (`own_experiments.md`, `studies/results/nd_beacons.json`; dev 70; full 48-member EnKF; K points by farthest-point sampling, never occluded, ordinary observation noise; reference VR-mid 0.670, VR start 0.589) | **K = 4:** VR-mid 0.629 (**−6.1%**; better on 70%; p = 4e-5); VR start 0.579 (**−1.7%**; 66%; p = 0.018). **K = 8:** VR-mid 0.588 (**−12.2%**; 93%; p = 9e-12); **VR start pending. K = 16: both pending.** Predictions were K = 4 −5 to −12%, K = 8 −10 to −25%, K = 16 −20 to −40%; VR-mid results so far fall inside them, K = 4 VR start falls below. The pre-registered go rule (K = 8 ≥ 15% on both protocols) **cannot pass**, because K = 8 VR-mid is already −12.2% |
| **What it changes** | Whether A3's bench also offers a "measurement mode" that feeds coils into the filter, and how many coils to buy |
| **Minimal experiment (follow-up)** | Complete K = 16. Add two variants at K = 8: placement on the particles with the largest carried displacement in training episodes (vs farthest-point sampling), and 1–2 mm observation noise (the coil class, as `sensing_instrumentation` Q5 suggested) instead of ordinary noise |
| **Pass rule (follow-up)** | Placement-aware K = 8 beats farthest-point K = 8 by ≥ 5 percentage points on VR-mid, **or** K = 16 reaches ≥ 20% on VR-mid. If neither, classify in-garment points as ground truth only |
| **Value / risk** | V 3, P M. Risk: simulated coils have no cables, no metal distortion and no drape change |
| **Cost** | C 1 (runs already scripted) |

### I-6 — Uncertainty-margin grasp choice cuts grasp-target error

| Field | Content |
|---|---|
| **Statement** | The filter's per-point spread predicts per-point error at hidden grasp targets well enough that choosing, among candidates close to the intended grasp point, the one with the smallest spread reduces the realised grasp-target error |
| **Type** | New application: radiotherapy planning target volume (plan with a margin over the uncertainty) |
| **Foundation** | Radiotherapy plans a margin around the uncertain target instead of trusting the estimate (`medical_scientific_emerging` Q1 inference). Own: **47% (VR-mid) / 40% (VR start)** of grasp targets are hidden one frame before the grasp; median error on test **0.62 / 0.65 spacings**; hidden error sits mostly on the outline (68% / 63%) [M] (MASTER §16, `SYSTEM_BOTTLENECKS.md` §4.2) |
| **Prior art** | The medical note proposes it as an inference; no DOM search was recorded. Related open item MASTER H8 (success-versus-hidden-error curve): not found (`manipulation_round2.md` Q3) |
| **What it changes** | A2's planner and the SDK output "grasp target + 90% radius" (`POTENTIAL_SOLUTIONS.md` D5 defines the task outputs; this item tests whether their uncertainty is decision-useful) |
| **Minimal experiment** | Test-set grasp events. (a) Spearman correlation between each hidden grasp target's predicted 90% radius and its realised error. (b) For each event, candidates = particles within 1 spacing of the intended one; compare the realised error at the intended particle with that at the minimum-spread candidate |
| **Pass rule** | ρ ≥ 0.4 **and** the minimum-spread choice cuts median grasp-target error by ≥ 15% while staying within 1 spacing of the intent |
| **Value / risk** | V 3, P M. Risk: as in I-2, error shared by all members limits spread's per-point ranking power |
| **Cost** | C 1 |

### I-7 — Task-relevant observability

| Field | Content |
|---|---|
| **Statement** | The 98% of hidden directions that the camera barely observes are mostly directions that do not change the task outcome (fold-line position, corner positions, next grasp target), so the task quantities are far better conditioned than L1 suggests |
| **Type** | Entirely new idea: applying the optimal-feedback-control minimal intervention principle to the observability of a learned cloth model |
| **Foundation** | Optimal feedback control corrects deviations only when they interfere with the goal, letting variability grow in task-irrelevant directions ([Todorov & Jordan 2002](https://pubmed.ncbi.nlm.nih.gov/12404008/)). Empirical observability Gramian (Krener & Ide 2009; MASTER §16): median best-possible precision from visible data 2.92 spacings; in-plane motion ~3× less observable than vertical |
| **Prior art** | "I found no paper that frames cloth control explicitly as minimal intervention on buried state" (`biology_human_manipulation` Q3.3). MASTER H7 (Gramian of a learned neural simulator): not found, "not verified exhaustively". No prior art found in the searches recorded in those notes for a task-projected Gramian |
| **What it changes** | If it passes: re-scope the SDK's primary product to task outputs (D5) and stop treating every hidden point as equally important. If it fails: strengthens the case that only reveals, fixtures and measurement help |
| **Minimal experiment** | Reuse the Gramian code (`studies/nd_math_gramian.py`) on the 208 test windows; project onto task-output Jacobians (corners = outline particles; grasp targets; fold line approximated by its two end particles); compare the information ratio of task outputs with that of generic hidden directions |
| **Pass rule** | Median information ratio for task outputs ≥ 10× the median for generic hidden directions |
| **Value / risk** | V 4, P L. The low probability comes from own evidence: outline (corner) error equals interior error (median 0.72 / 0.71, N4, `POTENTIAL_SOLUTIONS.md` D5) |
| **Cost** | C 1 |

### I-8 — An innovation ("surprise") chart detects grasp-state and tracker failures

| Field | Content |
|---|---|
| **Statement** | A CUSUM/EWMA control chart on the EnKF's normalised innovation squared detects tracker identity failures and grasp-state mismatches (cloth left the gripper, wrong cloth carried) within a few frames at a low false-alarm rate, giving A2 a failure trigger with no new hardware |
| **Type** | New application: efference copy / forward-model surprise (neuroscience), statistical process control and fault detection (process industry), skill-level Mahalanobis monitoring (industrial robotics) |
| **Foundation** | The brain predicts the sensory consequence of its own command and acts on the mismatch ([Blakemore, Wolpert & Frith 1998](https://link.springer.com/article/10.1038/2870)). DLR skill monitoring detects an anomaly "after 300 ms" with a Mahalanobis threshold ([arXiv 2505.04565](https://arxiv.org/pdf/2505.04565)). Force-signature detection reaches AUROC > 0.96 when failures change signals far beyond nominal variance and 0.14–0.37 when they do not ([arXiv 2509.26308](https://arxiv.org/abs/2509.26308)) |
| **Prior art** | "I found no DOM paper in this pass that explicitly uses filter innovation as a grasp-failure detector. This is a gap in the search, not proof of absence" (`biology_human_manipulation` Q3.2); "No DOM-specific SPC source was found" (`control_automation_fieldrobotics` Q3). Related: ViTrust (learned per-point observation trust, −12.6% cloth track error, MASTER §16) and the project's sceptical gate act per point; this item is an episode-level alarm |
| **What it changes** | A2's surprise channel, the behaviour-tree recovery trigger, and an SDK health flag |
| **Minimal experiment** | (a) Tracker failures: VR-Folding episodes run with TAPNext++ on rendered video, where true identities are known; label frames with bursts of wrongly identified accepted tracks. (b) Grasp-state mismatch: from a random frame, tell the filter a gripper holds a cloth region it does not (or has released one it holds). (c) Clean episodes for false alarms |
| **Pass rule** | Injected grasp-state mismatches detected with AUROC ≥ 0.9 within ≤ 5 frames, at ≤ 1 false alarm per 10 clean episodes; tracker identity-failure bursts detected with AUROC ≥ 0.8 |
| **Value / risk** | V 3, P M. Risks: the sceptical gate already rejects the worst outliers, shrinking accepted innovations; buried failures leave almost no visible residual (Gramian), so the chart only sees visible consequences; threshold selection is hard even at high AUROC (cabling F1 21–89 at AUROC > 0.98) |
| **Cost** | C 2 (injection plumbing) |

### I-9 — Tactile layer count at the grasp as a discrete observation of layer count and order

| Field | Content |
|---|---|
| **Statement** | A layer count read by a tactile fingertip at each grasp, fed to the filter as a discrete observation weighted by the published confusion matrix, corrects the ensemble's belief about which layers are stacked at the grasped point (count and, combined with fold history, order) and lowers hidden error near grasps |
| **Type** | New application: tactile layer singulation (CMU) used as a state-estimation observation |
| **Foundation** | ReSkin kNN per class: 0 layers 1.000, 1 layer 0.999, 2 layers **0.866**, 3 layers **0.478** ([arXiv 2207.11196](https://arxiv.org/html/2207.11196)); tactile grasp checks 98.8–99.7% ([arXiv 2509.03889](https://arxiv.org/html/2509.03889v1)). Inverse-variance fusion as in human visuo-haptic integration ([Ernst & Banks 2002](https://www.cns.nyu.edu/~david/courses/perceptionGrad/Readings/ErnstBanks-Nature2002.pdf)). Layer order is ambiguous from a top view in 26–85% of multi-fold states (brief); seeing the fold history makes simple-fold order unique (MASTER §0) |
| **Prior art** | The sensor and its use for grasp feedback are prior art (Tirumala et al.). `POTENTIAL_SOLUTIONS.md` D7a already defines the count update (member weights ∝ confusion likelihood); this item adds the order use and the combination with fold history (D3b). `hardware_mechanisms` Q1 recommends simulating these channels "before any hardware is bought" but records no study doing so; MASTER H4 (fold-structured hybrid state inside a filter): not found |
| **What it changes** | Puts a number on a < $30 sensor (ReSkin, search summary) before purchase; gives A1/A2 grippers a filter-level use of touch, not only a regrasp trigger |
| **Minimal experiment** | At each grasp in VR-Folding, compute the true count within the pinch radius (0.8 spacings, as N11), sample an observed count from the confusion matrix, apply the D7a weighting; record the share of members with the true count at the grasp and the hidden error within 2 spacings of the grasp |
| **Pass rule** | Share of members with the true count rises by ≥ 30 percentage points **and** hidden error within 2 spacings of the grasp falls by ≥ 5% on both protocols |
| **Value / risk** | V 3, P M. Risk: N11 found 90–92% of hidden estimates already inside multi-layer regions [M], and the dominant error is in-plane drift within the stack, which a count cannot fix; the first half of the rule may pass and the second fail |
| **Cost** | C 2 |

### I-10 — Constrain-and-pin folding shrinks carried buried drift

| Field | Content |
|---|---|
| **Statement** | Folds that pin or weight the lower layer, fold against a board edge, or keep the carried flap taut between two grippers until landing cut hidden excess error by ≥ 30% at the same fold outcome, because buried error scales with the distance buried cloth is carried |
| **Type** | New application: web handling ("constrain the material into a low-dimensional state, then measure the quantity that governs failure"), composites (covered plies pinned by tack and vacuum), garment manufacturing (small constrained motions), industrial folders (geometry set by mechanism) |
| **Foundation** | Hidden excess error ≈ 0.14 × net carried distance; ~79% of wrong-layer squared error is in-plane [M] (MASTER §15–16, `SYSTEM_BOTTLENECKS.md`). Web lines hold tension so the sheet's state is one scalar per span (`control_automation_fieldrobotics` Q1); after a conveyor fold "the hidden layer sits exactly under the visible one" (DERIVED, `hardware_mechanisms` Block 15); human grasps with wider support needed less acceleration in a T-shirt fold (snippet, [arXiv 1906.08202](https://arxiv.org/pdf/1906.08202)) |
| **Prior art** | "No study found that measures the effect of single-ply grippers or fixture folding on downstream 3-D state-estimation error" (`hardware_mechanisms` Q5 Gaps); "No work was found applying web-handling tension observers to garments held by robots" (`control_automation_fieldrobotics` Q1 Gaps). Fixture folding itself is industrial prior art |
| **What it changes** | A5 process presets; fewer A2 reveals; makes I-4's log valid |
| **Minimal experiment** | In the GPU PBD simulator, one garment, a matched scripted fold sequence in four variants: free carry; pinned lower layer; fold against a board edge; taut two-gripper carry. Run the filter on each; measure hidden excess error and buried net displacement |
| **Pass rule** | Pinned or board variants cut hidden excess error by ≥ 30% vs free carry with final silhouette overlap within 5% |
| **Value / risk** | V 4, P M. Risk: the GPU PBD's buried-layer physics is as unvalidated as Obi's (L5), so the result is a simulator statement until A3 measures real cloth; scripting folds is new work |
| **Cost** | C 3 |

### I-11 — EM-coil test-kit garment: real hidden ground truth and first simulator validation

| Field | Content |
|---|---|
| **Statement** | A garment with up to 32 EM coils sewn at template vertices, manipulated on a non-metallic bench, gives buried-point ground truth at about 1–2 mm without changing its folding behaviour beyond real repeat-to-repeat spread; this enables the first real benchmark with hidden-layer ground truth and the first validation of cloth simulators on stacked cloth |
| **Type** | New application: surgical electromagnetic navigation as a DOM benchmark instrument |
| **Foundation** | EM induction tracking through non-conductive material; NDI Aurora V3: 0.70 mm RMS (1.40 mm 95% CI) cube / 1.10 mm RMS (2.00 mm 95% CI) dome in an EM-clean environment; smallest coil ø0.3 × 2.5 mm; 40 Hz; up to 32 five-DoF coils (search summary, [NDI](https://www.ndigital.com/?p=180)). Real cloth repeat spread 1.2–118 mm (MASTER L3) sets the drape tolerance |
| **Prior art** | "No published study of EM coils sewn into garments for deformable-object tracking was found" (`sensing_instrumentation` Q1 Gaps); "No published use of EM micro-sensors embedded in cloth for manipulation ground truth found (not searched in depth)" (`medical_scientific_emerging` Q3 Gaps). Partial precedent: ClothPose (ICCV 2023) considered magnetic sensors for garments and quotes ~2.6 cm at 29 cm (search summary; device unverified). No simulator has been validated on real stacked or folded cloth (MASTER §16, `gap_simulators.md`). No competition scores state estimation (`complete_systems_bottlenecks` Q3). MASTER H10 (invisible-marker ground truth for folding): not found |
| **What it changes** | The SDK's evaluation product (architecture A3); decides whether L1 holds on real cotton or is an Obi artefact (L5); lets every architecture be scored on real buried cloth |
| **Minimal experiment** | (1) Static: 8 coils in a swatch, flat then folded, on a non-metallic bench; compare coil positions with an independent reference (calipers or one micro-CT scan of the frozen state); repeat with a gripper-sized metal object 5 cm away. (2) Drape: 10 repeated identical folds of an instrumented and an uninstrumented copy, both carrying UV-fluorescent markers; compare endpoint distributions |
| **Pass rule** | Static RMS ≤ 2.0 mm without metal, and the degradation near metal measured; the instrumented copy's mean endpoint shift vs the plain copy ≤ the plain copy's own repeat spread. Simulator-validation criterion for later use: a simulator passes on stacked cloth if its buried-coil endpoint error is ≤ the real repeat spread |
| **Value / risk** | V 5, P M. Risks: metal distortion (surgical studies found EM accuracy worse than datasheet near metal, one judged it incompatible with a setting; search summaries); cables change drape (unmeasured); 32 coils vs 225 points; **price not found** |
| **Cost** | C 5 (price not found; weeks of building, ASSUMED). N10 simulates the measurement side at zero cost |

### I-12 — Sewing-pattern templates give re-identifiable landmarks

| Field | Content |
|---|---|
| **Statement** | A template built from the garment's sewing pattern (panels, seams, hems, plackets) gives the tracker re-identifiable landmarks that raise re-identification of points that moved while hidden above the current 35–44% |
| **Type** | New application: garment CAD and pattern data (GarmentCodeData, DXF digital thread) as the DOM state template |
| **Foundation** | GarmentCodeData: 115,000 parametric patterns with draped meshes and segmentation ([arXiv 2405.17609](https://arxiv.org/abs/2405.17609v3)); factory pipelines parse DXF pattern files into robot trajectories ([arXiv 2606.16078](https://arxiv.org/abs/2606.16078)); seams raised correct-region correspondence from **42.2% to 73.3%** in a hanging task ([arXiv 2509.03889](https://arxiv.org/html/2509.03889v1)). Re-ID 35–44% today [M] |
| **Prior art** | Seams as correspondence features: prior art (CoRL 2025). The pattern as a filter template: "not standard" (`textile_garment_industry` Q2, maturity 1/4); no dedicated search recorded |
| **What it changes** | The template mesh and the tracker's re-detection weights; targets the largest error source on realistic input (B5), not buried motion |
| **Minimal experiment** | Annotate seams and hems on the templates used for RGBench and on a rendered VR-Folding subset (render seam texture); upweight re-detection at seam landmarks; measure moved-point re-ID on rendered folding and reappearance accuracy on RGBench |
| **Pass rule** | Moved-point re-ID rises by ≥ 10 percentage points on rendered folding without lowering RGBench reappearance accuracy |
| **Value / risk** | V 3, P M. Risk: only 19% of hidden particle-frames ever reappear [M], so re-ID gains cap out; annotation effort |
| **Cost** | C 3 |

### I-13 — Knit/woven and friction-class priors change buried drift; bending does not

| Field | Content |
|---|---|
| **Statement** | Cloth-on-cloth friction class and knit/woven extensibility change how far buried layers drift (the 0.14 carried-distance coefficient and the covering-layer transfer) by ≥ 25% across the real range, making them useful per-garment presets; bending stiffness does not, because it is below the template's resolution |
| **Type** | New application: textile mechanics as motion-model conditioning |
| **Foundation** | Bending length ≈ 0.76–1.7 cm vs template spacing ≈ 3.6–5.0 cm (DERIVED, `textile_garment_industry` Q1, with ASSUMED fabric weights). Real knit-on-smooth static friction µs ≈ 0.36–0.55 vs Obi's cloth µs 1.0 (MASTER §16). Labels are wrong 37–41% of the time ([Intertek](https://www.intertek.com/products-retail/insight-bulletins/2026/1547-eu-market-surveillance-finds-high-non-compliance-fibre-composition-labels/); [FashionUnited](https://fashionunited.com/news/business/whatsinmyclothes-the-truth-behind-the-label/2020042333247)), so classes must be measured, not read |
| **Prior art** | "The friction-class → buried-drift hypothesis is untested" and no per-class friction table was found (`textile_garment_industry` Q7 Gaps). No prior art found in the searches recorded in that note |
| **What it changes** | Per-scenario presets (already accepted by the user) keyed on structure and friction class instead of fibre |
| **Minimal experiment** | In the GPU PBD simulator, scripted folds with cloth-cloth friction at 0.36, 0.55 and 1.0, and stretch stiffness at a woven-like and a knit-like value; run the filter; measure the excess-error coefficient and the transfer score |
| **Pass rule** | Coefficient or transfer changes by ≥ 25% between friction 0.36 and 1.0 → add friction class to presets; otherwise drop |
| **Value / risk** | V 3, P M. Risk: PBD friction and stiffness depend on solver iterations and time step (ASSUMED general PBD property, `computing_software_systems` Q2), so values are not physical; A3 is needed for the real answer |
| **Cost** | C 3 |

### I-14 — Factor-graph analysis step as a sensor plug-in interface

| Field | Content |
|---|---|
| **Statement** | Writing the EnKF analysis as one linearised factor-graph step (ensemble-supplied prior and linearisation; factors for tracker, gripper attachment, inextensibility, non-crossing, tactile count and coils) reproduces current accuracy and turns each new sensor into a plug-in; a fixed-lag smoother on top adds little |
| **Type** | Engineering integration |
| **Foundation** | Eliminating a linear chain factor graph gives the RTS smoother whose forward pass is the Kalman filter ([arXiv 2605.09073](https://arxiv.org/pdf/2605.09073)); the ensemble RTS smoother equals the ensemble Kalman smoother except under inflation and localisation ([Raanes, EGU 2016](https://meetingorganizer.copernicus.org/EGU2016/EGU2016-1868.pdf)); Theseus is a PyTorch, batched, GPU differentiable nonlinear least-squares library ([arXiv 2207.09442](https://arxiv.org/abs/2207.09442v3)) |
| **Prior art** | "No published work implements an EnKF inside GTSAM or Theseus. None was found" (`computing_software_systems` Q3 Gaps). Theseus's 2026 maintenance status was not verified |
| **What it changes** | The SDK's sensor interface (A2, A3 measurement mode); learnable per-factor noise |
| **Minimal experiment** | Implement the analysis through Theseus with the existing observation factor; compare with the current EnKF on dev; then add the non-crossing factor (`POTENTIAL_SOLUTIONS.md` D3a) as a plug-in; time each update |
| **Pass rule** | Medians within ±1% of the current EnKF, update time ≤ 1.5×, and the new factor added without changing the filter core. A fixed-lag smoother is expected to gain no more than the oracle smoother's −1.9% [M] (MASTER §0) |
| **Value / risk** | V 2, P H. Risk: moving from a sample-based to an optimisation-based core; does nothing for L1 unless new factors carry new information |
| **Cost** | C 3 |

### I-15 — Temporary stiffening (PVA) as an evaluation tool

| Field | Content |
|---|---|
| **Statement** | Stiffening a test garment with water-soluble PVA turns it into a near-rigid control object that lets an evaluation separate the estimator's own error from cloth stochasticity, freezes folded states for static multi-view or CT ground truth, and gives a graded-difficulty ladder by stiffening dose |
| **Type** | New application: garment-manufacturing stiffening (Sewbo, Siemens) used for measurement, not handling |
| **Foundation** | PVA makes fabric handle "like a sheet"; rinsed out in hot water; **< $0.10 per shirt** (founder estimate); works on cotton/poly, denim, lace and some upholstery; not leather or waterproof ([Wikipedia: Sewbo](https://en.wikipedia.org/wiki/Sewbo); [CNN Money 2016](https://money.cnn.com/2016/10/11/technology/robots-garment-manufacturing-sewbo/index.html)); a water-soluble "posing agent" lets existing sheet-handling technology be used ([arXiv 2503.00249](https://arxiv.org/html/2503.00249v1)). Real cloth repeat spread 1.2–118 mm (MASTER L3) is the noise this would remove |
| **Prior art** | Stiffening for handling is prior art; its use as an evaluation control or ground-truth freezing step: no prior art found in the searches recorded in `hardware_mechanisms` and `textile_garment_industry`, which covered stiffening only for handling |
| **What it changes** | A3's protocol: a rigid-control condition and static frozen states; a difficulty ladder for the benchmark |
| **Minimal experiment** | 10 repeated identical jig-driven folds of a stiffened and an unstiffened swatch with UV markers; measure endpoint repeat spread; check that a frozen folded state is stable for ≥ 1 h |
| **Pass rule** | Stiffened repeat spread ≤ 25% of unstiffened, and frozen states stable for ≥ 1 h |
| **Value / risk** | V 3, P M. Risks: stiffened fabric does not crease like cloth, so it is a control, not a proxy; "sensitivity to environmental conditions" in deployment ([arXiv 2606.16078](https://arxiv.org/pdf/2606.16078)) |
| **Cost** | C 4 (cheap material; needs cameras and a jig; camera prices not found) |

### I-16 — A per-garment latent narrows the real-garment gap

| Field | Content |
|---|---|
| **Statement** | A low-dimensional per-garment latent in ParticleFormer, updated online from visible innovations (parametric bias, or EnKF state augmentation), narrows the gap on real non-T-shirt garments |
| **Type** | New application: online parametric bias for material change; dual (state + parameter) estimation |
| **Foundation** | Kawaharazuka et al. update only a latent "parametric bias" vector from prediction error to adapt a learned cloth model to material change on a real robot ([arXiv 2409.15635](https://arxiv.org/pdf/2409.15635)); they note that "parameters that do not contribute much to the change in dynamics" cannot be estimated (search summary). Infant and nest-building studies show material properties learned through manipulation outcomes (`biology_human_manipulation` Q4) |
| **Prior art** | The method is prior art (Kawaharazuka 2022); application to an EnKF with a learned particle model for folding: not found in `control_automation_fieldrobotics` Q5. Related: `POTENTIAL_SOLUTIONS.md` D11 (per-garment physics twin, ranked low) — this is a lighter, learned alternative |
| **What it changes** | Per-garment adaptation in the SDK presets |
| **Minimal experiment** | Train ParticleFormer with a per-garment latent on VR-Folding T-shirts plus Tops; adapt the latent online by EnKF augmentation; evaluate on RGBench reappearance |
| **Pass rule** | Plain-metric win rate vs hold-last on real garments rises from **41% of 34 folds** [M] to ≥ 55% without losing on T-shirts |
| **Value / risk** | V 3, P L. Risk: the real-garment failure is largely a scoring and drop-out effect plus sim-to-real physics (`SYSTEM_BOTTLENECKS.md` §5); in simulation the model already transfers to Tops (errors ~7% smaller [M]), so a latent learned in simulation may not span real behaviour |
| **Cost** | C 2 |

### I-17 — Layer-count changes as fold-history bookkeeping for layer order

| Field | Content |
|---|---|
| **Statement** | Although a per-pixel layer-count image does not localise buried points (N11), the changes in the count map at fold events record the fold history, and fold history makes layer order unique for simple folds; so a count channel resolves layer order where tracking drops out |
| **Type** | New application: transmitted-light web inspection (textile manufacturing) used as a fold-event recorder |
| **Foundation** | Each ply transmits a fraction T, so n plies transmit about T^n; textile inspection detects thickness errors by transmission (search summary, [US6259526](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6259526)). Fold history makes simple-fold layer order unique (MASTER §0). N11 [M]: as a location constraint the perfect count image made error +3.0% / +6.0% worse; the result file notes it "might still help layer ORDER bookkeeping … untested" |
| **Prior art** | "No published system counts garment plies this way" (`sensing_instrumentation` Block 11). No prior art found in that note's searches |
| **What it changes** | An optional A3 instrument (light table) and an order observation for `POTENTIAL_SOLUTIONS.md` D3b's fold-structured state |
| **Minimal experiment** | Ground-truth-derived count images as in N11 (0.8 spacings); detect fold events as regions where the count increases; reconstruct layer order from the event history; compare order errors (in-front violations) with the filter alone on dev |
| **Pass rule** | Layer-order errors at fold-completed states fall by ≥ 50% vs the filter alone, with fold-event detection ≥ 90% |
| **Value / risk** | V 3, P L. Risks: N11 counts came from 225 sparse particles (crude); dark fabrics block transmitted light (ASSUMED by analogy to NIR absorption in very dark textiles); needs a translucent work surface; RGBench has no backlight, so no real test exists |
| **Cost** | C 2 (perfect-count upper bound on existing data) |

### I-18 — VLA proposer + estimator gate beats VLA alone

| Field | Content |
|---|---|
| **Statement** | Vetoing or reranking a VLA's action chunks with the estimator's hidden-state uncertainty and layer belief raises real folding success on multi-layer garments at a small time cost |
| **Type** | Engineering integration |
| **Foundation** | The LeHome 2026 winner reranks best-of-N (2–3) candidates with its own value heads (success probability, garment type, keypoint distances) ([HF 2606.27163](https://huggingface.co/papers/2606.27163)); VLAs consume images, not calibrated hidden-state uncertainty (`computing_software_systems` Q4) |
| **Prior art** | "No paper ablates 'VLA alone' against 'VLA plus explicit 3-D garment state channel' on a real folding task" (`complete_systems_bottlenecks` Q5 Gaps); "No published VLA has been evaluated on multi-layer garment folding with hidden-state metrics" (`computing_software_systems` Q4 Gaps) |
| **What it changes** | Architecture A4; the SDK as a critic service for VLA users |
| **Minimal experiment** | Robot + VLA on a remote server; paired trials on the same garments: VLA alone vs VLA + gate |
| **Pass rule** | Success +10 percentage points absolute with ≤ 20% longer time per item over ≥ 60 paired episodes |
| **Value / risk** | V 3, P L. Risks: pi0 needs > 8 GB for inference (PUBLISHED, [openpi](https://cdn.jsdelivr.net/gh/Physical-Intelligence/openpi/README.md)), the laptop has 6 GB shared with the tracker; no robot; over-veto from a tracker-contaminated spread. No meaningful offline proxy exists on current data (only how often the gate would fire) |
| **Cost** | C 5 (robot; Jetson AGX Thor dev kit $3,499 or a remote server) |

### I-19 — Wrist force/torque anomaly detection separates 1-ply from 2-ply grasps

| Field | Content |
|---|---|
| **Statement** | A wrist force/torque signature, modelled with an autoencoder trained on nominal grasps only, separates single-ply from two-ply grasps and detects slip during carries with AUROC ≥ 0.9 |
| **Type** | New application: industrial force-signature anomaly detection |
| **Foundation** | Multimodal autoencoders at 500 Hz: cabling and screwing failures AUROC > 0.96 with latencies 0–182 ms; subtle polishing failures 0.14–0.37, because detection depends on anomaly size relative to nominal variance ([arXiv 2509.26308](https://arxiv.org/abs/2509.26308)) |
| **Prior art** | "No published force/torque anomaly-detection results on cloth (multi-layer grasp or slip) with AUROC were found" (`control_automation_fieldrobotics` Q3 Gaps) |
| **What it changes** | A second grasp-verification channel for A1/A2 alongside touch |
| **Minimal experiment** | Robot with a wrist F/T sensor; 50 grasps each of 1 and 2 plies on 3 fabrics; train on single-ply grasps only |
| **Pass rule** | AUROC ≥ 0.9 on each fabric |
| **Value / risk** | V 2, P L. Cloth forces are small and probably in the "polishing" regime; touch already reaches 0.999 / 0.866 for 1 / 2 layers at < $30 |
| **Cost** | C 5 (robot; F/T sensor cost not researched in the notes) |

---

## 4. Bets that pay more together than apart

| Bundle | Items | Why together |
|---|---|---|
| **The A2 supervisor package** | I-1, I-2, I-3, I-6, I-8 | Predict-only timing, a spread trigger, a reveal policy, margin-aware grasps and a surprise alarm are the five decisions an A2 supervisor makes; all run on the same recorded episodes and harness in about a week of GPU time (ASSUMED) |
| **Pin, then log** | I-10, I-4 | Composites' log-at-covering works only because covered plies are pinned; pinning makes the frozen estimate valid, and the frozen estimate is what makes pinning pay off in the estimator |
| **The test kit** | I-11, I-15, I-12, I-5 | EM coils for buried truth, UV markers and seams for visible identity, PVA for rigid controls and frozen states, N10 for how many coils and where |
| **Touch plus history for layer order** | I-9, I-17, `POTENTIAL_SOLUTIONS.md` D3b | Count at the grasp, count changes at fold events and a fold-structured state are three partial observations of the same discrete variable, layer order |
| **Priors from measurement** | I-13, I-16, I-11 | Friction class and a per-garment latent can only be validated on real buried cloth; A3 is where they are checked |
| **Re-scope test** | I-7 with `POTENTIAL_SOLUTIONS.md` D5 | If task outputs are better observed, D5's task-oriented outputs become the SDK's product; if not, investment shifts to reveals and measurement |

---

## 5. What the evidence already says against some tempting bets

Three ideas from the notes were tested or bounded by data and are not on the list as stand-alone bets. A backlit layer-count image as a location constraint failed its go rule (N11: +3.0% / +6.0% worse [M]); it survives only as I-17's order bookkeeping. EM-class beacons as a deployment measurement already miss their go rule on VR-mid (N10: −12.2% at K = 8 vs a 15% threshold [M]); they survive as ground truth (I-11) and as a placement question (I-5). Mid-stroke reveals are physically impossible at useful budgets (N12: 29/min for ~4 cm [M]); they survive as between-stroke reveals (I-3). Radiotherapy-level accuracy from the visible surface does not transfer, because breathing is low-dimensional and correlated with the skin while buried cloth is not (`medical_scientific_emerging` Q1); only its architecture appears here (I-2, I-3, I-6). Better controllers do not fix poor state knowledge (MPC contributed < 30% of a 5 cm real-cloth error, [arXiv 2209.05798](https://arxiv.org/pdf/2209.05798)), so no control-law item is included.

---

## 6. Where this list departs from the spine

| Item | Spine §5 | This document | Reason |
|---|---|---|---|
| Spread as a supervisory trigger | Listed (no cloth paper found) | I-2 split from I-3, with a kinematic-proxy comparison | N12's trigger used true displacement, unavailable at run time; the spread must beat a cheap kinematic proxy to be worth using |
| Simplex framing | Supervisor = runtime-assurance Simplex pattern (§4) | "Simplex-style" | Runtime assurance requires bounded-uncertainty state; hidden error cannot be certified (`control_automation_fieldrobotics` Block 8) |
| EM test kit | Listed as a benchmark and simulator validation | I-11, plus I-5 for the measurement mode | N10 partial: −6.1% (K = 4) and −12.2% (K = 8) on VR-mid, K = 8 VR start and K = 16 pending; the 15% go rule cannot pass |
| Tactile layer count | Spine §6 calls count beyond 2 layers "fundamental" | Treated as an engineering target (I-9, I-19) | One classifier on one skin (0.478 at 3 layers) is the only evidence; `SYSTEM_BOTTLENECKS.md` classifies it as mixed |
| Additional items | — | I-1, I-6, I-8 (efference copy listed in spine), I-14, I-15, I-16, I-17, I-18, I-19 added | Required by the brief or justified by the notes |

---

## Conclusion

The most useful thing the other fields offer this project is not a sensor but a set of decisions about when estimation is allowed to matter. Aerospace says to switch to a safe fallback when uncertainty grows, radiotherapy says to re-measure on a schedule and plan with margins, composites say to record a layer before it is covered and pin it, and neuroscience says to act on surprise. Each turns the project's calibrated uncertainty, its one capability no published cloth system reports, into an action, and each can be tested this week on data the project already has. If the spread does not predict its own large errors (I-2, I-6), most of that value disappears, which makes I-2 the single most informative cheap experiment on the list.

The second lesson is that measurement outranks estimation as the project's distinctive contribution, even though it ranks lower on cost-weighted value. Every item that would settle a fundamental question (whether L1 holds for real cotton, whether friction or pinning changes buried drift, whether any simulator reproduces stacked cloth) ends at the instrumented garment of I-11. The cheapest path is therefore to run the zero-cost bets first, which also sharpens the specification of the bench, and to get the one missing number that gates the rest: what an EM tracker costs.
