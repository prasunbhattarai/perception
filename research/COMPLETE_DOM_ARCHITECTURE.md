# Six architectures split doing from measuring

> **Update after writing (3 Dec 2026, final N10 and N11 results).** This document was written while N10 was still
> running; rows marked "running", "partial" or "pending" are superseded by the final table in
> `research_notes/DOM interdisciplinary technology discovery/own_experiments.md`:
> through-occlusion beacons in the full EnKF, K = 4 / 8 / 16 → VR-mid **−6.1% / −12.2% / −20.3%**, VR start
> **−1.7% / −7.8% / −15.2%** (better on 93–100% of garments at K ≥ 8). The pre-registered go rule (K = 8 ≥ 15% on both
> protocols) **failed**; the gain is roughly linear, ≈ 1% per beacon, so in-garment point sensing is a test-kit /
> ground-truth instrument rather than a cheap fix. N11 (backlit layer-count image) is now recorded there too:
> +3.0% / +6.0% worse, go rule failed.

**Date:** 3 Dec 2026. **Project:** `D:\Perception`, a testing system / SDK for deformable object manipulation (DOM), cloth and garments first.

**What this document is.** Six complete DOM system architectures, from camera to gripper to recovery to evaluation, each built only from technologies and evidence in this round's research notes. Five are the ones named in `SYNTHESIS_SPINE.md` §4 (A1 to A5); a sixth (A6, supervised autonomy with a human at the hardest step) is added because three notes independently document it as the pattern that ships today. For each architecture the document gives its purpose, components with published specifications and costs, the interfaces between modules (data type, rate, how uncertainty is represented), a text diagram of information flow and feedback loops, multi-rate timing, what it does about buried cloth, failure modes, what it reuses from the existing code, hardware and cost, what it can and cannot achieve, and how to evaluate it. A comparison table, a fit-to-use table, combinations and a staged path for this project close the document. No architecture is assumed best.

**Sibling documents.** `INTERDISCIPLINARY_RESEARCH.md` (field-by-field survey), `TECHNOLOGY_DISCOVERY.md` (technology catalogue), `TECHNOLOGY_TRANSFER_ANALYSIS.md` (how each transfer would be done), `SYSTEM_BOTTLENECKS.md` (bottlenecks B1 to B12), `INNOVATION_OPPORTUNITIES.md` (hypotheses I-1 to I-19, several of which are the open questions each architecture depends on), `ENGINEERING_FEASIBILITY.md` (costs, lead times), `CROSS_DISCIPLINARY_EXPERIMENTS.md` (pre-registered tests), `MASTER_RESEARCH_REPORT.md` (cited as MASTER §n), `POTENTIAL_SOLUTIONS.md` (estimator directions D1 to D14), `EXPERIMENTAL_ROADMAP.md`.

**Sources.** Every number is copied from the notes in `research_notes/DOM interdisciplinary technology discovery/` (cited by note name: `hardware_mechanisms`, `sensing_instrumentation`, `textile_garment_industry`, `control_automation_fieldrobotics`, `biology_human_manipulation`, `computing_software_systems`, `medical_scientific_emerging`, `complete_systems_bottlenecks`, `own_experiments`), from `SYNTHESIS_SPINE.md`, from MASTER §0, §4, §16, from `SDK_DESIGN.md` and `PROJECT_REVIEW.md` §2 (the current system), or from the project's result files where named. Links are those the notes give. Where a note says "not found", this document says "not found". No price, specification or result was produced for this document.

**Evidence labels.**

| Label | Meaning |
|---|---|
| PUBLISHED | In the cited source. "(search summary)" means the note saw it only in a search-engine excerpt |
| DERIVED | Calculated by a note author or here; the calculation is shown or referenced |
| ASSUMED | Not sourced; a judgement or general-knowledge input |
| VENDOR CLAIM | A company's or press release's own claim, not independently checked (the notes also say MARKETING) |
| [M] | Measured in this project on its own data |

**Terms.**

| Term | Meaning here |
|---|---|
| Buried (hidden) cloth | Cloth under one or more folds, invisible to a camera above the table |
| Spacing | Distance between neighbouring template points; 1 spacing ≈ 4 cm (MASTER) |
| EnKF | The project's 48-member ensemble Kalman filter: 48 guesses of the garment's 225 tracked points, moved by a learned motion model and corrected by camera observations |
| Spread | How far the 48 guesses disagree at a point; the filter's own uncertainty |
| ParticleFormer | The learned motion model that predicts how every point moves given the gripper motion |
| TAPNext++ | The point tracker (Apache-2.0) that follows visible points in the RGB video |
| Sceptical gate | The project's observation filter: rejects tracks more than 3 standard deviations from the prediction, inflates noise to 0.2, checks for wrong-layer matches (`perception/filters/observe.py`) |
| ACI | Adaptive conformal inference: online self-calibration of the uncertainty from points that reappear (`perception/calibration.py`) |
| Innovation / NIS | The difference between what the camera sees and what the filter predicted; NIS (normalised innovation squared) divides it by the predicted uncertainty, so large values mean "surprise" |
| Simplex / runtime assurance | An aerospace pattern: a monitor switches from a high-performance controller to a simple verified fallback when the state nears the edge of what the fallback can recover |
| Behaviour tree (BT) | A task-execution tree whose Fallback nodes encode "try A; if it fails, try recovery B" |
| VLA | Vision-language-action model: a large neural policy that maps images and an instruction to robot actions |
| Reveal | An action that makes buried cloth visible again (flatten, lift a corner, hang and regrasp) |
| VR-mid / VR start | The two VR-Folding tracking protocols; VR-mid is the project's headline metric |
| FPH | Folds (or items) per hour |

---

**Bottom line.** A complete DOM system has to choose what to do about cloth buried under folds, because the camera carries less than 1% of a direct observation's information for 98% of hidden directions (MASTER §16) and no technology found measures buried cloth on an unmodified garment at robot speed and cost. The six architectures differ mainly in that choice: **A1 avoids hidden state** (make the cloth visible, act on visible features, verify), **A2 estimates it and uses the filter's spread as a gate** that triggers reveals between fold strokes, **A3 measures it** with electromagnetic coils sewn into a test garment, **A4 lets a VLA act and uses the estimator as a critic**, **A5 removes it physically** (fixtures, pinning, stiffening), and **A6 hands it to a human**. Deployment evidence favours A1, A5 and A6 (every working industrial line and every 2026 consumer robot uses one of them), research evidence favours A4 (the 2026 competition winners), and only A3 addresses the gap the whole field shares: **no real hidden-state ground truth exists anywhere**. For this project, which has a 6 GB laptop GPU, no robot and no sensors, the right order is A2 offline first (it reuses almost all existing code and its open questions are testable on recorded data today), then A3 as the SDK's distinctive evaluation product, with A1, A5 and A6 as the deployment configurations A3 evaluates and A4 deferred until compute exists. The own experiments already constrain the designs: reveals must be between strokes, not mid-stroke (**~29 per minute** would be needed to hold buried error near 4 cm; N12 [M]), a perfect per-pixel layer-count image made hidden error **3–6% worse** as a location constraint (N11 [M]), and in-garment beacons gave **−12.2%** on VR-mid at K = 8 (N10 [M], partial), which already misses the pre-registered 15% go threshold for using coils as a live measurement.

---

## 1. Every architecture inherits the same limits, signals and clocks

### 1.1 Two different systems, not one

The spine's central distinction (§2) organises everything below. A **deployment system** is a robot doing the task; it should be visibility-first and hidden-state-avoiding, with hardware that removes ambiguity, confidence gating, reveal actions between strokes, and failure detection with recovery. A **testing / evaluation system** is what the project says it is building; its unmet need is **real hidden-state ground truth**, because "no public real dataset has folds + actions + hidden-layer ground truth; no simulator has been validated on real stacked cloth" (spine §2; MASTER §16). A1, A2, A4, A5 and A6 are deployment architectures; A3 is an evaluation architecture; A2 is also the natural software core of the SDK.

### 1.2 Four signals cross module boundaries in every working system

Every working research system "follows the same loop: perceive, then make the garment visible, then act on visible features, then verify", and passes small task-specific state between modules: a grasp heatmap or keypoints, a "ready for next stage" flag, a confidence scalar and a tactile grasp-outcome class (`complete_systems_bottlenecks` Q1). Only MEDOR passes a full estimated mesh to a planner, in a lab benchmark. The note's inference is that an SDK "should expose these four signals as first-class outputs alongside our 225-point state". The interface vocabulary used in every architecture below is therefore:

| Signal | Data type | Typical rate | Uncertainty representation | Producer → consumer |
|---|---|---|---|---|
| Raw RGB-D frame | RGB (H, W, 3) uint8 + depth (H, W) metres, timestamped | 30 fps capture (D455 class; the frame interval is 33.3 ms, DERIVED) | none (sensor noise model in the observation layer) | camera → tracker, estimator |
| Point tracks | (N, 2) pixels + visibility bit + tracker confidence | ~17 fps on the RTX 4050 for TAPNext++ [M] | per-track confidence; sceptical gate decision | tracker → estimator |
| Belief (full) | ensemble (48, 225, 3) float, table frame | update rate of the estimator | the ensemble itself (samples) | estimator → supervisor, planner, logger |
| Belief (summary, SDK) | positions (N, 3), covariance (N, 3, 3), observed (N,) bool, flags "observed / predicted / never_seen" (`SDK_DESIGN.md` §3) | same | covariance + ACI-calibrated coverage | estimator → any client |
| "Where to grasp" | candidate points (k, 3) with confidence, or a heatmap | per decision | confidence threshold (e.g. 6e-6 in the CoRL 2025 system) | perception / planner → controller |
| "Ready for next stage" | boolean or score (coverage, smoothness) | per decision | classifier accuracy | perception → state machine |
| "Did the grasp work" | class {empty, success, too little fabric, too many layers} or layer count {0, 1, 2, 3} | at grasp; tactile sampled at up to 400 Hz (ReSkin) | confusion matrix (ReSkin: 1.000 / 0.999 / 0.866 / 0.478 correct for 0 / 1 / 2 / 3 layers) | gripper → state machine, estimator |
| Surprise | NIS scalar per update; CUSUM/EWMA statistic | estimator update rate | threshold with measured false-alarm rate | estimator → supervisor |
| Gate decision | enum {act, reveal, regrasp, flatten, ask human, reject} | per decision | — | supervisor → executor |
| Commands | action primitive + parameters, or an action chunk (e.g. 30 end-effector deltas) | 1–10 Hz decisions; chunk executed at 20–30 Hz | — | planner / VLA → controller |
| Servo setpoints | joint or Cartesian targets | ~1 kHz | — | controller → robot (real-time) |

Sources: tracker rate from the brief; CoRL 2025 threshold and tactile classes from [arXiv 2509.03889](https://arxiv.org/html/2509.03889v1); ReSkin per-class accuracy from [arXiv 2207.11196](https://arxiv.org/html/2207.11196); 30-step chunks from TCAM / LeHome (`complete_systems_bottlenecks` Q1); 1 kHz servo from `computing_software_systems` Q1.

### 1.3 Three clocks, because the laptop cannot run the pipeline serially at 10 Hz

`computing_software_systems` Q9 sums the measured stage times on the RTX 4050: tracker **58.8 ms** per frame (1000 / 17 fps) and EnKF **28.6–220 ms** per frame (4–22 s per 100–140-frame episode in research code), so the serial budget is **87–279 ms per frame, 3.6–11.4 Hz** (DERIVED). The 30 Hz target is impossible serially, because the tracker alone takes 176% of a 33.3 ms period. Transport is negligible: Fast DDS zero-copy moves 1 MB in about **0.045 ms** (PUBLISHED, [OSRF report](https://osrf.github.io/TSC-RMW-Reports/humble/sony-test-results/ROS-2_Fast-DDS_interprocess_performance-test-result.pdf)). The design rule all architectures share (spine §4) is therefore multi-rate:

| Loop | Rate | Runs on | Contents | Evidence |
|---|---|---|---|---|
| Servo / reflex | ~1 kHz (servo); 60–400 Hz (tactile) | real-time controller (PREEMPT_RT Linux or robot controller), never the GPU path | joint control, grip force, slip reflex, CBF safety filter | PREEMPT_RT worst case < 225 µs on a Pi 5 ([arXiv 2604.19275](https://arxiv.org/html/2604.19275)); OSCBF > 1,000 Hz ([arXiv 2503.06736](https://arxiv.org/pdf/2503.06736)); GelSight cable controller 60 Hz ([arXiv 1910.02860](https://arxiv.org/abs/1910.02860)); human slip reflex 74 ± 9 ms ([Johansson & Westling](https://link.springer.com/doi/10.1007/BF00236210)) |
| Predict | ≥ 30 Hz | GPU | EnKF predict-only steps (ParticleFormer forecast from the known gripper pose); controllers read the latest prediction | Spine §4. **Predict cost is not measured**: the split of EnKF time between forecast and analysis "needs profiling" (`computing_software_systems` Q9 Gaps) |
| Update | 5–10 Hz | GPU | tracker + sceptical gate + EnKF analysis + supervisor checks | Tracker 17 fps exceeds 10 Hz; EnKF analysis fits 10 Hz only at the fast end |
| Deliberate | 1–10 Hz | GPU, second GPU or remote server | planner, VLA action chunks, task reasoning | ~10 Hz inference sustains ~30 FPS execution via chunking (PUBLISHED, [NVIDIA GR00T](https://developer.nvidia.com/isaac/gr00t/llm-info.md)) |
| Learn | offline | any | re-fit motion model, recovery library, data recollection | LeRobot v3 episodes + sidecars (`computing_software_systems` Q6) |

Two cautions apply to every architecture. The Windows laptop has no hard real-time kernel (ASSUMED, general knowledge, `computing_software_systems` Q1), so the servo loop must live on a robot controller or a Linux RT box. And application code, not the kernel, causes much of the jitter: per-cycle logging produced ~3 ms spikes in a 1 ms ros2_control loop ([issue #808](https://github.com/ros-controls/ros2_control/issues/808)). Biology runs the same three-loop split (predictive, ~35–75 ms reflex, ~150 ms deliberate, DERIVED in `biology_human_manipulation` Q3) and keeps grasp security out of the slow loop.

No published evidence was found that cloth folding needs 30 Hz state estimation (`computing_software_systems` Q9). Folding is quasi-static, and working folding robots act on visible features with confidence gating. Whether predict-only steps between 5–10 Hz updates lose accuracy is hypothesis I-1 in `INNOVATION_OPPORTUNITIES.md`, testable on recorded data today.

### 1.4 What already exists in the repository

The current system (`PROJECT_REVIEW.md` §2, `SDK_DESIGN.md`) is an offline estimator: video, gripper positions and a template mesh in; every point's position with uncertainty out. It is the starting point for A2 and A3 and a component of A4.

```
camera (RGB-D) ──► TAPNext++ tracks ──► sceptical gate ──┐        grippers (given)
                                                          ▼              │
          ┌─────────────────────────── EnKF (48 members, 225 points) ◄───┘
          │ PREDICT: ParticleFormer (velocity, 672 T-shirts) ⇄ physics referee (no stretch, gravity,
          │          no pass-through) + safety caps
          │ CORRECT: visible points pulled to tracks; hidden points follow neighbours along the cloth graph
          │ HONESTY: spread grows for long-hidden parts; ACI self-calibration from reappearing points
          └──────────────────────────────► positions + covariance + flags + honesty report
```

| Asset | Where | Status / evidence |
|---|---|---|
| EnKF (48 members), Hu et al. KF baseline | `perception/filters/enkf.py`, `hu_kf.py` | Reference numbers reproduced exactly across 122+ stored run IDs (`PROJECT_REVIEW.md` §2) |
| Observation models incl. sceptical gate | `perception/filters/observe.py` | Real-tracker penalty +20% → +7% (pattern), +44% → +16% (plain) [M] (`SDK_DESIGN.md`) |
| ParticleFormer motion model; 3-model ensemble | `perception/models/particleformer.py` | Ensemble VR-mid **0.620 vs 0.672 (−7.7%)**, VR start 0.612 vs 0.640 (−4.4%), dev only [M] (MASTER §0) |
| GPU PBD physics engine | `perception/filters/pbd.py` | Used as the physics referee; the only in-house simulator able to run new actions |
| ACI calibration | `perception/calibration.py` | Observation-based coverage is contaminated by tracker errors; truth-free checks needed (`SDK_DESIGN.md`) |
| Depth renderer | `perception/render.py` | Can render simulated sensor channels |
| Data adapters | `perception/data/` (`vr.py`, `real.py`, `dot.py`, `sim.py`) | VR-Folding, RGBench, DOT, own simulator |
| Harness | `perception/harness/` | Every feature a switch; resumable; paired statistics; factorial designs |
| Real-data pipeline | `studies/real/` | The reference implementation the SDK wraps |
| Simulated sensor channels | `studies/nd_beacons.py`, `studies/nd_layercount.py`, `studies/nd_reveal_rate.py` | N10, N11, N12 (§1.5) |

Speed today: TAPNext++ ~17 fps; filter 2–22 s per episode; a full test-set evaluation ~1 h per configuration per VR set (`SDK_DESIGN.md`, `PROJECT_REVIEW.md` P7). Known limits to carry into every architecture: points hidden at the first frame are prior-only; the T-shirt model loses on drop-outs of still cloth on other real garments; real hidden accuracy is unmeasured.

### 1.5 Three own experiments already constrain the designs

| Experiment | Result [M] | What it rules in or out |
|---|---|---|
| **N12 reveal rate** (`studies/nd_reveal_rate.py`; dev + test_all, 278 episodes; 10 fps ASSUMED) | Keeping the 90th-percentile buried excess error under ~4 cm (1 spacing) needs **29 reveals/min** (median, both protocols); at ~8 cm (2 spacings) the median is **0** and **80% (VR start) / 90% (VR-mid)** of episodes need none | Reveals cannot hold buried error to a few centimetres during a stroke (strokes carry buried flaps ~7+ spacings within ~2 s). Every architecture that reveals must do it **between strokes**, at a tolerance near 8 cm |
| **N11 backlit layer-count image** (`studies/nd_layercount.py`; dev) | Only **7.9% / 10.1%** of hidden estimates sat in single-layer regions; moving them to the nearest multi-layer location made mean hidden error **+3.0% (VR-mid) / +6.0% (VR start)** worse; go rule (≥ 5% better) failed | A light table used as a location constraint does not attack the buried error, which is in-plane drift *within* a stack. Not part of any architecture's core; kept only as an untested option for layer-order bookkeeping (I-17) |
| **N10 through-cloth beacons** (`studies/nd_beacons.py`; dev 70; full 48-member EnKF; K never-occluded points at ordinary observation noise) | **Partial.** K = 4: VR-mid **0.629 (−6.1%; better on 70%; p = 4e-5)**, VR start **0.579 (−1.7%; 66%; p = 0.018)**. K = 8: VR-mid **0.588 (−12.2%; 93%; p = 9e-12)**. K = 8 VR start and all K = 16 rows: **pending** (reference VR-mid 0.670, VR start 0.589) | The pre-registered go rule was "K = 8 ≥ 15% better on both protocols". The K = 8 VR-mid result (−12.2%) is already below 15%, so the rule cannot pass whatever the pending VR-start row shows. Read: a handful of in-garment points improve the filter measurably but modestly; EM coils earn their place in A3 as **ground truth**, not as a deployment measurement. K = 16 is still to come |

---

## 2. A1 — Visibility-first reactive pipeline: never act on what you cannot see

### Purpose and target user

A1 is the architecture of every working folding robot and of the competition winners' state handling: canonicalise the garment until the relevant features are visible, act only on visible features, verify each action, retry or reveal on low confidence (`complete_systems_bottlenecks` Q1, Q5). Its target user is anyone deploying a folding or garment-handling robot on items that can be flattened or hung; for the SDK it is the **reference deployment policy** and the comparator that A2 must beat.

### Components

| Layer | Component | Published spec / cost | Source |
|---|---|---|---|
| Sensing | One overhead RGB-D camera (RealSense D455 class, as in RGBench) | Price: not found in the notes | brief |
| Sensing | Optional wrist cameras (TCAM: 2 upper fisheye context + 2 lower close-range contact cameras) | Not priced | [arXiv 2608.10718](https://arxiv.org/abs/2608.10718) |
| Sensing | Tactile fingertip for grasp verification | GelSight Wedge classifier **99.7% / 98.8%** over 350 grasps; ReSkin **< $30** per skin, 400 Hz (search summary); GelSight Mini **$499** at launch | [arXiv 2509.03889](https://arxiv.org/html/2509.03889v1); `sensing_instrumentation` Block 9 |
| Gripper | Parallel jaw with tactile pads, or a task-specific single-layer-separation gripper (TCAM's 3D-printed design) | TCAM: 22/25 smooth loads, ~23 s per attempt (task: one T-shirt off a stack to a print pallet) | [arXiv 2608.10718](https://arxiv.org/abs/2608.10718) |
| Arms | Bimanual arms (CoRL 2025: 2× UR5; LeHome: SO-ARM101; Mobile ALOHA class) | Mobile ALOHA **$32k** incl. base and compute; ALOHA teleop system **< $20k**; Franka, xArm, ALOHA 2: not found | `hardware_mechanisms` Q4; `biology_human_manipulation` Q6 |
| Compute | Laptop-class GPU suffices (no 48-member filter) | — | — |
| Software | Dense correspondence / keypoint network with confidence; "sufficiently smoothed" classifier; template registration for fold lines (SpeedFolding PSO affine registration); reveal primitives (fling, rotate 30°, drag, hang-and-regrasp); tactile grasp classifier; behaviour-tree executor with Fallback recovery | SpeedFolding **30–40 FPH**, 93% success, < 120 s per garment (abstract) | [arXiv 2208.10552](https://arxiv.org/abs/2208.10552); `control_automation_fieldrobotics` Q6 |

### Interfaces

| From → to | What passes | Rate | Uncertainty |
|---|---|---|---|
| Camera → correspondence net | RGB-D frame | 30 fps capture, used per decision | — |
| Correspondence net → state machine | Confidence-weighted heatmaps of named regions (shoulder, sleeve, bottom) | per decision (rate not reported for CoRL 2025) | scalar confidence vs threshold (6e-6) |
| Smoothness classifier → state machine | binary "ready to fold" | per decision | classifier accuracy (not reported) |
| Template registration → planner | fold lines in image coordinates | per fold | registration residual |
| Tactile → state machine | {success, too little fabric, too many layers} | at each grasp | 98.8–99.7% accuracy |
| State machine → controller | primitive (pick-place, fling, rotate, regrasp) + poses | 1 per action | — |

### Information flow

```
                ┌──────────────── reveal loop (rotate 30°, fling, drag, hang) ◄───────────────┐
                ▼                                                                              │ confidence < τ
 RGB-D ──► correspondence / keypoints + confidence ──► [confidence ≥ τ ?] ──yes──► grasp ──► tactile check
                │                                                                              │
                └─► smoothness / coverage classifier ──► "ready to fold" ──► template fold lines │
                                                                                               ▼
                    ┌──────── regrasp loop (empty / too many layers) ◄──── {empty, ok, too many}
                    ▼
               execute fold ──► verify visible outcome (outline vs template) ──ok──► next fold
                                        │ fail
                                        └──► flatten and retry (BT Fallback) ──► reject / ask human
```

Perception produces visible-feature candidates; there is no estimation layer beyond registration; planning is a state machine over primitives; control is position control with tactile grip checks; error detection is confidence thresholds, tactile classes and visible-outline verification; recovery is BT Fallbacks (reveal, regrasp, flatten, reject); learning is offline (affordance fine-tuning raised CoRL 2025 folding from **3/10 to 6/10**).

### Multi-rate timing

Decisions are quasi-static (one per primitive). Tactile classification runs per grasp from a sensor sampled at up to 400 Hz (ReSkin) or 60 Hz control (GelSight cable following). The servo loop runs on the robot controller. A1 fits the laptop comfortably because it carries no ensemble.

### What it does about hidden cloth

It refuses to need it. Buried cloth is made visible before acting (flatten, fling, hang) and the system acts only on visible features. A misfold that leaves a buried layer wrong is detected only if its consequence is visible (outline mismatch), which the Gramian says is rare for in-plane buried drift.

### Failure modes (with evidence)

| Failure | Evidence |
|---|---|
| Grasp errors dominate | FlingBot: 100% of real failures were grasps; ICRA 2024 grasp success 0.70 (shirts) / 0.53 (towels); CoRL 2025 folding 6/10, 3 of 4 failures from grasp choice or excess layers (`complete_systems_bottlenecks` Q4) |
| Wrong correspondence | Correct-region rate **62.2–73.3%** on hanging shirts ([arXiv 2509.03889](https://arxiv.org/html/2509.03889v1)) |
| Multi-layer grasps | ≈39% of categorised towel failures (MASTER §16); touch classifies 3 layers correctly only **0.478** |
| Unseen textiles | Image-based single-layer grasp 8/10 → 2/10 on patterned cloth; tactile 10/10 → 7/10 ([arXiv 2207.11196](https://ar5iv.labs.arxiv.org/html/2207.11196)) |
| Buried misfolds | Invisible to the camera by construction (L1) |
| Throughput | 30–40 FPH (SpeedFolding) vs 600–1,500/h industrial (VENDOR CLAIM) |

### Reuse from existing code

Little of the estimator. TAPNext++ can serve as the visible-feature tracker; the harness, metrics and data adapters serve evaluation; template registration exists in the pipeline. The EnKF can run alongside as an observer for logging (which turns A1 into A2's "shadow mode").

### Hardware and cost

Arms + gripper + one RGB-D camera + optional tactile. Only partial prices exist: Mobile ALOHA $32k as an upper reference for a mobile bimanual platform; GELLO leader arm ~$250 and UMI gripper ~$200 (secondary source); tactile < $30 to $499. Camera, Franka, xArm and SO-101 prices: not found.

### Can and cannot achieve

Can: flat-start folding of familiar garments at research-state-of-the-art success and speed; strong grasp verification. Cannot: guarantee buried-layer correctness; handle three or more layers at a grasp reliably; reach industrial throughput on mixed garments; produce any hidden-state measurement for evaluation.

### How to evaluate

Task success, FPH, intervention rate, failure taxonomy (grasp / correspondence / layers / buried misfold), per-garment-type breakdown; buried-layer correctness requires A3.

---

## 3. A2 — Belief-gated pipeline with a runtime-assurance supervisor

### Purpose and target user

A2 is A1 plus the explicit belief state: the EnKF runs online, and its **spread** and **innovations** drive a supervisor that decides act / reveal / regrasp / flatten / ask a human, following the Simplex runtime-assurance pattern (`control_automation_fieldrobotics` Q3, Block 8). It is the architecture that makes the project's calibrated uncertainty a control decision rather than an estimation failure, and it is the **SDK's software core**: every client architecture (A1 in shadow mode, A4, A5, A6) can consume its outputs. Target users: integrators who want a confidence signal richer than a single scalar, and researchers evaluating gating and active perception.

### Components

| Layer | Component | Spec / cost | Source |
|---|---|---|---|
| Sensing | A1's sensing + tracker stream | TAPNext++ ~17 fps on RTX 4050 [M] | brief |
| Sensing (optional) | Tactile layer-count fingertip feeding the filter as a discrete observation (D7a) | ReSkin confusion 1.000 / 0.999 / 0.866 / 0.478 | [arXiv 2207.11196](https://arxiv.org/html/2207.11196) |
| Estimation | EnKF (48 members) + ParticleFormer (3-model ensemble) + sceptical gate + ACI; whole-garment state (D2a) when adopted | Ensemble −7.7% VR-mid [M]; whole-garment −13.1% / −5.4% on test (partly oracle initialisation for VR-mid) [M] | MASTER §0, §16 |
| Supervision | Decision module (Simplex switch): thresholds on hidden-region spread, NIS chart (CUSUM/EWMA), gripper-attachment consistency | DLR skill monitor detects an anomaly "after 300 ms" with a Mahalanobis threshold ([arXiv 2505.04565](https://arxiv.org/pdf/2505.04565)) | `control_automation_fieldrobotics` Q3 |
| Fallback controller | Conservative verified primitives: stop, flatten and re-observe, lift-corner reveal, hang-and-regrasp reset | Industrial reset (hang, regrasp lowest point, lay flat) | `textile_garment_industry` Q4 |
| Safety filter | CBF on gripper force, span tension, workspace | OSCBF > 1,000 Hz, "hundreds of simultaneous constraints" | [arXiv 2503.06736](https://arxiv.org/pdf/2503.06736) |
| Execution | Behaviour tree: Fold = Sequence[Grasp(Fallback[verify single layer, regrasp]), Lift(Fallback[tension ok, regrasp]), Place, Verify(Fallback[ok, flatten-and-retry])] | Software formalism | `control_automation_fieldrobotics` Block 15 |
| Planning | Task-oriented outputs (D5): next grasp point with confidence, corners, fold lines, layers under a candidate grasp; optionally margin-aware grasp choice (I-6) | — | `POTENTIAL_SOLUTIONS.md` D5 |
| Middleware | ROS 2 (zero-copy) or dora-rs (Apache-2.0, Arrow payloads, ROS 2 bridge experimental); everything recorded (MCAP / rosbag2) for replay CI | dora "10–17x faster than ROS2 Python" (README claim, no absolute numbers) | `computing_software_systems` Q1 |

### Interfaces

| From → to | What passes | Rate | Uncertainty |
|---|---|---|---|
| Tracker → sceptical gate | tracks (N, 2) + visibility + confidence | 5–10 Hz | tracker confidence; 3-sd gate |
| Gate → EnKF | accepted observations with inflated noise (0.2) | 5–10 Hz | per-observation noise |
| Grippers → EnKF | pose + closed flag per gripper | ≥ 30 Hz (predict) | assumed exact today |
| EnKF → supervisor | per-region hidden spread (e.g. p90 of per-point 90% radius), NIS, attachment residual | 5–10 Hz | ensemble spread, ACI-calibrated coverage |
| EnKF → planner | D5 outputs: grasp target (3,) + 90% radius; corner positions; layer-count belief at candidate points | per decision | ensemble quantiles |
| EnKF → controller | latest predicted positions of grasped/target points | ≥ 30 Hz | ensemble spread |
| Supervisor → BT | gate decision {act, reveal, regrasp, flatten, ask human, reject} + reason code | per decision | trigger statistic and its threshold |
| Tactile → EnKF | layer count {0, 1, 2, 3} at grasp i | per grasp | confusion matrix → member weights (D7a) |

### Information flow

```
 RGB-D ─► TAPNext++ ─► sceptical gate ─┐                                ┌───────────── reveal / reset executed
                                       ▼                                ▼             (re-initialise members)
 grippers ──► EnKF PREDICT (≥30 Hz) ─► EnKF UPDATE (5–10 Hz) ─► belief (48×225×3) + spread + NIS
                     ▲                        ▲                         │
 tactile layer count─┼────────────────────────┘                         ▼
                     │                                     ┌── SUPERVISOR (Simplex switch) ──┐
                     │                                     │ spread_hidden > τ_s (between    │
                     │                                     │   strokes)  → REVEAL            │
                     │                                     │ NIS CUSUM > τ_n → STOP + VERIFY │
                     │                                     │ attachment residual → REGRASP   │
                     │                                     │ none          → ACT             │
                     │                                     └──────┬─────────────┬────────────┘
                     │                                  ACT       ▼             ▼ fallback
                     │                    planner (D5 outputs, margins) ──► BT executor ──► controller
                     │                                                                     │
                     └──────────────── commanded motion (efference copy) ◄─────────────────┘
                                         CBF safety filter + servo on RT controller (1 kHz)
```

Perception feeds the gate; estimation fuses tracks, grippers and touch; the supervisor converts uncertainty and surprise into a mode; planning uses the belief's task outputs only in "act" mode; control executes through a safety filter; error detection is the NIS chart plus tactile classes; recovery is the fallback primitives; learning logs every episode with belief sidecars to refit the motion model and to tune the thresholds.

### Multi-rate timing

Predict ≥ 30 Hz (cost to be profiled); tracker + update 5–10 Hz; supervisor at update rate; tactile reflex on the gripper; servo 1 kHz on the RT controller. On the laptop the update loop runs at **3.6–11.4 Hz** serially (DERIVED); the levers to hold 5–10 Hz are profiling forecast vs analysis, 24 members (about half the forecast cost, ASSUMED linear), fp16 ParticleFormer, and tracking on garment crops or every second frame (`computing_software_systems` Q9). The estimate is pure forecast between updates, exactly at the grasp point where L1 says the forecast is weak (`SYSTEM_BOTTLENECKS.md` §4.2).

### What it does about hidden cloth

It estimates hidden cloth with calibrated uncertainty and uses that uncertainty to decide **when** to reveal, not to pretend to see. N12 fixes the policy's shape: a reveal after a fold stroke when the buried spread exceeds a tolerance near 8 cm; no mid-stroke reveals. The radiotherapy analogue is exact in architecture: intermittent direct re-measurement plus refit, and planning with a margin over the uncertainty; Synchrony's drift fell from **2.4 ± 1.2 mm to 1.7 ± 0.8 mm** with the most frequent update schedule (search summary, `medical_scientific_emerging` Q1).

### Failure modes (with evidence)

| Failure | Evidence / reason |
|---|---|
| **The Simplex guarantee does not transfer** | Runtime assurance needs fresh state with bounded uncertainty ([arXiv 2610.21171](https://arxiv.org/pdf/2610.21171)); "the constraint 'hidden cloth error below X' cannot be certified, because it is unobservable" (`control_automation_fieldrobotics` Block 8). The hidden spread is a model-based forecast spread, calibrated by ACI only on the **19%** of hidden particle-frames that reappear (MASTER §16). So A2's supervisor is a Simplex-*style* switch, not a verified one |
| Threshold selection | Even at AUROC > 0.98, cabling anomaly F1 was 21–89 with the authors' threshold vs up to 100 with per-failure-optimised thresholds ([arXiv 2509.26308](https://arxiv.org/abs/2509.26308)) |
| Innovations miss buried failures | Visible residuals carry < 1% of buried-motion information (Gramian); NIS detects only visible consequences (`control_automation_fieldrobotics` Q3 inference) |
| Real-tracker contamination | Gated real-tracker penalty still **+7% to +22%**; re-ID 35–44% [M] (`SYSTEM_BOTTLENECKS.md` B5) |
| Model transfer | On real non-T-shirts the filter beats hold-last on reappearance in only **41% of 34 folds** (plain metric) [M] |
| Over-revealing | Mid-stroke reveals would be needed at 29/min for a 4 cm budget [M]; a tight threshold stalls the robot |
| Compute | Serial 87–279 ms per frame; a VLA cannot be co-hosted on 6 GB |

### Reuse from existing code

Almost everything: EnKF, ParticleFormer and the 3-model ensemble, sceptical gate, ACI, GPU PBD referee, renderer (for simulated sensor channels), harness, data adapters, `studies/real/` pipeline, N10/N11/N12 channel code. New code: the supervisor, the streaming `ClothTracker` wrapper (`SDK_DESIGN.md` build plan item 1, ~1 day), the BT executor and recording.

### Hardware and cost

Same as A1; no extra compute for the estimator if the laptop's 3.6–11.4 Hz suffices. Edge option if a robot needs it: Jetson AGX Orin 64 GB **$1,999** (laptop-class bandwidth, ratio ≈ 1.07, DERIVED with ASSUMED 192 GB/s for the RTX 4050); no edge purchase is needed until a robot exists (`computing_software_systems` Q5).

### Can and cannot achieve

Can: everything A1 does, plus a principled reveal trigger, short-horizon prediction of grasped and target points, failure detection from surprise, and task outputs with calibrated confidence. Can be built and evaluated **offline today** on VR-Folding and RGBench. Cannot: certify buried-cloth error; detect buried failures without a new measurement or a reveal; beat A1 on task success until gating on vs off is measured, which no paper has done (`complete_systems_bottlenecks` Q5 Gaps).

### How to evaluate

Offline (now): trigger quality (AUROC of hidden spread for windows whose true hidden error exceeds ~2 spacings, I-2), reveals per garment and stroke-end error under a spread-triggered policy (I-3), NIS false-alarm rate per episode on clean episodes and detection latency on injected failures (I-8), predict-only accuracy loss (I-1), p95 update latency against the 100 ms budget. Online (robot): success with gate on vs off, interventions per item, FPH; buried-layer correctness via A3.

---

## 4. A3 — Instrumented test bench: measure buried cloth instead of estimating it

### Purpose and target user

A3 is not a robot that folds; it is the **measurement system** a DOM testing SDK needs and nobody offers: real ground truth for buried cloth during real manipulation, plus task-level metrics. It serves researchers comparing estimators, policies and simulators, and it is the instrument that evaluates A1, A2, A4, A5 and A6. Sensing and medical notes independently rank this as the best use of electromagnetic (EM) tracking (`sensing_instrumentation` Q1; `medical_scientific_emerging` Q3), and the spine calls it possibly "the project's strongest contribution: measurement, not estimation".

### Two configurations

**A3-H (human-manipulated, no robot):** a person, or a hand-held UMI-type gripper, folds the test garment on the bench; this matches the project's current lack of a robot. **A3-R (robot):** the same bench under a robot arm running A1/A2/A4/A5.

### Components

| Layer | Component | Published spec / cost | Source |
|---|---|---|---|
| Buried-point ground truth | EM tracker, NDI Aurora V3 class, coils sewn at template vertices | **0.70 mm RMS (1.40 mm 95% CI) cube / 1.10 mm RMS (2.00 mm 95% CI) dome**, EM-clean environment; max **32 five-DoF** or 16 six-DoF coils; **40 Hz**; smallest coil **ø0.3 × 2.5 mm** (1.12 mm 95% CI with High-Gain SIU); **price not found**; field-generator volume not found | [NDI](https://www.ndigital.com/?p=180), [small sensor](https://ndigital.com/aurora-small-sensor) (search summary) |
| Alternative EM | Polhemus Viper | 240 Hz (VIPER 4), up to 960 Hz (VIPER 8/16), latency "as low as 1 ms"; accuracy, coil size and price not found | [Polhemus](https://www.polhemus.com/viper) |
| Visible-point ground truth | UV-fluorescent invisible markers + UV LEDs, alternating UV / visible illumination | No spec; prices not looked up | [arXiv 2308.13678](https://arxiv.org/html/2308.13678v2) |
| Cameras | Multi-view RGB-D (top + oblique) | A second oblique view cut tracking error 16.5 → 9.5 mm (Cloth-Splatting, MASTER §4); four obliques see only +10–12 buried points [M] (N5); camera prices not found | MASTER §4 |
| Work surface | Non-metallic table (metal distorts EM fields); optional light table | Light panel price ASSUMED low, not looked up; N11 failed as a location constraint [M] | `sensing_instrumentation` Block 11 |
| Gripper ground truth | Tactile fingertip on the manipulator (layer count at grasp) | ReSkin < $30, 400 Hz; GelSight Mini $499 at launch | `sensing_instrumentation` Block 9 |
| Manipulation | A3-H: human hands or UMI hand-held gripper (GoPro, 3D-printed); A3-R: any robot | UMI **~$200** (secondary source; primary BOM not opened); UMI 3× faster than teleop on cup arrangement | `biology_human_manipulation` Q6 |
| Static ground truth (offline) | Micro-CT of a few frozen folded states; radio-opaque threads for contrast; optional PVA-stiffened states (I-15) | CT hours per scan (4.13 µm voxels ≈ 2.5 h on Rigaku nano3DX); CT cost not found; radio-opaque fibre patent [US10287710](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10287710) | `medical_scientific_emerging` T3; `sensing_instrumentation` Block 14 |
| Data | LeRobot v3 episodes (Parquet + MP4) with sidecars: tracks, ensembles, EM ground truth, UV ground truth | Format documented | [LeRobot docs](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) |

### Interfaces

| From → to | What passes | Rate | Uncertainty |
|---|---|---|---|
| EM system → registration | 5-DoF pose per coil (position + 2 angles), up to 32 coils | 40 Hz (Aurora) | 0.70–1.10 mm RMS in clean field; degraded near metal (unquantified for this bench) |
| Registration → ground-truth store | coil positions in the camera/table frame mapped to template vertex IDs | 40 Hz, resampled to camera timestamps | hand-eye calibration residual (to be measured) |
| UV camera → ground-truth store | dense visible marker IDs and positions | every second frame under alternating illumination | marker detection rate (to be measured) |
| Any system under test → evaluator | its belief (positions, covariance) or its actions and outcomes | its own rate | its own |
| Evaluator → report | hidden error at coil points (real analogue of VR-mid), layer order at coils (z-order), coverage of 90% regions, re-ID rate, task success, FPH, interventions | per episode | paired statistics (harness) |

### Information flow

```
                 ┌──────── test-kit garment: ≤32 EM coils at template vertices + UV markers ────────┐
                 │                                                                                    │
 human / UMI / robot manipulates ──► garment ──► EM field (passes through fabric) ──► coil poses 40 Hz │
                 │                       │                                                            │
                 │                       └──► multi-view RGB-D + UV frames ──► visible ground truth   │
                 │                                       │                                            │
                 ▼                                       ▼                                            ▼
     system under test (A1/A2/A4/A5/A6) ── belief / actions ──► EVALUATOR ◄── registered ground truth
                                                               │   hidden error at coils, layer order,
                                                               │   coverage, re-ID, success, FPH
                                                               ▼
                         sim-to-real loop: same fold replayed in Obi / own PBD / Newton VBD ──► simulator
                         validation on stacked cloth (first ever); refit motion-model priors on real data
```

Perception and estimation of the system under test are scored, not replaced; error detection is the evaluator; learning is the sim-to-real loop: replay the recorded hand and gripper trajectories in a simulator and compare buried coil trajectories, which is "the first way to validate cloth simulators on real stacked cloth" (spine §5).

### Multi-rate timing

No real-time constraint on the evaluator. Capture must be synchronised: cameras at 30 fps, EM at 40 Hz (Aurora) or 240–960 Hz (Viper). Estimators under test can be replayed offline at any speed from the recorded bus.

### What it does about hidden cloth

It measures it directly at up to 32 points, through any number of layers. The z-coordinate of a coil also gives layer order at that point. As a live measurement fed back into the filter, N10 shows modest gains (K = 8: −12.2% on VR-mid in simulation [M], partial; below the 15% go threshold); the ground-truth role does not depend on N10.

### Failure modes (with evidence)

| Failure | Evidence |
|---|---|
| Metal distortion | Independent surgical studies found accuracy worse than datasheet near metal; one found EM distortion made Aurora incompatible with a stereotactic setting (UCL, Springer 2023, search summaries). A robot cell (arm, grippers, motors) is such an environment, so A3-R is riskier than A3-H |
| Cables change drape | Up to 32 cables in the garment; effect on stiffness and drape unmeasured (ASSUMED) |
| Sparse ground truth | 32 coils vs 225 tracked points; consumer-class magnetic tracking for garments was reported at ~2.6 cm at 29 cm (ClothPose, search summary, device unverified), so device class matters |
| Unknown cost | No price found for Aurora or Viper; a vendor quote is the first gate |
| Sample size | Detecting a 5% real-world effect needs roughly **60–130 paired episodes** (DERIVED, MASTER §15 via `SYSTEM_BOTTLENECKS.md`) |
| Real stochasticity | Identical actions spread 1.2–118 mm on real cloth (MASTER L3), so single-episode comparisons are noisy |

### Reuse from existing code

Harness (paired statistics, factorial designs), metrics, renderer and N10 code (to simulate a kit before buying it), data adapters (a new `kit` adapter), the EnKF and real pipeline as the first system under test, and the GPU PBD simulator for replay.

### Hardware and cost

EM tracker: price **not found** (the dominant unknown). UV ink and LEDs: low, ASSUMED, not looked up. Multi-view RGB-D cameras: not found. UMI gripper ~$200 (secondary). Tactile skin < $30. CT: facility access, cost not found. THz scan table for static layer-order checks: from **€100,000** (PUBLISHED, [Fraunhofer HHI](https://www.hhi.fraunhofer.de/en/departments/pc/technologies-and-solutions/terahertz-sensors-and-systems/terawave-time-domain-spectrometer.html)), too costly for this project.

### Can and cannot achieve

Can: the first real dataset with folds, actions and hidden-layer ground truth; the first validation of any cloth simulator on stacked cloth; a test of whether L1 (unobservability) holds for real cotton or is an artefact of the Obi simulator; honest real-world scores for every other architecture. Cannot: deployment sensing on ordinary garments; dense ground truth (32 points); guaranteed accuracy in a metal robot cell.

### How to evaluate the bench itself

Static accuracy against an independent reference (calipers or a CT of a frozen state) without and with the gripper nearby; repeatability; agreement between EM coils and UV markers where both are visible; instrumented-vs-plain garment drape comparison on repeated folds (`INNOVATION_OPPORTUNITIES.md` I-11 gives the pass rules).

---

## 5. A4 — VLA proposer with the explicit estimator as gate and critic

### Purpose and target user

The 2026 competition winners are VLA policies with outer correction loops plus task-specific hardware; **none uses explicit 3-D garment state estimation** (`complete_systems_bottlenecks` Q3). VLAs consume images, not a calibrated 3-D state with hidden-layer uncertainty (`computing_software_systems` Q4). A4 puts the VLA above the estimator as a slow action-chunk proposer and uses A2's belief to gate, rerank or veto proposals and to choose reveals. Target user: teams that already run a VLA and want calibrated hidden-state checks; for the SDK, A4 is a client of A2's outputs.

### Components

| Layer | Component | Published spec / cost | Source |
|---|---|---|---|
| Policy | pi0 / pi0.5 (openpi) | Inference **> 8 GB**; LoRA fine-tune > 22.5 GB; full > 70 GB. Naive pi0 **105.0 ms** (1 view) on one RTX 4090; optimised **27.3 ms** (2 views) | [openpi README](https://cdn.jsdelivr.net/gh/Physical-Intelligence/openpi/README.md); [arXiv 2510.26742](https://arxiv.org/html/2510.26742v1) |
| Policy (alternatives) | GR00T N1.7; OpenVLA; MiniVLA; Octo | GR00T N1.7 on Jetson AGX Thor: ~126 ms eager → **39.9 ms** TensorRT NVFP4; OpenVLA ~15 GB bf16, int4 7.0 GB (secondary summaries); MiniVLA 12.5 Hz on L40s; Octo 27M / 93M parameters, ~10–30 Hz (unverified secondary page, low confidence) | `computing_software_systems` Q4 |
| Reference systems | LeHome 2026 winner: π0.5 (SigLIP + Gemma-2B + 300M flow-matching action expert, 30-step chunks) + auxiliary heads {success prob, task completion, garment type, keypoint distances}; best-of-N (2–3) by own value heads | **79.63%** online (sim) success, 1st of 62 teams; data ≈ 12,500 sim rollouts (4.3M frames) + 792 own + 500 organiser real episodes; "an engineering case study, not a controlled experiment" | [HF 2606.27163](https://huggingface.co/papers/2606.27163) |
| Reference systems | TCAM (WBCD 2026 Track 4): 4 wrist cameras + multi-view VLA, 30-step end-effector chunks, custom single-layer gripper, "Causal Action Model" data recollection | 22/25, ~23 s per attempt | [arXiv 2608.10718](https://arxiv.org/abs/2608.10718) |
| Compute | Jetson AGX Thor T5000 (128 GB, 273 GB/s, 40–130 W) or a remote policy server | Dev kit **$3,499**; module $2,999 (T5000) / $1,999 (T4000) at 1k units; lead time not found | `computing_software_systems` Q5 |
| Estimator / critic | A2's EnKF stack | as A2 | — |
| Data | LeRobot v3 + belief sidecars (openpi, GR00T and LeRobot read LeRobot format) | — | `computing_software_systems` Q6 |

### Interfaces

| From → to | What passes | Rate | Uncertainty |
|---|---|---|---|
| Cameras → VLA | 1–4 RGB views + proprioception + instruction | 1–10 Hz inference | none exposed (auxiliary heads give a success probability if trained) |
| VLA → critic | N candidate action chunks (e.g. 30 end-effector deltas each) | per inference | VLA value heads (if present) |
| EnKF → critic | predicted grasp-target error (90% radius), layer-count belief at the chunk's grasp point, hidden spread in the region the chunk will move | 5–10 Hz | ensemble quantiles, ACI-calibrated |
| Critic → executor | accepted chunk, reranked best-of-N, or veto + reveal request | per inference | trigger statistic |
| Executor → controller | chunk executed at 20–30 Hz | 20–30 Hz | — |

### Information flow

```
 cameras + proprio + instruction ──► VLA (remote server or Thor; 1–10 Hz) ──► N candidate chunks
                                                                                  │
 RGB-D ─► tracker ─► gate ─► EnKF (A2) ──► belief + spread + layer belief ──► CRITIC / GATE
                                                                                  │
                    ┌────────── veto + reveal request ◄── [grasp target spread > τ or layer belief ≠ 1]
                    ▼                                                             │ accept / rerank
          fallback primitives (A2)                                                ▼
                                                     executor: chunk at 20–30 Hz ─► CBF + servo 1 kHz
 episodes + belief sidecars ──► outer data loop (RECAP / DAgger / causal recollection) ──► fine-tune VLA
```

### Multi-rate timing

VLA 1–10 Hz, chunked execution ~30 Hz, estimator update 5–10 Hz, servo 1 kHz. VLA latency (25–125 ms per call after optimisation) is the same order as the tracker and EnKF stages, so action chunking and asynchronous execution are mandatory (`computing_software_systems` Q4).

### What it does about hidden cloth

The VLA handles it implicitly (it never represents it); the estimator supplies the calibrated hidden-state uncertainty VLAs lack, at the points the proposed chunk will grasp or move.

### Failure modes (with evidence)

| Failure | Evidence |
|---|---|
| Does not fit the laptop | Spine §4: no VLA fits the 6 GB GPU together with the tracker; pi0 > 8 GB. Small models (Octo) were not measured on a 6 GB GPU: "no measured latencies for any VLA on an RTX 4050-class 6 GB laptop GPU" (`computing_software_systems` Q4 Gaps) |
| Unproven benefit of the gate | "No paper ablates 'VLA alone' against 'VLA plus explicit 3-D garment state channel' on a real folding task" (`complete_systems_bottlenecks` Q5 Gaps) |
| Data demand | LeHome used ≈ 12,500 sim rollouts + 1,292 real episodes; the project has no robot to collect real episodes |
| Over-veto | A miscalibrated or tracker-contaminated spread vetoes good chunks and stalls the policy (same threshold problem as A2) |
| Evaluation opacity | Real finals use partial credit and jury scoring (LeHome), hiding failure modes |

### Reuse from existing code

The whole A2 stack as critic; harness for A/B evaluation; LeRobot v3 migration of the per-episode caches.

### Hardware and cost

Robot (as A1) + Thor dev kit $3,499 or a remote GPU server (not priced in the notes) + cameras.

### Can and cannot achieve

Can: competition-grade task performance (by the published pattern) with an explicit hidden-state veto and reveal trigger. Cannot: run on current hardware; demonstrate that the estimator helps without a controlled ablation that nobody has published.

### How to evaluate

Paired A/B on the same garments: VLA alone vs VLA + critic (accept / rerank / veto); task success, time per item, interventions, number of vetoes and how many vetoed chunks would have failed (counterfactual from A3 ground truth or replay).

---

## 6. A5 — Process-redesigned cell: remove buried state physically

### Purpose and target user

Every industry that handles limp material reliably "removes hidden state instead of estimating it" (spine §1): standardise items, singulate by gravity, find two corners and clamp, constrain the sheet (vacuum tables, rollers, tension), temporarily stiffen fabric, tag for identity, check with 1-bit sensors, keep a reject path. A5 builds a cell on those principles. Target users: industrial or semi-structured settings (laundries, garment manufacturing, e-commerce returns) where the item stream can be structured; for the SDK, A5 supplies **process presets** and the hypothesis that constraint shrinks carried drift (I-10).

### Components

| Function | Component | Published spec / cost | Source |
|---|---|---|---|
| Singulation | Robot separator picking one item from a heap and lifting it to hang | Inwatec THOR **1,200–1,500 pcs/h** (VENDOR CLAIM); one Dutch laundry 1,200–1,400/h with one robot, ≥ 2,000/h with two; price not found | [Inwatec](https://inwatec.dk/products/thor-robot-separator) |
| Canonicalisation | Find two corners → clamps; gravity hanging and clamp travel spread the item | JENSEN Jenfeed Express ~600 sheets/h per operator; Trio up to 1,800/h; Evolution Spider (automatic) **up to 600 towels/h** vs THOR Towel human-fed **1,200–1,500/h** | `textile_garment_industry` Q4; `hardware_mechanisms` Q3 |
| AI corner finding | Sewts VELUM: vision finds grip point, "deformable materials model", hands corners to a conventional feeder | **500–600/h** average (IFR), up to 700/h (FANUC, two cells); payback **1.5–2.5 years** | [IFR](https://ifr.org/case-studies/intelligent-robots-for-commercial-laundries) |
| Mechanism folding | Conveyor + photocells + air jets + nips; misaligned item skipped into a reject basket | Fold geometry set by timing; Kannegiesser FA-X 700 / 900 / 1,200 items/h (VENDOR CLAIM; garments arrive hanging) | patents in `hardware_mechanisms` Block 15; [Kannegiesser](https://www.kannegiesser.com/es/en/products/detail/products/garment/fa-x-900.html) |
| Constraint | Suction / vacuum table; folding board or fixture edge; pinning weight or second gripper on the lower layer; taut carry between two grippers (web-handling principle) | **No product specs found** for suction tables or folding boards | `hardware_mechanisms` Q3 Gaps; `control_automation_fieldrobotics` Q1 |
| Single-ply grippers | Coanda; hybrid; electroadhesion (EA); depth-limited needles | Coanda **> 99%** single-layer separation; hybrid **95% and 100%** over 10,000 cycles; EA **> 80%** "under specific humidity"; Schmalz SNG-M 80 g, 4 needles, holding force and price not found; Grabit Stackit robots reportedly **$100,000** each | [PMC11617252](https://pmc.ncbi.nlm.nih.gov/articles/PMC11617252/); `hardware_mechanisms` Block 1–2 |
| Free 1-bit sensing | Photocells; suction ΔP (grip / multi-ply); EA self-sensing capacitance (contact, adhesion, drop, material) | Capacitance validated in closed-loop pick-and-place ([Actuators 2022](https://mdpi.com/2076-0825/11/10/283)) | `hardware_mechanisms` Q5 |
| Temporary stiffening (manufacturing) | Water-soluble PVA; DXF pattern files drive trajectories | **< $0.10 per shirt** (founder estimate); works on cotton/poly, denim, lace; not leather or waterproof; deployment "sensitivity to environmental conditions" | [Wikipedia: Sewbo](https://en.wikipedia.org/wiki/Sewbo); [arXiv 2503.00249](https://arxiv.org/html/2503.00249v1); [arXiv 2606.16078](https://arxiv.org/pdf/2606.16078) |
| Identity | UHF RFID tag → load template and preset | Tag ~5 US cents (search summary); read rate "close to 99–100%" (VENDOR CLAIM) | `sensing_instrumentation` Block 5; `textile_garment_industry` Block 19 |

### Interfaces

| From → to | What passes | Rate | Uncertainty |
|---|---|---|---|
| RFID → controller | garment ID → template mesh, preset, fold program | per item | read failure → manual station |
| Photocell / ΔP / capacitance → sequencer | 1-bit events (edge present, grip ok, drop) | event-driven, ms-scale (rates not found) | false-trigger rate (not found) |
| Registration → controller | small offsets of the item vs its template or DXF outline | per station | residual vs tolerance |
| Sequencer → reject path | reject flag | per item | — |
| Cell → EnKF (optional) | gripper and fixture constraints as known boundary conditions; log-at-covering snapshot when a layer is pinned | per fold | the pinned layer's estimate is frozen (I-4) |

### Information flow

```
 heap ──► SEPARATOR (pick one, hang) ──► RFID identity ──► preset / template / fold program
               │                                              │
               ▼                                              ▼
   CANONICALISE: find two corners ──► clamps ──► spread by gravity + clamp travel (state now fixed)
               │ fail (photocell / ΔP)                         │
               ▼                                              ▼
          REJECT / manual station ◄── misaligned ── FOLD BY MECHANISM: board / pinned lower layer /
                                                     suction table / conveyor + air jet, timed by photocells
                                                                │
                                                                ▼
                                    verify outline (1-bit or camera) ──► stack / reject
```

There is almost no estimation: perception is registration and 1-bit events; planning is a fixed program per item type; control is mechanism timing; error detection is photocells and pressure; recovery is the reject path or a human; learning is per-SKU tuning.

### Multi-rate timing

Mechanism-timed; photocells trigger valves; sensing is event-driven. Throughput is the performance measure (600–1,500 items/h on standard items, VENDOR CLAIM).

### What it does about hidden cloth

It never creates unknown buried state: after two corners are clamped, "the rest of a rectangle's state is determined" (`textile_garment_industry` Q4); after a conveyor fold "the hidden layer sits exactly under the visible one, offset by the fold-line location set by the timing" (DERIVED, `hardware_mechanisms` Block 15). Pinning makes a covered layer stay where it was logged, which is the precondition composites rely on (tack + vacuum) and which garments lack.

### Failure modes (with evidence)

| Failure | Evidence |
|---|---|
| Item variety | Works on standardised items (towels, sheets, uniforms); FoldiMate pushed canonicalisation onto the user (pre-orientation, clips) and closed in 2021 |
| Mechanism complexity in consumer form | Laundroid bankrupt 2019 ("$16,000" headline price, ≈ $20M debt; up to 10 min per shirt in reports) |
| Added process cost | A Bluewater Defense CEO was sceptical of stiffening because it adds a process and cost ([ASME](https://asme.org/Topics-Resources/Content/AI-and-Thermoplastics-Helps-Robot-Sew)) |
| Environmental sensitivity | Stiffening plus suction showed "sensitivity to environmental conditions" in deployment ([arXiv 2606.16078](https://arxiv.org/pdf/2606.16078)); EA is humidity-dependent |
| Singulation is the slow step | Automatic Spider ≤ 600/h vs human-assisted 1,200–1,500/h (DERIVED: about 40–50%) |
| Unknown fixture benefit | No study found that measures the effect of single-ply grippers or fixture folding on downstream 3-D state-estimation error (`hardware_mechanisms` Q5 Gaps) |

### Reuse from existing code

The GPU PBD simulator to test constrained folds (pinned layer, folding board, short carry) against the current hidden error before any build (I-10); the EnKF for residual unstructured cases and verification; the harness for throughput and reject-rate metrics; per-scenario presets (already accepted by the user).

### Hardware and cost

Industrial machine prices: not found. Sewts VELUM payback 1.5–2.5 years (PUBLISHED). A research-scale A5 (folding board, pins, suction table, single-ply fingertip) has no published cost; suction tables and folding boards have no product specs in the notes.

### Can and cannot achieve

Can: industrial throughput and reliability on structured item streams; makes log-at-covering valid; reduces the number of situations in which A2 must reveal. Cannot: handle arbitrary mixed household garments without a human or a separator; scale down to a consumer product (the failed precedents).

### How to evaluate

Items/h, reject rate, intervention rate, per-SKU success; hidden-layer correctness and the effect of pinning on buried drift via A3 (real) or the GPU PBD simulator (sim).

---

## 7. A6 — Supervised autonomy: a human at the hardest step

### Purpose and target user

Three notes document the same pattern as what actually ships: industrial laundries keep a human at the hardest step (JENSEN THOR Towel human-fed at **1,200–1,500 pieces/h** vs fully automatic Spider **up to 600/h**); every 2026 consumer laundry robot relies on remote humans (Weave Isaac **$7,999** with remote specialists making **5–10 s corrections**; 1X NEO **$20,000** with teleoperator "Expert Mode"); surgical autonomy runs at "conditional autonomy" (STAR: the robot generates plans, the surgeon picks one, the robot re-images after each stitch and recommends a re-plan when tissue moved more than **3 mm**) (`complete_systems_bottlenecks` Q2; `textile_garment_industry` Q4; `control_automation_fieldrobotics` Block 16). A6 makes the human an explicit component with a defined interface. Target users: anyone deploying before full autonomy is reliable; for the SDK, A6 is a mode of A2 and a source of intervention data.

### Components

| Layer | Component | Spec / cost | Source |
|---|---|---|---|
| Autonomy core | A2 (or A1 / A4) | — | — |
| Help-request policy | Supervisor mode "ask human" when spread, NIS or repeated failures exceed limits | — | — |
| Operator interface | Plan selection (STAR-style) or teleoperation | GELLO leader arm ~$250 (secondary); ALOHA < $20k; HOMIE exoskeleton $500 (authors); Bunny-VisionPro 11% higher success and 45% shorter task time than prior systems (abstract) | `biology_human_manipulation` Q6 |
| Data loop | Interventions logged as corrective demonstrations (DAgger, RECAP-style) | XR-2: 1,500 h of demos + DAgger (abstract only) | `complete_systems_bottlenecks` Q5 |
| Autonomy declaration | Medical autonomy levels 0–5 (proposed for discussion, not a standard) | Most surgical robots at level 3 | `control_automation_fieldrobotics` Q6 |

### Interfaces

| From → to | What passes | Rate | Uncertainty |
|---|---|---|---|
| Supervisor → operator | help request + context: current image, belief overlay with spread map, candidate plans, reason code | per request | spread, NIS, failure count |
| Operator → executor | chosen plan, or teleoperation stream for N seconds | seconds-scale | — |
| Executor → data store | intervention episode (before / during / after) | per intervention | — |

### Information flow

```
 A2 autonomy loop ──► supervisor ──[within limits]──► act autonomously
                         │ [spread / NIS / repeated failure beyond limit]
                         ▼
              pause in a safe state ──► HELP REQUEST (image + belief overlay + candidate plans)
                         │
              operator picks a plan  or  teleoperates 5–10 s ──► resume autonomy
                         │
              intervention logged ──► DAgger / RECAP data ──► retrain policy and thresholds
```

### Multi-rate timing

Autonomy loops as A2; the human loop runs at seconds (Weave: 5–10 s corrections; STAR in vivo included **10.2 min** of supervision in a **62.03 ± 5.32 min** task).

### What it does about hidden cloth

The human resolves it (looks, lifts, re-folds) or approves a reveal. Ambiguity becomes an intervention instead of an error.

### Failure modes (with evidence)

| Failure | Evidence |
|---|---|
| Unknown intervention rates | Weave and 1X intervention rates are not published (`complete_systems_bottlenecks` Q2 Gaps) |
| Slow tasks | STAR 55.41 ± 2.94 min vs 31.96 ± 9.01 min for robot-assisted surgery ex vivo; first-attempt correct placement 83.05% (phantom) → 66.28% (in vivo) |
| Operator cost and latency | Weave: "30 to 90 minutes" per load (VENDOR CLAIM / press) |

### Reuse, cost, achievement, evaluation

Reuses A2 completely plus the harness; adds a UI. Cost: operator time; teleop hardware $250–$20k range (above). Can: deploy reliably early with honest autonomy statements; generate correction data. Cannot: reach unattended operation; scale without operators. Evaluate by interventions per item, time per intervention, declared autonomy level, and FPH.

---

## 8. Side by side: what each architecture buys and costs

### 8.1 Criteria

| Criterion | Definition |
|---|---|
| Hidden-cloth strategy | What the architecture does about buried cloth |
| Deployment evidence | Strongest real-world evidence that the pattern works: industrial (in production), commercial (shipping product), competition / lab, or none |
| Hidden-state ground truth | Does it produce measured buried-cloth positions? |
| Fits current hardware | Can it be built or evaluated on the RTX 4050 laptop with no robot or sensors? |
| Code reuse | Share of the existing `perception/` stack it uses: high / medium / low |
| New hardware | What must be bought, with the cheapest published price or "not found" |
| Garment generality | Range of garments it handles by published evidence: mixed / standard items only / unknown |
| Throughput evidence | Best published items or folds per hour for the pattern |
| Main risk | The single most likely reason it fails |

### 8.2 Comparison

| | A1 Visibility-first | A2 Belief-gated | A3 Test bench | A4 VLA + critic | A5 Process cell | A6 Supervised |
|---|---|---|---|---|---|---|
| Hidden-cloth strategy | Avoid: reveal first, act on visible | Estimate; spread gates reveals between strokes | Measure (≤ 32 EM points) | VLA implicit; estimator vetoes | Remove physically | Human resolves |
| Deployment evidence | Lab / competition (SpeedFolding, CoRL 2025) | None for spread gating; confidence gating in lab (CoRL 2025), no on/off ablation | None (no such bench exists) | Competition 2026 (LeHome, WBCD); gate unproven | Industrial, in production | Commercial (Weave, 1X), industrial (JENSEN), surgical (STAR) |
| Hidden-state ground truth | No | No | **Yes** | No | No (state fixed by design) | No |
| Fits current hardware | Evaluation only (needs a robot) | **Yes, offline today** | A3-H needs EM + cameras; simulation of it yes (N10) | No (pi0 > 8 GB) | Simulation of fixtures yes; cell no | Offline mode yes |
| Code reuse | Low | **High** | Medium (evaluation side) | Medium (critic) | Low–medium | High (via A2) |
| New hardware (cheapest published) | Robot (Mobile ALOHA $32k upper ref.), tactile < $30 | Same as A1 | EM tracker: **price not found**; UMI ~$200 (secondary); tactile < $30 | Robot + Thor $3,499 or remote server | Industrial machines: price not found | Teleop $250–$20k |
| Garment generality | Mixed, with drops on unseen textiles (8/10 → 2/10 image-based) | As A1, plus estimator transfer issues on real non-T-shirts (41% of 34 folds) | Any test-kit garment | Mixed (LeHome per-type 70.0–93.5% sim) | Standard items only | Mixed (human covers gaps) |
| Throughput evidence | 30–40 FPH | Not measured | n/a (evaluation) | ≈ 54/h (pi0.6) to ≈ 157 attempts/h upper bound (TCAM, DERIVED) | 600–1,500/h (VENDOR CLAIM) | Weave 30–90 min per load (press) |
| Main risk | Grasp and correspondence failures; buried misfolds unseen | Spread is not a certificate; threshold tuning | Metal distortion, unknown price | Compute and data; unproven gate value | Item variety; process cost | Operator cost; unpublished intervention rates |

No row wins every column. A5 has the best deployment evidence and the narrowest scope; A2 has the best fit to the project and no deployment evidence; A3 is the only one that produces what the field lacks but does not fold anything; A4 matches the 2026 state of the art but cannot run here.

---

## 9. Which architecture fits which use

| Use | Primary | Supporting | Why |
|---|---|---|---|
| **Testing SDK (the project's goal)** | **A3** (measurement) + **A2** (software core, client API) | A1, A4, A5, A6 as systems under test | The field's shared gap is ground truth and evaluation; A2 ships the estimator, uncertainty and gate signals every client can consume; A3 scores them |
| **Deployment robot, structured items** (laundry, manufacturing) | **A5** | A6 at the hardest step; A2 for residual cases | Industrial evidence; hidden state removed by design |
| **Deployment robot, mixed household garments** | **A1 with A2 supervision**, A6 fallback | A5 fixtures where possible (folding board, pin) | Matches every working research system and every shipping consumer product (remote humans) |
| **Deployment with a large policy** | **A4** | A2 as critic, A6 fallback | 2026 competition pattern; requires > 8 GB GPU or a server |
| **Research on buried-cloth estimation** | **A2 + A3** | Simulators replayed against A3 | Only A3 can tell whether L1 is real for cotton; only A2 exercises the estimator |
| **Research on simulators** | **A3** | GPU PBD, Newton VBD, Obi | First validation on stacked cloth |

---

## 10. The architectures compose rather than compete

| Combination | How | What it gives |
|---|---|---|
| **A3 evaluates A1 / A2 / A4 / A5 / A6** | Run any system on the instrumented bench; score its belief at coil points and its task outcome | Honest real-world comparison, including whether A2's gate beats A1's confidence scalar and whether A4's critic helps — the ablations no paper has run |
| **A2 inside A1 ("shadow mode")** | Run the EnKF beside A1, log spread and NIS, but do not let them act | Measures how often the gate would have fired and whether those moments preceded failures, at zero risk |
| **A2 as A4's critic** | Belief vets VLA chunks (veto, rerank best-of-N, trigger reveal) | Hidden-state awareness the VLA lacks; LeHome's best-of-N already reranks by value heads |
| **A5 fixtures reduce A2 reveals** | Pin or board-fold so buried layers do not drift; log-at-covering becomes valid | Fewer reveals and smaller spread (hypothesis I-10, I-4) |
| **A6 as everyone's fallback** | "Ask human" is the last Fallback in every behaviour tree | Reliable early deployment; intervention logs as training data |
| **A3's sim-to-real loop feeds A2's motion model** | Replay recorded trajectories in simulators; refit ParticleFormer priors on real coil data | Addresses the unknown benchmark physics (L5) and the real-garment transfer gap |
| **A4's data loop uses A2 sidecars** | Store belief, spread and gate decisions next to each episode (LeRobot v3 columns) | A VLA can later be trained with the estimator state as an input (placement option (b), `computing_software_systems` Q4) |

---

## 11. A staged path for a 6 GB laptop with no robot and no sensors

The constraints are hard: RTX 4050 with 6 GB and 15 GB RAM (more than two heavy jobs at once crashed a run on 1 Dec, project memory), no robot, no sensors, and prices not found for the most important instrument. The path below orders work by what each stage can decide, with go rules. Durations from `SDK_DESIGN.md` are quoted; all other durations are ASSUMED estimates.

| Stage | What | Hardware / cost | Duration | Decides | Go rule to continue |
|---|---|---|---|---|---|
| **0a. SDK core (A2 software)** | Streaming `ClothTracker` wrapper, presets, honesty report, RGBench example, equivalence tests (`SDK_DESIGN.md` build plan) | Laptop, $0 | ~1 day + ~2 h + ~½ day + ~2 h + ~2 h (`SDK_DESIGN.md`) | Whether the research pipeline runs one frame at a time | SDK output equals the research pipeline on the same inputs |
| **0b. A2 feasibility on recorded data** | Predict-only steps between updates (I-1); spread trigger quality (I-2); spread-triggered between-stroke reveals (I-3); NIS false-alarm rate (I-8); profile forecast vs analysis cost | Laptop, $0; ≤ 2 heavy jobs at once | Days (ASSUMED) | Whether A2's gate is informative and whether 5–10 Hz updates lose accuracy | Pass rules in `INNOVATION_OPPORTUNITIES.md` I-1, I-2, I-3, I-8 |
| **0c. Simulate before buying** | Finish N10 (K = 8 VR start, K = 16); tactile layer-count channel with the ReSkin confusion matrix (I-9 / D7a); constrained-fold runs in the GPU PBD simulator (I-10) | Laptop, $0 | Days to weeks (ASSUMED) | Value of each sensor or fixture before purchase | Each item's pre-registered rule |
| **1. A3-H light** | Test garment with UV-fluorescent markers; multi-view cameras; human or UMI-type gripper with a tactile skin; first real visible-identity ground truth; one static folded state in a university micro-CT if access exists | Cameras: price not found; UMI ~$200 (secondary); ReSkin < $30; CT access cost not found | Weeks (ASSUMED) | Real re-identification error (35–44% in rendered tests today) and real layer order at one static state | Marker detection reliable enough to score re-ID; CT session obtainable |
| **2. EM quote and metal test** | Obtain Aurora / Viper prices and lead times; bench test of accuracy with and without a gripper-sized metal object nearby | Price not found | Vendor-dependent | Whether A3 is affordable and robust | Price acceptable; degradation near metal measured and tolerable for A3-H |
| **3. A3 full** | ≤ 32 coils in a test garment; synchronised capture; replay in Obi / own PBD / Newton VBD | EM system (price not found) | Weeks (ASSUMED) | First real hidden ground truth; first simulator validation on stacked cloth; whether L1 holds on real cloth | Bench passes its own validation (I-11) |
| **4. Robot: A1 + A2 supervision + A6 fallback, A5 fixtures** | Low-cost bimanual arms (SO-101 class, as in LeHome; or GELLO-class), tactile fingertip, folding board / pins; evaluate on A3 | Arms: not found (Mobile ALOHA $32k upper reference) | Months (ASSUMED) | Gate on vs off; fixtures vs none; real success, FPH, interventions | A2 beats A1 on success or interventions at equal speed |
| **5. A4** | VLA on a remote server or Thor; estimator as critic | Thor $3,499 or a server (not priced) | — | Whether the critic improves a VLA | VLA + critic beats VLA alone in a paired A/B |

Stages 0a–0c cost nothing and resolve most of A2's open questions; they should run first regardless of what follows. Stage 1 is the cheapest real data the project can get without a robot. Stages 2–3 are the strategic bet: an EM-instrumented bench is the one capability no dataset, simulator, competition or vendor offers. The robot comes after the bench, not before, because without ground truth a robot's buried-layer failures cannot be scored.

---

## 12. Where this document departs from the spine

| Item | Spine | Notes / data | Resolution here |
|---|---|---|---|
| A2 supervisor as "runtime-assurance Simplex pattern" | §4 | Simplex needs bounded-uncertainty state; hidden error "cannot be certified" (`control_automation_fieldrobotics` Block 8); spread is calibrated only on the 19% that reappear | A2 is Simplex-*style*: a mode switch on model-based uncertainty, not a verified recoverable-set guarantee |
| "EnKF predict ≥ 30 Hz" | §4 | Forecast vs analysis cost split is unmeasured (`computing_software_systems` Q9 Gaps) | Treated as a target to verify (Stage 0b), not an established capability |
| "No VLA fits a 6 GB GPU with the tracker; pi0 > 8 GB" | §4 | True for pi0 / OpenVLA class; small models (Octo 27M / 93M, low-confidence secondary figure) were never measured on a 6 GB GPU | Kept, with the nuance that small policies are untested rather than excluded |
| N10 beacons | §3: "see own_experiments.md" | Partial: K = 8 VR-mid −12.2% already misses the 15% go threshold; K = 8 VR start and K = 16 pending | EM coils placed in A3 as ground truth; a live-measurement mode is not part of any deployment architecture |
| Layer count beyond 2 at a grasp as "fundamental" | §6 | Evidence is one classifier on one magnetic skin (0.478 at 3 layers); `SYSTEM_BOTTLENECKS.md` calls it mixed | Treated as mixed: an engineering target for A1/A2 grippers |
| Transillumination | Not in spine's architectures | `sensing_instrumentation` calls it the "strongest new candidate"; own N11: +3.0% / +6.0% worse as a location constraint | Not in any architecture's core; optional in A3 for layer-order bookkeeping (untested, I-17) |
| A6 (human at the hardest step) | Not listed in §4 | Documented in three notes as the shipping pattern | Added as a sixth architecture |

---

## Conclusion

The six architectures are not rungs on one ladder. They are different answers to one question, what to do about cloth the camera cannot see, and the evidence ranks the answers differently by goal: industry's answer (remove it, A5, or give it to a human, A6) wins on throughput, the research community's answer (avoid it and verify, A1, or let a large policy absorb it, A4) wins on generality, and this project's own estimator (A2) wins only on being the one place where calibrated hidden-state uncertainty exists at all. What changes the project's plan is that the one architecture that does not manipulate anything, the instrumented bench, is the one every other architecture needs in order to be judged on real cloth, and nobody has built it.

That reorders the work. The estimator should be shipped as a gate-and-critic service (A2) whose open questions are answered on recorded data at zero cost, while the money and lead time go to measurement (A3) rather than to a robot. N10's partial result sharpens this: a few in-garment points move the filter by about 6–12% on VR-mid, which is useful but not transformative as a sensor, so electromagnetic coils pay for themselves as ground truth, not as a deployment measurement. The decisive unknowns are now concrete and cheap to name: an EM tracker's price and its behaviour near metal, whether the filter's spread predicts its own large errors, and whether predict-only steps keep accuracy at 5–10 Hz updates.
