# Twenty-five tests of borrowed ideas

**Date:** 3 Dec 2026. **Project:** `D:\Perception`, a testing system / SDK for deformable object manipulation (DOM), cloth and garments first.

**What this document is.** Pre-registered experiments designed to find out whether discoveries from other fields actually transfer into DOM, as opposed to whether they sound plausible. Each experiment names the principle being transferred and its source field, the hypothesis it was turned into (`INNOVATION_OPPORTUNITIES.md` I-1 to I-19), variables, data or physical setup, baselines, metrics, a labelled numeric prediction, a pass rule fixed now, what a failure would say about the source field's own assumption, effort and cost. The three own experiments already run in this round (N10, N11, N12) are included as completed entries with their final results. Several experiments are built to **disprove** a transfer by checking whether the source field's precondition holds for cloth at all. Experiments already defined in `EXPERIMENTAL_ROADMAP.md` (S1-01 to S6-04) are referenced by ID, not repeated.

**Sibling documents.** `ENGINEERING_FEASIBILITY.md` (compute, cost, latency; the microbenchmark `studies/nd_feas_profile.py` and arithmetic `studies/nd_feas_calc.py` used for effort figures here), `INNOVATION_OPPORTUNITIES.md` (I-1 to I-19), `TECHNOLOGY_TRANSFER_ANALYSIS.md` ("TTA": how each of fifteen transfers T1–T15 would be engineered, with a compatibility check for each; every experiment below names the T-number it tests, and §1.5 lists coverage), `COMPLETE_DOM_ARCHITECTURE.md` (A1 to A6), `TECHNOLOGY_DISCOVERY.md`, `SYSTEM_BOTTLENECKS.md` (B1 to B12), `EXPERIMENTAL_ROADMAP.md`, `MASTER_RESEARCH_REPORT.md` (MASTER §n). Notes are cited by file name from `research_notes/DOM interdisciplinary technology discovery/`; final N10, N11 and N12 numbers come from `own_experiments.md` there.

**Labels.** MEASURED (this project), PUBLISHED (cited source), DERIVED (calculation shown or scripted), ASSUMED (stated input or judgement). Every **prediction** below is a guess written before running and is labelled PREDICTION; it is not a result.

---

**Bottom line.** Twenty-five experiments cover every hypothesis in `INNOVATION_OPPORTUNITIES.md`; **eighteen need no hardware** (three of them already done), and eleven of the fifteen proposed no-hardware tests run in hours to two days on the existing laptop, VR-Folding (dev 70, test 208) and RGBench. Three are complete and all three corrected the borrowed idea rather than confirming it: the industrial "reset" works only **between** fold strokes (holding buried error near 4 cm would need **29 reveals per minute**; at ~8 cm, **80–90%** of episodes need none), surgical-style through-cloth beacons improve the headline roughly **1% per beacon** (K = 8: **−12.2%** VR-mid, **−7.8%** VR start; go rule of 15% failed), and a perfect backlit layer-count image made buried error **3–6% worse** as a location constraint. The most informative cheap tests are now the ones that check the source field's **preconditions**: whether buried cloth's motion is correlated with its surrogate the way a tumour's is with the skin (X-04, radiotherapy), whether the filter's spread is calibrated enough to act as a runtime-assurance monitor (X-06, aerospace), whether covered cloth stays still the way a covered composite ply does (X-09), and whether task outputs escape the unobservability the way optimal-feedback-control would predict (X-10). A failure in any of these does not just reject an idea; it tells the project which part of the other field's success came from a property cloth does not share. Hardware enters only after those, in cost order: a light-table physics check and a tactile 3-layer test for **$260–$1,198** of known-price parts, then an EM-tracker accuracy-near-metal test whose price is **not found**, and finally robot experiments that wait for a cell whose published upper references are **$20k–$33k** (`ENGINEERING_FEASIBILITY.md` §5).

---

## 1. Rules, metrics and costs shared by every experiment

### 1.1 Pre-registration and statistics

The rules of `EXPERIMENTAL_ROADMAP.md` §0.1 apply unchanged: prediction, pass rule and analysis go in the script header before the first run; dev 70 first, test_all 208 only to confirm; paired Wilcoxon over episodes with the share of episodes improved; "better" means p < 0.05 **and** the stated effect; the default effect threshold is 3% because retrain noise is about that size; the realistic setting is TAPNext++ with the sceptical gate on both protocols unless an experiment says "simulated tracker" (N10, N11 used the simulated-tracker reference); never more than two heavy jobs at once (15 GB RAM). Following the project rule that VR-mid is the headline, a result counts only if it holds on VR-mid; results from the project's own GPU PBD simulator (X-15, X-16) cannot be adopted until confirmed on VR-Folding or on real cloth (X-23).

### 1.2 Metrics

| Metric | Definition | Better | Where defined |
|---|---|---|---|
| **HE (headline hidden error)** | Median over episodes of the per-episode time-averaged mean hidden-particle error, in particle spacings (1 spacing ≈ 4 cm); reported for **VR-mid first**, then VR start | lower | `EXPERIMENTAL_ROADMAP.md` §0.2 |
| **cov95** | Share of hidden particles whose truth lies inside the 95% ellipsoid; target 0.95, acceptable ≥ 0.90 | → 0.95 | same |
| **NGE (next-grasp-point error)** | Error at the particle about to be grasped, one frame before grasp onset; median over grasp onsets, all and hidden-only | lower | same |
| **Failure-detection AUROC** | Area under the ROC curve of a detector score for labelled failure windows (injected or true), with the false-alarm rate per clean episode reported beside it | higher | this document |
| **Throughput** | Frames per second of the estimator (ms per frame), or folds per hour (FPH) for a robot | higher | `ENGINEERING_FEASIBILITY.md` §1 |
| **Intervention rate** | Human interventions per item (A6 mode), or reveals / regrasps per garment for autonomous gating | lower | this document |
| p90 stroke-end buried error | 90th percentile, over hidden particles, of the true error at each stroke end (gripper release) | lower | X-06, X-07 |
| LOA / LCA | Layer-order accuracy for same-ray hidden pairs; layer-count accuracy at grasp points | higher | `EXPERIMENTAL_ROADMAP.md` §0.2 |
| Moved-point re-ID | Share of points that moved while hidden and are correctly re-identified when they reappear (35–44% today, MEASURED) | higher | MASTER §16 |

### 1.3 Compute cost per experiment

Measured in this session: one filter configuration on dev 70 takes **≈ 14 min (VR-mid) and ≈ 27 min (VR start)** with two processes sharing the GPU (MEASURED). So one configuration on both protocols takes about **27 min of wall time on dev** and about **80 min on test_all 208** (DERIVED, ×208/70; `nd_feas_calc.py` §9). Two, three, four and six configurations take 0.9 / 1.4 / 1.8 / 2.7 h on dev and 2.7 / 4.0 / 5.3 / 8.0 h on test (DERIVED). Analyses that reuse ground truth or cached runs cost minutes to an hour (ASSUMED). These figures set the "effort" rows below.

### 1.4 Summary

"No HW" means it runs on owned hardware and existing data. Cost is the hardware outlay with published prices only.

| ID | Transfer tested (source field) | I-number / roadmap link | No HW | Effort | Status |
|---|---|---|---|---|---|
| X-01 | Reset / intermittent re-measurement rate (industrial laundry; radiotherapy) | spine §3; I-3 basis | yes | done | **Complete: prediction half wrong; reveals belong between strokes** |
| X-02 | Through-cloth point sensing (surgical EM tracking) | I-5, I-11 basis | yes | done | **Complete: go rule failed; ≈ 1% per beacon** |
| X-03 | Transmitted-light ply count (textile web inspection) | I-17 basis | yes | done | **Complete: go rule failed; +3% / +6% worse** |
| X-04 | Surrogate-correlation precondition (radiotherapy motion models) | I-2, I-6 precondition; new | yes | hours | proposed (disproof test) |
| X-05 | Multi-rate estimation, GPU port, factor-graph interface (autonomous driving / VLA action chunking; SLAM) | I-1, I-14; S6-01 | yes | hours (A, B); 1–2 weeks (C) | proposed; forecast cost answered by microbenchmark |
| X-06 | Runtime-assurance monitor and its precondition (aerospace Simplex) | I-2; S2-03 | yes | hours | proposed (includes disproof test) |
| X-07 | Between-stroke reveal policy (laundry reset; STAR re-plan) | I-3; S3-07, S6-03 | yes | hours | proposed |
| X-08 | Planning margins over uncertainty (radiotherapy target volumes) | I-6; S2-02 | yes | hours | proposed |
| X-09 | Log each layer before covering (composites AFP) | I-4 | yes | hours | proposed (disproof test of "covered plies stay put") |
| X-10 | Minimal intervention / task-relevant observability (neuroscience OFC) | I-7; S1-03 | yes | hours | proposed (disproof test) |
| X-11 | EM coil count, placement and noise class (surgical EM; radiotherapy distance decay) | I-5 | yes | hours | proposed |
| X-12 | Efference-copy surprise / SPC chart (neuroscience; process control) | I-8 | yes | 1–2 days | proposed |
| X-13 | Tactile layer count as a filter observation (tactile DOM research) | I-9; extends S3-06 | yes | 1 day | proposed |
| X-14 | Count changes as fold-history bookkeeping (textile inspection) | I-17 | yes | 1 day | proposed |
| X-15 | Constrain, then sense (web handling; composites; industrial folders) | I-10 | yes (own sim) | 3–5 days | proposed |
| X-16 | Material class as a prior; bending as negative control (textile mechanics) | I-13 | yes (own sim) | 3–5 days | proposed (disproof control) |
| X-17 | Online parametric bias (adaptive control) | I-16 | yes | 2–3 days | proposed |
| X-18 | Sewing patterns as landmarks (garment CAD) | I-12 | yes | 3–5 days | proposed |
| X-19 | Beer–Lambert transmission through real plies (textile inspection) | I-17 precondition; N11 follow-up | no (cheap) | 1 day | conditional on X-14 |
| X-20 | Layer count beyond 2 at a contact, two sensor classes (tactile sensing) | I-9; B2 classification | no (cheap) | 3–5 days | proposed (disproof of "fundamental") |
| X-21 | Temporary stiffening as an evaluation control (garment manufacturing) | I-15 | no (cheap + cameras) | 1 week | proposed |
| X-22 | EM accuracy near metal and through folds (surgical navigation) | I-11 part 1 | no (price not found) | 1–2 weeks | proposed (disproof test) |
| X-23 | EM drape compatibility, real hidden ground truth, simulator validation (surgical navigation) | I-11 part 2; S5-02, S5-03 | no | weeks | proposed |
| X-24 | Force-signature anomaly detection for multi-ply grasps (industrial assembly) | I-19 | no (robot) | 1–2 weeks | proposed (disproof test) |
| X-25 | Gate on vs off, and VLA + estimator critic (aerospace RTA; 2026 competition practice) | I-18; real counterpart of S6-03 | no (robot) | weeks | proposed |

### 1.5 Coverage of the transfers and hypotheses

Every hypothesis I-1 to I-19 has an experiment: I-1 and I-14 → X-05; I-2 → X-06; I-3 → X-07; I-4 → X-09; I-5 → X-11; I-6 → X-08; I-7 → X-10; I-8 → X-12; I-9 → X-13; I-10 → X-15; I-11 → X-22, X-23; I-12 → X-18; I-13 → X-16; I-15 → X-21; I-16 → X-17; I-17 → X-14 (and X-19); I-18 → X-25; I-19 → X-24. Of TTA's fifteen transfers, T1 (X-02, X-11, X-22, X-23), T2 (X-01, X-04, X-06, X-07, X-08), T3 (X-09), T4 (X-06, X-25), T5 (X-12, X-24), T7 (X-13, X-20), T9 (X-01, X-07, X-15, X-21), T10 (X-15), T11 (X-05 C), T12 (X-18), T13 (X-05, X-25), T14 (the UMI-type rig in X-20 and X-23) and T15 (X-03, X-14, X-19) are tested here. Two are not pre-registered in this document: **T6** (learned observation trust, a transfer within machine learning rather than from another field; TTA gives its 1–2-week validation plan) and **T8** (single-ply grippers, which need gripper hardware and a 3–6-week bench that TTA sketches; no published price exists for any candidate gripper). Three experiments test borrowings that TTA does not list: X-10 (optimal feedback control), X-16 (textile material priors) and X-17 (adaptive-control parametric bias). One TTA point changes the reading of X-04: radiotherapy's "correlation decays with distance" is already partly implemented as the `hetero` (F4) switch in `enkf.py`, which uses distance to visible cloth; X-04 is therefore a precondition test and a check of whether distance to the **gripper** should replace or join it, not a new idea.

---

## 2. Three completed experiments corrected the borrowed ideas

### X-01 (N12) — How often would a reveal or reset be needed? COMPLETE

| Field | Content |
|---|---|
| Research question | How many reveal actions per minute would keep buried-cloth error within a budget? |
| Transfer | Industrial laundry "reset" (hang, regrasp the lowest point, lay flat) and radiotherapy's intermittent re-measurement of a surrogate-driven motion model; transfer items "reveal / verify scheduling" (TTA T2) and "hang-and-regrasp reset" (TTA T9) |
| Hypothesis | A few reveals per minute suffice at a few centimetres of tolerance |
| Variables | Independent: budget e* ∈ {0.25, 0.5, 1, 2} spacings. Dependent: reveals per minute (median, p90), share of episodes needing none |
| Setup | `studies/nd_reveal_rate.py`; dev + test_all (278 episodes); measured law: hidden excess error ≈ 0.14 × net distance carried while hidden; reveal when p90 of that over hidden tracked particles exceeds e*; 10 fps ASSUMED (divide rates by 1.67 at 6 fps) |
| Prediction (written before running) | 1–3 per minute at 1 spacing; > 10 per minute at 0.25 spacing |
| Result (MEASURED) | 0.25 spacing: **159 / 167** per minute (VR start / VR-mid medians). 1 spacing (~4 cm): **29 / 29** per minute, no episode free of reveals except 8% on VR-mid. 2 spacings (~8 cm): median **0**; **80% / 90%** of episodes need none |
| Verdict | The 0.25-spacing prediction held; the 1-spacing prediction was **wrong** by an order of magnitude, because a fold stroke carries buried flaps ~7+ spacings within ~2 s |
| What it says about the source fields | Laundry resets and radiotherapy re-imaging work because they happen at moments when the hidden state is quasi-static (between items, between beam deliveries). Cloth folding has no such moment inside a stroke, so the transfer survives only as a **between-stroke** check |
| Cost | GPU hours; no hardware |

### X-02 (N10) — Through-cloth beacons in the full filter. COMPLETE, GO RULE FAILED

| Field | Content |
|---|---|
| Research question | How many always-observed garment points does the 48-member EnKF need to materially cut buried error? |
| Transfer | Surgical electromagnetic tracking (NDI Aurora class, ~1 mm through non-metallic material) or magnet localisation with K coils sewn into the garment; transfer item "EM-coil test-kit garment" (TTA T1) |
| Hypothesis | Localised covariance spreads each point's information into buried neighbours enough for a collective gain |
| Variables | Independent: K ∈ {0, 4, 8, 16}, placed by farthest-point sampling over particles visible at the protocol start, observed with ordinary observation noise. Dependent: HE on both protocols |
| Setup | `studies/nd_beacons.py`; full 48-member EnKF, simulated-tracker reference, dev 70 |
| Prediction (written before running) | K = 4: −5 to −12%; K = 8: −10 to −25%; K = 16: −20 to −40% |
| Pass rule (frozen) | K = 8 ≥ 15% better on both protocols |
| Result (MEASURED) | Reference VR-mid 0.670, VR start 0.589. K = 4: **0.629 (−6.1%, better on 70%, p = 4e-5)** / **0.579 (−1.7%, 66%, p = 0.018)**. K = 8: **0.588 (−12.2%, 93%, p = 9e-12)** / **0.543 (−7.8%, 94%, p = 2e-12)**. K = 16: **0.534 (−20.3%, 94%, p = 6e-13)** / **0.499 (−15.2%, 100%, p = 4e-13)**. cov95 not recorded |
| Verdict | **Failed** (−12.2% / −7.8%). Predictions held on VR-mid; on VR start K = 4 and K = 16 fell below the predicted range. Gain is close to linear: **−1.33% per beacon on VR-mid, −0.93% on VR start** through the origin (DERIVED, `nd_feas_calc.py` §5) |
| What it says about the source field | Surgical EM works because each coil sits on the object of interest (the catheter tip); there is no claim that a coil informs tissue centimetres away. The filter behaves the same way: each point corrects its own neighbourhood and nothing "unlocks" buried motion collectively. EM is a ground-truth instrument, not a cheap deployment sensor |
| Cost | GPU hours; no hardware |

### X-03 (N11) — A perfect backlit layer-count image as a location constraint. COMPLETE, GO RULE FAILED

| Field | Content |
|---|---|
| Research question | Does knowing how many layers lie at every pixel constrain where buried points are? |
| Transfer | Transmitted-light inspection in textile web manufacturing and light tables (transmission ≈ T^n through n plies); transfer item "transillumination" (TTA T15) |
| Hypothesis | Many hidden estimates sit in single-layer regions, where they cannot be; moving them to the nearest multi-layer location helps |
| Variables | Independent: projection on / off. Dependent: share of hidden estimates in impossible single-layer regions; mean and median hidden error |
| Setup | `studies/nd_layercount.py`; count from ground truth (distinct sheets within 0.8 spacings in xy); estimator: whole-garment-state rollout with perfect visible observations; dev 70 |
| Prediction (written before running) | 15–30% of hidden estimates violate; error −3 to −8% |
| Pass rule (frozen) | ≥ 5% better |
| Result (MEASURED) | Violations **7.9% (VR-mid) / 10.1% (VR start)**; mean error **0.817 → 0.842 (+3.0%)** and **0.841 → 0.892 (+6.0%)**; medians 0.613 → 0.654 and 0.642 → 0.709 |
| Verdict | Both predictions wrong; **failed** |
| What it says about the source field | Web inspection measures a sheet whose position is already known (it runs on rollers); the count answers "is the thickness right here". Folded cloth's error is **where in the stack** a point has slid, which a count does not show. The transfer survives only as fold-history bookkeeping (X-14) |
| Cost | GPU hours; no hardware |

---

## 3. Hours on existing data: tests of the source fields' preconditions and of cheap borrowings

### X-04 — Does buried cloth obey the radiotherapy surrogate assumption? (disproof test)

| Field | Content |
|---|---|
| Research question | Is the motion of buried cloth linearly predictable from its "surrogate" (the gripper and the visible cloth), and does that predictability decay with distance from the surrogate, as tumour–skin correlation does? |
| Transfer | Radiotherapy surrogate-driven motion models: hidden x = f(surrogate) + ε, fitted on data where x was measured; 80% of tracking models near-linear with errors < 2.2 mm; fiducial–tumour correlation "deteriorates with increasing distance" ([Acta Oncologica](https://medicaljournalssweden.se/actaoncologica/article/download/24459/28693/74963); [PMC2953601](https://pmc.ncbi.nlm.nih.gov/articles/PMC2953601)); transfer item "radiotherapy surrogate-driven motion model" (TTA T2, its compatibility check) |
| Hypothesis | Near the held point buried displacement is well explained by gripper motion (R² high); the explained share falls with along-cloth distance from the held particle |
| Independent variables | Along-cloth (geodesic) distance bin from the held particle: 0–2, 2–4, 4–8, > 8 spacings; predictor set: (a) held-gripper displacement only, (b) plus the top 5 principal components of visible-particle displacement |
| Dependent variables | Out-of-sample R² of buried displacement per stroke (in-plane and vertical separately); residual ÷ displacement; comparison with the filter's own hidden error on the same particle-frames |
| Data | VR-Folding ground truth only (no filter run): fit on dev 70, evaluate on test_all 208; strokes from gripper close / release |
| Baselines | Zero-motion (hold-last); the filter's hidden error (current best configuration, cached runs) |
| Metrics | R², residual ratio; HE of the linear surrogate model vs the filter on the same frames |
| Prediction | R² ≥ 0.7 in the 0–2 spacing bin and ≤ 0.3 beyond 8 spacings; residual ratio near the measured 0.14 overall (PREDICTION) |
| Pass rule (frozen) | "Distance decay transfers" if R² (predictor set b) falls by ≥ 0.3 from the nearest to the farthest bin **and** is ≥ 0.5 in the nearest bin → adopt gripper-distance-dependent process noise (a variant of the existing F4 switch, which uses distance to visible cloth) and test it as a filter configuration. Separately: if the linear surrogate model's HE on buried frames is **within 3%** of the filter's, record that the learned motion model adds nothing for buried cloth beyond a linear carry model |
| If it fails | R² high at all distances: buried cloth moves as a rigid carried flap, radiotherapy's linear correspondence works, and the remaining hidden error comes from timing or tracking, not from unpredictability. R² low even next to the gripper: the surrogate precondition fails entirely; only radiotherapy's **architecture** (re-measure, refit, margins) transfers, as the spine states. Either way, the result fixes which part of the medical success is portable |
| Effort / cost | Hours; no hardware |

### X-05 — Multi-rate estimation: predict-only steps and a GPU analysis

| Field | Content |
|---|---|
| Research question | Can the filter predict at 30 Hz and correct at 5–10 Hz without losing accuracy, and can its analysis move to the GPU without changing results? |
| Transfer | Multi-rate estimation and action chunking from autonomous driving and VLA deployment (~10 Hz inference sustaining ~30 FPS execution, PUBLISHED, [NVIDIA GR00T](https://developer.nvidia.com/isaac/gr00t/llm-info.md)); transfer item "multi-rate execution on a recorded bus" (TTA T13) |
| Hypothesis | I-1: skipping analysis on every second frame costs ≤ 3% HE; the float32 GPU analysis reproduces float64 CPU results. I-14 (part C): the analysis written as one linearised factor-graph step (Theseus, PyTorch; SLAM practice, TTA T11) reproduces the EnKF and accepts a new factor as a plug-in |
| Independent variables | (A) analysis every 1st / 2nd / 3rd frame, predict-only between. (B) analysis backend: CPU float64 (today) / GPU float32 / GPU float64. (C) factor-graph backend with the existing observation factor, then with the non-crossing factor (`POTENTIAL_SOLUTIONS.md` D3a) added as a plug-in |
| Dependent variables | HE (VR-mid, VR start), visible error, cov95; in-pipeline ms per forecast step, per analysis, per frame (end-to-end profile) |
| Data | Dev 70, real tracker; then test_all for the chosen setting |
| Baselines | Current filter, analysis every frame, CPU float64 |
| Metrics | HE, cov95, throughput (ms per frame) |
| Already known | Microbenchmark: forecast **5.9–10.5 ms** per 48-member step; CPU analysis **23–129 ms**; GPU float32 analysis **2.7–7.4 ms**, 16× faster at m = 675 (MEASURED, `ENGINEERING_FEASIBILITY.md` §1). The forecast half of I-1's pass rule holds in isolation; the in-pipeline cost (with CPU↔GPU copies, physics referee and Python) is not measured |
| Prediction | Every-2nd-frame: HE +0 to +2%, visible error +10 to +30%; GPU float32 HE within ±0.5% of CPU float64; in-pipeline forecast 8–20 ms (PREDICTION) |
| Pass rule (frozen) | (A) Every-2nd-frame HE ≤ 3% worse on both protocols **and** in-pipeline forecast ≤ 33 ms. (B) GPU float32 HE and cov95 within ±1% of CPU float64 on dev → adopt as default. Fail (A) → update every frame and accept 3.6–11.4 Hz; fail (B) → GPU float64 (12.5 ms at m = 675). (C) medians within ±1% of the EnKF, update time ≤ 1.5× the chosen (B) backend, and the new factor added without editing the filter core (I-14's rule) → adopt the factor interface for the SDK's sensor plug-ins |
| If it fails | A visible-error blow-up without a hidden-error change confirms L1 (updates carry little buried information) but means 30 Hz control from predictions alone is unsafe at the grasp point; the chunking principle transfers to policies, not to estimators of contact-driven deformation |
| Effort / cost | 2 configurations × 2 protocols (≈ 0.9 h dev) for A; 2 backends (≈ 0.9 h) for B; profiling a few hours; C is 1–2 weeks of implementation (ASSUMED, as TTA T11); no hardware |

### X-06 — Is the filter's spread a valid runtime-assurance monitor?

| Field | Content |
|---|---|
| Research question | (A) Does the hidden-region spread at a stroke end flag large true buried errors better than a cheap kinematic rule? (B) Is the spread calibrated where it would trigger, which runtime assurance requires? |
| Transfer | Aerospace Simplex / runtime assurance: switch to a verified fallback near the edge of the recoverable set ([Hobbs et al.](https://coogan.ece.gatech.edu/papers/pdf/hobbs2022csm.pdf)); requires fresh state with bounded, known uncertainty ([arXiv 2610.21171](https://arxiv.org/pdf/2610.21171)); transfer items "Simplex / CBF supervisor" (TTA T4) and "reveal / verify scheduling" (TTA T2) |
| Hypothesis | I-2: spread at stroke ends ranks stroke ends by true error with AUROC ≥ 0.75, beating 0.14 × gripper net displacement |
| Independent variables | Trigger score: p90 hidden spread (run-time); kinematic proxy 0.14 × gripper net displacement in the stroke (run-time); oracle 0.14 × true carried displacement (N12) |
| Dependent variables | (A) AUROC for stroke ends whose true p90 hidden error > 2 spacings (~8 cm). (B) cov95 of hidden particles at stroke ends, by spread decile (a reliability diagram) |
| Data | Cached filter runs (current best, real tracker); dev 70 to set thresholds, test_all to confirm |
| Baselines | Kinematic proxy; oracle |
| Metrics | Failure-detection AUROC, cov95 (conditional), intervention rate implied at a fixed recall |
| Prediction | AUROC 0.65–0.80 for spread and 0.65–0.75 for the proxy; cov95 at stroke ends 0.80–0.92, worst in the top spread decile (PREDICTION) |
| Pass rule (frozen) | (A) AUROC ≥ 0.75 on both protocols **and** ≥ 0.05 above the proxy. (B) "Monitor precondition met" if cov95 ≥ 0.90 in every spread decile at stroke ends. Pass A, fail B → use spread as a ranking trigger but label the A2 supervisor "uncalibrated" in the SDK. Fail A → use the kinematic proxy and drop spread from the trigger |
| If it fails | Simplex needs the monitored quantity to measure distance to the safe-set boundary. If spread ranks no better than carried distance, the filter's uncertainty is a function of how far cloth travelled, not of what it knows, and the aerospace pattern reduces to a laundry-style fixed rule. That is the transfer's disproof |
| Effort / cost | Hours on cached runs; no hardware. Overlaps `EXPERIMENTAL_ROADMAP.md` S2-03 (overall cov95), which it conditions on spread and stroke ends |

### X-07 — Spread-triggered reveals between strokes

| Field | Content |
|---|---|
| Research question | Can a run-time trigger keep stroke-end buried error near an ~8 cm tolerance with far fewer reveals than revealing after every stroke? |
| Transfer | Industrial reset (THOR, Spider, VELUM) and STAR's re-image after every stitch with re-plan when tissue moved > 3 mm ([arXiv 2107.01288](https://arxiv.org/pdf/2107.01288)); transfer item "hang-and-regrasp reset" (TTA T9) |
| Hypothesis | I-3 |
| Independent variables | Policy: never / every stroke / X-06 trigger (threshold frozen on dev) / oracle N12 rule |
| Dependent variables | p90 stroke-end buried error; reveals per garment; HE |
| Data | Filter reruns with a reveal hook at stroke ends (hidden particles reset to truth, spread reset to observation noise); dev for thresholds, test_all to confirm |
| Baselines | Never; every stroke; oracle |
| Metrics | p90 stroke-end buried error, intervention rate (reveals per garment), HE; throughput impact via `ENGINEERING_FEASIBILITY.md` §4.2 (1–3 reveals of 5–10 s per garment turn 30–40 FPH into 24–38 FPH, DERIVED with ASSUMED reveal times) |
| Prediction | Triggered policy uses 30–60% of the every-stroke reveals and is within 5–15% of its p90 error (PREDICTION) |
| Pass rule (frozen) | On test_all, both protocols: triggered p90 stroke-end error within 10% of every-stroke while using ≤ 50% of its reveals |
| If it fails | Idealised reveals are an upper bound; failing even here means the trigger is the weak part (X-06), not the reveal. Industrial resets work on a schedule, not a trigger; failure says cloth folding should copy the schedule |
| Effort / cost | 4 policies × 2 protocols (≈ 1.8 h dev, ≈ 5.3 h test); no hardware. Feeds `EXPERIMENTAL_ROADMAP.md` S3-07 and S6-03 |

### X-08 — Plan with a margin over the uncertainty

| Field | Content |
|---|---|
| Research question | Does choosing a nearby grasp candidate with the smallest spread reduce realised grasp-target error? |
| Transfer | Radiotherapy planning target volumes (plan a margin around an uncertain target) (`medical_scientific_emerging` Q1); transfer item "uncertainty-margin planning" (TTA T2, margins) |
| Hypothesis | I-6 |
| Independent variables | Grasp choice: intended particle / minimum-spread particle within 1 spacing |
| Dependent variables | NGE (hidden-only and all); Spearman ρ between predicted 90% radius and realised error |
| Data | Test-set grasp events (VR-Folding `grip_vertex_id`), cached runs |
| Baselines | Intended particle; random particle within 1 spacing (to separate "moving" from "choosing") |
| Metrics | NGE (today: test medians 0.62 / 0.65 spacings, MEASURED, MASTER §16), ρ |
| Prediction | ρ 0.2–0.4; NGE cut 5–15% (PREDICTION; likely fail, because the hidden error is shared across members) |
| Pass rule (frozen) | ρ ≥ 0.4 **and** minimum-spread choice cuts median NGE by ≥ 15% vs intended **and** by ≥ 5 points more than the random-candidate baseline |
| If it fails | Radiotherapy margins assume per-voxel uncertainty that tracks per-voxel error. A low ρ says the ensemble's error is shared by all members (MASTER §0), so spread cannot rank points; margins must then come from distance carried, not from the filter |
| Effort / cost | Hours; no hardware. Uses `EXPERIMENTAL_ROADMAP.md` S2-02 task metrics |

### X-09 — Log each layer before it is covered (tests "covered plies stay put")

| Field | Content |
|---|---|
| Research question | For buried regions away from the grippers, does freezing the estimate at the moment of covering beat the learned forecast? |
| Transfer | Composites automated fibre placement: profile each course before the next covers it (92% of tow ends identified, search summary, [Electroimpact](https://ei.electroimpact.com/WhitePapers/2015-01-2608.pdf)); works because covered plies are pinned by tack and vacuum; transfer item "log-at-covering prior" (TTA T3) |
| Hypothesis | I-4 |
| Independent variables | Selector distance d ∈ {2, 4} spacings from any closed gripper (chosen on half of dev); frozen vs forecast |
| Dependent variables | HE; HE stratified by true net displacement while hidden (< 0.5 vs ≥ 0.5 spacing); RGBench reappearance accuracy |
| Data | Dev, test_all; RGBench reappearance (no hidden truth) |
| Baselines | Current filter; hold-last |
| Metrics | HE, cov95, reappearance error |
| Prediction | HE −1 to −4% on VR-mid; larger gain on RGBench still-cloth drop-outs (PREDICTION) |
| Pass rule (frozen) | ≥ 3% better HE on both protocols on test_all (paired p < 0.01), with the gain present in the run-time-selected set, not only in the oracle "did not move" stratum |
| If it fails | The composites practice works because the process guarantees covered plies do not move. If freezing loses, covered cloth in folding moves enough that the guarantee is absent; the practice then needs pinning first (X-15), as industry does |
| Effort / cost | 2 configurations × 2 protocols (≈ 0.9 h dev); no hardware |

### X-10 — Are task quantities better observed than buried cloth in general? (disproof test)

| Field | Content |
|---|---|
| Research question | Do the outputs a folding task needs (corners, fold-line ends, next grasp target) carry much more camera information than generic hidden directions? |
| Transfer | Optimal feedback control's minimal intervention principle (correct only task-relevant deviations) ([Todorov & Jordan 2002](https://pubmed.ncbi.nlm.nih.gov/12404008/)); transfer item "task-relevant observability" (not among TTA's fifteen) |
| Hypothesis | I-7 |
| Independent variables | Projection: task-output Jacobians vs generic hidden directions |
| Dependent variables | Information ratio (Gramian-projected information relative to direct observation) |
| Data | Existing Gramian code (`studies/nd_math_gramian.py`) on the 208 test windows |
| Baselines | Generic hidden directions (98% get < 1%, MEASURED) |
| Metrics | Median information ratio, task vs generic |
| Prediction | Ratio 1–3× (PREDICTION; own N4 found corner error equal to interior error, 0.72 vs 0.71) |
| Pass rule (frozen) | Task-output median ratio ≥ 10× generic → re-scope the SDK product to task outputs |
| If it fails | OFC's principle holds for a controller that can ignore task-irrelevant variance; it does not make task-relevant variance observable. Failure says the task outputs share the unobservability, so only reveals, fixtures and measurement help |
| Effort / cost | Hours (≈ 3.2 s per full window estimated, `MATHEMATICAL_ANALYSIS.md` §11); no hardware |

### X-11 — Coil count, placement and noise class

| Field | Content |
|---|---|
| Research question | Does placing coils on cloth that gets carried, or giving them EM-class noise, beat adding coils; and does the linear count law hold to 32 coils? |
| Transfer | Surgical EM tracking (0.70–1.10 mm RMS); radiotherapy "correlation decays with distance from the fiducial"; transfer item "EM-coil test-kit garment" (TTA T1) |
| Hypothesis | I-5, and the linear law from X-02 |
| Independent variables | At K = 8: placement (farthest-point vs most-carried in training episodes); observation noise (ordinary ≈ 4–8 mm vs 1–2 mm). Plus K = 32 farthest-point (capped at the episode's tracked-node count) |
| Dependent variables | HE both protocols; cov95 (recorded this time) |
| Data | Dev 70, simulated-tracker reference as in X-02 |
| Baselines | X-02 rows (K = 8: 0.588 / 0.543). Note: `INNOVATION_OPPORTUNITIES.md` I-5's follow-up rule ("placement beats count by ≥ 5 points, **or** K = 16 reaches ≥ 20% on VR-mid") is already met by its second clause on VR-mid (−20.3%, MEASURED) but not on VR start (−15.2%); this experiment replaces that rule with the two-protocol rule below |
| Metrics | HE, cov95 |
| Prediction | Placement-aware K = 8: −15 to −20% on VR-mid; low noise adds ≤ 2 points; K = 32: −35 to −45% on VR-mid, near the linear extrapolation of −39 to −43% (PREDICTION; extrapolation from `ENGINEERING_FEASIBILITY.md` §2.3) |
| Pass rule (frozen) | Placement-aware K = 8 beats farthest-point K = 8 by ≥ 5 points on VR-mid → coil placement is designed, not uniform. K = 32 within ±5 points of the linear extrapolation on both protocols → the linear law is accepted for budgeting coils. Neither → coils are budgeted as ground truth only (as now) |
| If it fails | A flat placement effect says the filter's localisation, not where information enters, limits the gain; radiotherapy's distance decay is then a property of the filter's covariance, not of cloth |
| Effort / cost | 4 configurations × 2 protocols (≈ 1.8 h dev); no hardware |

### X-12 — Surprise chart for grasp-state and tracker failures

| Field | Content |
|---|---|
| Research question | Does a CUSUM / EWMA chart on normalised innovation squared detect grasp-state mismatches and tracker identity failures fast and with few false alarms? |
| Transfer | Efference copy / forward-model surprise ([Blakemore, Wolpert & Frith 1998](https://link.springer.com/article/10.1038/2870)); statistical process control; DLR skill monitoring detecting anomalies "after 300 ms" ([arXiv 2505.04565](https://arxiv.org/pdf/2505.04565)); transfer item "innovation (NIS) monitor + behaviour-tree recovery" (TTA T5) |
| Hypothesis | I-8 |
| Independent variables | Injected failure type: false "gripper holds region R" / false "released"; tracker identity bursts (true identities known in rendered video); chart type and window |
| Dependent variables | AUROC, detection delay (frames), false alarms per 10 clean episodes |
| Data | VR-Folding with TAPNext++ on rendered video; injection plumbing new |
| Baselines | Sceptical-gate rejection count as a naive detector |
| Metrics | Failure-detection AUROC, delay, false-alarm rate |
| Prediction | Grasp-state mismatch AUROC 0.85–0.95 within 3–8 frames; tracker bursts 0.6–0.8; 0.5–2 false alarms per 10 clean episodes (PREDICTION) |
| Pass rule (frozen) | Grasp mismatch AUROC ≥ 0.9 within ≤ 5 frames at ≤ 1 false alarm per 10 clean episodes; tracker bursts AUROC ≥ 0.8 |
| If it fails | The efference-copy principle needs the sensory consequence of the error to be observable. Failure on grasp-state mismatch says those mismatches mostly affect buried cloth, whose innovations are near zero (Gramian); the principle then needs a touch channel (X-13, X-20), as the hand has |
| Effort / cost | 1–2 days (plumbing) + ≈ 1 h runs; no hardware |

### X-13 — Tactile layer count as a filter observation, for count and order

| Field | Content |
|---|---|
| Research question | Fed into the filter as a discrete observation with the published confusion matrix, does a fingertip layer count fix the ensemble's belief about layer count and order at the grasp, and lower nearby error? |
| Transfer | Tactile layer singulation (ReSkin: 1.000 / 0.999 / 0.866 / 0.478 for 0–3 layers, [arXiv 2207.11196](https://arxiv.org/html/2207.11196)); inverse-variance cue combination ([Ernst & Banks 2002](https://www.cns.nyu.edu/~david/courses/perceptionGrad/Readings/ErnstBanks-Nature2002.pdf)); transfer item "tactile layer-count fingertip" (TTA T7) |
| Hypothesis | I-9 (S3-06 tests layer-count accuracy alone; this adds order and nearby HE) |
| Independent variables | Tactile channel off / on (ReSkin matrix) / on (perfect); fold history used for order: no / yes |
| Dependent variables | Share of members with the true count at the grasp; LCA; LOA within 2 spacings of the grasp; HE within 2 spacings |
| Data | VR-Folding grasp onsets (true count within 0.8 spacings); dev then test |
| Baselines | Filter without touch |
| Metrics | LCA, LOA, local HE |
| Prediction | True-count share +30 to +50 points; LOA near grasp +5 to +15 points; local HE −1 to −4% (PREDICTION) |
| Pass rule (frozen) | True-count share +30 points **and** local HE −5% on both protocols. Count passes but HE fails → keep touch for gating and recovery only, not estimation |
| If it fails | Touch measures what is between the fingers; N11 showed the error is in-plane drift within the stack, which a count does not address. Failure confirms that the transfer is a grasp-verification tool (as in its source), not a state-estimation sensor |
| Effort / cost | ≈ 1 day + runs; no hardware |

### X-14 — Layer-count changes as fold-history bookkeeping

| Field | Content |
|---|---|
| Research question | Do changes in a per-pixel count map at fold events reconstruct layer order where tracking drops out? |
| Transfer | Transmitted-light web inspection ([US6259526](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6259526)) used as a fold-event recorder; fold history makes simple-fold order unique (MASTER §0); transfer item "transillumination" (TTA T15) |
| Hypothesis | I-17 |
| Independent variables | Count source: perfect (ground truth, as N11) / perfect with dropout noise; order reconstruction on / off |
| Dependent variables | Fold-event detection rate; LOA at fold-completed states |
| Data | Dev 70; ground-truth counts as in N11 |
| Baselines | Filter alone |
| Metrics | LOA, event detection rate |
| Prediction | Event detection 85–95%; LOA errors −20 to −40% (PREDICTION) |
| Pass rule (frozen) | LOA errors −50% with event detection ≥ 90% → run X-19 (real transmission physics). Otherwise close the transillumination line |
| If it fails | The industrial principle "record the state change at each step" needs each step to be separable; overlapping or simultaneous fold events in garments break it |
| Effort / cost | ≈ 1 day; no hardware |

---

## 4. Days in the own simulator or on existing data

### X-15 — Constrain, then sense: pinned, board and taut folds

| Field | Content |
|---|---|
| Research question | (Pre-check, TTA T10) What share of hidden excess error sits on particles geodesically between two closed grippers during two-handed strokes in VR-Folding? (Main) Do folds that pin the lower layer, fold against a board edge, or carry the flap taut cut buried drift at the same fold outcome? |
| Transfer | Web handling ("constrain the material into a low-dimensional state, then measure the quantity that governs failure"); composites (covered plies pinned); industrial folders (fold geometry set by mechanism) (`control_automation_fieldrobotics` Q1, Q8; `hardware_mechanisms` Block 15); transfer item "constrain-and-pin folding" (TTA T10, T9) |
| Hypothesis | I-10 |
| Independent variables | Fold variant: free carry / pinned lower layer / board edge / taut two-gripper carry; matched scripted sequence, one garment |
| Dependent variables | Hidden excess error, buried net displacement, final silhouette overlap |
| Data | Own GPU PBD simulator (`perception/filters/pbd.py`) with the filter |
| Baselines | Free carry |
| Metrics | HE-equivalent in the simulator; silhouette overlap |
| Prediction | Pinned −20 to −50%; board −10 to −30%; taut −10 to −40% (PREDICTION) |
| Pass rule (frozen) | Pre-check: ≥ 25% of hidden excess error inside two-handed spans on both protocols, else drop the taut-carry variant as a buried-cloth lever (TTA T10's rule). Main: pinned or board variant cuts hidden excess error ≥ 30% with silhouette overlap within 5% → A5 presets; result is a simulator statement until confirmed on real cloth (X-23) |
| If it fails | Constraint helps web lines because tension makes the sheet's state one scalar per span. If pinning does not shrink drift, garment folds have degrees of freedom (sleeves, flaps) that a single constraint does not remove; the industrial principle then needs full fixtures, not a pin |
| Effort / cost | Pre-check hours on dev ground truth and cached runs; main 3–5 days (scripting folds); no hardware |

### X-16 — Material class as a prior, with bending as a negative control (disproof control)

| Field | Content |
|---|---|
| Research question | Does cloth-on-cloth friction class or knit/woven stretch change buried drift enough to be a preset, while bending does not? |
| Transfer | Textile mechanics (KES, ASTM D1388; friction µs ≈ 0.36–0.55 knit-on-smooth vs simulator 1.0, MASTER §16); transfer item "knit/woven flag + friction-class prior" (not among TTA's fifteen) |
| Hypothesis | I-13; negative control: bending length 0.8–1.7 cm is below the 3.6–5.0 cm template spacing (DERIVED, `textile_garment_industry` Q1), so bending should not matter |
| Independent variables | Friction 0.36 / 0.55 / 1.0; stretch stiffness woven-like / knit-like; bending stiffness ×0.5 / ×1 / ×2 (control) |
| Dependent variables | Carried-distance error coefficient (today 0.14); covering-layer transfer score |
| Data | Own GPU PBD simulator, scripted folds, filter |
| Baselines | Default parameters |
| Metrics | Coefficient, transfer score, HE-equivalent |
| Prediction | Friction changes the coefficient by 15–40%; bending by < 10% (PREDICTION) |
| Pass rule (frozen) | ≥ 25% change between friction 0.36 and 1.0 → add friction class to presets. Bending control: if bending changes the coefficient by ≥ 25%, the sub-grid derivation is **disproved** and bending enters the presets too |
| If it fails | No friction effect says buried drift is set by the carry, not by inter-layer sliding; textile material knowledge then contributes identity and template choice only |
| Effort / cost | 3–5 days; PBD parameters are not physical values (ASSUMED general PBD property), so results guide A3 measurements rather than settle them; no hardware |

### X-17 — Online parametric bias for the real-garment gap

| Field | Content |
|---|---|
| Research question | Does a per-garment latent in ParticleFormer, adapted online from visible innovations, narrow the gap on real non-T-shirt garments? |
| Transfer | Online parametric bias (adaptive control) ([arXiv 2409.15635](https://arxiv.org/pdf/2409.15635)); transfer item "online parameter adaptation" (not among TTA's fifteen) |
| Hypothesis | I-16 |
| Independent variables | Latent off / on (EnKF state augmentation) |
| Dependent variables | Plain-metric win rate vs hold-last on RGBench reappearance; HE on VR-mid (no-regression check) |
| Data | Training on VR-Folding T-shirts + Tops; evaluation on RGBench |
| Baselines | Current model (41% of 34 real folds won vs hold-last, MEASURED) |
| Metrics | Win rate, HE, cov95 |
| Prediction | Win rate 45–55% (PREDICTION; likely below the bar) |
| Pass rule (frozen) | Win rate ≥ 55% with VR-mid HE within +1% |
| If it fails | Parametric bias adapts a model to a physical parameter it saw varied in training; failure says the real-garment gap is a scoring and drop-out effect or out-of-span physics, not a missing latent |
| Effort / cost | Training ~2–4 h per model (MEASURED, `EXPERIMENTAL_ROADMAP.md` §0.3) + runs; 2–3 days; no hardware |

### X-18 — Sewing-pattern landmarks for re-identification

| Field | Content |
|---|---|
| Research question | Do seams and hems taken from a garment's pattern raise re-identification of points that moved while hidden? |
| Transfer | Garment CAD and pattern data (GarmentCodeData, 115,000 patterns, [arXiv 2405.17609](https://arxiv.org/abs/2405.17609v3)); seams raised correct-region correspondence 42.2% → 73.3% ([arXiv 2509.03889](https://arxiv.org/html/2509.03889v1)); transfer item "pattern-aware template" (TTA T12) |
| Hypothesis | I-12 |
| Independent variables | Seam / hem landmark up-weighting off / on |
| Dependent variables | Moved-point re-ID on rendered folding; RGBench reappearance accuracy |
| Data | Rendered VR-Folding subset with seam texture; RGBench templates annotated |
| Baselines | TAPNext++ with the sceptical gate |
| Metrics | Re-ID, HE |
| Prediction | +3 to +10 points re-ID (PREDICTION) |
| Pass rule (frozen) | +10 points on rendered folding without lowering RGBench reappearance accuracy |
| If it fails | Seams help correspondence on hanging shirts where they are visible; in folding, the seams that matter are often buried, and only 19% of hidden particle-frames ever reappear (MEASURED) |
| Effort / cost | 3–5 days (annotation, rendering); no hardware |

---

## 5. Cheap hardware: physics checks before money is committed

### X-19 — Does light really count plies in real garments? (conditional on X-14; disproof test for dark fabrics)

| Field | Content |
|---|---|
| Research question | Does transmitted intensity fall as T^n through 1–4 real plies, and how many plies can be counted for light, medium and dark fabrics? |
| Transfer | Beer–Lambert-like transmission in textile inspection; transfer item "transillumination" (TTA T15) |
| Hypothesis | Log-intensity is linear in ply count to ≥ 3 plies for light and medium fabrics; dark fabrics saturate at 1–2 plies (by analogy to NIR absorption in very dark textiles, [arXiv 2505.03575](https://arxiv.org/html/2505.03575v1)) |
| Independent variables | Fabric (light cotton, medium knit, dark denim or black cotton); ply count 1–4; exposure (HDR bracket) |
| Dependent variables | R² of log-intensity vs n; maximum countable plies; edge blur width at a buried fold edge |
| Setup | LED light panel + diffuser under a translucent top; any camera with manual exposure (a phone camera may suffice, ASSUMED, not verified) |
| Baselines | Flat single ply (calibration) |
| Metrics | R², countable plies, edge blur (mm) |
| Prediction | Light fabrics countable to 3–4 plies; dark ≤ 1–2 (PREDICTION) |
| Pass rule (frozen) | R² ≥ 0.95 to ≥ 3 plies on light and medium fabrics → a light table is admissible as an optional A3 instrument for order bookkeeping |
| If it fails | Web inspection works on one known material at a time under controlled light; garments mix fabrics and scatter light. Failure closes the transillumination line for the bench |
| Effort / cost | 1 day; panel, diffuser and camera prices **not looked up / not found** |

### X-20 — Is "three or more layers at a grasp" fundamental? (disproof test)

| Field | Content |
|---|---|
| Research question | Can any available tactile sensor count 3–4 layers at a pinch, or is the 0.478 accuracy at 3 layers a property of the problem? |
| Transfer | Tactile sensing (magnetic skin vs visuotactile); transfer item "tactile layer-count fingertip" (TTA T7); tests the spine's "fundamental" label against `SYSTEM_BOTTLENECKS.md`'s "mixed" (B2) |
| Hypothesis | A visuotactile sensor exceeds 0.8 at 3 layers on at least two fabrics |
| Independent variables | Sensor: ReSkin-class vs GelSight Mini; fabric (3 types); layers 0–4; 50 grasps per class |
| Dependent variables | Per-class accuracy; balanced accuracy; cross-fabric transfer (train on 2, test on 1) |
| Setup | Hand-held UMI-type gripper or a manual pinch jig (no robot) |
| Baselines | ReSkin published matrix (1.000 / 0.999 / 0.866 / 0.478) |
| Metrics | Per-class accuracy, LCA |
| Prediction | ReSkin ≈ 0.4–0.6 at 3 layers (replicates); GelSight Mini 0.6–0.8 (PREDICTION) |
| Pass rule (frozen) | Either sensor ≥ 0.8 at 3 layers on ≥ 2 fabrics → reclassify layer count at a contact as an engineering bottleneck; otherwise keep "fundamental at ≥ 3 layers" for the sensors tested |
| If it fails | Touch reads the compressed stack's total thickness and texture; when layers stick together the per-layer signal vanishes (RoTipBot fails when layers stick, MASTER §16). Failure says the gripper must separate plies mechanically (single-ply grippers) rather than count them |
| Effort / cost | 3–5 days; known-price parts **$260 (ReSkin + UMI) – $1,198 (GelSight Mini ×2 + UMI)** (DERIVED, `ENGINEERING_FEASIBILITY.md` §5.1) |

### X-21 — Temporary stiffening as an evaluation control

| Field | Content |
|---|---|
| Research question | Does PVA stiffening make repeated folds repeatable enough to separate estimator error from cloth randomness, and freeze folded states for static ground truth? |
| Transfer | Garment-manufacturing stiffening (Sewbo; Siemens posing agent, [arXiv 2503.00249](https://arxiv.org/html/2503.00249v1)); transfer item "temporary stiffening" (TTA T9) |
| Hypothesis | I-15 |
| Independent variables | Stiffened vs plain swatch; 10 repeated jig-driven folds each |
| Dependent variables | Endpoint repeat spread (UV markers); frozen-state stability over 1 h |
| Setup | Jig, UV markers (`EXPERIMENTAL_ROADMAP.md` S5-02), cameras |
| Baselines | Plain swatch; published real repeat spread 1.2–118 mm (MASTER L3) |
| Metrics | Repeat spread (mm), drift over time (mm) |
| Prediction | Stiffened spread 10–30% of plain (PREDICTION) |
| Pass rule (frozen) | Stiffened spread ≤ 25% of plain **and** frozen state stable for ≥ 1 h |
| If it fails | Stiffening makes fabric handle like a sheet but does not remove contact chaos at the fold; the manufacturing trick then gives a control object, not a frozen state |
| Effort / cost | ≈ 1 week; PVA < $0.10 per shirt (founder estimate); cameras **not found** |

---

## 6. Instrument and robot experiments

### X-22 — EM accuracy through folds and near metal (disproof test)

| Field | Content |
|---|---|
| Research question | Do sewn-in EM coils keep datasheet-class accuracy through folded fabric on a bench, and how much does a gripper-sized metal object degrade them? |
| Transfer | Surgical electromagnetic navigation (0.70 / 1.10 mm RMS in an EM-clean environment, PUBLISHED); independent surgical studies found worse accuracy near metal (search summaries, `sensing_instrumentation` Block 1); transfer item "EM-coil test-kit garment" (TTA T1) |
| Hypothesis | I-11 part 1 |
| Independent variables | Swatch flat / folded once / folded twice; metal object absent / at 5 cm / at 2 cm |
| Dependent variables | Coil position RMS vs an independent reference (calipers, or one micro-CT scan of the frozen state) |
| Setup | 8 coils in a swatch, non-metallic bench, EM system (price **not found**), laptop |
| Baselines | Datasheet; reference measurement |
| Metrics | RMS error (mm), 95th percentile |
| Prediction | 0.7–1.5 mm clean; 2–10 mm with metal at 5 cm (PREDICTION) |
| Pass rule (frozen) | Clean RMS ≤ 2.0 mm (else stop A3). Metal at 5 cm RMS ≤ 5 mm (0.125 spacing) → A3-R (robot) allowed with metal kept ≥ 5 cm away; otherwise A3-H (human-manipulated) only |
| If it fails | The surgical accuracy is conditional on an EM-clean environment; a failure near metal says the transfer holds for a hand-folded bench but not inside a metal robot cell |
| Effort / cost | 1–2 weeks after delivery; EM system and coils **not found**; lead time **not found** |

### X-23 — EM drape compatibility, first real hidden ground truth, first simulator check on stacked cloth

| Field | Content |
|---|---|
| Research question | (A) Do sewn coils and cables change how the garment folds beyond its own repeat spread? (B) How large is the real hidden error of the filter? (C) Does any simulator reproduce buried-coil endpoints within the real repeat spread? |
| Transfer | Surgical EM tracking as a benchmark instrument; transfer item "EM-coil test-kit garment" (TTA T1) |
| Hypothesis | I-11 part 2 |
| Independent variables | (A) instrumented vs plain copy, 10 repeated folds each, both with UV markers. (B) filter configuration. (C) simulator: own PBD, Obi, Newton VBD |
| Dependent variables | (A) endpoint shift vs repeat spread. (B) HE at coil points (the real analogue of VR-mid), cov95 at coils. (C) buried-coil endpoint error vs real repeat spread |
| Setup | A3-H bench (`ENGINEERING_FEASIBILITY.md` §5.1), human or UMI-type gripper |
| Baselines | Plain copy; hold-last; VR-Folding HE |
| Metrics | HE, cov95, endpoint error (mm), repeat spread (mm) |
| Prediction | (A) shift within spread for ≤ 16 coils; (B) real HE 1.2–2× the VR-Folding value; (C) no simulator passes (PREDICTION) |
| Pass rule (frozen) | (A) instrumented mean shift ≤ plain repeat spread → the kit is valid. (C) a simulator passes on stacked cloth if its buried-coil endpoint error ≤ real repeat spread. Sample size: 60–130 paired episodes for a 5% effect (DERIVED, MASTER §15) |
| If it fails | (A) failing means sewn sensors change the object they measure, the classic instrumentation caveat surgical tracking avoids by sitting on rigid tools; then use fewer coils or wireless markers. (B) if real HE is close to the VR value, L1 holds for real cotton; if much worse, the simulator understated the problem |
| Effort / cost | Weeks; EM **not found**; known-price parts $260–$1,198; 6–43 h of bench time for 60–130 paired episodes at an ASSUMED 3–10 min each (DERIVED) |

### X-24 — Wrist force signature for multi-ply grasps (disproof test)

| Field | Content |
|---|---|
| Research question | Can an autoencoder on wrist force/torque, trained on nominal single-ply grasps, detect two-ply grasps and slip? |
| Transfer | Industrial assembly anomaly detection (AUROC > 0.96 for large anomalies, 0.14–0.37 for subtle polishing failures, [arXiv 2509.26308](https://arxiv.org/abs/2509.26308)); transfer item "force-signature anomaly detection" (TTA T5) |
| Hypothesis | I-19 |
| Independent variables | Plies 1 / 2; fabric (3); 50 grasps each |
| Dependent variables | AUROC per fabric; latency |
| Setup | Robot cell with wrist F/T (prices **not found**) |
| Baselines | Tactile layer count (X-20) |
| Metrics | Failure-detection AUROC, latency |
| Prediction | AUROC 0.5–0.8 (PREDICTION; cloth forces likely in the "polishing" regime) |
| Pass rule (frozen) | AUROC ≥ 0.9 on each fabric |
| If it fails | Force anomaly detection needs the anomaly to exceed nominal variance; failure places cloth grasps in the low-signal regime, so verification stays tactile |
| Effort / cost | 1–2 weeks with a robot; robot cell $20,060–$32,998 known-price references |

### X-25 — Gate on vs off on a real robot, and the estimator as a VLA critic

| Field | Content |
|---|---|
| Research question | Does A2's spread-and-surprise supervisor beat A1's scalar confidence gate, and does the estimator as a critic improve a VLA? |
| Transfer | Aerospace runtime assurance; the 2026 competition pattern (VLA + reranking by value heads, [HF 2606.27163](https://huggingface.co/papers/2606.27163)); transfer items "confidence-gated state machine" (TTA T4) and "VLA proposer + estimator gate" (TTA T13 for serving) |
| Hypothesis | I-18; real counterpart of `EXPERIMENTAL_ROADMAP.md` S6-03 |
| Independent variables | Supervisor: A1 scalar gate / A2 spread + NIS gate; policy: VLA alone / VLA + critic |
| Dependent variables | Task success, intervention rate, FPH, HE at coils (on A3-R if X-22 allowed it) |
| Setup | A1/A2 cell; VLA on a remote server or Thor ($3,499); ≥ 60 paired episodes |
| Baselines | A1; VLA alone |
| Metrics | Success, interventions per item, FPH, HE |
| Prediction | +0 to +10 points success; −10 to −30% interventions (PREDICTION) |
| Pass rule (frozen) | Supervisor: ≥ 10 points success at ≤ 1.5× actions (S6-03's rule) **or** ≥ 30% fewer interventions at equal success. Critic: +10 points success with ≤ 20% longer time per item over ≥ 60 paired episodes |
| If it fails | Runtime assurance pays when the monitor sees trouble before the controller does. If a scalar visual confidence does as well, the hidden-state belief is an evaluation instrument (A3) rather than a control input |
| Effort / cost | Weeks; robot cell $20k–$33k (references) + Thor $3,499 or server (**not found**) |

---

## 7. Which experiments can disprove a transfer

| Experiment | Source-field assumption under test | Disproof outcome |
|---|---|---|
| X-04 | Hidden motion is linearly correlated with a surrogate, decaying with distance (radiotherapy) | R² flat or low next to the gripper |
| X-06 (B) | The monitored state has bounded, calibrated uncertainty (runtime assurance) | cov95 < 0.90 in high-spread deciles |
| X-08 | Per-point uncertainty ranks per-point error (radiotherapy margins) | ρ < 0.4 |
| X-09 | Covered layers stay where they were (composites) | Freezing loses to the forecast |
| X-10 | Task-relevant directions are better conditioned (optimal feedback control) | Task ratio < 10× generic |
| X-16 (control) | Bending is sub-grid at this resolution (textile mechanics derivation) | Bending changes drift ≥ 25% |
| X-19 | Transmission ∝ T^n through real plies (textile inspection) | R² < 0.95 or saturation at 1–2 plies |
| X-20 | Layer count beyond 2 is fundamental (spine) — tested in the other direction | A sensor reaches ≥ 0.8 at 3 layers |
| X-22 | EM accuracy survives the deployment environment (surgery) | RMS > 5 mm near metal |
| X-23 (A) | Instrumentation does not change the measured object | Instrumented shift > repeat spread |
| X-24 | Failures exceed nominal force variance (industrial assembly) | AUROC < 0.9 |

Already disproved or bounded: N12 (mid-stroke resets), N10 (collective gain from a few points), N11 (count as location constraint).

---

## 8. Dependency graph

`A → B` means B needs A's result; `⇢` means B is informed by A but can run without it. Roadmap IDs from `EXPERIMENTAL_ROADMAP.md`.

```
X-01 (N12, done) ─► X-07 reveal policy ─► S3-07 peek value ─► S6-03 gated loop (sim) ─► X-25 robot gate / critic
X-04 surrogate check ⇢ X-06 (adds gripper-distance noise variant) ⇢ X-08 margins
X-05 multi-rate + GPU port ─► S6-01 SDK latency ─► X-25
S2-03 cov95 ⇢ X-06 spread trigger + RTA precondition ─► X-07 ─► X-25
                                      └──────────────► X-08 margins
X-02 (N10, done) ─► X-11 coil placement / K = 32 ─► X-22 EM metal test (price quote first) ─► X-23 drape + real ground truth
X-03 (N11, done) ─► X-14 count bookkeeping ─► X-19 light-table physics (only if X-14 passes)
S3-06 LCA ─► X-13 touch as observation ⇢ X-20 tactile 3+ layers (hardware) ⇢ X-24 F/T (robot)
X-12 surprise chart ⇢ X-25 (recovery trigger)
X-09 log-at-covering ⇢ X-15 constrain-and-pin (pinning makes logging valid) ─► X-23 real confirmation
X-16 material priors ─► X-23 (real friction classes) ;  X-17 latent ⇢ X-23
X-10 task observability ─► (re-scope SDK outputs, S2-02)
X-18 pattern landmarks ⇢ S5-02 UV markers ─► X-21 PVA control ─► X-23
```

---

## 9. Decision tree

```
START (no hardware; ~2 days of GPU time for X-04 … X-14 on dev, ≤ 2 heavy jobs at once)
│
├─ X-05: predict-only every 2nd frame ≤ 3% worse AND GPU analysis equivalent?
│    ├─ YES → SDK preset: predict 30 Hz, update 5–8 Hz on GPU (ENGINEERING_FEASIBILITY §1.4).
│    └─ NO  → update every frame; 3.6–11.4 Hz; A2 online needs tracker speed-up first.
│
├─ X-06: spread AUROC ≥ 0.75 and ≥ proxy + 0.05?
│    ├─ YES → X-07 reveal policy.
│    │        ├─ X-07 passes → A2 supervisor = spread trigger between strokes; X-06(B) decides
│    │        │                 whether the SDK labels it "calibrated" or "uncalibrated".
│    │        └─ X-07 fails  → fixed schedule: verify after every stroke (industrial practice).
│    └─ NO  → kinematic proxy trigger; spread kept for reporting only; X-08 deprioritised.
│
├─ X-04: radiotherapy precondition
│    ├─ distance decay present → test gripper-distance process noise as a filter configuration.
│    ├─ R² high everywhere    → hidden error is tracking/timing, not unpredictability: shift effort to B5 (re-ID, X-18).
│    └─ R² low everywhere     → only the re-measure/refit architecture transfers (X-06, X-07).
│
├─ X-10 task ratio ≥ 10×? ── YES → re-scope SDK outputs to task quantities (S2-02, D5).
│                          └─ NO  → keep the full state; rely on reveals, fixtures, measurement.
│
├─ X-11: placement or K = 32 linear law confirmed?
│    └─ either way → request EM quote; X-22 is the go/no-go for the A3 bench.
│         ├─ X-22 clean RMS ≤ 2 mm → X-23 (A3-H); near-metal ≤ 5 mm → also A3-R later.
│         └─ X-22 fails clean      → no EM bench; fall back to UV markers (S5-02) + CT states + PVA (X-21).
│
├─ X-13 / X-20: touch
│    ├─ X-20 ≥ 0.8 at 3 layers → buy that sensor class for the cell; layer count = engineering.
│    └─ X-20 fails             → single-ply grippers (mechanical separation) in the cell design.
│
├─ X-14 passes → X-19 physics check → light table optional in A3.   X-14 fails → close transillumination.
│
└─ Robot available (cell $20k–$33k references)?
     ├─ YES → X-24 (F/T), then X-25 (gate on/off, VLA critic) on the A3-R bench if X-22 allowed it.
     └─ NO  → stop at X-23; the bench is the product (A3), robots are its future customers.
```

---

## Conclusion

The pattern across the completed and proposed tests is that other fields transfer their **architectures** more reliably than their **accuracies**. Every completed experiment confirmed a borrowed structure (verify between steps, measure directly where you need truth) while rejecting the borrowed performance figure, and the cheapest remaining tests are designed to say which precondition caused that gap: correlation with a surrogate, calibrated uncertainty, stationary covered layers, or well-conditioned task quantities. Each of those can be checked in hours on data the project already has, and each failure narrows the design to fewer, better-justified components.

The money in this plan is deliberately late and conditional. Nothing on the hardware side should be bought before X-22's two numbers exist, an EM price and an accuracy near metal, and nothing on the robot side before the bench can score what a robot does to buried cloth. If the zero-cost tests go the way the predictions guess, the project ends this phase with a supervisor whose trigger is justified by measurement, an honest label on its calibration, and a single instrument purchase whose value per coil is already known from simulation.
