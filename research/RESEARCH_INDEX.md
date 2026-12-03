# Research index: every research document in D:\Perception

**Date:** 3 Dec 2026. This is the entry point to the project's research writing. It lists every research document in the repository with its path, date, a one-line summary and its status, then maps subjects to documents and flags duplicated or superseded material.

**How dates were found.** For tracked files: `git -C D:\Perception log --format="%h %ad %s" --date=short -- <file>` (first and last commit shown). The folder `research_notes/Cloth state estimation new directions/`, the package folder `research/` and the `studies/nd_*` diagnostics are **untracked in git** (git status, 3 Dec); their dates come from file timestamps and headers (all 3 Dec 2026). (corrected in gap round: since commit 0185d5a these folders and the `studies/nd_*.py` scripts are tracked; the four `gap_*.md` notes, `studies/nd_gravity.py`, `studies/nd_handspeed.py`, `studies/nd_gap_*.sh` and the gap-round result and log files are untracked as of the evening of 3 Dec; their times below are file timestamps.)

**Gap round (3 Dec 2026, evening).** Four gap-closing literature notes, a replication of the own diagnostics on the 208-garment test set and on Tops, and a new diagnostic N9 (VR-Folding gravity) were added. This index lists them in §2 and §7 and maps them in §8; the evidence ledger and literature database were extended accordingly.

**Status vocabulary.** *Current* = the latest word on its subject. *Partially superseded* = still the record for some content, overtaken on other points (named). *Superseded* = replaced as a source of conclusions (named); keep for history and numbers. *Planned* = part of the package but not yet written when this index was compiled.

**Where to start.** Read `research/MASTER_RESEARCH_REPORT.md` for the narrative, `research_notes/Cloth state estimation new directions/SYNTHESIS_SPINE.md` for the binding conclusions, `research/PRIOR_RESEARCH_REEVALUATION.md` for the status of every earlier idea, and `NEXT_STEPS_RESULTS.md` for the measured results of record.

## 1. The research package `research/` (3 Dec 2026)

| File | Date | Content | Status |
|---|---|---|---|
| `research/MASTER_RESEARCH_REPORT.md` | 3 Dec | Main report: problem formulation, landscape summary, own measurements, fundamental limits, alternative formulations, solutions, combinations, datasets and metrics, re-evaluation summary, roadmap, answers to the 12 questions | Current |
| `research/RESEARCH_LANDSCAPE.md` | 3 Dec | Map of eight fields → subfields → directions, with what each offers, evidence strength, key sources, project status, deprioritised directions and a relationships table | Current |
| `research/POTENTIAL_SOLUTIONS.md` | 3 Dec | Catalogue of solution directions D1–D11, judged against the measured weaknesses, with where each plugs into the pipeline and its first test | Current |
| `research/MATHEMATICAL_ANALYSIS.md` | 2026-12-03 | Derivations and quantitative limits, 13 sections, verified with `studies/nd_math_*.py` (observability Gramian on the learned model, error persistence, subset distribution shift, layer-order entropy, CRPS, compute, sample sizes) | Current; gap round: Gramian replicated on test_all (`studies/nd_math_gramian_test_all_log.txt`); §5.2 index / condition-number labels should read 1/√λ_min and √(λ_max/λ_min) (Krener & Ide original; §5.5 numbers unaffected) |
| `research/LITERATURE_DATABASE.md` | 3 Dec | Deduplicated bibliography of every paper in the notes, one ID per paper, with publication and verification status, disagreements between notes, and sources not accessed; gap round: entries updated in place and new sources in §16 | Current |
| `research/RESEARCH_EVIDENCE.md` | 2026-12-03 | Claim-to-evidence ledger: 150 claims in 6 groups, 27 corrections/contradictions, established / uncertain / speculative lists; gap round: 42 more claims (A36–A43, B18–B21, C36–C47, D24–D29, E14–E21, F28–F31), so 192 claims and 31 corrections/contradictions | Current |
| `research/EXPERIMENTAL_ROADMAP.md` | 2026-12-03 | 40 pre-registered experiments in Stages 1–6, dependency graph, decision tree | Current |
| `research/PRIOR_RESEARCH_REEVALUATION.md` | 3 Dec | Re-classification of all 177 earlier idea rows against N1–N8 and the literature; causes of rejection; overlooked ideas; all contradictions with resolutions | Current |
| `research/RESEARCH_INDEX.md` | 3 Dec | This index | Current |
| `research/CONTINUATION.md` | 2026-12-03 | What remains unfinished: experiments not run, literature not opened, open inconsistencies, how to resume | Current |

## 2. New-directions notes `research_notes/Cloth state estimation new directions/` (3 Dec 2026, untracked)

| File | Time (3 Dec) | Content | Status |
|---|---|---|---|
| `00_project_brief.md` | 13:20 | Brief shared by all researchers: problem, current system, data, measured facts, what the user wants | Current as a brief; one error: it calls 0.62–0.67 a simulated-tracker headline, but these are real-tracker numbers (re-evaluation R3) |
| `SYNTHESIS_SPINE.md` | 13:40 (updated after 13:38) | Coordinator's binding conclusions: problem nature, limits L1–L5, community knowledge, what was overlooked, directions D1–D11 with tiers, combinations, next steps | Current; minor wording issue on L2 (re-evaluation R8) |
| `own_diagnostics.md` | 13:38 (gap-round sections added; file time 14:54) | Own diagnostics N1–N8, calculations C1–C2, correction notice for N1, verification of the VR-Garment gravity claim; gap round: pre-registered replication prediction, RESULTS on test_all (208 T-shirts) and Tops (70), and N9 (VR-Folding gravity, inconclusive) | Current |
| `gap_simulators.md` | 14:41 | Gap round: cloth simulators and learned simulators not opened before (C-IPC, DiffCloth, VBD, OGC, Newton/Warp, ARCSim, HOOD, ContourCraft, 2610.33492, Spring-Gaus, subspace models); real-cloth accuracy, stacked contact, speed, code; studies comparing simulated multi-layer cloth with real measurements (none found) | Current |
| `gap_recent_and_datasets.md` | 14:44 | Gap round: arXiv sweep 1 Sep – 4 Dec 2026 (new: cRVAE, PointZero, RoboTrack, …); full reads of TrackCast, ViTrust, GPWM, PointCast, LaGarNet; dataset availability (ClothCastBench not released, cloth-var sample only, FoldNet++ live, Flat'n'Fold request-only) | Current |
| `gap_estimation_learning.md` | 14:45 | Gap round: model-error representation (SPPT/SKEB, RTPS/RTPP, Mitchell & Carrassi, Bocquet IEnKF-G); Krener & Ide 2009 opened (index definition correction); generative DA successors, diffusion amodal completion, negative correlation learning | Current; its "ρ = 0.6 → about −17%" is arithmetically wrong (−14.4%; RESEARCH_EVIDENCE F28) |
| `gap_tactile_friction_vrfolding.md` | 14:46 | Gap round: tactile layer counting (DenseTact, RoTipBot, UnfoldIR), De Gusseme 2025 and Doumanoglou 2016 failure counts, pi0.5 / Gemini 1.5, fabric friction (Sülar Table 4 resolved, Rasheed Table S2, knit and historical data), VR-Folding recording software and settings | Current |
| `prior_ideas_inventory.md` | 13:34 | Inventory of every earlier idea (177 rows; says 156), critical reading of rejections, untested list, 45 contradictions, key numbers | Current as an inventory; total miscounted (R1); classifications updated in `research/PRIOR_RESEARCH_REEVALUATION.md` |
| `lit_recent_cloth_state.md` | 13:25 | 2024–Dec 2026 full-state cloth estimation: ClothCode, UniClothDiff, ClothCast, DefO-Flow, HermiteTwin, CloDS, Cloth-Splatting; layers; history; benchmarks | Partially superseded by `lit_recent_sweep_round2.md` (verification read, ClothCode free-rollout correction) |
| `lit_recent_sweep_round2.md` | 13:34 | Sep–Dec 2026 arXiv sweep; full verification read of ClothCast, ClothCode, DefO-Flow; CloSE on VR-Folding; FoldNet++ contents; cloth-var | Current |
| `physics_mechanics.md` | 13:25 | Fabric friction and bending data, friction-locked slack calculations, sim-to-real errors, contact reasoning | Current for physics; its slaving prediction does not hold in VR-Folding (N1, N6; R5) |
| `physics_simulators_round2.md` | 13:33 | How VR-Folding was simulated (Obi PBD, repo audit), other simulators, KES jersey data | Partially superseded: "gravity 3 m/s² for all tasks" is wrong (verification in `own_diagnostics.md`; R2); gap round: simulators it did not open are covered in `gap_simulators.md`, recording settings in `gap_tactile_friction_vrfolding.md` Q4 |
| `manipulation_task_state.md` | 13:24 | Round 1: task-relevant state, interactive perception, tactile layer counting, closed-loop folding, error-to-failure links | Partially superseded by round 2 (R10: 2608.19490 is not a folding study; snippets confirmed) |
| `manipulation_round2.md` | 13:39 | Round 2: named folding systems' state and failures, active perception, perception-error ladders (MEDOR, Cloth-Splatting, 2606.24552), multi-camera evidence | Current |
| `data_assimilation_model_error.md` | 13:26 | Model-error treatment (DdSM, LDM, inflation, multi-physics, learned corrections), Lagrangian DA, sea-ice superfloes, observability, association | Current; LDM bias-correction priority weakened by N3 (R7); gap round: its §4 index label 1/λ_min should read 1/√λ_min (`gap_estimation_learning.md` (B)) |
| `distributional_dynamics_hybrid_filters.md` | 13:36 | CRPS-trained / diffusion dynamics, hybrid discrete–continuous filters (OPF, OPNet, RBPF, IMM), verified empirical observability Gramian | Current; its "MSE under-transport" mechanism is disproved by N3 (R4); gap round: its (C) index and condition-number labels should carry square roots (`gap_estimation_learning.md` (B)) |
| `cross_domain_deformable_tracking.md` | 13:26 | Liver sparse-data challenge, sliding interfaces, probabilistic human mesh recovery, amodal tracking, non-rigid SLAM, STIR ground truth, psychophysics | Current; carrier-latent ranking weakened by N1/N2/N6 (R6) |
| `topology_folding_representations.md` | 13:27 | Flat-folding layer-order theory, simple-fold dimension count, own enumeration of top-view ambiguity, rope crossings, hybrid filters | Current |
| `datasets_benchmarks.md` | 13:28 | Dataset table (access checked), hidden-layer GT capture methods, sim-to-real evidence, metrics and what they penalise | Current |
| `learning_world_models.md` | 13:25 | ClothCast, PGND, ICL world model; generative distributions and EnSF-LR; video world models on occlusion; ensemble diversity; test-time adaptation | Current |

## 3. Top-level project documents

| File | Git dates (first – last) | Content | Status |
|---|---|---|---|
| `README.md` | 26 Nov (4007e33) – 27 Nov (45df777) | Repository overview: system parts, document list, 26 Nov headline results, harness package, data, environment | Partially superseded: headline results are Phase 0; current numbers in `NEXT_STEPS_RESULTS.md` and DRR |
| `REPORT.md` | 26 Nov (4007e33) | Phase 0 investigation report: methods, maths, integrated architecture, five configurations, metrics, risks | Superseded by `PROJECT_REVIEW.md` scorecard and DRR (inventory contradictions 13, 14, 16) |
| `PLAN.md` | 26 Nov (4007e33) – 29 Nov (6fc9dd6) | Research plan for ParticleFormer × CČC-EKF and the run log of P1–P6 (§5a–5l) and harness Phases 1–4 (§6–9) | Partially superseded: authoritative run log for Phases 0–4; plans replaced by `PHASE5_PLAN.md` and `NEXT_STEPS_PLAN.md` |
| `INNOVATION_ROADMAP.md` | 26 Nov (4007e33) | Brainstorm of ideas O1–O20 and N1–N4 with evidence labels, five strongest bets, roadmap | Superseded by `IMPLEMENTATION_PLAN.md` and later tests; every idea re-classified in the re-evaluation |
| `IMPLEMENTATION_PLAN.md` | 27 Nov (e8d6fe4) – 29 Nov (6fc9dd6) | Factors F1–F12, predicted interactions, fractional-factorial design, phased experiments, compute budget; status table to 29 Nov | Partially superseded: Phase 5 replaced by `PHASE5_PLAN.md`; phase roadmap on hold since `PROJECT_REVIEW.md` |
| `PHASE4_PLAN.md` | 29 Nov (ebee375 – 6cb0b5b) | Label-free perception (F9) plan with results §13–14 | Current as the Phase 4 record; its simulated 80% re-ID superseded by measured trackers (NSR Step 2) |
| `PHASE5_PLAN.md` | 29 Nov (071c12a) – 1 Dec (4e9c264) | Layer hypotheses and honest calibration plan; results §11 (5a, 5b-0, 5d: velocity, data, see-this-frame, floor) | Partially superseded: 5b Fold-Grammar Bank never built (now D3); dynamics frozen (`ROADMAP_TO_PHASE7.md`); header still says "plan only" |
| `RESEARCH_BACKLOG.md` | 29 Nov (491bf0f) – 2 Dec (b4ddef6) | Parked ideas from the 44-idea synthesis, sorted by phase; real-cloth round 2 addendum | Partially superseded by `prior_ideas_inventory.md` and the re-evaluation |
| `PROJECT_REVIEW.md` | 1 Dec (a12703e) | Review of Phases 0–5: system, data, scorecard, problems, solid findings, unknowns, possible directions | Partially superseded by `NEXT_STEPS_PLAN.md` §2 corrections (floor, 80% motion-model share) and NSR |
| `ROADMAP_TO_PHASE7.md` | 1 Dec (3d408f3) | Freeze dynamics, finish Phases 5–7, then plan | Superseded by `NEXT_STEPS_PLAN.md` (step plan replaces the phase roadmap) |
| `NEXT_STEPS_PLAN.md` | 2 Dec (598779e – 231238b) | Steps 0–6 after the review: floor diagnostic, dev set, real trackers, coded cloth, calibration, Step 4 | Partially superseded by NSR results and DRR §10 ranking |
| `NEXT_STEPS_RESULTS.md` | 2 Dec (598779e) – 3 Dec (4ffb389) | Results of record: Steps 0–2f, real cloth (RGBench), Step 4 follow-ups, multi-model ensemble pass (17 commits) | Current (header "Steps 1b–1d have not started" is stale; inventory contradiction 20) |
| `SDK_DESIGN.md` | 2 Dec (8d07b41) | SDK draft: what goes in (proven), what stays out, interface, limits, build plan | Partially superseded: predates the multi-model ensemble pass (3 Dec) and D2a full-garment state; "see-this-frame: out" is now "Modify" in the re-evaluation |

## 4. Research reports `reports/` (29 Nov 2026)

| File | Git date | Content | Status |
|---|---|---|---|
| `reports/Cloth hidden state estimation research.md` | 29 Nov (3a76036) | Round 1 literature survey ("Discrete layer hypotheses unlock hidden cloth state") with four untested proposals | Superseded by the synthesis; its discrete-layer premise overtaken by DRR (error is in-plane drift) |
| `reports/Cloth hidden state math deep dive.md` | 29 Nov (3a76036) | Round 2 mathematics ("Symmetries, not noise, limit hidden cloth estimation"): measurement symmetries, growth law, fold sequences, ensemble biases, 44 ranked ideas | Superseded by the synthesis (merged); individual results still cited (depth Fisher rank 1, GW slip blindness) |
| `reports/Hidden state of deformable objects research synthesis.md` | 29 Nov (3a76036) | Merge of the two rounds: field state, maths, calibration, datasets, Proposals 1–7, ranked table of 44 ideas | Partially superseded by DRR (misdiagnosed wrong-layer error) and this package |
| `reports/Learned dynamics for hidden cloth.md` | 29 Nov (3654e1b) | "Teach the forecast where layers are": surface structure, filter-matched training, shape priors, ranked experiments | Superseded: most proposals tested in P5 §11 without VR gain; distributional successor is D4 |

## 5. Research notes `research_notes/` (top level)

| File | Git date | Content | Status |
|---|---|---|---|
| `research_notes/DEEP_RESEARCH_REPORT.md` | 3 Dec (e7df955 – 7756f11) | One-day deep research: wrong-layer error is in-plane drift of carried buried cloth; 17 ideas ruled out; multi-model ensemble passes; non-crossing passes its go-check; ranked next steps | Partially superseded by this package: "on par with SOTA" withdrawn pending J5 (R12); canonical-map prediction revised down by N7 (R13); D2a new; ranking reorganised in `SYNTHESIS_SPINE.md` §D/§F |
| `research_notes/lit_cloth_occlusion.md` | 3 Dec (e7df955) | 39 papers on cloth self-occlusion and hidden layers; five ranked ideas | Partially superseded by DRR; wrong-layer split numbers inconsistent (inventory contradiction 32) |
| `research_notes/lit_filtering_theory.md` | 3 Dec (e7df955) | Estimation theory for the wrong-layer problem (written without web access): multimodal posteriors, smoothing, robust point estimates, negative information | Partially superseded: six identifiers corrected in `verification.md`; smoothing ruled out by DRR |
| `research_notes/lit_generative_and_trackers.md` | 3 Dec (e7df955) | Generative priors for hidden cloth and point-tracker adaptation; five ranked experiments | Partially superseded by DRR and the new literature notes |
| `research_notes/deep_sft_isometry.md` | 3 Dec (e7df955) | Shape-from-Template, isometry, rigidity; Facts 1–10 from ground truth; "do not build" candidates | Current for its facts; appears truncated (refers to a missing §5.5; inventory contradiction 30) |
| `research_notes/deep_vrfolding_sota.md` | 3 Dec (e7df955) | VR-Folding / GarmentTracking state of the art, SOTA table, conversion of our numbers | Partially superseded: double-counts the real-tracker penalty (inventory contradiction 31) |
| `research_notes/verification.md` | 3 Dec (2f98dd4) | Citation verification pass of all notes; corrections; literature on learned filter correction | Current |
| `research_notes/clothatlas_2610.16293.md` | 2 Dec (0c825a6) | Partial-read notes on ClothAtlas (library of 221 garments, flow-matching samples, candidate scoring) | Current (partial read) |
| `research_notes/flatnfold_data_request.md` | 2 Dec (99c3ced) | Draft data-access request to the Flat'n'Fold authors | Current; action pending (unsent) |

## 6. Source notes behind the 29 Nov reports

These folders hold the researchers' notes that the `reports/` files were written from. All are tracked, committed once.

| File | Git date | Content | Status |
|---|---|---|---|
| `research_notes/Cloth hidden state estimation research/cross_domain_ideas.md` | 29 Nov (3a76036) | Cross-domain mechanisms for four open problems (wrong layer, re-ID, honest uncertainty, in-plane sliding) | Source for `reports/Cloth hidden state estimation research.md`; superseded as conclusions |
| `…/dynamics_simulation.md` | 29 Nov (3a76036) | Learned and physics dynamics for deformables, state estimation and system identification, 2015–2026 | Same |
| `…/materials_datasets_tools.md` | 29 Nov (3a76036) | Fabric science for identification; datasets, benchmarks, tools | Same; still cited as "[prior notes]" by `datasets_benchmarks.md` |
| `…/perception_tracking_sensing.md` | 29 Nov (3a76036) | Long-term point tracking, foundation correspondence, dynamic reconstruction, other sensing | Same |
| `…/state_estimation_all_deformables.md` | 29 Nov (3a76036) | Full-state estimation of all deformables under occlusion (cloth, rope, bags, tissue, non-rigid SLAM) | Same |
| `…/uncertainty_filtering.md` | 29 Nov (3a76036) | Ensemble DA, mixture/MHT filters, conformal and label-free calibration, learned-dynamics UQ, association | Same |
| `research_notes/Cloth hidden state math deep dive/analogous_tech_sensing.md` | 29 Nov (3a76036) | Technologies and sensors for hidden thin layers (GT rigs and observation channels) | Source for `reports/Cloth hidden state math deep dive.md`; still cited by `datasets_benchmarks.md` |
| `…/cloth_geometry_mechanics.md` | 29 Nov (3a76036) | Thin-sheet equations, energies and invariants as constraints on hidden cloth | Same |
| `…/correspondence_transport.md` | 29 Nov (3a76036) | Intrinsic maps, optimal transport, graph matching for re-ID and in-plane slips | Same |
| `…/filtering_calibration_math.md` | 29 Nov (3a76036) | Advanced filtering and calibration maths for a 48-member ensemble | Same |
| `…/folding_combinatorics_topology.md` | 29 Nov (3a76036) | Layer-order counts, complexity, topological checks | Same; extended by `topology_folding_representations.md` |
| `…/observability_identifiability.md` | 29 Nov (3a76036) | What is recoverable about a partly observed inextensible sheet; error bounds | Same; extended by the Gramian work (3 Dec) |
| `research_notes/Learned dynamics for hidden cloth/architectures.md` | 29 Nov (3654e1b) | Learned-dynamics architectures for occluded cloth over long horizons | Source for `reports/Learned dynamics for hidden cloth.md` |
| `…/occluded_region_priors.md` | 29 Nov (3654e1b) | Shape/motion/layer priors for hidden garment regions as filter proposals | Same |
| `…/training_for_filtering.md` | 29 Nov (3654e1b) | Training learned dynamics for long rollouts and filter use | Same |

## 7. New diagnostic scripts and results `studies/nd_*` (3 Dec 2026, untracked)

Each script states its prediction and go rule in its docstring, written before the run (`own_diagnostics.md`). All run on the 70-garment dev set with ground truth. (corrected in gap round: the scripts now read the split from the environment variable `ND_SPLIT` (default dev); N1–N4, N6–N8 and the Gramian were also run on test_all, N3 and N7 on Tops (`train_top`, first 70 videos); see the gap-round table below.)

| Script | Diagnostic | Result files | Finding (from `own_diagnostics.md`) | Status |
|---|---|---|---|---|
| `studies/nd_cover.py` | N1: is buried cloth carried by the cloth on top of it? | `studies/results/nd_cover.json`; `studies/nd_cover_log.txt`; `studies/results/nd_cover_run1_abovebug.json` | No: oracle transfer from any visible particle 1.25 vs filter 0.84 | Current (`nd_cover.json`); `nd_cover_run1_abovebug.json` is superseded (wrong vertical direction in the "above" rows) |
| `studies/nd_pieces.py` | N2: do hidden particles share a rigid step with visible ones? | `studies/results/nd_pieces.json`; `studies/nd_pieces_log.txt` | Rarely: 1.6–11.0% (tracked), 8.3–29.1% (any visible) for moving hidden particles | Current |
| `studies/nd_shrink.py` | N3: does the model shrink hidden motion? | `studies/results/nd_shrink.json`; `studies/nd_shrink_log.txt` | No: β 0.988 / 0.979; error is scatter ~14% of carried distance | Current |
| `studies/nd_task.py` | N4: is hidden error where manipulation needs it? | `studies/results/nd_task.json`; `studies/nd_task_log.txt` | 68% / 63% outline; 47% / 40% of grasp targets hidden before grasp | Current |
| `studies/nd_views.py` | N5: what would extra cameras see? | `studies/results/nd_views.json` (splat radius 0.6, the script default), `nd_views_r1.0.json` (calibrated radius reported), `nd_views_r1.4.json`; `studies/nd_views_log.txt` | Obliques +10–12 points, below-table +3–6 (r = 1.0) | Current (crude model) |
| `studies/nd_slip_acc.py` | N6: is buried-layer slip friction-limited? | `studies/results/nd_slip_acc.json` (no log file) | No: slip ratio flat in hand acceleration (0.63 → 0.57) | Current (assumes 10 fps) |
| `studies/nd_revealed.py` | N7: observe revealed surface / estimate whole garment | `studies/results/nd_revealed.json`; `studies/nd_revealed_log.txt` | Whole-garment state −13.8% / −6.7%; revealed surface only −3.4% / −2.9% more (go rule failed) | Current (post-hoc finding) |
| `studies/nd_modes.py` | N8: are hidden motions discrete modes relative to the hands? | `studies/results/nd_modes.json`; `studies/nd_modes_log.txt` | 44–56% ≈ 0, 15–17% ≈ 1, 27–36% between | Current |
| `studies/nd_fold_grid.py` | Own enumeration: top-view ambiguity for k simple folds of an N × N sheet (L2) | Prints to stdout; no result file | Table in `topology_folding_representations.md` Q2 | Current (re-runnable) |
| `studies/nd_fold_stamps.py` | Own enumeration: stamp-folding counts (matches OEIS A000136) | Prints to stdout; no result file | Same | Current |

**Gap round (3 Dec 2026, evening): replication runs and N9.** Files found by a directory listing of `studies/` and `studies/results/` (all dated 3 Dec, 14:36–14:48). Findings from `own_diagnostics.md` (Gap round RESULTS, N9).

| Script / driver | Purpose | Result files | Log files | Finding | Status |
|---|---|---|---|---|---|
| `studies/nd_gap_cpu.sh` | CPU chain, one job at a time: `nd_modes`, `nd_slip_acc`, `nd_cover`, `nd_pieces` with `ND_SPLIT=test_all` | (written by the scripts below) | — | — | Current (driver) |
| `studies/nd_gap_gpu.sh` | GPU chain, one job at a time: `nd_shrink`, `nd_revealed`, `nd_task` on test_all, then `nd_shrink` and `nd_revealed` on `train_top` (70) | (written by the scripts below) | — | — | Current (driver) |
| `studies/nd_cover.py` (N1, test_all) | replication | `studies/results/nd_cover_test_all.json` | `studies/nd_cover_test_all_log.txt` | 1.25 / 1.95 / 1.70 / 2.20 (VR-mid); slip ratio 0.84 / 0.78 — verdict holds | Current |
| `studies/nd_pieces.py` (N2, test_all) | replication | none (log only) | `studies/nd_pieces_test_all_log.txt` | 0.015 / 0.078 (τ 0.05 / 0.10, VR-mid) — holds | Current |
| `studies/nd_shrink.py` (N3, test_all and Tops) | replication | `studies/results/nd_shrink_test_all.json`; `studies/results/nd_shrink_train_top.json` | `studies/nd_shrink_test_all_log.txt`; `studies/nd_shrink_train_top_log.txt` | β 0.969 / 0.975 (test), 0.981 / 0.975 (Tops); rescaling ≈ −0.4% — holds | Current |
| `studies/nd_task.py` (N4, test_all) | replication | `studies/results/nd_task_test_all.json` | `studies/nd_task_test_all_log.txt` | outline 0.67 / 0.61; grasp target hidden 0.42 / 0.41; grasp-target error median 0.62 / 0.65 (+29% / +38%, outside the ±15% prediction) | Current |
| `studies/nd_slip_acc.py` (N6, test_all) | replication | `studies/results/nd_slip_acc_test_all.json` | `studies/nd_slip_acc_test_all_log.txt` | slip ratio 0.62 → 0.58, flat — holds | Current |
| `studies/nd_revealed.py` (N7, test_all and Tops) | replication | `studies/results/nd_revealed_test_all.json`; `studies/results/nd_revealed_train_top.json` | `studies/nd_revealed_test_all_log.txt`; `studies/nd_revealed_train_top_log.txt` | whole-garment state −13.1% / −5.4% (test), −16.3% / −7.9% (Tops); revealed surface −3.8% / −2.8% (test), −4.5% / −3.6% (Tops) | Current (still post hoc) |
| `studies/nd_modes.py` (N8, test_all) | replication | `studies/results/nd_modes_test_all.json` | `studies/nd_modes_test_all_log.txt` | 0.45 / 0.17 / 0.35 near 0 / near 1 / between (VR-mid) — holds | Current |
| `studies/nd_math_gramian.py` (test_all) | Gramian replication | none (log only) | `studies/nd_math_gramian_test_all_log.txt` | 98% of hidden directions < 1% of direct-observation information; CRB median 2.92 (208 windows, 26,556 hidden dims) | Current |
| `studies/nd_gravity.py` (N9) | gravity of the VR-Folding recorder from coherent downward acceleration of free cloth (dev + test_all) | `studies/results/nd_gravity.json` | `studies/nd_gravity_log.txt` | p99 / p99.9 / max 2.74 / 4.65 / 8.45 m/s² at 10 fps vs 0.99 / 1.67 / 3.04 at 6 fps — INCONCLUSIVE (frame rate unknown) | Current |
| `studies/nd_handspeed.py` (N9b) | bounds the stored-frame rate with attached-hand speeds and video durations | none (prints only) | `studies/nd_handspeed_log.txt` | median / p99 hand speed 0.70 / 1.42 m/s at 10 fps, 0.42 / 0.85 at 6 fps; 2 fps implausible | Current |

No `*_train_top` runs exist for N1, N2, N4, N6, N8 or the Gramian; no json result file exists for N2 or the Gramian replication.

The earlier research scripts behind DRR (`studies/research_*.py`, `step4_*.py`, `step2_*.py`, `phase5_*.py` and their `studies/results/*.json`) are listed in DRR §12 and in the inventory's "Script / result file" column; they are not repeated here.

## 8. Where each subject is covered

| Subject | Main documents (sections) |
|---|---|
| Problem statement and current system | `00_project_brief.md`; `README.md`; `PROJECT_REVIEW.md` §1–3; `research/MASTER_RESEARCH_REPORT.md` §1 |
| Measured results of record | `NEXT_STEPS_RESULTS.md`; `PLAN.md` §5–9 (Phases 0–4); `PHASE5_PLAN.md` §11; `prior_ideas_inventory.md` §5 |
| Anatomy of hidden error (wrong layer = in-plane drift) | DRR §2; `deep_sft_isometry.md` Facts 1–10; `own_diagnostics.md` N3; gap round: `own_diagnostics.md` Gap round RESULTS (N3 on test_all and Tops) |
| Observability / what the observations contain | DRR §3; `own_diagnostics.md` N1, N2, N6, C2; `data_assimilation_model_error.md` §4; `distributional_dynamics_hybrid_filters.md` §C; `…math deep dive/observability_identifiability.md`; `research/MATHEMATICAL_ANALYSIS.md` §5 (Gramian); gap round: `gap_estimation_learning.md` (B) (Krener & Ide original, index = 1/√λ_min), Gramian on test_all in `own_diagnostics.md` Gap round RESULTS |
| Fundamental limits L1–L5 | `SYNTHESIS_SPINE.md` §A4; `research/MASTER_RESEARCH_REPORT.md` §4; `research/MATHEMATICAL_ANALYSIS.md` |
| Full-garment state (D2a) | `own_diagnostics.md` N7 and Gap round RESULTS (test_all, Tops); `SYNTHESIS_SPINE.md` §D; `research/POTENTIAL_SOLUTIONS.md` |
| Multi-model ensemble and diversity | NSR (multi-model section); DRR §5; `own_diagnostics.md` C1; `learning_world_models.md` Q4; `data_assimilation_model_error.md` §1; gap round: `gap_estimation_learning.md` (A) inference 8 and (C) negative correlation learning (its ρ = 0.6 arithmetic corrected in RESEARCH_EVIDENCE F28) |
| Distributional dynamics | `distributional_dynamics_hybrid_filters.md` §A; `learning_world_models.md` Q2; `research/POTENTIAL_SOLUTIONS.md` (D4); gap round: `gap_estimation_learning.md` (A) (Bocquet IEnKF-G full read) |
| Layer order, folding theory, non-crossing | `topology_folding_representations.md`; DRR §6; `…math deep dive/folding_combinatorics_topology.md`; `lit_cloth_occlusion.md` |
| Motion modes / carrier latents | `own_diagnostics.md` N8 (and N8 on test_all, Gap round RESULTS); `distributional_dynamics_hybrid_filters.md` §B; `cross_domain_deformable_tracking.md` §1–2 |
| Physics, friction, simulators, VR-Folding's physics | `physics_mechanics.md`; `physics_simulators_round2.md`; `own_diagnostics.md` N6 and verification note; `PLAN.md` §8 (Phase 3); gap round: `gap_simulators.md` (simulator accuracy, stacked contact, speed), `gap_tactile_friction_vrfolding.md` Q3 (friction data, Sülar Table 4 resolved) |
| Trackers, re-identification, coded cloth | NSR Step 2, 2e, 2f; `PHASE4_PLAN.md`; `lit_generative_and_trackers.md` Part B; `…estimation research/perception_tracking_sensing.md`; gap round: `gap_recent_and_datasets.md` Q1 (RoboTrack, PointZero, 2026 tracker titles) |
| Calibration and honest uncertainty | `PLAN.md` §5l, §6; `PHASE5_PLAN.md` 5a, 5c; `…math deep dive/filtering_calibration_math.md`; re-evaluation §1B; gap round: `gap_estimation_learning.md` (A) (SPPT-style spread for hidden particles; why RTPS/RTPP cannot help); `gap_recent_and_datasets.md` Q2 (ViTrust, a learned observation-trust counterpart of the sceptical gate) |
| Learned dynamics and training | `reports/Learned dynamics for hidden cloth.md`; `PHASE5_PLAN.md` §11; `learning_world_models.md`; gap round: `gap_recent_and_datasets.md` Q2 (TrackCast, GPWM, PointCast vs ParticleFormer on real cloth, LaGarNet); `gap_simulators.md` (HOOD/ContourCraft physics-loss training) |
| Smoothing, robust reports, update rules | `lit_filtering_theory.md`; DRR §4; re-evaluation §1H |
| Geometry, SfT, rigidity | `deep_sft_isometry.md`; DRR §4; `own_diagnostics.md` N1–N2 |
| Recent cloth literature and SOTA | `lit_recent_cloth_state.md`; `lit_recent_sweep_round2.md`; `deep_vrfolding_sota.md`; `clothatlas_2610.16293.md`; `research/LITERATURE_DATABASE.md` (§16 for gap-round sources); gap round: `gap_recent_and_datasets.md` Q1–Q2 (sweep to 4 Dec 2026) |
| Manipulation needs, active perception, touch, extra views | `manipulation_task_state.md`; `manipulation_round2.md`; `own_diagnostics.md` N4–N5 (N4 on test_all in Gap round RESULTS); gap round: `gap_tactile_friction_vrfolding.md` Q1–Q2 (tactile layer counting, De Gusseme and Doumanoglou failure counts, pi0.5 / Gemini 1.5) |
| Cross-domain analogues | `cross_domain_deformable_tracking.md`; `data_assimilation_model_error.md` §2–3; `…estimation research/cross_domain_ideas.md`; gap round: `gap_estimation_learning.md` (A) (weather-model SPPT/SKEB, Mitchell & Carrassi) and (C) (generative DA, diffusion amodal completion) |
| Datasets, ground truth, metrics, sim-to-real | `datasets_benchmarks.md`; `…estimation research/materials_datasets_tools.md`; `…math deep dive/analogous_tech_sensing.md`; `flatnfold_data_request.md`; gap round: `gap_recent_and_datasets.md` Q3 (availability checked 3 Dec 2026), `gap_simulators.md` Q2 (no simulated-vs-real multi-layer study) |
| Real-cloth evaluation (RGBench) | NSR real-cloth sections; `SDK_DESIGN.md` §4; gap round: `own_diagnostics.md` Gap round RESULTS (T-shirt model transfers to Tops in simulation, so the real-garment gap is sim-to-real) |
| Re-evaluation of all earlier ideas | `prior_ideas_inventory.md`; `research/PRIOR_RESEARCH_REEVALUATION.md` |
| Field map and relationships | `research/RESEARCH_LANDSCAPE.md` |
| Solution directions and roadmap | `SYNTHESIS_SPINE.md` §D–F; `research/POTENTIAL_SOLUTIONS.md`; `research/EXPERIMENTAL_ROADMAP.md`; DRR §10 |
| SDK | `SDK_DESIGN.md`; `research/MASTER_RESEARCH_REPORT.md` |
| Citation checking | `research_notes/verification.md`; `research/LITERATURE_DATABASE.md`; gap round: the four `gap_*.md` notes (venues confirmed: Tirumala IROS 2022; Krener & Ide opened; De Gusseme opened) |
| Replication of the own diagnostics (test set, unseen category) | `own_diagnostics.md` Gap round prediction and RESULTS; `studies/nd_gap_cpu.sh`, `studies/nd_gap_gpu.sh`; §7 gap-round table; `research/RESEARCH_EVIDENCE.md` A36–A43, B18 |
| VR-Folding recording software and settings (gravity, friction, pins, frame rate) | `own_diagnostics.md` verification note and N9; `gap_tactile_friction_vrfolding.md` Q4; `physics_simulators_round2.md` Q1 (gravity part wrong); `research/LITERATURE_DATABASE.md` PH-01, DB-01 |
| Model-error representation for a shared, unbiased hidden error | `data_assimilation_model_error.md`; `gap_estimation_learning.md` (A); `research/RESEARCH_EVIDENCE.md` C37, C38, B21, D24, D26 |

## 9. Duplicate or superseded material

**No empty placeholder files were found.** A search for `.md` files under 2 bytes outside `.git` returned nothing (3 Dec). The three folders in `research_notes/` named like the `reports/` files — `Cloth hidden state estimation research/` (6 notes), `Cloth hidden state math deep dive/` (6 notes) and `Learned dynamics for hidden cloth/` (3 notes) — are not placeholders: they hold the non-empty source notes from which the same-named reports were written (§6). They duplicate the reports' content at a lower level of synthesis, and their conclusions are superseded with the reports.

**Chains of supersession.** `INNOVATION_ROADMAP.md` → `IMPLEMENTATION_PLAN.md` → `PHASE5_PLAN.md` → `PROJECT_REVIEW.md` → `NEXT_STEPS_PLAN.md` → `NEXT_STEPS_RESULTS.md` / DRR → `SYNTHESIS_SPINE.md` and this package. `reports/Cloth hidden state estimation research.md` + `reports/Cloth hidden state math deep dive.md` → `reports/Hidden state of deformable objects research synthesis.md` → DRR. `REPORT.md` (Phase 0) → `PROJECT_REVIEW.md` scorecard. `ROADMAP_TO_PHASE7.md` → `NEXT_STEPS_PLAN.md`. `lit_recent_cloth_state.md` → `lit_recent_sweep_round2.md`; `manipulation_task_state.md` → `manipulation_round2.md`.

**Duplicated errors that travel between files.**

| Error | Files that carry it | Correct position |
|---|---|---|
| Real-tracker penalty double-counted in the SOTA comparison ("0.67" treated as simulated-tracker) | `deep_vrfolding_sota.md`; DRR §0 point 6 and §8.1; `00_project_brief.md` | 0.672 / 0.620 are real-tracker numbers (NSR, DRR §5); recompute with a VR-Folding-compatible score (re-evaluation J5, R3, R12) |
| "Gravity 3 m/s² for all tasks" in VR-Folding | `physics_simulators_round2.md`; motivation of `studies/nd_slip_acc.py` | −3 m/s² only at loading and in an automatic grasp routine, then −9.81 (`own_diagnostics.md` verification note); gap round: confirmed in the public code (`gap_tactile_friction_vrfolding.md` Q4, also corrected in the header of `gap_simulators.md`), but the repo is probably later than the recorder and N9 could not settle the recorder's gravity |
| "156 distinct ideas" | `prior_ideas_inventory.md` | 177 rows (re-evaluation R1) |
| Wrong-layer event split (53–69% vs 4–7% vs 58–66% all-wrong) | `lit_cloth_occlusion.md`, `deep_vrfolding_sota.md`, `lit_filtering_theory.md` | NSR Step 4: all-wrong 58–66% (inventory contradiction 32) |
| Hagedorn 2005 credited with the √(ρ + (1−ρ)/M) formula | `lit_filtering_theory.md` | Not in that paper (`verification.md`); generic formula (`own_diagnostics.md` C1) |
| Six wrong citation identifiers | `lit_filtering_theory.md` | Corrected in `verification.md` §1a |
| 2608.19490 cited as laundry-folding evidence | `manipulation_task_state.md` | Not a folding study (`manipulation_round2.md`) |
| Unobservability index written as 1/λ_min and condition number as λ_max/λ_min (gap round) | `research/MATHEMATICAL_ANALYSIS.md` §5.2; `distributional_dynamics_hybrid_filters.md` (C); `data_assimilation_model_error.md` §4 | 1/√λ_min and √(λ_max/λ_min) per Krener & Ide (`gap_estimation_learning.md` (B)); §5.5 numbers unaffected |
| "ρ = 0.6 would give about −17%" (gap round) | `gap_estimation_learning.md` (C) inference 3 | −14.4% with M = 3 (`research/RESEARCH_EVIDENCE.md` F28) |
| Sülar Table 4 ranges quoted two ways (gap round) | `physics_mechanics.md` (takeaway vs table) | both real: per-direction columns µs 0.57–1.14 / µk 0.12–0.72, mean columns µs 0.67–1.14 / µk 0.15–0.70 (`gap_tactile_friction_vrfolding.md` Q3) |

**Stale headers.** `PHASE4_PLAN.md` and `PHASE5_PLAN.md` say "plan only, nothing run yet"; `IMPLEMENTATION_PLAN.md` says "nothing here is implemented yet"; `NEXT_STEPS_PLAN.md` and `NEXT_STEPS_RESULTS.md` say later steps "have not started". In each, the body records results that supersede the header (inventory contradiction 20).

**Truncated or partial documents.** `deep_sft_isometry.md` refers to a §5.5 that does not exist (contradiction 30). `deep_vrfolding_sota.md` marks some sections "(in progress)". `clothatlas_2610.16293.md` is a partial read (HTML cut off in §V-B).

**Superseded result files.** `studies/results/nd_cover_run1_abovebug.json` (wrong vertical direction; replaced by `nd_cover.json`). `studies/results/nd_views.json` uses splat radius 0.6, whose top-view false-visible floor is 0.29–0.31; the calibrated reading uses `nd_views_r1.0.json`.

**All 45 inventory contradictions and 13 newly found ones**, each with its resolution, are listed in `research/PRIOR_RESEARCH_REEVALUATION.md` (final section).

---

## 10. Interdisciplinary technology round (3 Dec 2026, late)

| Path | Content | Status |
|---|---|---|
| `research/INTERDISCIPLINARY_RESEARCH.md` | Fields outside DOM research: what each knows, principles, what transfers and why not | Current (N10 rows in body partial; see notice at top) |
| `research/TECHNOLOGY_DISCOVERY.md` | Catalogue of 169 technologies with maturity class, specs, cost, fit to the core bottleneck; ranked top 15 | Current (notice at top) |
| `research/TECHNOLOGY_TRANSFER_ANALYSIS.md` | 15 detailed transfers with compatibility checks and validation experiments | Current |
| `research/COMPLETE_DOM_ARCHITECTURE.md` | Six complete architectures (A1–A6), interfaces, timing, reuse map, staged path | Current (notice at top) |
| `research/SYSTEM_BOTTLENECKS.md` | Lifecycle components, bottleneck table, dependencies, project-specific bottlenecks | Current (notice at top) |
| `research/INNOVATION_OPPORTUNITIES.md` | 19 testable hypotheses (I-1..I-19) ranked by value × probability / cost | Current (notice at top) |
| `research/ENGINEERING_FEASIBILITY.md` | Latency budgets, measured filter profile, data rates, bills of materials, scaling | Current |
| `research/CROSS_DISCIPLINARY_EXPERIMENTS.md` | 25 transfer experiments (X-01..X-25; X-01..03 done), dependency graph, decision tree | Current |
| `research_notes/DOM interdisciplinary technology discovery/` | Brief, 8 researcher notes, own_experiments.md (N10–N12), SYNTHESIS_SPINE.md | Source notes |
| `studies/nd_reveal_rate.py`, `nd_beacons.py`, `nd_layercount.py`, `nd_feas_profile.py`, `nd_feas_calc.py` (+ `results/nd_*.json`, logs) | N12 reveal rate, N10 beacons in the full EnKF, N11 layer-count image, filter timing profile, feasibility arithmetic | Results final |

Where each subject is covered (this round): technologies by field → INTERDISCIPLINARY_RESEARCH / TECHNOLOGY_DISCOVERY;
how to adapt them → TECHNOLOGY_TRANSFER_ANALYSIS; whole-system designs → COMPLETE_DOM_ARCHITECTURE; what blocks
deployment → SYSTEM_BOTTLENECKS; testable new ideas → INNOVATION_OPPORTUNITIES; costs, timing, hardware →
ENGINEERING_FEASIBILITY; experiments → CROSS_DISCIPLINARY_EXPERIMENTS (complements EXPERIMENTAL_ROADMAP);
headline summary → MASTER_RESEARCH_REPORT §17.
