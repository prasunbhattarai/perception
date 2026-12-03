# Synthesis spine — interdisciplinary technology round (coordinator, 3 Dec 2026)

Writers: expand from the notes in this folder (00_brief, hardware_mechanisms, sensing_instrumentation,
textile_garment_industry, control_automation_fieldrobotics, biology_human_manipulation, computing_software_systems,
medical_scientific_emerging, complete_systems_bottlenecks, own_experiments) and from the earlier package
(D:\Perception\research\MASTER_RESEARCH_REPORT.md §0, §4, §16). Stay consistent with this spine; where the notes'
evidence contradicts it, say so explicitly.

## 1. The cross-field answer to the central question
- **No non-contact technology in any field examined locates points of cloth buried under folds** at useful speed,
  cost and safety: terahertz resolves 0.1 mm sheets but costs ≥ €100k and needs 6–25 s per garment (raster); CT takes
  hours; 60 GHz radar has ~3.75 cm range resolution (10–100× too coarse); UWB < 10 cm ranging / < 30 cm 3-D, RFID
  ~cm–30 cm and one tag per garment; NLOS/SPAD, eddy current, quantum sensing: not applicable
  (medical_scientific_emerging, sensing_instrumentation).
- **Only instrumenting the garment works:** electromagnetic trackers (NDI Aurora V3: 0.70 mm RMS cube / 1.10 mm dome,
  up to 32 five-DoF coils as small as 0.3 × 2.5 mm, 40 Hz; degraded near metal; price not found). Conductive-yarn
  capacitive textiles: ~1 cm on 22.5 cm patches (lab). These are test-kit / ground-truth instruments, not deployment
  sensors.
- **Every working industry removes hidden state instead of estimating it** (textile_garment_industry,
  hardware_mechanisms, control_automation_fieldrobotics, complete_systems_bottlenecks):
  standardise items; singulate by gravity / hanging; find two corners and clamp; constrain the sheet (vacuum tables,
  roller tables, tension on rollers — "constrain then sense", "measure tension, not shape"); temporarily stiffen the
  fabric (Sewbo / Siemens PVA, < $0.10 per shirt); RFID for identity; photocells and a reject path; a human at the
  hardest step (JENSEN feeders 1,200–1,500/h human-assisted vs ≤ 600/h fully automatic; Inwatec THOR 1,200–1,500/h;
  Kannegiesser 700–1,200/h vs research folding 30–40/h and learned policies ~54–157/h; Dyna napkins ~30/h at 99.4%
  (company claim)). Consumer products that tried general garment folding failed (Laundroid bankrupt 2019, ~$20M debt,
  up to 10 min/shirt; FoldiMate closed 2021, required user pre-clipping); 2026 consumer robots use remote human
  operators (Weave Isaac $7,999; 1X NEO $20,000 "Expert Mode").
- **Composites "log each layer before it is covered"** (laser profilometry per ply) is the closest industrial answer
  to buried layers — but works because covered plies are pinned (tack + vacuum); garment layers move.
- **Radiotherapy surrogate-driven motion models** are a formal analogue (hidden internal motion predicted from a
  visible surrogate; ~1 mm with p95–p99 3.4–5.1 mm) — they work because breathing is low-dimensional and correlated
  with the surface, which our Gramian shows buried cloth is not. What transfers is the ARCHITECTURE: intermittent
  direct re-measurement + model refit, and planning with a safety margin over the uncertainty.

## 2. What this means: two different systems
- **Deployment DOM system** (a robot doing the task): should be visibility-first and hidden-state-avoiding, with
  hardware that removes ambiguity (single-ply grippers: Coanda > 99% single-layer separation, hybrid 95–100%;
  electroadhesion > 80% but humidity-dependent; tactile layer count at the grasp: 1 layer 0.999 / 2 layers 0.866 /
  3 layers 0.478; tactile grasp checks 98.8–99.7%), confidence gating, reveal / flatten actions between fold strokes
  (own N12), failure detection and recovery. The explicit belief state (our EnKF) is valuable as a confidence and
  short-horizon prediction source, not as a full-state oracle.
- **Testing / evaluation system** (the project's stated goal: a DOM testing SDK): the unmet need across the field is
  REAL hidden-state ground truth. No public real dataset has folds + actions + hidden-layer ground truth; no simulator
  has been validated on real stacked cloth. An instrumented test-kit garment (EM coils sewn in; optionally UV/IR
  markers for visible re-identification; a light table; multi-view cameras) + task-level metrics is a capability
  nobody offers. This may be the project's strongest contribution: measurement, not estimation.

## 3. Own experiments (own_experiments.md)
- N12 reveal rate: keeping buried-cloth excess error under ~4 cm needs a reveal about every 2 s (29/min) — impossible
  mid-stroke; at ~8 cm tolerance 80–90% of episodes need none. Reveals are a between-stroke verification step.
- N10 beacons (EM-class through-occlusion points in the full EnKF) and N11 backlit layer-count image: see
  own_experiments.md for results (writers of feasibility / transfer / experiments documents must read the final numbers
  there).

## 4. Architectures to present (COMPLETE_DOM_ARCHITECTURE)
A1 visibility-first reactive pipeline (industry + working robots); A2 belief-gated pipeline (EnKF spread → confidence
gate → act / reveal / regrasp; supervisor = runtime-assurance Simplex pattern); A3 instrumented test bench (EM coils +
light table + multi-view + tactile gripper) producing ground truth and task metrics; A4 VLA proposer + explicit
estimator as gate/critic (no VLA fits a 6 GB GPU with the tracker; pi0 > 8 GB); A5 process-redesigned cell (constrain
the cloth: suction table, folding board, pinned folds, temporary stiffening). Multi-rate execution in all (EnKF
predict ≥ 30 Hz, tracker + update 5–10 Hz, servo loop on a real-time controller); laptop sequential budget 87–279 ms
per frame (3.6–11 Hz).

## 5. Innovation opportunities (prior-art basis = the notes' searches)
- Filter spread as a supervisory trigger for reveal/flatten actions (no cloth paper found).
- Filter innovation ("surprise", efference-copy principle) for grasp-failure and tracker-failure detection (none found
  for cloth; force-based failure detection AUROC > 0.96 for cabling/screwing but 0.14–0.37 for subtle polishing).
- Log-at-covering prior: freeze a layer's estimate at the moment it is covered (composites practice) — test whether it
  beats the learned forecast for buried patches that do NOT move.
- EM-instrumented test-kit garment and benchmark with real hidden ground truth (none exists); also the first way to
  validate cloth simulators on real stacked cloth.
- Task-relevant observability (optimal-feedback-control principle): which unobservable directions affect the task
  outcome; estimate only those.
- Sewing-pattern (DXF / GarmentCodeData) templates as landmarks for re-identification and as material/panel priors.
- Knit/woven + friction-class priors (not bending, which is below our resolution).

## 6. Bottlenecks (SYSTEM_BOTTLENECKS)
Fundamental: buried-cloth state from cameras (L1); layer count beyond 2 at a grasp (touch 0.478 for 3 layers); real
cloth stochasticity. Engineering: grasp reliability / single-ply separation; speed (research 30–157/h vs industry
600–1,500/h); recovery; evaluation (no real hidden ground truth); cost; generalisation across garments (mixed:
simulation transfers across categories, real does not — MASTER §16).
