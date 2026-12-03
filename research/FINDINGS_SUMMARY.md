# Findings summary: everything relevant from the research folder, in one place

Written 3 Dec 2026. Covers all three research rounds (independent investigation, gap round, interdisciplinary
round). Each item points to the document that holds the detail. Units: hidden error in particle spacings
(1 spacing ≈ 4 cm), lower is better. "dev" = 70 held-out T-shirts; "test" = 208 T-shirts. Pairs of numbers are
VR-mid / VR start. Simulated = computed on VR-Folding, not on real cloth.

---

## 1. What the problem really is

| Finding | Evidence | Where |
|---|---|---|
| The camera carries almost no information about how buried cloth moves: for 98% of hidden directions, visible cloth gives < 1% of the information a direct look would. No estimation algorithm can fix this; only better forecasts, new measurements or actions can | Observability Gramian on the learned model, dev 70 and test 208 (best possible precision from visible data: median 2.9 spacings) | MATHEMATICAL_ANALYSIS §5, MASTER §16 |
| The remaining hidden error is random scatter of ~14% of the distance the cloth was carried while hidden. It is not a bias (regression slope 0.97–0.99; rescaling gains 0%) | N3, dev and test | MASTER §3, §15 |
| "Wrong layer" error is mostly sideways drift of buried, carried cloth inside tight stacks (79% in-plane) | Earlier deep research, confirmed | MASTER §1 |
| Buried cloth is NOT carried by the cloth on top of it, nor rigidly with visible cloth | N1: copying visible motion 1.25 vs filter 0.84; N2: 2–11%; N6 | MASTER §3 |
| Layer order cannot be read from a top view: ambiguous in 26–85% of multi-fold states even with perfect tracking; seeing the fold history fixes it | Enumeration | MATHEMATICAL_ANALYSIS §6, MASTER §15 |
| Real cloth is not repeatable: identical robot actions give up to 118 mm spread; calibrated simulators miss real cloth by 37–94 mm | cloth-var preprint | MASTER §4 (L3) |
| The benchmark's buried-cloth physics is unknown (Unity + Obi; recorder settings not public; our gravity test inconclusive). No simulator has ever been checked against real stacked cloth | Code check, N9, gap notes | MASTER §16 |

## 2. What measurably helps (or would)

| Lever | Size | Status | Where |
|---|---|---|---|
| **Whole-garment state** (the filter today only estimates cloth visible at the first frame) | −6.7% / −5.4% / −7.9% on VR start (dev / test / Tops); −13 to −16% VR-mid (partly oracle start) | Single-model rollout only — **not yet tested in the full filter** | MASTER §3 (N7), §16 |
| Multi-model ensemble (3 motion models) | −7.7% VR-mid, −4.4% VR start (real tracker, dev) | Dev only — **not confirmed on test set**; likely ceiling −10 to −12% | MASTER §0, §15 |
| Sensors sewn into the garment (simulated EM-tracker points) | 4 / 8 / 16 points: −6.1 / −12.2 / −20.3% VR-mid; −1.7 / −7.8 / −15.2% VR start | Simulation; linear ~1% per point; go rule failed → test-kit instrument, not a fix | own_experiments N10, TECHNOLOGY_TRANSFER_ANALYSIS T1 |
| Observing newly revealed surface | −3% on top of whole-garment state | Simulation; below its go rule | MASTER §3 (N7) |
| Non-crossing (layer-side) constraint | realistically ~2–3% | Not built | POTENTIAL_SOLUTIONS D3a |
| GPU float32 port of the filter's correction step | ~16× faster (23–129 ms → 2.7–7.4 ms); tracker + filter 13–14.5 Hz | Not built | ENGINEERING_FEASIBILITY |

## 3. What was ruled out (do not spend more time here)

Smoothing / offline mode (ceiling −1.9%), bias correction and rescaling (no bias), copying visible or covering-layer
motion, rigid / ARAP extrapolation, tethers, more identity inputs to the motion model, robust / cluster point
estimates, score-based filter swaps, video foundation models as forecasters, backlit layer-count images (+3 / +6%
worse), radar / terahertz / X-ray / UWB / RFID for buried cloth, label-based material priors, bending priors (below
our resolution), running a large robot foundation model on the 6 GB laptop. Evidence: MASTER §4, §16, §17;
TECHNOLOGY_DISCOVERY "poor fit" list.

## 4. What the rest of the world knows

- No published method filters hidden cloth over time with calibrated uncertainty, or reports hidden-only error on
  real human motion. Closest: ClothCast (Nov 2026 preprint, layered depth + gripper-rigid prior, no uncertainty).
  (MASTER §2)
- Working folding robots avoid hidden state: they make the cloth visible first (fling, rotate, hang), act on visible
  features, act only when confident, and check grasps by touch. Grasp failures dominate their failure counts.
  (MASTER §2, SYSTEM_BOTTLENECKS)
- Industry removes hidden state: standardise, hang to singulate, clamp corners, hold flat or taut, stiffen fabric
  (Sewbo PVA < $0.10/shirt), reject path, human at the hardest step. 600–1,500 items/h vs 30–157/h for robots.
  Consumer folding products failed (Laundroid, FoldiMate); 2026 consumer robots use remote human operators.
  (INTERDISCIPLINARY_RESEARCH)
- Hidden state does matter when a planner uses it: visible-only 0.391 → estimated mesh 0.651 → true mesh 0.800
  (MEDOR). (MASTER §2)
- Touch counts layers at the gripper (1 layer 99.9%, 2 layers 86.6%, 3 layers 47.8%) but cannot sense buried cloth
  elsewhere. Single-ply grippers reach 95–100% separation in industry. (TECHNOLOGY_DISCOVERY)
- No public dataset — real or simulated, other than VR-Folding — has hidden-layer ground truth.
  (MASTER §9, §16)

## 5. What this means for the project

1. **The estimator is close to what the camera allows.** Big further gains from estimation alone are not available;
   the cheap remaining ones are whole-garment state, ensemble diversity, and speed.
2. **The project's strongest possible contribution is measurement, not estimation:** real ground truth for buried
   cloth (an instrumented test garment) plus task-level metrics. Nobody offers this, and it matches the goal of a
   DOM *testing* SDK. (COMPLETE_DOM_ARCHITECTURE A3)
3. **For a robot, the estimator's best role is a confidence signal** (act / reveal / regrasp), not a full-state
   oracle. (COMPLETE_DOM_ARCHITECTURE A2)

## 6. Corrections made along the way (so old numbers are not reused)

Our earlier "on par with state of the art" comparison double-counted the tracker penalty; non-crossing gain is
~2–3%, not 5–10%; the "3 m/s² gravity" claim was wrong; the unobservability index is 1/√λ_min; the "−17%" ensemble
figure is −14.4%; one towel-folding number in a note mixed table rows. (RESEARCH_EVIDENCE §F, CONTINUATION §3)

## 7. Ready-made plans

EXPERIMENTAL_ROADMAP (40 experiments for the estimator), CROSS_DISCIPLINARY_EXPERIMENTS (25 transfer experiments),
INNOVATION_OPPORTUNITIES (19 hypotheses), CONTINUATION (what is unfinished).
