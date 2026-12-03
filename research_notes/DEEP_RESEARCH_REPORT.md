# Deep research report — hidden cloth error (INTERIM, 3 Dec 2026)

Status: **interim**. The work was stopped by the user mid-program; this file saves everything found so far and the exact
plan for resuming. The final, fully detailed version will replace it when the program completes.

Setting for every number below: dev set (70 held-out T-shirts), today's best realistic setup (TAPNext++ tracker +
sceptical filter, current noise), VR-mid unless stated. Errors in particle spacings (1 spacing ≈ 4.1 cm).

---

## 1. Where the program stands

| Strand | State | File |
|---|---|---|
| Literature: generative priors + trackers | done (~30 papers) | `lit_generative_and_trackers.md` |
| Literature: filtering / estimation theory | done (from memory, **citations not web-verified**) | `lit_filtering_theory.md` |
| Literature: cloth occlusion (39 papers) | done | `lit_cloth_occlusion.md` |
| Deep dive: VR-Folding state of the art | done (all citing papers checked) | `deep_vrfolding_sota.md` |
| Deep dive: Shape-from-Template / isometry | **stopped before final summary**; report written incrementally (46 KB) | `deep_sft_isometry.md` |
| Own diagnostics on our data | 5 done, 1 stopped (see §3) | `studies/research_*.py`, `studies/results/research_*.json` |
| Experiments | multi-model ensemble **stopped mid-run**; learned refiner **prepared, not started** | §5 |
| Verification pass on citations | not started | — |

---

## 2. Main conclusion so far (changes how the problem is understood)

**The "wrong-layer" error is mostly buried cloth sliding sideways inside tightly stacked layers, not the filter
confusing layers.** (`studies/research_geom.py`, 70 garments)

| Hidden particle-frames | Mean error | In-plane share of squared error | Median gap to nearest other layer |
|---|---|---|---|
| "wrong layer" (38%) | 1.34 | **79%** | **0.70** |
| "right layer" | 0.53 | 76% | 0.80 |

- 83% of hidden particle-frames lie within 1 spacing of another layer; any in-plane slip of ~0.7 gets labelled
  "wrong layer". This is why every "which layer / which panel / which point is held" input failed today.
- Ensemble spread ≈ error (ratio 0.94 at wrong-layer events): the filter knows how unsure it is; it lacks information.

**The buried cloth is carried, not still** (`studies/research_diag.py`, VR-mid, 70 garments):

| Frames hidden | Share of hidden frames | Filter error | True movement while hidden (median) | Filter beats hold-last | Wrong-layer rate | Share of hidden error |
|---|---|---|---|---|---|---|
| 1–2 | 15% | 0.50 | 0.28 | 74% | 16% | 9% |
| 3–5 | 15% | 0.64 | 0.98 | 88% | 26% | 11% |
| 6–10 | 20% | 0.76 | 1.59 | 90% | 36% | 19% |
| 11–20 | 28% | 0.88 | 2.58 | 92% | 44% | 29% |
| 21–40 | 20% | 1.17 | 5.54 | 94% | 56% | 28% |
| 41+ | 2% | 1.64 | 7.68 | 93% | 65% | 5% |

The filter already follows most of the motion (it moves 2.6–5.5 spacings, error 0.9–1.2); the remaining error is the
residual 20–30% of that carried motion.

**Rules out, with data (all on 70 garments unless stated):**

| Idea | Result | Why it fails |
|---|---|---|
| Geometric median instead of mean (theory-optimal for Euclidean error) | +1.6% (worse) | ensemble is not a calibrated posterior; mean hedges |
| Coordinate-wise median | +1.7% | same |
| Ensemble smoother, realistic (filter's analysis at reappearance) | −0.1% | only 19% of hidden frames ever reappear |
| Ensemble smoother, **oracle** truth at reappearance | −1.9% overall (−26% on the 19%) | ceiling too low; smoothing/offline mode cannot fix this benchmark |
| Linear-ramp smoother | −0.1% | same |
| Hold-last / blends with hold-last | +71% to +379% | cloth moves while hidden |
| Oracle per-particle min(filter, hold-last) | −1.8% | ceiling |
| Rigid (Kabsch) extrapolation from visible tracked neighbours | coverage 0.1–14% | buried regions are far from any visible tracked particle |
| Same from BOTH panels, true positions (3-garment smoke) | 0.72 vs filter 0.70; selector −2% … +29% | filter already as good as local rigid geometry |
| Front/back "twin" particle as anchor (data only) | twin visible 18–24%; twin gap 1.2 > filter error 0.84 | meshes not vertex-aligned between panels |

Earlier today (NEXT_STEPS_RESULTS.md): dominant-cluster report +8…+22%; rest coordinates (2 rounds) and held-particle
input fail (oracle held 0.675 vs 0.672); tether constraints upper bound −4.4%.

---

## 3. Diagnostics run (scripts + results)

| Script | Question | Result file |
|---|---|---|
| `studies/research_diag.py` | estimator choice, error vs hidden time, smoother ceiling, hold-last | `research_diag.json` (VR-mid complete; VR start stopped at 10/70, not saved) |
| `studies/research_geom.py` | in-plane vs vertical error, layer gap, spread | `research_geom.json` |
| `studies/research_twin.py` | front/back twin as anchor | `research_twin.json` |
| `studies/research_arap.py` (+ `ARAP_TWO_PANEL=1`) | rigid extrapolation from visible neighbours | `research_arap.json` (2-ep smoke), `research_arap_two.json` (3-ep smoke) |
| `studies/step4_tether.py` | tether headroom | `step4_tether.json` |
| `studies/research_cross.py` | estimate on a VISIBLE layer? crossed through a layer? (literature ideas 1 and 5) | **stopped before results** — rerun first |

Hook added for these: `perception/filters/enkf.py` read-only `inspect_forecast(t, ens)` and `inspect(t, ens[, vis])`
(`ep.meta["inspect_vis"]`). No effect on normal runs.

---

## 4. Literature: key findings so far

**State of the art on VR-Folding (Shirt, Folding; per-frame mean over ALL vertices incl. visible), `deep_vrfolding_sota.md`:**
GarmentNets 6.40 cm · GarmentTracking (2303.13913) 3.88 cm · GaPT-DAR (CVPR 2025) 3.85 cm · Guided Deformation Prior
(2405.10934) **2.36 cm**. Nobody reports hidden-only error. Our rough all-vertex equivalent ≈ 1.8–2.3 cm with the
simulated tracker, ≈ 2.2–4.0 cm with a real tracker — **not like-for-like** (we exclude the never-seen back panel, one
camera vs four, no colour; VR-Folding cloth is green outside / orange inside, a free side cue for published methods).
To do: add a VR-Folding-compatible score (Dcorr, A3cm) to our evaluation.

**Consensus across the four reports:**
- Distance/structure constraints cannot separate layers (agrees with our tether result).
- No published method tracks layers over time or measures wrong-layer error; generative cloth estimators are per-frame.
- Better update rules (particle filters, mixtures, particle flow, EnSF, KalmanNet) reduce to the EnKF here because
  observations carry no information about hidden in-plane position (`lit_filtering_theory.md`).
- New information must come from: a learned prior over the hidden shape given history, identity from appearance
  (per-pixel canonical/panel coordinates), or a better tracker.

**Ranked candidates (merged, after our diagnostics):**

| # | Candidate | Source | Status / evidence |
|---|---|---|---|
| 1 | **Learned refiner**: network trained on the filter's own outputs (out-of-fold) to correct hidden positions (Euclidean loss) — targets the systematic carried-motion bias found above | theory report rank 4 (RTSNet/FlowEF family); NWP model-error correction | prepared (§5) |
| 2 | History-conditioned estimator (last 16–40 frames) as an EnKF pseudo-observation; flow-matching variant to seed members | generative report R1/R2; GarmentTracking; ClothAtlas | not started |
| 3 | Per-pixel canonical (u,v) + panel map from a small image net, assimilated as observation | VR-Folding SOTA report #1 (GDP 2405.10934 uses this) | not started; ~1 day |
| 4 | Fine-tune TAPNext++ on our cloth renders | generative report R3 | not started; biggest on plain cloth (+16–22% today) |
| 5 | Multi-model forecast ensemble | theory report rank 2 | **stopped mid-run** (`studies/research_mix.py`) |
| 6 | Side-memory non-crossing constraint | cloth report #1 (CDCPD2) | needs `research_cross.py` result first |
| 7 | Train the motion model through the filter (long hidden stretches) | generative R4 | note: a 10-step unroll alone gave no gain in Phase 5 |

Shape-from-Template deep dive: see `deep_sft_isometry.md` (stopped before its final summary; our own rigid-extrapolation
checks above already test its main algorithm family and find no headroom).

---

## 5. Exact resume plan

**Everything is resumable** (3 Dec, 13:00): per-episode caches in `research_cross.py` and `refine_data.py`, skip-if-done
+ atomic saves in `refine_folds.py`, per-epoch checkpoints in `refine_train.py`, run folders in `research_mix.py`.
One command runs the whole refiner chain from wherever it stopped: `python -I studies/refine_pipeline.py`
(log `studies/refine_pipeline_log.txt`; at most two heavy jobs at once).

Citation verification: done, `verification.md` (6 wrong identifiers in `lit_filtering_theory.md`, the Hagedorn
multi-model formula is not in that paper, BootsTAP fine-tuning gain is +1–2 AJ not +5–6; VR-Folding SOTA numbers
confirmed exactly). Learned-correction literature: gains 2–3% over well-tuned baselines, 10–30% over flawed ones;
use out-of-fold inputs, truth targets, no feedback first.

1. Rerun `studies/research_cross.py 70` (≈ 20 min) and `studies/research_mix.py run && ... table` (≈ 30 min).
2. Learned refiner (candidate 1):
   - `python -I studies/refine_folds.py 0` and `... 1` (≈ 20 min each): motion models trained on one half of the 672
     training garments, used on the other half (out-of-fold).
   - `python -I studies/refine_data.py fold <k> <mid|start>` for k = 0, 1: log filter outputs (simulated tracker) on
     the training garments; `... dev <sim|real> <mid|start>` for the evaluation sets. (Logger smoke-tested.)
   - Then write and train the refiner (inputs per particle: member mean, spread, filter-visible flag, frames since
     observed, last observed mean, velocity; gripper tokens; Euclidean loss on hidden particles). Evaluate
     reporting-only on dev, then as a pseudo-observation inside the filter.
   - Prediction (written before): −5% to −12% reporting-only on VR-mid. Pass rule: ≥ 3% better on VR-mid with the
     real tracker, paired p < 0.05, VR start not worse.
3. Finish the Shape-from-Template summary, run the citation verification pass on `lit_filtering_theory.md`.
4. Write the final detailed report (this file).
