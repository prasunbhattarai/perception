# Next steps: results of Step 0 and Step 1a

Written 2 Dec 2026. Plan: `NEXT_STEPS_PLAN.md`. Covers Step 0 (measuring stick) and Step 1a (Tops as extra
training data). Steps 1b–1d have not started.

**Metric:** hidden error = median distance between estimated and true position of hidden points, in particle
spacings. **Lower is better.** cov95 = how often the truth falls inside the 95% range; target 0.95. Changes are
paired (same episodes), "wins" = share of episodes where the candidate is better, p = Wilcoxon signed-rank.

---

## 1. Summary

1. **The floor is the filter's own noise, on both protocols.** With perfect motion, cutting the process noise
   takes hidden error from 0.39 to 0.15 (VR-mid) and 0.32 to 0.14 (VR start). With perfect observations too, the
   floor is 0.07–0.08. About 80% of today's error is the motion model.
2. **A development set exists:** 70 T-shirt garments never trained on, both protocols. On it the current default
   scores what it scores on the test sets (VR-mid 0.705 vs 0.693, VR start 0.660 vs 0.659).
3. **More data is the new reference:** −5.0% (VR-mid) and −10.8% (VR start) on the dev set; on the full test sets
   −2.7% and −9.4%.
4. **Noise and model quality are coupled, as predicted.** Half noise hurts the old model (+0.9%, +2.5%) but helps
   the more-data model on VR-mid (−2.1%) and is neutral on VR start.
5. **Tops fail Step 1a.** Adding 673 Tops to the training data makes T-shirt tracking worse at all four settings
   (+1.4% to +3.4%). Dropped after one round, as the pass rule said.
6. **Parallel episode runs were tried and dropped:** slower than serial on this laptop.

**New reference for Step 1b–1d:** more-data model (672 T-shirts, no dev garments),
`experiments/results/pfvr_p5_train_tshirt_nodev.pt`. Noise: VR-mid q and growth ×0.5; VR start current.
Dev scores to beat: **VR-mid 0.656, VR start 0.589.** Step 1 pass rule (−10% VR-mid vs the current default
0.705) means VR-mid ≤ 0.634, i.e. a further −3.3% from the new reference.

---

## 2. Step 0a: floor diagnostic (complete)

First 12 episodes of each VR pilot subset; every member moved by the TRUE displacement (`studies/diag_floor.py`,
`studies/results/diag_floor.json`).

| Setting (perfect motion in all rows) | VR-mid | VR start |
|---|---|---|
| A. Default filter | 0.390 | 0.324 |
| B. A without the physics blend | 0.408 | 0.322 |
| C. B with small plain process noise (q 0.01, no growth) | 0.148 | 0.141 |
| G. C without the silhouette rule and reach caps | 0.148 | 0.134 |
| D. No filter, oracle observations | 0.157 | 0.157 |
| E. A with oracle observations | 0.287 | 0.263 |
| F. C with oracle observations | **0.077** | **0.069** |

**Reading:**
- Physics blend, silhouette rule and caps are not the cause (B, G ≈ A, C).
- Process noise is the cause (A → C).
- Simulated tracker errors cost about 0.06–0.10 at default noise (A vs E) and 0.07 at low noise (C vs F).
- With perfect motion and perfect observations the filter averages noise below the raw observation level
  (F 0.07 < D 0.16).
- Plan section 2.1 holds on both protocols. Direction D (shape priors for tracked points) has no support.

---

## 3. Step 0b: development set (complete)

- 70 garments held out at random (seed 20261201) from the 580 newly downloaded T-shirt garments.
  List: `experiments/vr/dev_garments.txt`. Data: `experiments/vr/dev.npz` (split name `dev`).
- 70 valid episodes per protocol, all with depth. Leak checks passed (no dev garment in train, val or test).
- Training set without them: `experiments/vr/train_tshirt_big_nodev.npz` (161 original + 511 new = 672 videos).
- Retrained on it (same recipe, 44 min): open-loop hid_err5 **0.377** vs 0.386 for the 742-garment model.
  Holding out 70 garments costs nothing measurable.
- Code change: `perception/data/vr.py` also searches `data_dl/vrfolding/videos_more/` for the raw mesh
  (depth camera). No val/test garment is there, so earlier results are unchanged.

---

## 4. Step 0c: parallel episode runs (tried, dropped)

- `perception/harness/parallel.py` runs a configuration's episodes in worker processes.
- 6 dev episodes: per-episode differences up to 0.4% vs serial (floating point; the workers change the thread
  count), and **slower**: 156 s with 3 workers vs 108–115 s serial. The run is bound by the shared GPU, not the CPU.
- Not used. All results here are serial and comparable with earlier phases. The file is kept for a machine with
  more GPU headroom.

---

## 5. Step 0d: reference runs on the dev set (2 noise settings)

`studies/step0_reference.py`, `studies/results/step0_reference.json`. 70 episodes per row. The ×0.25 setting was
dropped on 2 Dec to save time (the rule allows 2–3 settings). Change and wins are vs the current default at
current noise.

| Protocol | Model | Noise | Hidden error | Change | Wins | cov95 |
|---|---|---|---|---|---|---|
| VR-mid | current default (161) | current | 0.705 | | | 0.956 |
| VR-mid | current default (161) | ×0.5 | 0.711 | +0.9% | 46% | 0.952 |
| VR-mid | more data (672, no dev) | current | 0.670 | −5.0% | 76% | 0.963 |
| VR-mid | more data (672, no dev) | ×0.5 | **0.656** | **−7.0%** | 80% | 0.963 |
| VR start | current default (161) | current | 0.660 | | | 0.965 |
| VR start | current default (161) | ×0.5 | 0.677 | +2.5% | 16% | 0.963 |
| VR start | more data (672, no dev) | current | **0.589** | **−10.8%** | 86% | 0.969 |
| VR start | more data (672, no dev) | ×0.5 | 0.588 | −11.0% | 76% | 0.964 |

No blow-ups in any row.

**Noise coupling (more-data model, ×0.5 vs current):**
- VR-mid: −2.1% median, wins 59%, p = 0.08.
- VR start: −0.1% median, mean +1.5%.
- So VR-mid prefers half noise, while VR start is indifferent (mean slightly worse). Per-scenario presets
  allow both.

**Predictions vs outcome:**

| Prediction (written before the run) | Outcome |
|---|---|
| Current default on dev close to test level (VR-mid 0.65–0.72) | 0.705 / 0.660 ✓ |
| More data: VR start −5 to −10%, VR-mid −1 to −4% | −10.8% ✓ (edge); −5.0% ✗ (better than predicted) |
| Lower noise: little change for the current model | +0.9% / +2.5% ✓ (slightly worse) |
| More-data model gains more from lower noise | VR-mid yes; VR start no |

---

## 6. Phase 5 more-data finals (full test sets, 208 episodes each)

Run before this plan started; finished 1 Dec (`studies/results/phase5_final_data.json`). These models were chosen
on pilot subsets that are part of these test sets, so the numbers may be slightly optimistic (plan section 2.3).

| Set | Current default | More data (742) | Change | Wins | p | cov95 |
|---|---|---|---|---|---|---|
| VR-mid | 0.693 | 0.674 | −2.7% | 65% | 6×10⁻⁸ | 0.958 |
| VR start | 0.659 | 0.597 | −9.4% | 86% | 3×10⁻²⁷ | 0.968 |

---

## 7. Step 1a: Tops as extra training data (failed, dropped)

`studies/step1a_tops.py`, `studies/results/step1a_tops.json`.
- Data: 673 VR-Folding Tops videos, converted with the val/test leak check (`experiments/vr/train_top_new.npz`).
- Trained on 672 T-shirts + 673 Tops (1,345 videos, 69k windows), same recipe, 77 min.

**Prediction:** small effect; open-loop 0.36–0.39; dev VR start −3% to +1%, VR-mid −2% to +1%.
**Pass rule:** VR-mid ≤ +0.5% and one protocol better with wins > 55%, p < 0.05; cov95 0.93–0.97; no blow-ups.

Open-loop T-shirt hid_err5: 0.380 vs 0.377 (+0.8%). Dev set, paired vs the T-shirt-only model:

| Protocol | Noise | Tops + T-shirts | T-shirts only | Change | Tops win | p | cov95 |
|---|---|---|---|---|---|---|---|
| VR-mid | current | 0.686 | 0.670 | +2.4% | 37% | 0.047 | 0.955 |
| VR-mid | ×0.5 | 0.667 | 0.656 | +1.7% | 24% | 0.0007 | 0.955 |
| VR start | current | 0.597 | 0.589 | +1.4% | 33% | 0.001 | 0.969 |
| VR start | ×0.5 | 0.608 | 0.588 | +3.4% | 33% | 0.007 | 0.962 |

**Verdict:** fails (worse everywhere, significant at all four settings).
- Tops are a different garment shape. With the model size fixed, they appear to take capacity away from T-shirt
  motion.
- Following rule 2 there is no second round. Flattening shirts (plan 1a) are the remaining data option; they
  are T-shirts, so the shape argument does not apply.

---

## 8. Time: estimate vs actual (rule 5)

| Item | Estimate (×1.5 padded) | Actual |
|---|---|---|
| 0a finish floor diagnostic | ~20 min | ~25 min compute (but run twice after interruptions) |
| 0b dev set + retrain | ~2 h + 40 min | ~30 min build + 44 min retrain |
| 0c parallel runner | 2–3 h | ~40 min build + test; dropped |
| 0d reference runs | (not estimated separately) | 8 runs × 70 eps ≈ 2 h 15 min with a shared GPU |
| 1a Tops (convert, train, 4 dev runs) | ~1 h train + ~40 min runs | ~10 min convert, 77 min train, ~45 min runs |

- Wall-clock overran mainly because of a RAM crash on 1 Dec (more than two heavy jobs at once).
- Episodes run about 2× slower when two jobs share the GPU.

---

## 9. Next (not started)

- Step 1b: train with tracker-like observation errors (on the 672 T-shirt set).
- Then 1d (model as the motion step), then 1c (closed-loop training).
- Each is judged on the dev set against **VR-mid 0.656 (noise ×0.5) and VR start 0.589 (current noise)**,
  at both noise settings.

## 10. Files

| What | File |
|---|---|
| Dev split builder | `studies/make_dev_split.py` |
| Retrain without dev garments | `studies/step0_retrain_nodev.py`, log `studies/step0_retrain_nodev_log.txt` |
| Reference runs | `studies/step0_reference.py`, log `studies/step0_reference_log.txt` |
| Floor diagnostic | `studies/diag_floor.py`, log `studies/diag_floor_log.txt` |
| Tops test | `studies/step1a_tops.py`, logs `studies/step1a_tops_log.txt`, `studies/convert_top_log.txt` |
| Parallel runner (unused) | `perception/harness/parallel.py` |
