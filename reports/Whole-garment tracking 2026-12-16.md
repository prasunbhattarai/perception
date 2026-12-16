# Whole-garment tracking: round summary (13–16 Dec 2026)

Detail and every table: `reports/NEDO assessment 2026-12-13.md` §13.5–13.13.

**Units and terms:**
- Errors are in cm, mean per frame, on moving frames only.
- A3 and A5 are the share of frames whose mean error is under 3 cm and 5 cm.
- "sp" means spacing: the typical distance between neighbouring tracked particles.

**Setting:** the realistic one.
- Hands come from the vision hand tracker.
- Models are trained with hand noise.
- Tracking uses TAPNext++ with the sceptical gate.
- Depth is perfect, as in every official number here.

## 1. What changed

Before this round, the system tracked only the particles visible at the first frame, about half the garment. It filled in the rest by skinning (LBS). This was never measured before: on the official test, 75% of the particles hidden at the start become visible later, and those observations were thrown away.

The new system starts a tracker on hidden cloth when it comes into view. It also retrains the hidden-state model on whole-garment data (`acc_A1offN_wg.pt`).

## 2. Official test results (VR-Folding official test, 95 videos; each arm opened once)

| System | Whole garment | A3 | A5 | Start-visible points (EPFL's metric) |
|---|---|---|---|---|
| Before (start-visible tracking + LBS) | 2.81 | 64.2% | 87.6% | 2.35 / 73.5% / 91.3% |
| **Realistic: rule-A late trackers, no truth** | **2.32** | **74.7%** | **93.7%** | **2.18 / 77.0% / 94.6%** |
| Upper bound: late trackers at the true pixel | 1.78 | 87.1% | 98.0% | 1.81 / 86.8% / 97.6% |
| EPFL 2024 | — | — | — | 2.36 / 84.7% / 97.9% |

**Honest reading:**
- The whole-garment error is 17% lower than before: 2.81 → 2.32 cm. Per-video paired, that is −19.5% (p = 9e-16).
- On EPFL's points, our mean error is lower (2.18 vs 2.36).
- EPFL is still ahead on A3 (84.7% vs 77.0%) and on A5 (97.9% vs 94.6%).
- **So this is not a clean win over EPFL.**

## 3. Trying to close the gap to the upper bound (validation, 14 videos)

The rule-A realistic arm scores 2.06 cm on validation; the true-pixel bound scores 1.52 cm. Each attempt below was judged against a bar set before its run: ≤ −3% and p < 0.05.

| Attempt | Val whole | vs rule A | Result |
|---|---|---|---|
| Rules B / C (other thresholds) | 2.07 / 2.25 | +0% / +9% | A kept |
| Learned birth detector (AUC 0.905), thresholds 0.3 / 0.5 / 0.7 | 2.09 / 2.16 / 2.16 | +1% to +5% | not adopted |
| Query snapping to the nearest surface point | 2.02 | −1.7% (p = 0.042) | below the bar |
| Relabelling by trajectory fit (offline) | — | label error 0.71 → 0.69–0.72 sp | no gain, not run |
| Surface-only (normal-direction) update for late tracks | 2.08 | +0.9% (p = 0.17) | not adopted |

**Oracle ablation** (val, diagnostic): rule A plus one truth ingredient.

| Truth given | Val whole | Share of the gap recovered |
|---|---|---|
| Birth timing | 2.05 | 2% |
| Which particles are born | 2.04 | 4% |
| Both | 2.02 | 7% |
| **Query pixel** | **1.64** | **78%** |

**Conclusion:** the gap is where a late track sits relative to the particle it is labelled as. The whole-garment estimate is off by about 0.5 sp (median). Every truth-free placement or labelling method we tried inherits that error: snapping, relabelling, and the learned detector. Closing the gap needs information about **where on the garment** a newly visible point lies, which the estimate does not contain.

## 4. What would move the number next

1. **Garment-surface identity in the image.** A known printed pattern, markers or texture lets a newly visible point be identified directly, instead of guessed from the estimate. The oracle says this is worth up to ~0.4 cm on val. It is realistic for the staged real-world rig, but not for VR-Folding as provided.
2. **A better whole-garment estimate**, which would lower the 0.5 sp floor. The 9 Dec motion-model round found no realistic gains there.
3. **Real recordings.** Every number here uses perfect depth. Real depth noise must be measured before any claim outside the benchmark.

## 5. Machine note

The machine's memory commit limit is tight when Oracle, SQL Server, WSL or Java are running. Tracking jobs then fail with CUDA or numpy out-of-memory errors. The chains (`studies/wg*_chain.sh`) retry each step up to 5 times, and every step resumes.

## 6. Files

**Scripts:**
- `studies/wg_check.py`: all arms, the verdict and the test openings.
- `studies/wg_tracks.py`: true-pixel tracks.
- `studies/wg_train.py`: whole-garment hidden-model training.
- `studies/wg_fp.py`: filter-placed births (rules A/B/C/AS1, learned and oracle).
- `studies/wg_birth.py`: the learned detector.
- `studies/wg_snap.py`, `studies/wg_relabel.py`.
- `studies/e2_completion.py`: base estimates and LBS.

**Results:**
- `studies/results/wg_check.json`
- `wg_fp_calib.json`
- `wg_snap_diag.json`
- `wg_relabel_diag.json`
- `wg_birth/model.pkl`

The large regenerable outputs are git-ignored: `step2_wg*/`, `e2_estimates/` and `wg_birth/<split>/`.
