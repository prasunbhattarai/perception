# Plan, 8 Dec 2026: improve accuracy and confidence (user-approved order)

**Baseline** (R + resample 0.5, test_all 208 garments, TAPNext++ + sceptical): hidden 0.610 spacings (~2 cm), wrong layer 32.9%, cover95 0.85 (target 0.95).

**Steps**
1. **New untouched test set.** DONE: `studies/make_test2_split.py` built `experiments/vr/test_fold2.npz` (70 garments) and `train_nodev_v2.npz` (602 videos); the leak checks pass.
   - TODO: TAPNext++ replays for test_fold2, ~80 min.
   - TODO: retrain the baseline R0 on train_nodev_v2, ~30 min (`studies/acc_plan.py`).
2. **A1: train on the real tracker's mistakes** (real TAPNext++ outputs, not an imitation).
   - TAPNext++ on 300 training garments (`experiments/vr/train_a1_subset.npz`), ~5.5 h.
   - Then train A1 with replay observations, and test it once on test_fold2 against no model and against R0.
2b. **Benchmark on published VR-Folding metrics, alongside A1** (user, 8 Dec).
   - Per-frame all-point error (cm) and the share of frames under 3 cm and under 5 cm, recorded in the same test_fold2 runs (`hidden_model.BENCH`).
   - `python -I studies/acc_plan.py bench` prints the comparison table with GarmentTracking (3.88 cm / 85.8%) and EPFL 2024 (2.36 cm / 97.9%), caveats stated.
3. **C1 + C4 (confidence)**
   - C1: per-point uncertainty / layer-ambiguity from disagreement between the hypotheses.
   - C4: re-tune the online calibration to the 0.95 target with the model on.
4. **A2:** the model vetoes implausible reappearance claims.

**Rules:**
- Tune and select on dev / val only.
- Open test_fold2 once per finalist.
- Pre-set rule: wrong layer ≤ −10%; VR-mid hidden ≤ −3% (p < 0.05); start ≤ +2%; cover95 drop ≤ 0.03. Compare against both no model and R0.

## Stopped by the user (8 Dec ~05:50); nothing had saved yet

To resume, from the repository root:
```bash
# step 1a: test-set tracker outputs (resumable per garment)
STEP2_SPLIT=test_fold2 STEP2_TEXTURES=pattern .venv/Scripts/python.exe -I studies/step2_trackers.py run tapnextpp 70
STEP2_SPLIT=test_fold2 STEP2_TEXTURES=pattern .venv/Scripts/python.exe -I studies/step2_trackers.py obs
# step 1b: baseline R0 (resumable every 4000 steps)
.venv/Scripts/python.exe -I studies/acc_plan.py train R0
# step 2a: A1 tracker outputs on 300 training garments (after 1a; resumable)
STEP2_SPLIT=train_a1_subset STEP2_TEXTURES=pattern .venv/Scripts/python.exe -I studies/step2_trackers.py run tapnextpp 300
STEP2_SPLIT=train_a1_subset STEP2_TEXTURES=pattern .venv/Scripts/python.exe -I studies/step2_trackers.py obs
```

**Still to write:**
- the A1 sampler, which feeds the replay observations;
- the C1 / C4 code;
- the A2 veto;
- the test_fold2 verdict script.

**Robustness (done 8 Dec, uncommitted):**
- `tests/test_robustness.py`: 24/24 fault runs + capacity check PASS;
- `tools/gpu_guard.py`: temperature / RAM guard.
