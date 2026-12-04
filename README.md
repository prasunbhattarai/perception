# Perception: Hidden-State Estimation for Deformable Objects

Research code for estimating the **hidden (occluded) parts of cloth** during manipulation, and how sure the estimate is. It is the first building block toward a deformable-object-manipulation testing system / SDK.

The system combines three parts:
- **ParticleFormer**, a learned particle dynamics model (re-implemented from Huang et al., CoRL 2025);
- **an ensemble Kalman filter** with covariance localisation on a surface graph;
- **a surface graph**: kNN, or CČC (Cylinder-Čech Complex, re-implemented from Hu et al., IJRR 2026).

Uncertainty is calibrated afterwards with quantile recalibration.

## Use it: the testing system (start here)

`perception run <recording>` turns a recorded cloth-manipulation run into a report, scores and a viewer page, including
the hidden parts of the garment and how sure the estimate is. Guide: [`docs/TESTBENCH.md`](docs/TESTBENCH.md).
Recording format: [`docs/RECORDING_FORMAT.md`](docs/RECORDING_FORMAT.md). Version 0.1, research grade, T-shirts validated.

```
pip install -e .[viewer]
perception convert rgbench --all          # the 36 real robot folds, as recordings
perception batch bench/recordings --open  # run, score and summarise them
```

## Repository layout

| path | what |
|---|---|
| `perception/` | **the product**: `sdk/` (estimator), `testbench/` (recordings, scores, reports, `perception` command), and the filter / models / harness they run on |
| `tests/` | SDK, testbench and acceptance tests |
| `docs/` | testbench guide, recording format; `docs/history/` = earlier plans and reports |
| `tools/`, `examples/` | viewer tool, SDK example |
| `research/`, `research_notes/`, `reports/` | research reports and notes (findings: `research/FINDINGS_SUMMARY.md`) |
| `studies/`, `experiments/` | research experiment scripts and results (not part of the product) |
| `bench/` | your recordings and runs (not in git) |

## Documents

| File | Content |
|---|---|
| [`REPORT.md`](docs/history/REPORT.md) | Full investigation report: methods, results, novelty, recommendation |
| [`PLAN.md`](docs/history/PLAN.md) | Detailed experiment log: every phase, every number |
| [`INNOVATION_ROADMAP.md`](docs/history/INNOVATION_ROADMAP.md) | Research roadmap for the next generation of the system (not yet implemented) |
| [`IMPLEMENTATION_PLAN.md`](docs/history/IMPLEMENTATION_PLAN.md) | Detailed experiment plan: factors, interaction hypotheses, factorial designs, sample sizes, compute budget |

## Headline results (26 Nov 2026)

| Dataset | Full system vs prior work (Hu et al.) | Notes |
|---|---|---|
| Own simulator (folding, gripper) | **−24% hidden-part error** | p < 1e-11 |
| VR-Folding (201 T-shirts, human folding) | **−67% hidden-part error** | p < 1e-5 |
| DOT (real hanging cloth, no actions) | prior work better | out of scope; see REPORT |

- Quantile recalibration gives near-exact coverage at every confidence level on held-out simulator and VR-Folding data.
- It does not transfer across DOT sequences.

## Harness package (`perception/`), Phase 0

This is a clean, switchable re-implementation of the winning system and its baselines. It is the foundation of the SDK.

```
perception/
  data/        episode schema + adapters: sim.py, vr.py, dot.py
  models/      particleformer.py (PFS, PF2), wrm.py (Hu et al. interpolation)
  filters/     enkf.py (localised EnKF), hu_kf.py (Hu et al. KF), transitions.py
  graphs.py    kNN / CČC / radius graphs, geodesics, GMRF covariance, Gaspari–Cohn taper
  metrics.py   per-frame metrics + hidden-particle event log (for calibration)
  harness/
    config.py  one switch per factor + validity rules (IMPLEMENTATION_PLAN.md §2)
    seeds.py   legacy (exact replay of the 26 Nov runs) | crn (common random numbers)
    runner.py  run a config -> per-episode rows + event logs
    store.py   harness_results/<run_id>/ {config, rows.jsonl, events.npz, meta}; index.jsonl
    analysis.py paired tests, 2x2 interaction classifier (S+/R/A-/none), BH/Holm, sample size
    design.py  full / fractional factorial designs (+ resolution), config generation
tests/acceptance.py   reproduces the 26 Nov numbers within ±1% (legacy mode)
harness.py            CLI launcher
```

**Usage:**
- `python -I harness.py my_configs.json` runs one or more configurations (a JSON list of `Config` fields). Identical configurations are cached.
- `python -I tests/acceptance.py` re-checks that the harness reproduces the reference results.

## Code (`experiments/`)

| Script | Purpose |
|---|---|
| `data_stats.py`, `prep_dot.py` | DOT loading, quality checks (glitches and duplicates), clean packaging |
| `pilot_filter.py` | Pilot: KF / graph prior / inextensibility EKF under synthetic occlusion |
| `hu_ekf.py` | Re-implementation of Hu et al.'s WRM + EKF (P1) |
| `ccc.py` | CČC, kNN and radius graphs; edge-quality study |
| `pf_dynamics.py`, `pf2_dynamics.py` | ParticleFormer-style models on DOT (P2) |
| `cloth_sim.py` | Position-based-dynamics cloth simulator: gripper, folds, top-down z-buffer visibility (P4) |
| `p5_ccc.py` | CČC vs simple graphs on folded cloth (P5) |
| `pf_sim.py` | ParticleFormer on simulated data with gripper actions |
| `p6_combined.py`, `p6_significance.py` | Combined system (EnKF + localisation) and paired significance tests (P6) |
| `vrf_index.py`, `vrf_fetch.py`, `vrf_convert.py`, `vrf_pipeline.py`, `vrf_ccc_tune.py` | VR-Folding: byte-range partial download of the 138 GB archive, conversion, training, testing |
| `dot_combined.py` | Combined system on real DOT cloth (20 training sequences) |
| `calibrate.py` | Global, τ-bin and quantile recalibration |

Results (JSON plus logs) are in `experiments/results/` and `experiments/results_*_log.txt`. The small trained models are `experiments/results/*.pt`.

## Data (not in the repo; obtain or regenerate)

| Data | How to get it |
|---|---|
| **DOT** cloth C01–C30 (CC0) | GMU Dataverse doi:10.13021/orc2020/XXLVXM. Put C01–C10 in `C01-10/` and C11–C30 in `data_dl/`, then run `python -I experiments/prep_dot.py experiments/data/dot_clean.npz C01-10 data_dl/C11-20 data_dl/C21-30` |
| **Simulator** | `python -I experiments/cloth_sim.py experiments/sim/train.npz 800 1` (val: 100 episodes, seed 2; test: 100 episodes, seed 3; test_big: 400 episodes, seed 4) |
| **VR-Folding extra test** | `vrf_fetch.py <index> data_dl/vrfolding/videos_extra Tshirt 240 1`, then `vrf_convert_extra.py data_dl/vrfolding/videos_extra experiments/vr` (gives `test_extra.npz` and `test_all.npz`; garments disjoint from train/val) |
| **VR-Folding** (MIT) | `vrf_index.py` (needs archive parts z265–z268 and .zip), then `vrf_fetch.py <index> data_dl/vrfolding/videos Tshirt 200 0`, then `vrf_convert.py data_dl/vrfolding/videos experiments/vr` |
| **Coltraro et al.** mocap (CC BY-SA 4.0) | https://zenodo.org/records/14644526 |

**Known DOT issues:**
- C09, C18, C19, C28 and C29 have corrupted ground truth.
- C29 = C09, C30 = C16 and C28 = C19 are exact duplicates.

## Environment

- Windows 11, Python 3.12, NVIDIA RTX 4050 Laptop GPU (6 GB).
- Packages: `torch` (CUDA), `numpy`, `scipy`, `open3d`, `opencv-python`, `matplotlib`, `numcodecs`.
- Run scripts with `python -I` from the repo root.
