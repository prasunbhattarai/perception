# Continuation: what this investigation did not finish

Written 3 Dec 2026 at the end of the research run. Read with `MASTER_RESEARCH_REPORT.md` §14 and
`RESEARCH_INDEX.md`. This investigation is **not exhaustive**. This file lists exactly what remains, in priority
order, so the next session can start without re-reading everything.

## 1. Experiments proposed but not run (highest value first)

Full designs, predictions and pass rules are in `EXPERIMENTAL_ROADMAP.md`.

| # | Experiment | Why first | Cost |
|---|---|---|---|
| 1 | **Whole-garment state inside the full 48-member filter** (D2a; rollout effect now replicated on test: −13.1% / −5.4%, and on Tops): filter state = all template particles; never-seen particles initialised from the flat template. Pre-registered pass: ≥ 3% better on VR start (dev 70), VR-mid not worse. | Strongest cheap lead (N7: −6.7% VR start in a perfect-observation rollout), but found post hoc and never run in the filter with a real tracker | ~0.5 day (touches `perception/data/vr.py` node selection, metrics must still score tracked particles) |
| 2 | Multi-model ensemble on the 208-garment test sets, plus cov95, plus **measured pairwise drift correlation of members** (tests the ρ ≈ 0.78 saturation prediction: M=6 → −9.7%, M→∞ → −11.8%) | Only passed method; dev-only so far | ~2 h |
| 3 | Non-crossing (layer-side memory) constraint | Passed its go-check (22–23% of hidden error) | 0.5–1 day |
| 4 | Task metrics in the harness: next-grasp-point error (N4: 40–47% of grasp targets hidden before contact), in-front rate, VR-Folding Dcorr / A3cm; recompute the SOTA comparison without the double-counted tracker penalty | Makes numbers quotable and task-relevant | ~2–3 h |
| 5 | Simple-fold parametric model fitted to VR-Folding ground truth: residual size | Decides whether a fold-structured state (D3 full) is worth building | ~0.5 day |
| 6 | Oracle motion-mode labels (N8 modes: static / hand-carried / dragged) fed to the forecast: headroom | Decides D9 | ~0.5 day |
| 7 | Empirical observability Gramian on the learned model; project the filter's hidden error on its near-null space | Formalises limit L1 | ~1 day |
| 8 | Second-simulator re-run of N1 / N6 / floor test (own PBD sim with real gravity and multi-layer pinch, or ClothCastBench if released) | All "buried motion" findings are Obi-conditional (L5) | days |
| 9 | Prepared learned corrector (`studies/refine_pipeline.py`, ~4 h compute) | Built and smoke-tested earlier; literature expects 2–3% | ~4 h |
| 10 | MEDOR-style "swap the state, keep the planner" test: our estimate vs truth vs visible-only inside a simple folding planner | The missing link between our metric and task success | ~2–3 days |

## 2. Literature not covered or not opened

**Gap round (3 Dec evening) closed most of the earlier list** (simulators C-IPC / DiffCloth / VBD-OGC / HOOD /
ContourCraft / ARCSim / reduced-order; the Sep–Dec 2026 arXiv sweep; TrackCast, ViTrust, GPWM, PointCast, LaGarNet;
Krener & Ide 2009; SPPT / SKEB / Mitchell & Carrassi; Bocquet–Finn–Cheng full text; FlowDAS, Appa, amodal completion;
NCL; DenseTact, RoTipBot, De Gusseme 2025, Doumanoglou 2016, pi0.5, Gemini Robotics 1.5; Rasheed 2020 friction;
Sülar Table 4; dataset link status). See `MASTER_RESEARCH_REPORT.md` §16 and the four `gap_*.md` notes.

**Still open:**
- Blocked: Whitaker & Hamill 2012 (RTPS formula unverified), Zhang et al. 2004, Houtekamer et al. 2009,
  Bonavita & Laloyaux 2020, Buizza et al. 1999 (AMS / Wiley); Rasheed TPAMI (cloth–cloth friction; HAL bot
  protection); Kilic & Okur 2019 (paywall).
- Not opened: MPM cloth (Jiang 2017 PDF 404), PhysGaussian thin shells, OGC full text, RGBench paper
  (arXiv 2511.06434: claims a measured real-garment simulation protocol — worth reading), SDA (Rozet & Louppe),
  Brajard 2020/2021 beyond abstracts, ViTrust / GPWM appendices (possible code), a FoldNet++ data shard (meshes?),
  cRVAE / PointZero / RoboTrack full numbers.
- Never found anywhere: knit fabric-on-fabric friction at 1–10 Pa; fabric-on-wood/laminate friction; any experiment
  on slip between stacked garment layers; any simulator validated on real stacked/folded cloth.
- The arXiv sweep is sampled, not exhaustive, where listing pages were truncated (fabric/textile/laundry all-field
  queries; ~4–9 Nov for "deformable").
- VR-Folding recorder settings: unknowable from public sources; N9 could not separate g = 9.81 (10 fps) from g ≈ 3
  (6 fps). Asking the dataset authors for the recording frame rate and Obi settings would settle it.

**Project data now used:** all diagnostics replicated on the 208-garment test set; N3 and N7 also on 70 Tops
(`own_diagnostics.md`, "Gap round RESULTS"). Not yet used in this research: RGBench real data, trousers and skirts.

## 3. Open inconsistencies to resolve

- **Simulator-in-the-loop towel numbers (arXiv 2606.24552):** `manipulation_round2.md` line 277 says "a better state estimator raises towel folding from 3/10 to 8/10" — this mixes rows. Its own table (lines 306–307): single-arm full system 9/10 vs weaker (DPM) estimator 6/10; dual-arm 8/10 vs 3/10 (3/10 single-arm is the base policy without MPPI). The master report's "9/10 → 6/10 and 8/10 → 3/10" is correct.

- **Non-crossing gain re-estimated downward** (`POTENTIAL_SOLUTIONS.md`, D3a): crossed estimates carry 22–23% of hidden
  error, but ~79% of wrong-layer squared error is in-plane, which side memory does not fix directly. Arithmetic
  suggests ~2–3% unless correct side memory also improves later in-plane forecasts. The earlier −5% to −10%
  prediction (DRR §10) is likely optimistic; keep the ≥ 3% pass rule and add the mechanism check.
- **Headline metric definition:** the code (`perception/metrics.py`) computes the median over episodes of each
  episode's time-averaged per-frame MEAN hidden error, not "median of per-episode medians" as the research brief
  (`00_project_brief.md`) said. All historical project numbers use the code's definition; the new diagnostics N1–N8
  use the mean over hidden particle-frames (stated in each table).

- Woven-cotton friction range: the master report quotes µs 0.57–1.14 / µk 0.12–0.72; the first-round physics hand-back
  summarised 0.67–1.14 / 0.15–0.70 (means vs individual values?). Check Sülar et al. 2013 Table 4.
- Real-tracker VR-mid mean over hidden particle-frames: 0.84 (research_geom) vs 0.818 (another run)
  (`PRIOR_RESEARCH_REEVALUATION.md` R9).
- `00_project_brief.md` and DRR §8.1 repeat the double-counted real-tracker penalty; DRR's "on par with SOTA" claim
  and its −5% to −15% prediction for the canonical map should be revised (R3, R12, R13).
- The VR-Garment code's settings are not confirmed to be those used to record the released VR-Folding data.
- `studies/results/nd_views.json` (if present) is the uncalibrated r = 0.6 run; use `nd_views_r1.0.json`.

## 4. Diagnostics written in this run (all on VR-Folding dev 70, ground truth / oracle)

`studies/nd_cover.py` (N1), `nd_pieces.py` (N2), `nd_shrink.py` (N3), `nd_task.py` (N4), `nd_views.py` (N5),
`nd_slip_acc.py` (N6), `nd_revealed.py` (N7), `nd_modes.py` (N8), `nd_fold_stamps.py` / `nd_fold_grid.py` (layer-order
enumeration, from the topology researcher), plus any `nd_math_*.py` written for `MATHEMATICAL_ANALYSIS.md`. Results in
`studies/results/nd_*.json`, logs in `studies/nd_*_log.txt`. None was run inside the full filter with a real tracker.

## 5. How to resume

1. Read `MASTER_RESEARCH_REPORT.md` §0 and §12, then `EXPERIMENTAL_ROADMAP.md` Stage 2.
2. Run experiment 1 above (D2a) first: it is cheap and decides whether the filter's state definition changes.
3. Keep the project's rules: prediction and pass rule written before each run; never more than 2 heavy jobs at once
   (15 GB RAM); VR-mid and VR start both reported; real-tracker numbers as the headline.


## 6. Interdisciplinary round (3 Dec, late) — what remains

- Documents complete (8). Five of them carry an "Update after writing" notice: their bodies show partial N10 rows;
  the final N10 table is in `research_notes/DOM interdisciplinary technology discovery/own_experiments.md`.
- Not done: vendor quotes (EM tracker price not found; most tactile sensors, grippers, industrial machines);
  lead times; the 25 experiments in `CROSS_DISCIPLINARY_EXPERIMENTS.md` except X-01..X-03 (= N12, N10, N11);
  the float32 GPU port of the EnKF update; profiling of the unexplained ~150–250 ms/frame in the harness (X-05).
- Researcher coverage gaps are listed at the end of each note in that folder (several numbers are from search
  excerpts only and are marked so).

## 7. Reproducibility finding (3 Dec, SDK work)
Normal GPU runs of the harness are NOT bit-reproducible: two runs of identical, unmodified code differed by up to
~1.3% per garment (e.g. 0.6606 vs 0.6689 hidden error; VR-mid dev episode 2), from non-deterministic CUDA kernels.
With `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, repeat runs are bit-identical
(`studies/sdk_determinism_check.py`), and the SDK refactor (enkf.run_iter, runner.make_transition/episode_iter)
reproduces the original code exactly in that mode. Paired comparisons over 70+ garments are robust to this noise;
single-garment differences below ~1.5% are not meaningful without deterministic mode.

## 8. Option B (software SDK) — status 3 Dec 2026, 21:30

Done and committed: `perception/sdk/` (streaming DeformableTracker; equivalence test passes: strict 1.8e-15, native
0.004 spacings), `tools/sdk_viewer.py` (interactive page per recording), task metrics, SDK refactor of the filter loop
(bit-identical in deterministic mode; acceptance quick 3/3 PASS).
Measured this evening (dev 70 unless stated; simulated tracker unless stated):

| Item | Result | Decision |
|---|---|---|
| Whole-object state | VR start −3.2% (p 8.5e-5); oracle VR-mid −7.2%; realistic folded start +50% | opt-in `whole_object=True` |
| GPU float32 update | accuracy −0.01% / −0.007% (real tracker); SDK speed 272–277 vs 267–285 ms/frame | opt-in, no speed gain |
| 3-model ensemble, 208 test garments | VR-mid −2.2% (72% better, p 3e-12); VR start −5.1% (74%, p 9e-16) | rule (≥ 3% VR-mid) failed; config override only |
| Model-error correlation (3 models) | ρ 0.71 / 0.72 / 0.81, mean 0.75 | √(ρ+(1−ρ)/M) over-predicts the gain (−8.7% vs −2.2%) |
| SDK speed, live tracker | 302 ms/frame (≈ 3.3 Hz) | profile physics + model next |
| Honesty on a real fold | 83% inside the 95% region (114 re-appearances) | under-covers; real-tracker effect |

Next candidates: profile the ~270 ms/frame (physics referee vs motion model vs Python overhead); package the SDK
(pyproject, checkpoint download); viewer pages for all 36 recordings (`tools/sdk_viewer.py --all`, ~1 h).

## 9. SDK speed and packaging (4 Dec 2026)

- NumPy's OpenBLAS defaulted to 12 threads and thrashed: a 270x270 solve took 190–290 ms vs 2.3 ms on 1 thread.
  `perception/__init__.py` now caps it (threadpoolctl; `PERCEPTION_BLAS_THREADS`). Acceptance checks ran ~5x faster
  (e.g. 116 s -> 22 s), 6/6 still PASS at 0.000%; SDK equivalence still PASS.
- Scripts were re-decompressing the whole recorded video on every frame (compressed .npz indexing); fixed.
- SDK filter time: 267–285 -> 71–75 ms/frame; with TAPNext++ ≈ 130 ms/frame (≈ 7.5 frames/s). gpu_update: no gain.
- Remaining cost: ~93% is the hybrid physics referee (`filters/pbd.py` HybridTransition: ~12 constraint iterations
  per frame of small GPU kernels; CUDA-graph replay is explicitly disabled for the hybrid, `"cuda_graph": False`).
  Next speed step: enable graph capture for the hybrid step and verify bit-identical output in deterministic mode.
- Packaging: `pyproject.toml` (perception-dom 0.1.0); T-shirt model shipped in `perception/sdk/models/tshirt_v1.pt`;
  wheel unpacked outside the repo gives exactly the repository's output (0.0 m). Tracker: PERCEPTION_TAPNET_DIR /
  PERCEPTION_TAPNEXT_CKPT.
- Viewer pages for all 36 RGBench recordings (`viewer/`, generated, git-ignored; `tools/sdk_viewer.py --all`). Over the
  31 runs in `studies/sdk_viewer_all_log.txt` (live TAPNext++): median 126 ms/frame; honesty check (share of
  re-appearing points inside their 95% region, target 0.95) median 0.78, range 0.63–0.90 -> the SDK's uncertainty is
  OVERCONFIDENT on real cloth, more so on non-T-shirt garments. Calibration on real data is an open item (the
  research ACI calibration is not part of the validated real-data configuration).

## 10. Both fixes done (4 Dec 2026)
- **Real-cloth overconfidence fixed:** online calibration (ACI from re-appearing points, start scale 1.52, gamma 0.1)
  is the SDK default. Held-out RGBench folds (garment-stratified split, both directions): 95% coverage 0.78 / 0.75 raw
  -> 0.95 / 0.95, every held-out fold >= 0.88 (`studies/sdk_calib.py`, `studies/results/sdk_calib.json`).
- **Physics step sped up:** CUDA-graph replay of the hybrid physics referee (`filters/pbd.py` HYBRID_GRAPH, default on),
  bit-identical to the eager path in deterministic mode on a real fold and 2 VR garments (max difference 0.0).
  SDK filter 71–75 -> 31–32 ms/frame; harness VR runs ~2x faster; end to end with live TAPNext++ 88.5 ms/frame
  (≈ 11 fps). Acceptance 6/6 PASS at 0.000%; SDK equivalence PASS.
- Remaining per-frame time is now mostly the tracker (~59 ms).

## §11 Testing system v1 (4 Dec 2026)

User decision: define the SDK and its usage first (testing system), then improve methods inside it. Built:
`perception/testbench/` (recording format `perception-recording/1`, converters rgbench/vrfolding, run scores, report.md/json,
viewer, batch + summary, compare) and the `perception` command (`pip install -e .[viewer]`). Docs: docs/TESTBENCH.md,
docs/RECORDING_FORMAT.md. Tests: tests/test_testbench.py (18/18 PASS). Old plans moved to docs/history/.
First batch (bench/runs, 46 runs, 0 failures; bench/ is not in git, regenerate with `perception convert rgbench --all;
perception convert vrfolding --dev 10; perception batch bench/recordings`):
- simulated T-shirts (10 dev, ground truth): hidden error median 2.73 cm (all 2.07); hidden 95% regions hold 0.84 of the
  truth while the truth-free honesty check says 0.97 -> uncertainty too narrow on simulated cloth; 7/20 hidden grasp
  targets > 5 cm off, only 4 grasps flagged risky; footprint ratio estimate 0.22 vs truth 0.29.
- real T-shirts (3): honesty 0.95, ~89 ms/frame. Real other garments (33, generic preset, experimental): honesty 1.00
  (regions too wide), 4/69 risky grasps.
Method-improvement targets measured by the tool: (1) sim overconfidence of hidden points / grasp-risk flag,
(2) non-T-shirt garments, (3) a fold-quality score calibrated against human ratings.
