# Continuation: what this investigation did not finish

Written 3 Dec 2026 at the end of the research run. Read with `MASTER_RESEARCH_REPORT.md` §14 and
`RESEARCH_INDEX.md`. This investigation is **not exhaustive**. This file lists exactly what remains, in priority
order, so the next session can start without re-reading everything.

## 1. Experiments proposed but not run (highest value first)

Full designs, predictions and pass rules are in `EXPERIMENTAL_ROADMAP.md`.

| # | Experiment | Why first | Cost |
|---|---|---|---|
| 1 | **Whole-garment state inside the full 48-member filter** (D2a): filter state = all template particles; never-seen particles initialised from the flat template. Pre-registered pass: ≥ 3% better on VR start (dev 70), VR-mid not worse. | Strongest cheap lead (N7: −6.7% VR start in a perfect-observation rollout), but found post hoc and never run in the filter with a real tracker | ~0.5 day (touches `perception/data/vr.py` node selection, metrics must still score tracked particles) |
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

Each note's "Gaps" section has the full list. The most decision-relevant:
- **Simulators:** C-IPC, DiffCloth, Warp/Newton cloth, ARCSim, MPM cloth, Spring-Gaus on cloth, reduced-order and
  neural-subspace cloth models (`physics_simulators_round2.md`).
- **Real fabric data:** knit-on-knit friction at 1–5 Pa; fabric-on-table friction; any measurement of slip between
  stacked garment layers during handling (none found).
- **Estimation:** SPPT/SKEB, relaxation-to-prior-spread, Houtekamer 2009, Brajard, Bonavita & Laloyaux 2020; the
  original Krener & Ide 2009 Gramian paper (formula verified only through two secondary sources).
- **Learning:** HOOD, ContourCraft, GausSim on cloth, SDA successors, amodal diffusion completion, negative
  correlation learning formula (unverified).
- **Manipulation:** De Gusseme et al. 2025 (SAGE 403), Doumanoglou T-RO 2016, tactile papers beyond abstracts,
  Gemini Robotics 1.5, the pi0.5 paper; pi0 / pi0.6 numbers were read from bar charts (approximate).
- **Recent preprints:** the Sep–Dec 2026 arXiv sweep was cut off (did not reach 1–4 Sep for "cloth"); TrackCast
  (2611.37954), ViTrust (2611.28815), GPWM (2611.08338), PointCast (2609.28393), LaGarNet (2611.37632) were read at
  abstract level only. ClothCastBench release link not found.
- **Data:** link status for ClothesNet, 4D-DRESS, ActorsHQ, cloth-var not checked.

## 3. Open inconsistencies to resolve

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
