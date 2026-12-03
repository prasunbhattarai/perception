# Own experiments for the interdisciplinary round (coordinator, 3 Dec 2026)

Data: VR-Folding (dev 70 / test_all 208 T-shirts). Positions in particle spacings (1 ≈ 4 cm). Each script states its
prediction and go rule before running. Results in `studies/results/`.

## N12 — How often would a reveal / reset action be needed? (`studies/nd_reveal_rate.py`)
Transfer source: industrial laundry "reset" (hang, re-grasp lowest point, lay flat) and radiotherapy's intermittent
re-measurement of a surrogate-driven motion model. Measured law used: hidden excess error ≈ 0.14 × net distance
carried while hidden (own_diagnostics N3, replicated on 208 garments). Rule: reveal when the 90th percentile of
0.14 × net displacement over hidden tracked particles exceeds the budget e*; a reveal resets every particle.
dev + test_all (278 episodes); ASSUMED 10 fps (at 6 fps divide rates by 1.67).

| Budget e* (spacings) | VR start: reveals/min median (p90); episodes needing none | VR-mid: same |
|---|---|---|
| 0.25 (~1 cm) | 159 (201); 0% | 167 (217); 1% |
| 0.5 (~2 cm) | 74 (92); 0% | 75 (98); 4% |
| 1.0 (~4 cm) | 29 (40); 0% | 29 (43); 8% |
| 2.0 (~8 cm) | 0 (8); 80% | 0 (0); 90% |

Prediction (1–3/min at 1 spacing; >10/min at 0.25) — the 0.25 part held; the 1-spacing part was WRONG (29/min):
fold strokes carry buried flaps ~7+ spacings within ~2 s. Reading: reveals cannot hold buried-cloth error to a few cm
DURING a stroke; at an ~8 cm tolerance almost no episode needs one. A reveal is a between-stroke verification step
(check after each fold), consistent with industry and with working folding robots. First version used path length
(includes simulator jitter) and an "any particle" trigger — fixed before interpretation.

## N10 — Through-occlusion beacons (EM-tracker class) in the full EnKF (`studies/nd_beacons.py`) — FAILS go rule; linear gain
Transfer source: surgical electromagnetic tracking (NDI Aurora class, ~1 mm through non-metallic material) or magnet
localisation, with K coils sewn into the garment. Simulated in the FULL 48-member EnKF (simulated-tracker reference,
current noise, dev 70): K particles spread by farthest-point sampling are never occluded and are observed with the
ordinary observation noise. Headline metric (project definition, median over episodes). Reference: VR-mid 0.670,
VR start 0.589. Prediction: K=4 −5 to −12%, K=8 −10 to −25%, K=16 −20 to −40%. Go rule: K=8 ≥ 15% on both protocols.

| K beacons | VR-mid: median (change; better on; Wilcoxon p) | VR start: median (change; better on; p) |
|---|---|---|
| 0 (reference) | 0.670 | 0.589 |
| 4 | 0.629 (**−6.1%**; 70%; 4e-5) | 0.579 (**−1.7%**; 66%; 0.018) |
| 8 | 0.588 (**−12.2%**; 93%; 9e-12) | 0.543 (**−7.8%**; 94%; 2e-12) |
| 16 | 0.534 (**−20.3%**; 94%; 6e-13) | 0.499 (**−15.2%**; 100%; 4e-13) |

GO RULE (K = 8 ≥ 15% on both protocols): **FAILED** (−12.2% / −7.8%). Predictions: K=4 (−5 to −12%) held on VR-mid
only; K=8 (−10 to −25%) held on VR-mid only; K=16 (−20 to −40%) held on VR-mid, missed on VR start (−15.2%).
Reading: the gain is consistent (better on 93–100% of garments at K ≥ 8) and roughly LINEAR in K (≈ −1.2 to −1.3% per
beacon on VR-mid, ≈ −0.9 to −1.0% per beacon on VR start for K ≥ 8): each always-observed point corrects its own
neighbourhood through the filter's localised covariance; there is no collective "unlocking" of buried motion.
Linear extrapolation to the 32-coil limit of one NDI Aurora unit would give roughly −30 to −40% (EXTRAPOLATION, not
measured). Implication: in-garment point sensing is a ground-truth / test-kit instrument and a dense-sensing research
tool, not a cheap deployment fix. Caveats: simulated tracker (not TAPNext++); beacons observed with the ordinary
observation noise (EM trackers are more accurate, ~1 mm, which might help slightly); beacons placed by farthest-point
sampling over particles visible at the protocol start; cov95 not recorded in these rows.

## N11 — Backlit per-pixel layer-count image (`studies/nd_layercount.py`) — FAILS go rule
Transfer source: transmitted-light inspection in textile web manufacturing / light tables (transmission ~T^n through n
layers). Test: a perfect layer-count image (from ground truth: number of distinct sheets within 0.8 spacings in xy)
constrains each hidden estimate to a location with >= 2 layers; violators are moved in xy to the nearest multi-layer
location. Estimator: nd_revealed variant A rollout (whole-garment state, perfect visible observations). dev 70.

| | VR-mid | VR start |
|---|---|---|
| hidden particle-frames | 130,777 | 301,517 |
| hidden estimates in single-layer regions (impossible) | **7.9%** | **10.1%** |
| mean error before → after projection | 0.817 → 0.842 (**+3.0%**) | 0.841 → 0.892 (**+6.0%**) |
| median error before → after | 0.613 → 0.654 | 0.642 → 0.709 |

Prediction (15–30% violate; −3 to −8%) WRONG on both counts. Go rule (≥ 5% better) FAILED. Reading: the estimates
already sit inside stacks; the buried error is WHERE IN THE STACK a point has slid, which a layer-count image does not
show; snapping to the nearest multi-layer location often picks the wrong stack. A light table might still help
layer ORDER bookkeeping (count changes when a fold forms) and grasp-site layer count — untested. Crude: counts from
225 sparse particles.
