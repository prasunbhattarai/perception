# Own diagnostics and calculations (coordinator, 3 Dec 2026)

All on VR-Folding dev (70 held-out T-shirts), ground truth. Positions are in particle spacings (nearest-neighbour
distance = 1.00; 1 spacing ≈ 3.2–4.2 cm, median ≈ 4 cm). Scripts in `studies/nd_*.py`, results in
`studies/results/nd_*.json`. Each script carries its prediction and go rule, written before the run.
"Filter reference" = research_diag (TAPNext++ real tracker + sceptical filter, VR-mid, mean over hidden
particle-frames): 0.84 overall; by frames hidden 1–2/3–5/6–10/11–20/21–40/41+: 0.50/0.64/0.76/0.88/1.17/1.64.

## N1 — Is buried cloth carried by the layer on top of it? (`nd_cover.py`) — NO

Hypothesis from mechanics (friction slaving; physics_mechanics.md calculation: static µ 0.67–1.14 for cotton on
cotton should hold a buried flap during a 2.3 m/s² fold): a hidden particle moves with the visible cloth
spatially above / near it (across layers), not with its along-the-cloth neighbours.

Open-loop predictors from the last visible frame, using TRUE positions of visible particles (upper bound):

| Predictor (mean error, spacings) | VR-mid | VR start |
|---|---|---|
| hold last seen | 3.74 | 4.17 |
| k=4 nearest visible TRACKED particles in 3-D, per-step Kabsch, chained | 2.02 | 2.14 |
| same, ANY visible particle (incl. untracked back panel / newly revealed) | **1.25** | **1.32** |
| same, only visible particles ABOVE the estimate (corrected run) | 1.71 | 1.88 |
| k=4 nearest visible tracked in GEODESIC distance (along cloth) | 2.24 | 2.45 |
| ANY visible + 0.2 spacing observation noise | 1.81 | 1.86 |
| ABOVE only + 0.2 noise (corrected run) | 2.40 | 2.61 |
| **Filter (real tracker), for comparison** | **0.84** | — |

- Go rule (≤ 0.65 with noise): **failed by a wide margin**. Even the oracle upper bound (1.25) is 49% worse than
  the filter with a real tracker. The learned motion model already beats any kinematic transfer from visible cloth.
- Slip measurement (truth, corrected direction; steps where a particle is hidden at t−1 and t; nearest visible
  particle ABOVE it in xy): gap to it median 1.69 / 1.47 spacings (p10 0.91 / 0.82, p90 3.45 / 3.24); within 1.5
  spacings for 41% / 52%; 86% of these covers are > 3 spacings away along the cloth (another layer). Own step median
  0.16 / 0.12; relative step (own − cover) median 0.14 / 0.11; **median ratio relative/own = 0.81 / 0.77** (mid /
  start). The covering visible cloth does NOT carry the buried particle in VR-Folding's simulation.
- Caveat: this is a statement about VR-Folding's simulator (its friction and contact model), not about real cotton.
  At the 225-particle resolution the visible layer is ~3 spacings away, so several hidden layers usually lie between.

## N2 — Do hidden particles share a per-step rigid motion with visible ones? (`nd_pieces.py`) — RARELY

Greedy RANSAC cover of each step's displacement field by rigid motions (seeds = particle + 5 nearest).

| | VR-mid τ=0.05 | VR-mid τ=0.10 | VR start τ=0.05 | VR start τ=0.10 |
|---|---|---|---|---|
| rigid pieces per step (p10/p50/p90) | 4/9/15 | 1/6/14 | 1/7/14 | 1/5/12 |
| share of particles covered | 0.75 | 0.90 | 0.79 | 0.92 |
| hidden particles whose piece has ≥ 3 visible TRACKED particles | 0.21 | 0.39 | 0.34 | 0.53 |
| — restricted to hidden particles MOVING > 0.2 this step | **0.016** | **0.087** | **0.023** | **0.110** |
| — same, ANY visible particle (incl. untracked) | 0.083 | 0.277 | 0.095 | 0.291 |
| of anchored moving: anchors all > 3 spacings away along cloth | 0.62 | 0.64 | 0.66 | 0.69 |

Prediction was anchored_moving 40–70%: **wrong**. Static hidden cloth shares the (identity) motion of static visible
cloth (that is why "anchored" overall is 21–53%), but moving hidden cloth almost never moves rigidly with ≥ 3 tracked
visible particles in the same step (2–11%; 8–29% if all visible surface were tracked). When it does, the co-moving
visible group is usually far along the cloth (62–69%), i.e. on another layer: a non-local, layer-crossing anchor that
the earlier local-patch analysis (4%) could not see. Motion "dimension" ≈ 5–9 rigid pieces per step (~30–55
parameters) for 75–92% of the garment, against 675 raw coordinates — but the hidden moving part is exactly what is
NOT in the visible pieces.

## N3 — Does the motion model shrink hidden motion (regression to the mean)? (`nd_shrink.py`) — NO

Motivating calculation (from research_diag's table): filter excess error over the 1–2-frame level divided by the true
carried distance = 0.143, 0.164, 0.147, 0.121, 0.148 for the 3–5 … 41+ bins: a near-constant ~14% of carried
distance. Fit e(τ) = a + b τ^γ: filter γ = 0.89 (a 0.49, b 0.035); true carried distance γ = 0.80; hold-last 0.31.
A random walk would give 0.5. So error ∝ distance carried.

Semi-closed-loop rollout (reference model, perfect observations for visible, model for hidden), regression of true
carried displacement D on predicted P:

| | VR-mid | VR start |
|---|---|---|
| hidden particle-frames | 130,777 | 301,517 |
| β = ⟨D,P⟩/⟨P,P⟩ | **0.988** | **0.979** |
| median along-track ratio, median cosine (|P| > 0.5) | 1.009, 0.980 | 0.987, 0.988 |
| mean error; along-track part; across-track part | 0.948; 0.532; 0.695 | 0.901; 0.539; 0.628 |
| error percentiles p25/50/75/90/99 | 0.35/0.72/1.28/2.02/3.95 | 0.34/0.70/1.23/1.90/3.55 |
| share of error in worst 10% | 0.30 | 0.29 |
| cross-validated rescaling of P; per-step rescaling | +0.0%; +0.4% | +0.5%; +0.4% |

- No shrinkage (β ≈ 1 in every hidden-time bin except 41+, where β 0.94–0.95 — *over*-prediction, not shrinkage).
- The error is unbiased in magnitude and direction on average, roughly isotropic scatter whose size grows with
  carried distance (across-track ≥ along-track). It is not a heavy tail.
- Interpretation: a per-step multiplicative scatter (mostly direction) of ~10–15% of each step — the motion of
  buried carried cloth is under-determined by the model inputs. It is not a fixable calibration bias. Combined with
  the earlier finding that all 48 members err together (the drift is shared across members because all members use
  the same model and similar inputs), the remedy family is "more information" or "decorrelated forecasts", not
  "debias the forecast".
- Side result: single-member open-loop with perfect visible observations scores 0.95 (mid) — worse than the full
  filter with a real tracker (0.84): the EnKF's covariance localisation is already worth ~11%.

## N4 — Is hidden error concentrated where manipulation needs it? (`nd_task.py`)

Same rollout as N3.

| | VR-mid | VR start |
|---|---|---|
| hidden particle-frames on the garment OUTLINE (hem, sleeves, collar, sides) | **68%** | **63%** |
| mean error outline / interior | 0.951 / 0.944 | 0.908 / 0.891 |
| median error outline / interior | 0.72 / 0.72 | 0.71 / 0.70 |
| grasp onsets | 202 | 390 |
| particle about to be grasped is HIDDEN one frame before the grasp | **47%** | **40%** |
| its estimate error then: median / mean | 0.48 / 0.77 | 0.47 / 0.72 |

- Hidden cloth is mostly outline (the parts that get folded under); its error is the same as interior error. A
  task-relevant subset (outline, grasp targets) is not intrinsically easier.
- Nearly half of all grasps go to a point that is hidden just before contact (largely hand occlusion during approach
  — the VR visibility rule may include the hand; not checked). Error there is lower (median 0.48 ≈ 2 cm) because the
  point was usually hidden only briefly. A "next-grasp-point error" metric is cheap and directly task-relevant.

## C1 — Multi-model ensemble: what correlation does the measured gain imply?

If the forecast error is dominated by a component shared within a model and correlated ρ across models, the error of
the cross-model mean scales as √(ρ + (1−ρ)/M) (generic; not from Hagedorn 2005). Measured gains at M = 3:
- VR-mid −7.7% → ρ = ((0.923)²·3 − 1)/2 = **0.778**; predicted M = 6: −9.7%; M → ∞: −11.8%.
- VR start −4.4% → ρ = 0.871; M = 6: −5.5%; M → ∞: −6.7%.
So under this (strong) model the multi-model route saturates near −10 to −12% unless members are made far more
different (different data / representation, per Gontijo-Lopes et al. 2022 and Meng & Zhang 2007), which lowers ρ.

## C2 — What the four diagnostics together say about observability

N1–N3 plus the earlier ones (tethers, ARAP, twins, held-particle inputs, rest coordinates, smoothing) form a
consistent picture for VR-Folding: the motion of buried, carried cloth is not a function of the CURRENT and RECENT
visible geometry plus hand motion at the resolution we observe. Information that is absent at estimation time
cannot be recovered by any update rule (DEEP_RESEARCH_REPORT §3.1). What remains: (i) priors that are better on
average (more/diverse data, multi-model), (ii) NEW measurements (more views, below-table view, touch, tracking of
newly revealed surface, coded cloth), (iii) actions that create information (reveal, regrasp), (iv) honest
distributional output (the error is irreducible scatter ~14% of carried distance), (v) changing what is estimated.

## N5 — How much top-hidden tracked cloth would extra cameras see? (`nd_views.py`, crude)

Point-splat visibility (225 particles, lateral splat radius r). Calibrated against the dataset's own top-view
visibility: r = 1.0 agrees on 84–86% of tracked particle-frames and still calls 8.8–8.9% of truly top-hidden
particles "visible from the top" (false-visible floor). Shares of TOP-HIDDEN tracked particle-frames seen:

| View (r = 1.0) | VR-mid | VR start |
|---|---|---|
| top (false-visible floor) | 0.088 | 0.089 |
| from below (glass table) | 0.121 | 0.151 |
| one 45° oblique view (each of 4 azimuths) | 0.072–0.077 | 0.066–0.073 |
| any of 4 oblique views | 0.206 | 0.190 |
| below or any oblique | 0.294 | 0.302 |

(r = 0.6: below 0.34/0.41 but top floor 0.29/0.31; r = 1.4: below 0.065/0.089, top floor 0.03.)
Reading: net of the floor, a below-table camera adds only ~3–6 points; four oblique cameras ~10–12 points. Tracked
cloth that gets folded is buried MID-stack (face-down between layers), not on the table and not at the stack edge.
Extra cameras mainly help identity/visible accuracy, not the buried mid-stack layers. Crude: splat model, sparse
particles; treat as order-of-magnitude.

## N6 — Is buried-layer slip friction-limited? (`nd_slip_acc.py`)

Motivation: the public VR-Garment Obi config sets gravity 3 m/s² (physics_simulators_round2.md), so buried layers
could slip whenever hand acceleration exceeds ~µ·3 m/s². Slip ratio = |d_i − d_cover|/|d_i| for hidden moving
particles (own step > 0.1) with a visible particle ABOVE within 2 spacings in xy; binned by hand acceleration
(assumed 10 fps; 277,348 samples):

| hand acceleration (m/s², assumed fps) | 0 (no hand) | 0–1.3 | 1.3–3.3 | 3.3–4.4 | 4.4–14.6 |
|---|---|---|---|---|---|
| median slip ratio (p25–p75) | 0.63 (0.34–1.16) | 0.63 (0.34–1.18) | 0.61 (0.29–1.38) | 0.58 (0.28–1.31) | 0.57 (0.26–1.30) |

Flat (slightly falling) with acceleration: the relative motion between a buried particle and the visible cloth above
it is NOT the friction-limited, acceleration-triggered slip that low gravity would produce. Buried cloth simply does
not share the covering cloth's motion at this resolution (median relative motion ≈ 60% of its own motion) — it is a
different part of the garment moving differently (e.g. flap underside vs base), not a slipping stack.

## Correction notice for N1
The first full N1 run's "cov_above" row and slip statistics used the wrong vertical direction (camera z = 30 − height;
"above" was coded as larger z). Saved as `studies/results/nd_cover_run1_abovebug.json`; the corrected run overwrites
`nd_cover.json`. The other N1 rows (hold, cov_trk, cov_any, geo_trk) do not use the direction and are unaffected.

## N8 — Are hidden motions discrete modes relative to the hands? (`nd_modes.py`)

Hidden tracked particles (hidden at t−1, t) while a hand is attached and moving > 0.3 spacings/step; ratio =
projection of the particle step on the nearest hand's step.

| | VR-mid (n 44,637) | VR start (n 118,681) |
|---|---|---|
| near 0 (|r| < 0.2, left behind) | 0.44 | 0.56 |
| near 1 (|r − 1| < 0.2, carried with the hand) | 0.17 | 0.15 |
| in between (0.2–0.8) | 0.36 | 0.27 |
| percentiles p10/25/50/75/90 | −0.02/0.05/0.25/0.67/0.95 | −0.03/0.01/0.12/0.57/0.93 |
| median across-hand component / hand step | 0.11 | 0.09 |

Prediction rule (≥ 50% within 0.2 of 0 or 1 → mode-switching forecast justified): met (61% / 71%), but a third of
the mass is intermediate (partial dragging). Histogram: a sharp peak at 0, a second bump at 0.9–1.0, a flat plateau
between. A mode mixture {static, hand-carried, dragged} is a reasonable latent for a forecast that spreads members
across modes; it does not by itself say which mode applies (no observation does — L1).

## N7 — Observe the revealed surface / estimate the whole garment (`nd_revealed.py`) — partly positive

Semi-closed-loop rollout, reference velocity model, one member, perfect observations; error on hidden TRACKED
particles (mean, spacings); dev 70.

| Variant | VR-mid | VR start |
|---|---|---|
| A0 state = tracked particles only, observe visible tracked (TODAY's filter state) | 0.948 | 0.901 |
| A state = ALL 225 garment particles, observe visible tracked only | **0.817 (−13.8% vs A0)** | **0.841 (−6.7%)** |
| B state = all, observe ALL visible (revealed untracked surface too) | 0.790 (−3.4% vs A) | 0.817 (−2.9% vs A) |
| B vs A: better on / Wilcoxon p (episode medians) | 73% / 1.3e-4 | 69% / 4.2e-4 |
| never-seen (untracked) hidden particles: A / B | 0.804 / 0.672 | 0.707 / 0.517 |

- Pre-registered go rule for D2 (B ≤ 0.90·A): **failed** (−3.4% / −2.9%), though significant.
- **Post-hoc (not pre-registered) finding:** putting the whole garment in the state (A vs A0) helps much more:
  −13.8% / −6.7%. Likely mechanism: the motion model was trained on whole garments; running it on the
  visible-at-start subset removes the folded-under part of the garment from its input (a distribution shift and a
  loss of context). CAVEAT: A starts the never-seen particles at their TRUE positions at t0. In VR start the garment
  is flat at t0 and the template mesh supplies these positions (the SDK already takes a template), so −6.7% is
  realistic there; in VR-mid (garment already half folded at t0) part of the −13.8% is oracle initialisation.
- Implication: a cheap change — filter state = full template particle set, never-seen particles initialised from the
  template (VR start / real use from a flat garment) or from a learned completion prior (mid-manipulation start) —
  must be tested inside the filter with a pre-registered rule (suggested: ≥ 3% VR start on dev, not worse on mid).

## Verification note on the VR-Garment gravity claim (coordinator, checked in the downloaded repo files)
`ObiSceneManagerImitation2.cs` sets gravity −3 m/s² at actor loading (line 401) and then, after 7.5 s, back to
−9.81 with the message "物体随机化完成，重力恢复！" ("object randomisation finished, gravity restored", line 439); −3 again
inside `UpdateGraspPosition()` (line 596, an automatic grasp-sphere routine) and −6 after it (line 628). The scene file
lists gravity −9.81. So "gravity 3 m/s² for every task" (physics_simulators_round2.md) is NOT supported: human
folding most likely ran at −9.81 after loading. This file is an "Imitation2" scene manager and is not confirmed as the
VR-Folding recorder. Friction asset confirmed: static 1.0, dynamic 0.6. N6 (slip flat in hand acceleration) is
consistent with normal gravity.

## Gap round (3 Dec, evening): replication on the 208-garment test set and on Tops — PREDICTION (written before)

Same scripts, `ND_SPLIT=test_all` (208 T-shirts never trained on; 138-frame padding) and `ND_SPLIT=train_top`
(first 70 Tops videos — a garment category the T-shirt model never saw). Prediction: on test_all every headline
quantity of N1, N3, N4, N6, N7, N8 is within ±15% (relative) of its dev value and every verdict is unchanged; N2
pieces/anchored shares within ±0.05 absolute. On Tops: N3 β stays within 0.9–1.1, but errors are 10–40% larger, and
the N7 whole-garment benefit keeps its sign. A verdict flip on test_all would mean the dev conclusions are
garment-sample artefacts.

## Gap round RESULTS (3 Dec, evening) — replication on test_all (208 T-shirts) and Tops (70)

Mean over hidden particle-frames; pairs are VR-mid / VR start. All dev verdicts hold on test_all.

| Diagnostic | dev | test_all (208) | Tops (70, unseen category) |
|---|---|---|---|
| N1 oracle transfer, any visible / tracked / above / geodesic | 1.25 / 2.02 / 1.71 / 2.24 (mid) | 1.25 / 1.95 / 1.70 / 2.20 (mid) | — |
| N1 slip ratio (relative/own step, cover above) | 0.81 / 0.77 | 0.84 / 0.78 | — |
| N2 hidden MOVING with ≥ 3 tracked visible in its piece (τ 0.05 / 0.10), mid | 0.016 / 0.087 | 0.015 / 0.078 | — |
| — same, start; any visible (τ 0.10) mid / start | 0.023 / 0.110; 0.28 / 0.29 | 0.015 / 0.087; 0.27 / 0.28 | — |
| N3 slope β | 0.988 / 0.979 | 0.969 / 0.975 | 0.981 / 0.975 |
| N3 mean error (single-member, perfect obs) | 0.948 / 0.901 | 0.976 / 0.925 | 0.887 / 0.859 |
| N3 cross-validated rescaling | +0.0% / +0.5% | −0.4% / −0.4% | −0.3% / −0.4% |
| N4 outline share of hidden; grasp target hidden before contact | 0.68 / 0.63; 0.47 / 0.40 | 0.67 / 0.61; 0.42 / 0.41 | — |
| N4 grasp-target error median | 0.48 / 0.47 | **0.62 / 0.65** | — |
| N6 slip ratio by hand-acceleration bin | 0.63→0.57 (flat) | 0.62→0.58 (flat) | — |
| N7 whole-garment state vs today (A vs A0) | −13.8% / −6.7% | **−13.1% / −5.4%** | −16.3% / −7.9% |
| N7 observe revealed surface on top (B vs A); p | −3.4% / −2.9%; 1e-4 | −3.8% / −2.8%; 7e-13 / 1e-13 | −4.5% / −3.6%; 1e-4 / 2e-6 |
| N8 near 0 / near 1 / between (mid) | 0.44 / 0.17 / 0.36 | 0.45 / 0.17 / 0.35 | — |
| Gramian: hidden directions with < 1% of direct-observation information; CRB median | 98%; 2.9 | **98%; 2.92** (208 windows, 26,556 hidden dims) | — |

Prediction check: every verdict unchanged ✓; every quantity within ±15% ✓ EXCEPT the N4 grasp-target error median
(+29% / +38% on test) ✗ — test garments have harder grasp approaches; the verdict ("grasp targets are often hidden
just before contact") is unchanged. Tops: β within 0.9–1.1 ✓; errors 10–40% LARGER ✗ — they are ~7% SMALLER; N7 sign
kept ✓. In simulation the T-shirt model transfers to Tops, unlike real RGBench garments — so the real-garment
transfer failure is a sim-to-real effect, not a category effect inside VR-Folding.

## N9 — What gravity did the VR-Folding recorder use? (`nd_gravity.py`, `nd_handspeed.py`) — INCONCLUSIVE
Raw `frame_ids` stride 5 between stored frames. Coherent downward acceleration of cloth > 1.5 spacings above the
table and > 4 spacings from both hands (per-frame median, 15,999 frames, dev + test): p99 / p99.9 / max =
2.74 / 4.65 / 8.45 m/s² if a stored frame is 0.1 s (10 fps), or 0.99 / 1.67 / 3.04 m/s² at 0.167 s (6 fps).
Both readings fit a physically consistent world: g = 9.81 with drag at 10 fps, or g ≈ 3 at 6 fps. Hand speeds
(attached hands, median / p99): 0.70 / 1.42 m/s at 10 fps (median video 7.0 s) vs 0.42 / 0.85 m/s at 6 fps (11.8 s);
2 fps (0.14 m/s, 35 s) is implausible. The recorder's frame rate is the missing clock; gravity cannot be settled
from the data alone. The public repo is probably a later version than the recorder (gap_tactile_friction_vrfolding.md).
