# Deep research report: why hidden cloth estimates fail, and what can fix it

**Date:** 3 Dec 2026 · **Project:** D:\Perception (cloth hidden-state estimation, end goal a testing SDK)
**Scope:** one day of research on our dominant error (hidden-particle error, ~60% of it labelled "wrong layer"):
6 literature reports (~150 papers screened, ~40 read in full), 1 citation-verification pass, 11 diagnostics on our own
data, 1 algorithm experiment. Every number below comes from a file listed in §12.

**Units and setting.** Errors are in particle spacings (1 spacing ≈ 4.1 cm on VR-Folding T-shirts). Unless stated:
dev set (70 held-out T-shirts), today's best realistic setup (TAPNext++ tracker + "sceptical" filter: gate k = 3,
r_obs 0.2, front 0.5; current noise), protocol **VR-mid** (tracking starts at 40% of the video). "Headline" numbers are
the project's statistic (median over episodes of the per-episode hidden error). Diagnostics that need per-particle
detail use the **mean over hidden particle-frames** (0.78–0.84 for the same runs), which runs higher.

---

## 0. Summary

1. **The main error was misdiagnosed.** "Wrong-layer" error is mostly **in-plane drift of buried cloth that is being
   carried**, inside stacks only **0.70 spacings** apart. 79% of the squared error of "wrong-layer" estimates is
   in-plane. Any slip of ~0.4–0.7 spacings gets labelled "wrong layer". So the five fixes aimed at layer identity
   (rest coordinates ×2, panel label, held particle, dominant cluster) could not work, and didn't.
2. **The buried cloth moves a lot while hidden** (2.6–5.5 spacings for particles hidden 11–40 frames). The filter
   follows most of it (error 0.9–1.2). More than 90% of that motion is **locally rigid**, but the particle's own rigid
   piece is visible in only **4%** of hidden particle-frames. Hidden error is a "which rigid motion?" problem with no
   anchor in view.
3. **Ruled out with data:** smoothing / offline mode (ceiling −1.9% even with perfect future information, because
   only 19% of hidden particle-frames ever reappear), robust point estimates (geometric median +1.6%), hold-last
   (+379%), rigid or ARAP extrapolation (no gain even with oracle anchors), front/back "twin" anchors, tether
   constraints (−4.4% upper bound), and a "would have been seen" rule (only 17% of wrong estimates lie on a visible
   layer).
4. **One new algorithm passed:** a **multi-model forecast ensemble.** The 48 members are split across 3 motion models
   that already existed. VR-mid **0.620 vs 0.672 (−7.7%, better on 67% of garments, p = 0.0005)**; VR start
   **0.612 vs 0.640 (−4.4%, 71%, p = 7·10⁻⁷)**. This is the largest gain since Phase 5. It still needs confirming on
   the 208-garment test sets.
5. **One idea passed its go-check and should be built next:** a side-memory **non-crossing constraint** (CDCPD2,
   arXiv 2011.00627 eq. 23). Estimates that crossed through a layer carry **36–37% of wrong-layer error** and
   **22–23% of all hidden error** (go rule ≥ 30%).
6. **We are about on par with the published state of the art** on VR-Folding: best published Dcorr 2.36 cm; ours
   ≈ 1.8–2.3 cm estimated with the simulated tracker. This comparison is not like-for-like (§8). No published method
   reports hidden-only error or tracks layers over time; our failure mode is an open problem in the literature.

---

## 1. The question and how it was attacked

**Starting point** (NEXT_STEPS_RESULTS.md, Step 4):
- On today's best setup, 53–61% of hidden error is "wrong-layer": the member mean's nearest true particle is
  > 3 spacings away along the cloth and nearer than the particle's own truth.
- In 58–66% of those events all 48 members are on the other part together.
- Earlier the same day, every attempt to give the motion model more identity information had failed.

**Research program** (the user asked for depth, not a quick survey):
1. Literature, round 1: three parallel surveys.
   - Cloth and garment occlusion: 39 papers.
   - Estimation theory, with the maths.
   - Generative priors and point trackers: ~30 papers.
2. Literature, round 2: two deep dives.
   - The VR-Folding state of the art: every citing paper checked.
   - Shape-from-Template / isometry, with its own derivations and ground-truth measurements.
3. Diagnostics on our own data, each written with a prediction and a go rule **before** the run.
4. Verification: every identifier and decision-relevant claim checked against the papers (`verification.md`).
5. One algorithm experiment, chosen by the evidence: the multi-model ensemble.

---

## 2. Finding 1 — what the "wrong-layer" error really is

### 2.1 Geometry of the error (`studies/research_geom.py`, VR-mid, 70 garments, 130,777 hidden particle-frames)

| Hidden particle-frames | Share | Mean error | Vertical part | In-plane part | In-plane share of squared error | Median gap to nearest other layer (p90) | Ensemble spread | Error / spread (median) |
|---|---|---|---|---|---|---|---|---|
| labelled wrong layer | 38% | 1.34 | 0.55 | 1.12 | **79%** | **0.70** (1.01) | 1.44 | 0.94 |
| labelled right layer | 62% | 0.53 | 0.23 | 0.44 | 76% | 0.80 (1.16) | 0.86 | 0.60 |
| all | 100% | 0.84 | 0.35 | 0.70 | 78% | 0.76 (1.10) | 1.08 | 0.71 |

- 83% of hidden particle-frames lie within 1 spacing of a particle that is > 3 spacings away along the cloth.
  Hidden cloth sits in tight stacks.
- The SfT deep dive measured the same independently: median 0.76 to the nearest other-layer particle (p25 0.61,
  p75 0.93), versus 1.07 at frame 0. So the wrong-layer test fires for errors of about half that distance, ~0.4,
  which is the filter's typical right-layer error (0.42–0.45).
- The ensemble is **not** over-confident: at wrong-layer events the spread matches the error (ratio 0.94). The filter
  knows it is unsure. It is missing information, not misjudging its confidence.

### 2.2 The error grows with time hidden, because hidden cloth is carried (`studies/research_diag.py`, VR-mid)

| Frames since last seen | Share of hidden frames | Filter error | True movement since last seen (median) | Hold-last error | Filter beats hold-last | Wrong-layer rate | Share of hidden error |
|---|---|---|---|---|---|---|---|
| 1–2 | 15% | 0.50 | 0.28 | 0.91 | 74% | 16% | 9% |
| 3–5 | 15% | 0.64 | 0.98 | 2.21 | 88% | 26% | 11% |
| 6–10 | 20% | 0.76 | 1.59 | 3.45 | 90% | 36% | 19% |
| 11–20 | 28% | 0.88 | 2.58 | 4.34 | 92% | 44% | 29% |
| 21–40 | 20% | 1.17 | 5.54 | 6.37 | 94% | 56% | 28% |
| 41+ | 2% | 1.64 | 7.68 | 7.69 | 93% | 65% | 5% |

- Particles hidden 11–40 frames carry **57%** of the hidden error.
- They move 2.6–5.5 spacings while hidden, and the filter follows most of that (error 0.9–1.2). What remains is
  roughly 20–30% of the carried motion.
- The wrong-layer *rate* rises with time hidden, which is what accumulated in-plane drift inside a stack would
  produce.

### 2.3 How the carried cloth moves (SfT deep dive §5.4, ground truth, dev 70)

- **Fact 1. Hidden cloth is not static.** Mean displacement since last seen is 3.7 (mid) / 4.2 (start) spacings;
  hold-last error is 3.8 / 4.2. Folding models that assume buried cloth stays still ("g-fold") are wrong for this
  data.
- **Fact 2. It moves almost rigidly in local patches.** A Kabsch fit of the true positions within geodesic radius 2.6,
  from hiding time to now, leaves a median residual of **0.245** against 3.7–4.2 of motion. So > 90% of hidden motion
  is a local rigid motion.
- **Fact 3. The particle's own rigid piece is almost never visible.** Share of hidden particle-frames with ≥ 3 visible
  particles in the piece (radius 2.6): **4%**; with none: 78%. By anchorage, the hidden particle-frames fall into
  determined / ambiguous / undetermined classes of about **4% / 18% / 78%**.
- **Fact 4. Hidden cloth is not taut.** For pairs with g ≤ 1.2, |x_i − x_j| / g has median 0.92; 39–43% are < 0.9.
  Distance bounds are therefore slack. This is the geometric reason tethers failed.
- **Fact 6. Rigid pieces have a radius of about 4–6 spacings;** error jumps beyond 6, where a piece spans a fold.

**Conclusion of Finding 1.** The problem is not "which layer"; it is "where along the cloth has the buried, carried
piece moved". The information that would pin this down (a visible part of the same rigid piece) is absent in about
78% of cases.

---

## 3. Finding 2 — what information exists, mathematically

### 3.1 What any filter can do (theory report §0; verified)

The observation is linear in visible positions, y = Hx + ε. The hidden marginal is updated only through the
forecast's dependence between hidden and visible particles. If I(L; y_t | y_{1:t−1}) ≈ 0 for the hidden region's
configuration L, then **every** exact Bayesian filter leaves L where the forecast put it: EnKF, particle filters,
Gaussian mixtures, particle flows and score-based filters alike. Our tether, depth and motion-input results are
three measurements showing this information is small at the time the error occurs. So the metric can only fall
through one of three routes:
- **(A)** later observations (smoothing);
- **(B)** a better forecast (less bias, spread that covers the drift);
- **(C)** a learned prior over hidden shape given visible shape.

The diagnostics below close (A) on this benchmark. The successful experiment is an instance of (B).

### 3.2 Constraint counting for a hidden patch (SfT deep dive §5.2, own derivation)

For a hidden triangulated disk with n_H hidden vertices, n_I pinned interface vertices and n_F free-boundary vertices,
with equality constraints on every edge, the degrees of freedom are **dof = n_F − n_I + 2**:
- **enclosed holes** (n_F = 0) are over-determined;
- **flaps behind a fold** (large n_F, short interface) are a continuous family: hinge rotation plus bending.

Two caveats make it worse for folding:
1. A planar framework is infinitesimally flexible out of plane. Flat stacks are rigid in-plane and free out-of-plane,
   so the out-of-plane part must come from contact and depth.
2. Cloth compresses at sub-particle scale. The true constraint is a short map, and compressed regions are
   undetermined.

Measured reach of the geometric remedies:
- ruling extension applies to ~1–2% of hidden particle-frames;
- hole interpolation to ~0.3%.

### 3.3 Optimal point estimate under our metric (theory report §3; result below)

The score is mean **Euclidean** (not squared) error. If the ensemble were the true posterior, the optimal report would
be the **geometric median** of the members, not the mean. Two-mode lemma: with two clusters, expected Euclidean loss
is linear along the segment between them, so the optimum is one cluster or the other. The mean wins only if the
majority cluster is right less than half the time. Our dominant-cluster result (+8 to +22% worse) therefore implies
the cluster counts are **anti-calibrated**: something systematically pulls the majority the wrong way. The
geometric-median test below confirms the ensemble is not a calibrated posterior, so the mean's hedging is the better
report.

### 3.4 Smoothing ceiling (theory report §2, verified with qualifiers)

An ensemble Kalman smoother pushes the correction made at reappearance back over the hidden stretch,
x_s ← x_s + C(x_s, x_b^f) (C(x_b^f) + R)⁻¹ (y_b − x̄_b^f). The "bridge" argument (shared drift removed by a linear
ramp) holds only if the ensemble spread grows during the hidden stretch, and the correction is scaled by P/(P+R)
(`verification.md` §4.4). Whatever the maths, its reach is bounded by how often hidden particles reappear; see §4.

### 3.5 Multi-model ensembles (theory report §5.2; verification correction)

With M models whose systematic errors have correlation ρ, the bias of the mean of random equal-variance errors
shrinks by √(ρ + (1 − ρ)/M). Verification found **this formula is not in Hagedorn et al. 2005**, which is commonly
cited for it. Hagedorn attributes multi-model gains mainly to reliability and consistency. The formula is generic,
and checkpoints trained on the same data were expected to have ρ close to 1. The result (§5) is therefore
empirical: the ρ of our three models is evidently well below 1.

---

## 4. Ideas tested and ruled out (with data)

All run on dev, real tracker, VR-mid unless stated. "Pass/go" thresholds were written before each run.

| # | Idea | Test | Result | Verdict / why |
|---|---|---|---|---|
| 1 | Report dominant member cluster | `step4_mode.py`, 70 | +22% (r 0.75), +10% (r 1.5); better on 0–6% of garments | closed; majority is anti-calibrated (§3.3) |
| 2 | Motion model gets flat-garment (rest) coordinates | `step4_rest.py`, 2 rounds | −3.5% p = 1.0 / −2.0% p = 0.29; VR start +3.1% (round 1) | closed; open-loop unchanged (±0.3%); identity is not the missing information |
| 3 | Motion model gets explicit upper/lower panel label | round 2 of #2 | as above | closed |
| 4 | Motion model gets gripped-particle distance | `step4_held.py` (+ oracle) | +4.0% to +4.7% worse; **oracle held 0.675 vs 0.672** | closed; no headroom even with truth |
| 5 | Tethers ‖x_i − x_j‖ ≤ g_ij to visible particles | `step4_tether.py`, true visible positions | upper bound −4.4% (go ≥ 6%) | not built; hidden cloth is slack (Fact 4) |
| 6 | Geometric median report | `research_diag.py` | **+1.6%** (coordinate median +1.7%) | ensemble not a calibrated posterior |
| 7 | Ensemble smoother at reappearance, realistic | `research_diag.py` | −0.1% overall, −0.9% on reappearing particles | filter's own estimate at reappearance carries little new information |
| 8 | Same, **oracle** (truth at reappearance) | `research_diag.py` | **−1.9% overall**; −26% on the 19% that reappear | ceiling too low; **only 19% of hidden particle-frames ever reappear** |
| 9 | Linear-ramp smoother | `research_diag.py` | −0.1% | as #7 |
| 10 | Hold-last; blends λ·filter + (1−λ)·hold | `research_diag.py` | +379% (hold); +269% / +168% / +71% (λ = 0.25 / 0.5 / 0.75) | cloth moves while hidden |
| 11 | Oracle per-particle min(filter, hold-last) | `research_diag.py` | −1.8% | ceiling for any selector |
| 12 | Kabsch extrapolation from visible tracked neighbours | `research_arap.py` | coverage 0.1–14% | buried regions are far from visible tracked cloth |
| 13 | Same with anchors from both panels, true positions | `research_arap.py`, ARAP_TWO_PANEL (3-ep smoke) | 0.72 vs filter 0.70; residual-gated selector −2% to +29% | filter already as good as local rigid geometry |
| 14 | Front/back "twin" particle as anchor | `research_twin.py`, data only | twin visible 18% (mid) / 24% (start); gap 1.2 > filter error 0.84 | panels not vertex-aligned and slide > 1 spacing (SfT Fact 5) |
| 15 | "Would have been seen" rule | `research_cross.py`, 70 | wrong-layer estimates on a visible layer: **17%** (mid) / 24% (start); go ≥ 30% | not built |
| 16 | Developable ruling extension / hole interpolation | SfT §5.4 Fact 7 | applies to ~1–2% / ~0.3% of hidden frames | negligible reach |
| 17 | Gripper as a rigid anchor | SfT Fact 9 | coverage 3–4%; error rises 0.53 → 0.61 | the grasp point does not move rigidly with the flap |

Literature-only exclusions (theory report §7; verification):
- particle flows, rank-histogram / QCEFF, KalmanNet and EnSF reduce to the EnKF when observations carry no hidden
  information; EnSF has only been tested with full observation;
- MHT / RBPF fold-hypothesis banks help only split events and need a discriminating likelihood that we don't have.

---

## 5. What worked: multi-model forecast ensemble (`studies/research_mix.py`)

**Algorithm.** Member i of the 48 is moved by model i mod 3. The models are the reference 672-garment velocity model
(`pfvr_p5_train_tshirt_nodev.pt`) and today's two rest-coordinate models (`pfvr_rest_nodev.pt`,
`pfvr_rest_v2_nodev.pt`). Each of the two was within noise of the reference on its own. Everything else is unchanged
(`model_mix` config, `MixTransition`). No new training.

| Protocol | 3-model ensemble | Reference (1 model) | Change | Better on | p (paired Wilcoxon) |
|---|---|---|---|---|---|
| VR-mid | **0.620** | 0.672 | **−7.7%** | 67% | 0.0005 |
| VR start | **0.612** | 0.640 | **−4.4%** | 71% | 7·10⁻⁷ |

- **Prediction** (written before): −1% to −4%. **Pass rule:** ≥ 3% on VR-mid, p < 0.05, VR start not worse.
  **Passed on all three counts.**
- **Why it works, consistent with §2–3:** the error is systematic drift of carried, unanchored cloth, shared by every
  member that uses the same model. Models trained with different inputs drift differently, so averaging members
  across models cancels part of the drift. That is route (B), a better forecast distribution, and it is the one
  route no single-model change could reach.
- **Caveats:**
  - dev only; must be confirmed on the 208-garment test sets;
  - the selection of models was not tuned;
  - the effect of more or more diverse members (different seeds, data orders, architectures) is unknown;
  - calibration (cover95) has not been checked yet.

---

## 6. Idea that passed its go-check: side-memory non-crossing constraint

Source: CDCPD2 (arXiv 2011.00627, eq. 23, verified), plus the cloth report's rank 1. For pairs that are near in 3-D
but far along the cloth, each member keeps (x_i − x_j)·n_prev ≥ thickness on the side it was on, so a hidden particle
cannot pass through a layer. Side order is the one local quantity that differs between layers, and tethers cannot
see it.

**Go-check** (`studies/research_cross.py`, 70 garments). An estimate "crossed" if it is on the other side of the
wrong layer's local surface from the truth (normal from PCA of that particle's cloth neighbours).

| Protocol | Wrong-layer share of hidden error | Crossed: share of wrong-layer events | Crossed: share of wrong-layer error | Crossed: share of ALL hidden error | On a visible layer (rule 15) |
|---|---|---|---|---|---|
| VR-mid | 61% | 32% | **36%** | **22%** | 17% |
| VR start | 61% | 34% | **37%** | **23%** | 24% |

**Go rule ≥ 30% of wrong-layer error: passed.** Expected gain from the literature argument: 5–15% (cloth report).
This is the next algorithm to build. Note: this check attributes the crossing to the final state; it does not prove
the crossing happened during the hidden stretch rather than at hiding.

---

## 7. Learned corrector (prepared, not run)

**Idea.** A small transformer that corrects the filter's estimate of unobserved particles. It is trained on the
filter's own outputs on training garments, using out-of-fold motion models, with truth targets and the Euclidean
loss. Route (B)/(C).

**Literature** (`verification.md` §3, all verified):
- Learned correction of filter output gains **10–30% against weak baselines but only ~2–3% against well-tuned ones**
  (FlowEF 2609.28015: DEnKF 0.894 → 0.873; Rasp & Lerch 2018: ~3% over the best benchmark).
- Gains grow when the baseline has a structural deficit (FlowEF d = 100: −12%).
- Rules from that literature, all built into our scripts:
  - evaluate open-loop first (corrections fed back into the cycle degrade or move the bias: Farchi 2021b, Kwa 2022);
  - split by trajectory, with out-of-fold first-stage outputs (Wolpert 1992);
  - train on truth, not filter-derived targets (Brajard 2021, Farchi 2021);
  - keep the model small;
  - train on the evaluation metric.

**Status.** Code complete and smoke-tested; every step is resumable.
- `refine_folds.py` → `refine_data.py` → `refine_train.py`, driven by `refine_pipeline.py`.
- Run cost: ~4 h.
- Prediction (written before): −5% to −12% reporting-only. In light of the verified literature, a realistic range is
  −2% to −8%.
- Not started, at the user's request (research run only).

---

## 8. Literature: state of the art and what it offers

### 8.1 VR-Folding, Shirt category, Folding task (`deep_vrfolding_sota.md`; all numbers verified)

| Method | Input | Occlusion mechanism | Dcorr cm (spacings) | A3cm |
|---|---|---|---|---|
| GarmentNets (2104.05177) | 4-view coloured cloud, per frame | canonical-space completion + warp | 6.40 (1.56) | 0.8% |
| GarmentTracking (2303.13913) | 4-view cloud, 2 frames + canonical mesh | NOCS → implicit warp | 3.88 (0.95) | 29.8% |
| GaPT-DAR (CVPR 2025) | as GarmentTracking | 2-D projection + TPS + depth regression | 3.85 (0.94) | 32.3% |
| Guided Deformation Prior (2405.10934) | 4-view cloud, per frame, no template | front/back panel + UV labelling, UV diffusion in-painting | **2.36 (0.58)** | 84.7% |
| **Ours** | tracked top-layer points, 1 camera, frame-0 template | EnKF + learned motion + PBD | hidden-only median 0.67 (~2.7 cm); est. all-particle mean ~0.45–0.55 (~1.8–2.3 cm) | not measured |

Why this is not like-for-like:
- **Dcorr** averages over all surface points, visible ones included.
- We do not estimate the never-seen back panel.
- Our ~1.8–2.3 cm estimate assumes the simulated tracker; with the real tracker it is ~2.2–4.0 cm.
- They use 4 views and colour. VR-Folding cloth is green outside and orange inside (BiFold 2501.16458, verified),
  a free cue for which side faces up.
- **No paper reports hidden-only error.** Chamfer-type "occluded" numbers ignore identity and barely register
  wrong-layer error.
- Cheap action: add a VR-Folding-compatible score (Dcorr, A3cm) to our harness (~1–2 h).

What the best method does that we don't: per-pixel canonical (panel, u, v) labelling of the visible surface every
frame. This gives identity that doesn't drift and says which panel is on top. Panel-shape guidance alone took Top
Dcorr 3.55 → 2.81 cm. History is only a weak regulariser there (−7%); our filter already carries full history.

### 8.2 Cloth / deformable occlusion (`lit_cloth_occlusion.md`, 39 papers)

- The failure is known (Schulman et al. 2013: errors "when one region of the cloth occluded another"; rope
  over/under crossings) and **unsolved**.
- No paper reports per-layer error; no paper runs a temporal multi-hypothesis filter over layers; generative cloth
  estimators (ClothAtlas, ClothCode, ClothCast) work per frame.
- Distance and structure constraints (TrackDLO, GLTP, SPR, isometry terms) cannot separate layers, matching our
  tether and twin results.
- Ranked ideas:
  1. non-crossing constraint — passed its go-check (§6);
  2. per-frame learned completion from depth as a pseudo-observation;
  3. per-pixel layer-count observation;
  4. drift-free kinematics for long-hidden particles;
  5. "would have been seen" rule — failed its go-check (§4, #15).

### 8.3 Estimation theory (`lit_filtering_theory.md`, maths; identifiers corrected in `verification.md`)

Organising fact as in §3.1. Original ranking:
1. smoother — ruled out here (#8);
2. multi-model ensemble — passed (§5);
3. iterative smoother — ruled out by the same reach limit as #8;
4. learned bidirectional refiner — prepared (§7);
5. localised particle-filter weights with a geometric-median report — needs a discriminating likelihood we lack;
   median failed (#6);
6. score-based assimilation with a diffusion prior over cloth trajectories — weeks of work.

### 8.4 Generative priors and trackers (`lit_generative_and_trackers.md`, ~30 papers)

- R1: a history-window amortised estimator as an EnKF pseudo-observation.
- R2: a flow-matching version that samples members. This is the only option that adds members on the right layer
  when all are wrong (ClothAtlas 2610.16293: sampled p90 25.6 vs 36.1 mm deterministic, verified).
- R3: fine-tune TAPNext++ (2604.10582) on our renders. Verification: same-architecture domain gains in BootsTAP are
  only +1–2 AJ, so the case must rest on cloth-specific labels (AnthroTAP 2507.06233).
- R4: train through the filter. Note: a 10-step unroll alone gave no gain in Phase 5.
- R5: per-point tracker uncertainty as observation noise. TAPNext++ outputs no confidence.

Data note: the full VR-Folding release has ~9.7K videos across 4 categories (Hugging Face `robotflow/vr-folding`);
we train on ~700 T-shirt videos.

### 8.5 Shape-from-Template / isometry (`deep_sft_isometry.md`, 40+ papers, own derivations and measurements)

- Isometric SfT is well posed only for visible, taut regions.
- The maximum-depth heuristic never estimates invisible points.
- ARAP / embedded deformation moves occluded nodes only via visible members of their rigid piece, which exist in 4%
  of our cases.
- Its measured Facts 1–10 (§2.3) independently confirm Finding 1.
- Its candidate table rules out: SfT convex programs, ruling extension, hole interpolation, frame-by-frame Kabsch,
  front/back laminate, gripper hinge, and "buried cloth is static".

### 8.6 Verification (`verification.md`)

- All 92 identifiers in the theory report were checked; 6 were wrong and corrected (EnKS 2000 DOI, QCEFF DOIs,
  Daum–Huang 2007 DOI, Wyffels & Campbell DOI, RBMCDA DOI, FlowDAS arXiv id 2501.16642).
- All 32 memory/snippet identifiers in the other reports resolve.
- Decision-relevant corrections:
  - the multi-model formula is not in Hagedorn 2005;
  - the BootsTAP gain is overstated;
  - the smoother bridge needs spread growth and a gain factor;
  - in SDA's likelihood the covariance term is A Γ Aᵀ, not Γ.
- Confirmed exactly: every VR-Folding SOTA number, CDCPD2 eq. 23, OcclusionFusion's hidden-node table, the BiFold
  colour claim, and the ClothAtlas, FlowEF, EnFF, TAPNext++ and AnthroTAP numbers.

---

## 9. Mathematical notes (collected)

1. **Information bound.** If I(L; y_t | y_{1:t−1}) ≈ 0, no update rule changes the hidden configuration; only
   forecast or prior improvements can (§3.1).
2. **Estimator.** Euclidean loss → geometric median is optimal *for a calibrated posterior*. Two-mode lemma: the
   optimum is a cluster, not the midpoint. Empirically the mean wins, so the ensemble is not calibrated in mode
   weights (§3.3, §4 #1, #6).
3. **Reach of smoothing** ≤ (share of hidden frames that later reappear) × (gain on them) = 0.19 × 0.26 ≈ 5% even in
   theory. Measured overall ceiling: 1.9% (§4 #8).
4. **Rigidity.** dof = n_F − n_I + 2 for a hidden disk. Flat stacks are in-plane rigid and out-of-plane flexible to
   first order. Short-map slack (39–43% of near pairs compressed > 10%) makes distance bounds uninformative (§3.2,
   Fact 4).
5. **Multi-model bias averaging.** Generic √(ρ + (1 − ρ)/M) for random equal-variance errors (not from Hagedorn).
   Our −7.7% with M = 3 corresponds to an effective ρ well below 1 for the drift component (§5).

---

## 10. Recommendations (ranked), with predictions and pass rules for each next step

| Rank | Step | Why | Prediction | Pass rule | Cost |
|---|---|---|---|---|---|
| 1 | **Confirm the multi-model ensemble on the 208-garment test sets** (VR-mid, VR start; simulated + real tracker where available) and check cover95 | only passed result; dev-set selection risk | −4% to −8% | ≥ 3% on VR-mid test, p < 0.05, start not worse, cover95 not below 0.90 | ~1–2 h |
| 2 | **More diverse members**: 4–6 models (different seeds / data orders / the held-input model), 48 members split evenly | §3.5: gain depends on how uncorrelated the drift errors are | further −1% to −4% | as above, vs the 3-model ensemble | ~2–4 h training + 1 h runs |
| 3 | **Non-crossing constraint** per member (CDCPD2-style side memory), after forecast and analysis | passed go-check: 22–23% of all hidden error | −5% to −10% | as above | ~0.5–1 day |
| 4 | **Learned corrector**, open-loop first (`refine_pipeline.py`) | route (B)/(C); literature-backed; all safeguards built in | −2% to −8% | as above | ~4 h compute |
| 5 | **Per-pixel canonical (panel, u, v) map** from a small image net, assimilated as an observation | what the best published method does; non-drifting identity for visible cloth, including back panels seen after a flip | −5% to −15% with the real tracker (literature argument) | as above | ~1–2 days |
| 6 | **VR-Folding-compatible score** (Dcorr, A3cm) in the harness | makes our numbers quotable against published work | — | — | ~1–2 h |
| 7 | Generative member seeding (flow matching, R2) | only route to the right layer when all members are wrong | uncertain (0 to −15%) | offline go-check: ≥ 50% of wrong-layer events have ≥ 1 of 48 samples on the right layer | days |

Not recommended: smoothing / offline mode, robust or cluster reports, local rigid / ARAP / SfT / tether / twin
geometry, "would have been seen" rule, more identity inputs to the one-step model, particle-flow / score-filter
update rules.

---

## 11. Limitations and open questions

- The diagnostics use VR-mid on dev; VR start was measured for the cross check, mix and SfT facts, but not for
  research_diag (stopped to save 2.5 h).
- "Mean over hidden particle-frames" is not the project's headline statistic; the two differ by ~0.1–0.15 spacings.
- The crossing check (§6) cannot tell when the crossing happened.
- The multi-model gain is the product of three specific models; its robustness is untested (rank 1–2).
- All work is on simulated garments driven by human VR motion. Real-cloth checks (RGBench) were not part of this
  program.

---

## 12. Files

**Reports (`research_notes/`):**
- `lit_cloth_occlusion.md` — 39 papers; ranked ideas.
- `lit_filtering_theory.md` — estimation theory with equations. Written without web access; see `verification.md`
  for the corrected identifiers.
- `lit_generative_and_trackers.md` — generative priors and point trackers.
- `deep_vrfolding_sota.md` — all VR-Folding results; comparison with ours.
- `deep_sft_isometry.md` — SfT and isometry; derivations; ground-truth Facts 1–10.
- `verification.md` — citation check; learned-correction literature.

**Diagnostics and experiments (`studies/`; results in `studies/results/`):**
- `research_diag.py` → `research_diag.json` (estimators, smoother, hold-last, error by frames hidden)
- `research_geom.py` → `research_geom.json` (in-plane / vertical, layer gap, spread)
- `research_twin.py` → `research_twin.json`
- `research_arap.py` → `research_arap.json`, `research_arap_two.json`
- `research_cross.py` → `research_cross.json`
- `research_mix.py` → `research_mix.json` (**passed**)
- `step4_mode.py`, `step4_rest.py`, `step4_held.py`, `step4_held_oracle.py`, `step4_tether.py` (earlier the same day;
  written up in `NEXT_STEPS_RESULTS.md`)
- Learned corrector, prepared: `refine_folds.py`, `refine_data.py`, `refine_train.py`, `refine_pipeline.py`

**Code hooks:** `perception/filters/enkf.py` read-only `inspect_forecast` and `inspect` (with `inspect_vis`); no effect
on normal runs. Every research script is resumable (per-episode caches, checkpoints).
