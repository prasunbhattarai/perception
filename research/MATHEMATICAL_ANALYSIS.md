# Mathematical analysis: what the equations and our own data say about estimating hidden folded cloth

**Date:** 3 Dec 2026. **Package:** `D:\Perception\research\` (siblings: MASTER_RESEARCH_REPORT.md, POTENTIAL_SOLUTIONS.md,
EXPERIMENTAL_ROADMAP.md, RESEARCH_EVIDENCE.md, LITERATURE_DATABASE.md, RESEARCH_LANDSCAPE.md, RESEARCH_INDEX.md).
**Binding conclusions:** `research_notes/Cloth state estimation new directions/SYNTHESIS_SPINE.md` ("the spine"). Where
the mathematics below disagrees with the spine, the disagreement is stated in a box marked **Disagreement with the
spine**, with the evidence.

**Scope.** Thirteen derivations, each with (1) variables, (2) assumptions, (3) derivation, (4) physical or geometric
meaning, (5) limitations, (6) a numerical example. Every nontrivial number was recomputed with a Python script in
`D:\Perception\studies\nd_math_*.py` (one per topic; each docstring states what it computes). The scripts write no
files; their printed output is quoted below. Total compute for all scripts: about 4 minutes (GPU for three of them).

**Evidence labels used throughout.**
- **MEASURED** — our data; the file is named.
- **PUBLISHED** — a source in the research notes; link given, and section or table where the note recorded one.
- **DERIVED** — derived or computed in this document; the script is named.
- **ASSUMED** — an input chosen here, stated as such.

**Units and metrics.**
- *Particle spacing* is the nearest-neighbour distance on the 225-particle garment (1 spacing ≈ 4 cm; 3.2–4.2 cm
  across VR-Folding T-shirts).
- *Hidden error* is the Euclidean distance between the estimated and the true position of a particle that is hidden
  (not visible to the camera) at that frame, in spacings. Lower is better.
- *Headline statistic*: the median over episodes of each episode's mean hidden error.
- *Pooled mean*: the mean over all hidden particle-frames. Diagnostics use it; it runs 0.1–0.15 higher than the
  headline.
- *dev*: 70 held-out VR-Folding T-shirts.
- *VR start*: tracking from the flat first frame. *VR-mid*: tracking from 40% of the video, when the garment is
  already partly folded.
- *Real-tracker filter*: TAPNext++ point tracker plus the "sceptical" gate. Headline 0.672 (VR-mid) and 0.640
  (VR start) for one model; 0.620 and 0.612 for the 3-model ensemble (MEASURED, `studies/results/research_mix.json`).

---

## Bottom line

The equations and our measurements together fix **what kind of problem this is**: the camera stream carries almost
no information about the buried, carried cloth at the time the error is made. So the only levers are:
- the forecast (prior);
- new measurements;
- actions that create information.

A better update rule is not a lever. Three new computations in this document make that concrete.

**1. The hidden configuration is unobservable through the learned model.** (Section 5, DERIVED,
`nd_math_gramian.py`, 70 dev windows of 20 frames.)
- An empirical observability Gramian of the reference motion model shows that **98% of hidden-coordinate directions
  carry less than 1% of the information of a direct observation**.
- At the filter's observation noise (0.2 spacings), the linearised Cramér–Rao bound on a hidden coordinate from 20
  frames of visible data has median **2.9 spacings**. That is three times the filter's actual hidden error.
- So the visible data cannot improve the forecast's hidden estimate, which is what the spine's limit L1 claims.

**2. The hidden error behaves like a motion-driven random walk with about two frames of memory, not like a persistent
proportional drift.** (Section 3, DERIVED, `nd_math_persistence.py`.)
- Per-step error increments have lag-1 correlation 0.25–0.29 and are essentially uncorrelated beyond lag 2.
- The error variance equals the summed per-step variance within ±25%.
- Per step, the model misses the true hidden step by about **0.41–0.43 of its RMS size**.
- The growth exponent γ ≈ 0.89 quoted in the spine is reproduced, but it is fragile: dropping the 2% of frames
  hidden more than 40 frames changes it to 0.59.

**3. Estimating only the tracked subset hurts because of missing context, not because of the centroid convention.**
(Section 10, DERIVED, `nd_math_subset.py`.)
- Re-running N7 with the model's centroid replaced by the true full-garment centroid makes the subset rollout
  **worse** (+3.9% / +4.3%).
- The whole-garment state (−13.8% / −6.7%, reproduced) works through the attention context of the folded-under
  particles.

**Other quantitative conclusions:**
- **Multi-model ensemble (section 4).** The measured −7.7% (VR-mid) and −4.4% (VR start) at M = 3 models predict
  −9.8% / −5.5% at M = 6 and −11.9% / −6.6% as M → ∞.
- These predictions **do not depend on what fraction of the error is averageable drift**: the fraction cancels
  (derived here).
- The 95% interval of the measured VR-mid gain, −3.4% to −12.1%, makes the M → ∞ limit anywhere between −5% and −19%.
- **Layer order from a perfect top-view tracker (section 6).** Under a uniform prior over folded states it is
  ambiguous for **26–85% of states**. The spine's 13–52% counts ambiguous *observations*, not states (correction
  below).
- **Tactile layer counting (section 9).** It resolves a 1-vs-2-layer question almost perfectly (0.98 of 1 bit) but a
  2-vs-3 question only half (0.45 bit).
- **Sample size (section 12).** On dev (n = 70), a uniformly acting change can be detected down to about 3%, but a
  change as heterogeneous as the multi-model ensemble only down to about 6%. The 208-garment test set brings that to
  about 4%.

### Disagreements with the spine (details in the sections named)

| Spine statement | What the mathematics and data show | Section |
|---|---|---|
| A2: error is "~14% of carried distance", growth exponent 0.89 ≈ motion's 0.80 → "systematic", "proportional" | The 14% ratio is reproduced bin by bin (0.12–0.17). But γ is fragile (0.59 without the 41+ bin), and the direct increment test on the model rollout shows a **random walk with ~2 frames of memory**, scaled by how much the cloth moves. "Systematic" is right only in the sense *shared by all members that use the same model*, not *persistent in time*. | 3 |
| A2 / D-list: "β ≈ 1 … no shrinkage"; "not recommended: shrinkage rescaling" | β ≈ 1 rules out a **correctable gain error** (rescaling cannot help, confirmed). It does **not** rule out conditional-mean regression: a calibrated conditional-mean predictor has β = 1 exactly. The energy balance places the model between "conditional mean" and "truth plus independent noise". On VR-mid its predictions are 5% shorter than the truth on average. | 3 |
| A4 L2: "ambiguous … in 13–52% of folded states" | 13–52% is the share of distinct **observations** that are ambiguous. Weighted by **states** (uniform prior) it is **26–85%**; the residual entropy is 0.36–2.75 bits. | 6 |
| C1: ρ ≈ 0.78 → saturation −10 to −12% | Point estimate confirmed. But the 95% interval of the measured gain gives ρ between 0.66 and 0.90, and an M → ∞ limit between −5% and −19%. The saturation number is not yet a constraint. | 4 |

---

## 1. Notation and the state-space model

### 1.1 Variables

| Symbol | Meaning | Value / range |
|---|---|---|
| N | particles on the garment template | 225 |
| i, j | particle indices | 1..N |
| x_t^i ∈ R³ | true position of particle i at frame t, camera frame, z = 30 − height (spacings) | MEASURED, `experiments/vr/dev.npz` key X |
| S | particles in the filter state ("tracked nodes": visible at the first filtered frame t0) | Q = \|S\|: VR-mid median 77.5 (34% of 225), VR start median 109 (48%); DERIVED from dev.npz |
| x_t = (x_t^i)_{i∈S} ∈ R^{3Q} | state vector | 3Q ≈ 230 (mid) – 330 (start) |
| x_t^(m), m = 1..Ne | ensemble members | Ne = 48 |
| g_t ∈ R^{2×3}, f_t ∈ {0,1}² | hand (gripper) positions and grasp flags (given) | dev.npz gpos, gflag |
| V_t ⊂ S | particles the filter treats as observed at t | after tracking and gating |
| H_t = S \ V_t | hidden particles at t | — |
| τ_i(t) | frames since particle i was last observed | — |
| M_θ | one-step forecast model | ParticleFormer (d = 128, 4 heads, 3 layers) blended with a position-based-dynamics (PBD) step (brief: 60/40) |
| w_t | process noise added to members | graph-correlated, larger for particles far from visible ones (`perception/filters/enkf.py`) |
| η_t | model error: truth minus forecast from the true state | Section 3 |
| z_t^k ∈ R³ | k-th tracker observation (2-D track back-projected with depth) | — |
| π_t(k) | particle label the tracker attaches to observation k | correct for only 35–44% of points that moved while hidden (MEASURED, NSR Step 2, inventory §5.3) |
| r | observation noise std | r_obs = 0.2 spacings (sceptical setting) |
| ρ_loc | localisation taper | Gaspari–Cohn on along-cloth (geodesic) distance, half-width 3 spacings (`enkf.py`, loc_c = 3) |

### 1.2 Model

**Forecast with model error.**

    x_t^(m) = M_θ(m)( x_{t−1}^(m), x_{t−2}^(m), g_{t−1}, g_t, f_t ) + w_t^(m)              (1.1)
    x_t     = M_θ( x_{t−1}, x_{t−2}, g_{t−1}, g_t, f_t ) + η_t      (truth, with model error η_t)

The second argument enters through the velocity input. In the 3-model ensemble, θ(m) = θ_{m mod 3}.

**Measurement with identity errors and sceptical gating.**

    z_t^k = x_t^{π*_t(k)} + ε_t^k,   ε ~ N(0, r² I)      (π* = the particle the tracker actually sees)   (1.2)

The filter uses π_t(k), not π*_t(k). An identity error (π ≠ π*) is a gross error of up to several spacings. The
sceptical gate (`perception/filters/observe.py`, `gate_k = 3`, `front = 0.5`) accepts observation k for particle
i = π_t(k) only if both conditions hold:

    ‖z_t^k − x̄_t^i‖ ≤ clip( 3·√( s̄_i² + r² ), 0.5, 3.0 )        and        z_t^k[z] ≥ x̄_t^i[z] − 0.5
                                                                                                     (1.3)

- s̄_i² is the member variance of particle i.
- The second condition rejects a point lying more than 0.5 spacings in front of (closer to the camera than) the
  estimate. Such a point is the covering layer.
- Accepted observations form V_t and a linear selection operator H_t, so y_t = H_t x_t + ε_t.

**Analysis (stochastic EnKF, Schur-product localisation).**

    x_a^(m) = x^(m) + K ( y_t + ε^(m) − H_t x^(m) ),    K = (ρ_loc ∘ P Hᵀ) ( H (ρ_loc ∘ P) Hᵀ + R )⁻¹        (1.4)

P is the ensemble covariance and R = r² I.

**Partition.** Write the state as x = (h, v), with h = coordinates of H_t (hidden) and v = coordinates of V_t
(visible). Then

    y_t = v + ε,    and   K = [K_h ; K_v],   K_h = (ρ ∘ P_hv) (P_vv + R)⁻¹ ,   K_v = (ρ ∘ P_vv)(P_vv + R)⁻¹.

### 1.3 Assumptions

**A1.** The observation depends on the state only through the visible coordinates: given v, y_t is independent of h.
- This is exact for a top-view camera.
- The free-space ("a hidden particle cannot be in front of the surface") and depth rules use h only as **inequality**
  constraints, which carry information only when violated.

**A2.** Identity errors are not modelled; they are removed only by the gate. The analysis below treats accepted
observations as correctly labelled. Wrong labels add error; they never add hidden information.

**A3.** Model error η is not represented explicitly. It is absorbed by w and inflation.

### 1.4 What is observable (summary of sections 2 and 5)

- **Directly observable:** positions of V_t at t (variance r² per coordinate after one frame).
- **Observable only through the dynamics:** h at time s influences y_{s+1..s+T} only if M_θ couples hidden and
  visible particles. Section 5 measures this coupling: it is about 0.01–0.1% of a direct observation per frame.
- **Observable later:** 18.8% of hidden particle-frames belong to particles that reappear before the end
  (MEASURED, `research_diag.json`, `smoothable_share` = 0.188).
- **Observable through inequalities:** layer side (non-crossing) and free space. These are discrete or one-sided.

**Numerical example.** VR-mid, a typical episode:
- 75 tracked particles; 3Q = 225 state coordinates; 48 members.
- About half are visible at a given frame, giving p ≈ 3 × 40 = 120 observed coordinates.
- K has 225 × 120 entries. Its hidden rows K_h are what sections 2 and 5 show to be near zero.

**Limitations.** The model above is the filter as implemented. Real cameras (tilted 60° on RGBench) see more of the
stack sides than the simulated top view (section 9).

---

## 2. Information bound: no update rule can move what the observations do not see

### 2.1 Variables

- h, v: hidden and visible coordinates at frame t.
- y_t: the frame-t observation.
- Y_{t−1} = y_{1:t−1}: past observations.
- C_ab: forecast covariances given Y_{t−1}.
- I(·;·|·): conditional mutual information (bits).

### 2.2 Assumptions

- A1 from §1.3 (y_t ⊥ h | v).
- The forecast p(h, v | Y_{t−1}) is whatever the dynamics produce.
- Gaussianity only for the closed forms in 2.3(b, c).

### 2.3 Derivation

**(a) Exact Bayesian filter, any distribution.**

    p(h, v | Y_t) ∝ p(y_t | v) · p(h | v, Y_{t−1}) · p(v | Y_{t−1})                                        (2.1)

Integrating out v:

    p(h | Y_t) = ∫ p(h | v, Y_{t−1}) p(v | Y_t) dv                                                        (2.2)

The hidden marginal changes only through (i) the update of v and (ii) the forecast's conditional dependence
p(h | v, Y_{t−1}). If the forecast makes h and v independent, then p(h | v, Y_{t−1}) = p(h | Y_{t−1}), and (2.2) gives
p(h | Y_t) = p(h | Y_{t−1}): **the update leaves the hidden distribution exactly where the forecast put it, whatever
the update algorithm** (EnKF, particle filter, Gaussian mixture, particle flow, score-based filter).

More generally, h → v → y_t is a Markov chain given Y_{t−1}. The data-processing inequality then gives

    I(h ; y_t | Y_{t−1}) ≤ I(h ; v | Y_{t−1})                                                                (2.3)

**The information a frame can carry about the hidden cloth is capped by how strongly the forecast ties hidden to
visible cloth.**

**(b) Gaussian case.** The posterior mean shift of h is

    Δh̄ = C_hv (C_vv + R)⁻¹ (y − v̄)

and the variance reduction is

    C_hv (C_vv + R)⁻¹ C_vh

Both vanish when C_hv = 0. For one hidden and one visible coordinate with correlation c (unit variances), the
variance reduction is c²/(1 + r²). With r = 0.2, removing 25% of the hidden variance requires |c| ≈ 0.5
(DERIVED, `nd_math_information.py`: c = 0.3 → 0.087; c = 0.5 → 0.240; c = 0.7 → 0.471).

**(c) Finite ensembles.** With Ne members the sample cross-covariance Ĉ_hv is not zero even when C_hv = 0. Its entries
have standard deviation of order 1/√(Ne − 1) in correlation units. Monte Carlo (DERIVED, `nd_math_information.py`):
true C_hv = 0, unit prior, r = 0.2, p visible coordinates assimilated without localisation.

    Ne= 48, p=  1: RMS spurious mean shift 0.149 prior-std;  hidden variance after/before 0.980
    Ne= 48, p=  3: RMS spurious mean shift 0.263 prior-std;  hidden variance after/before 0.937
    Ne= 48, p= 30: RMS spurious mean shift 1.107 prior-std;  hidden variance after/before 0.420
    with localisation (C_hv set to 0): shift 0.0, variance ratio 1.0

So without localisation, a 48-member filter that assimilates 30 visible coordinates near a hidden particle kicks the
hidden mean by about one prior standard deviation **at random**, and spuriously removes 58% of its spread.
Localisation is therefore not a tuning detail. It is what stops the EnKF from inventing hidden information. This is
consistent with the N3 side result: a single-member open loop with perfect visible observations scores 0.95 against
0.84 for the full filter with a real tracker, so ensemble, localisation and inflation together are worth about 11%
(MEASURED, own_diagnostics.md N3). The two runs differ in more than localisation, so that 11% is not attributable to
localisation alone.

**(d) Over a window.** The hidden configuration at s affects y_{s+1..s+T} only through the dynamics. The empirical
observability Gramian (section 5) measures exactly this multi-frame version of C_hv. On our model it is near-null.

### 2.4 Meaning

The filter is not losing hidden information; there is almost none to lose. A buried patch being carried along leaves
no trace in what the top camera sees, so every exact filter must fall back on the forecast. The error then falls only
through the routes the spine lists:
- a better prior or forecast;
- new measurements (views, touch, newly revealed surface);
- actions;
- later reappearance, which is smoothing, capped below.

### 2.5 Evidence that the bound is met in practice (MEASURED)

| Evidence | Number | File |
|---|---|---|
| Kinematic transfer from visible cloth, oracle true positions, any visible particle (N1) | 1.25 pooled error vs filter 0.84: visible motion predicts hidden motion worse than the learned model | `nd_cover.json` |
| Hidden particles that move rigidly with ≥ 3 visible tracked particles in the same step (N2) | 2–11% (8–29% if all visible surface were tracked) | `nd_pieces.json` |
| Relative motion of a buried particle vs the visible particle above it (N6) | median 57–63% of its own motion, flat in hand acceleration | `nd_slip_acc.json` |
| Tethers to visible particles with true positions | upper bound −4.4% (VR-mid) | NSR Step 4 option 2 |
| Smoothing with truth at reappearance | ceiling 0.188 × (−0.260) = **−4.9%** of pooled error (DERIVED from `research_diag.json`); measured oracle headline change **−1.9%**; realistic −0.1% | `research_diag.json` |
| Observability Gramian of the learned model | 98% of hidden directions < 1% of a direct observation | section 5 |

The smoothing ceiling is a direct consequence of (2.2): later information reaches only the 18.8% of particle-frames
that reappear. On those it removes 26% of the error, so 0.188 × 0.26 ≈ 4.9% of the pooled error is the most any
offline method can remove. The headline (median of episode means) moves less (−1.9%).

### 2.6 Limitations

- The bound is about the **observations the filter uses**. A camera below or beside the stack, touch, or tracking the
  newly revealed back panel are different observations. Sections 9 and 10 estimate them.
- C_hv is the forecast's dependence. If the model ignores a true physical coupling, the filter cannot use it, but a
  better model could. That route is "better forecast", not "better update".
- Inequality observations (free space, non-crossing) are non-Gaussian. They carry information only near violation;
  (2.3) still holds.

### 2.7 Numerical example

Take a hidden particle whose forecast standard deviation is 1 spacing. Suppose the forecast correlates it with one
visible coordinate at c = 0.1, a generous value for a buried flap under N2's 2–11%. The best possible update removes
1% of its variance, i.e. 0.5% of its standard deviation: 0.005 spacings. Against an error of 0.88 (the 11–20-frame bin
of `research_diag.json`), that is nothing.

---

## 3. Error-growth law: how hidden error accumulates

### 3.1 Variables

- s: frame at which particle i was last observed.
- τ = t − s: frames hidden.
- D_t = x_t − x_s: true displacement carried while hidden.
- P_t = x̂_t − x_s: predicted displacement.
- e_t = P_t − D_t: error.
- d_k = x_k − x_{k−1}: true per-step displacement.
- δ_k = e_k − e_{k−1}: error added in step k, with e_s = 0.
- e(τ): mean hidden error at τ.
- β_DP = ⟨D,P⟩/⟨P,P⟩: regression slope of truth on prediction (N3's β).
- β_PD = ⟨D,P⟩/⟨D,D⟩: the reverse slope.
- κ = √(E|δ|² / E|d|²): per-step error relative to the true step.

### 3.2 Assumptions

- The filter numbers come from `research_diag.json`: real tracker, VR-mid, dev 70, pooled mean by bin of τ.
- The τ value of each bin is the ground-truth mean τ of that bin. I recomputed it from dev.npz with the same bin
  definition; the bin shares and median carried distances match research_diag exactly (table below).
- The increment analysis uses N3's semi-closed-loop rollout: reference 672-garment model, one member, visible
  particles reset to truth each frame. It describes the **model's** error accumulation, not the full filter's.

### 3.3 Derivation and results

**(a) Power-law fit** e(τ) = a + b τ^γ, least squares (grid over γ, closed form for a, b). DERIVED, `nd_math_growth.py`:

    bin        tau_mean   n      share(gt/diag)   carried median gt/diag   mean|D|   mean sqrt(sum d^2)
    1-2          1.42   19792   0.151/0.151        0.278/0.278            0.700     0.606
    3-5          3.94   19253   0.147/0.147        0.977/0.977            2.109     1.285
    6-10         7.94   26558   0.203/0.203        1.591/1.591            3.402     1.810
    11-20       14.80   36475   0.279/0.279        2.575/2.575            4.322     2.313
    21-40       28.01   25678   0.196/0.196        5.538/5.538            6.359     3.377
    41-10000    46.27    3021   0.023/0.023        7.683/7.683            7.699     3.729
    power-law fits e = a + b tau^gamma (tau = GT bin mean):
      filter_err       a=0.482 b=0.0379 gamma=0.89 rmse=0.031
      hold_last_err    a=-2.109 b=2.7023 gamma=0.34 rmse=0.136
      carried_median   a=-0.187 b=0.3326 gamma=0.83 rmse=0.245
      (bin midpoints) {'filter_err': 0.87, 'hold_last_err': 0.31, 'carried_median': 0.81}
      (without 41+ bin) {'filter_err': 0.59, 'carried_median': 1.17}

- The spine's numbers are reproduced: filter γ 0.89 (a 0.48, b 0.038); hold-last 0.31 and carried distance 0.81 with
  bin midpoints.
- **But a three-parameter fit to six points is fragile.** Removing the 41+ bin (2.3% of hidden frames) moves the
  filter's γ from 0.89 to 0.59 and the motion's from 0.83 to 1.17. γ cannot carry a conclusion.

**(b) Excess error over carried distance.** (e(τ) − e(1–2)) / median|D|:

    0.145, 0.168, 0.150, 0.122, 0.149   (share-weighted mean 0.147)

This bin-level ratio is robust: **the filter's excess error is 12–17% of the median carried distance in every bin.**
The spine's 0.143–0.164 used rounded inputs.

**(c) Random walk or persistent drift? The direct test.** Under a random walk the increments δ_k are uncorrelated, so

    E|e_τ|² = Σ_k E|δ_k|²,    i.e.  VR(τ) := E|e_τ|² / E Σ_k |δ_k|² = 1                                      (3.1)

A persistent drift (the same relative error every step) makes the increments fully correlated and VR(τ) → τ.
DERIVED, `nd_math_persistence.py` (130,777 / 301,517 hidden particle-frames):

    VR-mid  : lag correlation of increments  lag1 0.289, lag2 0.082, lag3 0.028, lag5 -0.025, lag10 -0.026
              VR(tau) by bin 1.06, 1.25, 1.22, 1.20, 1.07, 1.50;   E|e|^2 / E sum|d_k|^2 = 0.18, 0.17, 0.17, 0.20, 0.21, 0.44
              kappa_step = 0.431
    VR start: lag1 0.246, lag2 0.059, lag3 0.012, lag5 -0.023, lag10 -0.019
              VR(tau) 0.99, 1.00, 0.90, 0.87, 0.87, 0.96;   E|e|^2 / E sum|d_k|^2 = 0.17, 0.12, 0.11, 0.12, 0.14, 0.20
              kappa_step = 0.413

**The increments are a short-memory random walk:**
- lag-1 correlation about 0.25–0.29;
- nothing beyond lag 2;
- VR(τ) between 0.87 and 1.25 (except the 2% of frames hidden more than 40 frames on VR-mid).

The accumulated squared error is a near-constant 11–21% of the accumulated squared true motion Σ|d_k|². That is the
law

    E|e_τ|² ≈ κ_eff² · E Σ_{k=s+1..t} |d_k|²,      κ_eff ≈ 0.35–0.46                                        (3.2)

**(d) Why the bin-level ratio still looks proportional.** Hidden motion is bursty: a few large steps while carried,
many near-zero steps. So √(Σ|d_k|²) and |D| grow with τ in a similar way, and the filter table cannot cleanly
separate the two laws.
- A one-parameter fit of the filter error against each scale gives RMS residual 0.055 for "persistent, ∝ median |D|"
  and 0.090 for "random walk, ∝ median √(Σ|d|²)".
- So the **filter table** mildly favours proportional growth, while the **direct increment test** on the model
  clearly favours a random walk.
- The likely reconciliation: the filter adds persistence that the open-loop model does not have. Examples are
  wrong-layer association by the real tracker, and all members sharing the same drift. This is untested; the
  increment test should be repeated inside the filter (EXPERIMENTAL_ROADMAP.md).

**(e) What N3's β ≈ 1 means.** Write D = P − e. Then

    β_DP = ⟨D,P⟩/⟨P,P⟩ = 1 − ⟨e,P⟩/⟨P,P⟩,       E|D|² = E|P|² + E|e|² − 2⟨e,P⟩                              (3.3)

Two idealised predictors bracket the possibilities:
- **Calibrated conditional mean** P = E[D | inputs]: the error is orthogonal to every function of the inputs, so
  ⟨e,P⟩ = 0. Then **β_DP = 1 exactly**, and E|P|² = E|D|² − E|e|²: the prediction is *shorter* than the truth in
  energy by exactly the error energy. This is regression to the mean.
- **Truth plus independent noise** P = D + n: ⟨e,D⟩ = 0, so β_PD = 1, β_DP < 1, and E|P|² = E|D|² + E|e|².

Define c = ⟨e,P⟩/⟨e,e⟩ (0 for the conditional mean, 1 for truth plus noise). DERIVED, `nd_math_persistence.py`:

    VR-mid  : E|D|² 30.65, E|P|² 29.73, E|e|² 1.630 → ⟨e,P⟩ = 0.355, c = 0.22; β_DP 0.988, β_PD 0.958; mean|P|/mean|D| = 3.55/3.74 = 0.950
    VR start: E|D|² 37.92, E|P|² 38.10, E|e|² 1.424 → ⟨e,P⟩ = 0.803, c = 0.56; β_DP 0.979, β_PD 0.984; mean|P|/mean|D| = 4.11/4.17 = 0.986

- On VR-mid the model sits close to the conditional-mean end (c = 0.22). Its predicted carried displacements are 5%
  shorter than the truth on average. On VR start it sits halfway (c = 0.56).
- The error components relative to the predicted direction: along 0.532 / across 0.695 (mid), 0.539 / 0.628 (start).
  For isotropic Gaussian error the along/across ratio would be √(2/π) σ / (√(π/2) σ) = 2/π = 0.64. The measured
  0.77–0.86 means speed (along-track) errors are somewhat larger than isotropic.
- A persistent zero-mean scatter of relative size σ would give β_DP = E[cos θ] slightly below 1. Toy check
  (`nd_math_growth.py`): σ = 0.10 → β 0.985. So β alone cannot distinguish the models. The increment test (c) does.

### 3.4 Meaning

The motion model does not lag in a way a gain could fix: cross-validated rescaling changed error by +0.0% / +0.5%
(MEASURED, `nd_shrink.json`). What it does is:
- produce an answer close to the **conditional mean** of an under-determined motion, especially on VR-mid;
- add an error at every step the hidden cloth moves, of about 40% of that step (RMS). The error forgets itself after
  about two frames.

That matches the physical picture of sections 2 and 7. Whether a buried patch is dragged, left behind or slides is
decided afresh at every jerk of the hand, and nothing visible says which. N8 found 44–56% of hidden steps near 0,
15–17% near 1 and the rest in between, relative to the hand.

**Consequences:**
1. **The honest forecast spread for a hidden particle** is the random-walk law (3.2): σ_τ ≈ κ_eff √(Σ|d_k|²), driven by
   the particle's own (predicted) motion. The filter currently grows hidden noise with distance to the nearest
   visible particle (`enkf.py`, `hetero`), not with motion. A **motion-scaled additive noise**, Var(w_t^i) ∝ κ²|d̂_t^i|²
   with about 2 frames of correlation, is the analytic target for D4 (distributional forecast) and for inflation.
   This is a new, cheap idea (POTENTIAL_SOLUTIONS.md D4).
2. **"Systematic"** means *shared by members using the same model*. All 48 members apply nearly the same δ_k because
   their inputs are nearly the same. It does not mean *persistent in time*. Decorrelating members (section 4) and
   sampling δ_k (D4) both attack this sharing.
3. Since ⟨e,P⟩ ≈ 0 on VR-mid, **no deterministic function of the current inputs can reduce the mean error much**. That
   includes rescaling, bias models and learned correctors on the same inputs. Only new inputs (information) or better
   training data change E[D | inputs]. This agrees with the failed identity-input experiments.

### 3.5 Limitations

- The increment test is a one-member, perfect-observation rollout; the filter's real-tracker errors are not in it.
- The bins pool many episodes, so between-episode heterogeneity can masquerade as growth.
- The 41+ bin (2–14% of frames) behaves differently: VR 1.50, E|e|²/EΣ|d|² 0.44 on VR-mid. Long-buried cloth
  accumulates extra, more persistent error.

### 3.6 Numerical example

A particle hidden for 15 frames whose true steps are five steps of 0.5 spacings and ten steps of 0.05:
- Σ|d|² = 5 × 0.25 + 10 × 0.0025 = 1.275.
- (3.2) with κ_eff = 0.43 predicts RMS error 0.43 × √1.275 = 0.49 spacings, whatever the directions of the steps.
- A proportional law at 14% of the carried distance predicts 0.14 × 3.0 = 0.42 if all steps point the same way
  (|D| = 3.0), but nearly 0 if the cloth went out and came back (|D| ≈ 0).
- The two laws differ most for back-and-forth motion. The random-walk law depends on how much the cloth moved, not on
  where it ended up.

---

## 4. Multi-model ensemble: how much averaging different models can buy

### 4.1 Variables

- M: number of distinct motion models, with members split evenly among them.
- b_m: the drift (shared within model m) of model m.
- s²: its variance, assumed equal across models.
- ρ: pairwise correlation of b_m across models.
- φ: fraction of the single-model mean-square hidden error that is this averageable drift.
- r_M = E_M / E_1: error with M models relative to one model.

### 4.2 Assumptions

- Exchangeable models (equal s², equal ρ).
- The non-drift part (1 − φ) is not changed by mixing models.
- Ratios of the headline statistic (median of episode means) behave like ratios of RMS errors. Monte Carlo
  (`nd_math_ensemble.py`) shows mean-Euclidean and RMS ratios agree to 0.0005 for Gaussian errors.
- The formula is the generic variance of a mean of correlated variables. **It is not from Hagedorn et al. 2005**
  (verification note; inventory contradiction 8).

### 4.3 Derivation

    Var( (1/M) Σ_m b_m ) = s² ( ρ + (1 − ρ)/M )
    r_M² = (1 − φ) + φ ( ρ + (1 − ρ)/M ) = 1 − φ(1 − ρ)(1 − 1/M)                                                (4.1)

Only the product c = φ(1 − ρ) is identifiable from one measurement:

    c = (1 − r_3²) / (2/3),        r_M = √( 1 − c (1 − 1/M) ),        r_∞ = √(1 − c)                              (4.2)

**New observation: every prediction r_M depends only on the measured r_3, not on φ.** Whether the averageable drift is
all of the error (φ = 1, ρ = 0.78) or 60% of it (ρ = 0.63), the predicted gain for M = 6 or M → ∞ is the same. The
spine's saturation claim is therefore more robust than the strong "all error is drift" assumption suggests.

### 4.4 Numbers

DERIVED, `nd_math_ensemble.py`; inputs MEASURED, `research_mix.json`:

    vr_mid: r3 = 0.9225 (change -7.7%), c = 0.2234, rho(phi=1) = 0.777  [phi=0.8: 0.721; phi=0.6: 0.628]
       predicted: M=2 -5.8%, M=4 -8.8%, M=6 -9.8%, M=12 -10.8%, M=48 -11.6%, M->inf -11.9%
       vs the 3-model ensemble: M=6 -2.2%, M->inf -4.5%
       z = 3.48, SE of change ~ 2.2 pts, 95% CI of change [-12.1%, -3.4%]
          -12.1% -> rho 0.659, M=6 -15.4%, M->inf -18.8%;   -3.4% -> rho 0.900, M=6 -4.3%, M->inf -5.1%
    vr_start: r3 = 0.9563 (change -4.4%), c = 0.1283, rho(phi=1) = 0.872
       predicted: M=6 -5.5%, M->inf -6.6%;  95% CI of change [-6.1%, -2.6%] -> M->inf between -4.0% and -9.3%
    to reach -10% / -15% / -20% at M=6 (phi=1) needs rho <= 0.772 / 0.667 / 0.568

The interval uses SE = |change| / z with z from the Wilcoxon p. It treats the median change as approximately normal:
a rough interval, labelled as such.

### 4.5 Meaning

- Three models that differ only in input features (two rest-coordinate variants and the reference) have drift
  correlation about 0.78 on VR-mid and 0.87 on VR start.
- Adding more such models saturates near −12% / −7%.
- To reach −15% with six models, the drift correlation must drop to about 0.67. That requires members that differ in
  **training data or representation**: Gontijo-Lopes et al. find data and framework differences decorrelate more
  than seeds or hyper-parameters ([arXiv 2110.12899](https://www.arxiv.org/pdf/2110.12899), ICLR 2022, read at
  summary level).
- In data assimilation, multi-physics ensembles reduce error mostly through bias diversity plus spread. Meng & Zhang
  2007: an all-wrong four-scheme ensemble "systematically outperforms any of the single-scheme experiments"
  ([MWR 135, Sec. 4a](https://adapt.psu.edu/enkf/ref/MengZhang2007.pdf)).
- Section 3 adds the mechanism. The drift is a sum of per-step random-walk increments, so ρ is the correlation of the
  *per-step* errors of two models on the same input. It can be measured directly in one rollout without running the
  filter: the D1 falsification test, cost minutes.

### 4.6 Limitations

- Exchangeability is false in detail; the three models are not equally good.
- Members per model are 16, so each model's own sampling noise is also averaged, which inflates the apparent gain
  slightly.
- φ is not identifiable from one M. Measuring the gain at M = 2 and M = 3 (or the pairwise ρ directly) separates φ
  from ρ only if (4.1) is wrong, so it is a model check.
- All of it is dev-only; test-set confirmation is pending (DEEP_RESEARCH_REPORT §10 rank 1).

### 4.7 Numerical example

With ρ = 0.78, φ = 1:
- M = 6 gives r_6 = √(0.78 + 0.22/6) = √0.8167 = 0.904, a −9.6% change. The script's −9.8% uses ρ = 0.777.
- On the VR-mid reference 0.672, that is 0.607 against 0.620 for M = 3: a further 0.013 spacings ≈ 0.5 mm.

---

## 5. Observability analysis: the empirical observability Gramian, computed on our model

### 5.1 Variables

- x_s: state at the window start s.
- u: the logged hand trajectory.
- y_t(x_s): model-predicted positions of the particles visible at t, for t = s+1..s+T.
- ε: perturbation size.
- e_j: unit vector of coordinate j.
- W: Gramian, an n × n matrix with n = 3 × (number of hidden particles at s).
- λ: eigenvalues of W.
- σ: observation noise std.

### 5.2 Definition (PUBLISHED, verified form)

Symmetric central differences, from Boyacıoğlu et al. 2024, Sec. 2.2, Eq. 5–7
([arXiv 2310.00127](https://arxiv.org/pdf/2310.00127), preprint), as recorded in
distributional_dynamics_hybrid_filters.md:

    y^{±j}(t) = h( x(t; x_s ± ε e_j, u) ),     Φ_t = [ y^{+1}−y^{−1}, …, y^{+n}−y^{−n} ],     W = (1/(4ε²)) Σ_t Φ_tᵀ Φ_t      (5.1)

The discrete general form, with direction and size sets and with W = Σ_o W_o additive over outputs (sensors), is
Qi, Sun & Kang 2015, Eq. 5 and 7 ([IEEE TPWRS, arXiv 1405.6412](https://arxiv.org/pdf/1405.6412), peer-reviewed).

Measures:
- Krener & Ide's unobservability index 1/√λ_min (reciprocal of the smallest singular value) and condition number
  √(λ_max/λ_min). Corrected 3 Dec (gap round) against the original paper (Krener & Ide, IEEE CDC 2009, Eq. 4 and the
  definitions after it; `gap_estimation_learning.md` B). An earlier draft wrote 1/λ_min; the numbers in §5.5 already
  used the square-root convention and are unaffected.
- Qi et al.'s warning that the trace cannot reveal zero eigenvalues, so λ_min must always be checked.

**Interpretation used here (DERIVED).** For a linear Gaussian approximation, W/σ² is the Fisher information about
x_s from the window. The linearised Cramér–Rao bound on a unit direction v is σ/√(vᵀWv). A coordinate observed
directly in every one of T frames has W_jj = T, so **λ/T is "the fraction of a direct observation"**.

### 5.3 Assumptions

1. The forecast model is deterministic: dropout is 0. Process noise would create spurious observability (Boyacıoğlu
   et al., Sec. 2.4).
2. Local linearisation about the true trajectory. Checked: ε = 0.02, 0.05 and 0.2 give identical percentiles to three
   decimals.
3. Semi-closed-loop: visible particles are reset to the truth after each forecast (the filter's situation with good
   observations). Hidden perturbations persist and act through the model.
4. The model is the reference ParticleFormer only; no PBD blend.
5. One window per episode, at the frame with the most hidden tracked particles, T = 20 frames (2 s at the dataset's
   10 fps).
6. Two output sets: VIS-ONLY = particles visible both at s and at t (information via coupling); ALL = every particle
   visible at t (includes hidden particles that reappear, i.e. direct re-observation).

### 5.4 Computation and cost

- 2n rollouts of T steps per window, batched on the GPU.
- Pilot (DERIVED, `nd_math_gramian.py`): 70 windows, 9,240 hidden coordinates, 18,480 rollouts × 20 steps, 16 s wall
  time on the RTX 4050 (0.2 s per window).
- A full 675-coordinate Gramian needs 1,350 rollouts per window. The measured step latency at batch 1,350 and 225
  particles is 162 ms (section 11), so 20 steps take ≈ 3.2 s per window at 1.2 GB peak GPU memory. W itself is
  675² × 8 B = 3.6 MB.
- The Jacobian-vector-product version (ε → 0) costs the same number of forward-mode passes.

### 5.5 Results (DERIVED, `nd_math_gramian.py`, VR-mid, dev 70, T = 20, ε = 0.05)

    VIS-ONLY eigen lambda/T          pct10/25/50/75/90/99 = [0.0, 0.0, 0.0, 0.0001, 0.001, 0.0184]; share < 0.001 0.90, < 0.01 0.98, < 0.1 1.00
    ALL eigen lambda/T               pct10/25/50/75/90/99 = [0.0, 0.0, 0.0002, 0.0395, 0.0531, 0.1469]; share < 0.001 0.58, < 0.01 0.67
    VIS-ONLY per-coordinate W_jj/T   pct10/25/50/75/90/99 = [0.0, 0.0001, 0.0002, 0.0007, 0.0018, 0.0129]
    CRB std (sigma 0.2) per hidden coordinate, VIS-ONLY: median 2.92 spacings; share > 1 spacing 0.91; share > 0.5 0.98
    collective transl_x  v^T W v / T: VIS-ONLY median 0.0009 (p10 0.0004, p90 0.0018); ALL median 0.0168
    collective transl_y  v^T W v / T: VIS-ONLY median 0.0009 (p10 0.0003, p90 0.0027); ALL median 0.0158
    collective transl_z  v^T W v / T: VIS-ONLY median 0.0026 (p10 0.0009, p90 0.0106); ALL median 0.0224
    collective rot_z     v^T W v / T: VIS-ONLY median 0.0005 (p10 0.0001, p90 0.0018); ALL median 0.0271

With T = 10: 98% of eigen-directions are still below 0.01, and the median per-coordinate bound is 5.1 spacings.

### 5.6 Meaning

**Through the learned model, the visible cloth carries less than 1% of a direct observation about 98% of hidden
directions.**
- Even the strongest 1% of directions reach only 1.8%.
- The per-coordinate Cramér–Rao bound (2.9 spacings median) is three times the filter's actual pooled hidden error
  (0.84–0.95). The forecast already knows the hidden cloth far better than the visible data could tell it.
- The diagonal bound σ/√W_jj assumes all other coordinates known, so it is *optimistic*. The true bound
  √([W⁻¹]_jj)·σ is larger still.
- The collective in-plane motions of the whole hidden set are among the least observable directions:
  - rigid x/y translation: 0.0009 of a direct observation per frame, bound 0.2/√(0.0009 × 20) = 1.5 spacings;
  - in-plane rotation: 0.0005, bound 2.0 spacings.
  These are exactly the "in-plane drift of carried buried cloth" (DEEP_RESEARCH_REPORT §2.1: 79% of the squared
  wrong-layer error is in-plane).
- Vertical translation is three times more observable (0.0026). Depth layering is weakly coupled to visible motion;
  sideways sliding is not.
- With ALL outputs the median is still 0.0002. The 75th percentile (0.04) comes from particles that reappear inside
  the window: direct re-observation, the smoothing route.

**Decision rule (from distributional_dynamics_hybrid_filters.md (C), made operational).**
- Project the filter's actual hidden error at the window end onto W's eigenvectors.
- If ≥ 80% of the error energy lies in directions with λ/T < 0.01, observation-side changes cannot reduce it: tracker,
  gate, localisation, inflation tuning. Stop working on them for hidden error.
- The pilot already shows that 98% of *all* hidden directions are in that set. Unless the error concentrates in the
  top 2%, the rule fires. The projection is the remaining step (EXPERIMENTAL_ROADMAP.md).

**Sensor-side use.** W = Σ_o W_o, so each visible particle's contribution is additive. Ranking visible points by
their contribution to hidden directions tells the tracker where re-identification matters most (Qi et al., Eq. 7).

### 5.7 Limitations

- It measures the **model's** coupling. A model that ignores a true physical coupling declares that direction
  unobservable. The physics (PBD) member should be checked the same way.
- Local, deterministic, one window per episode, chosen at maximum hiddenness, which may bias towards deep stacks.
- VIS-ONLY excludes particles that become visible during the window but were hidden at s.
- Not yet compared with the filter's actual error directions.

### 5.8 Numerical example

Episode 0 of dev (VR-mid):
- s = 62, 55 hidden tracked particles, n = 165, 330 rollouts, 0.39 s.
- Largest VIS-ONLY λ/T = 0.035; median 1.6×10⁻⁵.
- For the median direction over 20 frames the information is 20 × 1.6×10⁻⁵ / 0.04 = 0.008 per unit squared, giving a
  bound of 11 spacings. Even the best direction gets 0.2/√(0.035 × 20) = 0.24 spacings.

---

## 6. Geometry of folded states: how many numbers describe a folded garment?

### 6.1 Rigidity count for a hidden patch

**Variables.**
- A hidden patch is a triangulated disk with n_H hidden vertices.
- n_I interface vertices are pinned (visible, known).
- n_F of the hidden vertices lie on the free boundary.
- E: edges (inextensible distance constraints).
- n_b = n_F + n_I: boundary vertices.

**Assumptions.**
- Generic positions (Maxwell counting); equality constraints on every edge.
- The interface is one contiguous boundary arc with n_I − 1 edges and no interior chords between interface vertices.

**Derivation.**
- For a triangulated disk with V vertices, Euler's formula V − E + F = 1 and 3F = 2E − n_b give E = 3V − 3 − n_b.
- With V = n_H + n_I, the free coordinates number 3n_H.
- The effective constraints are E minus the n_I − 1 edges between two pinned vertices.
- Therefore

      dof = 3n_H − (3n_H + 3n_I − 3 − n_F − n_I − (n_I − 1)) = n_F − n_I + 2                               (6.1)

This reproduces DEEP_RESEARCH_REPORT §3.2.

**Check (DERIVED, `nd_math_geometry.py`, rigidity-matrix rank on a 5 × 5 grid):**

    flap (interface = one side, 5 vertices): n_H 20, n_I 5, n_F 11; formula = 8;  rigidity-matrix dof: generic 8, flat 20
    enclosed hole (interface = whole boundary): n_H 9, n_I 16, n_F 0; formula = -14; generic 0, flat 9
    corner flap (interface = L, 9 vertices): n_H 16, n_I 9, n_F 7; formula = 0; generic 0, flat 16

**Meaning.**
- A flap behind a fold, attached along a short interface, keeps a continuous family of shapes (8 dof here: hinge plus
  bending).
- An enclosed hole is over-determined.
- **A perfectly flat sheet is infinitesimally flexible out of plane at every hidden vertex** (flat dof = n_H). That is
  why layered flat stacks are geometrically undetermined in depth, and why depth or contact must supply it.

**Limitations.**
- Cloth is a short map, not an isometry. 39–43% of near pairs of hidden cloth are compressed > 10% (MEASURED,
  SfT Fact 4), so equality constraints over-count.
- The measured reach of the geometric remedies is 1–2% (ruling extension) and 0.3% (hole interpolation) of hidden
  frames (DEEP_RESEARCH_REPORT §3.2).

**Example.** The flap case above: 20 hidden vertices = 60 coordinates, reduced to 8 by inextensibility plus a known
5-vertex hinge. But if 40% of edges are slack (inequalities), the count is no longer finite in that direction.

### 6.2 Simple-fold parametrisation

PUBLISHED theory from Akitaya, Demaine & Ku, *Computing Flat-Folded States*, 8OSME 2024, Theorem 1 and Theorems 4–6
([PDF](https://erikdemaine.org/papers/FlatFolder_OSME2024/paper.pdf)). Own derivation recorded in
topology_folding_representations.md.

A state reached by k all-layers simple folds of a flat sheet is fixed by:
- a planar pose g ∈ SE(2) (3 dof);
- one fold line per fold (2 dof each);
- at most 4 discrete choices per fold (which side moves, over or under).

Hence the continuous dimension is **3 + 2k = 5, 7, 9, 11 for k = 1–4**, against 675 particle coordinates:
- add 1 hinge angle for a fold in progress;
- add 3 for a 3-D pose.

Given the fold sequence, the layer order is unique, so no NP-hard search is needed.

**Limitation:** a T-shirt is already two layers, has sleeves, and its hidden layers are slack. The residual of this
model on VR-Folding ground truth is unmeasured; it is the D3 go-check in EXPERIMENTAL_ROADMAP.md.

### 6.3 Rigid pieces per step versus raw coordinates (MEASURED, N2, `nd_pieces.json`)

- Greedy RANSAC covers 75–92% of particles per step with a median of 5–9 rigid pieces (p10–p90: 1–15). That is about
  30–54 motion parameters against 675 coordinates.
- The motion is low-dimensional.
- **But only 1.6–11% of moving hidden particles share a piece with ≥ 3 visible tracked particles.** The
  low-dimensional description does not help observation, because the hidden pieces are separate pieces.

### 6.4 How much a top view says about layer order

**Variables.**
- S: the set of distinct folded states of an N × N grid sheet after k axis-aligned all-layers simple folds.
- Observation O1: silhouette only.
- Observation O2: silhouette plus the identity of the top particle in each cell, i.e. a perfect tracker.

**Assumptions.**
- Uniform prior over distinct states. This is not a human fold distribution.
- Idealised rigid flat folds, no slack, no sleeves.

**Derivation.** Under a uniform prior, the posterior given observation o is uniform over the |S(o)| states that
produce o, so

    H(state | obs) = Σ_o (|S(o)|/|S|) log2 |S(o)|,    P(ambiguous) = Σ_{o: |S(o)|>1} |S(o)| / |S|              (6.2)

**Results.** I re-ran `nd_fold_stamps.py` and `nd_fold_grid.py` (1–14 s each); the outputs match the topology note
exactly. The added state-weighted measures are DERIVED, `nd_math_folds.py`:

    N=6 k=2: states    1000  H(state)  9.97 bits | silhouette: H(state|obs)  6.31 | sil+top IDs: H 0.40 bits, ambiguous obs 0.22, by state 0.38 | hidden positions: H 0.060, by state 0.06
    N=6 k=3: states   13648  H(state) 13.74 bits | silhouette: H  9.90 | sil+top IDs: H 1.32 bits, ambiguous obs 0.34, by state 0.63 | positions: H 0.320, by state 0.30
    N=6 k=4: states  129796  H(state) 16.99 bits | silhouette: H 13.30 | sil+top IDs: H 2.75 bits, ambiguous obs 0.52, by state 0.85 | positions: H 0.699, by state 0.49
    N=8 k=3: states   39976  H(state) 15.29 bits | silhouette: H 10.51 | sil+top IDs: H 1.21 bits, ambiguous obs 0.26, by state 0.55 | positions: H 0.350, by state 0.22
    N=15 k=2: states   8080  H(state) 12.98 bits | silhouette: H  6.94 | sil+top IDs: H 0.36 bits, ambiguous obs 0.13, by state 0.26 | positions: H 0.113, by state 0.05

The stamp foldings (1 × n strip) reproduce OEIS A000136 for n = 1–9: 1, 2, 6, 16, 50, 144, 462, 1392, 4536
([OEIS A000136](https://oeis.org/A000136)). With the top stamp fixed: 1, 1, 2, 4, 10, 24, 66, 174, 504. So seeing the
top stamp removes exactly log2 n bits, 3.17 of 12.15 bits for n = 9.

**Meaning.**
- A silhouette-only top view leaves 6–13 bits: hundreds to thousands of states.
- A perfect tracker of the visible surface leaves 0.4–2.75 bits about the full state.
- But only 0.06–0.70 bits about hidden **positions**. Hidden positions are nearly determined; **layer order is not**.
- Weighted by states, 26–85% of folded states (k = 2–4) are layer-order ambiguous, and 5–49% are position-ambiguous.
- Observing the fold *history* (each fold as it happens) makes the simple-fold state unique, so the information must
  come from tracking actions over time.

> **Disagreement with the spine (A4 L2).** The spine says layer order is ambiguous "in 13–52% of folded states". The
> enumeration's 13–52% is the share of distinct **observations** that are ambiguous. Ambiguous observations are
> shared by several states each, so the share of **states** whose observation is ambiguous is higher: 26–85%. The
> qualitative conclusion stands and becomes stronger.

**Limitations.** Uniform prior; axis-aligned grid folds only. Real garments start with two layers.

### 6.5 Numerical example

The 15 × 15 grid (225 particles, our resolution) after two folds:
- 8,080 states, 13.0 bits.
- A perfect top-view tracker leaves 0.36 bits on average, and 26% of states have a twin with a different hidden layer
  order but the same view.
- In a filter, about one in four folded states needs the layer order from history (the non-crossing side memory, D3)
  or from touch (section 9).

---

## 7. Mechanics: when should buried cloth ride with the layer above, and what does the simulator do?

### 7.1 Variables

| Symbol | Meaning | Value |
|---|---|---|
| µs, µk | static and kinetic fabric-on-fabric friction coefficients | cotton wovens µs 0.57–1.14, µk 0.12–0.72 (PUBLISHED, Sülar et al. 2013, Table 4, [PDF](https://nopr.niscpr.res.in/bitstream/123456789/24993/1/IJFTR%2038(4)%20349-356.pdf)); VR-Garment Obi asset µs 1.0, µk 0.6 (PUBLISHED, [repo](https://github.com/xiaoxiaoxh/VR-Garment), `HighStaticFriction.asset`) |
| ρ_A | areal density | jersey 0.137–0.229 kg/m² (PUBLISHED, Ijaz et al. 2023, Table 1, [PDF](https://www.paspk.org/wp-content/uploads/2024/03/ES-822.pdf)) |
| g | gravity | 9.81 m/s² during folding (verification note: VR-Garment script restores −9.81 after loading; −3 only during loading and an automatic grasp routine) |
| a | horizontal acceleration of the stack | — |
| θ | stack tilt | — |
| B | bending rigidity per unit width | 100% cotton single jersey KES B = 0.0066 gf·cm²/cm (PUBLISHED, trade table, [fibre2fashion PDF](https://static.fibre2fashion.com/articleresources/PdfFiles/60/5963.pdf)); patent range 0.002–0.05 |
| c | bending length = (B/(ρ_A g))^(1/3) | — |
| A | flap area | 10 × 10 cm (ASSUMED) |

### 7.2 Assumptions

- Coulomb friction.
- A rigid flap on a horizontal layer, with the normal load equal to the weight of the flap plus one covering layer.
- A minimum-jerk hand motion (ASSUMED as a model of human folding).
- 1 gf·cm²/cm = 9.81×10⁻⁵ N·m.

### 7.3 Derivations (DERIVED, `nd_math_mechanics.py`)

**(a) Inertial slaving.** A flap accelerated with its support sticks if

    m a ≤ µs m (g + a_z)  ⇒  a ≤ µs g

Mass cancels.

    g=9.81: mus 0.57 → 5.59 m/s², 0.60 → 5.89, 1.00 → 9.81, 1.14 → 11.18
    g=3.00: mus 1.00 → 3.00 m/s²

A minimum-jerk move x(t) = D(10s³ − 15s⁴ + 6s⁵) has peak acceleration 5.774 D/T²:
- 0.4 m in 1 s → 2.31 m/s²;
- 0.4 m in 0.5 s → 9.24 m/s².

**(b) Tilt.** The flap sticks if tan θ ≤ µs: θ_max = 29.7° (µs 0.57), 45.0° (1.0), 48.7° (1.14).

**(c) Force budget against tension pulled through the fabric.**

    F_friction = µs · 2 ρ_A g A

With ρ_A = 0.18, g = 9.81, µs = 0.6: 21 mN = **2.2 gram-force** per 10 × 10 cm flap. The range over ρ_A 0.14–0.23 and
µs 0.6–1.0 is 1.7–4.6 gram-force.

A 1 N pinch (ASSUMED) transmits up to 600 mN of shear per interface, about 30 times more.

**(d) Bending length and buckling.**
- c = 0.72 cm (B = 0.0066, ρ_A = 0.18) = **0.17 spacings**. The range over the B and ρ_A ranges is 0.44–1.53 cm =
  0.11–0.37 spacings.
- Euler buckling load per unit width over one spacing (L = 4.1 cm): π²B/L² = 3.8 mN/m.
- Static friction per unit width under one layer: µs ρ_A g L = 43 mN/m, i.e. **11 times larger** (1.5 times at the
  stiffest B = 0.05).

### 7.4 Physical meaning (predictions)

1. **Inertia does not unslave buried layers at normal gravity.** Typical human hand accelerations (2–9 m/s²) are below
   µs g (5.6–11 m/s²).
2. **Tension does.** Any taut fabric path from the hand to the buried patch carries forces of order 0.1–1 N, which is
   50–500 times the 2 gram-force friction budget. So "slaved to the layer above" can only hold for **slack patches not
   on a tension path**, and in a carry many buried patches are on one.
3. Once covered, a compressed patch cannot relax elastically at the particle scale (friction 11 times the buckling
   load). Hidden slack is a **memory state**: frozen until lifted or dragged. This is consistent with the 39–43%
   compressed pairs.
4. The fold-loop thickness scales with c = 0.5–1.5 cm (0.1–0.4 spacings). That is below the particle spacing, so the
   225-particle state cannot resolve wrinkle geometry.

### 7.5 Comparison with the simulator data (MEASURED, N1/N6)

    N6 slip ratio |d_i − d_cover|/|d_i| by hand acceleration (assumed 10 fps), n = 277,348:
     0.00 (no hand)        median 0.626 (p25 0.34, p75 1.16)
     0.00- 1.33 m/s^2      median 0.628 (p25 0.34, p75 1.18)
     1.33- 3.29 m/s^2      median 0.606 (p25 0.29, p75 1.38)
     3.29- 4.41 m/s^2      median 0.576 (p25 0.28, p75 1.31)
     4.41-14.56 m/s^2      median 0.570 (p25 0.26, p75 1.30)
    change lowest → highest bin −0.056 (friction-limited prediction: rise from < 0.4 to > 0.8)
    25% of samples lie above 3.3 m/s² (would slip if g = 3, µs = 1); at most 10% could exceed 9.81

- Friction slaving at g = 9.81 predicts a slip ratio near 0 for at least 90% of samples, rising only above
  µs g ≈ 10 m/s².
- At the hypothetical g = 3 it predicts a jump for the 25% of samples above 3 m/s².
- **The data show neither: relative motion is 57–63% of own motion at every acceleration, even with no hand
  attached.** The buried particle and the visible particle above it are not a stuck pair.
- N1: the median buried particle's relative step is 0.81 / 0.77 of its own step.

### 7.6 Resolution

The gravity verification note (gravity likely 9.81 during folding) removes the "low gravity lets layers slip"
explanation. N6's flatness would contradict it anyway. Four explanations remain, not mutually exclusive:

1. **Tension, not inertia**, drives buried motion. That is prediction 2 above, and it is what real cloth would do
   too. N8 supports this: 15–17% of hidden steps move with the hand (ratio ≈ 1), 44–56% stay (≈ 0).
2. **The covering particle is not in frictional contact.** The nearest visible particle above is a median 1.69 / 1.47
   spacings away in xy (N1), i.e. about 6–7 cm, and the measured stack gap is 0.70 spacings ≈ 2.9 cm. That is ≫ the
   0.9 mm fabric thickness and ≫ c. At 225-particle resolution, "the layer above" is often another part of the
   garment several centimetres away, possibly with layers in between.
3. **Obi's contact is under-resolved.** Self-collision uses 3 iterations at SOR 0.34 and friction 1 iteration
   (physics_simulators_round2.md). Contacts may pop in and out, so effective static friction is below µs = 1.0.
4. **The grasp pins 8 mesh particles**, about 1.06 tracked particles (1,700 / 225 = 7.56 mesh particles per tracked
   particle). Layers under a pinch are not clamped, unlike a real pinch (600 mN of shear capacity).

**What the contradiction means.**
- On VR-Folding, a friction-slaving prior (copy the covering layer's motion) is wrong. N1 measured it 49% worse than
  the filter even as an oracle.
- Whether it is wrong for real cotton **cannot be decided from this simulator**. Explanations 1 and 2 also hold for
  real cloth; 3 and 4 are simulator artefacts.
- This is limit L5 in action. The test needs a second simulator or real data (D8; EXPERIMENTAL_ROADMAP.md).

### 7.7 Limitations

- Friction values are for wovens at 118 Pa, about 60 times the load of one jersey layer (µ rises as load falls).
- The fps is assumed to be 10.
- The N6 cover is the nearest visible particle above within 2 spacings in xy, not a verified contact partner.

---

## 8. Which single number to report, and how to train a forecast that reports its own uncertainty

### 8.1 Euclidean loss: mean, geometric median, or a cluster

**Variables.**
- Ensemble members x^(m).
- Report x̂.
- Loss L(x̂) = E‖x̂ − x_true‖ (not squared).

**Result 1 (standard).** For a calibrated posterior, the minimiser of expected Euclidean loss is the **geometric
median**, not the mean. The mean minimises squared loss.

**Result 2 (two-mode lemma).**
- Assumptions: the truth lies at cluster A (centre a) with probability q, else at B (centre b); the ensemble puts
  weight w > 1/2 on A.
- For a report on the segment, x̂ = a + u(b − a) with u ∈ [0, 1], the expected loss is

      L(u) = |b − a| · ( q u + (1 − q)(1 − u) )

  This is **linear** in u, so the optimum is an endpoint. Off-segment points are worse.
- The ensemble mean sits at u = 1 − w. The mean beats the majority cluster (u = 0) iff

      q(1 − w) + (1 − q)w < 1 − q  ⇔  q(2 − 2w) < 1 − w  ⇔  **q < 1/2**                                        (8.1)

  This holds **for any w > 1/2**. If the majority cluster is right less than half the time, the mean wins.

**Check (DERIVED, `nd_math_estimators.py`), 48 members, clusters 1 spacing apart, within-cluster sd 0.15:**

    w=0.8, q=0.8 (calibrated):   mean 0.404  geometric median 0.381  majority-cluster centre 0.387
    w=0.8, q=0.3 (anti-calibr.): mean 0.669  geometric median 0.742  majority-cluster centre 0.789
    w=0.6, q=0.4:                mean 0.562  geometric median 0.609  majority-cluster centre 0.702

**Meaning.**
- Our filter measured the geometric median +1.6% worse than the mean, and the dominant-cluster report +10% to +22%
  worse (MEASURED, DEEP_RESEARCH_REPORT §4 #1, #6).
- By (8.1), the majority is right less than half the time. Combined with N3/N8, the weights of the ensemble's modes
  are not calibrated, so the mean's hedging is the better report today.
- If a distributional forecast (D4) makes mode weights calibrated, the geometric median should then beat the mean.
  That is a falsifiable prediction to check after D4.

### 8.2 Proper scores for training ensemble-generating dynamics

PUBLISHED, Lang et al., AIFS-CRPS, Eq. 1–3 ([arXiv 2412.15832](https://arxiv.org/html/2412.15832)), as recorded in
distributional_dynamics_hybrid_filters.md. For M members x_j and truth y, per scalar component:

    CRPS    = (1/M) Σ_j |x_j − y| − 1/(2M²)       Σ_j Σ_k |x_j − x_k|
    fCRPS   = (1/M) Σ_j |x_j − y| − 1/(2M(M−1))   Σ_j Σ_k |x_j − x_k|
    afCRPS_α = (1/M) Σ_j |x_j − y| − (1 − ε)/(2M(M−1)) Σ_j Σ_k |x_j − x_k|,    ε = (1 − α)/M,  α = 0.95            (8.2)

**Why "fair" matters for us (DERIVED, `nd_math_estimators.py`).** Truth ~ N(0,1), members ~ N(0, s²); the expected
score was minimised over s:

    M= 2: argmin s  CRPS ≤0.50 (edge of grid) | fair 1.00 | almost-fair(0.95) 0.95
    M= 4: argmin s  CRPS 0.60 | fair 1.00 | almost-fair(0.95) 1.00
    M=48: argmin s  CRPS 1.00 | fair 1.00 | almost-fair(0.95) 1.00

- With the 2–4 samples per training example that fit a 6 GB GPU, **plain ensemble CRPS rewards an ensemble half as
  wide as the truth**. Fair CRPS is minimised by members drawn from the true distribution.
- Almost-fair CRPS trades a slight under-dispersion at M = 2 (0.95) for avoiding fCRPS's degeneracy. AIFS-CRPS notes
  that if all members but one equal the observation, the remaining member "can take any value".
- CRPS and its multivariate extension, the energy score E‖X − y‖ − ½E‖X − X'‖, are strictly proper: the expected
  score is minimised only by the true predictive distribution. This is a standard result, Gneiting & Raftery 2007,
  JASA. It was not re-opened in this research.

**Meaning for the forecast.**
- An MSE-trained model learns E[D | inputs]; section 3 shows that is close to what ours does.
- A fair-CRPS-trained model learns the *distribution* of D | inputs. Its members then spread with the
  random-walk law (3.2).
- The mean error changes only if the conditional mean changes. The published PDE and weather results show ensemble-mean
  gains of 5–30%: FGN −5.8% ensemble-mean RMSE vs GenCast ([arXiv 2506.10772](https://arxiv.org/html/2506.10772),
  App. A.5.2); retrofitted surrogates up to −30% VRMSE, but worse on one steady regime
  ([arXiv 2603.01949](https://arxiv.org/html/2603.01949v1)).
- So the expected main benefit for us is **calibration and member decorrelation** (section 4), with a mean-error gain
  that is uncertain.

**Limitations.**
- CRPS scores marginals; joint (spatial) structure needs coherent noise (FGN's 32-d global noise, or per-patch noise)
  or the energy score.
- The "fair" property is for exchangeable members drawn i.i.d. from the model.

---

## 9. Sensing geometry: what extra views and touch can add

### 9.1 Extra views (N5 splat model)

**Variables.**
- View direction d.
- Splat radius r: particle i is occluded if another particle within lateral distance r is closer to the camera by
  more than 0.15 spacings.
- Floor: the share of truly top-hidden particles that the TOP view itself calls visible, which is the model's false
  positive rate.

**Assumptions.** 225 point particles stand in for a surface. The radius is calibrated by agreement with the dataset's
own top-view visibility.

**Calibration and net gains (DERIVED, `nd_math_sensing.py` from MEASURED `nd_views*.json`):**

    r=0.6 vr_mid  : agreement 0.805, floor 0.291 | below 0.338 (net +0.047) | any of 4 obliques 0.554 (net +0.262) | below or any 0.707 (net +0.415)
    r=1.0 vr_mid  : agreement 0.840, floor 0.088 | below 0.121 (net +0.034) | any of 4 0.206 (net +0.118, union bound 0.297) | below or any 0.294 (net +0.206)
    r=1.0 vr_start: agreement 0.864, floor 0.089 | below 0.151 (net +0.062) | any of 4 0.190 (net +0.101) | below or any 0.302 (net +0.213)
    r=1.4 vr_mid  : agreement 0.763, floor 0.032 | below 0.065 (net +0.033) | any of 4 0.089 (net +0.057) | below or any 0.146 (net +0.113)

r = 1.0 maximises agreement (84–86%), which makes it the calibrated radius.

**Meaning.**
- Net of the floor, a below-table camera sees **3–6 points** more of the top-hidden tracked cloth; four 45° obliques
  see **10–12 points**.
- The results are robust in sign across r = 0.6–1.4. They are not robust in size: the oblique net gain ranges from
  +0.06 to +0.26, and r = 0.6 has a 29% false-visible floor.
- The union bound (0.297 vs 0.206 observed) shows the four obliques overlap heavily: they see the same stack edges.
- Folded tracked cloth is buried mid-stack, face-down between layers. No external camera sees it.
- What extra views can do: re-identify visible cloth (identity errors are a large real-tracker cost: +20% to +75%);
  observe stack thickness and edges; see newly revealed surface.
- What they cannot do: see mid-stack layers.

**Limitations.** Crude point-splat model, sparse particles, 225-particle resolution; no image formation.

### 9.2 Tactile layer count as a discrete observation

**Variables.**
- L ∈ {0,1,2,3}: true number of layers in the gripper.
- S: the sensor's reading.
- C(l, s) = P(S = s | L = l): the confusion matrix.
- Prior p(L).

**Published confusion matrix.** Tirumala et al. 2022, ReSkin + kNN, Table I
([arXiv 2207.11196](https://arxiv.org/pdf/2207.11196v1)), as recorded in manipulation_task_state.md:

| true \ predicted | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 0 | 1.000 | 0 | 0 | 0 |
| 1 | 0 | 0.999 | 0.001* | 0 |
| 2 | 0.030 | 0.004* | 0.866 | 0.100 |
| 3 | 0.128 | 0.256 | 0.138 | 0.478 |

\*Cells not recorded in the note (row remainders 0.001 and 0.004); ASSUMED placements. The effect is < 0.01 bit.

**Derivation.**

    I(L; S) = H(L) − Σ_s P(s) H(L | S = s)

The Bayes accuracy is Σ_s max_l p(l)C(l, s).

**Results (DERIVED, `nd_math_sensing.py`):**

    prior uniform 0-3                         : H(L) 2.000 bits, I(L;S) 1.323 bits (66% of H), Bayes accuracy 0.836
    prior folding grasp (ASSUMED 1:.5, 2:.35, 3:.15): H 1.441, I 0.985 (68%), Bayes accuracy 0.894
    prior 1 vs 2 only (0.5/0.5)               : H 1.000, I 0.976 (98%), Bayes accuracy 0.998
    prior 2 vs 3 only (0.5/0.5)               : H 1.000, I 0.448 (45%), Bayes accuracy 0.864

**Meaning.**
- A static tactile skin settles "did I grab one layer or two?" (0.98 of 1 bit) but only half-settles "two or three?"
  (0.45 bit).
- DenseTact with a rubbing motion reports 98.21% overall layer-count accuracy
  ([arXiv 2409.09849](https://arxiv.org/abs/2409.09849); per-class breakdown not verified). That would raise the
  2-vs-3 information substantially.
- In the filter, the reading is a likelihood over the discrete layer state at the grasp: it reweights members or
  hypotheses (D3 × D7).
- It is the only sensor that observes the quantity section 6.4 shows a top view cannot resolve (layer order and
  count). It says nothing about the in-plane drift of cloth away from the gripper.

**Example.** Prior 1 or 2 layers (0.5/0.5). A reading "2" gives P(L = 2 | S = 2) = 0.866 × 0.5 / (0.866 × 0.5 +
0.001 × 0.5) ≈ 0.999.

**Limitations.** Towels on a test rig, not garments mid-fold. Real 2-layer grasp success is lower than classifier
accuracy (7/10 on the training towel; 4/10 and 1/10 on unseen cloth; Table III).

---

## 10. Full-garment state (N7): why conditioning a learned model on a subset is a distribution shift

### 10.1 Variables

- Full particle set U (|U| = 225); filter subset S ⊂ U (tracked nodes); complement S^c (never-seen in the state).
- f_θ: the learned one-step map. It takes a token set and returns a displacement per token.
- Token features: x_i − c_X, with c_X = the mean of the positions it is given.

### 10.2 Assumptions

- The model was trained on windows of the **whole garment**: `experiments/vrf_pipeline.windows_vr` uses X[t] with all
  225 particles.
- At test time it is given only S.

### 10.3 Derivation

Training targets the conditional law of the next step given the full configuration, p(Δx_S | x_U, g). At test time
the correct target is

    p(Δx_S | x_S, g) = ∫ p(Δx_S | x_S, x_{S^c}, g) p(x_{S^c} | x_S, g, history) dx_{S^c}                           (10.1)

That is the full-garment law **averaged over the unseen particles**. The trained f_θ never learned to do this averaging.
Fed x_S alone, it computes f_θ(x_S) — the full-garment rule applied to a garment that has no folded-under part. That
is a covariate shift with two components:
- (i) the centroid c_S ≠ c_U shifts every position feature;
- (ii) the attention context of S^c is missing.

### 10.4 Quantification (DERIVED, `nd_math_subset.py`; ground truth and N7 rollouts, dev 70)

    VR mid:   Q/225 median 0.34 | centroid offset |c_S − c_U| median 0.63 spacings (p90 1.07) | hidden tracked: share of 3-D neighbours (<1.5) not in state 0.59
              mean error on hidden tracked: A0 0.948 | A0c (oracle full centroid) 0.986 (+3.9%) | A full state 0.817 (−13.8%)
              per-episode gain A vs A0: median −14.7%, better on 0.87, Wilcoxon p 3.2e-11; A0c vs A0 better on 0.41
    VR start: Q/225 0.48 | centroid offset 0.31 (p90 0.53) | missing neighbours 0.49
              A0 0.901 | A0c 0.940 (+4.3%) | A 0.841 (−6.7%);  gain A vs A0 median −7.0%, better on 0.89, p 2e-10
    Spearman(per-episode gain, Q/225 | centroid offset | missing-neighbour share): |r| ≤ 0.15, p ≥ 0.2 (both protocols)

The test has three variants:
- A0: today's subset state.
- A0c: subset state with the model's centroid replaced by the true full-garment centroid. An oracle isolating
  component (i). The sanity check shows the re-implemented step matches the library step to 2.4×10⁻⁷.
- A: full 225-particle state.

**Prediction written before the run:** A0c recovers less than half of the A0 → A gap. **Result:** it recovers none.
It makes the error worse.

### 10.5 Meaning

- In VR-mid, two-thirds of the garment is missing from the model's input. For a hidden tracked particle, 59% of its
  3-D neighbours within 1.5 spacings (the layers around it) are absent.
- Correcting the centroid alone hurts (+3.9% / +4.3%), because the subset tokens then sit off-centre, which is another
  shift. **The useful information is the context of the folded-under particles themselves**, not a coordinate
  convention. So D2a (full template state) is the right fix; a cheaper centroid hack is ruled out.
- The gain is broad. 87–89% of episodes improve, and no simple episode descriptor predicts its size: not visible
  share, not centroid offset, not missing-neighbour share. The benefit is general.

### 10.6 Caveat: oracle initialisation in VR-mid

- A starts never-seen particles at their **true** positions at t0.
- In VR start the garment is flat at t0, and the template supplies those positions. The −6.7% is therefore realistic.
- In VR-mid the garment is half-folded at t0, so part of the −13.8% is information the filter would not have.
- A realistic VR-mid test needs a completion prior for S^c. Its error σ_c at t0 then propagates like any hidden error
  (section 3).
- The D2a go rule (≥ 3% VR start, mid not worse) is the right first test. VR-mid's realistic value lies between 0
  and −13.8% and cannot be computed without that prior.

### 10.7 Numerical example

A VR-mid episode with Q = 75 tracked particles:
- The full state adds 150 particles: state dimension 225 → 675.
- ParticleFormer cost per step rises from 2.2 ms to 5.6 ms for 48 members (measured, section 11).
- The EnKF analysis cost depends on observed coordinates and state size: 7 ms → 17 ms (measured).
- A total of about +13 ms per frame buys −6.7% (VR start, realistic) on the pooled hidden error.

---

## 11. Computational requirements of candidate solutions

**Assumptions.**
- RTX 4050 laptop GPU (6 GB) and a laptop CPU (numpy).
- fp32; batch inference.
- Real time = 10 fps (VR-Folding is recorded at 10 FPS, supplement A.2, physics_simulators_round2.md), so the budget
  is 100 ms per frame.
- FLOPs = 2 × multiply-adds.

**Analytic cost of one ParticleFormer step per member (DERIVED, `nd_math_compute.py`).** With L = Q + 2 tokens,
d = 128, 3 layers, feed-forward 2d, input width f = 12:

    FLOPs = 2 [ L(f d + d²) + 3( L·4d² + 2 L² d + L·4d² ) + Q(d² + 3d) ]                                          (11.1)

    Q= 75:  74.9 MFLOP/member; x48 =  3.60 GFLOP per frame; attention share 0.12
    Q=100: 103.2 MFLOP/member; x48 =  4.95 GFLOP per frame; attention share 0.15
    Q=225: 273.3 MFLOP/member; x48 = 13.12 GFLOP per frame; attention share 0.29

The attention term alone (4L²d per layer) is 0.77 GFLOP (Q = 100) vs 3.8 GFLOP (Q = 225) for 48 members. Attention
matrix memory is 48 × 4 heads × L² × 4 B = 8 MB vs 40 MB per layer.

**Measured latencies (DERIVED, `nd_math_compute.py`; the PF step uses the real checkpoint):**

    ParticleFormer step  Q= 75 batch 48:   1.88 ms, peak 17.6 MiB     batch 1350:  47 ms, 420 MiB
                         Q=110 batch 48:   2.22 ms, peak 24.2 MiB     batch 1350:  65 ms, 610 MiB
                         Q=225 batch 48:   5.62 ms, peak 46.3 MiB     batch 1350: 162 ms, 1232 MiB   (~2.3 TFLOP/s achieved)
    EnKF analysis (CPU)  state 3x75,  p=3x40:   7.5 ms      state 3x225, p=3x100: 16.8 ms      state 3x225, p=3x150: 36.8 ms
    ResNet-34 forward, batch 1 (random weights): 256x256 8.0 ms; 480x640 9.1 ms

| Component | Complexity | Latency per frame (measured or estimated) | Memory | Notes / assumptions |
|---|---|---|---|---|
| Today's filter (research code) | — | 2–10 s per episode (SDK_DESIGN.md) ≈ 30–240 ms per frame; earlier 4–22 s (PROJECT_REVIEW.md) ≈ 60–540 ms | — | episodes of 69 frames mean (dev), of which VR-mid processes ≈ 41. The PF step (2–6 ms) and EnKF (7–37 ms) are small parts; the rest is PBD physics, rendering for association and Python overhead (inferred, not profiled) |
| EnKF analysis, global solve + Schur localisation | O(Ne·n·p + Ne·p² + p³ + n·p²), n = 3Q, p = 3·n_vis | 7–37 ms CPU | p² floats (≤ 2 MB) | LETKF-style local analysis would be Q·O(Ne³ + Ne²·p_loc) ≈ 225 × (48³ + 48² × 60) ≈ 56 MFLOP (DERIVED estimate), similar |
| Full-garment state (D2a) | Q: 75–110 → 225 | PF +3.4 ms; EnKF +10–30 ms | +30 MiB | section 10 |
| Multi-model ensemble (D1), M models | same members, M weight sets | ≈ M separate batches of 48/M: ≤ M × 1.3 ms launch-bound at small batch | M × 1.7 MB weights | measured batch-1 step 1.3–1.5 ms shows the launch floor; batch 16 ≈ batch 48 cost |
| Distributional dynamics, noise-injection (FGN / CRPS retrofit, D4) | one sample per member | unchanged at inference (one forward per member) | + noise MLP | training ≈ M_train times batch cost (M_train = 2–4) (PUBLISHED: Diaconu et al. "modest" cost; AIFS-CRPS trains with 2–4 members) |
| Diffusion / flow-matching one-step model | S denoising steps | ×20–100 slowdown (PUBLISHED, Kohl et al., [arXiv 2309.01745](https://arxiv.org/html/2309.01745v3)): 44–220 ms at Q = 110 | similar | exceeds the 100 ms budget at the upper end |
| IMM / RBPF with K motion modes (D9) | per-patch rigid transform per mode + one shared learned forecast | < 1 ms extra for P ≈ 15 patches × K = 5 modes | negligible | if each mode needed its own learned forecast: ×K (5 × 2.2 = 11 ms). Joint mode enumeration is impossible: 5¹⁵ ≈ 3×10¹⁰ |
| Fold-hypothesis bank (D3), H hypotheses | H × (forecast + analysis) unless shared | H = 1–3 typical, ≤ ~100 worst case for k = 4 (section 6.4) | ×H | the Akitaya constraint check is O(n³) with n ≤ 16 faces: trivial |
| Observability Gramian (diagnostic, D10) | 2n rollouts × T | measured 0.2 s per hidden-only window (n ≈ 130, T = 20); full n = 675: ≈ 3.2 s per window | 1.2 GB peak | offline only |
| Canonical (panel, u, v) correspondence net (D2b) | one image network per frame | ResNet-34 backbone 8–9 ms + head (unmeasured) | ~100–200 MB (estimate) | the CoRL 2025 in-air system uses a ResNet-34 backbone ([arXiv 2509.03889](https://arxiv.org/html/2509.03889)) |
| TAPNext++ tracker | — | ~17 fps ≈ 59 ms per frame (MEASURED, SDK_DESIGN.md; inventory §5.3) | — | the largest single item in the budget |

**Real-time budget.** Tracker 59 ms + PF 2–6 ms + EnKF 7–37 ms + correspondence net about 10 ms = 78–112 ms. That is
at the edge of 10 fps. The physics and rendering parts of today's research code must be optimised before anything is
added. The candidate solutions themselves (D1, D2a, D4 with noise injection, D9, D3) each cost under 15 ms. Only
diffusion-type forecasts break the budget.

**Limitations.** Microbenchmarks with random inputs. CPU numpy timings depend on the BLAS build. Full-filter
profiling was not done.

---

## 12. Data requirements: learning curves and sample sizes

### 12.1 Learning curve (MEASURED inputs; DERIVED fits, `nd_math_samples.py`)

    phase3 (older protocol, 60 test eps): N 40 → 80 → 161 garments
        VR start median 0.755 → 0.676 → 0.667 : alpha 0.089, -6.0% per doubling
        VR-mid   median 0.824 → 0.744 → 0.731 : alpha 0.085, -5.8% per doubling
    step0 (dev 70, simulated tracker): 161 → 672 garments
        VR start 0.660 → 0.589 (-10.8%): alpha 0.080, -5.4% per doubling
        VR-mid   0.705 → 0.670 (-5.0%):  alpha 0.036, -2.4% per doubling

The model is e(N) = c N^(−α).
- **VR start** follows a stable power law with α ≈ 0.08–0.09 across 40 → 672 garments: about −5 to −6% per doubling.
- **VR-mid** flattened from α 0.085 to 0.036 above 161 garments. Mid-manipulation error is approaching a floor that
  more of the same data does not move. That is consistent with sections 2–3: the conditional mean of an
  under-determined motion is learned early.
- Extrapolation: a further doubling (about 1,350 garments) predicts −5.4% (start) and −2.4% (mid).
- But VR-Folding's Shirt Folding split has 989 instances and 993 videos (supplement Table 4,
  physics_simulators_round2.md), and 742 T-shirts are already used. **More data of this kind is nearly exhausted**:
  at most a few hundred more videos, if all of the split is usable, and doubling is not possible from this source.
  Further data must come from another source (ClothCastBench's 10k simulated episodes, own simulator), which brings
  a domain shift.

### 12.2 Per-episode variability and sample sizes

SD of the paired log ratio between two configurations on the same episodes:

    VR-mid   672 vs 161:            mean -5.9%, SD 0.092, better on 76%, Wilcoxon p 1.6e-06
    VR-mid   noise x0.5 vs current: mean -2.0%, SD 0.075
    VR start 672 vs 161:            mean -9.7%, SD 0.090, better on 86%, p 1.5e-10
    VR start noise x0.5 vs current: mean +1.3%, SD 0.039
    implied by the 3-model result (crude, from median change and Wilcoxon z): VR-mid SD ≈ 0.194, VR start ≈ 0.075

**Sample size for a paired test** (two-sided α = 0.05, power 0.8, normal approximation on log ratios):

    n = ( (z_0.975 + z_0.80) · SD / |log(1 − δ)| )²,   z_0.975 + z_0.80 = 2.80                                    (12.1)

    SD 0.039: n(3%) 14     SD 0.075: n(3%) 48     SD 0.090: n(3%) 69     SD 0.092: n(3%) 73     SD 0.194: n(3%) 318

Bootstrap check with the observed paired residuals (Wilcoxon, 3% true effect): power at n = 70 is 0.80–0.92, and
≈ 1.0 at n = 208.

**Meaning.**
- Dev (70) detects 3% only for changes that act uniformly across garments (SD ≤ 0.09).
- The minimum detectable effect at n = 70 is 2.80 × SD/√70: 3.0% at SD 0.09, but **6.5% at SD 0.194**.
- So the multi-model ensemble's −7.7% on VR-mid was near the edge of what dev can resolve, and its test-set
  confirmation (208: minimum detectable 3.8% at SD 0.194) is genuinely informative.
- Pre-registered 3% go rules on dev are appropriate for uniform changes (D2a, training-data changes), but not for
  heterogeneous ones (D1, D4). Use the 208-garment test sets for those.

### 12.3 How many real episodes a real-world validation needs

ASSUMED: the real per-episode SD is k times the dev SD. Real cloth is stochastic: repeats spread 1.2–118 mm
(cloth-var, [arXiv 2610.10801](https://arxiv.org/html/2610.10801)), so k > 1 is likely.

    k=1.0: SD 0.082 → n for 3% 58, 5% 21, 10% 5
    k=1.5: SD 0.123 → n for 3% 129, 5% 46, 10% 11
    k=2.0: SD 0.165 → n for 3% 230, 5% 81, 10% 20
    k=3.0: SD 0.247 → n for 3% 516, 5% 182, 10% 44

**Binary per-fold outcomes** (e.g. "filter beats hold-last on reappearing points"; RGBench has 34 scored folds):
- With n = 34, a measured rate of 0.41 / 0.74 / 0.90 has a 95% half-width of 0.17 / 0.15 / 0.10.
- Detecting 0.74 → 0.90 needs 49 folds (one-sample test) or 90 per group (two independent groups).

**Recommendation (DERIVED).** A real-world validation with invisible-marker endpoint ground truth needs:
- **at least 60–130 paired episodes** to confirm a 5% effect if real variability is 1–1.5 times dev;
- about 20 episodes for a 10% effect;
- **a repeatability-normalised error**, because cloth-var's run-to-run spread (up to 118 mm) is several times our
  2.6 cm hidden error. Without normalisation, real-world differences below about 10% are not resolvable at feasible
  sample sizes.

**Limitations.** Normal approximations; the dev SDs come from simulated-tracker runs; real SD is unknown.

---

## 13. Summary: derivation → conclusion → confidence

| # | Derivation / computation | Conclusion it supports | Evidence type | Confidence |
|---|---|---|---|---|
| 2 | Bayesian update with y ⊥ h \| v; data-processing bound (2.3); EnKF gain K_h = C_hv(C_vv+R)⁻¹ | No update rule can move hidden cloth when the forecast does not tie it to visible cloth; only forecast, new measurements or actions can | DERIVED (exact) + MEASURED chain N1/N2/N6, tethers, smoothing | High (mathematics exact; applicability shown by section 5) |
| 2c | Finite-ensemble spurious gain (Monte Carlo) | Without localisation a 48-member EnKF invents hidden updates of about 1 prior std; localisation is essential | DERIVED | High |
| 2 | Smoothing ceiling 0.188 × 0.26 = 4.9% | Offline / smoothing cannot exceed about 5% (measured 1.9%) | DERIVED from MEASURED | High |
| 3a | Power-law fit e = a + bτ^γ | γ ≈ 0.89 reproduced but fragile (0.59 without the 41+ bin); do not base conclusions on γ | DERIVED | High (that it is fragile) |
| 3b | Excess error / carried distance per bin | Filter excess error is 12–17% of median carried distance in every bin | DERIVED | High (descriptive) |
| 3c | Increment autocorrelation, variance ratio | Model error is a motion-driven random walk with ~2-frame memory, κ ≈ 0.41–0.43 per step; "systematic" = shared across members, not persistent in time | DERIVED (model rollout) | Medium (not yet inside the full filter) |
| 3e | Energy decomposition, β_DP vs β_PD | β ≈ 1 rules out a correctable gain bias, not conditional-mean regression; on VR-mid predictions are 5% short in mean length (c = 0.22) | DERIVED | High |
| 3 | Motion-scaled spread law σ_τ ≈ κ√Σ\|d_k\|² | Target for D4 and for hidden-particle inflation (new cheap idea) | DERIVED | Medium |
| 4 | √(ρ + (1−ρ)/M), φ-invariance, CI | M = 6 → −9.8% / −5.5%; M → ∞ → −11.9% / −6.6%, interval −5% to −19% (mid); decorrelation by data/representation is the lever | DERIVED + MEASURED | Medium (exchangeability assumed; dev only) |
| 5 | Empirical observability Gramian of the learned model | 98% of hidden directions < 1% of a direct observation; collective in-plane drift among the least observable; observation-side fixes cannot reduce hidden error | DERIVED (pilot, 70 windows) | Medium-high (model-based; projection of actual error pending) |
| 6.1 | dof = n_F − n_I + 2, rigidity-matrix check | Flaps stay underdetermined; flat stacks free out of plane; slack removes the rest | DERIVED, verified numerically | High (generic); low reach in practice |
| 6.2–6.3 | Simple-fold dimension 3 + 2k; 5–9 rigid pieces per step | Folded garments are low-dimensional, but hidden pieces are not anchored to visible ones | PUBLISHED + MEASURED | High |
| 6.4 | State-weighted top-view entropy | Layer order is ambiguous for 26–85% of states even with a perfect tracker (corrects the spine's 13–52%); fold history removes it | DERIVED | High (for the idealised family) |
| 7 | Friction slaving a < µs g, tilt < arctan µs, 2-gram-force budget, c = 0.7 cm | Real buried cloth is slaved only if slack and off tension paths; VR-Folding shows no slaving at any acceleration, so its buried-layer physics cannot settle the question (L5) | PUBLISHED inputs + DERIVED + MEASURED | Medium |
| 8.1 | Two-mode lemma, q < 1/2 | The mean beats cluster reports because mode weights are anti-calibrated; the geometric median should win once a forecast is calibrated | DERIVED + MEASURED | High |
| 8.2 | Fair vs standard CRPS minimisers | Train distributional dynamics with (almost-)fair CRPS: plain CRPS with 2–4 samples learns half-width spread | PUBLISHED + DERIVED | High |
| 9.1 | Splat visibility net of floor | Extra views add 3–12 points of hidden coverage; they cannot see mid-stack layers | DERIVED from MEASURED (crude model) | Low-medium |
| 9.2 | Mutual information of the tactile channel | Touch resolves 1-vs-2 layers (0.98 bit) and half of 2-vs-3 (0.45 bit); it is the observation for layer order at the grasp | PUBLISHED + DERIVED | Medium |
| 10 | Covariate-shift formalisation + centroid ablation | The subset hurts through missing context, not the centroid; D2a full-garment state is the fix (−6.7% realistic on VR start) | DERIVED | High (mechanism); VR-mid size uncertain (oracle initialisation) |
| 11 | FLOP formula + GPU / CPU microbenchmarks | All candidate additions except diffusion forecasts cost < 15 ms per frame; tracker and physics dominate; real time is marginal today | DERIVED | Medium |
| 12 | Learning-curve exponents; paired sample sizes | VR-mid is data-saturated (α 0.036); dev resolves 3% only for uniform changes; real validation needs 60–130 episodes for 5% (k = 1–1.5) | DERIVED from MEASURED | Medium |

---

## Scripts (all in `D:\Perception\studies\`, run with `.venv\Scripts\python.exe -I`)

| Script | Topic | Runtime |
|---|---|---|
| `nd_math_growth.py` | growth-law fits, excess ratio, accumulation-model fits, β toy | 2 s |
| `nd_math_persistence.py` | increment autocorrelation, variance ratio, energy decomposition (GPU, model rollout) | 45 s |
| `nd_math_information.py` | Kalman / EnKF information bound, spurious gain, smoothing ceiling | 6 s |
| `nd_math_ensemble.py` | multi-model formula, φ-invariance, interval, Monte Carlo | 2 s |
| `nd_math_gramian.py` | empirical observability Gramian pilot (GPU) | 16 s for 70 windows |
| `nd_math_geometry.py` | rigidity-matrix check of dof = n_F − n_I + 2 | 1 s |
| `nd_math_folds.py` | state-weighted layer-order entropy; stamp-folding bits | 20 s |
| `nd_math_mechanics.py` | friction, tilt, force budget, bending length, N6 comparison | 1 s |
| `nd_math_estimators.py` | two-mode lemma, geometric median, CRPS fairness | 31 s |
| `nd_math_sensing.py` | N5 net coverage, tactile mutual information | 1 s |
| `nd_math_subset.py` | N7 mechanism: centroid vs context (GPU) | 43 s |
| `nd_math_compute.py` | FLOPs and latency / memory microbenchmarks (GPU, CPU) | 19 s |
| `nd_math_samples.py` | learning curve, paired sample sizes, real-world n | 4 s |

Re-run (unchanged, outputs match the topology note): `nd_fold_stamps.py` (1 s), `nd_fold_grid.py 6 4`, `8 3`, `15 2`
(14 s, 7 s, 5 s).
