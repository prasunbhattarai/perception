# Low-dimensional model error: estimating and correcting it online when the hidden cloth is barely observed

Date: 8 Dec 2026. Scope: literature and maths, plus one cheap offline check on dev truth data (no filter runs).
Status marks: **[full]** = full text read; **[part]** = key sections read; **[abs]** = abstract or secondary sources only.

---

## 0. Summary

1. Data assimilation has a standard answer for systematic forecast error: put a few bias numbers into the state and update them from the innovations (Dee & da Silva 1998; Baek et al. 2006; weak-constraint 4D-Var; Bocquet/Farchi/Malartic online learning).
2. These numbers can be identified only where the observations "see" them. A bias defined per grid point fails in data-sparse regions. A bias defined in a few **global model-space patterns** works there (Li et al. 2009: the low-dimensional method beat Dee–da Silva most where observations were sparse).
3. ECMWF's experience gives a second condition: model error and state error must live at **different scales**, or the filter cannot tell them apart (Laloyaux & Bonavita 2020).
4. Our case fits both conditions: the error looks low-dimensional and smooth (LAP6 smoke test), and the visible particles cover the low modes.
5. A "global low-mode analysis" step is principled. It is the exact Kalman update for a low-rank, unlocalised prior covariance Φ P_a Φᵀ. It equals Gaussian conditioning of a morphable model on partial data (posterior shape models).
6. The hidden state itself stays unobservable. What becomes observable is the **low-mode part of the per-frame drift**. The method can stop new low-mode error from building up. It cannot remove an offset that is already there.
7. Our localisation hides exactly this signal. Gaspari–Cohn with c = 3 is zero beyond 6 spacings. **42% of hidden particle-frames on dev VR-mid are more than 6 geodesic spacings from any visible particle**, and 69% are more than 3 away (taper weight < 0.21).
8. Offline check on dev truth (63 garments, 1,167 frames): fitting K = 6 modes to the **visible** particles' true one-step motion and applying them to the hidden ones cuts the hidden motion error to 0.50 of "no motion" (ridge: 0.48). Fitting on the hidden particles themselves (the oracle) gives 0.32. So the visible fit recovers about **75%** of the oracle's per-step gain. On a constant-velocity residual it recovers about **60%**.
9. With K ≥ 12, an unregularised fit **explodes** (37× worse at K = 24). A prior on the coefficients (Laplacian/GMRF spectrum) is required. With the prior, K matters little.
10. Proposal: (1) a global low-mode analysis step before the local EnKF update (no training); (2) the same step with damped persistence of the bias (Dee–da Silva style), optionally with a learned prior mean. There is a pre-set dev test and pass rule (§5.5). Main risk: errors in the hidden layer under a fold are not the same smooth field as errors in the top layer.

---

## 1. Setup and notation

- Q tracked particles (≤ 225; VR-mid uses those visible at t0). Positions x ∈ R^{Q×3}. Ensemble of N_e = 48.
- Learned forecast: x^f_t = F(x^a_{t−1}, u_t), where u is the gripper input.
- Visible set V_t, hidden set H_t. Observation: y_t = x_{V_t} + ε, ε ~ N(0, r² I), with r = r_obs = 0.1.
- Graph Laplacian L of the material graph (kNN-6 on the frame-0 shape, as in `studies/ceiling_parts.py`). Eigenpairs L φ_k = λ_k φ_k, 0 = λ_1 ≤ λ_2 ≤ …
- Mode matrix Φ = [φ_1 … φ_K] ∈ R^{Q×K}, with orthonormal columns. Restrictions: Φ_V = Φ[V,:] and Φ_H = Φ[H,:].
- Low-mode field: Φ A, with A ∈ R^{K×3}. That is 3K numbers. K = 6 gives 18.
- Useful identity: Φ_Vᵀ Φ_V + Φ_Hᵀ Φ_H = I_K. So the eigenvalues μ_i of Φ_Vᵀ Φ_V lie in [0, 1]. μ_i is the share of mode-combination i's energy that sits on visible particles.
- The current filter (`perception/filters/enkf.py`):
  - process noise w = q · chol((L+αI)⁻¹, unit diagonal) · ξ, with α = 0.05 (`graphs.laplacian_cov`);
  - localisation ρ = GC(d_geo / 3), with d_geo the graph geodesic on the initial shape (`harness/runner.py` line 104).
  - GC(r) = 0.685 at r = 0.5, 0.208 at r = 1, and 0 for r ≥ 2.

---

## 2. Theory

### 2.1 Bias augmentation in sequential filters (Dee & da Silva 1998; equations as given in Li et al. 2009 [full])

Model: the forecast is biased, x^f = x^true + b + noise. Two-stage estimator, solved one stage after the other:

- Bias analysis:  b^a = b^f − K_b [y − H(x^f − b^f)]        (Li eq. 10)
- Bias gain:  K_b = P_bb Hᵀ (H P_bb Hᵀ + H P_xx Hᵀ + R)⁻¹        (eq. 11)
- Practical choice: P_bb = a P_xx, which gives K_b = a P_xx Hᵀ [(1+a) H P_xx Hᵀ + R]⁻¹        (eqs. 12–13)
- State analysis on the debiased forecast:  x^a = (x^f − b^a) + K_x [y − H(x^f − b^a)]        (eq. 14)
- Bias forecast: damped persistence, b^f_i = μ b^a_{i−1}, with μ < 1        (eq. 16)
- Cheap version (Radakovich et al. 2001): x^a = (x^f − b^f) + K_x d and b^a = b^f − a K_x d, where d = y − H(x^f − b^f)        (eqs. 18–19)

Two consequences matter for us:

- With P_bb = a P_xx, the bias increment is just a fraction of the state increment. It is localised exactly like P_xx. **The bias in a region without observations is never updated.** Li et al. found Dee–da Silva "more sensitive to the choice of observation network" and poor in sparse regions.
- With μ = 1 the filter **diverged** for every choice of a. μ = 0.9 worked. μ = 0.8 was worse than 0.9.

Baek et al. (2006) [abs] augment the LEKF state with bias terms. They "adjust the observations" rather than the model state, and keep the state–bias cross-covariance that Dee–da Silva ignore. Their result: "the choice of bias parameterization matters a great deal" (Lorenz–Emanuel model). The full text was not accessible, so their exact equations are not reproduced here.

### 2.2 Low-dimensional bias in model space (Leith 1978; Danforth et al. 2007 [part]; Li et al. 2009 [full])

The low-dimensional method (LDM) writes the per-step model error as

  x_e(t) = b + Σ_{l=1..L} β_l(t) e_l + Σ_{n=1..N} γ_n(t) f_n        (Li eq. 20)

- b is the time-mean bias.
- e_l are the leading EOFs of the error anomalies (periodic and diurnal part).
- f_n are the leading SVD modes of the cross-covariance between forecast-state anomalies and error anomalies (state-dependent part).
- The patterns are fixed offline. Only the few amplitudes are estimated online.

Danforth et al. (2007): state-dependent correction through the SVD of C_{x_a x_f} = U Σ Vᵀ.

- New coefficient b_k(T) = v_kᵀ x̃(T).
- Correction z_k = u_k^c σ_k b_k / ⟨b_k²⟩, added to the model tendency: ẋ = M(x) + (1/h) Σ_{k=1..K} z_k        (eqs. 20–29)

Numbers:

- **Size of the full Leith operator:** the dense operator needs more than 400 SVD modes to explain 90% of its variance. A localised (sparse) version needs 40.
- **State-dependent correction:** K = 10 modes worked best; K = 5 and K = 20 were "slightly less successful". The low-dimensional version beat the sparse Leith operator.
  - Local 6-h RMS gains were 21% for T and 14% for u.
  - Globally, forecasts improved by "a few hours".
- **Online versus a-posteriori bias correction (QG model):** forecasts stayed useful 38% (18 h) longer with online correction, against 26% (12 h) when corrected afterwards.
- **Online debiasing in SPEEDY:** wind skill lasted more than 60% longer at 850 hPa, about 50% at 500 hPa and about 10% at 200 hPa. Temperature gained 20–40%.

Li et al. (2009), SPEEDY with an LETKF of 30 members:

- **Effect of model error:** 500-hPa height analysis RMSE was 2.4 m with a perfect model and 50 m with model error and no treatment.
- **Correction methods compared:**

  | Method (500-hPa height) | RMSE (m) |
  |---|---|
  | Pure Dee–da Silva | 33.9–37.1 |
  | Additive inflation alone | 23.8 |
  | Dee–da Silva + additive noise (μ = 0.9, a = 0.5, r = 0.6) | 17.3 |
  | LDM + additive noise | best of all methods at all levels |

- **Bias removal alone did not beat inflation.** Each method needed added noise for the random part.
- **LDM's advantage was largest in data-sparse regions,** "since the LDM1 bias correction is done in model space". This is the central lesson for hidden cloth.

### 2.3 Weak-constraint 4D-Var and the scale-separation condition (Trémolet 2006 [abs]; Laloyaux & Bonavita 2020 [full newsletter])

Forcing formulation: x_k = M_k(x_{k−1}) + η, with η constant over the window. The cost function is

  J(x_0, η) = ½‖x_0 − x_b‖²_{B⁻¹} + ½ Σ_k ‖y_k − H_k(x_k)‖²_{R⁻¹} + ½‖η − η_b‖²_{Q⁻¹}

(standard form; Trémolet 2006 compares the forcing, bias and 4-D state control variables).

The ECMWF lessons below are quoted in substance from the 2020 newsletter:

- **Original Q failed.** The first operational Q was built from ensemble tendency differences. It had length scales similar to B, which "made it impossible for weak-constraint 4D-Var to attribute model and background error to the correct source". It was therefore confined to the upper stratosphere and had little impact.
- **New Q worked.** The new Q came from a climatology of estimated η and was tapered to zero between 2,500 and 5,000 km. "Scale separation between the two types of errors is a necessary condition" for correct attribution (theory and QG experiments in Laloyaux et al. 2020b).
- **Result:** stratospheric temperature biases fell by up to 50%. The scheme went into IFS Cycle 47r1, again restricted to the stratosphere.

What this means for us: the model-error term must be **larger-scale and slower** than the state error that the local EnKF corrects. Low Laplacian modes (large scale) plus temporal persistence (slow) is exactly that split.

### 2.4 Online learning of model error with ensembles (Bocquet et al. 2020 [abs]; Malartic, Farchi & Bocquet 2022 [part]; Farchi et al. 2021, 2023 [abs])

The augmented state is z = [x; p], where p holds **global** parameters (for example network weights or bias coefficients). The parameters follow persistence in the forecast. Because p is not observed, the analysis splits into two steps (Malartic eq. 1):

  p(x, p | y) = p(p | x) p(x | y)

1. Update x with the usual (localised) EnKF.
2. Regress the state increment onto the parameters: Δp̄ = B_px B_xx⁻¹ Δx̄ and ΔZ_p = B_px B_xx⁻¹ ΔZ_x        (eq. 21)

Localisation for global parameters must be uniform across the state, ρ_px = ζ_p 1ᵀ (eq. 23). In effect ζ_p is a gain on the parameter update: Δp̄ = ζ_p B_px u_x (eq. 24).

- **ζ_p = 1 fails:** "the algorithm is constantly overfitting the single batch of observations at each cycle".
- **ζ_p below about 0.1 diverges**, because the model then improves too slowly.
- **Ensemble size:** it must exceed the number of neutral and unstable modes plus the number of influential independent parameters. In Lorenz-96 with 17 global parameters, about 20 members were the minimum.

Farchi et al. 2021 [abs]: a correction inside the model tendencies "significantly outperform[s]" a correction of the resolvent in data assimilation, and online learning can "extract all the information from sparse and noisy observations". Farchi et al. 2023 [abs]: in incremental 4D-Var on a two-layer QG model, online learning gave a more accurate model-error correction than offline learning. Exact percentages were not read.

What this means for us: a global parameter with an unlocalised state–parameter link is standard. It needs a **gain below 1** (relaxation), and the ensemble must be larger than the parameter count (48 > 18 for K = 6).

### 2.5 Identifiability: what the visible particles can and cannot tell us

**Linear model with a constant forcing** (the offset-free MPC form; Pannocchia & Rawlings 2003 [abs]; the rank condition is from secondary sources):

  x_{t+1} = A x_t + Φ c_t,   c_{t+1} = c_t,   y_t = H x_t

The augmented pair is observable (detectable) iff (A, H) is detectable and rank [[A − I, Φ], [H, 0]] = n + K.

Hidden cloth is carried, so for the hidden block A ≈ I and H is zero there. The full augmented state is **not** observable: the hidden initial offset is invisible. The forcing c alone is identifiable under a weaker condition. For a visible particle whose own error is held small by the per-frame analysis,

  d_t = y_t − H x^f_t = Φ_{V_t} c_t + H(x_t − x̂_{t−1}) + ε_t

so c is identifiable from a window W iff the mode-space observability Gramian

  G_W = Σ_{t∈W} Φ_{V_t}ᵀ R⁻¹ Φ_{V_t}

is non-singular. Its conditioning sets the noise gain.

**What can and cannot be recovered.** The hidden error obeys e_{H,t+1} = e_{H,t} + Φ_H c_t + s_{H,t}, a random walk. Estimating c removes the low-mode driving term. The walk then grows only through s_H, the part outside the modes. The starting offset e_{H,t0} and anything outside the modes stay unobservable.

Our LAP6 oracle fits on the hidden **accumulated** residual every frame. So it also removes old offsets, which an online method cannot do. **Expect an online method to capture clearly less than LAP6's ceiling share.**

**Measured conditioning on dev, VR-mid** (63 garments, 1,167 frames with ≥ 25 visible and ≥ 3 hidden particles; median visible fraction 0.54). Smallest eigenvalue μ_min of Φ_Vᵀ Φ_V:

| K | median μ_min | 10th percentile | frames with μ_min < 0.05 |
|---|---|---|---|
| 3 | 0.237 | 0.111 | 1.7% |
| 6 | 0.144 | 0.021 | 15.8% |
| 12 | 0.015 | 0.000 | 65% |
| 24 | 0.000 | 0.000 | 86% |

Without a prior, the coefficient error variance is σ_e²/μ_i. K = 6 is mostly well posed, with a weak direction in about 1 frame in 6. K ≥ 12 is ill posed without a prior.

### 2.6 The global low-mode analysis as a Kalman update in mode space

**Error model.** For each coordinate j = 1..3, the forecast-mean error is

  e_j = x_j − x̄^f_j = Φ a_j + s_j,   a_j ~ N(m_a, P_a),   s_j ~ N(0, S)

**Innovation.** d_j = y_j − x̄^f_{V,j} = Φ_V a_j + s_{V,j} + ε_j. Take R_e = σ_e² I with σ_e² = r² + σ_s², where σ_s² is the variance of the part outside the modes plus the visible analysis error. Then:

- Posterior covariance:  P_a⁺ = (P_a⁻¹ + Φ_Vᵀ Φ_V / σ_e²)⁻¹
- Posterior mean:  â_j = m_a + P_a⁺ Φ_Vᵀ (d_j − Φ_V m_a) / σ_e²
- Hidden mean update:  x̄_H ← x̄^f_H + Φ_H â_j
- Hidden covariance gains the term Φ_H P_a⁺ Φ_Hᵀ.

**Equivalence.** By the Woodbury identity the hidden gain is

  K_H = Φ_H P_a Φ_Vᵀ (Φ_V P_a Φ_Vᵀ + σ_e² I)⁻¹

This is exactly the Kalman gain for the prior covariance B_K = Φ P_a Φᵀ with **no localisation**. So the step is a correct Bayesian update for "low-mode error with prior P_a, plus white residual". It is not a heuristic.

Two other readings of the same algebra:

- **Morphable models.** It is the posterior shape model of Albrecht et al. (2013) [abs], with the template's Laplacian modes as the shape basis. Conditioning a PCA or GP shape model on partially observed points gives a model of the same form.
- **Mesh regularisation.** It is the same idea as Laplacian-mesh shape-from-template (Östlund et al. 2012; Ngo et al. 2016 [full]): all vertices are a linear function of a few control parameters, regularised by a Laplacian-type term.

**Choosing the prior P_a.** Three options:

- **(i) Static GMRF prior.** If the error field is N(0, s²(L + αI)⁻¹), its projection onto Φ is exactly P_a = s² diag(1/(λ_k + α)), and the dropped modes add Σ_{k>K} s²/(λ_k + α) to σ_s². This is the graph analogue of a Matérn/Whittle GP prior (Borovitskiy et al. 2021 [abs]; the graph Matérn form (2ν/κ² + L)^{−ν} is quoted from memory, not checked in the fetched text). Our process noise already uses (L + 0.05 I)⁻¹, so the filter's own noise model already says that errors are dominated by low modes.
- **(ii) Flow-dependent prior.** P_a = Φᵀ P^f Φ, the projection of the 48-member forecast covariance. It has 3K ≤ 36 unknowns, which is safe with 48 members for K ≤ 12.
- **(iii) Hybrid.** β·(i) + (1−β)·(ii), as in hybrid EnVar.

The prior sets the ridge: â = (Φ_Vᵀ Φ_V + σ_e² P_a⁻¹)⁻¹ Φ_Vᵀ d for m_a = 0. Weak visible directions shrink towards 0 (no correction) instead of exploding.

**Choosing K.** With the GMRF prior, K → Q turns into full graph kriging, and the result stops depending on K (§3: K = 12 and K = 24 give the same result as each other). K only sets the cost and the oracle bound. K = 6 to 12 is enough.

### 2.7 What our localisation suppresses

- **The taper.** With c = 3 and the graph geodesic distance, GC is 0.21 at 3 spacings and 0 at 6.
- **How far hidden particles sit from the observations.** On dev VR-mid (129,815 hidden particle-frames), the geodesic distance from a hidden particle to the nearest visible one has median 4.97. 69.4% of hidden particle-frames are beyond 3 and 42.1% beyond 6. (Units: dataset geodesic, about 1 particle spacing; the kNN edge median is 1.11 X-units.)
- **So 42% of hidden particle-frames receive no analysis increment at all.** Any correction that reaches them must come from the forecast.
- **Why not simply widen c.** Miyoshi & Kondo (2013) [full] found that a single broad localisation (900 km) helped sparse areas but hurt dense ones, so it was no better overall than the tuned 700 km. Their dual localisation gave the long range only to the **spatially smoothed** (spectrally truncated, T21) perturbations and beat the tuned single scale "almost everywhere", most over the sparsely observed oceans. It costs up to 3 analyses.
- **Our analogue.** The graph-Laplacian truncation Φ Φᵀ plays the role of their spherical-harmonic truncation. Buehner & Shlyaeva (2015) [abs] give the general scale-dependent localisation.

---

## 3. Own offline check (dev truth, no filter)

Script: `D:\PythonTemp\claude\4bbc2fb683989f28\cf316183-f1bb-40d5-8401-c3cea831511d\scratchpad\diag\lowmode_ident.py` (scratch; not in the repo).

**Setup.**
- Dev split, VR-mid protocol, 63 usable garments, nodes = visible at t0.
- Graph: kNN-6 on frame 0, as in the ceiling study.
- Visibility: dataset visibility.
- The table gives the median over garments of the per-garment mean hidden error, in X-units (about spacings), and its ratio to "zero motion".

**What each column means.**
- Oracle fit = least-squares fit of K modes on the hidden particles (like LAP6).
- Visible LS = fit on visible particles only, then applied to hidden.
- Ridge = visible fit with the GMRF prior (α = 0.05, scale set from the visible field, r² = 0.01).

**A. True motion field** (X_t − X_{t−1}). Zero motion = 0.494; translation by the visible mean gives 0.90.

| K | oracle (hidden) | visible LS | visible + GMRF prior |
|---|---|---|---|
| 3 | 0.51 | 0.68 | 0.67 |
| 6 | 0.32 | 0.50 | 0.48 |
| 12 | 0.20 | 0.96 | 0.45 |
| 24 | 0.10 | 37.1 | 0.45 |

Over 5 frames (X_t − X_{t−5}), K = 6 gives 0.28 / 0.45 / 0.44.

**B. Constant-velocity residual** (X_t − 2X_{t−1} + X_{t−2}). This stands in for a forecast-error field. Zero = 0.359.

| K | oracle | visible LS | visible + prior |
|---|---|---|---|
| 3 | 0.63 | 0.81 | 0.81 |
| 6 | 0.47 | 0.76 | 0.68 |
| 12 | 0.31 | 1.43 | 0.64 |
| 24 | 0.18 | 76.9 | 0.64 |

**Reading.**
- The visible particles predict a real part of the hidden low-mode field. With K = 6 and the prior, they recover (1 − 0.48)/(1 − 0.32) ≈ 76% of the oracle's gain on motion, and (1 − 0.68)/(1 − 0.47) ≈ 60% on the constant-velocity residual.
- Without a prior, K ≥ 12 is unusable.
- One rigid translation (0.90 to 0.93) is far weaker than 6 modes. This agrees with the smoke test (RIGID < LAP6).

**Limits of this check.**
- It uses truth fields, not the learned model's errors.
- Visible values are noise-free.
- It ignores the per-frame analysis.
- So it is evidence for identifiability, not a forecast of filter gains.

---

## 4. Literature entries (with numbers)

| # | Source | What it gives us | Key numbers | Read |
|---|---|---|---|---|
| 1 | Dee & da Silva 1998, QJRMS 124 | Two-stage online bias estimation; P_bb = a P_xx | a = 0.5 recommended (as cited by Li 2009) | via Li [full] |
| 2 | Baek, Hunt, Kalnay, Ott, Szunyogh 2006, Tellus A 58 | LEKF with bias-augmented state; keeps state–bias cross-covariance | "choice of bias parameterization matters a great deal" | [abs] |
| 3 | Danforth, Kalnay, Miyoshi 2007, MWR 135 | Leith empirical correction; low-dimensional SVD correction | Dense Leith >400 modes for 90% variance, sparse 40; K = 10 best; local RMS −21% T, −14% u; online debias +38% (18 h) useful skill vs +26% a posteriori (QG) | [part] |
| 4 | Li, Kalnay, Miyoshi, Danforth 2009, MWR 137 | DdS vs LDM vs inflation in an LETKF | RMSE 2.4 m perfect vs 50 m with model error; DdSM1 17.3 m vs additive 23.8 m; μ = 1 diverges, μ = 0.9 works; LDM best, especially where data are sparse | [full] |
| 5 | Trémolet 2006, QJRMS 132 | Weak-constraint 4D-Var: forcing, bias and state control variables | — | [abs] |
| 6 | Laloyaux & Bonavita 2020, ECMWF Newsletter 163 | Model error vs background error need scale separation; Q from η climatology, tapered 2,500–5,000 km | Stratospheric T bias reduced by up to 50% | [full] |
| 7 | Bocquet, Farchi, Malartic 2020, Found. Data Sci. | Online EnKF learning of state + dynamics via augmentation | N_e > neutral/unstable modes + parameters (stated in #8) | [abs] |
| 8 | Malartic, Farchi, Bocquet 2022, QJRMS (arXiv 2107.11253) | Global parameters with local EnKFs: two-step update, uniform cross-localisation ζ | ζ = 1 overfits each batch; ζ < ~0.1 diverges; about 20 members for 17 global parameters | [part] |
| 9 | Farchi et al. 2021, J. Comput. Sci. (arXiv 2107.11114) | Correcting the tendency beats correcting the resolvent in DA; online learning = new weak-constraint 4D-Var | qualitative | [abs] |
| 10 | Farchi et al. 2023 (arXiv 2210.13817) | Online NN model-error correction in incremental 4D-Var (OOPS) | online more accurate than offline (QG) | [abs] |
| 11 | Miyoshi & Kondo 2013, SOLA 9 | Dual localisation: broad localisation only for spectrally smoothed perturbations | 20 members; 500 + 900 km vs tuned 700 km; better "almost everywhere"; up to 3× analysis cost (2n − 1 analyses for n scales) | [full] |
| 12 | Buehner & Shlyaeva 2015, Tellus A 67 | Scale-dependent localisation in EnVar | better than standard localisation in an idealised test | [abs] |
| 13 | Pannocchia & Rawlings 2003, AIChE J 49 | Rank condition for identifiable disturbance models: rank [[A−I, B_d],[C, C_d]] = n + n_d, n_d ≤ n_y | — | [abs] |
| 14 | Albrecht, Lüthi, Gerig, Vetter 2013, MedIA 17 | Posterior shape models: a shape model conditioned on partial data is again a shape model; links to PPCA and GP regression | — | [abs] |
| 15 | Aellen, Burkhardt, Vetter, Lüthi 2025 (arXiv 2509.05776) | Partial-data reconstruction with shape models; pose mismatch biases results when little is seen | Femur MSE with nICP and a generic model: 368 / 305 / 249 / 198 / 139 at 20 / 30 / 45 / 60 / 80% observed | [part] |
| 16 | Östlund, Varol, Ngo, Fua 2012 ECCV; Ngo et al. 2016 TPAMI | Laplacian meshes: all vertices are linear in a few control vertices (x = P c) | Meshes of 66–270 vertices, 8–49 control vertices; regularisation weight 1–10 best conditioned; about 200 inliers needed | [full, TPAMI] |
| 17 | Holden, Duong, Datta, Nowrouzezahrai 2019, SCA | Subspace neural physics: PCA subspace + network predicts subspace dynamics; special training for stability | 300–4000× speed-up; tens to hundreds of µs per frame | [abs] |
| 18 | Chang et al. 2023 (LiCROM, arXiv 2310.15907) | Linear subspace of continuous neural displacement fields; works across discretisations | — | [abs] |
| 19 | Wang et al. 2024 (Neural Modes, CVPR, arXiv 2404.17620) | Nonlinear modal subspaces learned by minimising energy | — | [abs] |
| 20 | Borovitskiy et al. 2021 (AISTATS, arXiv 2010.15538) | Matérn GPs on graphs via the Laplacian: a principled prior on mode coefficients | — | [abs] |
| 21 | Zupanski & Zupanski 2006, MWR 134 | MLEF with augmented state, bias and parameter estimation (KdVB model) | — | [abs] |

What the graphics and subspace literature (17–19) adds: a learned predictor of a **few subspace coordinates** from the previous subspace state plus external inputs (here: grippers) is a mature, stable recipe. It fits the "learned prior mean" option in Algorithm 2.

---

## 5. Proposal for this project

### 5.1 Algorithm 1: global low-mode analysis (GLMA), with no training

Insert it in `enkf.run_iter` after inflation (line 95) and before the local update (line 167). It acts as stage 1 of a Dee–da Silva-style two-stage analysis.

**Per episode:** compute Φ (K lowest eigenvectors of the kNN-6 material-graph Laplacian on X[0]) and λ_k. Cost: one 225×225 eigh, a few ms.

**Per frame t:**
1. Take the observed set V = idx3 and the innovation of the ensemble mean, D = Z_V − x̄^f_V (n_V × 3).
2. Downweight outliers. Huber weights w_i, or drop rows with ‖D_i‖ > 3σ_e. This matters because one wrong match moves the whole garment.
3. Form the prior P_a = s² diag(1/(λ_k + α)), with α = 0.05.
   - s² comes from the innovation: s² = max(0, mean‖D‖² − 3σ_e²) / (3 · mean diag(Φ_V P̃ Φ_Vᵀ)), where P̃ is the unscaled prior.
   - Smooth s² over time with a factor of 0.9.
4. Compute the gain matrix G = (Φ_Vᵀ W Φ_V / σ_e² + P_a⁻¹)⁻¹ and the coefficients Â = G Φ_Vᵀ W D / σ_e² (K × 3).
5. Apply to the ensemble: ens ← ens + γ · (Φ Â)[None]. Apply to all particles, so that the local EnKF then sees y − H(x^f + γΦÂ).
6. Optional (stochastic spread): for each member n, add Φ(A_n − Â) with A_n ~ N(Â, G). This keeps the ensemble consistent with the reduced uncertainty in the low modes.
7. Gate: skip the frame if n_V < 25 or μ_min(Φ_Vᵀ Φ_V) < 0.02. This is the same spirit as the project's `GATE_MIN_OBS`.

**Variant 1b ("split", cleaner):** before the local update, high-pass the ensemble perturbations, X′ ← (I − ΦΦᵀ) X′. The local localised EnKF then corrects only the high modes, and GLMA owns the low modes. This is spectral localisation with zero cross-scale covariance (Buehner's distinction). It avoids using the same observations twice for the same modes. Try it only if Algorithm 1 passes.

**Parameters:**
- K ∈ {6, 12}
- γ ∈ {0.5, 1.0}, the analogue of Malartic's ζ
- σ_e² = r_obs² + σ_s², with σ_s² estimated online as the mean squared fit residual (smoothed)
- prior option (i), (ii) or (iii); start with (i)

**Cost:** O(n_V K² + K³) per coordinate, plus N_e·Q·3 additions per frame. Well under 1 ms. Negligible against the local update.

### 5.2 Algorithm 2: low-mode bias with persistence (LMB), optionally with a learned prior mean

This adds memory to Algorithm 1, so that the forecast itself is debiased. It follows the forcing formulation and Dee–da Silva with damped persistence.

1. **Forecast:** x^f_t = F(x^a_{t−1}, u_t) + Φ C^f_t, with C^f_t = μ C^a_{t−1}. This is applied to hidden particles every frame, which is the point: it slows the hidden random walk.
2. **Analysis:** take D after the forecast bias has been applied. Then C^a_t = C^f_t + κ · G Φ_Vᵀ W D / σ_e², with G as in Algorithm 1 but with a forcing prior P_c in place of P_a.
3. **State:** then do the usual local EnKF on x^f − (the part already applied), or run Algorithm 1 on the remaining innovation.

**Parameters:**
- μ ∈ {0.8, 0.95}; Li et al. found 1.0 diverges and 0.9 works.
- κ ∈ {0.3, 0.6}, the bias share; Dee–da Silva's a = 0.5.
- K from Algorithm 1.

**Optional learned prior mean** (LDM / subspace-neural-physics style): C^f_t = μ C^a_{t−1} + (1 − μ) g_θ(u_{t−k:t}, Φ_Vᵀ-projected visible velocities).
- Train g_θ, a small MLP with 18 outputs, on **train-split** oracle coefficients C*_t. These are the least-squares K-mode fit of (truth − learned forecast mean) on **all** particles.
- Use the train split only, never dev or test.
- Li et al. found the model-space learned correction (LDM) the most robust where data are sparse. That is our hidden region.

### 5.3 Prediction (stated before any run)

- **Upper bound.** Online methods cannot remove accumulated hidden offsets (§2.5). §3 suggests visible fitting recovers about 60–75% of a per-step low-mode oracle.
- **Expected share.** If LAP6 captures X% of the motion ceiling (−36%), Algorithm 1 is expected to capture well below 0.6–0.75·X%. The local EnKF already corrects hidden particles within about 3 spacings of the visible ones.
- **Rough guess:** a VR-mid median hidden error change of −3% to −10% vs "none". Low confidence.

### 5.4 Cheap go/no-go before building anything (≈ cost of one ceiling arm)

Add an oracle arm **LAP6V** to the ceiling study design. It is LAP6 with the K-mode coefficients fitted on the **visible** particles' true residual (truth − learned forecast mean), using the GMRF prior, then applied to the hidden particles.

- This is Algorithm 1 with perfect visible observations, and isolates the key assumption: that the learned model's errors on visible and hidden particles share their low modes.
- **Go** if LAP6V captures ≥ 50% of LAP6's gain on VR-mid.
- **No-go** otherwise. In that case the low-dimensional error is real but not visible from the top layer. Only a learned predictor (the Algorithm 2 prior mean) could reach it.

### 5.5 Test design on the 70 dev garments, with a pre-set pass rule

**Baseline:** the same as the ceiling study, "none" from `fold_verdict` dev: TAPNext++ + sceptical, learned motion, no hidden-state model. The own-observation model is used, not oracle visibility.

**Grid:**
- **Step 1, Algorithm 1:** K ∈ {6, 12} × γ ∈ {0.5, 1.0}, prior (i), both protocols. That is 8 runs.
- **Step 2, Algorithm 2:** with the best K, μ ∈ {0.8, 0.95} × κ = 0.5. That is 4 runs.
- **Selection:** the lowest VR-mid median among settings that pass the tail guard.

**Pass rule (dev, pre-set):**
1. VR-mid median hidden error ≤ −5% vs none, with paired Wilcoxon p < 0.01.
2. VR-start median ≤ 0%.
3. MEAN hidden error is not worse (≤ +1%) on both protocols.
4. Tail guard: 0 garments more than 50% worse, and worst garment ≤ +40%.
5. VR-mid wrong-layer rate is not worse by more than 1 point.
6. Stacking: on top of the shipped hidden-state model v2 (resample 0.25 + gates), the median must improve by ≥ 3% vs v2 alone. Otherwise the gain is redundant with v2.

**Then:** if dev passes, run once on test_fold2 under the project's strict rule plus the tail guard.

**Report:**
- the ceiling share (none − arm)/(none − P0) next to LAP6 and LAP6V;
- per-situation winners (per the per-scenario preset policy).

### 5.6 Risks

1. **Layers do not share one smooth field.** Modes are smooth in material coordinates across the fold line, but the flap under a fold moves differently from the top layer. Then the visible fit pushes the bottom layer the wrong way. This is the main risk, and LAP6V tests it directly.
2. **Extrapolation blow-up.** Unregularised fits at K ≥ 12 were 37–77× worse offline. The prior and the μ_min gate are mandatory, not optional.
3. **Outlier leverage.** A wrong TAPNext++ match changes a global coefficient and moves every hidden particle. Use robust weights and the gate. Check the worst garment specifically.
4. **Double counting.** The same observations feed GLMA and the local EnKF, so the low modes become overconfident. Mitigate with γ < 1, or use variant 1b.
5. **Interaction with existing safety rules.** The hidden-state constraint, reach guard and free-space steps run after the update. They may undo or fight the low-mode shift. Keep the order fixed and log how often each one fires.
6. **The graph is not one piece.** In 5 of 70 dev garments, the kNN-6 graph on the VR-mid node subset has 2 components. Then λ = 0 appears twice, and the low modes include per-component translations. Each component needs its own visible support. Gate per component, or use the full-garment template graph.
7. **The benefit is bounded.** Accumulated offsets stay unobservable (§2.5), so do not expect LAP6-level gains. Algorithm 2's learned prior is the only route to the part the visible particles cannot show.

---

## 6. Sources

- Dee, D. P., & da Silva, A. M. (1998). Data assimilation in the presence of forecast bias. QJRMS 124, 269–295. (Equations via Li et al. 2009.)
- Baek, S.-J., Hunt, B. R., Kalnay, E., Ott, E., & Szunyogh, I. (2006). Local ensemble Kalman filtering in the presence of model bias. Tellus A 58(3), 293–306. https://doi.org/10.1111/j.1600-0870.2006.00178.x
- Danforth, C. M., Kalnay, E., & Miyoshi, T. (2007). Estimating and correcting global weather model error. MWR 135, 281–299. https://doi.org/10.1175/MWR3289.1 (PDF: https://cdanfort.w3.uvm.edu/research/danforth-mwr-nudge.pdf)
- Li, H., Kalnay, E., Miyoshi, T., & Danforth, C. M. (2009). Accounting for model errors in ensemble data assimilation. MWR 137, 3407–3419. https://doi.org/10.1175/2009MWR2766.1 (PDF: https://cdanfort.w3.uvm.edu/research/2009-li-mwr.pdf)
- Trémolet, Y. (2006). Accounting for an imperfect model in 4D-Var. QJRMS 132, 2483–2504. https://www.ecmwf.int/node/12845
- Laloyaux, P., & Bonavita, M. (2020). Improving the handling of model bias in data assimilation. ECMWF Newsletter 163, 18–22. https://doi.org/10.21957/pl881qs63d (PDF: https://www.ecmwf.int/sites/default/files/elibrary/2020/19514-improving-handling-model-bias-data-assimilation.pdf)
- Bocquet, M., Farchi, A., & Malartic, Q. (2020). Online learning of both state and dynamics using ensemble Kalman filters. Foundations of Data Science. https://arxiv.org/abs/2006.03859
- Malartic, Q., Farchi, A., & Bocquet, M. (2022). State, global and local parameter estimation using local ensemble Kalman filters: applications to online machine learning of chaotic dynamics. QJRMS, doi 10.1002/qj.4297. https://arxiv.org/abs/2107.11253
- Farchi, A., Bocquet, M., Laloyaux, P., Bonavita, M., & Malartic, Q. (2021). A comparison of combined data assimilation and machine learning methods for offline and online model error correction. https://arxiv.org/abs/2107.11114
- Farchi, A., Chrust, M., Bocquet, M., Laloyaux, P., & Bonavita, M. (2023). Online model error correction with neural networks in the incremental 4D-Var framework. https://arxiv.org/abs/2210.13817
- Miyoshi, T., & Kondo, K. (2013). A multi-scale localization approach to an ensemble Kalman filter. SOLA 9, 170–173. https://doi.org/10.2151/sola.2013-038
- Buehner, M., & Shlyaeva, A. (2015). Scale-dependent background-error covariance localisation. Tellus A 67, 28027. https://doi.org/10.3402/tellusa.v67.28027
- Pannocchia, G., & Rawlings, J. B. (2003). Disturbance models for offset-free model-predictive control. AIChE J 49(2), 426–437. (Rank condition via secondary sources, e.g. https://arxiv.org/pdf/2103.09865)
- Albrecht, T., Lüthi, M., Gerig, T., & Vetter, T. (2013). Posterior shape models. Medical Image Analysis 17(8), 959–973. https://www.pubmed.gov/23837968/
- Aellen, J., Burkhardt, Vetter, T., & Lüthi, M. (2025). Posterior shape models revisited. https://arxiv.org/abs/2509.05776
- Östlund, J., Varol, A., Ngo, D. T., & Fua, P. (2012). Laplacian meshes for monocular 3D shape recovery. ECCV. Journal version: Ngo, Östlund, Fua (2016), TPAMI 38(1), 172–187. https://arxiv.org/abs/1503.04643
- Holden, D., Duong, B. C., Datta, S., & Nowrouzezahrai, D. (2019). Subspace neural physics: fast data-driven interactive simulation. SCA. https://www.theorangeduck.com/page/subspace-neural-physics-fast-data-driven-interactive-simulation
- Chang, Y., Chen, P. Y., Wang, Z., Chiaramonte, M. M., Carlberg, K., & Grinspun, E. (2023). LiCROM. https://arxiv.org/abs/2310.15907
- Wang, J., Du, Y., Coros, S., & Thomaszewski, B. (2024). Neural Modes: self-supervised learning of nonlinear modal subspaces. CVPR. https://arxiv.org/abs/2404.17620
- Borovitskiy, V., et al. (2021). Matérn Gaussian processes on graphs. AISTATS. https://arxiv.org/abs/2010.15538
- Zupanski, D., & Zupanski, M. (2006). Model error estimation employing an ensemble data assimilation approach. MWR 134, 1337–1354. https://doi.org/10.1175/MWR3125.1
- Gaspari, G., & Cohn, S. E. (1999). Construction of correlation functions in two and three dimensions. QJRMS 125. (Taper as implemented in `perception/graphs.py`.)
