# Advanced Bayesian filtering and calibration math for a 48-member ensemble cloth-state filter

Scope: mechanisms, equations and guarantees for methods beyond a plain stochastic EnKF. Target setting: Ne = 48 members; state of about 100 to 225 particles x 3 coordinates (n = 300 to 675); physics or learned process model; partial, occluded observations.

Conventions in these notes:
- "Cited Findings" are claims taken from a source, with a link.
- "Inferences" hold my own derivations and judgements. Derivation blocks are labelled **Derivation (own work)**. They are standard linear-Gaussian algebra unless stated otherwise, and should be checked like any hand derivation.
- Numbers labelled **CPU calc (own work)** come from small numpy scripts I ran in this session (scratchpad files calc.py, calc2.py, calc3.py; no GPU). Scipy's stats module was broken in this environment, so I computed chi-square quantiles with a hand-written incomplete-gamma bisection. They match textbook values (chi2_3 2.5% = 0.216, 97.5% = 9.348).
- Notation: x = state (n); A = forecast anomaly matrix (n x Ne), with columns x_i - x̄; Y = H A (or h(x_i) - mean of h); m = observation dimension; R = observation-noise covariance; d = y - H x̄ = innovation.
- Some well-known references below were cited from bibliographic knowledge via their DOI and were not re-fetched this session. Each is marked "(DOI, not fetched)".

---

## Q1. Rao–Blackwellised particle filter: discrete layer-order / association hypothesis as particles, continuous geometry by EnKF per particle

### Takeaway
Treat the discrete variable k (layer order, association, contact mode) as the sampled or enumerated part. Within each hypothesis, update the geometry with an ensemble Kalman step, and weight the hypothesis by the Gaussian marginal likelihood N(d_k; 0, S_k), built from that hypothesis's ensemble innovation statistics. With 48 members that likelihood is itself a noisy estimate once more than a handful of innovation dimensions are involved, and it gets exponentially worse with more. Hypotheses must therefore be **local**, few in number (enumerate rather than sample when K ≤ about 16 per region), and weighted using low-dimensional or shrunk innovation covariances.

### Cited Findings
- The Rao-Blackwellised (marginalised) particle filter samples only the "hard" variables and integrates the conditionally linear-Gaussian part analytically with a Kalman filter per particle. This reduces Monte Carlo variance. — Doucet, de Freitas, Murphy, Russell, "Rao-Blackwellised Particle Filtering for Dynamic Bayesian Networks", UAI 2000 — [arXiv:1301.3853](https://arxiv.org/abs/1301.3853) (not fetched)
- Mixture Kalman filters (Chen & Liu) are the same construction for conditionally Gaussian dynamic systems with discrete indicators. — Chen & Liu, "Mixture Kalman filters", JRSS-B 62(3), 2000 — [DOI 10.1111/1467-9868.00246](https://doi.org/10.1111/1467-9868.00246) (DOI, not fetched). The EURASIP-style description of RBPF as a "filter bank" in which a discrete mode branches over its outcomes is in the result found at [library.utia.cas.cz](https://library.utia.cas.cz/separaty/2011/AS/smidl-0367533.pdf).
- RBPF for Markov-regime-switching (Markov-modulated) state-space models — Saha & Hendeby — [arXiv:1311.6486](https://ar5iv.arxiv.org/html/1311.6486). RBPF with switching Gaussian linear systems, where the switch variables are the sampled part — NeurIPS 2020 — [paper PDF](https://papers.neurips.cc/paper_files/paper/2020/file/afb0b97df87090596ae7c503f60bb23f-Paper.pdf).
- The particle Kalman filter (Hoteit et al.) is a weighted average of an "ensemble of Kalman filters" running in parallel. Its particle-EnKF variant uses EnKFs as the inner filters, which makes it the nearest published template for an "EnKF inside each discrete particle" design. — Hoteit, Luo, Pham, "Particle Kalman Filtering: A Nonlinear Bayesian Framework for Ensemble Kalman Filters", MWR 2012 — [arXiv:1108.0168](https://arxiv.org/pdf/1108.0168)
- The ensemble Kalman particle filter (Frei & Künsch) uses an EnKF update with a tempered likelihood as a Gaussian-mixture proposal, then corrects it with particle-filter weights. This is a continuous interpolation between EnKF and PF. — "Bridging the ensemble Kalman and particle filters", Biometrika 2013 — [arXiv:1208.0463](https://ar5iv.labs.arxiv.org/html/1208.0463); localised version [arXiv:1605.05476](https://arxiv.org/pdf/1605.05476)
- Weight collapse in particle filters: to avoid collapse, the number of particles must grow exponentially in the variance of the log-likelihood (roughly exp(τ²/2)), and τ² grows with the effective observation dimension. — Snyder, Bengtsson, Bickel, Anderson, "Obstacles to high-dimensional particle filtering", MWR 136, 2008 — [DOI 10.1175/2008MWR2529.1](https://doi.org/10.1175/2008MWR2529.1) (DOI, not fetched)
- Särkkä's textbook gives the RBPF and the Gaussian-filter marginal-likelihood (energy function) recursion used below. — Särkkä, "Bayesian Filtering and Smoothing", CUP 2013 — [author PDF](https://users.aalto.fi/~ssarkka/pub/cup_book_online_20131111.pdf) (not fetched)

### Inferences

**Derivation (own work): hypothesis weight from ensemble innovation statistics.**
1. Model, conditional on discrete hypothesis k: y = h_k(x) + v, with v ~ N(0, R_k). Here k changes the observation operator, for example which layer is visible at each pixel or keypoint, or which mesh vertex a detection is associated with. It can also change the dynamics, for example the contact mode.
2. Each discrete particle j carries its own ensemble {x_i^(j)}, i = 1..Ne. Its prior is the Gaussian approximation N(x̄^(j), P^(j)) with P = A A^T/(Ne-1).
3. Predicted observations: ŷ_i = h_k(x_i), ȳ = mean of ŷ_i, Y_k = [ŷ_i - ȳ] (m x Ne). Innovation d_k = y - ȳ_k. Innovation covariance S_k = Y_k Y_k^T/(Ne-1) + R_k.
4. Under the Gaussian approximation, p(y | k, y_{1:t-1}) = ∫ N(y; H_k x, R_k) N(x; x̄, P) dx = N(d_k; 0, S_k). So
   log w_t^(j,k) = log w_{t-1}^(j) + log p(k | k_prev) − ½ d_k^T S_k^{-1} d_k − ½ log det S_k − (m/2) log 2π.
   The m/2 log 2π term cancels **only if every hypothesis explains the same set of m observations**. If hypotheses differ in which pixels or keypoints they claim (for example, "occluded" versus "visible"), give the unexplained observations an explicit clutter or background likelihood p_bg(y_unexplained). Otherwise the weights are not comparable.
5. Cheap ensemble-space evaluation (Woodbury plus the matrix determinant lemma), with G = Y^T R^{-1} Y/(Ne-1) (Ne x Ne):
   - S^{-1} = R^{-1} − R^{-1} Y [(Ne-1) I + Y^T R^{-1} Y]^{-1} Y^T R^{-1}
   - log det S = log det R + log det(I_Ne + G)
   The cost is O(m Ne² + Ne³) per hypothesis, independent of n. For Ne = 48 that is trivial: K hypotheses cost K small 48x48 Cholesky factorisations.
6. Conditional update per hypothesis: any EnKF or ETKF step (Q2) applied with h_k. Posterior = Σ_k w_k N(μ_k, P_k). The **mixture covariance** is Σ w_k [P_k + (μ_k − μ)(μ_k − μ)^T]. The between-hypothesis term is what makes uncertainty honest when the layer order is ambiguous. Calibration metrics must therefore be computed on the mixture (for example, by drawing members in proportion to w_k), not on the top hypothesis alone.
7. Weighting by p(y | k) with S_k that already includes the ensemble spread is exactly what the "ensemble of Kalman filters" PKF does (cited above).

**CPU calc (own work): how noisy is the 48-member likelihood itself?** I simulated the worst case: true S = I_m, S_k estimated from 48 members with no extra R added, and d ~ N(0, I). Error of log N(d; 0, Ŝ) relative to the true log-likelihood:

| m (innovation dims in one hypothesis's likelihood) | mean error | s.d. of error | multiplicative weight noise ≈ exp(s.d.) |
|---|---|---|---|
| 2 | −0.04 | 0.30 | 1.3x |
| 6 | −0.30 | 0.92 | 2.5x |
| 20 | −5.6 | 6.2 | about 500x |
| 40 | −122 | 114 | meaningless |

When R is comparable to H P H^T the error is much smaller, because R is known exactly. The trend still means **hypothesis weights must use few innovation dimensions per decision**, plus one or more of: a known R that dominates, shrinkage of Y Y^T (Q2), common random numbers (the same base ensemble under all hypotheses, so errors partly cancel in weight ratios), or a diagonal or localised S.

**CPU calc (own work): genuine weight concentration.** Take 16 hypotheses: one correct, 15 that each mis-predict by d noise-sigmas in m dimensions (log-likelihood gap −m d²/2).
- m = 2, d = 1: effective sample size (ESS) 14.0 of 16; the data barely discriminate.
- m = 10, d = 1: ESS 1.2; decisive.
- m = 50, d = 0.5: ESS 1.06.

Fast collapse onto the correct hypothesis is fine. The danger is collapse onto a **wrong** hypothesis because S_k is underestimated (too-small spread gives overconfident Mahalanobis distances), or because of the noise in the table above.

**How many discrete particles?**
- (a) If the discrete space factorises into local regions (per fold or overlap region, with K_r ≤ about 8 to 16 layer orders each), **enumerate** within each region and keep weights per region, in the spirit of IMM or mixture Kalman filters. That needs no sampling and has no degeneracy beyond pruning. The global joint is the product over regions if they are conditionally independent. That is an approximation, and adjacent folds interact.
- (b) A global joint over all associations of 100 to 225 points is combinatorial and hits the Snyder et al. exp(τ²) wall. Avoid sampling it.
- (c) If sampling is unavoidable, use resample-move with a floor weight. A practical rule is to keep ESS/N_k ≥ 0.5 and resample when it drops below. Sample the discrete variable from the **posterior proposal** p(k | y, ·) ∝ p(k | k_prev) N(d_k; 0, S_k), not from the prior transition. With an enumerable K this is the optimal proposal, and the incremental weight is Σ_k p(k | k_prev) N(d_k; 0, S_k), which has zero variance across children.
- (d) A memory budget of N_k discrete particles x 48 members x n is affordable for N_k up to about 16 (16 x 48 x 675 floats ≈ 0.5 M floats). The process model has to run N_k x 48 rollouts. That is the true cost when the simulator is expensive. It favours sharing one forecast ensemble across hypotheses, which is valid when k affects only the observation model (layer visibility) and not the dynamics.

**Calibration side effects.** Tempering the weights (w^β, β < 1) or adding a floor protects against wrong collapse but deliberately under-concentrates. That should be visible as an over-dispersed rank histogram or PIT for the discrete variable (Q5), and the reliability of p(k) itself should be checked with a reliability diagram or Brier score on frames with ground-truth layer order.

### Gaps
- I found no paper that specifically combines an RBPF over discrete layer-order or association variables with an EnKF inner filter for deformable objects. The closest templates are PKF (Hoteit), the ensemble Kalman particle filter (Frei & Künsch) and the switching-system RBPFs above.
- I did not verify a published formula for the required number of discrete particles in the RB setting. The Snyder exp(τ²/2) scaling is for standard particle filters. That it carries over to the discrete part of an RBPF is my inference.

---

## Q2. Square-root and transform filters (ETKF, LETKF, DEnKF) vs stochastic EnKF; sampling error, rank deficiency, localisation, shrinkage

### Takeaway
With Ne = 48 and n = 300 to 675, the sample covariance has rank 47. Unrelated pairs show spurious correlations with s.d. ≈ 1/sqrt(Ne−1) ≈ 0.146, and 5% of them exceed |r| = 0.28. Localisation is therefore mandatory. A deterministic, local transform filter (LETKF, one 48x48 analysis per vertex, using **geodesic** mesh distance) is the natural default. It removes the perturbed-observation sampling noise of the stochastic EnKF and is embarrassingly parallel. Ledoit–Wolf shrinkage to a scaled identity is the wrong target for cloth: it says "shrink 96%" and kills real correlations. If shrinkage is used, shrink toward a physics-structured target.

### Cited Findings
- **Stochastic EnKF.** The EnKF needs perturbed observations (y + ε_i, ε_i ~ N(0, R)) for the analysis ensemble to have the correct covariance in expectation. — Burgers, van Leeuwen, Evensen, "Analysis scheme in the ensemble Kalman filter", MWR 126, 1998 — [DOI](https://doi.org/10.1175/1520-0493(1998)126<1719:ASITEK>2.0.CO;2) (DOI, not fetched)
- **EnSRF (deterministic).** Perturbed observations add sampling error. A square-root filter without them gives lower analysis error for the same ensemble size. — Whitaker & Hamill, "Ensemble data assimilation without perturbed observations", MWR 130, 2002 — [DOI](https://doi.org/10.1175/1520-0493(2002)130<1913:EDAWPO>2.0.CO;2) (DOI, not fetched)
- **ETKF.** — Bishop, Etherton, Majumdar, "Adaptive sampling with the ensemble transform Kalman filter", MWR 129, 2001 — [DOI](https://doi.org/10.1175/1520-0493(2001)129<0420:ASWTET>2.0.CO;2) (DOI, not fetched)
- **LETKF.** — Hunt, Kostelich, Szunyogh, "Efficient data assimilation for spatiotemporal chaos: A local ensemble transform Kalman filter", Physica D 230 (2007) 112–126 — [arXiv:physics/0511236](https://arxiv.org/abs/physics/0511236). The analysis is done independently at each grid point in ensemble space, formally similar to the ETKF. The paper's emphasis is ease of use and computational speed. Lineage: Ott et al., LEKF — [arXiv:physics/0203058](https://arxiv.org/abs/physics/0203058).
- **DEnKF** (Sakov & Oke): an approximate square-root filter that updates the mean with the full gain and the anomalies with half the gain. — "A deterministic formulation of the ensemble Kalman filter: an alternative to ensemble square root filters", Tellus A 60, 2008 — [DOI 10.1111/j.1600-0870.2007.00299.x](https://doi.org/10.1111/j.1600-0870.2007.00299.x) (DOI, not fetched)
- **Localisation (Schur product).** Distance-dependent filtering of background covariances. — Hamill, Whitaker, Snyder, MWR 129, 2001 — [DOI](https://doi.org/10.1175/1520-0493(2001)129<2776:DDFOBE>2.0.CO;2) (DOI, not fetched). Compactly supported 5th-order taper — Gaspari & Cohn, QJRMS 125, 1999 — [DOI 10.1002/qj.49712555417](https://doi.org/10.1002/qj.49712555417) (DOI, not fetched)
- **Sampling-error correction / adaptive localisation.** Anderson builds an offline Monte Carlo lookup table of correction factors in [0, 1], indexed by ensemble size and sample correlation. The correction moves analyses closer to the truth and reduces sensitivity to the localisation strength. — Anderson, "Localization and Sampling Error Correction in Ensemble Kalman Filter Data Assimilation", MWR 140(7), 2012, 2359–2371 — [UCAR record](https://impacts.ucar.edu/en/publications/localization-and-sampling-error-correction-in-ensemble-kalman-fil/). Talk slides report divergence without correction below about 200 members in one test (preliminary) — [slides](https://www.image.ucar.edu/pub/DART/2010/2010_Bergen_JLA_talk.pdf).
- **The best localisation radius depends on ensemble size**, physical correlation length, resolution and observing network. — Ying et al., MWR 2018 — [PDF](https://adapt.psu.edu/ZHANG/papers/Yingetal2018MWR.pdf)
- **Shrinkage.**
  - Ledoit–Wolf: a well-conditioned estimator for large covariance matrices, shrinking toward a scaled identity with analytically optimal intensity. — J. Multivariate Analysis 88, 2004 — [DOI 10.1016/S0047-259X(03)00096-4](https://doi.org/10.1016/S0047-259X(03)00096-4) (DOI, not fetched)
  - An EnKF built on the Rao-Blackwell Ledoit–Wolf estimator, argued to reduce the need for inflation — Nino-Ruiz & Sandu — [arXiv:1502.00301](https://arxiv.org/pdf/1502.00301)
  - Localisation is a form of shrinkage; a stochastic shrinkage ETKF that enriches the rank is reported to outperform LETKF in one setup — Popov & Sandu — [arXiv:2003.00354](https://arxiv.org/pdf/2003.00354)
  - A 2025 numerical study compares shrinkage estimators with distance-based localisation on problems designed to challenge localisation — [arXiv:2508.18299](https://arxiv.org/html/2508.18299v1)
  - A 2026 preprint warns that covariance estimates that are not positive semi-definite can cause EnKF divergence — [egusphere-2026-5032](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-5032/egusphere-2026-5032.pdf)
- **Textbooks.**
  - Asch, Bocquet, Nodet, "Data Assimilation: Methods, Algorithms, and Applications", SIAM 2016 — [DOI 10.1137/1.9781611974546](https://doi.org/10.1137/1.9781611974546) (DOI, not fetched)
  - Evensen, Vossepoel, van Leeuwen, "Data Assimilation Fundamentals", Springer 2022 (open access) — [DOI 10.1007/978-3-030-96709-3](https://doi.org/10.1007/978-3-030-96709-3) (DOI, not fetched)

### Inferences

**Derivation (own work): ETKF / LETKF update in ensemble space (Hunt et al. form).**
1. Write the analysis as x^a = x̄ + A w, with weight vector w in R^Ne and prior w ~ N(0, I/(Ne−1)), so that A w has covariance P.
2. Cost: J(w) = ½ (Ne−1) w^T w + ½ (d − Y w)^T R^{-1} (d − Y w).
3. Setting ∇J = 0 gives P̃^a = [(Ne−1) I + Y^T R^{-1} Y]^{-1} and w̄ = P̃^a Y^T R^{-1} d.
4. Anomaly transform: W^a = [(Ne−1) P̃^a]^{1/2}, the symmetric square root. The symmetric choice keeps the ensemble mean unchanged (W^a 1 = 1) and minimises the change to the members.
5. Members: x_i^a = x̄ + A (w̄ + W^a_{:,i}).
6. Cost: one Ne x Ne eigendecomposition per local domain. With per-vertex domains (LETKF), that is about 225 independent 48x48 eigenproblems per step, which takes milliseconds on CPU.
7. Observation localisation in LETKF: multiply R^{-1} by a taper ρ(dist(vertex, obs)) for each local analysis.

**Derivation (own work): extra sampling error of the stochastic EnKF.**
- The perturbed-observation analysis anomaly is a_i^a = (I − K H) a_i + K ε_i.
- Its sample covariance is (I−KH) P̂ (I−KH)^T + K R̂_ε K^T + cross terms (I−KH) Â ε^T K^T + transpose. Here R̂_ε is the sample covariance of the 48 perturbations and the cross terms are the sample cross-covariance between anomalies and perturbations.
- In expectation the cross terms vanish and R̂_ε → R, so the covariance is right on average. With Ne = 48, each entry of R̂_ε − R has relative s.d. ≈ sqrt(2/47) ≈ 0.21 on the diagonal, and the cross terms add noise of the same order.
- Square-root and transform filters satisfy the covariance equation exactly in the ensemble subspace, which removes this noise term. This is the mechanism behind the Whitaker & Hamill result.

**CPU calc (own work): rank and spurious correlation at Ne = 48.**
- The sample covariance of 48 members in n = 675 has rank **47** (verified numerically). An unlocalised global update can only move the state inside a 47-dimensional affine subspace.
- Sample correlation of independent variables: s.d. 0.146, versus theory 1/sqrt(Ne−1) = 0.1459. The 95th percentile of |r| is 0.283.
- When the true correlation ρ ≠ 0, the s.d. is ≈ (1−ρ²)/sqrt(Ne). Measured: 0.113 at ρ = 0.5 (theory 0.108) and 0.055 at ρ = 0.8 (theory 0.052).

**Derivation (own work): why localisation works and an "optimal taper" formula.**
- Treat the sample correlation as r = ρ + e, with E[e] ≈ 0 and Var(e) ≈ (1−ρ²)²/Ne.
- Choose a multiplicative factor c to minimise E[(c r − ρ)²]. This gives c* = ρ E[r] / E[r²] ≈ ρ² / (ρ² + (1−ρ²)²/Ne). This is the same idea as Anderson's sampling-error-correction table, cited above.
- Monte Carlo check at Ne = 48 (own work): ρ = 0.05 → c* = 0.11; 0.1 → 0.32; 0.2 → 0.68; 0.3 → 0.84; 0.5 → 0.96; 0.8 → 1.00. The formula predicts 0.33 at ρ = 0.1 and 0.68 at ρ = 0.2, a good match.
- Consequence: c* drops below ½ when ρ² Ne < (1−ρ²)², i.e. roughly when **|ρ| < 1/sqrt(Ne) ≈ 0.145**.
- If the true correlation decays as ρ(δ) = exp(−δ/ℓ) with mesh (geodesic) distance δ, the cut-off is δ* ≈ ℓ · ½ ln Ne ≈ **1.9 ℓ** for Ne = 48. This yields a localisation-radius rule: the Gaspari–Cohn half-width should be about 2 correlation lengths. The radius grows only logarithmically with ensemble size (doubling Ne to 96 moves it from 1.94ℓ to 2.28ℓ).
- This explains why localisation radius depends on Ne, as Ying et al. found empirically. The exact functional form there differs; this one is mine.
- ℓ can be estimated per scenario from a large offline ensemble (for example, 500 simulator rollouts on CPU), or adaptively from the 48-member sample correlations by fitting the decay of mean r² minus the noise floor 1/(Ne−1).

**Cloth-specific localisation (inference).**
- Use **geodesic (mesh-graph) distance, not Euclidean distance**. A fold brings geodesically distant vertices close together in 3D, but their states are not strongly correlated through the cloth material. They are correlated mainly through contact, which the dynamics will create.
- Inextensibility makes correlations along taut directions long-range and nearly deterministic. An anisotropic or adaptive taper (Anderson-type lookup on the sample correlation) is safer than a fixed radius.
- Localise in the 3 coordinates jointly per vertex: do not taper x against y of the same vertex.

**Ledoit–Wolf to identity is a poor fit (CPU calc, own work).** For an identity truth with n = 675 and Ne = 48, the Ledoit–Wolf shrinkage intensity is **0.96**: almost all of the ensemble covariance would be discarded. For cloth, whose true covariance is strongly structured, the identity target is badly biased. Better targets:
- (i) the localised ensemble covariance, which is a hybrid;
- (ii) a physics prior covariance, for example (L + εI)^{-1} with L the mesh Laplacian or a bending/stretching stiffness matrix, which gives a "Gaussian Markov random field" target;
- (iii) a static, climatological covariance from many offline rollouts, the "hybrid EnVar" idea.

Whatever is used must stay positive semi-definite (see the 2026 warning above).

**Inflation note (inference).** Rank deficiency and model error both leave the ensemble underdispersed. Multiplicative or relaxation-to-prior-spread inflation remains necessary even with LETKF. Adaptive inflation tuned on innovation statistics (E[d d^T] = H P H^T + R, the Desroziers-type identity — Desroziers et al., QJRMS 2005, [DOI 10.1256/qj.05.108](https://doi.org/10.1256/qj.05.108) (DOI, not fetched)) is a filter-internal calibration step. It must be computed on **visible** points only, which feeds the selection-bias problem in Q5.

### Gaps
- I did not retrieve full texts of Kirchgessner et al. (2014) or Periáñez et al. (2014) on "optimal localisation radius". I cannot quote their formulas, so the 1.9ℓ rule above is only my own derivation.
- I found no source on localisation over deformable meshes using geodesic versus Euclidean distance. The recommendation is inference.

---

## Q3. Iterative ensemble smoothers (IEnKS, ES-MDA) and fixed-lag smoothing: using future observations to fix the past

### Takeaway
A fixed-lag ensemble smoother costs almost nothing beyond the filter. Reuse the same ensemble-space weight vector computed at time t to update stored past ensembles. When a hidden vertex reappears, its observed position corrects its whole hidden trajectory through the cross-time ensemble covariance. For past **discrete** layer assignments, reweighting stored hypothesis lineages, or a backward pass over per-region hypotheses, does the same job. IEnKS and ES-MDA add iterations for nonlinearity, but each iteration re-runs the process model over the lag window, which matters if the simulator is the bottleneck.

### Cited Findings
- **Ensemble Kalman smoother.** Evensen & van Leeuwen, "An ensemble Kalman smoother for nonlinear dynamics", MWR 128, 2000 — [DOI](https://doi.org/10.1175/1520-0493(2000)128<1852:AEKSFN>2.0.CO;2) (DOI, not fetched)
- **IEnKS.** Bocquet & Sakov, "An iterative ensemble Kalman smoother", QJRMS 140(682), 2014, 1521–1535 — [IP Paris record](https://researchportal.ip-paris.fr/en/publications/an-iterative-ensemble-kalman-smoother/).
  - It extends the IEnKF to fixed-lag smoothing and solves the 4D-Var problem in the ensemble subspace by Gauss–Newton, in "single" (SDA) or "multiple" (MDA) data-assimilation form.
  - It significantly outperforms standard EnKF and EnKS in strongly nonlinear regimes, and is marginally better in mildly nonlinear ones.
  - Earlier IEnKF/IEnKS lineage — Bocquet & Sakov, NPG 20, 2013 — [npg-20-803-2013](https://npg.copernicus.org/articles/20/803/2013/). The model-error extension IEnKS-Q — [arXiv:1711.06110](https://arxiv.org/pdf/1711.06110).
- **ES-MDA.** Emerick & Reynolds, "Ensemble smoother with multiple data assimilation", Computers & Geosciences 55, 2013 — [DOI 10.1016/j.cageo.2012.03.011](https://doi.org/10.1016/j.cageo.2012.03.011) (DOI, not fetched).
  - Inflation coefficients must satisfy Σ_{k=1}^{N_a} 1/α_k = 1. The common choice is α_k = N_a, per secondary sources [arXiv:2506.13362](https://arxiv.org/pdf/2506.13362) and [arXiv:2010.02626](https://arxiv.org/pdf/2010.02626).
  - Starting with large inflation and decreasing it may improve results — Emerick 2018 — [arXiv:1812.00924](https://pdf.arxiv.org/pdf/1812.00924).
- **Stochastic iterative ensemble smoother revisited** — Raanes, Stordal, Evensen — [arXiv:1901.06570](https://arxiv.org/pdf/1901.06570)
- **RB particle smoothers** for conditionally linear-Gaussian models (the discrete-plus-Kalman smoothing analogue) — Lindsten et al. — [arXiv:1505.06357](https://arxiv.org/pdf/1505.06357)

### Inferences

**Derivation (own work): fixed-lag smoothing reuses the transform weights.**
1. Augment the state to z_t = [x_t; x_{t−1}; …; x_{t−L}]. Its ensemble anomalies are Z = [A_t; A_{t−1}; …; A_{t−L}], all from the same 48 members so the columns line up.
2. The observation at t depends only on x_t, so H_z = [H, 0, …, 0] and Y_z = H A_t = Y.
3. The ETKF weights w̄ and W^a from Q2 depend only on (Y, R, d), so they are identical for the augmented state.
4. Therefore x_{t−j}^s = x̄_{t−j} + A_{t−j} (w̄ + W^a_{:,i}) for every j ≤ L.
5. **Cost:** storing L x n x Ne floats (for example L = 30, n = 675, Ne = 48 gives about 1 M floats), plus one n x Ne by Ne x Ne multiply per lag per step.
6. **Mechanism for "reappearing point":** the update to a past state x_{t−j} is A_{t−j} w̄ ∝ Cov(x_{t−j}, y_t) S^{-1} d. If the members disagreed about where the vertex drifted while hidden, the ones whose path ends near the re-observation get upweighted along their whole path.
7. **Localisation in time.** Apply the same spatial taper. Optionally add a temporal taper on lagged cross-covariances, which grow noisier as j increases because the dynamics decorrelate.
8. **Nonlinear and non-Gaussian caveat.** The linear smoother is exact only when (x_{t−j}, y_t) are jointly Gaussian. Iterate (IEnKS) when the model is strongly nonlinear over the lag window.

**Derivation (own work): ES-MDA equals a single update in the linear-Gaussian case.**
- Assimilating y N_a times with noise α_k R multiplies the likelihoods: Π_k N(y; Hx, α_k R) ∝ exp(−½ Σ_k (1/α_k) (y−Hx)^T R^{-1} (y−Hx)).
- With Σ 1/α_k = 1 this equals N(y; Hx, R).
- For nonlinear h, the sequence of tempered updates acts like a homotopy or annealing. It takes small steps where linearisation is more accurate, and so connects to tempering and particle flow (Q6).
- Each step needs re-evaluating h, not the process model, if only the current state is updated. If smoothing the initial condition of a window (true ES-MDA), each step re-runs the model over the window.

**Discrete-hypothesis smoothing (inference).**
- In an RBPF the weight at t applies to the **whole lineage** of each discrete particle. Fixed-lag smoothed marginals are p(k_{t−j} | y_{1:t}) ∝ Σ_{lineages with k_{t−j}} w_t.
- Because resampling collapses lineages (path degeneracy), use enumeration with a backward recursion over per-region hypotheses instead. This is a forward-backward algorithm, or a two-filter RB smoother as in Lindsten et al.
- Concretely, store per region the forward filtered mixture weights α_t(k) and transition matrix Π. Then β_{t−1}(k) = Σ_{k'} Π(k, k') p(y_t | k') β_t(k'), and the smoothed probability is p(k_{t−j} | y_{1:t}) ∝ α(k) β(k).
- This is exact for discrete chains when the conditional likelihoods are fixed. It is approximate here, because the likelihoods depend on the ensemble.
- This is what lets a later reappearance "correct earlier layer assignments".

**Calibration implication (inference).** Smoothed estimates are sharper than filtered ones. Evaluate smoothed and filtered estimates separately (NEES / rank histograms at lag 0 versus lag L). Do not use smoothed past states as **labels** for calibrating the filter without accounting for their own error (see Q5).

### Gaps
- I did not fetch the IEnKS full text, so I cannot quote its cost per cycle or its exact Gauss–Newton/bundle formulation.
- I found no deformable-object or cloth application of ensemble smoothers.

---

## Q4. Constrained filtering: inextensibility and non-penetration

### Takeaway
For **linear equality** constraints, projecting each member with the P^{-1} metric gives exactly the constrained Gaussian posterior, ensemble covariance included (derived below), so calibration is preserved. Projecting with the Euclidean or mass metric, which is what position-based dynamics does, gives a different, not minimum-variance result. For nonlinear constraints (edge lengths) these statements hold only to first order. **Inequality** constraints (non-penetration) handled by projection put probability mass on the boundary rather than producing a truncated Gaussian. That shifts the mean and shrinks the variance in a computable way, and can over-concentrate spread.

### Cited Findings
- **Simon & Chia (2002):** at each step, project the unconstrained Kalman estimate onto the (possibly time-varying) equality-constraint surface. — "Kalman Filtering with State Equality Constraints", IEEE Trans. AES 38(1) 128–136 — [CSU record](https://engagedscholarship.csuohio.edu/enece_facpub/14/)
- **Simon (2010) survey:** with linear system and linear constraints, the different constrained-KF approaches (projection, pseudo-observation, reparameterisation, etc.) give the same estimate. With nonlinearity they are generally not optimal and differ. — "Kalman Filtering with State Constraints: A Survey of Linear and Nonlinear Algorithms", IET Control Theory & Applications 4(8), 2010, 1303–1318 — [arXiv:0709.2791 (related preprint)](https://arxiv.org/pdf/0709.2791); [bepress](https://works.bepress.com/dan_simon/21/)
- **Equivalence of the equality-constrained KF approaches** — [arXiv:0902.1565](https://ar5iv.labs.arxiv.org/html/0902.1565)
- **Projection approaches for equality and inequality constraints** — Gupta & Hauser, Oxford tech report NA-07-18 — [PDF](https://www.cs.ox.ac.uk/files/728/NA-07-18.pdf)
- **Nonlinear constrained estimation** (Teixeira et al.) — [PDF](https://public.websites.umich.edu/~dsbaero/library/TeixeiraNLconstraintedEstnIJC.pdf)
- **Constrained ensemble filters by quadratic programming** to preserve mass and positivity — Janjić, McLaughlin, Cohn, Verlaan, MWR 142, 2014 — [DOI 10.1175/MWR-D-13-00056.1](https://doi.org/10.1175/MWR-D-13-00056.1) (DOI, not fetched)

### Inferences

**Derivation (own work): projection of the mean.**
- Solve min_x (x − x̂)^T W (x − x̂) subject to D x = e.
- Lagrangian: ∇ = W(x − x̂) + D^T λ = 0 gives x = x̂ − W^{-1} D^T λ. Substituting into D x = e gives λ = (D W^{-1} D^T)^{-1} (D x̂ − e).
- So x̃ = x̂ − W^{-1} D^T (D W^{-1} D^T)^{-1} (D x̂ − e).
- With W = P^{-1}: x̃ = x̂ − P D^T (D P D^T)^{-1} (D x̂ − e). This is a Kalman update with "perfect pseudo-observation" e = D x and zero noise, consistent with Simon's equivalence result.

**Derivation (own work): projecting every member with W = P^{-1} gives the constrained posterior covariance.**
- Let Π = I − P D^T (D P D^T)^{-1} D. Then Π P = P − P D^T (D P D^T)^{-1} D P =: P̃, the conditional covariance given D x = e.
- Also Π P D^T = P D^T − P D^T = 0.
- So Π P Π^T = Π P − Π P D^T (D P D^T)^{-1} D P = Π P = P̃.
- Hence member-wise projection x_i ↦ x_i − P D^T (D P D^T)^{-1} (D x_i − e), with the **same** ensemble P, yields an ensemble whose sample covariance is exactly P̃ (in the subspace), and whose mean is the projected mean.
- **Calibration is preserved** for linear constraints. Rank drops by rank(D), which is correct because the constrained directions are known exactly.

**Derivation (own work): what goes wrong with the Euclidean or mass metric.**
- With W = M (a mass matrix, as in PBD/XPBD), Π_M = I − M^{-1} D^T (D M^{-1} D^T)^{-1} D.
- Π_M P Π_M^T ≠ P̃ in general, and the projected mean is not minimum variance.
- In particular, a constraint violation is pushed onto whichever vertices are lighter, not onto those the ensemble is least sure about.
- The spread is still reduced, but along the wrong directions. NEES can therefore go up (overconfident in the wrong places) or down.
- Using W = P^{-1} requires P D^T, which the ensemble provides cheaply as A (D A)^T/(Ne−1) (localised).

**Inextensibility (nonlinear) (inference).**
- Constraint g_ij(x) = ||x_i − x_j|| − l_ij = 0, with Jacobian D = ∂g/∂x (two 1x3 blocks ± u_ij^T, u = unit edge vector).
- Iterate the projection above (Gauss–Newton on the constraint set; this is the standard "projection method" in Simon 2010 and Gupta & Hauser).
- Per member: |E| constraints with sparse D. Solving D P D^T (|E| x |E|) costs too much globally for about 600 edges times 48 members (fine on CPU at this size actually: 600x600 dense solves x 48 per step ≈ tens of ms).
- Alternatives: localise P, or soften the constraint as a pseudo-observation with small variance σ_c² (a "soft constraint"). The soft form keeps the posterior covariance consistent with "nearly inextensible" cloth, which is physically more honest than exact.
- Applying it via the ensemble Kalman update with R_c = σ_c² I folds constraints into the same calibrated machinery.

**Non-penetration (inequality) (own work).**
- For a scalar Gaussian N(μ, σ²) truncated to x ≥ c, with a = (c − μ)/σ and λ = φ(a)/(1 − Φ(a)):
  - E[x] = μ + σ λ
  - Var = σ² (1 + a λ − λ²)
- Values: a = −1 (constraint 1σ below the mean) gives mean shift 0.29σ and variance ratio 0.63. a = 0 gives 0.80σ and 0.36. a = 1 gives 1.53σ and 0.20.
- **Projecting** members onto the half-space, i.e. clamping, instead produces a point mass at c with probability Φ(a). The mean is biased toward c compared with the truncated Gaussian, and the variance is even smaller.
- For cloth resting on a table, a point mass on the surface is actually the right physics: contact is common. A truncated Gaussian is not automatically "more correct". The honest choice is a mixture of "in contact" (on surface, spread only tangentially) and "free" (truncated), with the discrete contact variable handled RB-style (Q1).
- Calibration diagnostics should be computed separately for the normal and tangential components near contact surfaces.

**Practical recipe (inference):**
1. Run the LETKF analysis.
2. Apply member-wise P^{-1}-metric projection for inextensibility (or soft pseudo-observations).
3. Push members out of penetration with the physics simulator's collision handling.
4. Re-inflate only the unconstrained directions if NEES on visible points shows over-confidence.

Steps 2 and 3 change the ensemble covariance, so calibration must be measured **after** them.

### Gaps
- I did not fetch the full Simon survey, so I cannot quote its treatment of the "projected covariance" or of PDF truncation (Simon & Simon 2010, "Constrained Kalman filtering via density function truncation", is relevant but was not retrieved).
- I found no paper evaluating calibration (NEES or rank histograms) of projection-constrained ensemble filters. The calibration claims above are my derivations.

---

## Q5. Calibration theory: weighted conformal, adaptive conformal, selection-biased (MNAR) calibration labels, and probabilistic diagnostics

### Takeaway
The re-observation events used as calibration labels are a selected sample of hidden-point episodes. If the reappearance probability π(z) depends only on observed episode features z, weighting each calibration score by 1/π(z) makes split-conformal coverage valid for all hidden points (derivation below). The required assumptions are:
- no selection on the error itself given z (MAR);
- π(z) > 0 everywhere (overlap);
- exchangeable episodes;
- π well estimated.

The biggest practical threat is that **association gating uses the filter's own predicted position**. That selects on the residual, so it is missing-not-at-random by construction. ACI gives a distribution-free long-run frequency guarantee on top, but it is a time-average, not per-point. Finally, NEES with a 48-member ensemble covariance has expectation **3.35, not 3**, even for a perfect ensemble, so naive chi-square bounds will falsely flag over-confidence.

### Cited Findings
- **Weighted conformal under covariate shift.** Tibshirani, Barber, Candès, Ramdas, "Conformal Prediction Under Covariate Shift", NeurIPS 2019 — [arXiv:1904.06019](https://arxiv.org/abs/1904.06019); [NeurIPS](https://papers.nips.cc/paper/8522-conformal-prediction-under-covariate-shift).
  - It weights calibration points by the likelihood ratio w(x) = dP̃_X/dP_X of test to training covariates. The ratio can be estimated with a classifier that distinguishes training from test covariates.
  - The guarantee extends to a "weighted exchangeability" notion.
  - The quantile form used below is the paper's standard construction: quantile_{1−α} of Σ_i p_i^w(x) δ_{V_i} + p_{n+1}^w(x) δ_{+∞}, with p_i^w(x) = w(X_i)/(Σ_j w(X_j) + w(x)). I recalled this form; the fetch only confirmed the abstract-level description.
- **Adaptive Conformal Inference (ACI).** Gibbs & Candès, "Adaptive Conformal Inference Under Distribution Shift", NeurIPS 2021 — [arXiv:2106.00170](https://arxiv.org/abs/2106.00170v3); [NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html). Verified from the HTML full text:
  - Update: α_{t+1} = α_t + γ(α − err_t), where err_t = 1{Y_t ∉ Ĉ_t(α_t)} and Ĉ_t(α_t) = {y : S_t(X_t, y) ≤ Q̂_t(1−α_t)}.
  - Lemma 4.1: α_t ∈ [−γ, 1+γ] for all t, with probability 1.
  - **Proposition 4.1:** with probability 1, for all T, |(1/T) Σ_{t=1}^T err_t − α| ≤ (max{α_1, 1−α_1} + γ)/(γ T). It needs only α_1 ∈ [0, 1] and Q̂_t non-decreasing with Q̂_t(x) = −∞ for x < 0 and +∞ for x > 1. There are **no assumptions on the data-generating process**. Proof: telescoping α_{T+1} = α_1 + γ Σ (α − err_t), together with the bounded range.
- **Follow-up with step size adapted online** (DtACI). Gibbs & Candès, "Conformal Inference for Online Prediction with Arbitrary Distribution Shifts", JMLR 2024 — [arXiv:2208.08401](https://arxiv.org/abs/2208.08401?context=cs)
- **Non-exchangeable conformal.** Barber, Candès, Ramdas, Tibshirani, "Conformal prediction beyond exchangeability", Annals of Statistics 2023 — [arXiv:2202.13415](https://arxiv.org/abs/2202.13415) (not fetched). With fixed weights, the coverage loss is bounded by a weighted sum of total-variation distances between the data and their swapped versions.
- **Conformal for missing outcomes under ignorability** (weights = inverse propensity / density ratio). Lei & Candès, "Conformal inference of counterfactuals and individual treatment effects", JRSS-B 2021 — [arXiv:2006.06138](https://arxiv.org/abs/2006.06138) (not fetched)
- **Sensitivity analysis when selection may depend on unobservables** (Γ-bounded weights). Jin, Ren, Candès, PNAS 2023 — [arXiv:2111.12161](https://arxiv.org/abs/2111.12161) (not fetched)
- **MNAR-specific conformal methods (recent):**
  - Density-ratio weighting that corrects missingness-induced non-exchangeability and addresses the non-identifiability of the outcome — Statistica Sinica (SS-2025-0156) — [PDF](https://www3.stat.sinica.edu.tw/ss_newpaper/SS-2025-0156_na.pdf)
  - Naive CP on observed labels fails under missing labels; proposed remedy: uncertain imputation plus robust reweighting — Feldman & Romano — [arXiv:2505.04733](https://arxiv.org/html/2505.04733)
  - Mask-conditional weighted CP valid under MAR/MNAR covariate missingness — [arXiv:2512.14221](https://arxiv.org/html/2512.14221v1)
  - Predictive inference for missing outcomes — [arXiv:2403.04613](https://arxiv.org/html/2403.04613v2)
  - (These were seen only as search snippets; check their theorems before relying on them.)
- **Scoring rules.** Gneiting & Raftery, "Strictly Proper Scoring Rules, Prediction, and Estimation", JASA 102(477), 2007, 359–378 — [tech report PDF](https://apps.dtic.mil/sti/pdfs/ADA454828.pdf).
  - CRPS(F, y) = E|X − y| − ½ E|X − X'|.
  - Energy score ES(F, y) = E||X − y||^β − ½ E||X − X'||^β, strictly proper for β ∈ (0, 2) given a finite β-moment. β = 1 in 1D gives the CRPS. At β = 2 it is proper but not strict (it elicits only the mean).
  - Sign conventions differ across the literature.
- **CRPS decomposition for ensembles.** Hersbach, Weather & Forecasting 15, 2000 — [DOI](https://doi.org/10.1175/1520-0434(2000)015<0559:DOTCRP>2.0.CO;2) (DOI, not fetched)
- **Rank histograms.** Interpretation pitfalls: a flat histogram is necessary but not sufficient for reliability; mixing conditions can mask bias. — Hamill, MWR 129, 2001 — [DOI](https://doi.org/10.1175/1520-0493(2001)129<0550:IORHFV>2.0.CO;2) (DOI, not fetched)
- **Variogram score**, more sensitive to correlation structure than the energy score. Scheuerer & Hamill, MWR 143, 2015 — [DOI 10.1175/MWR-D-14-00269.1](https://doi.org/10.1175/MWR-D-14-00269.1) (DOI, not fetched)
- **"Fair" ensemble scores** (finite-ensemble-size-unbiased CRPS). Ferro, QJRMS 140, 2014 — [DOI 10.1002/qj.2270](https://doi.org/10.1002/qj.2270) (DOI, not fetched)
- **NEES/NIS chi-square consistency tests.** Bar-Shalom, Li, Kirubarajan, "Estimation with Applications to Tracking and Navigation", Wiley 2001 — [DOI 10.1002/0471221279](https://doi.org/10.1002/0471221279) (DOI, not fetched)

### Inferences

**Derivation (own work): what weighting makes coverage valid for hidden points?**
1. **Setup.** Each hidden episode e has features Z (hidden duration, occluder depth, filter-predicted spread, motion magnitude, layer depth, distance to image border, ...). It has a nonconformity score V = s(Z, Y), for example the Mahalanobis or Euclidean error of the filter mean against the truth at a chosen time. R ∈ {0, 1} indicates whether the point is re-observed with a trusted label.
2. **Target.** P(V_test ≤ q̂) ≥ 1 − α for a test episode drawn from **all** hidden episodes (R unknown), i.e. from p(z) p(v | z).
3. **Calibration distribution.** Calibration uses only R = 1, so it is drawn from p(z, v | R = 1) = P(R = 1 | z, v) p(z) p(v | z) / P(R = 1).
4. **Assumption A1 (missing at random given Z):** P(R = 1 | z, v) = π(z). Under A1, p(z, v | R = 1) = π(z) p(z) p(v | z)/P(R = 1). The conditional p(v | z) is the same in both populations, so this is pure covariate shift in Z with density ratio dP_test/dP_cal(z) = P(R = 1)/π(z) ∝ 1/π(z).
5. **Apply Tibshirani et al.** with w(z) = 1/π(z). The weighted split-conformal quantile q̂(z_test) = Quantile_{1−α}(Σ_i p_i δ_{V_i} + p_{test} δ_∞), with p_i = w(Z_i)/(Σ_j w(Z_j) + w(z_test)), gives marginal coverage ≥ 1 − α over hidden episodes.
6. **Assumptions needed:**
   - **A1, MAR given Z.** Nothing affecting both reappearance and error is left out of Z.
   - **A2, overlap.** π(z) > 0 wherever test episodes occur. Points that are permanently tucked or never re-observed (π = 0) get **no guarantee**. Report the fraction of hidden mass with π̂ < ε explicitly.
   - **A3, exchangeability.** Calibration episodes and the test episode are i.i.d. (weighted-exchangeable). Episodes within one video are dependent: use whole sequences as units, or add ACI (below).
   - **A4, known π.** With estimated π̂ (for example a classifier on features of re-observed versus not-yet-re-observed hidden episodes, i.e. exactly the Tibshirani classifier trick), coverage degrades by roughly the total-variation error of the weighted distribution, in the spirit of the Barber et al. 2023 bound and Lei & Candès. Clip extreme weights, accepting slight conservativeness, and report the effective sample size (Σw)²/Σw².

**MNAR threats specific to this pipeline (inference).**
- **(i) Gating.** If re-identification accepts a detection only when it falls inside the filter's χ² gate around the predicted position, then P(R = 1 | z, v) is 0 for large v. That is selection on the outcome, so A1 fails. Coverage estimated this way is **optimistic** by construction.
  - **Fix:** produce calibration labels with a re-ID or association path that is independent of the filter's prediction (appearance or texture match, a ground-truth simulator ID in synthetic data, or a separate tracker). Alternatively, model the gate explicitly: within-gate scores are a truncated sample, and the truncation is known.
- **(ii) Error-dependent reappearance.** Points the filter places wrongly may be mis-associated to another vertex. That also depends on v.
- **(iii) Simulation advantage.** In the synthetic or physics data the true positions of hidden points are known. Use the **full** hidden population there to fit π̂(z) and validate weighted coverage, then transfer the method to real data. That makes A1 testable in simulation: compare weighted re-observed coverage with true all-hidden coverage.
- **(iv) Sensitivity analysis.** If A1 is doubted, the Jin–Ren–Candès Γ-model gives bounds: assume the odds ratio of re-observation given (z, v) versus given z lies in [1/Γ, Γ], and report coverage that is robust for a range of Γ.

**CPU calc (own work): selection-bias demo.**
- Setup: hidden duration h ~ U(0, 1); error scale 0.5 + 2h; re-observation probability π(h) = 0.9 − 0.8h, so long-hidden, high-error points are rarely re-observed. Target 90% coverage over all hidden points; 4000 replications, about 500 labelled points each.
- Unweighted split conformal: **84.3% ± 0.6%** coverage (under-covers).
- 1/π-weighted conformal: **90.2% ± 0.5%** (valid).
- MAR held by construction in this simulation; under gating-type MNAR no weighting on z alone would fix it.

**ACI numbers (own work, from Prop. 4.1).** Bound = (max(α_1, 1−α_1) + γ)/(γ T), with α_1 = α = 0.1:
- γ = 0.005, T = 1000: 0.181 (vacuous at 10% target)
- γ = 0.005, T = 10000: 0.018
- γ = 0.01, T = 1000: 0.091
- γ = 0.05, T = 1000: 0.019 (but large γ makes the sets jumpy)
- γ = 0.01, T = 10000: 0.009

Caveats:
- The guarantee is about the long-run frequency of err_t for whatever events are scored. **If err_t is only observed at re-observation events, ACI controls miscoverage over the selected events, not over all hidden points.** Use ACI on top of weighted scores (weight the err_t update by w(z_t)/mean w). That is my construction, not covered by the Gibbs–Candès proof.
- α_t < 0 produces infinite sets, so cap the radius in practice and log how often it hits the cap.

**Derivation (own work): NEES with a finite ensemble.** Do not use chi-square bounds blindly.
- Classical test, when P is the true covariance and errors are independent across N samples: N · NEES_avg ~ χ²_{nN}, with n = 3.
- 95% two-sided bounds on average NEES (CPU calc, exact chi-square quantiles):

| N | 95% bounds on average NEES (n = 3) |
|---|---|
| 1 | [0.216, 9.348] |
| 10 | [1.679, 4.698] |
| 20 | [2.024, 4.165] |
| 50 | [2.360, 3.716] |
| 100 | [2.539, 3.499] |
| 200 | [2.670, 3.349] |
| 500 | [2.789, 3.219] |
| 1000 | [2.850, 3.154] |
| 5000 | [2.933, 3.068] |
| 10000 | [2.952, 3.048] |

  The normal approximation 3 ± 1.96 sqrt(6/N) is close for N ≥ 100.
- NIS for 2D pixel innovations: N = 100 gives [1.627, 2.411]; N = 1000 gives [1.878, 2.126].
- **But the filter uses the sample covariance P̂ and sample mean x̄ from Ne = 48 members.** If the truth is an exchangeable extra draw (a perfectly calibrated ensemble), then d = x_true − x̄ ~ N(0, (1 + 1/Ne) P), independent of P̂ ~ Wishart(P, Ne−1)/(Ne−1).
- Using E[P̂^{-1}] = (Ne−1)/(Ne−n−2) · P^{-1}: E[NEES] = (1 + 1/Ne) · n (Ne−1)/(Ne−n−2) = (49/48)(3·47/43) = **3.347** for Ne = 48, n = 3. Monte Carlo (200k draws) gives 3.344.
- Exact law: (Ne/(Ne+1)) NEES is Hotelling T²(n, Ne−1) = (Ne−1) n/(Ne−n) · F(n, Ne−n).
- Perfect-ensemble 95% bounds on average NEES (Monte Carlo, own work):
  - single point: [0.228, 10.94]
  - N = 100: [2.81, 3.95]
  - N = 1000: [3.17, 3.57]
  - N = 10000: [3.29, 3.40]
- **A perfect 48-member ensemble would "fail" the naive N = 1000 test, since 3.35 > 3.154.** Use the F-based reference, or rank histograms and PIT, which have no such finite-Ne bias. This is the "fair score" issue in another guise.
- **Temporal correlation:** errors along a hidden trajectory are strongly autocorrelated. With AR(1) correlation ρ, use N_eff ≈ N (1−ρ)/(1+ρ) for the bounds, or block-bootstrap by sequence.

**Diagnostics checklist (inference).**
- (1) Rank histogram per coordinate, in a local frame: normal / tangential to the cloth and to contact surfaces. Stratify by hidden duration and by visible versus hidden, because pooled flatness can hide opposite biases (Hamill).
- (2) PIT of the Gaussian or mixture marginal per coordinate.
- (3) Fair CRPS per coordinate, and energy score per vertex (3D). Report a variogram score across vertices for spatial-correlation honesty, which matters for the derived quantities the SDK will expose.
- (4) Finite-ensemble-corrected NEES (expectation 3.35) and NIS (expectation (1 + 1/Ne)(Ne−1) m/(Ne−m−2) for m-dimensional innovations without R; with R added the inflation is smaller), with N_eff.
- (5) Coverage of conformal or ACI intervals on the full hidden population in simulation, and on 1/π̂-weighted re-observations on real data.
- (6) Discrete hypotheses (layer order): reliability diagram and Brier score on p(k).

### Gaps
- I did not fetch the full Tibshirani et al. or Lei & Candès theorem statements; the weighted-quantile form above is from my own knowledge of the paper.
- The MNAR-conformal papers (Statistica Sinica SS-2025-0156, arXiv 2505.04733, 2512.14221) were seen only as search snippets. Their exact assumptions are unverified.
- I found no source on conformal calibration of occluded-point tracking specifically.
- Weighted ACI (err_t weighted by w(z_t)) has no proof that I found.

---

## Q6. Score-based / diffusion filters (EnSF), Stein variational / mapping particle filters, Daum–Huang particle flow: scaling and suitability

### Takeaway
These are the main ways to get non-Gaussian posteriors without particle-weight collapse. For this problem, the multimodality is mostly **discrete** (layer order, contact, association) and the continuous part is nearly Gaussian given the discrete state. RBPF over discrete hypotheses with LETKF inside (Q1/Q2) attacks that structure directly and keeps calibration analysable. EnSF and SVGD/particle flow are worth a later experiment for the continuous part when observations are strongly nonlinear (for example, depth-image likelihoods). Their calibration properties with 48 members are largely unstudied: SVGD tends to underestimate variance in high dimensions, and the localised mapping particle filter was introduced partly to counter that.

### Cited Findings
- **Ensemble Score Filter (EnSF).** Bao, Zhang, Zhang, "An Ensemble Score Filter for Tracking High-Dimensional Nonlinear Dynamical Systems", arXiv:2309.00983 (2023, v2 2024); published in Computer Methods in Applied Mechanics and Engineering (DOI 10.1016/j.cma.2024.117447 per the NSF copy) — [arXiv](https://arxiv.org/abs/2309.00983v2); [NSF PAR](https://par.nsf.gov/servlets/purl/10596516).
  - The filtering density is represented by a score-based diffusion model in pseudo-time.
  - The score is estimated **training-free** with a mini-batch Monte Carlo estimator over the ensemble.
  - Demonstrated on Lorenz-96 with nonlinear observations "up to 1,000,000 dimensions" (abstract).
  - The abstract does not state ensemble sizes or exactly how the likelihood enters the reverse SDE. I did not verify the likelihood-damping mechanism.
  - Precursor: "A Score-based Nonlinear Filter for Data Assimilation", J. Comput. Phys. 514 (2024) — [arXiv:2306.09282](https://arxiv.org/pdf/2306.09282v1).
- **SVGD.** Liu & Wang, "Stein Variational Gradient Descent", NeurIPS 2016 — [arXiv:1608.04471](https://arxiv.org/abs/1608.04471) (not fetched). Particles are moved by φ(x) = (1/N) Σ_j [k(x_j, x) ∇ log p(x_j) + ∇_{x_j} k(x_j, x)].
- **Mapping particle filter** (Pulido & van Leeuwen 2019, J. Comput. Phys.) uses SVGD-style kernel-embedded maps to move particles from prior to posterior and so avoid weight degeneracy — summarised in [Springer Math. Geosci. 2021](https://link.springer.com/article/10.1007/s11004-021-09937-x).
  - Localisation for the MPF was introduced to counter covariance underestimation that leads to filter divergence — [EGUsphere 2025-2420](https://egusphere.copernicus.org/preprints/2025/egusphere-2025-2420/egusphere-2025-2420.pdf).
  - Hu & van Leeuwen (2021) evaluated a particle flow filter on Lorenz-96 with 1000 variables and 20 particles (per the same search results; [arXiv:2106.10568](https://arxiv.org/pdf/2106.10568.pdf)).
- **Daum–Huang particle flow.** Daum & Huang, "Particle flow for nonlinear filters with log-homotopy", SPIE 6969, 2008 — [SPIE](https://electronicimaging.spiedigitallibrary.org/conference-proceedings-of-spie/6969/696918/Particle-flow-for-nonlinear-filters-with-log-homotopy/10.1117/12.764909.full).
  - Bayes' rule is implemented by migrating particles along a homotopy log p = log g + λ log h, λ ∈ [0, 1], instead of pointwise multiplication, which avoids collapse.
  - The authors claim orders-of-magnitude lower cost than classic particle filters above about 2 or 3 dimensions.
  - Independent analysis: performance "depends strongly on the implementation" — Khan, Ulmke, Koch, JAIF — [PDF](https://isif.org/files/isif/2024-01/JAIF_Vol12_1_complete_170828_5.pdf).
  - The stiffness of the flow ODE is an issue — Dai & Daum — [arXiv:2107.04672](https://arxiv.org/pdf/2107.04672v1.pdf).
  - Under linear-Gaussian assumptions the variational formulation reduces to the exact Daum–Huang flow — [arXiv:2505.04007](https://arxiv.org/pdf/2505.04007).
  - Survey-style comparison — Kim et al., IFAC — [PDF](https://isas.iar.kit.edu/pdf/IFAC26_Kim.pdf).

### Inferences

**Derivation (own work): the exact Daum–Huang flow for a linear-Gaussian measurement.**
- Along λ, particles follow dx/dλ = A(λ) x + b(λ), with A(λ) = −½ P H^T (λ H P H^T + R)^{-1} H and b(λ) = (I + 2λA)[(I + λA) P H^T R^{-1} y + A x̄]. This is the standard EDH form, quoted from memory of the Daum–Huang literature and consistent with the closed-form EDH paper found in search ([arXiv:2605.14852](https://arxiv.org/html/2605.14852)).
- Integrating from λ = 0 to 1 maps the prior Gaussian exactly onto the Kalman posterior.
- So in the Gaussian case it is a **deterministic transport equivalent to a square-root update**, and it gains nothing over ETKF. Its value is in applying the same flow with **locally linearised** h(x) at each particle, i.e. a continuous version of ES-MDA tempering (Q3).

**Scaling for the target setting (inference).**
- **EnSF:** the score of the prior is estimated from the 48 members by a kernel- or mixture-type Monte Carlo estimator. With 48 members in 675 dimensions, the prior score is essentially that of a 48-component Gaussian mixture with small bandwidth, i.e. it is rank-poor like the EnKF. The 10^6-dimension Lorenz demos rely on the observation likelihood gradient dominating.
  - Calibration claims for EnSF at small ensemble sizes are not established in what I read.
  - Cost: reverse-SDE steps (tens to hundreds) x likelihood gradients x 48 members per frame. This needs a differentiable observation model (a differentiable renderer or keypoint model). It is feasible with batched GPU rendering, but much more expensive than LETKF.
- **SVGD / MPF:** kernel interaction is O(Ne²) per iteration, cheap at 48. It needs ∇ log p(y | x) and a prior score (often a Gaussian from the ensemble, which reintroduces the Gaussian assumption).
  - Known risk: variance collapse with few particles in high dimensions. That is exactly the "honesty" failure mode, and is why localised MPF exists.
  - If used, localise the kernel per vertex neighbourhood, and verify spread with the Q5 diagnostics.
- **Particle flow (EDH/LEDH):** per-particle linearisation (LEDH) costs Ne Jacobians of h per pseudo-time step. That is fine for keypoint or 2D-projection observations and costly for dense depth images.
- **Suitability ranking for a 48-member, 675-dim cloth filter (my judgement):**
  1. LETKF with geodesic localisation, P^{-1}-metric constraint projection, adaptive inflation, and RB enumeration of local discrete hypotheses, plus a fixed-lag ensemble smoother. This combination is analysable, cheap, and has a clear calibration story.
  2. ES-MDA- or EDH-style tempering of strongly nonlinear observation updates within that framework.
  3. EnSF or SVGD as research options, only if Gaussian-given-discrete residuals show clear non-Gaussianity (skewed PIT, U-shaped rank histograms not fixable by inflation).

### Gaps
- I did not read the EnSF full text: its ensemble sizes, likelihood-damping schedule, and any calibration or spread results are unverified.
- I found no study of SVGD/MPF/EnSF calibration (rank histograms, NEES) at ensemble sizes around 50 in about 10³ dimensions, beyond the MPF-localisation preprint's statement about variance underestimation.
- I found no application of these filters to cloth or deformable-object state estimation.
