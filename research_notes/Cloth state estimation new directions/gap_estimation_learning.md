# Gap closing, round 3: estimation-theory and learning sources that earlier notes named but never opened (3 Dec 2026)

This note extends `data_assimilation_model_error.md` (round 1) and `distributional_dynamics_hybrid_filters.md` (round 2). It does not repeat them.

**Status labels**
- PR = peer-reviewed.
- PP = preprint.
- "Opened" = I read the primary text, so the numbers come from it.
- "Secondary" = the primary source would not open (AMS and Wiley return 403/202), so the claim comes from another paper that cites it.

**Our error, as measured.** The hidden error is unbiased scatter of about 40% RMS per moving step (κ_step 0.41–0.43). It forgets itself after about 2 frames (lag-1 correlation 0.25–0.29). Every member shares it, because all 48 members run the same model on almost the same inputs. Sources: MATHEMATICAL_ANALYSIS.md §3.3–3.4 and own_diagnostics.md N3 (β_DP 0.98–0.99; rescaling helps +0.0%/+0.5%).

**Observability, as measured.** Through the model, 98% of hidden directions carry less than 1% of the information a direct observation would (MATHEMATICAL_ANALYSIS.md §5.5).

---

## (A) Model-error representation in ensembles: which methods target shared (systematic) error and which target random error, and what gains are reported for unobserved variables?

### Takeaway
**The two families:**
- *Random error, spread-generating:* SPPT, SKEB, additive inflation, RTPS/RTPP, the Bocquet–Finn–Cheng generative seed, and the "time-varying" sampled model error of Mitchell & Carrassi.
- *Systematic error, mean-correcting:* weak-constraint 4D-Var forcing, Dee–da Silva and LDM bias models (round 1), and ML corrections learned from increments (Farchi, Bonavita & Laloyaux, Brajard).

**Our error belongs to the first family.** It is unbiased and short-memory. It is "systematic" only in the sense that all members share it, which is what DA calls an ensemble with no model-error representation. Li et al. 2009 described the same thing as "blind" to model error because "each ensemble member is integrated with the same model" (round 1).

**Closest published precedent: SPPT.** The perturbation is multiplicative on the tendency, so it vanishes when nothing moves, and it uses a spatially and temporally correlated random pattern. Its ECMWF smallest-scale amplitude is σ = 0.52 with a 6 h decorrelation time, close to our measured κ_step ≈ 0.4 per step.

**The only direct evidence on unobserved variables** is from Mitchell & Carrassi (2015) on Lorenz-96. A model error that is *randomly sampled per member at each cycle* (ETKF-TV) brought total RMSE to about 25% of climatological std, against about 60% for a fixed model-error covariance and about 100% for inflation and localisation alone. The gains came from second moments; the estimated bias was ≈ 0. Additive inflation matched ETKF-TV on observed variables but was worse on unobserved ones.

**RTPS/RTPP inflate only where observations shrank the spread.** For a hidden particle the analysis spread barely differs from the prior spread, so they do nothing there. That is my inference from their definition.

### Cited Findings

**SPPT and SKEB (ECMWF): primary sources opened**
- **Palmer et al. 2009, ECMWF Tech. Memo 598, Sec. 2.1** ([PDF](https://www.ecmwf.int/sites/default/files/elibrary/2009/11577-stochastic-parametrization-and-model-uncertainty.pdf); technical report, not journal-reviewed)
  - Original Buizza–Miller–Palmer (BMP) scheme, Eq. 1: X_p = (1 + r_X) X_c.
    - r_X is uniform on [−0.5, 0.5], drawn independently for u, v, T and q.
    - It is held constant over 10° × 10° boxes and for 6 time steps.
  - Revised SPPT, Eq. 2: X_p = (1 + rμ) X_c.
    - One near-Gaussian r is shared by all variables. "Collinear" perturbations keep the state "much closer to the model attractor" than the multivariate BMP perturbations do.
    - μ ∈ [0, 1] tapers the perturbation near the surface and in the stratosphere.
  - Configurations tested (Table in Sec. 2.1):
    - SP1M: σ = 0.50, clipped at ±3σ, τ = 6 h, L = 500 km.
    - SP1L: σ = 0.75, clipped at ±2σ.
    - SP2: two scales.
  - Numerical instabilities appeared for σ ≥ 0.5 in some tests (Sec. 2.1).
  - Ensemble spread was ordered SPBMP < SP1M < SP2 < SP1L. The revised scheme was "slightly more skilful" than BMP (Sec. 2.1).
  - Ensemble data assimilation (Sec. 3, Fig. 12): SPPT and backscatter increased the 10-day mean EDA spread by up to about 45% (Northern Hemisphere) and about 85% (tropics) on the bar chart, depending on variable.
  - Abstract: stochastic parametrization "has the capability of reducing systematic error through the concept of nonlinear noise-induced rectification", meaning climate-model bias on seasonal timescales (Sec. 4). This is the one claim that stochastic schemes act on bias.
- **Leutbecher et al. 2017, QJRMS 143:2315–2339, accepted manuscript** ([PDF](https://www.ecmwf.int/sites/default/files/medialibrary/2017-10/qj3094_accepted.pdf); PR)
  - Purpose (Sec. 1): "the aim of stochastic representations of model uncertainty is to simulate the effect of the random component of the errors of the model tendencies. However, this may include flow-dependent systematic errors that appear like random errors."
  - SPPT, Eq. 1: p = (1 + μr) p_D.
    - The random field r = Σ_j r_j (Eq. 2) is the sum of three AR(1) spectral patterns (Table 1): σ_j / L / τ = 0.52 / 500 km / 6 h, 0.18 / 1000 km / 3 d, and 0.06 / 2000 km / 30 d.
    - The EDA uses only the first scale (Sec. 2.1.1).
    - r is clipped to [−1, 1] "to avoid sign reversal of the tendencies".
    - Cost is under 2% of runtime (Sec. 2.1.3).
  - SPPT can still bias the model.
    - It changed the global precipitation-minus-evaporation imbalance from −0.016 to −0.16 mm d⁻¹ in EC-Earth, which needed a "global fix" (Sec. 2.1.2).
    - Sec. 2.1.3: "in practice it is difficult to obtain unbiased perturbations with SPPT".
  - SKEB, Eq. 3: streamfunction forcing ∝ [bD]^{1/2} F, where D is a local dissipation-rate estimate and b the backscatter ratio. It was later reduced to the deep-convection term only (Sec. 2.2.1).
  - Impact on medium-range forecasts (Sec. 4.1, Fig. 4; 46 cases, 20 members):
    - Spread rises by more than 20% in the tropics and less than 10% in the extratropics.
    - Ensemble-mean RMSE and CRPS improve by "about 10%" in the tropics, and CRPS by up to 2% in the extratropics.
    - "Most of the spread increase is due to SPPT with SKEB adding little"; SKEB's additional skill was "negligible".
  - Weak-constraint 4D-Var (Sec. 4.5, Eq. 4) represents *constant* (systematic) model error η over 12 h with background b and covariance Q.
    - Q came from SPPT+SKEB ensembles, scaled by 0.2.
    - It misread aircraft observation bias as model error, so it was restricted to above 40 hPa.
- **Buizza, Miller & Palmer 1999** (QJRMS): not opened. Its scheme is described above from Palmer 2009 Eq. 1.

**Relaxation to prior perturbation and prior spread (RTPP, RTPS)**
- **Zhang, Snyder & Sun 2004** (MWR 132:1238–1253, PR): not opened. The abstract (via [PSU Pure](https://pure.psu.edu/en/publications/impacts-of-initial-estimate-and-observation-availability-on-conve/)) concerns storm-scale radar EnKF and does not mention RTPP.
  - RTPP as restated by later papers: δx_i^a ← α δx_i^b + (1−α) δx_i^a ([search summary of arXiv 2611.11918 and others](https://arxiv.org/pdf/2611.11918)). Secondary; the equation number is unverified.
- **Whitaker & Hamill 2012** (MWR 140:3078–3089, doi 10.1175/MWR-D-11-00276.1, PR): full text blocked. Secondary sources:
  - RTPS relaxes the posterior *spread* towards the prior spread. DART's version: α = 1 sets posterior spread equal to prior spread, and α = 0.3 is an example value ([DART docs](https://docs.dart.ucar.edu/en/v11.5.1/guide/inflation.html)).
  - RTPS "generally outperforms" RTPP in their EnKF ([search summary](https://arxiv.org/pdf/2611.11918)).
  - As paraphrased by Scheffler et al. ([arXiv 2110.06769](https://arxiv.org/html/2110.06769), PP): multiplicative inflation suits sampling errors that depend on the observing network, while "additive inflation can alleviate systematic model errors".
  - A NOAA talk notes that RTPS inflates most where observations shrink the spread most ([search summary](https://www.emc.ncep.noaa.gov/seminars/presentations/2013/Whitaker_modeluncertainty_da.pdf); the URL now returns 404).
  - The widely used form σ_new = σ^a + α(σ^b − σ^a), applied by rescaling each member's perturbation, is from memory and is **not verified** against the paper.

**Comparisons of model-error treatments**
- **Houtekamer, Mitchell & Deng 2009** (MWR 137:2126–2143, PR): not opened (AMS 403).
  - Mitchell & Carrassi cite it as examining "both isotropic and stochastic model error representations" in an operational system ([arXiv 1409.0589, Sec. 1](https://arxiv.org/pdf/1409.0589)).
  - A search snippet (unverified) says additive (isotropic) inflation gave the largest contribution.
- **Mitchell & Carrassi** (QJRMS 2015; [arXiv 1409.0589](https://arxiv.org/pdf/1409.0589), opened; the arXiv version is headed QJRMS)
  - *Setup:* two-scale Lorenz-96, with the truncated model as forecast model.
  - *Model-error statistics:* bias b_m and covariance P_m are estimated from historical reanalysis increments.
  - *Two schemes:*
    - ETKF-TC: a constant P_m added in the analysis.
    - ETKF-TV: model-error samples are "randomly sampled at each analysis step" and added to each member.
  - *Results (Sec. 5, Fig. 5):*
    - Standard ETKF with inflation and localisation reaches RMSE "as large as 100%" of climatological std.
    - ETKF-TV converges to about 25%; ETKF-TC to about 60%.
    - ETKF-TC "diverges from the unobserved reference trajectory" between cycles 175 and 225, while ETKF-TV tracks unobserved variables about as well as observed ones.
    - "In the unobserved areas the analysis correction projects mostly on the span of the forecast error covariance P^f, making its correct specification crucial in those regions."
    - "The estimated model error bias b_m is approximately equal to zero; … skill improvements … come largely from second-moment corrections."
  - *Against additive inflation (Fig. 6b):* additive inflation "performs as well as the ETKF-TV for the observed variables but less well for the unobserved variables".
  - *Caveat (Sec. 6):* increments are ≈ 0 "in unobserved or poorly-observed areas … even in the presence of model error". This is the same caveat Farchi et al. raised (round 1).
  - *Ensemble size:* ETKF-TV suffers more from small ensembles; at k = 12 ETKF-TC is almost preferable.
- **Scheffler, Carrassi, Ruiz, Pulido 2021** ([arXiv 2110.06769](https://arxiv.org/html/2110.06769), PP)
  - Analysis RMSE with model error (Table 2): multiplicative 0.0163, additive 0.0177, hybrid stochastic 0.0160, hybrid deterministic 0.0152.
  - With observations at every other grid point (Table 3): multiplicative 0.0221, hybrid deterministic 0.0202, so hybrids are about 10% better.
  - Multiplicative inflation alone mishandles errors on weakly stable directions (Fig. 4b).

**Data assimilation plus machine learning from sparse observations**
- **Brajard, Carrassi, Bocquet, Bertino 2020** (J. Comput. Sci. 44, PR; [arXiv 2001.01520](https://arxiv.org/abs/2001.01520), abstract only)
  - Method: alternate EnKF analysis and neural-network training to emulate Lorenz-96 from sparse, noisy observations.
  - Forecast skill lasts "up to two Lyapunov times".
  - Skill "drops abruptly if less than half of the model domain is observed".
- **Brajard et al. 2021** ("infer unresolved scale parametrisation", Phil. Trans. A, in press per the arXiv page; [arXiv 2009.04318](https://arxiv.org/abs/2009.04318), abstract only)
  - Method: EnKF on a truncated model treats the unresolved part as model error, and a neural network learns that error from the analyses.
  - Hybrid forecasts have "better skill than the truncated model" on two-scale Lorenz and MAOOAM. The abstract gives no numbers.
- **Bonavita & Laloyaux 2020** (JAMES, Dec 2020, PR per a [catalogue record](https://libmast.utm.my/Record/doaj.art-d548c094e36647cdbbffb6f198a2f7b3)): not opened (Wiley 403). No numbers.

**Bocquet, Finn & Cheng, arXiv 2610.17333** (12 Oct 2026, PP; [full HTML read](https://arxiv.org/html/2610.17333))
- *Model:* x_{k+1} = M(x_k, ε), ε ~ N(0, I) (Eq. 14).
- *IEnKF-Q cost (Eq. 13):* adds ½‖x₁ − M(x₀)‖²_{Q⁻¹}.
- *IEnKF-G cost (Eq. 18):* L(x₀, ε) = ½‖x₀ − x₀ᵃ‖²_{(P₀ᵃ)⁻¹} + ½‖y₁ − H∘M(x₀, ε)‖²_{R⁻¹} + ½‖ε‖². The seed is a control variable, optimised jointly with the state.
- *Relation:* with M(x₀) + Q^{1/2}ε it reduces exactly to IEnKF-Q (Eq. 19).
- *Ensemble form:* the ensemble spans state plus seed, N = N_e + N_g (Eqs. 25–29).
- *Training:* the generator is trained on true successive-state pairs with a fair energy score. Fair CRPS gave indistinguishable results, and flow matching was also tried.
- *Partial observation:* only Lorenz-63 "xz" is partially observed.
  - At Δt = 0.50 (Fig. 2), IEnKF-G filtering/smoothing RMSE is about 2.5/2.3 vs about 3.2/3.4 for IEnKF-Q.
  - With full observations the methods are comparable.
- *GL15 (fully observed, 40 variables):* seed control lowers RMSE at zero lead "from approximately 0.20 to 0.17" (Fig. 3).
  - Most of the gain comes from N_g = 1 → 2 (Fig. 4).
  - The smoother becomes underdispersive (spread/skill ≈ 0.77) at large N_g.
- *Framing:* the paper does not use "systematic" or "random". Model error is "state-dependent and non-Gaussian", learned through the seed.
- *Stated limits:* local Gaussian approximation (no distinct modes); cost ∝ N_e + N_g; localisation of state–seed coupling unresolved; "lower smoothing RMSEs do not always translate into lower CRPS values".

### Inferences (mapping to our 225-particle, 48-member filter; all untested)

**1. Classification.** Our hidden error is the "random component" that SPPT and ETKF-TV are designed for (Leutbecher Sec. 1). The bias-correction family (DdSM, LDM, increment-learned NNs) assumes a non-zero conditional mean error. N3 measured β ≈ 1, and rescaling gained +0.0%. So those methods have nothing to correct.
- This sharpens round 1's ranked suggestion 2 (LDM bias correction). Do it only if a per-context bias b(c) ≠ 0 is found. The global regression says it is ≈ 0.
- Prior_ideas_inventory D30 dismissed SPPT because "adding zero-mean spread around a biased forecast does not move the member mean". That premise does not hold here, because the forecast is not biased.

**2. SPPT translated to cloth: "stochastically perturbed particle displacements".**
- Forecast per member m:
  x_{k+1}^{m,i} = x_k^{m,i} + R(θ^{m,i}_k)(1 + r^{m,i}_k) d̂_k^{m,i}
  - d̂ is the model-predicted step.
  - r is a scalar speed perturbation.
  - R(θ) is a small in-plane rotation. It is needed because across-track error is larger than along-track error (0.695 vs 0.532, N3).
- Parameters taken from our own measurements:
  - Amplitude: std(r) and std(θ) chosen so that E|δ|²/E|d|² ≈ κ_step² ≈ 0.17–0.18.
  - Temporal correlation: AR(1) coefficient ≈ 0.27 per frame (measured lag-1 correlation).
  - Spatial correlation: radius 4–6 spacings (rigid patch), so patches stay rigid.
  - Clipping: r clipped to [−1, 1] as in IFS.
- Apply to hidden particles only, or taper μ → 0 for visible ones (the analogue of IFS tapering).
- Because the perturbation is ∝ d̂, it reproduces the random-walk law (3.2) automatically. It is the published form of MATHEMATICAL_ANALYSIS D4 "motion-scaled noise".
- Cost: negligible (Leutbecher: under 2% of runtime).

**3. What it can buy, honestly.**
- In Mitchell & Carrassi the gain on unobserved variables came because those variables were *dynamically coupled* to observed ones through P^f. Our Gramian says that coupling is under 1% for 98% of hidden directions.
- Expected effects for us:
  - (a) Better-calibrated hidden spread: the right size, growing with motion rather than with distance to visible particles. This helps adaptive conformal inference and any downstream risk-aware use.
  - (b) A correct update when hidden particles reappear (19% of frames), because the spread then lets the observation pull the member cloud.
  - (c) Little or no change in median hidden error for never-reappearing particles.
- **Prediction to pre-register:** hidden-error median change within ±2%; hidden spread/skill ratio moves from its current value towards 1; error on reappearance frames −3% to −10%. The last range is a guess.

**4. RTPS/RTPP are the wrong tool for hidden particles.**
- RTPS rescales by σ^b/σ^a. Where nothing is observed, σ^a ≈ σ^b, so the factor ≈ 1. RTPP mixes back δx^b, which ≈ δx^a.
- Both act only where observations collapsed the spread, i.e. visible particles. They address sampling error (Whitaker & Hamill, as paraphrased).
- Additive or stochastic model error (SPPT/TV) is the only class in this list that injects spread into never-observed coordinates.

**5. SKEB analogue.** Noise ∝ √(local "unresolved energy"), for example contact or friction work estimated by PBD. ECMWF found SKEB adds little on top of SPPT (Leutbecher Sec. 4.1). Low priority.

**6. Brajard / filter-state training.** Brajard's method fails below 50% observed domain. Our visible fraction is about 40–60%, and hidden increments are ≈ 0 (Mitchell & Carrassi Sec. 6; Farchi). This is consistent with our failed D12 ("training on filter states"). It is not worth retrying with real-data analyses. Sim ground truth is the only usable training target for hidden dynamics.

**7. Bocquet IEnKF-G mapped to us.**
- Put a low-dimensional seed ε per carried patch into the control vector, for example a "carry fraction" plus in-plane rotation, trained with a fair energy score on true sim pairs. The ParticleFormer-CRPS retrofit in round 2 provides exactly this generator.
- For visible-coupled patches the update can pin the seed. For the unobservable 98% the seed stays at its prior, so this reduces to inference point 2: decorrelated member forecasts.
- Their only partial-observation evidence is 3-variable Lorenz-63. No evidence yet in high-dimensional, mostly-unobservable settings; they say themselves that localisation of seed–state coupling is unsolved.

**8. Which approach is designed for shared-across-members error?**
- Multi-model ensembles (Meng & Zhang, round 1) and SPPT/TV sampling both break the sharing.
- Weak-constraint 4D-Var, DdSM and LDM remove a shared *mean*.
- For an unbiased shared scatter, the remedy is breaking the sharing. Our measured multi-model gain (−7.7%, implying ρ ≈ 0.78 between models) is the empirical support. SPPT-type within-model noise is the cheap complement.

### Gaps
- Not opened (publisher blocks): Whitaker & Hamill 2012, Zhang et al. 2004, Houtekamer et al. 2009, Bonavita & Laloyaux 2020, Buizza et al. 1999. Their equations and numbers above are secondary and marked as such. **The RTPS formula is unverified.**
- Brajard 2020/2021 were read at abstract level only; no figure numbers.
- No source reports SPPT/SKEB effects on *unobserved* variables specifically. NWP verification is against analyses, so it is effectively about well-observed fields.
- Bocquet et al.: no high-dimensional, partially observed test; code "upon acceptance".

---

## (B) Krener & Ide 2009, "Measures of unobservability": verify the empirical Gramian and the unobservability index used in MATHEMATICAL_ANALYSIS.md §5

### Takeaway
The Gramian formula used in §5 (Eq. 5.1) **matches the original Eq. (4)**, which was now opened.

**Correction needed.** Krener & Ide define:
- the unobservability index as the reciprocal of the smallest *singular value*, i.e. **1/√λ_min(P)**, not 1/λ_min;
- the estimation condition number as **√(λ_max/λ_min)**, not λ_max/λ_min.

MATHEMATICAL_ANALYSIS.md §5.2, `distributional_dynamics_hybrid_filters.md` (C) and `data_assimilation_model_error.md` §4 state 1/λ_min and λ_max/λ_min. Those labels should be fixed. **The numbers in §5.5 are unaffected**, because they use λ/T and σ/√(vᵀWv), which is the original's square-root convention.

### Cited Findings
All from Krener & Ide, Proc. 48th IEEE CDC 2009, pp. 6401–6406, PR (author copy, [UC Davis](https://www.math.ucdavis.edu/~krener/101-125/125.CDC09.pdf)).

**Definitions (Sec. I)**
- System (Eq. 1): ẋ = f(x), y = h(x), x(0) = x⁰. It is observable on [0, T] if x⁰ ↦ y(0:T) is one-to-one.
- Linearised system (Eq. 3). Local observability Gramian: P(x⁰) = ∫₀ᵀ Φᵀ(t) Hᵀ(t) H(t) Φ(t) dt.
- **Empirical local observability Gramian (Eq. 4):** with x^{±i} = x⁰ ± ε e_i,
  P_ij(x⁰) = (1/(4ε²)) ∫₀ᵀ (y^{+i}(t) − y^{−i}(t))ᵀ (y^{+j}(t) − y^{−j}(t)) dt.
  It "converges to the local observability gramian as ε → 0" for smooth systems.
- Quote: "The square roots of eigenvalues of P(x⁰) are the local singular values … **The local unobservability index is the reciprocal of the square root of the smallest eigenvalue of P(x⁰). The local estimation condition number is the square root of the ratio of the largest eigenvalue … to its smallest.**"
- Meaning of the index: any estimator that is exact without noise and smooth "has a local singular value … at least as large as the reciprocal of the smallest local singular value". So the index bounds noise amplification for **"any and all schemes"**, and it needs no adjoint.

**Remarks (Sec. I) that matter for us**
- Scale states. Choose output coordinates "so that the noise covariance is the identity". This is exactly the whitening behind our σ/√(vᵀWv) bound.
- ε of order 0.01–0.001 for unit-scale states; "it did not make much difference".
- P is nondecreasing in T, so the index is non-increasing in T. The condition number "need not be" monotone.
- For partitioned outputs, P = P₁ + P₂. This additivity is in the original, not only in Qi et al. 2015.
- "One need not compute the full local observability gramian, one can restrict to changes of the initial state in the most important state directions." This licenses our patch-level and collective-direction Gramian.
- Parameters can be treated as states with zero derivative, so they can be included in the Gramian.

**Example (Sec. II–IV): two point vortices, 6 states, Rankine radius R = 0.2**
- Eulerian observation over a full period (T = 4π): the index ranges from 10^−0.55 (at radius 1, on the vortex path) to 10^6.85 (at the origin), "over 7 orders of magnitude". The minimum condition number is 10^1.5.
- Minimum index, Eulerian / Lagrangian: full period 10^−0.55 / 10^−1.4; partial period (T = π/3) 10^0.6 / 10^0.15.
- Minimum condition number, Eulerian / Lagrangian: full period 10^1.75 / 10^1.2; partial period 10^2.0 / 10^1.5.
- "The best Lagrangian locations are superior to the best Eulerian." The worst Lagrangian starts are near the origin, near vortex centres, near corotating centres and in the "smoke ring".
- With two Eulerian observations, the minimum index is below 10^−3 and the condition number below 10^0.7.

### Inferences
1. **Correct label.** Index ν = 1/√λ_min(W/σ²) = σ/√λ_min(W), in spacings.
   - Our collective in-plane translation has vᵀWv/T = 0.0009 with T = 20 (§5.5).
   - So ν_dir = 0.2/√(0.018) ≈ 1.5 spacings. That equals the "1.5 spacings" bound §5.6 already reports, so §5's numbers are K&I-consistent. Only the written definitions need editing.
2. **Discretisation.** Our Σ_t over frames is the discrete version of K&I's ∫dt with Δt = 1 frame. With that convention, "λ/T = fraction of a direct observation" (§5.2) is valid.
3. **The "any and all schemes" remark.** This is the published basis for the decision rule in §5.6. No update rule (EnKF, smoother, particle filter, learned refiner) can beat the noise amplification set by the index for directions the model does not couple. That holds *given the model*; the model-dependence caveat in §5.7 remains.
4. **Sensor placement.** Lagrangian (moving with the flow) observers beat fixed observers by about 10^0.85 in index. This is the analogue of tracking material points rather than fixed pixels, which we already do. It suggests a Gramian-ranked choice of *which* material points to track, using additive P = ΣP_o.

### Gaps
- K&I give no discrete-time or stochastic variant. Stochastic caveats remain sourced to Powel & Morgansen and Boyacıoğlu et al. (round 2).

---

## (C) Score-based / generative data assimilation successors, amodal completion with diffusion, and negative correlation learning

### Takeaway
- **Generative DA.** Successors to SDA report large gains under sparse observation:
  - FlowDAS (PP): Navier–Stokes RMSE 0.123 vs 0.258 for SDA with 1.5625% of pixels observed.
  - Appa (PP, latent SDA for global ERA5): no numbers for unobserved fields.
  - Bocquet et al. 2026 (PP): see (A).

  In all of them, the "unobserved" parts are dynamically coupled to the observations within one field, and none tests a regime where the hidden part is near-unobservable as ours is.
- **Diffusion amodal completion.** Recent video work is image-space and object-level: pix2gestalt; TACO, peer-reviewed at ICCV 2025 per the CVF URL; Diffusion-VAS (PP). Diffusion-VAS states it fails when an object is occluded for the whole video, which is our 78%-no-visible-patch case. None does cloth or hidden layers in 3-D; the cloth-specific DMap and ClothCast are already covered in other notes.
- **Negative correlation learning (NCL).** The loss is verified against Reeve & Brown (PP extension). No application to learned dynamics or physics surrogates was found.

### Cited Findings

**FlowDAS** (Chen, Jia, Qu, Sun, Fessler; [arXiv 2501.16642 v2, 5 Jun 2025](https://arxiv.org/html/2501.16642v2), PP)
- *Model and interpolant:*
  - Model (Eqs. 1–2): x_{k+1} = Ψ(x_k) + ξ_k, y = 𝒜(x) + η.
  - Stochastic interpolant (Eq. 3): I_s = α_s x_k + β_s x_{k+1} + σ_s W_s.
- *Observation-conditioned drift (Eq. 7):* b_s(X_s, y, X_0) = b_s(X_s, X_0) + ∇log p(y | X_s, X_0)/(λ_s β_s). The likelihood gradient is estimated by Monte Carlo with J samples and softmax weights (Eq. 8).
- *Lorenz-63 with only arctan(x) observed (Table 1), FlowDAS / SDA / bootstrap PF using the true model:*
  - RMSE 0.202 / 1.114 / 0.270.
  - W1 0.106 / 0.528 / 0.812.
  - No separate error is reported for the unobserved y and z.
- *Navier–Stokes RMSE (Table 2), FlowDAS vs SDA:*
  - 5% pixels observed: 0.071 vs 0.251.
  - 1.5625% observed: 0.123 vs 0.258.
  - Super-resolution 16²→128²: 0.067 vs 0.133.
- *SEVIR weather, 10% of cells (Table 3):* RMSE 0.053 vs 0.071 for SDA.
- No wall-clock times are reported; J is in Table S.4, which I did not read.

**Appa** (Andry, Lewin, Rozet, …, Louppe; [arXiv 2504.18720 v3, Nov 2025](https://arxiv.org/html/2504.18720v3); NeurIPS 2025 per the [conference page](https://neurips.cc/virtual/2025/122972); the arXiv page names no venue)
- *Method:* posterior score = prior score + likelihood score (Eq. 6). The likelihood is approximated in latent space with moment-matched covariance Σ_y + A V[z|z_t] Aᵀ (Eqs. 7–8).
- *Size:* encoder-decoder plus diffusion transformer over 24-hour latent windows. Reported parameter counts differ across versions.
- *Observations:* synthetic ground stations covering about 1% of grid points, and satellite tracks.
- *Results:* no numbers specific to unobserved regions or variables in the text read.
- *Authors' limits:* "proof of concept"; "the calibration of posterior distributions deserves further validation"; spread/skill below 1, i.e. overconfident, with values not given in the text.

**Score-based data assimilation (SDA)** (Rozet & Louppe 2023): not re-opened in this round. It was not opened in earlier rounds either (learning_world_models.md).

**pix2gestalt** (Ozguroglu et al.; [arXiv 2401.14398](https://arxiv.org/abs/2401.14398); the page shows no venue; I believe CVPR 2024 but did not verify). Zero-shot amodal segmentation and appearance from a diffusion model trained on synthetic occluded/whole pairs. Single images; cloth and deformable objects are not mentioned on the abstract page.

**TACO** (Lu et al., video amodal completion with Stable Video Diffusion; [arXiv 2503.12049 v2](https://arxiv.org/html/2503.12049v2); listed in [ICCV 2025 open access](https://openaccess.thecvf.com/content/ICCV2025/papers/Lu_TACO_Taming_Diffusion_for_in-the-wild_Video_Amodal_Completion_ICCV_2025_paper.pdf), PR)
- *Training data:* about 200k synthetic occluded/unoccluded video pairs, with OvO-Hard occlusion rates of 0.4–0.8.
- *OvO-Hard results (Table 1), TACO vs pix2gestalt:*

  | Metric | TACO | pix2gestalt |
  |---|---|---|
  | PSNR | 22.57 | 18.18 |
  | IoU | 92.4 | 83.7 |
  | FVD | 291 | 674 |

- *Kubric-Dynamic:* mask IoU 77.4 vs 77.8 for Diffusion-VAS.
- *3-D:* only indirectly, via NeRF2Mesh on completed views.
- *Failures:* blur in complex occlusion; fine heavily occluded structures.
- *Not tested:* deformable or non-rigid objects are not explicitly evaluated.

**Diffusion-VAS, "Using Diffusion Priors for Video Amodal Segmentation"** (Chen, Ramanan, Khurana, CMU; [arXiv 2412.04623](https://arxiv.org/html/2412.04623v1), PP)
- *Results:*
  - SAIL-VOS mIoU on the occluded region: 55.12 vs 42.52 for the next best method (Table 1).
  - MOVi-D: 44.23 vs 40.86 (Table 2).
- *Limitation (Fig. 14):* objects occluded for the entire video "are often not completed"; the model "is not able to understand if this is a completely visible object or a consistently occluded object".
- *Deformable objects:* the paper says its datasets include them but gives no deformable-only metric.

**Negative correlation learning**
- **Liu & Yao 1999** (Neural Networks 12(10):1399–1404, PR): not opened.
- **Verified form via Reeve & Brown** ("Diversity and degrees of freedom in regression ensembles", [arXiv 1803.00314](https://arxiv.org/pdf/1803.00314), PP; it extends their ECML conference paper):
  - Per-example NCL update (Sec. 2.2): θ_m ← θ_m − η (∂f_m/∂θ_m)[(f_m − y) − λ(f_m − F)], with F = (1/M) Σ f_m.
  - Equivalent loss (Eq. 2): L_λ = (1/M) Σ_m (f_m − y)² − λ (1/M) Σ_m (f_m − F)².
  - Rewritten (Eq. 3, after Brown et al.): L_λ = (1−λ)(1/M) Σ_m (f_m − y)² + λ (F − y)².
    - λ = 0 trains members independently.
    - λ = 1 trains the averaged ensemble as one model.
  - Ambiguity decomposition (Eq. 1): (F − y)² = (1/M) Σ (f_m − y)² − (1/M) Σ (f_m − F)².
  - λ must lie in [0, 1]. For λ > 1 the weights diverge; Brown et al. bound the Hessian at λ > M/(M−1).
  - Findings:
    - Degrees of freedom grow monotonically and convexly with λ, so "diversity [is] a form of inverse regularisation" (Theorem 5).
    - With noisy targets, some λ < 1 always beats λ = 1 (Theorem 6).
    - λ can be tuned by Stein's unbiased risk estimate (SURE) instead of cross-validation (Sec. 7, Table 1).
- **Uses on time series and dynamics:** NCL appears in time-series forecasting (Mackey–Glass; wind speed with regularised extreme learning machine ensembles; [search results](https://researchportal.hw.ac.uk/en/publications/mlp-gaussian-processes-and-negative-correlation-learning-for-time/)), at abstract level. **No application to learned physics or dynamics surrogates was found.**

### Inferences
1. **Generative DA for our hidden cloth.** FlowDAS-style per-step observation guidance needs the likelihood gradient to reach the hidden state through the learned transition. Our Gramian says that gradient is under 1% of direct strength for 98% of hidden directions. The gain on hidden particles therefore reduces to the quality and diversity of the *prior samples*. That is the same conclusion as SPPT/IEnKF-G in (A), at 20–100× the cost (round 2, Kohl et al.).
   - No published generative-DA result demonstrates recovery of components that are *not dynamically coupled* to observations.
   - FlowDAS's "1.56% observed" Navier–Stokes field is strongly coupled spatially. Our hidden layers are not.
2. **Amodal diffusion.** These methods complete appearance and silhouette in 2-D. Diffusion-VAS explicitly fails on objects occluded throughout a video. They cannot supply the 3-D in-plane position of a buried layer.
   - Possible use: as an extra observation of the *outline* (silhouette) of partly hidden flaps, i.e. a weak, cheap likelihood on boundary particles.
   - Not a priority, consistent with cross_domain_deformable_tracking.md's verdict on amodal methods.
3. **NCL for our 3-model forecast ensemble.**
   - Fine-tuning the three ParticleFormers jointly with L_λ, λ ∈ (0, 1), directly lowers the cross-model correlation ρ, which C1 estimated at 0.78.
   - Under the C1 scaling √(ρ + (1−ρ)/M), lowering ρ from 0.78 to 0.6 at M = 3 would move the gain from −7.7% to about −17%. That is arithmetic, not evidence.
   - Risks: the members' individual error rises with λ (ambiguity decomposition). Because the targets are deterministic per input, NCL cannot create per-input bimodality (round 2).
   - Cheap to test: a fine-tune of hours on the 6 GB GPU, with λ chosen on dev, or by SURE if fixed features are used.
   - Novelty claim limited to "not found in search" for dynamics surrogates.

### Gaps
- FlowDAS: the unobserved-variable error in Lorenz-63 is not reported separately; Table S.4 and cost not read.
- Appa: no numeric results for unobserved regions in the text read.
- SDA (Rozet & Louppe 2023): not opened in any round.
- No 2024–2026 diffusion amodal-completion paper handling cloth or hidden layers in 3-D was found beyond DMap and ClothCast, which are covered elsewhere.
- pix2gestalt's venue and numbers were not verified.
- Liu & Yao's original p_i form, p_i = (f_i − F̄) Σ_{j≠i}(f_j − F̄), was not checked against the 1999 text. The verified equivalent is Reeve & Brown's Eq. 2–3 and update rule.
