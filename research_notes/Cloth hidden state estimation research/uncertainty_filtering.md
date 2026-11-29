# Estimation and Uncertainty Quantification for High-Dimensional, Partially Observed, Multimodal States (Ensemble DA, Mixture/MHT Filters, Conformal and Label-Free Calibration, Learned-Dynamics UQ, Identity-Uncertain Association)

Notation used throughout these notes:
- Items marked **[V]** were checked during this research session: the search result or page confirmed the title, authors and venue, and the claim comes from the abstract or page text.
- Items marked **[M]** are standard, heavily cited references recalled from background knowledge. Their DOIs and URLs were NOT re-checked in this session, so the report writer should confirm them before quoting page numbers. None of them was invented. They are the canonical citations of their fields.
- "Layer A / layer B" means the cloth problem: a hidden (occluded) part of a deformable object whose true position is one of a few discrete alternatives, for example which fold layer it is on.

---

## Q1. Which techniques would let an EnKF represent "this hidden part is on layer A or layer B" honestly?

### Takeaway
A plain EnKF (or LETKF) cannot represent the either/or answer honestly. Its analysis step is a linear-Gaussian update, so it merges two modes into a mean that sits between the layers, which is physically wrong, and its covariance is too broad. Honest options, from cheapest to most expensive:
1. Make the discrete choice an explicit latent variable and run a bank of EnKFs, one per hypothesis, with weights. This is the IMM / Gaussian-sum / mixture-EnKF pattern.
2. Use a Gaussian-mixture EnKF (Reich's EGMF, the adaptive Gaussian mixture filter, GMM-DO), which carries mixture weights inside the ensemble update.
3. Use a non-Gaussian marginal update (the rank histogram filter or QCEFF) only on the few ambiguous variables, with localisation so the bimodality does not leak into the rest of the state.
4. Use a local or hybrid particle filter, or a diffusion/score-based ensemble filter, which can represent multimodality but needs more members or more compute.

Localisation and inflation must be applied per hypothesis. Inflation in particular can blur the modes together.

### Cited Findings

**Why the standard EnKF fails on multimodal states**
- The EnKF's Gaussian approximation in the update step limits it to continuous variables. The usual workaround for categorical variables (map to continuous values, update, map back) is ad hoc. — [Loe & Tjelmeland, "Ensemble updating of binary state vectors…", arXiv 1904.05107](https://arxiv.org/pdf/1904.05107) [V]
- High-dimensional particle filters suffer weight collapse: even at a single observation time the weights vary sharply, so one particle dominates. The review lists four remedies: proposal-density / equal-weight filters, one-step prior-to-posterior transformations (e.g. particle flow), localisation, and hybrids with the EnKF. — [van Leeuwen, Künsch, Nerger, Potthast & Reich, "Particle filters for high-dimensional geoscience applications: A review", QJRMS 145:2335–2365 (2019), doi:10.1002/qj.3551; arXiv 1807.10434](https://arxiv.org/abs/1807.10434v2) [V]
- The number of particles needed to avoid collapse grows exponentially with the effective dimension of the problem (roughly, the variance of the log-likelihood). — [Snyder, Bengtsson, Bickel & Anderson, "Obstacles to high-dimensional particle filtering", MWR 136 (2008), doi:10.1175/2008MWR2529.1](https://doi.org/10.1175/2008MWR2529.1) [M]

**(1a) Localisation**
- Gaspari–Cohn: a compactly supported fifth-order piecewise-rational correlation function. It is the standard taper applied by elementwise (Schur) product to the ensemble covariance, either in state space (B-localisation) or in observation space (R-localisation, as in the LETKF). — [Gaspari & Cohn, "Construction of correlation functions in two and three dimensions", QJRMS 125:723–757 (1999), doi:10.1002/qj.49712555417](https://doi.org/10.1002/qj.49712555417) [M]
- The first covariance localisation in an EnKF used the Schur product with a compact taper. — [Houtekamer & Mitchell, "A sequential ensemble Kalman filter for atmospheric data assimilation", MWR 129:123–137 (2001)](https://doi.org/10.1175/1520-0493(2001)129<0123:ASEKFF>2.0.CO;2) [M]; [Hamill, Whitaker & Snyder, "Distance-dependent filtering of background error covariance estimates in an ensemble Kalman filter", MWR 129 (2001)](https://doi.org/10.1175/1520-0493(2001)129<2776:DDFOBE>2.0.CO;2) [M]
- LETKF: an independent local analysis in ensemble space at each grid point. It is embarrassingly parallel (well suited to GPUs) and is the usual high-dimensional reference method. — [Hunt, Kostelich & Szunyogh, Physica D 230 (2007), doi:10.1016/j.physd.2006.11.008](https://doi.org/10.1016/j.physd.2006.11.008) [M]
- Adaptive localisation:
  - Hierarchical ensemble filter: groups of ensembles estimate the sampling error of the regression coefficients and so derive localisation automatically. — [Anderson, Physica D 230:99–111 (2007), doi:10.1016/j.physd.2006.02.011](https://doi.org/10.1016/j.physd.2006.02.011) [M]
  - Empirical localisation functions learned from OSSE output. — [Anderson & Lei, "Empirical localization of observation impact in ensemble Kalman filters", MWR 141 (2013), doi:10.1175/MWR-D-12-00330.1](https://doi.org/10.1175/MWR-D-12-00330.1) [M]
- Cloth relevance (inference): use graph or geodesic distance on the cloth mesh, not Euclidean distance, as the localisation distance. Two layers that touch in 3D are far apart in geodesic distance, so Euclidean localisation would let an observation of the top layer wrongly update the bottom layer. This is a direct mechanism for "wrong-layer" errors (see Inferences).

**(1b) Inflation**
- Spatially and temporally varying adaptive inflation: each state element gets its own inflation value, treated as a normally distributed random variable and updated by Bayes' rule from innovations. It produces better mean and variance estimates than other inflation methods in low-order tests where either sampling error or model error dominates. — [Anderson, "Spatially and temporally varying adaptive covariance inflation for ensemble filters", Tellus A 61(1):72–83 (2009)](https://www.cisl.ucar.edu/opensky-publications/articles%3A17973/spatially-and-temporally-varying-adaptive-covariance-inflation-for-ensemble-filters) [V]
- An enhanced version uses an inverse-gamma prior for the inflation value. It is the DART default. — [El Gharamti, "Enhanced adaptive inflation algorithm for ensemble filters", MWR 146 (2018), doi:10.1175/MWR-D-17-0187.1](https://doi.org/10.1175/MWR-D-17-0187.1) [M]
- Adaptive inflation in the LETKF is estimated from observation-space innovation statistics. — [Miyoshi, MWR 139 (2011), doi:10.1175/2010MWR3570.1](https://doi.org/10.1175/2010MWR3570.1) [M]
- Inflation and observation-error variance can be estimated jointly from innovations. — [Li, Kalnay & Miyoshi, QJRMS 135 (2009), doi:10.1002/qj.371](https://doi.org/10.1002/qj.371) [M]
- Relaxation to prior:
  - RTPP (perturbations): blends analysis perturbations back toward prior perturbations. — [Zhang, Snyder & Sun, MWR 132:1238 (2004)](https://doi.org/10.1175/1520-0493(2004)132<1238:IOIEAO>2.0.CO;2) [M]
  - RTPS (spread): rescales analysis spread toward prior spread. It inflates mainly where observations shrank the spread, which matches the "observed vs. hidden region" structure of cloth. — [Whitaker & Hamill, "Evaluating methods to account for system errors in ensemble data assimilation", MWR 140 (2012), doi:10.1175/MWR-D-11-00276.1](https://doi.org/10.1175/MWR-D-11-00276.1) [M]

**(1c) Iterative ensemble smoothers and nonlinearity in the observation operator**
- IEnKF: Gauss–Newton iterations inside the ensemble update, for strongly nonlinear observation operators such as rendering or projection. — [Sakov, Oliver & Bertino, MWR 140 (2012), doi:10.1175/MWR-D-11-00176.1](https://doi.org/10.1175/MWR-D-11-00176.1) [M]
- IEnKS: a variational smoother over a data-assimilation window (DAW) in ensemble space. It handles nonlinear dynamics and observations and is a natural fit for "re-observation after occlusion", because a later observation can correct the hidden states earlier in the window. — [Bocquet & Sakov, "An iterative ensemble Kalman smoother", QJRMS 140 (2014), doi:10.1002/qj.2236](https://doi.org/10.1002/qj.2236) [M]
- ES-MDA: assimilates the same data several times with inflated observation error. It is simple and robust for nonlinear inverse problems. — [Emerick & Reynolds, Computers & Geosciences 55 (2013), doi:10.1016/j.cageo.2012.03.011](https://doi.org/10.1016/j.cageo.2012.03.011) [M]
- Textbooks:
  - [Evensen, *Data Assimilation: The Ensemble Kalman Filter*, Springer (2009)](https://doi.org/10.1007/978-3-642-03711-5) [M]
  - [Evensen, Vossepoel & van Leeuwen, *Data Assimilation Fundamentals*, Springer (2022), open access](https://doi.org/10.1007/978-3-030-96709-3) [M]
  - [Särkkä, *Bayesian Filtering and Smoothing*, Cambridge (2013; 2nd ed. with Svensson 2023)](https://users.aalto.fi/~ssarkka/pub/cup_book_online_20131111.pdf) [M]

**(1d) Hybrid EnVar**
- Hybrid covariance: a weighted blend of a static (climatological) B matrix and the localised ensemble covariance. It guards against rank deficiency with small ensembles. — [Hamill & Snyder, MWR 128 (2000)](https://doi.org/10.1175/1520-0493(2000)128<2905:AHEKFV>2.0.CO;2) [M]; [Lorenc, "The potential of the ensemble Kalman filter for NWP", QJRMS 129 (2003), doi:10.1256/qj.02.132](https://doi.org/10.1256/qj.02.132) [M]
- Review of operational Var / EnVar / 4DEnVar methods. — [Bannister, QJRMS 143 (2017), doi:10.1002/qj.2982](https://doi.org/10.1002/qj.2982) [M]
- Cloth relevance (inference): the "static B" can be a physics prior, such as a mesh-Laplacian or bending-stiffness covariance. It keeps a small ensemble from producing spurious long-range correlations across the cloth.

**(1e) Nonlinear / non-Gaussian extensions**
- *Gaussian-mixture EnKF*:
  - Reich's ensemble Gaussian mixture filter (EGMF) lets the prior be a Gaussian mixture or kernel density estimate. It tracks uni- and multimodal distributions on 1D Brownian dynamics, 2D Langevin dynamics and Lorenz-63. — [Reich, "A Gaussian-mixture ensemble transform filter", arXiv 1102.3089 (QJRMS 2012)](https://arxiv.org/abs/1102.3089) [V]
  - Related methods with the EnKF as the update inside each Gaussian kernel: Frei & Künsch's mixture EnKF and Stordal et al.'s adaptive Gaussian mixture filter. — cited in [Reich arXiv 1102.3089](https://ar5iv.labs.arxiv.org/html/1102.3089) [V]
  - [Stordal, Karlsen, Nævdal, Skaug & Vallès, "Bridging the ensemble Kalman filter and particle filters: the adaptive Gaussian mixture filter", Computational Geosciences 15 (2011), doi:10.1007/s10596-010-9207-1](https://doi.org/10.1007/s10596-010-9207-1) [M]
  - GMM-DO filter: EM-fitted Gaussian mixture in a dynamically orthogonal subspace, with a Bayesian update of the mixture weights. — [Sondergaard & Lermusiaux, MWR 141 (2013), doi:10.1175/MWR-D-12-00102.1](https://doi.org/10.1175/MWR-D-12-00102.1) [M]
  - An early clustered / mixture EnKF for high-dimensional systems. — [Bengtsson, Snyder & Nychka, JGR 108 (2003), doi:10.1029/2002JD002900](https://doi.org/10.1029/2002JD002900) [M]
  - An adaptive split-combine Gaussian mixture filter adapts the number of components and their weights over time without auxiliary online optimisation. Its authors name "how to propagate mixture components and adjust their number and weights" as the main open issue. — [Kim et al., arXiv 2608.04430 (2026)](https://arxiv.org/pdf/2608.04430) [V, abstract level]
  - A GMM + EnKF method beat both the EnKF and a particle filter on a polymer (PMMA) process with multimodal states. — [Li et al., *Processes* 4(2):9 (2016)](https://www.mdpi.com/2227-9717/4/2/9) [V]
- *Rank histogram filter / QCEFF*:
  - RHF: builds a continuous observation-space prior from the order statistics of the ensemble, so it can represent non-Gaussian, bounded priors and posteriors. — [Anderson, "A non-Gaussian ensemble filter update for data assimilation", MWR 138 (2010)](https://data.ucar.edu/en/dataset/a-non-gaussian-ensemble-filter-update-for-data-assimilation) [V]
  - QCEFF Part I: each analysis member keeps its prior quantile. Bounds are respected, so posterior members stay within physical bounds. — [Anderson, "A quantile-conserving ensemble filter framework. Part I", MWR (2022), doi:10.1175/MWR-D-21-0229.1](https://www.cisl.ucar.edu/opensky-publications/articles:25515/a-quantile-conserving-ensemble-filter-framework-part-i-updating-an-observed-variable) [V]
  - QCEFF Part III extends the framework to discrete or mixed distributions using bounded normal rank histogram distributions. It notes that most ensemble DA methods do not explicitly consider mixed distributions. — [Anderson et al., QCEFF Part III (accepted manuscript, NASA NTRS)](https://ntrs.nasa.gov/api/citations/20250006923/downloads/Anderson_etal_QCEFF_accepted.pdf) [V]
  - Marginal adjustment RHF (MARHF): applies the RHF to state variables directly. — [UCAR record](https://data.ucar.edu/dataset/4ee4e7ab-56e1-4cd4-b541-4a7c41d942c5) [V]
  - A kernel-density quantile-conserving filter compared against the bounded-normal RHF and the EnKF. — [Grooms & Riedel (2024), arXiv 2505.01918 lists it](https://arxiv.org/html/2505.01918v2) [V, indirect]
- *Gaussian anamorphosis*: transform each variable to Gaussian marginals, run the EnKF, then transform back. This fixes skew but not bimodality in the joint distribution. — [Bertino, Evensen & Wackernagel, Int. Stat. Rev. 71 (2003), doi:10.1111/j.1751-5823.2003.tb00195.x](https://doi.org/10.1111/j.1751-5823.2003.tb00195.x) [M]
- *Particle flow*: migrate particles from prior to posterior along a homotopy in pseudo-time, which avoids weight collapse. — [Daum & Huang, "Nonlinear filters with log-homotopy", Proc. SPIE 6699 (2007), doi:10.1117/12.725684](https://doi.org/10.1117/12.725684) [M]
  - Invertible particle flow embedded in a valid importance-sampling PF. — [Li & Coates, IEEE TSP 65 (2017), doi:10.1109/TSP.2017.2703684](https://doi.org/10.1109/TSP.2017.2703684) [M]
- *Local particle filters*:
  - [Poterjoy, "A localized particle filter for high-dimensional nonlinear systems", MWR 144 (2016), doi:10.1175/MWR-D-15-0163.1](https://doi.org/10.1175/MWR-D-15-0163.1) [M]
  - [Penny & Miyoshi, "A local particle filter for high-dimensional geophysical systems", NPG 23 (2016), doi:10.5194/npg-23-391-2016](https://doi.org/10.5194/npg-23-391-2016) [M]
  - Review and comparison of local PF families (state-domain vs. sequential-observation localisation). — [Farchi & Bocquet, NPG 25 (2018), doi:10.5194/npg-25-765-2018](https://doi.org/10.5194/npg-25-765-2018) [M]
- *Diffusion / score-based ensemble filters*:
  - Ensemble Score Filter (EnSF): uses a training-free, mini-batch Monte Carlo score estimate inside a reverse diffusion to sample the filtering density. Reported to track Lorenz-96 at up to 1,000,000 dimensions with highly nonlinear observations, where it beat the LETKF. — [Bao, Zhang & Zhang, arXiv 2309.00983](https://arxiv.org/abs/2309.00983) [V]
  - Follow-ons: EnSF on surface quasi-geostrophic dynamics vs. the LETKF ([arXiv 2404.00844](https://arxiv.org/pdf/2404.00844)) and Latent-EnSF for sparse observations ([arXiv 2409.00127](https://arxiv.org/pdf/2409.00127)) [V]
  - Score-based data assimilation over whole trajectories. — [Rozet & Louppe, "Score-based data assimilation", NeurIPS 2023, arXiv 2306.10574](https://arxiv.org/abs/2306.10574) [M]

**(1f) Discrete / categorical states inside ensemble filters**
- Categorical ensemble update: a Bayesian view of the EnKF with first-order Markov chains as the assumed forecast and filtering distributions. The update minimises the expected number of components that change value. — [Loe & Tjelmeland, "Ensemble updating of categorical state vectors", Computational Statistics (2022), doi:10.1007/s00180-022-01202-x](https://link.springer.com/article/10.1007/s00180-022-01202-x) [V]; generalised class of ensemble filters including categorical variables: [arXiv 2103.14565](https://pdf.arxiv.org/pdf/2103.14565) [V]
- Mixed discrete/continuous (QCEFF Part III, above) [V].

**(2) Multi-hypothesis tracking, IMM, mixture filters and their cost**
- Gaussian-sum filter: the posterior is a weighted sum of Gaussians, each updated by its own Kalman filter, with weights scaled by each component's innovation likelihood. — [Alspach & Sorenson, IEEE TAC 17 (1972), doi:10.1109/TAC.1972.1100034](https://doi.org/10.1109/TAC.1972.1100034) [M]
- IMM: a bank of r mode-matched filters with Markov mode switching. It mixes the inputs at each step, so cost is about r filters per step, with no exponential growth. It is the standard way to carry a discrete mode (here, "layer A vs layer B", or "folded vs flat") alongside a continuous state. — [Blom & Bar-Shalom, IEEE TAC 33 (1988), doi:10.1109/9.1299](https://doi.org/10.1109/9.1299) [M]; survey: [Mazor, Averbuch, Bar-Shalom & Dayan, IEEE TAES 34 (1998), doi:10.1109/7.640267](https://doi.org/10.1109/7.640267) [M]
- MHT: hypotheses grow exponentially with time. Practical versions use N-scan pruning, gating, track-oriented hypothesis trees, and Murty's k-best assignments, each costing about O(N³) per assignment. — [Reid, IEEE TAC 24 (1979), doi:10.1109/TAC.1979.1102177](https://doi.org/10.1109/TAC.1979.1102177) [M]; [Blackman, "Multiple hypothesis tracking for multiple target tracking", IEEE AES Magazine 19 (2004), doi:10.1109/MAES.2004.1263228](https://doi.org/10.1109/MAES.2004.1263228) [M]
- Mixture reduction keeps component counts bounded: KL-divergence-based merging. — [Runnalls, IEEE TAES 43 (2007), doi:10.1109/TAES.2007.4383588](https://doi.org/10.1109/TAES.2007.4383588) [M]

### Inferences
- Recommended honest representation, built from IMM, the mixture EnKF and the Rao-Blackwellised PF. Treat the layer assignment of each hidden region (or a small set of hidden patches) as a discrete variable m ∈ {A, B, …}:
  1. Run one ensemble per hypothesis, or split one ensemble into sub-ensembles. Each sub-ensemble is conditioned on its hypothesis and gets its own EnKF/LETKF update with its own localisation and inflation.
  2. Weight each sub-ensemble by its marginal innovation likelihood p(y | m), computed from the sub-ensemble's predicted observation mean and covariance (HPHᵀ + R).
  3. Add a Markov transition between hypotheses (IMM-style mixing) so a hypothesis can recover after being down-weighted.
  4. Cost is about K × (one EnKF) for K hypotheses per independent ambiguous region. Localisation keeps regions independent, so the cost grows additively, not combinatorially, as long as the ambiguous regions do not interact.
- Do NOT apply global multiplicative inflation across the pooled ensemble of a bimodal state. It widens the spread between modes and makes the bimodality look like Gaussian spread. RTPS applied inside each mode is safer. This conclusion is inferred from the mechanics; no source tested it directly.
- The RHF/QCEFF is attractive because it is only a change to the observation-space or marginal update. It can represent a bimodal marginal for a single ambiguous variable, such as a signed "depth relative to the visible layer". But it updates marginals one at a time and spreads increments to the other variables by linear regression, so the joint posterior is still effectively Gaussian. That is weaker than an explicit mixture.
- Particle flow, local PFs and the EnSF are the "no explicit hypothesis enumeration" route. They are more general but need more members. The EnSF's reported scaling to 10⁶ dimensions makes it a candidate for GPU-batched systems, but evidence for it on contact-rich or discontinuous dynamics such as cloth is lacking.

### Gaps
- No paper was found that applies mixture EnKFs, the RHF or the EnSF to deformable-object (cloth) state estimation specifically. A search on cloth / deformable tracking found only occlusion-aware but unimodal methods: [Chi & Berenson / CDCPD-style work, arXiv 2101.00733](https://arxiv.org/pdf/2101.00733), [arXiv 2011.00627](https://ar5iv.labs.arxiv.org/html/2011.00627) and [Cloth-Splatting, arXiv 2501.01715](https://arxiv.org/html/2501.01715v1) [V].
- No quantitative cost comparison (members needed vs. dimension) between the mixture EnKF and local PFs on a common benchmark was retrieved.
- The details of the 2026 split-combine GMF preprint were seen only at abstract level.

---

## Q2. How can calibration be maintained when ground truth is only available indirectly (re-observation events, innovations)?

### Takeaway
There are three families of tools, and the strongest approach combines them:
1. **Innovation-consistency statistics** (NIS / χ² tests, Desroziers diagnostics, rank histograms / PIT on observations, adaptive inflation). These need no state ground truth and are the DA community's standard self-calibration tools. But they only test the observed subspace, and they cannot tell model error from observation error without extra assumptions.
2. **Online conformal methods** (ACI, DtACI, Conformal PID, SAOCP). These give long-run coverage under arbitrary distribution shift, but they need a realised label at each step. Re-observation events can supply delayed, sparse labels for previously hidden parts.
3. **Very recent (2024–2026) latent-state conformal methods** (particle-filter ACI under HMMs, conformalised Kalman filters, filtered conformal ellipsoids, LatentCP). These target the unobserved-state problem directly, but their guarantees are either approximate under dependence, rely on offline labelled calibration, or apply only to the observable part of the state.

### Cited Findings

**Innovation / self-consistency calibration (no state labels)**
- NEES (needs truth) and NIS (needs only measurements) χ² consistency tests, plus time-averaged and whiteness tests on innovations, are the standard filter-consistency checks. — [Bar-Shalom, Li & Kirubarajan, *Estimation with Applications to Tracking and Navigation*, Wiley (2001), doi:10.1002/0471221279](https://doi.org/10.1002/0471221279) [M]
- Kalman filter noise parameters can be auto-tuned by Bayesian optimisation (a GP surrogate) on NEES when ground truth exists, or on NIS when only sensor data is available. The method finds multiple local minima and quantifies uncertainty over the tuning parameters. — [Chen, Heckman, Julier & Ahmed, "Weak in the NEES?: Auto-tuning Kalman Filters with Bayesian Optimization", FUSION 2018, arXiv 1807.08855](https://arxiv.org/pdf/1807.08855) [V]
  - Extension to EKFs with Student-t process surrogates. — [arXiv 1912.08601](https://ar5iv.labs.arxiv.org/html/1912.08601) [V]
- Classic innovation-based estimation of noise variances from innovation autocorrelation. — [Mehra, "On the identification of variances and adaptive Kalman filtering", IEEE TAC 15 (1970), doi:10.1109/TAC.1970.1099422](https://doi.org/10.1109/TAC.1970.1099422) [M]
- Desroziers diagnostics: E[d_a dᵀ_b] ≈ R and E[d_b dᵀ_b] ≈ HBHᵀ + R. These identities let background and observation error covariances be diagnosed and tuned from innovation and residual statistics alone. — [Desroziers, Berre, Chapnik & Poli, QJRMS 131 (2005), doi:10.1256/qj.05.108](https://doi.org/10.1256/qj.05.108) [M]; slides: [Desroziers, GMAO workshop](https://gs6101-gmao.gsfc.nasa.gov/events/adjoint_workshop-8/present/Wednesday/Desroziers.pdf) [V]
- Review of innovation-based joint estimation of model error (Q) and observation error (R) covariances in ensemble DA. Observation-minus-forecast statistics alone do not constrain model error, while Desroziers statistics can diagnose forecast and observation error covariances. — [Tandeo et al., "A review of innovation-based methods to jointly estimate model and observation error covariance matrices in ensemble data assimilation", MWR 148 (2020); arXiv 1807.11221](https://arxiv.org/pdf/1807.11221) [V]
- Caveats on Desroziers estimates:
  - They depend strongly on the assumed background uncertainty, which in ensemble systems depends on inflation and localisation. — [NSF PAR, nearshore bathymetry DA](https://par.nsf.gov/biblio/10125637-novel-data-assimilation-algorithm-nearshore-bathymetry) [V]
  - Sampling error biases them, and starting with an overestimated observation error is preferable. A comparison of the Desroziers iteration, a spread-error (Karspeck) approach and an approximate Bayesian scheme found that all three recover the correct value when errors are Gaussian and B is well specified. — [NSF PAR 10657255](https://par.nsf.gov/biblio/10657255) [V]
  - Inline Desroziers estimation tends to remove the dependence of spread-skill on the prescribed observation error. — [NOAA repository](https://repository.library.noaa.gov/view/noaa/60510) [V]
- Rank histograms (Talagrand diagrams) of observations against the ensemble: flat is necessary but not sufficient for reliability. — [Hamill, "Interpretation of rank histograms for verifying ensemble forecasts", MWR 129 (2001)](https://doi.org/10.1175/1520-0493(2001)129<0550:IORHFV>2.0.CO;2) [M]
- Calibration vs. sharpness, the PIT, and proper scoring rules (CRPS, energy score). — [Gneiting, Balabdaoui & Raftery, JRSSB 69 (2007), doi:10.1111/j.1467-9868.2007.00587.x](https://doi.org/10.1111/j.1467-9868.2007.00587.x) [M]
- Adaptive inflation (Anderson 2009; El Gharamti 2018; Miyoshi 2011; Li et al. 2009, see Q1) is itself an online calibration loop. It updates inflation so that innovation variance matches predicted spread plus R, with no state labels needed. [V / M as marked in Q1]

**Online conformal prediction (labels arrive sequentially)**
- ACI: updates the miscoverage level online, α_{t+1} = α_t + γ(α − err_t), and guarantees long-run coverage under arbitrary distribution shift. — [Gibbs & Candès, "Adaptive conformal inference under distribution shift", NeurIPS 2021, arXiv 2106.00170](https://arxiv.org/abs/2106.00170) [M]
  - Removes the need to pick the step size γ. — [Gibbs & Candès, "Conformal inference for online prediction with arbitrary distribution shifts" (DtACI), JMLR 2024, arXiv 2208.08401](https://arxiv.org/abs/2208.08401) [M]
  - Aggregates over several γ values. — [Zaffran et al., AgACI, ICML 2022, arXiv 2202.07282](https://arxiv.org/abs/2202.07282) [M]
- Conformal PID control: quantile tracking as P control, error integration as I control, and a "scorecaster" as a D-like predictive term. Gives long-run coverage for time series. — [Angelopoulos, Candès & Tibshirani, NeurIPS 2023, arXiv 2307.16895](https://arxiv.org/abs/2307.16895) [M]
- Strongly adaptive online conformal prediction (SAOCP). — [Bhatnagar et al., ICML 2023, arXiv 2302.07869](https://arxiv.org/abs/2302.07869) [M]
- Beyond exchangeability: weighted conformal under drift. — [Barber, Candès, Ramdas & Tibshirani, Annals of Statistics 51 (2023), arXiv 2202.13415](https://arxiv.org/abs/2202.13415) [M]
- Robotics: conformal prediction regions on predicted trajectories used for safe planning. — [Lindemann et al., RA-L 2023, arXiv 2210.10254](https://arxiv.org/abs/2210.10254) [M]
- Background tutorial. — [Angelopoulos & Bates, arXiv 2107.07511](https://arxiv.org/abs/2107.07511) [M]

**Conformal for Kalman filters, tracking and latent states**
- MOT-CUP: conformal prediction quantifies detection uncertainty, which is then fed into both the Kalman filter's measurement noise and the data-association step of multi-object tracking (tested on V2X-SIM). — [Su et al., "Collaborative Multi-Object Tracking with Conformal Uncertainty Propagation", arXiv 2303.14346](https://arxiv.org/pdf/2303.14346) [V]
- Conformalised Kalman filters: three constructions:
  1. Conformally calibrate the Gaussian regions implied by the KF moments.
  2. Map the moments to convex regions by quantile regression, then calibrate.
  3. Learn a Gaussian-mixture posterior and conformalise its density regions (handles multimodal and non-convex cases).
  - Coverage holds per sample and per trajectory. The authors note that standard online conformal methods are generally incompatible with state tracking because the latent state stays unobserved, so calibration uses a labelled (simulated) calibration set. — [Weisman, Shlezinger & Laufer-Goldshtein, arXiv 2609.27506 (Sept 2026)](https://arxiv.org/abs/2609.27506) [V, abstract level]
- ACI by particle filtering under HMMs: hidden states are never observed, so there is no true calibration label set. The method treats weighted particles as a stand-in for the posterior and builds sets that capture a target aggregate weight. It reports online adaptation and long-run marginal coverage for one-step and multi-step inference. — [Su, Zhou & Luo, arXiv 2411.01558](https://arxiv.org/html/2411.01558v1) [V]
- Filtered conformal ellipsoids: split-conformal calibration on Mahalanobis scores from a frozen state-space filter. The coverage bound is only approximate under dependence, and the analysis is limited to the "observable quotient" of the state, because conformal prediction only sees the emitted (observation) law. — [arXiv 2606.17014 (2026)](https://arxiv.org/html/2606.17014) [V, abstract level; authors not captured]
- LatentCP: conformal inference for latent distributional parameters with finite-sample marginal coverage, without latent calibration labels, a unique inverse mapping, or knowledge of the latent mixing distribution. Its authors report that proxy-label, empirical-Bayes and likelihood-based conformal baselines can substantially under-cover. — [Zheng, Zhou & Zhu, arXiv 2608.03607; NeurIPS 2026](https://arxiv.org/pdf/2608.03607) [V]
- Conformal "formal verification" work defines nonconformity from KF estimation error. — [arXiv 2409.00536](https://arxiv.org/pdf/2409.00536) [V]

### Inferences
- A practical label-free calibration stack for an occluded-cloth EnKF, combining the sources above:
  1. **Fast loop on innovations:** per-region adaptive inflation (Anderson / El Gharamti) driven by innovation-variance matching, plus a running NIS χ² monitor per observation type.
  2. **Slow loop on observation error:** Desroziers estimates of R, started deliberately high, as the sources advise.
  3. **Delayed-label conformal loop on hidden parts:** when a previously hidden vertex or patch is re-observed, the re-observation (after association) is a delayed label for the earlier hidden-state prediction. Feed the nonconformity score of that hidden prediction (e.g. Mahalanobis distance under the ensemble covariance at the time it was hidden, propagated to now) into ACI or conformal PID. This calibrates a separate inflation or quantile for "time-since-occluded" bins.
- Caveat: re-observation events are not a random sample. Parts that become visible are ones the motion revealed, so the labels are biased, and ACI's guarantee is only for the sequence of events actually scored. This matches the "observable quotient" caveat in arXiv 2606.17014.
- Innovation statistics can be fooled by wrong-layer association. A wrong match can produce a small innovation (the observation is consistent with the wrong layer), so NIS looks healthy while the state is wrong. Calibration therefore needs association-aware diagnostics as well, such as the rate of re-observation surprises.
- The conformalised-KF Gaussian-mixture construction (Weisman et al. 2026) is the closest published method to "calibrated layer A or B regions", but it needs simulated ground truth for calibration. In a simulation-trained SDK that is available offline, and the online loops above can correct for the sim-to-real gap.

### Gaps
- No paper was found that formally guarantees coverage for unobserved state components using only innovations. The 2026 work states this explicitly as open (vector states, dependence).
- Exact update equations and assumptions of arXiv 2606.17014 and 2609.27506 were not checked beyond the abstract and page summary.
- No source was found that analyses the selection bias of re-observation labels in conformal calibration.

---

## Q3. What is state of the art for identity-uncertain association in dense point sets? (plus UQ for learned dynamics)

### Takeaway
For many targets with identity ambiguity, the state of the art is:
- **Random-finite-set (RFS) filters**, especially the PMBM and its trajectory variants. The PMBM is the conjugate prior for standard point-target models.
- **Belief-propagation (message-passing) marginal association**, which scales linearly in the number of targets and measurements.
- **Learned optimal-transport / Sinkhorn soft assignment with a "dustbin"** for unmatched points, in vision.

Exact JPDA and MHT are #P-hard or exponential. Identities can be carried as distributions over permutations (Fourier methods), but this is expensive.

For learned dynamics, deep ensembles remain the most reliable baseline. MC dropout and evidential regression are cheaper but less trustworthy. Diffusion-based generative ensembles (GenCast, EnSF) are the new standard for calibrated multimodal forecasts.

### Cited Findings

**Classic probabilistic data association**
- JPDA: marginal association probabilities computed by enumerating the joint feasible events. — [Fortmann, Bar-Shalom & Scheffé, "Sonar tracking of multiple targets using joint probabilistic data association", IEEE J. Oceanic Eng. 8 (1983), doi:10.1109/JOE.1983.1145560](https://doi.org/10.1109/JOE.1983.1145560) [M]
  - Tutorial. — [Bar-Shalom, Daum & Huang, "The probabilistic data association filter", IEEE Control Systems Magazine 29 (2009), doi:10.1109/MCS.2009.934469](https://doi.org/10.1109/MCS.2009.934469) [M]
- The exact JPDA marginals are matrix-permanent-like sums (#P-hard). Two scalable approximations:
  - MCMC data association. — [Oh, Russell & Sastry, IEEE TAC 54 (2009), doi:10.1109/TAC.2009.2012975](https://doi.org/10.1109/TAC.2009.2012975) [M]
  - Loopy belief propagation over the bipartite association graph, which is accurate and roughly linear in cost. — [Williams & Lau, "Approximate evaluation of marginal association probabilities with belief propagation", IEEE TAES 50 (2014), doi:10.1109/TAES.2014.120568](https://doi.org/10.1109/TAES.2014.120568) [M]
- BP-based scalable multitarget tracking (factor-graph message passing for association, birth and death, and extended objects) is the scaling state of the art in the Fusion / TSP community. — [Meyer, Kropfreiter, Williams, Lau, Hlawatsch, Braca & Win, "Message passing algorithms for scalable multitarget tracking", Proc. IEEE 106 (2018), doi:10.1109/JPROC.2018.2789427](https://doi.org/10.1109/JPROC.2018.2789427) [M]
- Set JPDA: when identities do not matter, estimating the unlabelled set avoids the "coalescence" of JPDA estimates for closely spaced targets. — [Svensson, Svensson, Guerriero & Willett, IEEE TSP 59 (2011), doi:10.1109/TSP.2011.2161294](https://doi.org/10.1109/TSP.2011.2161294) [M]
- Symmetric measurement equation: symmetric functions of the unlabelled measurements make the filter permutation-invariant. This is the classic precursor of permutation-invariant filtering. — [Kamen, IEEE TAC 37 (1992), doi:10.1109/9.119635](https://doi.org/10.1109/9.119635) [M]

**Random finite sets**
- PHD filter: propagates the first moment (intensity) of the target random finite set, with no explicit association. — [Mahler, "Multitarget Bayes filtering via first-order multitarget moments", IEEE TAES 39 (2003), doi:10.1109/TAES.2003.1261119](https://doi.org/10.1109/TAES.2003.1261119) [M]
  - Gaussian-mixture PHD. — [Vo & Ma, IEEE TSP 54 (2006), doi:10.1109/TSP.2006.881190](https://doi.org/10.1109/TSP.2006.881190) [M]
- Labelled RFS / δ-GLMB filter carries identities. — [Vo & Vo, "Labeled random finite sets and multi-object conjugate priors", IEEE TSP 61 (2013), doi:10.1109/TSP.2013.2259822](https://doi.org/10.1109/TSP.2013.2259822) [M]
- PMBM: direct derivation without probability generating functionals, a Gaussian implementation, and the link to δ-GLMB. — [García-Fernández, Williams, Granström & Svensson, arXiv 1703.04264 (IEEE TAES 2018)](https://arxiv.org/pdf/1703.04264) [V]
  - Original PMBM. — [Williams, "Marginal multi-Bernoulli filters…", IEEE TAES 51 (2015), doi:10.1109/TAES.2015.130550](https://doi.org/10.1109/TAES.2015.130550) [M]
- Trajectory PMBM: the PMBM is conjugate for sets of trajectories under standard models, so identities and tracks come out without labels. — [Granström, Svensson, Xia, Williams & García-Fernández, arXiv 1912.08718 (IEEE TAES)](https://arxiv.org/html/1912.08718v2) [V]; trajectory PMB filters (alive and all trajectories): [García-Fernández et al., IEEE TSP 2020, arXiv 2003.12767](https://ar5iv.labs.arxiv.org/html/2003.12767) [V]
  - PMBM with trajectory measurements (2025). — [Fontana, García-Fernández & Maskell, arXiv 2504.08421](https://arxiv.org/pdf/2504.08421) [V]
- Extended-object tracking: many measurements per object, which matches cloth (one deformable object yields many unlabelled points). — [Granström, Baum & Reuter, "Extended object tracking: introduction, overview and applications", JAIF 12 (2017), arXiv 1604.00970](https://arxiv.org/abs/1604.00970) [M]

**Identity uncertainty as a distribution over permutations**
- Low-frequency Fourier coefficients on the symmetric group represent distributions over permutations. "Kronecker conditioning" updates them, a QP projects back to valid marginals, and the method was tested on camera-based multi-person tracking. Identity management is NP-hard in general. — [Huang, Guestrin & Guibas, "Fourier theoretic probabilistic inference over permutations", JMLR 10:997–1070 (2009)](https://jmlr.csail.mit.edu/papers/v10/huang09a.html) [V]; NeurIPS 2007 version: [paper](https://proceedings.nips.cc/paper_files/paper/2007/file/d9896106ca98d3d05b8cbdf4fd8b13a1-Paper.pdf) [V]; Fourier vs. information-form identity management (ECML-PKDD 2011): [PDF](https://geometry.stanford.edu/lgl_2024/papers/jhg-fididm-11/jhg-fididm-11.pdf) [V]

**Soft / optimal-transport assignment (ML and vision)**
- Differentiable particle filter via entropy-regularised optimal-transport resampling, with convergence results. — [Corenflos, Thornton, Deligiannidis & Doucet, ICML 2021](https://proceedings.mlr.press/v139/corenflos21a.html) [V]
- Permutation-invariant (set-transformer) learned resampling. — ["Towards Differentiable Resampling", arXiv 2004.11938](https://www.alphaxiv.org/abs/2004.11938) [V]; survey of differentiable PFs: [arXiv 2302.09639](https://arxiv.org/html/2302.09639v2) [V]
- Sinkhorn entropic OT gives doubly stochastic soft assignments that are cheap on GPU. — [Cuturi, "Sinkhorn distances", NeurIPS 2013, arXiv 1306.0895](https://arxiv.org/abs/1306.0895) [M]
- SuperGlue: learned graph-neural-network matching plus Sinkhorn with a "dustbin" row and column for unmatched points (an explicit "no match / occluded" option). — [Sarlin et al., CVPR 2020, arXiv 1911.11763](https://arxiv.org/abs/1911.11763) [M]
- Coherent Point Drift: GMM-based non-rigid registration where every point has soft correspondences plus a uniform outlier component. It is the basis of CDCPD deformable tracking. — [Myronenko & Song, IEEE TPAMI 32 (2010), doi:10.1109/TPAMI.2010.46](https://doi.org/10.1109/TPAMI.2010.46) [M]; occlusion-robust deformable tracking (rope and cloth) that uses visible free space to set priors and detect failures: [arXiv 2101.00733](https://arxiv.org/pdf/2101.00733) [V]

**UQ for learned dynamics (objective item 4)**
- Deep ensembles: simple, parallel, and well calibrated in practice. — [Lakshminarayanan, Pritzel & Blundell, NeurIPS 2017, arXiv 1612.01474](https://arxiv.org/abs/1612.01474) [M]
  - Under dataset shift, ensembles were the most robust of the methods compared. — [Ovadia et al., "Can you trust your model's uncertainty?", NeurIPS 2019, arXiv 1906.02530](https://arxiv.org/abs/1906.02530) [M]
- MC dropout as approximate Bayesian inference. — [Gal & Ghahramani, ICML 2016, arXiv 1506.02142](https://arxiv.org/abs/1506.02142) [M]
- Deep evidential regression: a single forward pass predicts the parameters of a Normal-Inverse-Gamma distribution. — [Amini et al., NeurIPS 2020, arXiv 1910.02600](https://arxiv.org/abs/1910.02600) [M]
  - Critique: the epistemic uncertainty it produces is not well founded, and it works only as a heuristic. — [Meinert, Gawlikowski & Lavin, AAAI 2023, arXiv 2205.10060](https://arxiv.org/abs/2205.10060) [M]
- Probabilistic ensembles with trajectory sampling (PETS) for learned dynamics in model-based RL. It separates aleatoric uncertainty (Gaussian output heads) from epistemic uncertainty (ensemble disagreement). — [Chua et al., NeurIPS 2018, arXiv 1805.12114](https://arxiv.org/abs/1805.12114) [M]
- Recalibrating regression uncertainty with isotonic regression on the PIT. — [Kuleshov, Fenner & Ermon, ICML 2018, arXiv 1807.00263](https://arxiv.org/abs/1807.00263) [M]
- Diffusion-based ensembles: GenCast, a conditional diffusion model for probabilistic weather forecasts, with better skill and calibration than ECMWF ENS on most targets. — [Price et al., Nature 2024, doi:10.1038/s41586-024-08252-9](https://doi.org/10.1038/s41586-024-08252-9) [M]; EnSF / Latent-EnSF (see Q1) [V]
- Learned mesh simulators, the likely dynamics model to which these UQ methods would be applied for cloth. — [Pfaff et al., MeshGraphNets, ICLR 2021, arXiv 2010.03409](https://arxiv.org/abs/2010.03409) [M]

### Inferences
- For "match unlabelled observed points to particles / ensemble vertices" in a dense cloth, the scalable, honest choice is:
  - Marginal (soft) association probabilities computed by loopy BP (Williams & Lau) or by Sinkhorn with a dustbin (missed detection or occlusion).
  - These marginals feed a PDA-style update: each vertex's innovation is weighted by its association probabilities, and the residual "spread of innovations" term inflates the covariance.
  - This is cheaper than MHT and keeps the ambiguity in the covariance instead of committing to a hard match.
- Wrong-layer association is a structured version of identity ambiguity. When two layers coincide in the image, the association marginals split between the two vertex sets. Two ways to handle this:
  - Let the split spawn or weight the per-layer hypotheses from Q1 (IMM-like), instead of averaging the two layers into one update. Averaging is the JPDA "coalescence" failure that Set JPDA was designed to avoid.
  - Alternatively, use an extended-object PMBM-style representation in which hypotheses are over "which surface generated this cluster of points".
- Permutation (Fourier) representations are elegant but cost too much for thousands of points. They suit only a handful of ambiguous patches.
- For a learned cloth simulator, deep ensembles (or diffusion ensembles) are the defensible UQ source to feed the EnKF forecast spread. Evidential heads should not be trusted for epistemic uncertainty, given the AAAI 2023 critique.

### Gaps
- No benchmark was found that compares PMBM, BP-JPDA and Sinkhorn/OT association on dense deformable point sets with self-occlusion (hundreds to thousands of points from one object). This appears to be an open gap.
- No paper was found that explicitly combines OT/Sinkhorn soft association with an EnKF for deformable objects. One search on "differentiable PF + OT + permutation-invariant set filtering" found none.
- No dedicated recent PMBM review or tutorial was found in this session (search returned only primary papers).
- No 2025–2026 learned multi-object trackers (transformer-based) were evaluated here. Exact compute costs (e.g. ms per frame at N points) for BP association were not retrieved.
