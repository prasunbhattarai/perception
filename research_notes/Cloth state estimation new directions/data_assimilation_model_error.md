# Data assimilation with systematic model error, Lagrangian observations and never-observed regions, translated to the cloth EnKF

Written 3 Dec 2026. Scope: geoscience data assimilation (DA) methods that attack a systematic forecast-model bias in state components that observations do not see directly. Each method is mapped onto our setting.

**Our setting, used throughout:**
- State x ∈ R^675 (225 particles × 3), with N = 48 ensemble members.
- Observation y = H x, where H selects the ~40–60% of particles that are visible.
- The forecast is M = 0.6·ParticleFormer + 0.4·PBD.
- The bias b sits mainly in the hidden carried patches, as in-plane drift.

**Notation:** P_xx is the forecast error covariance, P_hv the hidden–visible block of P_xx, K the Kalman gain and R the observation error covariance.

**Source status:**
- Opened and read in full text this session: Li et al. 2009 (Monthly Weather Review, MWR), Meng & Zhang 2007 (MWR), Apte & Jones 2013 (Nonlinear Processes in Geophysics, NPG), Farchi et al. 2021 (arXiv version), Chen–Deng–Stechmann (superfloe; arXiv HTML), and the abstract page of Bocquet–Finn–Cheng 2026.
- Everything else is cited from abstracts or search snippets, and is marked as such.
- Coverage limits: 15 tool calls, so some requested items (SPPT/SKEB, relaxation-to-prior-spread (RTPS), Brajard, Gottwald, Bonavita & Laloyaux 2020 numbers) are listed under Gaps rather than invented.

---

## 1. Treating model error: bias-aware filters, inflation, multi-model ensembles, learned corrections

### Takeaway
The best controlled geoscience comparison (Li et al. 2009, MWR, peer-reviewed) found:
- Pure bias removal does **not** beat tuned inflation.
- Bias removal **plus** additive noise **does** beat it.
- A bias model estimated **offline in model space** from a large sample of forecast errors (the low-dimensional method, LDM) wins by the largest margin **in data-sparse regions**. Methods that work through observation space (Dee & da Silva) or through the background covariance (inflation) "rely on the presence of observations".

This is the single most transferable result for our hidden-particle bias. Unlike weather centres, we have ground truth for hidden states in training data, so we can estimate the model-space bias directly instead of from analysis increments.

### Cited Findings

**Dee & da Silva two-stage bias estimation (DdSM), as implemented in an LETKF.** All equations below are quoted from Li et al. 2009, Sec. 3c ([Li, Kalnay, Miyoshi, Danforth 2009, MWR 137](https://cdanfort.w3.uvm.edu/research/2009-li-mwr.pdf)).
- Bias analysis: b^a = b^f − K_b [y^o − H(x^f − b^f)], with K_b = P^f_bb Hᵀ (H P^f_bb Hᵀ + H P^f_xx Hᵀ + R)⁻¹ (Eqs. 10–11).
- Closure P^f_bb = α P^f_xx gives K_b = α P^f_xx Hᵀ[(1+α) H P^f_xx Hᵀ + R]⁻¹ (Eqs. 12–13).
- State analysis on the debiased forecast: x^a = (x^f − b^a) + K_x[y^o − H(x^f − b^a)] (Eq. 14).
- Bias forecast by damped persistence: b^f_i = μ b^a_{i−1} with μ < 1 (Eq. 16).
- Cheap variant for α ≪ 1: x^a = (x^f − b^f) + K_x d and b^a = b^f − α K_x d, where d = y^o − H(x^f − b^f) (Eqs. 18–19). The bias update is a fraction α of the analysis increment.
- In the EnKF, no extra members are needed, because P_bb is taken from P_xx (Sec. 3c).

**DdSM tuning and stability** (Li et al. 2009, Sec. 5b2 and Table 1; 500-hPa height analysis RMSE in m):
- With pure persistence (μ = 1), "no matter how small r is, the filter diverges". μ = 0.9 works.
- Pure DdSM (r = 0) scored 33.9–37.1 m. Pure additive inflation (r = 1.5) scored 23.8 m.
- The optimal DdSM + additive noise configuration (μ = 0.9, α = 0.5, r = 0.6) scored 17.3 m.
- The simplified version (Eqs. 18–19) was worse than the full DdSM1.
- [Li et al. 2009](https://cdanfort.w3.uvm.edu/research/2009-li-mwr.pdf)

**Multiplicative vs additive inflation** (Li et al. 2009, Sec. 3a–b and 5b1):
- Multiplicative: P^f ← (1+Δ) P^f_e. It "implicitly assumes that model errors have the same error structure as the internal errors".
- Additive: x^f_k = x^f_e(k) + r q_k, with Σ q_k = 0 and the q_k drawn from **samples of real 6-h tendency fields**, not white noise.
- Additive inflation outperformed multiplicative (optimal Δ = 1.5, r = 1.5), in line with Hamill & Whitaker 2005 and Whitaker et al. 2008.
- Multiplicative inflation was the worst of the four model-error methods.
- [Li et al. 2009](https://cdanfort.w3.uvm.edu/research/2009-li-mwr.pdf)

**Low-dimensional method (LDM, Danforth et al. 2007)** (Li et al. 2009, Sec. 3d, Eq. 20):
- Forecast error is modelled as x_e(t) = b + Σ_{l=1..L} β_l(t) e_l + Σ_{n=1..N} γ_n(t) f_n.
- b is the mean 6-h forecast error over a training set. The e_l are leading EOFs (periodic/diurnal error). The f_n are leading SVD modes of the coupled covariance between forecast-state anomalies and error anomalies (state-dependent error).
- The spatial patterns are fixed offline. Only the low-dimensional amplitudes are estimated online.
- LDM + additive noise (r = 0.4) "gives the best results … in all the fields throughout all pressure levels".
- With a radiosonde-like network, DdSM1 and additive inflation "perform poorly in regions with sparse upper-air observations, while the LDM1 is more robust". The stated reason is that LDM corrects in model space, whereas DdSM works in observation space and additive inflation relies on observations to act.
- Even without correction, the LETKF's spread under model error equalled its perfect-model spread, so it was "blind" to model error, "likely due to the fact that each ensemble member is integrated with the same model".
- [Li et al. 2009, Sec. 5b–c, Sec. 6](https://cdanfort.w3.uvm.edu/research/2009-li-mwr.pdf)

**Multi-physics (multi-scheme) ensembles** (Meng & Zhang 2007, MWR 135, Part II, Sec. 4a; [PDF](https://adapt.psu.edu/enkf/ref/MengZhang2007.pdf)):
- Error reduction after 24 h of EnKF:
  - Perfect-model control (CNTL): 73%.
  - Single wrong cumulus-scheme ensembles: 46–55% (KFens 52%, absolute 2.1 m/s).
  - Multi1 (four schemes, one of which is the true scheme): ~67% (1.3 m/s).
  - Multi2 (all four schemes wrong): ~58% (1.8 m/s), which "systematically outperforms any of the single-scheme experiments".
- The multi-scheme ensemble had "significantly smaller bias … and bigger spread" than any single-scheme ensemble.
- With additional PBL/microphysics error, the single-scheme KF3ens reached only 36%, and the multi-cumulus Multi3 still reduced bias and increased spread.
- Rule stated in the paper: "the larger the mean bias … or the smaller the ensemble spread, the larger the degradation of the EnKF".

**Learning a model-error correction from analysis increments** (Farchi, Laloyaux, Bonavita, Bocquet; arXiv 2010.12605 v. May 2021, later published in QJRMS — the venue was not shown on the page read):
- Hybrid resolvent: M(p,x) = M^o(x) + M^ml(p,x) (Eq. 5). Tendency form: dx/dt = F^o(x) + F^ml(p,x) (Eq. 7).
- The network is trained on pairs (x^a_k, x^a_{k+1} − M^o(x^a_k)) with an MSE loss (Eq. 15).
- In 4D-Var the network is used as a forcing η = (δt/τ) M^ml(x_b).
- Results on a two-layer QG model (1600 variables, 50 observations every 2 h):
  - Best-case analysis RMSE reduction ~25%.
  - The hybrid beat the original model for forecasts up to ~16 days.
  - Similar relative gains with 10, 50 or 500 observations.
- Benchmarks: baseline analysis RMSE 0.24; weak-constraint 4D-Var reaches ≈0.07, so it is far better than the offline-learned correction.
- Explicit caveat (Sec. 5.4): analysis increments are only a proxy for model error. They "can be small because of a lack of observations", not because the model is right.
- Normalised test MSE was 17.4% against increments but 68.5% against the **true** model error (Sec. 5.3).
- [Farchi et al. 2021 (ar5iv)](https://ar5iv.arxiv.org/html/2010.12605)

**Same group, follow-up work** (search snippets only):
- In two-scale Lorenz experiments, a tendency correction "significantly outperforms" a resolvent correction in DA and allows progressive online model improvement.
- Online learning inside weak-constraint 4D-Var gave a more accurate correction than offline learning on a QG model.
- Offline pretraining followed by online learning has been embedded in the ECMWF IFS (arXiv 2403.03702, preprint).
- [arXiv 2403.03702](https://arxiv.org/html/2403.03702v1); [arXiv 2107.11114](https://arxiv.org/pdf/2107.11114)

**NOAA FV3-GFS correction from analysis increments** (Chen, Penny, Whitaker, Frolov, Pincus, Tulich 2022, JAMES, peer-reviewed; from the abstract/repository summary only):
- A **column-local** network significantly beat a linear baseline.
- **Adding horizontal context through a CNN did not help.**
- Applying the correction online improved DA quality and 10-day skill at all lead times. Exact numbers were not read.
- [NOAA repository](https://repository.library.noaa.gov/view/noaa/52839)

**ML corrective nudging toward a high-resolution model** (Kwa et al. 2022, arXiv 2211.11820):
- Time-mean pattern errors fell 6–25% (land temperature) and 9–25% (precipitation).
- But the ML runs developed other biases of "comparable amplitude".
- [arXiv 2211.11820](https://arxiv.org/abs/2211.11820)

**Learned stochastic model error inside ensemble-variational DA** (Bocquet, Finn, Cheng, arXiv 2610.17333, 12 Oct 2026, preprint):
- A learned conditional generative forecast p(x_{k+1} | x_k) replaces additive Gaussian model error in one-step weak-constraint 4D-Var. The resulting filter is IEnKF-G, a generalisation of IEnKF-Q.
- Reported as "generally more accurate" than an EnKF with adaptive model/sampling-error mitigation and than IEnKF-Q.
- Largest gains are **"under partial observations and substantial model error"**.
- The abstract page gives no numbers.
- [arXiv 2610.17333](https://arxiv.org/abs/2610.17333)

### Inferences (mapping to the cloth EnKF)

**(i) Why our hidden-particle bias is resistant to everything that acts through H.**
- In DdSM the hidden-bias update is b_h^a = b_h^f − α P_hv Hᵀ[(1+α) H P_vv Hᵀ + R]⁻¹ d. Additive and multiplicative inflation also reach hidden particles only through P_hv.
- Our measurements show only 4% of hidden particle-frames have a visible part of their own rigid patch. So P_hv is small or noise for most hidden particles (and localisation cuts it further).
- These methods therefore inherit exactly the "observation-space" weakness that Li et al. found in data-sparse regions.
- Expected: Dee & da Silva on our filter gives little on hidden error. It is not worth building first.

**(ii) The direct analogue of the winning method: model-space LDM, fitted to true hidden forecast errors.**
- Using VR-Folding training episodes (where hidden ground truth exists), compute one-step forecast errors e_k = x^true_{k+1} − M(x^filter_k) **for hidden particles**.
- Fit e ≈ b(c) + Σ_n γ_n(c) f_n, where c is a low-dimensional context such as: hidden flag, layer index/depth in stack, distance to gripper, gripper velocity, time since last seen.
- Then subtract it inside the forecast, for hidden particles only: x^f ← M(x^a) − b̂(c).
- This is the geoscience "bias-corrected forecast", and it needs no observations to act. That is the property we need.
- It differs from Farchi/Chen: they must use analysis increments as a proxy. Farchi shows increments capture only ~31% of the true model error (68.5% normalised test MSE against the truth), and increments ≈ 0 wherever nothing is observed. **For hidden cloth, increments are near zero by construction, so increment-learning from real data would learn nothing about the hidden drift. Sim ground truth is required.**
- Caution: "training on filter states" already failed for us, so the learned b̂ must stay low-dimensional (as in LDM: fixed patterns, few online amplitudes). Chen 2022 found column-local inputs suffice and wider context did not help. That argues for per-particle/per-patch inputs.
- Also check the Kwa et al. lesson: corrections can create new biases of comparable size.

**(iii) Online amplitude estimation (DdSM-style but low-dimensional).**
- Augment the state with K ≈ 3–10 bias amplitudes β, for example per carried patch: β = in-plane drift velocity in the gripper frame.
- Forecast with damped persistence β^f = μ β^a, μ ≈ 0.9. Li et al. found μ = 1 diverges.
- β is observable only while some visible particles share the patch's carrying motion. Even so, a slowly varying per-episode drift (for example, the motion model systematically lagging the gripper) is shared by all carried patches. The hidden patches can then borrow it from visible carried cloth.
- This is the one place where a DdSM-type update could inform hidden particles.

**(iv) Bias correction must be paired with noise.**
- Li et al.: bias removal without additive noise loses to inflation.
- Additive noise should be drawn from *samples of real forecast-error fields*: for us, hidden-particle forecast-error displacement fields from training, applied as patch-rigid perturbations. Isotropic per-particle noise is the analogue of the unbalanced white noise they avoided.

**(v) The multi-model ensemble (−7.7% on VR-mid) is consistent with Meng & Zhang.**
- Their gain from multiple schemes was ~6–15 percentage points of error reduction. It came from smaller ensemble-mean bias plus larger spread, and held even when all schemes were wrong (Multi2).
- The lever is **diversity of member biases**. The current members likely share the same training data and architecture, and so share most of the bias.
- Expected: more benefit from deliberately bias-diverse members than from more copies. Examples: different PBD/learned blend weights per member (60/40, 80/20, 30/70), physics-only members, models trained on different garment subsets, different history lengths. This is untested here.

**(vi) Generative stochastic forecast (Bocquet et al. 2026).**
- Each of the 48 members samples x_{k+1} ~ p_θ(· | x_k, gripper) from a conditional diffusion/flow head on ParticleFormer.
- This replaces inflation for hidden particles with a *state-dependent* spread, and Bocquet et al. report the largest gains exactly in the partially observed, high-model-error regime.
- It treats spread, not mean bias, unless the generative model is trained on true next states (which we have in sim).

---

## 2. Lagrangian data assimilation (drifter/tracer positions)

### Takeaway
Lagrangian DA puts the tracer positions **into the state vector**, so H = [0 I] is a projection — structurally the same as our filter.

The classic failure modes are:
- Abrupt divergence when tracers pass near **saddles** (Kuznetsov et al. 2003; Salman et al. 2006).
- EnKF failure under **shear around a centre** (Apte & Jones 2013).

Both come from a non-Gaussian prior. They are worst when **observations are infrequent and the prior is broad**, and their damage concentrates in the **unobserved** variables while the observed marginals look fine. That is our symptom: visible points are fine, hidden points drift.

### Cited Findings

**Augmented-state formulation.** The state is x = (u0, u1, v1, h1, x1, y1, …, xM, yM), i.e. flow modes plus drifter positions. The observations are only drifter positions, so h(x) = [0 I] x ([Apte & Jones 2013, NPG 20:329, Sec. 3, Remark 1](https://npg.copernicus.org/articles/20/329/2013/npg-20-329-2013.pdf); peer-reviewed).

**What controls EnKF failure** (abstract and Sec. 6): "time between observations, and covariance of the prior relative to covariance of the observational noise". Less frequent observations and a larger prior covariance "allow the nonlinearity to take hold" ([Apte & Jones 2013](https://npg.copernicus.org/articles/20/329/2013/npg-20-329-2013.pdf)).

**Effect on unobserved variables** (Sec. 1 and Sec. 6):
- The EnKF marginal for the observed variables and some unobserved ones can match the exact posterior while other unobserved variables are badly wrong.
- With accurate observations, "the marginal posterior distribution in the observed variables is very close to the observational likelihood, but the nonlinearity leads to a poor EnKF approximation of the marginal posterior of unobserved variables … we surmise that this is precisely the cause of EnKF divergence."
- [Apte & Jones 2013](https://npg.copernicus.org/articles/20/329/2013/npg-20-329-2013.pdf)

**Shear around a centre.** Orbits near a nonlinear centre rotate at different angular speeds, so the prior spreads into an **annulus** (non-Gaussian). The paper identifies this as "one of the main causes of EnKF failure", including for saddle trajectories, where "it is the differential speed of divergence and ultimately the shear" that causes it (Sec. 6) ([Apte & Jones 2013](https://npg.copernicus.org/articles/20/329/2013/npg-20-329-2013.pdf)).

**Saddle effect and observing design:**
- Kuznetsov et al. 2003: the scheme "is prone to abrupt divergence caused by the passage of tracers through the neighborhoods of saddle-points" when noise is increased ([NCEP seminar abstract, search snippet](https://www.emc.ncep.noaa.gov/seminars/old/abstract/Kuznetsov.html); the page now returns 404).
- Trajectories near saddles carry information about precisely the flow modes that trajectories near centres do not, so "a judicious mix" is needed (drifter placement; Salman et al. 2008) ([Apte & Jones 2013, Sec. 2](https://npg.copernicus.org/articles/20/329/2013/npg-20-329-2013.pdf)).
- Ide's group: deploying drifters near the Lagrangian saddle "enhances the information content" for the Eulerian flow ([Ide seminar abstract, snippet](https://www.emc.ncep.noaa.gov/seminars/old/abstract.2005/Ide.html)).

**Observability from tracers.** Lagrangian and Eulerian observability was studied formally on 1–2 point-vortex models (Spiller, Budhiraja, Ide, Jones 2008, Physica D), with particle filters compared against an EKF ([PDF](https://www2.atmos.umd.edu/~ide/data/research/publication/spiller_etal_pd08.pdf); snippet only).

**Mitigations.** Conditionally Gaussian filters give closed-form optimal filters for noisy tracers, with "information barriers" as the tracer count grows (Majda group; [PDF](https://math.nyu.edu/faculty/majda/pdfFiles/2014%20updates/Submitted%20accepted/Information%20Barriers%20for%20Noisy%20Lagrangian%20Tracers%20in.pdf), snippet only). Linear stochastic forecast models have also been used to tame nonlinearity ([Chen & Fu, arXiv 2210.16432](https://arxiv.org/pdf/2210.16432), snippet only).

### Inferences (mapping to cloth)

**The carried hidden patch is a "shear-around-a-centre" case.**
- A hidden patch carried by the gripper moves roughly rigidly with an uncertain rotation angle and translation.
- After long hidden durations (2.6–5.5 spacings of motion) the ensemble in Cartesian particle coordinates spreads along **arcs**: Apte & Jones's annular, non-Gaussian prior.
- The EnKF then mis-estimates exactly the unobserved block.
- Remedy suggested by the analogy: for hidden carried patches, represent each member's patch by **rigid/SE(3) coordinates (rotation in the Lie algebra, translation) plus a small residual**, and do the EnKF update and inflation in those coordinates. Gaussian-in-the-Lie-algebra keeps the prior closer to Gaussian.
- Our measurement that >90% of hidden motion is locally rigid supports this. It is untested here and is not the same as the ARAP/Kabsch extrapolation that failed: that was a point estimate, not a change of filter coordinates.

**Observation interval.** Our observation interval is one frame (small). But for hidden particles the *effective* interval is the whole time hidden, so we sit in the "infrequent observations, broad prior" regime that Apte & Jones flag. This suggests that when particles reappear, treating re-acquisition as a separate, non-Gaussian problem (particle-filter style or MCMC over patch pose) may beat a straight EnKF update.

**Drifter placement maps to tracker query placement.** Choose which visible points to track, and re-seed TAPNext++ queries on cloth regions that are dynamically informative about carried hidden layers. For example, points on the visible part of a folded edge whose motion is most correlated with the hidden flap — the "saddle" analogue. See the Gramian in §4 for how to score these.

---

## 3. Sea-ice floes carried and partially observed (analogue of carried buried patches)

### Takeaway
In the closest structural analogue I found, only the large floes are observed and the small floes are unresolved (Chen, Deng, Stechmann, superfloe paper). The forecast model's **missing contact forces from unobserved floes were wrongly attributed by the EAKF to the unobserved ocean drag**.

The fix was a **systematic stochastic forcing whose amplitude is calibrated from the change in contact force over one observation interval**, computed with a cheap reduced model. With it, 24 large floes plus superfloes beat a model keeping all 72 floes. Numbers appear only in figures, which I could not read.

### Cited Findings

**Superfloe model and noise inflation** ([Chen, Deng, Stechmann, arXiv 2105.13569](https://ar5iv.labs.arxiv.org/html/2105.13569); preprint version read, venue not shown):
- The smaller floes are merged into "superfloes" that conserve mass, area, momentum and angular momentum (Sec. 3, Eqs. 3.2–3.7).
- The inflation (Sec. 5.1, Algorithm 2):
  - Run the reduced model and record each large floe's contact force f and torque.
  - Set M = ⌊Δt_obs/Δt⌋.
  - Set σ̃ = std(f_{t+M} − f_t).
  - Add σ̃ dW to the velocity and angular-velocity equations.
- Rationale: without it, the filter attributes the missing contact force to ocean drag, which corrupts recovery of the **unobserved** ocean field.
- Inflation "consistently improves the skill scores compared with the bare truncation model", most of all when few large floes are kept (Fig. 10). In the realistic test (Fig. 15), 24 large floes plus superfloes with inflation beat keeping all 72.
- The only baseline was "bare truncation"; there was no comparison against generic inflation.

**Observing density.** Lagrangian DA on an idealised DEM sea-ice model needed observations of O(100) floes in a 50 km × 50 km domain for high accuracy; daily observations sufficed for the balanced flow (Chen, Fu, Manucharyan 2021, JAMES; [DOAJ entry](https://doaj.org/article/cf9f391e8a4f4f3d91fbd031832d875e), snippet only).

**2026 work.** Domain-decomposed Lagrangian DA for drifting floes under sparse observations ([Li, Taylor, Deng, arXiv 2602.17971, Feb 2026](https://arxiv.org/html/2602.17971v1); preprint, abstract only, no numbers read).

### Inferences
- The cloth analogue of "contact forces from unresolved floes" is the friction/contact from the visible layer and the gripper that drags the buried layer. Our learned model under-represents it, so the hidden layer lags or drifts.
- The superfloe recipe translates to: per hidden-patch class, add a stochastic in-plane forcing to hidden particles of variance σ̃² = Var(a_{k+M} − a_k), where a is the per-particle residual acceleration (truth minus model) measured on training data and M is the typical hidden duration or the filter step.
- This is an inflation that is *physically targeted to the hidden carried cloth* and is calibrated, not hand-tuned.
- It addresses spread, not mean drift, so it should be combined with §1(ii).

---

## 4. Observability / identifiability: computing what is unobservable

### Takeaway
Krener & Ide (2009, IEEE CDC) define practical unobservability measures from the **empirical observability Gramian**: the "unobservability index" 1/λ_min(W_o) and the estimation condition number. These need only the ability to simulate the model. Our learned simulator therefore lets us compute directly which hidden-particle directions (for example, in-plane translation of a buried flap) leave no trace on visible particles. That gives a fundamental floor on hidden error, against which methods can be judged.

### Cited Findings
- Krener & Ide, "Measures of unobservability", Proc. 48th IEEE CDC 2009, pp. 6401–6406. The measures are the reciprocal of the minimum eigenvalue of the empirical observability Gramian (the unobservability index) and its condition number. Cited via [Powel & Morgansen, arXiv 2310.00127](https://arxiv.org/pdf/2310.00127) and [arXiv 2006.07451](https://arxiv.org/pdf/2006.07451); the original was not opened.
- The empirical Gramian extends the linear observability Gramian to nonlinear systems and needs "only the ability to simulate the system" ([arXiv 2310.00127](https://arxiv.org/pdf/2310.00127)).
- The condition-number measure does not necessarily increase as information is added ([arXiv 2310.00127](https://arxiv.org/pdf/2310.00127)).
- Kang & Xu extended the unobservability index to PDEs and showed that observability is not preserved by arbitrary discretisations, only by consistent ones ([ar5iv 1111.5846](https://ar5iv.labs.arxiv.org/html/1111.5846), snippet).
- The `emgr` toolbox implements empirical Gramians ([arXiv 2209.03833](https://arxiv.org/pdf/2209.03833)).
- Per-state ("individual state") empirical observability: [ar5iv 2304.14313](https://ar5iv.labs.arxiv.org/html/2304.14313) (snippet).

### Inferences (concrete recipe for cloth)

**Gramian.** The standard empirical observability Gramian (form from memory, not re-opened) is
W_ij = (1/4ε²) Σ_t (y_t^{+i} − y_t^{−i})ᵀ (y_t^{+j} − y_t^{−j}),
where y^{±i} are visible-particle outputs from rollouts of the forecast model (with the logged gripper actions) started from x_0 ± ε e_i.

**Computing it for us:**
- Restrict i, j to the hidden coordinates of one window (≤ 3 × ~120 hidden particles), giving ≤ ~720 short rollouts per window. This is cheap on GPU.
- Also compute W for patch-level perturbations: rigid translation and rotation of each hidden patch, i.e. 6 parameters per patch. This needs far fewer rollouts and matches the in-plane drift mode.

**Diagnostic.** Project the actual hidden-particle error of the filter onto the eigenvectors of W.
- If most of the 79% in-plane drift lies in near-null eigen-directions, no observation-based method (DdSM, inflation, localisation tuning, better trackers on visible points) can fix it. Only prior or model improvements (§1 ii, v, vi; non-crossing constraints) can.
- This is exactly the decision rule we need, and it quantifies the fundamental limit the user asked about.

**Use 2: sensor placement.** Use W to rank which visible points to track (§2), i.e. maximise λ_min, or the trace restricted to hidden directions.

**Caveat.** The Gramian uses the *model's* sensitivity. If the model is biased, observability computed through it can be optimistic or pessimistic. Compute it with the PBD and ParticleFormer variants and compare.

---

## 5. Assimilation with uncertain observation identity (association)

### Takeaway
Geoscience Lagrangian DA has a niche on unknown tracer identity/locations, via sequential MCMC. I did not read numbers, so this is a pointer only. Our "sceptical gate" is a hard-decision version of this.

### Cited Findings
- "Sequential Markov Chain Monte Carlo for Lagrangian Data Assimilation with Applications to Unknown Data Locations" ([arXiv 2305.00484](https://arxiv.org/pdf/2305.00484); title from search only, content not read).

### Inferences
- When the real tracker re-identifies only 35–44% of points that moved while hidden, a soft-association likelihood could replace the hard gate:

  p(y_j | x) = π_0 p_clutter + Σ_i π_i N(y_j; H_i x, R),

  in the style of a probabilistic data association filter, evaluated per member.
- The EnKF can handle it via per-member weights or by inflating R by the association variance. This is a standard tracking construction, not from the sources above.

---

## 6. 2025–2026 advances relevant to model bias

### Cited Findings
- Bocquet, Finn, Cheng (Oct 2026, preprint): generative model-error representation (IEnKF-G), with the largest gains under partial observation and large model error ([arXiv 2610.17333](https://arxiv.org/abs/2610.17333)). No numbers on the abstract page.
- Farchi et al. (2024 preprint): neural-network model-error correction pretrained offline and then trained online inside the ECMWF IFS 4D-Var ([arXiv 2403.03702](https://arxiv.org/html/2403.03702v1)). Numbers not read.
- Li, Taylor, Deng (Feb 2026, preprint): domain-decomposed Lagrangian DA for sea-ice floes ([arXiv 2602.17971](https://arxiv.org/html/2602.17971v1)). Numbers not read.

### Inferences — ranked suggestions for our filter (all untested; costs are rough guesses)

1. **Observability Gramian diagnostic (§4).** About 1 day. It tells us whether the hidden in-plane drift is in the unobservable subspace, and so whether to stop trying observation-side fixes.
2. **Model-space LDM bias correction for hidden particles, trained on sim ground-truth forecast errors (§1 ii), plus calibrated patch-rigid additive noise (§1 iv, §3).** This is the geoscience method that won specifically in data-sparse regions.
3. **Bias-diverse multi-model ensemble (§1 v).** It extends the one thing that already worked, and Meng & Zhang show gains even when every member is wrong.
4. **Low-dimensional online bias amplitudes per carried patch, with damped persistence μ ≈ 0.9 (§1 iii).**
5. **Rigid-coordinate (Lie-algebra) ensemble representation for hidden carried patches (§2)** against the non-Gaussian "shear" failure.
6. **Generative stochastic forecast (IEnKF-G-like) for hidden particles (§1 vi).**

---

## Gaps
- **Not opened this session; no equations or numbers reported:**
  - SPPT/SKEB (Buizza 1999; Shutts 2005; Palmer et al. 2009 ECMWF memo).
  - Relaxation-to-prior-spread (Whitaker & Hamill 2012).
  - Houtekamer et al. 2009 model-error comparison in the Canadian EnKF.
  - Brajard et al. 2020/2021 (DA + ML emulator from sparse observations).
  - Gottwald & Reich 2021 (supervised learning from noisy observations).
  - Bonavita & Laloyaux 2020 (JAMES) exact numbers.
  - Chen et al. 2022 FV3-GFS exact skill numbers (abstract-level only).
  - The original Kuznetsov/Ide/Jones 2002–2003 and Salman et al. 2006 papers (cited via Apte & Jones).
  - Lie-derivative observability rank conditions and "observability of networks" (Liu, Slotine, Barabási 2013).
- **Multi-model vs single-model with tuned inflation:** Meng & Zhang compared against single-scheme ensembles without strong inflation tuning. I found no source giving a head-to-head against tuned additive inflation.
- **Superfloe paper:** the quantitative gains appear only in figures and could not be extracted.
- **Bocquet et al. 2026:** no numbers on the abstract page; the full PDF was not read.
- **Pairing:** I found no geoscience paper that explicitly pairs "carried, rigid-ish, never-observed subregions" with bias estimation. Sea-ice superfloe is the closest; the analogy is mine.
- **Unverified formula:** the empirical Gramian formula in §4 is the standard form, written from memory, not checked against Krener & Ide's text.


**Correction (gap round, 3 Dec):** Krener & Ide 2009 (original, opened in gap_estimation_learning.md B) define the unobservability index as 1/√λ_min and the condition number as √(λ_max/λ_min); the forms 1/λ_min and λ_max/λ_min written above are wrong labels. Numbers computed elsewhere used the square-root convention.
