# Estimation theory for the wrong-layer problem: literature survey with maths

Written 3 Dec 2026, for the hidden-cloth filter. The filter is a stochastic EnKF with 48 members, state dimension n = 675 (225 particles × 3), Gaspari–Cohn localisation on along-cloth distance, multiplicative and innovation-adaptive inflation, process noise that grows with distance from visible cloth, and three constraints: depth order, reach guard and free space. The forecast blends the transformer with PBD physics (0.6 transformer, 0.4 physics).

**Metric used throughout:** hidden error = the mean Euclidean (L2-norm, *not squared*) distance between the reported estimate (today the member mean) and the truth, averaged over hidden particle-frames. VR-mid with the real tracker is the headline number. Today it is 0.672 (units are grid spacings).

**Citation convention.** Each claim cites a paper by DOI or arXiv id. "(id unverified)" means I am confident the paper exists but did not check the identifier against the source in this session. "(unverified)" on a claim means I recall the result but did not re-check it. I did no web lookups for this note; everything comes from memory of the literature, so check the starred items before quoting them externally.

**What the repo already established (used as constraints on this survey).** Sources: `NEXT_STEPS_RESULTS.md` Step 4 and `PHASE5_PLAN.md` §"Wrong-layer follow-ups".
- About 60% of hidden error is wrong-layer error. Right-layer error is 0.42–0.45, about the noise floor; wrong-layer error is 1.05–1.15.
- In 58–66% of wrong-layer events all 48 members are on the wrong part of the cloth.
- Reporting the dominant cluster is worse on every garment, by +8% to +22%.
- Wrong-layer error is mostly **sideways** (≈ 1.1 along the surface against ≈ 0.67 across it). It is **gradual drift** of about 0.2 per step over 20–30 hidden frames, and error triples with time hidden.
- Neither the depth rule (under-surface constraint: +5% to +24%) nor tethers (an upper bound of only −4.4%) separate the layers.
- Richer motion-model inputs change nothing (±0.3% open loop).
- Smoothing has **never been tested**: it was listed as out of scope in Phase 5 §9.

---

## 0. The organising fact: what a filter can and cannot do here

Write the hidden particles as h and the visible ones as v; x = (x_h, x_v). The observation model is linear in the positions of the visible particles: y_t = H x_t + ε, with ε ~ N(0, R), and H selects visible coordinates. Then

  p(x_h,t | y_1:t) = ∫ p(x_h,t | x_v,t, y_1:t−1) p(x_v,t | y_1:t) dx_v,t.

The observation enters the hidden marginal **only through the forecast dependence between x_h and x_v**. Write L ∈ {right, wrong} for the layer label of a hidden region. If at time t the observations carry no information about L,

  I(L ; y_t | y_1:t−1) ≈ 0,

then *every* exact Bayesian filter leaves the layer probabilities where the forecast put them. That covers EnKF, particle filters, Gaussian mixtures, particle flows and score filters alike. The repo's tether, depth and motion-input results are three separate measurements showing that this mutual information is small at the time of the error.

That leaves exactly three ways to lower the metric:
- **(A) Information from later observations:** smoothing, which uses the reappearance.
- **(B) A better forecast distribution:** less model bias, and spread that actually spans the drift.
- **(C) A better learned prior over hidden shapes given visible ones:** generative or learned assimilation.

Methods that only change the *update* (PF, GMM, flows, EnSF) can only help the split cases (34–42% of wrong-layer events), and only if some observation or constraint discriminates the members. Section 7 ranks the methods on this basis.

---

## 1. Multimodal posteriors in high dimension

### 1.1 Gaussian-mixture EnKF (EnKF-GMM, adaptive Gaussian mixture filter)

**Maths.** The prior is a kernel mixture over the members, p(x) ≈ Σ_k w_k N(x; x_k, h² P̂). Here P̂ is the localised ensemble covariance and h ∈ (0, 1] is the bandwidth. A linear-Gaussian likelihood gives a mixture posterior:

  x_k^a = x_k + K_h (y − H x_k),  K_h = h² P̂ Hᵀ (h² H P̂ Hᵀ + R)⁻¹,
  w_k^a ∝ w_k N(y; H x_k, h² H P̂ Hᵀ + R).

Sources: Bengtsson, Snyder & Nychka 2003 (doi:10.1029/2002JD002900); Anderson & Anderson 1999 kernel filter (doi:10.1175/1520-0493(1999)127<2741:AMCIOT>2.0.CO;2). The adaptive Gaussian mixture filter of Stordal et al. 2011 (doi:10.1007/s10596-010-9207-1) mixes the weights toward uniform with w̃ = α w + (1−α)/N to fight collapse. Related hybrids:
- The ensemble Kalman particle filter (EnKPF) of Frei & Künsch 2013 (doi:10.1093/biomet/ast020) splits the update into a γ-fraction EnKF step and a (1−γ) PF step.
- The cluster EnKF (Smith 2007, doi:10.1111/j.1600-0870.2007.00246.x) and GMM-DO (Sondergaard & Lermusiaux 2013, doi:10.1175/MWR-D-11-00295.1) fit K clusters by EM/BIC in a reduced subspace.
- The particle Kalman filter (Hoteit et al. 2008, doi:10.1175/2007MWR1927.1) does something similar.

**When it helps:**
- The observations discriminate between components.
- There are enough members per component to estimate each covariance (localised).

**Weight noise** is the binding limit. Write τ² = Var[log w]; it grows roughly linearly with the number of informative observed dimensions (Snyder et al. 2008, doi:10.1175/2008MWR2529.1). The weights collapse unless N ≳ exp(τ²/2).

**Cost at n = 675, N = 48:** K small Kalman updates, each O(N n m). That is milliseconds, negligible.

**Applicability to wrong-layer.**
- It cannot touch the 58–66% all-wrong events: no component sits on the right layer.
- In split events the weights depend on the members' *visible* coordinates only (the likelihood term above). Right-layer and wrong-layer members differ mainly in their *hidden* coordinates, so the weights will be weakly informative unless the two groups also predict the visible boundary differently.

**Cheapest test (offline, no filter change).** Use the `inspect` hook already in `enkf.py` to log members and innovations. In split events:
1. Label members right or wrong (truth available on VR).
2. Compute each member's log-likelihood of the visible observations within geodesic radius r, both instantaneous and summed over the last W frames.
3. Report the AUC for separating right from wrong members.

AUC < 0.6 closes the whole weighting family (GMM, LPF, MHT, RBPF weights). Cost: about half a day.

### 1.2 Localised particle filters (Poterjoy LPF; Farchi & Bocquet review)

**Maths.** Poterjoy 2016 (doi:10.1175/MWR-D-15-0163.1) gives each state variable i its own weights:

  w_k,i ∝ Π_j [1 + ρ(d_ij)(p(y_j | x_k) − 1)].

The update is a mix of the resampled member and the prior member. It uses coefficients r1 and r2, chosen so that the first two moments match the localised posterior:

  x_i^a = x̄_i^a + r1 (x_{s(k),i} − x̄_i^a) + r2 (x_k,i − x̄_i^a).

Farchi & Bocquet 2018 (doi:10.5194/npg-25-765-2018) review and benchmark the family:
- LPF-X (state-domain localisation): the local weights w_k,i ∝ exp(−½ Σ_j ρ_ij (y_j − H_j x_k)² / R_j), followed by resampling that is smoothed across neighbours or done by optimal transport.
- LPF-Y (sequential, observation-domain), which includes Poterjoy's filter.

The local ensemble transform PF (Reich 2013 ETPF, doi:10.1137/130907367) replaces resampling with an optimal-transport linear map. Related work: Penny & Miyoshi 2016 LPF (doi:10.5194/npg-23-391-2016); the theory of Rebeschini & van Handel 2015 (arXiv:1301.6585), which shows the error of local PFs can be dimension-free when correlations decay, at the price of a localisation bias; the review by van Leeuwen et al. 2019 (doi:10.1002/qj.3551).

**When it helps:**
- Non-Gaussian likelihoods or priors.
- Local observation count small enough that local τ² is about 5 or less.
- Here a local radius of about 2 spacings holds roughly 10 visible particles, so about 30 scalar observations. With R about 0.2² and position innovations about 0.3 (unverified, from the tracker noise level), τ² is large. Tempering (dividing the log-likelihood by β > 1) or a hybrid with the EnKF (Frei & Künsch; Robert & Künsch 2017, doi:10.1080/16000870.2017.1282016) would be needed.

**Cost:** O(N n m_loc) per step, a few ms. Trivial.

**Applicability.** The same argument as 1.1 applies. Two parts of the LPF matter for us:
- Its weights can accumulate over time as sequential importance weights, so a member whose history fits the visible boundary keeps gaining weight.
- Its resampling *copies* right-layer members, which is exactly what the outvoted 10% need.

It still does nothing for the all-wrong events.

**Cheapest test:** the AUC test in 1.1 with the window W = 5, 10 and 20 frames. Build it only if AUC > 0.7 for some W.

### 1.3 Particle flow filters (Daum–Huang; Hu & van Leeuwen)

**Maths.** The exact Daum–Huang flow moves particles in pseudo-time λ ∈ [0, 1] along dx/dλ = A(λ) x + b(λ), with

  A = −½ P Hᵀ(λ H P Hᵀ + R)⁻¹ H,
  b = (I + 2λA)[(I + λA) P Hᵀ R⁻¹ y + A x̄].

Sources: Daum & Huang 2007, SPIE 6699 (doi:10.1117/12.753793, id unverified); Daum, Huang & Noushin 2010, SPIE 7697. Li & Coates 2017 (arXiv:1607.08799) make the flow an invertible proposal. Bunch & Godsill 2016 (arXiv:1406.3183) use a Gaussian particle flow as an importance density.

The particle flow filter of Hu & van Leeuwen 2021 (doi:10.1002/qj.4028) uses a matrix-valued-kernel Stein flow:

  dx/ds = (1/N) Σ_j [K(x_j, x) D ∇ log p(x_j | y) + ∇_x_j · K(x_j, x) D],

where the prior gradient is approximated as ∇ log p(x) ≈ −B⁻¹(x − x̄), with B the localised ensemble covariance. The mapping particle filter (Pulido & van Leeuwen 2019, doi:10.1016/j.jcp.2019.06.060) is the same idea built on SVGD.

**Key fact for us.** With a linear H and a Gaussian prior, the Daum–Huang EDH flow reproduces the Kalman update exactly. The PFF of Hu & van Leeuwen also models the prior as Gaussian through B. Our likelihood is Gaussian and linear, and the non-Gaussianity is in the *prior* (the layer ambiguity). So these flows reduce essentially to the EnKF here.

**Cost:** 50–200 pseudo-time steps × O(N² n) is about 10⁸ flops. Fine on the GPU, but not free.

**Applicability:** low. **Cheapest test:** none recommended. The argument above predicts a change within ±1%.

### 1.4 Rank-histogram filter and QCEFF (non-parametric marginal updates)

**Maths.** This is the two-step view of Anderson 2003 (doi:10.1175/1520-0493(2003)131<0634:ALLSFF>2.0.CO;2):
1. Update each observed variable's *marginal* non-parametrically. The rank histogram filter (RHF; Anderson 2010, doi:10.1175/2010MWR3253.1) builds a piecewise prior from the ranks of the members and multiplies it by the likelihood.
2. Regress the increments onto the state variables with the ensemble regression Δx_i = (cov(x_i, y_j)/var(y_j)) Δy_j.

QCEFF (Anderson 2022, doi:10.1175/MWR-D-22-0065.1) does the regression in transformed (quantile) space.

**Applicability.** The non-Gaussian step acts on the *observed* visible coordinates. The hidden particles still get a linear regression, so the layer bimodality of the hidden particles is not represented. Low value. The prior math deep-dive (item 40) reached the same conclusion.

### 1.5 Mixture Kalman filter, IMM, MHT and Rao–Blackwellised hybrid filters

**Maths.** Take a conditionally linear-Gaussian model with a discrete latent λ_t, for example the layer order or the fold topology of a region:

  x_t = F(λ_t) x_t−1 + w,  y_t = H x_t + v.

The mixture Kalman filter (Chen & Liu 2000, doi:10.1111/1467-9868.00246) samples λ_1:t and runs one KF per sample. The weights are the predictive likelihoods N(y_t; H x̂_t|t−1^(λ), S^(λ)).

The Rao–Blackwellised PF of Doucet et al. 2000 (arXiv:1301.3853) is the general case:

  p(x, λ | y) = p(x | λ, y) p(λ | y).

IMM (Blom & Bar-Shalom 1988, doi:10.1109/9.1299) merges per-mode estimates with a Markov switching matrix. MHT (Reid 1979, doi:10.1109/TAC.1979.1102177) keeps a pruned tree of association hypotheses. RBMCDA (Särkkä, Vehtari & Lampinen 2007, doi:10.1016/j.cogsys.2006.09.004) applies the same idea to data-association uncertainty.

For us this means K sub-ensembles, one per hypothesis, with weights from the marginal likelihood. The repo's Fold-Grammar bank (PHASE5_PLAN §5b) is this design.

**Cost:** K × (forecast + update). With a split such as 4 × 12 the cost stays flat, but each sub-ensemble of 12 has a noisier covariance.

**Applicability.**
- It helps only if (a) the discrete variable that matters can be enumerated, and (b) some observation discriminates between hypotheses.
- The "gradual sideways drift" finding says most wrong-layer error is *not* a discrete event that a fold grammar enumerates. Phase 5 already revised its expected gain down to the split cases.
- **Cheapest test:** the same AUC test (1.1), applied to sub-ensemble predictive likelihoods instead of members.

---

## 2. Smoothing: using the reappearance

### 2.1 Maths

**EnKS** (Evensen & van Leeuwen 2000, doi:10.1175/1520-0493(2000)128<1852:AIEKSF>2.0.CO;2; Evensen 2003, doi:10.1007/s10236-003-0036-9). When observation y_t arrives, every stored past state s ≤ t gets the same update as the current state, using the cross-covariance:

  X_s ← X_s + ρ ∘ [A_s (H A_t)ᵀ/(N−1)] S_t⁻¹ (Y_t + E_t − H X_t),  S_t = H P_t Hᵀ + R.

Here A_s holds the member anomalies at time s and E_t the observation perturbations. Without localisation this equals right-multiplying X_s by the same N × N transform T_t used at time t.

**Ensemble RTS** (Raanes 2016, doi:10.1002/qj.2728; the linear RTS is doi:10.2514/3.3166):

  x_s|T = x_s|s + G_s (x_s+1|T − x_s+1|s),  G_s = C(x_s^a, x_s+1^f) C(x_s+1^f)⁻¹.

It is equivalent to EnKS for linear models.

**Iterative smoothers:**
- IEnKS (Bocquet & Sakov 2014, doi:10.1002/qj.2236).
- IES (Chen & Oliver 2012, doi:10.1007/s11004-011-9376-z; Evensen et al. 2019, doi:10.3389/fams.2019.00047).
- ES-MDA (Emerick & Reynolds 2013, doi:10.1016/j.cageo.2012.03.011). It assimilates the same window N_a times with inflated error α_i R and Σ 1/α_i = 1, re-running the model from the corrected initial state each time. This is linearly exact and handles nonlinearity better.
- Model error inside IES: Evensen 2019 (doi:10.1007/s10596-019-9819-z, id unverified).

**Two-filter smoother** (Briers, Doucet & Maskell 2010, doi:10.1007/s10463-009-0236-2):

  p(x_s | y_1:T) ∝ p(x_s | y_1:s) · p(y_s+1:T | x_s).

In practice: a forward filter, a backward filter run on the reversed video, and a fusion of the two weighted by precision.

### 2.2 Why smoothing fits *this* error profile (the bridge argument)

Take one particle hidden from t0 to t1, when it reappears. Suppose each member's hidden trajectory is a random walk around the forecast: x_s = x_t0 + Σ w, with Var = σ²(s − t0). Then the EnKS regression coefficient of x_s on x_t1 is

  β_s = Cov(x_s, x_t1)/Var(x_t1) = (s − t0)/(t1 − t0).

So the smoother spreads the reappearance innovation **linearly back over the stretch, which is exactly the Brownian bridge**:
- If the drift is a *deterministic bias* that grows linearly (e_s = v(s − t0), what the repo calls gradual drift of about 0.2 per step), the correction β_s · e_t1 = v(s − t0) **removes it completely**, even when all 48 members are wrong. The smoother needs correlation, not a right member. This is the one mechanism in this survey that attacks the all-wrong cases.
- If the drift is *random*, the filter error SD grows like σ√(s − t0), while the bridge SD is σ√((s − t0)(t1 − s)/(t1 − t0)). Averaged over the stretch, the mean SD falls from (2/3)σ√T to (π/8)σ√T. That is **−41%** on the growing part.

Literature evidence of size:
- Khare et al. 2008 (doi:10.1111/j.1600-0870.2007.00281.x) found EnKS gains in high-dimensional models fall off with lag because sampling error builds up in A_s(HA_t)ᵀ. They recommend limiting the lag or localising in time.
- In the Lorenz-96 experiments of Bocquet & Sakov 2014, IEnKS smoothing RMSE is well below filtering RMSE (unverified: roughly 30–50% lower in their figures).

### 2.3 Caveats specific to us

1. **Gating can discard the correcting observation.** After a long hidden stretch the ensemble is confidently wrong: an innovation of about 1.1 against a small spread. A k = 3σ χ² gate (Bar-Shalom, Li & Kirubarajan 2001, ISBN 0-471-41655-X) may then *reject* the very reappearance observation that would fix it. **Diagnostic:** the fraction of first-reappearance observations that are gated out, and their innovation norm. If it is high, a "reacquisition" rule matters more than any smoother: inflate P for that particle to its prior-from-neighbours on reappearance (Houtekamer & Zhang 2016 review, doi:10.1175/MWR-D-15-0440.1, §on outlier QC).
2. **Latency.** An offline SDK (analysing recorded video) gets the full benefit. A real-time SDK gets a fixed-lag version with output L frames late.
3. **Nonlinearity.** The reach guard, free space and PBD projections break the linear transform. Apply the smoother to the post-constraint members (approximation), then re-apply the constraints. An IEnKS or ES-MDA re-run removes this approximation.
4. **Re-ID errors at reappearance** would spread a wrong correction backward. The existing sceptical gate already limits this.

### 2.4 Cost and cheapest test

**Cost:**
- Store (Y+E−HX_t) S_t⁻¹ (48 × m) and HA_t per frame. Per past frame the update is O(N n m_loc).
- A full 300-frame offline pass costs well under a second on the CPU.
- Memory: 48 × 675 × 4 B ≈ 130 kB per stored frame.

**Cheapest test (hours, reads existing outputs):**
1. A **"reappearance bridge"** on logged member means. For each hidden stretch that ends in an accepted observation, take the innovation at reappearance, Δ = y_t1 − x̂_t1|t1−1. Add β_s Δ to the particle's estimates over the stretch, and add ρ(d_ij) β_s Δ to its hidden geodesic neighbours.
2. Score the hidden error of the bridged estimates against today's estimates on VR-mid and VR start.
3. Also report φ: the fraction of hidden particle-frames whose stretch ends in a reappearance before the clip ends.

A proper EnKS with stored transforms comes second.

---

## 3. The optimal point estimate under Euclidean (not squared) loss

### 3.1 Maths

The metric is separable over particles: L(x̂, x) = (1/|h|) Σ_i ‖x̂_i − x_i‖. The Bayes estimator therefore minimises E‖x̂_i − x_i‖ separately for each particle i. The answer is the **spatial (geometric) median of the posterior marginal of particle i in R³**, not the 675-dimensional geometric median and not the mean.

Ensemble version (weighted): x̂_i = argmin_z Σ_k w_k ‖z − x_k,i‖, solved by Weiszfeld's iteration:

  z⁽ʲ⁺¹⁾ = Σ_k (w_k x_k,i/‖x_k,i − z⁽ʲ⁾‖) / Σ_k (w_k/‖x_k,i − z⁽ʲ⁾‖).

- Weiszfeld 1937; translated in Weiszfeld & Plastria 2009 (doi:10.1007/s10479-008-0352-z).
- Vardi & Zhang 2000 (doi:10.1073/pnas.97.4.1423) give the modified iteration that is safe when z lands on a member.
- Fast algorithms: Cohen et al. 2016 (arXiv:1606.05225).

Properties:
- Unique if the points are not collinear (Milasevic & Ducharme 1987, doi:10.1214/aos/1176350511).
- Breakdown point 1/2 (Lopuhaä & Rousseeuw 1991, doi:10.1214/aos/1176347978).
- Concentration in Banach spaces (Minsker 2015, arXiv:1308.1334).
- Cost: 225 × 48 × ~20 iterations, microseconds.

### 3.2 A two-mode lemma that explains the repo's dominant-cluster result

Model a split event as two point masses, A (majority, member fraction 1 − f) and B (minority, fraction f), a distance d apart. Let q be the probability that the truth is at A.

Expected Euclidean loss is *linear* along the segment from A to B, so the optimum is always an endpoint:

| Report | Expected loss |
|---|---|
| majority A | (1 − q) d |
| member mean | [q f + (1 − q)(1 − f)] d |
| minority B | q d |

So the **mean beats the majority if and only if q < 1/2, and then the minority beats the mean.**

Step 4 follow-up 1 found the mean beats the dominant cluster on 99–100% of garments ("the larger group is more often the wrong one"). Within this idealisation, the member counts are *anti-calibrated*: the majority is right less than half the time in split events.

Two caveats:
- Part of the +8% to +22% surely comes from non-split frames, where cutting members just adds sampling noise to the report.
- Real clusters are not point masses.

**Consequences:**
1. The geometric median has breakdown 1/2, so it follows the majority, like the dominant cluster. **Predicted: per-particle spatial median 0% to +5% worse than the mean.** It is still worth one run, because it also discards outlier members in right-layer frames. Cost: minutes, offline on logged members.
2. The useful diagnostic is a **reliability curve q(f)**: in split events, P(truth nearer the cluster | the cluster's member fraction f).
   - If q(f) < 1/2 for f > 1/2 holds firmly, a systematic process (the analysis pull, the constraints or the motion-model drift) moves the *majority* to the wrong layer. That is a bug-like finding worth more than any reporting rule.
   - Reporting a recalibrated mixture would then help, but only if right and wrong clusters can be told apart without truth.
   - Sources for calibration of ensemble probabilities: Hamill 2001 on rank histograms (doi:10.1175/1520-0493(2001)129<0550:IORHFV>2.0.CO;2); Gneiting & Raftery 2007 on proper scores (doi:10.1198/016214506000001437).

---

## 4. Negative information and occlusion-aware likelihoods

**Maths.** With detection probability P_D(x), a non-detection has likelihood ℓ(∅ | x) = 1 − P_D(x), so p(x | ∅) ∝ (1 − P_D(x)) p(x). Koch 2007 (doi:10.1016/j.inffus.2005.09.002) models P_D(x) = p_D · exp(−½ (Hx − m)ᵀ V⁻¹ (Hx − m)) with a Gaussian prior. The posterior is then a two-term Gaussian mixture with one *negative* weight:

  p(x | ∅) = c₁ N(x; x̄, P) − c₂ N(x; x̃, P̃).

Wyffels & Campbell 2015 (doi:10.1109/TRO.2015.2414171) predict occlusion regions from the other tracked objects and use non-detection there as evidence in extended multi-object tracking. Ray-based (beam) visibility models are in Thrun, Burgard & Fox, *Probabilistic Robotics* 2005, ch. 6. Free-space terms for articulated tracking appear in DART (Schmidt, Newcombe & Fox, RSS 2014, doi:10.15607/RSS.2014.X.030, id unverified). For deformable objects, Schulman et al. 2013 (doi:10.1109/ICRA.2013.6630714) and CDCPD (Chi & Berenson 2019, doi:10.1109/IROS40897.2019.8967827, id unverified) downweight correspondences for points predicted to be occluded.

**Putting it in an EnKF.**
1. As member importance weights w_k ∝ Π_i (1 − P_D(x_k,i)), which leads to the PF/LPF machinery of §1.2.
2. As inequality constraints: truncated-Gaussian or projection updates (Simon 2010 survey, doi:10.1049/iet-cta.2009.0032). The repo's F1 (free space) and F2 (depth order) already do this.
3. As a soft pseudo-observation, for example z_i − D(u_i, v_i) ≥ h observed with a hinge likelihood.

**Applicability.** The repo already tested the strongest form (under-surface by h): it made VR-mid +7% to +20% worse, because the error is mostly sideways, which visibility does not constrain. Negative information also says nothing about *which* hidden layer when the truth lies under two layers. **Expected gain: 0 to −2%.** **Cheapest test:** none beyond what was done. A soft-weight version (option 1) only makes sense inside the LPF if that passes the §1.1 AUC test.

---

## 5. Why all members agree on the wrong mode, and remedies

### 5.1 Causes, with theory

1. **Deterministic, shared forecast.** All 48 members run the same transformer. Its systematic drift (about 0.2 per step on hidden particles) is *common to every member*, so the ensemble spread does not represent it.
   - Classical result: unrepresented model error is the main cause of EnKF under-dispersion in real systems (Houtekamer & Zhang 2016, doi:10.1175/MWR-D-15-0440.1; Houtekamer et al. 2009, doi:10.1175/2008MWR2737.1).
   - Multiplicative inflation only scales the existing anomalies A. It cannot create spread in the direction of an unrepresented bias.
2. **Sampling error.** With N = 48, spurious correlations have SD about 1/√N ≈ 0.14 (Hamill, Whitaker & Snyder 2001, doi:10.1175/1520-0493(2001)129<2776:DDFOBE>2.0.CO;2). That error is systematic, not random, after localisation is tuned.
3. **Overconfidence feeds itself.** Small spread gives a large normalised innovation at reappearance, the gate rejects the observation, and no correction happens (§2.3). This is a known route to filter divergence (Gottwald & Majda 2013, doi:10.5194/npg-20-705-2013, on catastrophic divergence; Anderson 2009 adaptive inflation, doi:10.1111/j.1600-0870.2008.00361.x).

### 5.2 Remedies

- **Stochastic forecasts (SPPT, stochastically perturbed parametrisation tendencies).** Perturb each member's predicted displacement: Δx_i^(k) = (1 + r_i^(k)) Δx_i. The field r is spatially and temporally correlated, here sampled on the mesh (Buizza, Miller & Palmer 1999, doi:10.1002/qj.49712556006; Leutbecher et al. 2017, doi:10.1002/qj.3094).
- **Multi-model ensembles.** Members use different model versions or checkpoints. The ensemble mean beats each single model because their biases partly cancel (Hagedorn, Doblas-Reyes & Palmer 2005, doi:10.1111/j.1600-0870.2005.00103.x). With M models whose drift errors have pairwise correlation ρ, the mean-square bias of the multi-model mean is ρ + (1−ρ)/M times the single-model value, assuming equal variance.
- **MC-dropout or deep-ensemble transformer members.** These are learned epistemic uncertainty (Lakshminarayanan et al. 2017, arXiv:1612.01474; Gal & Ghahramani 2016, arXiv:1506.02142).
- **Additive noise from structured distributions.** The SPDE/GMRF Matérn field on the mesh (Lindgren, Rue & Lindström 2011, doi:10.1111/j.1467-9868.2011.00777.x) has precision Q = (κ²C + G) C⁻¹ (κ²C + G), with C the mass matrix and G the cotangent stiffness. Samples x = Q^(−1/2) w give correlations along the cloth.
  - The repo already uses graph-Laplacian noise.
  - What is missing is noise aimed at the **tangential, low-frequency** directions, which is where the drift is, with amplitude growing with time hidden as the drift does.
- **Relaxation inflation.** RTPS (Whitaker & Hamill 2012, doi:10.1175/MWR-D-11-00276.1) and RTPP (Zhang, Snyder & Sun 2004, doi:10.1175/1520-0493(2004)132<1238:IOIEAO>2.0.CO;2). Adaptive inflation: Anderson 2009; El Gharamti 2018 (doi:10.1175/MWR-D-17-0187.1).
- **Hybrid EnVar / static covariance.** B = β_c B_static + β_e (ρ ∘ P_e) (Hamill & Snyder 2000, doi:10.1175/1520-0493(2000)128<2905:AHEKFV>2.0.CO;2; Lorenc 2003, doi:10.1256/qj.02.132). The prior deep-dive (item 26) already rates this small.
- **Resample-move / MCMC rejuvenation.** Apply a π-invariant MCMC kernel after resampling (Gilks & Berzuini 2001, doi:10.1111/1467-9868.00280). A "layer-swap" proposal, which reflects a hidden region across the fold, needs an accept/reject target that discriminates layers. §0 says we do not have one at filter time.
- **Stein variational updates.** SVGD (Liu & Wang 2016, arXiv:1608.04471) uses
  φ*(x) = E_{x'}[k(x', x) ∇ log p(x') + ∇_{x'} k(x', x)].
  Variants: Stein Newton (Detommaso et al. 2018, arXiv:1806.03085, id unverified); message-passing SVGD for high dimension (Zhuo et al. 2018, arXiv:1711.04425, id unverified). SVGD's spread collapses at high dimension with few particles (Ba et al. 2022, ICLR, "Understanding the variance collapse of SVGD in high dimensions", unverified). It needs a non-Gaussian prior gradient, which we do not have in closed form.

### 5.3 The key subtlety for the metric

Adding **zero-mean** spread around a biased forecast does **not** move the member mean toward the truth. To first order the mean stays at the deterministic forecast. Extra spread lowers the metric only:
- (a) through the update: more spread means more gain and more cross-covariance, which also enables the smoother; or
- (b) if the extra members have **different biases** (multi-model, deep-ensemble), so that the mean's bias shrinks by the factor above.

Option (b) can be tested cheaply with checkpoints the repo already has.

**Cheapest test.** Build a multi-model forecast from 3–4 existing transformer checkpoints of similar quality: the reference, the rest_v2 model and a retrained seed (the `experiments/results/pfvr_*.pt` files). Each runs 12–16 of the 48 members, with the same filter and no retraining. Before the full run, measure on the dev set the pairwise correlation ρ of the models' open-loop hidden drift errors. If ρ > 0.9 the gain is nil and the full run is not needed.

---

## 6. Learned, differentiable and generative assimilation (2020–2026)

- **KalmanNet** (Revach et al. 2022, doi:10.1109/TSP.2022.3158588, arXiv:2107.10043). An RNN outputs the Kalman gain from innovation features; it keeps a single Gaussian-like state.
  - It is reported for small state dimensions. A 675 × m gain is large to learn (unverified that it scales).
  - **RTSNet** (Revach et al., arXiv:2110.04717, id unverified) learns the RTS smoother gain. That is the learned counterpart of §2.
- **Differentiable particle filters.**
  - Jonschkowski, Rastogi & Brock 2018 (arXiv:1805.11122); Karkus, Hsu & Lee 2018 (arXiv:1805.08975).
  - Optimal-transport resampling: Corenflos et al. 2021 (arXiv:2102.07850).
  - Survey: Chen & Li 2023 (arXiv:2302.09639, id unverified).
  - Backprop KF: Haarnoja et al. 2016 (arXiv:1605.07148). Deep Kalman filters: Krishnan, Shalit & Sontag 2015 (arXiv:1511.05121).
  - These inherit PF weight degeneracy at n = 675 unless learned local proposals carry the load.
- **Score filters.**
  - The score-based filter (Bao, Zhang & Zhang, arXiv:2306.09282, id unverified) and **EnSF** (Bao, Zhang & Zhang 2024, arXiv:2309.00983). EnSF estimates the prior score by Monte Carlo over the forecast members:
    S(z, t) ≈ −Σ_k ω_k(z, t)(z − α_t x_k)/β_t², with ω_k ∝ N(z; α_t x_k, β_t² I),
    and adds a damped likelihood score h(t) ∇ log p(y | z). The reverse SDE needs no training.
  - Reported tested on Lorenz-96 up to 10⁶ dimensions with arctan observations (unverified detail).
  - For us, hidden coordinates are unobserved, so EnSF acts as a kernel-weighted resampler of the 48 members in the hidden block. It is the same as §1.1/1.2 with the same weight limits.
  - Latent-EnSF (Si & Chen 2024, arXiv:2409.00127, id unverified) reports that EnSF struggles with sparse observations (unverified).
- **Score-based data assimilation (SDA)** (Rozet & Louppe 2023, NeurIPS, arXiv:2306.10574).
  - It learns the score of *short trajectory windows*, s_θ(x_i−k:i+k, t), and composes them into a whole-trajectory score through the Markov blanket.
  - It conditions on observations with the approximate likelihood p(y | x(t)) ≈ N(y; A(x̂(x(t))), Σ_y + (σ_t²/μ_t²) Γ) and samples with predictor-corrector steps.
  - It is **a smoother and a multimodal posterior sampler at once**, and it treats hidden states as in-painting. Follow-up: arXiv:2310.01853.
  - Related work:
    - DPS posterior sampling (Chung et al. 2023, arXiv:2209.14687);
    - DiffDA (Huang et al. 2024, arXiv:2401.05932, id unverified);
    - FlowDAS, stochastic-interpolant transition plus guided sampling (Chen et al. 2025, arXiv:2501.16316, id unverified);
    - latent-diffusion DA such as Appa (Andry et al. 2025, arXiv:2504.18720, id unverified);
    - sparse-station generative DA (Manshausen et al. 2024, arXiv:2406.16947, id unverified).

**Do they handle hidden multimodal states better?**
- Filters that only change the update (KalmanNet, DPF, EnSF): no, by §0.
- Generative *priors* (SDA, latent DA) can, because they bring in information the physics/transformer forecast lacks: the learned joint distribution of hidden shape given visible shape over a window. They also smooth by construction.
- Their posterior on genuinely ambiguous cases will be correctly bimodal. The best report is then the per-particle spatial median of the samples (§3).

**Cost:**
- Training a trajectory-window diffusion model on the 672-garment sim set, with 675 × 2k+1 frames of input: GPU-days.
- Sampling: 256 steps × 48 samples. Seconds per window offline on an RTX 4050 (estimate). Not real-time.
- The sim-to-VR gap is the main risk, because VR is the headline metric.

**Cheaper learned option (directly on the metric).** A bidirectional learned refiner, RTSNet-like. Inputs: the filter's member mean and spread, the visibility mask and the observations over [t−L, t+L]. Output: a correction to the hidden particles. Train it on sim with the **mean Euclidean (non-squared) loss**. It learns the bridge of §2.2 plus non-linear corrections.

---

## 7. Ranked list: the six most promising concrete algorithms

The predicted changes are in hidden error, VR-mid, real tracker, against 0.672.

The reducible part, used in the predictions: right-layer error ≈ 0.42 is about the floor, so the excess is 0.672 − 0.42 ≈ 0.25, about 37% of the hidden error. Every prediction below is a fraction of that 37%.

**1. Fixed-lag / offline EnKS with reappearance handling (§2).**
- *Why it should work:* the bridge argument. For linearly growing drift, the regression coefficient (s − t0)/(t1 − t0) removes the bias even when **all 48 members are wrong**, the case that is 58–66% of events and that no update-side method reaches. For random drift it cuts the growing error by about 41%.
- *Prediction:* excess × (0.4–0.7 removed) × φ, with φ ≈ 0.6–0.8 the share of hidden frames whose stretch ends in reappearance (to be measured). That gives **−8% to −20% offline** and **−4% to −10% at a lag of about 15 frames**.
- *Cheapest test:* the post-hoc bridge on logged means, plus the gate-rejection rate at reappearance. About half a day.

**2. Multi-model / stochastic-physics forecast ensemble (§5.2–5.3).**
- *Why:* the drift is common-mode. With M models of drift correlation ρ, the bias of the mean shrinks by √(ρ + (1−ρ)/M). M = 4 and ρ = 0.6 give 0.84, a 16% cut of the drift part. It also creates the spread that the smoother and the update need.
- *Prediction:* **−3% to −8%** on its own, and it compounds with #1.
- *Cheapest test:* split 48 members over 3–4 existing checkpoints. Check ρ first, in about an hour.

**3. Iterative ensemble smoother over hidden windows (IEnKS or ES-MDA, N_a = 4), or the forward–backward two-filter.**
- *Why:* it removes #1's linearisation error. The corrected window is re-run through transformer and PBD, so the corrected trajectory respects collisions and the layer geometry. The linear bridge cannot guarantee that.
- *Prediction:* a further **−2% to −5%** beyond #1 (unverified, by analogy with IEnKS against EnKS gains in nonlinear models, Bocquet & Sakov 2014).
- *Cost:* about 4 × the forecast cost per window. Build only if #1 passes.

**4. Learned bidirectional refiner trained with the L2-norm metric (RTSNet family, §6).**
- *Why:* it minimises the metric directly. It can learn the bridge and the non-linear layer corrections from 672 sim garments with full hidden truth, including the spatial-median-style hedging that the Euclidean loss rewards.
- *Prediction:* sim −10% to −20%; **VR −3% to −12%**, uncertain because of the sim-to-VR gap.
- *Cost:* 1–2 weeks and hours of training.

**5. Window-accumulated localised PF weights (LPF / adaptive Gaussian mixture), with a per-particle weighted spatial median as the report.**
- *Why:* the 10%-right minority in split events can be up-weighted and copied by resampling, but only if visible-boundary likelihoods over a window discriminate it. The §3.2 lemma shows count-based fractions are anti-calibrated today, so fixing the weights has positive value *if* AUC > 0.7.
- *Prediction:* split events carry about 13% of hidden particle-frames, giving **−1% to −5%**, and 0% if the AUC test fails.
- *Cheapest test:* the AUC test from §1.1, about half a day, done before any build.

**6. Score-based DA (SDA-style) with a cloth-trajectory diffusion prior.**
- *Why:* it is the only route that brings new *prior* information about hidden shape given visible shape (route C of §0). It is also a smoother and a calibrated multimodal sampler, and the Bayes report is the sample spatial median.
- *Prediction:* **0% to −15%**, speculative.
- *Cost:* weeks plus GPU-days. Consider it only after #1 and #4 show how much the reappearance and learned-prior routes are worth.

**Not ranked, with reasons:**
- Particle flows, QCEFF/RHF, KalmanNet and EnSF reduce to the EnKF here, because the likelihood is linear Gaussian and the hidden block is unobserved.
- Negative information was already tested as the under-surface rule: worse.
- The per-particle geometric median is predicted 0% to +5% *worse* by the §3.2 lemma and the dominant-cluster result. It costs minutes, so run it as a check.
- MHT/RBPF fold hypotheses cover only split events and need the same discriminating likelihood as #5.
