# Distributional dynamics models, hybrid discrete–continuous filters, and empirical observability, for systematic drift of hidden carried cloth (research round 2, 3 Dec 2026)

This note extends `data_assimilation_model_error.md` (§1 model error, §4 observability) and `learning_world_models.md` (Q2 distributions, Q4 ensemble diversity) without repeating them.
- "Preprint" means arXiv with no venue shown on the page I opened.
- Numbers come from the sections or tables I opened. Where I only saw an abstract or a search snippet, I say so.
- Our system: 225 particles (675 coordinates), 48 EnKF members, visible-only observations, hidden carried patches, a 3-model forecast ensemble, and a 6 GB laptop GPU.

---

## (A) Distributional (multi-modal / stochastic) one-step dynamics models: do they reduce long-horizon error or improve ensemble calibration compared with deterministic MSE models?

### Takeaway
In weather and PDE surrogates, training the model so that its noise-driven samples *are* the ensemble (CRPS loss, fair or almost-fair) beats the alternatives on both probabilistic skill and **ensemble-mean** error:
- It beats deterministic MSE models, MSE-model ensembles and diffusion ensembles.
- The gains are typically 5–30%: FGN vs GenCast gives −6.5% CRPS and −5.8% ensemble-mean RMSE; retrofitting deterministic PDE surrogates with a CRPS noise branch gives −20 to −54% rollout CRPS and up to −30% ensemble-mean VRMSE.

Diffusion one-step models are not uniformly better than a deterministic U-Net trained with unrolling, and they cost 20–100× more at inference.

For us, the cheapest credible test is to **retrofit the existing ParticleFormer with a low-dimensional global (or per-patch) noise input and fine-tune it with fair CRPS**. It attacks the plausible mechanism behind systematic drift: an MSE model regresses towards the conditional mean of a bimodal "carried vs left behind" outcome, so it systematically under-transports hidden cloth. Nobody has measured this on cloth; it is our hypothesis.

### Cited Findings

**Weather ML (strongest evidence base)**

- **GenCast** (Price et al., arXiv 2312.15796, a preprint on that page; later published in Nature). Source: [arXiv abstract](https://arxiv.org/abs/2312.15796).
  - It is a diffusion ensemble.
  - It has "greater skill than ENS on 97.4% of 1320 targets".
  - It produces a 15-day, 0.25°, 12-hour-step ensemble member in 8 minutes.
- **FGN, "Skillful joint probabilistic weather forecasting from marginals"** (Alet, Price, El-Kadi, …, Battaglia; arXiv 2506.10772, 12 Jun 2025, preprint). Source: [arXiv HTML](https://arxiv.org/html/2506.10772).
  - *Mechanism (Sec. 2.2–2.3, Sec. 6):* weights are perturbed per forecast step as θ = θ* + Δ·ε. The only stochasticity is a **global 32-dimensional** noise vector z ~ N(0, I) fed through conditional layer-norm layers and shared across all nodes. Epistemic uncertainty comes from a deep ensemble of J = 4 independently trained seeds, each giving 14 of the 56 members.
  - *Loss (Sec. 2.2.3, Eq. 4–5):* fair CRPS with N = 2 samples per training example, on **marginals only**. No loss term targets joint or spatial structure.
  - *Marginal CRPS vs GenCast (Sec. 5.1, Fig. 2a):* better on 99.9% of targets, by 6.5% on average and up to 18%.
  - *Ensemble-mean RMSE (App. A.5.2, Fig. A.11):* better in 100% of combinations, by 5.8% on average.
  - *Calibration (Fig. 2b–f):* spread/skill stays near 1. GenCast is slightly less calibrated in days 1–7.
  - *Joint structure (Sec. 5.2, Fig. 3):* average-pooled and max-pooled CRPS improve by 8.7% and 7.5%. So low-dimensional global noise plus a marginal loss still produced spatially coherent samples.
  - *Cost (Sec. 3.3):* about 8× faster than GenCast.
  - *Failure modes:* honeycomb (mesh-aligned) artifacts in low-weighted variables (Sec. 6, Fig. 5). One training seed gave unstable rollouts and had to be retrained. The single-step-trained variant became unstable in about 0.1% of 15-day forecasts, while the autoregressively trained variant did not (App. A.4).
- **AIFS-CRPS** (Lang et al., ECMWF; arXiv 2412.15832, 20 Dec 2024, preprint). Source: [arXiv HTML](https://arxiv.org/html/2412.15832).
  - *Ensemble CRPS (Sec. 2.2, Eq. 1):* CRPS = (1/M) Σ_j |x_j − y| − 1/(2M²) Σ_j Σ_k |x_j − x_k|.
  - *Fair CRPS (Eq. 2):* the second term's denominator becomes 2M(M−1). This is degenerate: "if all members but one equal the observation, the remaining member … can take any value".
  - *Almost-fair CRPS (Eq. 3):* afCRPS_α = α·fCRPS + (1−α)·CRPS = (1/M) Σ_j |x_j − y| − (1−ε)/(2M(M−1)) Σ_j Σ_k |x_j − x_k|, with ε = (1−α)/M. They train with α = 0.95.
  - *Noise and ensemble size:* per-member Gaussian noise goes through an MLP into conditional layer norms. The training ensemble is only 4 members (O96 model) or 2 (N320 model, Table 3); inference uses 50.
  - *Results vs IFS ENS (Sec. 5.2):* CRPS and ensemble-mean RMSE are better for most upper-air variables, by 5–20%.
  - *Weaknesses (Sec. 5.2, 6):* spread/skill is worse than IFS, over-dispersive in the extratropics for z500 and under-dispersive in the tropics.
  - *vs the MSE-trained AIFS (Sec. 5.1, Fig. 4):* the MSE model loses high-wavenumber energy with lead time (blurring); AIFS-CRPS does not.
- **NeuralGCM** (Kochkov et al., Nature 2024; [arXiv 2311.07222](https://arxiv.org/abs/2311.07222)).
  - It is a hybrid of a physics core and learned components, with stochastic ensemble forecasts "competitive with ECMWF ensemble prediction for 1–15 day forecasts".
  - The abstract gives no CRPS numbers, so I have no figure for stochastic vs deterministic here.

**PDE / physics surrogates**

- **Probabilistic Retrofitting of Learned Simulators** (Diaconu, Cranmer, Turner, Marwah, Mukhopadhyay; arXiv 2603.01949, 2 Mar 2026). The arXiv v1 shows no venue; a search result lists it in PMLR v306 ([PMLR page](https://proceedings.mlr.press/v306/diaconu26a.html)), so treat it as probably peer-reviewed. Source: [arXiv HTML](https://arxiv.org/html/2603.01949v1).
  - *Method:* starts from a pretrained **deterministic** backbone. A global noise vector goes through an MLP into AdaLN-style modulation of the normalisation layers, initialised near zero so that the model starts deterministic. Fine-tuning uses **fair CRPS** per state component.
  - *Single-system models vs deterministic fine-tuning:* rollout CRPS −20% to −54%. VRMSE of the **ensemble mean** improves by up to 21.5% (Rayleigh–Bénard), 29.6% (Euler) and 10.1% (shear flow). For Poseidon, and for Walrus on shear flow, the confidence intervals often overlap zero.
  - *Foundation model (HalfWalrus):* CRPS −34 to −40%, VRMSE improves by more than 13%. On the viscoelastic dataset in steady or transition regimes, CRPS improves but **VRMSE gets worse**.
  - *Ensemble size:* VRMSE falls monotonically with the number of members (Fig. 4; evaluation uses 16). A smaller training ensemble degrades results only minimally.
  - *Stated limitations:* CRPS scores marginals only, so spatial consistency is not guaranteed. Under- or over-dispersion depends on the backbone. The method can amplify a backbone's long-rollout instabilities. The exact numbers for the compute table (Table 7) and spread/skill (appendix) were cut off in my fetch.
- **Kohl, Chen, Thuerey, "Benchmarking autoregressive conditional diffusion models for turbulent flow simulation"** (arXiv 2309.01745 v3, Dec 2024; no venue shown). Source: [arXiv HTML](https://arxiv.org/html/2309.01745v3), Table 1, mean ± std.
  - Iso turbulence MSE (×10⁻²):

    | Model | Iso MSE |
    |---|---|
    | ACDM (diffusion) | 3.7 ± 0.8 |
    | U-Net (MSE) | 26 ± 35 |
    | U-Net with unrolled training (U-Net_ut) | 4.5 ± 2.8 |
    | PDE-Refiner | 121 ± 200 |

  - Inc-high and Tra-ext MSE: **U-Net_ut is best** (0.2 and 1.6), ahead of ACDM (0.8 and 2.3).
  - Diffusion gives "the most realistic, and diverse features", but spread vs error is not quantified.
  - Inference slowdown: ACDM 20–100× (number of denoising steps); PDE-Refiner 2–8×.
- **PDE-Refiner** (Lippe et al.; [arXiv 2308.05732](https://arxiv.org/abs/2308.05732), NeurIPS 2023). The abstract claims "stable and accurate rollouts" and uncertainty estimates via its diffusion link. In Kohl et al.'s benchmark it was unstable on Iso (above).
- **Diffusion surrogates with uncertainty for sensor placement and assimilation.** Chakraborty, Kim, Maulik (arXiv 2603.12635, v2 30 Nov 2026, preprint; [abstract](https://arxiv.org/abs/2603.12635)).
  - Multi-step autoregressive diffusion training.
  - Diffusion-ensemble variance used for **adaptive sensor placement**.
  - Diffusion posterior sampling for assimilation.
  - The abstract gives no numbers.
- **Mesh simulators with diffusion:** Diffusion Graph Networks (Lino, Pfaff, Thuerey, [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/bfc02f1f412e8a6e710b1e00ea9ca670-Paper-Conference.pdf)) and ROBIN ([arXiv 2506.06045](https://arxiv.org/abs/2506.06045), NeurIPS 2025 poster). Search snippets only; I have no numbers.

**Robotics**

- **PETS** (Chua, Calandra, McAllister, Levine, NeurIPS 2018; [arXiv 1805.12114](https://arxiv.org/abs/1805.12114)).
  - Probabilistic ensembles of Gaussian-output dynamics networks with trajectory sampling.
  - Half-cheetah: about 8× fewer samples than SAC and about 125× fewer than PPO (abstract).
  - The abstract does not quantify probabilistic vs deterministic members.

**Diversity-promoting (negative correlation) training for regression ensembles**

- Brown et al. derive the bias–variance–covariance decomposition for regression ensembles. They show that negative correlation learning (NCL) amounts to a penalty added to MSE that pushes each member away from the ensemble mean while the MSE term pulls it towards the target ([JMLR 2005](https://www.jmlr.org/papers/volume6/brown05a/brown05a.pdf), via search summary).
- Two later extensions:
  - Generalized NCL for deep ensembles, for any twice-differentiable loss ([arXiv 2011.02952](https://arxiv.org/pdf/2011.02952)).
  - Tuning the diversity parameter through degrees of freedom ([arXiv 1803.00314](https://arxiv.org/pdf/1803.00314)).
- I could not extract the text or tables of these PDFs.

### Inferences
**1. Why distributional dynamics could reduce *systematic* drift. This is a mechanism hypothesis, not tested.**
- For a hidden buried patch, the true next-step motion is plausibly bimodal: either it moves with the gripper or upper layer (carried, as the brief's 2.6–5.5 spacings of hidden motion indicate), or it stays or slides on the layer beneath.
- An MSE-trained ParticleFormer predicts the conditional mean. That is a *fraction* of the carried displacement every step, so it under-transports systematically, and the error accumulates over the hidden interval. This matches "in-plane drift of carried buried cloth".
- Our 3-model ensemble (−7.7%) helps, but all members are MSE models and regress to similar means, so their spread does not represent the mode uncertainty. This mirrors the blurring of MSE-trained AIFS (Fig. 4), which AIFS-CRPS removes.
- **Cheap discriminating test (~1–2 h, CPU or GPU) on dev ground truth.** For hidden particles, regress predicted one-step and k-step displacement on true displacement.
  - A slope well below 1 means conditional-mean shrinkage.
  - Then histogram |true hidden displacement| / |nearest-gripper displacement| per patch and window. Bimodality near 0 and 1 justifies a mixture or switching model, (A) or (B).
  - If the histogram is unimodal, drift is plain bias, and distributional training will mostly improve calibration rather than the median error.

**2. Concrete recipe: "ParticleFormer-CRPS" retrofit (after Diaconu et al. 2026; FGN; AIFS-CRPS).**
- **Noise input.** Add a low-dimensional noise vector to every transformer block via AdaLN, zero-initialised. Make it global (FGN uses 32-d) or **per rigid patch**, about 6–16 dims per patch. Coherence matters: per-particle independent noise would break the >90% local rigidity. FGN's global 32-d noise gave coherent fields even with a marginal loss.
- **Loss.** Fine-tune from the current weights with almost-fair CRPS (α = 0.95) on particle positions, using M = 2–4 samples per training example. Use multi-step (unrolled) fine-tuning: FGN and Kohl both find unrolling stabilises rollouts.
- **Use in the EnKF.** Each of the 48 members draws its own noise per step, so forecast spread comes from the model rather than ad-hoc inflation. Keep the multi-model axis too: FGN = 4 seeds × 14 samples, so for us, for example, 3 models × 16 samples.
- **Cost.** Training memory and time scale with M; M = 2 roughly doubles the batch cost and fits 6 GB if the batch is halved. Fine-tuning plausibly takes hours (Diaconu: "modest" cost; exact numbers not seen). Inference cost does not change, because one sample per member is the same as now. Diffusion or flow-matching heads would add 20–100× forecast cost (Kohl) and are not attractive for a 48-member filter on 6 GB.

**3. Risks.**
- The CRPS-trained ensemble mean improves but may not fix bias if the modes are not identifiable from the inputs. Diaconu shows VRMSE worsening in steady regimes.
- Spread can come out under- or over-dispersive (AIFS-CRPS), so keep the adaptive conformal inference calibration.
- An EnKF analysis averages modes. Bimodal forecasts help the *mean* only if visible observations select the mode through cross-covariance. For the 78% of hidden particle-frames with no visible rigid patch, mode selection must come from the model inputs (gripper state, layer memory) and not from the update. So pair this with the non-crossing/layer-side memory that already passed a go-check.

**4. NCL** is a cheaper partial alternative: it adds diversity to the existing 3 MSE models. It cannot represent a bimodal *per-input* outcome unless members specialise, so I expect it to be inferior to CRPS training for this purpose. That is reasoning only; there is no evidence on dynamics.

### Gaps
- No paper found applies CRPS-trained, diffusion or flow-matching one-step dynamics to **cloth or deformable particles** with calibration metrics. This extends round-1 Q2.
- Exact Diaconu et al. compute (Table 7) and spread/skill values; PETS probabilistic-vs-deterministic ablation numbers; NeuralGCM stochastic-vs-deterministic CRPS; numbers for "Lagrangian flow matching" and "probabilistic graph network simulator". I found no paper with that exact name; DGN and ROBIN were seen only as snippets.
- NCL formulas and tables could not be extracted (binary PDF). The per-member NCL loss form I recall, ½(f_i − y)² − λ(f_i − f̄)², is **unverified**; do not cite it.

---

## (B) Hybrid discrete–continuous filters (RBPF, IMM, switching state-space, multiple-hypothesis) for carried, static or sliding objects

### Takeaway
Explicit discrete motion modes (static / attached to a mover / sliding), combined with a continuous filter conditional on the mode, give **large gains exactly when objects are fully occluded**. The gains are much smaller when the object is visible: IMM in 3-D multi-object tracking adds only +0.5 AMOTA.

The occlusion gains are large:
- Object Permanence Filter: translation error 0.0114 vs 0.0629 for a plain particle filter (5.5× lower).
- OPNet: carried-object IoU 56 vs 28 for a transformer baseline.
- Constrained contact-mode RBPF: box pose RMSE 0.015 vs 0.031.

In every case the gain comes from the **mode prior or rule** ("an occluded object moves with its occluder or carrier, otherwise it stays still"), not from observations of the object itself. For us that means a per-patch "carried-by-which-gripper or layer / static" mode variable, inferred from gripper geometry and layer memory, inside the EnKF.

### Cited Findings
- **Object Permanence Filter (OPF)** (Peng, Wang, Shah, Figueroa; arXiv 2403.08231, Mar 2024; the search listing says ICRA 2024, the arXiv page names no venue). Source: [arXiv HTML](https://arxiv.org/html/2403.08231v1).
  - *Mode rule:* over the past H = 50 frames an object is "static" if translation and rotation stay within δT = 0.01 and δR = 0.5. Otherwise it is "moving" and is extrapolated by a first-order polynomial fit, which is **not refit during occlusion**.
  - *Occluded static objects:* the occluder is found by Bhattacharyya distance (Eq. 13), and the occluder's observation becomes a **virtual measurement** for the hidden object. When the occluder is ambiguous, virtual copies of the hidden object are made per candidate occluder, which is a multiple-hypothesis step.
  - *Noise and safety:* measurement noise is inflated as Q̃ = κ^v·Q with κ = 1.03, where v is speed (Eq. 14). U = trace(Q̃) gates a safety mode (Eq. 15–16).
  - *Filter size:* 5000 particles per object.
  - *Results (Table I, 5 runs), translation and rotation error vs a standard particle filter:*

    | Test | Error | OPF | Standard PF |
    |---|---|---|---|
    | General | translation | 0.01138 | 0.06289 |
    | General | rotation | 0.06869 | 0.3870 |
    | Sugar-drop | translation | 0.02129 | 0.05018 |

  - *Hardware:* 8/10 success, with no ground truth.
  - There is **no explicit "carried" state** and no Kalman-filter baseline.
- **Learning Object Permanence from Video, OPNet** (Shamsian et al., arXiv 2003.10469; ECCV 2020 by my knowledge, the page shows no venue). Source: [ar5iv](https://ar5iv.labs.arxiv.org/html/2003.10469), Table 2, LA-CATER, mean IoU.

  | Model | Visible | Occluded | Contained | Carried |
  |---|---|---|---|---|
  | OPNet (LSTM+LSTM) | 88.9 | 78.8 | 76.8 | 56.0 |
  | Transformer+LSTM | 90.8 | 80.4 | 70.7 | 28.3 |
  | Baseline LSTM | — | — | — | 21.5 |
  | Detector + heuristic | — | — | — | 55.9 |

  - **Carried** is the hardest case.
  - OPNet's "who to track" module learns, without supervision, to attend to the **carrier** and then localises the target from the carrier's box. In its failure case it switched to the wrong container.
  - A simple heuristic that assigns the target to its carrier is about as good as the learned model on carried frames.
- **TCOW** (Van Hoorick et al., CVPR 2023; [paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Van_Hoorick_Tracking_Through_Containers_and_Occluders_in_the_Wild_CVPR_2023_paper.pdf)): video transformers track through containment and occlusion "reasonably in some settings" but far from true object permanence (abstract-level).
- **Constrained Rao-Blackwellised PF with contact modes** (Li, Lyu, Trinkle; arXiv 2310.04637, no venue shown; Lyu's ICRA 2013 paper is the predecessor). Source: [ar5iv](https://ar5iv.labs.arxiv.org/html/2310.04637).
  - *Factorisation:* particles sample the discrete contact state c_t (out of contact / sticking / sliding). Each particle carries a Kalman filter on the continuous state, using the linear complementarity (LCP) dynamics linearised given c_t: v_{t+1} = A v_t + B u_t.
  - *Contact constraints:* projection x̂ᶜ = x̂ − γ(Ax̂ − b), with γ = W⁻¹Aᵀ(AW⁻¹Aᵀ)⁻¹ and Pᶜ = (I − γA)P for equality constraints. Inequality constraints are applied to the mean only.
  - *Results (average RMSE over 20 runs):* box pose 0.015 ± 0.004 (constrained) vs 0.0314 ± 0.01 (unconstrained contact RBPF); box velocity 0.35 vs 2.02.
  - It is not real-time. The paper states that sticking and sliding are hard to observe directly.
- **Manifold particle filter** (Koval, Pollard, Srinivasa, IJRR 2015; [PDF](https://personalrobotics.cs.washington.edu/publications/koval2015mpf.pdf)). Standard particle filters starve when the state lies on a lower-dimensional contact manifold; the fix is to sample on the manifold (search summary only, no numbers).
- **IMM for 3-D multi-object tracking (IMM-MOT)** (Liu et al., arXiv 2502.09672, preprint). Source: [arXiv PDF](https://arxiv.org/pdf/2502.09672).
  - Model set {CV, CA, CTRA, CTRV}: four motion models (constant velocity, constant acceleration, constant turn rate with acceleration, constant turn rate with velocity) mixed by mode probabilities updated from per-model residual likelihoods Λ_t^i and a Markov matrix.
  - Replacing a per-category motion model by IMM gives nuScenes val AMOTA 73.6 vs 73.1 (Table IV) and 73.59 vs 73.08 alone (module ablation table). That is **small** for mostly visible targets.
- **Standard IMM recursion.** Bar-Shalom et al. 1988 is the canonical reference; the form below is from my own knowledge, cross-checked only against the description in IMM-MOT Fig. 2, not a primary text.
  - Mixing: μ_{i|j} = p_ij μ_i / c̄_j, with c̄_j = Σ_i p_ij μ_i.
  - Mixed start: x̂_0j = Σ_i μ_{i|j} x̂_i and P_0j = Σ_i μ_{i|j}[P_i + (x̂_i − x̂_0j)(·)ᵀ].
  - Per-mode filter, then μ_j ∝ Λ_j c̄_j.
  - Combine: x̂ = Σ μ_j x̂_j.
- **Mixture Kalman filter / Rao-Blackwellised PF for Markov-switching nonlinear systems:** particles sample the regime and the continuous state is handled analytically ([arXiv 1311.6486](https://arxiv.org/pdf/1311.6486), search snippet). I found **no paper combining an ensemble Kalman filter with Rao-Blackwellised discrete regimes** (search, 3 Dec 2026).
- **Recurrent SLDS** (Linderman et al., [arXiv 1610.08466](https://arxiv.org/abs/1610.08466); AISTATS 2017 by my knowledge, not verified). The probability of switching between linear regimes **depends on the continuous latent state**, unlike a plain SLDS. The natural learned version for us: P(carried | distance to gripper, layer order) is learned from data.

### Inferences
**1. Mapping onto our system: "patch-mode EnKF".**
- Segment the cloth into rigid patches (radius ~4–6 spacings; the brief says >90% of hidden motion is locally rigid), roughly 10–20 patches.
- Give each patch a discrete mode m ∈ {static, carried-by-left, carried-by-right, carried-by-upper-layer (follows the patch above it), free (ParticleFormer)}.
- Conditional on the mode, the hidden patch's forecast is a rigid transform copied from the carrier (gripper, or the visible or estimated patch above). This is OPF's "virtual measurement from the occluder" and OPNet's "localise from the carrier".
- **Do not enumerate joint modes.** With 5^15 combinations this is impossible. Use per-patch independent modes (factorised, like localisation) and allocate the 48 members across modes in proportion to μ (stratified), or run the IMM mixing per patch.

**2. Where mode evidence comes from.**
- 78% of hidden particle-frames have no visible part of their own patch, so the likelihood Λ_j is uninformative for most of them, and the mode probability is driven by the **transition prior**.
- That prior should be learned, rSLDS-style, as P(m | gripper distance, grasp state, layer order from the non-crossing memory, time since occlusion). It can be trained by classification on VR-Folding ground truth, because modes can be labelled automatically from true relative motion.
- This is cheap: a small MLP, minutes on GPU.

**3. Expected value.**
- OPF and OPNet suggest large gains only if hidden motion really is near-bimodal (see the A1 test).
- If the A1 histogram is continuous (partial slip), modes reduce to a continuous "carry fraction" parameter per patch. That is better treated as an augmented EnKF state (parameter estimation) than as an IMM.

**4. Cost.** The per-step overhead is negligible: one rigid transform per patch-mode, plus mixing. There is no extra ParticleFormer call if the "free" mode reuses the existing forecast. Fits easily in 6 GB.

**5. Overlap with "Things that failed".** Tethers and ARAP/Kabsch extrapolation failed. The difference here is that the carrier is chosen *probabilistically* per patch, with a learned switching prior and multiple hypotheses kept in the ensemble, rather than one deterministic extrapolation. OPF's multiple-hypothesis copies are the closest prior art. The idea is still untested on cloth.

### Gaps
- No paper found applies IMM, RBPF or SLDS to **deformable objects** with hidden layers, or "carried cloth" specifically. Searched: IMM deformable, contact-mode RBPF, object permanence filter, containers.
- No EnKF + discrete-regime (Rao-Blackwellised EnKF) paper found.
- The IMM equations above are from standard knowledge, not re-verified against Bar-Shalom (1988).
- Koval's manifold particle filter numbers were not opened.

---

## (C) Empirical observability Gramian: formula (verified), computing it for high-dimensional systems, and using it to decide what is unobservable

### Takeaway
The formula is verified against two independent sources (Boyacıoğlu et al. 2024, Eq. 5–7; Qi, Sun, Kang, IEEE TPWRS 2015, Eq. 4–7). Round 1 had it from memory.

W_ij = (1/4ε²) ∫ (y^{+i} − y^{−i})ᵀ(y^{+j} − y^{−j}) dt.

It needs 2n simulations, is local to the nominal trajectory and inputs, and must be computed with a **deterministic** model: process noise creates spurious "observability". Krener & Ide's unobservability index is 1/λ_min(W). Qi et al. recommend log-det or det for sensor selection, but say to always check λ_min.

For us, n = 675 gives 1350 short rollouts, or one batch of Jacobian-vector products. That is minutes on a 6 GB GPU. Patch-level (6 DOF per patch) Gramians are cheaper still.

### Cited Findings
- **Symmetric central-difference form** (Boyacıoğlu, Babaei, Mamo, Bergbreiter, Daniel, Morgansen, "Sensor placement for flapping wing model using stochastic observability Gramians", arXiv 2310.00127 v2, Jul 2024, preprint). Source: [arXiv PDF](https://arxiv.org/pdf/2310.00127), Sec. 2.2.
  - y^{∓i}(t) = h(x(t, x₀ ∓ εe_i, u)) (Eq. 5).
  - W_o^ε(t₁, x₀, u) = (1/4ε²) ∫₀^{t₁} Φ_εᵀ Φ_ε dt (Eq. 6), with Φ_ε = [y^{+1} − y^{−1}, …, y^{+n} − y^{−n}] (Eq. 7).
  - The empirical Gramian works by "local linearization about a nominal trajectory … not requiring analyticity … at the expense of losing strict guarantees". It suits "a data-based model with high dimensions".
  - The rank condition needs ε → 0, so in practice "an approximate lower bound on the minimum singular value" is used.
- **Krener & Ide measures**, as restated in the same source, Sec. 2.3. Original: Proc. 48th IEEE CDC 2009, pp. 6401–6406, DOI 10.1109/CDC.2009.5400067; not opened.
  - Unobservability index ν = 1/λ_min(W_o): the "weakest link" direction.
  - Estimation condition number κ = λ_max/λ_min.
  - 1/κ "does not necessarily increase as new information" is added.
  - [det W]^{1/n} is concave and is zero iff unobservable (citing Singh & Hahn 2005).
- **Stochastic caveat** (same source, Sec. 2.4, citing Powel & Morgansen 2020).
  - Simulating an *unobservable* system with process noise can give **non-zero Gramian eigenvalues**. The unobservability index falls as noise variance rises.
  - The stochastic Gramian needs 4n² simulations (one variant) or 2n with reused noise sequences, and its spectrum changes between builds.
- **General discrete form with perturbation directions and sizes** (Qi, Sun, Kang, "Optimal PMU placement for power system dynamic state estimation by using empirical observability Gramian", IEEE Trans. Power Systems 2015, DOI 10.1109/TPWRS.2014.2356797, **peer-reviewed**). Source: [arXiv 1405.6412](https://arxiv.org/pdf/1405.6412), Sec. II.
  - *Perturbation sets:* Tⁿ = {T_l orthogonal}, l = 1..r (directions); M = {c_m > 0}, m = 1..s (sizes); Eⁿ = unit vectors.
  - *Gramian:* W = Σ_l Σ_m (1/(r s c_m²)) Σ_k T_l Ψ_k^{lm} T_lᵀ Δt_k (Eq. 5), with Ψ_{ij,k}^{lm} = (y_k^{ilm} − y^{ilm,0})ᵀ(y_k^{jlm} − y^{jlm,0}) for initial state x(0) = c_m T_l e_i + x₀.
  - *Attribution:* continuous form to Lall et al.; discrete form to Hahn et al. A stable linear system's empirical Gramian equals the usual Gramian.
  - *Multiple outputs:* W = Σ_o W_o, the sum of per-output Gramians (Eq. 7). This makes **per-sensor (per visible point) contributions additive**, which is convenient for sensor selection.
  - *Measures:* the trace "cannot tell the existence of a zero eigenvalue", so an unobservable system can have a large trace. The determinant is smooth, but "the smallest eigenvalue be verified".
  - *Scale:* applied to the NPCC 48-machine system (27 fourth-order + 21 second-order generators, so n = 150 states). Singh & Hahn state it "can be readily computed for systems of considerable size".
- **Lall, Marsden & Glavaški**, "Empirical model reduction of controlled nonlinear systems" (IFAC 1999), is the origin of the continuous form. It is cited in both sources above; not opened.
- **emgr toolbox** (Himpe, *Algorithms* 11(7):91, 2018; [arXiv 1611.00675](https://arxiv.org/abs/1611.00675); v5.99 in [arXiv 2209.03833](https://arxiv.org/pdf/2209.03833)): an implementation of empirical Gramians for nonlinear and parametric systems.
- **Use of ensemble variance as an observability proxy for sensor placement** in learned diffusion surrogates: Chakraborty et al. ([arXiv 2603.12635](https://arxiv.org/abs/2603.12635), preprint; no numbers in the abstract).

### Inferences
**1. Exact computation for us (deterministic ParticleFormer with the dropout or noise off; also the PBD step and the 60/40 blend).**
- State x₀ ∈ ℝ^{675}, or only the hidden subset at the window start.
- Output y_t = positions of the particles visible at time t (time-varying h, which the formula allows), with the logged gripper trajectory as u.
- Horizon T = the hidden interval, about 10–60 frames.
- Implement either way:
  - (i) 2n perturbed rollouts with ε ≈ 0.05–0.1 spacings, batched. ParticleFormer on 225 particles at batch ~64–128 should fit 6 GB, so 1350 × T steps take minutes per window (rough guess).
  - (ii) Forward-mode JVPs: J_t = ∂y_t/∂x₀ and W = Σ_t J_tᵀ J_t, which is the ε → 0 limit and avoids choosing ε.
- **Patch-level Gramian.** Use T_l and c_m (Qi's form) so that directions are rigid in-plane translation and rotation of each hidden patch, plus normal offset. That is 6 × ~15 = 90 directions, which tests the "in-plane drift" hypothesis directly.

**2. Decision rule.**
- Project the filter's actual hidden error onto W's eigenvectors.
- If the in-plane drift lies in eigen-directions with λ ≈ 0 (index ≫ 1), the observation side cannot help: tracker, gating, localisation, inflation. Only the prior can: (A) distributional or bias-corrected dynamics, or the (B) mode prior.
- Interpretation: with observation noise σ² per coordinate, W/σ² is the linearised Fisher information about x₀. So σ²W⁻¹ (pseudo-inverse) is a Cramér–Rao-style floor on hidden-state error from visible data alone. This is my inference from the Gramian-as-gain interpretation in Qi et al. Sec. III-A, not a quoted result.

**3. Pitfalls specific to us.**
- **Use a deterministic model.** The stochastic-Gramian result above says model noise or dropout inflates apparent observability. If (A) is adopted, use common random numbers for each ± pair.
- The Gramian reflects the **model's** sensitivity. A model that ignores hidden-to-visible coupling will declare hidden directions unobservable even if the true physics couples them. Compute with both ParticleFormer and PBD and compare (as in round 1).
- Use λ_min or the eigen-projection, not the trace (Qi et al.).

**4. Sensor-side use.** Because W = Σ_o W_o, the contribution of each visible tracked point to the hidden directions is additive. So we can rank which visible points most deserve high-quality tracking or re-identification. This connects to the "sceptical gate", which could favour points with a high Gramian contribution.

### Gaps
- Krener & Ide (2009), Lall et al. (1999) and Hahn & Edgar (2002) were not opened directly. The formula was verified through two consistent secondary sources: one preprint and one peer-reviewed IEEE TPWRS paper. They differ in normalisation (symmetric ±ε with 1/(4ε²) vs one-sided with 1/(r s c_m²)), which is equivalent in the small-ε limit.
- I found no published application of the empirical observability Gramian to a **learned neural simulator** or to deformable objects. Not verified exhaustively; do not claim novelty without a further search.
- Runtime estimates for our case are my extrapolations, not measured.


**Correction (gap round, 3 Dec):** Krener & Ide 2009 (original, opened in gap_estimation_learning.md B) define the unobservability index as 1/√λ_min and the condition number as √(λ_max/λ_min); the forms 1/λ_min and λ_max/λ_min written above are wrong labels. Numbers computed elsewhere used the square-root convention.
