# RL and learning from feedback for point tracking, observation gating, filter tuning and data assimilation

Scope: the components where this project's biggest measured errors are. The real tracker (TAPNext++) adds +20% to +75% hidden error. A fixed "sceptical" gate (reject observations more than 3 sd from the ensemble, or in front of it) recovers part of that: +20% -> +7% on patterned garments and +44% -> +16% on plain ones (00_brief.md).

Labels used below: **[PR]** = peer-reviewed venue confirmed by the source or a proceedings URL. **[preprint]** = arXiv only, or no venue confirmed in this pass. **[snippet]** = number seen only in a search-result summary, full text not read; treat it as unverified.

Research budget: about 16 tool calls. These were read in full or near full: NG-RANSAC, DSAC, CoTracker3, BootsTAP, ViTrust (first 100k characters), Straka et al. 2026, and Chen et al. (BO tuning). The rest were read only at abstract or snippet level.

---

## Q1. RL or reward-based fine-tuning of trackers, flow and correspondence, and test-time adaptation

### Takeaway
I found **no paper that fine-tunes a point tracker (TAP-style) or an optical-flow model with RL**. The tracker improvements that work are all **self-supervised pseudo-labelling or consistency training on unlabelled real video**, which is supervised regression on teacher outputs:
- BootsTAP: about +5 AJ (Average Jaccard, a combined position and visibility accuracy score) on DAVIS and RoboTAP.
- CoTracker3: about +1 δavg on TAP-Vid and about +5 δvis on RoboTAP.

Per-video test-time optimisation also exists (DINO-Tracker). The best-supported cheap lever for our tracker is pseudo-label or consistency fine-tuning on our own cloth videos, not RL.

### Cited Findings
- **CoTracker3 pseudo-labelling** [preprint; venue not confirmed in this pass]:
  - Frozen teachers are CoTracker3 online, CoTracker3 offline, CoTracker and TAPIR, all trained only on Kubric. One teacher is sampled at random per batch.
  - Data: about 100k real videos of about 30 s each, 384 SIFT-sampled queries per video. Tracks use a Huber loss (Eq. 2), and the confidence/visibility head is frozen during pseudo-label training (Sec. 3.3). — [arXiv 2410.11831](https://arxiv.org/html/2410.11831)
- **CoTracker3 results, Table 1, mean δavg over Kinetics, RGB-Stacking and DAVIS:**
  - Online model: 75.1 (Kubric only) -> 76.1 (Kubric + 15k real videos).
  - Offline model: 75.9 -> 76.6.
  - BootsTAPIR, trained on 15M real videos: 75.0. — [arXiv 2410.11831](https://arxiv.org/html/2410.11831)
- **CoTracker3 results, Table 2:**
  - RoboTAP δvis (accuracy on visible points): 73.7 -> 78.8 online and 73.4 -> 78.0 offline. This robot-manipulation domain shows the biggest gain.
  - Dynamic Replica δocc (accuracy on occluded points), online model: **41.0 -> 40.1, i.e. it got worse**. — [arXiv 2410.11831](https://arxiv.org/html/2410.11831)
- **CoTracker3 negatives:**
  - Gains plateau after about 30k real videos (Fig. 1, Sec. 4.2).
  - Averaging the teachers or taking their median is worse than sampling one teacher at random (Table 8).
  - Repeated rounds of pseudo-labelling give only slight gains, and OA (occlusion accuracy) falls from 90.2 to 89.7 (Table 9).
  - Stated limitation: the method depends on teacher quality (Appendix D). — [arXiv 2410.11831](https://arxiv.org/html/2410.11831)
- **BootsTAP method** [preprint per the arXiv page; venue not confirmed]:
  - The teacher is an EMA (exponential moving average) copy of the student. The student sees affine-transformed and JPEG-corrupted views, with an equivariance loss and query invariance.
  - A cycle-consistency mask drops a track if the student's prediction at the teacher's query frame is more than 4 px from the query (Eq. 4).
  - Kubric co-training continues alongside. Data: about 15M real 24-frame clips. — [arXiv 2402.00847](https://arxiv.org/html/2402.00847)
- **BootsTAP gains, Tables 1–2, AJ, TAPIR -> BootsTAPIR:**
  - DAVIS strided: 61.3 -> 66.2.
  - Kinetics strided: 57.2 -> 61.4.
  - RGB-Stacking: 62.7 -> 72.4.
  - RoboTAP: 59.6 -> 64.9. — [arXiv 2402.00847](https://arxiv.org/html/2402.00847)
- **BootsTAP negatives:**
  - OA falls on RGB-Stacking (91.6 -> 91.2) and RoboTAP (87.0 -> 86.3).
  - Without the affine transforms, DAVIS AJ falls from 65.8 to 54.4.
  - Without EMA and stop-gradient ("siamese" variant), training collapses to 49.8 AJ.
  - Training on real data only was never tested, and training is expensive. — [arXiv 2402.00847](https://arxiv.org/html/2402.00847)
- **Test-time adaptation:** DINO-Tracker optimises a pre-trained DINO model on the single test video, combining test-time training with external priors. Its authors say it rivals supervised trackers, especially under long occlusions (ECCV 2024 per the ECVA listing; numbers not extracted). — [arXiv 2403.14548](https://arxiv.org/abs/2403.14548); [ECVA](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03799.pdf)
  - A 2025 animal-pose study fine-tunes a light appearance embedding inside CoTracker3 per video from a few annotated frames. — [arXiv 2506.03868](https://arxiv.org/html/2506.03868v1)
- **Negative search result:** an extended search for RL fine-tuning of point tracking or optical flow returned only the reverse direction: optical flow used as a *reward* for RL fine-tuning of video generators (RVM's "dynamic-tracking reward"). — [arXiv 2608.23664](https://arxiv.org/html/2608.23664v1) [preprint]

### Inferences
- Tracking has a cheap, dense, differentiable supervision signal: pseudo-labels plus Huber loss. RL's sparse, high-variance gradient has no advantage there, which is probably why nobody uses it.
- The largest pseudo-label gains (+5 on RoboTAP) are in the manipulation domain, where the synthetic-to-real gap is largest. Cloth folding video plausibly has an even larger gap, so pseudo-labelling TAPNext++ on our own unlabelled RGBench and VR-Folding renders is the analogous move.
- Expect only small gains on *occluded* points: CoTracker3's δocc did not improve and even dropped. Our dominant failure is re-identifying points after they were hidden (only 35–44% are re-identified), which is exactly the occluded case. So pseudo-labelling is unlikely to fix most of our +20% to +75%.

### Gaps
- I found no study measuring how much tracker fine-tuning reduces *downstream filter error*. All gains above are tracker metrics.
- Peer-review status of CoTracker3 and BootsTAP was not confirmed. The arXiv pages give no venue.
- I found no cloth-specific self-supervised tracker fine-tuning paper with numbers.

---

## Q2. Learned observation trust and outlier rejection: how it is trained and what it gains

### Takeaway
The closest precedents train the "which observations to trust" weights against the **downstream task loss**:
- DSAC and NG-RANSAC use a REINFORCE-style score-function gradient.
- ViTrust backpropagates through a differentiable simulator.

But every successful case **starts from a supervised or componentwise initialisation**, and the gains over a good hand-crafted baseline are small:
- DSAC: +2.2 points of accuracy.
- NG-RANSAC: beaten by plain RANSAC with Lowe's ratio test in one setting.
- ViTrust: −0.54 mm Chamfer distance (CD) versus using CoTracker confidence as the weight.

Pure self-supervised training (inlier count as the reward) is slightly worse than supervised training.

### Cited Findings
- **DSAC (Brachmann et al.)** [PR, CVPR 2017; the arXiv page names no venue, the venue is from general knowledge]:
  - It replaces RANSAC's arg-max hypothesis choice (Eq. 2) with sampling J ~ P(J|v,w) from a softmax over scores (Eq. 6).
  - It minimises the expected loss (Eq. 7), with the gradient E[ℓ·∂log P] + E[∂ℓ] (Eq. 8). The authors credit RL policy gradients as the inspiration. — [arXiv 1611.05705](https://ar5iv.labs.arxiv.org/html/1611.05705)
- **DSAC results, Table 1, 7-Scenes, % of poses within 5 cm / 5°:**
  - Componentwise training: RANSAC 61.0, SoftAM 61.6, DSAC 60.3.
  - End-to-end training: **DSAC 62.5 (+2.2)**, while SoftAM, the differentiable soft-argmax alternative, fell to 57.8 (−3.8) and overfit by −14.7 on the Office scene.
  - Scene average: 59.0 -> 60.1. — [arXiv 1611.05705](https://ar5iv.labs.arxiv.org/html/1611.05705)
- **DSAC negatives:**
  - End-to-end training from scratch hit a local minimum, so componentwise initialisation was needed.
  - Adam was unstable; the authors switched to SGD with momentum and clamped gradients.
  - On Stairs, DSAC scored 4.5% versus 20.1% for the earlier method.
  - An earlier version had an evaluation bug, and the corrected numbers are lower. — [arXiv 1611.05705](https://ar5iv.labs.arxiv.org/html/1611.05705)
- **NG-RANSAC (Brachmann & Rother)** [PR, ICCV 2019 from general knowledge; the ar5iv page names no venue]:
  - A network predicts a sampling weight per correspondence. The objective is the expected task loss over sampled hypothesis pools (Eq. 3), with the REINFORCE gradient E[ℓ(ĥ)·∂/∂w log p(H;w)] (Eq. 4), approximated by K sampled pools (Eq. 5) with a baseline b equal to the average loss per image (Eq. 6).
  - **Neither the task loss nor the solver needs to be differentiable.** — [arXiv 1905.04132](https://ar5iv.labs.arxiv.org/html/1905.04132)
- **NG-RANSAC training recipe:**
  - Essential matrix: a **supervised KL initialisation** toward a target built from ground-truth epipolar error (Eqs. 11–12, σ = 1e-3, 75k iterations), followed by 25k iterations of REINFORCE.
  - Fundamental matrix and horizon lines: trained from scratch.
  - Self-supervised variant: loss = −(inlier count) of the final estimate. — [arXiv 1905.04132](https://ar5iv.labs.arxiv.org/html/1905.04132)
- **NG-RANSAC results (Fig. 2; the text gives no exact AUC values):**
  - Without side information, NG-RANSAC beats RANSAC, USAC and Yi et al.'s supervised inlier classifier with the same architecture "with a comfortable margin".
  - **With Lowe's ratio filter, plain RANSAC and USAC beat all learned methods** (Fig. 2a).
  - Self-supervised NG-RANSAC is slightly worse than the supervised version and only ties USAC.
  - Re-localisation (NG-DSAC++ vs DSAC++): "small to moderate" gains.
  - Runtime: about 3 ms CPU forward pass, and about 21 ms per pair with 10 hypotheses. — [arXiv 1905.04132](https://ar5iv.labs.arxiv.org/html/1905.04132)
- **ViTrust (Guo et al., arXiv 2611.28815, 21 Nov 2026)** [preprint]:
  - Training signal: per-point weights W = f_ψ(O) (Eq. 4), bounded and unit-mean (Eq. 14), trained by **backprop of a trust-weighted Chamfer + tracking reconstruction loss** (Eq. 15) jointly with the PhysTwin physics parameters (Eq. 16, Eq. 30). Regularisers: a KL term toward uniform weights, temporal smoothness and an ESS (effective sample size) floor.
  - **No ground-truth correctness labels and no REINFORCE.**
  - A Kalman acceptance test (Mahalanobis threshold 16.27) is used only as an *input feature*, not compared as a gate.
  - Authors: the weight is "observation trust, not an estimated inverse noise variance or correctness probability". — [arXiv 2611.28815](https://arxiv.org/html/2611.28815)
- **ViTrust results** (also in `../Cloth state estimation new directions/gap_recent_and_datasets.md`):
  - Table 1, future prediction CD / track error: PhysTwin 13.11 / 26.40 mm vs ViTrust 12.37 / 24.70 mm.
  - Table 2 ablations: CoTracker confidence as the weight 12.91 / 25.32; residual weighting 13.11 / 25.52; no weight regularisation 13.08 / 26.10.
  - Cloth subset: CD −10.1% and track −12.6% vs PhysTwin.
  - Calibration-prefix track error is *worse* than PhysTwin: 9.80 vs 9.36.
  - Occluded points get zero weight. 22 sequences; no code link; no runtime. — [arXiv 2611.28815](https://arxiv.org/html/2611.28815)

### Inferences
**Answer to the key question (which training method for our sceptical gate).** I rank them:
1. **Supervised classification or regression with ground-truth labels**, initialised from the current hand gate's features (innovation in ensemble sd, depth-in-front flag, tracker visibility/confidence, time since the point was last seen, gripper proximity). We *have* labels wherever ground truth exists (VR-Folding renders, our own simulator): "is this tracker observation within x cm of the true point?". NG-RANSAC needed exactly this kind of supervised initialisation, and its self-supervised reward was slightly worse.
2. **Fine-tune through the filter on the end metric (hidden error).** Use REINFORCE (NG-RANSAC style; works with our non-differentiable PBD referee) or differentiable backprop (ViTrust style; we would need to differentiate through the EnKF update, which is differentiable, but not easily through PBD). Expect a *small* extra gain, about the size of DSAC's +2.2 points or ViTrust's −4% vs a confidence baseline. Also expect instability (DSAC needed SGD and clamping).
3. **Black-box optimisation** (Bayesian optimisation or CMA-ES) of the existing gate's few thresholds, for example the 3 sd cut and the in-front margin. This is the cheapest and fits a 2–5 parameter gate well (see Q3). It has a weak spot: flat dimensions (Chen et al.).

The NG-RANSAC negative result matters for us. A well-designed hand heuristic (Lowe's ratio test) beat every learned guidance. Our sceptical gate is the analogue of Lowe's ratio, so learned gating may give only a modest gain over it. The residual +7% / +16% is the ceiling.

### Gaps
- I did not obtain exact NG-RANSAC AUC numbers. They are in figures only.
- ViTrust Appendix F (definitions of the heuristic baselines, per-category table) was not read.
- Learned measurement weighting in VIO/SLAM (for example learned covariance in DROID-SLAM-type systems) was not covered in this pass for lack of budget.

---

## Q3. RL, bandits or Bayesian optimisation for tuning filter parameters

### Takeaway
RL-adapted filter parameters give **modest and inconsistent** gains in the few papers with numbers. Some cost choices make RMSE *worse*, and one paper found a single well-chosen fixed value matched the adaptive policy. Bayesian optimisation of noise parameters against NEES/NIS works with about 60–130 objective evaluations, but it fails on flat or low-sensitivity dimensions and reports no head-to-head comparison with hand tuning.

### Cited Findings
- **Straka, Giraldo-Grueso & Zanetti, "Learning Adaptive Parameter Policies for Nonlinear Bayesian Filtering"** (arXiv 2603.19910v2, May 2026) [preprint]:
  - Method: on-policy actor-critic (TD(0) with a target critic) picks a discrete UKF κ or a SIF iteration count each step. Inputs: predicted moments, measurement, innovation.
  - Costs: NIS consistency, log-max NIS, or the norm of the state innovation. **These use measurements only, no ground truth.** — [arXiv 2603.19910](https://arxiv.org/html/2603.19910)
- **Straka et al. results, Table I, SIF on CTM (RMSE adaptive / fixed / myopic):**
  - Innovation cost: 5.630 / 6.013 / 5.778 (about −6%); ANEES 14.4 vs 18.4.
  - NIS cost: 6.359 / 6.537 / 6.646.
  - **Log-max NIS cost: 6.866 / 6.462 / 6.771, i.e. the adaptive policy is worst.**
  - ANEES stays 7–14 against an expected 4, so the filter is still overconfident.
  - For the UKF, a single fixed value matched the adaptive accuracy (but that value is not known in advance). — [arXiv 2603.19910](https://arxiv.org/html/2603.19910)
- **Chen, Ahmed, Julier & Heckman**, BO auto-tuning of EKF process noise with NEES (needs ground truth) or NIS (measurements only) objectives and a Student-t process surrogate. The earlier version is "Weak in the NEES?", FUSION 2018 [PR]. — [arXiv 1807.08855](https://arxiv.org/pdf/1807.08855); extended version [arXiv 1912.08601](https://ar5iv.labs.arxiv.org/html/1912.08601) [preprint]
- **Chen et al. budget and failures (1912.08601):**
  - Budget: about 60 / 100 / 130 BO evaluations for 1-D / 2-D / 3-D tuning, each using 200 Monte Carlo runs.
  - **In 3-D tuning one parameter ran to its upper bound, "far away from the optimal"**. The authors attribute this to flat objective dimensions.
  - Results are sensitive to the chosen bounds.
  - No table compares against hand tuning. — [arXiv 1912.08601](https://ar5iv.labs.arxiv.org/html/1912.08601)
- **RL-compensated EKF for attitude** (arXiv 2107.11777) [snippet, preprint]: RL learns a gain correction.
  - Yaw RMSE was **worse** than the plain EKF: 0.241 vs 0.186 rad.
  - Pitch improved: 0.020 vs 0.175.
  - Roll was about equal: 0.038 vs 0.041. — [arXiv 2107.11777](https://arxiv.org/pdf/2107.11777)
- **RL-AKF for ground vehicles** [snippet; venue and date unverified]: RL estimates the process noise. Reported 3-D velocity RMSE was −56% and −50% vs two deep-learning baselines; it also compared against Nelder–Mead tuning. — [ResearchGate](https://www.researchgate.net/publication/341721054_RL-AKF_An_Adaptive_Kalman_Filter_Navigation_Algorithm_Based_on_Reinforcement_Learning_for_Ground_Vehicles)
- **Non-RL comparison point** [snippet, preprint]: a neural (non-RL) estimator of invariant-EKF process noise reports more than 17.1% position RMSE improvement vs an adaptive EKF on an underwater dataset. It also cautions that adaptive covariance tuning can hurt consistency. — [arXiv 2603.26709](https://arxiv.org/pdf/2603.26709)

### Inferences
- For our EnKF, the tunable knobs are few: inflation, observation-noise scale, gate thresholds. Per-step adaptivity has shown only about 6% RMSE gains even in favourable toy settings. That points to **offline black-box tuning (BO or CMA-ES) of a handful of constants against hidden error on VR-Folding ground truth**, then online calibration (which we already do with ACI/scale), rather than an online RL policy.
- The measurement-only costs (NIS) are attractive for real RGBench, where hidden ground truth is missing. But our main problem, hidden-state error, is invisible to NIS, because buried directions get less than 1% of the information. So NIS tuning cannot target it. Use NEES or hidden error in simulation.

### Gaps
- I found no paper that compares RL tuning, BO tuning and expert hand tuning on the same filter with numbers.
- KalmanNet and other differentiable learned-gain filters (supervised alternatives) were not fetched in this pass.
- I found no RL-tuned EnKF (ensemble filter) papers apart from the DA papers below.

---

## Q4. RL in data assimilation and weather

### Takeaway
The evidence is thin and toy-scale. RL-as-assimilation has been shown on Lorenz-63 (and Lorenz-96 per a snippet) with claims of "favourable" vs the EnKF. I found no operational-scale gains and no RL observation-targeting paper.

### Cited Findings
- **Hammoud, Raboudi, Titi, Knio & Hoteit:**
  - Method: an RL agent applies state corrections with a stochastic policy (Monte-Carlo assimilation by sampling the policy). Reward = −RMSE between observations and forecasts.
  - Result: Lorenz-63 only in the arXiv abstract, which says it "performs favorably" vs the EnKF with **no numbers in the abstract**.
  - Status: arXiv preprint (Jan 2024); a JAMES 2024 version is listed (unverified). — [arXiv 2401.00916](https://arxiv.org/abs/2401.00916); [JAMES PDF](https://mhammoud115.github.io/uploads/papers/Hammoud_JAMES_2024.pdf)
- "Reinforcement learning based data assimilation for unknown state model" (2025) [preprint]: frames learning the surrogate transition as policy learning combined with ensemble filtering. Not read. — [arXiv 2511.02286](https://arxiv.org/html/2511.02286v1)
- Align-DA [preprint]: RL-style preference alignment of score-based atmospheric DA, replacing manual tuning. Numbers not read. — [arXiv 2505.22008](https://arxiv.org/pdf/2505.22008)

### Inferences
- Nothing here suggests RL beats a well-tuned EnKF at scale. Our EnKF + learned dynamics is already the standard DA design. RL-in-DA offers no transferable gain for us now.

### Gaps
- The Hammoud full-text RMSE tables were not read.
- RL observation-targeting work (where or when to observe) was not found by one search. Adaptive-observation literature is mostly adjoint or ensemble-sensitivity based (not verified in this pass).

---

## Q5. Learning to defer and selective prediction (when to trust a model vs ask for more information)

### Takeaway
Learning to defer has a mature *supervised* theory: consistent surrogate losses that reduce deferral to cost-sensitive classification. It is not RL. It maps onto "accept the tracker observation vs fall back to the model prior" when ground-truth labels exist.

### Cited Findings
- Mozannar & Sontag (ICML 2020) [PR]: reduce learning to defer to cost-sensitive learning, with a consistent surrogate that generalises cross-entropy.
  - Selective classification constrains the rejection *rate*, whereas deferral puts a *cost* on rejecting. — [arXiv 2006.01862](https://arxiv.org/pdf/2006.01862)
- Follow-ups:
  - Verma & Nalisnick (2022): a one-vs-all consistent surrogate, said to give better-calibrated deferral. — [arXiv 2202.03673](https://arxiv.org/pdf/2202.03673v2.pdf)
  - Mao, Mohri & Zhong (NeurIPS 2024) [PR]: realizable-H-consistent and Bayes-consistent surrogates. Existing guarantees hold only for classification-error-based costs. — [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/86a11cc08e221cfef301dabc735bbe92-Paper-Conference.pdf)

### Inferences
- Our gate is a deferral problem with a known cost structure: accepting a wrong re-identification adds error, rejecting a good one loses information. Training it as **cost-sensitive supervised classification** (with the cost taken from the hidden-error increase in simulation) is the principled, low-variance option. RL adds nothing unless the cost cannot be computed per observation. Even then, NG-RANSAC-style REINFORCE through the filter can fine-tune it afterwards.
- The deferral guarantees assume classification-error costs. Our cost is regression error propagated through the EnKF, so the theory does not cover it directly.

### Gaps
- I found no learning-to-defer application to tracking or state estimation. I did not search specifically for one.

---

## Overall answer to the key questions (summary for the writer)
- **Best-supported way to train our sceptical gate:**
  1. Supervised or cost-sensitive classification on simulation ground-truth labels.
  2. Optionally, REINFORCE fine-tuning through the filter on hidden error (the NG-RANSAC precedent: supervised initialisation, then expected-task-loss policy gradient with a mean-loss baseline). Differentiable backprop (ViTrust) is an alternative where the pipeline is differentiable.
  3. Black-box tuning (BO) for the 2–5 existing thresholds, as the cheap first step.
- **Pure RL from scratch has no precedent of success here.** DSAC needed componentwise initialisation, and self-supervised NG-RANSAC trails the supervised version.
- **Size of gains reported by comparable systems:**
  - DSAC +2.2 points (61.0 -> 62.5% on 7-Scenes).
  - NG-RANSAC: "comfortable margin" without the ratio test, but **loses to RANSAC + Lowe's ratio** when that ratio filter is used.
  - ViTrust: −5.6% CD and −6.4% track vs PhysTwin; −4.2% CD vs using tracker confidence as the weight (preprint).
  - Adaptive-filter RL: about −6% RMSE in the best case, worse in another case (preprint).
  - Tracker pseudo-labelling: +1 to +5 points on tracker metrics, with no gain on occluded points.
- **Relevance to our residual:** the gate already recovers 13–28 points of the tracker penalty (+20% -> +7%, +44% -> +16%). These precedents suggest a learned gate would claw back only a fraction of the remaining +7% / +16%. Most of that residual is likely re-identification failure *after* occlusion. Neither gating nor pseudo-label fine-tuning has demonstrated a fix for that (CoTracker3 δocc 41.0 -> 40.1).
