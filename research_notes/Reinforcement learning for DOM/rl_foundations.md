# RL foundations for a partially observed, contact-rich deformable-object problem (2020 – Dec 2026)

Scope: model-based RL, RL under partial observability, offline RL, RL fine-tuning of supervised models, and the theory of when RL beats supervised, backprop or black-box optimisation. The bottom line throughout is what each family could do for THIS system (EnKF + supervised ParticleFormer + PBD referee + tracker gate, no robot, fixed recordings).

Verification legend. **[V]** = numbers read from the primary source's full text in this session (section/table given). **[A]** = abstract page read this session. **[K]** = standard, widely reproduced result stated from prior knowledge. The URL is the canonical primary source, but the text was NOT re-fetched this session, so check it before quoting a number. PR = peer-reviewed, PP = preprint.

---

## Q1. Model-based RL with learned world models: sample efficiency, handling of model error, results on deformables

### Takeaway
Model-based RL cuts environment samples sharply on rigid-body control benchmarks. The tools for model error are ensembles (PETS), short branched rollouts (MBPO), latent consistency with value bootstrapping (TD-MPC/TD-MPC2) and robust losses and fixed hyperparameters (DreamerV3). On deformables, the strongest systems (RoboCraft/RoboCook/AdaptiGraph) use a learned particle-GNN dynamics model with **planning / self-supervised policies, not RL**. In the one head-to-head found, a model-based SAC on the same GNN model was the worst method. This project already has the "learned particle dynamics" half. The open question is how to improve that model, not how to put RL on top of it.

### Cited findings
- **PETS** (Chua et al., NeurIPS 2018, PR): probabilistic ensemble of NN dynamics, with trajectory sampling through the ensemble inside a CEM-MPC planner. Two kinds of uncertainty are separated: aleatoric (each member outputs a Gaussian) and epistemic (spread across members). The paper reports reaching model-free asymptotic performance with about 8x fewer samples than SAC and 125x fewer than PPO on half-cheetah [K] — [arXiv 1805.12114](https://arxiv.org/abs/1805.12114). (Pre-2020, included as the root of ensemble-based model error handling. It is structurally the same idea as a 48-member EnKF forecast ensemble.)
- **MBPO** (Janner et al., NeurIPS 2019, PR): generates short k-step model rollouts *branched from real states* and trains SAC on them. Its bound says return under the model differs from true return by terms that grow with model error and rollout length, so short rollouts limit compounding error [K] — [arXiv 1906.08253](https://arxiv.org/abs/1906.08253).
- **Dreamer v1 (ICLR 2020) / v2 (ICLR 2021) / v3** (PR; v3 appeared in Nature 2025): an RSSM latent world model (deterministic GRU state plus stochastic latent, a learned *recurrent belief*). The actor-critic is trained purely in imagination. DreamerV3 adds symlog predictions, KL balancing with free bits, and return normalisation, and uses one fixed hyperparameter set across 150+ tasks, including collecting diamonds in Minecraft from scratch [K] — [arXiv 2301.04104](https://arxiv.org/abs/2301.04104). The world-model loss is
  L = E[ −ln p(x_t|z_t,h_t) − ln p(r_t|·) − ln p(c_t|·) + β_dyn·max(1, KL[sg(q(z_t|h_t,x_t)) ‖ p(z_t|h_t)]) + β_rep·max(1, KL[q ‖ sg(p)]) ] [K].
- **TD-MPC2** (Hansen et al., ICLR 2024, PR): decoder-free ("implicit") latent world model with local trajectory optimisation (MPPI) in latent space plus a learned terminal Q. It covers 104 online RL tasks in 4 domains with one hyperparameter set, and a single 317M-parameter agent covers 80 tasks [A] — [arXiv 2310.16828](https://arxiv.org/abs/2310.16828). Model error is handled by training the latent dynamics with a multi-step *latent consistency* loss, not pixel reconstruction, and by bootstrapping the planning horizon with Q [K] (not stated on the abstract page).
- **RoboCook** (Shi et al., arXiv 2306.14447, CoRL 2023 [K]): a GNN over particles (300 dough surface points plus tool points) predicts rigid and non-rigid motion. It is trained with 0.5·Chamfer + 0.5·EMD on a 2-step horizon and rolled out 15 steps, from about 20 min of real data per tool (60–90 episodes per tool) [V, §4/appendix via HTML]. Its policy is a PointNet++ network trained *self-supervised* on 38,400 synthetic model rollouts (128 random actions × 300 initial states), not with RL [V]. **Table 1 (letter cookies) [V]:**

  | Method | CD ↓ | EMD ↓ | Human eval ↑ | Planning time (s) |
  |---|---|---|---|---|
  | RoboCook | 0.0062 | 0.0042 | 0.90 | 9.3 ± 1.5 |
  | RoboCraft | 0.0066 | 0.0044 | 0.54 | 613.7 |
  | CEM+GNN | 0.0066 | 0.0045 | 0.52 | 756.0 |
  | CEM+MPM | 0.0070 | 0.0046 | 0.48 | 1486.7 |
  | **RL+GNN (model-based SAC on the GNN)** | **0.0077** | **0.0064** | **0.17** | **1867.9** |

  — [RoboCook HTML](https://arxiv.org/html/2306.14447v2). **This is negative evidence for RL on top of a learned particle model:** the RL variant was worst on every metric and slowest. Stated limitations include "RoboCook requires additional topology estimation to apply to cables and cloths" and dependence on human-defined subgoals and action spaces [V].
- **AdaptiGraph** (Zhang et al., arXiv 2407.07889; RSS 2024 [K]): a graph-based particle dynamics model *conditioned on physical properties* (stiffness, granular size, centre of pressure) across rope, granular media, rigid boxes and cloth. Properties of a new object are adapted few-shot by *optimising the property input* against observed motion. The abstract reports better prediction accuracy and task performance than non-conditioned and non-adaptive models but gives no numbers [A] — [arXiv 2407.07889](https://arxiv.org/abs/2407.07889). The abstract does not describe an RL component [A].
- **RoboCraft** (Shi et al., RSS 2022, PR): particles plus GNN dynamics plus MPC for elasto-plastic dough [K] — [arXiv 2205.02909](https://arxiv.org/abs/2205.02909).
- **VCD** (Lin et al., CoRL 2021, PR): a particle/mesh GNN dynamics model learned in simulation for cloth smoothing, used with a planner. It is reported to outperform model-free image RL and latent-model (PlaNet-style) baselines [K, no numbers quoted] — [arXiv 2105.10389](https://arxiv.org/abs/2105.10389).
- **SoftGym** (Lin et al., CoRL 2020, PR): a benchmark for cloth, rope and fluid manipulation. Image-based model-free RL and PlaNet do poorly on the harder cloth-folding tasks compared with reduced-state RL and with planning that has access to the true dynamics [K] — [arXiv 2011.07215](https://arxiv.org/abs/2011.07215).
- From the project brief (earlier verified notes): GarmentLab (NeurIPS 2024) PPO scores 14.8 on true state and 6.7 on point clouds, against about 60 for correspondence methods — [00_brief.md](./00_brief.md).

### Inferences
- In this project, the ensemble filter's forecast step is already the PETS mechanism: ensemble disagreement serves as epistemic model error, and observations correct state drift. MBRL papers add a *planner or policy using the model*, which needs controllable actions. VR-Folding's actions are fixed human recordings, so world-model RL does not apply to the estimation problem. It applies only to the interactive PBD square-cloth simulator.
- MBRL's model-error ideas do transfer to training the supervised ParticleFormer: short branched rollouts, multi-step latent or rollout consistency losses (TD-MPC2, and RoboCook's train-2/predict-15), and property conditioning with test-time optimisation (AdaptiGraph). AdaptiGraph-style test-time optimisation of a few physical latent parameters is a direct, non-RL fit to "the model does not transfer to non-T-shirt garments". That optimisation could even run *inside* the EnKF by augmenting the state with property parameters.
- RoboCook's RL+GNN result (human-eval 0.17 vs 0.90) is the most direct deformable evidence: once a learned particle model exists, sampling-based or self-supervised planning beat RL on the same model.

### Gaps
- No published Dreamer, TD-MPC2 or MBPO result on garment *state estimation* or cloth folding with numbers was found in this session. GarmentLab is the closest RL-on-garment number.
- The AdaptiGraph numeric results (tables) and the venue were not read from full text this session.
- No study was found that uses MBRL to *improve the dynamics model's estimation accuracy* (as opposed to control return).

---

## Q2. RL under partial observability: belief states, recurrent policies, asymmetric actor-critic, teacher–student. Can the ensemble itself be the RL state?

### Takeaway
There are three practical patterns. (a) Learn a recurrent belief end-to-end (Dreamer RSSM, recurrent PPO). (b) Feed an explicit belief, e.g. a particle set, to the policy (DVRL, PF-RNN). (c) Train with privileged state and deploy on observations (asymmetric actor-critic; teacher–student as in "learning by cheating" and quadruped locomotion). Pattern (c) works when the hidden state is *inferable* from the observation history. Theory and experiments show it fails or biases when it is not, which matches this project's 98%-unobservable buried cloth. An explicit ensemble is a valid, unusually rich belief-state input (it is a sufficient statistic only approximately). Summary features such as mean, spread and innovation statistics are the practical encoding.

### Cited findings
- **Asymmetric actor-critic** (Pinto et al., RSS 2018, PR): the critic receives full simulator state and the actor receives images. The method trains vision policies in simulation that transfer to a real robot [K] — [arXiv 1710.06542](https://arxiv.org/abs/1710.06542).
- **Bias of asymmetric critics** (Baisero & Amato, AAMAS 2022, PR): a state-only critic V(s) is in general biased for a history-based policy. They propose a history-state critic V(h,s) that is unbiased [K] — [arXiv 2105.11674](https://arxiv.org/abs/2105.11674).
- **Learning by cheating** (Chen et al., CoRL 2019, PR): a privileged agent with ground-truth layout is trained first, then a vision student is trained with dense on-policy supervision from it [K] — [arXiv 1912.12294](https://arxiv.org/abs/1912.12294).
- **Teacher–student legged locomotion** (Lee et al., Science Robotics 2020, PR): an RL teacher with privileged terrain and contact information, then a proprioceptive student with a temporal-convolution history encoder distilled from it [K] — [arXiv 2010.11251](https://arxiv.org/abs/2010.11251). Related: RMA (Kumar et al., RSS 2021) regresses the privileged extrinsics latent from history [K] — [arXiv 2107.04034](https://arxiv.org/abs/2107.04034).
- **Negative evidence: imitation gap.** Warrington et al. (ICML 2021, PR), "Robust Asymmetric Learning in POMDPs": imitating a fully observing expert can give arbitrarily poor partially observed policies when the expert's actions depend on information the student cannot infer. They propose A2D, which adapts the expert to the student [K] — [arXiv 2012.15566](https://arxiv.org/abs/2012.15566). Walsman et al., "Impossibly Good Experts and How to Follow Them" (ICLR 2023, PR), make the same point [K] — [OpenReview](https://openreview.net/forum?id=sciA_xgYofB).
- **Explicit belief as RL input:** DVRL (Igl et al., ICML 2018, PR) puts a learned particle-filter belief (set of weighted particles) into the policy and outperforms RNN-only agents on flickering Atari [K] — [arXiv 1806.02426](https://arxiv.org/abs/1806.02426). PF-RNN (Ma et al., AAAI 2020, PR) uses particle-filter-style latent beliefs inside RNNs [K] — [arXiv 1905.12885](https://arxiv.org/abs/1905.12885).
- **Recurrent belief** in Dreamer: the RSSM state (h_t, z_t) is a learned filter, p(z_t|h_t) is the prior/predict step and q(z_t|h_t,x_t) the posterior/update step [K] — [arXiv 2301.04104](https://arxiv.org/abs/2301.04104).
- Project measurement: 98% of hidden directions get < 1% of the information of a direct observation — [00_brief.md](./00_brief.md).

### Inferences
- **Can the ensemble be the RL state? Yes, in principle.** A 48 × 225 × 3 ensemble is an empirical belief b_t ≈ p(x_t | o_{1:t}). A policy π(a | b_t) is a belief-MDP policy, which is the formally correct object for a POMDP (Bellman over beliefs: V(b) = max_a [ r(b,a) + γ E_{o'} V(τ(b,a,o')) ]). Practically, the encoding should be permutation-invariant over members: mean plus per-point covariance or spread, or a DeepSets/PointNet over members. Belief-dependent rewards, such as reduction in the ensemble's trace covariance or entropy, make "reveal action" scheduling a natural RL / active-perception problem. This is the most RL-native use of the existing filter, but it needs actions, so the PBD simulator (or a robot) is the only venue. VR-Folding has fixed actions.
- **Teacher–student is the most attractive recipe for the *estimator* itself** and needs no RL: the privileged teacher is the simulator ground truth, which VR-Folding already provides, and the "student" is the filter, already supervised. The imitation-gap papers warn that for buried cloth (non-inferable) a student trained to match truth learns the *conditional mean*, which is exactly the "random scatter of ~14% of distance carried" floor. No training method removes that floor. Only information (reveal actions) can.
- Asymmetric critics (V(h,s)) would be the right tool if one trains a decision policy (e.g. gate accept/reject or when to reveal) with RL in simulation using ground-truth error as reward.

### Gaps
- No paper was found that feeds an *EnKF ensemble* (as opposed to a learned particle filter) to an RL policy for deformable manipulation.
- No numbers re-verified this session for DVRL, Lee et al. or Pinto 2018. The [K] claims are qualitative only, deliberately.

---

## Q3. Offline RL: when it beats behaviour cloning, and what data it needs

### Takeaway
Offline RL (CQL, IQL, AWAC) beats BC mainly when the data are **suboptimal or noisy but cover the space**, rewards are sparse with long horizons, there are few "critical states", or the deployment initial-state distribution shifts. With clean expert data, naive offline RL ties or loses to BC, and only careful offline tuning flips it. On human demonstration data in robomimic, BC-RNN was the strongest method. Return-conditioned methods (Decision Transformer) are not better than filtered BC in general. For this project there is no reward-labelled, action-varied dataset of *estimation decisions*, so offline RL applies only to off-policy evaluation and learning of gating or reveal decisions from logged filter runs.

### Cited findings
- **Kumar et al., "When Should We Prefer Offline RL Over Behavioral Cloning?"** (ICLR 2022, PR) [V]:
  - Theorem 4.1: BC suboptimality is Õ(H) (not Õ(H²)) under bounded-trajectory-value Condition 3.2. With expert data (C* ∈ [1, 1+Õ(1/N)]) it scales as Õ(|S|H/N) (§4.2). Theorem 4.3 gives an information-theoretic lower bound that BC matches for C* = 1.
  - Corollary 4.1 / Condition 4.1: if critical-state occupancy is p_c = 1/H, then policy-constraint offline RL is at least as good as BC. "Practical Observation 4.2": offline RL can be preferred even with expert data "when either the initial state distribution changes during deployment, or when the environment has a few 'critical' states."
  - Table 1 (expert data, 3 seeds), BC / naive CQL / tuned CQL: AntMaze-medium 53.2 / 20.8 / 55.9%; AntMaze-large 4.83 / 0.0 / 0.0%; manipulation pick-place-open-grasp 14.5 / 12.3 / 23.5%; close-open-grasp 17.4 / 20.0 / 49.7%; Adroit door-human 86.3 / 70.3 / 79.1% (BC wins); relocate 0/0/0. The text says naive CQL "performs comparable or worse than BC" with expert data.
  - Table 2 (CQL on *noisy-expert* data vs BC on equal *expert* data): pick-place-open-grasp 85.7% vs 14.5%; close-open-grasp 90.3% vs 17.4%; open-grasp 92.4% vs 33.2%.
  — [arXiv 2204.05618](https://arxiv.org/abs/2204.05618)
- **CQL** (Kumar et al., NeurIPS 2020, PR): adds a regulariser α·(E_{s~D, a~μ}[Q(s,a)] − E_{(s,a)~D}[Q(s,a)]) to push down Q on out-of-distribution actions [K] — [arXiv 2006.04779](https://arxiv.org/abs/2006.04779). **IQL** (Kostrikov et al., ICLR 2022, PR): an expectile regression V(s) ← expectile_τ of Q(s,a) over dataset actions, never querying unseen actions, then advantage-weighted extraction π ∝ exp(β·A) [K] — [arXiv 2110.06169](https://arxiv.org/abs/2110.06169). **AWAC** (Nair et al., arXiv 2006.09359, PP): π_{k+1} = argmax E[log π(a|s)·exp(A(s,a)/λ)] [K] — [arXiv 2006.09359](https://arxiv.org/abs/2006.09359).
- **Negative: robomimic** (Mandlekar et al., CoRL 2021, PR): on human-collected demonstration datasets, BC-RNN outperformed offline RL algorithms (BCQ, CQL, IRIS), and offline RL struggled especially on human data [K] — [arXiv 2108.03298](https://arxiv.org/abs/2108.03298).
- **Negative: return-conditioned SL.** Emmons et al., "RvS" (ICLR 2022, PR): simple conditioned MLPs match or beat Decision Transformer, and capacity and regularisation matter more than the transformer [K] — [arXiv 2112.10751](https://arxiv.org/abs/2112.10751). Brandfonbrener et al. (NeurIPS 2022, PR): return-conditioned supervised learning needs near-deterministic dynamics and good return coverage and cannot stitch [K] — [arXiv 2206.01079](https://arxiv.org/abs/2206.01079). Decision Transformer itself: Chen et al., NeurIPS 2021, PR — [arXiv 2106.01345](https://arxiv.org/abs/2106.01345).
- **Advantage-conditioned policy improvement (RECAP / π*0.6)** (Physical Intelligence, 2025, PP): a value function trained on mixed autonomous, intervention and demo data. The VLA is conditioned on a binarised advantage indicator, and at inference it is conditioned on "good". The brief records laundry success of about 76% rising to about 96% (read from a figure) — [00_brief.md](./00_brief.md). This is the 2025 industrial version of the AWR/advantage-weighting family.
- **Diffusion policies with RL fine-tuning: DPPO** (Ren et al., arXiv 2409.00588, PP on arXiv; ICLR 2025 [K]) [V, HTML]: PPO through the denoising chain, fine-tuning the last 10 of 20 denoising steps (state) or 5 DDIM steps (pixel). Pretraining used 300/100 demos (Robomimic state/pixel) and 50 (Furniture-Bench). Robomimic Transport goes above 90% (state) and above 50% (pixel). The pixel Gaussian baseline stays at 0%. Zero-shot sim-to-real One-leg assembly: **DPPO 80% (16/20)**, against Gaussian PPO at 88% in sim but **0% on hardware**. Negative results: on HalfCheetah, demo-augmented off-policy methods (RLPD, IBRL, Cal-QL) are "significantly more sample-efficient". DPPO can be up to 2× slower in wall-clock, and on Franka-Kitchen partial/mixed data it does not reach near-perfect — [arXiv 2409.00588 HTML](https://arxiv.org/html/2409.00588v3).

### Inferences
- Offline RL's advantage comes from *suboptimal data with reward labels and action diversity*. This project's estimation side has no actions to choose in VR-Folding, so there is nothing for offline RL to stitch. The one fit is **logged filter decisions**: for each observation, was it gated in or out, and what was the downstream hidden error? That is a contextual-bandit / offline-RL problem with counterfactual gaps, because only one branch is logged. Since the filter can be *re-run* on recordings with any gate decision, the data are effectively simulable. Then off-policy correction is unnecessary and direct search or supervised labelling of "was accepting this observation helpful?" is simpler.
- The "critical states" condition (Kumar et al.) maps onto the *few frames where a re-identification error is accepted*. If those dominate error, value-based weighting may beat imitating a fixed gate. That is still an inference, not tested anywhere.

### Gaps
- No offline-RL result on deformable *estimation* was found. The robomimic [K] claims were not re-read this session.
- The exact RECAP numbers come only from the brief (figure-read), not re-verified here.

---

## Q4. RL fine-tuning of supervised models with a downstream reward (vision, diffusion, preference methods)

### Takeaway
The cleanest evidence (Pinto et al. 2023) shows large gains when (i) the model *samples* structured outputs (sequences), (ii) the target metric is non-decomposable or mismatched with MLE (mAP, PQ, CIDEr), and (iii) the starting point is a well-trained MLE model with a tiny learning rate. Gains come from shifting probability mass toward high-reward samples already in the MLE distribution. Where a dense differentiable per-example loss already equals the task metric, as for regression of point positions, there is little for REINFORCE to add, and backprop is strictly better.

### Cited findings
- **Pinto, Kolesnikov, Shi, Beyer, Zhai, "Tuning computer vision models with task rewards"** (arXiv 2302.08242, PP on arXiv; ICML 2023 [K]) [V, full text]:
  - Method: MLE pretrain, then REINFORCE with a sample baseline: y_sample ~ π_θ(·|x), r = R(x, y_sample) − R(x, y_baseline), ∇ ≈ r·∇_θ log π_θ(y_sample|x) (§3 pseudocode). For captioning the baseline is the mean of 7 samples (Table 7). Learning rates are about 1e-6 (detection/panoptic) and 3e-7 (colorisation).
  - **Detection (COCO, ViT-B, Table 2):** mAP 39.2 → 54.3; AR@100 54.4 → 67.2 (mAP reward) and 54.4 → 68.4 (recall reward, 100k steps). For comparison, Pix2seq ViT-B scores 47.1. Note an internal inconsistency: the text says the MLE model "achieves ... 40.2 mAP", and §5.2 says mAP went 40.2 → 52.3 in the first 20k steps, 52.7 at 40k and 53.2 at 60k, while Table 2 says 39.2.
  - **Panoptic (COCO, UViM ViT-L, Table 1):** PQ 43.1 → 46.1 (30k steps, batch 128). The reward is the sum of matched IoUs − 0.3·|FP|.
  - **Colorisation:** "colorfulness" score 0.41 → 1.79 (Fig. 1, 1k steps).
  - **Captioning (COCO Karpathy, Table 3):** CIDEr 120.0 → 134.5 (ViT-B), 121.7 → 138.7 (ViT-L).
  - Analysis (§5.1, Fig. 5): over 50% of tuned-model samples have reward > 125, against under 5% for MLE. The MLE model *contains* high-reward outputs in large pools, but likelihood cannot identify them even at N = 10,000.
  - Limitation (§6): "no guarantee that a given reward function will result in improvements in the intended usage", i.e. reward hacking.
  — [arXiv 2302.08242](https://arxiv.org/abs/2302.08242)
- **SCST** (Rennie et al., CVPR 2017, PR): self-critical REINFORCE with a greedy-decode baseline for CIDEr, the template for the above [K] — [arXiv 1612.00563](https://arxiv.org/abs/1612.00563).
- **RL fine-tuning of diffusion models: DDPO** (Black et al., ICLR 2024, PR) treats denoising as a multi-step MDP and applies policy gradients to rewards such as aesthetics and compressibility. The paper reports reward over-optimisation and hacking [K] — [arXiv 2305.13301](https://arxiv.org/abs/2305.13301). **DPPO** for diffusion *policies*: see Q3.
- **Preference methods: DPO** (Rafailov et al., NeurIPS 2023, PR): L = −E log σ(β log[π_θ(y_w|x)/π_ref(y_w|x)] − β log[π_θ(y_l|x)/π_ref(y_l|x)]), the RLHF KL-regularised optimum without a reward model or sampling [K] — [arXiv 2305.18290](https://arxiv.org/abs/2305.18290). **Diffusion-DPO** (Wallace et al., CVPR 2024, PR) adapts it to diffusion likelihood bounds [K] — [arXiv 2311.12908](https://arxiv.org/abs/2311.12908).

### Inferences
- **For the supervised ParticleFormer:** it is trained by regression on ground-truth particle positions. That loss is dense, differentiable and already very close to the downstream metric. Pinto-style RL gains came from *metric mismatch on sampled discrete outputs*. The analogous mismatch here is real but specific: the model is trained one-step or few-step open-loop, yet used inside an EnKF where what matters is (a) *closed-loop* error after filtering and (b) *calibration of the ensemble spread*. Both are differentiable or nearly so if the filter's analysis step is written in torch. The EnKF update is linear-algebra, and the gate is the only hard non-differentiability. So **backprop-through-filter (differentiable-filter training, see Q5) dominates REINFORCE** for the model weights. RL becomes relevant only if one keeps hard gates or wants an *ensemble-level* reward such as CRPS or coverage, and even CRPS has a closed-form, differentiable ensemble estimator.
- **For the tracker (TAPNext++):** a task reward like "downstream hidden error after filtering" is non-decomposable over points and runs through a gated filter. That is the Pinto-like case. But the tracker outputs are continuous coordinates, not sampled sequences, so REINFORCE needs an injected stochastic policy (Gaussian on outputs) and its variance grows with output dimension (Q5). A more efficient route is to fine-tune the tracker's *visibility / confidence head* (a discrete per-point decision, the closest analogue of Pinto's sampled tokens) with a reward from the filter's downstream error, or simply with supervised labels of "re-ID correct?" from VR-Folding truth. Supervised labels exist here, so supervised training should be tried first.
- DPO-style preference learning has no natural use: ground-truth geometry exists, so preferences add nothing over direct labels.

### Gaps
- No paper was found applying task-reward RL fine-tuning to a **point tracker** or a **learned dynamics model** with a downstream filtering reward.
- The ICML 2023 venue for Pinto et al. is [K], not verified on the arXiv page.

---

## Q5. Theory: policy gradient vs supervised learning; long-horizon credit assignment; RL vs backprop vs black-box (CMA-ES, BO) for a non-differentiable, gated pipeline

### Takeaway
When labels exist, supervised gradients carry d-dimensional per-sample information with no reward-noise variance. REINFORCE carries a scalar, and its variance scales with horizon × action dimension (Suh et al. Lemma 3.10: ∝ Hn/σ²). With hard discontinuities such as gating, the pathwise gradient is *biased* (zero almost surely) and the score-function gradient is unbiased but noisy. Hence the hierarchy for this project: (1) backprop where the pipeline is smooth; (2) smooth or straight-through relaxations of the gate; (3) black-box (BO for fewer than about 20 hyperparameters, CMA-ES for tens to hundreds); (4) RL only for *sequential decisions with consequences*, such as reveal timing or a gate that affects future ensemble state.

### Cited findings
- **Suh, Simchowitz, Zhang, Tedrake, "Do Differentiable Simulators Give Better Policy Gradients?"** (ICML 2022, PR) [V, §2–4 via HTML]:
  - Definitions 2.3/2.4: the ZoBG (REINFORCE/score-function) is (1/σ²)·V₁·Σ_h D_θπᵀ w_h, and the FoBG is the pathwise ∇_θV₁.
  - Lemma 3.1/3.2: ZoBG is unbiased even with discontinuous costs or dynamics. FoBG is unbiased only with locally Lipschitz dynamics and C¹ costs. Example 3.3 (Heaviside): FoBG is zero almost surely, so it is biased, and it has *zero empirical variance*, which makes it falsely confident.
  - Definition 3.4 / Lemma 3.5 "empirical bias": nearly-discontinuous (stiff) systems give Var ≥ Δ₀²/β. Coulomb-friction example: variance ∝ 1/ν, blowing up as the slip tolerance ν → 0.
  - Lemma 3.10: Var[ZoBG] ≤ (B_V² B_π² / N)·(Hn/σ²), growing with horizon H × dimension n. Chaotic systems also inflate FoBG variance (Example 3.9).
  - §4 α-order estimator: ∇^[α] = α∇^[1] + (1−α)∇^[0]. α is chosen to minimise α²σ̂₁² + (1−α)²σ̂₀² subject to ε + αB ≤ γ. Closed form α∞ = σ̂₀²/(σ̂₁² + σ̂₀²), falling back to α = 0 (pure ZoBG) when the confidence bound is infeasible.
  — [arXiv 2202.00817 HTML](https://arxiv.org/html/2202.00817v2)
- **Kalman-filter tuning with Bayesian optimisation:** Chen, Ahmed, Julier, Heckman et al. treat Q/R noise tuning as black-box optimisation of a consistency cost (NEES/NIS), with BO handling local minima. A follow-up uses a Student-t process for robustness to noisy cost evaluations — [arXiv 1912.08601](https://arxiv.org/abs/1912.08601); earlier version [arXiv 1807.08855](https://arxiv.org/abs/1807.08855) (FUSION 2018 [K]). A later variant enforces chi-squared NEES distributions with BO — [arXiv 2306.07225](https://arxiv.org/abs/2306.07225).
- **RL for filter noise adaptation:** a 2026 preprint (arXiv 2603.19910, PP) learns adaptive noise-parameter policies for UKF / stochastic-integration filters and reports better estimate quality and consistency. I read only a search summary, so the numbers are unverified — [arXiv 2603.19910](https://arxiv.org/html/2603.19910v1). A search in this session found **no head-to-head RL-vs-BO benchmark for filter tuning**. One applied study (Bertipaglia et al., vehicle sideslip UKF) notes most such methods are tested only on simulation or toy data and uses two-stage BO — [TU Delft repository](https://repository.tudelft.nl/file/File_89079154-af95-4c15-87fc-55d154cc7232?preview=1).
- **Differentiable filters as the backprop alternative:** Backprop KF (Haarnoja et al., NeurIPS 2016, PR) trains the observation model end-to-end through a Kalman filter [K] — [arXiv 1605.07148](https://arxiv.org/abs/1605.07148). Differentiable particle filters (Jonschkowski et al., RSS 2018, PR) [K] — [arXiv 1805.11122](https://arxiv.org/abs/1805.11122). KalmanNet (Revach et al., IEEE TSP 2022, PR) learns the Kalman gain supervised end-to-end [K] — [arXiv 2107.10043](https://arxiv.org/abs/2107.10043).
- **Credit assignment:** Kumar et al. (ICLR 2022) show BC suboptimality Õ(H) under bounded returns (Theorem 4.1) [V]. Suh et al. show score-function variance ∝ H [V]. Both say longer horizons hurt reward-only learning, and dense per-step labels avoid it.

### Inferences
- **Variance argument, made concrete for this system.** One supervised step on the 225-point state gives 675 regression targets per frame. A REINFORCE estimate on the same frame gives one scalar times a score vector whose variance grows with the 675-D Gaussian exploration (n) and the number of frames until the error is measured (H). With labels available (VR-Folding truth), supervised or backprop-through-filter will be orders of magnitude more sample-efficient for the *ParticleFormer weights*. That is an inference from Lemma 3.10, not a measured ratio.
- **Filter hyperparameters** (gate threshold of 3 sd, the "in-front" test, inflation, observation noise, ensemble size): this is a low-dimensional (fewer than about 10) problem with an expensive, noisy, non-differentiable objective (hidden error on held-out recordings). That is the textbook BO setting, and the project can evaluate any setting by *re-running recordings*, so no exploration cost is involved. **BO or CMA-ES dominates RL here.** The NEES/NIS consistency cost in the BO-KF papers is directly reusable for the calibration goal.
- **Per-observation gating decisions** (accept, reject, or down-weight each tracker point): these are many decisions with delayed effects. The options in order of preference: (i) a soft gate (weight = σ(k·(d_threshold − Mahalanobis))) trained by backprop through a differentiable EnKF, using straight-through or the α-order estimator if keeping hard decisions; (ii) a supervised classifier using VR-Folding truth labels of whether the observation was a mis-identification; (iii) RL/bandit only if the reward is truly delayed and non-differentiable (e.g. via the PBD referee). Suh et al.'s Heaviside example says a hard gate makes pathwise gradients zero almost surely, so a hard gate needs either relaxation or a score-function term.
- **Where RL is justified:** sequential *control* of information acquisition, i.e. when to issue a reveal (lay-flat) action given the ensemble's spread. This is the only decision whose consequences unfold over time, cannot be labelled per step, and depends on actions. It needs the interactive PBD simulator. The belief state is the ensemble (Q2), and the reward is −hidden error − action cost.

### Gaps
- No quantitative RL-vs-BO-vs-CMA-ES comparison on filter tuning exists in the sources found.
- Suh et al.'s numeric experiments (beyond lemmas and examples) were not read. Only §2–4 of the HTML were covered.
- No measured sample-complexity ratio of REINFORCE vs supervised regression for particle dynamics. The orders-of-magnitude claim above is an inference.
