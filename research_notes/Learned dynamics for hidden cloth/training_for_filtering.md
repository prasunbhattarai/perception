# Training learned dynamics models for long rollouts and for use inside a state estimator

Context: ParticleFormer is used as the EnKF process model, blended 60/40 with PBD, and trained 20 epochs with one-step MSE on clean VR-Folding states. Inside the filter it gets noisy ensemble members, and hidden parts roll forward with no observations for 1 to 31+ frames.

Verification legend:
- **[FT]**: full text read in this session.
- **[ABS]**: abstract, metadata or search snippet only.
- **[PK]**: prior knowledge with the URL given. Not re-checked in this session, so verify before quoting numbers.

## Q1. Noise injection, pushforward, multi-step/unrolled losses, scheduled sampling, temporal bundling: measured effects on long-horizon error

### Takeaway
Input-noise injection (GNS random-walk noise) is the cheapest and most reliably helpful trick for particle simulators. Training on longer unrolls (multi-step loss on the model's own predictions) is the main competitor. The pushforward trick has mixed independent evidence: it helped in MP-PDE, gave no gain in PDE-Refiner, and did not converge in a GNS particle benchmark. No single trick fixes distribution shift from rare events such as collisions and contacts. Fold and layer events in folded cloth are exactly that kind of rare event.

### Cited Findings
- **GNS (Sanchez-Gonzalez et al., "Learning to Simulate Complex Physics with Graph Networks", ICML 2020).**
  - [ABS] The main drivers of long-term accuracy were the number of message-passing steps and corrupting training inputs with noise to reduce error accumulation. — [arXiv 2002.09405](https://arxiv.org/abs/2002.09405)
  - [PK] The noise is a random walk added to the input velocity history, with std around 3e-4 to 6.7e-4 in normalised units per dataset. The target acceleration is adjusted so that the model learns to correct the noise. Code: [github.com/deepmind/deepmind-research/tree/master/learning_to_simulate](https://github.com/deepmind/deepmind-research/tree/master/learning_to_simulate)
- **MeshGraphNets (Pfaff et al., ICLR 2021), which includes a cloth (FlagSimple) dataset.**
  - [ABS] Training noise magnitude was tuned starting from the one-step model error and scanned on a log scale. — [arXiv 2010.03409](https://arxiv.org/abs/2010.03409)
  - [ABS] Cloth is second-order, so the noise-correction target was a tunable blend of correcting position versus velocity (a gamma parameter). — [arXiv 2010.03409](https://arxiv.org/abs/2010.03409)
  - [PK] Code: [github.com/deepmind/deepmind-research/tree/master/meshgraphnets](https://github.com/deepmind/deepmind-research/tree/master/meshgraphnets)
- **Noise ablations in other mesh/graph simulators.**
  - [ABS] On DeformingBeam, a moderate noise level gave the lowest rollout error, while zero noise and high noise did worse. The best rollout setting was not the best one-step setting, so there is a trade-off. — [Search summary, ml4eng workshop paper](https://ml4eng.github.io/camera_readys/14.pdf)
  - [ABS] Both input-only and input+output noise "substantially improved" long-horizon stability when the scale was chosen well. — [Enhancing Graph U-Nets…, arXiv 2406.03789](https://arxiv.org/abs/2406.03789)
- **Pushforward trick and temporal bundling (Brandstetter, Worrall, Welling, "Message Passing Neural PDE Solvers", ICLR 2022).**
  - [FT] Pushforward unrolls 2 steps and backpropagates only through the last step. The perturbed input is the model's own prediction, not Gaussian noise. The authors report that not backpropagating through the first step was "faster and more stable". — [arXiv 2202.03376](https://arxiv.org/abs/2202.03376)
  - [FT] Temporal bundling predicts K future steps per call, cutting solver calls K-fold. — [arXiv 2202.03376](https://arxiv.org/abs/2202.03376)
  - [FT] Survival time with pushforward was "far higher" than with no pushforward, Gaussian-noise perturbation, or pushforward without gradient cutting. The results are only in a plot (Fig. 5) and there is no isolated numerical table. — [arXiv 2202.03376](https://arxiv.org/abs/2202.03376)
  - [PK] Code: [github.com/brandstetter-johannes/MP-Neural-PDE-Solvers](https://github.com/brandstetter-johannes/MP-Neural-PDE-Solvers)
- **Counter-evidence on pushforward (Lippe et al., "PDE-Refiner", NeurIPS 2023).**
  - [FT] Pushforward "does not improve performance in our setting". The argument is that it cannot learn low-amplitude components because gradients are not propagated through predicted inputs. — [arXiv 2308.05732](https://arxiv.org/abs/2308.05732)
  - [FT] Kuramoto-Sivashinsky results:
    - MSE U-Net baseline: high-correlation time about 75 s (94 steps).
    - PDE-Refiner: nearly 100 s, about 20% better than the best baseline with one refinement step.
    - Adding history inputs improved one-step error but made rollouts worse.
    - Invariance-based error correction and explicit error prediction gave no gain.
    - Source: [arXiv 2308.05732](https://arxiv.org/abs/2308.05732)
  - [FT] A diffusion-style noise schedule (exponentially decreasing noise, low minimum noise) gave more than 10 s improvement over MSE. A standard cosine schedule gave about the same as MSE. — [arXiv 2308.05732](https://arxiv.org/abs/2308.05732)
- **Independent stress test on particle GNS (Rochman Sharabi & Louppe, "Trick or treat? Evaluating stability strategies in graph network-based simulators", NeurIPS 2023 ML4PS workshop).**
  - [FT] The paper compares one-step MSE, random-walk input noise, a "preprocessing" loss (unroll M steps without gradients, then train on the next N steps), and pushforward. The datasets are WaterRamps (about 2k particles), WaterSmall and Flock (200 birds). — [paper PDF](https://orbi.uliege.be/bitstream/2268/309361/1/neurips23-camera-1.pdf)
  - [FT] Random walk was best qualitatively on WaterRamps, the dataset it was designed on. MSE per timestep was similar across tricks, although qualitative quality differed. — [paper PDF](https://orbi.uliege.be/bitstream/2268/309361/1/neurips23-camera-1.pdf)
  - [FT] **Pushforward "did not converge"** in their setup. — [paper PDF](https://orbi.uliege.be/bitstream/2268/309361/1/neurips23-camera-1.pdf)
  - [FT] All tricks failed on Flock. Error rose rapidly once rare collision events shifted the input distribution. The authors conclude the tricks "fail to address distribution shift and rare events". They also note that a Gaussian MSE output can push a particle into a wall, which is unphysical. — [paper PDF](https://orbi.uliege.be/bitstream/2268/309361/1/neurips23-camera-1.pdf)
  - [FT] Code: [github.com/OmerRochman/stability-strategies](https://github.com/OmerRochman/stability-strategies)
- [ABS] Another paper reports that applying pushforward on every iteration failed. It had to be ramped up during training (a curriculum). — [search summary of BubbleML, arXiv 2307.14623](https://arxiv.org/abs/2307.14623)
- [ABS] A later paper (snippet only) states that cheap strategies like pushforward "have been shown to be inferior to fully backpropagating through trajectories". — [search result, arXiv 2408.15753](https://arxiv.org/abs/2408.15753)
- [PK] **GraphCast** (Lam et al., Science 2023) used a rollout curriculum: one-step pretraining, then autoregressive fine-tuning with the number of unrolled steps increased from 2 to 12 (6 h steps, up to 3 days). This is the "training schedule which carefully increases N" cited in Trick-or-treat. — [arXiv 2212.12794](https://arxiv.org/abs/2212.12794)
- [ABS] A 2026 ICLR paper on graph neural simulators reports that message passing becomes unstable and loses information after a few steps, which makes direct long-horizon backprop training infeasible. — [search summary, arXiv 2511.08185](https://arxiv.org/abs/2511.08185)
- **Cloth/deformable multi-step training (PGRD, Patel, Zhang, Pokkali, Lazebnik, Li, arXiv 2607.13451, Jul 2026, preprint).**
  - [FT summary via alphaXiv] Trained with a 5-step self-fed rollout and evaluated over 37 steps.
  - [FT summary via alphaXiv] No one-step versus multi-step ablation is reported.
  - Source: [alphaXiv 2607.13451](https://www.alphaxiv.org/abs/2607.13451)

### Inferences
- The model is currently trained one-step on clean states. Moving to noise injection is the lowest-risk, highest-evidence change.
  - The noise std should be set from the actual one-step error, as in MeshGraphNets, and ideally from the actual EnKF ensemble spread.
  - Cloth is second-order, so both position and velocity correction targets should be considered.
- A short self-fed unroll (3 to 10 steps, with a curriculum like GraphCast's 2→12) directly targets the 31+ frame hidden regime.
  - Pushforward is a cheap first try.
  - Evidence that pushforward fails (PDE-Refiner, Trick-or-treat) means it should be compared against full backprop through about 5 steps, as PGRD and GraphCast do. It should not be assumed to work.
- "Wrong layer" errors are discrete, rare-event errors. Trick-or-treat suggests none of the generic stability tricks fix these.
  - Two directions look more promising: losses that penalise layer or penetration errors, and multimodal outputs (diffusion/refinement) instead of MSE.
  - MSE regresses to the mean between two layers, which is exactly a "between layers" failure.

### Gaps
- No cloth-specific numerical ablation of noise injection versus pushforward versus unrolled loss was found. The MeshGraphNets noise-ablation table was not retrieved.
- Scheduled sampling (Bengio 2015) and teacher-forcing variants for physics simulators: no measured physics-dynamics numbers were found in this session.
- Temporal bundling: no isolated ablation number was found. The MP-PDE table combines it with pushforward.

## Q2. Training on filter-like inputs: differentiable filters and ML + data assimilation

### Takeaway
Kloss et al. find three things:
- Training through the filter matters mostly for the noise models (Q/R), not for the process model itself.
- Training sequences of about 10 steps are much better than 1 or 2.
- Learning heteroscedastic process noise helps the likelihood a lot.

The ML + DA line (Brajard/Bocquet/Farchi) shows that a surrogate can be trained on EnKF analyses, which are complete but noisy states. This matches "train on filter-like inputs".

### Cited Findings
- **Kloss, Martius, Bohg, "How to train your differentiable filter", Autonomous Robots 45:561–578 (2021).** [FT] — [arXiv 2012.14313](https://arxiv.org/abs/2012.14313), [Springer](https://doi.org/10.1007/s10514-021-09990-9)
  - **Sequence length.** Training sequence length k was tested in {1, 2, 5, 10, 25, 50}, with steps × batch held constant. All filters benefited much more from longer sequences than prior work suggested. k=1 was "clearly too little", and returns diminished after about 10 steps.
    - NLL cut-off values at k=1: 47.4±3.9 (dUKF) and 79.0±2.7 (dPF-M).
    - Reason given: longer sequences "demonstrate error accumulation during filtering".
    - Without noisy initial states, k=1 or 2 got even worse. The filter learned an accurate process model, ignored observations, and errors accumulated at test time.
  - **Loss.** Training with NLL gave much better likelihoods. Training with MSE gave the best RMSE but made every filter overestimate process noise. The 50/50 mix did not beat either loss on its own objective. The authors recommend NLL, plus pretraining or a mixed loss if learning is hard.
  - **Heteroscedastic process noise, disc tracking (Table II), heteroscedastic ground truth:**

    | Filter | RMSE, constant Q | RMSE, heteroscedastic Q | NLL, constant Q | NLL, heteroscedastic Q |
    |---|---|---|---|---|
    | dEKF | 8.09 | 7.36 | 11.62 | 11.29 |
    | dPF-M | 8.48 | 8.23 | 15.23 | 14.73 |

    Heteroscedastic Q was harder to learn than heteroscedastic R, "as the input values for predicting the process noise are the noisy state estimates".
  - **Planar pushing (Table VII).** Going from hand-tuned constant noise to learned heteroscedastic R and Q:

    | Filter | Translation error, hand-tuned | Translation error, learned R+Q | NLL, hand-tuned | NLL, learned R+Q |
    |---|---|---|---|---|
    | dEKF | 6.22 mm | 4.38 mm | 265.17 | 26.48 |
    | dPF-M | 18.13 mm | 4.64 mm | 353.25 | 82.46 |

  - **KITTI.** Learning noise end-to-end greatly improved NLL with little RMSE change. Hand-tuned noise was heavily overconfident. Individually trained noise was better but still overconfident. The best setting was constant R with heteroscedastic Q.
  - **Process model.** A learned process model, pretrained then fine-tuned through the filter, matched or beat the analytical model on pushing: dUKF RMSE 13.7, versus LSTM 27.36.
    - The architecture predicts a residual Δ on the previous state, which is initialised near identity.
    - Conclusion: end-to-end training "provides no advantages over training the models individually" for the process and sensor models, but is "essential for optimizing the noise models".
- **Earlier differentiable filters** [ABS/PK]:
  - Backprop KF: Haarnoja et al., NeurIPS 2016 — [arXiv 1605.07148](https://arxiv.org/abs/1605.07148)
  - Differentiable Particle Filters: Jonschkowski, Rastogi, Brock, RSS 2018 — [arXiv 1805.11122](https://arxiv.org/abs/1805.11122)
  - PF-nets: Karkus et al., CoRL 2018 — [arXiv 1805.08975](https://arxiv.org/abs/1805.08975)
  - [FT, as reviewed by Kloss] An end-to-end trained variant beat separate training, "presumably because it learns to overestimate the process noise". The best results came from pretraining individually and then fine-tuning end-to-end. — [arXiv 2012.14313](https://arxiv.org/abs/2012.14313)
- **Brajard, Carrassi, Bocquet, Bertino, "Combining data assimilation and machine learning to emulate a dynamical model from sparse and noisy observations: a case study with the Lorenz 96 model", J. Computational Science 44:101171 (2020).** [ABS] — [arXiv 2001.01520](https://arxiv.org/abs/2001.01520)
  - The method alternates an EnKF analysis with NN training on the analyses.
  - The surrogate showed skill up to about 2 Lyapunov times.
  - Skill fell smoothly with observation noise, but dropped abruptly when less than half of the domain was observed.
- [ABS] **Bocquet, Farchi, Malartic, "Online learning of both state and dynamics using ensemble Kalman filters"** (Foundations of Data Science 2021). Uses an augmented-state EnKF that estimates the NN parameters along with the state, tested on L96 and L05III. — [arXiv 2006.03859](https://arxiv.org/abs/2006.03859)
- [ABS] **Bocquet, Brajard, Carrassi, Bertino, "Bayesian inference of chaotic dynamics by merging data assimilation, machine learning and expectation-maximization"** (Foundations of Data Science 2020). EM framework that jointly learns the dynamics and the model error covariance. — [arXiv 2001.06270](https://arxiv.org/abs/2001.06270)
- [ABS] **Farchi, Bocquet et al., "A comparison of combined data assimilation and machine learning methods for offline and online model error correction"** (J. Comput. Sci. 2021). — [arXiv 2107.11114](https://arxiv.org/abs/2107.11114)
- [ABS] **Chattopadhyay, Nabizadeh, Bach, Hassanzadeh, "Deep learning-enhanced ensemble-based data assimilation for high-dimensional nonlinear dynamical systems"**, J. Comput. Phys. 477:111918 (2023). A cheap DL surrogate evolves a large ensemble for the background covariance while the numerical model evolves a small one (two-layer QG). — [arXiv 2206.04811](https://arxiv.org/abs/2206.04811)
- [ABS] **Sanz-Alonso & Waniorek, "Long-time accuracy of ensemble Kalman filters for chaotic and machine-learned dynamical systems"** (arXiv Dec 2024). Proves long-time EnKF accuracy with surrogate dynamics. — [arXiv 2412.14318](https://arxiv.org/abs/2412.14318)
  - A search snippet stated that average filter error scales with model error in the **unobserved** components. The snippet also gave estimated model error ≈2.16 with 10³ training samples versus ≈0.35 with 10⁶.
  - This was **not verified** on the abstract page.

### Inferences
- Kloss's finding maps directly onto the hidden-frames problem: models trained on one step with clean inputs learn to ignore observations and accumulate error.
- The EnKF analogue is to train ParticleFormer on perturbed or ensemble-like inputs over 5 to 10+ step windows, including windows where the hidden particles receive no observation update.
- Sanz-Alonso & Waniorek (if the snippet is accurate) imply that model accuracy on **unobserved** components is what bounds filter error. That supports weighting the training loss towards occluded or hidden particles.
- Brajard-style iteration fits the VR-Folding setup: run the EnKF, take the analyses as training targets or inputs, and retrain. This exposes the model to the filter's own input distribution.

### Gaps
- No paper was found that end-to-end trains an EnKF through a transformer or GNN particle dynamics model for deformables.
- The full texts of Brajard 2020 and Bocquet 2020 were not read, so their RMSE numbers are missing.

## Q3. Uncertainty-aware dynamics: heteroscedastic outputs, ensembles, diffusion dynamics, learned model-error covariance

### Takeaway
Stochastic or refinement models give spread that tracks real error:
- PDE-Refiner's 32-sample spread predicted accurate-rollout time with R² 0.86.
- Learned heteroscedastic Q inside a filter mostly improves NLL and calibration, and sometimes RMSE.

### Cited Findings
- [FT] PDE-Refiner: sampling 32 rollouts with different refinement noise gave a cross-correlation time that "closely aligns" with the true accurate-rollout time (R² = 0.86). — [arXiv 2308.05732](https://arxiv.org/abs/2308.05732)
- [FT] Kloss et al.: heteroscedastic Q and R gave the large NLL gains listed in Q2. — [arXiv 2012.14313](https://arxiv.org/abs/2012.14313)
- [ABS] DiffDA (Huang et al., 2024) runs diffusion-based DA cycles on top of a pretrained GraphCast forecaster. — [arXiv 2401.05932](https://arxiv.org/abs/2401.05932)
- [ABS] Bao et al. (2024) build a nonlinear ensemble filter with diffusion/score models on SQG dynamics. — [arXiv 2404.00844](https://arxiv.org/abs/2404.00844)
- [ABS] Ensemble Score Filter (EnSF): training-free generation of analysis ensembles, compared against LETKF. — [NSF PAR](https://par.nsf.gov/servlets/purl/10596520)
- [ABS] Malik & Maulik (2024): a conditional Gaussian EnKF is a competitive baseline for DL-enhanced DA. — [arXiv 2409.14300](https://arxiv.org/abs/2409.14300)
- [ABS] Hodyss & Morzfeld (2025): ensemble DA and diffusion DA target different posteriors in the linear-Gaussian case. A diffusion model should sample under a cycling prior to match ensemble DA. — [arXiv 2506.02249](https://arxiv.org/abs/2506.02249)
- [ABS] The Bocquet/Brajard EM framework estimates the model error covariance jointly with the dynamics. — [arXiv 2001.06270](https://arxiv.org/abs/2001.06270)

### Inferences
- The current EnKF spread probably comes from PBD/initial perturbations and not from the learned model. A heteroscedastic per-particle variance head, trained with Gaussian NLL, could supply state-dependent process noise:
  - larger for hidden or folded regions;
  - smaller for visible, flat ones.
- Kloss shows this is learnable but harder from noisy inputs.
- Deep ensembles (several ParticleFormers) are a simple spread source. No deformable-specific numbers were found.

### Gaps
- No measured comparison of deep ensembles versus heteroscedastic heads versus diffusion dynamics as EnKF process models was found for cloth or particles.
- Inflation versus learned Q in ML-surrogate EnKF: no numbers were retrieved.

## Q4. Residual learning on top of physics versus blending; physics-informed losses for cloth

### Takeaway
The strongest recent deformable evidence (PGRD, 2026 preprint) favours a learned **velocity residual** on a fitted spring-mass simulator, trained with a 5-step rollout. It beat both pure physics and the best pure learned model on all 6 objects. Position residuals diverged.

### Cited Findings
- [FT summary via alphaXiv] **PGRD, "Learning Physics-Guided Residual Dynamics for Deformable Object Simulation"** (Patel, Zhang, Pokkali, Lazebnik, Li; arXiv 2607.13451, Jul 2026, preprint).
  - A spring-mass simulator is fitted with CMA-ES.
  - A network (Point Transformer V3 encoder and temporal transformer) predicts per-particle residual velocities, which are added before integration.
  - Mean distance error (cm, 37-step episodes):

    | Object | Spring-mass | PGND (learned) | PGRD |
    |---|---|---|---|
    | Rope | 4.4 | 3.3 | 2.6 |
    | Paper | 2.3 | 2.1 | 1.7 |
    | Flag | 5.7 | 3.2 | 2.8 |
    | Sloth toy | 3.2 | 4.0 | 2.7 |
    | Duster | 3.8 | 3.8 | 2.9 |
    | Teddy toy | 5.8 | 1.6 | 1.3 |

  - Position residuals led to divergence (Table III).
  - Source: [alphaXiv 2607.13451](https://www.alphaxiv.org/abs/2607.13451)
- [ABS] **GraphGarment** (2025): a GNN garment model trained in simulation, plus a residual model learned from a small amount of real data. — [arXiv 2503.05817](https://arxiv.org/abs/2503.05817)
- [ABS] Soft-robot residual physics on a differentiable FEM simulator learns only the error correction between sim and real. — [arXiv 2402.01086](https://arxiv.org/abs/2402.01086)
- [ABS] A related cloth/deformable collision-aware neural simulator is EqCollide (2025). — [arXiv 2506.05797](https://arxiv.org/abs/2506.05797)
- [PK] Physics-informed and self-supervised cloth losses (inertia, stretch, bending and collision energy) are used in SNUG (Santesteban et al., CVPR 2022) and HOOD (Grigorev et al., CVPR 2023). — [SNUG arXiv 2204.02219](https://arxiv.org/abs/2204.02219), [HOOD arXiv 2212.07242](https://arxiv.org/abs/2212.07242)

### Inferences
- A fixed 60/40 blend of ParticleFormer and PBD is weaker in principle than a residual, for two reasons:
  - A residual learns where PBD is wrong.
  - A blend averages two predictions, and that average can sit between two cloth layers.
- Practical recipe based on PGRD:
  - Make ParticleFormer predict a velocity correction on top of the PBD step.
  - Train with a self-fed 5-step rollout.
- A collision or penetration penalty (cloth-cloth signed distance) and an edge-length (inextensibility) penalty in the loss are the most direct physics-informed targets for "wrong layer" errors.

### Gaps
- No paper directly compares a fixed blend against a residual inside a filter.
- No numbers were found isolating the effect of collision or inextensibility losses on long-rollout error for folded garments.

## Q5. Training on partial observations and masked particles

### Takeaway
Little direct evidence was found. The closest results are indirect:
- Brajard: training on EnKF analyses works, but skill drops sharply below 50% observed.
- Kloss: longer training sequences with noisy inputs.
- Sanz-Alonso: error is bounded by model error in unobserved components (snippet).

### Cited Findings
- [ABS] Forecast skill "drops abruptly if less than half of the model domain is observed". — [arXiv 2001.01520](https://arxiv.org/abs/2001.01520)
- [ABS] Filter error is tied to surrogate error on unobserved components (unverified snippet). — [arXiv 2412.14318](https://arxiv.org/abs/2412.14318)
- [ABS] "Grounding Graph Network Simulators using Physical Sensor Observations" (Linkerhägner et al., ICLR 2023) conditions GNS on point-cloud observations. Its deformable-plate results noted that a suitable noise scale is crucial for stable rollouts. — [arXiv 2302.11864](https://arxiv.org/abs/2302.11864)

### Inferences
- A masked-particle objective would mimic the filter:
  - randomly hide connected patches, especially inner layers of folds;
  - feed those particles their own predictions (or noisy states) for k steps;
  - keep visible particles "corrected" to ground truth (the analysis);
  - apply the loss on the hidden particles.
- This is the filter-like training that Kloss and Brajard support. It is untested for cloth.

### Gaps
- No paper with occlusion-masked training of a particle or cloth dynamics model, with numbers, was found in this session.
