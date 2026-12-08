# Sim pick-and-place for hidden cloth: stochastic (repeated-outcome) dynamics and multi-view privileged training (5 Dec 2026)

**Question.** The user proposes simulating garments (for example hoodies) being picked up and put back many times, with every point tracked and many camera angles. This note covers two angles on that proposal:
- **(A)** using repeated rollouts of one action to learn the *distribution* of outcomes, so the model stops averaging two layers;
- **(B)** using multi-view or full-state data to train a model that runs with one camera, plus what is known about sim-to-real for cloth.

**Scope and sources.** Literature only: no code or experiments. The note builds on these existing notes and does not repeat them:
- `reports/Learned dynamics for hidden cloth.md`
- `research_notes/Learned dynamics for hidden cloth/*`
- `Cloth state estimation new directions/distributional_dynamics_hybrid_filters.md` (CRPS/FGN/AIFS-CRPS/probabilistic retrofitting, Kohl benchmark)
- `gap_estimation_learning.md` §C (FlowDAS, Appa, NCL)
- `lit_generative_and_trackers.md` (UniClothDiff, ClothCode, EnSF, FlowEF, SDA)
- `Cloth hidden state estimation research/dynamics_simulation.md` (PhysTwin, DiffCloth, PGRD)

**Source tags.**
- **[FT]**: read in full text, or in the relevant sections of it.
- **[ABS]**: abstract or search snippet only.
- **[MEM]**: from memory, not re-checked.
- **[OWN]**: from this project's files.
- **PP**: preprint with no venue shown on the page I read.

---

## 0. Bottom line for the decision

1. **Repeated outcomes from the *exact same* simulated state teach almost nothing.** The project's simulator is deterministic given the state. Real cloth is not, but the measured real spread is mostly the cloth's own variability (below).
   - The multimodality behind "wrong layer" errors is not dynamics randomness. It is **uncertainty about the hidden state given the camera history**: the model is fed noisy, layer-ambiguous inputs and regresses to the mean.
   - Repeated rollouts therefore pay off only if **the start state is perturbed at the scale of the filter's own uncertainty**. Examples: input noise (currently 0.05 spacings), plausible alternative layer arrangements, small grasp-point and material changes. The model must then be trained with a **distributional loss** (CRPS, or a flow-matching/diffusion head). With plain MSE, more outcomes per input just give a cleaner conditional mean, which is the midpoint we are trying to escape.
   - (Inference from the sources below plus [OWN] facts.)
2. **No paper measures whether a stochastic cloth dynamics model keeps layer modes apart inside a filter.**
   - Every cloth generative-dynamics paper found reports single-sample or best-of-S accuracy, not mode separation or calibration: MeshPriorDiT, ClothCode, ClothCast, UniClothDiff and ClothAtlas.
   - The strongest *measured* evidence that sampling models beat MSE models on mean error and calibration is still from weather and PDEs: FGN, AIFS-CRPS and probabilistic retrofitting (already in `distributional_dynamics_hybrid_filters.md`).
   - SEEDS adds direct evidence that **training on several outcomes per initial condition** (ensemble members as targets) produces reliable ensembles.
3. **Score/diffusion filters do not by themselves fix weakly observed components.**
   - A 2026 preprint shows the standard EnSF's likelihood correction never reaches unobserved variables. On Lorenz-96 it was ~60% worse than a fix that adds the EnKF regression step back, and worse than a plain EnKF.
   - For us that means the gain must come from **forecast samples (the prior)**, not from a generative analysis step. That agrees with earlier notes.
4. **Multi-view training for a single-view model has good evidence for robustness to camera placement**, and for better single-view *representations* (MV-MWM: +14.35 pp success in imitation learning; 74.7% vs 11.3% zero-shot sim-to-real).
   - **There is no evidence it improves hidden-region accuracy at a fixed camera.** In simulation the full-state labels already exist from the mesh, whatever the camera. Extra cameras only add input-viewpoint diversity.
   - Privileged-teacher distillation has a known failure for exactly our case (the "imitation gap"). A student that cannot see what the teacher sees learns the teacher's behaviour **averaged over the hidden information**, which is the midpoint problem again.
5. **Sim-to-real for cloth: the gap is large and hard to close by randomisation alone.**
   - A 2024 benchmark found the best-fitted simulator's error comparable to or larger than the difference between two real fabrics.
   - A 2026 study found that four simulators, each calibrated per cloth, all missed real outcome variability, with held-out errors of 37–94 mm.
   - Warm-starting from a different-distribution model is known to hurt generalisation (Ash & Adams). Co-training sim and real data, rather than pretraining then fine-tuning, is the recipe with measured gains in robotics.
   - This matches the project's own result: sim pre-training made VR worse, and *more* so at the lower fine-tune learning rate, which keeps more of the sim weights.

---

## A. Repeated-outcome and stochastic dynamics

### A1. How variable is cloth, really?

**"Same Action, Different Outcome: Variability in Dynamic Cloth Manipulation"** (Dadgostar, Alenyà, Borràs, IRI; arXiv 2610.10801, 7 Oct 2026, PP) [FT] — [arXiv](https://arxiv.org/html/2610.10801)

*Setup:*
- The same commanded trajectory was replayed 10 times per configuration, in 4 dynamic tasks: swing-to-place, single-hand dynamic fold, linear inward and swing inward.
- Three cloths, 0.7 × 0.5 m: wool 139 g, satin 35 g, chiffon 27 g.
- 27 configurations and 269 rollouts, tracked with 19 OptiTrack markers at 100 Hz.

*Measured spread:*
- Dispersion (mean pairwise marker distance) ranged from **1.2 mm to 118 mm**.
- Every no-regrasp configuration was at least 2.4× above the grasped-marker floor, and most were 10–1000× above it.
- In the dynamic fold, the free corner landed **7–41 cm** from its target. Dispersion was 7–12 mm for wool and 55–118 mm for the light cloths.

*Drivers (share of the spread in log dispersion):*
- Cloth type: about 61%.
- Task: 10%.
- Speed: 6%. Faster motion usually raised variability.

*Simulators (Clothilde, Isaac Lab, Genesis PBD and Newton VBD, each calibrated per cloth on 9 rollouts):*
- Held-out marker errors: Clothilde 37–48 mm, Isaac Lab 70–78 mm, Genesis 82–90 mm, Newton 79–94 mm.
- **No simulator reproduced the magnitude or ordering of real variability.** Nondeterministic engines put noise where real cloth is repeatable and vice versa.
- The authors argue for probabilistic models. They report no learned model.

*Relevance:*
- Real pick-and-place has genuine aleatoric spread, largest for light cloth and fast moves.
- A simulator's run-to-run spread is **not** a faithful copy of it. Learning "the distribution of outcomes" from simulator noise risks learning the simulator's noise model. Perturbing the start state, grasp and material is the safer source of diversity.

**Blanco-Mulero et al., "Benchmarking the Sim-to-Real Gap in Cloth Manipulation"** (IEEE RA-L 9(3) 2024) [FT, extracted PDF] — [arXiv 2310.09543](https://arxiv.org/abs/2310.09543)
- Real data: dynamic and quasi-static two-arm motions of three rags, recorded with an Azure Kinect.
- Fitting: parameters fitted per simulator by Bayesian optimisation and CMA-ES (500 sweeps each).
- Results (Table III): mean Chamfer distance on the dynamic task was 0.061–0.079 for MuJoCo/SOFA and 0.116–0.168 for Bullet/Flex. Units were not given in the extracted text.
- Authors' conclusion: "the values for all metrics are comparable, or greater, than the distances between the chequered and linen rags", i.e. **the best-fitted sim gap ≥ the difference between two real materials**.
- They also note "inherent randomness in cloth behaviour": contact time steps differed across identical trials.
- Physics engines are "quite sensitive to the cloth parameters" and must be re-tuned for each simulation frequency.

### A2. Cloth generative dynamics: what is actually measured

| Paper | What it is | Numbers | Multi-sample / mode evidence | Cost |
|---|---|---|---|---|
| **MeshPriorDiT** (arXiv 2608.26766, PP) [FT] [link](https://arxiv.org/html/2608.26766) | Flow-matching DiT residual on top of a 15-block MeshGraphNet prior; SoftGym, 400k training windows, 3 history → 5 target frames | Global MSE ×10⁻⁵ at 15 steps: GNN-only 6.615, Balanced 3.743, MinMSE 3.708, plain DiT-DDPM 14.991. At 35 steps: 15.460 / 10.372 / 6.107. Diagonal fold: little or negative gain | **None.** One initial state gives one trajectory, with no diversity, calibration or multi-sample evaluation | 50 Heun steps = **100 network evaluations per 5-frame window**; latency not reported; trained on 16 A100s |
| **ClothCode** (arXiv 2610.14200, PP) [FT sections] [link](https://arxiv.org/html/2610.14200) | Masked generative transformer over RVQ tokens | **Each action simulated under 8 material configs** (6 train, 2 held-out). Physics-OOD mean displacement error 0.77–0.86 cm. Real Baxter MPC 78.9% vs 56.7% with UniClothDiff | Gumbel sampling, but **no diversity metric and no stochastic-vs-deterministic ablation**; the "deterministic models average" claim is motivation only | 16.7 ms per dynamics window vs 556 ms for a diffusion baseline (earlier note) |
| **ClothCast** (arXiv 2611.29369, PP) [FT sections] [link](https://arxiv.org/html/2611.29369) | 3-stage video diffusion from a single RGB-D view; predicts up to 3 hidden layers as depth offsets | Occluded-cloth distance 14.2 → **9.4 mm** when hidden layers are added; visible Chamfer 14.0 mm vs 35.6 (Flex-π). Real (84 episodes, geometry trained only in sim): 35.3 mm vs 44.9 rigid prior | **Single sample only**; "hidden-layer points are not reliably placed where hidden cloth is revealed" | "minutes per episode" |
| **UniClothDiff** (arXiv 2503.11999) [FT, earlier note] | Diffusion state estimation and dynamics | Dynamics MSE 0.35e-3 vs 3.22e-3 for a deterministic transformer (ground-truth input); about 2× better with perceived input | Not measured | Not reported |
| **ClothAtlas** (arXiv 2610.16293, PP) [FT, partial; page ends at §V-B] [link](https://arxiv.org/html/2610.16293) | Flow-matching full-mesh sampler, 4 samples × 30 Euler steps per candidate mesh; keeps the **best-fitting** sample | Vertex p90 25.6 vs 36.1 mm for a deterministic network; occluded grasp-target error 17.0 → 8.3 cm on real data | Best-of-S selection, not a posterior; **trained with one fixed depth camera** in DexGarmentLab, 1,800 episodes | Not reported in the visible text |

*Takeaway.* Generative cloth dynamics models beat deterministic ones on **mean or best-sample** accuracy by about 1.5–10×, in simulation. Nobody has shown that their samples split cleanly between two layers, or that they are calibrated. MeshPriorDiT's own DDPM-only baseline was *worse* than the deterministic GNN (14.99 vs 6.62). The gain came from the **deterministic structured prior plus a stochastic residual**, not from diffusion alone. This agrees with Kohl et al. (earlier note): diffusion is not uniformly better than an unrolled deterministic model.

### A3. Learning distributions from repeated vs single outcomes

**SEEDS** (Li, Carver, Lopez-Gomez, Sha, Anderson; Science Advances 2024, [arXiv 2306.14066](https://arxiv.org/html/2306.14066v3)) [FT, truncated in App. C.2]
- *Training.* A diffusion model trained on 20 years of 5-member GEFS reforecasts: **K random members are the input and another member of the same initial date is the target**. This is the closest analogue to "repeated rollouts of the same start".
- *Results.* With K = 2 seeds it generates 512 members. These are "more reliable than gefs-full [31 members] for all lead times" (rank histograms), with skill slightly below the full ensemble and far above the 2 seeds. The numeric CRPS and RMSE values are only in figures.
- *Variants.* The post-processing variant also mixes in reanalysis targets and corrects bias.
- *Cost.* 256 members per 3 min on a TPUv3-32. Training took about 18 h on a TPUv4 2×2×4 pod (114M parameters).
- *Limit.* Generated ensembles only partly covered an extreme heat event that the seed ensemble missed. Generation cannot invent modes absent from the conditioning.

**Diffusion Graph Networks** (Lino, Pfaff, Thuerey; ICLR 2025; [arXiv 2504.02843](https://arxiv.org/html/2504.02843v1)) [FT, 0–100k chars]
- *Training data.* **One short trajectory per system** (10 states for Ellipse, 250 for Wing), described as "too short to cover one full oscillation period".
- *Claim.* The model still learns the full state distribution. The authors attribute this to sharing patterns *across* systems, call the problem "ill-posed", and rely on that hypothesis.
- *Baselines.* The Gaussian-mixture GNN ignored spatial correlation, the VAE mode-collapsed, and the Bayesian GNN gave Gaussian-like outputs.
- *Cost.* 3,000 samples in 2.43 min on 1 GPU. My arithmetic: about 0.05 s per sample for a large mesh. Sampling uses 50 steps.

*Inference for us.*
- A distributional model *can* be learned without repeats, if similar inputs with different outcomes exist across the dataset. Repeats (SEEDS-style) make the target distribution explicit and reduce reliance on that cross-sample generalisation.
- Repeats help only together with a distributional loss.
- In our sim the conditional spread given the *full* state is small. The spread that matters is given the *filter's estimate*. The useful "repeats" are therefore rollouts from **K perturbed copies of the start state drawn like ensemble members**, so the targets show what really happens to a hidden flap whose state is uncertain.
- This is exactly the training distribution the 48-member forecast sees. No paper tests it on cloth.

### A4. Do generative forecasts help an ensemble filter?

**Two-step EnSF (EnSF-LR)** (arXiv 2606.28264, Jun 2026, PP, "not peer-reviewed") [FT] — [link](https://arxiv.org/html/2606.28264)
- *Finding.* In standard EnSF the likelihood-score correction is non-zero **only for observed components**. Unobserved ones move only via the prior score and later dynamics.
- *Fix.* Add the EnKF regression step for the unobserved part: Δx_unobs = P_uo P_oo⁻¹ Δx_obs.
- *Results with nonlinear observations (RMSE):*

  | System | EnSF | EnSF-LR | EnKF |
  |---|---|---|---|
  | Lorenz-63 (only x observed) | 6.33 | 2.75 | 4.20 |
  | Lorenz-96 (25% observed) | 95% CI 2.20–2.47 | 95% CI 0.74–1.14 | 95% CI 1.01–1.42 |

- *Ensemble sizes.* **1,000 and 10,000 members**, far above our 48.
- *Relevance.* A score filter swapped in for our EnKF analysis would **not** reach buried particles better. Our hidden particles are even more weakly coupled to the visible ones than L96's unobserved variables (Gramian result in earlier notes).

**Other filter results:**
- **EnSF** (Bao, Zhang, Zhang; arXiv 2309.00983, PP per the arXiv page) [ABS]: "up to 1,000,000 dimensions" on Lorenz-96 and beats LETKF. The abstract gives no ensemble size or error numbers.
- **EnGF, ensemble generative filter** (arXiv 2609.14078, Sep 2026, PP) [ABS]: fits a generative model (a GMM in the light version) to the forecast ensemble and draws many more particles for the analysis. "Clear and often substantial improvements over the EnKF", approaching a massive particle filter "at a small fraction of its cost". No numbers in the abstract.
  - For us this is the cheapest generative step: a mixture fit on the 48 members could *preserve* two layer clusters through the analysis instead of the EnKF merging them. It still needs the forecast to *produce* two clusters.
- Already covered elsewhere: IEnKF-G (2610.17333), score-filter calibration of surrogates (2603.14863), FlowEF, FlowDAS, Appa and SDA. Not repeated.

### A5. Runtime per sample (what a 48-member filter would pay)

| Model | Steps per sample | Reported time |
|---|---|---|
| MeshPriorDiT | 100 network evaluations per 5-frame window | Not reported |
| ClothAtlas | 30 Euler steps × 4 samples × up to 5 candidate meshes | Not reported |
| ClothCast | 25 steps × 3 stages | Minutes per episode |
| ClothCode | 4 refine passes | 16.7 ms per window |
| DGN | 50 steps | About 0.05 s per sample on GPU, large CFD mesh (derived) |
| Earlier notes | — | Diffusion 20–100× a deterministic step (Kohl); CRPS/FGN-style noise-input models cost **1×** (one pass per member) |

*Inference.* For 48 members × 225 particles on an RTX 4050, a CRPS noise-input retrofit costs the same as today. A 4–10-step flow-matching residual costs about 4–10× the current forecast. A 50–100-evaluation diffusion residual is likely too slow for live use.

### A6. Mode keeping vs averaging: direct evidence

- **Diffusion Policy** (Chi et al., RSS 2023; [arXiv 2303.04137](https://arxiv.org/abs/2303.04137)) [ABS]: claims it handles "multimodal action distributions" gracefully, with a 46.9% average improvement. In the paper's Push-T example, MSE/explicit policies commit to an average or jitter between modes ([MEM]).
- **MSE-trained AIFS** loses high-wavenumber energy (blurs) with lead time; **AIFS-CRPS** does not (earlier note, [FT]).
- **No cloth paper** shows a layer-level mode split. Measuring that is the project's own diagnostic 0 (member bimodality) from the dynamics report.

---

## B. Multi-view privileged training for a single-view model

### B1. What extra cameras add in simulation

In sim the mesh gives **full-state labels for every point, whatever the camera**. Extra cameras therefore do not add supervision of hidden points. They add (i) **input-viewpoint diversity** and (ii) optional **auxiliary targets** (other views' depth or images) for representation learning. Real-world multi-view rigs are different: there, extra views *create* labels for points one camera cannot see (PGND, PhysTwin).

**PGND** (Zhang, Li, Hauser, Li; RSS 2025; [arXiv 2506.15680](https://arxiv.org/html/2506.15680v2)) [FT, first 100k chars]
- *Training.* "We use point cloud from a randomly sampled number of camera views as model input" during training. Evaluation uses 1–4 views. The supervising particle tracks come from the multi-view real setup.
- *Results.* PGND beats GBND at every view count, and GBND's cloth error "rises sharply from 4 views to 1". The values are only in Fig. 4.
- *Loss.* Plain MSE on all particles, with no visibility mask. "Modeling the per-frame visibility of particles" is listed as future work.
- *Meaning.* This is view-dropout robustness. It does not show multi-view training improving hidden-region accuracy beyond single-view training.

**MV-MWM, Multi-View Masked World Models** (Seo et al., ICML 2023; [arXiv 2302.02408](https://arxiv.org/abs/2302.02408)) [FT, extracted PDF]
- *Single-view control with auxiliary cameras.* Train with front and wrist cameras, deploy on the front camera only. It beats single-view MWM in RL. In imitation learning (100 demos) it gains **+14.35 pp** at equal data. View-masking alone moves success from 57.92% to 64.48%.
- *Viewpoint randomisation.* **Physically randomised cameras beat image augmentation** (rotation/translation/colour) by a large margin. The authors' reason: real extra viewpoints carry "additional information which is not available from the single, fixed camera viewpoint".
- *Zero-shot sim-to-real* across 3 viewpoints: 74.7% vs 11.3% (MWM) and 7.1% (MAE+WM).
- *Limit.* Simple single-object tasks. Gains are in task success, not in occluded-state accuracy.

**ClothCast and ClothCode** [FT sections]
- Both vary the camera *between* episodes (ClothCast) or randomise azimuth, elevation and distance (ClothCode). Neither reports a viewpoint-diversity ablation.
- ClothAtlas used one fixed camera.

**Single-view shape retrieval under occlusion** ([arXiv 2401.00405](https://arxiv.org/pdf/2401.00405)) [ABS/snippet]: training only on occlusion-free data "causes significant performance drops on occluded inputs". In other words, training occlusions must match the occlusions met at test time.

*Verdict on "many viewpoints".*
- Expect better **robustness to where the camera is mounted**, which matters for an SDK whose users place their own camera. Also probably better features via auxiliary multi-view reconstruction targets (MV-MWM).
- There is **no published evidence** that it lowers hidden-point error at a fixed deployment camera. On theory alone, only the *configuration* diversity of the simulated cloth adds information about what lies under a fold.
- Cost argument: each extra camera multiplies render and storage cost but not the number of distinct cloth configurations, and the learning curve says configurations are what is short.
- The one cheap, well-motivated version: **randomise the camera per episode**, as ClothCast and ClothCode do, rather than rendering N cameras per episode.

### B2. Privileged teacher → student: why it can reproduce the midpoint

**Weihs et al., "Bridging the Imitation Gap by Adaptive Insubordination"** (NeurIPS 2021; [arXiv 2007.12173](https://arxiv.org/abs/2007.12173)) [ABS]
- A student imitating a privileged teacher "learns a policy that marginalizes out that information", which can be sub-optimal, even uniformly random.
- Proposed fix: ADVISOR, which mixes imitation with reward-driven learning.
- *Our case.* "Which layer is the buried point on" is the privileged information. A student regressing full-state targets from one camera learns E[position | view], which is the **midpoint between layers**. Privileged distillation is the same thing as our current MSE training, which already uses full sim/VR labels. It does not help unless the student is **distributional** (samples or a mixture) or the teacher's targets are reachable from the student's inputs plus memory.

**Other privileged-training work** [ABS]:
- **Miki et al., perceptive locomotion** (Science Robotics 2022; [arXiv 2201.08117](https://arxiv.org/abs/2201.08117)): the teacher uses ground-truth terrain. The student's recurrent belief encoder learns to recover terrain from "incomplete, biased, and noisy" exteroception. It works because **memory plus proprioception make the hidden terrain partly inferable**.
  - Analogue for us: layer memory or fold history carried in the filter state is what makes hidden layers inferable, not the extra cameras.
- **Scaffolder** (Hu et al., ICLR 2024; [arXiv 2405.14853](https://arxiv.org/abs/2405.14853)): privileged sensors used only in training-time world models, critics and reward models improve the target policy. Its S3 benchmark includes occluded-viewpoint tasks; numbers were not read.
- **MEDOR** (Huang, Lin, Held 2022; [arXiv 2206.02881](https://arxiv.org/abs/2206.02881)) [FT, extracted]: full-mesh reconstruction from **one top-down depth image**, trained on 20,000 simulated observations per category.
  - Test-time self-supervised fine-tuning improves task performance by 11.3% (Chamfer loss alone gives 6.5%). It takes 2.5 s + 3 s per mesh.
  - GarmentNets, by contrast, needed **4 views of a lifted garment**. Single-view occlusion reasoning was learned from sim full-state labels, not from multi-view inputs.

### B3. Sim-to-real for cloth: randomisation, identification, and why sim pre-training can hurt

**Material randomisation and conditioning:**
- **ClothCode** simulates each action under 8 material settings (friction, stiffness, density). It holds out 2 and reports physics-OOD error of 0.77–0.86 cm [FT].
- **AdaptiGraph** (RSS 2024; [arXiv 2407.07889](https://arxiv.org/html/2407.07889v1)) [FT sections]:
  - The graph dynamics are conditioned on a stiffness variable randomised "over a wide range" in training (1,000 episodes × 5 interactions for cloth). The variable is identified online by Bayesian optimisation through the network: about 7 s, vs about 900 s through FleX.
  - Cloth gains were **small**: 4.0% lower error than without adaptation, and 10.3% lower than simulator-based adaptation. Real fabrics were ranked by softness plausibly, with no real error numbers.
- **Real-to-sim identification** (PhysTwin, DiffCloth, BendTwin and PGRD) is covered in `dynamics_simulation.md`. PhysTwin fits from one interaction with 3 RGB-D views.
  - New here: Blanco-Mulero shows that even after 500-sweep BO/CMA-ES fits, the residual gap is about as large as the difference between materials. Dadgostar shows that per-cloth calibration still leaves 37–94 mm held-out error.

**Why sim pre-training can hurt** (mechanisms with evidence):
1. **Warm-start penalty.** Ash & Adams (NeurIPS 2020; [arXiv 1910.08475](https://arxiv.org/abs/1910.08475)) [ABS]: networks warm-started from parameters trained on other or earlier data generalise worse than fresh initialisations, even at equal training loss. Shrink-and-perturb partly closes the gap.
   - [OWN] `docs/history/PHASE5_PLAN.md`: sim pre-training then VR fine-tune gave VR-mid **+5% at lr 1e-3 and +10% at lr 3e-4**. The *lower* learning rate, which keeps more sim weights, hurt more. This fits a harmful prior or warm-start effect rather than too little sim data.
2. **Fine-tuning distorts pretrained features.** Kumar et al., LP-FT (ICLR 2022) [MEM]: full fine-tuning can underperform when features from the source domain are reused. The remedy is probing first, then fine-tuning. Not verified here.
3. **Physics mismatch.** The sim gap is at least the size of inter-material differences (Blanco-Mulero). Simulators get the *pattern* of variability wrong (Dadgostar). A model pre-trained on sim learns a dynamics prior biased in the very direction VR or real data must undo.
4. **Co-training beats pre-training in robot learning.** Maddukuri et al., RSS 2025 ([arXiv 2503.24361](https://arxiv.org/html/2503.24361v2)) [FT sections]:
   - Joint sim+real training raised real success 45.3% → 83.2% (average over 6 tasks).
   - The sim share mattered: 90% sim was the default, 99% was best on one task, and **99.5–99.9% sim dropped success from 95% to 60%**.
   - Unaligned cameras cut gains: 95% → 70% on CupPnP.
   - The visible text has **no** head-to-head against pretrain-then-fine-tune. Deformables are named as hard to simulate.

*Implication for the hoodie pick-place sim.*
- If it is built, mix it with VR or real data in one training run at a tuned ratio. Validate on VR-mid, the headline metric.
- Do not use it as a pre-training stage: the project already measured that path as harmful.
- Randomise material, grasp point and camera per episode.
- Do not expect repeated identical-state rollouts to teach real variability.

---

## C. Gaps (things nobody has measured)

- **Mode separation inside a filter:** a stochastic or generative cloth dynamics model's layer-mode split, or wrong-layer rate. No paper.
- **Hidden-region error vs number of training viewpoints at a fixed test camera.** No paper; PGND, MV-MWM, ClothCode and ClothCast do not isolate it.
- **Same start vs perturbed start:** whether training on repeated outcomes from the same start beats one outcome per perturbed start for a distributional model. Only indirect evidence: SEEDS uses ensemble targets; DGN learns from single short trajectories.
- **Unread content:**
  - ClothAtlas runtime and limitations (the page ends before §V-B).
  - MeshPriorDiT per-sample latency (not reported).
  - SEEDS numeric CRPS (figures only).
  - DGN W2 tables (not in the fetched part).
  - PGND view-count values (Fig. 4 only).
- **Not verified:** Kumar LP-FT, and Diffusion Policy's Push-T mode-averaging details.

## D. Suggested checks before building the sim (cheapest first; all untested)

1. **Diagnostic 0 from the dynamics report (½ day).** Are the 48 members split across layers, or all in the gap? If all are in the gap, the forecast must produce modes, so do item 2. If they are split, the analysis merges them; try an EnGF-style mixture analysis.
2. **Perturbed-start repeats on existing sim/VR windows (no new simulator).**
   - For each training window, run K = 4–8 PBD rollouts from start states perturbed at the filter's ensemble spread.
   - Fine-tune the current model with a zero-initialised noise input and almost-fair CRPS (recipe in `distributional_dynamics_hybrid_filters.md` §A).
   - Judge by VR-mid hidden and wrong-layer rates. Inference cost is unchanged.
3. **Only if item 2 helps,** build the hoodie pick-and-place sim with per-episode randomisation of material, grasp and camera. Co-train it with VR rather than pre-training on it.
