# Verification pass of the research notes (3 Dec 2026)

Scope: check that identifiers resolve and that the specific claims the project's decisions rest on are in the cited
papers. Method: Semantic Scholar batch API (title/year/authors for every DOI and arXiv id), Crossref and doi.org for
DOIs S2 did not know, arXiv abstract / HTML full text for claim checks, web search where neither worked.
No Python was run; parsing used curl + node.

Verdicts: **CONFIRMED** (id resolves to claimed paper and claim is in it), **WRONG ID** (id does not resolve or
resolves to another paper), **CLAIM NOT IN PAPER** (paper real, attributed statement absent or materially different),
**PARTLY** (claim correct in substance but a detail is off), **UNVERIFIABLE** (paywalled / not reachable this session;
claim plausible).

---

## 1. lit_filtering_theory.md (written from memory)

### 1a. Identifier check, all 92 ids

All 92 DOIs / arXiv ids were resolved. 84 resolve to the claimed title, authors and (to within the usual
online-first vs issue year) year. The 8 problems:

| Claim / where | Citation as written | Verdict | Correct info |
|---|---|---|---|
| EnKS, §2.1 | Evensen & van Leeuwen 2000, doi:10.1175/1520-0493(2000)128<1852:AIEKSF>2.0.CO;2 | **WRONG ID** (404) | doi:10.1175/1520-0493(2000)128<1852:AEKSFN>2.0.CO;2, "An Ensemble Kalman Smoother for Nonlinear Dynamics", MWR 128, 2000 |
| QCEFF, §1.4 | Anderson 2022, doi:10.1175/MWR-D-22-0065.1 | **WRONG ID** (404) | Part I: doi:10.1175/MWR-D-21-0229.1 (Anderson 2022, "A Quantile-Conserving Ensemble Filter Framework. Part I: Updating an Observed Variable"). Part II (probit-space regression, which is what §1.4 describes): doi:10.1175/MWR-D-23-0065.1 (2023) |
| Daum–Huang flow, §1.3 | Daum & Huang 2007, SPIE 6699, doi:10.1117/12.753793 | **WRONG ID** (404) | doi:10.1117/12.725684, "Nonlinear filters with log-homotopy", Proc. SPIE 6699, 2007. The exact-flow A(λ), b(λ) written in §1.3 is from Daum, Huang & Noushin 2010 (SPIE 7697), not the 2007 paper |
| Negative information, §4 | Wyffels & Campbell 2015, doi:10.1109/TRO.2015.2414171 | **WRONG ID** (404) | doi:10.1109/TRO.2015.2409413, "Negative Information for Occlusion Reasoning in Dynamic Extended Multiobject Tracking", IEEE T-RO 2015 |
| RBMCDA, §1.5 | Särkkä, Vehtari & Lampinen 2007, doi:10.1016/j.cogsys.2006.09.004 | **WRONG ID** (404) | doi:10.1016/j.inffus.2005.09.009, "Rao-Blackwellized particle filter for multiple target tracking", Information Fusion 8(1), 2007 (this is the RBMCDA paper) |
| FlowDAS, §6 | Chen et al. 2025, arXiv:2501.16316 | **WRONG ID** (resolves to Beiglböck et al., "The Fundamental Theorem of Weak Optimal Transport") | arXiv:2501.16642, Chen, Jia, Qu, Sun & Fessler, "FlowDAS: A Stochastic Interpolant-based Framework for Data Assimilation", NeurIPS 2025 |
| Hagedorn 2005, §5.2 | doi:10.1111/j.1600-0870.2005.00103.x | CONFIRMED (id) | Redirects to doi:10.3402/tellusa.v57i3.14657 (Tellus A moved publisher); same paper |
| Anderson 2009 inflation, Houtekamer & Zhang 2016, Reid 1979 | doi:10.1111/j.1600-0870.2008.00361.x, 10.1175/MWR-D-15-0440.1, 10.1109/TAC.1979.1102177 | CONFIRMED (via Crossref; not in S2) | — |

Every id flagged "(id unverified)" in the note other than FlowDAS and Daum–Huang turned out correct: RTSNet
2110.04717 (Revach, Ni, Shlezinger, van Sloun, IEEE TSP), Score-based filter 2306.09282, Latent-EnSF 2409.00127
(ICLR 2025), DiffDA 2401.05932 (ICML 2024), Appa 2504.18720, Manshausen 2406.16947 (JAMES), Chen & Li DPF survey
2302.09639, Stein-Newton 1806.03085, MP-SVGD 1711.04425, DART RSS 2014, CDCPD IROS 2019, Evensen 2019 IES model
error (Comput. Geosci.). Ba et al. 2022 (ICLR, "Understanding the Variance Collapse of SVGD in High Dimensions") exists
and says what is claimed (SVGD underestimates marginal variance when particles ≈ dimensions).

### 1b. Claim checks, lit_filtering_theory.md (priority claims first)

| Claim | Citation | Verdict | Correct info / note |
|---|---|---|---|
| EnKS: past states get the same update as the current state via cross-covariance A_s(HA_t)ᵀ; equals right-multiplying by the time-t transform without localisation | Evensen & van Leeuwen 2000; Evensen 2003 | CONFIRMED (standard result; Evensen 2003 Ocean Dyn. title confirmed; 2000 paper real but DOI wrong, see 1a) | Formula as written is the standard EnKS. |
| Ensemble RTS ≡ EnKS for linear models | Raanes 2016, qj.2728 | CONFIRMED (title states the equivalence) | — |
| EnKS gains fall off with lag due to sampling error; localisation critical | Khare et al. 2008 | PARTLY | Abstract confirms ensemble size and covariance localisation are critical and that EnKS works in an AGCM; the specific "gain falls off with lag" statement was not visible in the abstract (full text paywalled). Treat as likely but unverified. |
| IEnKS smoothing RMSE 30–50% below filtering on L96 | Bocquet & Sakov 2014 | UNVERIFIABLE (paywalled; already marked unverified) | Paper and DOI correct. |
| Poterjoy LPF local weights Π_j[1+ρ(d)(p(y_j\|x)−1)] and r1/r2 moment-matching mix | Poterjoy 2016, MWR-D-15-0163.1 | PARTLY | Form confirmed via Farchi & Bocquet 2018 Eq. 28 ("following Poterjoy 2016"): w = Π_q[α + G(d/r)·(p(y_q\|x) − α)]-type product with a constant **α** of the order of max p(y\|x); the note drops α. Poterjoy's filter is in the sequential-observation class. |
| Farchi & Bocquet 2018 classify LPF into state-domain (LPF-X) and sequential-observation (LPF-Y); OT resampling | npg-25-765-2018 | CONFIRMED | Review benchmarks L40 and barotropic vorticity; best LPFs reach EnKF-comparable scores. Smoothing-by-weights is from Penny & Miyoshi; OT (ensemble coupling, anamorphosis) is their proposal. |
| Weights collapse unless N ≳ exp(τ²/2) | Snyder et al. 2008 | CONFIRMED (standard statement of that paper; abstract not served by S2, from the published result) | — |
| Daum–Huang EDH flow reproduces the Kalman update for linear-Gaussian | Daum & Huang | CONFIRMED (known property) but cite Daum, Huang & Noushin 2010 (SPIE 7697) for the exact-flow formula | — |
| EnSF: training-free Monte-Carlo score from forecast members, damped likelihood score h(t)∇log p(y\|z); L96 up to 10⁶ dims with arctan obs | Bao, Zhang & Zhang, arXiv 2309.00983 | CONFIRMED | Details: h(τ)=1−τ (paper calls it empirical, may bias); obs Y = arctan(X)+ε, σ=0.05; d up to 1,000,000; **20 members**; MC estimator uses a mini-batch (N=1 in experiments), not all members. Paper says partial observations (unobserved components) are **future work** — this supports the note's point that for our unobserved hidden block EnSF adds nothing. Journal: CMAME. |
| Latent-EnSF: EnSF struggles with sparse observations | Si & Chen, 2409.00127 | CONFIRMED (abstract: EnKF and EnSF "face significant challenges ... with sparse observations") | ICLR 2025. |
| SDA: score of short windows composed into a trajectory score; likelihood N(y; A(x̂), Σ_y + (σ²/μ²)Γ); predictor-corrector; smoother + multimodal | Rozet & Louppe, NeurIPS 2023, 2306.10574 | PARTLY | All structure confirmed. Formula detail: covariance is Σ_y + (σ(t)²/μ(t)²) **A Γ Aᵀ** with A the Jacobian of the observation operator at the Tweedie mean; Γ = 10⁻² I in experiments. Multimodality: paper finds 4 posterior modes on Lorenz-63. Follow-up 2310.01853 confirmed. |
| KalmanNet: RNN outputs the Kalman gain; reported on small state dims | Revach et al. 2022 | CONFIRMED (abstract: RNN module in the KF flow, partial-knowledge non-linear dynamics); "small dims" not checked in tables (PDF not text-extractable here) | — |
| RTSNet learns the RTS smoother gain | Revach, Ni, Shlezinger, van Sloun, 2110.04717 | CONFIRMED | IEEE TSP; deep-unfolded RTS with trainable gains, iterative refinement. |
| Multi-model mean beats single models because biases partly cancel; mean-square bias factor ρ + (1−ρ)/M | Hagedorn, Doblas-Reyes & Palmer 2005 | **CLAIM NOT IN PAPER (formula); PARTLY (mechanism)** | Hagedorn et al.'s conclusion: multi-model superiority "is caused **not only by error compensation but in particular by its greater consistency and reliability**" (DEMETER seasonal hindcasts). The ρ + (1−ρ)/M factor is the generic variance of the mean of M equicorrelated errors; it is not a result of that paper and applies to *random* errors with equal variance — systematic biases shared by models trained on the same data are likely highly correlated (ρ→1). The arithmetic (√0.7 = 0.84 for M=4, ρ=0.6) is right. |
| Per-particle spatial median is the Bayes estimator under the separable mean-Euclidean loss | §3.1 | CONFIRMED (maths) | Loss separates over particles, so each particle's marginal spatial median minimises E‖x̂_i − x_i‖. Correct. |
| Spatial median: unique if not collinear; breakdown 1/2; Weiszfeld / Vardi–Zhang; Cohen et al. fast algorithm; Minsker concentration | Milasevic & Ducharme 1987; Lopuhaä & Rousseeuw 1991; Vardi & Zhang 2000; Cohen et al. 2016; Minsker 2015 | CONFIRMED (ids and titles; standard results) | — |
| Two-mode lemma: mean beats majority iff q<1/2, then minority beats mean | §3.2 | CONFIRMED (re-derived) | mean − minority = (1−f)(1−2q)d > 0 for q<1/2. |
| Brownian-bridge numbers: β_s=(s−t0)/(t1−t0); mean SD (2/3)σ√T → (π/8)σ√T, −41% | §2.2 | CONFIRMED (re-derived) | Caveat not in the note: with observation noise R the reappearance correction is scaled by the gain P/(P+R) < 1, so a linear bias is removed fully only when R ≪ ensemble variance at t1; and if all members share the bias but the ensemble spread does not grow with hidden time, the cross-covariance (hence β_s) is small. |
| SVGD variance collapse in high dimension | Ba et al., ICLR 2022 | CONFIRMED | — |
| SPPT, RTPS, RTPP, adaptive inflation, hybrid EnVar, resample-move, SPDE-Matérn, deep ensembles, MC dropout | various | CONFIRMED (ids and titles) | Zhang, Snyder & Sun 2004 is the RTPP paper (title is about convective-scale DA; RTPP is introduced inside). |

---

## 2. Other reports: [M]/[S]-tagged and decision-relevant numeric claims

All 32 [M]/[S] arXiv ids in lit_generative_and_trackers.md, lit_cloth_occlusion.md, deep_vrfolding_sota.md and
deep_sft_isometry.md resolve to the claimed paper (arXiv API, 3 Dec 2026): GarmentNets 2104.05177, PoinTr 2108.08839,
AdaPoinTr 2301.04545, SnowflakeNet 2108.04444, LocoTrack 2407.15420, CoTracker 2307.07635, Kubric 2203.03570,
SpatialTracker 2404.04319, TAPVid-3D 2407.05921, RaggeDi 2409.11831, SurgTracker 2505.05722, Endo-TTAP 2503.22394,
SynthVerse 2602.04441, TAPIR 2306.08637, CoTracker3 2410.11831, TAPNext 2504.05579, SpatialTrackerV2 2507.12462,
DELTA 2410.24211, DELTAv2 2508.01170, Track-On 2501.18487, Track-On2 2509.19115, MEDOR 2206.02881, DiffusionNOCS
2402.12647, Diffusion Forcing 2407.01392, ClothCast 2611.29369, DDM/generative state estimation 2503.11999,
UniGarmentManip 2405.06903, Flat'n'Fold 2409.18297, CDCPD 2101.00733, TAP-Vid 2211.03726, AD-EnKF 2107.07687,
MP-PDE 2202.03376.

| Claim | Citation | Verdict | Correct info |
|---|---|---|---|
| GarmentTracking Shirt-Folding: A3 29.8%, A5 85.8%, Dcorr 3.88 cm, Chamfer 1.16 (GT init); pert. init 29.0/85.9/3.88/1.18; GarmentNets 6.40 cm; Top 37.9/85.9/3.75 | 2303.13913 Table 1 | CONFIRMED | Exact match (v2 HTML). |
| Guided Deformation Prior Shirt-Folding: A3 84.7%, A5 97.9%, Dcorr 2.36 cm, Chamfer 0.77; Flattening 4.19; Pants 2.69; Top ≈2.65; front/back panel + UV diffusion inpainting; no template | Li, Dumery, Deng & Fua, NeurIPS 2024, 2405.10934 | CONFIRMED | Exact match. "Template-free" holds in the sense that no per-instance mesh is given, but the ISP model and diffusion prior are trained per category on CLOTH3D. |
| GaPT-DAR Shirt-Folding: A3 32.3%, A5 89.3%, Dcorr 3.85 cm, Chamfer 1.03; Top 3.59, Pants 3.15, Skirt 4.55 | Zhang et al., CVPR 2025 (open-access PDF) | CONFIRMED | Exact match (PDF Table 1). The paper's own GarmentTracking re-run gives 3.88 / 3.26 (Pants) / 3.75 (Top) / 4.61 (Skirt). The "≈1% tie" reading in deep_vrfolding_sota.md is right. |
| CDCPD2 non-crossing constraint (eq. 23): (p_near,i − p_near,j)·(p^prev_near,i − p^prev_near,j)/‖…‖ > s for edge pairs near in the previous estimate; s ≈ thickness | Wang, McConachie & Berenson, 2011.00627 | CONFIRMED | Eq. 23 exactly; candidate pairs are edges whose closest points in the previous frame are within s_check (eqs. 19–22). Cloth runtime 193 ms/frame confirmed. Results on cloth are qualitative/plots. |
| OcclusionFusion occluded-node EPE: rigid 15.47, ARAP 4.39, w/o temporal 4.02, w/o log-lik 4.07, full 3.75, + ARAP post-processing 3.28 mm; DeepDeform-benchmark table | Lin et al., CVPR 2022, 2203.07977 | CONFIRMED | Exact (Table 1, DeformingThings4D animals, 100 unseen sequences). Table 2 numbers also exact. |
| BiFold: VR-Folding garments green exterior / orange interior; re-rendered with CLOTH3D textures; some sims unstable and filtered | Barbany, Colomé & Torras, 2501.16458 | CONFIRMED | "All garments in VR-Folding have a green pattern for the exterior of the mesh and an orange color for the interior"; divergent sequences shown (e.g. 00156_Top_000013). |
| ClothAtlas: 1 depth camera, 221 canonical meshes, flow matching (30 Euler steps, S=4), 1,800 DexGarmentLab episodes; occluded CD 12.0 mm median; vertex p90 25.6 vs 36.1 mm; 15/22 vs 8/22 ID; grasp 15.4→6.4 cm, occluded 17.0→8.3 cm | Lundell et al., 2610.16293 | CONFIRMED | All in paper. Note two p90 numbers exist: 25.6 vs 36.1 (main evaluation, Fig. 4 text) and **24.8 vs 35.5** (Table I, "clean" condition of the corruption study). deep_vrfolding_sota.md quotes 24.8 — also correct, different protocol. Grasp-error baseline is dense-descriptor matching / "best tracking baseline". |
| FlowEF: conditional flow from forecast members to analysis, conditioned on baseline ensemble + observation; beats 4 classical filters and generative DA baselines | Chen & Thiéry, 2609.28015 | CONFIRMED | Numbers now read (see §3): L96 d=40 RMSE EnKF 1.42→1.25, LETKF 1.32→1.18, DEnKF 0.894→0.873; d=100 EnKF 2.94→2.23, DEnKF 2.15→1.89. |
| EnFF: training-free flow-matching filter, generalises bootstrap PF and EnKF; F2P flow; code Utah-Math-Data-Science | Transue, Chen, Takao & Wang, 2508.13313 | CONFIRMED | F2P = "filtering-to-predictive" path. |
| TAPNext++: AJ_RD PointOdyssey 23.3 vs CoTracker3 21.8 vs Track-On 9.9; RoboTAP 52.4 vs 51.8 vs 44.4; DAVIS AJ 66.6; occluded in-frame loss weight 0.2; lr 2e-5; 20K steps/dataset; 8 H100; roll augmentation; PointOdyssey 131 train videos | Jung et al., 2604.10582 | CONFIRMED | Speed: 5.23 ms worst-case latency (191 FPS) per frame at 1024 queries, H100, frame mode — "5.2 ms" is right. BootsTAPNext-B AJ_RD on PointOdyssey is only 0.6. |
| AnthroTAP: SMPL fits, ray-cast visibility, flow-consistency filtering; 1 day on 4 GPUs; beats self-training on much larger data | Kim et al., 2507.06233 | CONFIRMED | Abstract verbatim. |
| BootsTAP: DAVIS 61.3→67.4 (+6.1 AJ), Kinetics 57.2→62.5 (+5.3); ~15M videos; "best published size of a domain-adaptation gain ≈ +5 to +6 AJ" | Doersch et al., 2402.00847 | **PARTLY — the gain attribution is wrong** | The 61.3→67.4 numbers are "surpassing previous results" (previous best TAPIR → BootsTAPIR, which also adds model capacity and longer training). The paper's own controlled ablation (Table 3c, "full-kubric-only": same architecture and schedule, no self-training) shows self-training on real video adds only **+1.2 AJ on DAVIS and ≈+2 AJ on Kinetics**. 15M 24-frame clips confirmed (from the paper itself). |
| Learning Enhanced Ensemble Filters: set transformer maps ensemble + obs to analysis; beats LETKF on L96, KS (and L63) [S] | Bach, Baptista, Calvello, Chen & Stuart, 2504.17836 | PARTLY | Abstract: measure neural mapping implemented with a set transformer; superior RMSE "relative to leading methods" on **Lorenz-96 and Kuramoto–Sivashinsky**; L63 not in the abstract. Accepted J. Comput. Phys. |
| Guided Deformation Prior ~2.4–2.7 cm Dcorr for Shirt and Top folding (lit_cloth_occlusion.md) | 2405.10934 | CONFIRMED | 2.36 and 2.65. |

---

## 3. Literature on learned correction of a filter's output (our next experiment)

All ids below were resolved (arXiv API or Crossref) and the quoted numbers were read in the paper text unless marked.

| Paper | What is learned, on what | Reported gain | How train/test mismatch is handled | Failure modes reported |
|---|---|---|---|---|
| **FlowEF** — Chen & Thiéry 2026, arXiv 2609.28015 | Conditional flow matching maps the baseline filter's forecast ensemble to an analysis ensemble; conditioned on forecast ensemble, the baseline's own analysis ensemble and y. Trained on tuples {X_f, X_a, y, x_true} **generated by running the classical baseline filter**; "constructing the training tuple at time t does not require a FlowEF analysis at time t−1". | L96 d=40, N=30: RMSE EnKF 1.42→1.25 (−12%), ETKF 1.41→1.24, LETKF 1.32→1.18 (−11%), **best-tuned DEnKF 0.894→0.873 (−2%)**. d=100: EnKF 2.94→2.23 (−24%), DEnKF 2.15→1.89 (−12%). Also KS (d=128) and 64×64 Kolmogorov flow. | Evaluated in a **one-step framework**: every method receives the forecast ensemble from the *baseline* filter's own cycle and returns an analysis for that time (Remark 2) — the learned output is not fed back, so the input distribution at test time equals training. Data split: one long trajectory, three **disjoint time windows** (10,000 train / 2,000 val / 2,000 test) after spin-up; baseline inflation/localisation tuned on val *before* training; a post-hoc inflation factor tuned on val; 10 seeds. | Trained per baseline and per system (no transfer); needs simulated truth, so accuracy depends on the training distribution matching deployment; coverage stays below nominal; gains shrink to ~2% against a well-tuned baseline in low dimension. |
| **Farchi, Laloyaux, Bonavita & Bocquet 2021**, QJRMS, doi:10.1002/qj.4116, arXiv 2010.12605 | NN learns model error from **4D-Var analysis increments** (filter output as proxy target), 2-layer QG model with perturbed parameters; correction added to the resolvent (after each model step). | Hybrid model better forecasts up to ~16 days; using the hybrid inside DA cuts **analysis RMSE by up to ~25%**. Online weak-constraint 4D-Var does better still (analysis RMSE ≈0.07, "room for improvement" for offline). | 18 independent trajectories: **1 train, 1 validation, 16 test**; large validation set used to detect overfitting (some overfitting for large CNN models). Small/linear NNs (1 layer, 8 nodes) were enough; database length mattered little. | **Proxy-target bias**: NN predicts the *analysis increments* well (normalised test MSE 17%) but the *true model error* poorly (68.5%): "the NN is able to predict the correct model error patterns but the scaling is incorrect". Training targets that come from the filter inherit the filter's errors. |
| **Farchi, Bocquet, Laloyaux, Bonavita & Malartic 2021**, arXiv 2107.11114 (J. Comput. Sci.) | Resolvent correction (RC, applied to the output of a model step) vs tendency correction (TC, inside the dynamics); offline vs online learning; two-scale Lorenz. | Forecast skill RC ≈ TC; **in cycled DA, TC significantly beats RC**. Online learning beats offline-from-analysis after 128–256 cycles and converges to "almost as accurate as if trained offline with the truth". | Offline-from-truth used as the ceiling. | RC degrades when used inside the cycle because it assumes linear error growth over the step — i.e. a correction trained in one setting misbehaves when re-inserted in the loop. |
| **Brajard, Carrassi, Bocquet & Bertino 2021**, Phil. Trans. A, doi:10.1098/rsta.2020.0086, arXiv 2009.04318 | EnKF analyses of a truncated model → NN emulates the unresolved term (model error) → hybrid model. L2S and MAOOAM. | Hybrid beats truncated model up to ~4 MTU in L2S; better attractor. | — | Hybrid trained on **perfect observations is significantly better than one trained on DA output**, especially for fast variables; observation noise barely matters, low-pass filtering of analyses gives little. |
| **Bonavita & Laloyaux 2020**, JAMES, doi:10.1029/2020MS002232; **Farchi et al. 2025** IFS hybrid, QJRMS doi:10.1002/qj.4934, arXiv 2403.03702 | NN trained offline on operational IFS analyses and analysis increments, then inserted in 4D-Var and further trained online. | "Pre-trained NN already provides a reliable model error correction ... reduced forecast errors in many conditions"; online training improves further. (Abstract level only; B&L20 content not read.) | Offline pre-train then online fine-tune inside the cycle. | — |
| **Watt-Meyer et al. 2021**, GRL, doi:10.1029/2021GL092555; **Kwa et al. 2022**, arXiv 2211.11820 | Random forest / NN on nudging tendencies, coupled online to FV3GFS. | Kwa et al.: time-mean pattern errors −6 to −25%; coupled runs stable for a year. | Coupled (closed-loop) evaluation. | Kwa et al.: "ML-corrected simulations develop **other biases** ... of comparable amplitude" — a correction trained open-loop shifts the error elsewhere once in the loop. |
| **Gregory et al. 2023**, JAMES, doi:10.1029/2023MS003757, arXiv 2304.03832 | CNN predicts sea-ice DA increments from forecast state + tendencies. | Skill above climatological increment in all seasons (offline only). | — | Not tested online. |
| **Rasp & Lerch 2018**, MWR, doi:10.1175/MWR-D-18-0187.1, arXiv 1805.09091 | NN post-processing of ensemble mean/SD (+ auxiliary predictors, station embeddings) → predictive distribution, trained with **CRPS** (the proper score matching the evaluation). | 2-m temperature, 537 German stations: raw ensemble CRPS 1.16 → best NN 0.82 / 0.78 (−29% / −33%); EMOS-global alone −13%; NN beats best benchmark (boosted local EMOS) by ~3%. | **Temporal hold-out**: train 2007–2015 (or 2015 only), test on the full calendar year 2016 never used in training; early stopping on a 20% split *of the training years*; 10-network ensembles average out initialisation variance. | Dropout and weight decay did not help; extra hidden layers did not help (overfitting); a large part of the gain is just a global linear recalibration (EMOS). |
| **Grönquist et al. 2021**, Phil. Trans. A, arXiv 2005.08748 | Deep nets post-process a subset of ensemble trajectories. | CRPS improved by >14% (abstract). | — | — |
| **RTSNet**, Revach et al., arXiv 2110.04717 / **KalmanNet** 2107.10043 | Learned gains inside the RTS / KF structure. | Beats model-based smoothers under model mismatch (abstract); low-dimensional benchmarks. | — | — |
| **Learning Enhanced Ensemble Filters** (MNMEF), Bach et al., arXiv 2504.17836 | Set-transformer analysis map from (ensemble, y), mean-field inductive bias; fine-tune a few parameters per ensemble size. | Lower RMSE than leading methods on L96 and KS (abstract). | — | — |
| Stacked generalisation, Wolpert 1992, doi:10.1016/S0893-6080(05)80023-1 | Second-level model trained on **out-of-fold** predictions of first-level models. | — | Classic statement of why the second stage must see first-stage outputs on data the first stage was not fit to. | In-sample first-stage outputs are optimistically accurate, so the second stage learns too small a correction. |

**What this literature says for our refiner (summary).**
1. Learned correction of filter/forecast output works and is routine in NWP: typical gains 10–30% against a raw or
   weakly-tuned baseline, but only **~2–3% against a well-tuned baseline** (FlowEF vs DEnKF at d=40; Rasp & Lerch NN
   vs boosted EMOS). Gains grow when the baseline has a structural deficit (FlowEF d=100, rank-deficient ensembles:
   −12% against the best baseline). Our filter has a known structural deficit (common-mode carried-motion drift), so
   the d=100 regime is the closer analogue, but there is no cloth/tracking precedent.
2. **Train/test mismatch is avoided in two ways**: (a) open-loop post-processing — the corrected output is *not* fed
   back into the filter (FlowEF's evaluation, Rasp & Lerch, all NWP post-processing); (b) if fed back, train
   online/in-the-loop (Farchi 2021b, Farchi 2025) because offline-trained corrections inserted in the cycle degrade
   (RC vs TC) or move the bias elsewhere (Kwa et al.). → Run the refiner open-loop first.
3. **Split by independent trajectories/periods, never by frames**: FlowEF (disjoint windows of one long run), Farchi
   (separate trajectories), Rasp & Lerch (separate year). For us: split by garment/clip, and the filter outputs used as
   refiner inputs must come from motion models that never saw those clips (out-of-fold, Wolpert 1992) — exactly the
   plan in DEEP_RESEARCH_REPORT.md rank 1.
4. **Targets**: train on truth where available. Brajard and Farchi show that filter-derived targets (analyses,
   increments) give a correction with the right pattern but wrong amplitude. We have sim truth; on VR we also have truth,
   so no proxy-target problem — but the sim→VR shift is the analogue of FlowEF's stated limitation.
5. **Capacity**: small models suffice and big ones overfit (Farchi: 1-layer, 8 nodes best; Rasp & Lerch: no gain from
   extra layers; ensembles of 10 nets stabilise). Train with the evaluation metric (Rasp & Lerch use CRPS; ours is mean
   Euclidean, not MSE).

---

## 4. Decision-relevant corrections

1. **BootsTAP gain is overstated (affects generative/trackers report R3 "fine-tune TAPNext++", and DEEP_RESEARCH_REPORT
   rank 4).** The "+5 to +6 AJ from domain data" is previous-SOTA → BootsTAPIR, which also adds capacity and training
   length. The same-architecture ablation shows real-video self-training adds **+1.2 AJ (DAVIS), ≈+2 AJ (Kinetics)**.
   The literature precedent for a tracker fine-tune gain is therefore ~1–2 AJ from untargeted real data; the case for
   R3 must rest on the cloth-specific failure (AnthroTAP-style targeted labels), not on BootsTAP's size.
2. **Multi-model ensemble rationale (theory rank 2).** Hagedorn et al. 2005 do not give ρ + (1−ρ)/M and attribute
   multi-model gains mainly to **consistency/reliability**, not bias cancellation. The formula is generic and assumes
   random, equal-variance errors; checkpoints trained on the same data will likely have ρ near 1 for systematic drift.
   The planned "measure ρ first" gate is the right protection; do not quote Hagedorn for the size of the gain.
3. **Six wrong identifiers in lit_filtering_theory.md** (EnKS 2000 DOI, QCEFF DOI, Daum–Huang 2007 DOI, Wyffels & Campbell
   DOI, RBMCDA DOI, FlowDAS arXiv id) — corrected values in §1a. None changes a conclusion, but they must be fixed
   before quoting externally.
4. **Smoother bridge argument (theory rank 1)**: maths confirmed, but the "removes the bias completely even when all
   members are wrong" statement needs two qualifiers — the reappearance correction is multiplied by the gain
   P/(P+R), and β_s is a *regression on ensemble anomalies*, so it is only large if the ensemble spread of the hidden
   particle actually grows during the hidden stretch. If all members carry the same drift with little spread, the EnKS
   back-propagates little. The post-hoc "bridge on logged means" test sidesteps this (it imposes β_s directly) — so it
   measures the ceiling, not what an EnKS would do with our ensemble.
5. **EnSF / score filters**: confirmed that EnSF was only tested with full (arctan) observation of every component and
   that the authors list partial observations as future work — supports keeping EnSF unranked.
6. **SDA likelihood formula** has A Γ Aᵀ, not Γ (only matters if implemented).
7. **Learned refiner (next experiment)**: literature supports it, with expected gains of a few percent against a tuned
   filter unless the deficit is structural; it should be (i) evaluated open-loop first, (ii) trained on out-of-fold
   filter outputs split by clip, (iii) small, (iv) trained on the evaluation metric, (v) checked for "bias moved
   elsewhere" (per-garment and per-hidden-age breakdown), as Kwa et al. found in climate models.
8. All VR-Folding SOTA numbers (GarmentTracking 3.88, Guided Deformation Prior 2.36, GaPT-DAR 3.85), CDCPD2 eq. 23,
   OcclusionFusion hidden-node table, BiFold colour claim, ClothAtlas, FlowEF, EnFF, TAPNext++, AnthroTAP numbers are
   **confirmed** exactly. ClothAtlas has two p90 figures from two protocols (25.6 vs 36.1 mm; 24.8 vs 35.5 mm).
