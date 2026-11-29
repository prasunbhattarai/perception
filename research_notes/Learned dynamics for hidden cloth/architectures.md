# Learned-dynamics architectures for hidden (occluded) cloth over long horizons (2018–2026)

Scope note: I read the full text (HTML) of ParticleFormer, HOOD, ContourCraft, VCD, ClothTransformer and PGND. MeshPriorDiT, Extended Short/Long-Range Mesh Learning, Garnier et al., EqCollide, LayersNet, the Hamiltonian GNS paper and MeshGraphNets are cited from abstracts or search snippets only. Each of those is marked **[abstract/snippet only]**. No paper I found measures error on occluded parts specifically, or "wrong-layer" error. Every number below is full-state or visible-state rollout error. I went over the ~15-call budget (17 calls).

## Q1. Which architecture families report the best long-horizon accuracy on cloth and garments, and why?

### Takeaway
The strongest recent long-horizon cloth results come from (a) mesh-aware models with long-range propagation: hierarchical/multiscale GNNs (HOOD) and latent-token transformers over mesh plus collision tokens (ClothTransformer, 2026), and (b) particle-to-grid hybrids for partially observed real cloth (PGND, 2025). Both beat point-only GNNs (GBND), and PGND beats a particle-only ablation. ParticleFormer's gains over GBND come mostly from its training loss (Chamfer + Hausdorff, 5-step unroll), not from long-range reasoning. It is Markov (current state only) and uses no mesh structure.

### Cited Findings
**ParticleFormer** (Huang, Chen, Zhang, Sun, Schwager; CoRL 2025, PMLR v305), [arXiv 2506.23126](https://arxiv.org/html/2506.23126v4), [PMLR](https://proceedings.mlr.press/v305/huang25c.html), [project page](https://suninghuang19.github.io/particleformer_page)
- Architecture: full self-attention over all object and end-effector particles, with no predefined interaction graph or distance adjacency. It has 3 Transformer encoder layers, no positional encodings, and a shared decoder that outputs per-particle displacement.
- Input is the current state, action and material only. No multi-frame history is described.
- Trained with a hybrid Chamfer + differentiable-Hausdorff loss, autoregressively unrolled for k=5 steps.
- Cloth (single-material, Table 2): MSE 0.00160 vs 0.00182 (Chamfer-only ablation) vs 0.00194 (GBND). CD+HD 0.488 vs 0.527 vs 0.664.
- Cloth Gathering (Table 1): MSE 0.0023 vs 0.0042 vs 0.0076 (GBND). CD+HD 0.484 vs 0.749 vs 0.886.
- The Chamfer-only ablation has slightly better CD than the full model on both cloth tasks.
- GBND improves as TopK neighbours rise from 5 to 15.
- No code repo is linked in the paper ("coming soon").

**PGND: Particle-Grid Neural Dynamics** (K. Zhang, B. Li, K. Hauser, Y. Li; arXiv June 2025), [arXiv 2506.15680](https://arxiv.org/html/2506.15680v2), [project](https://kywind.github.io/pgnd)
- Architecture: a PointNet encoder over particles feeds an MLP that predicts velocity on a fixed spatial grid (radius 0.2 m pooling). A B-spline grid-to-particle step and Euler integration follow. History h=2, rollout K=5, MSE loss.
- Real cloth, 3-second horizon, in metres:

  | Method | MDE | CD | EMD |
  |---|---|---|---|
  | **PGND** | **0.045** | **0.043** | **0.022** |
  | Particle-only ablation (no grid) | 0.059 | 0.051 | 0.029 |
  | GBND | 0.077 | 0.083 | 0.035 |
  | MPM physics | 0.176 | — | — |

- The paper argues GNNs are fragile under partial observation. Trained with a random number of camera views (1–4), PGND has lower error than GBND at every view count and degrades less as views drop.

**ClothTransformer** (Y. Zhang, Y. Shao, W. Ouyang, Y. Lan, Z. Liang, C. Wu, X. Xu, X. Pan; arXiv May 2026, v5 July 2026, listed as a NeurIPS 2026 poster), [arXiv HTML](https://arxiv.org/html/2605.27852v5), [NeurIPS listing](https://neurips.cc/virtual/2026/poster/151474), [project](https://yucrazing.github.io/clothtransformer/)
- Architecture:
  - Mesh vertices (position + velocity, passed through a 2-layer GNN) and collision-triangle tokens are compressed into K=1024 learnable latent tokens via cross-attention.
  - Dynamics are modelled autoregressively in latent space, with multi-frame past latents and block-causal masking (not Markov).
  - A differentiable CCD module is added.
- Dataset: about 493k penetration-free frames.
- Robotic manipulation, mean vertex error (MVE) in cm: 14.91 vs SOTA hierarchical GNN (HOOD/ContourCraft-style) 59.42, MAT 66.63, LayersNet 69.54. About 4× lower error.
- Human garment 6.92 cm; diverse object collision 9.03 cm.
- Error stays about 10.9 cm at 60, 120 and 240 frames on typical collision sequences.
- Self-collision rate is still 11.43% (robotic) and 9.79% (human garment).
- No history-length ablation. No code link seen.

**MeshGraphNets** (Pfaff, Fortunato, Sanchez-Gonzalez, Battaglia; ICLR 2021), [arXiv 2010.03409](https://arxiv.org/pdf/2010.03409) **[snippet only]**
- On FlagSimple/FlagDynamic, rollouts "decohere after the first 50 steps" because cloth is chaotic, so RMSE-50 is the main metric.
- GNS + mesh-pos (particle-only, no mesh edges) "was not able to produce stable rollouts" on FlagSimple.
- I did not retrieve the exact RMSE table.

**Graph/mesh transformers vs MGN** **[snippet only]**
- Garnier et al., "Training Transformers for Mesh-Based Simulations" (2025), [arXiv 2508.18051](https://arxiv.org/html/2508.18051v1): the largest model beats MeshGraphNet by 52% on all-rollout RMSE. Not confirmed to be cloth.
- Message Passing Transformer, [arXiv 2406.06060](https://arxiv.org/pdf/2406.06060): reports Flag 1-step / 50-step / all-step RMSE vs MGN. The numbers were truncated.

**MeshPriorDiT** (Z. Wang, J. Hu, S. Su, H. Huang, M. Shi, J. Gao, S. Feng; arXiv Aug 2026), [arXiv 2608.26766](https://arxiv.org/abs/2608.26766) **[abstract only]**
- An action-conditioned mesh GNN predicts a multi-step prior. A Residual DiT trained with conditional flow matching adds the residual, conditioned on history, actions and the prior.
- Over 15-step rollouts on 3 cloth manipulation tasks: −43.42% global MSE vs GNN-only and −75.03% vs DiT-DDPM.

**Long-range propagation in hierarchical GNNs** **[snippet only]**
- Hamiltonian GNS, [arXiv 2511.08185](https://arxiv.org/pdf/2511.08185): on a "Sphere Cloth" task the first-order MeshGraphNets baseline misses a mode under autoregressive rollout.
- MultiScale MeshGraphNets, [arXiv 2210.00612](https://arxiv.org/pdf/2210.00612): not fetched.

**Equivariant models**
- No E(3)/SE(3)-equivariant GNN with long-rollout cloth results was found.
- SEGNN-type models improve accuracy on 3D fluids ([arXiv 2304.00150](https://arxiv.org/pdf/2304.00150), [2305.15603](https://arxiv.org/pdf/2305.15603)).
- EqCollide ([arXiv 2506.05797](https://arxiv.org/html/2506.05797v1)) is an equivariant neural-field simulator for deformable collisions, not cloth-specific **[snippet only]**.
- LayersNet ([arXiv 2305.10418](https://ar5iv.labs.arxiv.org/html/2305.10418)) uses a rotation-equivariant transformation in a transformer for multi-layer garments. It performs worst in ClothTransformer's robotic table (69.54 cm).

**Video / pixel world models**
- DINO-WM is the worst baseline on cloth in ParticleFormer (CD+HD 1.425 vs 0.488), [arXiv 2506.23126](https://arxiv.org/html/2506.23126v4).

### Inferences
- The user's ParticleFormer is the full-attention, Markov, point-only variant. The literature's long-horizon gains come from adding mesh/collision structure, multi-scale or latent global mixing, and history. ParticleFormer has none of these. Its published advantage over GBND is in a 5-step-unroll, Chamfer/Hausdorff regime, not long-horizon hidden-region prediction.
- The user trained with one-step MSE. ParticleFormer's own paper uses a 5-step unroll, and HOOD, ClothTransformer and PGND all use 5-step curricula. Multi-step unroll training is a low-cost change that every strong method shares. This may matter more than extra data, consistent with the user's ~1.5% gain from doubling data.
- PGND's grid head is the only design found that is explicitly argued and measured to be robust to partial observations. Its gain over particle-only is 24% on MDE on cloth. That is the closest available proxy for "hidden-part" accuracy.

### Gaps
- No paper reports error on occluded vertices, error vs time-hidden, or error vs distance-to-visible. All metrics are over the whole object or visible point cloud.
- Exact MeshGraphNets Flag RMSE values were not retrieved.
- BSMS-GNN, DPI-Net and GNS-on-cloth numbers were not retrieved.
- No neural-operator (FNO/GINO) cloth long-rollout results were found.
- No equivariant-GNN cloth benchmark exists in what I found.

## Q2. Mesh-aware vs particle-only attention: do mesh/geodesic edges plus collision edges help with layered cloth and wrong-layer errors?

### Takeaway
Yes, consistently. Explicit mesh connectivity is the largest single factor in the cloth ablations found (VCD), and particle-only GNS without mesh edges is unstable on flags (MGN). Distance-only neighbourhoods are exactly what lets dynamics "leak" across layers that are close in space but far apart on the surface, which matches the user's wrong-layer failure mode.

### Cited Findings
**VCD: Learning Visible Connectivity Dynamics for Cloth Smoothing** (X. Lin, Y. Wang, Z. Huang, D. Held; CoRL 2021, PMLR 164), [ar5iv 2105.10389](https://ar5iv.labs.arxiv.org/html/2105.10389), [PMLR](https://proceedings.mlr.press/v164/lin22a.html), [site](https://sites.google.com/view/vcd-cloth)
- Graph: "nearby/collision" edges within R=0.045 m are rebuilt every step. "Mesh" edges are inferred by an edge-classifier GNN (0.91 validation accuracy) and fixed during a rollout.
- Ablation, normalized improvement after 10 actions:

  | Variant | Score |
  |---|---|
  | Full | 0.778 |
  | No edge GNN, dynamic nearby edges | 0.531 |
  | No edge GNN, fixed nearby edges | 0.599 |
  | Edge GNN removed at test | 0.259 |
  | FleX simulator in the loop | 0.616 |

- Mesh-edge inference matters more than having a "true" physics simulator.
- History of 4 past velocities shown in visualizations. No quantitative rollout error.

**MeshGraphNets**, [arXiv 2010.03409](https://arxiv.org/pdf/2010.03409) **[snippet only]**
- Particle-only GNS + mesh-pos failed to produce stable cloth rollouts. MGN uses mesh-space edges plus world-space edges (collision radius).

**MEDOR** (Z. Huang, X. Lin, D. Held; RSS 2022), [arXiv 2206.02881](https://arxiv.org/abs/2206.02881), [RSS](https://www.roboticsproceedings.org/rss18/p011.html)
- Reconstructs the full mesh, including occluded parts, from a single depth image using a GarmentNets-style canonicalization with self-supervised test-time optimization. It then runs a mesh-based dynamics model for planning.
- Reported to improve over VCD-style visible-only dynamics for flattening and canonicalization **[abstract-level; numbers not retrieved]**.

**Extended Short- and Long-Range Mesh Learning** (A. Liu, K. Hu, C. Mo, C. Li, Z. Wang; arXiv Apr 2025), [arXiv 2504.11763](https://arxiv.org/abs/2504.11763) **[abstract only]**
- Combines Laplacian-smoothed dual message passing (short-range) with Geodesic Self-Attention, i.e. geodesic-distance embeddings in attention (long-range).
- Claims SOTA with fewer layers. No numbers were seen.

**ParticleFormer's own ablation**, [arXiv 2506.23126](https://arxiv.org/html/2506.23126v4)
- GBND error depends on MaxDist and TopK on cloth, with full connection compared too. Distance-only graphs are sensitive to radius choice.

### Inferences
- In a folded T-shirt, the top and bottom layers sit within a few mm of each other. Euclidean full attention (ParticleFormer) has no way to tell "same layer, adjacent on surface" from "other layer, adjacent in space". That is a plausible mechanism for the ~60% wrong-layer share.
- The user already has a fixed 225-particle template, so the mesh topology is known. Two additions are cheap:
  - Mesh/geodesic edges, as a geodesic-distance attention bias à la GSA or MGN mesh edges.
  - Separate typed collision edges between layers, as in MGN world edges or ContourCraft world edges.
- VCD's big drop without mesh edges (0.778 → 0.531/0.599) is the most direct evidence.

### Gaps
- No ablation found isolates mesh edges vs distance edges on multi-layer folded garments with a layer-assignment metric.
- No paper tests geodesic attention bias inside a particle transformer like ParticleFormer.

## Q3. Architectures that explicitly model layer contact / self-collision, and garment-specific learned simulators

### Takeaway
HOOD does not model garment–garment contact. ContourCraft adds typed cloth–cloth "world edges" and an intersection-contour loss, which cuts inter-layer penetrations by about 98% vs HOOD. ClothTransformer adds collision tokens and differentiable CCD but still has about 10% self-collision. Explicit, typed contact edges plus a layer-ordering loss are the established recipe against layer crossing.

### Cited Findings
**HOOD** (A. Grigorev, B. Thomaszewski, M. J. Black, O. Hilliges; CVPR 2023), [arXiv 2212.07242](https://arxiv.org/html/2212.07242v3), [CVPR PDF](https://openaccess.thecvf.com/content/CVPR2023/papers/Grigorev_HOOD_Hierarchical_Graphs_for_Generalized_Modelling_of_Clothing_Dynamics_CVPR_2023_paper.pdf), [code/project](https://dolorousrtur.github.io/hood/)
- Architecture: MeshGraphNets-based with a 3-level UNet-like hierarchy, 15 message-passing steps, and body edges to the nearest body vertex. Self-supervised physics losses; autoregressive curriculum up to 5 steps; input is current position and velocity.
- Ablation (dress, 12K vertices):

  | Model | Steps / radius | fps | Loss |
  |---|---|---|---|
  | HOOD (hierarchical) | 15 / 48 | 7.27 | 1.48 |
  | Fine15 | 15 / 15 | 6.65 | 2.92 |
  | Fine48 | 48 / 48 | 2.45 | 1.43 |

- The hierarchy gives near-48-hop accuracy at 15-step cost, because stretching waves create "quasi-global and immediate long-range coupling".
- Limitation: no garment–garment interactions, so self-penetrations occur.
- The only comparison with SOTA methods is a perceptual study.

**ContourCraft** (A. Grigorev, G. Becherini, M. J. Black, O. Hilliges, B. Thomaszewski; SIGGRAPH 2024), [arXiv 2405.09522](https://arxiv.org/html/2405.09522v2), [MPI page](https://is.mpg.de/publications/10-1145-3641519-3657408)
- Architecture:
  - HOOD-based, 15 message-passing steps, latent size 128.
  - Cloth–cloth world edges link a node to the nearest vertex of a nearby triangle (projection inside face, distance < ε).
  - Edges are typed repulsive vs non-repulsive, using intersection contours.
  - Cubic repulsion within 1 mm, plus an intersection-contour loss.
- Average penetrating triangle pairs per frame:

  | Method | 2 garments | 3 garments | 5 garments | Average |
  |---|---|---|---|---|
  | HOOD | 1347 | 5673 | 38480 | 8796 |
  | Only-repulsive | — | — | — | 4424 |
  | w/o IC loss | — | — | — | 391 |
  | **ContourCraft** | **55.9** | **126.6** | **481.2** | **150** |

- Realism rating: 4.15 vs HOOD 2.78 vs CLO3D 4.29.
- No code link in the paper version I read.

**ClothTransformer**, [arXiv 2605.27852](https://arxiv.org/html/2605.27852v5)
- Collision-triangle tokens from the lookahead frame plus differentiable CCD.
- Self-collision rate is still 11.43% (robotic manipulation) and 9.79% (human garment), even at SOTA error.

**LayersNet** ("Towards Multi-Layered 3D Garments Animation", ICCV 2023), [ar5iv 2305.10418](https://ar5iv.labs.arxiv.org/html/2305.10418) **[snippet only]**
- Patch-level transformer for multi-layer garments.

**SNUG, SSCH, GarmentNets dynamics**
- Only referenced as baselines (HOOD's perceptual study). No numbers were retrieved.

### Inferences
- ContourCraft's ablation ordering is a concrete design path for the wrong-layer problem: typed world edges, then repulsive/non-repulsive typing, then a contour loss. The user's filter could borrow the typed inter-layer edges plus a layer-ordering penalty (sign of the signed distance to the facing triangle) even without full intersection contours.
- Even the best learned models still show about 3–11% self-collision. A physics/PBD collision projection after the learned step stays useful, which supports keeping the PBD component of the blend.

### Gaps
- ContourCraft's ε (world-edge radius) is not stated in the main text.
- ContourCraft's code URL was not confirmed. The HOOD repo hosts HOOD.
- No numbers were found for GarmentNets dynamics or SNUG on self-collision.

## Q4. Long temporal context vs Markov one-step models

### Takeaway
Every strong cloth model found trains with multi-step autoregressive rollouts (5 steps). Several use explicit history: PGND h=2, VCD 4 velocities, ClothTransformer multi-frame block-causal latents, MeshPriorDiT conditioned on history. None publishes a clean history-length ablation on cloth. The evidence is therefore architectural consensus, not a measured gain.

### Cited Findings
- **ParticleFormer** is Markov (current state only) with a 5-step unroll loss, [arXiv 2506.23126](https://arxiv.org/html/2506.23126v4).
- **HOOD** uses current position and velocity, with a curriculum up to 5 steps, [arXiv 2212.07242](https://arxiv.org/html/2212.07242v3).
- **PGND** uses history h=2 and rollout K=5. Its history ablation was in a truncated appendix and was not retrieved, [arXiv 2506.15680](https://arxiv.org/html/2506.15680v2).
- **ClothTransformer** stacks multi-frame past latents with block-causal masking and a rollout curriculum to 5 steps. Error is flat at about 10.9 cm across 60, 120 and 240 frames on typical sequences. No history ablation, [arXiv 2605.27852](https://arxiv.org/html/2605.27852v5).
- **VCD** uses the past m velocities (4 shown), [ar5iv 2105.10389](https://ar5iv.labs.arxiv.org/html/2105.10389).
- **MeshPriorDiT** conditions a flow-matching residual on historical states over 15-step rollouts: −43% vs GNN-only, [arXiv 2608.26766](https://arxiv.org/abs/2608.26766) **[abstract only]**.
- **MeshGraphNets** says cloth rollouts decohere after about 50 steps, so evaluation beyond that is chaotic, [arXiv 2010.03409](https://arxiv.org/pdf/2010.03409) **[snippet only]**.

### Inferences
- The user's hidden-error growth from 0.44 (1–5 frames) to 1.48 (31+ frames) matches the generic compounding of one-step-MSE-trained models. Multi-step unroll training (k≈5) plus 2–4 frames of history is the standard fix in all the strong models above.
- In a filter, history can also be provided by the ensemble state rather than by the network.
- For hidden regions where error is irreducible, a generative residual (flow matching/diffusion, as in MeshPriorDiT) gives ensemble diversity. That suits an EnKF better than a deterministic mean.

### Gaps
- No controlled history-length ablation on cloth was found.
- No study evaluates learned dynamics specifically inside a Kalman/ensemble filter under occlusion.

## Code links summary
- HOOD: https://dolorousrtur.github.io/hood/ (code and models stated available)
- PGND: https://kywind.github.io/pgnd (project page; repo not confirmed)
- ParticleFormer: https://suninghuang19.github.io/particleformer_page ("coming soon" at publication)
- ClothTransformer: https://yucrazing.github.io/clothtransformer/ (repo not confirmed)
- VCD: https://sites.google.com/view/vcd-cloth
- ContourCraft: project page listed as dolorousrtur.github.io/contourcraft per [MPI](https://is.mpg.de/publications/10-1145-3641519-3657408) (not verified)
