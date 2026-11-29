# Label-free correspondence on deforming surfaces: intrinsic maps, optimal transport, graph matching (for re-ID and the in-plane sliding ambiguity in an ensemble cloth filter)

Scope note: "Cited Findings" lists claims from the papers and library pages. "Inferences" is my own reasoning. Anything marked **[own calc]** comes from a small CPU-only numpy script (`gw_slip.py`, kept in the session scratchpad, not in the repo). Nothing was run on a GPU.

---

## 1. Intrinsic shape correspondence (functional maps, LB eigenfunctions, HKS/WKS, geodesic matrices, partial functional maps): do they hold up under the partial visibility and folding of cloth?

### Takeaway
Intrinsic methods are invariant to isometric deformation, and that cuts both ways for cloth. Folding a sheet leaves its intrinsic geometry unchanged (which is good), but a flat sheet's intrinsic geometry is featureless: it has no Gaussian curvature. So in the interior, HKS, WKS and LB-based descriptors can only encode distance to the free edges and corners, plus the rectangle's reflection symmetries. They cannot resolve an in-plane slip of an interior patch. Partial functional maps deal with partial views, but they still need intrinsic features, and an interior patch of cloth has none.

### Cited Findings
- **Functional maps.** Ovsjanikov, Ben-Chen, Solomon, Butscher, Guibas, "Functional maps: a flexible representation of maps between shapes", ACM TOG 31(4), SIGGRAPH 2012. A map is represented as a linear operator between function spaces, written in a truncated Laplace–Beltrami (LB) eigenbasis, so it becomes a small matrix C (k×k). Descriptor preservation, landmark constraints and commutativity with the LB operator are all *linear* in C, and the basic method is "a single linear solve". It was state of the art on an isometric benchmark at the time. — [PDF](https://people.csail.mit.edu/jsolomon/assets/fmaps.pdf); [dblp](https://dblp.uni-trier.de/rec/journals/tog/OvsjanikovBSBG12.html)
  - Standard objective (in the paper's form): C* = argmin_C ‖C A − B‖²_F + λ‖C Λ_1 − Λ_2 C‖²_F. Here A and B are descriptor coefficients in each eigenbasis and Λ are diagonal LB eigenvalue matrices. A point map is then recovered by nearest neighbour between the rows of Φ_2 C and Φ_1. — same PDF
- **Heat Kernel Signature (HKS).** Sun, Ovsjanikov, Guibas, "A Concise and Provably Informative Multi-Scale Signature Based on Heat Diffusion", Computer Graphics Forum 28 (SGP 2009), pp. 1383–1392. HKS(x,t) = k_t(x,x) = Σ_i e^{−λ_i t} φ_i(x)². It is isometry-invariant and multi-scale. The paper uses the small-t expansion k_t(x,x) = (4πt)^{-1} Σ a_i t^i, where the first correction a_1 is proportional to scalar (Gaussian) curvature, so at small scale HKS is a curvature descriptor. — [PDF](https://geometry.stanford.edu/lgl_2024/papers/sog-hks-09/sog-hks-09.pdf); [Wikipedia summary](https://en.wikipedia.org/wiki/Heat_kernel_signature)
- **Wave Kernel Signature (WKS).** Aubry, Schlickewei, Cremers, "The Wave Kernel Signature: A Quantum Mechanical Approach to Shape Analysis", ICCV Workshops 2011. It replaces heat diffusion with the Schrödinger equation, WKS(x,e) ∝ Σ_i φ_i(x)² exp(−(e − log λ_i)²/2σ²), and was introduced to fix HKS's poor feature localisation and its over-weighting of low frequencies. — [PDF](https://cvai.cit.tum.de/_media/spezial/bib/aubry-et-al-4dmod11.pdf)
- **Deep functional maps.** Litany, Remez, Rodolà, A. Bronstein, M. Bronstein, "Deep Functional Maps: Structured Prediction for Dense Shape Correspondence", ICCV 2017, pp. 5659–5667. A residual network learns dense descriptors. A differentiable functional-map layer turns them into a soft map. Training is on the map structure rather than on per-point labels. Reported as accurate on benchmarks that include real scans, topological noise and partiality. — [CVF](https://openaccess.thecvf.com/content_iccv_2017/html/Litany_Deep_Functional_Maps_ICCV_2017_paper.html); [arXiv 1704.08686](https://arxiv.org/abs/1704.08686)
- **Partial functional maps.** Rodolà, Cosmo, M. Bronstein, Torsello, Cremers, "Partial Functional Correspondence", Computer Graphics Forum 36(1):222–236, 2017 (arXiv 1506.05274). The corresponding *part* becomes an optimisation variable, and the method looks for the largest, most regular (Mumford–Shah sense) part that minimises correspondence distortion. Its key observation is that for a part-to-whole map, the functional map matrix has a "slanted-diagonal" structure whose slope relates to the area ratio. — [EG digital library](https://diglib.eg.org/handle/10.1111/cgf12797); [arXiv PDF](https://arxiv.org/pdf/1506.05274v2.pdf)
- Follow-up, Litany, Rodolà, Bronstein, Bronstein, Cremers, "Fully Spectral Partial Shape Matching", CGF 36(2), 2017: does partial matching in the spectral domain without explicitly computing the unknown parts. — [PDF](https://cvai.cit.tum.de/_media/spezial/bib/litany-eg17.pdf)
- **Geodesic distance as an invariant.** Mémoli treats shapes as metric-measure spaces (geodesic distance + measure) and matches them by comparing their distance structure, which is the Gromov–Wasserstein approach (see §2). He also defined a spectral GW variant that compares heat kernels. — [Mémoli 2011, FoCM 11(4):417–487](https://link.springer.com/article/10.1007/s10208-011-9093-5); [spectral GW PDF](https://people.math.osu.edu/memolitechera.1/papers/dgw-spec-nordia-theo.pdf)
- **Library.** pyFM (Robin Magnet), `pip install pyfmaps`: TriMesh class, LB operator, descriptors, functional-map optimisation, ICP and ZoomOut refinement. CPU, numpy/scipy. — [docs](https://robinmagnet.github.io/pyFM); [PyPI](https://pypi.org/project/pyfmaps/)

### Inferences
- An inextensible cloth's intrinsic metric *is* the flat template metric for every fold state. Gaussian curvature K ≡ 0, so every interior point has the same small-t HKS, (4πt)^{-1}. HKS, WKS and LB eigenfunctions only differ between points through the boundary, i.e. through distance to free edges and corners at scales √t comparable to that distance. For a rectangle with Neumann boundary conditions the LB eigenfunctions are cos(πkx/a)·cos(πly/b). These are symmetric under the rectangle's reflections, so every intrinsic descriptor has at least a 4-fold (D2) ambiguity, or 8-fold for a square. The engineering consequence is that intrinsic descriptors are fold-invariant "distance to edges/corners" coordinates. They are not appearance features.
- The visible part is a *partial* shape. Its LB spectrum depends on where the occlusion boundary falls, and occlusion boundaries are not real cloth boundaries. Partial functional maps model this, but on a featureless flat patch there is nothing to lock onto.
- Folding also breaks the "observed geodesic = template geodesic" assumption. A geodesic measured on the *visible surface* of the cloth (e.g. on a depth-mesh) can short-circuit across a fold or a layer contact, or can get longer when part of the sheet is hidden. Template geodesics therefore only constrain observed geodesics **within one connected, singly-layered visible patch**. Across hidden regions, the measurable 3-D Euclidean distance gives only the one-sided bound ‖x_i − x_j‖ ≤ d_template(i,j).
- Verdict for the SDK: functional maps, HKS and WKS are **not** worth building as the primary correspondence engine for a flat-template cloth. A cheaper route gives the same information: compute "geodesic distance to each free edge/corner" directly from the template and use it as a feature in FGW (§2). Deep functional maps would only help if trained on textured or real cloth data, and that is no longer label-free in the spirit of F9.

### Gaps
- I found no paper that evaluates HKS, WKS or (partial) functional maps on *cloth* under heavy self-occlusion. The robustness verdict above is my inference from the zero-curvature argument, not a measured result.
- I did not verify the exact form of the HKS small-t coefficient (a_1 ∝ K) beyond the paper's statement that it relates to scalar curvature.

---

## 2. Optimal transport for matching: Sinkhorn, unbalanced OT, GW, FGW, partial GW. Objectives, and when GW can and cannot break the in-plane sliding ambiguity

### Takeaway
Linear OT (Sinkhorn or unbalanced) matches by *position or feature*. GW matches by *preserving pairwise distances*. GW is blind to any distance-preserving map between the visible set and a subset of the template, and an in-plane slip of a visible patch inside a larger sheet is exactly such a map. So pure (partial) GW using only visible-to-visible geodesics **cannot** break the slip, *even when the visible region touches the cloth boundary*. It breaks only once extra structure is added: a true free-edge or corner feature (FGW), an anchor with known identity (a gripper-held corner), a visible seam where a local slip would have to stretch the cloth, or appearance. Occlusion boundaries carry no information.

### Cited Findings
- **Entropic OT / Sinkhorn** (Cuturi, "Sinkhorn Distances: Lightspeed Computation of Optimal Transport", NeurIPS 2013): min_{P∈U(a,b)} ⟨C,P⟩ − ε H(P), with U(a,b) = {P ≥ 0 : P1 = a, Pᵀ1 = b} and H(P) = −Σ P_ij(log P_ij − 1). The solution is P = diag(u) K diag(v) with K = e^{−C/ε}, computed by alternating u ← a/(Kv), v ← b/(Kᵀu). — [arXiv 1306.0895](https://arxiv.org/abs/1306.0895); textbook treatment in Peyré & Cuturi, "Computational Optimal Transport", Foundations and Trends in ML 2019 — [arXiv 1803.00567](https://arxiv.org/abs/1803.00567)
- **Unbalanced OT** (Chizat, Peyré, Schmitzer, Vialard, "Scaling Algorithms for Unbalanced Optimal Transport Problems", Math. Comp. 87:2563–2609, 2018): the hard marginals are replaced by divergence penalties, min_P ⟨C,P⟩ + ε KL(P|a⊗b) + ρ₁ KL(P1|a) + ρ₂ KL(Pᵀ1|b). Solved by Sinkhorn-like diagonal scaling, with updates of the form u ← (a/Kv)^{ρ₁/(ρ₁+ε)}. Mass can be created or destroyed, so an observation with no partner (clutter) or a particle with no observation (occluded) simply loses mass instead of forcing a bad match. — [arXiv 1607.05816](https://arxiv.org/abs/1607.05816); [Math. Comp.](https://www.ams.org/journals/mcom/2018-87-314/S0025-5718-2018-03303-8)
- **Gromov–Wasserstein** (Mémoli, FoCM 2011): for metric-measure spaces (X,d_X,μ), (Y,d_Y,ν), GW_p = min_{π∈Π(μ,ν)} (∬ |d_X(x,x') − d_Y(y,y')|^p dπ(x,y) dπ(x',y'))^{1/p}. It compares *intra-domain* distances, so it needs no common embedding space. It is a non-convex quadratic program (a QAP relaxation). — [Springer](https://link.springer.com/article/10.1007/s10208-011-9093-5); [preprint PDF](https://www.math.ucdavis.edu/~saito/data/acha.read.w12/memoli-gromov-wasserstein.pdf)
- **Entropic GW** (Peyré, Cuturi, Solomon, "Gromov-Wasserstein Averaging of Kernel and Distance Matrices", ICML 2016, PMLR 48:2664–2672): discrete form min_T Σ_{ijkl} L(C1_ik, C2_jl) T_ij T_kl − ε H(T). They solve it by projected (mirror) descent, where each step is one Sinkhorn projection of the linearised cost. For square loss the tensor product decomposes as L⊗T = c_{C1,C2} − 2 C1 T C2ᵀ, so each gradient costs O(M²N + MN²) instead of O(M²N²). — [PMLR](https://proceedings.mlr.press/v48/peyre16.html)
- **Fused GW** (Vayer, Chapel, Flamary, Tavenard, Courty, "Optimal Transport for structured data with application on graphs", ICML 2019, PMLR 97:6275–6284): FGW_α = min_{π∈Π(μ,ν)} (1−α) Σ_ij M_ij π_ij + α Σ_ijkl |C1_ik − C2_jl|^q π_ij π_kl. M is a feature cost and C1, C2 are structure matrices, and α trades off features against structure. — [PMLR](https://proceedings.mlr.press/v97/titouan19a.html); [arXiv 1805.09114](https://arxiv.org/abs/1805.09114v3)
- **Partial W / partial GW** (Chapel, Alaya, Gasso, "Partial Optimal Transport with Applications on Positive-Unlabeled Learning", NeurIPS 2020; the arXiv title is "Partial Gromov-Wasserstein..."). Only a mass s ≤ min(‖a‖,‖b‖) is transported: Π_s = {π ≥ 0 : π1 ≤ a, πᵀ1 ≤ b, 1ᵀπ1 = s}. The paper gives exact algorithms, with Frank–Wolfe for partial GW, and notes that no partial GW formulation existed before it. — [NeurIPS](https://papers.nips.cc/paper/2020/hash/1e6e25d952a0d639b676ee20d0519ee2-Abstract.html); [arXiv 2002.08276](https://arxiv.org/abs/2002.08276v2)
- **POT** implements exact OT, Sinkhorn, unbalanced OT, GW, entropic GW, FGW, partial W/GW and semi-relaxed GW, with NumPy, PyTorch, JAX, CuPy and TF backends. MIT licence. — [GitHub](https://github.com/PythonOT/POT); [JMLR 22(78) 2021](https://www.jmlr.org/papers/v22/20-451.html)

### Inferences (mechanism: why GW does or does not break the slip)
- **Setting.** Observations x_1..x_M (visible points) have *measured* distances C_obs(k,l). These are geodesics on the observed surface, valid within one singly-layered connected patch, or Euclidean if the patch is near-flat. The template gives d_T(i,j) for all N particles. A hard association σ: {1..M} → {1..N} has GW cost L(σ) = Σ_{k,l} (C_obs(k,l) − d_T(σk,σl))².
- **Invariance.** If g is any map of the template with d_T(g i, g j) = d_T(i,j) on the image set σ({1..M}), then L(g∘σ) = L(σ). For an infinite sheet g ranges over all translations, rotations and reflections, so the slip is fully unidentifiable. For a finite sheet, translating a *visible subset* that stays inside the sheet is still a partial isometry: d_T(i+s, j+s) = d_T(i,j) whenever both points stay in the sheet. **So finiteness alone does not break the slip for GW on visible-visible pairs.** It only makes the shift "fall off the sheet" when the shift exceeds the slack between the visible window and the true boundary. Partial GW and semi-relaxed GW inherit this, because unmatched template mass costs nothing.
- **What actually breaks it:**
  1. **True free-edge features (FGW).** If an observed point is known to lie on a *real* cloth edge (silhouette with background or table beyond it, not an occluder), add the feature cost M_ki = (e_obs(k) − e_T(i))². Better, use a continuous feature: geodesic distance from x_k to the visible free edge, compared with d_T(i, ∂cloth). The continuous version grows with the slip size. The binary version does not (see the worked example).
  2. **Anchors.** One point with known identity a, such as a gripper-held corner or a pinned point, whose 3-D position is known. Add the cross-terms (C_obs(k,a) − d_T(σk,a))². When the path to the anchor is hidden, only the inequality ‖x_k − x_a‖ ≤ d_T(σk,a) is valid (a hinge penalty max(0, ‖x_k − x_a‖ − d_T)²). That still rules out slips which push points "too far" from the anchor.
  3. **Seams (local slips).** If one ensemble member has slipped only part of its sheet, then the junction between slipped and unslipped particles is stretched or compressed. GW sees this if the seam is in the visible patch. If it is hidden, the member's own inextensibility/physics prior is what penalises it.
  4. **Empty-space evidence.** A slip that moves the predicted cloth edge into a region the depth image shows as empty (or as table) is penalised by a free-space / silhouette likelihood term. That term is not GW, but it is the natural counterpart of "the boundary breaks the symmetry".
- **Linear OT/Sinkhorn on positions** (observation ↔ member-predicted particle position) is completely blind to the slip whenever the slipped member's particles cover the same surface. Position likelihoods (Chamfer, OT) see the surface, not the labels on it.

### Gaps
- I found no published use of GW or FGW for cloth particle identity in a filter. The mechanism analysis is mine.
- No source quantifies how much folding breaks the "visible geodesic = template geodesic" assumption on real depth data.

---

## 3. Worked example: GW cost of a correct vs slipped assignment [own calc]

### Takeaway
On both a 1-D chain and a 2-D grid, **pure GW cost is exactly 0 for the correct, slipped (±1, diagonal) and mirrored assignments**, including when the visible window contains the free edge. Adding a free-edge feature (FGW) or a single anchor makes the slip cost strictly positive. With the anchor, the log-likelihood ratio is decisive at realistic noise levels.

### Cited Findings
- The objectives used are the discrete GW and FGW objectives of Mémoli 2011 / Peyré et al. 2016 / Vayer et al. 2019 (see §2) — [Peyré et al. ICML 2016](https://proceedings.mlr.press/v48/peyre16.html); [Vayer et al. ICML 2019](https://proceedings.mlr.press/v97/titouan19a.html)
- The semi-relaxed GW used in the solver test is from Vincent-Cuaz, Flamary, Corneli, Vayer, Courty, "Semi-relaxed Gromov-Wasserstein divergence with applications on graphs", ICLR 2022: only the source marginal is constrained. — [arXiv 2110.02753](https://arxiv.org/abs/2110.02753) (citation from memory; I did not fetch the URL in this session)

### Inferences (all **[own calc]**, numpy, CPU)
Setup: GW(σ) = (1/M²) Σ_{k,l} (C_obs(k,l) − d_T(σk,σl))² ("normalised"). "Raw" = sum over unordered pairs. Spacing h = 1. Observed distances are taken as noise-free true geodesics.

**1-D chain, N = 10 nodes, d_T = |i − j|, M = 5 visible points**

| Visible window | Assignment | Pure GW | FGW feature part (binary edge flag) | FGW α=0.5 | + anchor at node 9: GW (raw) |
|---|---|---|---|---|---|
| 0..4 (contains free edge 0) | correct | 0 | 0 | 0 | 0 (0) |
| 0..4 | slip +1 | **0** | 0.20 | 0.10 | 0.278 (5.0) |
| 0..4 | slip +2 | **0** | 0.20 | 0.10 | — |
| 3..7 (interior, occlusion edges only) | slip ±1 | **0** | **0** | **0** | 0.278 (5.0) |
| 3..7 | slip +2 (reaches edge 9) | 0 | 0.20 | 0.10 | — |

Local slip with a visible seam: obs 3..7 assigned to [3,4,5,7,8] → GW = 0.48 (raw 6.0, i.e. 6 cross-seam pairs, each off by 1). A uniform slip [4..8] → 0.

**2-D 8×8 flat grid, 4×4 visible patch, Euclidean = geodesic**

| Patch | Slip | Pure GW | Edge-feature part | + anchor corner (7,7): GW (raw) |
|---|---|---|---|---|
| corner rows0-3 cols0-3 (two free edges visible) | (1,0) | **0** | 0.188 | 0.0502 (7.25) |
| corner | (1,1) | **0** | 0.438 | 0.216 (31.2) |
| interior rows2-5 cols2-5 | (1,0) | **0** | **0** | 0.0474 (6.85) |
| interior | (1,1) | **0** | **0** | 0.207 (29.9) |

**Likelihood view.** If each pairwise distance has i.i.d. Gaussian error with std s (in spacings), then log[p(correct)/p(slip)] = raw/(2s²):

| s | 1-D + anchor (raw 5) | 2-D interior + anchor, slip (1,0) (raw 6.85) | 1-D seam (raw 6) |
|---|---|---|---|
| 0.1 | 250 | 342 | 300 |
| 0.3 | 27.8 | 38.1 | 33.3 |
| 0.5 | 10.0 | 13.7 | 12.0 |
| 1.0 | 2.5 | 3.4 | 3.0 |

Caveat: pair errors are not independent. One noisy point corrupts M − 1 pairs, so these log-ratios are optimistic, perhaps by a factor of about M/2. A slip of one spacing is still decisive at s ≤ 0.5 spacing once an anchor exists.

**Does a GW solver itself pick a shift?** An entropic semi-relaxed GW (mirror descent, ε = 0.05) matching the interior window 3..7 to the full 10-node template, from 3 random initialisations, returned [7,6,5,4,3] (mirrored, window 3..7) and [6,5,4,3,2] twice (mirrored, window shifted by −1). Each time it found a zero-cost isometric placement, and which one depended on the seed. In other words, the solver reproduces the ambiguity rather than resolving it, and it also exposes the **reflection** symmetry. Within a member that flip is usually excluded by temporal continuity, but it shows the solver alone won't settle the identity.

Lessons for the filter:
- (a) The hypothesis "a slip violates geodesics at the boundary of the visible region" is false for occlusion boundaries, and true only for genuine free edges (and then only through a feature or free-space term, not through GW structure alone).
- (b) A single anchor with known identity resolves all slips.
- (c) A binary edge flag only tells you *that* you slipped, not *by how much*. A continuous "distance to free edge or corner" feature does both.

### Gaps
- The example uses exact flat geodesics. I did not simulate folded configurations, depth noise, or wrong segmentation of free edges versus occlusion edges.

---

## 4. Graph matching / QAP relaxations, permutation synchronisation, soft permutations

### Takeaway
GW on hard assignments is a QAP. Spectral matching is a cheap QAP relaxation that suits small candidate sets. Permutation synchronisation enforces cycle consistency across frames, and that is the right tool for re-ID after occlusion: match frame t to frames t−1, t−k and the template jointly. Sinkhorn and Gumbel-Sinkhorn give differentiable soft permutations, and also samplers.

### Cited Findings
- **Spectral matching** (Leordeanu & Hebert, "A Spectral Technique for Correspondence Problems using Pairwise Constraints", ICCV 2005, vol. 2, pp. 1482–1489). Build an affinity matrix W over *candidate correspondences* (i↔a), where W_{ia,jb} scores pairwise geometric agreement. Correct matches form a strongly connected cluster. Take the principal eigenvector of W and greedily discretise it under one-to-one constraints. The paper reports robustness to outliers and speed "several orders of magnitude" faster than existing methods. — [CMU RI](https://www.ri.cmu.edu/publications/a-spectral-technique-for-correspondence-problems-using-pairwise-constraints); [PDF](https://people.eecs.berkeley.edu/%7Eefros/courses/AP06/Papers/leordeanu-iccv-05.pdf)
  - Natural cloth affinity: W_{ia,jb} = exp(−(C_obs(i,j) − d_T(a,b))²/2s²). This is exactly the GW integrand, so spectral matching maximises xᵀWx with ‖x‖ = 1 as a relaxation of the GW-QAP. (Formula is my construction from the paper's framework.)
- **Permutation synchronisation** (Pachauri, Kondor, Singh, "Solving the multi-way matching problem by permutation synchronization", NIPS 2013, pp. 1860–1868). It jointly estimates all pairwise matchings P_ij among many sets so that they are cycle-consistent (P_ij = P_i P_jᵀ). This is relaxed to an eigen-decomposition of the block matrix of noisy pairwise matchings. It is more robust to noise than sequential pairwise matching and stays accurate even when many pairwise matches are wrong. — [NeurIPS](https://proceedings.neurips.cc/paper/2013/hash/3df1d4b96d8976ff5986393e8767f5b2-Abstract.html); [PDF](https://proceedings.neurips.cc/paper_files/paper/2013/file/3df1d4b96d8976ff5986393e8767f5b2-Paper.pdf)
- **Gumbel-Sinkhorn** (Mena, Belanger, Linderman, Snoek, "Learning Latent Permutations with Gumbel-Sinkhorn Networks", ICLR 2018). The Sinkhorn operator S(X/τ) (alternating row and column normalisation of exp(X/τ)) is the permutation analogue of softmax. As τ → 0 it converges to the matching that solves the linear assignment, argmax_P ⟨P,X⟩. Gumbel-Sinkhorn applies S((X + G)/τ) with i.i.d. Gumbel noise G, extending Gumbel-Softmax to approximate distributions over permutations. — [arXiv 1802.08665](https://arxiv.org/abs/1802.08665); [ICLR poster](https://www.iclr.cc/virtual/2018/poster/183)

### Inferences
- For re-ID after occlusion, run synchronisation over {template, frame t−k (last time a point was seen), frame t−1, frame t}. When the template↔frame map and the frame-to-frame maps disagree, cycle consistency exposes it. The template node anchors the identity.
- Spectral matching over all M×N candidate pairs gives a (MN)² affinity matrix. For 200×200 that is 1.6·10⁹ entries, which is too big dense. Restrict candidates to a gate, e.g. the top-k template nodes per observation from the ensemble prediction (k ≈ 5–10 → MN_cand ≈ 2000, W ≈ 4·10⁶ entries, which is fine).

### Gaps
- I did not find a cloth- or deformable-tracking paper that uses permutation synchronisation with a template as a node. This is a suggested use.

---

## 5. Probabilistic use inside an ensemble: sampling associations per member, Rao–Blackwellisation

### Takeaway
Treat the association as a latent variable. Each ensemble member draws its own association from a Gibbs distribution p(σ) ∝ exp(−Cost(σ)/τ), via perturb-and-MAP / Gumbel-Sinkhorn or via a small enumerated set of symmetry hypotheses. This keeps multimodal identity uncertainty where it is real (an interior patch with no anchor) instead of collapsing it. Rao–Blackwellised data association is the established precedent.

### Cited Findings
- **RBMCDA** (Särkkä, Vehtari, Lampinen, "Rao-Blackwellized Monte Carlo Data Association for Multiple Target Tracking", Fusion 2004, and its journal extension). Particles sample *only the data associations*. Given an association, target states are handled in closed form by Kalman filters, so the particle filter only needs to cover associations (and births/deaths). — [preprint PDF](https://users.aalto.fi/~ssarkka/pub/rbmcda.pdf); [extended version](https://users.aalto.fi/~ssarkka/pub/nrbmcda-preprint.pdf)
- Gumbel-Sinkhorn gives approximate samples of permutations from a Gibbs-like distribution, and the noise-free Sinkhorn limit recovers the MAP matching (Mena et al. 2018). — [arXiv 1802.08665](https://arxiv.org/abs/1802.08665)
- The entropic-OT plan P_ε is the maximum-entropy coupling at a fixed expected cost. It is a doubly-stochastic "soft association", not the marginal of the exact Gibbs distribution over permutations (Peyré & Cuturi, ch. 4). — [arXiv 1803.00567](https://arxiv.org/abs/1803.00567)

### Inferences
- **Per-member sampling recipe.**
  1. Each member m predicts particle positions.
  2. Build a cost per observation k and particle i: position term + FGW structure term + free-edge feature term + anchor terms.
  3. Draw a perturbed assignment: Hungarian or Sinkhorn on (cost + Gumbel noise·τ), with a dummy "unmatched" row and column for unbalanced/partial handling.
  4. Do the EnKF/ensemble update with that member's association.
  Across members this gives identity diversity proportional to the real ambiguity. With ensembles of tens of members and τ tuned, it acts as a crude Monte Carlo over associations.
- **Low-dimensional Rao–Blackwellisation over the symmetry.** The ambiguity is structured. The dominant modes are rigid in-plane shifts by ±1 spacing in u and v, and possibly the template reflections. So enumerate a small discrete set S = {identity, ±u, ±v, diagonals, flips} per visible patch, compute the cost of each shift with the terms above (cheap: one cost evaluation per hypothesis, as in §3), and weight or sample s ∈ S per member. That is exact marginalisation over a small symmetry group instead of sampling the full permutation, and it is the analogue of RBMCDA's "sample associations, solve state analytically".
- Temperature: set τ from the measurement noise, cost/(2s²) as in §3, rather than tuning it freely, so the sampled spread is calibrated.
- Caution: the exact Gibbs marginal over permutations requires the matrix permanent (#P-hard). Sinkhorn marginals are only an approximation, so they should not be used as calibrated probabilities without checking on simulation.

### Gaps
- I found no paper that combines EnKF-style ensembles with per-member OT/Gumbel-Sinkhorn association. The recipe is a proposal.
- I did not fetch a source for the permanent's #P-hardness (Valiant 1979). It is standard, but uncited here.

---

## 6. Compute cost for ~100–200 points per frame on a laptop GPU, and libraries

### Takeaway
At M, N ≤ 200 all of these are small. Entropic GW/FGW costs about O(M²N + MN²) ≈ 1.6·10⁷ FLOP per outer iteration at M = N = 200. Even batched over 64 members and 100 iterations that is ~10¹¹ FLOP, i.e. tens to hundreds of ms on a laptop GPU. That is my estimate and needs measuring. Linear Sinkhorn is far cheaper. POT (GW/FGW/partial/semi-relaxed, with a torch backend), GeomLoss/KeOps (fast Sinkhorn on large point clouds) and pyFM (functional maps, CPU) cover everything.

### Cited Findings
- Square-loss GW gradient decomposition: O(M²N + MN²) per iteration instead of O(M²N²) (Peyré, Cuturi, Solomon 2016). — [PMLR](https://proceedings.mlr.press/v48/peyre16.html)
- POT: GW, entropic GW, FGW, partial GW, unbalanced OT. Multiple backends including PyTorch and CuPy, so it can run on GPU. JMLR 2021, MIT licence. — [GitHub](https://github.com/PythonOT/POT); [JMLR](https://www.jmlr.org/papers/v22/20-451.html)
- GeomLoss: Sinkhorn divergences (debiased entropic OT), interpolating between OT and MMD. Feydy, Séjourné, Vialard, Amari, Trouvé, Peyré, "Interpolating between Optimal Transport and MMD using Sinkhorn Divergences", AISTATS 2019. Built on KeOps for memory-efficient GPU reductions. — [arXiv 1810.08278](https://arxiv.org/abs/1810.08278); [GitHub](https://github.com/jeanfeydy/geomloss) (not fetched in this session)
- KeOps: Charlier, Feydy, Glaunès, Collin, Durif, "Kernel Operations on the GPU, with Autodiff, without Memory Overflows", JMLR 2021. — [arXiv 2004.11127](https://arxiv.org/abs/2004.11127); [site](https://www.kernel-operations.io) (not fetched in this session)
- Spectral matching cost is dominated by one principal-eigenvector computation of the candidate affinity matrix (Leordeanu & Hebert 2005). — [PDF](https://people.eecs.berkeley.edu/%7Eefros/courses/AP06/Papers/leordeanu-iccv-05.pdf)
- pyFM: CPU numpy/scipy, with LB, descriptors, ZoomOut. — [docs](https://robinmagnet.github.io/pyFM)

### Inferences (my estimates, not measured)
- Linear Sinkhorn, 200×200: about 4·10⁴ multiply-adds per iteration. A few hundred iterations batched over 64 members is well under 10 ms on GPU. At this size KeOps/GeomLoss is unnecessary: dense torch is fine, because KeOps pays off at ≥10⁴ points.
- Entropic FGW, M = N = 200: about 2·200³ = 1.6·10⁷ FLOP per outer step, plus about 50 inner Sinkhorn steps (cheap). Times 64 members times about 50–100 outer steps gives roughly 5·10¹⁰–10¹¹ FLOP. Batched `torch.bmm` on a laptop GPU should do this in about 0.05–0.5 s. That may be too slow to run every frame for every member, so warm-start each member from its previous coupling with ~5–10 outer steps, or run GW only on frames flagged by a re-ID trigger. These numbers need a benchmark before you rely on them.
- Enumerating rigid-shift hypotheses (§5) costs |S|·M² ≈ 9·4·10⁴ per member, which is negligible. This is the cheapest way to get the slip-breaking benefit.
- Hungarian (scipy `linear_sum_assignment`) at 200×200 runs on CPU in about a millisecond or less per call (estimate). Per-member perturb-and-MAP over 64 members is fine on CPU.

### Gaps
- No timing measurements were made (GPU jobs were out of scope). All compute numbers above are FLOP-count estimates.
- I did not check whether POT's GW solvers support batched (per-member) problems natively. They may need a custom batched torch implementation of the Peyré 2016 iteration, which is about 30 lines.
