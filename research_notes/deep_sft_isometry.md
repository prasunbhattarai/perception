# Deep study: Shape-from-Template, isometry and the geometry of hidden cloth (3 Dec 2026)

Question: what does geometry say about recovering the hidden parts of a known, nearly inextensible surface (our
225-particle T-shirt, template = flat frame 0 with along-cloth geodesics) from visible particle positions plus depth?

Verification key:
- **[V]** read in full text this session (arXiv HTML/PDF or publisher/author PDF); "[V partial]" = the relevant
  sections were read in full text, not the whole paper.
- **[A]** abstract / landing page / search summary only.
- **[M]** from memory, not re-checked this session. Treat as unverified.

Units: "spacings" = mean particle spacing of the garment (the repo's normalisation).

---

## 0. Screening log (papers screened, with verdict)

Method: full-text PDFs from arXiv / author / open-access pages were downloaded and converted with `pdftotext`;
equations and tables were read from the text. Citation chasing used the Semantic Scholar Graph API (forward
"cited by") on OcclusionFusion (51 citing), GarmentTracking (24), φ-SfT (29) and DeepSfT (10), plus backward
references of DeepSfT, Ngo 2015 and CDCPD2. 63 items screened, 26 read in full or in the relevant sections.

| # | Paper (id) | Read | Verdict for our question |
|---|---|---|---|
| 1 | Pizarro, Bartoli, Collins, Isowarp/Conwarp, BMVC 2013 | V | Isometric SfT PDE; 2^{N_r} sign (flip) ambiguity under weak perspective |
| 2 | Bartoli et al., Shape-from-Template, TPAMI 2015 (10.1109/TPAMI.2015.2392759) | A/M | Well-posedness, visible points only |
| 3 | Fuentes-Jimenez et al., DeepSfT, 1811.07791 | V | Hidden part = ARAP completion; not measured |
| 4 | Kairanda et al., φ-SfT, 2203.11938 | V | Physics prior "reasonable" for self-occlusion; visible-only metric |
| 5 | Stotko et al., PGSfT, 2311.12796 | V | Neural surrogate; visible-only metric |
| 6 | Salzmann & Fua, sharply folding surfaces, CVPR 2009 | V | Inequality (short) constraints + max depth; hidden = local PCA prior |
| 7 | Salzmann, Hartley, Fua, ICCV 2007 | A | SOCP tracking |
| 8 | Salzmann & Fua, Linear local models, TPAMI 2011 | A | Local PCA modes fill untextured parts |
| 9 | Chhatkuli et al., Inextensible NRSfM by SOCP, CVPR 2016 / TPAMI 2018 | V | Invisible points explicitly not reconstructed |
| 10 | Özgür & Bartoli, Particle-SfT, IJCV 2017 | A | PBD-like SfT, convergent |
| 11 | Ngo et al., dense registration with occlusions, 1503.03429 | V partial | "Shape in self-occluded areas is undefined" |
| 12 | Tran, Chen, Parashar, image-guided SfT, 2507.22699 | V partial | Self-occlusion claims judged on visible cloud |
| 13 | Barbany et al., Riemannian metric, 2212.11596 | V partial | Metric loss over whole domain; no hidden numbers |
| 14 | Manogue et al., SfT with topological changes, 2511.03459 | V partial | Assumes no occlusion |
| 15 | Kairanda et al., Thin-Shell-SfT, 2503.19976 | V partial | "Reasonable prior for occluded regions", qualitative |
| 16 | Bednařík et al., texture-less surfaces, 1803.08908 | A | Learned folds |
| 17 | Casillas-Perez et al., The Isowarp, IJCV 2021 (10.1007/s11263-021-01472-w) | A | Visible-region theory |
| 18 | Gallardo, Collins, Bartoli, creased surfaces SfT, ECCV 2016 | A | Creases via robust bending term |
| 19 | Tan et al., SfT for disappearing features, Complex Intell. Syst. 2024 | A | Physics + view-frustum (silhouette) constraint for unobservable features |
| 20 | Shetab-Bushehri et al., ROBUSfT, 2301.04037 | A | Real-time SfT library |
| 21 | Tretschk et al., STAR dense monocular non-rigid 3D, 2210.15664 | V partial | Survey; occluded parts "mostly" from priors |
| 22 | Kairanda et al., NeuralClothSim, 2308.12970 | A | Thin-shell neural field |
| 23 | Lin et al., OcclusionFusion, 2203.07977 | V | **Only hidden-node numbers found: ARAP 4.39 vs learned 3.75 vs both 3.28 mm** |
| 24 | Innmann et al., VolumeDeform, 1603.08161 | V partial | "Occluded regions cannot be reconstructed" |
| 25 | Božič et al., DeepDeform, 1912.04302 | V skim | Drops occluded correspondences |
| 26 | Božič et al., Neural Non-Rigid Tracking, 2006.13240 | V skim | ARAP with geodesic K=8; filters >30% occlusion |
| 27 | Newcombe et al., DynamicFusion, CVPR 2015 | M | ED + TSDF |
| 28 | Sumner et al., Embedded deformation, SIGGRAPH 2007 | M (form verified via NNT) | ED regulariser |
| 29 | Sorkine & Alexa, ARAP, SGP 2007 | M (form verified via VolumeDeform) | ARAP |
| 30 | Slavcheva et al., KillingFusion, CVPR 2017 | M | Killing regulariser |
| 31 | Chi & Berenson, CDCPD, 2101.00733 | V partial | CPD + LLE + geodesic upper bounds |
| 32 | Wang et al., CDCPD2, 2011.00627 | V partial | Stops collapse, not drift |
| 33 | Schulman et al., tracking deformable objects with point clouds, ICRA 2013 | M | Physics + EM tracking |
| 34 | Tang & Tomizuka, SPR structure-preserved registration | M | CPD + LLE |
| 35 | Tsoli & Argyros, topological changes RGB-D, 3DV 2016 | A | Dynamic template |
| 36 | Xue et al., GarmentTracking, 2303.13913 | V | VR-Folding: Shirt folding D_corr 3.88 cm; Chamfer 1.16 cm |
| 37 | Li, Dumery, Deng, Fua, guided deformation prior, 2405.10934 | V partial | VR-Folding Shirt folding D_cr 2.36 cm (front/back panel UV diffusion inpainting) |
| 38 | Chi & Song, GarmentNets, 2104.05177 | V skim | NOCS completion; front/back symmetry ambiguity |
| 39 | Huang, Lin, Held, MEDOR, 2206.02881 | V partial | One-directional Chamfer test-time fit |
| 40 | Hu et al., ClothCast, 2611.29369 | V partial | Layered hidden points; ~17-20% reappearance |
| 41 | Ye et al., RaggeDi, 2409.11831 | A | Diffusion state estimation of rags |
| 42 | Zheng et al., differentiable cloth parameter ID and state estimation, 2311.05141 | A | No occlusion treatment found |
| 43 | GaPT-DAR (2025), UniGarmentManip 2405.06903, Flat'n'Fold 2409.18297, ClothAtlas 2610.16293 | A (citations) | Garment pose / datasets; no hidden-layer geometry |
| 44 | White, Crane, Forsyth, occluded cloth, SIGGRAPH 2007 | V | Strain gating of identities; history-based hole filling |
| 45 | Bradley et al., markerless garment capture, SIGGRAPH 2008 | M | Multi-view; holes filled by smoothing |
| 46 | Pons-Moll et al., ClothCap, SIGGRAPH 2017 | M | Multi-view 4D clothing; layered body+cloth |
| 47 | Pumarola et al., geometry-aware network, CVPR 2018 | M | Learned SfT (visible) |
| 48 | Golyanik et al., HDM-Net, 3DV 2018 | M | Learned SfT (visible) |
| 49 | Wallner, Ruled and developable surfaces (TU Graz notes) | V | Ruling theorem (Pogorelov, Hartman-Nirenberg); Nash-Kuiper |
| 50 | Stein, Grinspun, Crane, Developability of triangle meshes, SIGGRAPH 2018 | V partial | Hinge criterion |
| 51 | Perriollat & Bartoli, quasi-minimal paper model, BenCOS 2007 | V partial | Guiding rules + bend angles |
| 52 | Perriollat & Bartoli, bounded developable surfaces, CAVW 2012 | A | Same, journal |
| 53 | Solomon et al., Flexible developable surfaces, SGP 2012 | A | Fold lines + rulings |
| 54 | Hua & Bo, developable B-splines from rulings, 2004.09038 | A | Ruling-driven design |
| 55 | Fernández-Jambrina, developable NURBS patches, 1904.04603 | A | Developable patch between two curves |
| 56 | van den Berg et al., g-folds, WAFR 2010 | V | Infinite-friction polygon fold model |
| 57 | Miller et al., geometric laundry folding, IJRR 2012 | V | Facets + mirror products + stack heights; fold-line tracking |
| 58 | Miller et al., parametrized shape models, ICRA 2011 | A | Polygon T-shirt model |
| 59 | Bern & Hayes, complexity of flat origami, SODA 1996 | A | Layer order NP-hard |
| 60 | Akitaya, Demaine, Ku, simple folding is really hard | A | Simple folds hardness |
| 61 | Robertson, isometric folding of Riemannian manifolds, 1977 | M | Piecewise reflections |
| 62 | Kilian et al., curved folding, SIGGRAPH 2008 | M | Curved creases |
| 63 | Lattice-based shape tracking 2209.01832; semantic cloth state 2203.11647 | A | Not relevant to hidden geometry |

<!-- end s0 -->

## 1. Shape-from-Template (SfT)

### 1.1 The isometric SfT PDE and its well-posedness

**Pizarro, Bartoli, Collins, "Isowarp and Conwarp", BMVC 2013 (bmva-archive.org.uk/bmvc/2013/Papers/paper0104)** [V]
- Setup: flat template domain P (conformal flattening of template T), warp η: P -> image, embedding
  φ: P -> S ⊂ R^3. Isometry: J_φ^T J_φ = I_2 (flat template); conformal: J_φ^T J_φ = λ² I_2.
- Weak-perspective case, φ = (η/s, z). Isometry gives the PDE system
  (η_x·η_x)/s² + z_x² = 1, (η_y·η_y)/s² + z_y² = 1, (η_x·η_y)/s² + z_x z_y = 0 (Eq. 7).
  Solution: z_x = ε1 sqrt(1 - ε_x/s²), z_y = ε2 sqrt(1 - ε_y/s²) with ε1, ε2 ∈ {-1,+1} **piecewise constant**,
  ε1 ε2 = sign(-η_x·η_y) (Eq. 9-10). Each region bounded by a zero level set gives **2 solutions**, so N_r regions
  give **2^{N_r} discrete solutions**; depth only up to an additive constant (Sec. 5.2).
- Under full perspective the paper cites Bartoli et al. TPAMI 2015 ("[2]"): **isometric SfT has a single
  solution; conformal SfT a discrete set (up to scale)**.
- Relevance: this is the cleanest statement of the "fold-flip" ambiguity. Where a surface is pinned only through
  tangent/metric constraints, isometry fixes the *magnitude* of out-of-plane slope but not its *sign* (a reflection
  about the local tangent plane). Our depth camera removes the sign on visible cloth; it remains for cloth pinned
  only through distances (hidden cloth), see Section 5.

**Bartoli, Gérard, Chadebecq, Collins, Pizarro, "Shape-from-Template", TPAMI 37(10):2099-2118, 2015,
DOI 10.1109/TPAMI.2015.2392759** [A + M; paywalled, Semantic Scholar lists it closed-access]
- [M] Isometric SfT under perspective is solvable *locally and analytically* from the warp and its first
  derivatives (first-order PDE reduced to an algebraic equation in depth) and is **well-posed** wherever the warp
  is known; conformal SfT is well-posed up to a discrete ambiguity and scale; equiareal is ill-posed. DeepSfT
  restates "quasi-isometric SfT has been shown to have a unique and well-posed solution in the general case for a
  calibrated camera" [V via 1811.07791 p.4].
- The theory is pointwise on the *visible, registered* part: the solution at a point needs the warp at that point.

**Key consequence for us.** SfT well-posedness says nothing about invisible points. Uniqueness there can only come
from the global requirement that the hidden part is an isometric (in practice: short, i.e. non-stretching) continuation
of the visible part, plus regularity (bending) or contact - Sections 3 and 5.

### 1.2 Deep SfT and how it handles the hidden part

**Fuentes-Jimenez, Pizarro, Casillas-Perez, Collins, Bartoli, "Deep Shape-from-Template", arXiv 1811.07791
(IJCV 2021)** [V]
- Network outputs dense optical flow (registration) and depth on the visible region S_vis only. The hidden part
  S_h = S \ S_vis is recovered afterwards by ARAP completion:
  V_S = argmin E_d(V_S, S_vis) + λ_a E_a(V_S, V_T) + λ_s E_s(V_S, V_T), λ_a = 20, λ_s = 0.005, Gauss-Newton <10 its.
- Authors: "learning to infer S_h from a single image is a very ill-posed problem due to ambiguities"; ARAP is "the
  most natural prior for quasi-isometric templates".
- **No hidden-region error is reported.** Table 13 errors are on visible regions only, before/after completion,
  and are "very similar". Visible error is "larger near self-occlusion boundaries".

### 1.3 Convex inextensibility: the "maximum depth heuristic" (MDH)

**Salzmann & Fua, "Reconstructing Sharply Folding Surfaces: A Convex Formulation", CVPR 2009,
DOI 10.1109/CVPR.2009.5206759** [V, EPFL PDF]
- Constraint ||v_k - v_j|| <= l_jk (geodesic) per mesh edge. Rationale (Fig. 2): when a sheet folds, geodesic
  distance is preserved but Euclidean distance *shrinks*, so equalities are wrong for sharply folding cloth.
  Inequalities are second-order cones: convex.
- Inequalities admit the trivial shrunken solution; the fix uses diverging lines of sight: maximise
  w_d Σ_i X^T B_i^T s_i - ||M X|| s.t. ||v_k - v_j|| <= l_jk (Eq. 9, w_d = 2/3).
- Where correspondences are missing: a *linear local deformation model* (PCA modes of 5x5 inextensible patches,
  Eq. 11-14), weighted inversely to the number of matches per patch. Unobserved parts are filled by a learned local
  prior, not by geometry.
- **What MDH says about invisible regions:** nothing. Depth maximisation acts along lines of sight of observed points;
  a hidden vertex only enters the cones, so it may sit anywhere in ∩_j B(x_j, g_ij). This is our tether result
  (-4.4% headroom), as expected: the inequalities are an outer bound.

**Salzmann, Hartley & Fua, "Convex Optimization for Deformable Surface 3-D Tracking", ICCV 2007** [A + skim]:
earlier SOCP tracking version; same remark.

**Chhatkuli, Pizarro, Collins, Bartoli, "Inextensible Non-Rigid Shape-from-Motion by Second-Order Cone Programming",
CVPR 2016; TPAMI 40(10):2428-2441, 2018** [V, CVPR open-access PDF]
- argmax Σ_k Σ_i v_ik z_ik s.t. ||z_ik q_ik - z_jk q_jk|| <= d_ij for K-NN graph neighbours, Σ d_ij = 1 (Eq. 3-4);
  50 images x 1000 points in ~1 min (MOSEK).
- **Missing data:** "we fix z_ik = 0 if v_ik = 0 and therefore we do not reconstruct the points that are not
  visible"; visibility variables *disconnect* inextensibility conditions of invisible points. Works with up to 60%
  random missing correspondences (Flag data, 3D RMSE 6.3 mm, 40 images) - but invisible points are not estimated.
- Take-away: the convex inextensible family deliberately does not estimate invisible points.

### 1.4 Physics-based and neural SfT for cloth: what they claim about self-occluded parts

**Kairanda, Tretschk, Elgharib, Theobalt, Golyanik, "φ-SfT", CVPR 2022, arXiv 2203.11938** [V]: differentiable
cloth simulator (stretch, bend, density, per-vertex corrective forces F) + differentiable renderer. Real dataset of
9 sequences (~40 frames); metric = Chamfer to the RGB-D point cloud, i.e. **visible surface only** (e.g. S1 0.79 vs
Ngo2015 2.19 x1e4; "Only F" ablation >50% worse). On hidden parts the claim is qualitative: "our physics-based
model provides a reasonable prior for self-occluded surface parts".

**Stotko, Wandel, Klein, "Physics-guided Shape-from-Template" (PGSfT), CVPR 2024, arXiv 2311.12796** [V]: neural
cloth surrogate (32x32 grid, self-supervised on physics losses) replaces the simulator, 400-500x faster; symmetric
Chamfer to the observed cloud (visible only).

**Tran, Chen, Parashar, "Image-Guided Shape-from-Template Using Mesh Inextensibility Constraints", arXiv 2507.22699**
[V partial]: frame-wise optimisation, image-gradient + silhouette + inextensibility penalty. On the most
self-occluded φ-SfT sequences (R3, R6): Chamfer 4.79 vs 11.18 (φ-SfT) and 25.62 (PGSfT) x1e4 (Fig. 5) - against the
visible cloud. Their remark: "an image-guided approach typically benefits from temporal constraints to handle the
invisible regions".

**Barbany, Colomé, Torras, "Deformable Surface Reconstruction via Riemannian Metric Preservation", arXiv 2212.11596**
[V partial]: MLP surface P -> R^3 with soft loss ||J^T J - J_temp^T J_temp||_F² over the *whole* domain, "not only
in the visible parts, which potentially helps to recover occluded zones". No hidden-part numbers.

**Ngo, Park, Jorstad, Crivellaro, Yoo, Fua, ICCV 2015, arXiv 1503.03429** [V partial]: E_image + λ_L Σ(||v_i - v_j|| -
l_ij)² + λ_S ||A V||² (A = Laplacian-mesh matrix of Östlund et al., preserves affine combinations of neighbours,
rotation-invariant). Occluded pixels are discarded by a relevancy score; hidden mesh is carried by the length and
Laplacian terms. States: Bartoli et al. give an analytical solution from the 2D warp, "**however, the surface shape
in self-occluded areas is undefined**."

**Manogue et al., "Generalizing SfT to Topological Changes", STAG 2025, arXiv 2511.03459** [V partial]: "We assume no
occlusion occurs".

**Özgür & Bartoli, "Particle-SfT", IJCV 123:184-205, 2017, DOI 10.1007/s11263-016-0968-4** [A]: particle system with
optimal per-constraint projections (PBD-like), convergent by contraction; the SfT analogue of our PBD blend.

**Bednařík, Fua, Salzmann, 3DV 2018, arXiv 1803.08908** [A]: learned depth/normals for texture-less surfaces; folds.

**Summary of Section 1.** Across classical, convex, physics-based and deep SfT, (i) well-posedness covers only
visible, registered points; (ii) hidden parts are filled by a regulariser (ARAP, Laplacian, physics, learned local
modes, diffusion prior); (iii) **no SfT paper found reports accuracy on hidden parts** - all real-data metrics are
Chamfer to the visible cloud. SfT offers no evidence that its regularisers place hidden cloth better than our EnKF.

<!-- end s1 -->

## 2. Non-rigid tracking / fusion that moves occluded surface

### 2.1 Propagating motion to occluded nodes: ARAP vs learned (the one paper with hidden-node numbers)

**Lin, Zheng, Yong, Xu, "OcclusionFusion", CVPR 2022, arXiv 2203.07977** [V]
- Embedded deformation graph (DynamicFusion-style nodes with transforms T_j). Visible node motion from optical flow
  lifted to 3D; occluded nodes get input motion 0 plus a visibility flag; a graph U-Net with an LSTM (history)
  predicts motion of all nodes **and per-node Gaussian uncertainty** (log-likelihood loss).
- Reconstruction regulariser: ARAP E_reg = Σ_j Σ_{i∈N_j} ||T_j p_i - T_i p_j||² (Eq. 9).
- **Table 1, occluded-node motion, DeformingThings4D animals, 100 unseen sequences, 3-D end-point error:**

  | Method for occluded nodes | EPE (mm) |
  |---|---|
  | Global rigid fit to visible motion | 15.47 |
  | ARAP deformation-graph extrapolation from visible nodes | 4.39 |
  | GNN without temporal (LSTM) input | 4.02 |
  | GNN with MSE instead of log-likelihood | 4.07 |
  | GNN + LSTM (full) | 3.75 |
  | GNN + LSTM + ARAP post-processing | 3.28 |

- Reading: (i) local-rigidity extrapolation removes 72% of a global rigid fit's error; (ii) the learned temporal
  model beats ARAP by only 15%; **learned prediction followed by an ARAP projection is best** (-25% vs ARAP);
  (iii) history (LSTM) is worth 7%; (iv) per-node uncertainty is worth 8%. Per-frame motion of articulated bodies -
  short occlusions, not cloth buried for 20+ frames.
- Table 2 (DeepDeform benchmark, geometry/deformation error): DynamicFusion 1.078/6.179, VolumeDeform 7.485/20.841,
  OcclusionFusion 0.386/2.800, DeepDeform 0.416/3.152, Neural Non-Rigid Tracking 0.403/2.872.

### 2.2 Point-set trackers with geodesic constraints (rope/cloth, robotics)

**Chi & Berenson, "Occlusion-robust Deformable Object Tracking without Physics Simulation" (CDCPD), IROS 2019,
arXiv 2101.00733** [V partial]: Coherent Point Drift (P = P_prev + G W, Gaussian kernel G on geodesic distance) + LLE
regulariser (each node keeps its locally-linear combination of template neighbours) + convex post-step
||p_i - p_j|| <= λ·geodesic and gripper constraints; occluded nodes down-weighted. Hidden nodes move by
kernel-weighted coherent motion of visible ones.

**Wang, McConachie, Berenson (CDCPD2), ICRA 2021, arXiv 2011.00627** [V partial]: + motion-model prediction term
(Kalman-like), self-intersection and obstacle constraints. Simulated 20x20 cloth: under occlusion CDCPD and
CPD+physics "shrink" onto the visible part, CDCPD2 does not; numbers only as plots; 193 ms/frame on cloth.
Take-away: geodesic upper bounds stop hidden parts *collapsing*, not drifting.

### 2.3 Deformation-graph fusion (DynamicFusion family): how unseen surface is moved

- **ARAP** (Sorkine & Alexa, SGP 2007) [M for the original; the same form verified in VolumeDeform Eq. 4 and Neural
  Non-Rigid Tracking Eq. 11]: E = Σ_i Σ_{j∈N_i} w_ij ||(x'_i - x'_j) - R_i (x_i - x_j)||², alternating local SVD for
  R_i and a global linear solve.
- **Embedded deformation** (Sumner, Schmid, Pauly, SIGGRAPH 2007) [M; form verified in NNT Eq. 11]: nodes g_j with
  (R_j, t_j); E_reg = Σ_j Σ_{k∈N_j} ||R_j (g_k - g_j) + g_j + t_j - (g_k + t_k)||² (+ E_rot = ||R^T R - I||² in the
  original). Points are skinned by nearby nodes.
- **DynamicFusion** (Newcombe, Fox, Seitz, CVPR 2015) [M]: ED warp field + TSDF fusion; nodes are added only in
  observed regions; nodes without data keep their transform and are pulled by E_reg. No occluded-motion inference.
- **VolumeDeform** (Innmann et al., ECCV 2016, arXiv 1603.08161) [V partial]: ARAP on a fine volumetric grid (Eq. 4)
  + SIFT + dense depth. Template comparison: "average error in non-occluded regions is 1 mm; **occluded regions
  cannot be reconstructed**."
- **DeepDeform** (Božič et al., CVPR 2020, arXiv 1912.04302) [V skim]: predicts per-correspondence visibility and
  *drops* occluded correspondences. **Neural Non-Rigid Tracking** (Božič et al., NeurIPS 2020, arXiv 2006.13240)
  [V skim]: differentiable ARAP solve with K = 8 geodesic node neighbours (Eq. 11); benchmark pairs with >30%
  occlusion are filtered out.
- **KillingFusion / SobolevFusion** (Slavcheva et al., CVPR 2017/2018) [M]: level-set flow regularised to be
  approximately Killing (locally rigid); same "regulariser fills the gap" logic.

**What ARAP extrapolation does mathematically (own derivation).** Fix the visible nodes and minimise E over the hidden
ones. With linearised rotations (R_i ≈ I + [ω_i]x) the hidden translations solve a weighted graph-Laplacian system
L_HH u_H = -L_HV u_V coupled to the rotation field: hidden displacement is the *harmonic extension* of the visible
displacement with locally rigid corrections. Two limits:
1. A hidden region **enclosed** by visible cloth (a "hole"): harmonic interpolation from all sides; well posed; the
   error grows ~R² (thin-plate numbers in the earlier report).
2. A hidden **flap** attached along one interface: the minimiser is the rigid motion that best fits the interface
   ring (Kabsch of interface nodes), continued unchanged into the flap. ARAP = "local Kabsch extrapolation": right
   if the flap moves rigidly with its attachment, wrong whenever the flap folds about a line inside the hidden
   region (ARAP has no information about hidden folds; it carries the flap rigidly or unfolds it).
OcclusionFusion's ARAP 4.39 mm vs rigid 15.47 mm measures limit 2 on articulated bodies, where it is nearly right;
for cloth it is wrong exactly in fold events. Section 5.4 measures it on our data.

<!-- end s2 -->

## 3. Developable surfaces and folding mathematics

Note: the earlier report `reports/Cloth hidden state math deep dive.md` already covers chain/plate error laws, depth's
rank-1 Fisher information (blind to sliding), layer-order NP-hardness (Bern & Hayes) and fold-sequence counting. This
section adds smooth/discrete *developable* facts and the rigidity statements used in Section 5.

### 3.1 Smooth developable surfaces: what an isometry of a flat sheet must look like

Source: J. Wallner, "Ruled surfaces and developable surfaces", lecture notes, TU Graz
(geometrie.tugraz.at/wallner/kurs.pdf) [V], which states and sources the classical theorems below.
- **Theorema Egregium / Hartman-Winter 1950:** a C² surface is intrinsically flat iff its Gaussian curvature K ≡ 0.
  An isometric image of our flat template has K = 0 wherever it is C².
- **Pogorelov 1969 / Hartman-Nirenberg 1959 (ruling theorem):** at a point p of a C² surface with K ≡ 0, either a
  neighbourhood of p is planar, or **there is a unique straight line through p which ends only at the boundary of
  the surface, and the tangent plane is the same at every point of that line.** Planar parts are bounded by rulings.
  Folklore summary: smooth developables decompose into planar parts, cylinders, cones and tangent surfaces.
- **Rulings are straight in the template too:** a straight segment in the surface is a geodesic, and the isometry to
  the plane maps geodesics to straight segments. A ruling through a visible point p is a known straight segment in
  the flat template, with known length to the boundary.
- **Consequence (smooth case).** If the visible cloth around p is curved, the ruling direction r(p) is the direction
  of zero normal curvature, measurable from depth. Every hidden point q on that ruling *in the template* is
  determined: x(q) = x(p) + |q - p|_template · r(p), as long as the surface stays C² between p and q (no crease).
- **Nash-Kuiper flexibility** (Wallner Thm 1.5, Nash 1954; Borrelli et al. 2012 flat torus) [V as stated in the
  notes]: C¹ isometric embeddings are extremely flexible ("waves on waves"). Determinacy needs C² regularity, i.e. a
  **bending** prior. Isometry alone fixes nothing locally - the continuum version of our tether result.

### 3.2 Discrete developability and creases

**Stein, Grinspun, Crane, "Developability of Triangle Meshes", SIGGRAPH 2018 (ACM TOG 37(4))** [V partial]: a vertex
star is discretely developable iff it is a **hinge**: its triangles split into two planar groups, equivalently **all
triangle normals of the star lie in a common plane** (Thm 3.3); energy = smallest eigenvalue of the star's normal
covariance. Hinges give explicit discrete ruling lines.
**Perriollat & Bartoli, "A Quasi-Minimal Model for Paper-Like Surfaces", BenCOS 2007 (CAVW 2012,
DOI 10.1002/cav.1478)** [V for 2007]: a developable surface made by bending a flat mesh around a few **guiding rules**
(segments in the flat template, each with a bend angle); extra rules are interpolated. Near-minimal parameter count.
The generative model for "rulings plus fold lines" we can borrow.
**Solomon, Vouga, Wardetzky, Grinspun, "Flexible Developable Surfaces", SGP 2012** [A]: planar domain decorated with
fold lines, bend angles and rulings.

### 3.3 Flat folding and piecewise-rigid models of folded garments

**van den Berg, Miller, Goldberg, Abbeel, "Gravity-Based Robotic Cloth Folding" (g-folds), WAFR 2010** [V] and
**Miller et al., "A geometric approach to robotic laundry folding", IJRR 31(2), 2012** [V]
- Assumptions (their list): infinite flexibility; non-stretchable ("no geodesic path lengths can be increased");
  **infinite friction with the table and with itself**; zero thickness; gravity; no dynamics; "downward tendency".
- **State of a folded garment:** the polygon split by crease lines into facets; each facet stores an integer **stack
  height** and a transform that is a **product of mirror matrices F_i**, one per g-fold (reflection in the fold line).
  After a fold the folded facets get F_i pre-multiplied, their height order is reversed and they go on top.
  Covered vertices "will not be able to deform as a result of gravity" (friction): buried cloth is static.
- **Perception:** a *folded model* = spread-out polygon model + one fold line, fitted to the observed contour after
  each fold, seeded by the intended fold (Sec. 5.1.2); "consistently" tracked folds.
- Reading: in the idealised regime the hidden state is (template, fold lines, per-facet reflection product, stack
  heights). A hidden particle inside a facet with any visible member is fixed by that facet's rigid transform.
  Section 5.4 checks the "buried cloth is static" assumption on VR-Folding: **it is false there.**

### 3.4 Origami facts used below [M unless noted]
- Kawasaki (alternating angle sum = π) and Maekawa (|M - V| = 2) conditions for flat-foldable vertices [M].
- **Isometric foldings of the plane** (Robertson 1977): a continuous isometric folding of a planar region into the
  plane is piecewise a rigid motion or a reflection, with fold lines forming a straight-line graph [M].
- Short (1-Lipschitz) maps of a polygon can be approximated by piecewise-isometric (origami) maps
  (Burago-Zalgaller; Krat) [M]: in-plane bunching can always be explained by sub-resolution folds, so in-plane
  compression is not determined by geometry.
- Layer order: NP-hard in general (Bern & Hayes 1996, OSTI 416799) [A]; for a sequence of all-layer simple folds
  the order follows from the sequence (earlier report).

<!-- end s3 -->

## 4. Cloth-specific recovery with folds and layers

### 4.1 Results on our own dataset (VR-Folding)

**Xue et al., "GarmentTracking: Category-Level Garment Pose Tracking", CVPR 2023, arXiv 2303.13913** [V]
- Introduces VR-Folding (9767 videos, ~790K multi-view RGB-D frames). Tracker: NOCS predictor -> NOCS refiner ->
  warp-field mapper; predicts the *full* mesh including occluded parts from a point-cloud sequence.
- **Table 1, Shirt, Folding:** D_corr (per-vertex L2 to GT via NOCS correspondence, all vertices incl. hidden) =
  3.88 cm (GT init), A3cm 29.8%, A5cm 85.8% of frames, Chamfer 1.16 cm; GarmentNets frame-by-frame 6.40 cm, A3cm
  0.8%. Flattening 8.63 cm. Per-frame error variance is "very large". GarmentNets "suffers from ambiguity brought by
  symmetry (e.g. take a front side as a back side)".
- The Chamfer (surface) error is 3.3x smaller than the correspondence error: **most of their error is in-surface
  (wrong correspondence / tangential), not off-surface** - the pattern behind our wrong-layer suspicion.

**Li, Dumery, Deng, Fua, "Reconstruction of Manipulated Garment with Guided Deformation Prior", NeurIPS 2024,
arXiv 2405.10934** [V partial] (found by forward citation of GarmentTracking and OcclusionFusion)
- Garment = **front and back 2-D panels** (sewing pattern, ISP); deformed state = per-panel UV map M[u,v] ∈ R^3
  (Eq. 3). A DDPM learns deformed UV maps; a point -> (panel, u, v) mapper gives a *sparse* UV map; guided reverse
  diffusion **inpaints the hidden part**. Panel shape fitted once, at the frame with maximum point-cloud volume.
- **VR-Folding Shirt, Folding (Table 1):** D_cr 2.36 cm, A3cm 84.7% (GarmentTracking 3.88 cm, 29.8%), Chamfer 0.77 cm;
  Flattening 4.19 cm. Per-frame (no temporal state), no template needed.
- Reading: the best published VR-Folding number comes from a **learned panel-chart prior**, not from geometry;
  no visible/hidden split. Their D_cr includes visible vertices; our errors are in spacings - not comparable directly.

**Chi & Song, "GarmentNets", ICCV 2021, arXiv 2104.05177** [V skim]: canonical-space (NOCS) completion from one view.

**Huang, Lin, Held, "MEDOR", RSS 2022, arXiv 2206.02881** [V partial]: GarmentNets-style full-mesh completion, then
**test-time fine-tuning** with a *one-directional* Chamfer L_C = mean_{p∈P} min_v d(p, v) (observed points must lie on
the mesh; the mesh may extend into occluded space freely, Eq. 2) and a cycle "mapping consistency" loss (Eq. 3),
50+50 Adam steps. Bidirectional Chamfer would wrongly pull occluded mesh onto the visible cloud. Task-level numbers
only.

**Hu et al., "ClothCast", arXiv 2611.29369 (Nov 2026)** [V partial: Sec. 5.3, Table 4]: one RGB-D view lifted to a
*layered* point set with up to three hypothesised hidden layers beneath the visible surface; occluded GT cloth lies
9.4 mm from the nearest predicted point (14.2 mm baseline); 20% of hidden-layer points come to the front during an
episode vs 17% of the cloth hidden at t0 that becomes visible - same order as our 15-19% reappearance.

### 4.2 Classical cloth capture with occlusion

**White, Crane, Forsyth, "Capturing and Animating Occluded Cloth", SIGGRAPH 2007, ACM TOG 26(3)** [V, project PDF]
- **Strain pruning:** "surface distance is always more than the distance in 3D", so a candidate correspondence is
  rejected if a 3-D distance exceeds the template geodesic; strain excluding 87.5% of candidates = 3 bits.
- **Occluded regions filled data-driven:** linear (barycentric) fill, then MeshIK (Sumner et al. 2005): deformation
  gradients of the missing section fitted to a combination of the same section's deformation gradients **in other
  frames where it was visible**, with a two-triangle ring around the hole as position constraints.
  "Flexibility-preserving smoothing": per-vertex local rigid fit (~25 points) to neighbouring frames.
- No accuracy number for filled regions. Reading: (i) the geodesic inequality is strong as a **gate on identities**
  (re-identification), not as a hidden-state prior; (ii) hidden regions are filled from the region's own past
  (history), not from geometry.

<!-- end s4 -->

## 5. Mathematical analysis for our case

### 5.1 Setting

- Template: 225 particles with flat rest positions and along-cloth geodesics g_ij. A T-shirt is **two panels sewn at
  the side and shoulder seams** (topologically a sphere with 4 holes: neck, waist, 2 sleeves). At frame 0 the front
  lies on the back: the template is already a 2-layer stack. Measured on the dev set (Section 5.4): the nearest
  particle that is >3 spacings away along the cloth (the "twin" on the other panel) is at median **1.07** spacings
  (p90 1.43) at frame 0.
- Unknowns at time t: x_i(t) for hidden i ∈ H(t). Knowns: visible positions (noisy, with identity errors), depth
  image D(u, v) (gives the *top* surface only), gripper positions, history.
- Constraints available from geometry: (G1) short map |x_i - x_j| <= g_ij for all pairs (inextensibility; tight
  only when the geodesic between them is straight and taut); (G2) near-isometry of nearby pairs
  |x_i - x_j| ≈ g_ij for g_ij <= ~1.2 when the cloth is taut; (G3) bending regularity (C² away from creases);
  (G4) free space: hidden points lie behind the observed depth surface and inside the cloth+arm silhouette;
  (G5) contact: no inter-penetration, layers stacked with thickness h.

### 5.2 Constraint counting for a hidden patch (own derivation)

Take a hidden patch as a triangulated disk with n_H hidden vertices, n_I *interface* vertices (adjacent visible
particles, pinned) forming one contiguous chain, and n_F hidden vertices on the garment's free boundary (hem, neck,
cuff). For a triangulated disk E = 3V - 3 - B (Euler with 3F = 2E - B). With V = n_H + n_I, B = n_I + n_F, and
equality constraints on every edge except the n_I - 1 edges between pinned vertices:

  **dof = 3 n_H - (E - (n_I - 1)) = n_F - n_I + 2.**

- **Enclosed hole** (n_F = 0, n_I >= 3): dof < 0, overdetermined - determined (generically).
- **Flap behind a fold or a hanging sleeve** (n_F large, short interface): dof > 0 - a continuous family
  (hinge rotation about the interface plus bending).
- **Caveat 1 (flat stacks are non-generic).** A planar triangulated framework in R^3 is infinitesimally flexible
  out of plane: every vertical perturbation changes edge lengths only to second order. So the counting overstates
  rigidity exactly for flat, stacked cloth - the folding case. In-plane, a triangulated disk is generically rigid in
  R^2 (E = 3V - 3 - B >= 2V - 3 iff V >= B, always true). Hence for **flat** cloth: in-plane = rigid, out-of-plane =
  free (to first order) and must come from contact/depth (G4, G5).
- **Caveat 2 (inequalities).** Cloth can compress (buckle/bunch) at sub-particle scale, so the real constraint is
  the short map (G1). Short maps of a polygon are limits of origami maps (Section 3.4), so any compressed region is
  undetermined. Rigidity needs edges to be taut; Section 5.4 measures how taut hidden cloth is.
- **Caveat 3 (bending edges).** The repo's PBD also ties pairs with 1.6 < g <= 2.6 at stiffness 0.15; these act
  like hinge stiffness and are exactly the constraints that must break at a crease.

### 5.3 Which hidden particles are determined - classification

**(a) Determined (up to noise):**
1. Particles in an *enclosed* hidden hole (dof < 0); error ∝ R² of the hole (thin-plate result of the earlier report).
2. Particles in a **rigid piece** (planar facet between creases, or any patch that moved rigidly since it was last
   seen) that has >= 3 non-collinear particles visible now and at hiding time: x̂_i = R x_i(t_h) + T from Kabsch.
3. Particles on a **ruling** through curved visible cloth, with no crease in between (Section 3.1).
4. The out-of-plane coordinate of a buried particle *given its layer index*: z = top-surface depth + (layer
   index) · h.
**(b) Determined up to a discrete ambiguity:**
1. A flat facet hinged on a known fold line: identity vs reflection (folded under or not). Visibility usually
   decides (a facet on top would be seen), except under hands.
2. Layer index inside a stack (combinatorial; set by fold history, taco/tortilla rules).
3. Front/back panel swap (twin symmetry; GarmentNets' failure mode). Locally this is the "wrong layer" event.
4. Sign of out-of-plane bending of a curved hidden part constrained only by distances (the isowarp ε sign).
**(c) Undetermined (continuous family):**
1. Flaps with n_F >= n_I - 1 (hinge angle + bending), e.g. a sleeve or hem beyond a short visible interface.
2. The position of a fold line lying entirely inside the hidden region (1-2 continuous parameters per fold).
3. In-plane compression (bunching) of buried cloth.
4. Any hidden part that has moved non-rigidly since it was last seen, with no visible member of its rigid piece.

### 5.4 Measured on VR-Folding ground truth (this study; dev set, 70 T-shirts; read-only scripts)

Scripts (scratchpad, not in the repo): `diag/gt_geom.py`, `diag/gt_rigid.py`, `diag/gt_rigid2.py`,
`diag/filter_decomp.py`. Same particle sets and protocols as the filter (nodes = particles visible at t0; VR-mid
t0 = 40% of the video; VR start t0 = 0); "hidden" = dataset visibility flag; observations = truth + N(0, 0.1²) like
the simulated tracker. Hidden particle-frames: 130,777 (VR-mid), 301,517 (VR start). For reference the filter's
hidden error on the same dev set is 0.818 / 0.878 (mean over particle-frames, real tracker, `step4_tether_log.txt`)
and 0.672 / 0.640 (the project's headline averaging).

**Fact 1 - hidden cloth is not static.** True per-frame motion of hidden particles: median 0.16 (mid) / 0.13 (start)
spacings, mean 0.41 / 0.37; only 15% / 23% move < 0.05 per frame. Mean displacement since the particle was last
seen: 3.7 / 4.2 spacings. The g-fold assumption "buried cloth does not move" (Section 3.3) is **false** for this
data: most hidden particle-frames belong to cloth that is being carried (flap undersides, lifted layers).
Hold-last error: 3.76 / 4.19 spacings (age 1-2 frames: 0.75; 21+: 6.5 / 5.9).

**Fact 2 - but it moves almost rigidly in local patches.** Oracle test: Kabsch-fit the true positions of all
particles within geodesic radius 2.6 of a hidden particle from its hiding time t_h to now, and apply to the particle:
median residual **0.245** spacings (mean 0.31) against a mean true displacement of 3.7-4.2 spacings; radius 1.6:
median 0.19 / 0.18. So >90% of the motion of hidden cloth since it was hidden is a *local rigid motion*; the
non-rigid part (folding/bunching inside the patch after hiding) is ~0.25 spacings - below the filter's right-layer
error (0.42-0.45). **Hidden error is a "which rigid motion?" problem, not a "what deformation?" problem.**

**Fact 3 - the hidden cloth's own rigid piece is almost never visible.** Share of hidden particle-frames with >= 3
visible particles (now and at t_h) within geodesic radius 2.6: **4%** (mid); with none: 78% (radius 1.6: 0% / 89%).
Where >= 3 exist, rigid transport from them gives 0.36 spacings (age 1-2: 0.31; 21+: 0.66). With 1-2 visible
neighbours, translating by their mean displacement gives 0.50 (radius 1.6, 10% of frames) / 0.71 (radius 2.6, 18%).
With none, the geometry-only fall-back is hold-last: 4.0-4.5. Classes (a)/(b)/(c) of Section 5.3, measured by
"visible members in the local rigid piece", are therefore roughly **4% / 18% / 78%**.

**Fact 4 - hidden cloth is not taut.** For pairs with g_ij <= 1.2 around hidden particles, |x_i - x_j| / g_ij has
median 0.92; 39-43% are < 0.9 and 8-10% < 0.7; only 3% are stretched > 1.05. The short-map caveat (5.2) is active:
inextensibility bounds are mostly slack, which is the geometric reason the tether projection found only -4.4%.

**Fact 5 - geometry-only propagation is far worse than the filter.** Frame-by-frame Kabsch chains from the 6
nearest visible particles: Euclidean neighbours 2.22 / 2.35, geodesic neighbours 2.43 / 2.62 spacings (age 1-2:
0.52-0.59; 21+: 3.3-3.8). Front/back **twin transport** (keep the offset to the other-panel twin from hiding time;
twin visible on only 18% / 24% of hidden frames): 1.34 / 1.48 when the twin is visible - **the two panels slide
relative to each other by > 1 spacing**, so a laminate prior is wrong. All are 2.7-5x worse than the EnKF overall,
and still worse at age 1-2 (filter 0.37 at age 1-2 on VR-mid, see 5.5). ARAP/Kabsch extrapolation (OcclusionFusion's
4.39 mm baseline) is not competitive here because 78% of hidden particles have no visible member in their rigid piece.

**Fact 6 - size of the rigid pieces.** Rigid transport from hiding time using visible particles within geodesic
radius R (visible both now and at t_h), VR-mid / VR start:

| Anchor set | Coverage (share of hidden particle-frames with >= 3 anchors) | Error on covered frames (mean / median) | Age 1-2 | Age 21+ |
|---|---|---|---|---|
| geodesic <= 2.6 | 4% / 5% | 0.36 / - ; 0.41 / - | 0.31 / 0.32 | 0.66 / 0.68 |
| geodesic <= 4 | 12% / 14% | 0.46 / 0.32 ; 0.50 / 0.32 | 0.35 / 0.35 | 0.77 / 0.72 |
| geodesic <= 6 | 22% / 27% | 0.65 / 0.38 ; 0.72 / 0.38 | 0.39 / 0.39 | 1.27 / 0.98 |
| geodesic <= 10 | 40% / 51% | 1.27 / 0.64 ; 1.61 / 0.82 | 0.49 / 0.50 | 2.26 / 2.26 |
| Euclidean <= 1.5 at t_h ("stack-mates") | 2% / 2% | 0.32 / 0.26 ; 0.34 / 0.25 | 0.28 / 0.27 | - |
| Euclidean <= 2.5 at t_h | 12% / 13% | 0.44 / 0.31 ; 0.51 / 0.33 | 0.32 / 0.34 | 0.94 / 0.86 |

Rigid pieces have a radius of roughly 4-6 spacings (error rises sharply beyond 6, where the piece spans a fold).
Euclidean neighbours at hiding time are almost never usable: a particle is visible at its last frame, so nothing
covers it then; the covering layer arrives later and does not move with it.

**Fact 7 - where geometry could help at all.** Only 4% / 6% of hidden particle-frames have >= 4 visible particles
within geodesic 3. Of those, 27-29% have clearly curved visible cloth (sqrt(λ3/λ2) > 0.2, ruling extension possible)
and 4-6% are enclosed holes (> 270° of template directions covered). **Ruling extension and hole interpolation
therefore apply to ~1-2% and ~0.3% of hidden particle-frames**: mathematically clean, practically negligible.

**Fact 8 - the other panel ("laminate") as a rigid anchor.** Rigid transport using other-panel particles (geodesic
> 3) that were within 2.5 spacings in 3-D at hiding time and are visible now (their positions at t_h taken from
truth + noise, which is *optimistic*: they were mostly hidden then): coverage 38% / 37%, error 0.94 / 0.84 (median
0.77 / 0.72). Adding geodesic <= 4 visible anchors: coverage 36% / 40%, error **0.71 / 0.68** (median 0.55). This is
the only geometric anchor set with large coverage, and on its covered frames it is only at the level of the
filter's average error, with an optimistic input. Within 1.5 spacings coverage drops to 6-9% (error 0.83).

**Fact 9 - the gripper adds almost nothing as a rigid anchor.** Only 3-4% of hidden particle-frames have a particle
held continuously since t_h within geodesic 6; adding the gripper point to the Kabsch anchors raises coverage on those
frames (17% -> 32%) but the error rises (0.53 -> 0.61): the hand-held point does not move rigidly with the patch
(the flap rotates about the fold while the grasp point slides/rotates). Consistent with the project's closed
"held particle" input result.

**Fact 10 - stacks are tight, so the "wrong layer" label is triggered by modest errors.** For a hidden particle the
nearest particle that is > 3 spacings away along the cloth is at median **0.76** spacings (p25 0.61, p75 0.93;
83% within 1.0), offset median 0.41 vertically and 0.56 in-plane (both protocols identical). At frame 0 the value is
1.07. The project's wrong-layer test ("nearest true particle is > 3 along the cloth and nearer than the own truth")
therefore fires for any error of roughly half that distance in the right direction, ~0.4 spacings - about the
filter's *right-layer* error (0.42-0.45). Much of what is labelled "wrong layer" can be continuous error inside a
tight stack rather than a discrete layer swap. Section 5.5 decomposes the filter's own errors.

<!-- end s5 -->

## 6. Algorithm candidates and offline tests

Ranking rule: expected gain on VR-mid with the real tracker (the headline), using the measured facts of 5.4-5.5.
"Cheapest test" means an offline test on logged filter output or ground truth before anything is built.

### 6.1 Candidates that geometry rules out (do not build)

| Candidate | Why not (measured) |
|---|---|
| SfT/MDH convex program (SOCP with ||x_i - x_j|| <= g_ij, max-depth or max-spread objective) as a pseudo-observation | Inequalities are slack: 39-43% of near pairs around hidden particles are compressed > 10% (Fact 4); the project's own tether projection with *true* visible positions gives only -4.4% (VR-mid). MDH never estimates invisible points (Chhatkuli 2016). |
| Developable ruling extension from curved visible cloth | Applies to ~1-2% of hidden particle-frames (Fact 7). |
| Harmonic/thin-plate interpolation of enclosed holes | ~0.3% of hidden particle-frames are enclosed (Fact 7). |
| Frame-by-frame ARAP/Kabsch extrapolation from nearest visible particles (OcclusionFusion's ARAP baseline) | 2.2-2.6 spacings overall, worse than the filter at every age (Fact 5); 78% of hidden particles have no visible member in their rigid piece (Fact 3). |
| Front/back "laminate" offset (twin + frozen offset) | Panels slide > 1 spacing: 1.34-1.48 when the twin is visible (Fact 5). |
| Gripper as a rigid anchor ("hinge + gripper") | 3-4% coverage and higher error when added (Fact 9). |
| "Buried cloth is static" (g-fold infinite friction; freeze-before-cover) | Hidden cloth moves 3.7-4.2 spacings on average since hiding; hold-last 3.8-4.2 (Fact 1). Backlog item 31 should be closed for VR. |

<!-- end s6 -->
