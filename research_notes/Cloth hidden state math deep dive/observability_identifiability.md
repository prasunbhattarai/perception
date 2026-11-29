# What is recoverable about a partly observed, (nearly) inextensible sheet: identifiability, observability and error bounds

Conventions used in these notes:
- **Cited** = stated by the linked source. I read most sources only through abstracts, index records or search snippets, and I could not read the full text of the Bartoli TPAMI paper; see the Gaps sections.
- **Own derivation** = my own math, checked numerically with a small CPU numpy script (scratch files `calc.py`, `calc2.py`, `calcA.py` in the session scratchpad). No GPU was used, and no project file was touched apart from this note.
- Symbols:
  - l = link length (one particle spacing)
  - n = number of links between the hidden point and the last visible point
  - d = n·l = geodesic (along-cloth) distance
  - σ = std of the random bending angle per joint, in radians
  - σ0 = std of the heading (tangent direction) error at the last visible point
  - MSE = mean squared position error; RMS = its square root

---

## 1. When is a sheet's shape uniquely determined from partial images? (SfT and isometric NRSfM)

### Takeaway
Exact isometry plus a known template makes single-view perspective SfT well-posed: the shape is unique, up to discrete ambiguities under affine imaging. That uniqueness only covers surface points that are **seen and matched to the template**. Unseen regions are not identified by any SfT theorem. Isometry only bounds them: an isometric map is distance-non-increasing in 3-D, so the template geodesic distance caps the Euclidean distance. Local NRSfM gets two discrete solutions per point (normal sign/flip type), so a discrete ambiguity is generic rather than rare.

### Cited Findings
- Bartoli, Gérard, Chadebecq, Collins, Pizarro, "Shape-from-Template", IEEE TPAMI 37(10):2099–2118, 2015 (DOI 10.1109/TPAMI.2015.2392759). They formulate isometric and conformal template-based reconstruction as one PDE system and solve it analytically. Reported results:
  - isometric SfT is uniquely solvable under perspective imaging;
  - it is solvable up to discrete ambiguities under affine imaging;
  - conformal SfT is solvable only up to a few discrete ambiguities and a global scale.
  — [record](https://repository.mdx.ac.uk/item/z8098); [abstract index](https://manuscript.isc.ac/inventory/49/738844.htm)
- The CVPR 2012 precursor ("On template-based reconstruction from a single view: analytical solutions and proofs of well-posedness for developable, isometric and conformal surfaces") gives proofs of well-posedness for developable, isometric and conformal surfaces. — cited via the same [record](https://repository.mdx.ac.uk/item/z3z5z)
- Chhatkuli, Pizarro, Bartoli, "Stable Template-Based Isometric 3D Reconstruction in All Imaging Conditions by Linear Least-Squares", CVPR 2014. They restate that reconstructing an isometric surface from one image matched to a 3-D template is well-posed. — [CVF](https://openaccess.thecvf.com/content_cvpr_2014/papers/Chhatkuli_Stable_Template-Based_Isometric_2014_CVPR_paper.pdf)
- Perriollat, Hartley, Bartoli, "Monocular template-based reconstruction of inextensible surfaces", IJCV 95(2):124–137, 2011 (BMVC 2008 version). Their method:
  - uses point correspondences plus inextensibility to compute **upper bounds on the depth** of points;
  - takes the maximal Euclidean distance between two points from the template, since deformations are isometric to it.
  — [BMVC08 PDF](https://users.cecs.anu.edu.au/~hartley/Papers/PDF/Perriollat:BMVC08.pdf); [ANU record](https://researchportalplus.anu.edu.au/en/publications/monocular-template-based-reconstruction-of-inextensible-surfaces/)
- Brunet, Hartley, Bartoli (ACCV 2010): "the geodesic distance between two points is an upper bound to the Euclidean distance". — [PDF](https://users.cecs.anu.edu.au/~hartley/Papers/PDF/Brunet:ACCV-2010.pdf)
- Salzmann & Fua, "Reconstructing Sharply Folding Surfaces: A Convex Formulation", CVPR 2009. They replace equality distance constraints by inequalities (the mesh may shrink but not expand), which gives a convex problem that handles sharp folds without an initial guess. — [mlanthology](https://mlanthology.org/cvpr/2009/salzmann2009cvpr-reconstructing); [PDF](https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/Salzmann09.pdf)
- Parashar, Pizarro, Bartoli, "Isometric Non-Rigid Shape-from-Motion with Riemannian Geometry Solved in Linear Time", IEEE TPAMI 40(10):2442–2454, 2018. Cited from a later paper's reference list; I could not open the paper itself. — [arXiv 2011.11567 refs](https://arxiv.org/pdf/2011.11567.pdf)
- Parashar, Long, Salzmann, Fua, "A Closed-Form Solution to Local Non-Rigid Structure-from-Motion" (arXiv 2011.11567). It gives a system of equations in the surface normals "whose two solutions can be obtained in closed-form". This is a generic **two-fold discrete ambiguity** per point. — [arXiv](https://arxiv.org/abs/2011.11567)
- Parashar et al., "Robust Isometric Non-Rigid Structure-from-Motion", TPAMI 44(10):6409–6423, 2022. It adds a scale-independent measure of local isometric coherence. — [arXiv 2010.04690](https://arxiv.org/abs/2010.04690v2); [EPFL](https://infoscience.epfl.ch/items/2ff802f3-72d3-4e73-b2ee-8054efdd8796)
- Rigidity classics:
  - Smooth closed surfaces with positive Gauss curvature are determined by their metric (Cohn-Vossen 1923, extended by Herglotz and Pogorelov). — [Pogorelov survey, arXiv 0810.3844](https://arxiv.org/pdf/0810.3844)
  - Every strictly convex smooth closed surface is infinitesimally rigid. — [Izmestiev, arXiv 1105.5067](https://ar5iv.arxiv.org/html/1105.5067)
  - Some smooth non-convex surfaces of revolution do admit infinitesimal bendings (Cohn-Vossen). — [arXiv 1312.3266](https://arxiv.org/pdf/1312.3266)

### Inferences (own reasoning)
- **Why cloth is the worst case for rigidity theorems.** The rigidity results above need closed, convex surfaces with positive curvature (K > 0). Cloth is an open sheet with a flat rest state (K = 0 everywhere). By Gauss's Theorema Egregium (textbook fact), an isometric deformation keeps K = 0, so every reachable shape is **developable**: locally a ruled surface, which can bend about any family of straight rulings.
  - An open flat sheet is therefore maximally flexible: a family of bending deformations that is infinite-dimensional, with no rigidity.
  - Uniqueness in SfT comes **entirely from the image data**, not from the metric alone.
  - Corollary: the shape of any patch that is not seen is **not identifiable** from isometry. Only the set of shapes it could take is constrained.
- **Reachable set (own, exact).** Take any curve on the sheet from visible point v to hidden point h, with template (rest) length d_geo. An isometric or inextensible deformation keeps that curve's length, and a straight segment is the shortest path in 3-D, so |p_h − p_v| ≤ d_geo.
  - With several visible points v_i, the reachable set is an intersection of balls: p_h ∈ ∩_i B(p_{v_i}, d_geo(h, v_i)).
  - This is sharp for one visible point: a sheet folds freely, so any point of the ball can be reached, ignoring self-collision.
  - With a 3-D ball as the only prior (uniform-in-ball), the best estimate is the ball center, and the error satisfies E|e|² = (3/5) d², i.e. RMS = 0.775 d. The 2-D disc analogue is RMS = 0.707 d.
- **Link to the empirical reach cap** (hidden point within 1.3 × surface distance + 1.5 of a visible one):
  - Under exact inextensibility the correct cap is 1.0 × d_geo + 0.
  - The ×1.3 factor is equivalent to allowing up to 30 % stretch along the path. For a PBD/mass-spring cloth with maximum strain ε the honest cap is (1 + ε)·d_geo.
  - The +1.5 term absorbs discretization: the nearest visible particle is not exactly at the visibility boundary, and the geodesic is measured on a graph rather than the continuum. It also absorbs noise in the visible-point position estimates.
  - So the cap is a correct, conservative necessary condition. It is not a sufficient description of where the point actually is (see §3).
- **Discrete ambiguities are structural.** Two-fold normal ambiguities and fold-over vs fold-under cannot be resolved by first-order (pointwise) constraints alone. They need either perspective effects (Bartoli) or temporal/physics priors.

### Gaps
- I could not read the Bartoli TPAMI full text, so the exact theorem hypotheses are unverified (e.g. C² warps; which derivatives of the image warp are needed; behaviour at points with zero image-warp Jacobian). Check DOI 10.1109/TPAMI.2015.2392759.
- I found no source that states identifiability results for the **occluded** part of a template in SfT. Every result found concerns matched (visible) points, so the bounds in §3 are mine.

---

## 2. Observability of hidden states (rank conditions, Gramians) for a mass-spring/PBD cloth; continuous gauge vs discrete ambiguity

### Takeaway
Two kinds of non-recoverable mode exist:
- **Exactly unobservable**: directions that leave every measurement unchanged, to first order and for all time. Examples are tangential sliding under depth/silhouette-only sensing, and layer order.
- **Practically unobservable**: directions that are formally observable (the rank test passes in exact arithmetic) but have an exponentially small Gramian. An example is the far end of a spring chain observed at one end: the observability matrix has condition number ~10²⁷.

A filter must leave the first kind to the prior. It must keep the covariance of the second kind honest: do not let the filter become overconfident along it (the SLAM inconsistency lesson).

### Cited Findings
- Hermann & Krener, "Nonlinear Controllability and Observability", IEEE TAC AC-22(5):728–740, 1977. The observability rank condition (rank of the codistribution spanned by the differentials of the outputs and their repeated Lie derivatives) at x0 implies local weak observability at x0. Conversely, a locally weakly observable system satisfies the rank condition on an open dense set. The condition is sufficient but not necessary. — [PDF](https://www.fs.isy.liu.se/Edu/Courses/ObserversPhD/CourseMaterial/Hermann_Krener_1977.pdf)
- Huang, Mourikis, Roumeliotis (ISER 2008 / ICRA 2009, "Observability-based rules for designing consistent EKF SLAM estimators"):
  - nonlinear 2-D SLAM has 3 unobservable degrees of freedom, a global translation and rotation (a gauge freedom);
  - the standard EKF linearization has only 2, so the covariance shrinks "in directions of the state space where no information is available", which causes inconsistency;
  - First-Estimates-Jacobian and observability-constrained EKFs restore the correct unobservable subspace.
  — [PDF](https://intra.ece.ucr.edu/~mourikis/papers/HuangMourikisRoumeliotis2008.pdf); [UMN](https://experts.umn.edu/en/publications/observability-based-rules-for-designing-consistent-ekf-slam-estim/)

### Own derivations and calculations
1. **Static/quasi-static cloth (state not moving, x_dot ≈ 0).**
   - All Lie derivatives of h along f = 0 vanish, so the observability codistribution is just span{dh(x)}.
   - Locally observable directions = row space of the measurement Jacobian H. Unobservable directions = ker H.
   - A hidden particle has a zero column in H, so it is unobservable from that frame. It is recoverable **only** through constraints: inextensibility and bending treated as pseudo-measurements, or a prior.
   - Consequence: observability for a resting cloth comes entirely from the physics prior, not from dynamics.
2. **Depth carries zero information about tangential sliding.** Let a surface point move by δp, with unit normal n and camera ray v.
   - The depth change along the ray is δz = (n·δp)/(n·v).
   - So the Jacobian row is J = nᵀ/(n·v), and the Fisher information per depth pixel is F = n nᵀ / ((n·v)² σ_z²). This has **rank 1**.
   - Any δp in the tangent plane (n·δp = 0) gives δz = 0, so it carries zero Fisher information.
   - This holds for **every** surface, not just flat ones: tangential motion of material points along the surface does not move the surface as a geometric set.
   - For a flat, fronto-parallel sheet, the world in-plane (x, y) directions coincide with the tangent plane, so depth gives zero in-plane information.
   - Numerical check (σ_z = 0.01, the variance of one depth reading):
     - tilts of 0°, 30° and 60° give eigenvalues {0, 0, 1·10⁴}, {0, 0, 1.33·10⁴} and {0, 0, 4·10⁴};
     - the information along both tangent directions is exactly 0 (to 1e-12).
   - Tilt does not help. It only scales the normal information by 1/cos².
3. **Silhouette** (own). At an occluding contour the ray is tangent to the surface, and a contour pixel constrains only the displacement **normal to the contour within the image**. That is also rank 1 per contour sample, and only for points on the rim. Interior hidden points get silhouette information only indirectly, through constraints.
4. **Tracked points (with IDs).** Each tracked point gives rank 2 (image plane); adding depth makes it rank 3.
   - Only identity-carrying observations (texture or features) pin down the **material** coordinates, i.e. which particle is where.
   - Untextured depth plus silhouette leaves the gauge (the continuous family of measurement-invariant states) of tangential reparametrizations: δp = t(X) tangent, with the inextensibility constraint's linearization satisfied (an infinitesimal isometry of the surface onto itself).
   - For a flat region this includes rigid in-plane translation and rotation of the patch: a 3-parameter gauge per disconnected flat patch, the same structure as the SLAM gauge.
5. **Layer order (discrete ambiguity).** Take two folded layers under a camera that sees only the top layer. The states "layer A on top" and "layer B on top" (or fold-over vs fold-under) can produce identical depth maps and silhouettes.
   - This is not a rank deficiency of a Jacobian: the two states are isolated, a finite distance apart.
   - Local (rank-test) observability holds around each state while global observability fails. The Hermann–Krener *local* concept cannot detect it.
   - Only history (the temporal prior from the previous frames) or a texture difference resolves it. This parallels the two closed-form normal solutions of local NRSfM.
6. **Gramian and Kalman calculation, linear transverse mass-spring chain.**
   - Setup: 12 masses, k = m = 1, damping 0.05, dt = 0.1, one end attached and one end free.
   - Observing **node 0 only**:
     - a tridiagonal Jacobi system observed at an end is theoretically observable;
     - the numerical rank of the 24×24 observability matrix is 13/24 and its condition number is **2.1·10²⁷**, i.e. practically unobservable;
     - with process noise on velocities (variance 1e-4) and measurement variance 1e-4, the steady-state Kalman prediction std rises monotonically with distance from the observed node: 0.009, 0.059, 0.089, 0.107, …, 0.208 at node 11.
   - Observing nodes 0–2: rank 17/24, condition number 3.4·10²². The std is 0.007 for the observed nodes, then 0.057, 0.085, …, 0.178.
   - Lesson: "observable" in the Hermann–Krener sense says almost nothing useful for cloth. Use the Gramian's spectrum or the Riccati covariance per node.
7. **Practical rule** (own, SLAM analogy). Keep the gauge and layer-order directions out of the filter's information. Concretely:
   - do not let depth-only updates reduce the covariance in tangent directions;
   - linearize at first estimates;
   - and/or carry multiple hypotheses for the discrete layer order.

### Gaps
- I found no published observability analysis specific to PBD/mass-spring cloth with camera measurements. The above is my own application of the general theory.
- The global (non-local) observability of fold configurations is open as far as I found.

---

## 3. Error bounds for a hidden point vs geodesic distance d (chain calculation, CRB/PCRB, uniform-ball comparison, 2-D heuristics)

### Takeaway
The model is a chain whose heading (tangent direction) does a random walk, with per-joint bending std σ. If the heading at the last visible point is known, the hidden point's error grows as **RMS ≈ σ·√(n³/3)·l, i.e. ∝ d^1.5**, for d well below the persistence length l_p = 2l/σ². Beyond that it saturates toward random-coil growth ∝ √d.

If the heading at the last visible point is uncertain by σ0, a lever-arm term σ0·d dominates. **That gives linear growth in d, exactly the shape of the user's g = 1 + b·d/d0.** The bending-prior RMS never exceeds about 0.62–0.64·d, below the uniform-in-ball worst case (0.707 d in 2-D, 0.775 d in 3-D). The reach cap therefore acts as a tail truncation, not as the typical error.

On a 2-D sheet with a bending (thin-plate) prior, the variance grows about **∝ d²** for a flap hanging off an observed region, and **∝ R²** at the centre of a hidden hole of radius R.

### Cited Findings
- Tichavský, Muravchik, Nehorai, "Posterior Cramér-Rao Bounds for Discrete-Time Nonlinear Filtering", IEEE TSP 46(5):1386–1396, 1998. They derive a recursive PCRB from the van Trees posterior Cramér–Rao inequality, for multidimensional nonlinear and possibly non-Gaussian systems, including singular transition densities. — [dblp](https://dblp.uni-trier.de/rec/journals/tsp/TichavskyMN98.html); [WUSTL](https://profiles.wustl.edu/en/publications/posterior-cram%C3%A9r-rao-bounds-for-discrete-time-nonlinear-filtering-2/)
- Polymer-physics results for the same math (a chain with correlated bond directions):
  - Freely-rotating chain: ⟨R²⟩ = n l² (1 + cos θ)/(1 − cos θ) for large n, with persistence number −1/ln(cos θ). — [Yale notes](https://www.eng.yale.edu/polymers/docs/classes/polyphys/lecture_notes/2/handout2_wsu4.html)
  - Worm-like-chain limit: l_p = 2a/θ²; ⟨R²⟩ = 2 l_p L [1 − (l_p/L)(1 − e^{−L/l_p})] (Kratky–Porod); this tends to L² for L ≪ l_p and to 2 l_p L for L ≫ l_p. — [arXiv cond-mat/9705200](https://arxiv.org/pdf/cond-mat/9705200); [arXiv 1503.00959](https://arxiv.org/pdf/1503.00959); [Yale PDF](https://www.eng.yale.edu/polymers/docs/classes/polyphys/lecture_notes/2/handout2.pdf)
  - Note: polymer physics computes the spread of R around 0. We need the spread around the **conditional mean** E[x_n], which is different (below).

### Own derivation 1: 2-D planar inextensible chain, exact closed form
**Model.**
- Visible point at the origin with known heading θ0 = 0.
- Headings θ_k = θ_{k−1} + ε_k, with ε_k i.i.d. N(0, σ²).
- Hidden point position x_n = l Σ_{k=1..n} (cos θ_k, sin θ_k).
- Since θ_i − θ_k ~ N(0, |i−k|σ²), we have E[cos(θ_i − θ_k)] = ρ^{|i−k|} with ρ = e^{−σ²/2}, and E[e^{iθ_k}] = ρ^k.

**Exact MSE about the best (conditional-mean) predictor:**

E|x_n − E x_n|² = l² [ Σ_{i,k=1..n} ρ^{|i−k|} − (Σ_{k=1..n} ρ^k)² ]
               = l² [ n + 2 Σ_{m=1..n−1} (n−m) ρ^m − (ρ(1−ρⁿ)/(1−ρ))² ].

**Small-angle expansion.**
- Lateral component: y ≈ l Σ_k θ_k = l Σ_j (n−j+1) ε_j, so Var y = l²σ² Σ_{m=1..n} m² = **l²σ² n(n+1)(2n+1)/6 ≈ l²σ² n³/3**.
- Longitudinal component: its variance is O(σ⁴n⁴) and negligible.
- So **RMS ≈ σ l √(n³/3) = σ d^{1.5}/√(3l)**.
- Note that the mean point E x_n lies *closer* than d to the visible point. The best guess is foreshortened by Σρ^k ≈ n − σ² n²/4.

**Numbers** (l = 1; exact formula, small-angle formula, Monte Carlo with 20–50k samples):

| σ (rad) | n = d | exact MSE | small-angle | MC | RMS | RMS/d |
|---|---|---|---|---|---|---|
| 0.05 | 5 | 0.137 | 0.138 | 0.138 | 0.37 | 0.074 |
| 0.05 | 20 | 7.04 | 7.18 | 7.08 | 2.65 | 0.133 |
| 0.10 | 5 | 0.539 | 0.550 | 0.539 | 0.73 | 0.147 |
| 0.10 | 10 | 3.70 | 3.85 | 3.68 | 1.92 | 0.192 |
| 0.10 | 20 | 26.6 | 28.7 | 26.3 | 5.16 | 0.258 |
| 0.10 | 40 | 190.7 | 221.4 | 190.3 | 13.8 | 0.345 |
| 0.20 | 10 | 13.2 | 15.4 | 13.2 | 3.63 | 0.363 |
| 0.20 | 40 | 503.8 | 885.6 | 497.9 | 22.4 | 0.561 |

- The small-angle formula is accurate (within 5 %) while σ²n ≲ 0.4, i.e. while d is well below the persistence length l_p = 2l/σ² (200 links for σ = 0.1).
- **Comparison with the uniform-in-disc worst case** (RMS = 0.707 d). The maximum over n of the bending-model RMS/d is:

| σ (rad) | max RMS/d | reached at n | l_p (links) |
|---|---|---|---|
| 0.05 | 0.618 | 1512 | 800 |
| 0.10 | 0.618 | 376 | 200 |
| 0.20 | 0.621 | 93 | 50 |
| 0.30 | 0.625 | 40 | 22 |
| 0.50 | 0.640 | 13 | 8 |

  The maximum is always reached at n ≈ 1.9 l_p. For larger n the chain is a random coil and RMS/d → 0, since RMS ∝ √d. So a random-bending prior **always** beats the inextensibility-only worst case. It gains the most at small d, which is exactly where the cap is loose.

### Own derivation 2: uncertain heading at the last visible point
- If θ0 ~ N(0, σ0²), the lateral variance gains the lever-arm term (n l σ0)²: MSE ≈ l²σ² n³/3 + d² σ0².
- Check at σ = 0.1, σ0 = 0.2: n = 5, 10, 20 give small-angle 1.55, 7.85, 44.7 vs MC 1.49, 7.41, 40.1.
- The heading is estimated from two adjacent visible points each with position noise σ_p, so σ0 ≈ √2 σ_p / l.
- **Link to g = 1 + b·d/d0** (own). When the heading term dominates (σ0 d > σ √(d³/(3l)), i.e. d < 3 l σ0²/σ²), std ≈ √(σ_base² + σ0² d²), which is roughly linear in d. So a linear uncertainty-growth model fits whenever the error of the visible boundary's heading dominates, with b/d0 ≈ σ0/σ_base.
- Further out, intrinsic bending takes over and the honest growth is super-linear, ∝ d^1.5. Beyond l_p it is sub-linear, ∝ √d.
- Suggested form to test empirically: σ(d)² = σ_base² + σ0² d² + (σ²/3l) d³.

### Own derivation 3: is this a CRB/PCRB?
- For the linear-Gaussian small-angle model, the posterior covariance equals the Bayesian (van Trees) CRB exactly. So the formulas above *are* the PCRB for that model, and a recursive Tichavský PCRB along the chain reproduces them.
- For the hard reach constraint (uniform prior on a ball), the van Trees bound does not apply: it needs a smooth prior that vanishes at the boundary, and a uniform density has unbounded prior Fisher information at its edge. For hard support constraints one should instead use Ziv–Zakai or Weiss–Weinstein bounds. (This is standard estimation-theory background, but I found no source for it in this session; see Gaps.)
- Practically: the ball gives the guaranteed worst case 0.775 d (3-D), and the bending prior gives the expected case.

### Own derivation 4: 3-D chain
- Each joint bends in two independent directions (per-component std σ). Then each of the two lateral components has variance l²σ² n(n+1)(2n+1)/6, so **MSE₃D ≈ 2 l²σ² n³/3**.
- General exact form, with ρ = ⟨t_k·t_{k+1}⟩ (the mean tangent stays along t0): MSE = l² [Σ_{i,k} ρ^{|i−k|} − (Σ_k ρ^k)²].
- Uniform-in-ball worst case: (3/5) d².

### Own derivation 5: 2-D sheet heuristic, Gaussian thin-plate bending prior
- Model: out-of-plane height w on a near-flat 41×41 grid (h = 1), with precision Q = (Δ_h)ᵀΔ_h (discrete bending energy ∫(Δw)²) and Neumann boundaries. I computed the conditional variance given observed w on the visible set. The units are arbitrary (bending stiffness 1), so only the scaling matters.
- (a) **Hidden disc hole of radius R** with everything around it observed. The variance at the centre for R = 2, 4, 6, 8, 10, 14 is 0.18, 0.47, 0.95, 1.54, 2.37, 4.37. That is **var ≈ 0.022–0.03 R²**, slowly decreasing, consistent with an R² log-type law from the thin-plate Green's function.
- (b) **Flap**: an observed band of 6 rows (which also fixes the slope at the edge), with hidden cloth extending d rows to a free edge. The variance at d = 1, 2, 4, 8, 16, 24, 34 is 0.18, 0.52, 1.69, 6.42, 27.7, 63.0, 101.6, giving **var/d² ≈ 0.10–0.11** in the middle range. So the 2-D flap grows as d² (std ∝ d, linear again), slower than the 1-D chain's d³. The reason is that neighbouring "chains" are coupled sideways by the plate energy, which averages bending.
- Caveats: this is a linear Gaussian surrogate. It ignores the nonlinear developability constraint (K = 0) and the in-plane DOFs. Folds, which a Gaussian prior cannot represent, are the dominant cause of large hidden-region error, so treat these numbers as lower bounds on real cloth.
- Heuristic for the SDK (own): per hidden particle, use the geodesic distance to the visible boundary d and the "hole vs flap" topology. A point enclosed on all sides (hole) behaves like the R² case with R ≈ distance to the boundary; a free flap is worse, since the boundary is only on one side.

### Gaps
- I found no paper giving a PCRB for occluded cloth or for SfT hidden regions. The bounds here are my own.
- Ziv–Zakai and Weiss–Weinstein bounds for hard-support (ball) priors were not computed, and I found no citable source for them in this session.
- The 1.5 additive constant in the reach cap cannot be derived without knowing the user's units and mesh spacing.

---

## 4. Information gain: one extra tracked point, a silhouette, a depth reading (Fisher arguments)

### Takeaway
In a correlated-bending prior, information is very local. One tracked point **next to** the hidden point cuts its variance by about 160×. A point halfway along the chain cuts it by about 5×. A point on the far side cuts it by about 5×, and by about 9× if the far side's heading is also known. Depth and silhouette are rank-1 per sample along the surface normal or contour normal, and give exactly zero information along the tangent plane.

### Cited Findings
- The general framework (a measurement adds Fisher information Hᵀ R⁻¹ H to the information matrix, recursively) is the standard PCRB/Fisher-information recursion. — [Tichavský et al. 1998](https://dblp.uni-trier.de/rec/journals/tsp/TichavskyMN98.html)
- SfT single-point constraints come from the first-order warp derivatives (the Jacobian of the image warp) at matched points. — [Bartoli et al. 2015 record](https://repository.mdx.ac.uk/item/z8098). Detail unverified; see the Gaps of §1.

### Own calculations
- **Chain setup.** Small-angle lateral model, σ = 0.1, l = 1, a 20-link chain from a visible point with known heading, hidden target at link 10. Prior lateral variance = **3.85** (std 1.96).

| Extra observation (noise variance 1e-6) | Posterior variance at link 10 | Reduction |
|---|---|---|
| none | 3.85 | 1× |
| point at link 5 (between) | 0.777 | 5.0× |
| point at link 20 (far side; bridge) | 0.804 | 4.8× |
| points at links 19 & 20 (far side, position + heading) | 0.416 | 9.3× |
| point at link 11 (neighbour) | 0.024 | 160× |

  - The gain from observing the hidden point's neighbourhood is huge, because the posterior variance scales with the cube of the residual distance.
  - **Bridge effect**: observing both sides converts an integrated random walk into a bridge, which cuts variance by about 5×. With headings known on both sides it is about 9×.
- **Rule of thumb** (own). Information value of an extra tracked point ∝ how far it shrinks the distance d_eff to the nearest constraint, with var ∝ d_eff³ in 1-D and ∝ d_eff² in 2-D. Prioritize tracks in the **interior of large hidden or ambiguous regions** and near fold lines.
- **Depth reading at a hidden-adjacent visible point**: F = n nᵀ / (σ_z² (n·v)²). It is rank 1 along the normal and has zero tangent information, flat or not.
  - It still helps hidden points indirectly: the normal at the visibility boundary fixes the out-of-plane heading, which removes the lever-arm term σ0·d of derivation 2, and that term dominates for small d.
  - Depth gradients (normals) estimated over a visible boundary strip are therefore valuable for hidden-point prediction, even though they say nothing about sliding.
- **Silhouette**: rank 1 per contour sample, normal to the contour in the image, and only for rim points. It bounds the *extent* of the hidden region (cloth cannot be outside the silhouette in the image), which is an inequality constraint: a truncation like the reach ball, not a Gaussian information gain.
- **When does depth give zero in-plane information?** Always for tangent-plane directions; see §2 item 2. For a flat fronto-parallel sheet the tangent plane *is* the world x-y plane, so depth has exactly zero x-y information: ∂z/∂x = ∂z/∂y = 0, so the Jacobian columns for x and y vanish.

### Gaps
- I did not quantify how much an occluding contour reduces uncertainty for interior hidden points, because inequality constraints do not fit Fisher-information analysis. A truncated-Gaussian or sampling study would be needed.
- I found no published information-gain study for active cloth perception citable here.
