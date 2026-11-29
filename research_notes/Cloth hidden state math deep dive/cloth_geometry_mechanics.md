# Cloth geometry and mechanics as priors and constraints for hidden cloth parts

Scope: the equations, energies and invariants of thin sheets, and how they constrain regions of cloth the camera cannot see. Calculations were done on the CPU with numpy (no GPU). The script is at `D:\PythonTemp\claude\4bbc2fb683989f28\3ad1f87c-a7b3-4f8c-b9d7-c5e069f3fbbc\scratchpad\cloth_calc.py`. Its outputs are quoted below.

**Unit convention.** B is bending rigidity per unit width (N·m). This is what the Kawabata KES-FB2 tester reports in gf·cm²/cm, where 1 gf·cm²/cm = 9.807e-5 N·m. ρ_s is areal density (kg/m²). g = 9.81 m/s².

**Important correction to the brief.** The brief's "loop radius ~ sqrt(B/(ρ g))" is not dimensionally consistent when B is in N·m and ρ_s in kg/m². B/(ρ_s g) has units of m³, so the physical length is the cube root, ℓ_eg = (B/(ρ_s g))^(1/3). The square root gives m^1.5. The square-root form is only correct when B is in N·m² (a whole beam) and the load is per unit length (N/m). This matches the literature definition below.

---

## Q1. Discrete differential geometry of thin shells: bending energies, isometry, developability, angle defect. What is preserved, and how to check or enforce it cheaply

### Takeaway
For cloth, the near-exact invariant is the **intrinsic metric**: edge lengths, and therefore triangle angles, areas, geodesic distances and angle defects (≈0 everywhere for a sheet cut flat). Bending only changes dihedral angles. The cheapest strong constraints on a hidden region are:
- (a) edge-length / strain-limit constraints;
- (b) the inequality "3D distance ≤ rest geodesic distance" between any two material points, which bounds where hidden points can be relative to visible ones;
- (c) a dihedral-angle or quadratic (Bergou) bending energy as a smoothness prior.

An angle-defect penalty adds little beyond edge-length constraints. If all edge lengths are exact, every angle defect is preserved automatically. It is still useful as a cheap, scale-free diagnostic of how much an ensemble member has stretched.

### Cited findings
- **Discrete Shells (Grinspun, Hirani, Desbrun, Schröder; ACM SIGGRAPH/Eurographics SCA 2003, pp. 62–67).** The bending energy is a sum over interior edges. Each term is a squared difference between the deformed and rest dihedral angles, weighted by stiffness × edge length², and normalized by the summed area of the two adjacent triangles (approximately E_b = Σ_e k_b · (θ_e − θ̄_e)² · |ē|² / Ā_e). — [Eurographics DL](https://diglib.eg.org/handle/10.2312/SCA.SCA03.062-067); [Caltech page](https://multires.caltech.edu/pubs/DS-CDROM); secondary description: [Jacobson, "Bending Diamonds"](https://www.cs.toronto.edu/~jacobson/weblog/bending-diamonds.html). Jacobson notes that the dihedral-angle convention (signed vs. unsigned, π-offset) changes the range of values, so check the convention when implementing.
- **Quadratic bending model / isometric bending model (Bergou, Wardetzky, Harmon, Zorin, Grinspun; SGP 2006, pp. 227–230).** Full text read.
  - Continuous energy: E_b = ½∫H² dA, rewritten as ½∫⟨Δx, Δx⟩ dA because the mean-curvature normal equals the Laplace–Beltrami operator applied to the embedding. The Laplace–Beltrami operator "remains unchanged under isometric deformations", so under isometry the energy is **quadratic in positions**: E_b(x) = ½ xᵀQx with Q = Lᵀ M⁻¹ L, a constant Hessian.
  - Local stencil per interior edge e0 (triangles t0, t1; vertices x0..x3): Q(e0) = 3/(A0+A1) · K0ᵀK0, where K0 = (c03+c04, c01+c02, c01+c03, c02+c04) and c_jk = cot∠(e_j, e_k).
  - The model is motivated by cloth, where "membrane (stretching) stiffness is greater than bending stiffness by four or more orders of magnitude".
  - They show it is the linearization, about a flat rest state, of the common hinge and dihedral models (Bridson et al. 2003; Grinspun et al. 2003).
  - Speed: 7–11× faster bending-force computation and a typical 2–3× faster overall simulation (meshes of 400–25,600 vertices). The drape over a sphere is qualitatively the same as with the nonlinear hinge model. — [PDF](https://cs.columbia.edu/cg/pdfs/9_QuadBend.pdf); [project page](https://www.cs.columbia.edu/cg/quadratic); [EG DL](https://diglib.eg.org/handle/10.2312/SGP.SGP06.227-230)
- **Discrete isometry definition.** In the same paper, a triangle mesh "deforms isometrically if its inner metric does not change, i.e., if all edge lengths remain invariant". — [Bergou et al. 2006](https://cs.columbia.edu/cg/pdfs/9_QuadBend.pdf)
- **Developability of Triangle Meshes (Stein, Grinspun, Crane; ACM TOG 37(4), SIGGRAPH 2018, DOI 10.1145/3197517.3201303).**
  - Defines discrete developability to capture both flattenability and the presence of straight ruling lines, using a local "hinge" condition on the vertex star.
  - Optimization is gradient descent on an energy supported on vertex stars. It yields developable pieces separated by seam curves without explicit clustering. — [project page](https://www.cs.cmu.edu/~kmcrane/Projects/DiscreteDevelopable/); [NSF PAR copy](https://par.nsf.gov/servlets/purl/10060771)
- **Cloth inextensibility used directly in robotics.** Cusumano-Towner et al. simulate garments as triangle meshes where "each triangle element is strain-limited and bending energy and collisions are ignored". They relax this to a convex problem. — [ICRA 2011 PDF](https://escholarship.org/content/qt56k3j5pz/qt56k3j5pz.pdf?t=rbsh48)

### Inferences (my own derivations; standard discrete differential geometry)
- **Invariants for a sheet cut flat** (rest state planar; holds exactly for exact isometries, and approximately for cloth with small in-plane strain):
  1. Edge lengths ℓ_ij.
  2. Interior triangle angles, which are a function of the three edge lengths.
  3. Triangle areas, and so total area.
  4. Angle defect K_v = 2π − Σ(incident angles) = 0 at every interior vertex.
  5. Boundary geodesic curvature (the sum of angles at boundary vertices), so Gauss–Bonnet stays satisfied.
  6. Geodesic distances on the surface.
  
  Since 2–6 are all functions of edge lengths, edge-length constraints imply them. An angle-defect penalty is redundant as a constraint, but |K_v| is a cheap per-vertex stretch or shear indicator (scale-free, one pass over faces).
- **Not preserved under folding:** dihedral angles, mean curvature, 3D Euclidean distances between material points, and the convex hull.
- **Key cheap inequality ("inextensibility cone").** For any two material points p and q, |x(p) − x(q)| ≤ d_geo,rest(p, q). For a convex flat pattern, d_geo,rest is just the 2D distance in the pattern. For a T-shirt pattern with seams, it is the shortest path in the sewn rest mesh.
  - A hidden vertex must therefore lie in the intersection of balls centred at every visible tracked point, with radii equal to their rest distances (times 1 + ε for fabric stretch; knits stretch more, so ε must be larger).
  - Cost: O(#hidden × #anchors) per ensemble member.
  - It is the main geometric prior on unseen regions: it is exact and does not depend on material parameters.
- **Enforcing on an ensemble member.** Two to five Gauss–Seidel or Jacobi iterations of PBD/XPBD distance constraints per edge project a sample back onto (near-)isometry. Each iteration is linear in the number of edges. Add Bergou's constant-Q bending energy as a quadratic prior: one sparse matrix-vector product gives gradient Qx, and the log-likelihood term is −½ xᵀQx / σ².
- **Developability as a prior.** A flat-cut garment panel, away from creases, is developable: Gaussian curvature is 0, and the surface is ruled by straight lines. A hidden smooth region between two visible boundaries should therefore be roughly ruled. Infilling by straight rulings between visible boundary curves is a geometrically justified default. This is an inference; I found no paper that uses it for cloth state estimation.

### Gaps
- I did not retrieve the exact Discrete Shells formula from the original PDF. The normalization above comes from the secondary source (Jacobson).
- I found no quantitative study of how much angle defect real cotton jersey shows under typical folding. Knit stretch of several percent is plausible, but I have no source for it.

---

## Q2. Folding mechanics: elasto-gravity length, fold-loop size, wrinkle wavelength. Numbers for cotton T-shirt fabric, and what they imply for where hidden layers are

### Takeaway
The length that controls folds is ℓ_eg = (B/(ρ_s g))^(1/3). For cotton T-shirt jersey (B ≈ 2e-6 to 1e-5 N·m, ρ_s ≈ 0.15 kg/m²) it comes to **≈ 11–19 mm**.

For a fold lying on a table, my heavy-elastica solution gives these positions measured from the visible fold edge:
- The loop rises **≈ 0.91 ℓ_eg (≈ 10–17 mm)** off the bottom layer.
- The bottom layer lifts off the table ≈ 0.76 ℓ_eg (≈ 8–14 mm) behind the edge.
- The folded-over top layer touches down ≈ 3.24 ℓ_eg (≈ 36–61 mm) behind the edge.

So a folded-over hidden layer is confined to a strip a few centimetres wide behind the visible fold edge, and lies flat on the lower layer beyond it.

Tension wrinkles or folds in a hanging garment are much larger, at centimetre to decimetre scale: (BL²/T)^(1/4) ≈ 2–6 cm, and 2π times that is 14–36 cm.

### Cited findings
- **Elasto-gravity length.** Marzin, Venkateswaran, Xi, Jung, Brun, "The physics of crêpes: Elasto-gravity control of soft folding" (arXiv:2602.15574, 2026; preprint, not peer reviewed).
  - Definition: ℓ_eg = (B/(ρ g w h))^(1/3), with B = E h³ w / (12(1 − ν²)) for the whole strip. Dividing B by w gives exactly (B_per-width / (ρ_s g))^(1/3).
  - The free fold is modelled as an inextensible heavy elastica: θ″ + n_y cos θ − n_x sin θ = 0.
  - "H ≈ ℓ_eg is a very good estimate for the fold height, regardless of the gap."
  - Theory gives a height of H₋ = 0.93 ℓ_eg at instability and a flat-end onset at free length b₊ = 4.68 ℓ_eg (experiment 4.69 ± 0.29).
  - A fold on a strip spans 4.8–7.2 ℓ_eg, which bounds how many folds can be stacked.
  - Friction limits stability through |n_x| < μ|n_y|; for μ > 0.39 only a flip instability occurs. Measured μ ≈ 0.28 ± 0.04 for their materials (PET and elastomer, not fabric).
  - Unfolding speed scales as v ≈ 2.1–2.9 √(g ℓ_eg). — [arXiv HTML](https://arxiv.org/html/2602.15574v1); [abs](https://arxiv.org/abs/2602.15574)
- **Same length in heavy-sheet work.** Yoshida & Wada, "Wrinkles, rucks, and folds formed in a heavy sheet on a frictional surface" (arXiv:2601.00313, 2026), use ℓ_eg = (B/(ρ g t W))^(1/3), described as "the classical choice based on heavy elastica theory". Friction adds a parameter comparing frictional forces with elastic-gravitational ones. — [arXiv](https://arxiv.org/abs/2601.00313)
- **Definitions vary between papers.** The "elasto-gravitational length" for a sheet floating on a liquid is (B/(ρ_liquid g))^(1/4), a Winkler-foundation case. Do not mix the two. — per search summary of related wrinkling literature, [arXiv 2602.15574 context](https://arxiv.org/html/2602.15574)
- **Cerda & Mahadevan, "Geometry and Physics of Wrinkling", PRL 90, 074302 (2003).**
  - This is a far-from-threshold theory. Wavelength: λ ~ (B/K)^(1/4), where K is the effective foundation stiffness.
  - For a sheet stretched by tension T over length L, K_eff = T/L², so λ ~ (B L²/T)^(1/4) ∝ L^(1/2) t^(1/2) (Y/T)^(1/4). — [APS](https://link.aps.org/doi/10.1103/PhysRevLett.90.074302); formula as restated in [Stretching Hookean ribbons, arXiv 2012.13051](https://ar5iv.arxiv.org/html/2012.13051)
  - Later work finds the **amplitude** prediction overestimates measured amplitudes. The wavelength-versus-tension trend is consistent with the theory. — [arXiv 1906.10054](https://arxiv.org/pdf/1906.10054); [arXiv 2012.13051](https://ar5iv.arxiv.org/html/2012.13051)
- **Hanging drapes.** Bella & Kohn, "The coarsening of folds in hanging drapes" (arXiv:1507.08034, 2015; geometrically linear Föppl–von Kármán model, ν = 0).
  - Fold length scale varies with height.
  - In the zero-thickness limit, gravity sets the energy.
  - They prove matching upper and lower bounds for the finite-thickness correction. Self-similar "wrinklon" coarsening is optimal in one regime, and lateral spreading in others. — [arXiv](https://arxiv.org/abs/1507.08034)
- **Fabric bending rigidity values.** KES-FB2 on plain-woven cotton, polyester and blends: B = 0.018–0.119 gf·cm²/cm, which is ≈ 1.8e-6 to 1.2e-5 N·m by the conversion above. The heaviest fabric there was 202.4 g/m². — [search summary of core.ac.uk study](https://core.ac.uk/download/297998452.pdf). A slide-method study reports KES-B of 0.006–0.191 gf·cm²/cm (mean 0.067), ≈ 5.9e-7 to 1.9e-5 N·m. — [Tochigi IRI report](https://iri.pref.tochigi.lg.jp/content/files/openlab/k-14_2025.pdf). Single-jersey knits show the lowest flexural rigidity among knit structures, and interlock the highest. — [search summary, ktu.edu](https://epubl.ktu.edu/object/elaba:120244967/120244967.pdf)

### Calculations (numpy; values in the script output)
**1. ℓ_eg = (B/(ρ_s g))^(1/3) in mm.**

| B (N·m) \ ρ_s (kg/m²) | 0.10 | 0.15 | 0.20 | 0.30 |
|---|---|---|---|---|
| 1e-6 | 10.1 | 8.8 | 8.0 | 7.0 |
| 3e-6 | 14.5 | 12.7 | 11.5 | 10.1 |
| 1e-5 | 21.7 | 18.9 | 17.2 | 15.0 |
| 3e-5 | 31.3 | 27.3 | 24.8 | 21.7 |
| 1e-4 | 46.7 | 40.8 | 37.1 | 32.4 |

- Across the whole range in the brief (B 1e-6 to 1e-4 N·m, ρ_s 0.1–0.3 kg/m²), ℓ_eg is 7–47 mm.
- The cotton T-shirt case (B ≈ 3e-6 to 1e-5, ρ_s ≈ 0.15) gives **ℓ_eg ≈ 12.7–18.9 mm**.
- Check against Peirce's cantilever test: the bending length c is the same quantity. A 41.5° cantilever overhang equals 2c, so 25–38 mm for this fabric. That is a plausible cloth-hand value.
- The brief's sqrt form gives 0.8–8 "mm", but in units of m^1.5. It is not a valid length.

**2. Shape of a fold lying on a table** (sheet folded back over itself; heavy inextensible elastica; zero curvature where it meets each layer; zero thickness; no adhesion).
- Setup: θ″ = −[cos θ (N_y0 + s) − sin θ N_x0], with arc length s in units of ℓ_eg. Boundary conditions: θ = 0, θ′ = 0, y = 0 at the start; θ = π, θ′ = 0, y = 0 at the end. Solved by RK4 shooting with Newton iteration from 125 starting points.
- All starting points converged to **one solution**: N_x0 = 0 (no horizontal force, as expected without friction), N_y0 = −3.745, arc length 4.683 ℓ_eg.
  - Loop height H = 0.907 ℓ_eg.
  - The outermost point (the visible fold edge) is 0.757 ℓ_eg beyond where the bottom layer lifts off.
  - The top layer touches down 2.485 ℓ_eg behind that lift-off point, i.e. 3.24 ℓ_eg behind the fold edge.
- **Cross-check:** the arc length 4.683 matches Marzin et al.'s b₊ = 4.68 ℓ_eg (flat-end onset), and H = 0.907 ℓ_eg matches their H ≈ 0.93 ℓ_eg. This independently confirms both the calculation and the cube-root scaling.
- T-shirt numbers for ℓ_eg = 12.7–18.9 mm:
  - loop height 11.5–17.1 mm;
  - bottom layer lifts off 9.6–14.3 mm behind the edge;
  - top layer touches down 41–61 mm behind the edge;
  - loop arc length 59–89 mm.

**3. Tension wrinkles in a garment hanging from two grasp points.** Use T ≈ ρ_s g z (the weight hanging below depth z, per unit width) and the grasp spacing L as the "stretched length".
- B = 3e-6, L = 0.2 m, z = 0.1–0.3 m: (BL²/T)^(1/4) = 23–30 mm (×2π = 14–19 cm).
- B = 1e-5, L = 0.4 m: 44–57 mm (×2π = 27–36 cm).
- The prefactor is not pinned down (see Gaps). Read these as order-of-magnitude: hanging-garment folds are a few to ~30 cm apart, and coarsen with distance from the grasp line (Bella & Kohn).

### Inferences
- **Folded-over layer prior.** Given a visible fold edge (a curve on the image or depth map), the hidden part of the folded layer lies:
  - in a "racquet" loop of height ≈ 0.9 ℓ_eg (≈ 1–2 cm for a T-shirt) above the lower layer;
  - in contact with, and parallel to, the lower layer once it is more than ≈ 3.2 ℓ_eg (≈ 4–6 cm) back from the edge.
  
  This is a 1D cross-section profile that can be swept along the fold edge. It gives a parametric template for each ensemble member's hidden region with one material parameter, ℓ_eg, which can be estimated from any visible loop height.
- **The fold edge is a material line.** For an isometric fold, the material curve that becomes the fold line is a geodesic of the rest pattern only when the fold is a straight line in the flat pattern (a reflection across that line). A straight crease in the pattern is a straight line in 3D, and the folded part is the mirror image of the unfolded part across it. This is a classic geometric fact, not sourced here. For a flat-folded garment, the hidden layer's outline is therefore the reflection of the missing pattern part across the visible fold line. This is a very strong prior: once the crease line is detected, the hidden layer's 2D footprint is determined exactly.
- **Real cloth:** creased or pressed folds (plastic yarn set, hysteresis, friction) give smaller loops than the elastic ℓ_eg estimate. Use 0.9 ℓ_eg as an upper bound on loop height rather than a point estimate.
- **Practical consequence:** visible loop height directly estimates ℓ_eg, and therefore B/ρ_s. That gives a visual system-identification channel for the bending parameter.

### Gaps
- I found no KES-B value specifically for 100% cotton single jersey T-shirt fabric. 3e-6 to 1e-5 N·m is my estimate from woven-cotton KES data and the statement that jersey is among the least rigid knits. T-shirt areal density (≈ 140–200 g/m²) is general knowledge, not sourced here.
- I did not read the full text of Cerda & Mahadevan 2003, so the exact prefactor (whether λ = 2π(B/K)^(1/4) or another constant) is unverified.
- The loop calculation assumes zero thickness, no adhesion, no friction at the touch-down point, and isotropic B. Knit fabric is anisotropic in bending (wale vs. course). Its effect is not quantified here.

---

## Q3. Contact between layers: friction, stacking, separation, parallelism

### Takeaway
Wherever the folded-over top layer is in contact (beyond ≈ 3.2 ℓ_eg from the fold edge), it lies parallel to the layer beneath. Its offset is one fabric thickness (≈ 0.5–1 mm for jersey, which is below most depth-sensor noise), so the hidden layer can be modelled as "visible surface minus one thickness along the normal".

Coulomb friction (μ of order 0.3 in the one folding study I found) allows folds and rucks to hold non-equilibrium shapes, because tangential force can be up to μ × normal force. Equilibrium alone therefore underdetermines in-plane sliding of stacked layers; history matters.

### Cited findings
- In the fold-stability analysis, friction enters as |n_x| < μ|n_y| at the contact. Measured μ ≈ 0.28 ± 0.04; for μ > 0.39, folds fail by flipping rather than slipping. — [Marzin et al. 2026](https://arxiv.org/html/2602.15574v1)
- With interfacial friction, heavy-sheet rucks and folds depend on an extra nondimensional friction-versus-elasto-gravity parameter, and folds can persist after rucks collapse on unloading, i.e. they are history-dependent. — [Yoshida & Wada 2026](https://arxiv.org/abs/2601.00313)
- Fabric-on-fabric friction depends on yarn structure, crimp height and direction (grain). Standard tests use a sled (e.g. 200 g, 6.4 × 6.4 cm, 20 cm/min) or an inclined plane. Friction coefficients fall with increasing normal load. — [search summary of Autex Res. J. 2019](https://www.degruyterbrill.com/document/doi/10.2478/aut-2019-0050/pdf); [USPTO 5782819](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/5782819)
- Constrained-elastica results: multiple equilibria arise from geometric nonlinearity and "the freedom to distribute length in flat contacts". Uniqueness is proven only for folds touching the compressing plates at their ends. — [HAL hal-00082251 (search snippet; page blocked)](https://hal.archives-ouvertes.fr/hal-00082251)

### Inferences
- **Stacked-layer model.** In a contact zone, the hidden layer surface is x_hidden(u) ≈ x_visible(u') − h n(u'), with h ≈ fabric thickness. The material correspondence u ↔ u' comes from the fold reflection in Q2. Since h is well below the noise of consumer depth sensors (several mm), treat the stack as a single depth surface with a known layer count, and encode h as a collision or "no-interpenetration" constraint: signed distance ≥ h.
- **Parallel layers are an energy minimum.** Under gravity on a flat support, any non-parallel gap costs bending energy and gravitational potential. With friction, small gaps (puckers) can persist; their size is bounded by ℓ_eg.
- **Contact lets in-plane sliding go unobserved.** Under friction, the tangential position of a hidden layer relative to the one above it is not fixed by statics. It is constrained only by the reflection or isometry prior and by history (tracking).
- **Layer count.** The crêpe study's bound (each fold spans 4.8–7.2 ℓ_eg) means that, for ℓ_eg ≈ 15 mm, stable elastic folds on a flat sheet are ≥ 7 cm wide. It also implies a maximum number of stacked elastic folds per garment length. This applies to "soft" elastic folds; creased folds can be narrower.

### Gaps
- I found no reliable measured value of the cotton-on-cotton static or kinetic friction coefficient. The 0.28 above is for non-textile materials.
- I found no source for cotton jersey thickness. 0.5–1 mm is general knowledge, consistent with the brief's 0.3–1 mm, but unverified here.

---

## Q4. Continuum vs. discrete models (mass-spring, FEM, PBD/XPBD) and parameter identification

### Takeaway
For state estimation, the model's accuracy matters less than its invariants. Any model that enforces near-inextensibility (strain limiting, or stiff XPBD distance constraints) plus some bending energy reproduces the key geometry (isometry, ℓ_eg-scale folds).

XPBD makes stiffness independent of iteration count and time step, so parameters such as compliance carry over between solver settings. This matters if B is identified once and then reused. Differentiable cloth simulators (DiffCloth-type solvers, DiffXPBD) make gradient-based identification of B and ρ_s feasible.

### Cited findings
- **XPBD** (Macklin, Müller, Chentanez; MIG 2016, DOI 10.1145/2994258.2994272). Solves PBD's problem that constraint stiffness depends on iteration count and time step, giving consistent compliant constraints. — [PDF](https://matthias-research.github.io/pages/publications/XPBD.pdf); [bib](https://researchr.org/publication/MacklinMC16/bibtex)
- **DiffXPBD** (Stuyck & Chen 2023) gives analytic gradients of XPBD for inverse problems. — [arXiv 2301.01396](https://arxiv.org/abs/2301.01396)
- **Differentiable Cloth Simulation for Inverse Problems** (Liang, Lin, Koltun; NeurIPS 2019).
  - Gradients through collision response use a QR decomposition of a much smaller system: the linear system is 10–20× smaller, and backpropagation is 60–130× faster.
  - Applied to physical parameter estimation and motion control. — [NeurIPS](https://proceedings.neurips.cc/paper/2019/hash/28f0b864598a1291557bed248a998d4e-Abstract.html)
- **Isometric bending model.** It "carries over" material parameters from the nonlinear hinge model without retuning. It is valid when membrane stiffness exceeds bending stiffness by ≥ 10⁴. — [Bergou et al. 2006](https://cs.columbia.edu/cg/pdfs/9_QuadBend.pdf)
- **Convex strain-limited cloth.** Cusumano-Towner et al. relax a strain-limiting FEM (bending and collisions ignored) to convex optimization. It is used both as the HMM transition model and as the observation model. — [ICRA 2011](https://escholarship.org/content/qt56k3j5pz/qt56k3j5pz.pdf?t=rbsh48)
- **Classic references, from prior knowledge; not fetched this session:**
  - Baraff & Witkin, "Large Steps in Cloth Simulation", SIGGRAPH 1998 (implicit Euler, triangle stretch, shear and bend conditions), DOI 10.1145/280814.280821.
  - Bridson, Fedkiw & Anderson, "Robust Treatment of Collisions, Contact and Friction for Cloth Animation", SIGGRAPH 2002 / ACM TOG 21(3), DOI 10.1145/566654.566623.
  
  Their DOIs and claims should be checked before they are cited formally.

### Inferences
- **Mass-spring and PBD distance constraints** reproduce isometry (stiff edges) but give mesh-dependent bending and shear. Bending stiffness in PBD without XPBD depends on iteration count, so a B identified in one setting will not transfer.
- **For an ensemble/particle filter:** a cheap "projection" step (a few XPBD iterations with distance, bending and collision constraints) is enough to make each member physically plausible. A full FEM solver is not needed for the prior.
- **Parameter identification options:**
  - (a) Analytic: estimate ℓ_eg from visible fold-loop heights or a cantilever overhang (Q2), then B = ρ_s g ℓ_eg³.
  - (b) Differentiable simulation or adjoint methods on longer sequences.
  
  Option (a) is closed-form and needs no GPU. Note that ρ_s and B appear only as the ratio B/ρ_s in static gravity-bending problems, so statics identifies only ℓ_eg. Dynamics are needed to separate them; this is a standard dimensional argument.

### Gaps
- I found no head-to-head quantitative accuracy comparison (mass-spring vs. FEM vs. XPBD against measured fabric) in this session.
- The adjoint-method details (e.g. the Hessian-free adjoint for the implicit Euler step) were not read in full.

---

## Q5. Uniqueness of equilibrium shapes for hanging cloth: is the hidden state of a hanging garment determined by grasp points and material?

### Takeaway
Largely yes in the **inextensible, bending-free limit**. Cusumano-Towner et al. state that their strain-limited model (no bending, no collisions) "has a unique minimum-energy configuration when some points in the mesh are fixed" at the grasp locations. They build an HMM on this, using hanging height and silhouette as observations.

With bending added, uniqueness can fail: heavy-elastica results show bifurcations above a critical weight-to-stiffness ratio, and fold patterns in drapes are non-unique and history-dependent. Overall shape is nearly determined by grasp points, while fine fold positions (spacing ~ cm to tens of cm) are not.

### Cited findings
- "This model has a unique minimum-energy configuration (X_t) when some points in the mesh are fixed at the locations (g_l, g_r)." The model uses strain-limited triangles, ignores bending and collisions, and is solved by convex optimization.
  - The HMM observation model uses "the height of the article when held by a single gripper and the silhouette of the article when held by two grippers".
  - The paper cites Osawa et al., where iteratively regrasping the lowest-hanging point "leads to a relatively small number of fixed points". — [Cusumano-Towner, Singh, Miller, O'Brien, Abbeel, ICRA 2011](https://escholarship.org/content/qt56k3j5pz/qt56k3j5pz.pdf?t=rbsh48); [project page](https://rll.berkeley.edu/ICRA_2011)
- **Heavy cantilever (Wang 1981, Q. Appl. Math. 39(2)).** "Whenever K reaches a critical value, bifurcations of the solutions occur", where K ∝ density × length / flexural rigidity. Non-uniqueness shows up as "flipping". — [AMS](https://www.ams.org/journals/qam/1981-39-02/S0033-569X-1981-0625473-8)
- **Heavy elastica boundary-value problems (Hsu & Hwang, 1988).** A unique solution holds for all end angles a ∈ [0, π] when a dimensionless load parameter is below a threshold. — [NYCU PDF](https://ir.lib.nycu.edu.tw/bitstream/11536/4512/1/A1988P029900007.pdf) (search snippet)
- **Hanging drapes (Bella & Kohn).** In the thin limit, the sheet "hangs straight down, under tension due to the force of gravity". Fold structure is a finite-thickness correction with several competing constructions (wrinklon coarsening vs. lateral spreading), so the fold pattern is not unique in general. — [arXiv 1507.08034](https://arxiv.org/abs/1507.08034)
- **My fold-on-table calculation (Q2):** a free, frictionless elastic fold gave a single solution family. All 125 starting guesses converged to one solution, which is local evidence of uniqueness for that boundary-value problem. — this note's calculation, consistent with [Marzin et al. 2026](https://arxiv.org/html/2602.15574v1)

### Inferences
- **Dimensionless check for a hanging garment.** The heavy-elastica parameter is (garment length / ℓ_eg)³. For a T-shirt (length ~0.7 m, ℓ_eg ~15 mm) this is ~(47)³ ≈ 1e5. That is far into the gravity-dominated, membrane-like regime: the garment behaves almost like an inextensible, bending-free net, where the Cusumano-Towner uniqueness result applies.
  - What remains undetermined is a small-scale fold or wrinkle field (scale ~ (BL²/T)^(1/4), a few cm) plus discrete choices: which way a fold flips, how sleeves overlap, and self-contact.
  - In-plane slack directions where the sheet is in compression are not fixed by the bending-free model. Its unique minimum concerns positions, but sagging, compressive regions can admit many near-equal-energy fold arrangements. This is my interpretation, not stated in the paper.
- **Practical prior for a hanging state.** Simulate (or solve the convex strain-limited problem) from the known grasp points to get the coarse hidden shape. Then sample only the low-energy fold modes (wavelength ~ the Q2 scales) and discrete overlap choices in the ensemble. Grasping the lowest point repeatedly collapses the state to a few fixed points (Osawa), which makes the hidden configuration nearly known.
- Bending makes the solution unique only below a critical length/ℓ_eg ratio (Hsu–Hwang, Wang). Garments are far above it, so uniqueness should be expected for the coarse membrane shape, not for detailed folds.

### Gaps
- I found no theorem on uniqueness of equilibrium for a 2D heavy sheet with bending hanging from two points. The available results are for 1D rods (heavy elastica) or for scaling bounds (Bella & Kohn).
- I did not obtain quantitative accuracy numbers for the HMM state estimation in Cusumano-Towner et al. ("accurately estimates" is the paper's wording). I also did not read the original Osawa et al. paper, which is cited only through Cusumano-Towner.
