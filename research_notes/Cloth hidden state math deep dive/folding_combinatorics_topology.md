# Folding combinatorics, topology and complexity of layer ordering (for hidden-point layer estimation)

Scope: the math of how many layer orders ("layer-order hypotheses") a folded sheet can have, how hard it is to find or check one, and which topological quantities could rule hypotheses in or out against sensor data. All explicit numbers marked "computed" come from small CPU-only Python brute-force scripts written for these notes (scripts kept in the session scratchpad, not in the repo: `fold.py`, `strip.py`, `map2d.py`). Each script was checked against published OEIS values before its new numbers were trusted.

Notation: L = number of layers over a point. k = number of successive simple folds. "All-layers simple fold" = fold every layer of the current stack along one line (the usual "fold the T-shirt in half"). "One-layer / some-layers simple fold" = fold only the top 1 or l layers (for example a sleeve tuck).

---

## 1. Flat-folding theory: local theorems, complexity, layer-ordering algorithms

### Takeaway
Local rules (Maekawa, Kawasaki) are necessary at each crease vertex but not sufficient. Deciding global flat-foldability, which is the layer-ordering problem, is NP-hard in general (Bern & Hayes 1996). Even so, *checking* a proposed layer order is polynomial (O(n^3)). The practical solver (Akitaya–Demaine–Ku, Flat-Folder) writes the layer order as one ±1 binary variable per pair of overlapping faces, with constant-size local constraints (transitivity, taco-taco, taco-tortilla, tortilla-tortilla), and it splits the problem into independent components. That variable-and-constraint form is exactly what a filter can use to enumerate or sample hypotheses.

### Cited Findings
- **Maekawa's theorem:** at a flat-foldable vertex, M − V = ±2 (M = number of mountain creases, V = number of valleys), so the degree is even. It counts folds and ignores angles, so it does not fully characterize flat-foldable vertices. — [Maekawa's theorem, Wikipedia](https://en.wikipedia.org/wiki/Maekawa%27s_theorem); survey: [T. Hull, "The Combinatorics of Flat Folds: a Survey", arXiv:1307.1065](https://arxiv.org/abs/1307.1065)
- **Kawasaki (Kawasaki–Justin) theorem:** a degree-2n vertex with consecutive sector angles α1..α2n folds flat if and only if α1 − α2 + α3 − … − α2n = 0 (equivalently, alternate angles sum to 180°). Patterns with more than one vertex have no such simple local criterion and are NP-hard to fold. — [Kawasaki's theorem, Wikipedia](https://en.wikipedia.org/wiki/Kawasaki%27s_theorem); [Hull survey arXiv:1307.1065](https://arxiv.org/abs/1307.1065)
- **Bern & Hayes:** M. Bern, B. Hayes, "The complexity of flat origami", Proc. 7th ACM-SIAM SODA, 1996. They showed that assigning mountain/valley is NP-hard, and that finding a valid overlap (layer) order is NP-hard *even when a valid mountain/valley assignment is given*. Arkin et al. describe the result as strongly NP-hard. — [OSTI record](https://www.osti.gov/biblio/416799); [Arkin et al., arXiv cs/0011026](https://arxiv.org/abs/cs/0011026)
- **Correction of the Bern–Hayes proof:** Akitaya et al. later proved, with a corrected argument, that deciding whether a crease pattern has a global flat-folded state is NP-hard. Box-pleated patterns remain NP-complete. — [Akitaya, Cheung, Demaine, Horiyama, Hull, Ku, Tachi, Uehara, "Box Pleating is Hard", JCDCGG 2015 / LNCS 2016](https://scripts.mit.edu/~jasonku/pdf/BOXPLEATINGHARD_LNCS2016.pdf); cited as [Akitaya et al. 15] in [Computing Flat-Folded States](https://erikdemaine.org/papers/FlatFolder_OSME2024/)
- **Akitaya, Demaine & Ku, "Computing Flat-Folded States"** (Origami^8 / 8OSME 2024, Melbourne). Faces are convex. The facewise layer order is Λij ∈ {+1, −1} for each pair of *overlapping* faces Fi, Fj, and it is proved equivalent to the earlier pointwise definition (Demaine & O'Rourke 2007). There are O(n^3) conditions in total. — [paper page](https://erikdemaine.org/papers/FlatFolder_OSME2024/), [PDF](https://erikdemaine.org/papers/FlatFolder_OSME2024/paper.pdf)
  - **Constraint types, each on at most 4 variables:**
    - (1) antisymmetry: Λij = −Λji.
    - (2) transitivity: for every triple of mutually overlapping faces, Λij, Λjk, Λki are not all equal.
    - (3) tortilla-tortilla: for an unfolded crease eij and an overlapping crease ekl, Λik = Λjl.
    - (4) taco-tortilla: for a folded crease eij and an overlapping face Fk, Λik = Λjk, so a face cannot sit between the two flaps of a fold.
    - (5) taco-taco: for two overlapping folded creases eij and ekl, Λik + Λjk + Λil + Λjl ≡ 0 (mod 4), i.e. the two folds do not interleave. Of the 16 assignments, the paper's table rules out 10 by taco-taco and 4 by transitivity. — [PDF](https://erikdemaine.org/papers/FlatFolder_OSME2024/paper.pdf)
  - **Verification time:** O(min{n²p, n² + mp²}) = O(n³), where p is the "ply" (the maximum thickness, i.e. the most layers over any point) and m is the complexity of the folded-crease arrangement. So verifying a layer order is in P, and finding one is in NP. Computing the overlap geometry is polynomial on a real RAM, but the precision needed is open (a sum-of-square-roots issue). — [PDF](https://erikdemaine.org/papers/FlatFolder_OSME2024/paper.pdf)
  - **Algorithm:**
    - (1) Build a bipartite constraint graph between the variables and the constraints.
    - (2) Propagate known mountain/valley assignments by breadth-first search, using a constant-size lookup table per constraint type (implied / free / contradiction), in O(n³).
    - (3) Remove the assigned variables and split what remains into k connected components with t_i variables each.
    - (4) Brute-force each component in O(t_i³ 2^{t_i}).
    - All states are then the Cartesian product of the per-component solution sets, stored in O(Σ s_i) space. Total time is O(n³ + Σ t_i³ 2^{t_i}). — [PDF](https://erikdemaine.org/papers/FlatFolder_OSME2024/paper.pdf)
  - **Worst-case state counts:** at most 2^{O(n²)} folded states for n faces, even with creases unassigned. Assigned patterns on convex paper reach 2^{Ω(n²)}; assigned patterns on square paper reach 2^{Ω(n log n)}. 1×n stamp folding has 2^{Θ(n)} states (citing Uehara 2010). — [PDF](https://erikdemaine.org/papers/FlatFolder_OSME2024/paper.pdf)
  - **Practical scale:** Satoshi Kamiya's Ryujin 2.1 crease pattern has 5,773 faces, 453,998 variables, 119,105 taco-taco constraints, 586,781 taco-tortilla constraints and 30,523,575 transitivity constraints. After propagation it splits into 248 components: 238 have 2 solutions, one has 950 and one has 633,184. The total is about 9.18×10^84 folded states, stored implicitly. Flat-Folder caps output at 10,000 states per component. — [PDF](https://erikdemaine.org/papers/FlatFolder_OSME2024/paper.pdf)
  - **Software:** J. S. Ku, "Flat-Folder: A Crease Pattern Solver", https://github.com/origamimagiro/flat-folder (2022), with datasets of 366 Instagram crease patterns (7–11,859 faces), 375 grids and 12 unsatisfiable patterns. Earlier tools (ORIPA by Mitani, Orihime, Oriedita) follow Mitani 2008: build the overlap set per cell, then brute-force a linear order per cell. A follow-up treats the non-transitivity constraints as a linear system: Ku, Terao & Terao, "An Algebraic Approach to Layer Ordering Constraints for Origami Flat-Foldability", 8OSME 2024. — [PDF refs](https://erikdemaine.org/papers/FlatFolder_OSME2024/paper.pdf); [Flat-Folder repo](https://github.com/origamimagiro/flat-folder)
- **Arkin, Bender, E. Demaine, M. Demaine, Mitchell, Sethia & Skiena, "When Can You Fold a Map?"** (Computational Geometry: Theory & Applications 2004; arXiv cs/0011026v3, 2003):
  - They define one-layer, some-layers and all-layers simple folds (a rotation by ±180° about a line).
  - In 1-D, a crease pattern is flat-foldable at all if and only if it is foldable by one-layer simple folds, and efficient algorithms recover the fold sequence.
  - Orthogonal crease patterns on a rectangle (map folding with mountain/valley given) are decidable in linear time by simple folds.
  - Deciding simple foldability is (weakly) NP-complete for orthogonal crease patterns on orthogonal paper, for axis-parallel plus 45° patterns on square paper, and for patterns without a mountain/valley assignment.
  - [arXiv cs/0011026](https://arxiv.org/abs/cs/0011026)
- **Simple-fold variants are also hard:** see Akitaya, Demaine, Ku et al., "Simple Folding is Really Hard" (JCDCGGG 2016). — [PDF](https://erikdemaine.org/papers/SimpleFolds_JCDCGGG2016/paper.pdf)
- **Overview of hardness results:** "Computational Complexities of Folding" (arXiv 2410.07666, 2024) surveys them. — [arXiv 2410.07666](https://arxiv.org/abs/2410.07666)
- **Further references:** Lang & Demaine, "Facet ordering and crease assignment in uniaxial bases", Origami^4 2006, and Mitani 2008 are cited as earlier facewise and cell-based layer-order methods. — [refs in Computing Flat-Folded States](https://erikdemaine.org/papers/FlatFolder_OSME2024/paper.pdf)

### Inferences
- For a cloth filter, the cleanest representation is the Akitaya–Demaine–Ku one: one ±1 variable per overlapping (face_i, face_j) pair of the hypothesized folded mesh, plus local constraints. Checking a hypothesis costs polynomial time, so validating sampled particles is cheap. Enumerating is exponential only in the size of the largest *coupled component*.
- Garment folds are close to "simple folds on a rectangle-like sheet", which is the *easy* (polynomial / linear) side of Arkin et al. NP-hardness comes from general crease patterns that robot garment folding seldom produces. The catch: cloth does not fold along crisp straight creases, so the geometry (which faces overlap) is itself uncertain. That uncertainty, not the order problem, is the real cost.
- Maekawa and Kawasaki are mostly irrelevant for cloth. Robot garment folds have few crease *vertices*, and cloth bends rather than creasing. They matter only if one models a sharp, fully flattened crease pattern.

### Gaps
- I did not obtain the Bern & Hayes full text. Its statements come from abstracts and later papers.
- I did not obtain the text of Demaine & O'Rourke, *Geometric Folding Algorithms* (Cambridge University Press, 2007). Its exact theorem statements are not quoted here.
- Lang's and Mitani's algorithms are described only as Akitaya et al. summarize them.

---

## 2. Counting: stamp / map folding (OEIS) and explicit numbers for k successive simple folds

### Takeaway
The number of layer orders explodes for *unconstrained* folded states, but stays tiny for garment-style fold sequences:
- **Unconstrained orderings:** (2^k)! raw permutations, or A000136(2^k) valid strip foldings (16,861,984 for 16 layers).
- **Fold-in-half sequences:** a sequence of k all-layers half-folds gives only 2^k distinct layer orders (up to flipping the whole stack). That is 2, 4, 8, 16 for k = 1..4.
- **Hypothesis bank:** the realistic bank is driven by *where* and *how* each fold was made (fold line, direction, how many layers), not by order ambiguity. Hundreds to tens of thousands of hypotheses for 1–3 folds.

### Cited Findings
- **OEIS A000136**, "Number of ways of folding a strip of n labeled stamps": 1, 2, 6, 16, 50, 144, 462, 1392, 4536, 14060, 46310, 146376, 485914, 1557892, 5202690, 16861984, 56579196, 184940388, 622945970, 2050228360 (n = 1..20). References: Lunnon, "A map-folding problem", Math. Comp. 22 (1968) 193–199; Koehler, "Folding a strip of stamps", J. Combin. Theory 5 (1968) 135–152; Sainte-Laguë 1923. — [OEIS A000136](https://oeis.org/A000136)
- **OEIS A001418**, "Number of ways of folding an n×n sheet of stamps": 1, 8, 1368, 300608, 186086600, 123912532224, 129950723279272, 162403827553180928 (n = 1..8). Related: A001415 (2×n), A001416 (3×n), A001417 (2×2×…×2), A000560 (symmetric strip foldings). — [OEIS A001418](https://oeis.org/A001418)
- **Growth rate:** 1×n stamp folding has 2^{Θ(n)} folded states (Uehara, "Stamp foldings with a given mountain-valley assignment", Origami^5, 2010). General n-face crease patterns can reach 2^{Θ(n²)}. — [Computing Flat-Folded States](https://erikdemaine.org/papers/FlatFolder_OSME2024/paper.pdf)

### Computed (step by step)

**Step 1 – validate the checker.** I brute-forced all n! stack permutations of an n-stamp strip with every crease folded. A permutation is valid iff no two creases on the same side of the stack interleave in height. This is the 1-D taco-taco rule; creases alternate left/right sides. Counts for n = 1..9: **1, 2, 6, 16, 50, 144, 462, 1392, 4536**, which matches A000136 exactly.

**Step 2 – k successive all-layers "fold in half" folds of a strip** (1-D model of a garment folded in half repeatedly). At each fold the robot chooses which half moves (2 ways) and whether it goes over or under (2 ways), so there are 4^k sequences. Stacks are counted after normalizing global orientation (cell 0 face-up), i.e. up to flipping the whole stack.

| k | layers L = 2^k | fold-sequence choices 4^k | distinct layer orders from those sequences | valid strip foldings with all L−1 creases folded, A000136(L) | unconstrained permutations L! | pairwise above/below variables L(L−1)/2 | raw binary assignments 2^{L(L−1)/2} |
|---|---|---|---|---|---|---|---|
| 1 | 2 | 4 | 2 | 2 | 2 | 1 | 2 |
| 2 | 4 | 16 | 4 | 16 | 24 | 6 | 64 |
| 3 | 8 | 64 | 8 | 1,392 | 40,320 | 28 | 2.68×10^8 |
| 4 | 16 | 256 | 16 | 16,861,984 | 2.09×10^13 | 120 | 1.33×10^36 |

Raw (non-normalized) distinct stacks were 4, 8, 16, 32 = 2^{k+1}. Every fold-sequence stack passed the validity checker.

So the hierarchy is: 2^{L(L−1)/2} binary assignments ≫ L! total orders (transitivity) ≫ A000136(L) physically non-crossing orders ≫ 2^k orders reachable by k half-folds. At k = 3: 2.7×10^8 ≫ 40,320 ≫ 1,392 ≫ 8.

**Step 3 – 2-D map (perpendicular folds, as in folding a T-shirt in half and then in half again), all-layers half folds:**
- **2×2 sheet** (two perpendicular folds):
  - Fixed axis order: 4 distinct stacks.
  - Both axis orders allowed: **8** distinct stacks, which equals A001418(2) = 8. So *every* valid 2×2 folding is reachable by two simple folds.
- **2×4 sheet** (3 folds, all axis orders): 24 distinct stacks. I did not retrieve A001415 to compare.
- **4×4 sheet** (4 folds):
  - Fixed order x, y, x, y: 16 distinct stacks.
  - All axis orders: **96** distinct stacks, versus A001418(4) = **300,608** valid foldings of a 4×4 map.

**Step 4 – sleeve tuck / some-layers fold.** Inserting one new flap into a stack of L layers gives at most L + 1 slots: above all, below all, or between any adjacent pair. Taco-tortilla forbids slots that lie between the two flaps of an existing crease on the same edge. Taco-taco forbids slots that would interleave with another crease on the same side. So a sleeve folded onto a T-shirt already folded in half (L = 2 over the sleeve region) has at most 3 order hypotheses: on top, tucked between the front and back panels, or underneath. A "some-layers" fold of a stack of L layers also chooses l ∈ {1..L} layers to fold, which multiplies the count by up to L per fold.

**Step 5 – total count for a strip with any subset of creases folded** (1-D flat states with cell 0 fixed face-up; brute force with antisymmetry, transitivity, taco-taco, taco-tortilla and tortilla-tortilla in 1-D):

| cells N | total flat states | of which all creases folded (= A000136(N)) |
|---|---|---|
| 3 | 11 | 6 |
| 4 | 35 | 16 |
| 5 | 121 | 50 |
| 6 | 387 | 144 |
| 7 | 1,319 | 462 |

### Inferences
- **Hypothesis-bank size in practice.** For all-layers folds, the layer order is *determined* by the fold sequence (fold line, which side moves, over or under). Enumerating fold sequences therefore enumerates layer orders automatically, and no separate order search is needed.
  - With m candidate fold-line positions per fold and 2 directions: (2m)^k sequences. For m = 5, k = 3: 10³ = 1,000. For m = 10, k = 3: 8,000.
  - Allow a free "which layers" choice per fold (some-layers, sleeve tucks): multiply by up to L per fold. For k = 3 that is at most 1·2·4 = 8, giving roughly 8,000–64,000.
  - These sizes suit a particle or hypothesis bank on a CPU. Many sequences also give the same final state, so after deduplication the bank shrinks a lot: 4^k sequences produced only 2^k orders up to flip.
- **Pairwise variables.** An overlap region with L layers needs L(L−1)/2 binary above/below variables: 1, 6, 28, 120 for L = 2, 4, 8, 16. In the Flat-Folder formulation, the variables are per *overlapping face pair*, not per pixel. Regions sharing faces share variables.
- **Uniform priors over all valid orders are badly mis-calibrated for robot folding.** For 8 layers there are 1,392 valid strip orders but only 8 that come from half-folds. A prior should be placed on fold sequences (a "fold grammar"), not on raw orders.

### Gaps
- No published count of "layer orders reachable by k simple folds" was found. The 2^k and 2-D numbers above come from my own simulation, not from the literature.
- The OEIS terms for A001415 (2×n) were not retrieved.
- Real cloth folds are not at exact grid positions. The discretization m is a modelling choice, not a sourced number.

---

## 3. Topological invariants and tools to detect or verify layers and folds

### Takeaway
- **Covering number and degree:** the number of sheet layers over a pixel (the covering number) and its signed version (the mapping degree, which equals the winding number of the projected boundary) come directly from a mesh hypothesis.
- **Linking-number descriptors (dGLI, CloSE):** these come from Gauss-linking-integral work and are the most developed topological cloth-state features in robotics.
- **Intersection checks:** graphics global intersection analysis (Baraff–Witkin–Kass) and intersection-contour minimization (Volino & Magnenat-Thalmann) are practical tools for detecting and repairing self-intersecting (that is, invalid) layer hypotheses.
- **Persistent homology:** I found no cloth-layer work using it.

### Cited Findings
- **Baraff, Witkin & Kass, "Untangling Cloth"**, ACM SIGGRAPH 2003 / ACM TOG 22(3):862–870:
  - Global Intersection Analysis (GIA) finds the intersection curves between meshes at each step.
  - It flood-fills the regions they bound, keeping the smaller side, to find which parts are "inside" the wrong layer.
  - It then drives the mesh back to an untangled state without relying on collision history.
  - "Collision flypapering" handles cloth pinched in solids.
  - Patent US 6,970,171.
  - [Pixar page](https://graphics.pixar.com/library/UntanglingCloth); [PDF](https://graphics.pixar.com/library/UntanglingCloth/paper.pdf); [course summary of flood-fill step](https://research.cs.wisc.edu/graphics/Courses/777-s2006/TextWeb/Summaries/Week11/gregc-untangle.txt)
- **Volino & Magnenat-Thalmann, "Resolving surface collisions through intersection contour minimization"**, ACM TOG 25(3):1154–1159, 2006. This is a history-free untangling method: it moves the intersecting regions to minimize the length of the intersection contour. Ye & Zhao (SCA 2012) extended it to oriented surfaces and note "unpredictable convergence". ContourCraft (arXiv 2405.09522, 2024) uses it as a loss term for learned cloth simulation. — [dblp](https://dblp.uni-trier.de/rec/journals/tog/VolinoM06.html); [Ye & Zhao SCA 2012](https://diglib.eg.org/handle/10.2312/SCA.SCA12.311-316); [ContourCraft](https://arxiv.org/abs/2405.09522)
- **Bridson, Marino & Fedkiw**, "Simulation of clothing with folds and wrinkles" (SCA 2003), is another standard cloth collision and robustness reference. — [PDF](https://www.cs.ubc.ca/~rbridson/docs/cloth2003.pdf)
- **Coltraro et al., "dGLI Cloth Coordinates"** (arXiv 2209.09191, 2022; exact title and author list not verified). This is a low-dimensional cloth-state descriptor built from the directional derivative of the Gauss Linking Integral between boundary segments. It identifies the key topological changes in a folding sequence, and a simple distance classifier applies it to real images. — [arXiv 2209.09191](https://arxiv.org/abs/2209.09191)
- **Kamat, Borràs & Torras, "CloSE: A Compact Shape- and Orientation-Agnostic Cloth State Representation"** (arXiv 2504.05033, 2025). It abstracts the dGLI disk into a circle and is used for semantic state description and planning. — [arXiv 2504.05033](https://arxiv.org/abs/2504.05033)
- **Linking numbers for topology checks:** "Fast Linking Numbers for Topology Verification of Loopy Structures" (Qu & James, SIGGRAPH 2021, arXiv 2106.12655). A change in linking number certifies a topology change; equal values do not rule one out. Crossing counting and Barnes–Hut evaluation make the computation fast. — [arXiv 2106.12655](https://arxiv.org/abs/2106.12655)
- **Ho & Komura (IROS 2010)** use Gauss-linking-integral and knot-style representations for tangling control. They note that projection-based crossing counts need generalizing for extended objects such as cloth. — [PDF](https://rad.inf.ed.ac.uk/data/publications/2010/ho-IROS2010.pdf)

### Inferences (derivations; standard degree theory)
- **Covering number vs degree.** Model the folded garment as a map f: sheet D → image plane.
  - The **covering number** c(y) = |f⁻¹(y)| is the number of layers over pixel y.
  - The **signed degree** is deg(y) = (#face-up layers) − (#face-down layers) over y. Each fold flips orientation, so a layer's sign is (−1)^(number of folds crossed from a reference face).
  - For a disk-like sheet, deg(y) equals the winding number of the projected boundary curve f(∂D) around y. Consequences:
    - (a) c(y) ≥ |deg(y)|.
    - (b) c(y) ≡ deg(y) (mod 2). The *parity* of the layer count is fixed by the boundary curve alone.
  - Example: a sheet folded once in half has deg = 0 and c = 2 over the folded region. Folded in half twice, it has c = 4 and deg = 0.
- **Rope analogue.** A rope's crossing sequence is the analogue of the layer order: each crossing is one binary over/under variable. Reidemeister moves give the equivalences between diagrams, and braid or knot invariants give certificates. For a sheet, the per-face-pair Λij variables play the role of the over/under crossing bits.
- **Persistent homology** of the projected silhouette would mostly detect holes (for example a sleeve opening) and connected components, not layer counts. It is unlikely to beat direct covering-number checks. No sourced work was found.
- **Self-intersection tests** (GIA-style intersection curves) act as a hard validity filter on mesh hypotheses. A hypothesis whose mesh passes through itself violates the layer constraints and gets weight 0. Contour length (ICM) can serve as a soft penalty.

### Gaps
- No paper was found that uses persistent homology for cloth layer estimation.
- No paper was found that applies the degree / winding-number identity explicitly to cloth perception. The derivation above is standard topology applied by me, not a sourced result.
- I did not verify the exact title of the dGLI paper. arXiv 2209.09191 is the dGLI cloth-coordinates paper by Coltraro et al., and its exact title should be confirmed before quoting.

---

## 4. Covering number vs sensor evidence: worked example of ruling out hypotheses

### Takeaway
- A mesh hypothesis predicts, per pixel: the covering count c(y), the silhouette (where c > 0), the stack thickness ≈ c(y)·t, which free edges and folds are visible, and which layer is on top.
- **Checks that rule hypotheses out:** silhouette and area conservation are hard constraints. In the 1-D test, the covering profile removes about a third of the prior entropy, and covering plus "which cell is visible on top" removes about two-thirds.
- **What remains ambiguous:** order among hidden middle layers stays unresolved. In the 1-D N = 7 case, up to 66 states share the same covering and top-layer signature.

### Worked example (computed)
**Setup.**
- 1-D strip of N unit cells, with cell 0 fixed face-up and registered to the image frame.
- Hypotheses: all flat-folded states, i.e. every subset of creases folded and every valid layer order.
- Evidence model:
  - (A) Covering profile c(x) per column. Available from tactile layer counting, or from depth thickness if the per-layer thickness exceeds sensor noise.
  - (B) Covering profile plus the identity of the top visible cell per column, from texture or features in RGB.

**Results.** Entropy is in bits. "Info" is the mutual information between the hypothesis and the evidence under a uniform prior.

| N | states | log2(states) | distinct covering profiles | info from (A) | worst-case states sharing (A) | distinct (A)+top signatures | info from (B) | worst case sharing (B) |
|---|---|---|---|---|---|---|---|---|
| 4 | 35 | 5.13 | 6 | 2.17 | 16 | 21 | 4.10 | 4 |
| 5 | 121 | 6.92 | 11 | 2.59 | 50 | 53 | 5.13 | 10 |
| 6 | 387 | 8.60 | 19 | 3.18 | 144 | 130 | 6.10 | 24 |
| 7 | 1,319 | 10.37 | 36 | 3.52 | 462 | 316 | 6.95 | 66 |

**Concrete case, N = 6, observed footprint of width 3.** The silhouette alone leaves 62 hypotheses. Splitting them by covering profile:

| covering profile | hypotheses |
|---|---|
| (2, 2, 2) | 10 |
| (1, 1, 4) | 20 |
| (1, 3, 2) | 12 |
| (3, 1, 2) | 16 |
| (2, 3, 1) | 4 |

A tactile or depth measurement of "2 layers everywhere" cuts 62 → 10. The 10 states with (2, 2, 2) include the plain fold in half (both over and under variants) and the "fold both ends inward" states. These share silhouette and covering, and differ only in *where the crease is* (which edge is the fold edge versus the free edges) and in the visible top cell.

**Area conservation (hard constraint).** For an isometric flat fold, Σ_pixels c(y)·(pixel area) = garment area. A hypothesis whose covering integral is off by more than the sensor tolerance can be rejected outright. In the 1-D test, every profile sums to N.

**T-shirt arithmetic.**
- Folded in half then in half again: L = 4 over the main footprint, footprint area = ¼ of the flattened area, deg = 0 everywhere.
- A sleeve folded over: c = 5 over the sleeve region (or 3 if the sleeve was folded before the second fold). That gives a predicted thickness step of one fabric thickness at the sleeve boundary.
- Whether this step is detectable depends on fabric thickness relative to depth noise. Using assumed values (not sourced): for t ≈ 0.5–1 mm and a typical consumer depth noise of about 1–2 mm at 0.5 m, a single-layer step is marginal. A 2→4 layer difference (1–2 mm) is borderline. Tactile layer counting or edge and shadow cues at fold edges are more reliable.

### Inferences
- **Use covering checks as a likelihood term:** silhouette support, area conservation, and the parity rule (c ≡ deg mod 2) are cheap, exact rejections. A thickness or tactile layer count gives roughly 2–3.5 bits on small strips.
- **The residual ambiguity is order among *hidden* layers.** No external sensor sees it directly. It is resolved only by the history (the fold sequence prior), by contact or tactile probing, or by the visible crease edges: fold edge versus free edge tells which side the crease is on, and that, through taco-tortilla, constrains the order.
- **For the "which layer is a hidden point on" query,** the filter should marginalize over the surviving hypotheses. The answer is a distribution over layer index, computable as the fraction of surviving hypotheses (weighted) that place that material point at each layer.

### Gaps
- No sourced numbers on depth-sensor noise versus fabric thickness were collected here. The values above are illustrative assumptions.
- The worked example is 1-D. A 2-D brute force was done only for half-fold sequences (Section 2), not for full evidence-conditioning.

---

## 5. Probabilistic distributions over layer orders / fold sequences

### Takeaway
Robot folding already treats folds as symbolic, parametrized sequences. Miller et al. use parametrized fold sequences per garment category, Xiong et al. use an And-Or-graph grammar, and Cusumano-Towner et al. use an HMM over garment configuration. However, I found no work placing an explicit probability distribution over *layer orders*. The natural construction is a prior over fold-sequence grammars that deterministically induces the layer orders (Section 2).

### Cited Findings
- **Miller, van den Berg, Fritz, Darrell, Goldberg & Abbeel, "A geometric approach to robotic laundry folding"** (IJRR, 2011/2012). The cloth is a 2-D polygon, and a desired *fold sequence* is turned into a motion plan. Parametrized fold sequences are defined for four clothing categories, and they track which layers are stacked. — [PDF](https://goldberg.berkeley.edu/pubs/miller-folding-IJRR-2011.pdf)
- **Garment identity and configuration (HMM).** A two-armed robot uses a hidden Markov model over garment identity and configuration across a sequence of manipulations and observations, then plans to a desired configuration. This is likely Cusumano-Towner et al., "Bringing clothing into desired configurations with limited perception", ICRA 2011; the exact attribution was not verified. — [eScholarship PDF](https://escholarship.org/uc/item/31z2p72k)
- **Spatial And-Or-Graph grammar.** A "learning to fold" line of work represents cloth with a Spatial And-Or-Graph grammar and parses visual input with it. This is a grammar over the structure of the cloth, not over fold sequences. — [arXiv 2009.14681](https://arxiv.org/abs/2009.14681) (identity of this specific paper per search snippet; verify)
- **AdaFold (2024)** defines the upper and bottom layers from the fold line and the pick and place points on the cloth mask, and re-plans every step. — [arXiv 2403.06210](https://arxiv.org/abs/2403.06210)

### Inferences
- **Recommended generative model:** a probabilistic fold grammar.
  - Each fold is sampled as (axis or line from a garment-specific template with continuous jitter, side moved, over or under, number of layers l, all-layers vs some-layers).
  - Applying the fold yields the mesh and layer order deterministically. The posterior is then weighted by covering, silhouette, thickness and top-layer evidence (Section 4).
  - For k ≤ 3 this is enumerable, roughly 10³–10⁵ hypotheses before deduplication (Section 2).
- **When the history is unknown** (a garment found already folded), switch to the Flat-Folder view: build the overlap pairs from a geometry hypothesis, propagate constraints and enumerate components. Components are usually small, so per-component enumeration with a cap (Flat-Folder's 10,000) is a sensible approximation.

### Gaps
- No published work was found on explicit probability distributions over layer orders, or on probabilistic grammars of cloth fold sequences with layer-state inference.
- The attribution of the eScholarship HMM paper and of arXiv 2009.14681 rests on search snippets only and should be verified.
