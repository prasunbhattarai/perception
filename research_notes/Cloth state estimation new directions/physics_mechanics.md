# Cloth physics, contact/friction mechanics and material modelling for estimating hidden folded cloth

Scope note (3 Dec 2026): this was a budget-limited pass (about 15 tool calls). Friction and sim-to-real numbers come from
primary sources that were opened (tables quoted). Bending-stiffness numbers are only ranges from patents. Several
simulators named in the brief (DiffCloth, C-IPC, Genesis, GausSim, Spring-Gaus, neural subspaces) were **not** checked
and appear under Gaps. All back-of-envelope calculations are mine and are labelled as inferences.

## Q1. Stick vs slide between fabric layers: friction coefficients and when a buried flap is "slaved" to the layer above

### Takeaway
Measured cotton fabric-on-fabric **static** friction is higher than the assumed 0.3–0.6. In Sülar et al. 2013 it is
µs ≈ 0.57–1.14, with **kinetic** µk ≈ 0.12–0.72, so µs is 1.5–5 times µk. At human folding accelerations and with a
near-horizontal stack, inertia alone cannot make a buried layer slip, so the "rides with the layer above" assumption
holds in that regime. It fails in three cases:
- in-plane tension pulled through the garment (friction holds only about 1 gram-force per 10×10 cm flap);
- tilting the stack past about 30–49°;
- hanging, vertical cloth, where gravity gives no normal load.
Because µs is much larger than µk, slips should come as sudden jumps (stick-slip), not as smooth drift.

### Cited findings
- Fabric-on-fabric friction of 9 woven 100% cotton fabrics (148–190 g/m²) was measured with an Ajayi-type sled
  (7.9×4.9 cm) on a tensile tester, at 50 mm/min, normal load 1.2 g/cm², 20 °C and 65% RH. Table 4 gives:
  - plain weave: µs mean 0.74 (tight) / 1.02 (medium) / 1.14 (loose); µk mean 0.39 / 0.65 / 0.70;
  - 2/1 twill: µs 0.72 / 0.98 / 1.04; µk 0.21 / 0.50 / 0.55;
  - 3/1 twill: µs 0.67 / 0.72 / 0.74; µk 0.18 / 0.15 / 0.17.

  Friction falls as weft density rises, and plain weave is highest. Peer-reviewed (Indian J. Fibre & Textile Research
  38:349–356). Sections 2.2 and 3.2.1, Tables 1 and 4. — [Sülar, Öner & Okur 2013](https://nopr.niscpr.res.in/bitstream/123456789/24993/1/IJFTR%2038(4)%20349-356.pdf)
- For cotton and viscose wipes, static and kinetic friction coefficients both **decrease as normal load increases**.
  Our hidden layers sit at far lower loads than test rigs, so µ in practice is probably at or above the test values.
  This is a search-result summary; the PDF was not opened. — [Ramamurthy et al., Fibres & Textiles 2017](https://yadda.icm.edu.pl/baztech/element/bwmeta1.element.baztech-6bd3ffba-21aa-4f63-9d69-89693e88b79a/c/19_ramamurthy_chellamani_dhurai_subramaniam_fibres_2017_2.pdf)
- Knitted fabrics: variation in yarn friction and hairiness explains about 80–85% of fabric-to-fabric friction
  (Kilic & Okur 2019, Textile Research Journal; abstract-level only). For 1×1 rib cotton knits, loop length and yarn
  linear density change fabric-on-fabric friction (J. Textile Inst. 2000; abstract only, no numbers seen). —
  [Kilic & Okur 2019](https://journals.sagepub.com/doi/abs/10.1177/0040517518797337);
  [J. Text. Inst. 91(3), 2000](https://www.tandfonline.com/doi/abs/10.1080/00405000008659514)
- In a capstan-method study, raising tension from 29.4 N to 196 N substantially increased static and dynamic friction.
  Fabric-on-curved-surface friction under wrap tension is therefore load-dependent too. — [Capstan fabric friction study](https://www.researchgate.net/publication/275476430_Fabric_friction_behavior_study_using_capstan_equation_and_introduction_into_a_fabric_transport_simulator)
- Industry wants high fabric-on-fabric friction "to hold fabric layers together" when laying fabrics for cutting. This
  is a qualitative statement that stacked plies resist sliding. — [Sülar et al. 2013, Introduction](https://nopr.niscpr.res.in/bitstream/123456789/24993/1/IJFTR%2038(4)%20349-356.pdf)
- Areal densities of T-shirt-type knits: cotton jersey 229 g/m², cotton/polyester jersey 185 g/m², viscose rib 137 g/m²
  (Table 1, peer-reviewed). — [Ijaz et al., Proc. Pakistan Acad. Sci. A 60(3):57–61, 2023](https://www.paspk.org/wp-content/uploads/2024/03/ES-822.pdf)

### Inferences (my calculations, not from sources)
Inputs: areal density ρ_A = 0.18 kg/m² (jersey range 0.14–0.23), g = 9.81 m/s², µs = 0.6–1.1, µk = 0.15–0.7.

1. **Weight of one layer.** One layer weighs ρ_A·g ≈ 1.8 Pa. The test pressure of 1.2 g/cm² ≈ 118 Pa equals about 67
   stacked layers, so real folds work at about 1/60 of test load. Since µ rises as load falls (Ramamurthy), the table
   values are probably a lower bound for our case.
2. **Horizontal inertia (mass cancels, inclined-plane criterion).** A flap on a horizontal layer that is accelerated
   sideways at a_h sticks if a_h < µs·(g + a_z). With µs = 0.6–1.1 the limit is about 6–11 m/s².
   - A minimum-jerk hand move of 0.4 m in 1 s has peak acceleration 5.77·D/T² ≈ 2.3 m/s².
   - A fast 0.4 m move in 0.5 s reaches about 9 m/s², which is near the limit.

   So for ordinary human folding, **inertia does not unslave buried layers. Only fast flings would.**
3. **Tilt.** A stack tilted by θ sticks if tan θ < µs, which gives θ < 31° (µs = 0.6) up to 48° (µs = 1.1). While a
   hand lifts one corner and the stack hangs steeply, or the garment hangs vertically, gravity provides no normal load.
   Buried flaps are then held only by edge tension, pinching or wrap (capstan) contact, and can peel or slide.
   **Prediction: slaving fails mainly during lift/hang phases.**
4. **Friction budget against in-plane tension.** The total static friction available on the bottom face of a
   10×10 cm buried flap with one layer above is µs·(2ρ_A g)·A ≈ 0.6 × 3.5 Pa × 0.01 m² ≈ 0.02 N, about 2 gram-force.
   Any taut path of fabric connecting the flap to a gripper carries forces of order 0.1–1 N or more, which overwhelms
   this. **Rule: a buried patch is slaved to its neighbour layer if (a) the stack is near horizontal, (b) acceleration
   is below about 0.5·µs·g, and (c) the patch is not on a taut path to the gripper.** Condition (c) is checkable from
   the template plus gripper positions (geodesic slack between the grasp point and the patch).
5. **Air drag.** At 1 m/s the dynamic pressure is 0.5·1.2·1² ≈ 0.6 Pa. That is comparable to the 1–2 Pa friction
   traction for a single exposed flap, but buried flaps are shielded. Drag matters for the top layer during fast
   swings, not for buried ones.
6. **Stick-slip.** µs/µk ratios are 1.5–5 (Table 4). Once slip begins, resistance drops 2–5×, so slip proceeds until
   the driving tension relaxes. **Hidden-layer motion should be roughly bimodal: carried rigidly with a neighbour, or
   jumping.** A motion model with a discrete regime variable (stick/slip per patch) fits this physics better than a
   unimodal Gaussian forecast. This is a hypothesis to test on VR-Folding ground truth: check the histogram of
   relative velocity between a hidden particle and the nearest particle on the adjacent layer. Caveat: VR-Folding's
   simulator friction model decides what its "ground truth" shows; it may not match real cotton.

### Gaps
- No primary source found with fabric-on-fabric µ for **cotton single-jersey knit** (the T-shirt material) at low
  normal pressure (1–20 Pa). The numbers above are for wovens at 118 Pa.
- I did not find the Kawabata KES-FB4 MIU (mean friction coefficient) values for jersey. Note that KES MIU is a probe
  on fabric, not fabric on fabric.
- No source found that measures relative slip between layers of a folded garment during a carry.

## Q2. Bending stiffness, bending length, fold radius and slack/compressed hidden cloth

### Takeaway
Cotton knit bending rigidity is very low: patent "preferred" ranges are B ≈ 0.002–0.05 gf·cm²/cm, about 2×10⁻⁷ to
5×10⁻⁶ N·m. That gives bending lengths of only about 0.5–1.4 cm, well below one particle spacing (4.1 cm). On the
4 cm scale, friction from even one overlying layer exceeds the elastic force that would straighten a compressed strip.
Slack, wrinkled hidden cloth is therefore **friction-locked and history-dependent**. That matches the measured 39–43%
compressed neighbour pairs and means physics cannot recover hidden wrinkle shape from current boundary conditions.

### Cited findings
- Bending length is defined as the cube root of flexural rigidity divided by weight per unit area
  (IS 6490 / BS 3356 cantilever; the 41.5° deflection gives cantilever length l = 2c). ASTM D1388 is the cantilever
  standard. — [IS 6490:1971](https://dn790003.ca.archive.org/0/items/gov.in.is.6490.1971/is.6490.1971.pdf);
  [ASTM D1388](https://softbank.iust.ac.ir/Railway/Codes/ASTM-standard/ASTM_2004_Standards/ASTM%202004%20PART%20IIA/ASTM%202004%20Volume%2007.01%20Textiles%20(I)%20D%2076%20-%20D%204391/D%201388%20-%2096%20R02%20%20_RDEZODG_.pdf)
- Bending rigidity can be computed as BR(µN·m) = W(g/m²) × BL³(mm) × 9.807×10⁻⁶ (Eq. 1). Ijaz et al. measured jersey
  knits with a Shirley stiffness tester (ASTM D1388). Their per-fabric bending lengths are only in a bar chart (Fig. 1)
  whose axis is labelled "cm" with range 0–70, which is implausible for cm. I could not extract reliable values. —
  [Ijaz et al. 2023](https://www.paspk.org/wp-content/uploads/2024/03/ES-822.pdf)
- KES-FB2 bending rigidity B for cotton knits:
  - a patent's preferred range is 0.002–0.050 gf·cm²/cm (narrower 0.003–0.045); lower values feel limp, higher feel
    stiff (US 5,427,156);
  - another patent gives 0.005–0.100 for a flexible cotton knit (JPH073590A);
  - a PHBV/PLA/cotton co-knit measured 0.0181 (wale) and 0.0133 (course) gf·cm²/cm (PolyU accepted manuscript, TRJ).

  Search-summary level for the patents. — [US 5427156](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/5427156);
  [JPH073590A](https://patents.google.com/patent/JPH073590A/en);
  [PolyU TRJ manuscript](https://ira.lib.polyu.edu.hk/bitstream/10397/92413/1/8.Paper-TRJ-21-0037-revised-final.pdf)
- Single jersey is stiffer in the wale direction than the course direction, and has lower flexural rigidity than
  interlock (Herath & Kang 2012, Fibers and Polymers; abstract level). Bending is anisotropic, which matters for which
  way folds roll. — [Herath & Kang 2012](https://link.springer.com/article/10.1007/s12221-012-1341-z)
- In real-to-sim fitting, low bending stiffness combined with high friction makes simulated cloth "crumble". This is the
  same regime as Inference 2 below, seen from the simulator side. — [Antonova et al., Bayesian real-to-sim (arXiv 2112.05068)](https://arxiv.org/pdf/2112.05068)

### Inferences (my calculations)
Unit conversion: 1 gf·cm²/cm = 9.81×10⁻³ N × 10⁻⁴ m² / 10⁻² m = 9.81×10⁻⁵ N·m. So B = 0.002–0.05 gf·cm²/cm is about
2×10⁻⁷ to 4.9×10⁻⁶ N·m.

1. **Bending length.** c = (B/(ρ_A g))^(1/3) with ρ_A g = 1.77 N/m²:
   - B = 2×10⁻⁷ gives c ≈ 0.48 cm;
   - B = 1×10⁻⁶ gives c ≈ 0.83 cm;
   - B = 5×10⁻⁶ gives c ≈ 1.4 cm.

   For heavy-elastica problems, fold-loop size scales with c. A free fold lying on a table should therefore have loop
   thickness of order 0.5–3 cm. That matches the brief's 3 mm–3 cm stack separations (about 0.7 spacings). The exact
   prefactor was not found in a source, so this is a scaling argument only.
2. **Friction beats buckling at particle scale.** The Euler buckling load per unit width of a strip of length L = 4.1 cm
   is π²B/L² ≈ 9.87 × 10⁻⁶ / 0.00168 ≈ 6×10⁻³ N/m (B = 10⁻⁶). The static friction per unit width on that strip under
   one layer is µs·ρ_A·g·L ≈ 0.6 × 1.77 × 0.041 ≈ 0.044 N/m, about 7× larger. **Once covered, a compressed or
   wrinkled hidden patch cannot elastically relax. Its shape is frozen until something lifts or drags it.**
   - Consequence: hidden in-plane compression (slack) is a memory state, not an equilibrium of current forces. That
     explains why tether and distance constraints were weak (brief). It also suggests carrying a per-patch "slack/excess
     length" latent variable that changes only during slip events.
3. **The scale of the shape is set by c, not by the grid.** Wrinkle wavelengths under compression on a frictional
   substrate are set by B, friction and load. Many will be shorter than the 4.1 cm particle spacing, so the
   225-particle state cannot resolve them. Part of the "slack" error is unresolvable sub-grid geometry. The literature
   on compressed-cloth statistics (wrinkle wavelength distributions) was not reached in this pass.

### Gaps
- No primary measurement of B or bending length for a standard cotton T-shirt jersey was opened (the T&F 2024
  single-jersey comfort paper, Fig. 5, is the best lead: https://www.tandfonline.com/doi/full/10.1080/15440478.2024.2436054).
- No source opened on the heavy-elastica fold shape (fold height = k·c) or on statistics of crumpled/compressed sheets.

## Q3. Simulators and real-to-sim: measured sim-to-real errors

### Takeaway
Measured sim-to-real errors for tuned general-purpose engines on real rags are several cm.
- Blanco-Mulero et al. (RA-L) give Chamfer distances of about 0.06–0.17, best for MuJoCo/SOFA. Units are not stated on
  the page; they are presumably metres.
- PhysTwin (spring-mass in Warp, identified from one interaction video per object) reports far lower errors: 0.5 cm
  Chamfer and 0.9 cm tracking on reconstruction, and 1.2 / 2.2 cm on future prediction. Those are averages over mostly
  non-cloth objects with no cloth breakdown.

No result found shows a simulator predicting **buried layers** of folded cloth against ground truth.

### Cited findings
- **Blanco-Mulero et al., "Benchmarking the Sim-to-Real Gap in Cloth Manipulation"** (IEEE RA-L, peer-reviewed;
  arXiv 2310.09543).
  - Setup: MuJoCo, Bullet, Flex and SOFA; 50×70 cm towel, linen and chequered rags; a dynamic fling task and a
    quasi-static drag-over-table task. Parameters were tuned per fabric by BO and CMA-ES (500 sweeps each, minimising
    Chamfer distance).
  - Table III (mean ± sd over 20 seeds), chequered rag CDd / CDq: MuJoCo 0.067 / 0.076, Bullet 0.119 / 0.094,
    Flex 0.164 / 0.072, SOFA 0.068 / 0.102.
  - Towel CDd / CDq: MuJoCo 0.079 / 0.079, Flex 0.168 / 0.080.
  - Hausdorff distances are 0.14–0.28.
  - "All engines perform similarly for the quasi-static task." In the dynamic task MuJoCo and SOFA have errors about
    2× lower than Bullet and Flex, and only MuJoCo "closely follows the dynamic trajectory" (Sec. IV-B). Only Bullet
    and MuJoCo approximated stiff garments (Sec. V).
  - Units are not stated on the HTML page I read. Treat them as metres (an assumption).

  — [arXiv 2310.09543 (HTML)](https://arxiv.org/html/2310.09543)
- **PhysTwin** (Jiang et al., arXiv 2503.17973, 2025; I believe ICCV 2025, not verified here).
  - Model: spring-mass with dashpots, explicit Euler, impulse collisions, implemented in Warp, "real-time".
  - Identification: zero-order (CMA-ES) over topology and global stiffness, then first-order gradient refinement of
    dense per-spring stiffness and collision parameters (Sec. 4.2.1).
  - Data: one interaction video (3 RGB-D views) per object; 22 scenarios including cloth, split 7:3.
  - Table 1:
    | Method | Recon CD | Recon Track | Future CD | Future Track | Future IoU |
    |---|---|---|---|---|---|
    | PhysTwin | 0.005 | 0.009 | 0.012 | 0.022 | 72.5% |
    | GS-Dynamics | 0.014 | 0.022 | 0.041 | 0.070 | — |
    | Spring-Gaus (successful cases only) | 0.041 | 0.050 | 0.062 | 0.094 | — |
  - Unseen interactions (Table 2): PhysTwin CD 0.013, Track 0.018.
  - Ablation (Table 3): zero-order only gives Future CD 0.014; first-order only gives 0.019.
  - No cloth-specific numbers are reported. A follow-up (PhysReal, arXiv 2609.07532) reports these metrics in metres.

  — [PhysTwin arXiv HTML](https://arxiv.org/html/2503.17973v1); [PhysReal](https://arxiv.org/pdf/2609.07532)
- **RGBench** (arXiv 2511.06434; per the brief, AAAI 2026) argues that particle-based simulators can be unstable for
  garments (expansion/explosion), which inflates sim-to-real metrics, and so reports real-to-sim errors instead.
  Search-summary level. — [RGBench](https://arxiv.org/pdf/2511.06434)
- **Simulator-in-the-loop cloth manipulation** (Liu et al., arXiv 2606.24552 v2, Sep 2026, preprint).
  - Uses the FLASH deformable simulator with prior-guided MPPI over parallel sparse-mesh rollouts, plus a real-to-sim
    module trained only on synthetic data that maps one RGB image to a simulation-ready cloth state.
  - The abstract page gives no numbers and does not mention occlusion handling.

  — [arXiv 2606.24552](https://arxiv.org/abs/2606.24552)
- **DiffCP** (arXiv 2311.05141): identifies cloth physics parameters from RGB-D by fitting a differentiable simulator
  with an anisotropic elasto-plastic constitutive model, real-to-sim-to-real. Numbers not extracted. — [DiffCP](https://arxiv.org/html/2311.05141)
- A 2026 preprint fits bending, friction and **plasticity (persistent wrinkles)** to fabric-tester load-deformation
  curves in stages. That is relevant to the "frozen wrinkle" memory above; not opened. — [arXiv 2609.13707](https://arxiv.org/pdf/2609.13707)
- Learned drape-tester bending estimation cut parameter acquisition from 15 min to under 3 min (Feng et al. 2022). —
  [Feng et al. 2022](https://wanghmin.github.io/publication/feng-2022-lbb/Feng-2022-LBB.pdf)
- Classic: estimating cloth simulation parameters from video with a fold-based perceptual metric (Bhat et al. 2003,
  SCA). — [Bhat et al. 2003](https://www.cs.cmu.edu/~kiranb/clothparameters/bhatEtAl03_clothparameters.pdf)

### Inferences
- The brief's hidden error is about 2.6 cm. Tuned general engines are off by about 6–17 cm in Chamfer on real rags
  (assuming metres), even on single-layer, visible cloth. **A physics simulator alone is not a credible replacement for
  the learned forecast on real cloth.** The 2.6 cm is measured against a simulator's own ground truth (VR-Folding),
  where sim matches "reality" by construction.
- PhysTwin-style per-object identification (CMA-ES then gradients, one video) gets to sub-cm reconstruction on visible
  surfaces. A per-garment, online-identified spring-mass model could serve as a *member* of the forecast ensemble.
  The multi-model ensemble already gave −7.7%. This was not tested on folds or hidden layers.
- The physics argument in Q1/Q2 suggests a physics-*informed* rather than physics-*simulated* prior: a stick/slip regime
  per patch plus friction-locked slack. That is cheaper and avoids the stability problems RGBench reports.

### Gaps
- DiffCloth, DiffClothAI, NVIDIA Warp cloth, Genesis, C-IPC, ARCSim, MPM cloth, GausSim and Spring-Gaus on cloth: no
  measured sim-to-real numbers collected in this pass.
- No paper found evaluating simulated **hidden-layer** positions in folded real garments (no real ground truth exists,
  per the brief).
- Units for Blanco-Mulero Table III are not confirmed from the page text.

## Q4. Reduced-order / subspace models, and how much data material identification needs

### Takeaway
Only partial evidence. PhysTwin identifies a usable spring-mass twin from **one** interaction video per object and
matches a GNN trained on 30 (Appendix C). Reduced-order and neural-subspace cloth accuracy and speed numbers were not
gathered.

### Cited findings
- PhysTwin uses one data point (video) and states that GS-Dynamics needed 30 to show a comparable result (Appendix C).
  — [PhysTwin](https://arxiv.org/html/2503.17973v1)
- In Blanco-Mulero, each fabric was fitted from its own recorded trajectories with 500 BO/CMA-ES sweeps; quasi-static
  errors were similar across engines after tuning. — [arXiv 2310.09543](https://arxiv.org/html/2310.09543)
- A Bayesian real-to-sim method infers a joint posterior over bending stiffness, elastic stiffness, friction and
  scale. This frames material identification as a distribution, not a point estimate. — [arXiv 2112.05068](https://arxiv.org/pdf/2112.05068)

### Inferences
- Observations needed: one or a few manipulation clips are enough for visible-surface identification. Whether those
  parameters determine **hidden** motion is doubtful. Per Q2, hidden configurations are friction-locked and
  history-dependent, so they are weakly identifiable from parameters alone.

### Gaps
- Modal/subspace/neural-subspace cloth (e.g. learned latent cloth subspaces) accuracy-speed numbers: not searched in this
  pass.

## Q5. Contact with hands, grippers and table; can physics alone predict hidden-layer motion given the top layer?

### Takeaway
Physics gives a **conditional** constraint, not a predictor. The buried layer moves with the adjacent layer when the
stack is horizontal, accelerations are moderate and the patch is not on a taut path from the gripper. Otherwise it
slips in stick-slip jumps whose size depends on unobserved tension and slack.

### Cited findings
- Friction between cloth and a rigid table is an explicit part of the quasi-static drag benchmark, and the benchmark
  found engines similar after tuning. — [Blanco-Mulero et al.](https://arxiv.org/html/2310.09543)
- High-friction fabric-on-fabric contact is used industrially to keep plies together (Sülar et al., Introduction). —
  [Sülar et al. 2013](https://nopr.niscpr.res.in/bitstream/123456789/24993/1/IJFTR%2038(4)%20349-356.pdf)

### Inferences (my calculations)
1. **Gripper pinch.** A gripper pinching N layers with normal force F_n transmits up to µs·F_n of shear to each
   interface. Even F_n = 1 N with µs = 0.6 gives 0.6 N, about 30× the 0.02 N friction budget of a weight-loaded
   10×10 cm flap. Layers inside the pinch are firmly slaved. Layers outside it rely on the weak gravity-load friction
   of Q1.4. A "within pinch radius" indicator is a cheap, physically justified feature.
2. **Table drag.** When the bottom layer is dragged over the table, the table friction (µ·total stack weight) is
   resisted through the stack. Lower layers lag the upper ones only if the inter-layer µ is below the cloth–table µ.
   Cloth–table µ was not found here, so the direction of the effect is undetermined.
3. **Testable go-check** (in the brief's style):
   - On VR-Folding, label each hidden particle-frame by: stack-tilt angle from the visible normal; hand acceleration;
     whether it lies in the pinch neighbourhood; and geodesic taut-path ratio to the grasp point.
   - Measure how much hidden error is carried by frames that physics says are "slaved", and how far a
     "copy the neighbour layer's displacement" forecast reduces it.
   - Limitation: VR-Folding's simulator friction may not match the µs/µk measured above.

### Gaps
- No cloth–table (wood/laminate) friction coefficient found.
- No measurements of hand/gripper pinch forces during human folding.
- No published data on inter-layer slip in folded garments during carries.
