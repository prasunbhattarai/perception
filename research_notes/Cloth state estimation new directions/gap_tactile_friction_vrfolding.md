# Gap closing (round 3): tactile layer sensing, unopened manipulation papers, fabric friction, VR-Folding recording settings

Researcher notes, 3 Dec 2026. This file extends `manipulation_task_state.md`, `manipulation_round2.md`, `physics_mechanics.md`
and `physics_simulators_round2.md`. It does not repeat them.

**How sources were read**
- Every paper cited as "opened" was downloaded as a PDF (arXiv, CVF open access, UGent biblio, NISCPR, NIST) and converted with
  `pdftotext`. Numbers are quoted from that text, with table or section given.
- Code facts come from the public VR-Garment Unity files (downloaded earlier this session) and the GitHub and Hugging Face APIs.
- Labels: [PR] peer-reviewed, [PP] preprint, [TR] technical report, [repo] code or config file, [Inf] my inference.

**Corrections to earlier notes (most important first)**
1. **Gravity in VR-Garment is −9.81 m/s² while recording, not −3.** `physics_simulators_round2.md` Q1 said
   "`solver.parameters.gravity = (0, −3, 0)` for all tasks (L404)". The full code shows otherwise
   (`ObiSceneManagerImitation2.cs`):
   - L401 sets −3 only while a garment loads and drops onto the table.
   - L437–439 waits 7.5 s, then sets −9.81 ("Set gravity to normal!").
   - L443 clears `isLoading`. Recording cannot start while `isLoading` is true (L459, L467, L477).
   - The round-2 inference that the stick limit is "µs·3 = 3 m/s²" does not hold for this code version. With −9.81 the
     limit is about µs·g ≈ 9.8 m/s² for µs = 1.0. Details in Q4.
2. **Sülar et al. 2013, Table 4.** Both ranges quoted in earlier notes are real but describe different columns.
   - The µs 0.57–1.14 / µk 0.12–0.72 range is the per-direction columns (warp–warp, weft–weft).
   - The µs 0.67–1.14 / µk 0.15–0.70 range is the "mean" columns (average of the two directions).
   - Each row is one fabric (C1–C9). None of these are individual specimen values. Details in Q3.
3. **Tirumala et al.** is confirmed as IROS 2022, pp. 7773–7780, DOI 10.1109/IROS47612.2022.9981341 [PR].
4. **Doumanoglou T-RO 2016:** its Table III total (76/96) and its text (72 successful trials) disagree. Details in Q2.

---

## Q1. Tactile cloth sensing: per-class layer-count accuracy, sensors, cloth types, failure modes, and whether any method locates cloth away from the gripper

### Takeaway
- DenseTact rubbing is the best layer counter found: 98.21% on 0/1/2/3 layers. Every 0-, 1- and 3-layer test was right; 1 of 14 two-layer tests was wrong.
  - But it was tested on **one cloth only**: a 0.16 mm black silk handkerchief, 14 test trials per class, from the same cloth used in training.
- Across the field, layer counting has been shown on at most four cloths, plus paper and plastic sheets.
- I found **no 2025–2026 tactile layer-counting paper on cloth** beyond DenseTact (IROS 2025) and RoTipBot (T-RO 2025). RoTipBot counts paper and plastic sheets, not cloth.
- **No tactile method senses cloth away from the gripper.** Every method senses only the material between or under the fingertips. This confirms round 1's gap with full texts.

### Cited Findings

**DenseTact dynamic layer detection** — Dhawan, Chungyoun, Ting, Kennedy (Stanford ARMLab). arXiv 2409.09849v3, 11 Aug 2025, "accepted to IROS 2025" (arXiv comment) [PR, IROS 2025]. Full text opened.
- **Sensors:** a custom two-finger gripper with DenseTact 2.0 optical fingertips. Sensor 1 is calibrated (optical flow plus 6-axis wrench); sensor 2 is uncalibrated (optical flow only). Joint states are also recorded (Sec. III–IV).
- **Motion:** a 16 s "anthropomorphic rubbing" motion, a sine with a 4 s period (4 cycles), recorded at 10 Hz. The network sees N = 200 steps.
- **Model:** CNN features for optical flow and MLPs for wrench and joints, then a transformer encoder (d_model 160, 8 heads, 3 layers) and a 4-way softmax (Fig. 5).
- **Classes:** 0, 1, 2 and 3 layers (Sec. I contribution 2).
- **Cloth:** a single "black silk handkerchief with a single-layer thickness of 0.16 mm". Paper: standard printer paper (Sec. IV-D).
- **Data:** 92 trials per class for cloth (368) and 50 per class for paper (200). Split 70/15/15. The test set is 56 cloth trials, 14 per class (Sec. V-C).
- **Per-class cloth result (Sec. V-C, Fig. 6):** "All test runs for 0, 1, and 3 layers of grasped cloth were correctly classified with 100% accuracy, while only one trial from the 2-layer class was misclassified."
  - So the classes score 14/14, 14/14, 13/14 and 14/14.
  - The text does not say which class the wrong 2-layer trial went to; that is only in the figure, which I did not read.
- **Ablation (Table I, 56 test trials each):** accuracies range from 25.00% (a naive CNN, chance level) to 98.21% (CNN transformer with all inputs). ResNet-18 transformers scored 83.93–92.86%.
- **Paper (Table II):** models 1, 2 and 3 scored 71.88%, 81.25% and 75.00%.
- **Mechanism, as the authors explain it (Sec. VI):** "a greater number of grasped layers increases the amount of slipping between the fingers since the surface of the materials can slide past each other more easily than the silicon surface of the DenseTacts".
  - Paper has lower inter-layer friction, which the authors say causes more 2-versus-3 confusion.
  - The grasp-force threshold had to be tuned so the fingers still slip with 3 layers between them (Sec. V-A).
- **Speed:** classification runs at 3 Hz.
- **Limits:** the authors say a rubbing motion other than linear might separate the classes further, and that higher layer counts are future work (Sec. VI). There is no cross-cloth generalisation test.
- Sources: [arXiv 2409.09849](https://arxiv.org/abs/2409.09849); [project page](https://armlabstanford.github.io/dynamic-cloth-detection)

**Tirumala et al., "Learning to Singulate Layers of Cloth using Tactile Feedback"** [PR, IROS 2022]
- Venue confirmed by the arXiv comment "IROS 2022", and by the reference list of De Gusseme et al. 2025 (ref. 33: IROS 2022, pp. 7773–7780, DOI 10.1109/IROS47612.2022.9981341).
- The DenseTact paper re-states its per-class weakness: "struggles more with 2 and 3 layers, with accuracies of 86.6% and 47.8%". It argues that static-grasp ReSkin "would not be effective for smooth-textured or thin materials" (Sec. II).
- Round 1 already lists its numbers (Table I confusion matrix; Tables II–III grasp trials; gray towel training cloth, white and patterned towels unseen).
- Sources: [arXiv 2207.11196](https://arxiv.org/abs/2207.11196); [DenseTact Sec. II](https://arxiv.org/abs/2409.09849); [De Gusseme et al. 2025, ref. 33](https://biblio.ugent.be/publication/01JPHSSBZA5EVZXJ7B1A87CSHB)

**RoTipBot** — Jiang, Zhang, Gomes, Do, Luo. IEEE T-RO vol. 41, April 2025 (received 9 Nov 2024, accepted 23 Apr 2025, per the PDF) [PR]. Full text opened.
- **Sensor:** rotatable vision-based tactile fingertips ("RoTip") on a Robotiq gripper. The fingertips roll sheets in one at a time, and an edge-detection network on the tactile images counts a page each time a new edge appears (Sec. IV-C).
- **Counting accuracy (Table V):** printer paper 97%, coated paper 94%, plastic sheet 98%. **No counting accuracy is reported for fabric.**
- **Fabric (Sec. VII-D-3, Fig. 15):** four fabrics of differing stiffness and texture. Single-layer grasping is "approaching 100%"; multi-layer grasps are only demonstrated.
- **Failure modes (Fig. 16):**
  - "handling multiple layers of fabric remains challenging, especially when there is significant variation in thickness and high friction between layers";
  - when finger-to-top-layer friction is lower than layer-to-layer friction, the top layer will not separate;
  - when table friction is lower than finger friction, layers are "squeezed and bent together, causing them to remain stuck to each other". This is especially so for rough fabrics.
- **Grasp ablation (Table VI):** full system 94.9%; without continuous adjustment 63.7%; without tactile and continuous adjustment 28.2%; rigid fingers fail.
- Source: [arXiv 2406.09332](https://arxiv.org/abs/2406.09332)

**UnfoldIR tactile fingertips, as used by De Gusseme et al. 2025** [PR, IJARS 22(2)]
- One fingertip emits infrared light and the other has a receiver grid. "A grasped layer of cloth reduces the light captured by the receiver grid" (Fig. 3). The signal is used to servo along an edge.
- The authors note that "Tracing produces the best results when the tracing ... grasps only a single layer of fabric" (Sec. on failures).
- Source: [UGent biblio PDF](https://biblio.ugent.be/publication/01JPHSSBZA5EVZXJ7B1A87CSHB)

**Other 2023–2026 tactile hits (titles or abstracts only, no layer counting on cloth):**
- AVT-Fabric (arXiv 2609.21377, preprint): GelSight plus RGB fabric *comparison*. 98.0% on 400 held-out comparisons; 78.1% pairwise ranking on the real robot.
- Active-surface gripper for thin objects (arXiv 2608.26883, preprint): books, with fabric as one test object. No counting.
- A search for "tactile ... cloth layer count 2025 2026" returned no other cloth layer-counting paper.
- Sources: [2609.21377](https://arxiv.org/abs/2609.21377); [2608.26883](https://arxiv.org/abs/2608.26883)

### Inferences
- [Inf] On one silk handkerchief, rubbing makes 3 layers as easy to count as 1. For a static ReSkin grasp on towels, 3-layer accuracy is 47.8%. The cue is **inter-layer slip under shear**: friction is being used as the signal.
  - That cue depends directly on fabric-on-fabric µ. Knit cotton (high µ, see Q3) may slip less than silk, and that is untested.
- [Inf] Every tactile sensor here gives a **local, contact-only** measurement: layer count, edge presence, or layer separation at the pinch. In our EnKF it could only serve as an observation on the layer index of the particles inside the pinch radius. It cannot constrain the in-plane drift of buried cloth away from the grasp, which is 79% of our wrong-layer error.
- [Inf] RoTipBot's failure analysis is the gripper-scale version of our physics argument. Whether layers move together is decided by the friction ordering finger > layer-layer > table. The same ordering decides whether buried flaps ride with the cover.

### Gaps
- No cross-fabric test of rubbing-based layer counting, and no test on knit jersey.
- DenseTact's Fig. 6 confusion-matrix cell for the one wrong 2-layer trial was not read; only the text was.
- I found no tactile or force method that localises **buried** cloth away from the fingertips. "Active touch" papers do material identification or edge following only (see round 2).
- Sunil et al. (CoRL 2022 GelSight edge following) was not re-opened this round; it is cited only via the references of De Gusseme and RoTipBot.

---

## Q2. Manipulation papers not opened before: failure analyses about occluded or multi-layer cloth, with exact numbers

### Takeaway
- **De Gusseme 2025** (open copy found on UGent biblio) is the most useful new source. It counts failures by category over 60 towel trials:
  - 17/60 (28%) end-to-end success;
  - 15 grasp-related failures;
  - 16 "edge exposure" failures, in which tracing that grasps more than one layer leaves no graspable edge;
  - 10 other failures.
  - So "which layers are in the gripper and is the needed edge exposed" accounts for about 39% of failures (16/41). That is the closest thing I found to a counted multi-layer failure rate.
- **Doumanoglou T-RO 2016:** 79% end-to-end. T-shirts are worst at 21/32. Failures are misclassification, grasp points and folding. None is attributed to hidden layers.
- **pi0.5 and Gemini Robotics 1.5** contain no folding evaluation at all, so they offer no cloth-occlusion failure analysis.

### Cited Findings

**De Gusseme, Proesmans, Lips, Verleysen, wyffels, "Insights for robotic cloth manipulation: A comprehensive analysis of a competition-winning system"** [PR, Int. J. Advanced Robotic Systems 22(2), 2025, gold open access]
- The open PDF is on UGent biblio; the SAGE site returned 403 earlier.
- **Setup:** two UR5e arms, 90 cm apart, with Robotiq 2F-85 grippers; one gripper has UnfoldIR IR tactile fingertips.
- **Pipeline:** lowest-point grasp, tactile edge tracing, lay down, visual keypoints, edge grasp and lift, alignment, then two open-loop folds.
- **Evaluation:** 60 trials from randomised crumpled states, on the 12 competition towels.
- **Table 1, step success:**

  | Step | Success |
  |---|---|
  | Edge tracing and unfolding | 23/60 (38%) |
  | Tracing can start | 58/60 (97%) |
  | Edge visible after tracing | 27/58 (47%) |
  | Corner keypoints detected | 25/27 (93%) |
  | Edge grasped for lift | 23/25 (92%) |
  | Alignment | 18/23 (78%) |
  | Folding | 17/18 (94%) |
  | **End-to-end** | **17/60 (28%)** |

  This confirms the round-2 snippet "flawless in 28% of runs": "In 28% of runs the system performs flawlessly".
- **Failure categories (Sec. on results):**
  - **Grasp-related, 15:** 9 grip losses and 6 failed releases. Cloth hooks around the fingertip edges; part of this is attributed to fingertip degradation.
  - **"Edge exposure", 16:** "Tracing produces the best results when the tracing ... grasps only a single layer of fabric." In these 16 runs "the edge that we tried to grasp for lifting was not sufficiently visible".
  - **Other, 10:** 2 keypoint misses or misplacements; 2 failed edge grasps; 2 dual-arm collisions; 3 alignment lifts deforming the towel; 1 cloth stuck to the gripper after the first fold.
  - Elsewhere: "In 31 trials, tracing was initiated but failed to lead to a graspable edge" (58 − 27 = 31).
- **Count inconsistency:** the categories sum to 41, but the text says "The 43 failed end-to-end trials" (60 − 17 = 43). The paper does not explain the difference.
- **Authors' conclusions:** once the towel is centred and aligned, "its behaviour is predictable enough so that no further feedback is required during folding" (all fold motions are open-loop). They advocate "pervasive integration of both visual and tactile feedback".
- Source: [UGent biblio PDF](https://biblio.ugent.be/publication/01JPHSSBZA5EVZXJ7B1A87CSHB); [DOI](https://doi.org/10.1177/17298806251322582)

**Doumanoglou et al., "Folding Clothes Autonomously: A Complete Pipeline"** [PR, IEEE T-RO 32(6):1461–1478, Dec 2016]
- **Pick-up from a heap:** 80 runs, up to 3 retries, 95% success. "Half failures were caused by incorrect localization of the grasp point, whereas the remaining failures were due to slippage of the fold while the gripper was closing" (Sec. VII-A).
- **Unfolding, Active Random Forests:** 30 garments, 72,000 training and 600 test images. A grasp point counts as correct within 10 cm; pose within 18°. Short-sleeve T-shirts and towels "often look very similar in depth" and are confused with each other.
- **Spreading:** 25/30 configurations reach a foldable state (83%). The mean maximum deviation falls from 14.3 cm to 3.7 cm after spreading, with 2.8 spreading actions on average.
- **Complete pipeline (Table III):** shorts 30/32 (94%), T-shirts 21/32 (66%), towels 25/32 (78%), total 76/96 (79%).
  - The text instead says "successful in 72 trials, yielding a success rate of 79%". 72/96 would be 75%, so table and text disagree.
  - Failure attribution in the text: a towel misclassified as a T-shirt 7 times; shorts grasp-point problems 2 times; 11 failed T-shirt folds, 2 of them because the shirt "was not well spread on the table after unfolding".
- **Folding method:** gfolds, which keep the hanging part "immobilized due to the gravity". Folds are open-loop, with pose estimation repeated after each fold.
- **Hidden layers:** no failure is attributed to hidden or multi-layer cloth. The authors list force, torque and tactile sensing as future work.
- **Lead for Q3:** the paper's related-work section says Li et al. [31] optimise fold trajectories using "empirically learned material properties and friction force between the garment and the table". Not opened.
- Source: T-RO PDF (downloaded in round 2; [IEEE Xplore record](https://ieeexplore.ieee.org/document/7762096))

**pi0.5** (Physical Intelligence, arXiv 2504.16054) [PP]
- Evaluations are mobile-manipulation household tasks. The only clothing tasks are:
  - "Laundry in Basket", scored out of 3: +1 navigate and pick up; +1 place into or on the basket; +1 fully inside (App.).
  - "Make the Bed", scored out of 5.
- **There is no folding evaluation.** Results are in figures only.
- The limitations section names partial observability with a non-cloth example: "the robot arm occluding a spill that should be wiped". It does not mention cloth layers.
- Source: [arXiv 2504.16054](https://arxiv.org/abs/2504.16054)

**Gemini Robotics 1.5** (arXiv 2510.03342v3, 28 Nov 2025) [TR]
- Cloth appears only as clothes sorting and packing tasks (e.g. "Put the dark colored clothes in the black box...", scored 0–1 in 0.25 steps), and wiping with a cloth.
- "fold the dress" appears only as an example of frame-unshuffling progress estimation for GR-ER 1.5 (Fig. 12).
- **There are no folding success numbers and no cloth failure analysis.** The numbers for the original Gemini Robotics report (Fold Dress 0% zero-shot, 44% with in-context learning) are in round 2.
- Source: [arXiv 2510.03342](https://arxiv.org/abs/2510.03342)

### Inferences
- [Inf] De Gusseme gives the first counted share of failures tied to multi-layer grasps: 16/41 ≈ 39% of categorised failures, or 16/60 = 27% of trials.
  - Combined with Tirumala (static 3-layer accuracy 48%) and DenseTact (rubbing works), this argues that a cheap layer-count check is the most valuable tactile addition for *manipulation*. It is a test-signal candidate for the SDK, not a fix for hidden-state drift.
- [Inf] The large VLA reports (pi0.5, Gemini 1.5) do not evaluate folding under occlusion. There is still no published VLA failure taxonomy that mentions hidden layers.

### Gaps
- I could not resolve De Gusseme's 41-versus-43 failure count, or Doumanoglou's 72-versus-76 count, from the texts.
- Li et al. (the garment–table friction trajectory optimisation cited in Doumanoglou) was not opened.
- No paper found that counts failures caused by *buried* (as opposed to grasped) layers.

---

## Q3. Fabric friction: knit fabric-on-fabric at about 1–10 Pa, fabric on table, inter-layer slip; Rasheed tables; Sülar Table 4

### Takeaway
- **Sülar Table 4, resolved.** Each row is one cotton woven fabric (C1–C9).
  - Columns: µs and µk for the warp–warp direction, the weft–weft direction, and their arithmetic mean.
  - **Directional values:** µs 0.57–1.14, µk 0.12–0.72.
  - **Mean columns:** µs 0.67–1.14, µk 0.15–0.70.
  - These are not single-specimen values. Five fresh samples were used per test, and per-specimen spread is not reported.
  - Polyester filament wovens (Table 5) are much lower: µs mean 0.20–0.34, µk mean 0.14–0.24.
- **Rasheed et al. (CVPR 2020) is the best low-load cloth-on-hard-surface data found.**
  - Supplementary Table S2 gives inclined-plane static µ for 9 real fabrics on 7 hard substrates, including 3 knits.
  - Most values are 0.34–0.62. The polyester-mirror substrate and two fabrics give up to 1.23.
  - **No wood or laminate and no cloth-on-cloth** in the CVPR version. The TPAMI extension with cloth–cloth data was blocked (HAL bot wall).
- **Still not found:**
  - a fabric-on-fabric µ for knit jersey at 1–10 Pa;
  - a fabric-on-wood or laminate µ;
  - any measurement of slip between stacked garment layers during handling or folding.

### Cited Findings

**Sülar, Öner & Okur 2013** [PR, Indian J. Fibre & Textile Research 38:349–356]. Full PDF re-opened.
- **Method (Sec. 2.2):**
  - Ajayi-type friction attachment on a tensile tester; sled 7.9×4.9 cm; normal load 1.2 g/cm² (about 118 Pa); 50 mm/min for 3 min; 20 °C, 65% RH.
  - "five fresh samples were used for all tests and fabric-to-fabric friction was measured in two arrangements such as warp-warp and weft-weft".
  - µ = F/N (Eq. 1). "The arithmetic mean values of friction coefficients were calculated for warp-warp (µS warp) and weft-weft (µS weft) directions for each fabric type and new parameters namely fabric friction coefficients was calculated by the arithmetic mean value of friction coefficients (warp-warp and weft-weft)".
- **Table 4 (cotton; fabric codes from Table 1):**

  | Fabric | Weave | Weft setting | µs warp | µk warp | µs weft | µk weft | µs mean | µk mean |
  |---|---|---|---|---|---|---|---|---|
  | C3 | Plain | Tight | 0.69 | 0.35 | 0.79 | 0.44 | 0.74 | 0.39 |
  | C2 | Plain | Medium | 1.01 | 0.66 | 1.02 | 0.65 | 1.02 | 0.65 |
  | C1 | Plain | Loose | 1.14 | 0.68 | 1.14 | 0.72 | 1.14 | 0.70 |
  | C6 | 2/1 twill | Tight | 0.68 | 0.18 | 0.75 | 0.25 | 0.72 | 0.21 |
  | C5 | 2/1 twill | Medium | 0.90 | 0.48 | 1.06 | 0.52 | 0.98 | 0.50 |
  | C4 | 2/1 twill | Loose | 1.03 | 0.56 | 1.06 | 0.54 | 1.04 | 0.55 |
  | C9 | 3/1 twill | Tight | 0.57 | 0.12 | 0.72 | 0.23 | 0.67 | 0.18 |
  | C8 | 3/1 twill | Medium | 0.71 | 0.17 | 0.73 | 0.15 | 0.72 | 0.15 |
  | C7 | 3/1 twill | Loose | 0.76 | 0.19 | 0.77 | 0.13 | 0.74 | 0.17 |

  - Fabrics are 148–190 g/m² (Table 1). The letters a/b/c in the table are Student-Newman-Keuls (SNK) groupings.
  - Mapping each row to a fabric code assumes one fabric per weave×setting cell, which Table 1 shows.
- **Table 5 (polyester filament wovens, 105–185 g/m²):** µs mean 0.20–0.34, µk mean 0.14–0.24. Warp–warp µs is only 0.16–0.24, so friction is strongly anisotropic.
- Source: [Sülar et al. 2013 PDF](https://nopr.niscpr.res.in/bitstream/123456789/24993/1/IJFTR%2038(4)%20349-356.pdf)

**Rasheed, Romero, Bertails-Descoubes, Wuhrer, Franco, Lazarus, "Learning to Measure the Static Friction Coefficient in Cloth Contact"** [PR, CVPR 2020]
- Main paper and supplement both opened.
- **Reference protocol (Supp. S1.2):** inclined plane, µ = tan θ at the slip angle. "For each piece of cloth we test the angle at which it slides on every substrate". Different positions and orientations gave no noticeable difference.
  - Samples are 20×20 cm laser-cut pieces (main paper, Sec. 4.1).
  - The supplement does not mention any added weight. [Inf] The normal load is therefore probably only the cloth's own weight, a few Pa, which is exactly our regime. This is not stated explicitly.
- **Cloth materials (Table S1; "Density" units not printed):**

  | ID | Density | Composition | Name |
  |---|---|---|---|
  | M1 | 0.187 | 50/50 polyester/rayon | Ponte Roma (knit) |
  | M2 | 0.187 | 95/5 polyester/spandex | Navy Sparkle Sweat (knit) |
  | M3 | 0.75 | 100% cotton | 11 oz black denim |
  | M4 | 0.207 | 65/33/2 cotton/polyester/spandex | Royal Target |
  | M5 | 0.198 | 100% polyester | Pink Ribbon Brown |
  | M6 | 0.083 | 100% polyester | Tango Red Jet Set |
  | M7 | 0.15 | 100% polyester | White Dots on Black |
  | M8 | 0.065 | 100% silk | — |
  | M9 | 0.268 | 95/5 cotton/spandex | Ivory Rib Knit |

- **Substrates:** aluminium, aluminium-PET, ceramic, rough glass, smooth glass, polyester-mirror, stainless steel (main Sec. 4.1). **No wood, laminate or fabric substrate.**
- **Table S2, reference µs (±, the angle-discretisation error):**

  | Mat. | Al | Al-PET | Ceramic | Glass-rough | Glass-smooth | Poly-mirror | Stainless |
  |---|---|---|---|---|---|---|---|
  | M1 Ponte knit | 0.47±0.06 | 0.38±0.06 | 0.45±0.06 | 0.70±0.08 | 0.38±0.06 | 0.87±0.09 | 0.55±0.07 |
  | M2 sweat knit | 0.36±0.06 | 0.42±0.06 | 0.51±0.07 | 0.55±0.07 | 0.38±0.06 | 1.07±0.11 | 0.38±0.06 |
  | M3 denim | 0.51±0.07 | 0.55±0.07 | 0.62±0.07 | 0.62±0.07 | 0.34±0.06 | 0.73±0.08 | 0.45±0.06 |
  | M4 | 0.53±0.07 | 0.51±0.07 | 0.67±0.08 | 0.62±0.07 | 0.45±0.06 | 0.70±0.08 | 0.49±0.06 |
  | M5 | 0.34±0.06 | 0.38±0.06 | 0.42±0.06 | 0.58±0.07 | 0.36±0.06 | 0.70±0.08 | 0.38±0.06 |
  | M6 | 0.45±0.06 | 0.51±0.07 | 0.51±0.07 | 0.49±0.06 | 0.51±0.07 | 1.04±0.11 | 0.60±0.07 |
  | M7 | 0.58±0.07 | 0.75±0.08 | 0.78±0.08 | 0.87±0.09 | 1.15±0.12 | 1.23±0.13 | 0.75±0.08 |
  | M8 silk | 0.51±0.07 | 0.70±0.08 | 0.90±0.09 | 0.87±0.09 | 1.11±0.12 | 1.04±0.11 | 0.67±0.08 |
  | M9 rib knit | 0.45±0.07 | 0.45±0.06 | 0.55±0.07 | 0.55±0.07 | 0.38±0.06 | 0.58±0.07 | 0.40±0.06 |

  - Row and column assignment was reconstructed with `pdftotext -table`, and Table S3 confirms the material order (M3 denim, M8 silk, M9 rib knit).
- **Network accuracy on real data (main Sec. 6.3):**
  - error < 0.1 for 61.9% of data on all substrates;
  - 86.1% with reflective substrates excluded;
  - 93.6% after training with varied reflectance;
  - 76.2% of material/substrate pairs got the same label in all 5 videos.
  - The friction prior in simulation spans µ 0.0–1.5 (16 values), on 10 material classes.
- **Friction law:** simplified Coulomb, "no distinction between static and dynamic friction coefficient" (Sec. 3).
- **Extended TPAMI version** ("A Visual Approach to Measure Cloth-Body and Cloth-Cloth Friction", DOI 10.1109/TPAMI.2021.3097547; OpenAlex lists green OA at inria.hal.science/hal-03285624): HAL returned an Anubis bot-protection page, so **its cloth–cloth values are not recorded**.
- Sources: [CVPR 2020 paper](https://openaccess.thecvf.com/content_CVPR_2020/html/Rasheed_Learning_to_Measure_the_Static_Friction_Coefficient_in_Cloth_Contact_CVPR_2020_paper.html); [CVPR supplement zip](https://openaccess.thecvf.com/content_CVPR_2020/supplemental/Rasheed_Learning_to_Measure_CVPR_2020_supplemental.zip); [OpenAlex record for the TPAMI paper](https://api.openalex.org/works/doi:10.1109/TPAMI.2021.3097547)

**Knit friction against non-fabric probes** (not fabric-on-fabric)
- **Hes & Marmaralı, "The effect of moisture on friction coefficient of elastic knitted fabrics"** [PR, Tekstil ve Konfeksiyon 3/2008]
  - Ne 30/1 cotton single jersey, with and without elastane, measured on a FRICTORQ II.
  - The FRICTORQ contact is "standard and commercially available steel needles of 1 mm diameter" at about 1.57 mm/s.
  - Kinetic µ is plotted at about 0.27–0.40 over 0–100% moisture regain (Fig. 3, axis read only from text extraction, approximate).
  - This is steel-on-knit, not knit-on-knit.
  - Source: [Tekstil ve Konfeksiyon PDF](https://dergipark.org.tr/tr/download/article-file/218065)
- Round 2's KES MIU values (0.205–0.280, a steel-wire probe) belong to the same category.

**Historical fabric-on-fabric inclined plane: Mercier 1930** [PR, Bureau of Standards J. Res. 5, RP196]
- A fabric-covered block on a fabric-covered plane, tilted until it slides.
- "Owing to a rearrangement of the fibers ... this minimum angle decreases with successive slides". Napped fabrics show larger decreases. Results appear only as a figure, and I could not read the figure values reliably from the text extraction.
- Qualitative garment observation: "The creeping of a garment is noticeable when the fabric of which it is made is nearly of the same weight, but of different surface texture ... The lighter of the two fabrics will creep up on the heavier one unless the former has a more slippery surface."
- Source: [NIST RP196 PDF](https://nvlpubs.nist.gov/nistpubs/jres/5/jresv5n2p243_A2b.pdf)

**Inter-layer slip during handling.** No experimental study was found. The closest evidence is gripper-scale and qualitative:
- RoTipBot: high inter-layer friction makes layers "remain stuck to each other" (Fig. 16).
- DenseTact: cloth layers "slide past each other more easily than the silicon surface".
- Tirumala (round 1): the gripper pushes layers apart and creates air gaps.
- Sources: [RoTipBot](https://arxiv.org/abs/2406.09332); [DenseTact](https://arxiv.org/abs/2409.09849)

### Inferences
- [Inf] **Fabric on a smooth hard surface at self-weight:** for knits (M1, M2, M9) on aluminium, stainless and smooth glass, µs ≈ 0.36–0.55. That is clearly **below** the measured cotton-woven fabric-on-fabric µs (0.67–1.14 mean) and below Obi's µs = 1.0.
  - So in real folding the ordering is likely inter-layer µ > cloth–table µ, at least for cotton on a smooth table.
  - This settles physics_mechanics.md Q5.2 ("direction undetermined"): when the bottom layer is dragged, **the whole stack tends to slide together over the table rather than layers shearing**, for cotton-like fabrics.
  - Polyester filament fabrics (Sülar Table 5, µ ≈ 0.2–0.34) may reverse this.
  - Wood or laminate values are still missing; rough glass (0.55–0.70 for knits) may be a closer proxy for a textured laminate, but this is untested.
- [Inf] If the Rasheed inclined-plane loads really are self-weight (about 1–3 Pa), these µs values are direct low-pressure data. They show no sign of µ blowing up at low load: the values are similar to sled tests at about 100 Pa. The round-1 assumption that "µ at our loads is at or above test values" therefore stays plausible, but it is not strongly supported.
- [Inf] Mercier's "limiting angle decreases with successive slides" means repeated rubbing lowers fabric-on-fabric µ. A freshly folded garment probably starts at the higher, first-slide value.

### Gaps
- Knit (single jersey) **fabric-on-fabric** µs/µk at 1–10 Pa: still not found. The best leads are Kilic & Okur 2019 (TRJ, paywalled) and Rasheed TPAMI (HAL blocked).
- Fabric on wood, laminate or steel at low load: steel is covered (Rasheed, about 0.38–0.75). Wood and laminate are not.
- Experimental slip between stacked garment layers during handling or folding: none found in three rounds.
- Li et al. (garment–table friction learned for fold trajectories, cited by Doumanoglou) was not opened.

---

## Q4. Which software recorded the released VR-Folding data, and with what gravity, friction, pinch and solver settings?

### Takeaway
- **The software is certain.** The paper, the GarmentTracking README, the Hugging Face card and UniFolding all say Unity + Obi, recorded with "VR-Garment".
- **The exact settings used for the released data are not certain.**
  - The released data (Hugging Face, created 12 Mar 2023, last modified 21 Jun 2023) predates the public VR-Garment repo (created 20 Jun 2023, only two commits, both on 1 Nov 2023).
  - The repo is the later UniFolding-era version: VRTRIX gloves, versus Noitom Hi5 in the CVPR paper.
- **Settings in that repo, read from the code:**
  - **Gravity −9.81 during recording.** −3 is used only during the 7.5 s load-and-drop phase, and −3 then −6 only in the scripted flattening auto-grasp.
  - Friction µs 1.0 / µk 0.6.
  - Kinematic infinite-stiffness pin of the 8 nearest particles on a pinch.
  - Fixed step 0.02 s with 4 substeps.
- **The released meshes do not match the repo blueprints:** the data has 4,434 vertices per garment; the repo blueprints are 1,700-particle `remesh_1700` with a skin map. So either the render mesh is skinned to a coarser simulated particle cloth, or a different blueprint was used.

### Cited Findings

**Primary statements of the software**
- **GarmentTracking (CVPR 2023, arXiv 2303.13913v2, Sec. 3.1):** "based on Unity ... The cloth physics simulation in Unity is achieved by Obi". Hardware: "HTC Vive Pro VR headset and Noitom Hi5 VR gloves".
  - Data are re-rendered offline in Unity as multi-view RGB-D. Supp. A.2: "In the re-rendering process, we capture frames in Unity at the speed of 10 FPS."
  - The paper gives no gravity, friction, mass, time-step or solver values.
  - Source: [arXiv 2303.13913](https://arxiv.org/abs/2303.13913) [PR]
- **GarmentTracking README (master branch):** "The dataset is collected by [VR-Garment](https://github.com/xiaoxiaoxh/VR-Garment) recording system." [repo]
  - All 6 GitHub issues were read. Issue #1 (Dec 2023–Jan 2024) covers zip assembly, `pc_sim_rgb` ("RGB-D images rendered with Unity ... simple textures"), and the NOCS scale and offset.
  - No issue discusses simulation parameters.
  - Source: [GarmentTracking](https://github.com/xiaoxiaoxh/GarmentTracking)
- **Hugging Face dataset card (`robotflow/vr-folding`):** "This dataset is recorded with a system called VR-Garment, which is a garment-hand interaction environment based on Unity."
  - API metadata: createdAt 2023-03-12, lastModified 2023-06-21.
  - Per-frame arrays include `grip_vertex_id` (one vertex per hand), 25-joint hand poses, and `mesh/cloth_verts` (4,434×3 for the T-shirt example, as also checked in our local example zarr).
  - No simulation metadata is stored in the zarr attributes (local check: only garment name, instance, sample and video ids, and scale).
  - Source: [HF dataset card](https://huggingface.co/datasets/robotflow/vr-folding)
- **UniFolding (CoRL 2023, arXiv 2311.01267, App. G):** "This system is based on the VR-Garment system implemented in GarmentTracking [13]. It is driven by Unity, and the physics engine for cloth simulation is based on Obi [11]."
  - Its volunteers wear "HTC Vive Pro VR Headset and VRTRIX VR gloves", and a whole multi-step manipulation takes "about 20s in VR".
  - Source: [arXiv 2311.01267](https://arxiv.org/abs/2311.01267) [PR]
- **VR-Garment README:** "the default data recording system for GarmentTracking (CVPR 2023)". Hardware: VIVE Pro, VIVE Tracker 3.0, VRTRIX gloves. Unity 2021.3 LTS.
  - GitHub API: repo created 2023-06-20. Commits: `69e663c` "update project" and `c9014f6` "update doc", both 2023-11-01.
  - **The Obi package itself is not in the repo** (only Obi materials and asset bundles), so the Obi version cannot be read.
  - Source: [VR-Garment](https://github.com/xiaoxiaoxh/VR-Garment) [repo]

**Settings in the VR-Garment repo, by file and line**
- **Gravity** (`Assets/Scripts/Imitation2/ObiSceneManagerImitation2.cs`):
  - L401 `actor.solver.parameters.gravity = new Vector3(0f, -3f, 0f);` runs right after the garment is loaded, followed by "wait for the garment to fall on the table".
  - L437 `yield return new WaitForSecondsRealtime(7.5f);`
  - L439 `obiSolver.parameters.gravity = new Vector3(0f, -9.81f, 0f);` then `Debug.Log("Set gravity to normal!")`.
  - L443 `isLoading = false;`
  - Recording start, stop and save all require `!isLoading` (L459, L467, L477).
  - The scene file `ClothImitation2.unity` also has `gravity: {x: 0, y: -9.81, z: 0}` (L921, L931).
- **Flattening auto-grasp** (`UpdateGraspPosition`, started at L428 only `if (actionTag.Contains("flattening"))`):
  - L596 sets gravity −3 while a grasp sphere moves at 0.008 m per fixed step.
  - L628 sets gravity −6 for 2 s before the release.
  - [Inf] This coroutine runs during loading, alongside the 7.5 s wait. If it finished after L439, gravity would stay at −6. That would affect flattening episodes only, not folding.
- **Friction:** `Assets/Resources/HighStaticFriction.asset` sets `staticFriction: 1`, `dynamicFriction: 0.6`, `stickiness: 0`, `frictionCombine: 1`, `rollingFriction: 0.002` (L15–22). It is assigned to the garment with `actor.collisionMaterial = collisionMaterial; actor.selfCollisions = true;` (L297–298).
- **Pinch:** `ObiCollisionEventHandler2.cs` L12 `maxPinnedVertexNum = 8`. L343 adds a pin constraint with stiffness `float.PositiveInfinity`.
- **Solver:** `ProjectSettings/TimeManager.asset` Fixed Timestep 0.02; scene `substeps: 4` (L903).
  - Iteration counts, the inverse-mass scale (0.3), `maxBending` 0.005 and `plasticCreep` 100 (L305–307) are as in round 2.

### Inferences
- [Inf] **The round-2 reduced-gravity concern should be withdrawn for folding**, if the repo matches the data. With g = 9.81 and µs = 1.0, the inertial stick limit for a flap on a horizontal layer is about 9.8 m/s². That is above ordinary hand accelerations (about 2–9 m/s², physics_mechanics.md Q1.2).
  - Remaining non-physical features: kinematic 8-particle pins that do not clamp the other layers in a pinch; under-iterated self-collision (3 iterations, SOR 0.34); 1 friction iteration.
- [Inf] **Evidence that the repo is not exactly the CVPR recording version:**
  - the gloves differ (Hi5 vs VRTRIX), and UniFolding confirms VRTRIX for its own collection;
  - the repo was created after the dataset upload, and its only commits are 5 months later;
  - there is a robot-reach check in the grasp code (round 2);
  - mesh resolution differs (4,434 data vertices vs 1,700-particle blueprints, which may be explained by the skin maps present in the repo).

  Gravity, friction and pin settings may therefore differ in the CVPR-era code. Nothing public settles this.
- [Inf] **Cheap in-data check:** estimate gravity from VR-Folding itself. Find frames where a released, unsupported flap falls (no hand contact, falling sleeve tips after release) and fit the vertical acceleration of those vertices. Near 9.8 m/s² confirms the repo setting; near 3 m/s² means the CVPR-era code used reduced gravity.
  - Caveat: 10 FPS sampling limits how precise this can be.
- [Inf] **Cloth–table friction in Obi (µs 1.0, garment material) is about 2× real knit-on-smooth-surface values** (0.36–0.55, Q3). So in VR-Folding the garment probably sticks to the table more than real cloth would. This favours "layers shear over a pinned bottom layer" over "the whole stack slides", which is the opposite of the real ordering argued in Q3.
  - This is a plausible source of sim-to-real error for hidden-layer motion. It is testable by re-simulating with lower table friction.

### Gaps
- The Obi version and the exact code used for the March 2023 release are not public. No paper, README, issue or dataset metadata states gravity, friction, pin count or solver settings for the released data.
- I did not verify whether the table collider has its own Obi collision material (the combine mode then decides the effective cloth–table µ).
- I did not run the gravity fit proposed above (it needs the full dataset, not the 4-sample local example).

---

**Not opened or not obtainable in this round**
- Rasheed et al. TPAMI 2021/22 (HAL bot wall; SAGE/IEEE not tried).
- Kilic & Okur 2019 (TRJ, paywalled).
- Li et al. garment–table friction trajectory optimisation.
- Sunil et al. CoRL 2022.
- DenseTact Fig. 6 cell values.
- Mercier 1930 figure values.
