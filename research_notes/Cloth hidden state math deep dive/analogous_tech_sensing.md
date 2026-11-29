# Analogous Technologies and Sensing for Hidden Cloth Layers

Scope: fields outside robot cloth manipulation that track or rebuild hidden parts of thin, deformable, folded or layered material, plus sensors that could see hidden cloth layers directly. For each, what could carry over to a camera + point tracker + physics filter, used either (a) to get ground truth (GT) for hidden layers in a test rig, or (b) as an extra observation channel that settles layer order or re-identifies points.

Method note: this is about 20 tool calls of research. The only full-text primary read was White et al. 2007 (PDF text pulled out and checked). Everything else comes from search-result abstracts and summaries, so numbers marked "snippet" should be checked against the full text before anyone relies on them.

---

## 1. VFX and garment capture: coded patterns, accuracy, handling of occluded regions

### Takeaway
VFX cloth capture fixed identity with printed, locally unique colour codes. Hidden regions were never observed: they were filled in from a prior (past frames of the same cloth, a template, or a body model). The best-documented system (White, Crane, Forsyth 2007) recovered 56-96% of markers per frame. It used an explicit information budget (bits per marker vs log2 M bits needed), and its strain-bound pruning (cloth strain stays under 20%) maps almost one-to-one onto gating in a physics filter.

### Cited Findings
**White, Crane, Forsyth, "Capturing and Animating Occluded Cloth", ACM TOG (SIGGRAPH) 2007**: [project page](https://www.cs.cmu.edu/~kmcrane/Projects/ClothCapture/), [PDF](https://www.cs.cmu.edu/~kmcrane/Projects/ClothCapture/paper.pdf), [SIGGRAPH history](https://history.siggraph.org/?p=115343). All facts below are from the PDF:
- Pattern: tessellated triangles, each with a random colour drawn from the full printer-to-camera gamut. Neighbouring markers must have dissimilar colours. Brightness is removed to cope with direct lighting; indirect lighting is not corrected. The cloth was printed by a mail-order fabric printing service.
- Information budget: identifying a marker among M needs log2 M bits, typically 11-13 bits (11.6 bits for the pants). The budget is I = (N+1)·C + S − A, where N = observed neighbours, C = colour bits per marker (≥5; measured 4.5-6.4 bits), S = bits from strain constraints (about 7-11 bits), A = bits lost to pattern ambiguity.
- Matching is iterative. It starts with 3-neighbour neighbourhoods and shrinks to 0 neighbours, so the last pass matches on colour + strain alone. The stated reason is that "occluding contours break up neighbourhood regions", so neighbourhood-based methods fail in folds.
- Strain pruning: following Provot 1995, cloth strain "does not exceed 20% in practice". Distance along the surface is always at least the 3D distance. A known point A therefore limits which identities an unknown image point B can have, via the distance from A to B's eye ray. Example: if strain rules out 87.5% of candidates, it adds 3 bits.
- Reprojection error averages 0.3 px. Points above 2 px are thrown out.
- Results table (cloth drop / pants dance / table cloth / sleeve):
  - cameras: 6 / 8 / 18 / 10
  - resolution: 640x480 / 640x480 / 900x600 / 1500x1000
  - markers: 853 / 3060 / 4793 / 13465
  - recovered: 819 / 2405 / 4361 / 7557
  - recovered fraction: 96% / 79% / 91% / 56%
- Pants: 979 3D markers per megapixel, or 3500 per foreground megapixel. Markers average 56 px per marker per image. About 44% of 3D markers were seen in 3 or more views, and about 35% of pixels fall in shadow or on marker edges.
- Hole filling: an average frame has about 22% of its surface unobserved. In an extreme frame, 73% was unobserved and was filled with MeshIK, which blends occlusion-free cloth sections from other frames using a ring of known triangles around each hole as constraints. No skeleton is assumed.
- Speed: about 6 min acquisition + 2 min mesh processing per frame (MATLAB, P4 2.4 GHz).
- The paper gives no metric (mm) error against independent GT. Accuracy is reported as recovery %, reprojection px and visual results.
- Earlier systems compared in the same paper: Scholz et al. 2005 used a non-repeating colour grid with 5 colours (1.93 colour bits, 8 neighbours, ≤3500 markers, 8 MP, about 434 markers/MP) and filled holes with thin-plate splines. To avoid occlusion it limited motion ("arms are always held at 90 degrees to the torso"). Guskov 2003: ≤136 markers. Park 2006: ≤350 markers.

**Bradley, Popa, Sheffer, Heidrich, Boubekeur, "Markerless Garment Capture", ACM TOG (SIGGRAPH) 2008**: [UBC page](https://www.cs.ubc.ca/labs/imager/tr/2008/MarkerlessGarmentCapture), [PDF](https://www.cs.ubc.ca/labs/imager/tr/2008/MarkerlessGarmentCapture/MarkerlessGarmentCapture.pdf)
- Uses 16 consumer HD cameras in a ring with indirect lighting. Multiview stereo gives incomplete geometry at each timestep. The method builds parameterizations that stay consistent over time between these incomplete geometries, then fills holes using a template. No printed markers. (snippet)

**Pons-Moll, Pujades, Hu, Black, "ClothCap: Seamless 4D Clothing Capture and Retargeting", ACM TOG (SIGGRAPH) 2017**: [project](https://clothcap.is.tue.mpg.de/), [PDF](https://dlg.is.mpg.de/uploads_file/attachment/attachment/374/clothcap.pdf)
- Input is 60 fps 4D scans from a 3dMD active-stereo system (the Dyna / Dynamic FAUST rig). Uses a multi-part model: it splits each garment out automatically, estimates the body under the clothing, and tracks each garment's deformation over time. (snippet; mm error not retrieved)

**Halimi et al. (Meta Reality Labs), "Garment Avatars: Realistic Cloth Driving using Pattern Registration"**: [arXiv 2206.03373](https://arxiv.org/abs/2206.03373); also "Pattern Based Cloth Registration and Sparse View Animation", ACM TOG 2022 ([supp](https://research.facebook.com/file/679091576911759/SUPP_MATERIAL_Pattern-Based-Cloth-Registration-and-Sparse-View-Animation.pdf))
- Multi-view tracking of patterned cloth. With 2.7 mm pattern cells, an element can be located uniquely when the 8 mm x 8 mm patch around it is visible. (search snippet) The garment avatar can then be driven from 2 views.
- A related Utah "two-level cloth capture pattern" exists ([PDF](https://graphics.cs.utah.edu/research/projects/two-level-cloth-capture-pattern/two-level-cloth-capture-pattern.pdf)); details not retrieved.

### Inferences
- The (N+1)·C + S − A budget is a ready-made design tool for a re-ID channel on our cloth. With a printed pattern carrying about 5 colour bits per cell, a 1-2 neighbour patch plus a physics prior (strain/geodesic gating, as in White's S term) is enough to identify a point among about 2^12 cells. That covers re-identifying a point after it reappears from under a fold.
- White's strain test (surface distance ≥ Euclidean distance; strain ≤ 20%) can serve as a cheap gate in data association. It cuts down which mesh vertices a newly seen track can belong to, given vertices already anchored.
- None of these systems observes hidden layers. Every one fills them from a prior (MeshIK example frames, template, body model). That supports the plan of letting the physics filter carry the hidden state, with VFX-style coded textures used for re-ID when points come back into view.
- For GT in a rig: a White- or Halimi-style printed random-colour or De Bruijn-like pattern on the test cloth, seen by 6-18 cameras, gives dense identity-labelled GT on visible surfaces. The hidden layers still have no GT. They must be checked at moments when the fold is undone, or with a through-layer sensor (section 4).

### Gaps
- No mm-level error against independent GT was found for White 2007, Bradley 2008 or ClothCap 2017 (only recovery % or visual). The ClothCap and Halimi full texts may give vertex error numbers but were not read (the Halimi PDF was over 10 MB).
- No sources were retrieved on AprilTag-style fabric prints or De Bruijn textiles specifically. Scholz 2005 ("Garment motion capture using color-coded patterns", Eurographics 2005) is the main colour-grid reference; numbers here come from White's comparison table.

---

## 2. Industrial handling of sheets: paper, composites, membranes, inflatables

### Takeaway
Industry seldom rebuilds a hidden layer. Instead it either (i) checks each layer while it is on top, before the next one covers it (AFP inline laser profiling), or (ii) measures a 1D "how many layers" signal through the stack (ultrasonic double-sheet sensors). Space membrane metrology reaches about 1 mm RMS using projected-dot photogrammetry. The strategy that carries over best is to log each layer's state when it is last visible and propagate it, rather than trying to see through.

### Cited Findings
**Automated fibre placement (AFP) / ply layup inspection**
- DLR inline system: a laser light sheet plus camera does triangulation. The height of the material shifts the laser line, which gives a height profile. It detects gaps and overlaps during layup so they can be corrected early. — [DLR/core.ac.uk](https://core.ac.uk/download/483447513.pdf), [DLR elib](https://elib.dlr.de/145315/)
- "End-to-End Defect Detection in Automated Fiber Placement Based on Artificially Generated Data" (arXiv 1910.04997) segments laser-line profiles into gap / tow / overlap / fuzzball classes. — [arXiv](https://arxiv.org/pdf/1910.04997)
- "Gap and Overlap Detection in Automated Fiber Placement" (U. Victoria, arXiv 2309.00206, 2023) reports high accuracy against expert-labelled GT; numbers not in snippet. — [arXiv](https://arxiv.org/abs/2309.00206v1)
- Patents: a dropped tow shows up as an offset in the reflected laser line (US 8377239, "Verification of tow cut for automatic fiber placement"). — [USPTO](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8377239)
- TU Delft: quality assurance during fibre-placement layup is "primarily visual inspection". — [TU Delft repository](https://repository.tudelft.nl/file/File_28c887d9-6b8e-49cf-b440-cb72436aafea)
- Terahertz pulsed imaging has been used to see woven fabric plies inside glass-fibre laminates. — [search summary, core.ac.uk](https://core.ac.uk/download/442620576.pdf)

**Paper and sheet feeding (double-feed / label detection)**
- An ultrasonic transmitter and receiver sit on either side of the sheet path. Two stacked sheets weaken the signal much more than one sheet. A thresholded comparator, calibrated on a reference sheet, flags a double feed. Vendors claim it is unaffected by colour or surface texture. Response times quoted vary from 1.5 ms to 30 ms depending on vendor. — [Pepperl+Fuchs layer detection](https://www.pepperl-fuchs.com/nl-be/ga3191), [Pepperl+Fuchs multilayer paper](https://www.pepperl-fuchs.com/nl-be/ga3189), [US4066969A](https://patents.google.com/patent/US4066969A/en)
- The same change in amplitude also detects labels or adhesive spots, so a label can look like a double sheet. — [Pepperl+Fuchs](https://www.pepperl-fuchs.com/nl-be/ga3189)

**Space membranes / solar sails (gossamer structures)**
- NASA Langley used dot-projection photogrammetry and videogrammetry for static and dynamic shape of solar sails. Projected dots avoid the mass and stiffness that stuck-on targets add to thin membranes. At least 2 views per target are needed; 4 or more are preferred. Retroreflective circular targets give the best accuracy. — [NASA NTRS 20040073180](https://ntrs.nasa.gov/api/citations/20040073180/downloads/20040073180.pdf), [NTRS 20020060459](https://ntrs.nasa.gov/citations/20020060459)
- Reported accuracy: mm resolution for wrinkles and sag on 1 m Kapton membranes. A reflector's surface deviated from the ideal parabola by about 1 mm RMS. A 10 m L'Garde sail was measured in vacuum (about 1 torr) at NASA Glenn's Space Power Facility. — [NTRS 20050203965](https://ntrs.nasa.gov/api/citations/20050203965/downloads/20050203965.pdf), [NTRS 20040068123](https://ntrs.nasa.gov/api/citations/20040068123/downloads/20040068123.pdf)
- Ambient light caused "loss of accuracy and data in one of the most critical areas" of a 2 m sail. — [NTRS](https://ntrs.nasa.gov/api/citations/20040040161/downloads/20040040161.pdf)

### Inferences
- AFP's "inspect each layer before it is covered" maps to cloth folding as follows: when a region is about to be covered, the filter should freeze a high-confidence estimate of it (for example, raise anchor weight or lower process noise for occluded-under-contact vertices). Under the fold, contact and friction mean the hidden layer mostly moves with the layer on top.
- Ultrasonic or capacitive double-layer sensing gives a cheap per-point "layer count" observation (1, 2, 3+ layers), not a shape. As a test-rig GT tool, a through-beam ultrasonic pair or a capacitive pad under a table could confirm layer count at chosen points. As an observation, a layer-count map constrains which mesh vertices are stacked.
- Projected-dot photogrammetry is a lab-ready way to get surface GT on texture-less cloth without changing its mechanics. Accuracy around 1 mm is plausible at table scale.

### Gaps
- No accuracy numbers were found for AFP inline inspection (mm resolution of gap detection), parachute or sail inflation shape estimation, airbag deployment metrology, or origami deployable membrane sensing beyond NASA photogrammetry. These were not searched in depth because of the tool budget.
- No source on banknote-handling layer detection beyond generic ultrasonic double-feed sensors.

---

## 3. Biology / medicine: identity tracking through swaps; flexible fitting

### Takeaway
Cell tracking tackles the same identity-swap and over/under-segmentation problem as cloth point re-ID. The current best tools (Ultrack, Nature Methods 2025) keep many segmentation hypotheses and choose among them jointly over time with integer programming, instead of committing early. This multi-hypothesis, time-consistent selection is a template for label-free association between point tracks and mesh vertices.

### Cited Findings
- **Bragantini et al., "Ultrack: pushing the limits of cell tracking across biological scales", Nature Methods 2025** (DOI 10.1038/s41592-025-02778-0; published 2025-08-25). It takes candidate segmentations from several algorithms and parameter settings and picks the best segments using temporal consistency. The hypotheses are stored compactly as ultrametric contour maps. The authors report performance better than or equal to others on the Cell Tracking Challenge, especially for densely packed 3D embryonic cells over long periods. — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12615266/), [bioRxiv](https://www.biorxiv.org/content/10.1101/2024.09.02.610652.full.pdf), [GitHub](https://github.com/agreic/ultrack)
- Precursor: "Large-scale multi-hypotheses cell tracking using ultrametric contours maps" (ECCV 2024, arXiv 2308.04526). It selects non-overlapping segments by maximizing overlap between neighbouring frames. — [arXiv](https://arxiv.org/html/2308.04526v2)

### Inferences
- An Ultrack-style method for cloth: produce several candidate track-to-vertex assignments per frame (from different association thresholds or detectors), then solve one integer program over a time window that rewards consistency with the physics prediction. This is a batch/smoothing step that could fix identity swaps after the fact, at fold events.
- Lineage-tracking logic (divisions/merges) is analogous to a point track splitting at a fold edge or two layers merging in the image. These could be modelled as explicit "merge/split" hypotheses rather than plain mismatches.

### Gaps
- Not researched within budget: TrackMate (Ershov et al., Nature Methods 2022) LAP tracker details; tracking of organs that slide or fold (e.g. lung sliding, bowel tracking in endoscopy); cryo-EM flexible fitting (e.g. MDFF, which fits a flexible structure to a density map using simulated forces, a close analogue of a physics filter fit to observations). No numbers retrieved for these.
- The Ultrack TRA/accuracy numbers were not in the retrieved snippets.

---

## 4. Sensing that sees through or between layers

### Takeaway
mmWave (24-40 GHz) passes through clothing easily but reaches only about 1 cm depth resolution and mm-cm lateral resolution. That is too coarse to separate thin fabric layers lying in contact, though it can show bulk shape under a cover. THz can resolve layers in stacks (shown on paper stacks and mummy wrappings) but suffers from shadowing by upper layers. For a test rig, the most practical through-layer GT options are (i) embedded sensors in the cloth (capacitive folding textiles: about 1 cm error on 22.5 cm patches; fibre-optic shape sensing: about 0.35-1.15 mm mean error along a fibre) and (ii) multi-camera or mocap capture of transparent or patterned layers. Ultrasonic or capacitive layer counting is a cheap extra observation.

### Cited Findings
**mmWave / radar**
- Deployed body scanners: L3 ProVision runs at 24-30 GHz with active illumination; ProVision 3 at about 20-40 GHz. The general band is about 10-40 GHz, sometimes 60-80 GHz. A Rohde & Schwarz figure of about 2 mm resolution is cited as enough for screening (E-band, 60-90 GHz). — [Analog Devices overview](https://www.analog.com/en/signals/thought-leadership/millimeter-wave-body-scanners-market-past-present-and-future.html), [Microwave Journal](https://www.microwavejournal.com/articles/45120-mmwave-and-uwb-security-screening-systems), [NAP report](https://www.nap.edu/read/24936/chapter/4)
- PNNL (McMakin & Sheen): about 1.5 cm range resolution at 90-100 GHz with 10 GHz bandwidth. — [PNNL](https://www.pnnl.gov/millimeter-wave), [AAPM PDF](https://www.aapm.org/meetings/amos2/pdf/59-15087-8367-626.pdf)
- Clothing is "highly permeable" at 24-30 GHz. Body-shape imaging needs a 2D ultra-wideband antenna array. — [arXiv 2012.01746](https://arxiv.org/pdf/2012.01746)
- My own calculation, not from a source: range resolution = c/(2B), so a 16 GHz bandwidth gives about 0.94 cm. Far thicker than one fabric layer (about 0.1-1 mm).

**Terahertz**
- A 2023 study pulled hidden characters out of a layered paper stack and rebuilt each layer. Regions that let less light through in upper layers cast shadows (artefacts) on deeper layers. — [PMC10550239](https://pmc.ncbi.nlm.nih.gov/articles/PMC10550239)
- Ordinary THz focal-plane imaging "is incapable of resolving and separating layers of multilayer objects". An angular intensity filtering method was proposed to fix this. — [PMC8623011](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8623011/)
- THz time-domain reflection imaging of Egyptian mummy fabric wrappings was "promising" but limited. Scattering in thin fabric layers has been modelled as dielectric cylinders. — [DOAJ/JEOS 2011](https://doaj.org/article/fa0dc52a119943e882e8c3d4cf3ed306), [SPIE 8846](https://medicalimaging.spiedigitallibrary.org/conference-proceedings-of-spie/8846/88460A/Scattering-of-terahertz-radiation-in-thin-layers-of-dielectric-materials/10.1117/12.2023627.full)
- THz conductivity mapping of thin films on smart textiles. — [PMC11424633](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11424633/)

**Capacitive / e-textile self-sensing**
- **Capafoldable** (DFKI, UbiComp/ISWC 2023, arXiv 2307.05370): folded fabric with capacitive electrodes plus deep learning. It rebuilds patch geometry with R² up to 95% and about 1 cm tracking error on 22.5 cm patches. Unlike stretch sensors, capacitive sensing puts no strain on the fabric. Fold patterns tested include Accordion, Chevron, Sunray and V-Fold. — [DFKI PDF](https://www.dfki.de/fileadmin/user_upload/import/14339_3594739.3610791.pdf), [arXiv](https://arxiv.org/html/2307.05370v2)
- Proximity3D (arXiv 2608.30344): shape of external objects from capacitive proximity on a curved woven textile. — [arXiv](https://arxiv.org/pdf/2608.30344)
- Two-layer capacitive touch textiles sense force through capacitance between layers (US 12067178). — [USPTO](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12067178)

**Fibre-optic (FBG) shape sensing**
- Jäckle et al. (endovascular, 38 cm sensing length): mean error 0.35-1.15 mm and max error 0.75-7.53 mm depending on shape complexity. — [arXiv 1908.02120](https://arxiv.org/pdf/1908.02120), [PMC6858473](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6858473/)
- A flexible 3D surface sensor (HKU) measures the full 3D shape of a surface under bending and twisting. — [HKU](https://hub.hku.hk/bitstream/10722/272702/1/Content.pdf)
- An NCSU dissertation includes benchmark fabric experiments for FBG deflection reconstruction; results not retrieved. — [NCSU](https://repository.lib.ncsu.edu/server/api/core/bitstreams/5368d7f0-c92a-407e-98c4-7dfafa9c24bf/content)

**GT practice in cloth datasets (for contrast)**
- Cloth datasets mostly get "fully observable" GT from simulation or VR. Real-recording GT for garments during manipulation is "very hard" to extract. A 2024 UPC dataset uses motion capture to track cloth deformation for sim-to-real. — [UPC IRI](https://www.iri.upc.edu/download/scidoc/2728), [CloSE arXiv 2504.05033](https://arxiv.org/pdf/2504.05033)
- No cloth dataset was found that uses X-ray CT, RFID or EM tracking for hidden-layer GT (search returned none). — [search summary; e.g. Flat'n'Fold](https://ar5iv.labs.arxiv.org/html/2409.18297)

### Inferences
Each modality is rated for (a) GT in a test rig and (b) an extra observation channel. My assessment:
- **Printed coded texture (VFX style).** (a) Yes, dense labelled GT on visible surfaces. (b) Yes, gives re-ID bits per point. This is the cheapest high-value step.
- **Mocap markers / retroreflective dots.** (a) Good for sparse GT. Markers under a fold are lost, but small EM (magnetic) trackers would not be (not researched). (b) No.
- **Embedded EM 6-DoF coils (e.g. surgical EM trackers), not researched here.** (a) Probably the most direct sparse GT for hidden points, since EM fields pass through fabric. Needs checking.
- **FBG / fibre-optic shape threads sewn into cloth.** (a) Gives a GT curve through hidden layers at sub-mm to mm accuracy (endovascular numbers). The fibre stiffens the cloth along its length. (b) Possible.
- **Capacitive electrodes in the fabric (Capafoldable).** (a) Coarse (about 1 cm), learned, needs training per pattern. (b) Fold/contact events and layer count. Self-capacitance between layers directly measures "layer i touches layer j", which is exactly the order and contact information a camera lacks.
- **Ultrasonic through-beam or capacitive pad under the table.** (a) and (b) give layer count at fixed points. Cheap.
- **mmWave.** (a) and (b) see bulk shape under a cover at about 1 cm depth resolution. Cannot separate touching layers.
- **THz.** (a) Lab-only layer separation in flat stacks. Shadowing artefacts. Expensive.
- **X-ray CT.** (a) Static GT of the full 3D fold geometry, but only for a frozen pose. Dense fabrics have low contrast unless radio-opaque thread is woven in. No cloth-manipulation precedent was found.
- **Transparent or translucent cloth with internal coded pattern, multi-camera.** (a) A plausible lab trick: hidden layers become partly visible. Not sourced.

### Gaps
- Not covered within budget: RFID threads (UHF RFID yarns), polarisation or structured light for layer edges, photometric stereo for fold edges, thermal transients (active thermography, where a heated top layer cools differently from a layered region), acoustic tapping, X-ray CT of fabric folds, EM 6-DoF trackers in cloth. These are named as candidates only; no sources or numbers were retrieved.
- No mmWave or THz study separating thin fabric layers in contact was found.
