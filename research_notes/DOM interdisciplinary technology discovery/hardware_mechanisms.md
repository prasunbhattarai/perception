# Hardware and mechanisms for handling fabric and limp materials (academia + industry), as technology for a complete DOM system

Researcher notes, 3 Dec 2026. Scope: grippers and end-effectors for fabric plies, commercial ply-handling hardware (garment, composites, shoes), garment-manufacturing automation, low-cost research platforms, compliant hands, and fixtures and machines that fold without perception.

Labels used for numbers: **PUBLISHED** (number appears in the cited source), **DERIVED** (my own calculation, shown), **NOT FOUND** (I looked and did not find it). Sources marked "(recalled, not re-opened this session)" are well-known papers whose identifiers I am confident of, but whose numbers I did not re-check in this session. Treat those numbers as lower confidence.

Main constraint from the brief: buried cloth motion is unobservable from a camera. So the question for every item below is whether it (a) removes the hidden state (only one ply is picked, cloth is held flat, fold geometry is set by a mechanism), (b) measures something the camera cannot see (layer count, contact, slip), or (c) only helps with something secondary.

---

## Q1. Grippers specialised for picking a single ply of fabric: principle, maturity, published specifications, evidence

### Takeaway
No single gripper principle reliably picks exactly one ply from every fabric. The literature's conclusion is "hybrid gripper plus closed-loop sensing". The useful point for this project is that several of these principles produce a ply/contact signal at almost no extra cost: suction differential pressure, electroadhesion capacitance, and tactile skins that count layers. Published numbers are sparse and come from mismatched test setups. Vendors almost never publish holding force for fabric.

### Cited Findings

**Field-level comparison (2024 systematic review, rigid/porous fabric parts)**
- The review gives a per-technology comparison. Vacuum: pressure changes can confirm a grip or detect a multi-ply pick, but porosity causes pressure loss and multi-layer pickup. Needle: strong grip; partial penetration depth can be tuned for ply separation; damages the surface. Electroadhesion: force decays with distance, which helps single-ply separation, but is sensitive to texture, humidity and dust. Freeze: grip in about 1 s (Günther et al.), no slip once frozen, needs a fairly flat surface, few commercial units. Bernoulli: contactless but "low reliability", no orientation control. Coanda: >99% single-layer separation (Wirth et al.) and up to 75% less compressed air (Fleischer et al.). Gecko: "very low force on fabrics" (Dadkhah et al.). Hybrid: 95% and 100% separation success over 10,000 cycles (Ku et al.). The review names **no** commercial products, holding forces in N, cycle times or costs. — [Heliyon 2024 systematic review, PMC11617252](https://pmc.ncbi.nlm.nih.gov/articles/PMC11617252/)
- A follow-up evaluation (IEEE Access 2025) covers gripper options for stiff, porous non-woven pads used in automotive acoustic parts. — [IEEE Access 2025, DOAJ record](https://doaj.org/article/87c57a8aef1a4145a8ef4110b4b383bd)
- An older survey found most flat-limp-material grippers use pinching or needle pins. It judged intrusion and adhesion methods gentler but in need of more sophisticated grasping to be reliable. — [IAARC survey](https://www.iaarc.org/publications/fulltext/A_gripper_for_handling_flat_non-rigid_materials.PDF)
- A 2024 study of a pneumatic finger gripper relates fabric bending stiffness and friction to pick-up, holding and ply separation (recorded as pass/fail), so performance on a new fabric can be predicted without testing the gripper on it. — [CDATP 2024](https://cdatp.journals.qucosa.de/cdatp/article/download/140/123/1267)

**Block 1: Needle (intrusive pin) grippers, e.g. Schmalz SNG family**
- *Principle:* Several needles at an angle (SNG-M: 30° plunge) are pushed into the fabric by compressed air and retracted by springs. The fixed insertion depth sets the holding force and how many plies are hooked. — [Schmalz SNG-M datasheet](https://pimmedia.schmalz.com/MAM_Library/Dokumente/Datenblatt_Produktfamilie/0_/038/03853/Datasheet_Needle%20Grippers%20SNG-M_en-EN.pdf); [Schmalz SNG-M media page](https://www.schmalz.com/en/solutions/media-center/schmalz-needle-gripper-sng-m-for-handling-composite-textiles-and-preforms)
- *Published specs (SNG-M 4 0.8, part no. 10.01.29.00001):* 4 needles, 0.8 mm needle diameter, operating pressure 4.0–6.0 bar, 5–60 °C, **weight 80 g**, needle stroke 3 mm (this datasheet variant), plunge angle 30°. Listed materials: "composite textiles, fleece, filters, woven fibreglass or carbon-fibre, woven aramide, foam". **Holding force: NOT FOUND** on the datasheet. **Price: NOT FOUND.** — PUBLISHED, [Schmalz SNG-M datasheet](https://pimmedia.schmalz.com/MAM_Library/Dokumente/Datenblatt_Produktfamilie/0_/038/03853/Datasheet_Needle%20Grippers%20SNG-M_en-EN.pdf)
- Schmalz states the SNG-M needle stroke is adjustable from 0 to 17 mm on some variants. There is also an SNG-BV (needle gripper combined with a floating suction cup) "for porous and non-rigid textiles". In the SNG-V datasheet table, the number 930 is a weight (930 g), not a force. — [Schmalz media page](https://www.schmalz.com/en/solutions/media-center/schmalz-needle-gripper-sng-m-for-handling-composite-textiles-and-preforms); [SNG-BV datasheet](https://pimmedia.schmalz.com/MAM_Library/Dokumente/Datenblatt_Produktfamilie/0_/050/05034/Datasheet_Needle%20Grippers%20SNG-BV_en-EN.pdf); [SNG-V datasheet](https://pimmedia.schmalz.com/MAM_Library/Dokumente/Datenblatt_Produktfamilie/0_/046/04673/Datasheet_Needle%20Grippers%20SNG-V_en-EN.pdf)
- *Maturity:* 2 to 3. Industrial standard in composites and technical textiles; not used in cloth/garment DOM research.
- *DOM problem:* picking a single ply off a stack by setting penetration depth; secure grasp with no slip.
- *Evidence against:* surface damage, especially on release (review). Selectivity depends on knowing the ply thickness, which garments vary. Not usable on finished garments where holes are unacceptable. — [PMC11617252](https://pmc.ncbi.nlm.nih.gov/articles/PMC11617252/)
- *Information provided:* none built in. Penetration is set open-loop.

**Block 2: Electroadhesion (EA): Grabit (commercial) and EPFL electroadhesive fingers (research)**
- *Principle:* Interdigitated electrodes at high voltage induce polarisation charges in the material. The force falls steeply with gap, which favours the top ply.
- *Grabit P-Series:* panel grippers for fabric, apparel, composite fibre and pre-preg, in five sizes. Grabit cites a 1–10 W energy range. **Datasheet with force, ply limits or price: NOT FOUND.** — PUBLISHED (marketing), [New Equipment Digest](https://www.newequipment.com/product-directory/automation/robots/grippers/product/55096876/3151-electroadhesion-based-robotic-grippers); [MHL News](https://www.mhlnews.com/new-products/robotic-grippers-new-products)
- *Grabit Stackit (Nike shoe uppers):* stacks up to 40 pieces of an upper in **50–75 s**, compared with **10–20 min** by hand. Reported output 300–600 pairs per 8 h shift with one operator. Robots "reportedly" cost **$100,000 each**, plus a software fee and periodic replacement of the EA pads. The 0.48 s figure is a SCARA test cycle with a 2 kg load, not the stacking task. Gripper inertia and settling time first prevented the target cycle times, so a special transmission was built. — PUBLISHED (trade press, 2017–2020), [Assembly Magazine](https://www.assemblymag.com/articles/94482-nike-firmly-holds-onto-innovative-robot-gripper-technology); [The Robot Report](https://www.therobotreport.com/grabit-robots-make-nikes-faster-humans/); [Automate case study](https://www.automate.org/robotics/case-studies/grasping-static-electricity-for-revolutionary-robotics-nike-backed-start-up-automates-the-impossible); [Fortune 2017](https://fortune.com/2017/08/30/robots-static-electricity-nike-sneakers/)
- Grabit had raised $25M by 2017, with Nike as investor and early customer. **Current (2025–2026) status: NOT FOUND.** — [TechCrunch 2017](https://techcrunch.com/2017/05/31/nike-backed-grabit-has-quietly-raised-25-million-for-robots-that-handle-what-others-cant-grasp/)
- *EPFL electroadhesive fingers (Digumarti, Cacucciolo, Shea, IROS 2021):* a **2 cm²** fingertip EA skin lifts the top fabric sheet, then a pinch grasp holds it. Demonstrated on commercial fabrics of different material, shape, size and texture, including non-flat fabric, and on fabrics "100s of times larger than the electroadhesive skin". Voltage, force, success rate and cycle time were **NOT FOUND** on the record page (they are in the PDF, which I did not open). — [EPFL Infoscience 292934](https://infoscience.epfl.ch/record/292934), DOI 10.1109/IROS51168.2021.9636095
- *Humidity:* He et al. reported >80% pick success "under specific humidity". The review flags humidity, dust and thick or heavy fabric as weaknesses. — [PMC11617252](https://pmc.ncbi.nlm.nih.gov/articles/PMC11617252/)
- *Free sensing (self-sensing capacitance):* measuring the electrode capacitance while the high voltage is on separates three states: far from the object, in contact with no voltage, and fully adhered. The circuit is low-cost and analog, and has been validated in closed-loop pick-and-place (Sîrbu et al., Actuators 2022). Thin-film EA grippers use the same capacitance change to confirm a grip and to **detect drops during transport** (D'Avella et al.). A Bristol EA/dielectric-elastomer gripper classifies the contacted **material** from on-line capacitance. Limitation: parasitic capacitance is a large error source when the gripper capacitance is small. — [Actuators 2022, 11(10):283](https://mdpi.com/2076-0825/11/10/283); [Bristol 2018](https://research-information.bris.ac.uk/ws/files/165660816/1_s2.0_S0264127518305574_main.pdf); [Bristol magnetic/EA self-sensing](https://research-information.bris.ac.uk/en/publications/magnetic-augmented-self-sensing-flexible-electroadhesive-grippers/)
- *Maturity:* 1 (EPFL fabric fingers, Grabit uppers) to 2.

**Block 3: Freeze (cryo) grippers**
- *Principle:* a small, precisely dosed spray of water is frozen between the gripper face and the textile. This puts no mechanical tension into the fabric. Target uses: garments, home textiles, stockings, large curved textile sheets. — [industrial-production.de "Gefriergreifer"](https://www.industrial-production.de/handhabungstechnik/know-how---gefriergreifer---mit-igelwalze-und-eiskristall.htm)
- Fraunhofer IPK: Stephan & Seliger 1999, "Handling with ice – the cryo-gripper, a new approach", *Assembly Automation*. Patents include DE3212741 (Festfriergreifer), US5452932 (freeze hold with thaw release) and US4968018 (ice layer on blanks). — [Fraunhofer Publica](https://publica.fraunhofer.de/entities/publication/3a67ec23-1c4d-4052-a02c-19b1ccf29b72); [DE3212741A1](https://patents.google.com/patent/DE3212741A1/enExample); [US5452932](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/5452932)
- Food-sheet analogue (FRPERC Grimsby): the water spray was "vital" for reliable grasping, and breaking the ice bond mechanically often damaged the product. — [FRPERC freeze grippers](https://grimsby.ac.uk/documents/frperc/projects/freeze_grippers.pdf)
- A 1-layer singulation chapter notes that pinch and freeze grippers can singulate single plies but may change the gripped ply or the stack below. — [Springer 2022 chapter abstract via search](https://link.springer.com/chapter/10.1007/978-3-031-10071-0_27) (full text paywalled, not read)
- *Specs:* grip within about 1 s (prototype, Günther et al., via review). Power, cost and mass: **NOT FOUND**. Wetting the garment makes this impractical for finished-garment DOM. *Maturity:* 3.

**Block 4: Bernoulli / Coanda / air-flow grippers**
- Patents describe end-effectors for dry carbon-fibre plies: a suction cup plus several Bernoulli cups that "float" and pivot so the ply can slip and conform to a curved mandrel without wrinkling. Release is by cutting the air. — [US10099385](https://patents.google.com/patent/US10099385); [US10369706](https://patents.google.com/patent/US10369706); [US10843449](https://patents.justia.com/patent/10843449)
- An aerogripper patent first clamps the stack mechanically, generates aerodynamic lift on the top ply with air flowing round a curved body, and uses an **optical sensor to detect the ply edge** covering a window. — [US12434930 aerogripper](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12434930)
- Review figures: Bernoulli "low reliability", five cups at 0.3 MPa gave least deformation (Zhang et al.). Coanda: >99% single-layer separation (Wirth et al.). — [PMC11617252](https://pmc.ncbi.nlm.nih.gov/articles/PMC11617252/)
- *Maturity:* 2 to 3 (composites). Holding force, cost and cycle time for a named product: **NOT FOUND**.

**Block 5: Vacuum on porous fabric, with pressure sensing**
- Porosity keeps lower plies within reach of the suction, which makes stack singulation hard. A 2022 approach used low-pressure suction grippers with **differential pressure sensors** feeding back to control singulation. An earlier study concluded a vacuum gripper "is not suitable for taking one layer of fabric from a bundle". Another work separated single woven carbon-fibre plies by monitoring **electrical contact resistance** at the suction cup. — [Springer 2022 chapter (summary via search)](https://link.springer.com/chapter/10.1007/978-3-031-10071-0_27)
- A universal fabric gripper combining vacuum, intrusion and pinch found vacuum highly reliable for impermeable materials. — [IJCST 2020](https://www.emeraldinsight.com/insight/content/doi/10.1108/IJCST-11-2019-0180/full/html)
- *Free sensing:* vacuum pressure and flow give grip confirmation and multi-ply detection (review). Success-rate numbers for the pressure-based singulation: **NOT FOUND** (paywalled).

**Block 6: Gecko / dry adhesive**
- The review reports very low force on fabrics compared with other materials (Dadkhah et al.), no normal force on its own, and degradation from debris. — [PMC11617252](https://pmc.ncbi.nlm.nih.gov/articles/PMC11617252/)
- Commercial gecko grippers are aimed at smooth surfaces, collect dirt quickly, and have fragile microstructures. — [IEEE Spectrum (Flexiv gecko)](https://spectrum.ieee.org/flexiv-gecko-gripper)
- *Verdict:* poor fit for cloth. Maturity for DOM: 5.

**Block 7: Roller / rolling-finger / dropping-roller pickers**
- *Industrial:* the dropping-roller ("Morton" picker) is widely used in industry to pick fabric pieces but "has not been used extensively in robotic applications with large movements". — [US11331812](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11331812)
- Older patents describe wheel grippers that nip the top ply of a stack. — [US4526363](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/4526363)
- *Research:* an active rolling fingertip rolls cloth up from the table into a wrinkle that can then be pinched; tested on 6 cloth-like materials. — [IEEE 10260468](https://ieeexplore.ieee.org/abstract/document/10260468)
- Unde, Colan & Hasegawa (RA-L 2024), "passively adaptable roller gripper for separating stacked fabric": seen only as a citation; details **NOT FOUND**. A 2026 dented-roller fingertip notes that earlier roller designs often work only on very thin, porous fabric. — [arXiv 2603.10890](https://arxiv.org/html/2603.10890v1)
- *RoTipBot (2024):* rotatable vision-based tactile fingertips (OV5640 camera inside a 28 mm radius shell, Dynamixel XM430) on a Robotiq 2F-85 and UR5e. Claimed "up to three times faster than state-of-the-art". Two-finger contact success: 1.0 with vision+force+tactile against 0.30 with vision alone (20 trials). Plane-estimation error: 1.51° tactile, 7.82° vision. It grasps and counts thin sheets. Fabric results were in a part of the page I did not read. **Cost: NOT FOUND** ("affordable"). — [arXiv 2406.09332](https://arxiv.org/html/2406.09332v1)
- *Maturity:* 1 (research) and 3 (industrial Morton picker).

**Block 8: Pinch-and-slide / tactile-reactive grippers**
- *MIT GelSight cable following (She et al., RSS 2020 / IJRR 2021):* the controller runs at **60 Hz**. A PD + leaky-integrator loop regulates grip force, and an LQR on a learned linear sliding model keeps the cable centred. Followed 1 m of cable in 2–3 regrasps. — PUBLISHED, [arXiv 1910.02860](https://arxiv.org/abs/1910.02860); [project page](https://gelsight.csail.mit.edu/cable/)
- *Extension to cloth edges (Sunil, MIT MS thesis 2021):* a GP dynamics model with time-varying LQR performed similarly to the linear LQR for following both cables and fabric edges. — [MIT DSpace 1721.1/139946](https://dspace.mit.edu/handle/1721.1/139946)
- *Maturity:* 1.
- *Information provided:* in-grip pose of the edge, sliding friction, slip. The sensing is local to the fingers.

**Block 9: Tactile layer counting at the grasp (ReSkin, CMU, IROS 2022)**
- Setup: Franka arm, mini-Delta gripper, one ReSkin (5-magnetometer array, up to **400 Hz**) on the lower fingertip. kNN classifier on 15-D readings: balanced accuracy **0.84 ± 0.06**. Per class: 0 layers 1.000, 1 layer 0.999, 2 layers 0.866, **3 layers 0.478**. — PUBLISHED, [arXiv 2207.11196](https://arxiv.org/html/2207.11196)
- Closed-loop "Feedback-Tactile" grasping, 1 layer, out of 10 trials: 10/10 on the training towel, 8/10 and 7/10 on unseen cloths. Image feedback scored 8, 3 and 2. Open loop scored 6. Two layers: 7/10, 4/10 and 1/10. Image feedback did better on the training cloth (9/10) but scored 0/10 on unseen cloths. Mean attempts 2.3–6.4. Sensor cost: **NOT FOUND**. Code: [github.com/DanielTakeshi/cloth_reskin](https://github.com/DanielTakeshi/cloth_reskin). — [arXiv 2207.11196](https://arxiv.org/html/2207.11196)

**Block 10: Multi-finger / bimanual gripper add-ons for cloth**
- G.O.G (Gripper-On-Gripper) lets a single arm do "bimanual" cloth manipulation. — [arXiv 2401.10702](https://arxiv.org/pdf/2401.10702)
- A 2026 active-surface reconfigurable gripper targets robust grasping and sequential manipulation of thin objects. — [arXiv 2608.26883](https://arxiv.org/pdf/2608.26883)

### Inferences
- Single-ply selectivity is the most direct hardware answer to the counted failure mode "multi-layer grasp" (about 39% of categorised failures in the towel study cited in the brief). The strongest options for this are EA fingertips (force decays with gap) and depth-limited needles. Both are mature in industry for **flat cut plies on a stack**, not for crumpled garments. The EPFL work is the only cited demonstration on non-flat fabric.
- "Free" sensors ranked by how directly they measure what the brief says is unobservable:
  - Tactile layer count: measures layer count at the grasp. ReSkin gives about 1.0 for 0 or 1 layer but 0.48 for 3 layers, so reliability falls exactly where folded garments stack.
  - EA capacitance: contact, adhesion and drop, and probably material.
  - Suction ΔP: multi-ply pick and grip confirmation.
  - Motor current: no fabric-specific source found.
  None of these reveals the position of buried cloth away from the gripper. They change "which layer did I grab" from a hidden variable into a measured one, which also directly helps the 26–85% layer-order ambiguity at the grasped point.
- For the SDK, these signals can be modelled as cheap, discrete observation channels for the filter ("n layers at gripper i at time t"). Sensor simulation is straightforward, so they can be added to the measurement model before any hardware is bought.
- Gecko and freeze grippers do not transfer to garment DOM: gecko force on fabric is too low, and freezing requires wetting the garment.

### Gaps
- Holding force in N on fabric: not published for Schmalz SNG, Grabit P-Series, OnRobot, Zimmer or SoftRobotics in what I could open. No vendor datasheet with ply-selectivity success rates was found.
- Prices: none found for Schmalz needle grippers, Grabit grippers (only the reported $100k per Stackit robot), OnRobot or Zimmer. I did not obtain Zimmer, OnRobot and SoftRobotics (mGrip) fabric-specific pages or specs, so I have no cited textile data for them.
- EPFL EA finger voltage, force and success numbers are in the PDF (not opened). Differential-pressure singulation success rates are paywalled.
- No source quantifies motor current as a cloth contact or layer sensor.

---

## Q2. Industrial ply handling and garment-manufacturing automation (composites, shoes, garments): what works and what failed

### Takeaway
Industry handles limp material by making it a known, flat, rigid-like object: cut plies on a flat stack, temporary stiffening (Sewbo PVA), resin tack, or floating Bernoulli/suction arrays that conform to a known mandrel. Perception is used mainly for edge or registration checks. This is evidence that removing hidden state through process design beats estimating it. The costs are an added process step, and business viability is mixed.

### Cited Findings

**Block 11: Sewbo temporary stiffening (water-soluble polymer)**
- PVA (polyvinyl alcohol) stiffens the fabric so a stock UR5 robot handles it like a sheet. An ultrasonic welder tacks the panels in place of pins. The stiffener is rinsed out in hot water and can be recovered for reuse. Material cost is "less than 10 cents" per shirt (founder estimate). Unsuitable for leather and waterproof materials. Worked on cotton/poly, denim, lace and some upholstery fabrics. — PUBLISHED (2016 press), [CNN Money 2016](https://money.cnn.com/2016/10/11/technology/robots-garment-manufacturing-sewbo/index.html); [TechXplore 2016](https://techxplore.com/news/2016-09-sewbo-robot-t-shirt-stiffened-fabric.amp); [Wikipedia: Sewbo](https://en.wikipedia.org/wiki/Sewbo)
- Siemens and partners (arXiv 2503.00249, Feb 2025): a water-soluble "posing agent" lets "existing sheet-handling technologies" be used, so fabric properties need not be modelled. The system integrates with conventional sewing machines and a real-time sewing algorithm, validated on a cobot. — [arXiv 2503.00249](https://arxiv.org/html/2503.00249v1)
- Follow-on work from the same group: stiffening plus suction makes manipulation feasible, but deployment shows sensitivity to environmental conditions. An ARM Institute project reports reliable handling and seam sewing for military trousers, and claims >50% of jeans assembly operations are addressable. — [arXiv 2606.16078](https://arxiv.org/pdf/2606.16078); [ARM Institute project](https://arminstitute.org/news/project-robotic-sewing/)
- Negative evidence: the CEO of Bluewater Defense, a participant, was skeptical of the stiffening approach because it adds a process and cost. — [ASME](https://asme.org/Topics-Resources/Content/AI-and-Thermoplastics-Helps-Robot-Sew)
- *Maturity:* 3 to 4. *DOM relevance:* this is the purest example of "make the hidden state disappear". Stiffened fabric holds a rigid shape, so the camera's pose estimate is the full state.

**Block 12: SoftWear Automation (Sewbot)**
- Closed a $20M Series B1 led by BESTSELLER (Invest FWD) in 2025, more than $44M raised as of Aug 2025. Earlier it kept a low profile; around 2021 its website said it was not taking further Sewbot orders until July 2022. — [Textile World, Aug 2025](https://www.textileworld.com/textile-world/knitting-apparel/2025/08/softwear-automation-closes-funding-round/); [Innovation in Textiles](https://www.innovationintextiles.com/the-return-of-the-sewbot)
- No reports of closure or layoffs found. Technical specs (fabric throughput, vision rate) were **NOT FOUND** in this session.

**Block 13: Composites dry-fibre and prepreg ply pick-and-place and draping**
- DLR: a passively adjustable end-effector made of pneumatic elements handles dry carbon textiles and drapes them into double-curved moulds. Four pick-up strategies were compared for large dry carbon cut pieces handled by cooperating robots (rear pressure bulkhead). A fixing end-effector sprays thin RTM6 resin to tack fabric before placement. — [DLR thesis 2018](https://elib.dlr.de/124644/1/2018_Robin_Leblebici.pdf); [CEAS 2017](https://www.fzt.haw-hamburg.de/pers/Scholz/ewade/2017/CEAS2017/178-final.pdf); [DLR RTM6 fixation](https://elib.dlr.de/131467/1/Automated%20fixation%20of%20dry%20carbon%20fibre%20fabrics%20with%20RTM6%20for%20autonomous%20draping%20and%20sensor-aided%20preforming.pdf)
- Robotic prepreg draping system design (Robotica 2020). — [Cambridge Robotica 2020](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/4CF8508CBFEA5A5FE799990555CC0FAD/S0263574720000193a.pdf/div-class-title-design-of-automated-robotic-system-for-draping-prepreg-composite-fabrics-div.pdf)
- Bernoulli + suction end-effectors (Block 4 patents) let plies slip so they conform without wrinkling.
- Cevotec and Airbus-specific specs: **NOT FOUND** in this session.
- *Maturity:* 3. *DOM relevance:* the ply shape is known (CAD cut piece) and the target is a known mould, so the state is fully specified by design.

**Block 14: ABB OmniVance sewing cell** — ABB markets an application cell for "automation of non-rigid textile handling and sewing". Specs **NOT FOUND** (page not opened). — [ABB OmniVance sewing cell](https://www.abb.com/global/en/areas/robotics/solutions/application-cells/omnivance-sewing-cell)

**Siemens/Jeanologia:** I found no source tying Jeanologia (a laser/ozone denim finishing company) to fabric-handling robots. The Siemens fabric-handling work is the Sewbo-based work above.

### Inferences
- Every industrially successful ply handler keeps the material in a known 2-D configuration (stack, cut-piece CAD, mould) and uses grippers whose selectivity is physics-based (EA decay, needle depth). None of them estimates hidden 3-D cloth state. For the SDK this supports a "process-design" layer: preset scenarios in which the fixture or stiffening makes the state trivially observable, and the estimator is used only in the residual unstructured cases.
- Temporary stiffening is the most radical hidden-state eliminator. It is irrelevant for laundry or finished garments, but relevant if the SDK targets garment manufacturing.

### Gaps
- No published cycle times or success rates for Sewbo/Siemens handling (arXiv full results not read). No Cevotec, Airbus, Profactor or Fraunhofer IFAM product specs. No SoftWear Sewbot throughput.

---

## Q3. Industrial folding machines, fixtures and environment design that fold without perception, and failed consumer folding products

### Takeaway
Industrial folders never estimate cloth state. They force the cloth into a known geometry (spread flat on a conveyor, fed by its leading edge) and use only 1-bit sensors, photocells, to time air blasts, blades and conveyor nips. If an item is misaligned, they skip the fold and reject it. Consumer folding robots that tried to handle unstructured garments (Laundroid, FoldiMate) went bankrupt or closed. The 2025–2026 learned folders (Dyna, Weave) are slow and narrow in task.

### Cited Findings

**Block 15: Industrial flatwork and towel folders (Jensen, Kannegiesser; patents)**
- Mechanism: when a towel interrupts a photocell beam, a clutch and brake briefly stop the overhead conveyor. Lateral folds are made by letting the leading edge drape over a roller, then blowing it with a high-velocity air jet into a nip between two conveyors, which creases it. Opposed air bars fire in sequence for a French fold. Photocells drive solenoid air valves. **A misaligned towel is sensed and the fold is skipped; the towel drops into a reject basket.** A shower-curtain folder adds a pneumatic vertical blade. — [US4479640](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/4479640); [US5556360](https://patents.google.com/patent/US5556360); [US5435802](https://patents.google.com/patent/US5435802); [US2709080](https://patents.google.com/patent/US2709080); [US4264066](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/4264066); [US4464159](https://patents.google.com/patent/US4464159)
- Jensen THOR Towel (manual single-towel feeder): **1200–1500 pieces/h**, depending on the operator, presented as about 50% more productive than fully manual feeding. Jensen Evolution Spider (fully automatic separating feeder): **up to 600 towels/h**. — PUBLISHED, [Jensen THOR Towel](https://www.jensen-group.com/products/flatwork-finishing-technology/handling-and-sorting/thor-towel); [Jensen Evolution Spider](https://jensen-group.com/products/product-detail/evolution-spider.html)
- Kannegiesser TFM Micron towel folder exists; throughput **NOT FOUND**. — [Kannegiesser TFM Micron](https://www.kannegiesser.com/es/en/products/detail/tfm-micron.html)
- *Maturity:* 3 (laundry industry, decades old).
- *DOM lesson:* fold geometry is deterministic because the cloth is flat, under tension and registered to the leading edge. Hidden layers exist but their positions are fixed by the mechanism (DERIVED: after a conveyor fold the hidden layer sits exactly under the visible one, offset by the fold-line location set by the timing).

**Block 16: Separation (singulation) is still the human/robot bottleneck**
- The fully automatic Spider feeder reaches up to 600/h, against 1200–1500/h for a human-assisted feeder (DERIVED: the automatic rate is about 40–50% of the assisted rate). This suggests that picking one item out of a tangled pile is still slower than the folding itself. — [Jensen pages above](https://jensen-group.com/products/product-detail/evolution-spider.html)

**Block 17: Failed consumer folding products (negative evidence)**
- Seven Dreamers (Laundroid) filed for bankruptcy on 23 Apr 2019 after repeated development delays. Hands-on reports said the product struggled with basic tasks. Reported debt figures conflict ($20M to 200 creditors against ¥2.2B, both attributed to Teikoku Databank). — [TechCrunch 2019](https://techcrunch.com/2019/04/23/the-company-behind-laundroid-files-for-bankruptcy/); [Japan Times 2019](https://www.japantimes.co.jp/news/2019/04/24/business/corporate-business/tokyo-based-developer-laundry-folding-robot-files-bankruptcy); [The Robot Report](https://www.therobotreport.com/consumer-robots-still-struggle-as-laundroid-maker-seven-dreamers-files-for-bankruptcy/); [IEEE Spectrum](https://spectrum.ieee.org/is-there-a-future-for-laundry-folding-robots)
- FoldiMate (targeted <$1000; the user hand-fed each garment into clips, so the human did the singulation and canonicalisation) ceased operations in 2021 and could not overcome manufacturing hurdles. Deposits were refunded. The foldimate.com domain is reportedly now owned by Miele. — [Wikipedia: FoldiMate](https://en.wikipedia.org/wiki/FoldiMate); [Dealroom](https://app.dealroom.co/companies/foldimate); [The Star 2019](https://www.thestar.com.my/tech/tech-news/2019/05/04/the-japanese-laundry-folding-robot-is-dead---but-the-dream-lives-on). (The hand-feeding detail is recalled from 2019 CES coverage and was not re-verified this session.)

**Block 18: 2025–2026 learned folding deployments**
- Dyna Robotics: $120M Series A (Sept 2025). Claims deployments in hotels, laundromats and restaurants, running up to 16 h/day. A heise.de report describes the folding as slow. Trade coverage: "800 napkins in 24 hours" (DERIVED: about 33 napkins/h, roughly 2% of the THOR-assisted human feeder rate of 1200–1500/h). — [Automate.org on Dyna](https://www.automate.org/ai/industry-insights/the-models-the-thing-dynas-ai-first-approach-to-building-humanoids/aph); [heise](https://heise.de/-11133562); [The European](https://the-european.eu/story-45176/robot-folds-800-napkins-in-24-hours-as-dyna-robotics-launches-first-commercial-ready-embodied-ai.html)
- Weave Robotics: home robot at $8,000 up front or $450/month, Bay Area customers; laundromat partnership with Tumble. — [Automate.org on Weave](https://www.automate.org/vision/industry-insights/in-the-fold-weave-takes-first-steps-into-the-home-with-laundry-folding-robot/aph)
- Independent verification of hotel deployments: **NOT FOUND**.

**Block 19: Research fixtures and actions that make cloth visible** (recalled, not re-opened this session)
- FlingBot (Ha & Song, CoRL 2021, arXiv 2105.03655): dynamic flinging with two UR5 arms to flatten cloth quickly. Cloth Funnels (Canberk et al., arXiv 2210.09347): canonicalised alignment. SpeedFolding (Avigal et al., IROS 2022, arXiv 2208.10552): bimanual fling-to-fold on ABB YuMi. Numbers not re-verified, so I do not quote them.

### Inferences
- The industrial principle "spread, then fold by mechanism, with photocell timing and a reject path" maps onto the brief's finding that working folding robots avoid hidden state. A complete DOM system should copy three parts of it: (1) a canonicalisation station (flat table or conveyor, possibly a suction table) as the default first step; (2) folds made against a fixture edge or folding board, so the fold line is set by geometry rather than estimated; (3) a cheap reject/retry gate (a 1-bit sensor) in place of estimating the state of a failed fold.
- Suction tables and hanging rails: no product page or spec was found in this session. Suction tables are standard in cutting rooms, but I have no cited spec.
- The economic evidence (failed Laundroid and FoldiMate; slow Dyna throughput compared with human-fed industrial folders) suggests that fixture plus mechanism beats general perception on cost per item, wherever the item stream can be structured.

### Gaps
- No published reliability or reject rates for industrial folders. Throughput of Kannegiesser folders not found. No folding-board or suction-table product specs. Cost of Jensen machines not found.

---

## Q4. Dual-arm and low-cost research platforms and hands for cloth (ALOHA, Mobile ALOHA, UMI, GELLO, Franka, xArm, Unitree): cost, lead time, sensing

### Takeaway
A useful bimanual cloth platform costs from about $250 (one GELLO leader arm) through about $32k (Mobile ALOHA) to $13.5k–$55k (Unitree G1 variants). The best-sourced number is Mobile ALOHA's $32k. Platform choice does not address buried-cloth observability. What matters is which fingertips (tactile, EA, roller) can be fitted. Joint current on low-cost Dynamixel-based arms is a possible free contact signal, but I found no cloth-specific source.

### Cited Findings
- Mobile ALOHA: $32k including onboard power and compute (four arms, mobile base, batteries, cameras, GPU). Hardware, software and data are open-sourced. One article claims $7,000, which conflicts with the paper; treat it as unreliable. — [Mobile ALOHA paper arXiv 2401.02117](https://arxiv.org/pdf/2401.02117.pdf); [comparison table, arXiv 2603.09051](https://arxiv.org/html/2603.09051)
- Vendor breakdown (secondary): AgileX Tracer base about $8,500, ViperX 300 arms about $7,000 each, plus $9k–22.5k hidden first-year costs. This is a vendor estimate. — [roboticscenter.ai](https://www.roboticscenter.ai/blog/mobile-aloha-cost)
- GELLO: about $250 per 6-DoF + gripper leader arm. UMI: about $200 handheld gripper. Both figures come from a secondary notes page, not the primary BOMs. Primary papers (recalled, not re-opened): GELLO arXiv 2309.13037 (claims under $300); UMI arXiv 2402.10329. — [jeffliulab hardware notes](https://jeffliulab.github.io/ai-notes/en/Embodied_Intelligence/07_Hardware/%E5%BC%80%E6%BA%90%E7%A1%AC%E4%BB%B6/)
- AhaRobot: low-cost open-source bimanual mobile manipulator. — [arXiv 2503.10070](https://arxiv.org/html/2503.10070v1)
- Unitree G1: Unitree's mobile page lists a base price of US$16K excluding tax and shipping. One roundup gives $13,500 official direct and $43.5k EDU Standard, with $54.9k for EDU Pro A including Dex3-1 hands. Sources conflict. — [Unitree G1 page](https://www.unitree.com/mobile/g1); [roboticscenter price list 2026](https://www.roboticscenter.ai/blog/unitree-price-list-2026)
- Franka FR3, xArm, ALOHA 2 prices: **NOT FOUND** in this session.

### Inferences
- With no robot today, the cheapest path to a real "action + touch" testbed is a GELLO/ALOHA-class Dynamixel bimanual rig with a ReSkin or EA fingertip (Q1 blocks 2 and 9). Lead time and exact cost would need quotes. The total is ASSUMED to be in the low tens of thousands of USD, based on the published Mobile ALOHA $32k as an upper reference for a mobile version.
- Humanoids add no cloth-specific capability over fixed bimanual arms for the bottleneck in the brief.

### Gaps
- Primary BOMs for GELLO and UMI not opened. Franka, xArm and ALOHA 2 prices not found. Lead times not found for any platform.
- Variable-stiffness and compliant hands for cloth: I found no cloth-specific source with specs in this session. Only the general "mini-Delta compliant gripper" in the ReSkin paper (compliance unused) and the passively adaptable roller gripper citation.

---

## Q5. Synthesis: which hardware removes or simplifies hidden-state estimation, and which gives free sensing

### Takeaway
Hardware attacks the project's real bottleneck (unobservable buried cloth) only indirectly. It either prevents unknown layering (single-ply selectivity, flat fixtures, mechanism-determined folds, stiffening), or measures the layer state **at the gripper** (tactile, EA capacitance, suction ΔP). Nothing found senses buried cloth away from contact points. So the highest-leverage system design is to constrain the process so that the hidden geometry is set by the mechanism, and to treat gripper-local sensors as discrete observations that resolve layer count and order at grasp points.

### Cited Findings
- Hidden-state eliminators, ranked by evidence:
  1. Industrial spread-and-fold folders: deterministic fold geometry, 1-bit photocells, fold skipped on misalignment. — [US5435802](https://patents.google.com/patent/US5435802); [US4479640](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/4479640)
  2. Temporary stiffening (PVA): fabric behaves as a sheet. — [arXiv 2503.00249](https://arxiv.org/html/2503.00249v1)
  3. Single-ply selective grippers: EA (force decays with gap), needles at tuned depth, Coanda (>99% single-layer separation, Wirth et al.). — [PMC11617252](https://pmc.ncbi.nlm.nih.gov/articles/PMC11617252/)
  4. Conforming end-effectors on a known mould (Bernoulli/suction arrays). — [US10843449](https://patents.justia.com/patent/10843449)
- Free or near-free sensors:
  - ReSkin layer count (400 Hz; 0.999 accuracy for 1 layer, 0.866 for 2, 0.478 for 3). — [arXiv 2207.11196](https://arxiv.org/html/2207.11196)
  - EA capacitance: contact, adhesion state, drop, material class. — [Actuators 2022](https://mdpi.com/2076-0825/11/10/283); [Bristol 2018](https://research-information.bris.ac.uk/ws/files/165660816/1_s2.0_S0264127518305574_main.pdf)
  - Suction differential pressure: grip and multi-ply detection. — [PMC11617252](https://pmc.ncbi.nlm.nih.gov/articles/PMC11617252/); [Springer 2022](https://link.springer.com/chapter/10.1007/978-3-031-10071-0_27)
  - Electrical contact resistance at the suction cup, for carbon plies. — [Springer 2022](https://link.springer.com/chapter/10.1007/978-3-031-10071-0_27)
  - GelSight in-grip edge pose and slip at 60 Hz. — [arXiv 1910.02860](https://arxiv.org/abs/1910.02860)
  - Photocell edge registration. — [US4464159](https://patents.google.com/patent/US4464159)

### Inferences
- **Fit with measured facts.** The brief's 98%-unobservable result concerns buried cloth away from contact. None of these technologies changes it directly. They act on three related facts:
  - Multi-layer grasp failures (about 39% of failures in one study): fixed by selectivity plus layer counting.
  - Layer-order ambiguity (26–85%): resolved at grasp points by a layer-count observation.
  - Grasp failures dominating failure counts: detected by EA capacitance or suction ΔP drop detection, which allows a retry.
- **Indirect effect on hidden error:** if the gripper picks exactly one known layer and places it against a fixture edge, the carried buried cloth is rigidly attached to a known grasp and fold line. That should shrink the in-plane drift that the brief calls the "random-type scatter (~14% of carry distance)". This is an untested hypothesis. It could be tested in simulation by constraining the fold line and comparing hidden error.
- **Software action available now (no hardware):** add simulated observation channels to the filter for (a) layer count at each gripper, with a confusion matrix taken from the ReSkin table, and (b) a binary grasp-success/drop signal. Then measure the effect on VR-mid. This puts a number on the value of the hardware before anything is bought.
- **Not worth pursuing for this project:** gecko adhesives (very low force on fabric), freeze grippers (wet the garment), Bernoulli alone (low reliability).

### Gaps
- No study found that measures the effect of single-ply grippers or fixture folding on downstream 3-D state-estimation error. That is an open measurement, and the project could make it in simulation.
- No published cost or lead time for EA fingertips or ReSkin at hobby scale in what I opened. The ReSkin paper gives no cost.
- Motor-current contact sensing on cloth: no source found.
