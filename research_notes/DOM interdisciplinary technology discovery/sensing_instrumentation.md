# Sensing and instrumentation beyond RGB-D for a complete DOM system (3 Dec 2026)

Scope: sensors that could reveal physical information about cloth that an RGB-D camera cannot, especially information
through occlusion (buried-layer position, layer count, material). Written for the report writer; every number is marked
PUBLISHED (with source), DERIVED (calculation shown) or ASSUMED. Where a spec was searched for and not found, it is
listed under Gaps rather than guessed.

Method note (honesty): about 30 searches and fetches were made. Many vendor datasheets (GelSight Mini resolution,
Contactile PapillArray ranges, Polhemus Viper accuracy, all prices for EM trackers, IR/thermal camera prices, AnySkin
sampling rate) were not reachable in that budget. Some figures come from search-engine summaries of the cited page
rather than a full read of the page; those are flagged "(search summary)". The ClothPose paper PDF returned HTTP 403,
so its magnetic-tracker figure is taken from a search summary only.

Project facts these notes are judged against (from 00_brief.md): buried-cloth motion is essentially unobservable from
a camera (98% of hidden directions get <1% of a direct observation's information); hidden error is random scatter of
~14% of carried distance; layer order is ambiguous from a top view in 26-85% of multi-fold states; real trackers
re-identify only 35-44% of points that moved while hidden; touch counts layers at the gripper but not away from it.
So the decisive question for each sensor is: **does it give a direct measurement of where a buried cloth point is,
or of how many/which layers are stacked where, at an accuracy better than the current hidden error?**

---

## Q1. Which technologies can directly observe the 3-D position of BURIED cloth points, and how accurately?

### Takeaway
Only technologies that put something INTO the cloth (a wired electromagnetic coil, an IMU node, a UWB/RFID tag, a
conductive-yarn sensing network, an optical fibre) give a direct position or shape measurement of buried cloth. Of
these, electromagnetic (EM) trackers of the NDI Aurora / Polhemus class are the only ones with published mm-level
position accuracy through non-metallic material (Aurora V3: 0.70 mm RMS, up to 32 five-degree-of-freedom coils at
40 Hz), so they are the strongest candidate for a "test-kit garment" ground-truth and measurement mode. RF tags
(UWB, UHF RFID) are cm-to-dm class (UWB <10 cm ranging; 3-D RFID phase methods <30 cm mean in one study), which is
coarser than most of the hidden-point error the filter already has, so they do not attack the bottleneck. No
non-contact, unmodified-garment technology (mmWave, THz, X-ray, ultrasound) was found that resolves individual
fabric plies and localises points in them in a robot cell.

### Cited Findings

#### Block 1 — Electromagnetic tracking (NDI Aurora; Polhemus Viper) with coils sewn into cloth
- **Name / source:** NDI Aurora (V3) — [NDI product page](https://www.ndigital.com/?p=180), [Aurora small sensor](https://ndigital.com/aurora-small-sensor); Polhemus Viper — [Polhemus Viper page](https://www.polhemus.com/viper), [Polhemus release](https://polhemus.com/news/entry/polhemus-releases-viper).
- **Original problem and field:** tracking catheters, needles and endoscopes inside the body (surgical navigation); VR/biomechanics motion capture (Polhemus).
- **Principle:** a field generator emits low-frequency AC magnetic fields; small induction coils measure the field; position/orientation are solved from the known field model. Magnetic fields pass through tissue, fabric and any non-conductive, non-ferromagnetic material, so there is no line-of-sight requirement.
- **Maturity class:** (3) used in a different industrial/scientific domain (surgery, mocap); not found used in cloth DOM.
- **DOM problem:** direct position (and orientation of the local cloth patch) of buried cloth points; ground truth for evaluating the hidden-state estimator; layer order (z-coordinate of a coil tells which layer is on top).
- **Adaptation / extra components:** sew or glue N coils into a test garment at template-mesh vertices; route thin cables out of the garment; place the field generator under/next to the folding table; register the EM frame to the camera frame (hand-eye-style calibration); avoid metal near the volume (robot grippers and tables are a problem).
- **Information it provides:** 3-D position (5DOF coil: position + 2 rotation angles) of each sewn point, through any number of fabric layers, at 40 Hz (Aurora).
- **Published specifications:**
  - Position accuracy V3, 5DOF: 0.70 mm RMS (1.40 mm 95% CI) in the cube volume; 1.10 mm RMS (2.00 mm 95% CI) in the dome volume — PUBLISHED, measured in an environment free of EM disturbances, "accuracy of specific sensors will vary" ([NDI](https://www.ndigital.com/?p=180), search summary).
  - Smallest coil: ø0.3 x 2.5 mm (P/N 10002320); 1.12 mm (95% CI) with the High-Gain SIU; 1.44 mm on the Planar 20-20 field generator — PUBLISHED ([NDI small sensor](https://ndigital.com/aurora-small-sensor), search summary).
  - Update rate: 40 Hz (V2 brochure; independent study with V3 tabletop field generator also at 40 Hz) — PUBLISHED (search summary of [Aurora brochure](https://ndigital.com/aurora-brochure)).
  - Channel count: max 16 six-DOF or 32 five-DOF sensors — PUBLISHED (search summary, NDI).
  - Polhemus Viper: 240 Hz (VIPER 4), up to 960 Hz (VIPER 8/16); latency "as low as 1 ms" — PUBLISHED, vendor/reseller ([Polhemus Viper](https://www.polhemus.com/viper), [EST reseller](https://est-kl.com/viper)). Viper static accuracy and sensor size: NOT FOUND.
  - Price: NOT FOUND for either system.
- **Evidence transfer could work:**
  - Positive: accuracy (0.7-1.1 mm RMS) is one to two orders of magnitude better than the project's hidden-point errors (hundreds of mm carried distance x ~14% scatter = tens of mm — DERIVED from the brief's "~14% of the distance carried"; e.g. 300 mm carry -> ~42 mm scatter, the 300 mm being ASSUMED).
  - Negative: independent surgical studies report accuracy worse than datasheet in the presence of metal, and one concluded EM field distortion made Aurora incompatible with a stereotactic surgery setting ([UCL assessment of EM tracking](https://discovery-pp.ucl.ac.uk/id/eprint/1544341/1/Bonmati%20Coll_assessment%20of%20electromagnetic%20tracking_endoscopic_.pdf), [Springer 2023](https://link.springer.com/content/pdf/10.1007/s11701-023-01812-7.pdf) — search summary). A robot cell (metal arm, grippers, motors) is exactly such an environment.
  - The ClothPose garment-pose benchmark (ICCV 2023) considered magnetic sensors for garments and quotes an empirical magnetic accuracy of 2.6 cm at 29 cm source-receiver distance, accuracy worsening with distance; it also notes UWB is affected by occlusion and ultrasonic waves cannot bypass occlusion ([ClothPose, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Xu_ClothPose_A_Real-world_Benchmark_for_Visual_Analysis_of_Garment_Pose_ICCV_2023_paper.pdf) — search summary only; PDF fetch returned 403, so the exact device behind the 2.6 cm figure is unverified). This suggests consumer-class magnetic trackers are far worse than surgical Aurora class.
- **Remaining limitations:** wires in the garment (32 cables change stiffness and drape; ASSUMED effect, magnitude unmeasured); 32 coils max per Aurora vs 225 tracked template points; working volume of a single field generator (dimensions not retrieved); metal distortion; cost unknown.
- **Fit with measured facts:** attacks the real bottleneck directly (buried-point position) — but only on instrumented test garments. Best use in the SDK: (a) ground-truth recorder for real stacked cloth (the brief says no simulator has been validated on real stacked cloth — EM-instrumented garments would provide exactly that validation data), (b) a "measurement mode" that feeds 10-32 buried-point observations into the existing EnKF as extra measurements.

#### Block 2 — Magnetic markers (permanent magnets) sewn into cloth + magnetometer array
- **Name / source:** no cloth-specific published system found. Closest principle evidence: ReSkin/AnySkin (magnet particles in elastomer read by magnetometers) — [ReSkin paper](https://arxiv.org/pdf/2111.00071.pdf), [AnySkin](https://arxiv.org/html/2409.08276v2).
- **Original field:** tactile skins (robotics).
- **Principle:** a passive permanent magnet produces a dipole field decaying ~1/r^3; a magnetometer array solves for magnet position/orientation. Wireless and battery-free in the cloth.
- **Maturity:** (5) speculative for cloth-point tracking.
- **DOM problem:** buried-point position without wires.
- **Adaptation:** magnets sewn at chosen vertices; magnetometer array in the table or gripper; multi-magnet disambiguation.
- **Information / specs:** NOT FOUND for any cloth application. ReSkin magnetometer frequency 400 Hz, skin <3 mm thick, <$30 per skin — PUBLISHED ([ReSkin](https://arxiv.org/pdf/2111.00071.pdf), search summary).
- **Evidence:** none for cloth. Negative: the 1/r^3 decay (physics) limits range to near-field; multiple magnets attract each other and would change how cloth folds (ASSUMED).
- **Fit:** would attack the bottleneck but is unproven; lower priority than wired EM.

#### Block 3 — IMU arrays sewn/woven into cloth
- **Name / source:** "Toward Motion Capture Textiles: A Batteryless IMU Array Powered and Networked Through a Conductive-Fabric Bus" — [arXiv 2610.19969](https://arxiv.org/pdf/2610.19969) (preprint, Oct 2026); IMUdrape simulator — [arXiv 2611.02393](https://arxiv.org/pdf/2611.02393); IMU shape sensing of soft robots — [EPFL](https://infoscience.epfl.ch/record/295759).
- **Original field:** wearable motion capture; soft-robot proprioception.
- **Principle:** each node measures its orientation (gravity + gyro integration); shape is reconstructed by chaining orientations over the known grid spacing, assuming little in-plane stretch. Double integration of acceleration is avoided because of drift ([arXiv 2610.19969](https://arxiv.org/pdf/2610.19969), search summary).
- **Maturity:** (4) recent, not widely adopted.
- **DOM problem:** buried-cloth surface normals/shape; fold detection (a node's normal flipped ~180 deg means it is in a folded-over layer).
- **Information:** orientation per node (not absolute position). Position comes only from integration along the grid, so errors accumulate with path length (same failure mode as FBG, below).
- **Published specs:** accuracy, node count, rate NOT FOUND (only the search summary was read).
- **Evidence:** a piezoresistive modular smart textile was proposed specifically for "state estimation of cloths under robotic manipulation", arguing that wired connections impede robots ([PMC8749674](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8749674/)). No paper found that closes the loop for robot folding.
- **Limitations:** orientation-only; crumpled/folded cloth breaks the "known grid geodesic" assumption less than it breaks stretch, so chaining is plausible, but contact between nodes, rigid node patches altering drape, and wiring/bus breaks at folds are open risks.
- **Fit:** partially attacks the bottleneck (gives hidden-layer orientation, which is a strong constraint on fold state and layer order). Test-kit only.

#### Block 4 — UWB (ultra-wideband) tags in cloth
- **Name / source:** Qorvo DW3000 family — [DW3000 datasheet](https://www.mouser.com/datasheet/2/412/DW3000_Data_Sheet-3532945.pdf), [DW3110](https://www.qorvo.com/products/p/DW3110), [DW3210](https://www.qorvo.com/products/p/DW3210), [DWM3000 module](https://www.qorvo.com/products/p/DWM3000).
- **Original field:** indoor asset localisation, phones/car keys.
- **Principle:** time-of-flight of ~ns pulses (two-way ranging, TDoA) and phase-difference of arrival for angle.
- **Maturity:** (3).
- **Specs (PUBLISHED):** ranging/TDoA/PDoA accuracy 10 cm ([DW3000 datasheet v1.3](https://www.mouser.com/datasheet/2/412/DW3000_Data_Sheet-3532945.pdf)); DW3110 ranging <10 cm, angle +/-5 deg ([Qorvo DW3110](https://www.qorvo.com/products/p/DW3110)); DWM3000 module location accuracy <15 cm 2-D, <30 cm 3-D ([Qorvo DWM3000](https://www.qorvo.com/products/p/DWM3000)). Tag size/power/cost not retrieved.
- **Evidence:** ClothPose notes UWB is affected by occlusion (search summary, [ClothPose](https://openaccess.thecvf.com/content/ICCV2023/papers/Xu_ClothPose_A_Real-world_Benchmark_for_Visual_Analysis_of_Garment_Pose_ICCV_2023_paper.pdf)).
- **Fit:** does NOT attack the bottleneck: 10-30 cm accuracy is larger than a folded garment's hidden-point errors. Each tag also needs a battery and a board — far too bulky for cloth points. Reject for point tracking.

#### Block 5 — UHF (RAIN) RFID tags already in retail garments
- **Name / source:** phase-based UHF RFID localisation — [SAR-RFID conveyor study](https://arpi.unipi.it/bitstream/11568/760844/5/2015_SJ_SARFID_Post%20Print.pdf), [synthetic-aperture UHF RFID](https://arpi.unipi.it/bitstream/11568/1102528/4/A_Synthetic_Aperture_UHF_RFID_OAversion.pdf), [ML shelf localisation, arXiv 2003.05029](https://www.arxiv.org/pdf/2003.05029), [3-D near-field phase localisation, Sensors 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4970029).
- **Original field:** retail inventory, logistics.
- **Principle:** backscatter phase varies with 2x tag-antenna distance / wavelength (~33 cm at 865-928 MHz — DERIVED from c/f); synthetic aperture (moving antenna or moving tag) turns phase history into position.
- **Maturity:** (3) for localisation; tags themselves are in ordinary garments.
- **Specs (PUBLISHED):** centimetre-order accuracy on a conveyor with heavy multipath (synthetic array) ([2015 SAR-RFID](https://arpi.unipi.it/bitstream/11568/760844/5/2015_SJ_SARFID_Post%20Print.pdf)); cm-level lateral but <15 cm vertical on shelves ([arXiv 2003.05029](https://www.arxiv.org/pdf/2003.05029)); 3-D indoor mean <30 cm, with tag orientation/polarisation adding phase errors ([Sensors 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4970029)). Tag price ~5 US cents per Impinj executive quoted by Retail Dive ([search summary of Retail Dive](https://www.retaildive.com/news/rfid-e-commerce-growth-apparel-stock-fulfillment/599549/)).
- **Deployment on ordinary garments:** retail apparel is ~two-thirds of UHF tag volume ([MHL News 2025](https://mhlnews.com/technology-automation/news/55325150/rfid-marekt-to-grow-10-in-2025), search summary); estimates of the share of garments tagged conflict wildly: ~47% of items received by apparel/GM retailers (survey, date unclear) vs 4-8% penetration (SML, older) vs <10% across ~500,000 apparel stores (RFID Journal, date unclear) — [RFID Journal / SML](https://www.rfidjournal.com/?p=70334), [RFID Journal tipping point](https://www.rfidjournal.com/?p=70989). Treat as unresolved. Retail tags are usually on swing tickets or care labels (removed or at one location), so at most one point per garment.
- **Fit:** does not attack the bottleneck (one point, cm-dm accuracy). Possible secondary uses: garment identity/type lookup (load the right template mesh and material prior) — that is a real SDK benefit for ordinary garments.

#### Block 6 — Conductive-yarn / capacitive self-sensing textiles
- **Name / source:** Capafoldable (DFKI 2023) — [DFKI PDF](https://www.dfki.de/fileadmin/user_upload/import/14339_3594739.3610791.pdf); origami single-end capacitive sensing — [arXiv 2307.05370](https://arxiv.org/html/2307.05370v2); DFKI textile capacitive garments — [Sci. Rep. 2024](https://link.springer.com/article/10.1038/s41598-024-66165-z); patent [US10591273](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10591273).
- **Original field:** wearables / HCI; morphing structures.
- **Principle:** conductive yarn patches form capacitors whose capacitance changes with folding, contact, proximity and deformation; a learned regressor maps signals to shape.
- **Maturity:** (4).
- **DOM problem:** fold state of buried regions; contact between layers (layer-on-layer contact changes mutual capacitance).
- **Specs (PUBLISHED):** Capafoldable: R^2 up to 95%, tracking error 1 cm for 22.5 cm patches, manually moved patches in a lab ([DFKI](https://www.dfki.de/fileadmin/user_upload/import/14339_3594739.3610791.pdf), search summary). Rate, power, cost NOT FOUND.
- **Negative evidence:** charge-based readout is low power but prone to EM interference; frequency-based measurement is the more common choice (DFKI, search summary). No wash-durability or long-term data found. Results mostly from one group.
- **Fit:** 1 cm on 22.5 cm patches (~4% of length — DERIVED) is better than the brief's ~14% hidden scatter, so it could attack the bottleneck in a test-kit garment, but needs a per-garment learned model and robotic-manipulation validation that does not exist.

#### Block 7 — Fibre Bragg grating (FBG) / multicore-fibre shape sensing
- **Name / source:** [endovascular FOSS accuracy study, PMC6858473](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6858473/); [multicore FBG 2025, PMC12299207](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12299207/); [polyimide-coated MCF for composites](https://iris.uniroma1.it/bitstream/11573/1343108/1/Bronnikov_Durable-shape_2019.pdf).
- **Principle:** strain in off-axis cores of a multicore fibre gives local curvature; shape is integrated along the fibre.
- **Maturity:** (3) medical/aerospace.
- **Specs (PUBLISHED):** tip position accuracy better than 2.5% of length (2025 multicore FBG study, search summary); largest error at the fibre tip because curvature error accumulates along the fibre (search summaries).
- **Fit:** gives a 1-D curve through the cloth, not a surface; glass fibre has a minimum bend radius (value not retrieved), and a folded garment has near-zero radius creases — ASSUMED incompatible with sharp folds. Low priority.

#### Block 8 — Non-contact penetrating imaging (mmWave radar, THz, X-ray) — see Q2 for layer counting
- Summary for Q1: none found that localises points within individual buried plies. mmWave range resolution is bounded by c/2B; see Q2 Block 12.

### Inferences
- The only path to DIRECT buried-point observation with accuracy clearly better than the current hidden error is to instrument the garment. Among instrumented options, wired EM tracking (Aurora class) is the only one with published sub-2 mm accuracy through material; capacitive e-textiles (~1 cm in lab) and IMU arrays (orientation only) are second-tier and less proven.
- The highest-value SDK use of an EM-instrumented garment is not deployment but **ground truth**: it would let the project measure, on real stacked cloth, (a) the true hidden-point error of the current filter, and (b) which simulator matches real stacked cloth — both currently listed as unknown in the brief.
- Measuring even 10-32 points of a 225-point mesh is a strong constraint: the previous Gramian analysis says the visible cloth gives <1% information for 98% of hidden directions; a direct observation of a buried point is by definition 100% for its own coordinates and couples to neighbours through the motion model. (Inference; not computed.)
- RFID/UWB are not point trackers at the needed scale; RFID's realistic value is garment identity for template/material priors.

### Gaps
- Prices for NDI Aurora and Polhemus Viper systems, field-generator working-volume dimensions, and Viper accuracy/sensor size were not found.
- No published study of EM coils sewn into garments for deformable-object tracking was found; the effect of coil cables on drape is unmeasured.
- No cloth-specific passive magnetic-marker tracking system was found.
- IMU-textile array accuracy and rate (arXiv 2610.19969) not read beyond the search summary.
- The source of ClothPose's "2.6 cm at 29 cm" magnetic figure could not be verified (PDF 403).

---

## Q2. Which technologies can count layers or see layer structure (at the gripper or across the stack)?

### Takeaway
At the gripper, tactile sensing is the proven option (ReSkin layer classifier, 0-3 layers, 180 physical trials, best
paper at a 2022 workshop). Across a whole stack without touching it, transillumination (backlighting) is the most
plausible cheap method — textile web inspection already uses transmitted-light intensity to detect thickness errors
and holes — but no published system counts garment plies this way. mmWave radar is still too coarse in range
(4 GHz bandwidth -> 3.75 cm range resolution vs sub-mm ply thickness), THz and X-ray can in principle resolve layered
structure but are lab/security/conservation tools with low contrast on textiles and (for X-ray) radiation-safety
burdens.

### Cited Findings

#### Block 9 — Tactile skins and visuotactile fingertips at the gripper
- **Name / source:** ReSkin — [paper](https://arxiv.org/pdf/2111.00071.pdf), [Meta blog](https://ai.meta.com/blog/reskin-a-versatile-replaceable-low-cost-skin-for-ai-research-on-tactile-perception/); AnySkin — [arXiv 2409.08276](https://arxiv.org/html/2409.08276v2); DIGIT 360 — [arXiv 2411.02479](https://ar5iv.labs.arxiv.org/html/2411.02479), [BusinessWire](https://www.businesswire.com/news/home/20241031980322/en/GelSight-and-Meta-AI-Introduce-Digit-360-Tactile-Sensor/); GelSight Mini — [launch release](https://roboticstomorrow.com/news/2022/09/21/introducing-the-gelsight-mini-a-human-resolution-tactile-sensor-for-engineers-and-scientists/19524); XELA uSkin — [Knoxlabs listing](https://www.knoxlabs.com/products/xela-robotics-uskin-uspa-44-tactile-patch), [XELA flyer](https://plattformindustrie40.at/wp-content/uploads/2023/05/XELA-Robotics-Flyer.pdf); Contactile PapillArray — [secondary listing](https://humanoidroboticstechnology.com/company/contactile/papillarray-tactile-sensor-development-kit/).
- **Original field:** robot manipulation (tactile).
- **Principle:** magnetic (ReSkin/AnySkin/uSkin: magnet-loaded elastomer + Hall/magnetometers), visuotactile (GelSight/DIGIT: camera images a deforming gel), pillar deflection (PapillArray).
- **Maturity:** (1) already used in DOM (layer counting).
- **DOM problem:** layer count at grasp; detect failed / multi-layer grasp (the brief: multi-layer grasps ~39% of categorised failures in one towel study); grasp a single ply; slip.
- **Information:** local contact state only (what is between the fingers); nothing away from the gripper.
- **Published specs:**
  - ReSkin: magnetometer 400 Hz, <3 mm thick, >50k contacts durability, <$30 per skin — PUBLISHED ([ReSkin](https://arxiv.org/pdf/2111.00071.pdf), search summary of table).
  - AnySkin: same 5-magnetometer circuitry as ReSkin; models transfer zero-shot to a new skin with 13% performance drop vs 43% for ReSkin — PUBLISHED ([AnySkin](https://arxiv.org/html/2409.08276v2)). Sampling rate and price NOT FOUND.
  - DIGIT 360: ~8.3 M taxels; features of 7 um resolved; camera 240 fps; multimodal channels to 10 kHz (vibration up to 10 kHz); normal/shear force median error 1.01/1.27 mN; modalities: visuotactile, MEMS pressure, IMU, audio/vibration, temperature, gas (91% material classification over 6 materials); on-device reflex latency reported variously 0.68-1.2 ms (paper is internally inconsistent); camera frame delay 4.17 ms; USB 3.0 up to 148 MB/s; area 2340 mm^2; price not stated — PUBLISHED ([DIGIT 360 paper](https://ar5iv.labs.arxiv.org/html/2411.02479)).
  - GelSight Mini: $499 at launch (Sept 2022); 32 mm wide x 28 mm thick (trade press) — PUBLISHED ([RoboticsTomorrow](https://roboticstomorrow.com/news/2022/09/21/introducing-the-gelsight-mini-a-human-resolution-tactile-sensor-for-engineers-and-scientists/19524), search summary). Numeric resolution / frame rate NOT FOUND in this round.
  - XELA uSPa 44: 16 taxels, 3-axis each, 22.6 x 24.6 x 5.5 mm, 500 Hz max, 0.1 gf resolution, up to 1500 gf normal per point, CAN bus — PUBLISHED by reseller (verify with XELA) ([Knoxlabs](https://www.knoxlabs.com/products/xela-robotics-uskin-uspa-44-tactile-patch)). uSPr HE35 fingertip for Robotiq Hand-E: 15 taxels per fingertip ([Knoxlabs](https://www.knoxlabs.com/products/xela-robotics-uskin-uspr-he35-tactile-sensors-for-hand-e)).
  - Contactile PapillArray dev kit: two 3x3 arrays; measures 3-D deflection, 3-D force, vibration, incipient slip, friction; ROS/ROS2 drivers — secondary source; force range/rate/size NOT FOUND.
- **Evidence:** Tirumala et al., "Learning to Singulate Layers of Cloth using Tactile Feedback" (IROS 2022): ReSkin on one Franka fingertip, classifier for 0/1/2/3 layers from touch alone, 180 physical trials, beats non-tactile baselines and generalises better to unseen cloth than image classifiers ([arXiv 2207.11196](https://arxiv.org/abs/2207.11196); [CMU news](https://www.cs.cmu.edu/news/2022/robots-folding-laundry)). The exact per-class accuracy was not in the abstract (brief cites "up to ~98% in narrow tests" from earlier research).
- **Limitations:** local only; magnetic skins drift and are sensitive to external magnets (and would conflict with an EM tracker or magnetic markers — ASSUMED interference, not measured); no hardware in hand (purchase needed).
- **Fit:** attacks a secondary but high-frequency failure (multi-layer / failed grasps), not the buried-point bottleneck. Deployable on ordinary garments.

#### Block 10 — Capacitive / proximity sensing in fingers
- **Name / source:** textile capacitive robot skin with layer-dependent range — [arXiv 2608.14406](https://arxiv.org/pdf/2608.14406); capacitive sensing through clothing for robot-assisted dressing — [arXiv 1709.07957](https://arxiv.org/html/1709.07957).
- **Principle:** electrode capacitance changes with a nearby dielectric/conductor.
- **Specs (PUBLISHED):** proximity detection range 60/50/40 mm for 1/2/4-layer textile sensor builds (Franka demo) ([arXiv 2608.14406](https://arxiv.org/pdf/2608.14406), search summary); capacitive sensing senses a human body through cotton clothing ([arXiv 1709.07957](https://arxiv.org/html/1709.07957)).
- **Negative evidence:** capacitive proximity performance degrades for low-dielectric targets such as fabrics, foam and plastics (survey, search summary). The fact that it sees a body *through* cotton is evidence that cotton is nearly transparent to it — i.e. bad for sensing the fabric itself.
- **Maturity:** (2). **Fit:** weak; no paper found counting plies capacitively. Tactile is better at the gripper.

#### Block 11 — Transillumination / backlighting (Beer-Lambert layer counting)
- **Name / source:** fabric web inspection patents and studies — [US6259526 operator-free fabric web inspection](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6259526); [US4277178 web concentration](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/4277178); backlit yarn-density inspection ([JFBI](https://www.sciencegate.app/document/10.3993/jfbi12201414)); [fabric coverage/opacity test US11047088](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11047088).
- **Original field:** textile manufacturing quality control.
- **Principle:** each ply transmits a fraction T of light; n plies transmit ~T^n (Beer-Lambert-like, ignoring scattering), so log-intensity is ~linear in ply count. Patent US6259526: a hole lets more light through, a thickness error lets less through (search summary). Coverage tests report opacity inversely related to transmitted percentage (US11047088).
- **Maturity:** (3) used in textile inspection for density/defects; (5) for counting garment plies on a robot table — no prior use found.
- **DOM problem:** per-pixel layer count over the WHOLE garment footprint (not just at the gripper) — directly addresses the brief's "layer order/number ambiguous from a top view in 26-85% of multi-fold states" (count, not order).
- **Adaptation:** a light table (LED panel, diffuser) under a transparent/translucent work surface; camera above (the existing RGB-D or a mono camera); per-garment calibration of T (or learn it from the flat garment, which is 1 ply = known); HDR exposure since T^n spans decades. NIR LEDs might penetrate further than visible (ASSUMED; not verified).
- **Information:** per-pixel ply count map (an occlusion-penetrating measurement); gives NO in-plane position of a buried point, but where the stack boundary of buried layers lies is visible as a step in transmitted intensity — i.e. the outline of buried folds becomes observable. This is the key point: the buried layer's edge position is exactly the "in-plane drift of carried buried cloth" quantity the previous report identified.
- **Published specs:** none for this use. Cost: an LED light panel is commodity (price not looked up — ASSUMED low, tens to low hundreds of USD).
- **Evidence:** positive — transmitted-light imaging is more effective than reflected light for yarn-dyed density detection (JFBI, search summary); industrial thickness-error detection by transmission (US6259526). Negative — no source explicitly counts layers; dark, dense or coated fabrics (denim, black cotton) will transmit almost nothing after 2-3 plies (ASSUMED; supported indirectly by NIR sorting work showing very dark textiles absorb nearly all NIR — [arXiv 2505.03575](https://arxiv.org/html/2505.03575v1)); scattering in fabric blurs edges; robot table must be translucent; RGBench data has no backlight so it cannot be tested on existing data.
- **Fit:** directly attacks the bottleneck for light/medium fabrics (makes buried fold edges observable) and is cheap. Deployable on ordinary garments (no garment modification), but requires a special work surface. **Strongest new candidate in this note for ordinary garments.** It is also simulatable: the project's renderer could add a transmitted-light channel to VR-Folding states to estimate information gain before buying anything (inference).

#### Block 12 — mmWave / UWB radar imaging (re-check with 2024-2026 sensors)
- **Name / source:** TI IWR6843 — [datasheet](https://www.ti.com/lit/gpn/IWR6843), [TI brief SWRA753](https://www.ti.com/document-viewer/lit/html/SWRA753); SquiggleMilli hand-held SAR — [IMWUT 2021](https://cse.sc.edu/~sur/papers/Hem_IMWUT21_SquiggleMilli.pdf); MilliCam — [ICCCN 2020](https://cse.sc.edu/~sur/papers/Sabbir_ICCCN20_MilliCam.pdf).
- **Principle:** FMCW range resolution = c/(2B) ([TI E2E](https://e2e.ti.com/support/sensors-group/sensors/f/sensors-forum/792204/iwr6843-range-resolution-of-this-device)); synthetic aperture improves lateral resolution.
- **Specs:** IWR6843: 60-64 GHz, 4 GHz continuous bandwidth; best range resolution 3.75 cm — PUBLISHED ([TI datasheet](https://www.ti.com/lit/gpn/IWR6843), [SWRA753](https://www.ti.com/document-viewer/lit/html/SWRA753)). Check: c/(2*4e9 Hz) = 3e8/8e9 = 0.0375 m — DERIVED, matches. High-bandwidth mode in 57-71 GHz is limited to <+10 dBm radiated and < -10 dBm conducted, reducing range (SWRA753).
- **Evidence:** mmWave imaging suffers from specularity and weak reflectivity so reconstructed shapes can be imperceptible; COTS mmWave devices lack coherent phase across free-hand apertures (SquiggleMilli, MilliCam — search summaries). Through-cloth attenuation increases with frequency (search summary). Radar penetrates clothing — which is why it sees concealed objects, i.e. fabric is a weak reflector.
- **Fit / re-check verdict:** the earlier note stands. Range resolution 3.75 cm is ~40-100x coarser than single-ply thickness (ply thickness 0.4-1 mm ASSUMED); fabric is nearly transparent and weakly reflective at these frequencies. No 2024-2026 sensor with materially wider bandwidth or a cloth-layer imaging result was found. Reject.

#### Block 13 — Terahertz (THz) time-domain imaging
- **Name / source:** layer-thickness by THz echoes — [Palka et al., J Infrared Millim THz Waves](https://link.springer.com/content/pdf/10.1007/s10762-015-0156-6.pdf); dense layered stacks — [Science Advances 2023, PMC10550239](https://pmc.ncbi.nlm.nih.gov/articles/PMC10550239); THz through clothing modelling — [UW ERSL](https://labs.ece.uw.edu/ersl/Documents/Conference/2006%20Elec%20model%20detect,%20TechMine.pdf); CFRP multilayer coatings — [arXiv 2505.08172](https://arxiv.org/pdf/2505.08172).
- **Principle:** reflected THz pulses echo at each dielectric interface; time-of-flight differences give layer thickness if refractive index is known.
- **Maturity:** (3) coatings/composites NDT, security.
- **Evidence:** fitting thickness+index for every layer is computationally demanding; pulses are hard to separate when a layer is about as thick as the pulse width (patent US9068819, search summary); "THz inspection through many layers remains a major challenge" (Sci. Adv. 2023). No textile-ply study found.
- **Specs / cost:** NOT FOUND in this round.
- **Fit:** could in principle give a depth profile of a stack at one spot (layer count + layer separations), but no evidence for garments, and point-scanning systems are slow (ASSUMED). Speculative (5).

#### Block 14 — X-ray (transmission, backscatter, CT)
- **Name / source:** textile X-radiography — [Southampton eprints 17248](https://eprints.soton.ac.uk/17248), [eprints 37951](https://eprints.soton.ac.uk/37951); low-contrast historic textiles — [searchworks record](https://searchworks.jioinstitute.edu.in/articles/asx__176226518); phase contrast of sailcloth — [fibre2fashion](https://www.fibre2fashion.com/industry-article/1713/non-invasive-structural-analysis-of-high-performance-sail-fabrics); stacked fabric preforms — [TU Delft](https://repository.tudelft.nl/file/File_867dd412-a9b6-4058-bcdd-e6239351bcc1); CT of fabric structure — [DOAJ](https://doaj.org/article/fc38228b7a834621ae492cc220808499).
- **Principle:** attenuation (absorption) or phase shift of X-rays.
- **Evidence:** low-Z, thin textiles give poor contrast; conservation work uses low-energy filtered X-rays, and high-performance sail fabrics needed synchrotron phase contrast because conventional absorption imaging lacks contrast (search summaries). CT avoids superposition of stacked layers.
- **Negative evidence:** ionising radiation requires shielding/licensing (general knowledge; regulatory specifics NOT researched); cost NOT FOUND; contrast inadequate without special methods.
- **Fit:** a fine lab ground-truth instrument (CT of a frozen folded state), not a real-time DOM sensor. A radio-opaque thread (patent [US10287710 radio-opaque fibres](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10287710)) sewn into a test garment would solve the contrast problem — test-kit only.

#### Block 15 — Acoustic / vibration
- **Name / source:** SonicSense (Duke, CoRL 2024) — [Duke](https://pratt.duke.edu/news/sonicsense-robotic-hand/); active acoustic sensing — [arXiv 2308.01600](https://arxiv.org/pdf/2308.01600); VibeCheck — [arXiv 2504.15535](https://arxiv.org/html/2504.15535v1); fabric recognition by audio touch, 20 fabrics — [arXiv 2601.20555](https://arxiv.org/abs/2601.20555).
- **Evidence:** fabric recognition from audio-based touch with a robot rubbing 20 fabrics, multimodal dataset released (2026) — search summary. Most acoustic work uses rigid fingertips that couple sound well; soft fingertips are harder to couple (search summary).
- **Fit:** material ID / slip / contact events at the gripper; no evidence for layer count or buried position. DIGIT 360 already includes an audio/vibration channel to 10 kHz (Block 9).

### Inferences
- For the whole-garment view, transillumination is the only cheap, non-instrumented route found that turns buried fold EDGES into an observed quantity; it does not give point identity, but combined with the template mesh and the EnKF it could constrain the in-plane drift that dominates hidden error.
- At the gripper, tactile is mature enough to buy; DIGIT 360 bundles vibration, temperature and gas channels that also serve material ID.
- mmWave remains unsuitable; THz/X-ray are ground-truth instruments, not deployable sensors.

### Gaps
- Exact per-class tactile layer-count accuracy of Tirumala et al. not retrieved (abstract only).
- No study measuring garment-ply transmission (T per ply) by fabric type or a published backlit ply-counting system was found.
- THz system prices/speeds and X-ray cabinet costs/regulation were not researched.
- 77-81 GHz fabric attenuation figures were not found; no 2024-2026 radar with >4 GHz bandwidth for this use was found.

---

## Q3. Which technologies identify material (fibre type, weight) to set physics priors?

### Takeaway
NIR/SWIR hyperspectral sorting is a mature industrial technology (Fibersort/Valvan, Tomra-based SIPTex) that identifies
mono-material fibre type well but degrades on blends, low-% elastane and dark dyes; NIST released a validation
dataset (NIR-SORT 2.0, March 2026) and a reference textile (July 2026). For DOM this gives a material prior (which
affects bending/stretch parameters), not occluded geometry.

### Cited Findings

#### Block 16 — NIR/SWIR hyperspectral fibre identification
- **Name / source:** Fibersort (Valvan) — [Interreg fact sheet](https://vb.nweurope.eu/media/9160/wp-t1-extra-fibersort-fact-sheet-accuracy-final-copy.pdf), [project overview](https://vb.nweurope.eu/media/7293/wg-project-overview-updated.pdf); SIPTex vs Fibersort study — [MDPI Recycling](https://mdpi.com/2313-4321/6/1/11); NIST NIR-SORT 2.0 — [NIST](https://www.nist.gov/news-events/news/2026/03/nist-releases-nir-sort-20-enhancing-model-validation-textile-feedstock-0); NIST reference textile — [NIST July 2026](https://www.nist.gov/news-events/news/2026/07/new-fabric-reference-material-could-help-strengthen-domestic-supply-chain); OpenTextile-NIR dataset — [PMC12925456](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12925456/); dark-textile limit — [arXiv 2505.03575](https://arxiv.org/html/2505.03575v1); HSI+AI accuracy — [MDPI J. Imaging 2026](https://www.mdpi.com/2313-433X/12/6/226).
- **Original field:** textile recycling sorting.
- **Principle:** molecular overtone/combination absorption bands in NIR/SWIR (~900-2500 nm) are fibre-specific.
- **Maturity:** (3).
- **Evidence:** commercial scanners separate common mono-materials well; accuracy drops for blends, low-% elastane and dark dyes (MDPI 2026, search summary); very dark textiles absorb nearly all radiation (arXiv 2505.03575); AI fibre-ID accuracy "has not been exhaustively tested" (NIST July 2026). Fibersort per-fraction numbers in the 2019 Centexbel fact sheet were not legible in the extract.
- **Specs (rate, cost, size):** NOT FOUND.
- **Fit:** secondary — material prior for the motion model (ParticleFormer) and for transillumination calibration; does not touch buried state. Deployable on ordinary garments (non-contact), but SWIR cameras are expensive (price NOT FOUND).

#### Block 17 — Material from touch / gas / vibration
- DIGIT 360 gas channel: 91% accuracy across six materials (Block 9) ([DIGIT 360](https://ar5iv.labs.arxiv.org/html/2411.02479)); audio-touch fabric recognition over 20 fabrics ([arXiv 2601.20555](https://arxiv.org/abs/2601.20555)). Fit: same as Block 16, cheaper if a tactile finger is bought anyway.

### Inferences
- Material ID is useful but secondary to the brief's bottleneck; its main value would be choosing per-material presets (the user already accepted per-scenario presets).

### Gaps
- No SWIR camera price or rate collected; Fibersort numeric accuracy not legible.

---

## Q4. Which sensors improve observation of the VISIBLE surface or of contact events (event, polarisation, thermal, fluorescent markers, structured light/ToF)?

### Takeaway
These do not see through cloth. Their value is secondary: better tracking/re-identification of visible points (the
brief says tracker error is the largest single error source on realistic input), fold/crease geometry, and detection
of where hands touched the cloth. UV-fluorescent invisible markers are the cheapest way to give a test garment dense,
re-identifiable points without changing its look in normal light.

### Cited Findings

#### Block 18 — Event cameras (Prophesee / Sony IMX636)
- **Source:** [IMX636 product brief 2024](https://prophesee.ai/wp-content/uploads/2024/05/IMX636-Product-Brief-2024-v3.0.pdf), [EVK4 brief 2026](https://www.prophesee.ai/wp-content/uploads/2026/03/EVK4-HD-Prophesee-Evaluation-Kit-Brief-2026.pdf), [FRAMOS factsheet](https://www.framos.com/wp-content/uploads/FSM-IMX636-Devkit-Factsheet.pdf).
- **Specs (PUBLISHED):** 1280x720, 4.86 um pixels, 1/2.5"; latency <100 us at 1000 lux, <1000 us at 5 lux; dynamic range >86 dB (5 lux-10 klux), >120 dB (80 mlux-100 klux, not guaranteed); max event rate 1.06 Gev/s (FRAMOS); EVK4 30x30x36 mm, 40 g, USB3 bus-powered. Price NOT FOUND. iniVation specs NOT retrieved.
- **Maturity:** (2). **DOM problem:** tracking fast motion (fling) and grasp slip; no through-occlusion information.
- **Fit:** secondary. Fast flings are where trackers lose points, so possibly helpful for re-identification; no DOM evidence collected.

#### Block 19 — Polarisation cameras (Sony Polarsens IMX250MZR)
- **Source:** [LUCID Triton 5.0 MP polarisation](https://thinklucid.com/product/triton-5-mp-polarization-camera/), [1stVision flyer](https://www.1stvision.com/cameras/sensor_specs/IMX250_253MZR_MYR_Flyer_en.pdf), [FRAMOS](https://framos.com/en/produkte/imx250mzr-c-20334).
- **Specs (PUBLISHED):** 5.07 MP, 2448x2048, 3.45 um, 2/3", global shutter; on-chip 0/45/90/135 deg polariser per 2x2 block below the microlens; outputs degree and angle of polarisation. Frame rate/price not retrieved.
- **DOM problem:** surface normals / crease geometry on the visible top layer (shape-from-polarisation); fabric-specific SfP evidence NOT FOUND (fabric is a diffuse, multiply-scattering surface, so polarisation signal is likely weak — ASSUMED).
- **Fit:** secondary; no occlusion information.

#### Block 20 — Thermal cameras (heat traces from contact)
- **Source:** ContactDB — [arXiv 1904.06830](https://arxiv.org/pdf/1904.06830); ContactPose — [arXiv 2007.09545](https://arxiv.org/pdf/2007.09545); robot teaching from heat traces — [Frontiers 2023](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2023.1120357/pdf); UbiTouch — [arXiv 2412.10565](https://arxiv.org/html/2412.10565v2).
- **Evidence:** contact areas are clearly visible after release if the material does not dissipate heat quickly (ContactDB); thermal contact agreed with pressure sensing up to 95.4% at the best threshold (ContactPose); heat traces used to recover human contact points for robot path generation (Frontiers 2023). All on rigid objects; no fabric study found.
- **DOM problem:** where a human demonstrator or a gripper touched the garment (demonstration capture, grasp-point verification). Heat in a buried layer conducting through the top layer is conceivable but no evidence (speculative).
- **Specs/price:** NOT FOUND in this round. **Fit:** secondary.

#### Block 21 — UV / IR fluorescent invisible markers
- **Source:** invisible fluorescent markers for textureless deformable tracking — [arXiv 2308.13678](https://arxiv.org/html/2308.13678v2); printed colour-marker cloth capture — [White, Crane, Forsyth, SIGGRAPH 2007](https://www.cs.cmu.edu/%7Ekmcrane/Projects/ClothCapture/); two-level cloth capture pattern — [Utah](https://graphics.cs.utah.edu/research/projects/two-level-cloth-capture-pattern/two-level-cloth-capture-pattern.pdf).
- **Principle:** markers invisible in normal light fluoresce under UV; alternating UV/visible illumination gives a ground-truth marker frame and a natural-looking frame (per arXiv 2308.13678, search summary).
- **Maturity:** (2)/(4). **DOM problem:** dense, uniquely-identifiable visible points -> perfect re-identification when a buried region resurfaces (the brief: real trackers re-identify only 35-44%). Does NOT see buried points.
- **Fit:** test-kit; attacks the tracker-error and re-identification problem, not buried motion. Cheap (fluorescent ink + UV LEDs; prices not looked up).

#### Block 22 — Structured light and ToF artefacts on fabric
- Not researched in depth this round (budget). The RealSense D455 already used is an active-IR stereo camera. Gaps: published data on depth bias/noise on dark, fuzzy or translucent fabrics and multipath at folds NOT collected.

### Inferences
- None of Blocks 18-22 changes the buried-motion limit; they reduce visible-point error and re-identification failures, which the brief identifies as the largest error source on realistic input. Fluorescent markers are the most direct, cheapest fix for evaluation; event cameras are a possible fix for fling motion blur.

### Gaps
- iniVation, GelSight Mini, thermal camera (e.g. FLIR) and polarisation camera prices/frame rates not collected.
- No fabric shape-from-polarisation or fabric thermal-trace study found.

---

## Q5. Deployability classification, negative evidence and recommended order

### Takeaway
Ordinary garments: tactile fingertips (layer count at grasp), transillumination work surface (ply-count map / buried
fold edges), NIR/SWIR or tactile material ID, event/polarisation/thermal cameras (visible-surface only), RFID
(identity only). Test-kit garments: EM coils (best buried-point accuracy, ~0.7-1.1 mm RMS, up to 32 points, 40 Hz),
UV-fluorescent dense markers (perfect re-ID of visible points), capacitive e-textile and IMU arrays (lab-stage fold
state), radio-opaque threads for CT ground truth. Rejected: mmWave radar (3.75 cm range resolution), UWB (10-30 cm),
FBG (1-D, fragile at creases), THz and X-ray for real time.

### Cited Findings
(Classification table; numbers and sources from Blocks above.)

| Technology | Sees through cloth? | DOM quantity | Accuracy / key spec (source) | Garment | Attacks buried-motion bottleneck? |
|---|---|---|---|---|---|
| EM tracker (NDI Aurora V3) | Yes (non-metallic) | 3-D position of buried coil points | 0.70 mm RMS cube / 1.10 mm dome; 40 Hz; 32x5DOF ([NDI](https://www.ndigital.com/?p=180)) | Test-kit (wired coils) | **Yes, directly** (ground truth + measurement) |
| EM tracker (Polhemus Viper) | Yes | same | up to 960 Hz, ~1 ms latency; accuracy not found ([Polhemus](https://www.polhemus.com/viper)) | Test-kit | Yes (if accuracy adequate) |
| Capacitive e-textile | Yes (self-sensing) | fold shape of patch | 1 cm on 22.5 cm patch, lab ([DFKI](https://www.dfki.de/fileadmin/user_upload/import/14339_3594739.3610791.pdf)) | Test-kit | Partly, unproven in robotics |
| IMU array in fabric | Yes | node orientation -> shape | not found ([arXiv 2610.19969](https://arxiv.org/pdf/2610.19969)) | Test-kit | Partly (orientation/fold flip) |
| Transillumination | Yes (light/medium fabrics) | per-pixel ply count, buried fold edges | no DOM spec; textile QC uses it ([US6259526](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6259526)) | Ordinary (special table) | **Yes for edges/counts**, not point identity |
| Tactile (ReSkin/AnySkin/DIGIT 360/XELA/GelSight) | Only between fingers | layer count at grasp, slip, material | 0-3 layers, 180 trials ([arXiv 2207.11196](https://arxiv.org/abs/2207.11196)); ReSkin <$30, 400 Hz | Ordinary | No (local); fixes grasp failures |
| UHF RFID (retail tags) | Yes | garment identity; 1 coarse point | cm (conveyor SAR) to <30 cm 3-D ([Sensors 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4970029)) | Ordinary (if tagged) | No |
| UWB | Yes | tag position | <10 cm ranging, <30 cm 3-D module ([Qorvo](https://www.qorvo.com/products/p/DWM3000)) | Test-kit | No (too coarse) |
| mmWave radar | Partly (weak reflection) | depth | 3.75 cm range resolution at 4 GHz ([TI](https://www.ti.com/document-viewer/lit/html/SWRA753)) | Ordinary | No |
| THz TDS | Yes (layered dielectrics) | layer thickness at a spot | no textile data; dense stacks "major challenge" ([Sci Adv](https://pmc.ncbi.nlm.nih.gov/articles/PMC10550239)) | Ordinary | Speculative |
| X-ray / CT | Yes | 3-D structure | low contrast on textiles ([Southampton](https://eprints.soton.ac.uk/17248)) | Ordinary / radio-opaque threads | Ground truth only, offline |
| FBG shape fibre | Yes | 1-D curve shape | tip error <2.5% of length ([PMC12299207](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12299207/)) | Test-kit | Weakly; creases risky |
| NIR/SWIR HSI | No (surface) | fibre type | good mono-material, poor blends/dark ([MDPI 2026](https://www.mdpi.com/2313-433X/12/6/226)) | Ordinary | No (prior only) |
| Event camera | No | fast visible motion | <100 us latency, >86 dB ([Prophesee](https://prophesee.ai/wp-content/uploads/2024/05/IMX636-Product-Brief-2024-v3.0.pdf)) | Ordinary | No |
| Polarisation camera | No | visible normals/creases | 2448x2048, 4 angles ([LUCID](https://thinklucid.com/product/triton-5-mp-polarization-camera/)) | Ordinary | No |
| Thermal camera | No (maybe weakly through 1 ply) | contact traces | 95.4% contact agreement on rigid objects ([ContactPose](https://arxiv.org/pdf/2007.09545)) | Ordinary | No |
| UV-fluorescent markers | No | dense re-identifiable visible points | (no spec) ([arXiv 2308.13678](https://arxiv.org/html/2308.13678v2)) | Test-kit | No; fixes re-ID |
| Acoustic | No | material, contact events | 20-fabric recognition dataset ([arXiv 2601.20555](https://arxiv.org/abs/2601.20555)) | Ordinary | No |

Negative evidence summary (sourced):
- EM tracking degrades near metal; one surgical study found distortion made it incompatible with a setting ([UCL](https://discovery-pp.ucl.ac.uk/id/eprint/1544341/1/Bonmati%20Coll_assessment%20of%20electromagnetic%20tracking_endoscopic_.pdf), search summary).
- Consumer-grade magnetic tracking for garments was ~2.6 cm at 29 cm in ClothPose's account (search summary; unverified).
- Capacitive sensing performs poorly on low-dielectric targets such as fabric; cotton is transparent enough to sense a body through it ([arXiv 1709.07957](https://arxiv.org/html/1709.07957)).
- mmWave: specular, weak reflections; COTS devices lack coherent phase ([SquiggleMilli](https://cse.sc.edu/~sur/papers/Hem_IMWUT21_SquiggleMilli.pdf)).
- NIR: dark textiles absorb nearly all radiation ([arXiv 2505.03575](https://arxiv.org/html/2505.03575v1)) — same failure expected for transillumination of dark garments.
- RFID adoption figures conflict by an order of magnitude (4-8% vs ~47%) ([RFID Journal](https://www.rfidjournal.com/?p=70334)).

### Inferences
Recommended order for the project (no hardware in hand; costs mostly NOT FOUND, so lead times must be confirmed):
1. **Simulate before buying.** Add (a) a transmitted-light ply-count channel and (b) K "EM-coil" point observations (K = 8, 16, 32; noise 1-2 mm) to the existing VR-Folding EnKF pipeline and measure VR-mid hidden error change. This costs only GPU time and directly tests whether either measurement breaks the unobservability limit (per the "VR is the headline metric" rule, judge on VR-mid).
2. If EM points help in simulation: buy/borrow an Aurora-class tracker for a **test-kit garment ground-truth rig** — also the only route found to validate a simulator on real stacked cloth. Risk: metal in the robot cell.
3. If transillumination helps in simulation: build a light-table prototype (commodity LEDs + diffuser + translucent top) — cheapest real hardware that applies to ordinary garments; validate T-per-ply on real fabrics (light/medium/dark).
4. Tactile fingertip (ReSkin/AnySkin <$30-class or GelSight Mini $499-at-launch) for grasp-layer verification — attacks grasp failures, which dominate real folding-robot failure counts per the brief.
5. UV-fluorescent markers on test garments to measure and reduce re-identification error.
Everything else is secondary or rejected.

### Gaps
- Prices and lead times for EM trackers, event cameras (EVK4), polarisation and SWIR cameras, thermal cameras, DIGIT 360, AnySkin, XELA, Contactile were not found in this round — must be obtained from vendors before any purchase decision.
- No published experiment combines any of these instruments with a cloth state estimator; all transfer claims are inferences.
- iniVation event cameras, Polhemus accuracy, GelSight Mini resolution, ToF/structured-light fabric artefacts and X-ray/THz safety-regulation details were not researched within the tool budget.
