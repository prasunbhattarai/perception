# Control engineering, industrial automation and field robotics as method sources for a complete DOM system

Researcher notes, 3 Dec 2026. Scope: web handling, composite draping/inspection, process monitoring / FDI / runtime assurance, adaptive/robust/MPC/ILC/impedance/dual-arm control, online identification, behaviour trees and recovery, and field domains (space, underwater, surgical, food, wire harness).

**How to read the evidence labels.**
- PUBLISHED: I read the number in the primary source, usually by extracting the PDF text.
- PUBLISHED-unverified: the number came only from a search-engine excerpt of the primary source, because the full text was blocked or too large to fetch.
- VENDOR CLAIM: the number is a company's own claim.
- DERIVED: my own calculation, with the working shown.

All the numbers in the "Cited Findings" sections come from sources. My own reasoning is under "Inferences".

**How each technology block is laid out.** The fields follow the brief, in shortened form:
- Name and source
- Original problem and field
- Principle
- Maturity class (1–5)
- DOM problem it addresses
- What would need to change to adapt it
- Information it provides
- Specifications
- Evidence for and against the transfer
- Limitations
- Fit with our measured facts, and which DOM component it serves (control, error detection, failure recovery, planning, identification)

---

## Q1. Web handling and tension control: how do continuous-sheet lines control material without knowing its full shape?

### Takeaway
Roll-to-roll lines never estimate the 3-D shape of the sheet. They do three things instead:
1. Physically constrain the sheet into a known 1-D state (wrapped on rollers, held in tension between spans).
2. Measure or estimate a scalar per span: tension, from load cells, dancers or observers.
3. Use web-mechanics theory to set operating limits (tension windows, roller misalignment limits) so that wrinkles, which are shape failures, never form.

The transferable principle is "constrain the material into a low-dimensional state, then measure the quantity that governs failure (tension), not the shape".

### Cited Findings

**Technology block 1: Observer / Kalman-filter-based web tension control**
- **Name and source:** Hwang, Lee, Eum, Nam, "Kalman-Filter-Based Tension Control Design for Industrial Roll-to-Roll System", *Algorithms* 12(4):86, 2019 — [MDPI](https://mdpi.com/1999-4893/12/4/86); [DOAJ record](https://doaj.org/article/d815b65c47e541cba79f6c5edaf4f50b).
  - Related work: a distributed sliding-mode tension observer — [koreascience](https://koreascience.kr/article/JAKO201016450103973.pdf).
  - Related work: an IFAC 2008 comparison arguing that roller friction, often ignored, strongly affects how accurately tension can be estimated — [IFAC 2008 paper](https://skoge.folk.ntnu.no/prost/proceedings/ifac2008/data/papers/3652.pdf).
  - Related work: USPTO patents that estimate tension from the motion of a dancer or festoon roller and add a command feed-forward term — [US 6314333](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6314333), [US 6473669](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6473669).
- **Original problem and field:** Paper, film and printed-electronics lines. Roll inertia changes as rolls build up or unwind, and web slip and wrinkling act as disturbances — [MDPI](https://mdpi.com/1999-4893/12/4/86).
- **Principle:** Each span is modelled by a low-order ODE: tension changes with the speed difference between adjacent rollers and the web's stiffness. Sensor noise is handled with a Kalman filter. Model mismatch (inertia, slip) is handled with a disturbance observer plus feed-forward.
- **Maturity:** 3. Standard industrial practice in another domain.
- **DOM problem:** Keeping a cloth span between two grippers in a known, taut, wrinkle-free state during transport or folding. Detecting slip at a gripper as a disturbance.
- **To adapt:**
  - A wrist force/torque sensor (or joint-torque estimate) on each arm. The span model would be gripper-to-gripper rather than roller-to-roller.
  - A cloth "span stiffness" parameter estimated online (see Q5).
- **Information it provides:** Tension (one scalar per span), plus a lumped slip/disturbance estimate. It does not give shape.
- **Specifications:**
  - PUBLISHED-unverified: a two-actuator R2R testbed tracked tension within ±0.3 N at a web speed of 0.1 m/s, using a roll-radius estimator — [Sensors 2022, PMC9032348](https://pmc.ncbi.nlm.nih.gov/articles/PMC9032348/). The figure comes from a search excerpt; the full text was blocked by a captcha.
  - The Kalman-filter paper's quantitative results: not found (only the abstract was accessible).
- **Evidence for the transfer:** Dual-arm fabric work already uses internal-force (tension) control to keep fabric flat for visual servoing (Tokuda et al.; see Q4).
- **Evidence against:** Cloth during folding is not a single span. Once a fold lies on the table, tension is zero almost everywhere, so tension says nothing about buried layers.
- **Limitations:** Only meaningful while the cloth is suspended or stretched between constraints.
- **Fit / component:** Control and error detection (slip). Does not attack the unobservable buried-motion bottleneck. It attacks a secondary issue: keeping the visible, carried part in a predictable state, which reduces how much uncertainty is carried into the buried part.

**Technology block 2: Web-wrinkle prediction theory (troughs → wrinkles; misalignment and tension thresholds)**
- **Name and source:** Good, Beisel and colleagues, Oklahoma State Web Handling Research Center:
  - "Predicting web wrinkles on rollers" (ICWH 2009) — [shareok](https://shareok.org/handle/11244/321965), [PDF](https://shareok.org/bitstream/11244/321965/1/oksd_icwh_2009_good.pdf).
  - "Buckling of orthotropic webs in process machinery" (2003) — [shareok](https://shareok.org/handle/11244/321847).
  - Roisum, "Guidelines for allowable in-plane roller misalignment using wrinkling and web break models" — [shareok](https://shareok.org/handle/11244/322010).
  - Jones, tension-field-theory approach — [NASCENT PDF](https://nascent.utexas.edu/sites/default/files/Jones-19-TA2.3.pdf).
- **Original problem and field:** Predicting when misaligned or tapered rollers will cause wrinkles in paper and film.
- **Principle:** Wrinkling is a two-stage instability:
  - Troughs (out-of-plane buckles in the free span) are predicted by linear plate-buckling theory.
  - Wrinkles on the roller need nonlinear post-buckling analysis.
  - Troughs are a required precursor to wrinkles. The compressive stress needed for wrinkles can be about 2 orders of magnitude larger than the stress that triggers troughs.
  - A patent states that a wrinkle is not generated while tension stays at or below a critical value — [US 8461562](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8461562).
- **Maturity:** 3.
- **DOM problem:** Predicting and preventing wrinkles when a robot lays a held cloth onto a table (a fold "landing"). Wrinkle prevention is a shape failure that can be managed through stress limits rather than through shape estimation.
- **To adapt:** Replace the orthotropic film model with a woven-fabric model that has very low bending stiffness. Measure in-plane compressive strain from gripper separation versus cloth length.
- **Information it provides:** A go/no-go condition on gripper skew or separation for wrinkle-free placement.
- **Specifications:** The closed-form thresholds were not extracted; the full-text formulas need checking.
- **Evidence:** Composite draping shows the same physics. Wrinkles came from forces stretching the material along the bias direction, and changing the drape strategy reduced them (FlexDraper; see Q2).
- **Limitations:** Fabric bending stiffness is orders of magnitude below film, so the trough threshold will be near zero. Exact threshold formulas may not transfer quantitatively.
- **Fit / component:** Planning and control (wrinkle-free placement). Secondary to the buried-state problem. But it supports the existing finding that "working robots avoid hidden state": avoid creating hidden wrinkles instead of estimating them.

### Inferences
- The core web-handling lesson is architectural. Industry makes the sheet's state low-dimensional by design (span tension, lateral position) and then observes and controls only that.
- The DOM analogue is "keep the carried flap taut between two grippers (state ≈ rigid plane plus tension), and let it go slack only at the landing". If the flap stays taut until landing, its in-plane drift at landing is bounded by gripper kinematics. Our earlier diagnostics found hidden error to be "in-plane drift of carried buried cloth" (brief §0), so this control strategy targets the source of the error rather than the estimate.

### Gaps
- No published R2R numbers for observer-based tension accuracy were verified from full text (PMC was captcha-blocked, MDPI was 403).
- No work was found applying web-handling tension observers to garments held by robots.

---

## Q2. Composite ply layup and automated draping (aerospace): wrinkle avoidance, placement accuracy, inspection

### Takeaway
Aerospace draping works with a recipe:
1. Pick from a known flat state.
2. Pre-shape with a many-actuator gripper whose own state is scanned.
3. Drape with a simulated, wave-like contact sequence chosen per fibre orientation.
4. Inspect after each ply with structured light or laser line profilometry against tolerances of about ±2.5 mm and ±3°.
5. Project the target outline with a laser.

The pattern is "simulate, then act in a predetermined order, then verify every layer before it is covered". That is the key analogue to our buried-layer problem: aerospace inspects each layer while it is still visible and records it, rather than trying to see through later plies.

### Cited Findings

**Technology block 3: FlexDraper (Terma / Aalborg / SDU / DTU): an underactuated suction-cup array plus FE-planned drape strategy plus structured-light state sensing**
- **Name and source:** Ellekilde et al., "Design of Automated Robotic System for Draping Prepreg Composite Fabrics", *Robotica* 39(1):72–87, 2021 (online 2020), DOI 10.1017/S0263574720000193, CC-BY — [AAU PDF](https://vbn.aau.dk/ws/files/331490077/design_of_automated_robotic_system_for_draping_prepreg_composite_fabrics.pdf). Gripper-path optimisation: [Krogh et al.](https://vbn.aau.dk/ws/portalfiles/portal/321412414/Generation_of_feasible_gripper_trajectories_in_automated_composite_draping_by_means_of_optimization.pdf).
- **Original problem and field:** Draping prepreg plies of up to 1200 × 1000 mm onto double-curved aerospace moulds without wrinkles or air pockets.
- **Principle:**
  - A grid of suction cups (grid pitch about 110 mm; 150 mm FESTO stroke) on linked linear actuators pre-shapes the ply.
  - A fast approximate model plans the draping, and a high-accuracy FE model checks it. The FE model is fitted with bias-extension shear tests.
  - Contact is made as a "wave" from a point or corner.
  - Because the tool is underactuated, the cup poses are unknown and are measured by structured-light scanning. Cup poses are found by RANSAC plane fit plus point-to-plane ICP to the CAD model.
  - The ply's held shape ("preshape") is estimated by fusing a 3-D scan with the model prediction.
- **Maturity:** 3 (aerospace manufacturing R&D, proof of concept).
- **DOM problem:**
  - "Grasp and place a single ply without wrinkles".
  - Estimating the held shape of a sheet by fusing model and scan.
  - The approach of choosing the contact order to avoid wrinkles.
- **To adapt:** Garments are not flat single plies and have no mould. The most transferable parts are the wave-contact strategy for laying a held layer, and scanning the gripper/ply state before release.
- **Information it provides:** The held-ply 3-D shape (scan plus model fusion); cup poses.
- **Specifications (PUBLISHED, Robotica):**
  - Allowable placement tolerance ±2.5 mm on the outer contour and ±3° fibre angle at a specified point.
  - Structured light: two FLIR BFLY-PGE-23S6M-C cameras plus a TI LightCrafter 4500 projector at 465 nm with band-pass filters; two-frequency heterodyne phase shifting; scans take "a few seconds".
  - Manually taught tests gave "position variation of the ply post drape of only a few millimeters" without sensor correction.
  - Test part: an edge panel of 1200 × 350 mm.
  - Outcomes:
    - The square-wave strategy on a P0/90 ply gave "little to no wrinkling".
    - On a P45/−45 ply, the same strategy gave significantly more wrinkling.
    - Switching to a skewed-wave strategy reduced wrinkling on P45/−45 but increased it on P0/90.
    - The "drape quality sensor" was not yet installed; quality was inspected manually.
- **Evidence:**
  - Positive: model-predicted strategies controlled wrinkling.
  - Negative: the strategy must be adapted to material orientation, and there are no quantitative wrinkle or success statistics (proof of concept only).
- **Limitations:** Single plies, prepreg (tacky, with much higher shear stiffness than garments), and a mould available as a reference.
- **Fit / component:** Planning (contact sequence) and identification (bias-extension test to fit shear). It attacks the bottleneck only indirectly: it shows that the industry answer to "what happens under the layer" is "decide it by the contact sequence and inspect before covering".

**Technology block 4: In-process laser line profilometry for AFP (Electroimpact) and research systems (DLR light-sheet, TU Delft, OCT)**
- **Name and source:**
  - Electroimpact white papers SAE 2015-01-2608 — [PDF](https://ei.electroimpact.com/WhitePapers/2015-01-2608.pdf), [SAE](https://saemobilus.sae.org/content/2015-01-2608) — and SAE 2017-01-2150 (fetch failed: DNS error).
  - DLR thermoplastic-AFP light-sheet inspection, hardware originally by InFactory Solutions — [core.ac.uk](https://core.ac.uk/download/483447513.pdf).
  - TU Delft robot-mounted laser displacement sensor — [repository](https://repository.tudelft.nl/file/File_28c887d9-6b8e-49cf-b440-cb72436aafea).
  - Ghamisi & Najjaran, "Gap and Overlap Detection in AFP" using OCT — [arXiv 2309.00206](https://arxiv.org/pdf/2309.00206).
- **Original problem and field:** Inspecting each placed course and ply for gaps, overlaps, twisted or missing tows, wrinkles and foreign objects before the next ply covers it.
- **Principle:**
  - Laser triangulation: a line is projected, and a tilted camera reads its height profile (more than 1,000 points per line for Electroimpact).
  - The scanner moves with the head, so a 3-D map of the layer is built during layup.
  - Defects appear as height steps along the line. For example, a dropped tow is an offset in the reflected line — [US 7807002](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7807002).
- **Maturity:** 3 (deployed in aerospace production).
- **DOM problem:**
  - Recording each layer's geometry at the moment it is still visible, which builds a layer-by-layer "as-built" record.
  - Detecting a misfold or extra layer from a height step. Fabric layer thickness is a measurable step even when texture is ambiguous.
- **To adapt:** A garment layer is about 0.3–2 mm thick (ASSUMED; not measured here). A consumer depth camera (D455) has noise well above that at 0.5–1 m (see the brief's hardware). A line-laser profiler or a high-resolution structured-light scan would be needed for reliable layer counting by height. Hardware cost: not found for these industrial units.
- **Information it provides:** Surface height profile and per-layer boundary positions. Not through occlusion; it records each layer before it is occluded.
- **Specifications:**
  - PUBLISHED-unverified (search excerpt of the Electroimpact 2017 paper, which could not be fetched):
    - The automated ply-boundary system "correctly identifies and measures 92% of tow ends on a standard ply".
    - Mean error under ±0.005 in (DERIVED ≈ ±0.13 mm) and standard deviation ±0.020 in (DERIVED ≈ ±0.51 mm).
    - Position tolerances of ±0.030 in for fixed and ±0.060 in for gantry setups.
  - Gap/overlap width is estimated every 0.5 in along a course (search excerpt of the 2015 paper).
  - DLR setup: 660 nm line laser, camera tilted at 45° — [core.ac.uk](https://core.ac.uk/download/483447513.pdf) (excerpt).
- **Evidence:**
  - Positive: an industrial standard for dry fibre placement; "most of the relevant defects can be detected based on 3D information" (excerpt, DLR).
  - Negative: carbon fibre's reflectivity complicates optics; data management and processing speed are named challenges (excerpt).
- **Limitations:** It needs the layer to be exposed when scanned. It does not see through later layers.
- **Fit / component:** Error detection and planning. It attacks the bottleneck via the "measure before burying" route, which the brief says is one of only three remedies (new measurements, revealing actions, priors). An "as-built log" of each fold's top layer, captured just before the next fold covers it, is this principle.

**Technology block 5: Laser projection templating (LAP, Virtek, Assembly Guidance) plus vision verification (Assert AI Orbit)**
- **Name and source:**
  - LAP CAD-PRO family — [product page](https://lap-laser.com/products/cad-pro), [CAD-PRO Xpert](https://www.lap-laser.com/products/cad-pro-xpert/).
  - CompositesWorld overviews — [1](https://compositesworld.com/articles/laser-projection-systems-improve-composite-ply-placement), [2](https://compositesworld.com/articles/laser-projection-envisioning-more-than-templates).
  - Assert AI Orbit (vision checks of each ply against the projected outline; works with LAP or Virtek) — [CompositesWorld](https://www.compositesworld.com/products/assert-ai-pairs-vision-ai-with-laser-projection-for-blade-layup).
- **Original problem and field:** Showing human laminators where each ply goes on a 3-D tool, then verifying placement and sequence.
- **Principle:** Galvanometer-steered laser traces the CAD ply outline on the tool. The projector registers to the tool via retro-reflective targets. Accuracy scales with throw distance.
- **Maturity:** 3.
- **DOM problem:**
  - Ground truth for evaluation: projecting target fold lines onto the table to measure fold accuracy.
  - Human-in-the-loop data collection.
  - "Expected outline" verification, which is a camera check of the visible outline against a projected or expected one.
- **To adapt:** A cheap pico projector could serve the same purpose at lower accuracy. No robot is needed. Cost of an industrial unit: not found.
- **Information it provides:** None about the cloth. It is a reference and display device, and verification comes from a camera.
- **Specifications (VENDOR CLAIM, LAP):**
  - CAD-PRO ±0.2 mm/m of projector-to-surface distance.
  - CAD-PRO HP ±0.06 mm/m (older brochures say ±0.1 mm/m, a discrepancy).
  - CAD-PRO Xpert ±0.05 mm/m, conditioned on a perpendicular beam, focus, calibration and a warm-up of at least 30 min.
  - DERIVED: at 2 m throw, CAD-PRO ≈ ±0.4 mm.
  - No Virtek composite-layup accuracy was found. The only Virtek figure seen, ±1.6 mm, is for wood trusses — [railway-news PDF](https://railway-news.com/download/virtek-vision-success-stories) (excerpt).
- **Evidence:** Widely deployed with human laminators (e.g. F-35 panels at Terma, per search excerpt). No DOM use found.
- **Fit / component:** Evaluation infrastructure and error detection (outline mismatch). Secondary.

**Industry tolerance context:**
- A Springer *Production Engineering* source gives a typical maximum gap between plies of about 2.5 mm, and fibre-angle tolerances of ±3° over short distances and ±2° over distances above about 300 mm — [Springer s11740-017-0763-2](https://link.springer.com/doi/10.1007/s11740-017-0763-2) (search excerpt).
- FlexDraper independently states ±2.5 mm and ±3° (PUBLISHED above).

### Inferences
- In aerospace, the accepted placement tolerance is about ±2.5 mm, and the inspection architecture is per-layer, before covering. Our hidden-cloth errors are tens of mm (brief: about 14% of carry distance). So "inspect each layer before covering and treat it as fixed thereafter" would convert the buried-state estimation problem into a logging problem, if the layer does not move after being covered.
- Composites guarantee that a covered layer does not move by using tacky prepreg and vacuum. Garments do not, and that is exactly where the transfer breaks. Our data say carried buried cloth drifts in-plane. The combination to test is therefore "log at covering time" plus "keep the buried layer pinned" (gripper, weight or friction) so the log stays valid. This is a hypothesis, not a published result.

### Gaps
- Electroimpact's 2017 paper could not be fetched (DNS failure), so its numbers are excerpt-only.
- No quantitative wrinkle-detection rates (detection or false-alarm rate) were found for AFP or drape wrinkle inspection.
- No published cycle times for FlexDraper.

---

## Q3. Process monitoring, FDI, runtime verification, Simplex and control barrier functions: error detection and failure recovery

### Takeaway
1. Force/torque-signature anomaly detection works well when failures change the contact force by several times the nominal variance. In an IEEE RA-L 2026 benchmark, cabling and screwing failures were detected at AUROC > 0.96 with latencies of 0–180 ms.
2. It fails when nominal force variance is as large as the anomaly. Polishing gave AUROC 0.14–0.37 for subtle failures. "Incorrect target pose" in cabling gave 0.78.
3. Runtime assurance (Simplex: switch to a verified fallback; CBF: minimally modify commands with a QP) is mature for collision and workspace safety and runs at over 1 kHz on manipulators. Its weak point is that it needs fresh state estimates with bounded uncertainty, and that is exactly what buried cloth lacks.

### Cited Findings

**Technology block 6: Multimodal autoencoder anomaly detection on force/torque time series (Fraunhofer IPK / TU Berlin)**
- **Name and source:** Grambow, Fenner, Kempkes, Hotz, Wan, Krüger, Haninger, "Anomaly detection for generic failure monitoring in robotic assembly, screwing and manipulation", IEEE RA-L 2026, DOI 10.1109/LRA.2026.3664647 — [arXiv 2509.26308](https://arxiv.org/abs/2509.26308).
- **Original problem and field:** Detecting out-of-distribution execution in industrial cabling, screwing and polishing. The robot ran under diffusion-policy, position and impedance control.
- **Principle:** Train (variational) autoencoders on nominal multimodal time-series windows (force/torque and others). A high reconstruction error flags an anomaly. A thresholding method needs no failure data.
- **Maturity:** 2 (industrial manipulation; cabling is a DLO task).
- **DOM problem:** "Detect a failed grasp", "detect a multi-layer grasp", "detect slip during a fold", "detect a snag". These are the failure classes that dominate folding-robot failure counts (brief).
- **To adapt:** A wrist F/T sensor (cost and lead time: not researched here), and nominal demonstration windows per skill.
- **Information it provides:** A binary or graded anomaly flag per window, with latency.
- **Specifications (PUBLISHED, Table IV and text):**
  - Data at 500 Hz.
  - Cabling:
    - Human disturbance and missing plug: AUROC > 0.99.
    - Misaligned and incorrect plug: AUROC > 0.98.
    - Incorrect target pose: AUROC 0.78.
  - Screwing:
    - Misaligned screwdriver and obstructed hole: > 0.96.
    - Missing thread: 0.84.
    - Missing screw: 0.52 (chance level).
  - Polishing:
    - Human disturbance: 0.93; defect: 0.71.
    - Surface roughness: up to 0.27; misplaced part not reliably detected.
  - Average detection latencies per failure type: 0–182 ms.
  - Data efficiency: best AUROC 0.86 with 10 demonstrations; 0.78 with the full set.
  - Even with AUROC > 0.98, F1 scores stayed low in cabling because threshold selection was hard: F1 of 21–89 with their threshold versus up to 100 with per-failure-optimised thresholds.
- **Evidence:**
  - Positive: generalises across controllers and tasks.
  - Negative: detection depends on the ratio of force difference to nominal variance. Polishing failures with nominal variance around 28 N² against similar anomaly forces were undetectable.
- **Limitations:** Cloth forces are small. The force signature of "grasped 2 layers instead of 1" may be well below nominal variance, which is the polishing regime. This needs a measurement before it is assumed to work.
- **Fit / component:** Error detection. It attacks the "grasp failures dominate" fact, not the buried-motion bottleneck.

**Technology block 7: Skill-level Mahalanobis execution monitoring plus learned recovery skills in a task graph (DLR)**
- **Name and source:** "Hierarchical Task Decomposition for Execution Monitoring and Error Recovery: Understanding the Rationale Behind Task Demonstrations" — [arXiv 2505.04565](https://arxiv.org/pdf/2505.04565).
- **Original problem and field:** Industrial skill sequences learned from demonstration that must detect deviations and switch to recovery.
- **Principle:**
  - Each skill has pre- and post-conditions (subgoal regions).
  - During execution, the Mahalanobis distance between the predicted and observed state (for example end-effector force) is checked against a threshold.
  - On an anomaly, the system looks up a recovery skill in the task graph. If none exists, the user demonstrates one, and it is added for autonomous reuse.
- **Maturity:** 2.
- **DOM problem:** Recovery from a failed fold or grasp ("re-grasp", "flatten and retry"). This incrementally grows the recovery library.
- **Specifications (PUBLISHED):** In their transport-skill example, "after 300 ms, an anomaly is confidently detected and the robot stops".
- **Evidence:** Demonstrated on rigid-object industrial tasks. No cloth use found.
- **Fit / component:** Failure recovery and error detection. Secondary to the bottleneck, but this is the system architecture a deployable SDK needs.

**Technology block 8: Runtime assurance via the Simplex architecture and control barrier function safety filters**
- **Name and source:**
  - Hobbs et al., run-time assurance tutorial (*IEEE Control Systems Magazine* 2022/2023) — [PDF](https://coogan.ece.gatech.edu/papers/pdf/hobbs2022csm.pdf).
  - Black-Box Simplex — [arXiv 2102.12981](https://arxiv.org/pdf/2102.12981).
  - AFRL Safe Autonomy RTA framework — [arXiv 2209.01120](https://arxiv.org/pdf/2209.01120.pdf).
  - Morton & Pavone, Operational Space CBFs — [arXiv 2503.06736](https://arxiv.org/pdf/2503.06736).
- **Original problem and field:** Aerospace and cyber-physical systems, where an unverified high-performance controller (for example a learned one) is wrapped with a verified monitor and fallback.
- **Principle:**
  - Simplex: a decision module switches from the advanced controller to a verified baseline when the state approaches the edge of the baseline's recoverable set.
  - CBF filter: solve a QP that minimally changes the nominal command so that a barrier function h(x) ≥ 0 stays invariant.
- **Maturity:** 2 (manipulators: collision, singularity, workspace).
- **DOM problem:** Wrapping a learned folding policy with hard constraints:
  - Gripper force limits (do not tear).
  - Cloth-span tension bounds (do not drop or pull out).
  - "Do not release unless the layer is confirmed".
  - Workspace limits.
  - Switching to a conservative "flatten and re-observe" baseline when the estimator's uncertainty exceeds a bound. This is the Simplex analogue of "stop and look".
- **To adapt:** The safety set must be defined in observable quantities (tension, gripper state, visible-cloth uncertainty). The constraint "hidden cloth error below X" cannot be certified, because it is unobservable.
- **Specifications (PUBLISHED):** OSCBF runs at over 1000 Hz with full second-order dynamics and torque control, and "scales to hundreds of simultaneous constraints".
- **Evidence against:**
  - CBF filters can chatter and carry optimisation overhead — [arXiv 2610.35040](https://arxiv.org/pdf/2610.35040).
  - Safety filters need fresh state with bounded uncertainty and a fallback for when optimisation fails — [physical-AI survey, arXiv 2610.21171](https://arxiv.org/pdf/2610.21171).
- **Fit / component:** Error detection and failure recovery (switching logic). Here is the key fit. Our ensemble Kalman filter already gives calibrated uncertainty, so a Simplex-style "uncertainty exceeds threshold → switch to a revealing action" switch is directly implementable in software today. This turns the unobservability finding into a control decision rather than an estimation failure.

**Technology block 9: Statistical process control (SPC) / control charts on estimator innovations**
- **Source:** No DOM-specific SPC source was found in this session. Standard SPC (Shewhart, CUSUM, EWMA) is textbook material and not cited here with numbers.
- **Inference only (see below).**

### Inferences
- The EnKF already produces innovations: measured visible points minus predicted points. A CUSUM/EWMA chart on normalised innovation squared (NIS) is the classical FDI way to detect model or tracker failure such as a misfold or lost track. It needs no new hardware. A NIS chart is consistent with the Mahalanobis monitoring used by DLR (block 7).
- From the brief, buried motion carries less than 1% information. So innovations will not flag buried-cloth failures, and FDI on visible residuals only detects visible failures. Detecting buried failures needs a new measurement (force at the gripper, or a revealing action).

### Gaps
- No published force/torque anomaly-detection results on cloth (multi-layer grasp or slip) with AUROC were found in this round.
- No published Simplex or CBF application to deformable-object manipulation was found.

---

## Q4. Adaptive, robust and MPC control under uncertainty; iterative learning control; impedance/admittance; dual-arm coordination

### Takeaway
1. MPC on real cloth works, but the real-world error is dominated by sensing and actuation, not the controller. Luque et al. measured about 5 cm total error on a 30 × 30 cm cloth, with MPC contributing less than 30% of it.
2. Koopman-linearised MPC folded real wool and denim zero-shot with a relative fold-area error of 0.8–7.2%.
3. Task-level ILC reached 100% success within 10 trials on 7 rope types, with transfer between ropes in 2–5 trials. This is directly relevant to repeated folding.
4. Dual-arm impedance control with internal (tension) force keeps fabric flat for visual servoing.

### Cited Findings

**Technology block 10: Task-level iterative learning control (ILC) for deformable objects**
- **Name and source:** Suresh & Atkeson, "Learning Dynamic Rope Manipulation Using Task-Level Iterative Learning Control" — [arXiv 2602.21302](https://arxiv.org/abs/2602.21302). Related: Iterative Residual Policy (cloth swing to target) — [arXiv 2203.00663](https://www.alphaxiv.org/abs/2203.00663.md).
- **Original problem and field:** ILC comes from repetitive industrial motion (robot arms, wafer stages). Here it is applied to a dynamic "flying knot" with rope.
- **Principle:** After each trial, the task-space error is mapped to an action update by solving a QP that inverts a simplified robot-plus-rope model: u_{k+1} = u_k + L·e_k. Even a crude model gives convergence because the real system is used in the loop.
- **Maturity:** 2 (DLO). For cloth folding, the closest is IRP (cloth swing), not classical ILC.
- **DOM problem:** Repeated folding of the same garment type. Correcting systematic fold-placement errors across repetitions, without accurate cloth physics, and with no simulator validated on stacked cloth (brief).
- **To adapt:** Needs a repeatable task and a measurable end-of-trial error (for example top-layer fold-line position after folding, which is visible).
- **Specifications (PUBLISHED):**
  - 7 rope types (chain, latex tubing, braided and twisted ropes), 7–25 mm thick, 0.013–0.5 kg/m.
  - One human demonstration.
  - "100% success rate within 10 trials on all ropes"; transfer between most rope types in 2–5 trials.
- **Evidence for and against:**
  - Positive: model-light learning on hardware.
  - Negative: ILC corrects repeatable (bias) errors. The brief says hidden error is random scatter, not bias, and real cloth repeat-to-repeat spread reaches 118 mm. So ILC can only remove the systematic part. Its gain is bounded by the stochastic spread.
- **Fit / component:** Control (repeat tasks). It does not attack buried-state unobservability. It is useful for visible fold quality.

**Technology block 11: MPC for cloth with learned linear models (IRI-UPC)**
- **Name and source:**
  - Luque et al., "Model Predictive Control for Dynamic Cloth Manipulation: Parameter Learning and Experimental Validation", *IEEE TCST* 32(4), 2024 — [arXiv 2209.05798](https://arxiv.org/pdf/2209.05798), [IRI listing](https://www.iri.upc.edu/publications/show/2805).
  - Caldarelli, Coltraro, Colomé, Rosasco, Torras, "Dynamic Robotic Cloth Folding with Efficient Koopman Operator-Based MPC" — [arXiv 2605.18373](https://arxiv.org/pdf/2605.18373).
- **Principle:** A linear cloth model (a mass-spring model with RL-tuned parameters, or Koopman kernel regression trained on simulator data) makes MPC a sequence of QPs that can run in real time.
- **Maturity:** 1 (already DOM).
- **Specifications (PUBLISHED):**
  - Luque et al.: "While total observed errors reach the 5 cm mark, for a 30×30 cm cloth, an analysis shows the MPC contributes less than 30% to that value".
  - Koopman MPC, real robot, 5 target folds × 2 repetitions:
    - Wool relative fold error 2.21–7.23%.
    - Denim relative fold error 0.769–6.44%.
    - The metric is the visible-area ratio, and the authors note that it can miss corner placement errors.
- **Evidence:** Works zero-shot from simulation for a single-layer dynamic fold.
- **Evidence against:** The error budget is dominated by perception and actuation (Luque). That matches our finding that tracker error is the largest single error source.
- **Fit / component:** Control and planning. Secondary to the bottleneck. It confirms that better controllers will not fix estimation-limited error.

**Technology block 12: Dual-arm impedance control with internal (tension) force for fabric**
- **Name and source:** Tokuda et al., "Transformer Driven Visual Servoing for Fabric Texture Matching Using Dual-Arm Manipulator" (IEEE RA-L) — [arXiv 2511.21203](https://arxiv.org/html/2511.21203v4). Related: CNN visual servoing with F/T input for dual-arm flattening — [TechRxiv](https://doi.org/10.36227/techrxiv.21277191.v2). Survey remark that folding can be monitored "with force control that maintains tension between the hands" — [arXiv 1906.08202](https://arxiv.org/pdf/1906.08202).
- **Principle:** Impedance control on each arm, with a commanded internal force between them. The fabric is held flat, which is a known planar state, so visual servoing becomes 2-D.
- **Maturity:** 1.
- **Specifications:** No tension setpoints or force accuracy numbers were extracted in this session.
- **Fit / component:** Control. This is the web-handling principle (Q1) in robot form: tension makes the held cloth's state low-dimensional.

### Inferences
- The control literature agrees with our own measurements. Real-cloth error is dominated by state knowledge (sensing and tracking), not by control law sophistication. So control investment for the SDK should go to:
  1. Keeping the cloth in low-dimensional, observable states (tension between grippers, the web-handling principle).
  2. ILC on visible quantities for repeated tasks.
  3. Not more elaborate MPC on hidden state.

### Gaps
- No classical ILC paper on cloth folding with quantitative error-reduction curves was found.
- No published tension setpoints or force accuracies were extracted for dual-arm fabric control.

---

## Q5. Online system identification of material parameters (RLS, dual estimation)

### Takeaway
1. No paper was found that uses plain recursive least squares for cloth stiffness online.
2. The nearest working methods are:
   - Online parametric bias in a learned predictive model, which detects material change on a real robot.
   - Recursive stiffness-field estimation from joint torques (volumetric objects).
   - Integral concurrent learning for shape-servo deformation models, with convergence proofs.
   - Offline differentiable-simulation identification (DiffCloud).
3. The recurring negative finding: parameters that barely affect the observed dynamics cannot be estimated. That is the identification-side twin of our observability result.

### Cited Findings

**Technology block 13: Online parametric bias (PB) for material change**
- **Name and source:** Kawaharazuka, Miki, Bando, Okada, Inaba (JSK, U. Tokyo), "Dynamic Cloth Manipulation Considering Variable Stiffness and Material Change Using Deep Predictive Model with Parametric Bias" (*Frontiers in Neurorobotics* 2022) — [arXiv 2409.15635](https://arxiv.org/pdf/2409.15635), [PMC9168129](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9168129/).
- **Principle:** A low-dimensional latent "PB" vector is an extra input to a learned dynamics model. At run time only the PB is updated by gradient descent on prediction error. This is dual estimation (state plus parameter) in learned-model form.
- **Maturity:** 1.
- **DOM problem:** Material ID and adapting the motion model (ParticleFormer here) to a new garment within a few motions.
- **Specifications:** Real-robot demonstration on the Musashi-W musculoskeletal humanoid. The authors note "it is difficult to accurately estimate parameters that do not contribute much to the change in dynamics" (search excerpt). No numeric identification accuracy was extracted.
- **Fit / component:** Identification. It improves priors, which is one of the three remedies. It could be adapted as a per-garment latent in the learned motion model, updated from visible-cloth innovations.

**Technology block 14: Recursive stiffness estimation and concurrent-learning shape servoing**
- **Sources:**
  - Yao & Hauser (UIUC): recursive volumetric stiffness-field estimation from joint torques, with stiffness re-parametrised as the magnitude of a hidden state so it stays non-negative (search excerpt) — [WDO ICRA 2022 spotlight](https://deformable-workshop.github.io/icra2022/spotlight/WDOICRA2022_16.pdf).
  - Guthikonda, Rotithor, Dani (UConn): integral concurrent learning plus barrier-Lyapunov shape servoing — [PDF](https://rcl-engr.media.uconn.edu/wp-content/uploads/sites/1350/2024/05/Shape_Servoing_of_Deformable_Objects_Using_Model_Estimation_and_Barrier_Lyapunov_Function.pdf), [NASA NTRS](https://ntrs.nasa.gov/api/citations/20240003374/downloads/Shape_Servoing_of_Deformable_Objects.pdf).
  - Hu, Sun, Pan: online GP regression deformation model — [arXiv 1709.07218](https://arxiv.org/pdf/1709.07218).
  - DiffCloud (offline, differentiable simulation from point clouds) — [arXiv 2204.03139](https://arxiv.org/pdf/2204.03139).
  - Differentiable cloth parameter identification — [arXiv 2311.05141](https://arxiv.org/pdf/2311.05141).
- **Principle:** Recursive Bayesian or least-squares-type updates of a small parameter vector from force and deformation data. Concurrent learning reuses stored data so parameters converge without persistent excitation.
- **Maturity:** 1–2.
- **Specifications:** Not extracted numerically in this round.
- **Fit / component:** Identification. Useful for the visible and held parts of the cloth. It cannot identify parameters that only govern buried-cloth motion, because the same unobservability applies.

### Inferences
- An RLS or EnKF-augmented-state estimate of one or two lumped parameters is cheap and fits our EnKF. Candidate parameters are an effective bending or shear stiffness, or a "drift gain" in the learned model, estimated from visible innovations. The EnKF can carry parameters as extra state members ("dual" or joint estimation).
- The identifiability caveat from block 13 predicts that only parameters influencing visible motion will converge.

### Gaps
- No RLS-for-cloth paper was found. Identification accuracy numbers for online cloth parameter estimation were not extracted.

---

## Q6. Hierarchical and behaviour-tree architectures, task-level replanning and recovery in industrial and field robotics

### Takeaway
Behaviour trees (BTs) are now a dominant robot task-execution formalism. Their Fallback (selector) node is the standard way to encode "try A; on failure try recovery B". Industrial skill frameworks add pre- and post-condition checks per skill and recovery-skill libraries. Surgical autonomy (STAR) shows the conditional-autonomy pattern: the robot plans, a human picks the plan, and the robot re-images after every action and asks for a re-plan when deviation exceeds a threshold (3 mm).

### Cited Findings

**Technology block 15: Behaviour trees with Fallback-based recovery**
- **Sources:**
  - Iovino et al., "A Survey of Behavior Trees in Robotics and AI" — [arXiv 2005.05842](https://arxiv.org/pdf/2005.05842).
  - Colledanchise & Ögren, *Behavior Trees in Robotics and AI: An Introduction*, which has sections on industrial robotics and the Amazon Picking Challenge — [arXiv 1709.00084](https://arxiv.org/pdf/1709.00084).
  - Colledanchise & Natale on BT semantics (Fallback, Sequence, Parallel, Decorator; Action, Condition) — [ar5iv 2106.15227](https://ar5iv.labs.arxiv.org/html/2106.15227).
  - Ögren & Sprague on the control-theoretic view — [ar5iv 2203.13083](https://ar5iv.labs.arxiv.org/html/2203.13083).
  - 2026 empirical study of BT practice (BTs are among the most used behaviour models in robotics projects, citing Ghzouli et al. 2023) — [arXiv 2609.22404](https://arxiv.org/pdf/2609.22404).
- **Principle:** A tree of ticks returning Success, Failure or Running. A Fallback tries children until one succeeds. Conditions (for example "single layer grasped?") gate actions. The structure is reactive: conditions are rechecked every tick.
- **Maturity:** 2.
- **DOM problem:** An SDK-level execution layer. For example, Fold = Sequence[Grasp(Fallback[verify single layer, regrasp]), Lift(Fallback[tension ok, re-grasp]), Place, Verify(Fallback[ok, flatten-and-retry])].
- **Specifications:** Not applicable (software formalism; open-source implementations exist, e.g. BehaviorTree.CPP — not opened in this session).
- **Fit / component:** Failure recovery and planning. Architecture, not bottleneck.

**Technology block 16: Conditional autonomy with deviation-triggered re-planning (STAR, Johns Hopkins)**
- **Name and source:** Saeidi et al., "Autonomous robotic laparoscopic surgery for intestinal anastomosis", *Science Robotics* 2022, DOI 10.1126/scirobotics.abj2908. The preprint "Breaking Barriers in Robotic Soft Tissue Surgery: Conditional Autonomous Intestinal Anastomosis" is [arXiv 2107.01288](https://arxiv.org/pdf/2107.01288), and the numbers below are from that preprint text. Press coverage: [JHU Hub](https://hub.jhu.edu/2022/01/26/star-robot-performs-intestinal-surgery), [NIBIB](https://www.nibib.nih.gov/news-events/newsroom/robot-performs-soft-tissue-surgery-minimal-human-help).
- **Original problem and field:** Suturing deformable, moving (breathing) tissue laparoscopically.
- **Principle:**
  - NIR markers plus a 3-D endoscope.
  - The robot generates suture plans and the operator chooses one.
  - After each stitch, the robot re-images. If the tissue moved more than 3 mm, it recommends a new plan.
  - A CNN classifies whether the tissue is moving or stopped, so the robot acts only at rest in the breathing cycle.
  - A collision and misplacement check projects the tool onto the point cloud and warns when an 80% point-ratio threshold is exceeded.
- **Maturity:** 2 (medical robotics, autonomy level 3 of 5).
- **DOM problem:**
  - "Re-plan only when observed deviation exceeds a tolerance". The tolerance ties replanning to the visible state.
  - "Act only when the object is quasi-static".
  - Human plan selection as a supervised-autonomy mode for an SDK.
- **Specifications (PUBLISHED, arXiv preprint):**
  - Motion-state CNN: 91.52% test accuracy (vs. optical flow 75.76%, OA 48.48%) ex vivo, and 90.00% in vivo.
  - Ex vivo:
    - 118 stitches.
    - Hesitancy 0.17 ± 0.44 per stitch, i.e. first-attempt correct placement 83.05%.
    - Mean 3-D offset correction 3.1 ± 1.39 mm (max 6.0 mm).
    - Comparators: LAP hesitancy 1.03 ± 1.71 per stitch; RAS was fastest (31.96 ± 9.01 min vs. STAR 55.41 ± 2.94 min).
    - Suture-spacing coefficient of variation: STAR 26.36% vs. LAP 45.37% and RAS 41.42%.
  - In vivo (4 pigs):
    - 86 stitches, 29 needed manual adjustment (66.28% first-attempt correct).
    - Offset corrections 3.85 ± 1.88 mm (max 8.15 mm).
    - Task time 62.03 ± 5.32 min vs. 25.6 min for the control, including 8.5 min planning, 1.13 min tool rotations and 10.2 min supervision.
- **Evidence:** The first-attempt rate fell from 83% (phantom) to 66% (in vivo), a negative transfer signal from lab to real. STAR was slower than humans.
- **Fit / component:** Failure recovery and planning. It is a direct template for an SDK supervision loop: re-observe after every action and replan on visible deviation.

**Autonomy-level framework:** Yang et al., *Science Robotics* 2(4):eaam8638 (2017) define medical-robot autonomy levels 0–5 — [PDF](https://biomechatronics.ucla.edu/wp-content/uploads/2017/09/yang-et-al-2017-medical-roboticse28094regulatory-ethical-and-legal-co1.pdf). A later review states that most surgical robots are at level 3 (conditional autonomy) — [PMC 10394949](https://pmc.ncbi.nlm.nih.gov/articles/10394949/). The framework was proposed for discussion, not as a standard.

### Inferences
- A DOM SDK could adopt the level 0–5 vocabulary to declare which steps are autonomous versus human-confirmed. That helps evaluation and is cheap.

### Gaps
- No quantitative recovery success rates for BT-based industrial systems were found in this round.

---

## Q7. Field domains: space, underwater, surgical, food, and automotive cable/wire harness

### Takeaway
1. **Wire harness and cable (industrial DLO) is the most mature transfer.** Mechanical self-alignment without sensing reached 98% insertion success in one lab study, with the transfer/alignment phase as the weak link at 86%. Model-optimised tactile search programs raised connector-mating success from 49–93% to 88–98% and cut cycle times by about 30–40% (my calculation; see block 17).
2. **Space robotics** handles unknown-inertia tumbling targets with repeated-impact detumbling and impedance control. These are contact strategies that avoid needing an accurate model.
3. **Underwater manipulation** relies on haptic feedback to the pilot (Ocean One) and compliant soft grippers.
4. **Meat deboning** uses X-ray to see internal structure, plus blade force sensing to detect excessive load. It is a rare example of a production line seeing hidden internal structure, with a dedicated penetrating sensor.
5. **Food and meat** also show negative evidence: a force-guided lamb hindquarter system never reached market.

### Cited Findings

**Technology block 17: Wire harness / cable connector automation**

(a) Sensor-minimal mechanical assembly of flat ribbon cable harnesses:
- **Source:** Choi, Seo, Lee, Jeong, "Automated Terminal-to-Housing Assembly System for Flat Ribbon Cable Harness" — [arXiv 2608.06996](https://arxiv.org/pdf/2608.06996).
- **Principle:** Cable Alignment → "Lean & Slide" (the housing is tilted and rotated so the terminals self-align) → Weaving → Clamping, "without relying on active sensing or vision". Correlated misalignment is reduced by the geometry of the mechanism, not by feedback.
- **Specifications (PUBLISHED):**
  - End-to-end 67/80 = 83.75% (95% CI 74.16–90.25%).
  - Transfer phase 43/50 = 86.0%; insertion phase 49/50 = 98.0%.
  - Lean & Slide 18/20 (90%) vs. parallel approach 3/20 (15%).
  - Cycle time 33 s at half speed, about 15 s at maximum output. Lab scale only.

(b) Model-based tactile search optimisation:
- **Source:** Kienle, Alt et al., "AI-based Framework for Robust Model-Based Connector Mating in Robotic Wire Harness Installation" — [arXiv 2503.09409](https://arxiv.org/abs/2503.09409).
- **Principle:** A multimodal transformer (visual, tactile and proprioceptive) predicts the outcome of a search-and-insert program. First-order optimisation tunes the program's parameters. The result runs natively on industrial controllers and so can be audited.
- **Specifications (PUBLISHED, Table III, 100 unseen runs, before → after):**

  | Connector | Success rate | Cycle time |
  |---|---|---|
  | A | 75 → 94% | 17 → 11 s |
  | B | 49 → 88% | 18 → 11 s |
  | C | 50 → 95% | 17 → 10 s |
  | D | 93 → 98% | 13 → 9 s |
  | E | 72 → 90% | 15 → 10 s |

  - Search-failure prediction F1 > 99%.

(c) Other claims:
- PUBLISHED-unverified (search excerpt; the PDF was too large to fetch): motor-cable insertion in production at 99.4% per operation (322/324). Nominal robot cycle time was 159 s per motor vs. a human takt of 141 s, with lower cycle-time variance — [arXiv 2604.22235](https://arxiv.org/pdf/2604.22235).
- VENDOR CLAIM via a secondary blog: Sanctuary AI, more than 99.5% success and 2.54 s cycle for connector insertion at an unnamed Tier-1 supplier — [blog](https://mikekalil.com/blog/sanctuary-ai-wire-harness-assembly/).

**DOM fit for block 17:**
- Maturity: 2.
- DOM problem: "Grasp a single ply / align an edge". "Constrain then sense": mechanical funnels and tilt-and-slide self-alignment remove the need to estimate the flexible part's pose.
- Negative evidence: the weakest phase in (a) was the transfer and alignment of the flexible part (86%), not the rigid-like insertion (98%). That echoes "grasp failures dominate" in folding.
- Component: control, planning and error detection (search-failure prediction).

**Technology block 18: Space capture of uncooperative and tumbling objects; tethered capture**
- **Sources:**
  - Nagaoka, Kameoka, Yoshida, "Repeated Impact-Based Capture of a Spinning Object by a Dual-Arm Space Robot" — [PMC7805643](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7805643/).
  - Uchida, Uno, Yoshida, "Space Debris Reliable Capturing" (impedance control plus caging) — [arXiv 2405.00943](https://arxiv.org/html/2405.00943v1).
  - Appendage keep-out-zone constraint — [PMC7805840](https://pmc.ncbi.nlm.nih.gov/articles/PMC7805840).
  - RemoveDEBRIS in-orbit demonstrations: net capture (Sep 2018) and tethered harpoon at 20 m/s (Feb 2019) — [Surrey](https://surrey.ac.uk/news/harpoon-successfully-captures-space-debris), [EU](https://commission.europa.eu/news-and-media/news/removedebris-makes-its-first-successful-orbit-catch-2018-09-20_en), [NHM](https://www.nhm.ac.uk/discover/news/2018/september/net-to-catch-space-debris-around-earth-is-successfully-deployed.html).
- **Principle:**
  - Repeated light impacts dissipate the target's spin, "without precise estimation of the inertial characteristics and surface frictional roughness of the debris".
  - Impedance control limits contact forces.
  - Caging (geometric enclosure) replaces a precise grasp.
- **Maturity:** 2/3.
- **DOM problem:**
  - "Caging instead of precise grasping" for uncertain cloth pose.
  - "Act to reduce uncertainty without identifying parameters", analogous to a fling or shake that removes uncertainty instead of estimating it.
- **Specifications:**
  - Harpoon speed 20 m/s (PUBLISHED, Surrey press release).
  - The net was not reeled in. Net and debris were nudged to de-orbit (NHM).
  - No tether-dynamics or tension data were found.
- **Fit / component:** Control and planning. Indirect: it supports "make the state irrelevant via contact strategy".

**Technology block 19: Underwater haptic teleoperation and soft grippers**
- **Sources:**
  - Stanford/KAUST Ocean One and OceanOneK — [project page](https://oceanone.stanford.edu/), [Stanford news 2016](https://news.stanford.edu/2016/04/27/robotic-diver-recovers-treasures/), [OceanOneK](https://cs.stanford.edu/group/manips/ocean-one-k.html).
  - Galloway et al., soft grippers for deep-reef sampling — [PMC4997628](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4997628/).
  - NOAA soft-robotics sampling — [NOAA](https://oceanexplorer.noaa.gov/explorations/22sampling-robotics).
- **Principle:**
  - Bimanual humanoid with wrist force sensors.
  - Haptic feedback to the pilot lets them judge whether the held object is firm or delicate.
  - Autonomous station-keeping in current.
  - Compliant soft fingers conform to fragile, irregular objects without precise pose knowledge.
- **Specifications:** OceanOneK has a rated depth of 1000 m and reached 852 m off Cannes. Ocean One recovered a vase from the La Lune wreck at about 100 m. No grasp-success or tactile accuracy numbers were found.
- **Maturity:** 2.
- **DOM problem:** "Tactile-first" grasp verification when vision is degraded. That is analogous to the buried layer, where vision carries no information. It is also a haptic teleoperation mode for data collection.
- **Fit / component:** Error detection (grasp verification) and data collection. The brief already notes that touch counts layers at the gripper but not away from it.

**Technology block 20: Meat deboning — X-ray internal imaging plus blade force feedback**
- **Sources:**
  - Aly et al., review of red-meat robotics (*Trends in Food Science & Technology* 2023) — [USQ PDF](https://research.usq.edu.au/download/df7140603d78e5df212a943007554374ad9a6c646a5a3edc1be85c13a03bcb33/3790610/1-s2.0-S0924224423001590-main.pdf).
  - Lamb-processing review — [USQ PDF](https://research.usq.edu.au/download/3d8adcc7db99090a75e98dd7ccdc0423d43c3f244af86a6713dcdd4ad39e5c2b/9550655/1-s2.0-S0260877423003527-main.pdf).
  - Mayekawa-family X-ray deboning patents — [US 8376814](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8376814), [US 9513234](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9513234).
  - 1999 pork-loin system with fuzzy-logic force feedback — [core.ac.uk](https://core.ac.uk/download/4760641.pdf).
  - Frontiers 2025 review of meat-processing sensing — [PMC12141337](https://pmc.ncbi.nlm.nih.gov/articles/PMC12141337).
- **Principle:**
  - X-ray images reveal the bone, a hidden structure.
  - Cutting paths are planned from it.
  - Blade reaction force detects excessive load (the knife hitting bone), and the path is corrected.
- **Maturity:** 3.
- **DOM problem:** It is the one industrial precedent for "measure the hidden structure directly with a penetrating modality". A radiographic analogue for layered cloth would need contrast between layers. Speculative; class 5 for cloth.
- **Specifications:**
  - The review identifies X-ray, optical probes and ultrasound as the most effective deboning sensing (excerpt).
  - Scott Automation's lamb boning room uses X-ray plus 3-D vision with straight-line blade paths (excerpt).
  - Negative evidence: a force-guided aitch-bone hindquarter system "never reached the market" (excerpt, lamb review).
  - No yield or accuracy numbers were found.
- **Fit / component:** Identification and perception. It attacks the bottleneck class (new measurements), but X-ray contrast between fabric layers was not researched here. It is not a recommendation.

**Technology block 21: Surgical autonomy and suturing.** See block 16 (STAR). A related vascular variant (µSTAR) with OCT guidance — [arXiv 2410.07493](https://arxiv.org/pdf/2410.07493). OCT here is the same modality used for AFP gap detection (block 4), a cross-domain convergence on depth-resolved surface sensing.

### Inferences
- The field domains converge on three moves when the object's state is uncertain or hidden:
  1. Use contact strategies that do not need the state: caging, repeated impacts, self-aligning mechanisms, compliant fingers.
  2. Add a dedicated modality for the hidden structure: X-ray in meat, OCT in surgery and AFP.
  3. Put a human at the decision point: conditional autonomy, haptic teleoperation.
- All three match the brief's conclusion that only measurements, actions or priors can help.

### Gaps
- No grasp-success numbers for underwater soft grippers or haptic teleoperation were found. The Galloway PDF download returned HTML.
- No yield or accuracy numbers for X-ray deboning systems were found.
- No tether-dynamics data from RemoveDEBRIS were found.
- Dough-handling automation was not covered: there were no search results in budget.

---

## Q8. Transferable engineering principles (synthesis across Q1–Q7)

### Takeaway
Seven principles recur across these industries. Each is backed by at least one published system above. Most transfer to DOM as architecture and control choices rather than as new estimators. Only the "inspect before covering" and "penetrating modality" principles address buried-state information directly.

### Cited Findings
1. **Constrain, then sense.**
   - Web lines wrap the sheet on rollers and hold it under tension (Q1, [Algorithms 2019](https://mdpi.com/1999-4893/12/4/86)).
   - FlexDraper pre-shapes the ply on a scanned cup grid ([Robotica](https://vbn.aau.dk/ws/files/331490077/design_of_automated_robotic_system_for_draping_prepreg_composite_fabrics.pdf)).
   - Ribbon-cable assembly self-aligns mechanically, without sensors: 98% insertion ([arXiv 2608.06996](https://arxiv.org/pdf/2608.06996)).
2. **Measure the failure-governing scalar (tension, force), not the shape.**
   - Web tension control and wrinkle thresholds ([shareok](https://shareok.org/handle/11244/321965)).
   - Dual-arm internal-force fabric holding ([arXiv 2511.21203](https://arxiv.org/html/2511.21203v4)).
3. **Detect failure from the force signature, which works only when the anomaly is large relative to nominal variance.**
   - AUROC > 0.96 for cabling and screwing, versus 0.14–0.37 for subtle polishing failures ([arXiv 2509.26308](https://arxiv.org/abs/2509.26308)).
   - Mahalanobis detection after 300 ms ([arXiv 2505.04565](https://arxiv.org/pdf/2505.04565)).
4. **Inspect each layer before it is covered and keep an as-built record.**
   - AFP in-process profilometry ([Electroimpact](https://ei.electroimpact.com/WhitePapers/2015-01-2608.pdf); [DLR](https://core.ac.uk/download/483447513.pdf)).
   - Tolerances of ±2.5 mm and ±3° ([Robotica](https://vbn.aau.dk/ws/files/331490077/design_of_automated_robotic_system_for_draping_prepreg_composite_fabrics.pdf)).
5. **Re-observe after each action and replan when visible deviation exceeds a tolerance; act only at quasi-static moments.**
   - STAR: 3 mm threshold; motion-state CNN 91.5% ([arXiv 2107.01288](https://arxiv.org/pdf/2107.01288)).
6. **Wrap the performant controller with a verified fallback (Simplex / CBF), switching on observable conditions.**
   - OSCBF at over 1 kHz ([arXiv 2503.06736](https://arxiv.org/pdf/2503.06736)).
   - RTA tutorial ([Hobbs et al.](https://coogan.ece.gatech.edu/papers/pdf/hobbs2022csm.pdf)).
   - Requires bounded-uncertainty state ([arXiv 2610.21171](https://arxiv.org/pdf/2610.21171)).
7. **Learn across repetitions (ILC, program optimisation) instead of modelling precisely.**
   - Rope ILC: 100% within 10 trials ([arXiv 2602.21302](https://arxiv.org/abs/2602.21302)).
   - Connector programs: 49–93% → 88–98% success ([arXiv 2503.09409](https://arxiv.org/abs/2503.09409)).
8. **(Negative principle) Better control does not fix poor state knowledge.**
   - MPC contributes less than 30% of the 5 cm real-cloth error ([arXiv 2209.05798](https://arxiv.org/pdf/2209.05798)).
   - STAR first-attempt rate dropped from 83% to 66% from phantom to in vivo ([arXiv 2107.01288](https://arxiv.org/pdf/2107.01288)).

### Inferences: ranked by fit to our measured bottleneck (DERIVED reasoning, not published results)
1. **Highest fit, software-only, testable now on RGBench / VR-Folding:**
   - (a) "Log the layer at covering time". Use the filter's estimate of a region in the last frame where it was visible as a stronger prior for that region afterwards, with motion damped while it is buried (principle 4).
   - (b) Simplex-style supervisor. The EnKF spread on hidden points sets a threshold that triggers a "reveal / flatten" action (principle 6). It can be evaluated offline as "how often would we stop, and how much error would that avoid".
   - (c) NIS / CUSUM innovation monitoring for tracker failure (Q3 inference).
2. **Needs hardware (cost and lead time not researched here):** a wrist F/T sensor for grasp, slip and multi-layer detection (principle 3), with the caveat that cloth forces may be in the low-SNR "polishing" regime. A dual-arm tension-hold strategy (principles 1 and 2) to keep the carried layer taut until landing, attacking the in-plane drift source.
3. **Low fit to the bottleneck:** MPC/Koopman refinements, laser projection (evaluation aid only), and BTs (necessary SDK plumbing, but no accuracy gain).

### Gaps
- None of the principles has been tested on multi-layer garment folding with buried-state metrics. All of the transfer claims above are hypotheses to be measured.
- Hardware costs and lead times for F/T sensors, line-laser profilers and structured-light scanners were not researched in this round.
- Not covered for lack of budget: SPC literature with numbers, dough handling, flexible-appendage vibration control in space, and haptic surgical force-feedback numbers.
