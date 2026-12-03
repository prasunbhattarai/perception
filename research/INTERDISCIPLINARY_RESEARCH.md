# Other fields avoid hidden cloth instead of seeing it

> **Update after writing (3 Dec 2026, final N10 and N11 results).** This document was written while N10 was still
> running; rows marked "running", "partial" or "pending" are superseded by the final table in
> `research_notes/DOM interdisciplinary technology discovery/own_experiments.md`:
> through-occlusion beacons in the full EnKF, K = 4 / 8 / 16 → VR-mid **−6.1% / −12.2% / −20.3%**, VR start
> **−1.7% / −7.8% / −15.2%** (better on 93–100% of garments at K ≥ 8). The pre-registered go rule (K = 8 ≥ 15% on both
> protocols) **failed**; the gain is roughly linear, ≈ 1% per beacon, so in-garment point sensing is a test-kit /
> ground-truth instrument rather than a cheap fix. N11 (backlit layer-count image) is now recorded there too:
> +3.0% / +6.0% worse, go rule failed.

**Date:** 3 Dec 2026. **Project:** `D:\Perception`, a testing system / SDK for deformable object manipulation (DOM), cloth and garments first.

**What this document is.** A field-by-field investigation of what disciplines outside conventional DOM research know, build and measure that a complete DOM system could borrow: robotics hardware, sensors, the textile, garment and laundry industries, control engineering and field robotics, biology, computing, medical and scientific instrumentation, and emerging technologies. Its companion, `TECHNOLOGY_DISCOVERY.md`, catalogues the individual technologies in tables. Sibling documents in this round: `TECHNOLOGY_TRANSFER_ANALYSIS.md` (how each transfer would be done), `COMPLETE_DOM_ARCHITECTURE.md` (the architectures A1 to A5), `SYSTEM_BOTTLENECKS.md`, `INNOVATION_OPPORTUNITIES.md`, `ENGINEERING_FEASIBILITY.md`, `CROSS_DISCIPLINARY_EXPERIMENTS.md`. The earlier package is summarised in `MASTER_RESEARCH_REPORT.md` (cited here as MASTER §n).

**Sources.** Every number comes from the research notes in `research_notes/DOM interdisciplinary technology discovery/` (cited by note name: `hardware_mechanisms`, `sensing_instrumentation`, `textile_garment_industry`, `control_automation_fieldrobotics`, `biology_human_manipulation`, `computing_software_systems`, `medical_scientific_emerging`, `complete_systems_bottlenecks`, `own_experiments`), from the coordinator's `SYNTHESIS_SPINE.md`, from `MASTER_RESEARCH_REPORT.md` §0, §4, §16, or from the project's own result files where stated. Links are the ones the notes give. No new specification, price or result was produced for this document. Where a note says "not found", this document says "not found".

**Evidence labels (as in the notes).**

| Label | Meaning |
|---|---|
| PUBLISHED | The number appears in the cited source. "(unverified)" or "(search summary)" means the note saw it only in a search-engine excerpt of that source, not the full text |
| DERIVED | Calculated by a note author or here; the calculation is shown or referenced |
| ASSUMED | An input or judgement that was not sourced |
| VENDOR CLAIM | A company's own claim (the notes also use "MARKETING" for this), not independently checked |
| [M] | Measured in this project on its own data (VR-Folding / RGBench) |

**Terms used throughout.**
- **Buried (hidden) cloth:** cloth under one or more folds, invisible to a camera above the table.
- **Hidden error:** distance between estimated and true positions of hidden cloth points, in **particle spacings** (1 spacing ≈ 4 cm; MASTER, units box).
- **EnKF:** the project's 48-member ensemble Kalman filter, which tracks 225 points of a template mesh with a learned motion model (ParticleFormer) and gives calibrated uncertainty.
- **Gramian result:** the project's observability analysis: for **98% of hidden directions the visible cloth carries less than 1% of the information a direct observation would give**, replicated on 208 test garments [M] (MASTER §16).
- **VR-mid / VR start:** the two VR-Folding tracking protocols (start half-folded or flat); VR-mid is the project's headline metric.
- **Ply / layer:** one thickness of fabric. **Singulation:** separating one item or one ply from a pile or stack.
- **Maturity class** (from the brief): 1 already used in DOM; 2 used in another robotics domain, transferable; 3 used in another scientific or industrial domain; 4 recent, not widely adopted; 5 speculative.

---

## Summary: no field sees buried cloth cheaply; every working field removes it

**The cross-field answer.** No non-contact technology in any field examined locates points of cloth buried under folds at a useful speed, cost and safety level. The only technologies that measure buried cloth directly put something into the garment, and the only industries that handle cloth reliably do so by **removing hidden state rather than estimating it**: they standardise items, singulate by gravity, find two corners and clamp, hold the sheet flat or taut, temporarily stiffen it, identify it by tag, check it with one-bit sensors, keep a reject path, and keep a human at the hardest step. This confirms, from outside robotics, the project's own measured conclusion that only new measurements, revealing actions or better priors can help (MASTER §0, §4). It also sharpens it. The deployable DOM system should be **visibility-first and hidden-state-avoiding**, using the EnKF's uncertainty as a confidence signal. The testing system, which is the project's stated goal, has a different and unmet need: **real ground truth for buried cloth**, which an instrumented test-kit garment could supply and which no dataset, simulator or vendor offers today.

The table below gives the evidence behind that answer in one place. Each row is developed in its field section.

| Question | Answer | Key numbers (label, source) |
|---|---|---|
| Can any non-contact sensor see buried plies? | Not in a robot cell. Terahertz (THz) and X-ray CT resolve plies but are slow, costly or need shielding; 60 GHz radar is far too coarse; NLOS, eddy current and quantum sensing do not apply | THz resolves 28 of 30 × 0.1 mm paper sheets (PUBLISHED, [PMC10550239](https://pmc.ncbi.nlm.nih.gov/articles/PMC10550239)); price "starting from 100.000 Euro" (PUBLISHED, [Fraunhofer HHI](https://www.hhi.fraunhofer.de/en/departments/pc/technologies-and-solutions/terahertz-sensors-and-systems/terawave-time-domain-spectrometer.html)); ≈6–25 s per garment raster (DERIVED, `medical_scientific_emerging`); radar range resolution 3.75 cm (PUBLISHED, [TI](https://www.ti.com/lit/gpn/IWR6843)) |
| What does measure buried cloth? | Only instrumenting the garment. Surgical electromagnetic (EM) trackers are the only option with published millimetre accuracy through fabric | NDI Aurora V3: 0.70 mm RMS (cube) / 1.10 mm RMS (dome), up to 32 five-degree-of-freedom coils, 40 Hz, coils as small as ø0.3 × 2.5 mm (PUBLISHED, [NDI](https://www.ndigital.com/?p=180)); price not found; degrades near metal |
| How do industries handle limp material? | Constrain, standardise, singulate, clamp, stiffen, tag, reject, keep a human at the hardest step | Human-assisted feeders 1,200–1,500 pieces/h vs fully automatic ≤ 600/h (PUBLISHED, [JENSEN](https://www.jensen-group.com/products/flatwork-finishing-technology/handling-and-sorting/thor-towel)); learned folding 30–40/h to ≈54–157/h (PUBLISHED / DERIVED, `complete_systems_bottlenecks`) |
| What happened to general consumer folders? | They failed or now rely on remote humans | Laundroid bankrupt 2019; FoldiMate closed 2021; Weave Isaac $7,999 with remote 5–10 s corrections; 1X NEO $20,000 with "Expert Mode" (PUBLISHED press, `complete_systems_bottlenecks`) |
| Closest industrial answer to buried layers? | Composites "inspect each ply before it is covered" | Laser line profilometry per ply; placement tolerance ±2.5 mm, ±3° (PUBLISHED, [Robotica](https://vbn.aau.dk/ws/files/331490077/design_of_automated_robotic_system_for_draping_prepreg_composite_fabrics.pdf)). Works only because covered plies are pinned by tack and vacuum |
| Closest formal analogue? | Radiotherapy surrogate-driven motion models | ≈1 mm mean, p95–p99 3.4–5.1 mm (PUBLISHED, [OSTI 22409883](https://www.osti.gov/biblio/22409883)). Works because breathing is low-dimensional and correlated with the skin; buried cloth is not (Gramian). The architecture transfers, the accuracy does not |
| What does touch add? | Layer count and grasp verification at the gripper only | ReSkin 1 layer 0.999, 2 layers 0.866, 3 layers 0.478 (PUBLISHED, [arXiv 2207.11196](https://arxiv.org/html/2207.11196)); tactile grasp check 98.8–99.7% (PUBLISHED, [arXiv 2509.03889](https://arxiv.org/html/2509.03889v1)) |
| Own experiments this round | Reveals are a between-stroke step; a perfect per-pixel layer-count image, used as a location constraint, did not help | Holding buried error under ~4 cm needs ~29 reveals/min [M] (N12); layer-count projection changed mean hidden error by **+3.0% (VR-mid) / +6.0% (VR start)**, i.e. worse [M] (N11, result file); N10 (through-cloth beacons in the EnKF) still running |

**Two systems follow from this** (developed in `COMPLETE_DOM_ARCHITECTURE.md`). A **deployment** system (a robot doing the task) should use hardware that removes ambiguity (single-ply grippers, tactile layer count, fixtures), confidence gating, reveal or flatten actions between fold strokes, and failure detection with recovery; the EnKF serves as a confidence and short-horizon prediction source, not a full-state oracle. A **testing / evaluation** system should provide what nobody offers: measured buried-cloth ground truth (EM coils sewn into a test garment, optionally UV markers for visible re-identification, multi-view cameras) plus task-level metrics. That second system may be the project's strongest contribution: **measurement, not estimation**.

---

## 1. Robotics hardware and mechanisms: selectivity and fixtures beat estimation

*Source note: `hardware_mechanisms` (cross-checked with `medical_scientific_emerging` T10 and `complete_systems_bottlenecks`).*

### What the field knows that DOM lacks

Ply-handling hardware in composites, footwear and technical textiles has spent decades on one problem that DOM research mostly treats as a perception problem: **picking exactly one ply**. Industry solves it with physics that is selective by construction (an electroadhesive force that falls off steeply with distance favours the top ply; a needle with a fixed penetration depth hooks a fixed number of plies) and with cheap sensing built into the gripper (suction pressure, electrode capacitance). Industrial folders, separately, solve folding without any state estimate: the mechanism sets the fold geometry. DOM research systems mostly use one pinch grasp and try to see their way to the right ply; the brief's counted failure mode, multi-layer grasps, accounted for about 39% of categorised failures in one towel study (MASTER §16).

### Core principles

The note's organising question is whether a piece of hardware (a) removes hidden state (only one ply picked, cloth held flat, fold set by a mechanism), (b) measures something the camera cannot (layer count, contact, slip), or (c) helps only with something secondary. Its answer is that no single gripper principle picks one ply from every fabric; the literature's conclusion is "hybrid gripper plus closed-loop sensing", and several principles yield a ply or contact signal almost for free.

### Key technologies and numbers

| Technology | What it does | Numbers (label, source) |
|---|---|---|
| Field review of fabric grippers (Heliyon 2024) | Compares vacuum, needle, electroadhesion, freeze, Bernoulli, Coanda, gecko, hybrid | Coanda > 99% single-layer separation (Wirth et al.) and up to 75% less compressed air (Fleischer et al.); hybrid 95% and 100% separation over 10,000 cycles (Ku et al.); freeze grip in about 1 s (Günther et al.); Bernoulli "low reliability"; gecko "very low force on fabrics". The review names no products, holding forces, cycle times or costs (PUBLISHED, [PMC11617252](https://pmc.ncbi.nlm.nih.gov/articles/PMC11617252/)) |
| Schmalz SNG-M needle gripper | Angled needles at a fixed depth hook a fixed number of plies | 4 needles, 0.8 mm, 4.0–6.0 bar, 80 g, 3 mm stroke, 30° plunge; holding force not found; price not found (PUBLISHED, [Schmalz datasheet](https://pimmedia.schmalz.com/MAM_Library/Dokumente/Datenblatt_Produktfamilie/0_/038/03853/Datasheet_Needle%20Grippers%20SNG-M_en-EN.pdf)) |
| Grabit electroadhesion (Nike Stackit) | High-voltage electrodes attract the top ply | Stacks up to 40 upper pieces in 50–75 s vs 10–20 min by hand; 300–600 pairs per 8 h shift with one operator; robots "reportedly" $100,000 each; 1–10 W (PUBLISHED trade press, [Assembly Magazine](https://www.assemblymag.com/articles/94482-nike-firmly-holds-onto-innovative-robot-gripper-technology)); 2025–2026 company status not found |
| EPFL electroadhesive fingertips | 2 cm² skin lifts the top fabric sheet, then a pinch holds it | Works on fabrics "100s of times larger" than the skin, including non-flat fabric; voltage, force and success rate not found (PDF not opened) ([EPFL Infoscience 292934](https://infoscience.epfl.ch/record/292934)) |
| Electroadhesion self-sensing | Electrode capacitance separates "far", "contact" and "adhered"; detects drops; classifies material | Validated in closed-loop pick-and-place (PUBLISHED, [Actuators 2022](https://mdpi.com/2076-0825/11/10/283)); parasitic capacitance is a large error source |
| Vacuum with differential pressure | Pressure change confirms a grip or flags a multi-ply pick | An earlier study found vacuum "not suitable for taking one layer of fabric from a bundle"; success rates for pressure-based singulation paywalled (not found) ([Springer 2022](https://link.springer.com/chapter/10.1007/978-3-031-10071-0_27)) |
| RoTipBot rotating tactile fingertips | Rolls and counts thin sheets | Two-finger contact success 1.0 with vision + force + touch vs 0.30 with vision alone (20 trials); plane error 1.51° tactile vs 7.82° vision; cost not found (PUBLISHED, [arXiv 2406.09332](https://arxiv.org/html/2406.09332v1)) |
| ReSkin layer counting (Tirumala et al., IROS 2022) | Magnetic skin on one fingertip classifies 0–3 layers held | Per class 1.000 / 0.999 / 0.866 / **0.478**; balanced 0.84 ± 0.06; 400 Hz; exact-one-layer grasps 10/10, 8/10, 7/10 (training, unseen, patterned cloth) with touch vs 8, 3, 2 with image feedback (PUBLISHED, [arXiv 2207.11196](https://arxiv.org/html/2207.11196)) |
| GelSight pinch-and-slide | Regulates grip and slides along a cable or fabric edge | 60 Hz control; 1 m of cable followed in 2–3 regrasps (PUBLISHED, [arXiv 1910.02860](https://arxiv.org/abs/1910.02860)); fabric edges in an MIT thesis ([DSpace](https://dspace.mit.edu/handle/1721.1/139946)) |
| Industrial towel and flatwork folders | Photocell times an air jet that blows the leading edge into a conveyor nip; misaligned item skipped into a reject basket | Mechanism from patents ([US4479640](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/4479640), [US5435802](https://patents.google.com/patent/US5435802)); reliability and reject rates not found |
| Research platforms | Bimanual arms for a future test bench | Mobile ALOHA $32k (PUBLISHED, [arXiv 2401.02117](https://arxiv.org/pdf/2401.02117.pdf)); GELLO ≈$250 and UMI ≈$200 (secondary source); Unitree G1 from US$16K (sources conflict, $13.5k–$54.9k); Franka, xArm, ALOHA 2 prices not found; no lead times found |

### Evidence for and against

The positive evidence is industrial: electroadhesion and depth-limited needles work at production scale on **flat cut plies on a stack**, and Coanda and hybrid grippers report > 99% and 95–100% separation in the review. The negative evidence is just as clear. All of these numbers come from flat stacks, not crumpled garments; the EPFL fingertips are the only cited demonstration on non-flat fabric. Electroadhesion is sensitive to humidity, dust and thick fabric (one study reports > 80% success only "under specific humidity"); needles damage the surface and must know the ply thickness; freeze grippers wet the garment; gecko adhesives give very low force on fabric. On the consumer side, every general garment folder failed or now uses remote humans (section 3).

### What transfers and why

Transfers: **single-ply selectivity** (electroadhesion, Coanda, a custom single-ply gripper as the 2026 competition winner used) because it directly attacks the multi-layer-grasp failure mode; **"free" gripper signals** (tactile layer count, electroadhesion capacitance, suction pressure) because they convert "which layer did I grab" from a hidden variable into a measured one, which also resolves layer order at the grasp point; and the **folder's design pattern** (canonicalise first, fold against a fixture edge so geometry sets the fold line, reject on misalignment). Does not transfer: gecko and freeze grippers (force too low; wetting), Bernoulli alone (low reliability), and humanoid platforms (no cloth-specific capability over fixed bimanual arms for this bottleneck). None of this hardware senses buried cloth away from the contact point. Its effect on the core bottleneck is indirect and **untested**: if a gripper picks exactly one known ply and places it against a fixture edge, the carried buried cloth is tied to a known grasp and fold line, which should shrink the in-plane drift the project measured (hidden error ≈ 14% of carried distance, MASTER §0). The note proposes testing that in simulation, and adding simulated layer-count and grasp-drop channels to the filter, with a confusion matrix taken from the ReSkin table, before any hardware is bought.

---

## 2. Sensors and instrumentation: only sensors inside the cloth see buried points

*Source notes: `sensing_instrumentation`, `medical_scientific_emerging` Q2–Q4.*

### What the field knows that DOM lacks

Instrumentation science asks a question DOM rarely asks explicitly: **does the sensor give a direct measurement of where a buried cloth point is, or of how many layers are stacked where, at an accuracy better than the current hidden error?** The current hidden error is tens of millimetres (DERIVED in the note: e.g. a 300 mm carry, ASSUMED, × 14% ≈ 42 mm). Surgery, motion capture and non-destructive testing (NDT) already have instruments that see through tissue, fabric or composite layers, so the question has concrete answers.

### Core principles

Magnetic fields pass through fabric and any non-conductive, non-ferromagnetic material, so EM tracking needs no line of sight. Every other through-material modality trades resolution against speed, cost or safety: radar range resolution is bounded by c/(2B) (B = bandwidth); THz echoes resolve thin layers but must be raster-scanned; X-ray needs contrast and shielding. Light transmitted through n plies falls roughly as T^n (T = one ply's transmission), so a backlit table could in principle show a per-pixel ply count.

### Key technologies and numbers

| Technology | Through cloth? | Numbers (label, source) | Verdict in the notes |
|---|---|---|---|
| EM tracker, NDI Aurora V3 | Yes (non-metallic) | 0.70 mm RMS (cube) / 1.10 mm RMS (dome), 95% CI 1.40 / 2.00 mm in an EM-clean environment; up to 32 five-DoF coils; 40 Hz; smallest coil ø0.3 × 2.5 mm (PUBLISHED, search summary, [NDI](https://www.ndigital.com/?p=180)); price not found | **Directly attacks the bottleneck**, on instrumented test garments only |
| EM tracker, Polhemus Viper | Yes | 240 Hz (VIPER 4), up to 960 Hz; latency "as low as 1 ms" (VENDOR CLAIM / reseller, [Polhemus](https://www.polhemus.com/viper)); static accuracy, sensor size and price not found | Same, if accuracy is adequate |
| Consumer-class magnetic tracking (ClothPose) | Yes | 2.6 cm at 29 cm source-receiver distance (search summary only; PDF returned 403, device unverified) ([ClothPose](https://openaccess.thecvf.com/content/ICCV2023/papers/Xu_ClothPose_A_Real-world_Benchmark_for_Visual_Analysis_of_Garment_Pose_ICCV_2023_paper.pdf)) | Far worse than surgical class |
| Capacitive e-textile (Capafoldable, DFKI) | Self-sensing | R² up to 95%; ~1 cm tracking error on 22.5 cm patches, manually moved, lab (PUBLISHED, search summary, [DFKI](https://www.dfki.de/fileadmin/user_upload/import/14339_3594739.3610791.pdf)) | Partly attacks it; unproven in robotics |
| IMU array in fabric | Self-sensing | Orientation only; accuracy, node count, rate not found ([arXiv 2610.19969](https://arxiv.org/pdf/2610.19969)) | Partly (fold flip of a node) |
| UWB (Qorvo DW3000 family) | Yes | Ranging < 10 cm; module < 15 cm 2-D, < 30 cm 3-D (PUBLISHED, [Qorvo](https://www.qorvo.com/products/p/DWM3000)) | Too coarse; reject for point tracking |
| UHF RFID retail tags | Yes | cm-order on a conveyor (synthetic aperture) to < 30 cm 3-D mean (PUBLISHED, [Sensors 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4970029)); tag ≈ 5 US cents (search summary of Retail Dive) | Identity only, one point per garment |
| 60–64 GHz FMCW radar (TI IWR6843) | Partly; fabric is a weak reflector | 4 GHz bandwidth → 3.75 cm range resolution (PUBLISHED, [TI](https://www.ti.com/lit/gpn/IWR6843); check c/(2B) = 0.0375 m, DERIVED); textile permittivity ≈ 2, reflection coefficient ≈ 0.029 (PUBLISHED, [Acconeer](https://acconeer-python-exploration.readthedocs.io/en/latest/handbook/radar_principles.html)) | 9–125× too coarse for 0.3–3 mm layers (DERIVED); reject |
| THz time-domain imaging | Yes (layered dielectrics) | 28 of 30 paper sheets (100 µm) resolved; conventional methods failed after layer 16; 15 waveforms/s in the study (PUBLISHED, [PMC10550239](https://pmc.ncbi.nlm.nih.gov/articles/PMC10550239)); fast systems > 10,000 px/s; ≥ €100k | Lab ground-truth fixture at most |
| X-ray micro-CT | Yes | 20.22 µm voxels on stacked textiles ([arXiv 2508.10943](https://arxiv.org/abs/2508.10943)); two-layer fabric scan ≈ 2.5 h at 4.13 µm ([Rigaku](https://www.rigaku.com/applications/xct2101)); cabinet emission limit 0.5 mR/h at 5 cm ([21 CFR 1020.40](https://www.law.cornell.edu/cfr/text/21/1020.40)) | Offline ground truth of a few frozen states |
| Transillumination (backlit table) | Yes for light and medium fabrics | No DOM spec; textile web inspection uses transmitted light for thickness errors and holes ([US6259526](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6259526)); LED panel cost ASSUMED low | The note called it the "strongest new candidate" for ordinary garments; **own test N11 did not support it** (see below) |
| Tactile skins (ReSkin, AnySkin, DIGIT 360, GelSight Mini, XELA uSkin, PapillArray) | Only between the fingers | ReSkin 400 Hz, < 3 mm thick, < $30 per skin (search summary, [ReSkin](https://arxiv.org/pdf/2111.00071.pdf)); DIGIT 360 ≈ 8.3 M taxels, 240 fps, multimodal channels to 10 kHz, gas channel 91% over 6 materials, price not stated ([arXiv 2411.02479](https://ar5iv.labs.arxiv.org/html/2411.02479)); GelSight Mini $499 at launch (2022) | Deployable on ordinary garments; fixes grasp failures, not buried state |
| Event, polarisation, thermal cameras; UV-fluorescent markers | No | Prophesee IMX636 latency < 100 µs at 1000 lux, > 86 dB (PUBLISHED, [Prophesee](https://prophesee.ai/wp-content/uploads/2024/05/IMX636-Product-Brief-2024-v3.0.pdf)); polarisation 2448 × 2048, 4 angles ([LUCID](https://thinklucid.com/product/triton-5-mp-polarization-camera/)); thermal contact 95.4% agreement on rigid objects ([ContactPose](https://arxiv.org/pdf/2007.09545)); UV markers: no spec | Visible surface only; markers fix re-identification on test garments |
| NIR/SWIR hyperspectral fibre ID | No (surface) | Good on mono-materials, worse on blends and dark dyes ([MDPI 2026](https://www.mdpi.com/2313-433X/12/6/226)); NIST NIR-SORT 2.0 validation dataset (March 2026) | Material prior only |

### Evidence for and against

The EM tracker's datasheet accuracy is one to two orders of magnitude better than the project's hidden error, and the brief's need (real stacked-cloth ground truth) matches it exactly. The negative evidence is that independent surgical studies report worse-than-datasheet accuracy near metal, and one concluded EM field distortion made Aurora incompatible with a stereotactic setting ([UCL](https://discovery-pp.ucl.ac.uk/id/eprint/1544341/1/Bonmati%20Coll_assessment%20of%20electromagnetic%20tracking_endoscopic_.pdf), search summary). A robot cell (metal arm, grippers, motors) is exactly such an environment. Wires in the garment, 32 coils against 225 tracked points, the field generator's working volume (dimensions not retrieved) and an unknown price are further limits. No published study of EM coils sewn into garments was found. For non-contact modalities the negative evidence dominates: radar sees concealed objects precisely because fabric barely reflects; capacitive proximity senses a body through cotton, which means cotton is nearly invisible to it ([arXiv 1709.07957](https://arxiv.org/html/1709.07957)); very dark textiles absorb nearly all NIR ([arXiv 2505.03575](https://arxiv.org/html/2505.03575v1)), which predicts the same failure for backlighting dark garments.

**Transillumination: the note's top candidate failed the project's own first test.** The note argued that a per-pixel layer-count image makes the outline of buried folds observable, and that this is exactly the in-plane drift that dominates hidden error. The coordinator ran N11 (`studies/nd_layercount.py`, dev split) with a **perfect** layer-count image from ground truth: any hidden estimate lying where only one layer exists (which is impossible, since that layer is the visible top) was moved to the nearest location with two or more layers. Only **7.9% (VR-mid) and 10.1% (VR start)** of hidden particle-frames sat in single-layer regions (the written prediction was 15–30%), and the projection **raised** mean hidden error from 0.817 to 0.842 spacings (**+3.0%**) on VR-mid and from 0.841 to 0.892 (**+6.0%**) on VR start [M] (`studies/results/nd_layercount.json`). The pre-registered go rule ("≥ 5% better on both protocols → worth a hardware prototype; < 2% → layer-count images do not address the buried in-plane error") therefore points to "does not address it" for this use. Two caveats keep the door slightly open: the test used one way of using the image (a location constraint on a single-member rollout, not a full measurement model inside the EnKF), and `own_experiments.md` does not yet record N11, so the coordinator's final reading may add detail. This finding contradicts the sensing note's ranking, and it is the reason transillumination appears in the "promising-looking but poor fit" list of `TECHNOLOGY_DISCOVERY.md` rather than the shortlist.

### What transfers and why

Transfers: **EM tracking as a test-kit and ground-truth instrument** (the only route found to measure real buried-cloth error and to validate a simulator on real stacked cloth, both currently impossible, MASTER §4, §16); **tactile fingertips** for layer count and grasp verification; **UV-fluorescent markers** for dense, re-identifiable visible points on test garments (the brief's real trackers re-identify only 35–44% of points that moved while hidden); **RFID** for garment identity (to load the right template and material prior). Does not transfer: radar, UWB, RFID localisation and fibre-optic shape sensing as point trackers (too coarse, or one-dimensional and fragile at creases); THz and X-ray in the loop (cost, speed, shielding). The note's recommended order is to simulate before buying: add K "EM-coil" observations (K = 8, 16, 32) to the EnKF and measure the VR-mid change. That experiment is N10 (`studies/nd_beacons.py`, K = 4, 8, 16, go rule: K = 8 at least 15% better on both protocols), which was **still running when this document was written** (empty log files); its result must be read from `own_experiments.md` once recorded.

---

## 3. Textile engineering and the garment and laundry industries: process design, not perception

*Source notes: `textile_garment_industry`, `hardware_mechanisms` Q2–Q3, `complete_systems_bottlenecks` Q2.*

### What the field knows that DOM lacks

Two things. First, **quantitative fabric mechanics** (standardised bending, shear, friction and compression tests) and the evidence of what does and does not determine them. Second, **decades of production experience** handling limp items at 500–3,600 pieces per hour, together with a well-documented record of what failed.

### Core principles

The textile and laundry industries get reliability through the design of the process: constrain the cloth (fixtures, suction, stiffening, clamps, gravity hanging), standardise the items, reveal before acting (singulate, hang, find two corners), identify by tag, and keep a human or a reject path at the hardest step. A hanging item has no buried layers except near the gripper; once two corners of a rectangle are clamped, the rest of its state is set by the machine.

### Key technologies and numbers

| Area | Fact | Label, source |
|---|---|---|
| Fabric bending standards | ASTM D1388 bending length (overhang to 41.5°), flexural rigidity G = W·c³; the standard itself flags curling knits as a measurement problem | PUBLISHED, [ASTM](https://store.astm.org/d1388-23.html) |
| KES-F (Kawabata) | Separate instruments for tensile/shear, bending, compression, surface friction; cotton fabrics B = 0.0066–0.1249 gf·cm²/cm (one study; part of the sample mapping inferred) | PUBLISHED, [fibre2fashion PDF](https://static.fibre2fashion.com/articleresources/PdfFiles/60/5963.pdf) |
| Bending length vs mesh spacing | Typical apparel bending length ≈ 0.8–1.7 cm vs template spacing ≈ 3.6–5.0 cm (ratio 0.15–0.5): bending is sub-grid at the project's resolution | DERIVED (Peirce relation, weights ASSUMED), `textile_garment_industry` Q1 |
| Label reliability | 37% of 132 EU-tested garments had non-compliant fibre labels (64% for some blends); 41% of > 10,000 scanned garments mismatched their label | PUBLISHED, [Intertek](https://www.intertek.com/products-retail/insight-bulletins/2026/1547-eu-market-surveillance-finds-high-non-compliance-fibre-composition-labels/), [FashionUnited](https://fashionunited.com/news/business/whatsinmyclothes-the-truth-behind-the-label/2020042333247) |
| CAD fabric kits | CLO emulated fabrics "about 90% accurate" (metric undefined); independent studies say parameter conversion varies significantly between CAD systems; ~20 min per fabric | VENDOR CLAIM / PUBLISHED (search summary), [CLO](https://support.clo3d.com/hc/en-us/articles/360041074334-Fabric-Kit-Manual) |
| Sewing-pattern data | GarmentCodeData: 115,000 designs with sewing pattern, draped mesh, segmentation; only 3 materials | PUBLISHED, [arXiv 2405.17609](https://arxiv.org/abs/2405.17609v3) |
| EU Digital Product Passport | Textile delegated act planned Q4 2027; public tier: fibre composition, care, identifiers; no patterns or mechanics in any proposal found | PUBLISHED, [European Commission](https://single-market-economy.ec.europa.eu/single-market/digital-product-passport/textile-apparel_en) |
| Sewbo temporary stiffening | PVA makes panels rigid; stock UR5 handles them; rinsed out; "less than 10 cents" per shirt | PUBLISHED (founder estimate, 2016 press), [CNN Money](https://money.cnn.com/2016/10/11/technology/robots-garment-manufacturing-sewbo/index.html) |
| Siemens/Sewbo deployment 2026 | DXF pattern files parsed into robot trajectories; suction fixtures; denim shorts; no numbers in the abstract | PUBLISHED, [arXiv 2606.16078](https://arxiv.org/abs/2606.16078) |
| Softwear Sewbot | > 1,000 fps thread-level tracking of flat single plies; planned one T-shirt every 22 s at 33 US cents; $20M Series B1 in Aug 2025 "to accelerate the completion" of the T-shirt technology | PUBLISHED (plan), [IEEE Spectrum 2018](https://spectrum.ieee.org/your-next-tshirt-will-be-made-by-a-robot); [Textile World 2025](https://www.textileworld.com/textile-world/knitting-apparel/2025/08/softwear-automation-secures-20-million-in-series-b1-funding-round-led-by-strategic-partnership-with-bestseller/) |
| JENSEN feeders | Operator places two corners in clamps; ~600 sheets/h per operator; Trio up to 1,800/h | VENDOR CLAIM, [Jenfeed Express](https://jensen-group.com/files/Pictures/Produktmodul/Produkte/Jenfeed_Express/Jenfeed_Express_EN.pdf) |
| Kannegiesser FA-X | Garments arrive hanging; belts and blades fold at fixed geometry; 700 / 900 / 1,200 items/h | VENDOR CLAIM, [Kannegiesser](https://www.kannegiesser.com/es/en/products/detail/products/garment/fa-x-900.html) |
| Inwatec THOR separator | Picks one piece from a soiled heap, lifts so it hangs, identifies by RFID/camera; 1,200–1,500 pieces/h; one laundry 1,200–1,400/h with one robot, ≥ 2,000/h with two | VENDOR CLAIM (search summary), [Inwatec](https://inwatec.dk/products/thor-robot-separator) |
| Sewts VELUM | Vision finds the grip point, robot hands corners to a conventional feeder; 500–600 textiles/h average, up to 700 with two cells; payback 1.5–2.5 years | PUBLISHED, [IFR](https://ifr.org/case-studies/intelligent-robots-for-commercial-laundries) |
| Fibersort NIR sorting | Up to 1 piece/s, 1,080 kg/h at 90% efficiency; 4 of 13 sorted fractions miss their own purity threshold (e.g. "100% polyamide" fraction measured 61%) | PUBLISHED, [Interreg fact sheet](https://vb.nweurope.eu/media/9160/wp-t1-extra-fibersort-fact-sheet-accuracy-final-copy.pdf); DERIVED count |
| RFID laundry tags | In use since 1990 (Datamars); portals read up to 500 tags at walking speed; "close to 99–100%" read rate | PUBLISHED / VENDOR CLAIM, [RFID Journal](https://www.rfidjournal.com/machine-learning-aids-rfid-tag-reading-of-textiles) |
| Knitted strain sensors | Gauge factor 3.5 over 10–40% strain, hysteresis | PUBLISHED (search summary), [PMC7767045](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7767045/) |

### Positive and negative evidence from complete products

The industrial evidence is that process-designed machines are **15–40× faster** than AI general manipulation on standard items (DERIVED, `textile_garment_industry` Q4: feeders and folders 600–1,200 items/h, separators 1,200–2,000, AI towel cells 500–700, Dyna ≈ 30/h, research 30–40/h). The negative evidence is the consumer market. Laundroid (Seven Dreamers) filed for bankruptcy on 23 Apr 2019; debt is reported as ≈ US$20M to ≈ 200 creditors or ¥2.2–2.25 bn (unreconciled); planned price ≈ $16,000; reported speed up to 10 min per shirt (search summary) ([TechCrunch](https://techcrunch.com/2019/04/23/the-company-behind-laundroid-files-for-bankruptcy/), [IEEE Spectrum](https://spectrum.ieee.org/is-there-a-future-for-laundry-folding-robots)). FoldiMate (≈ $700–1,000) needed the user to orient and clip every garment and ceased in 2021 ([Wikipedia](https://en.wikipedia.org/wiki/FoldiMate)). The 2026 entrants keep a remote human: Weave Isaac 0 ($7,999 or $450/month; 30–90 min per load; remote specialists make 5–10 s corrections) ([eWeek](https://www.eweek.com/news/weave-8k-laundry-robot-needs-humans/)) and 1X NEO ($20,000; "Expert Mode" teleoperation) ([Notebookcheck](https://notebookcheck.net/1x-neo-household-robot-set-to-launch-by-the-end-of-2026-but-with-a-controversial-catch.1295772.0.html)). Dyna's DYNA-1 claims 99.4% success over 24 h on napkins at 60% of human throughput (VENDOR CLAIM; 700–900 napkins depending on outlet, ≈ 29–37 per hour DERIVED) ([PR Newswire](https://www.prnewswire.com/news-releases/dyna-robotics-unveils-dyna-1-the-first-commercial-ready-robot-foundation-model-offering-fully-autonomous-round-the-clock-dexterity-302441437.html)); napkins are one standard square item, and the metric is "not an industry-accepted benchmark". Even well-funded garment manufacturing (Softwear) went more than seven years without a published production metric.

### What transfers and why

Transfers: a **"reset" action family** copied from separators and feeders (lift one point → hanging state → grasp the lowest point or two corners → lay flat), which turns buried state back into visible state and is one of the three remedies the brief allows; **short-carry or pinned-layer folding**, from manufacturing's tiny, constrained motions, because the project measured hidden error growing with carried distance; **pattern-aware templates** (panels, seams, hems as stiffer, re-identifiable landmarks); a **knit/woven flag and a cloth-on-cloth friction class** as priors; and the industry's **evaluation habits** (items per hour, intervention rate, long unattended runs). The friction point is reinforced by MASTER §16: real cloth-on-smooth-surface static friction for knits is µs ≈ 0.36–0.55, about half of the benchmark simulator's 1.0, so the benchmark may favour layers shearing over a stuck bottom layer (inference). Does not transfer: **bending stiffness from labels** (labels are 37–41% wrong; construction, not fibre, sets bending; and bending is sub-grid at the project's resolution); fibre ID as a route to mechanics (weak link); the Digital Product Passport (not before ~2027–2028 and no mechanics); temporary stiffening for laundry (it applies only to manufacturing). The industry also gives a sobering negative principle: **the item stream is structured upstream** (garments arrive hanging; linen is standard), which a household system cannot assume.

---

## 4. Control engineering, industrial automation and field robotics: constrain, measure the cause, verify before covering

*Source note: `control_automation_fieldrobotics`.*

### What the field knows that DOM lacks

Process industries control materials whose full shape they never estimate. They know which scalar governs failure (web tension, contact force), how to detect a fault from a signal's statistics, how to wrap an untrusted controller with a verified fallback, and how to inspect a layer before it disappears. Field robotics (space, underwater, surgery, meat, wire harness) adds strategies for acting when state is uncertain or hidden.

### Sub-field findings

**Web handling (paper, film, printed electronics).** Roll-to-roll lines constrain the sheet into a low-dimensional state (wrapped on rollers, tensioned between spans), estimate one scalar per span (tension, by Kalman filter or observer), and use web mechanics to set operating limits so that wrinkles never form ([MDPI Algorithms 2019](https://mdpi.com/1999-4893/12/4/86)). One testbed tracked tension within ±0.3 N at 0.1 m/s (PUBLISHED, unverified, [PMC9032348](https://pmc.ncbi.nlm.nih.gov/articles/PMC9032348/)). Wrinkling is a two-stage instability (troughs, then wrinkles needing about two orders of magnitude more compressive stress) ([shareok ICWH 2009](https://shareok.org/handle/11244/321965)). Against transfer: once a fold lies on the table, tension is zero almost everywhere, so tension says nothing about buried layers. The transferable form is **"keep the carried flap taut between two grippers until it lands"**, which bounds its in-plane drift by gripper kinematics and so targets the source of the project's hidden error.

**Composite ply layup (aerospace).** The FlexDraper system pre-shapes a prepreg ply on an underactuated suction-cup grid (pitch ≈ 110 mm), plans a wave-like contact sequence with a fast model checked by finite elements, and measures the cup poses by structured light; tolerance ±2.5 mm on the contour and ±3° fibre angle; the square-wave strategy gave "little to no wrinkling" on P0/90 plies but significantly more on P45/−45, and quality was inspected manually (PUBLISHED, [Robotica](https://vbn.aau.dk/ws/files/331490077/design_of_automated_robotic_system_for_draping_prepreg_composite_fabrics.pdf)). Automated fibre placement inspects each course by laser line profilometry before the next ply covers it; one automated system "correctly identifies and measures 92% of tow ends" with mean error ≈ ±0.13 mm (PUBLISHED, unverified excerpt; DERIVED unit conversion) ([Electroimpact](https://ei.electroimpact.com/WhitePapers/2015-01-2608.pdf)). Laser projectors show ply outlines at ±0.2 mm/m of throw (VENDOR CLAIM, [LAP](https://lap-laser.com/products/cad-pro)). This is the closest industrial answer to buried layers: **log each layer while visible**. It works because tacky prepreg and vacuum pin covered plies; garment layers move, which is exactly where the transfer breaks. The testable combination is "log at covering time" plus "keep the buried layer pinned".

**Process monitoring, fault detection and runtime assurance.** A 2026 RA-L benchmark of autoencoder anomaly detection on 500 Hz force/torque data detected cabling and screwing failures at AUROC > 0.96 (cabling human disturbance and missing plug > 0.99) with 0–182 ms latency, but subtle polishing failures only at 0.14–0.37 and a missing screw at 0.52 (chance); F1 stayed low because thresholds were hard to choose (PUBLISHED, [arXiv 2509.26308](https://arxiv.org/abs/2509.26308)). AUROC (area under the ROC curve) is 1.0 for a perfect detector and 0.5 for chance. Detection works when the anomaly is large relative to nominal force variance; cloth forces are small, so a two-layer grasp may sit in the polishing regime (needs measuring). DLR's skill monitoring flags anomalies by Mahalanobis distance and confidently stopped after 300 ms in a transport example, then looks up or learns a recovery skill ([arXiv 2505.04565](https://arxiv.org/pdf/2505.04565)). Runtime assurance wraps a high-performance controller: **Simplex** switches to a verified fallback near the edge of the safe set; **control barrier functions** minimally modify commands with a QP, and an operational-space version runs above 1,000 Hz with hundreds of constraints ([arXiv 2503.06736](https://arxiv.org/pdf/2503.06736)). The weak point is that they need fresh state with bounded uncertainty, which buried cloth lacks; the safety set must be defined in observable quantities. The project's EnKF already provides calibrated uncertainty, so **"filter spread above threshold → switch to a reveal action"** is implementable in software now.

**Control under uncertainty.** MPC on real cloth works, but the error is dominated by sensing and actuation: Luque et al. measured about 5 cm total error on a 30 × 30 cm cloth with MPC contributing less than 30% (PUBLISHED, [arXiv 2209.05798](https://arxiv.org/pdf/2209.05798)). Koopman-linearised MPC folded real wool and denim with relative fold-area error 0.769–7.23% (PUBLISHED, [arXiv 2605.18373](https://arxiv.org/pdf/2605.18373)). Task-level iterative learning control (ILC) reached 100% success within 10 trials on 7 rope types (PUBLISHED, [arXiv 2602.21302](https://arxiv.org/abs/2602.21302)), but ILC removes only repeatable (bias) error, while the project's hidden error is random scatter and real cloth repeats with up to 118 mm spread (MASTER §0). Dual-arm impedance control with an internal (tension) force holds fabric flat so visual servoing becomes 2-D ([arXiv 2511.21203](https://arxiv.org/html/2511.21203v4)). The lesson: **better control does not fix poor state knowledge**.

**Online identification.** No paper uses plain recursive least squares for cloth stiffness. The nearest methods are online "parametric bias" in a learned dynamics model, which detects material change on a real robot; recursive stiffness-field estimation; concurrent learning; and offline differentiable-simulation identification ([arXiv 2409.15635](https://arxiv.org/pdf/2409.15635), [arXiv 2204.03139](https://arxiv.org/pdf/2204.03139)). The recurring negative finding mirrors the project's own: "it is difficult to accurately estimate parameters that do not contribute much to the change in dynamics". Parameters that govern only buried motion cannot be identified from visible data.

**Task architecture and surgical autonomy.** Behaviour trees (BTs) are a dominant execution formalism; the Fallback node encodes "try A; on failure try recovery B" ([arXiv 2005.05842](https://arxiv.org/pdf/2005.05842)). The STAR surgical robot re-images after every stitch and recommends a new plan if tissue moved more than 3 mm, acts only when a CNN says tissue is at rest (91.52% accuracy ex vivo), and lets the surgeon choose among plans; first-attempt correct placement fell from 83.05% ex vivo to 66.28% in vivo, and STAR was slower than humans (PUBLISHED, [arXiv 2107.01288](https://arxiv.org/pdf/2107.01288)).

**Wire harness (industrial deformable linear objects).** A ribbon-cable assembly cell that uses tilt-and-slide self-alignment "without relying on active sensing or vision" reached 98% insertion but only 86% in the transfer/alignment phase of the flexible part, 83.75% end-to-end (PUBLISHED, [arXiv 2608.06996](https://arxiv.org/pdf/2608.06996)). Model-optimised tactile search programs raised connector-mating success from 49–93% to 88–98% and cut cycle time from 13–18 s to 9–11 s (PUBLISHED, [arXiv 2503.09409](https://arxiv.org/abs/2503.09409)). The weak link is handling the flexible part, as in folding.

**Space, underwater, meat.** Space capture uses repeated light impacts and caging to detumble targets "without precise estimation of the inertial characteristics" ([PMC7805643](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7805643/)): act to make the state irrelevant. Underwater manipulation (Ocean One, OceanOneK, rated 1,000 m, reached 852 m) relies on haptic feedback to a pilot and compliant soft fingers; no grasp-success numbers were found ([Stanford](https://oceanone.stanford.edu/)). Meat deboning is the one production line that sees hidden internal structure, using X-ray plus blade-force feedback; a force-guided lamb hindquarter system "never reached the market" (excerpt, [USQ review](https://research.usq.edu.au/download/3d8adcc7db99090a75e98dd7ccdc0423d43c3f244af86a6713dcdd4ad39e5c2b/9550655/1-s2.0-S0260877423003527-main.pdf)); no yield or accuracy numbers found.

### What transfers and what does not

Transfers, ranked by the note's fit to the bottleneck: software-only and testable now are **log-at-covering priors**, a **Simplex-style supervisor** driven by EnKF spread, and **innovation monitoring** (a CUSUM or EWMA chart on the normalised innovation squared, NIS, to detect tracker or model failure); needing hardware are a **wrist force/torque sensor** for grasp, slip and multi-layer detection (with the low-signal caveat) and a **dual-arm tension hold** until landing. Low fit: more elaborate MPC or Koopman control, laser projection (an evaluation aid), and behaviour trees (necessary plumbing, no accuracy gain). An important limit: innovations come only from visible cloth, which carries less than 1% information about buried motion, so innovation monitoring detects visible consequences of buried failures, not the buried failures themselves.

---

## 5. Biology and human manipulation: probe on purpose, act on surprise, ignore what does not matter

*Source note: `biology_human_manipulation`.*

### What the field knows that DOM lacks

Biology contributes principles, not devices. Humans do not try to know a garment's full state; they expose the cloth, use wide grasps and table contact, probe with purpose-specific movements, react to slip within tens of milliseconds, and correct only deviations that matter to the goal.

### Core principles and numbers

| Principle | Biological evidence (label, source) | Robotic translation | Tried in DOM? |
|---|---|---|---|
| Exploratory procedures (Lederman & Klatzky 1987) | Hand movements fall into stereotyped procedures matched to the property sought (lateral motion for texture, contour following for shape, pressure for hardness); secondary sources disagree on six vs eight procedures ([Cognitive Psychology PDF](https://web.eecs.umich.edu/~stellayu/teach/2023action/papers/1987klatzkyHandMovements.pdf)) | Action library indexed by property: pinch-and-rub → material; squeeze → layer count; trace edge → corner | Edge tracing: ~90% edge grasp ([arXiv 2212.05108](https://arxiv.org/abs/2212.05108)); layer singulation, 180 trials; multi-procedure selection by information gain: not found |
| Slip reflex (Johansson & Westling) | Grip-to-load ratio corrected 74 ± 9 ms after slip onset, about half the minimum voluntary latency (PUBLISHED abstract, [Exp Brain Res](https://link.springer.com/doi/10.1007/BF00236210)) | Incipient-slip detector feeding a fast grip loop outside the planner | GelSlim incipient slip on rigid objects ([arXiv 1810.13381](https://arxiv.org/pdf/1810.13381)); cloth-specific: not found |
| Predictive grip (Flanagan & Wing 1997) | Grip force anticipates self-generated load changes ([J Neurosci](https://www.jneurosci.org/lookup/ijlink/YTozOntzOjQ6InBhdGgiO3M6MTQ6Ii9sb29rdXAvaWpsaW5rIjtzOjU6InF1ZXJ5IjthOjQ6e3M6ODoibGlua1R5cGUiO3M6NDoiQUJTVCI7czoxMToiam91cm5hbENvZGUiO3M6Njoiam5ldXJvIjtzOjU6InJlc2lkIjtzOjk6IjE3LzQvMTUxOSI7czo0OiJhdG9tIjtzOjIyOiIvam5ldXJvLzM1LzMvMTEwNi5hdG9tIjt9czo4OiJmcmFnbWVudCI7czowOiIiO30=)) | Raise grip before a fling or fast lift | Not found for cloth |
| Efference copy / forward-model surprise (Blakemore, Wolpert, Frith 1998) | Predicted self-generated sensation is cancelled; mismatch signals the unexpected ([Nat Neurosci](https://link.springer.com/article/10.1038/2870)) | Use EnKF innovation, normalised by predicted covariance, as the primary failure trigger (cloth left gripper, fold slipped, two plies grasped) | Not found in DOM |
| Optimal cue combination (Ernst & Banks 2002) | Vision and touch weighted by inverse variance; combined variance lower than either ([Nature PDF](https://www.cns.nyu.edu/~david/courses/perceptionGrad/Readings/ErnstBanks-Nature2002.pdf)) | Exactly the Kalman update | **Already in the EnKF**; adds only the requirement that per-cue noise be calibrated and condition-dependent |
| Optimal feedback control / minimal intervention (Todorov & Jordan 2002) | Deviations corrected only when they interfere with the goal; variability builds in task-irrelevant directions ([PubMed 12404008](https://pubmed.ncbi.nlm.nih.gov/12404008/)) | Define cost and accuracy targets only on task-relevant cloth quantities | Not framed this way in DOM (not found) |
| Material learning by experience | Zebra finches prefer stiff string after building a nest ([PMC4043081](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4043081/)); infants match exploration to object properties | Online per-garment adaptation (e.g. EnKF parameter augmentation) | Parametric bias (section 4) |
| Distributed control (octopus) | ≈ 350 million neurons in the arms; brain sets a few parameters, the arm generates the motion (snippet, [Frontiers 2022](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2022.862391/pdf)) | Planner picks a primitive and few parameters; local touch and force feedback shape execution | Soft arms, not cloth |
| Morphology (elephant trunk) | Dorsal folded skin 15% more pliable than ventral ([PNAS 2022](https://ui.adsabs.harvard.edu/abs/2022PNAS..11922563S)) | Textured finger pads for single-ply pinching | Proposed for soft grippers |
| Human grasp diversity (Borràs et al.) | Most robotic cloth work uses one grasp type; wider support along the shoulders needed less acceleration in a mocap study ([arXiv 1906.08202](https://arxiv.org/abs/1906.08202)) | Line contact and table-as-second-finger grasps reduce sag of carried cloth | Taxonomy only |

**Human data.** Flat'n'Fold has 20 participants and 1,212 flattening and folding sequences ([arXiv 2409.18297](https://arxiv.org/pdf/2409.18297)); Verleysen et al. recorded 6.5 hours at a public library. People flatten first, then fold. Data-collection hardware is cheap: UMI is a hand-held GoPro gripper (≈ 70% out-of-distribution success; > 3× faster than teleoperation on cup arrangement) ([arXiv 2402.10329](https://arxiv.org/pdf/2402.10329)); ALOHA is under $20k and ACT learns fine tasks at 80–90% from about 10 minutes of demonstrations ([arXiv 2304.13705](https://arxiv.org/pdf/2304.13705.pdf)); HOMIE claims $500 ([arXiv 2502.13013](https://arxiv.org/abs/2502.13013)); DexCap claims ≈ 3× teleoperation throughput. None measures buried cloth.

### Evidence for and against

For: the principles are well established, and two (edge tracing, tactile layer counting) already work partly in DOM. Against: there is surprisingly little quantitative human-science literature on cloth: no eye-tracking study of folding, no laundry time-and-motion data, no psychophysics of counting fabric layers by touch, no data on how fast adults learn a new garment.

### What transfers and why

The highest-value transfers are **purposeful probing** (exploratory procedures chosen by expected information, with a known noise per probe), **surprise from the forward model** (cheap in the existing EnKF), and **task-relevant observability**: the Gramian says 98% of hidden directions are nearly unobservable, and optimal feedback control says a controller need not observe directions that do not affect the goal; the open question, testable on the project's own data, is how many unobservable directions are task-relevant. A three-loop architecture also follows (predictive feed-forward grip, a ~35–75 ms reflex loop, a slower deliberate loop; the deliberate latency of ~150 ms is DERIVED as "about twice" 74 ms). Inverse-variance fusion adds nothing new because the EnKF already does it; the bottleneck is lack of information, not fusion.

---

## 6. Computing and systems: data movement is solved, compute and calibration are not

*Source note: `computing_software_systems`.*

### What the field knows that DOM lacks

Autonomous driving and large robotics stacks have settled how to move data, schedule loops at different rates, record everything and run learned policies asynchronously. Physics-simulation and estimation libraries offer modularity the project's research code lacks.

### Key numbers

| Area | Fact (label, source) | Meaning for DOM |
|---|---|---|
| Middleware | Fast DDS zero-copy ≈ 0.045 ms per 1 MB message vs ≈ 0.67 ms UDP (PUBLISHED, search summary, [OSRF report](https://osrf.github.io/TSC-RMW-Reports/humble/sony-test-results/ROS-2_Fast-DDS_interprocess_performance-test-result.pdf)); iceoryx2 plotted on a 0–800 ns scale; dora-rs claims "10-17x faster than ROS2 Python" (VENDOR CLAIM, [repo](https://github.com/dora-rs/dora)) | Transport is 0.14% of a 33 ms frame (DERIVED); choose middleware for modularity and replay |
| Real-time kernel | PREEMPT_RT on a Raspberry Pi 5 cut worst-case latency ≈ 88%, to < 225 µs ([arXiv 2604.19275](https://arxiv.org/html/2604.19275)); per-cycle logging caused ≈ 3 ms spikes in a 1 ms ros2_control loop ([issue #808](https://github.com/ros-controls/ros2_control/issues/808)) | Hard real time only for the servo loop, on a separate controller; Windows laptop has no RT kernel (ASSUMED) |
| Cloth simulation | NVIDIA Newton (Apache-2.0, VBD cloth): Franka + cloth ≈ 30 FPS on an RTX 4090, "over 300x faster than GPU-IPC" (VENDOR CLAIM), one-way coupling; monthly releases v1.5.0–v1.8.0 (Aug–Nov 2026) ([GitHub](https://github.com/newton-physics/newton/releases)); MuJoCo Warp flex "experimental", self-collision unsupported in one docs version; Genesis World PBD cloth; GarmentLab (Isaac Sim, 20 tasks) | No engine validated on real stacked cloth; calibration, not speed, is binding (MASTER §16) |
| Estimation libraries | GTSAM (BSD, 4.3 still pre-release); Theseus (PyTorch, batched, GPU, differentiable) ([arXiv 2207.09442](https://arxiv.org/abs/2207.09442v3)); eliminating a linear chain factor graph gives the RTS smoother whose forward pass is the Kalman filter ([arXiv 2605.09073](https://arxiv.org/pdf/2605.09073)) | The EnKF analysis can sit behind a "factor" interface so new sensors become plug-in factors; this does not change the Gramian limit |
| Vision-language-action models (VLAs) | pi0 inference > 8 GB; naive 105.0 ms on an RTX 4090, optimised 27.3 ms ([arXiv 2510.26742](https://arxiv.org/html/2510.26742v1)); GR00T N1.7 on Jetson Thor 125 → 39.9 ms with TensorRT NVFP4 ([tutorial](https://www.jetson-ai-lab.com/tutorials/groot_n17_on_thor/)); OpenVLA ≈ 15 GB bf16 | None fits the 6 GB RTX 4050 alongside the tracker; place a VLA above the estimator as a proposer gated by the estimator's uncertainty |
| Edge compute | Jetson AGX Thor T5000: 128 GB, 273 GB/s, 40–130 W, dev kit $3,499; AGX Orin 64 GB: 204.8 GB/s, $1,999; Orin Nano Super $249; Hailo-10H 40 TOPS INT4, < 2.5 W, price not found; Loihi 2 research-only ([NVIDIA](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor.md)) | Thor ≈ 1.4× the laptop on bandwidth-bound stages (DERIVED; laptop 192 GB/s ASSUMED); no purchase needed until a robot exists |
| Data format | LeRobot v3 (Parquet + MP4, streaming) is the de facto open format; Open X-Embodiment 1M+ trajectories, 22 embodiments ([LeRobot docs](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)) | Store episodes in it with sidecars for ensemble state and hidden ground truth |
| 3-D mapping | nvblox TSDF ≈ 0.2 ms per frame on an RTX 4090 at 5 cm voxels; Gaussian-splatting SLAM 0.78–107 FPS, static scenes ([arXiv 2311.00626](https://arxiv.org/html/2311.00626v2)) | Workspace map only; voxels far coarser than cloth layers |

**The latency budget.** On the laptop, tracker (TAPNext++ ≈ 17 fps, 58.8 ms) plus EnKF (28.6–220 ms per frame) gives a serial **87–279 ms per frame, 3.6–11.4 Hz** (DERIVED from project measurements, `computing_software_systems` Q9). 10 Hz is reachable only at the best EnKF settings; 30 Hz is impossible serially because the tracker alone takes 176% of a 33.3 ms frame. The remedy is **multi-rate execution**: EnKF predict steps at ≥ 30 Hz from the latest estimate and gripper pose, tracker and analysis at 5–10 Hz, servo loop at ~1 kHz on a real-time controller, all joined by timestamped latest-value buffers, the same pattern NVIDIA uses to run ~10 Hz VLA inference into ~30 FPS execution. The split of EnKF cost between forecast and analysis is unknown and needs profiling.

### What transfers and why

Transfers: a bus with recording and replay (ROS 2 or dora-rs), a golden-episode regression suite, runtime monitors (NIS consistency, tracker-confidence collapse, deadline misses), LeRobot-format data, a factor-style measurement registry, and Newton as an offline data generator or diverse ensemble member. Does not transfer: hard real time on Windows, VLAs on 6 GB, TSDF and Gaussian-splatting SLAM for cloth state, and any expectation that a faster simulator or a factor graph fixes the observability limit.

---

## 7. Medical and scientific instrumentation: the radiotherapy architecture transfers, its accuracy does not

*Source note: `medical_scientific_emerging`.*

### What the field knows that DOM lacks

Medicine routinely estimates targets that cannot be seen during treatment, accepts residual error explicitly, and plans around it. It also owns the best through-material tracking technology (EM tracking) and a mature ladder of layer-resolving instruments.

### Radiotherapy surrogate-driven motion models: same problem, different precondition

A respiratory motion model takes surrogate data (skin surface, external markers) as input and predicts internal tumour motion, fitted on pre-treatment data and used during treatment ([McClelland 2013, PubMed 23123330](https://www.pubmed.gov/23123330/)). Accuracy is about 1 mm: MR-guided lung residual error 0.88–1.64 mm ([Eiben 2024](https://boris.unibe.ch/196950/1/Eiben_2024_Phys._Med._Biol._69_055009.pdf)); CyberKnife Synchrony mean radial correlation-model error 1.03 mm ([PMC6595081](https://pmc.ncbi.nlm.nih.gov/articles/PMC6595081)) with p95/p98/p99 of 3.4 / 4.4 / 5.1 mm ([OSTI 22409883](https://www.osti.gov/biblio/22409883)); tracking reduces 3.1–7.6 mm alignment errors to < 1.5 mm (search summary, [PMC2953601](https://pmc.ncbi.nlm.nih.gov/articles/PMC2953601)). Model drift over a course fell from 2.4 ± 1.2 mm with no updates to 1.7 ± 0.8 mm with the most frequent update schedule (search summary). Correlation between a fiducial and the tumour **decays with distance** ([PMC2953601](https://pmc.ncbi.nlm.nih.gov/articles/PMC2953601)), and 80% of tracking models show near-linear internal/external correlation. Brain-shift and liver registration from sparse visible surface correct 59–69% of the shift, with accuracy depending strongly on how much surface is visible (liver TRE 3.4–6.2 mm with 15–25% visible) ([PMC5596210](https://pmc.ncbi.nlm.nih.gov/articles/PMC5596210), [arXiv 2606.17379](https://arxiv.org/pdf/2606.17379)).

The formal mapping (DERIVED in the note) is exact: hidden state = learned function of visible surrogate + previous state + noise, which is what the project's EnKF with ParticleFormer does. The difference is the precondition. Breathing is low-dimensional, quasi-periodic and strongly correlated with the skin; buried cloth, by the Gramian result, is not. The analogue therefore predicts, correctly, that the filter cannot reach radiotherapy accuracy from the surrogate alone. In relative terms the medical systems leave 20–50% (Synchrony) or 31–41% (brain shift) of the untracked error (DERIVED), so the project's ~14% of carried distance is not obviously worse; medicine is not magic, it plans around residual error. What transfers is the **architecture**: intermittent direct re-measurement (Synchrony fires X-rays and refits when predictions drift), safety margins (plan over the uncertainty region, as a planning target volume does), distance-dependent process noise, and a per-session calibration (a quick calibration fold before the task).

### Layer-resolving instruments and surgical tracking

THz, X-ray CT and optical coherence tomography (OCT, 1–2 mm depth, ~5 µm resolution) all resolve layers; each fails speed, cost, range or safety for a robot cell (section 2 table). Air-coupled ultrasound gives total thickness at a point (air-to-solid power transmission only 10⁻³–10⁻⁸, [PMC9919981](https://pmc.ncbi.nlm.nih.gov/articles/PMC9919981)); eddy current needs conductive material. EM tracking is the one surgical technology that sees through cloth (section 2). da Vinci 5 force feedback cut tissue force by up to 43% on the bench and ~20% in 444 thoracic cases ([Intuitive](https://www.intuitive.com/en-us/about-us/newsroom/force-feedback), [Springer](https://link.springer.com/article/10.1007/s11701-025-02781-9)), relevant to gentle grasping only. Metrology and computational imaging do not see under cloth: NLOS imaging needs an optical path around a corner (centimetre resolution, 5 fps) ([Nam et al. 2021](https://re.public.polimi.it/retrieve/e0c31c12-39f4-4599-e053-1705fe0aef77/2021%20-%20Nam%20-%20Low-latency%20time-of-flight%20non-line-of-sight%20imaging%20at%205%20frames%20per%20second.pdf)); consumer SPAD ToF gives ±1 cm-class depth ([PMC8593014](https://pmc.ncbi.nlm.nih.gov/articles/PMC8593014)); fringe projection reaches 60 fps for the visible surface ([arXiv 2401.16171](https://arxiv.org/pdf/2401.16171)).

### What transfers and why

The note's ranking: (1) the reveal / re-measure architecture from radiotherapy (zero hardware cost); (2) instrumented test garments (EM micro-coils, capacitive self-contact grids, liquid-metal strain); (3) THz scan table or micro-CT for offline ground truth of a few static folded states (≥ €100k or facility access); (4) electroadhesive single-ply grasping; (5) tactile, fringe projection, SPAD ToF, polarimetry as local or surface-only aids; (6) radar, NLOS, eddy current, quantum as physics mismatches. The own experiment N12 then constrains item (1): reveals cannot hold buried error to a few centimetres **during** a stroke (section 10), so the X-ray analogue is a check after each fold, not a continuous re-measurement.

---

## 8. Emerging technologies: change the action or instrument the cloth

*Source notes: `medical_scientific_emerging` Q5, `sensing_instrumentation`, `computing_software_systems`, `complete_systems_bottlenecks`.*

The emerging technologies that matter for buried cloth either **change the action** (fewer hidden layers created) or **instrument the cloth** (ground truth). Neither group sees buried cloth in an unmodified garment.

| Emerging technology | Status (label, source) | Role |
|---|---|---|
| Electroadhesive single-ply grasping | Commercial for flat de-stacking (Grabit, VENDOR CLAIM); research on non-flat fabric (EPFL); success on crumpled household garments not found | Prevents ambiguous stacks and multi-layer grasps |
| Custom single-ply grippers with wrist cameras | WBCD 2026 champion: custom 3D-printed single-layer-separation gripper, 22/25 at ≈ 23 s per attempt ([arXiv 2608.10718](https://arxiv.org/abs/2608.10718)) | Task-specific hardware in place of state estimation |
| Neuromorphic tactile sensing | Evetac processes touch online at 1,000 Hz with learned slip detection ([arXiv 2312.01236](https://arxiv.org/pdf/2312.01236)); DAVIS-based incipient slip < 10 ms in 11 experiments ([PMC5856167](https://pmc.ncbi.nlm.nih.gov/articles/PMC5856167/)) | Fast slip and failed-grasp detection |
| Multimodal fingertips | DIGIT 360 (2024): visuotactile, vibration to 10 kHz, temperature, gas ([arXiv 2411.02479](https://ar5iv.labs.arxiv.org/html/2411.02479)) | Layer count, slip, material at the gripper |
| Textile motion capture | Batteryless IMU array on a conductive-fabric bus (preprint Oct 2026, [arXiv 2610.19969](https://arxiv.org/pdf/2610.19969)); capacitive e-textiles (DFKI); capacitive-grid fabrics ([US 11566351](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11566351)) | Test-kit garments that report fold state or self-contact (layer order from inside the cloth) |
| Liquid-metal (EGaIn) sensors | Strain up to ~250%; gauge factor ≈ 0.2–1 ([Wyss](https://wyss.harvard.edu/technology/flexible-embedded-liquid-sensors), [npj Flex. Electron.](https://www.nature.com/articles/s41528-022-00215-2.pdf)) | Fold-location ground truth; low sensitivity, folding is near-zero strain |
| VLA foundation policies with outer loops | LeHome 2026 winner (pi0.5 + auxiliary value heads, best-of-N): 79.63% online success, 1st of 62 teams ([HF 2606.27163](https://huggingface.co/papers/2606.27163)); Weave, Dyna deployments | Proposer above an explicit estimator; none uses explicit 3-D garment state |
| GPU cloth simulation (Newton VBD) | Monthly releases in 2026; no real-cloth accuracy published | Data generation; diverse ensemble member (MASTER §16) |
| Textile NIR validation (NIST NIR-SORT 2.0, March 2026; NIST reference textile, July 2026) | Released ([NIST](https://www.nist.gov/news-events/news/2026/03/nist-releases-nir-sort-20-enhancing-model-validation-textile-feedstock-0)) | Material-ID validation; prior only |
| EU Digital Product Passport | Delegated act planned Q4 2027 | Identity and fibre composition; no mechanics |
| Neuromorphic compute (Loihi 2 / Hala Point) | Research-only, not for sale | Event or tactile preprocessing only |
| Quantum sensing, 4-D printing, metamaterials, soft robotics | Not researched in depth; no source links them to buried-cloth sensing; quantum sensing recorded as not relevant pending evidence | None found |

---

## 9. Evidence from complete DOM systems: grasp errors, not estimation, dominate failures

*Source note: `complete_systems_bottlenecks` (extends the earlier `manipulation_round2.md`).*

Every working research system follows **perceive → make visible → act on visible features → verify**, and passes small, task-specific state between modules (a grasp heatmap, keypoints, a "smooth enough" flag, a confidence scalar, a tactile grasp class). The CoRL 2025 in-air system picks a point only if correspondence confidence exceeds a threshold, otherwise rotates the garment 30° and retries; its GelSight Wedge classifier labels each grasp as success, too little fabric or too many layers at **99.7% / 98.8%** accuracy over 350 grasps and caught 6 empty grasps out of 30; folding succeeded 6/10, with 3 of 4 failures from grasp choice or excess layers ([arXiv 2509.03889](https://arxiv.org/html/2509.03889v1)). Throughput has risen about 10× twice, from 3–6 folds per hour before 2022 to 30–40 (SpeedFolding) to ≈ 54–157 per hour (2025–26 VLAs, partly DERIVED), still an order of magnitude below industrial separators with human-fed folders (DERIVED 9–25×). Competitions (ICRA 2024 Cloth Competition, LeHome 2026, WBCD 2026, RoboCup@Home 2026) are designed so hidden state is irrelevant or easy; their 2026 winners are VLA policies with correction loops plus task-specific hardware, and **none uses explicit 3-D garment state estimation**. No competition scores state estimation or recovery after failure on its own, and the field review concludes that "standardizing test sets and benchmarks remains a significant problem" ([arXiv 2407.01361](https://arxiv.org/html/2407.01361v2)). Both points support the project's SDK direction (see `SYSTEM_BOTTLENECKS.md` for the full bottleneck table).

---

## 10. Own experiments in this round

*Source: `own_experiments.md` (N12, N10) and, for N11, the result file `studies/results/nd_layercount.json` and script docstring, because `own_experiments.md` does not yet record N11.*

| Experiment | Transfer tested | Result | Reading |
|---|---|---|---|
| **N12 reveal rate** (`studies/nd_reveal_rate.py`; dev + test_all, 278 episodes; 10 fps ASSUMED) | Industrial laundry "reset" and radiotherapy intermittent re-measurement, using the measured law hidden excess error ≈ 0.14 × net distance carried | Reveals per minute needed to keep the 90th-percentile buried error under a budget: ~1 cm → 159 (VR start) / 167 (VR-mid); ~2 cm → 74 / 75; **~4 cm → 29 / 29** with 0% / 8% of episodes needing none; **~8 cm → 0 / 0 median, 80% / 90% of episodes need none** [M] | The 1-spacing prediction (1–3/min) was wrong: fold strokes carry buried flaps ~7+ spacings within ~2 s. Reveals cannot hold buried error to a few cm mid-stroke; they are a **between-stroke verification step** (check after each fold), as industry and working robots do |
| **N11 layer-count image** (`studies/nd_layercount.py`; dev) | Textile web transmitted-light inspection / light table, as a perfect per-pixel layer count | 7.9% (VR-mid) / 10.1% (VR start) of hidden particle-frames lay in single-layer regions; projecting them to the nearest multi-layer location changed mean hidden error **+3.0% / +6.0% (worse)** [M] | Fails its go rule (< 2% → layer-count images do not address the buried in-plane error). Tested only as a location constraint on a single-member rollout |
| **N10 through-cloth beacons** (`studies/nd_beacons.py`) | EM-tracker class points (K = 4, 8, 16) always observed inside the full 48-member EnKF | **Running at the time of writing; no result** | Go rule: K = 8 ≥ 15% better on both protocols → worth a hardware test-kit study; < 5% → the filter cannot spread point information into buried patches. Read the final numbers in `own_experiments.md` before using EM tracking as a *measurement* mode (its value as *ground truth* does not depend on N10) |

---

## 11. Cross-field principles

The same handful of principles recurs across unrelated fields. The table states each, the fields that use it, the evidence, and what it means for the project. "Status" says whether the project already does it.

| Principle | Fields and evidence | DOM translation | Status / fit |
|---|---|---|---|
| **Constrain, then sense** | Web lines (rollers, tension); composites (flat plies on known moulds); laundry (clamps, hanging); wire harness (self-aligning tilt-and-slide, 98% insertion, [arXiv 2608.06996](https://arxiv.org/pdf/2608.06996)); Softwear (vacuum and roller tables) | Canonicalise first; hold carried flap taut; fold against a fixture edge; suction table; pin the buried layer | Not done; attacks the drift source; testable in simulation |
| **Remove hidden state instead of estimating it** | Sewbo PVA (< $0.10 per shirt); singulation by gravity; "find two corners and clamp"; standardised items; FoldiMate (user pre-clips); industrial folders (fold geometry set by mechanism) | Visibility-first deployment pipeline (architecture A1/A5 in `COMPLETE_DOM_ARCHITECTURE.md`) | Supported by every successful industry; household items cannot always be standardised |
| **Measure the cause, not the shape** | Web tension (one scalar per span); wrinkle thresholds; force signatures for failure; meat deboning blade force | Grip force, span tension, tactile layer count, suction pressure as observations | Partly (gripper poses only today) |
| **Inspect each layer before it is covered** | Automated fibre placement profilometry; FlexDraper scan before release | "Log at covering": freeze a region's estimate when it is covered | Untested; works only if the covered layer does not move (composites pin it) |
| **Intermittent re-measurement and refit** | Radiotherapy (X-ray checks, refit on drift; 2.4 → 1.7 mm with more frequent updates); STAR re-images after every stitch | Reveal or verify after each fold stroke, triggered by filter spread or drift | N12: between-stroke, not mid-stroke |
| **Plan with a margin over the uncertainty** | Radiotherapy planning target volume | Choose grasps and folds that succeed over the EnKF's 90% region | Not done; needs the calibrated spread the EnKF already has |
| **Reject path and verify after act** | Industrial folders skip misaligned items into a reject basket; Inwatec X-ray rejects foreign objects; tactile grasp check 98.8–99.7% | Behaviour-tree Fallbacks: verify single ply, regrasp, flatten and retry | Not done (no robot) |
| **Human at the hardest step** | JENSEN human-fed feeders 1,200–1,500/h vs ≤ 600/h automatic; Weave remote 5–10 s corrections; 1X Expert Mode; STAR surgeon picks the plan; autonomy levels 0–5 | Supervised-autonomy mode in the SDK; declare which steps are autonomous | Not done; cheap to declare |
| **Act to make the state irrelevant** | Space caging and repeated impacts; compliant underwater fingers; fling and rotate in cloth robots | Fling, shake, rotate, drag, hang as reveal actions | Reveal primitives in research systems |
| **Wrap the performant controller with a verified fallback** | Simplex, control barrier functions (> 1 kHz) | Uncertainty above threshold → conservative "flatten and re-observe" | Implementable in software now |
| **Act on surprise** | Efference copy; Mahalanobis skill monitoring; statistical process control (CUSUM/EWMA) | NIS chart on EnKF innovations as the failure trigger | Innovations computed but not used this way; detects only visible consequences |
| **Spend accuracy only where the task needs it** | Optimal feedback control / minimal intervention | Task-relevant observability analysis | Open question, testable on own data |
| **Multi-rate execution** | Biology (feed-forward, ~74 ms reflex, slower deliberation); VLA chunking (~10 Hz inference → ~30 FPS); RT servo loops at 1 kHz | EnKF predict ≥ 30 Hz; tracker and update 5–10 Hz; servo on an RT controller | Not done; required because the serial budget is 3.6–11.4 Hz |
| **Inverse-variance fusion** | Ernst & Banks; Kalman filtering everywhere | — | **Already in the EnKF**; the lesson is only to calibrate per-cue noise by condition |
| **Learn across repetitions** | ILC (rope 100% within 10 trials); connector program optimisation (49–93% → 88–98%); RECAP / DAgger / causal data recollection | ILC on visible fold quality; outer data loops | Removes bias only; the project's hidden error is random |
| **Better control does not fix poor state knowledge** (negative) | MPC < 30% of a 5 cm real-cloth error; STAR 83% → 66% phantom to in vivo | Invest in state knowledge and process design, not controller sophistication | Consistent with the project's tracker-dominated error budget |

---

## 12. Fields searched and deprioritised

| Field or technology | Why deprioritised (evidence) |
|---|---|
| mmWave / 60 GHz radar | Range resolution 3.75 cm vs 0.3–3 mm plies (9–125× too coarse, DERIVED); fabric reflects weakly (coefficient ≈ 0.029); no 2024–2026 sensor with materially wider bandwidth or a cloth-layer result found |
| UWB and RFID localisation | < 10–30 cm accuracy, coarser than the hidden error; UWB tags need battery and board; retail RFID gives one point per garment |
| Fibre Bragg grating shape sensing | One-dimensional curve; tip error < 2.5% of length; glass fibres incompatible with near-zero-radius creases (ASSUMED) |
| X-ray and CT in the loop | Hours per scan, shielded cabinet, low contrast on low-Z textiles; kept only as offline ground truth |
| THz in the loop | ≥ €100k, raster scanning (≈ 6–25 s per garment DERIVED), short focal distance; no study on loose folded garments; water absorption unverified |
| NLOS / SPAD imaging | Needs an optical path around a corner; buried cloth has none; centimetre resolution |
| Eddy current | Needs conductive material |
| Quantum sensing (e.g. NV magnetometry) | No evidence of relevance; EM tracking already covers the magnetic-marker case at ~1 mm |
| Capacitive proximity sensing of fabric | Degrades on low-dielectric targets; senses a body through cotton |
| Gecko adhesives, freeze grippers, Bernoulli alone | Very low force on fabric; wetting; low reliability |
| Neuromorphic compute | Research-only (Loihi 2); only event or tactile preprocessing |
| Humanoid platforms | No cloth-specific capability over fixed bimanual arms; laundry demos without statistics (Tesla Optimus 2024 "cannot yet do this autonomously") |
| Gaussian-splatting SLAM, TSDF mapping | Static-scene methods; 5 cm voxels; workspace map only |
| Fibre-label lookup and NIR fibre ID for mechanics | Labels 37–41% wrong; construction, not fibre, sets bending; bending sub-grid at our resolution |
| Sophisticated MPC / Koopman control | Error budget dominated by perception (MPC < 30%) |
| Event, polarisation, thermal cameras | Visible surface only; no fabric shape-from-polarisation or fabric thermal-trace study found |
| EU Digital Product Passport | Not before ~2027–2028; no patterns or mechanics proposed |
| 4-D printing, metamaterials, soft robotics (beyond grippers) | Not researched in depth; no source links them to buried-cloth sensing |
| Spider silk, insect and weaver-bird manipulation; dough handling | Searched; no sources found within budget |

---

## 13. Coverage gaps by note

| Note | What it could not find or verify |
|---|---|
| `hardware_mechanisms` | Holding force in N on fabric for any commercial gripper (Schmalz, Grabit, OnRobot, Zimmer, SoftRobotics); prices for all grippers except the reported $100k Stackit robot; EPFL electroadhesion voltage/force/success (PDF not opened); differential-pressure singulation success rates (paywalled); motor current as a cloth contact sensor (no source); Sewbo/Siemens cycle times; Cevotec, Airbus, Profactor, Fraunhofer IFAM specs; SoftWear throughput; industrial folder reject rates; Kannegiesser folder throughput; suction-table and folding-board specs; Jensen prices; GELLO/UMI primary BOMs; Franka, xArm, ALOHA 2 prices; lead times for any platform; cloth-specific compliant hands; any study measuring the effect of single-ply grippers or fixtures on 3-D state-estimation error |
| `sensing_instrumentation` | Prices of EM trackers, event, polarisation, SWIR and thermal cameras, DIGIT 360, AnySkin, XELA, Contactile; Aurora field-generator volume; Polhemus accuracy and sensor size; any study of EM coils sewn into garments; effect of coil cables on drape; passive magnetic-marker tracking for cloth; IMU-textile accuracy; ClothPose magnetic figure source (403); per-fabric transmission per ply; any published backlit ply-counting system; THz and X-ray prices and regulation; 77–81 GHz fabric attenuation; GelSight Mini resolution; structured-light/ToF artefacts on fabric; fabric polarisation and thermal studies; no published experiment combining any instrument with a cloth state estimator |
| `textile_garment_industry` | Open tables of bending length, KES B or friction (MIU) per fabric class; R²/RMSE for predicting bending from label data; Cusick drape, FAST, wrinkle-recovery and cloth-on-cloth friction values; DXF-AAMA format details; any public dataset pairing real garment patterns with measured mechanics; Softwear production data; automated ply-separation numbers; JENSEN folder rates; Evolution Spider mechanism; Kannegiesser recognition mechanism; Weave autonomy rate; Dyna on varied garments; Chicago Dryer, Girbau throughputs; Fibersort/TOMRA costs; per-item NIR accuracy; dark-dye NIR limit (unsourced there); RFID localisation through stacks; garments that sense their own fold state; whether friction class predicts buried drift (untested) |
| `control_automation_fieldrobotics` | Full-text R2R tension accuracy; web-handling observers on robot-held garments; Electroimpact 2017 paper (DNS failure); wrinkle-detection rates; FlexDraper cycle times; force/torque anomaly detection on cloth; Simplex or CBF on deformable objects; classical ILC on cloth folding; tension setpoints for dual-arm fabric control; RLS for cloth; online identification accuracies; BT recovery success rates; underwater grasp numbers; X-ray deboning yield; RemoveDEBRIS tether data; SPC literature with numbers; dough handling; F/T sensor, line-laser and structured-light costs |
| `biology_human_manipulation` | Eye tracking during cloth folding; regrasp/shake frequencies; laundry time-and-motion data; human psychophysics of counting fabric layers by touch; end-to-end GelSight slip-to-grip latency; KES softness equation coefficients; primary impedance-modulation source; DOM use of forward-model innovation; adult learning time for new garments; operator learning curves; spider, insect and weaver-bird manipulation; primary Sumbre 2006 text; UMI cost; Open-TeleVision numbers; cross-rig comparison for cloth |
| `computing_software_systems` | Isaac ROS NITROS latency; Drake/LCM; independent dora-rs vs ROS 2 benchmark; ROS 2 Lyrical details; Taichi status; SAPIEN/ManiSkill3 cloth; SoftGym successors; Newton cloth throughput on consumer GPUs; Ceres, JAX filter libraries, iSAM2 timing; any EnKF inside GTSAM/Theseus; Theseus 2026 maintenance; VLA latency on a 6 GB GPU; VLA evaluation with hidden-state metrics; Gemini Robotics latency and licence; Apple, AMD, Intel NPU specs; SpiNNaker2; Thor lead time; Hailo price; fleet-learning systems; RGB-D storage cost; dynamic Gaussian splatting for cloth; runtime-verification frameworks; cloth-robot MTBF/intervention statistics; RTX 4050 bandwidth source; D455 capture latency; EnKF forecast/analysis cost split |
| `medical_scientific_emerging` | McClelland 2013 pooled accuracy; Synchrony X-ray update interval; error as a fraction of motion amplitude (only derived); THz, OCT or radar on loose folded garments; moisture effects; prices of THz systems, TI radar boards, micro-CT; NDI Polaris and intra-operative ultrasound specs; EM micro-sensors in cloth (not searched in depth); fabric fringe-projection accuracy; polarimetric and light-field cloth studies; electroadhesion success on crumpled garments; Aurora and Grabit prices; soft robotics, 4-D printing, metamaterials |
| `complete_systems_bottlenecks` | Time per garment for the CoRL 2025 system; TCAM failure taxonomy and other teams' scores; RoboCook numbers; hardware cost of any research system; ClothCode system results; third-party success rates for any commercial folder; Weave and 1X intervention rates; whether 1X NEO shipped; Laundroid per-garment time and FoldiMate shutdown reason from primary sources; THOR mechanism and industrial prices; full LeHome and WBCD leaderboards; RoboCup@Home laundry details; 2025–26 Cloth Competition follow-up; industry deployment-failure data; the PMC12921407 review (blocked); no ablation of VLA alone vs VLA + explicit 3-D state; no quantified gating on vs off |
| `own_experiments` | N10 result (running); N11 not yet recorded in the note |

---

## 14. Where the notes disagree with the synthesis spine or with each other

The spine (`SYNTHESIS_SPINE.md`) is consistent with the notes on all its main claims. The differences below are stated so that later documents do not repeat them silently.

| Item | Spine | Notes / data | Resolution |
|---|---|---|---|
| Transillumination as a lead for ordinary garments | Spine lists N11 for writers to check | `sensing_instrumentation` calls it the "strongest new candidate"; own N11 result: +3.0% / +6.0% error (worse) | **Contradiction**: in the tested form, the own result overrides the note; demoted to "poor fit" pending a full measurement-model test |
| N10 and N11 results | "see own_experiments.md" | `own_experiments.md` lists N10 as RUNNING and has no N11 entry | Taken from the result file; N10 pending |
| FoldiMate closure date | 2021 | "July 2021" (`complete_systems_bottlenecks`) vs "Aug 2021" (`textile_garment_industry`) | Year agrees; month unresolved |
| Laundroid debt | ~$20M | ≈ $20M to ≈ 200 creditors vs ¥2.2–2.25 bn, both attributed to Teikoku Databank | Unreconciled |
| Dyna napkin count | ~30/h | 700, 800, 850 or 900+ napkins in 24 h depending on outlet (≈ 29–37/h DERIVED) | Range, VENDOR CLAIM |
| Weave price | $7,999 | `hardware_mechanisms` says "$8,000 up front" | Same product, rounding |
| Radar coarseness | 10–100× | 40–100× (`sensing_instrumentation`), 9–125× (`medical_scientific_emerging`, depends on ply thickness ASSUMED) | Range depends on the ASSUMED ply thickness |
| EPFL electroadhesive fingers venue | — | IROS 2021 (`hardware_mechanisms`, DOI 10.1109/IROS51168.2021.9636095) vs ICRA 2021 (`medical_scientific_emerging`) | The DOI indicates IROS |
| ReSkin cost | — | "< $30 per skin" (`sensing_instrumentation`, from the ReSkin paper via search summary) vs "cost NOT FOUND" (`hardware_mechanisms`, which checked the layer-counting paper only) | Not a conflict: different source papers |
| Touch "~98%" layer count | Spine uses 0.999 / 0.866 / 0.478 | Brief's "~98%" is DenseTact 98.2% on one silk handkerchief (MASTER §16) | Narrow-test figure; per-class ReSkin numbers are the general ones |
| Unitree G1 price | — | $16K base (Unitree page) vs $13.5k–$54.9k (roundup) | Sources conflict |
| Mobile ALOHA cost | — | $32k (paper) vs $7,000 (one article, judged unreliable) | Use $32k |

---

## Conclusion

The interdisciplinary search changes the project's question more than its answer. The answer, that cameras cannot recover buried cloth, now has independent support from every field that handles limp material at scale: none estimates buried layers, all of them arrange never to need to, and the only instruments that measure buried points live inside the cloth. What changes is where the project's effort pays. For deployment, the useful borrowings are process and supervisory ideas (constrain the cloth, verify after each fold, trigger reveals from the filter's own uncertainty, act on surprise, keep a reject path and a human fallback) plus hardware that stops ambiguous stacks forming (single-ply grippers, tactile layer count). Two tempting shortcuts failed or weakened on inspection: the radiotherapy analogy transfers its architecture but not its accuracy, and the cheapest whole-garment sensor found, a backlit layer-count image, did not reduce hidden error even when perfect, in the form tested.

For the testing SDK, the search exposes an empty niche: nobody measures buried cloth in real folding. An EM-instrumented test garment with UV-marked visible points, a multi-view rig and task-level metrics (items per hour, interventions, recovery) would give the field its first real hidden-state ground truth and the first way to validate a cloth simulator on stacked cloth, which every simulator in the literature lacks. Its cost and lead time are the main unknowns (no tracker price was found), and N10 will show whether the same coils are also worth using as a live measurement. The concrete next steps, costs and pre-registered experiments are in `ENGINEERING_FEASIBILITY.md` and `CROSS_DISCIPLINARY_EXPERIMENTS.md`; the technology-by-technology detail is in `TECHNOLOGY_DISCOVERY.md`.
