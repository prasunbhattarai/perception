# Medical, scientific and emerging instrumentation for objects that cannot be fully observed — transfer to DOM (buried cloth under folds)

Researcher notes, 3 Dec 2026. Scope: medical imaging reconstruction, surgical navigation, metrology / computational imaging,
NDT of layered sheets, emerging technologies. All numbers are PUBLISHED with a source unless marked DERIVED (calculation
shown) or ASSUMED. "Not found" means I searched and found no open primary source. Search budget was limited (~30 calls), so
several items are thinner than others; gaps are listed explicitly.

Reference facts from the brief used for "fit" judgements: buried-cloth motion is ~unobservable from the camera (98% of
hidden directions get <1% of direct-observation information); hidden error ~14% of carried distance, random-type; layer
order ambiguous in 26–85% of multi-fold states; fabric layers 0.3–3 mm.

---

## Q1. Is the radiotherapy "surrogate-driven internal motion model" a formal analogue of the buried-cloth problem, and what accuracy does it achieve?

### Takeaway
Structurally yes — it is the same estimation problem (hidden state = f(observed surrogate), fitted on data where the hidden
state was briefly measured directly, then run open-loop on the surrogate). But it works in medicine (≈1–2 mm mean error,
i.e. it removes roughly 60–80% of untracked error) only because breathing is low-dimensional, quasi-periodic and strongly
correlated between skin and tumour, and because the clinical systems re-measure the hidden target with X-ray during
treatment and re-fit. Buried cloth fails the correlation precondition (our Gramian result), so the transferable lessons are
the *architecture* (periodic direct re-measurement + model refit + safety margins + "correlation decays with distance"),
not the accuracy.

### Cited Findings
**Definition / architecture**
- A respiratory motion model "takes some surrogate data as input and produces a motion estimate as output"; the standard
  review is McClelland et al., "Respiratory motion models: A review", Medical Image Analysis 17(1), 2013 — [PubMed 23123330](https://www.pubmed.gov/23123330/); [KCL record](https://kclpure.kcl.ac.uk/portal/en/publications/7db32ad6-83d0-4901-b7ab-da875de6fe8a).
- Standard pipeline: image registration estimates motion from dynamic images, then a *correspondence model* is fitted
  between that motion and the surrogate signals; it is built on pre-treatment data and then used to predict internal motion
  from the surrogate during treatment — [Eiben & Tran 2020, Biomed. Phys. Eng. Express 6 045015](https://discovery-pp.ucl.ac.uk/10098404/8/Eiben_Tran_2020_Biomed._Phys._Eng._Express_6_045015.pdf); [McClelland et al. 2017 PMB](https://discovery-pp.ucl.ac.uk/id/eprint/1542262/1/McClelland%2Bet%2Bal_2017_Phys._Med._Biol._10.1088_1361-6560_aa6070.pdf).
- Most correspondence models are simple linear or polynomial models fitted by ordinary least squares — as reported in
  [arXiv 2603.22123 (Biophysics-enhanced neural representations for respiratory motion)](https://arxiv.org/pdf/2603.22123), citing McClelland 2013.
- A "generalized framework" unifies image registration and motion-model fitting into one optimisation and can be fitted
  to partial image data (e.g. single 2-D slices) instead of full images — [PMC5763581](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5763581/).
  (Formally this is the same as our filter: fit a dynamical/correspondence model directly to partial observations.)

**Accuracy (all PUBLISHED)**
- MR-guided lung, Eiben et al. 2024 PMB 69 055009: residual model error 1.07 / 0.91 / 0.88 mm (SI/AP/LR) on model-building
  data and 1.64 / 1.32 / 1.33 mm on application data; simulated case with largest motion: mean deformation-field error
  1.13 mm — [Eiben 2024](https://boris.unibe.ch/196950/1/Eiben_2024_Phys._Med._Biol._69_055009.pdf).
- 2-D cine-MR surrogates, 8 lung patients: mean error ≈0.80 mm (sagittal, PCA surrogates); ≈1 mm (coronal) for all signals
  except the skin signal — [Tran et al. 2020](https://discovery-pp.ucl.ac.uk/10098404/8/Eiben_Tran_2020_Biomed._Phys._Eng._Express_6_045015.pdf).
- XCAT phantom: tumour error 3.9 mm without vs 0.7 mm with the surrogate-driven model — [Eiben AAM, MR-guided lung RT](https://discovery.ucl.ac.uk/10080108/9/Eiben_Geometric%20accuracy%20of%20surrogate-driven%20respiratory%20motion%20models%20for%20MR-guided%20lung%20radiotherapy_AAM.pdf).
- Surface-surrogate model across fractions: mean deviation model vs measured tumour 1.9 mm (other surrogates 2.0–3.0 mm);
  skin-surface mapping model 1.29 mm; model drift over a treatment course: radial error 2.4 ± 1.2 mm with no updates vs
  1.7 ± 0.8 mm with the most frequent update schedule — [PMC8425865](https://pmc.ncbi.nlm.nih.gov/articles/PMC8425865), [PMC11075991](https://pmc.ncbi.nlm.nih.gov/articles/PMC11075991), [PMC3695968](https://pmc.ncbi.nlm.nih.gov/articles/PMC3695968), [PMC7906954](https://pmc.ncbi.nlm.nih.gov/articles/PMC7906954) (search-result summaries; individual attribution among these four not verified page-by-page).
- CyberKnife Synchrony (external IR LED markers → internal fiducials, correlation model built before each treatment):
  mean radial correlation-model error 1.03 (0.37) mm in a single-fiducial liver study — [PMC6595081](https://pmc.ncbi.nlm.nih.gov/articles/PMC6595081);
  liver log-file 95th/98th/99th percentile radial correlation errors 3.4 / 4.4 / 5.1 mm — [OSTI 22409883](https://www.osti.gov/biblio/22409883);
  lung aggregate 95% error 6.9 mm SI, 4.6 mm AP, 3.5 mm lateral — [OSTI 22098552](https://www.osti.gov/biblio/22098552);
  80% of tracking models show near-linear internal/external correlation with tracking errors <2.2 mm — [Acta Oncologica](https://medicaljournalssweden.se/actaoncologica/article/download/24459/28693/74963).
- Synchrony: beam–target RMS alignment errors of 3.1–7.6 mm without tracking were reduced to <1.5 mm with tracking;
  correlation-model RMSE sub-mm — [PMC2953601 / PMC3298561 search summary](https://pmc.ncbi.nlm.nih.gov/articles/PMC2953601).
- The model is checked and updated during treatment by acquiring additional X-ray images, and should be refreshed when
  predicted fiducial positions systematically drift from measured ones — [PMC2974817](https://pmc.ncbi.nlm.nih.gov/articles/PMC2974817); [PMC3298561](https://pmc.ncbi.nlm.nih.gov/articles/PMC3298561).
- Correlation between an implanted lung fiducial and the tumour deteriorates with increasing distance between them —
  [PMC2953601](https://pmc.ncbi.nlm.nih.gov/articles/PMC2953601).
- Adding uncorrelated noise to external-marker inputs degraded correlation models by 16% (PLS) and 57% (OLS) across 167
  fractions — [OSTI 22056218](https://www.osti.gov/scitech/biblio/22056218).

**Close medical cousins: biomechanical models driven by sparse visible surface (brain shift, liver)**
- Brain shift, sparse cortical-surface data driving a biomechanical model: error for shifts >3 mm reduced 5.7 ± 2.6 →
  2.3 ± 1.1 mm (59% correction); DBS case: 8.2 ± 2.2 → 2.7 ± 1.1 mm (~67%); linear-elastic model + laser range scan,
  11 patients: prediction error 1.62 ± 0.22 mm, compensation 69.2 ± 5.3%; atlas-based inverse model: shifts 2.5–21.3 mm
  corrected to 0.7–4.0 mm — [PMC5596210](https://pmc.ncbi.nlm.nih.gov/articles/PMC5596210), [PMC7965704](https://pmc.ncbi.nlm.nih.gov/articles/PMC7965704), [PMC3819812](https://pmc.ncbi.nlm.nih.gov/articles/PMC3819812), [PMC5549265](https://pmc.ncbi.nlm.nih.gov/articles/PMC5549265) (search-result summaries).
- Liver (laparoscopy) sparse-data challenge: 112 intraoperative data patterns from 4 deformed poses of a silicone phantom,
  scored by target registration error (TRE) — [JMI 11(1) 015001](https://doi.org/10.1117/1.jmi.11.1.015001). Recent methods:
  mean TRE 3.42 mm ([arXiv 2506.08048](https://arxiv.org/pdf/2506.08048)); MeiBRD 3.56 mm (random scenarios) rising to 5.43
  and 6.17 mm in harder settings, with visible surface covering ~15–25% of the liver — [arXiv 2606.17379](https://arxiv.org/pdf/2606.17379).
  Surface-data extent affects registration accuracy — [PMC4057359](https://pmc.ncbi.nlm.nih.gov/articles/PMC4057359).

### Inferences
- **Formal mapping (DERIVED, my construction):** radiotherapy: hidden tumour x(t) = f(s(t)) + ε, s = skin/marker signal,
  f fitted on a pre-treatment 4-D scan, intermittently re-fitted with X-ray. Our system: hidden cloth x_h(t) = F(x_v(t),
  gripper(t), x_h(t−1)) + ε, F = ParticleFormer, x_v = tracked visible points. Same class (state estimation via a learned
  correspondence/dynamics model). The difference is the precondition: Synchrony's success rests on near-linear,
  high-correlation, ~1-DOF periodic motion (80% of models near-linear). Our Gramian shows the opposite for buried cloth.
  So the analogue predicts — correctly — that our filter cannot reach "radiotherapy" accuracy from the surrogate alone.
- **Relative accuracy (DERIVED):** Synchrony 3.1–7.6 mm → <1.5 mm ⇒ residual ≈ 20–50% of untracked error; brain shift
  residual ≈ 31–41% of shift (100−59..69%). Our hidden error ≈14% of carried distance is not obviously worse in relative terms
  than these medical systems; the medical systems are not magic, they accept residual error and plan around it.
- **Transferable engineering principles (not accuracy):**
  1. *Intermittent direct re-measurement + refit*: Synchrony fires X-rays periodically and re-fits when drift appears; error
     fell from 2.4 to 1.7 mm with more frequent updates. DOM analogue: schedule cheap "reveal" actions (lift/peek/shake a
     corner, wrist-camera glance, touch probe) and treat them as the X-ray; trigger them when the filter's predicted vs
     observed visible points drift systematically.
  2. *Margins instead of exact estimates*: radiotherapy plans a PTV margin around the uncertain target. DOM analogue: plan
     grasps/folds that remain correct over the filter's 90% uncertainty region (we already have calibrated uncertainty).
  3. *Correlation decays with distance from the surrogate*: matches our observation that only cloth near the gripper is
     informative; supports a distance-dependent process-noise model.
  4. *Patient-specific model per session*: an analogue is a per-garment, per-episode quick calibration fold before the task.
- The medical literature is sparse-surface → hidden-volume with a *biomechanical* prior (FEM), whereas our model is learned.
  The brain/liver evidence (60–70% correction) suggests physics priors help when the visible surface is mechanically coupled
  to the hidden region; buried cloth layers are only weakly coupled (sliding contact), so the expected gain is lower.

### Gaps
- No pooled accuracy figure from McClelland 2013 (full text not retrieved).
- Synchrony X-ray update interval (minutes) not found in an open source.
- I did not find a radiotherapy study reporting error as a fraction of motion amplitude directly; the percentages above are
  my derivations.

---

## Q2. Can any through-material imaging resolve fabric layers 0.3–3 mm thick in a stack at useful speed and safety for a household/lab robot?

### Takeaway
Physically, yes for terahertz (THz-TDS resolves ~0.1 mm paper sheets, 28 of 30 layers) and X-ray micro-CT (≈20 µm voxels in
compacted fabric stacks), but both fail the robot constraints: THz is ≥€100k, raster-scanned (fast systems ~10⁴ px/s ⇒
seconds-to-tens-of-seconds per garment) and short-range; CT takes hours and needs a shielded cabinet. Low-cost 60 GHz radar
sees *through* fabric but its range resolution (~3.75 cm for 4 GHz bandwidth) is 10–100× too coarse to separate layers. OCT
resolves layers but only to 1–2 mm depth. No through-material option is deployable on a household robot today; a lab
fixture (THz line scanner over a table) is the only conceivable one and is expensive.

### Cited Findings — per-technology blocks

#### T1. Terahertz time-domain spectroscopy / imaging (THz-TDS) of layered sheets
- **Name / source:** Layer-resolving THz-TDS of a 30-sheet paper stack, Science Advances 2023 — [PMC10550239](https://pmc.ncbi.nlm.nih.gov/articles/PMC10550239); multilayer composite thickness by THz-TDS (≈200 plies, ~50 µm) — [Palka et al., J Infrared Millim THz Waves](https://link.springer.com/article/10.1007/s10762-015-0156-6); sub-Rayleigh multilayer thickness via FMCW mm/THz — [PMC6767092](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6767092/).
- **Original field:** NDT of composites, coatings, art/document analysis.
- **Principle:** sub-ps THz pulse reflects at every refractive-index boundary; time-of-flight between echoes gives layer
  positions; most textiles/paper are semi-transparent at THz.
- **Maturity class:** 3 (industrial NDT), 5 for DOM.
- **DOM problem:** layer count and buried-layer depth/position under a fold; layer order.
- **Published specs:** Teraview THz-TDS, 4 THz bandwidth, 1 THz centre, 23 fs time resolution, 15 waveforms/s, 0.2 × 0.25 mm
  scan steps; 30 sheets × 100 µm paper → 28 layers extracted (last two shadowed by metal backing); first-layer echo ≈3.5% of
  reference; peak finding to ≈ −6 dB SNR; conventional methods failed after layer 16 — [PMC10550239](https://pmc.ncbi.nlm.nih.gov/articles/PMC10550239).
  Speeds: conventional pixel-by-pixel ≲10 px/s; ASOPS >10,000 px/s (SNR >100); line scanner 2,320 px/s; handheld PHASR 2,000
  traces/s — [Laser Focus World](https://www.laserfocusworld.com/detectors-imaging/article/14169462/kilohertz-pixel-scanning-rates-meet-terahertz-spectroscopic-imaging); [arXiv 2005.04943](https://arxiv.org/pdf/2005.04943); [Advantest](https://www3.advantest.com/products/terahertz-spectroscopic-imaging-systems/terahertz-wave-spectroscopy-and-imaging-analysis-platform) (1 ms/scan high-speed mode).
  Cost: Fraunhofer HHI TeraWave "price starting from 100.000 Euro" — [Fraunhofer HHI](https://www.hhi.fraunhofer.de/en/departments/pc/technologies-and-solutions/terahertz-sensors-and-systems/terawave-time-domain-spectrometer.html). Other prices: not found.
- **DERIVED:** axial resolution ≈ c/(2B) = 3e8/(2·4e12) = 37.5 µm in air; in fabric with n≈1.4 (ASSUMED, from permittivity ≈2
  at 60 GHz below) ≈27 µm → layers 0.3–3 mm are ≥10× above resolution. Garment 50 × 50 cm at 2 mm pixels = 62,500 px → ≈6 s at
  10⁴ px/s; at 1 mm pixels ≈25 s (excluding motion of the stage/garment).
- **Evidence for/against transfer:** Positive: paper is a close proxy for thin fabric layers; ply-level thickness recovery in
  ≈200-ply fibre composites. Negative: shadowing by low-transmissivity layers, pulse overlap for thin layers, multiple
  reflections growing with depth (same paper); no study found on *loose, folded, air-gapped garments*; water strongly absorbs
  THz (not verified here — gap) so damp laundry is doubtful.
- **Limitations:** raster scanning, short focal distances (18 mm lenses in the paper), cost ≥€100k, no published DOM attempt.
- **Fit:** attacks the real bottleneck (direct measurement of buried layers) — but only as a lab fixture (e.g. scan table
  under/over the cloth), not on-gripper. Could serve as a *ground-truth instrument* for building a real stacked-cloth dataset
  (which the brief says does not exist) — that is the most plausible use.

#### T2. Low-cost mm-wave FMCW radar (60–64 GHz, e.g. TI IWR6843)
- **Source:** [TI IWR6843 product page](https://www.ti.com/product/IWR6843) (60–64 GHz, 4 GHz continuous bandwidth; TI notes a newer
  version exists, IWRL6844); [Acconeer radar handbook](https://acconeer-python-exploration.readthedocs.io/en/latest/handbook/radar_principles.html).
- **Principle:** FMCW ranging; every permittivity boundary reflects.
- **Maturity:** 2 (people sensing, robotics), 5 for cloth layers.
- **Published:** textile relative permittivity ≈2 at 60 GHz, reflection coefficient ≈0.029 at an air boundary; semi-transparent,
  usable "behind clothing" — [Acconeer](https://acconeer-python-exploration.readthedocs.io/en/latest/handbook/radar_principles.html). Mm-waves penetrate clothing — [US 7773205](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7773205); 232–268 GHz penetrates cotton, wool, leather, transmission depends on material, thickness, moisture — [Glasgow eprint 298427](https://eprints.gla.ac.uk/298427/1/298427.pdf). Price: not found in scraped TI page.
- **DERIVED:** range resolution c/(2B) = 3e8/(2·4e9) = 3.75 cm in air (≈2.65 cm in n≈1.41 fabric) → 9–125× larger than a
  0.3–3 mm layer. Model-based sub-Rayleigh fitting is possible only with prior knowledge of layer count ([PMC6767092](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6767092/)) — which is exactly what we don't know.
- **Evidence:** search for radar used on cloth layers in robot manipulation found none; CMU used tactile ReSkin instead
  ([CMU news](https://www.cs.cmu.edu/news/2022/robots-folding-laundry)); a laundry-folding patent lists mm-wave radar only as one optional sensor ([US 11680365](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11680365)).
- **Fit:** does not resolve layers; at most bulk "is there cloth / how much" — secondary. Negative result worth recording.

#### T3. X-ray micro-CT of fabric stacks
- **Sources:** in-situ compaction of stacked dry textile layers at 20.22 µm voxels, 3-D U-Net segmentation at 50–60% fibre
  volume — [arXiv 2508.10943](https://arxiv.org/abs/2508.10943); Rigaku nano3DX two-layer basalt fabric: 4.13 µm voxels ≈2.5 h,
  0.53 µm ≈7.5 h — [Rigaku XCT2101](https://www.rigaku.com/applications/xct2101); compression-CT of woven composite at 9 µm with
  ≈20 min per load step — [De Gruyter secm-2022-0166](https://www.degruyterbrill.com/document/doi/10.1515/secm-2022-0166/pdf);
  feature resolution ≈2–3× pixel size — [PMC7475927](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7475927/).
- **Maturity:** 3; DOM 5.
- **Safety (negative evidence):** US cabinet X-ray standard 21 CFR 1020.40: emission ≤0.5 mR in one hour at any point 5 cm
  outside the cabinet, with interlocks, warning lights, labels — [eCFR via Cornell LII](https://www.law.cornell.edu/cfr/text/21/1020.40); [FDA cabinet X-ray page](https://www.fda.gov/radiation-emitting-products/security-systems/cabinet-x-ray-systems-closed-x-ray-systems). FDA grades >10 mR/h as a Class A violation — [FDA inspection guidance](https://www.fda.gov/medical-devices/guidance-documents-medical-devices-and-radiation-emitting-products/inspection-and-field-testing-radiation-emitting-electronic-products-attachment-d-specific).
- **Inference:** resolves layers trivially but minutes–hours per scan, enclosed cabinet, specimen-sized FOV: useless in the loop,
  potentially useful as an *offline ground-truth* tool for a few folded garment states (e.g. at a university CT facility).
  Cost of a CT system: not found.

#### T4. Optical coherence tomography (OCT) of textiles
- **Sources:** OCT penetrates non-uniform IR-transparent materials ≈1–2 mm; PU layer thickness in Cordura correlated with
  microscopy r = 0.9844 — [PMC6415394](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6415394/); contactless fabric thickness by
  SD-OCT — [CAS catalogue record](https://katalog.lib.cas.cz/KNAV/EdsRecord/edsair,edsair.doi.dedup.....2015e760f9b2b8b88f8aa1af9b03a385); ~5 µm resolution for pilling — [PMC9622826](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9622826/); public OCT textile dataset — [PMC9679701](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9679701/).
- **Fit:** depth 1–2 mm ⇒ top 1–3 thin layers only, point/area scan, no published DOM use. Could be a *fingertip* layer probe
  (layer count at grasp) — overlaps with touch, which already reaches ~98% in narrow tests.

#### T5. Air-coupled ultrasound through sheets
- Feasibility of on-line coating-weight monitoring on textile carriers — [Lust et al. 2002](https://katalog.lib.cas.cz/KNAV/EdsRecord/edsair,edsair.doi...........c6ce933f82a0edf2a66e812f3fbb8f7e);
  air-coupled measurement <2 MHz in transmission/reflection — [ifak](https://www.ifak.eu/en/node/1668); air→solid power
  transmission only 10⁻³–10⁻⁸ — [PMC9919981](https://pmc.ncbi.nlm.nih.gov/articles/PMC9919981).
- **Inference:** gives grammage / total thickness at a point (useful: "how many plies between two jaws"), not a layer map.
  Layer-resolved air-coupled ultrasound of loose fabric: not found.

#### T6. Eddy current
- Requires conductive material; I found no source on eddy-current sensing of ordinary (non-conductive) garments (search
  returned only conductive-yarn sensor patents, e.g. [US 11566351](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11566351)). Not applicable unless garments are instrumented (see smart textiles). Negative.

### Inferences
- Through-material layer resolution at 0.3–3 mm exists only at THz/X-ray/OCT, each failing at least one of
  {speed, cost, range, safety}. For the SDK, the realistic role is a **calibration / ground-truth rig** to build a measured
  stacked-cloth dataset and validate the simulator, not an in-loop sensor.
- The physics of the cheap option (60 GHz radar) is wrong by 1–2 orders of magnitude for layer separation (DERIVED above).

### Gaps
- No THz, OCT or radar study on loose folded garments or moisture effects on household fabrics was found.
- Prices for Advantest/TOPTICA/Menlo THz systems, TI IWR6843 boards and lab micro-CT: not found.

---

## Q3. Surgical navigation and tracking under occlusion — what transfers?

### Takeaway
Electromagnetic (EM) tracking is the one surgical technology that genuinely sees *through* cloth (fabric is EM-transparent):
~1 mm accuracy with sensors as small as 0.3 × 2.5 mm. It would give direct measurement of buried points — but requires
instrumenting the garment, so it fits a *test/benchmark rig* (the SDK's evaluation side), not deployment. Force feedback
(da Vinci 5) reduces applied force ~20% clinically (≤43% bench) — relevant to grasp gentleness, not to hidden state.

### Cited Findings
#### T7. EM tracking (NDI Aurora)
- **Published:** 5DOF sensor position accuracy 0.70 mm RMS (Cube volume) / 1.10 mm RMS (Dome), 95% CI 1.40 / 2.00 mm, measured in an
  EM-clean environment — [NDI Aurora](https://www.ndigital.com/aurora/); smallest sensor ø0.3 × 2.5 mm, 1.12 mm (95% CI 1.44 mm)
  with the high-gain interface — [NDI small sensor](https://ndigital.com/aurora-small-sensor). Price: not found.
- **Principle:** sensor coils measure a generated low-frequency magnetic field; no line of sight needed.
- **Maturity:** 2/3; used in motion capture of deformables in some research (not verified for cloth — gap).
- **DOM use:** sew 5–20 micro-coils into a test garment ⇒ ground-truth 3-D trajectories of buried points during real folding,
  directly measuring what the camera cannot. Metal robot grippers distort EM fields (NDI's specs assume an EM-clean
  environment), so accuracy near the gripper will degrade — limitation.
- **Fit:** the strongest option for *evaluation* of the buried-cloth estimator on real cloth (currently impossible), and for
  learning a real-cloth prior. Wires alter cloth mechanics (ASSUMED, not measured).

#### T8. Biomechanically-regularised registration from sparse surface (brain shift / liver)
- See Q1 numbers (59–69% correction of shift; liver TRE 3.4–6.2 mm with 15–25% of surface visible).
- **Inference:** directly analogous to "estimate full garment from visible top layer". Medical evidence says accuracy
  depends strongly on surface coverage — consistent with our finding that only reveal actions help.

#### T9. Haptics: da Vinci 5 Force Feedback
- Bench, 28 surgeons: force on tissue reduced by up to 43% — [Intuitive newsroom](https://www.intuitive.com/en-us/about-us/newsroom/force-feedback);
  significant reductions in mean and max force at all settings (p<0.0001) — [Springer s00464-024-11131-z](https://link.springer.com/article/10.1007/s00464-024-11131-z);
  444 thoracic cases: ~20% reduction in average force — [Springer s11701-025-02781-9](https://link.springer.com/article/10.1007/s11701-025-02781-9);
  colorectal pilot (68 cases): 1.54 vs 1.85 N, p=0.0646 (not significant) — [PubMed 40744857](https://pubmed.ncbi.nlm.nih.gov/40744857/).
- **Fit:** secondary (gentle handling / grasp force); does not inform hidden-layer state.

### Gaps
- Optical tracking (NDI Polaris) and intra-operative ultrasound specs not retrieved; both are line-of-sight or contact-coupled
  and do not see through fabric, so low priority.
- No published use of EM micro-sensors embedded in cloth for manipulation ground truth found (not searched in depth).

---

## Q4. Metrology / computational imaging — do any see the buried layer?

### Takeaway
None see *through* opaque folded fabric. NLOS/SPAD imaging sees around corners at cm resolution, not under cloth. Phone/ToF
SPAD sensors give ±1 cm-class depth. Fringe projection gives better *surface* geometry (fold edges, layer steps at the visible
boundary) but not hidden state. Polarimetry and wrinkle-orientation cues help visible-surface features only.

### Cited Findings
- **NLOS / transient imaging (SPAD):** real-time SPAD-array NLOS at 5 fps — [Nam et al. 2021, Nat. Commun.](https://re.public.polimi.it/retrieve/e0c31c12-39f4-4599-e053-1705fe0aef77/2021%20-%20Nam%20-%20Low-latency%20time-of-flight%20non-line-of-sight%20imaging%20at%205%20frames%20per%20second.pdf);
  scan-free acquisition reduced from tens of minutes to 6.6 ms — [HKU APL Photonics 2024](https://www.eee.hku.hk/optima/pub/journal/2412_APLP.pdf);
  spatial resolution limited to centimetre scale by temporal jitter — [HKU OLE](https://www.eee.hku.hk/optima/pub/journal/2510_OLE.pdf).
  **Fit:** requires a relay wall and an open around-the-corner path; buried cloth has no optical path. Negative.
- **SPAD dToF in consumer devices:** iPhone LiDAR uses VCSEL + SPAD dToF; ±1 cm absolute accuracy for objects >10 cm, ±10 cm on
  large scenes — [Luetzenburg et al. 2021, PMC8593014](https://pmc.ncbi.nlm.nih.gov/articles/PMC8593014); relative accuracy no
  better than 10 cm in another evaluation — [dlib.si](https://dlib.si/stream/URN:NBN:SI:doc-2N3WGJH4/42b49396-2e9c-4bff-9277-967e84d86f1d/TEXT).
  ST VL53L8CX: 8×8 zones, up to 60 Hz, 2–400 cm per zone, 6.4 × 3.0 × 1.75 mm, 65° diagonal FoV — [ST datasheet](https://www.st.com/resource/en/datasheet/vl53l8cx.pdf); [UM3109](https://www.st.com/content/st_com/en/technical-documents/UM3109.html). Numeric accuracy: not captured.
  **Fit:** cheap gripper-mounted proximity/depth (e.g. 8×8 ToF in a fingertip to see the fold edge during a reveal action) —
  supports "actions that reveal", not through-cloth sensing. Coarser than the D455 already used.
- **Fringe projection profilometry:** high-speed FPP 60 fps (excl. reconstruction) — [arXiv 2401.16171](https://arxiv.org/pdf/2401.16171);
  accuracy degrades on shiny surfaces — [PMC11945723](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11945723/); single-pattern
  methods fastest but less accurate on low-texture objects. No fabric-specific accuracy found. **Fit:** better visible-surface
  depth could detect layer *steps* at fold edges (layer count at the visible boundary) — secondary.
- **Polarimetric imaging:** DoP/AoP images highlight defects in carbon/glass fibre laminates — [par.nsf.gov 10338192](https://par.nsf.gov//servlets/purl/10338192);
  robot wrinkle-direction estimation used Gabor filters, not polarisation — [arXiv 2303.04909](https://arxiv.org/abs/2303.04909v3).
  No polarimetric cloth-manipulation work found. Possible cue for material ID / yarn direction of visible cloth — unverified.
- **Light-field / imaging through scattering media:** THz light-field layer separation — [PMC8623011](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8623011/).
  Optical imaging through scattering media for textiles: not found; diffuse optics through several opaque fabric layers would
  need to beat strong multiple scattering — I found no evidence it does.

### Gaps
- Fabric-specific FPP accuracy, polarimetric cloth studies, light-field cloth studies: not found.

---

## Q5. Emerging technologies (maturity, availability, cost, limits) — which touch the bottleneck?

### Takeaway
The emerging technologies that matter for buried cloth are those that *change the action* (single-ply grasp → fewer hidden
layers created) or *instrument the cloth* (smart textiles for ground truth). Electroadhesion is commercial for single-ply
de-stacking of fabric and is the most directly relevant. Neuromorphic tactile skins and liquid-metal sensors improve gripper
sensing (slip, layer count) but cannot see cloth away from the gripper. I found nothing showing quantum sensing is relevant.

### Cited Findings
#### T10. Electroadhesion (EA) for single-ply fabric handling
- EPFL: fingertip ≈2 cm² EA skin lifts the top ply of a fabric stack, then a pinch grasp; handles fabrics 100s of times larger
  than the skin; various commercial fabrics — [Infoscience 292934 (ICRA 2021)](https://infoscience.epfl.ch/record/292934); patent
  EP4140666 — [EPO](https://data.epo.org/publication-server/rest/v1.2/patents/EP4140666NWA1/document.html).
- Commercial: Grabit (SRI spin-out) P-Series in five sizes, de-stacking single layers of fabric/apparel; 1–10 W; used on Nike's
  "Stackit" auto-layering system (2015) — [New Equipment Digest](https://www.newequipment.com/product-directory/automation/robots/grippers/product/55096876/3151-electroadhesion-based-robotic-grippers); [AssemblyMag](https://www.assemblymag.com/articles/94482-nike-firmly-holds-onto-innovative-robot-gripper-technology?v=preview); EA needs large flat contact — [IEEE Spectrum](https://spectrum.ieee.org/electrostatic-robot-grippers). Vendor claims, not independently verified; price not found.
- **Maturity:** 1/2 (industrial textile de-stacking; research DOM). **DOM problem:** grasp a single ply; avoid multi-layer grasps
  (~39% of categorised failures in one towel study per brief). **Fit:** strong for the grasp-failure bottleneck; indirect for
  buried state (prevents creating ambiguous stacks). Success rates on crumpled garments: not found.

#### T11. Neuromorphic (event-based) tactile sensing
- Evetac: open-source optical tactile sensor with an event camera, touch processing online at 1000 Hz, learned slip detection
  — [arXiv 2312.01236](https://arxiv.org/pdf/2312.01236); other neuromorphic slip detectors report 2 ms latency; DAVIS-based
  incipient slip <10 ms in 11 experiments — [PMC5856167](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5856167/).
- **Fit:** fast failed-grasp / slip detection (a real failure mode) — secondary to buried state. Thin magnetic skin (ReSkin)
  already counts layers between fingers — [CMU](https://www.cs.cmu.edu/news/2022/robots-folding-laundry).

#### T12. Liquid-metal (EGaIn) stretchable sensors
- Strain up to ~250% in silicone microchannels, robot-skin target — [Wyss Institute](https://wyss.harvard.edu/technology/flexible-embedded-liquid-sensors);
  gauge factor ≈0.2–1 typical — [npj Flex. Electron. 2022](https://www.nature.com/articles/s41528-022-00215-2.pdf); [arXiv 2505.03087](https://arxiv.org/pdf/2505.03087.pdf).
- **Fit:** could be sewn into a *test garment* as strain/fold sensors (ground truth of fold location); low sensitivity; changes
  cloth mechanics (ASSUMED). Evaluation-side only.

#### T13. Programmable / smart textiles (capacitive grids, conductive yarns)
- Woven capacitive-grid fabrics from isolated conductive yarns — [US 11566351](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11566351);
  knitted pressure sensors — [US 7377133](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7377133).
- **Inference:** a capacitive-grid garment could report self-contact (which regions lie on top of which) — that is exactly
  layer order and buried contact, measured from inside the cloth. As an SDK benchmark instrument this is attractive; as a
  household solution it requires special garments. No DOM use found.

#### T14. Soft robotics, 4-D printing, metamaterials, quantum sensing
- Not researched in depth within budget; no source found linking 4-D printing or metamaterials to buried-cloth sensing.
  Quantum sensing (e.g. NV magnetometry): no evidence of relevance found; fabric is non-magnetic and EM tracking (T7) already
  covers the "magnetic marker in cloth" use case at ~1 mm. Recorded as not relevant pending evidence.

### Inferences
- Ranking by attack on the measured bottleneck (my judgement):
  1. **Reveal/re-measure architecture from radiotherapy** (software + actions; zero hardware cost) — attacks unobservability
     by scheduling direct measurements, as Synchrony does with X-ray.
  2. **Instrumented test garments (EM micro-coils, capacitive self-contact grids, liquid-metal strain)** — give the missing
     real stacked-cloth ground truth for the SDK's evaluation and for learning real priors. Cost/lead time: EM system price not
     found; sensor integration is a build project (weeks, ASSUMED).
  3. **THz scan table / micro-CT** — offline ground truth of layer order on a few static folded states; ≥€100k or facility access.
  4. **Electroadhesive single-ply grasp** — reduces creation of ambiguous stacks and multi-layer grasp failures; commercial.
  5. Tactile (event/ReSkin/liquid-metal), FPP, SPAD ToF, polarimetry — local or surface-only; secondary.
  6. Radar 60 GHz, NLOS, eddy current, quantum — physics mismatch; negative.

### Gaps
- Prices and lead times for NDI Aurora, Grabit grippers, THz systems: not found in open sources.
- No study found of EA ply separation success rate on crumpled household garments.
- Soft robotics, 4-D printing, metamaterials not covered with sources.
