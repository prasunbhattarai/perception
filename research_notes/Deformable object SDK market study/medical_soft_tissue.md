# Medical / surgical soft-tissue state estimation: market for a deformable hidden-state estimation SDK (as of Dec 2026)

Scope note: research was limited to about 18 search/fetch calls. Many claims come from search-result summaries of press coverage, not full-page reads. Those are marked "(snippet)" and should be checked before external use. Anything before 2024 is marked HISTORICAL.

## 1. Which companies work on soft-tissue deformation tracking or deformable registration? Funding and products

### Takeaway
Money in soft-tissue surgical robotics flows mainly to robot hardware platforms through large strategic deals: Medtronic about $700M into Cornerstone (Sep 2026), and Stryker about $400M into CMR with an option to buy it (Oct 2026). Rounds are small for the software layer that would use deformable tissue tracking, such as navigation, AR overlay of pre-op models, and "GPS for soft tissue". An example is Scopia Surgical's CAD 2.65M pre-seed. I found no company with a cleared product for deformable organ registration or tracking under occlusion. Cleared AR navigation is almost all rigid anatomy (spine, cranial, knee).

### Cited findings
- **Stryker / CMR Surgical (Versius):** on 12 Oct 2026, about $400M (GBP 300M) preferred equity investment. It includes an exclusive option to acquire 100% of CMR and makes Stryker the exclusive US sales agent for Versius. No future purchase price was disclosed. Versius Plus got 510(k) clearance in Dec 2025 for gallbladder removal. — [MDDI](https://www.mddionline.com/ma/stryker-invests-400m-in-cmr-surgical-secures-option-to-acquire-soft-tissue-robotics-rival); [Fierce Biotech](https://www.fiercebiotech.com/medtech/stryker-pens-deal-cmr-surgical-advance-robotic-assisted-surgery); [MassDevice](https://www.massdevice.com/stryker-dives-into-soft-tissue-robotics-with-400m-play-for-cmr-surgicals-versius/) (snippet)
- **Medtronic / Cornerstone Robotics:** about $700M strategic investment announced 1 Sep 2026. — [MDDI headline](https://www.mddionline.com/robotics/medtronic-is-doubling-down-in-robotics-with-700m-cornerstone-investment) (page returned 403, so only headline and snippet seen); [healthcare.digital analysis](https://www.healthcare.digital/single-post/medtronic-s-700m-strategic-investment-in-cornerstone-robotics-global-soft-tissue-robotic-expansion). Deal structure is UNVERIFIED.
- **Scopia Surgical (Montreal, founded 2024):**
  - CAD 2.65M pre-seed (convertible note closed Aug 2026, announced 2 Sep 2026), co-led by Anges Quebec and Linearis Ventures. Total funding is over CAD 3M, with 7 staff.
  - Product: AI navigation software ("GPS") for soft-tissue robotic surgery (gynecologic, urologic, colorectal), using "spatial intelligence and digital twins" to show anatomy alongside the live view. It is meant to work with existing systems.
  - Plans: FDA 510(k) as Class II within 24 months; pilots at CHUM, Jewish General Hospital and MUSC.
  - The article does not describe how it handles deformation.
  - — [BetaKit](https://betakit.com/scopia-surgical-raises-2-65-million-to-build-a-gps-for-robotic-surgery/)
- **Other 2026 soft-tissue robotics rounds**, from a secondary tracker (UNVERIFIED): Surgerii $100M (Jan 2026), Aleph Surgical $7.5M seed (Sep 2026), Nami Surgical $2.6M (Jan 2026), Rosota about $975K, Petal Surgical Series A (undisclosed). The same tracker's totals are internally inconsistent. — [newmarketpitch](https://newmarketpitch.com/blogs/news/surgical-robotics-funding-analysis)
- **Articulus Surgical (India):** undisclosed funding from Kalaari Capital (Feb 2026). — [Entrackr](https://entrackr.com/snippets/medical-robotics-startup-articulus-surgical-raises-funding-from-kalaari-capital-11095456)
- **Activ Surgical (Boston):** AR / "digital surgical vision" company.
  - HISTORICAL: Series B of $45M (2021) and a $15M extension (2022), about $92M raised in total.
  - HISTORICAL: ActivSight 510(k) in April 2021, for tissue perfusion / blood-flow visualisation, not deformation tracking.
  - I found no 2025–2026 funding or exit news.
  - — [TechCrunch](https://techcrunch.com/2021/09/30/activ-surgical-raises-45-million-series-b-round-to-give-surgeons-eagle-eyes); [Built In](https://builtin.com/articles/activ-surgical-raise-15m-series-b-extension-hiring)
- **Cleared AR navigation is rigid anatomy:**
  - Medivis: 510(k) Dec 2025 for AR cranial navigation, described as the first AR system cleared for intraoperative guidance in cranial neurosurgery. — [PR Newswire](https://www.prnewswire.com/news-releases/medivis-first-to-receive-fda-clearance-for-augmented-reality-navigation-in-neurosurgery-302643502.html)
  - Augmedics xvision: spine, with CT-fluoro registration, and the X2 headset cleared Nov 2025. — [Medical Device Network](https://www.medicaldevice-network.com/news/augmedics-ar-headset/)
  - Proprio Paradigm: spine; its 4th clearance ("Picasso") was in Jan 2026. — [HIT Consultant](https://hitconsultant.net/2026/01/16/fda-clearance-picasso-paradigm-spine-alignment/)
  - FDA's AR/VR device list had 104 entries as of Dec 2025. — (snippet, via [reality-atlas blog](https://www.reality-atlas.com/blog/augmented-reality-in-surgery); verify against the FDA DHCoE list)
- **Deformable liver AR exists as research systems, not products:**
  - SmartLiver (UCL lineage) offers AR visualisation with semi-automatic registration.
  - Hepataug (Clermont-Ferrand lineage) overlays a deformable pre-op model on a laparoscopic image.
  - No company, CE mark or clearance was found for either. — [PMC 2025 non-rigid liver registration](https://pmc.ncbi.nlm.nih.gov/articles/PMC12397628/); [HAL thesis](https://theses.hal.science/tel-04112080/document)
- **Intuitive:** I found no Intuitive-published da Vinci 5 product claim on deformable organ overlay. Academic kidney-model overlay on the da Vinci console exists (partial nephrectomy). — [PMC10878218](https://pmc.ncbi.nlm.nih.gov/articles/PMC10878218/)
- **Drift is a stated clinical problem:** a review of robotic liver surgery says deformation from manipulation, breathing and blood flow makes AR overlays drift and causes registration error. — [PMC12968691](https://pmc.ncbi.nlm.nih.gov/articles/PMC12968691/)

### Inferences
- The likely buyers of a tissue-state SDK are (a) robot OEMs adding navigation/AR to platforms (Medtronic Hugo, Stryker/CMR Versius, Cornerstone, Intuitive, Karl Storz/Asensus), and (b) small navigation-software startups like Scopia that need a deformation layer. Category (b) has little money: pre-seed or seed rounds.
- Deformable soft-tissue navigation looks like an open gap: research prototypes exist, but nothing is cleared. That is an opportunity, but also a sign the problem is hard and the evidence bar is high.

### Gaps
- J&J (Ottava; the Verb Surgical lineage) and Intuitive's internal deformable-tracking work: no sources found within the call budget.
- Other startups I did not check: Moon Surgical, Ceevra, Visible Patient, MediView, Caira, InSimo/SOFA (soft-tissue simulation licensing).
- Medtronic–Cornerstone deal terms: only the headline was seen.

## 2. State of the art (2024–2026), and whether tool occlusion and calibrated uncertainty are stated needs

### Takeaway
Research is active on deformable tissue reconstruction (NeRF / Gaussian splatting, about 2023–2026) and on point tracking (STIR challenge 2024). Tool occlusion is an explicit, recurring problem; most methods handle it by masking tools out. Uncertainty appears only as occlusion/uncertainty maps, forward-backward consistency or probabilistic embeddings. I found no paper reporting *calibrated* per-point uncertainty (coverage or calibration error) for hidden tissue. That is a real differentiation point, but not yet a documented customer demand.

### Cited findings
- **EndoGS** (MICCAI 2024 workshop, published Jan 2025): deformable Gaussian splatting using spatial-temporal weight masks for tool-occluded regions. It requires labelled tool masks. — [Springer](https://link.springer.com/chapter/10.1007/978-3-031-77610-6_13)
- **Endo-DGS** (preprint): occlusion-aware regulariser plus a synthetic occlusion stress test. Date metadata is unreliable. — [Authorea](https://www.authorea.com/doi/full/10.22541/authorea.15013005/v1)
- Other GS work: deformable GS for surgical scenes — [arXiv 2501.01101](https://arxiv.org/pdf/2501.01101); endoscopic GS-SLAM (2026) — [arXiv 2610.22505](https://arxiv.org/pdf/2610.22505). Survey: [arXiv 2408.04426](https://arxiv.org/pdf/2408.04426).
- **STIR Challenge 2024** (MICCAI EndoVis): point tracking of tissue on the infrared-tattoo dataset, scored on accuracy (in vivo and ex vivo) plus inference latency, with 8 teams. The stated motivation is tissue-motion understanding for segmentation, 3D reconstruction, virtual landmarking, autonomous probe scanning and subtask autonomy. Occlusion and uncertainty are not mentioned in the abstract. — [arXiv 2503.24306](https://arxiv.org/abs/2503.24306)
- **A-MFST:** uses SAM2 to mask tools and forward-backward consistency for occlusion and uncertainty estimation; reports 12% lower endpoint error on STIR. Sources disagree on the year (2025 vs 2023). — [PubMed 40402354](https://pubmed.ncbi.nlm.nih.gov/40402354)
- **Long-horizon occlusion tissue tracking** (IJCARS, Mar 2026): models latent embeddings as distributions to handle occlusion uncertainty. — [Springer](https://link.springer.com/article/10.1007/s11548-026-03585-4)
- **Particle filtering + depth-aware occlusion handling** (IEEE T-MRB, Oct 2026): occlusion detection accuracy 81.95% at 38.7 FPS. It reports MAE/RMSE only; no uncertainty quantification. — [arXiv 2610.18422](https://arxiv.org/abs/2610.18422)
- **Autonomous RGB-D electrosurgery** (JHU, IEEE T-MRB Aug 2025): CoTracker plus a tool-occlusion algorithm for tracking tissue deformation during cutting. — [PDF](https://hamr.lcsr.jhu.edu/wp-content/uploads/2025/10/Autonomous_Closed-Loop_Control_for_Robotic_Soft_Tissue_Electrosurgery_Using_RGB-D_Image_Guidance.pdf)
- **ProCut** (2026): probabilistic cutting topology for autonomous dissection. — [arXiv 2610.07515](https://arxiv.org/pdf/2610.07515)
- **Pre-op to intra-op liver registration** stays an active research line in 2026: landmark-free, scale-blind multi-view registration ([arXiv 2610.24218](https://arxiv.org/pdf/2610.24218)) and RL-based 3D/2D liver registration ([arXiv 2604.10245](https://arxiv.org/pdf/2604.10245)).
- **UW-DNeRF** (IEEE TMI 2025): uncertainty-guided depth supervision for deformable tissue (NeRF). Seen only as a citation; not verified.

### Inferences
- The SDK's inputs fit surgery well: stereo endoscopes give depth, robot kinematics give tool positions, and pre-op CT/MRI gives a template mesh. "Estimate hidden points under tool occlusion, with calibrated uncertainty" addresses a stated problem (occlusion, overlay drift) with a property (calibration) the literature does not offer.
- Claiming that would require validation on tissue datasets (STIR, SCARED/Hamlyn-type data, phantoms). Cloth results will not carry over for clinical buyers.

### Gaps
- No source found where an OEM or clinician *explicitly asks* for calibrated per-point uncertainty. Its value is inferred, not documented.
- Did not check SCARED, SurgT or other benchmarks in depth.

## 3. Regulatory path and what it implies for a small software startup

### Takeaway
Surgical navigation/overlay software is normally FDA Class II via 510(k) when a predicate exists (as with Scopia's plan), or De Novo if novel. User fees are small compared with the cost of clinical evidence, QMS (ISO 13485 / IEC 62304) and time (Scopia budgets about 24 months). A startup selling a component SDK can avoid being the legal manufacturer by licensing to an OEM, who bears the clearance. In return, it must supply design-history and verification documentation to support the OEM's filing (inference).

### Cited findings
- **FDA FY2027 user fees** (effective 1 Oct 2026): 510(k) $28,653 (small business $7,163); De Novo $191,020 (small business $47,755). FY2026 fees were 510(k) $26,067 and De Novo $173,782. Verify on the FDA page. — [meddeviceguide FY2027](https://meddeviceguide.com/blog/fda-medical-device-user-fees-fy-2027-mdufa-rate-table-guide); [FDA user fees page](https://www.fda.gov/medical-devices/premarket-submissions-selecting-and-preparing-correct-submission/medical-device-user-fees)
- **Small business** means $100M or less in gross receipts. Sources disagree on the discount: FDA page text says 50%, but the dollar figures match 25%. — [FDA](https://www.fda.gov/medical-devices/premarket-submissions-selecting-and-preparing-correct-submission/medical-device-user-fees)
- **Total 510(k) project cost:** one guide estimates $30K for simple devices to over $500K for complex ones (rough, secondary). — [meddeviceguide](https://meddeviceguide.com/blog/how-much-does-510k-cost-guide)
- **Benchmark case:** Scopia (soft-tissue navigation software) targets 510(k) Class II within 24 months of a CAD 2.65M pre-seed. — [BetaKit](https://betakit.com/scopia-surgical-raises-2-65-million-to-build-a-gps-for-robotic-surgery/)

### Inferences
- A non-clinical SDK sold for research/R&D use ("not for clinical use") needs no clearance. This is the realistic entry point: academic labs and OEM R&D teams.
- Being inside a cleared device means the OEM's QMS absorbs the SDK as software of unknown provenance (SOUP/OTS) or as a supplier-controlled component. That implies supplier audits and IEC 62304 documentation even if the startup never files.
- EU MDR: software driving or influencing surgical decisions is likely Class IIa or higher under Rule 11, which needs a notified body (inference; not sourced in this pass).

### Gaps
- EU MDR cost and time figures were not sourced in this pass.
- Did not source FDA PCCP (predetermined change control plan) guidance for AI devices.
- Did not source examples of cleared deformable-registration devices, e.g. in radiotherapy, where deformable image registration (DIR) software is cleared (MIM, Velocity) — worth a follow-up.

## 4. Evidence of component/software licensing deals or acquisitions of surgical vision startups, and prices

### Takeaway
Surgical-vision and software exits have been modest and often undisclosed. Asensus, a public robotics company with intelligent-vision software, sold to Karl Storz for $0.35/share in 2024. Digital Surgery (Touch Surgery) sold to Medtronic in 2020 at an undisclosed price, estimated at $100–200M. Strategic money in 2026 goes to platforms ($400–700M). I found no public pure software component-licensing deal for tissue tracking.

### Cited findings
- **Karl Storz / Asensus Surgical** (2024, recent but pre-2025): $0.35/share cash for all shares, about 67% premium to the 2 Apr 2024 close; up to $20M bridge financing; closed with Asensus becoming a subsidiary. — [Asensus IR](https://ir.asensus.com/news-releases/news-release-details/asensus-surgical-announces-signing-definitive-merger-agreement); [Karl Storz](https://www.karlstorz.com/us/en/asensus-surgical-announces-closing-of-acquisition-by-karl-storz.htm); [MassDevice](https://www.massdevice.com/asensus-to-be-acquired-karl-storz/)
  - Total equity value was not stated in the sources read. Press at the time put it around $35M (UNVERIFIED; derive from the share count in [SEC filings](https://www.sec.gov/Archives/edgar/data/876378/000143774924019546/ex_685119.htm)).
- **Medtronic / Digital Surgery (Touch Surgery)**, HISTORICAL, Feb 2020: price undisclosed. Nelson Advisors estimates $100–200M and about $10M revenue (third-party estimate). It was integrated into Medtronic's Surgical Robotics business (Hugo). — [MedTech Dive](https://www.medtechdive.com/news/medtronic-buy-digital-surgery-ai-hugo-robot/572259/); [healthcare.digital case study](https://www.healthcare.digital/single-post/healthtech-m-a-case-study-series-medtronic-digital-surgery)
- **Globus Medical** acquired Higgs Boson Health (Duke-incubated surgical intelligence) in Aug 2026; price not seen (snippet). — [HIT Consultant](https://hitconsultant.net/?p=97711)
- **Caresyntax** acquired Syus (OR analytics); it claims more than 7,000 ORs. — [Caresyntax](https://www.caresyntax.com/news/caresyntax-acquires-operating-room-analytics-syus)
- **Stryker / CMR** (option to acquire) and **Medtronic / Cornerstone** (about $700M): see Q1. These are platform, not component, deals.

### Inferences
- The common exit for surgical vision software is acqui-hire or tuck-in by an OEM, often at undisclosed and moderate prices. Component licensing to OEMs is plausible but not publicly evidenced. Robot OEMs tend to build perception in-house or buy teams (Medtronic/Digital Surgery, Karl Storz/Asensus).
- For a cloth-validated startup, medical is a high-value but slow, evidence-heavy vertical. The realistic first step is a research-licence or co-development partnership with a surgical-robotics lab or OEM R&D group, not a clinical product.

### Gaps
- No public price data for software component licences (royalty or per-unit) in surgical robotics was found.
- Did not search Theator, Surgical Safety Technologies, Moon Surgical or J&J deals within the call budget.
