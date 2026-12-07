# Robotic handling of cables, wires, hoses and other deformable linear objects (DLOs): market view for a hidden-state estimation SDK (as of 7 Dec 2026)

Scope note: about 25 searches and page reads, done 7 Dec 2026. Two Assembly Magazine pages returned HTTP 403, so the details from them come only from search snippets. Hose/tube handling has thin coverage (see Gaps). Anything before 2024 is marked [historical].

## 1. Who automates wire-harness assembly, cable routing and connector insertion (funding, products, customers, status)? Which OEMs and Tier-1s run programmes?

### Takeaway
Only a few companies say they robotically route harness wires, and their funding is small. Three groups get the larger amounts:
- harness makers that avoid robots for wire handling (Senra, $65M Series B);
- companies that remove the harness by design (Q5D);
- general-purpose humanoid or "physical AI" companies that use cable insertion as a showcase (TARS, Skild AI, NVIDIA with Foxconn).

The most concrete production-style result in 2026 is NVIDIA and Foxconn's GB300 tester-tray cable and connector insertion, at 90-95% success against a 99.5% requirement. Data-centre robot startups (Watney, Exclaim) are a newer cable-handling segment.

### Cited Findings
**Wire-harness startups and vendors**
- **Senra Systems** (Redondo Beach, CA; ex-SpaceX founders)
  - Raised a $65M Series B, reported 16 Jul 2026. Co-led by Lowercarbon Capital and Interlagos, with General Catalyst, Sequoia, a16z, Founders Fund and others. Total raised is over $112M. — [TFN](https://techfundingnews.com/ex-spacex-duo-raises-65m-to-drag-wire-harness-manufacturing-out-of-the-cold-war/)
  - Its "Amp" platform builds a digital twin of each harness and guides technicians in real time. The manual wire work stays with people. The article says robots still can't reliably manipulate wire. — [TFN](https://techfundingnews.com/ex-spacex-duo-raises-65m-to-drag-wire-harness-manufacturing-out-of-the-cold-war/)
  - Output is 1,000 harnesses/month across two factories, with a target of 10,000/month by 2027. 97 staff. Customers are in submarines, defence vehicles, launch vehicles and satellites (none named). — [TFN](https://techfundingnews.com/ex-spacex-duo-raises-65m-to-drag-wire-harness-manufacturing-out-of-the-cold-war/)
- **Q5D** (near Bristol, UK)
  - Raised a $13.5M (GBP 10M) Series A on 11 Jun 2025, led by Lockheed Martin Ventures, Chrysalix and Maven SWIF. Total backing is $16.7M, including a GBP 2M Innovate UK grant. — [eeNews Europe](https://www.eenewseurope.com/en/13-5m-to-ramp-up-uk-wiring-harness-robot-development/); [Axios](https://www.axios.com/pro/supply-chain-deals/2025/06/10/automated-wiring-assembler-q5d-raises-135m)
  - Its 5-axis robot embeds wiring directly into a product's structure, so it replaces the harness rather than handling loose wire. The company claims up to $200 lower wiring cost per compact vehicle. It cites projects with "several leading automotive manufacturers and tier-one suppliers" (none named). The CEO claims "no direct competitors" (company claim). — [eeNews Europe](https://www.eenewseurope.com/en/13-5m-to-ramp-up-uk-wiring-harness-robot-development/)
- **Cellios GmbH** (2024 spin-off from Fraunhofer IPA, Stuttgart)
  - Builds modular robot cells for cable assembly: connector singulation, cable preparation, crimping, routing, splicing, taping and end-of-line testing.
  - Built a fully automated harness system with TE Connectivity. Prototype shown Nov 2025; market launch planned for early 2027.
  - Vision uses MVTec MERLIC with two 2D cameras plus a force-torque sensor.
  - Funding not found.
  - — [Robotics Tomorrow, Sep 2026](https://www.roboticstomorrow.com/story/2026/09/with-precision-and-clear-vision-robots-work-autonomously-in-wire-harness-manufacturing/27141/); [Robotics Update, Sep 2026](https://www.roboticsupdate.com/2026/09/robots-automate-wire-harness-manufacturing/)
- **TARS (Trusted AI and Robotics Solution)** (Beijing/Shanghai, founded Feb 2025)
  - Raised a $120M angel round in Mar 2025 (Lanchi, Qiming) and $122M in Jul 2025 (led by Meituan's investment arm), about $242M in total. None of this money was raised specifically for harness work.
  - In Dec 2025 it demonstrated a humanoid doing flexible harness assembly (cable bundles, dense connector ports) and claims to be "first to solve" the harness bottleneck.
  - Only company demo videos exist. There are no independent tests, success rates or named customers. Treat as UNVERIFIED.
  - — [Mike Kalil blog, 22 Dec 2025](https://mikekalil.com/blog/tars-humanoid-robot-wire-harnless-assembly/)
- **Komax** (incumbent wire-processing machine maker)
  - Its Zeta 620/640 machines automatically prepare and sequence wires for control cabinets. Launched at Hannover Messe 2022 [historical]. A Zeta 640 storage unit presents wires for robot pick-up. — [Komax](https://www.komaxgroup.com/cs-cz/stories/komax-with-the-zeta-620-at-all-about-automation); [aaa trade fair](https://www.friedrichshafen.allaboutautomation.de/en/products/zeta-640-302640/)
  - Komax's harness-assembly director says final assembly is labour-intensive and error-prone. Taping, clip mounting and automated routing are being added. — [AMS, 9 Sep 2026](https://www.automotivemanufacturingsolutions.com/automation/has-the-wire-harness-finally-become-robot-ready/2733395)
- **Roboflow** sells vision AI for harness inspection: connector seating, wire colours, clip position, tape coverage, and routing against the board. This is inspection, not manipulation. — [Roboflow](https://roboflow.com/ai/wire-harness-inspection)

**OEM, Tier-1 and research programmes**
- **Audi:** Its Next2OEM research demonstrator reached "around 90% automation", compared with today's "no more than around 10%" in large parts of harness manufacturing and assembly. — [AMS, 9 Sep 2026](https://www.automotivemanufacturingsolutions.com/automation/has-the-wire-harness-finally-become-robot-ready/2733395)
- **TE Connectivity:** Works on robot-ready pre-assembly and is Cellios's partner.
- **BMW:** The Neue Klasse zonal architecture uses 600 m less wiring and about 30% lower harness weight. — [AMS](https://www.automotivemanufacturingsolutions.com/automation/has-the-wire-harness-finally-become-robot-ready/2733395)
- **Nissan with the University of Tennessee:** A multi-year student project (2025-26) built a 6-axis cobot prototype for terminal insertion and wire routing, liaising with Nissan's Smyrna plant. Its lesson: harnesses and connectors must be designed for automation. No deployment was found. — [UTK CTR](https://ctr.utk.edu/robot-for-automotive-industry/); [UTK Engineering](https://engineer.utk.edu/automated-automotive-robots)
- **ARM Institute** has a "robot-assisted wire harness installation" project. Details were not read. — [ARM Institute](https://arminstitute.org/projects/robot-assisted-wire-harness-installation/)
- **Boeing** holds patents on robots routing wires on harness form boards without per-configuration manual programming (US 11404183, US 12327987). Earlier Boeing/IBM robotic harness patents date from 1987 [historical]. No current Boeing or Airbus production programme was found. — [Justia US11404183](https://patents.justia.com/patent/11404183); [USPTO 12327987](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12327987); [Google Patents US4677734A](https://patents.google.com/patent/US4677734A/en)

**Electronics and data-centre cable insertion**
- **NVIDIA (Seattle Robotics Lab, Isaac team) with Foxconn/Hon Hai: GB300 NVL72 tester-tray assembly**
  - Robots lift two large and two small cable-mounted connectors and insert them into tight-clearance sockets.
  - Success rate is 90-95%, against the manufacturer's 99.5% requirement. Cycle time averages about 40 s per cable, against a 72 s target for all four.
  - Hardware is two Flexiv Rizon 4S arms.
  - Hon Hai plans to expand these robots to plants in Texas, Wisconsin and California.
  - — [NVIDIA Technical Blog, 7 Oct 2026](https://developer.nvidia.com/blog/the-machines-that-make-the-machines/); [Focus Taiwan/CNA, 5 Oct 2026](https://focustaiwan.tw/politics/202610050008)
- **Foxconn humanoid pilot:** Foxconn planned to put "fewer than 10" humanoids on a Houston server line in mid-April 2026. They train on cable insertion, object placement and light assembly. — [Instrumental](https://instrumental.com/resources/build-better-news/foxconns-humanoid-push-will-start-small-in-houston-engineer-says/); [Yahoo/Tech](https://tech.yahoo.com/ai/articles/foxconn-training-robots-wire-nvidia-212400167.html)
- **Skild AI:** A Reuters report from Mar 2026 (via Hannover Messe) says Skild AI is deploying on Foxconn server-rack lines for NVIDIA Blackwell. The scope of cable work is not stated. — [Hannover Messe](https://www.hannovermesse.de/en/news/news-articles/news-on-the-shift-in-the-existing-automation-paradigm)
- **Foxconn and Intrinsic (Alphabet)** formed a joint venture for intelligent robots in factories (Nov 2025). — [Fortune](https://dc.fortune.com/2025/11/20/alphabet-intrinsic-foxconn-intelligent-robots-ai-joint-venture); [DCD](https://www.datacenterdynamics.com/en/news/foxconn-partners-with-alphabets-intrinsic-innovation-to-deploy-robots-at-manufacturing-sites/)
- **Intrinsic "AI for Industry Challenge"**
  - Run with Open Robotics, Foxconn, Google DeepMind, NVIDIA and Universal Robots, over six months. About 5,000 developers from 115 countries; $180K prize pool.
  - The task was cable manipulation and SC/SFP connector insertion on a UR5e.
  - The winners (Team Flex, Michigan; TCS-PLGRM, India) hit 100% in the final.
  - — [Intrinsic blog, 22 Sep 2026](https://www.intrinsic.ai/blog/posts/ai-for-industry-challenge)

**Data-centre robots**
- **Watney Robotics:** $80M Series A. Its two-armed robots do cable swaps in data centres, and Meta is testing them at Altoona, Iowa. They are slower than people and need supervision. The round date is not confirmed; the search snippet implies about Sep 2026. — [Dealroom](https://dealroom.co/news/151986-data-centre-robot-startup-watney-raises-80m-series-a/)
- **Exclaim Robotics** (Zurich): $4.95M pre-seed for data-centre repair robots that replace and clean fibre, SFPs and copper cables. Date not confirmed (about Aug 2026 per secondary sites). — [AI-Jarvis](https://www.ai-jarvis.eu/swiss-startup-exclaim-robotics-emerges-stealth-95m-ai-data-center-repair-robots); [Recodex](https://recodex.pro/exclaim-robotics-raises-4-95m-for-ai-data-center-maintenance-can-robots-replace-dangerous-800v/)
- **FiberSmart:** Robotic fibre panels (ROME) and a mobile robot (ROMER). Revenue was about $35M with 201 staff in early 2025, per a personal research blog. UNVERIFIED. — [FiberSmart](https://fibersmartrobotics.ai/); [J. Watkins blog](https://www.jaredwatkins.com/research/datacenters/robotics-automation/fibersmartrobotics/)
- **Telescent** sells robotic patch panels: fixed-geometry fibre reconfiguration, not free cable manipulation. — [Telescent, May 2026](https://www.telescent.com/blog/2026/5/12/cable-first-configure-later-how-robotic-patch-panels-enable-faster-data-center-turn-up)

### Inferences
- The best-funded "harness" company (Senra) explicitly avoids robotic wire manipulation. Q5D avoids it by changing the product. This suggests investors see free-cable manipulation as unsolved, which leaves room for a perception layer but means few buyers today.
- The buyers who are actually spending on robotic cable handling in 2026 look like (a) AI-server makers (Foxconn/NVIDIA, Skild, Intrinsic) and (b) data-centre operators (Meta via Watney). They have high labour costs, fast design changes, and low volumes that rule out fixed automation.
- European automotive work (Audi Next2OEM, Cellios with TE) is moving toward "design for automation": pre-assembled, robot-ready harnesses that reduce free-cable states. Over time this could shrink the need for full hidden-state estimation in automotive.

### Gaps
- No 2024-2026 public robotic harness programmes were found for Aptiv, Yazaki, Sumitomo Wiring Systems, Leoni, Airbus or Boeing. These searches returned nothing specific.
- Cellios funding, Watney's exact round date and investors, and Skild AI's cable-specific scope were not found.
- No information on Chinese harness-automation firms beyond TARS. Searches were US-indexed.

## 2. How big is the wire-harness and cable-assembly automation opportunity (labour share, market size)?

### Takeaway
The underlying wire-harness market is large: about $96-103B in 2025, by market-research estimates. Harness production is still mostly manual: up to about 90% manual work in older studies, and about 10% automation in large parts of the process per Audi in 2026. Estimates of "harness automation" spending vary widely ($1.5-7B) and come from low-quality report vendors.

### Cited Findings
**Labour share and automation level**
- Up to about 90% of state-of-the-art harness manufacturing is manual work [historical, pre-2024 study]. — [ResearchGate / Procedia CIRP](https://researchgate.net/publication/349222473_Optimization_of_wire_harness_assembly_using_human-robot-collaboration); [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2212827120314566)
- Audi: large parts of harness manufacturing and assembly are at "no more than around 10% automation". — [AMS, Sep 2026](https://www.automotivemanufacturingsolutions.com/automation/has-the-wire-harness-finally-become-robot-ready/2733395)
- Automation pays mainly at high volume. High-mix, low-volume production stays manual. — [Altium](https://resources.altium.com/p/automation-and-robotics-in-wire-harness-assembly)
- Manual assembly is often offshored to low-wage countries. — [eeNews Europe](https://www.eenewseurope.com/en/13-5m-to-ramp-up-uk-wiring-harness-robot-development/)

**Cost and volume signals**
- Q5D claims up to $200 lower wiring cost per compact vehicle (company claim). — [eeNews Europe](https://www.eenewseurope.com/en/13-5m-to-ramp-up-uk-wiring-harness-robot-development/)
- NVIDIA: "rapid design cycles and relatively low production volumes make fixed automation infeasible" for AI-server assembly. — [Focus Taiwan](https://focustaiwan.tw/politics/202610050008)

**Market size**
- Global wire-harness market: $95.9B in 2025, rising to $160.73B by 2035 (5.3% CAGR), per Research Nester as cited by TFN. — [TFN](https://techfundingnews.com/ex-spacex-duo-raises-65m-to-drag-wire-harness-manufacturing-out-of-the-cold-war/). About $101B in 2025 per Transparency Market Research. — [TMR](https://www.transparencymarketresearch.com/wire-harness-market.html)
- "Wire harness assembly automation": about $4.2B in 2025, rising to about $7.8B by 2034 (7.8% CAGR). Low-reliability vendor. — [Market Intelo](https://marketintelo.com/report/wire-harness-assembly-automation-market)
- Wire-harness processing equipment: $1.5-2.0B by 2025, growing only 0.5-1.5%/yr. A separate figure puts manufacturing equipment at $1.2-2.2B by 2026. — [MarketResearch.com (Prof Research)](https://www.marketresearch.com/Prof-Research-v4036/Wire-Harness-Processing-Equipment-Global-41362485); [MarketResearch.com](https://www.marketresearch.com/Prof-Research-v4036/Wire-Harness-Manufacturing-Equipment-Global-43931711)
- "Robotic cable harnesses" markets ($2.25B in 2025 per The Business Research Company; $4.2B per Market Intelo) appear to measure cables FOR robots, not robots handling cables. Do not use them as a proxy. — [TBRC](https://www.thebusinessresearchcompany.com/report/robotic-cable-harnesses-market-report); [Market Intelo](https://marketintelo.com/report/robotic-cable-harnesses-market)

### Inferences
- The addressable spend for a perception SDK is a small slice of automation-cell spend. If robotic harness and cable cells reach the low billions, perception software would be a small percentage of cell cost. No source quantifies this.
- AI-server and data-centre cabling may be the faster-growing niche: high value per unit and high urgency. No market sizing for it was found.

### Gaps
- No credible bottom-up estimate of labour cost in harness assembly was found (for example, headcount at Yazaki, Sumitomo or Aptiv).
- No market sizing was found for data-centre cable robotics or hose handling.

## 3. What perception approaches are used, and are occlusion, self-crossing and tangling named as key failure points?

### Takeaway
Industry systems use 2D or 3D vision for the rigid ends (connector or crimp pose) plus force/torque sensing for insertion. None of the deployed or near-deployed systems reviewed tracks the full cable state. They avoid it through fixtures, pre-assembly and design for automation.

Research names occlusion and real-time deformation estimation as the central open problems. Tangling and self-crossing appear mainly in research, not in industrial write-ups. No product or paper found offers calibrated per-point uncertainty.

### Cited Findings
**Industrial systems**
- **Cellios:** "The greatest challenge, however, is the cable itself." Crimp pose in the gripper changes with every handling operation. Two 2D cameras plus MVTec MERLIC give corrections, and a force-torque sensor controls insertion. Required accuracy is at least 0.1 mm. Occlusion is not mentioned. — [Robotics Tomorrow, Sep 2026](https://www.roboticstomorrow.com/story/2026/09/with-precision-and-clear-vision-robots-work-autonomously-in-wire-harness-manufacturing/27141/)
- **NVIDIA GB300**
  - SAM3 segments cables in an overhead RGB image, a centreline is fitted, and the robot grasps the midpoint. There is no cable shape tracking.
  - A custom connector pose estimator (DOPER) is trained on CAD synthetic data and fine-tuned on neural reconstructions, because "small size, textureless appearance, and variable attachment regions to the cables caused large errors".
  - Cables are "irregular, plastically deformable, and susceptible to wear-and-tear".
  - During insertion the connectors are occluded, so the policy uses force-torque, not images.
  - Tangling is mentioned only as a precondition ("not heavily tangled").
  - — [NVIDIA blog, Oct 2026](https://developer.nvidia.com/blog/the-machines-that-make-the-machines/)
- **Intrinsic challenge:** Top teams used the Intrinsic Vision Model for sub-millimetre connector pose from CAD meshes, sometimes cross-checked with YOLO. Stated difficulties were cable deformation (poorly simulated by rigid-body engines) and cables landing awkwardly and blocking insertion paths. Occlusion is not mentioned. — [Intrinsic, Sep 2026](https://www.intrinsic.ai/blog/posts/ai-for-industry-challenge)
- **AMS / Audi article:** "A wire is flexible and changes shape when it is picked up or placed down." Cameras verify component positions. Tangling is not mentioned. — [AMS, Sep 2026](https://www.automotivemanufacturingsolutions.com/automation/has-the-wire-harness-finally-become-robot-ready/2733395)
- **Vendor and academic 3D vision for harnesses** [historical/undated]
  - Photoneo case study (vendor claims): common 3D sensors failed on thin wires, and PhoXi was chosen. — [Photoneo](https://photoneo.com/case-study/3d-scanning-and-robotic-manipulation-of-wiring-harnesses-for-automotive-components)
  - KIT harness bin picking: 82% grasp success. — [KIT](https://publikationen.bibliothek.kit.edu/1000182824/161865515)
  - Bologna cable insertion: 82.5% success. — [Unibo](https://cris.unibo.it/retrieve/bb0a8362-33ec-4109-b807-48ca135bce2d/cable%20detection%20post%20print%20.pdf)
- **Brake-tube vendor cell:** 3D vision for bin location plus a force-torque sensor and a floating gripper absorbing about ±2 mm. Tube deformation shifts the pose after picking (vendor marketing). — [EVS](https://www.evsint.com/brake-tube-assembly-3d-vision-force-control-video/)

**Research (2024-2026)**
- **Chalmers, Wang et al. (RCIM 2026):** Harness assembly is hard due to "object deformability, occlusions, high variability, and workspace constraints". — [Chalmers](https://research.chalmers.se/en/publication/553103)
- **2026 Chalmers thesis:** Computer vision works best as a human-centred enabler, not a direct route to fully autonomous assembly of non-rigid objects. — [Chalmers](https://research.chalmers.se/en/publication/551870)
- **Systematic review (2023 preprint/2024 journal):** Found only 15 publications on vision in robotised harness assembly. Industry "has yet to introduce vision-based solutions" there. — [arXiv 2309.13744](https://arxiv.org/html/2309.13744v3)
- **Scopus-indexed review (May 2026):** Open gaps include "real-time deformation estimation of DLOs". Publisher not confirmed (search snippet only). — [Tec de Monterrey record](https://research.tec.mx/vivo-tec/display/AcademicArticleSCO_105029756014)
- **UniStateDLO** (Lv, Yu, Wang, Ji, Li; arXiv 2512.17764, Dec 2025): Diffusion-based DLO state estimation and tracking from partial point clouds, under initial, self and multi-object occlusion. Trained only on synthetic data, transferred zero-shot to real. The abstract says real-time and does not mention uncertainty estimation. Existing methods are "highly vulnerable to occlusions". — [arXiv](https://arxiv.org/abs/2512.17764)
- **UPETrack** (arXiv 2512.09283, Dec 2025): Tracking occluded DLOs. Abstract not read. — [arXiv](https://arxiv.org/pdf/2512.09283)
- **TrackDLO** (RA-L 2023 [historical]; dataset released Jul 2025): Motion coherence for occluded nodes, geodesic distance for self-intersection. Covers tip, mid-section and self-occlusion. — [Illinois Experts](https://experts.illinois.edu/en/publications/trackdlo-tracking-deformable-linear-objects-under-occlusion-with-/); [GitHub](https://github.com/RMDLO/trackdlo/blob/master/docs/LEARN_MORE.md)
- **Visuo-tactile cable 3D reconstruction under severe visual occlusion** (arXiv 2601.13979, 2026). It notes that most methods rely on RGB or RGB-D alone. — [arXiv](https://arxiv.org/html/2601.13979v1)
- Older occlusion and self-intersection trackers [historical]:
  - Wang et al., ICRA 2021, geometric constraints. — [NSF PAR](https://par.nsf.gov/servlets/purl/10316766)
  - MultiDLO, 2023. — [arXiv](https://arxiv.org/pdf/2310.13245)
- **AssistDLO** (arXiv 2605.06323, 2026): Assistive teleoperation for DLO manipulation. Not read in detail. — [arXiv](https://arxiv.org/pdf/2605.06323)

### Inferences
- There is a clear technical gap: research (UniStateDLO, TrackDLO) treats occlusion as the core problem but does not report calibrated per-point uncertainty. Industry avoids full-state estimation altogether. Calibrated hidden-segment uncertainty would be new in this space. Note: this is based on abstracts, not a full survey.
- Industry's actual pain points are connector and terminal pose at the 0.1 mm scale and contact-rich insertion, both handled with vision plus force/torque. Full-cable hidden-state estimation addresses upstream problems instead: grasp-point selection, routing through clips, and detecting a cable that has landed somewhere awkward. It does not address the insertion accuracy that dominates failures. An SDK would need to show value for routing, untangling or bin-picking steps.
- The 0.1 mm requirement is far below the reported error of the cloth-validated system (centimetre-scale). That suggests DLO use cases would be routing and grasp planning, not insertion.

### Gaps
- Most 2025-26 DLO papers were checked from abstracts or snippets only. Whether any report calibrated uncertainty needs a full-text check.
- Tangling as a named industrial failure mode: no industry source found. It appears only in research and as a precondition in the NVIDIA work.

## 4. Is there evidence of third-party perception licensing or partnerships in this segment, and what are price points?

### Takeaway
Perception in this segment is mostly bought as general machine-vision components (MVTec MERLIC, Photoneo sensors, Intrinsic Vision Model, Roboflow) or built in-house (NVIDIA DOPER, TARS-Vision). No DLO-specific perception licensing deal and no price points were found.

### Cited Findings
- **Bought:** Cellios licenses MVTec MERLIC (commercial machine-vision software) for its harness cells. MERLIC provides matching plus MQTT/REST integration. — [Robotics Tomorrow](https://www.roboticstomorrow.com/story/2026/09/with-precision-and-clear-vision-robots-work-autonomously-in-wire-harness-manufacturing/27141/)
- **Platform-provided:** Intrinsic provided its Vision Model (CAD-mesh-based pose) and Flowstate to the top 30 challenge teams. This is a platform-bundled perception model for cable and connector tasks. — [Intrinsic](https://www.intrinsic.ai/blog/posts/ai-for-industry-challenge); [Intrinsic event page](https://www.intrinsic.ai/events/ai-for-industry-challenge)
- **Platform partnership:** Intrinsic integrated NVIDIA Isaac foundation models for grasping into its platform (May 2024). — [TechCrunch](https://techcrunch.com/2024/05/06/alphabet-owned-intrinsic-incorporates-nvidia-tech-into-robotics-platform/); [Intrinsic](https://www.intrinsic.ai/blog/posts/intrinsic-and-nvidia-deepen-platform-integrations-for-intelligent-robotics)
- **Built in-house:**
  - NVIDIA built its own connector pose estimator (DOPER) after a generalist pose estimator failed. It used off-the-shelf SAM3 for cable segmentation. — [NVIDIA blog](https://developer.nvidia.com/blog/the-machines-that-make-the-machines/)
  - TARS uses its own TARS-Vision RGB-D, tactile hands and AWE 2.0 model. — [Mike Kalil](https://mikekalil.com/blog/tars-humanoid-robot-wire-harnless-assembly/)
- **Sensor vendor:** Photoneo sells 3D sensors, and a harness case study is published on its own site. — [Photoneo](https://photoneo.com/case-study/3d-scanning-and-robotic-manipulation-of-wiring-harnesses-for-automotive-components)
- **Inspection software:** Roboflow sells deployable harness-inspection models (edge, on-prem or API). Price not given on the page. — [Roboflow](https://roboflow.com/ai/wire-harness-inspection)
- **Pricing:** TARS pricing is not disclosed. — [Mike Kalil](https://mikekalil.com/blog/tars-humanoid-robot-wire-harnless-assembly/)

### Inferences
- The likely routes to market for a DLO hidden-state SDK are platform and partner channels: Intrinsic Flowstate's skill catalogue, NVIDIA Isaac, MVTec-style vision vendors, or integrators such as Cellios. Selling directly to Tier-1s looks less likely. Large players (NVIDIA, TARS, Foxconn/Intrinsic) currently build their own perception, which limits buy-side demand from them.
- Because the data-centre and AI-server players say they need flexible automation, they may be the earliest licensees. This is unconfirmed.

### Gaps
- No licensing deals, price lists or per-seat/per-robot pricing were found for any cable or DLO perception software. No pricing was found for robotic harness cells (Cellios, Komax robot options).
- No evidence was found of any company licensing third-party DLO shape-tracking specifically, as opposed to general vision.
