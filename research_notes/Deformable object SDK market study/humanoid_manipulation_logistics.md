# Humanoid / general-manipulation / robot-foundation-model companies and apparel-logistics automation working on cloth (as of Dec 2026)

Scope note: 15 searches, no full-page fetches. Most findings come from search-result summaries of the cited pages. Where only an aggregator or a single secondary source backs a claim, it is flagged **[unverified]**. Items dated before 2026 are marked **(historical)**.

## Q1. Which humanoid / general-manipulation companies have shown cloth or laundry folding, what was shown, and what have they raised?

### Takeaway
Laundry folding is now the standard showcase task for robot foundation-model companies. Physical Intelligence, Figure, Dyna, Google DeepMind, 1X, Weave and many Chinese firms all show it. Only Dyna (napkins and towels in restaurants and hotels) has a sustained, quantified, commercial cloth deployment. Every major player says it builds the policy end to end, and none uses a separate cloth-state model. Funding is very large: Figure was valued at $39B (Sep 2025), Physical Intelligence at about $11B (2026) and in talks at about $20B, and Dyna is in talks at $3B.

### Cited Findings

**Physical Intelligence (pi), San Francisco: robot foundation models (VLA)**
- π*0.6 paper (Nov 2025, historical but current line): the laundry tasks are T-shirts/shorts and "diverse laundry", 11 item types (towels, button-ups, sweaters, jeans, T-shirts, shorts, polos, skirts, long-sleeves, socks, underwear). The final model is in the 90%+ success range on all tasks except diverse laundry. For T-shirts/shorts, success was already near the maximum after supervised fine-tuning, and RL ("Recap") mainly raised throughput. — [π*0.6 arXiv](https://arxiv.org/html/2511.14759); [π*0.6 PDF](https://www.pi.website/download/pistar06.pdf)
- Blog claim: Recap cuts failure rates by 2x or more, and the robot folded novel laundry in a new home for hours without interruption. — [pi blog π*0.6](https://www.pi.website/blog/pistar06)
- π0.7 (2026) reports laundry results on T-shirts/shorts and on a button-up shirt (the hardest item). It also claims it folded laundry on a robot platform with no laundry data for that robot (cross-embodiment transfer). The exact numbers were not retrieved because they appear only in charts. — [pi blog π0.7](https://www.pi.website/blog/pi07); [π0.7 arXiv](https://arxiv.org/pdf/2604.15483)
- Older interview: about 80% success at an earlier, unspecified stage (historical, not comparable). — [note.com interview](https://note.com/kmoriyama/n/na646cd808307?hl=en)
- Funding: $400M at about $2.4B (2024), $600M at about $5.6B (2025), and a 2026 round at about $11–11.5B. Sources conflict slightly on the exact 2026 figure. Bloomberg reported on 27 Oct 2026 talks to raise at least $1B at about $20B, led by Avenir and Lux; this had not closed. — [Wikipedia](https://en.wikipedia.org/wiki/Physical_Intelligence_Inc.); [aiaffairs (Bloomberg recap)](https://www.aiaffairs.com/markets/physical-intelligence-20-billion-valuation-funding-talks/); [valueaddvc](https://valueaddvc.com/pulse/physical-intelligence-20b-valuation-funding-talks-2026) [aggregators; exact valuations approximate]

**Figure AI, Sunnyvale: humanoid (Figure 02/03), Helix VLA**
- "Helix Learns to Fold Laundry" (Aug 2025, historical; ran on Figure 02): Figure called it the first humanoid with multi-fingered hands to fold laundry fully autonomously with an end-to-end neural network. The model and training hyperparameters were unchanged; only data was added. The robot picks towels from a mixed pile, adapts its fold strategy to the starting state, returns extra items after multi-picks, traces edges and untangles. — [Figure blog](https://www.figure.ai/news/helix-learns-to-fold-laundry); [Futurism](https://futurism.com/video-humanoid-robot-laundry)
- **Key for a perception SDK:** Figure explicitly says Helix works *without explicit object-level representations*, because such representations are "brittle and unreliable" for deformable items. — [Figure blog](https://www.figure.ai/news/helix-learns-to-fold-laundry) (via search snippet)
- Helix 02 (Jan 2026) extended control to the whole body. — [Wikipedia](https://en.wikipedia.org/wiki/Figure_AI). Helix 2.5 reportedly folded towels and made beds in 30 unfamiliar homes (undated in results) — [Gulf News](https://gulfnews.com/technology/video-robot-walks-into-30-stranger-homes-then-makes-beds-folds-towels-and-cleans-up-1.500677555) [unverified against Figure primary]
- Funding: $675M Series B at $2.6B (2024), then a Series C of over $1B at a $39B valuation (Sep 2025). More than 350 Figure 03 units delivered by Apr 2026. — [Wikipedia](https://en.wikipedia.org/wiki/Figure_AI)
- No published success rates or speeds for laundry were found.

**Dyna Robotics, Bay Area: foundation model plus stationary arms, commercial folding**
- DYNA-1 (Apr/May 2025, historical): a 24-hour autonomous napkin-folding run at 99.4% success, zero interventions, about 60% of human speed, 700+ napkins (other outlets say 850+ or 900+). An earlier recipe reached about 80%. These are company figures. — [Dyna research page](https://www.dyna.co/research/dyna-1); [Robotics & Automation News](https://roboticsandautomationnews.com/2025/05/01/dyna-robotics-unveils-breakthrough-in-robust-real-world-embodied-ai/90152/)
- 99.9% self-reported at the HITEC 2025 trade-show demo; not third-party-verified and not a customer site. — [DEPLOY registry](https://registry.deploy.report/brains/dyna-1)
- Deployments: napkins at Din Tai Fung (chain rollout announced Aug 2026) and towels at Best Western hotels. — [robotsbeat (BI recap)](https://robotsbeat.com/dyna-robotics-300m-funding-talks-3b-valuation/)
- Funding: $120M Series A at more than $600M (2025; CRV, First Round, Nvidia, Amazon, Salesforce). Business Insider reported on 2 Dec 2026 talks for about $300M at about $3B with DCVC expected to lead; not closed. — [robotsbeat](https://robotsbeat.com/dyna-robotics-300m-funding-talks-3b-valuation/); [wisevoter](https://wisevoter.com/world/us/ca/san-francisco/2026/12/02/dyna-robotics-talks-raise-300-million)
- Positioning: co-founder Jason Ma's public theme is "Robot demos are easy, reliability is hard." — [AI Engineer talk](https://ai.engineer/talks/Sjfz1TqxzEs-robot-demos-are-easy-reliability-is-hard)

**Google DeepMind: Gemini Robotics**
- Gemini Robotics 2.5 (coverage dates it 10 Nov 2026): "hundreds of everyday skills, from folding laundry…". It is rolling out to partners (Agile Robots, Apptronik, Boston Dynamics), not to the public. — [DeepMind on X](https://x.com/GoogleDeepMind/status/2120169787896525104); [cryptobriefing](https://cryptobriefing.com/gemini-robotics-2-5-launch-everyday-skills/)
- Reliability: folding pants with a board went from 0% to 40% success (versus pastry packing going from 5% to 100%). — [Digg summary](https://digg.com/ai/g9wjka4m) [unverified against DeepMind primary]
- 2025 on-device variant also showed laundry folding (historical). — [automate.org](https://www.automate.org/robotics/industry-insights/google-deepmind-debuts-gemini-robotics-on-device-visual-language-model)

**1X Technologies (Norway/US): NEO home humanoid**
- Price: $20,000 or $499/month, with target delivery in 2026. Laundry, tidying and kitchen tasks are teleoperated by design; no verified customer deliveries as of 25 Nov 2026. — [theplanettools](https://theplanettools.ai/blog/1x-neo-first-consumer-humanoid-dated-priced-teleop-caveat-may-2026); [heise](https://www.heise.de/en/news/Humanoid-robot-Neo-to-help-in-households-from-2026-for-20-000-US-dollars-10962668.html)
- "About 2 min per sweater" folding is an unverified company claim. — [Max Robotics](https://www.max-robotics.com/en/companies/1x-technologies) [unverified]
- Funding is inconsistent across sources: $136.5M confirmed per trackers versus about $375M cumulative by Apr 2026. A reported SoftBank majority-stake talk at about $6B (versus about $10B sought) and an EQT deal for up to 10,000 units are both reported, not confirmed. — [embodyvc](https://embodyvc.com/companies/1x-technologies/); [lostjobs.ai](https://lostjobs.ai/robotics/softbank-1x-6b-control-neo-teleop/) [low-reliability sources]

**Tesla Optimus**
- Shirt-folding video (Jan 2024, historical): Musk acknowledged it was teleoperated, not autonomous. — [TechCrunch](https://techcrunch.com/2024/01/15/elons-tesla-robot-is-sort-of-ok-at-folding-laundry-in-pre-scripted-demo); [New Atlas](https://newatlas.com/robotics/tesla-optimus-folds-shirt/)
- No verified autonomous Tesla cloth demo was found. One blog claiming autonomy cites no primary source. — [optimusk.blog](https://optimusk.blog/blog/tesla-optimus-demos-real-world/) [unverified]

**Weave Robotics (YC): home laundry-folding robot**
- Isaac 0, a stationary tabletop folder of clean laundry, has shipped in the SF Bay Area since Feb 2026. Isaac 1 (wheeled) was planned for fall 2026. Price is reported variously as $3,999, $7,999 or $9,999 [conflicting]. — [Sacra](https://sacra.com/c/weave-robotics/); [angelsround](https://www.angelsround.com/p/weave)
- Funding: $500K pre-seed (Oct 2024, YC-led) is the only consistent figure. A claimed $340M Series B at $1.2B is uncorroborated. — [seedtable](https://seedtable.com/companies/weave-robotics); [roboticsintl](https://www.roboticsintl.com/article/weave-robotics-isaac-1-leads-laundry-folding-push-among-unicorn-startups) [unreliable]

**Chinese players**
- Astribot (Stardust Intelligence): the S1 is known for clothes-folding demos, and the cheaper T1 (orders opened May 2026) lists laundry folding as a use. — [Korthos](https://korthosrobotics.com/research/astribot-is-the-latest-chinese-unicorn); [originofbots](https://www.originofbots.com/robot/astribot-t1-by-stardust-intelligence-details-specifications-rating)
- GigaAI (Wuhan): 100 SeeLight S1 units in household trials; folding one garment can take more than 10 minutes. — [Interesting Engineering](https://interestingengineering.com/ai-robotics/china-humanoid-robot-enters-real-homes)
- X Square Robot: about 3 garments folded per hour in a home visit, with a human housekeeper doing most chores. — [Rest of World](https://restofworld.org/2026/china-ai-robotics-training-data/)
- Unitree G1: smooth on curated similar T-shirts, but failed on guest-supplied shirt, down vest and sweater. — [Washington Post opinion](https://www.washingtonpost.com/opinions/interactive/2026/06/08/this-ai-robot-promises-fold-your-laundry-would-you-buy-it/)
- WRC 2026 (Beijing, Aug): a booth robot failed to fold a shirt after several minutes; other booths showed successful pick-and-fold. Shandong "robot schools" train humanoids on laundry folding. — [People's Daily](https://en.people.cn/n3/2026/0821/c90000-20491142.html); [BGR](https://www.bgr.com/2131739/china-robot-schools-training-humanoids-to-fold-clothes-wipe-tables/)
- No AgiBot or Galbot cloth results were found in this pass.

### Inferences
- Frontier VLA companies (pi, Figure, DeepMind, Dyna) are **competitors in approach** rather than natural buyers. They publicly bet on end-to-end policies, and Figure explicitly rejects explicit object representations for cloth. A cloth state-estimation module is a harder sell to them as a runtime component. It could be pitched as an **evaluation, monitoring or data-labelling tool**: measuring fold quality and garment state for success detection, reward signals (π*0.6's Recap uses value/advantage signals) or dataset curation.
- Teleop-heavy and lower-tier humanoid makers (1X, the Chinese home-robot firms, Weave) and partners receiving Gemini Robotics (Apptronik, Agile Robots) are more plausible **partners or buyers**. Their public cloth reliability is weak (minutes per garment, failures on varied garments), and they are less likely to have in-house deformable perception teams.
- Dyna's commercial wedge is cloth (napkins and towels), so Dyna is both a reference customer type and a potential competitor.

### Gaps
- No exact π0.7 laundry success numbers were retrieved (chart-only).
- No Figure laundry success rate or throughput published.
- The Gemini Robotics 2.5 "0→40% pants" figure is unverified against the primary source.
- Agility, Apptronik (own demos), Skild AI and Covariant/Amazon cloth demos were not searched within the call budget. The Covariant-team licensing deal with Amazon (2024) is known from background knowledge, but no source was retrieved, so it is not stated as a finding here.
- 1X funding and the SoftBank deal remain unconfirmed by primary or tier-1 sources.

## Q2. Which companies automate apparel logistics (returns, refolding, polybagging, packing), and how do they handle cloth?

### Takeaway
Apparel-logistics automation is mostly about **grasping, identifying and sorting** crumpled returned garments, not folding. The flagship 2026 deployment is Sereact + Zalando + CEVA (dual-arm, live since Oct 2026). Folding or flattening appears mainly in laundry-industry niches (sewts towel feeding) and is claimed but not confirmed for returns.

### Cited Findings
- **Sereact (Stuttgart):** On 7 Oct 2026, Sereact, Zalando and CEVA announced live dual-arm robot returns processing at CEVA sites in Greven (DE) and Świebodzin (PL). Sereact's "Cortex" physical-AI platform grasps, identifies and sorts fashion returns without per-item training or SKU profiles. It is delivered as Robotics-as-a-Service by CEVA and described as phase one of Europe-wide returns automation. — [CEVA press release](https://www.cevalogistics.com/en/news-and-media/newsroom/press-release/sereact-zalando-ceva-start-ai-powered-automated-returns); [Sourcing Journal/WWD](https://wwd.com/sourcing-journal/logistics/zalando-returns-robotics-ai-sereact-ceva-reverse-logistics-automation-1239334165/)
- Zalando joined Sereact's Series B as a strategic investor in July 2026 (one source says $6M of a $116M raise). About 50% of Zalando's online sales are returned, processed at about 20 European sites. Returned clothes arrive crumpled and badly packed. — [Supply Chain Digital](https://supplychaindigital.com/operations/ceva-and-zalando-use-ai-robots-for-fashion-returns); [AI Founders](https://aifounders.cz/en/sereacts-robots-already-fold-your-returns-zalandos-money-is-for-the-job-they-cant-do-yet/)
- Conflict: AI Founders claims Sereact's dual-arm system is "already folding returned clothes", but the CEVA/Zalando press coverage mentions only grasp/identify/sort. **The folding claim is unverified.** — [AI Founders](https://aifounders.cz/en/sereacts-robots-already-fold-your-returns-zalandos-money-is-for-the-job-they-cant-do-yet/) vs [CEVA](https://www.cevalogistics.com/en/news-and-media/newsroom/press-release/sereact-zalando-ceva-start-ai-powered-automated-returns)
- **sewts (Munich):** The VELUM robot feeds and handles towels for industrial laundries, with a claimed rate of about 700 textiles per hour. It raised a €7M Series A in Aug 2023 (historical), earmarked for laundries and expansion into e-commerce clothing returns. No 2026 round was found. — [Sourcing Journal](https://sourcingjournal.com/topics/technology/sewts-7-6-million-series-a-funding-robotic-automation-clothing-ecommerce-returns-450923); [Korthos](https://korthosrobotics.com/research/sewts-is-turning-towel-feeding-robots-into-a-laundry-automation-layer)
- **NEURYN Robotics (Madrid):** routes returned garments to restock, repair or recycling (inspection and routing, not folding); a finalist at CoCreate Pitch London 2026. — [TrendHunter](https://www.trendhunter.com/trends/circular-fashion-technology)
- **Soft Robotics (Boston):** SuperPick polybag picking for fulfilment and returns (2020, historical). It picks bagged items and does not manipulate the garment itself. — [BusinessWire](https://www.businesswire.com/news/home/20200304005331/en/Soft-Robotics-Solves-Costly-Reverse-Logistics-Problem-in-E-commerce)
- **SoftWear Automation (Atlanta), sewing, not logistics:** a $20M Series B1 led by Bestseller (Aug 2025). Third-generation T-shirt Sewbot worklines were expected to be commercial in H1 2026; the launch is not confirmed. — [WWD/Sourcing Journal](https://wwd.com/sourcing-journal/industry-news/softwear-automation-bestseller-investment-series-b1-sewbot-commercialization-1238855718/); [Yahoo Finance](https://finance.yahoo.com/news/softwear-automation-secures-20m-advance-113031083.html)
- **Sewbo (Seattle):** stiffens fabric with a polymer so that standard robots can handle it. Its status is conflicting (active versus "dissolved 2022") and unverified. — [Innovation in Textiles](https://www.innovationintextiles.com/the-return-of-the-sewbot/)
- Consumer laundry folders FoldiMate and Laundroid are defunct (historical cautionary cases). — [FoldiMate](https://en.wikipedia.org/wiki/FoldiMate); [Laundroid](https://en.wikipedia.org/wiki/Laundroid)

### Inferences
- In returns, the immediate cloth problem is **identifying and grasping crumpled garments**, with flattening or refolding as the next step. "Zalando's money is for the job they can't do yet" suggests folding is the next frontier. A garment-state estimator (spread, fold state, visible surfaces for defect inspection) maps directly onto that next step. Sereact, sewts and NEURYN-type firms are plausible **partners or buyers**, though Sereact builds its own "Cortex" platform and may treat perception as core IP.

### Gaps
- Pickle Robot was not checked for apparel; it is mainly a parcel unloading company.
- No source confirmed any warehouse robot that *refolds and polybags* returned garments at scale in 2026.
- Throughput and accuracy figures for Sereact returns were not found.

## Q3. Do these companies license third-party perception or build in-house? Any cloth or deformable-perception deals?

### Takeaway
No public licensing of a third-party cloth or deformable-perception module and no acquisition of a cloth-perception startup were found. The public stance of the frontier players is end-to-end and in-house.

### Cited Findings
- Figure uses an in-house Helix VLA, end to end, and explicitly rejects explicit object-level representations for deformables. — [Figure blog](https://www.figure.ai/news/helix-learns-to-fold-laundry)
- Sereact uses its own "Cortex" physical-AI platform. — [CEVA](https://www.cevalogistics.com/en/news-and-media/newsroom/press-release/sereact-zalando-ceva-start-ai-powered-automated-returns)
- Google DeepMind distributes its *model* to partners (Apptronik, Agile Robots, Boston Dynamics). Partners therefore consume third-party AI, which sets a precedent for licensing a robot-brain component, though not a perception module. — [cryptobriefing](https://cryptobriefing.com/gemini-robotics-2-5-launch-everyday-skills/)
- The closest perception deal found is Cognex acquiring RealSense (22 Sep 2026), which covers general depth and vision hardware used in humanoids, not cloth. — [Wikipedia: RealSense](https://en.wikipedia.org/wiki/RealSense) [press release not opened]
- No acquisitions or licensing deals involving cloth perception were found in a targeted search. — (negative result; search returned only research papers, e.g. [Frontiers review 2026](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2026.1752914/pdf))
- EU research activity exists: the ROMANDIC project published white papers on robotic textile manipulation in 2026. — [ROMANDIC white book](https://project-romandic.eu/wp-content/uploads/2026/05/RTM_White_book.pdf)

### Inferences
- The licensing market for a cloth perception module is unproven. The most realistic entry points are (a) logistics and laundry integrators that build modular pipelines (sewts, NEURYN, Sereact-like firms), (b) model-licensee hardware makers (Apptronik, Agile Robots) that need task-level add-ons, and (c) evaluation, data and benchmark tooling for VLA labs.

### Gaps
- Not checked: Amazon/Covariant, Skild AI, Agility and Apptronik statements on perception sourcing; NVIDIA Isaac/GR00T perception components as a possible platform competitor.

## Q4. What reliability gaps are publicly acknowledged for cloth tasks?

### Takeaway
Reliability holds on narrow, uniform items (napkins, towels, T-shirts) and drops sharply on diverse garments (button-ups, pants, sweaters, vests). Speed is a second gap: from about 60% of human speed at best down to more than 10 minutes per garment.

### Cited Findings
- pi: 90%+ on all tasks except "diverse laundry", which is the hard case; the button-up shirt is singled out as hardest. — [π*0.6 arXiv](https://arxiv.org/html/2511.14759); [π0.7 blog](https://www.pi.website/blog/pi07)
- Dyna: 99.4% on napkins at about 60% of human speed (one narrow item type). The company says other models plateau around 80% on single-episode dexterous tasks. — [Dyna](https://www.dyna.co/research/dyna-1)
- DeepMind Gemini Robotics 2.5: pants folding with a board reaches only 40% [unverified]. — [Digg](https://digg.com/ai/g9wjka4m)
- GigaAI: more than 10 minutes per garment; X Square: about 3 garments per hour. — [Interesting Engineering](https://interestingengineering.com/ai-robotics/china-humanoid-robot-enters-real-homes); [Rest of World](https://restofworld.org/2026/china-ai-robotics-training-data/)
- Unitree G1 failed on non-curated garments (shirt, down vest, sweater). — [Washington Post](https://www.washingtonpost.com/opinions/interactive/2026/06/08/this-ai-robot-promises-fold-your-laundry-would-you-buy-it/)
- 1X NEO laundry is teleoperated by design. — [theplanettools](https://theplanettools.ai/blog/1x-neo-first-consumer-humanoid-dated-priced-teleop-caveat-may-2026)
- Tesla's 2024 shirt fold was teleoperated (historical). — [TechCrunch](https://techcrunch.com/2024/01/15/elons-tesla-robot-is-sort-of-ok-at-folding-laundry-in-pre-scripted-demo)
- Figure's acknowledged failure modes are implicit in its recovery behaviours: multi-pick errors, tangles, and variable starting configurations. — [Figure blog](https://www.figure.ai/news/helix-learns-to-fold-laundry)
- Academic state: most studies use small towels or napkins, few use complex garments; perception pipelines need large-scale annotation, and deformation and occlusion complicate labelling. — [Frontiers systematic review, Feb 2026](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2026.1752914/pdf)

### Inferences
- The publicly acknowledged gaps (garment diversity, hidden or occluded state in crumpled piles, multi-pick detection, success detection) are exactly where a calibrated cloth state estimator with uncertainty could add value. The strongest pitch is as a measurement and monitoring layer: success/failure detection and fold-quality scoring for VLA training and deployment.

### Gaps
- No independent (third-party) benchmark of the commercial laundry systems was found; nearly all success rates are self-reported.
