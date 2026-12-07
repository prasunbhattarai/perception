# Logistics/packaging deformables and deformable-object perception/simulation vendors (as of 7 Dec 2026)

Scope notes: about 20 search/fetch calls. Many funding figures come from aggregators, and these are flagged. Items before 2024 are marked HISTORICAL. One fetch (the Cognex/Soft Robotics polybag case study) failed with HTTP 429, so its content is known only from the search snippet.

## (A) Which warehouse/picking/packaging robotics companies say polybags/deformables are hard, and how do they handle them? Funding and deployments

### Takeaway
Every major piece-picking vendor lists polybags, pouches and bagged apparel as a "long tail" hard case. They handle them with compliant/suction grippers, learned grasp-point selection (2.5D depth, grasp-success models) and fleet data. None found estimates the full shape or hidden state of a bag. A deformable item is treated as "find a graspable surface patch", not "know where every point is". Money is flowing to these vendors (Sereact $110M+ Series B in 2026; Dexterity about $95–105M rounds), but they build perception in-house as part of a vertically integrated cell.

### Cited Findings
**General framing**
- Trade press frames the polybag case as a deformable polybag draped over a rigid shrink-wrapped box in clutter. The hard part is identifying the target, estimating its pose and grasping without crushing or slipping. "Highly reflective packaging" is listed as part of the "long tail" (about the last 5% of items). — [Robotics & Automation News, Jun 2025](https://roboticsandautomationnews.com/2025/06/16/robotic-piece-picking-inside-the-quest-for-human-level-dexterity/92089/)
- Same article: RightHand grippers combine compliant fingers with a central suction cup, and the AI picks fingers, suction or both within milliseconds. Soft Robotics uses inflatable silicone grippers that conform to items. Covariant uses RL refined by pick success/failure, sped up with physics simulation and shared across the fleet. None of these is described as estimating deformable state. — [Robotics & Automation News](https://roboticsandautomationnews.com/2025/06/16/robotic-piece-picking-inside-the-quest-for-human-level-dexterity/92089/)

**Amazon (incl. Covariant)**
- Amazon's Vulcan Pick picks targeted items from deformable fabric pods. It ran in a live warehouse for over 6 months and handled more than 12,000 customer orders. The stated main difficulty is pulling neighbouring items out with the target, which the authors say calls for better 3D scene understanding and adaptive motion control. — [Amazon Science publication](https://www.amazon.science/publications/vulcan-pick-a-robotic-system-for-picking-targeted-objects-from-fabric-pods)
- Amazon's Sparrow picks individual products, and an Amazon spokesperson said it can identify about 65% of Amazon's product inventory (identification coverage, not handling success). HISTORICAL (2022). — [TechCrunch, Nov 2022](https://techcrunch.com/2022/11/10/amazon-debuts-sparrow-a-new-bin-picking-robot-arm/?guccounter=1); [About Amazon](https://www.aboutamazon.com/news/operations/amazon-introduces-sparrow-a-state-of-the-art-robot-that-handles-millions-of-diverse-products)
- Covariant RFM-1 (Mar 2024) is an 8B-parameter model trained on images and video from warehouse robots. Amazon took a non-exclusive licence to Covariant's technology, hired about 25% of staff, and the founders joined Amazon. — [SiliconANGLE, Mar 2024](https://siliconangle.com/2024/03/11/covariant-develops-video-generating-llm-powering-warehouse-robots/); [Wikipedia: Covariant](https://en.wikipedia.org/wiki/Covariant_(company))
- UNVERIFIED/weak: a data-vendor page claims Covariant's sim-to-real grasping "struggles with deformable items (bags, pouches, clothing)". This is third-party marketing, not a Covariant statement. — [claru.ai](https://claru.ai/for/covariant)
- Academic precedent from Amazon-adjacent work: "Vision and Control for Grasping Clear Plastic Bags" (2023, HISTORICAL) and "Demonstrating Large-Scale Package Manipulation via Learned Metrics of Pick Success" (2023, HISTORICAL; learned pick-success metrics rather than object-state models). — [arXiv 2305.07631](https://arxiv.org/pdf/2305.07631); [arXiv 2305.10272](https://arxiv.org/pdf/2305.10272)

**RightHand Robotics**
- The homepage says RightPick has handled hundreds of thousands of SKUs, including poly bags. — [RightHand Robotics](https://righthandrobotics.com/)
- A third-party profile says the suction + three compliant fingers gripper handles rigid boxes and soft polybags without tool change. — [note.com profile](https://note.com/gen_ai/n/n6e9bf5c154b2?hl=en)

**OSARO**
- A Feb 2025 patent announcement covers depth-estimation software that lets robots grasp irregular/deformable items, with bagged apparel named as an example. — [Robotics Tomorrow, Feb 2025](https://www.roboticstomorrow.com/news/2025/02/27/osaro-secures-patent-for-ai-powered-robot-grasping-technology/24314)
- OSARO Robotic Bagging System at Zenni Optical: 3 systems pick eyeglass cases, scan them and place them into polybags, integrated with an automated bagger (partner Pregis). OSARO says the items are "uniformly difficult for traditional machine vision" because of "identical, shiny, translucent packaging, and jumbled randomly in a bin". No robot throughput was disclosed (the human team does 10 orders/min). HISTORICAL (Jun 2022). — [Robotics 24/7](https://www.robotics247.com/article/osaro_zenni_optical_deploy_precise_robotic_bagging_system)
- Weak source: SightWorks is described as built for cluttered bins and reflective/deformable packaging. — [Learn AI wiki (user-edited)](https://ai.miraheze.org/wiki/Osaro)

**Plus One Robotics**
- Its vision system is described as handling box, polybag, envelope and irregular parcels, with grippers shaped to avoid grabbing neighbouring parcels. HISTORICAL (about 2023 press item). — [CDO Magazine](https://www.cdomagazine.tech/others/plus-one-robotics-expands-automation-capabilities-with-new-depalletization-and-gripper-technologies)

**Sereact (Germany)**
- $110M Series B in Apr 2026, led by Headline. — [F-Prime Robotics Roundup #28, Apr 2026](https://roboticsroundup.substack.com/p/robotics-roundup-28-april-2026)
- Zalando joined as a strategic investor in Jul 2026. One aggregator puts the round at $116M and total funding at about $146–148M (aggregator, unverified). — [FashionNetwork, Jul 2026](https://us.fashionnetwork.com/news/Zalando-invests-in-sereact-a-warehouse-robotics-specialist,1854560.html); [Teardown](https://www.teardown.ai/companies/sereact)
- Sereact dual-arm robots run live at CEVA sites in Greven (DE) and Świebodzin (PL), processing Zalando fashion returns with the Cortex platform. Clothes "can be folded, crumpled, partially packed or completely unfamiliar". Sereact claims it handles unseen items without per-item training (company claim). It was not confirmed whether the robots handle sealed polybags or loose garments. — [FashionNetwork, Oct 2026](https://ww.fashionnetwork.com/news/Zalando-deploys-robots-for-returns,1874130.html); [Supply Chain Digital](https://supplychaindigital.com/operations/ceva-and-zalando-use-ai-robots-for-fashion-returns)

**ABB**
- The Robotic Fashion Inductor targets "highly deformable items like pouches with apparel (polybags)". ABB claims up to 1,300 picks/h peak and >99.5% picking accuracy (vendor claim). — [ABB product page](https://new.abb.com/products/robotics/functional-modules/item-picking-family/robotic-fashion-inductor)

**Zalando (buyer view)**
- Zalando says polybags are the most practical option because they are light, hard to tear and transparent (fast item ID/barcode scan), and it is working on reducing them. — [Zalando corporate](https://corporate.zalando.com/en/node/10553)

**Bagging/packaging OEMs**
- CMES Robotics + PAC Machinery launched a robotic bagging system at PACK EXPO Las Vegas (Sep 2025): AI piece-picking feeding a paper or poly bagger. — [Robotics Tomorrow, Sep 2025](https://www.roboticstomorrow.com/news/2025/09/15/cmes-robotics-and-pac-machinery-partner-to-launch-next-generation-robotic-bagging-system-at-pack-expo-las-vegas-2025/25529/)
- Cognex + Soft Robotics case study: a German retailer uses a vision-guided robot plus scan tunnel for polybag bin-picking in a re-inventory process (from search snippet only; the page fetch failed). — [Cognex customer story](https://cognex.com/customer-stories/logistics/cognex-and-soft-robotics-overcome-polybag-challenges-during-reinventory-process)
- Yango Tech Robotics (LogiMAT 2025) claims picking from mixed totes including polybags, adapting the grip to deformability and weight (vendor blog). — [Yango Tech Robotics](https://robotics.yango.com/articles/article-005/)
- Automated poly-bagging machine market estimates conflict: about $1.99B vs $1.4B for 2025 (ESTIMATES, low-quality report vendors). — [Research and Markets](https://www.researchandmarkets.com/reports/6089807/poly-bagging-machines-market-report); [Future Market Insights](https://www.futuremarketinsights.com/reports/automated-poly-bagging-machines-market)

**Other funding (aggregators, unverified)**
- Dexterity: totals conflict ($296M per [Multiples](https://multiples.vc/private-comps/dexterity) vs $396M per [NewMarketPitch](https://newmarketpitch.com/blogs/news/industrial-robotics-top-startups-fundraising)). It had a $95M Series C in Mar 2025 led by Lightspeed and Sumitomo ([NewMarketPitch](https://newmarketpitch.com/blogs/news/robotics-funding-analysis)) and a roughly $105M Form D dated 3 Jun 2026 ([robottraining.jobs](https://robottraining.jobs/research/robot-training-industry-funding)).
- Nimble: $106M Series C at a reported $1B valuation, Oct 2024 ([robottraining.jobs](https://robottraining.jobs/research/robot-training-industry-funding)).
- Ambi Robotics: last round found was a $32M Series B, Oct 2022 (HISTORICAL; [NewMarketPitch](https://newmarketpitch.com/blogs/news/industrial-robotics-top-startups-fundraising)).

**Academic**
- PP-Tac (2025): 87.5% success grasping thin deformable objects such as plastic bags with tactile dexterous hands, on flat surfaces. — [arXiv 2504.16649](https://arxiv.org/pdf/2504.16649)
- Frontiers 2025: CNN detection and pick-and-place tracking of transparent plastic bags. The authors name deformable-bag manipulation as the next step. — [Frontiers in Robotics and AI](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2025.1506290/full)

### Inferences
- In logistics, the "state" of a polybag is reduced to a graspable patch plus identity (barcode). The task is pick-and-place, not shape-dependent manipulation. Full occluded-point estimation is mostly over-specified for plain bin picking. Where it could matter: bag opening/insertion (bagging), returns processing of loose garments (Sereact/CEVA/Zalando), and preventing collateral pulls from fabric pods (Amazon Vulcan's stated issue).
- These vendors are vertically integrated (hardware + perception + fleet data). Fleet data is their moat, so they are unlikely to buy third-party perception for the core grasp loop. The more plausible way in is as a test/validation or simulation-data supplier, or a module for a specific bag-opening/inserting step.

### Gaps
- No company publishes polybag-specific success rates against an independent benchmark. All performance numbers are vendor claims.
- No source found for Sparck, Packsize, Ranpak or Sealed Air/AutoBag robotic bag-opening perception. Berkshire Grey and Nimble polybag-specific statements were not found.
- No primary press release was checked for Dexterity, Nimble or Ambi funding.

## (B) Startups, products and open tools for deformable-object perception, tracking, simulation or evaluation; funding and pricing

### Takeaway
Simulation is crowded and increasingly free: NVIDIA Newton 1.0 (open-source, with cloth/cable/volumetric solvers, Mar 2026), Style3D SynReal (commercial, Feb 2026), and well-funded sim-first robot-foundation-model companies (Genesis AI, $105M seed plus a reported $500M Series A). No dedicated commercial product for deformable-object state estimation/tracking with calibrated uncertainty, or for deformable perception testing/benchmarking, was found. That niche looks empty in what was searched (absence of evidence, not proof).

### Cited Findings
- **NVIDIA Newton 1.0** became generally available around 17 Mar 2026. It is an open-source GPU physics engine built on Warp + OpenUSD, co-developed with Google DeepMind and Disney Research under the Linux Foundation, with a Vertex Block Descent solver for cables, cloth and volumetric materials. It integrates with Isaac Lab 3.0. Samsung works with Lightwheel on Newton deformable simulation for cable manipulation in refrigerator assembly. No perception/state-estimation features or pricing are mentioned. NVIDIA claims its Isaac/Omniverse installed base exceeds 2M robots. — [Dataconomy, Mar 2026](https://dataconomy.com/2026/03/17/nvidia-launches-newton-1-0-physics-engine-for-industrial-robot-training/); [NVIDIA developer blog](https://developer.nvidia.com/blog/announcing-newton-an-open-source-physics-engine-for-robotics-simulation/)
- A secondary source lists Newton's deformable solvers as XPBD, VBD and a Style3D cloth solver (not confirmed on the primary page). — [Medium summary](https://medium.com/the-ai-entrepreneurs/nvidia-newton-1-0-open-source-physics-engine-for-robotics-sim-to-real-e9be3a857f6a)
- **Style3D (Hangzhou, founded 2015)** launched SynReal in Feb 2026 (Sim engine, Arena training platform, Core model on synthetic interaction data) for robots handling fabrics, fruit, plastic bags and skin. It claims about 20% lower error and 5–10x the speed of Isaac Sim (vendor claims) and uses IPC contact. Some technology behind Galbot's laundry-folding robot reportedly came from Style3D. No funding or pricing disclosed. — [KrASIA](https://kr-asia.com/style3ds-fashion-tech-offers-unexpected-answer-to-a-tough-robotics-problem)
- **Genesis AI** came out of stealth Jul 2025 with a $105M seed (Eclipse, Khosla co-led). It builds a robotics foundation model on a physics-simulation platform and reportedly raised a $500M Series A in Nov 2026 (Khosla, Premji Invest, Eclipse). — [TechFundingNews](https://techfundingnews.com/genesis-ai-105m-seed-funding/); [TechCrunch, 17 Nov 2026](https://techcrunch.com/2026/11/17/genesis-ai-raises-500-million-to-deploy-electric-glove-wearing-robots/); [TechCrunch, May 2026](https://techcrunch.com/2026/05/06/khosla-backed-robotics-startup-genesis-ai-has-gone-full-stack-demo-shows/)
- **Research-grade neural/deformable simulators (no company or funding):** NeDO, a neural deformable solver claimed 100x faster than VBD — [project page](https://zhoujingyu.com/nedo/); SoMA, a real-to-sim neural simulator for soft-body manipulation (university funds) — [arXiv 2602.02402](https://arxiv.org/html/2602.02402); simulator-in-the-loop cloth refinement — [arXiv 2606.24552](https://arxiv.org/pdf/2606.24552); FabricBench, a bimanual fabric policy benchmark — [arXiv 2611.31577](https://arxiv.org/pdf/2611.31577).
- **Cloth-manipulation application companies** (potential buyers, not competitors): Acumino (hardware-agnostic deformable manipulation AI, partnering with Spindle on commercial laundry; no funding found) — [Spindle blog](https://blog.spindlelive.com/resources/commercial-laundry-cloth-folding-robots). Weave Robotics home laundry robot from $7,999, first deliveries planned fall 2026; confirmed funding is only $500K pre-seed (YC, Oct 2024) plus an undisclosed seed — [Sacra](https://sacra.com/c/weave-robotics). A claimed "$340M Series B at $1.2B valuation" for Weave appears in one trade outlet ([roboticsintl.com](https://www.roboticsintl.com/article/weave-robotics-isaac-1-leads-laundry-folding-push-among-unicorn-startups)), but no other source supports it: treat as UNRELIABLE. Laundry is a common demo/entry task for humanoid startups (Figure, 1X, Sunday) — [humanoidintel.ai](https://humanoidintel.ai/news/humanoid-robotics-startups-laundry-folding-2026/).
- **Academic framing of the perception gap:** McKenna & Oyekan (Feb 2026) frame deformable perception as state estimation from observations plus a representation model, name occlusion handling and real-time solutions as open challenges, and say earlier reviews focused on modelling rather than perception — [arXiv 2602.22998](https://arxiv.org/html/2602.22998v1). Gu et al. (Dec 2023, HISTORICAL) reviewed 150+ studies and name infinite-dimensional state and occlusion as core perception difficulties — [arXiv 2312.10419](https://arxiv.org/pdf/2312.10419).

### Inferences
- Simulation is being commoditised by NVIDIA (open-source Newton) and well-funded players (Style3D, Genesis). A startup should not compete on simulation. Sim vendors provide ground truth that a perception/test layer could plug into (e.g. validating an estimator against Newton/Style3D cloth).
- The closest substitutes for a calibrated hidden-state estimator are (a) in-house perception at vertical robot companies and (b) end-to-end policies (Genesis, Covariant RFM, humanoid VLAs) that skip explicit state. The main competitive risk is "buyers decide explicit state isn't needed", not a direct rival product.

### Gaps
- No pricing found for Style3D SynReal or for any deformable-perception product. Newton's exact licence was not confirmed in fetched pages (secondary sources say open-source under the Linux Foundation).
- No commercial deformable-object tracking or benchmarking/testing-service startup was found. MuJoCo, SOFA and the Genesis open-source simulator's deformable features/licences were not checked this session (background knowledge says all are open-source, unverified here).
- No funding found for Acumino or Spindle.

## (B) Market-size estimates or analyst framings for "deformable object manipulation" / "soft goods automation"

### Takeaway
No analyst market-size estimate for "deformable object manipulation" as a category was found. Searches return unrelated "remote control deformation robots" toy reports. The only adjacent sized segment found is automated poly-bagging machines (about $1.4–2.0B in 2025, conflicting low-quality estimates).

### Cited Findings
- The "deformable object manipulation market size" query returns "Remote Control Deformation Robots" reports ($1.53–1.89B 2025 or $124.5M 2024). These are transforming toy/RC robots, IRRELEVANT and conflicting. — [Research and Markets](https://www.researchandmarkets.com/reports/6190515/remote-control-deformation-robots-market-report); [Intel Market Research](https://www.intelmarketresearch.com/remote-control-deformation-robots-market-43570)
- Automated poly-bagging machines: ESTIMATES of about $1.99B (2025) vs USD 1.4B (2025). Robotic bagging cells for non-conveyable/irregular items are cited as a growth trend. — [Research and Markets](https://www.researchandmarkets.com/reports/6089807/poly-bagging-machines-market-report); [Future Market Insights](https://www.futuremarketinsights.com/reports/automated-poly-bagging-machines-market); [IndexBox](https://www.indexbox.io/blog/automated-poly-bagging-machines-market-driven-by-e-commerce-fulfillment-growth-to-reshape-supply-chains-through-2035/)
- Warehouse automation is described only as "tens of billions of dollars within the next few years" (no figure, no source). — [Robotics & Automation News](https://roboticsandautomationnews.com/2025/06/16/robotic-piece-picking-inside-the-quest-for-human-level-dexterity/92089/)

### Inferences
- Any "deformable manipulation TAM" would have to be built bottom-up (e.g. share of e-commerce SKUs in polybags, garment returns volumes, laundry units). No credible top-down number exists to cite.

### Gaps
- No reports from major analysts (Interact Analysis, ABI, IDTechEx, McKinsey) on soft-goods automation were found in this session's searches.
- No data was found on what share of warehouse SKUs are polybagged.

## Evidence on horizontal (object-agnostic) vs vertical business models in robotics perception; investor preference

### Takeaway
Most 2025–2026 commentary says investors favour vertical, ROI-clear robotics. There is a counter-current for horizontal "robot brain"/infrastructure layers (a16z thesis, Foxglove-style tools, foundation-model companies with very large rounds). The pattern that recurs is a vertical wedge with horizontal reuse. Evidence quality is mostly blogs/VC content.

### Cited Findings
- One source says investment moved from horizontal AV platforms to vertical robotics: AV share of robotics funding fell from 70% (2019) to 30% (2023, HISTORICAL data). Investors want clear ROI rather than horizontal platforms still seeking product-market fit. — [AVP](https://avpcap.com/the-robotics-bet-backing-startups-that-deliver-real-roi/)
- A YC 2026 cohort analysis reports an emphasis on vertical-specific automation over general-purpose platforms. — [Inside Deep Tech](https://www.insidedeeptech.com/inside-y-combinators-2026-robotics-startups/)
- Version One: horizontal plays may need more co-development, design partners, customisation and professional services, making go-to-market harder (older post). — [Version One Ventures](https://versionone.vc/robotics/)
- Infrastructure layers (training platforms, OS, fleet orchestration) are framed as leverage points, with Foxglove cited as horizontal robotics data infrastructure. — [NeuroForge GTM](https://neuroforgegtm.com/insights/robotics-venture-capital-landscape-2026)
- Very large horizontal "brain" rounds: Genesis AI $105M seed + $500M Series A ([TechCrunch](https://techcrunch.com/2026/11/17/genesis-ai-raises-500-million-to-deploy-electric-glove-wearing-robots/)). Sereact pitches Cortex as general (handles unseen items) but sells vertical cells ([FashionNetwork](https://ww.fashionnetwork.com/news/Zalando-deploys-robots-for-returns,1874130.html)).

### Inferences
- For a deformable hidden-state SDK, the evidence points to leading with one vertical where explicit state clearly pays off (e.g. garment handling/returns, laundry, bagging insertion) while keeping the object-agnostic core as the expansion story. A pure horizontal "perception for any deformable" pitch competes for attention with foundation-model companies that claim to make explicit state unnecessary.
- Testing/validation (scoring other people's deformable perception against simulated ground truth) is a horizontal infrastructure-style offer, the category investors describe as a leverage point. No competitor was found in this niche.

### Gaps
- No direct investor statements were found about deformable-specific perception startups. No exit or acquisition data for horizontal robotics-perception SDK companies was gathered this session.
- The a16z "general-purpose robotics platform" thesis was cited only second-hand and not fetched.
