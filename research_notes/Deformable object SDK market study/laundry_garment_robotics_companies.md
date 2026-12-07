# Laundry and garment robotics companies (home, commercial laundry, garment manufacturing) — as of Dec 2026

Scope note: research done 7 Dec 2026 with about 19 search/fetch calls, so coverage is broad but not exhaustive. Anything dated before 2024 is marked **[HISTORICAL]**. Claims from aggregators (Sacra, Tracxn, Seedtable, roboticsintl.com, etc.) are marked **[AGGREGATOR]**. Claims I could not confirm are marked **[UNVERIFIED]**.

**Source-quality warning:** the roboticsintl.com article (10 Aug 2026) says Weave Robotics raised a "$340M Series B at $1.2B valuation (Sequoia/Lux)" and that "Everyday Robotics" is a "Boston Dynamics subsidiary" valued at $1.8B. Both claims conflict with other sources. Humanoids Daily and several databases report that Weave has raised only a $500K YC pre-seed and has announced no priced round since. "Everyday Robots" was an Alphabet project, not part of Boston Dynamics. Treat that article as unreliable, possibly AI-generated. Do not use its numbers.

## Q1. Which laundry/garment robotics startups are active now, and how much have they raised?

### Takeaway
The best-funded "laundry folding" efforts in 2026 are general-purpose manipulation companies that use laundry as a showcase task: Dyna Robotics (about $144M), 1X, Sunday, Figure, and Physical Intelligence as the model supplier. Laundry-specific startups are small. Weave Robotics has $500K disclosed but is shipping. SYNCERE has $11M. sewts has about €7M (2023). In sewing, SoftWear Automation has $20M (Aug 2025) and Silana €1.5M (2024).

### Cited Findings

**(a) Home / consumer laundry folding**

- **Weave Robotics (San Francisco, US; founded 2024; YC S24): active, shipping.**
  - Founders: Evan Wineland and Kaan Doğrusöz (CEO), both ex-Apple. — [Humanoids Daily](https://www.humanoidsdaily.com/companies/weave-robotics)
  - Funding: $500K pre-seed in Oct 2024 led by Y Combinator. No priced round announced since. — [Humanoids Daily](https://www.humanoidsdaily.com/companies/weave-robotics); [Sacra AGGREGATOR](https://sacra.com/c/weave-robotics/)
  - Other listed investors: Pioneer Fund, Collide Capital, Nexus Venture Partners, Summit Partners, CoreNest Capital. These come from aggregators and the lists conflict. — [Seedtable AGGREGATOR](https://seedtable.com/companies/weave-robotics); [Crunchbase](https://www.crunchbase.com/organization/weave-robotics)
  - **Isaac 0:** a stationary bimanual torso, shipping in California since Feb 2026. Launch price was $9,999, later cut to $7,999. It returns a load as folded, sorted stacks in 30–90 min and needs about a 6×5 ft area. Weave reports more than 2,000 field folding hours and more than 1,000 lb of laundry per week (July 2026). — [Humanoids Daily](https://www.humanoidsdaily.com/companies/weave-robotics)
  - **Isaac 1:** a wheeled mobile robot. Pre-orders opened July 2026 at $7,999 or $449/month with a $250 deposit. Deliveries start in California in autumn 2026, with a wider US rollout through 2027. — [Humanoids Daily](https://www.humanoidsdaily.com/companies/weave-robotics)
  - **Perception / autonomy:** Isaac 0 uses Physical Intelligence's foundation model. Weave is a PI partner, and π0.6 reportedly halved human interventions in live laundry deployments (Feb 2026). Isaac 0 folds t-shirts, shorts and long-sleeves on its own, but **hands pants, undergarments and pillowcases to a remote human operator**, which has raised privacy questions. Teleoperation is the fallback on Isaac 1 as well. — [Humanoids Daily](https://www.humanoidsdaily.com/companies/weave-robotics); see also ["Weave's $8K laundry robot needs human help"](https://www.techbuzz.ai/articles/weave-s-8k-laundry-robot-needs-human-help-to-fold-clothes)

- **SYNCERE (LUME, a floor-lamp laundry folder): early stage.**
  - Funding: $11M led by a16z speedrun (Nov 2026). Sources disagree on whether it was pre-seed or seed. The money is for scaling manufacturing, delivering units to customers, and improving the "intelligence". — [WOWTALE (search snippet; page returned 403)](https://en.wowtale.net/2026/11/04/235851/)
  - Price, units shipped and perception approach not found. **[UNVERIFIED beyond snippet]**

- **1X Technologies (NEO humanoid, Norway/US): pre-order, deliveries "2026".**
  - Price: $20,000 or $499/month, with a $200 deposit. 1X lists laundry under its **remote "Expert Mode"**, meaning a teleoperator does the task. — [Robozaps](https://blog.robozaps.com/b/1x-neo-review); [The Gadgeteer, 16 Nov 2026](https://the-gadgeteer.com/2026/11/16/what-can-a-home-robot-do-today/)
  - Funding not checked in this session. — [Wikipedia: 1X](https://en.wikipedia.org/wiki/1X_Technologies)

- **Sunday Robotics (Memo): beta for selected households in 2026, no price.**
  - Sunday says Memo "does not need to learn through human tele-operation in your home". One report puts the build cost of a hand-built unit at about $20K. — [The Gadgeteer](https://the-gadgeteer.com/2026/11/16/what-can-a-home-robot-do-today/)
  - Funding not verified in this session.

- **Figure AI (Figure 03):** targets homes but is not purchasable, and no price was found. — [The Gadgeteer](https://the-gadgeteer.com/2026/11/16/what-can-a-home-robot-do-today/); [Wikipedia: Figure AI](https://en.wikipedia.org/wiki/Figure_AI)

- **Dyna Robotics (US): commercial, but folding is its signature demo.**
  - What it builds: dual-arm robot work cells run by its own embodied foundation models (DYNA-1), aimed at restaurants, hotels, laundries, logistics and factories. — [Sacra AGGREGATOR](https://sacra.com/c/dyna-robotics/); [Embody VC](https://embodyvc.com/companies/dyna-robotics/)
  - Funding to date: $23.5M seed (Mar 2025), then a $120M Series A (Sept 2025) led by CRV, First Round Capital and RoboStrategy, at a reported valuation of about $600M (Bloomberg, via aggregators). Total is about $144M. — [Sacra](https://sacra.com/c/dyna-robotics/); [PitchBook](https://pitchbook.com/profiles/company/664017-49)
  - New round in talks: reportedly $300M at a $3B valuation, DCVC expected to lead. **Not closed.** The report says napkin-folding robots won Din Tai Fung as a customer. — [News Minimalist (secondary)](https://www.newsminimalist.com/articles/dyna-robotics-seeks-dollar3-billion-valuation-after-napkin-folding-robots-win-din-tai-fung-132ab0fc)

- **ACE Robotics / "Daxiao Robot" (China):** a hotel laundry workflow robot that collects baskets, runs the washer and dryer, and returns items. It uses a cloud "Mundo" world model that turns photos into digital twins, plus local skill execution. The company claims the workflow takes 18.6 s and that robots are on night shifts in Shanghai hotels. These are vendor claims and a single-outlet report. — [Interesting Engineering](https://interestingengineering.com/ai-robotics/hotel-robot-handles-laundry-workflow); [TechRepublic](https://www.techrepublic.com/article/news-chinese-hotel-robot-dual-brain-ai-laundry-apac/); [Global Times, Aug 2026](https://www.globaltimes.cn/page/202608/1368716.shtml)

- **Market context:** PitchBook is cited as counting $4.3B invested in home manipulation startups since Jan 2025. This comes via the unreliable roboticsintl.com article. **[UNVERIFIED]** — [roboticsintl](https://www.roboticsintl.com/article/weave-robotics-isaac-1-leads-laundry-folding-push-among-unicorn-startups)

- The Washington Post ran an opinion piece in June 2026, "This AI robot promises to fold your laundry — would you buy it?". This is a sign of consumer attention. Content not read. — [Washington Post](https://www.washingtonpost.com/opinions/interactive/2026/06/08/this-ai-robot-promises-fold-your-laundry-would-you-buy-it/)

**(b) Commercial / industrial laundry**

- **sewts GmbH (Munich, Germany): active.**
  - Product: VELUM picks crumpled, laundered towels and feeds them into folding machines, at up to about 700 textiles per hour, with a one-day setup. — [The Robot Report](https://www.therobotreport.com/sewts-brings-in-7-6m-to-automate-the-textile-industry/)
  - Funding: €7M (about $7.6M) Series A in Aug 2023 **[HISTORICAL]**. Emerald Technology Ventures led, with CNB Capital, EquityPitcher, Nabtesco Technology Ventures, Bayern Kapital, APEX Ventures and HTGF. The money was for the VELUM rollout and for entering e-commerce clothing returns. — [Tech.eu](https://tech.eu/2023/08/10/sewts-set-to-enhance-textile-automation-with-successful-eur7-million-series-a-fundraising/); [Munich Startup](https://www.munich-startup.de/en/93400/sewts-series-a-financing/); [WWD/Sourcing Journal](https://wwd.com/sourcing-journal/industry-news/sewts-7-6-million-series-a-funding-robotic-automation-clothing-ecommerce-returns-1238820956/)
  - No newer round found.

- **Inwatec (Odense, Denmark; founded 2009): now 100% owned by JENSEN-GROUP.**
  - Ownership history: JENSEN took 30% in 2018, went to 70% in Mar 2021, and bought the remaining 30% from CMA-Holding Odense, announced Wetteren on 12 Aug 2026. Price not disclosed. — [JENSEN press release](https://www.jensen-group.com/fr/actualites/actualites-et-innovations/detail/the-jensen-group-acquires-full-ownership-of-inwatec); [American Laundry News](https://americanlaundrynews.com/node/132976); [JENSEN 70% release](https://jensen-group.com/investor-relations/press-releases/detail/jensen-group-increases-its-shareholding-in-inwatec-to-70.html)
  - Founder Mads Andresen is JENSEN's Chief Innovation Officer and COO Europe. — [CINET](https://www.cinet-online.com/?p=43554)

**(c) Garment manufacturing / sewing**

- **SoftWear Automation (Atlanta, US; SEWBOT): active.**
  - Funding: $20M Series B1 in Aug 2025, led by BESTSELLER and its arm Invest FWD, with CTW Venture Partners, SRI Capital and MacDonald Ventures. BESTSELLER's CFO Thomas Børglum Jensen joined the board. The money is for R&D and expansion in North and Central America, then Europe. — [PR Newswire](https://www.prnewswire.com/news-releases/softwear-automation-secures-20-million-in-series-b1-funding-round-led-by-strategic-partnership-with-bestseller-302526746.html); [just-style](https://www.just-style.com/news/software-automation-funding-bestseller/); [Ecotextile](https://www.ecotextile.com/2025081259039/news/materials-production-news/bestseller-backs-sewing-robots-pioneer/)
  - Earlier funding came from DARPA and the Walmart Foundation. Total raised is "more than $44M" per one source. **[UNVERIFIED]** — [Texintel](https://www.texintel.com/press-room/softqareaurtomation-08-25-p-softwear-automations-patented-sewbot-technology-secures-20-million-investment-to-revolutionise-sewn-goods-manufacturing); [CB Insights](https://www.cbinsights.com/company/softwear-automation)

- **Silana (Vienna, Austria; founded 2022):**
  - Funding: €1.5M in May 2024, from SOSV/HAX, OÖ HightechFonds and Material V. First machines were expected in 2025. — [Vestbee](https://www.vestbee.com/insights/articles/silana-raises-1-5-m); [AIN](https://en.ain.ua/2024/05/22/silana-raises-1-5m-to-bring-robotics-to-fashion-industry/)
  - Claims pre-orders for about 200 machines, equal to 30M T-shirts a year, and garment production 4× faster than conventional. These are company claims. — [WTiN](https://www.wtin.com/article/2024/july/01-07-24/building-the-first-sewing-robot/)
  - No 2026 status found.

- **CreateMe Technologies (California):** "currently fundraising to build its first full-scale assembly line for blue jeans", per one secondary source. **[UNVERIFIED]** — [HGI](https://hgi.io/insights/jeans-made-by-robots-its-going-to-happen-sooner-than-you-think/)

- **Sector size:** one source puts total VC in sewing automation at only $30–35M. This is an uncited, rough estimate. — [annastella-academy](https://annastella-academy.com/sewing-robots-how-sewbot-is-redrawing-the-future-of-garment-manufacturing-in-2026/)

**Failed / defunct (cautionary)**

- **Seven Dreamers Laboratories (Laundroid, Japan) [HISTORICAL]:** filed for bankruptcy at Tokyo District Court in Apr 2019, citing insufficient funds. Debt was about ¥2.2B (Teikoku Databank). — [Japan Times](https://www.japantimes.co.jp/news/2019/04/24/business/corporate-business/tokyo-based-developer-laundry-folding-robot-files-bankruptcy); [TechCrunch](https://techcrunch.com/2019/04/23/the-company-behind-laundroid-files-for-bankruptcy/)
  - Product: priced at about $16,000, with a planned $2,000 version. Hands-on reports said it struggled with basic tasks. — [Ubergizmo](https://ubergizmo.com/2019/04/company-that-made-16000-laundry-folding-robot-goes-bankrupt); [TechCrunch](https://techcrunch.com/2019/04/23/the-company-behind-laundroid-files-for-bankruptcy/)
  - The Robot Report framed it as part of a wider consumer-robot shakeout. — [The Robot Report](https://www.therobotreport.com/consumer-robots-still-struggle-as-laundroid-maker-seven-dreamers-files-for-bankruptcy/)
- **FoldiMate (California; founded 2012) [HISTORICAL]:** aimed to launch by the end of 2019 and ceased operations around 2021. Wikipedia quotes a cessation notice, but the closure date carries "citation needed" and no reasons are given. — [Wikipedia](https://en.wikipedia.org/wiki/FoldiMate)
  - In 2019 TechCrunch saw FoldiMate as best placed after Laundroid's collapse. — [TechCrunch](https://techcrunch.com/2019/04/23/the-company-behind-laundroid-files-for-bankruptcy/)
  - Also see IEEE Spectrum, "Is there a future for laundry folding robots?" — [IEEE Spectrum](https://spectrum.ieee.org/is-there-a-future-for-laundry-folding-robots)

### Inferences
- Money in 2025–26 flows to **general manipulation and foundation-model companies** (Dyna, Physical Intelligence, 1X, Figure, Sunday), not laundry-specific hardware. Laundry is their demo benchmark. Laundry-specific startups (Weave, SYNCERE, sewts, Silana) have raised small amounts by comparison.
- Weave is the clearest example of a **shipping consumer folder in 2026**. It does this with a borrowed foundation model plus **teleoperation for hard garments**. This is a commercial pattern: products ship before perception is solved, and humans cover the gaps.
- The failures of Laundroid and FoldiMate were driven by price ($16K), reliability, and R&D burn before revenue. Weave sells at $7,999 with human fallback, which is effectively a workaround for the same reliability problem.

### Gaps
- Funding not verified in this session for: 1X, Sunday Robotics, Figure, Physical Intelligence, The Bot Company, Effie (UK ironing/folding), Sewbo, CreateMe, Robotextile, and Chinese startups other than ACE.
- Headcounts were not found for any company.
- SYNCERE's primary page returned 403, so only the snippet was used.
- The reasons for FoldiMate's closure were not found in a primary source.

## Q2. Which incumbent industrial laundry equipment makers sell robotic or vision-based handling? Is perception in-house or licensed?

### Takeaway
JENSEN-GROUP has brought perception in-house by buying Inwatec outright (100% as of Aug 2026). Inwatec is its AI/vision robotics arm, with more than 170 soil-sort systems installed. Kannegiesser sells its own camera-guided Robofeed towel feeder; whether its vision is in-house or licensed was not stated. sewts is an independent vision-and-robot feeder that plugs into other makers' folders. That makes it the main independent supplier.

### Cited Findings

**JENSEN / Inwatec**

- How the soil sort works: robots pick soiled laundry from conveyors and carry it to an X-ray scanner that detects objects in pockets. An RFID reader identifies each garment and decides where it is sorted. — [JENSEN robotics article](https://www.jensen-group.com/robotics/robotics-detail/laundry-robotics-removing-the-dirty-work-0)
- Effect of AI: an Inwatec engineer says early ODIN had no AI, and that moving to computer vision with AI raised detection to "up to 99%". This is a vendor claim. — [JENSEN: "How much AI is integrated into Inwatec's installation?"](https://www.jensen-group.com/news/news-innovations/detail/how-much-ai-is-integrated-into-inwatecs-installation)
- Installed base: "More than 170 Inwatec soil sort systems installed worldwide" (Aug 2025). A North America page says "over 150", which is an older or different count. — [JENSEN Dark Factory](https://www.jensen-group.com/robotics/robotics-detail/lights-out-system-on-the-dark-factory-revolutionizing-laundry-automation-2); [JENSEN North America](https://www.jensen-group.com/north-america/automation-innovation)
- "Dark Factory": an overnight, operator-free soiled-side sorting system covered by a patent application. Operators load unsorted bags in the evening, and the bags are sorted by morning. — [JENSEN Dark Factory](https://www.jensen-group.com/robotics/robotics-detail/lights-out-system-on-the-dark-factory-revolutionizing-laundry-automation-2)
- Texcare 2024: the camera-plus-AI automatic soiled sorting system shown with Inwatec was a highlight. — [CINET](https://www.cinet-online.com/jensen-innovations-2025/)
- Towel folding: "Scandinavia's first towel-folding robot" was installed at Rentx, Kongsberg, Norway (Mar 2025). Details not read. — [JENSEN Dark Factory page, related articles](https://www.jensen-group.com/robotics/robotics-detail/lights-out-system-on-the-dark-factory-revolutionizing-laundry-automation-2)

**Kannegiesser (Germany)**

- **Robofeed:** a feeding robot whose camera-guided gripper singles out towels and feeds them into the Speedline XFM folder. It handles more than 600 pieces/h at maximum per Kannegiesser, while another source says peaks above 800 and an average of about 650. It processes batches of up to 4 article types. — [Kannegiesser Dry Work Line](https://www.kannegiesser.com/it/en/company/breaking-news/article/the-automatic-dry-work-line.html); [Laundry and Cleaning News](https://www.laundryandcleaningnews.com/analysis/an-army-of-robots-holding-the-line-11289402/)
- **Garments:** still manually fed. The FA-X M folder is manual-feed, and garment-to-hanger matching (TLL) uses RFID. — [Kannegiesser FA-X M](https://www.kannegiesser.com/global/en/products/detail/products/garment/fa-x-m.html)
- Also markets "Next Level Laundry" automated logistics and robotics. — [Kannegiesser UK](https://www.kannegiesser.com/uk/en/company/breaking-news/article/revolutionizing-textile-service-automated-logistics-and-robotics-by-kannegiesser.html); [Texcare news](https://www.laundryandcleaningnews.com/news/kannegiesser-uses-texcare-to-showcase-innovations-for-the-next-level-laundry/)

**sewts**

- VELUM feeds crumpled towels into folding machines, so it complements existing folders rather than replacing them. — [The Robot Report](https://www.therobotreport.com/sewts-brings-in-7-6m-to-automate-the-textile-industry/)
- An analysis titled "sewts is turning towel-feeding robots into a laundry automation layer" exists, but the page returned 404. — [Korthos (404)](https://korthosrobotics.com/research/sewts-is-turning-towel-feeding-robots-into-a-laundry-automation-layer)

**Others**

- Lavatec, Electrolux Professional, Girbau, Chicago Dryer: no robotic or vision product was found in this session's searches. **[GAP]**

### Inferences
- JENSEN went from 30% to 70% to 100% of Inwatec over 2018–2026, which is a strong sign that the largest incumbent wants vision and AI **owned, not licensed**.
- Kannegiesser appears to build its own Robofeed, but whether its vision is in-house is not confirmed.
- Incumbent robotics today cover **towels (flat goods) and soiled-side sorting**. Clean-side garment feeding is still manual, at least at Kannegiesser. Garments are the open problem.

### Gaps
- Kannegiesser's perception supplier is unknown.
- No information found for Lavatec, Electrolux, Girbau, Chicago Dryer or Japanese makers (e.g., Purex, Tokyo Sintering) on robotic or vision products.
- No deployment counts for Robofeed or VELUM.

## Q3. What do these companies say is their hardest technical problem?

### Takeaway
Public statements focus on garment variety and difficult items. Weave hands off pants, underwear and pillowcases to humans, and Kannegiesser keeps garments on manual feed. On the commercial side, the stated problem is labour (night-shift staffing, operator fatigue), not perception. Little detail was published on pile-picking or layer confusion.

### Cited Findings
- Weave Isaac 0: autonomous on t-shirts, shorts and long-sleeves. **Pants, undergarments and pillowcases go to a remote operator.** — [Humanoids Daily](https://www.humanoidsdaily.com/companies/weave-robotics)
- Laundroid "struggled with even basic tasks" according to hands-on reports **[HISTORICAL]**. — [TechCrunch](https://techcrunch.com/2019/04/23/the-company-behind-laundroid-files-for-bankruptcy/)
- JENSEN: soiled-side manual handling is "physically demanding, time-consuming, and difficult to staff", and night shifts are "often the hardest to staff". — [JENSEN Dark Factory](https://www.jensen-group.com/robotics/robotics-detail/lights-out-system-on-the-dark-factory-revolutionizing-laundry-automation-2)
- Kannegiesser: operator feeding performance drops over a shift from fatigue, and the robot removes that bottleneck. — [Kannegiesser Dry Work Line](https://www.kannegiesser.com/it/en/company/breaking-news/article/the-automatic-dry-work-line.html)
- Inwatec: detection only reached "up to 99%" after moving to computer vision with AI. Earlier non-AI systems performed worse. — [JENSEN/Inwatec AI article](https://www.jensen-group.com/news/news-innovations/detail/how-much-ai-is-integrated-into-inwatecs-installation)
- sewts pitches handling "easily deformable materials" and crumpled towels as its core competence. — [Tech.eu](https://tech.eu/2023/08/10/sewts-set-to-enhance-textile-automation-with-successful-eur7-million-series-a-fundraising/)
- roboticsintl (unreliable) says Weave trains on 200,000 hours of human folding demonstrations plus fingertip tactile sensing. **[UNVERIFIED]**; it conflicts with Humanoids Daily's account (PI model, parallel grippers). — [roboticsintl](https://www.roboticsintl.com/article/weave-robotics-isaac-1-leads-laundry-folding-push-among-unicorn-startups)

### Inferences
- How companies avoid tracking hidden or folded cloth state:
  - **Industrial sorting:** sidesteps it mechanically. It singulates items one at a time and identifies them by RFID and X-ray, so no cloth shape estimation is needed.
  - **Towel feeders:** only need to find one grasp point on a crumpled towel. The folding machine handles the rest.
  - **Consumer folders:** use end-to-end learned policies (π0-family) plus human teleop. None of the sources describe explicit tracking of the cloth's hidden or folded state.

### Gaps
- No company publication found that explicitly names "layer confusion", "grasping from piles" or "state tracking" as its top problem.
- Perception stacks (camera type, depth vs RGB) were not disclosed by Kannegiesser, sewts or Weave in the sources read.

## Q4. Who would plausibly buy or license a cloth state-estimation module, and who builds in-house?

### Takeaway
Clear in-house signals come from JENSEN (bought Inwatec) and the foundation-model companies (Dyna's DYNA-1, Physical Intelligence). Plausible licensees are smaller firms without large ML teams: towel- and garment-handling integrators, other laundry OEMs without visible vision products (Lavatec, Girbau, Electrolux, Chicago Dryer), sewing-automation startups, and consumer device startups (SYNCERE) that now need "intelligence" improvements. This is inference only.

### Cited Findings
- **JENSEN:** moved to 100% ownership of the AI and robotics specialist Inwatec. Inwatec's founder is now JENSEN's Chief Innovation Officer. — [JENSEN press release](https://www.jensen-group.com/fr/actualites/actualites-et-innovations/detail/the-jensen-group-acquires-full-ownership-of-inwatec); [CINET](https://www.cinet-online.com/?p=43554)
- **Dyna:** its robots run on its own foundation models. — [Sacra](https://sacra.com/c/dyna-robotics/)
- **Weave:** licenses or partners for its model (Physical Intelligence) rather than building it. This shows that small hardware firms do buy AI from outside. — [Humanoids Daily](https://www.humanoidsdaily.com/companies/weave-robotics)
- **SYNCERE:** stated use of new funds includes "improving the intelligence behind" LUME. — [WOWTALE](https://en.wowtale.net/2026/11/04/235851/)
- **sewts:** strategic investor Nabtesco Technology Ventures is the corporate VC of a motion-component maker, which suggests interest from robot component suppliers. — [Tech.eu](https://tech.eu/2023/08/10/sewts-set-to-enhance-textile-automation-with-successful-eur7-million-series-a-fundraising/)

### Inferences
- Weave's use of PI shows a buy-not-build pattern for AI at small hardware companies. However, it buys an **end-to-end policy model**, not a modular state estimator. A state-estimation module would need to show value inside, or alongside, VLA-style policies. Examples: measuring fold quality, detecting when a garment needs teleop handoff, or reducing teleop.
- Industrial incumbents that avoid cloth state mechanically (singulation, RFID) may see little need for one. The likely opening is **garment feeding** (clean side), which is still manual at Kannegiesser.

### Gaps
- No public statement found from any company about seeking or licensing third-party cloth perception.

## Q5. Public evidence of deployed units and prices

### Cited Findings
- **Inwatec soil sort:** more than 170 systems worldwide (Aug 2025); an earlier or other page says more than 150. — [JENSEN](https://www.jensen-group.com/robotics/robotics-detail/lights-out-system-on-the-dark-factory-revolutionizing-laundry-automation-2); [JENSEN NA](https://www.jensen-group.com/north-america/automation-innovation)
- **Weave Isaac 0:** $9,999, later $7,999. Field data: more than 2,000 hours and more than 1,000 lb/week. Unit count not disclosed. — [Humanoids Daily](https://www.humanoidsdaily.com/companies/weave-robotics)
- **Weave Isaac 1:** $7,999 or $449/month. — [Humanoids Daily](https://www.humanoidsdaily.com/companies/weave-robotics)
- **1X NEO:** $20,000 or $499/month. — [Robozaps](https://blog.robozaps.com/b/1x-neo-review)
- **Laundroid [HISTORICAL]:** about $16,000. — [Ubergizmo](https://ubergizmo.com/2019/04/company-that-made-16000-laundry-folding-robot-goes-bankrupt)
- **Silana:** about 200 machines pre-ordered (company claim, 2024). — [WTiN](https://www.wtin.com/article/2024/july/01-07-24/building-the-first-sewing-robot/)
- **Kannegiesser Robofeed:** about 650 items/h on average and more than 800 at peak. Price not public. — [Laundry and Cleaning News](https://www.laundryandcleaningnews.com/analysis/an-army-of-robots-holding-the-line-11289402/)

### Inferences
- Consumer folding has converged on a price of about $8K–$20K, with subscriptions of about $450–500/month. The largest verified deployed fleet in this whole space is industrial soiled-linen sorting (Inwatec, more than 170 systems), not folding.

### Gaps
- No prices found for industrial robot cells (Inwatec, Robofeed, VELUM).
- No unit counts found for sewts, SoftWear Automation, Dyna or 1X.
