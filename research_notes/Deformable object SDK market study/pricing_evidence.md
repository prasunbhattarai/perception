# Pricing evidence for robotics perception software, SDKs and related deals (as of Dec 2026)

Scope: published list prices and reported prices for products comparable to a B2B cloth-manipulation perception SDK. Every number has a currency, a date and a source. **[LIST]** means a price published by the vendor or a distributor. **[REPORTED]** means a third-party, secondary or estimated figure. Research done 7 Dec 2026, with about 17 search and fetch calls. Most vendors in the brief do not publish prices: Mujin, Covariant, Intrinsic, Zivid software, Slamcore, Kudan, Seegrid, Brain Corp, Cognex (current), MVTec (current) and Pickit. Those absences are listed under Gaps.

## Q1. Published or credible prices for machine-vision, 3D-vision and robot-perception software

### Takeaway
Classic machine-vision libraries sell as a developer licence (about USD 1k–7k one-off, or about USD 1k–3.7k a year) plus a per-machine runtime licence (about USD 0.8k–4.5k per deployed unit). Turnkey 3D bin-picking packages sold with a camera have cost about EUR 20k one-off. Current vendor list prices are rarely public. Most figures below are dated or come from distributors.

### Cited Findings
- **MVTec HALCON (2018, [REPORTED] by a system integrator):** USD 6,875 for a perpetual development licence (that version plus releases within 12 months). Runtime licences range from USD 812 to USD 2,000. The subscription developer licence "Progress" costs USD 3,700 per year. Page dated 05/02/18. — [JMAK Automation, HALCON vs VisionPro](https://www.jmakautomation.com/halcon-vs-cognex-visionpro)
- **MVTec HALCON (current):** MVTec publishes no fixed prices. Cost depends on edition, the type and number of development and runtime licences, and the deployment scenario. Runtime licences are perpetual in both editions (Progress and Steady). Progress development licences last only as long as the subscription. Steady development licences are unlimited. — [MVTec editions & licensing](https://www.mvtec.com/products/halcon/editions-licensing/editions); [MVTec buy a licence](https://www.mvtec.com/products/halcon/buy-a-halcon-license)
- **Cognex VisionPro (2018, [REPORTED]):** a 12-month USB development dongle costs USD 995 per year and is renewed annually at USD 995. The entry runtime licence without PatMax is about USD 1,600. A runtime licence with PatMax is about USD 4,500. — [JMAK Automation](https://www.jmakautomation.com/halcon-vs-cognex-visionpro)
- **Cognex VisionPro (current):** licences are supplied by Cognex sales on a USB key or frame grabber. No public price list was found. — [Cognex VisionPro licences doc](https://docs.cognex.com/vpro_980/web/EN/help/html/A8C739DC-BCD8-491f-8346-CDA1841DABF4.htm); [Techjockey listing, "price on request"](https://www.techjockey.com/us/detail/cognex-visionpro)
- **Matrox / Zebra Aurora Imaging Library ([REPORTED] distributor prices, verified 15 Jun 2026 by RFP.wiki, distributor not named):** the single-user development USB key (MILXDEVU) is about USD 3,990. The Aurora Imaging Library 10+ runtime key (MV, Advanced OCR, Interface and Classification modules) is about USD 2,575. Aurora Imaging Library-Lite is free with compatible Zebra hardware. Most other runtime SKUs are "call for price". — [RFP.wiki Matrox vs Cognex](https://www.rfp.wiki/specialty-industries/manufacturing/machine-vision-software/matrox-imaging/cognex)
- **Photoneo Bin Picking Studio ([LIST] promotional price, Oct 2020):** the whole package, including a new-generation PhoXi 3D scanner, cost EUR 19,900. It is a one-time licence pre-installed on a vision controller. Photoneo is now part of Zebra, and no current price was found. — [Photoneo announcement](https://www.photoneo.com/get-your-projects-back-on-track-with-robotic-intelligence/); [UR+ marketplace listing](https://www.universal-robots.com/marketplace/products/01tP4000008O1pZIAS/)
- **Pickit 3D:** no list price is published. Pickit says "licensing is based on the type of application". The UR marketplace lists it as a one-time purchase bundle of software, a factory-calibrated camera and an industrial processor, with add-on modules. A Vention bin-picking chute station design with Pickit is listed at USD 5,784.17. That is a station design, not a software price. — [UR+ Pickit listing](https://www.universal-robots.com/marketplace/products/01tP40000071NYUIA2); [Pickit building blocks](https://www.pickit3d.com/en/pickit-building-blocks); [Vention design](https://vention.io/designs/bin-picking-with-chute-station-with-pickit-vision-system-74830)
- **NVIDIA AI Enterprise ([LIST], current NVIDIA licensing guide):** per GPU, a 1-year subscription is USD 4,500, 3 years USD 13,500, and 5 years USD 18,000 (five years for the price of four). A perpetual licence with 5 years of support is USD 22,500. Education and Inception pricing is 25% of list: USD 1,125 per GPU per year. Cloud production use is USD 1 per GPU-hour, and development use is free. The guide does not mention Jetson, IGX, Isaac or Metropolis. — [NVIDIA AI Enterprise pricing](https://docs.nvidia.com/ai-enterprise/planning-resource/licensing-guide/latest/pricing.html)
- **NVIDIA reseller prices ([LIST], reseller):** about USD 3,720 per GPU per year at HPE and about USD 4,765 at CDW. These figures come from the search summary, and the listings were not opened. — [HPE listing](https://buy.hpe.com/us/en/software/high-performance-computing-software/nvidia-ai-enterprise-per-gpu-1%E2%80%91year-24x7-support-e%E2%80%91ltu/p/s2s28aae); [CDW listing](https://www.cdw.com/product/nvidia-ai-enterprise-essentials-subscription-license-1-year-24x7-supp/8205401)
- **PickNik MoveIt Pro (motion-planning SDK, now Qualcomm):** the licensing page lists "MoveIt Pro Core" and "MoveIt Pro" but no prices. Pricing goes through sales (moveitsales@qti.qualcomm.com). It is still relevant as a structure reference, because its site has separate "runtime licence" pages. — [PickNik licensing](https://picknik.ai/licensing); [PickNik runtime licences page](https://picknik.ai/products/pro/pricing/tabs/runtime.html) (not opened)

### Inferences
- The incumbent pattern is development seat plus per-deployed-unit runtime. A cloth SDK sold the same way would have a runtime fee near the USD 1k–4.5k per-unit band of classic vision libraries. Turnkey 3D-picking bundles (about EUR 20k including camera and controller) show what an application-level perception product can capture per cell.
- The 2018 HALCON and VisionPro figures are 8 years old and should be used only for order of magnitude.

### Gaps
- No public prices were found for Mujin (MujinController), Covariant (Brain), Intrinsic (Flowstate), Zivid software, current Cognex In-Sight or VisionPro, or current MVTec HALCON. All are quote-based. Covariant was largely absorbed by Amazon in 2024, so a price is unlikely.
- No Isaac or Metropolis-specific per-device licence fee was found. Isaac ROS and Metropolis SDK components are generally free, with paid tiers via AI Enterprise, but this was not verified in this pass.

## Q2. Per-robot runtime royalties, developer seats, subscriptions and OEM royalties in localisation and navigation software

### Takeaway
The only explicit published per-robot navigation price found is Proxima Robotics, at EUR 2,000 / 4,000 / 6,000 per robot by tier plus EUR 20 per month for support. A SLAM SDK with unlimited use costs about USD 629. The major vendors (Slamcore, BlueBotics, Kudan, Brain Corp, Seegrid) publish only the structure: a per-seat development fee plus a per-robot deployment fee, or per-site pricing by fleet size, or subscriptions. No source gave an OEM royalty as a percentage of hardware price.

### Cited Findings
- **Proxima Robotics Compass ([LIST], current page, per robot):** Lite costs EUR 2,000 and covers SLAM mapping and localisation. Base costs EUR 4,000 and adds mission execution, path planning and obstacle detection. Plus costs EUR 6,000 and adds enhanced avoidance and precision docking. Compass Connect support starts at EUR 20 per month. Volume discounts are available, and prices are subject to a compatibility check. The page does not say whether the tier prices are one-time or annual. — [Proxima Robotics products](https://proximarobotics.com/products/)
- **Slamtec SLAMKIT Pro ([LIST], RobotShop):** USD 628.92. It can be "embedded in a robot's controller via software licensing", with unlimited usage time, C++/Java/ROS/REST SDKs and feature upgrades. — [RobotShop SLAMKIT Pro](https://www.robotshop.com/products/slamtec-slamkit-pro-mapping-localization-solution-professional-edition)
- **Slamcore SDK (2020 model, no amounts):** a monthly fee per development seat plus a monthly fee per deployed robot. Access is currently by registration or contact form only. — [Edge AI Vision, 2020](https://www.edge-ai-vision.com/2020/05/slamcore-debuts-full-stack-spatial-ai-sdk-in-industry-competition/); [Robotics Tomorrow, May 2023](https://www.roboticstomorrow.com/news/2023/05/18/looking-to-add-visual-spatial-intelligence-to-warehouse-vehicles-register-for-slamcore-sdk/20577)
- **BlueBotics ANT (no amounts):** the ANT server fleet licence is per site and priced by the number of vehicles in operation. Several payment models are offered, including subscription. This comes from the search summary of BlueBotics pages. — [BlueBotics ANT server](https://www.antdriven.com/ant-server-agv-amr-fleet-manager)
- **Brain Corp BrainOS (no amounts):** revenue comes from robot sales, BrainOS subscription fees and maintenance. Subscription periods are set per "Service Document". — [Brain Corp service agreement](https://www.braincorp.com/service-agreement); [BrainOS](https://braincorp.com/brain-os)
- **Generic AMR software benchmarks ([REPORTED], vendor or SEO blogs, low reliability):** USD 200–800 per month per vehicle, or USD 3,000–10,000 per robot one-time / USD 1,000–4,000 per robot per year. The MiR Fleet licence is EUR 14,230 per fleet through a distributor. — [physicalailab.io AMR cost 2026](https://physicalailab.io/en/amr-cost-price-integration-tco-2026/); [novushitech AGV/AMR cost guide](https://novushitech.com/agv-amr-cost-guide/) (attributed from the search summary; which figure comes from which blog was not verified)

### Inferences
- A per-robot perception or localisation module tends to sit at roughly EUR/USD 2k–6k one-off, or about USD 1k–4k per robot per year. Low-end hobby or OEM SDKs cost under USD 1k.
- Seat plus per-robot pricing (Slamcore, HALCON, VisionPro) is the most common structure for SDKs sold to robot builders.

### Gaps
- No public prices were found for Kudan, Seegrid, BlueBotics or Slamcore. No source gives an OEM royalty as a % of hardware price for robotics software.

## Q3. Paid pilot, proof-of-concept and NRE contract sizes

### Takeaway
Hard data is scarce. Practitioners say pilots for friendly customers are usually small and heavily discounted. One VC source warns that industrial pilot revenue can exceed USD 1M yet still mislead. No source gave pilot or NRE prices for a specific perception or software startup.

### Cited Findings
- Benjie Holson (13 Feb 2023): startups typically charge friendly pilot customers "a small, heavily discounted amount to keep their skin in the game". The post gives no figures. — [General Robots substack, Part 3](https://generalrobots.substack.com/p/so-you-want-to-do-robots-part-3-how)
- Innovation Endeavors: industrial pilot revenue can be "quite high (e.g., >$1M) and deceiving". From the search snippet; the article was not opened. — [Lessons learned the hard way: Robotics](https://medium.com/innovationendeavors/lessons-learned-the-hard-way-robotics-3218c458df17)
- An anecdotal personal blog: of 100 demos, about 40 pilots are signed, about 30 complete and about 8 lead to a first commercial PO. The figures are unsourced. — [mukul-07 blog](https://mukul-07.github.io/writing/pilots-pricing-roi-deck/)
- A Hannover Messe article says paid orders in the hoped-for numbers are not materialising after pilots. — [Hannover Messe news](https://www.hannovermesse.de/en/news/news-articles/robotics-is-rolling-in-money-but-users-are-still-left-high-and-dry)

### Inferences
- For a software-only perception SDK, a pilot fee is mainly a commitment signal, not a source of revenue.

### Gaps
- No primary-source pilot, PoC or NRE dollar amounts were found for robotics software or perception vendors. S-1s and investor decks were not searched in this pass.

## Q4. Robots-as-a-service and laundry or garment-handling robot pricing

### Takeaway
Industrial RaaS typically runs about USD 2k–10k per robot per month, or USD 8–15 per robot-hour. Consumer laundry folding (Weave Isaac) costs USD 7,999 or about USD 450 per month. No price was found for industrial laundry robots (sewts VELUM, Inwatec/JENSEN). Sewts claims a payback of 1.5–2.5 years.

### Cited Findings
- **Weave Isaac 0 / Isaac 1 (consumer, 2025–2026):** USD 7,999 purchase, or USD 450 per month for early adopters. Isaac 1 is reported at USD 449 per month, with an optional USD 99 per month premium membership. In Japan it costs JPY 1.29M one-off or JPY 72,000 per month. — [PYMNTS](https://www.pymnts.com/?p=4000447); [The Gadgeteer, Jul 2026](https://the-gadgeteer.com/2026/07/31/weave-isaac-1-robot-folds-laundry/); [Gigazine, Jul 2026](https://www.gigazine.net/gsc_news/en/20260703-isaac1-robot)
- **sewts VELUM (industrial towel folding):** no public price. The co-founder claims it "pays for itself after one and a half to two and a half years". The first install was at Greif Textile Mietsysteme in November 2022. — [The Robot Report, inside sewts](https://www.therobotreport.com/inside-sewts-textile-handling-robots/); [IFR case study](https://ifr.org/case-studies/intelligent-robots-for-commercial-laundries)
- **Inwatec / JENSEN laundry sorting robots:** no price found. — [JENSEN news](https://jensen-group.com/news/news-innovations/detail/laundry-robotics-removing-the-dirty-work)
- **Formic ([REPORTED]):** USD 8–15 per robot-hour, which is about USD 2,816–5,280 per month at 16 h/day and 22 days/month. One case was about USD 6,000 per month. — [robotomated RaaS guide](https://robotomated.com/learn/market/robotics-as-a-service-raas-guide); [Formic RaaS article](https://formic.co/resources/articles/robots-as-a-service-raas)
- **Brightpick ([LIST], vendor page):** USD 1,900–2,200 per robot per month, depending on installation size and contract length. — [Brightpick RaaS](https://brightpick.ai/resources/how-brightpicks-raas-works/)
- **RobCo ([REPORTED], CEO interview):** "a couple thousand" to USD 10,000 per month. — [The Robot Report, RobCo RaaS](https://www.therobotreport.com/the-raas-blueprint-key-insights-from-a-conversation-with-robcos-roman-holzl/)
- **MiR ([REPORTED], older lease programme):** MiR100 lease at USD 4.44 per hour, about USD 711 per month for one shift. — [SupplyChain247](https://www.supplychain247.com/article/mobile_industrial_robots_mir_launches_robot_as_a_service_leasing_program)

### Inferences
- If a laundry or garment cell rents for about USD 2k–10k per month, a perception module taking a 5–15% share would mean about USD 100–1,500 per robot per month. This is an inference only; no source states a perception share.

### Gaps
- No pricing was found for industrial laundry robotics (sewts, Inwatec, JENSEN, Thouzer, Jeanologia) or for any garment-handling RaaS.

## Q5. Academic vs commercial licence patterns

### Takeaway
Dual licensing is standard. Vendors give free or heavily discounted academic access and charge full price commercially. NVIDIA's EDU/Inception price is 25% of list. MVTec offers free student and university licences and a separate lecturer licence.

### Cited Findings
- NVIDIA AI Enterprise education and Inception pricing is USD 1,125 per GPU per year, against a USD 4,500 list price. Inception members can buy up to 64 subscriptions at that price within 12 months. — [NVIDIA pricing](https://docs.nvidia.com/ai-enterprise/planning-resource/licensing-guide/latest/pricing.html)
- MVTec on Campus offers university and lecturer licences, a free time-limited evaluation licence, and free licences for students and universities. Commercial use needs a paid licence. — [MVTec on Campus](https://www.mvtec.com/products/campus-editions/university); [Lecturer licence](https://www.mvtec.com/company/mvtec-on-campus/licenses/lecturer); [MVTec free trial](https://www.mvtec.com/products/halcon/free-halcon-trial)
- Zebra Aurora Imaging Library-Lite is free with Zebra hardware. This is hardware-tied free tiering, not academic. — [RFP.wiki](https://www.rfp.wiki/specialty-industries/manufacturing/machine-vision-software/matrox-imaging/cognex)
- NVIDIA AI Enterprise is free for development in the cloud. Paid use starts at production. — [NVIDIA pricing](https://docs.nvidia.com/ai-enterprise/planning-resource/licensing-guide/latest/pricing.html)

### Inferences
- A free or cheap research and evaluation tier with paid production runtime is the industry norm, and it fits a cloth SDK with academic origins.

### Gaps
- MVTec academic licence prices (if any) were not retrieved. Open-source dual-licence (GPL plus commercial) robotics perception examples were not searched.
