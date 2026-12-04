# Robot-manipulation evaluation and testing tools: market notes (focus: deformables)

Researched 4 Dec 2026. Around 20 search and fetch calls. Numbers carry their source and date. Market-report figures come from vendor-style reports with inconsistent definitions, so treat them as weak evidence.

## Q1. How do labs and companies evaluate cloth/laundry-folding policies today?

### Takeaway
Real-world cloth evaluation is still almost entirely **human-run trials scored with hand-written rubrics or 2-D image metrics** (mask coverage / IoU against a template, edge/wrinkle penalties). Large labs add **simulation rollouts** and, more and more, **learned world-model evaluators** to rank checkpoints. No source I found uses 3-D garment state, including hidden layers, as an evaluation signal. That is an open gap, but nobody has publicly asked for it either.

### Cited Findings
- **Physical Intelligence (pi0, Oct 2024):** laundry folding is scored out of 4 using 5 items (3 shirts, 2 shorts), 2 trials per item, with items starting crumpled in a bin. Human-applied rubric with partial credit (1.0 full success, partial credit for partial execution). — [pi0 paper](https://arxiv.org/pdf/2410.24164); [PI blog](https://physicalintelligence.company/blog/pi0)
- **Toyota Research Institute (LBM, 2025):** diffusion Large Behavior Models trained on ~1,700 h of robot data, evaluated with **1,800 real-world rollouts plus >47,000 simulation rollouts**. This shows the scale of human-run evaluation a well-funded lab accepts. — [TRI news](https://www.tri.global/news/tri-pretrained-large-behavior-models-accelerate-robot-learning)
- **Google DeepMind (Gemini Robotics, Dec 2025):** uses a fine-tuned Veo video model as a "world simulator" to evaluate policies (in-distribution, OOD, safety red-teaming). They checked it against **1,600+ real-world trials** over 8 checkpoints and 5 tasks. — [arXiv 2512.10675](https://arxiv.org/abs/2512.10675v2)
- **1X (June 2025):** the 1X World Model is used to choose checkpoints because "it takes days to weeks to fully evaluate the performance of a humanoid policy in diverse home environments". Claim: with a 15% true success-rate gap between two policies, a world model with 70% accuracy picks the better one 90% of the time. — [1X World Model](https://1x.tech/discover/redwood-ai-world-model); [1X PDF](https://www.1x.tech/1x-world-model.pdf)
- **Academic cloth metrics (2022–2026):**
  - IoU of the garment mask against a T-shaped target mask (UniFolding). — [UniFolding](https://arxiv.org/pdf/2311.01267)
  - IoU plus % coverage from binary masks (Cloth Funnels). — [Cloth Funnels](https://arxiv.org/pdf/2210.09347)
  - Coverage = observed area / reference area measured beforehand for each real garment, with success at 0.8 (RotateIt!, 2026). — [RotateIt!](https://arxiv.org/pdf/2609.19817)
  - IoU plus an edge/wrinkle penalty (one-arm cloud folding, 2022). — [arXiv 2204.10297](https://arxiv.org/pdf/2204.10297)
  - Canny-edge wrinkle pixels (G.O.G). — [G.O.G](https://arxiv.org/pdf/2401.10702)
- **Known weaknesses of 2-D metrics:** UniFolding reports that short-sleeve T-shirts fold less reliably than long-sleeve ones *despite higher IoU/coverage*, and that curled sleeves barely change IoU or coverage yet make folding harder. Top-down masks miss structure that matters. — [UniFolding](https://arxiv.org/pdf/2311.01267)
- **RoboFolDeX (Sep 2026):** physical-world benchmark for long-horizon bimanual deformable manipulation. Its main task is garment folding. It reports 2,000+ h of real-robot data, 20+ tasks, 10+ embodiments, and a public platform for externally submitted policies (held-out physical objects, controlled initialisations). It argues binary success rate is not enough. Search snippets say it scores final garment states on a 0–5 scale, but the abstract page I fetched gives no metric details. — [arXiv 2609.10243](https://arxiv.org/abs/2609.10243)
- **ICRA 2024 Cloth Competition:** unfolding judged by surface area achieved, evaluated live on a shared robot platform. (Search snippet only, not fetched.) — via search summary; primary source not fetched
- **Simulation benchmarks:**
  - GarmentLab (NeurIPS 2024): Isaac Sim, FEM+PBD, 20 tasks in 5 groups, ClothesNet assets covering 11 garment categories, plus a real-world benchmark meant to narrow the sim-to-real gap. — [GarmentLab](https://arxiv.org/html/2411.01200v3)
  - ClothesNet: 3-D garment model repository. — [ClothesNet](https://arxiv.org/pdf/2308.09987)
  - SoftGym: ropes and a rectangular cloth only. — [ClothesNet related work](https://arxiv.org/pdf/2308.09987)
  - DaXBench: differentiable simulator. DexGarmentLab: Isaac Sim. — [RGBench, arXiv 2511.06434](https://arxiv.org/html/2511.06434)
  - RGBench (2025): explicitly aims to *quantify the sim-to-real gap* of a garment simulator. — [arXiv 2511.06434](https://arxiv.org/html/2511.06434)

### Inferences
- In real-world cloth trials, ground truth is a human's judgement or a top-down mask. Nobody measures 3-D configuration or hidden layers. Sim benchmarks have full state, but only in sim. The product would sit between the two: **simulation-grade state metrics on real recordings**. That positioning is new, but it is my inference and not a demand anyone has stated.
- The big labs are spending on **world-model evaluators** (DeepMind/Veo, 1X), which predict *success* rather than *state*. Their own calibration still relies on real trials, so a cheaper, more objective way to score real cloth trials could help calibrate world-model evaluators. This is speculative.
- **Fit risk:** pi0 and the others score folding with 0–4 partial-credit rubrics. To matter to them, the product's per-frame 3-D state would have to be turned into rubric-like scores (fold-line alignment, layer count, sleeve tucked, flatness). Raw mesh error is not what evaluators consume.

### Gaps
- I found no public description of how Figure, Tesla Optimus, Agility or Google DeepMind evaluate laundry folding specifically (Figure has shown laundry demos, but I fetched no source on its evaluation method). Internal processes are not published.
- I found no lab using motion capture or markers on cloth for policy evaluation in 2024–2026. It may exist in internal tooling.
- RoboFolDeX metric details (the 0–5 scale) are unconfirmed beyond the search snippet.

## Q2. Is there documented pain/demand for automated real-world evaluation?

### Takeaway
Yes, and it is strong and well documented: "evaluation is the bottleneck" is a stated premise of several 2025–2026 papers, the big-lab world-model work, and at least two YC S26 startups. The demand is mostly for **success detection and ranking**, not for dense state estimation.

### Cited Findings
- **AutoEval (UC Berkeley: Zhou, Atreya, Tan, Pertsch, Levine; CoRL 2025):** targets the human time spent running, resetting and scoring real-robot tests. Autonomous 24/7 evaluation with learned success detectors and scene resets. Public evaluation cells (BridgeData V2 tasks) accept submitted policies and return evaluation reports. Results "closely match" human-run evaluations. MIT-licensed. — [arXiv 2503.24278](https://arxiv.org/abs/2503.24278); [GitHub](https://github.com/zhouzypaul/auto_eval)
- **RoboArena (CoRL 2025):** crowd-sourced, double-blind pairwise evaluation on DROID robots. 7 policies, 7 universities, 612 pairwise comparisons, 4,284 episodes. Claims more accurate rankings than centralised evaluation. Open-sourced. — [arXiv 2506.18123](https://arxiv.org/html/2506.18123v2)
- **World-model evaluators as a research line:**
  - WorldEval (2025): world models as a "scalable, reproducible, and reliable proxy". — [arXiv 2505.19017](https://arxiv.org/html/2505.19017v1)
  - WorldGym (2025): "real-world testing is expensive, while handcrafted simulations often fail to accurately reflect real-world conditions". — [arXiv 2506.00613](https://arxiv.org/abs/2506.00613)
  - WorldArena (2026). — [arXiv 2602.08971](https://arxiv.org/pdf/2602.08971v1)
  - GigaWorld-1 (Jul 2026): "roadmap to build world models for robot policy evaluation". — [arXiv 2607.02642](https://arxiv.org/abs/2607.02642)
- **1X:** evaluating a humanoid policy takes "days to weeks", which is why it built a world-model evaluator. — [1X](https://1x.tech/discover/redwood-ai-world-model)
- **Robocurve (YC S26, 3 people, SF):** "Evals for robots". Builds open-source tools (Inspect Robots v1) and independent real-robot benchmarks (Jenga, sandwich making, ...). Its stated pain points:
  - "Today there are no well-run, standardized robotics benchmarks."
  - Labs evaluate in-house.
  - Demo videos are unverified.
  - Sim overstates real ability.
  - No independent group runs continuous benchmarking as a service.

  No pricing given. — [YC page](https://www.ycombinator.com/companies/robocurve)
- **Instance (YC S26, 2–4 people):** an automated success detector that takes a task description and a rollout video and decides whether the robot succeeded. Claims it beats frontier VLMs on accuracy and latency across >10,000 human-labelled episodes. (From a search summary; the primary page returned 403.) — [yespress](https://yespress.io/instance-yc-s26) (not verified)
- **Lightwheel:** launched **RoboFinals**, described as an industrial-grade simulation evaluation platform (around 100 tasks: household, factory, retail). It also co-open-sourced the **Isaac Lab-Arena** benchmark framework with NVIDIA. — [NVIDIA case study](https://www.nvidia.com/en-us/case-studies/lightwheel/); [Sacra](https://sacra.com/c/lightwheel)

### Inferences
- The pain is real and named, but in 2025–26 it is being addressed by three approaches:
  1. autonomous real cells with success detectors (AutoEval, Instance)
  2. distributed human preference ranking (RoboArena)
  3. learned simulators and world models (DeepMind, 1X, Lightwheel)

  All three output **pass/fail or rankings**. A dense 3-D state estimator could serve as the **"why did it fail / how good was the fold" layer** on top of them, or as a richer success detector for cloth. This is an inference, and no source asks for it.
- The evaluation-startup space is **very young**: two YC S26 companies of 2–4 people, no public revenue or pricing. That matches the product's tiny-team stage. It also means there is no proven willingness to pay for evaluation tools yet.

### Gaps
- No public figure for what labs spend on evaluation (operator hours, robot time). TRI's 1,800 real rollouts give scale but not cost.
- No source documents demand for **deformable-specific** automated evaluation beyond RoboFolDeX's argument that binary success is not enough.

## Q3. Existing commercial and open tools: features, pricing, funding

### Takeaway
The tooling market is **data infrastructure** (logging, visualisation, curation, annotation) plus **simulation/eval platforms**. Funding is substantial ($17M–$145M rounds in 2025–26), but no vendor I found sells physical-state estimation of deformables as an evaluation metric. Pricing is mostly usage-based SaaS with custom enterprise contracts, and academic tiers are free.

### Cited Findings
- **Foxglove** (visualisation/observability, ROS ecosystem):
  - $40M Series B, Nov 2025, led by Bessemer with Eclipse and Amplify; >$58M total since its 2021 founding. — [BusinessWire](https://www.businesswire.com/news/home/20251112126106/en/Foxglove-Raises-%2440-Million-Series-B-to-Power-the-Future-of-Physical-AI); [Foxglove blog](https://www.foxglove.dev/blog/foxglove-series-b)
  - Pricing (live page, Dec 2026):
    - **Free:** $0, 3 developer seats, 5 devices, 10 GB.
    - **Pro:** **$20/month + usage**: 3 seats then **$42/user/month**, 5 devices then **$20/device/month**, 1 TB, remote access at $0.05/min after 300 min/device, unlimited free view-only seats.
    - **Enterprise:** custom, annual contracts, self-hosted/on-prem, forward-deployed engineers; annual commit for usage of $10k+/month.
    - **Academic:** free, unlimited users, 1 TB.

    — [foxglove.dev/pricing](https://foxglove.dev/pricing)
- **Rerun** (open-source multimodal visualisation SDK plus commercial database): $17M seed, Mar 2025, led by Point Nine; total $20.2M per the company's release (CB Insights says $21.69M). Founded 2022, Stockholm. — [TechCrunch](https://techcrunch.com/2025/03/20/reruns-open-source-ai-platform-for-robots-drones-and-cars-revs-up-with-17m-seed/); [GlobeNewswire](https://www.globenewswire.com/news-release/2025/03/20/3046617/0/en/Rerun-Raises-17M-to-Build-the-Data-Infrastructure-Powering-the-Physical-AI-Revolution.html)
- **Encord** (data management, curation, annotation and model evaluation, including rubric-based evaluation and pairwise comparison):
  - $60M Series C, Feb 2026, led by Wellington; $110M total; >300 AI teams including Woven by Toyota and Skydio.
  - Pricing tiers are Starter/Team/Enterprise with no public dollar amounts.

  — [Encord blog](https://encord.com/blog/encord-announces-60-million-series-c); [SiliconANGLE](https://siliconangle.com/2026/02/26/physical-ai-data-infrastructure-startup-encord-lands-60m-accelerate-intelligent-robot-drone-development/); [Sacra](https://sacra.com/c/encord)
- **Scale AI Physical AI Data Engine:**
  - Model-assisted 3-D annotation plus pre-built datasets.
  - >100,000 production hours of physical-AI data from its SF prototyping lab and global contributors; later reported >150,000 hours delivered in 2025 and 10 robotics customers added.
  - Named customers: Physical Intelligence, Generalist AI, Cobot. Partnership with Universal Robots.
  - No public pricing (sold through sales contact).

  — [Scale blog](https://scale.com/blog/physical-ai); [Scale robotics](https://scale.com/robotics); [Scale x UR](https://scale.com/blog/scale-ai-universal-robots-physical-ai)
- **Segments.ai** (multi-sensor 2-D/3-D labelling): priced by **labelling hours**, not seats, with unlimited seats.
  - Core: from 3,600 h/yr at **$2.67/h**, so about $9.6k/yr minimum (my calculation).
  - Fusion: from 5,000 h/yr.
  - Enterprise: 150,000+ h/yr.
  - Free academic licences.

  — [segments.ai/pricing](https://segments.ai/pricing)
- **Lightwheel** (sim assets, synthetic data, evaluation): raised about RMB 1B (~$138M) in 2026 rounds. Sources disagree on the lead investors (Matrix China vs Ant Group), and a $145M headline is unconfirmed. Built on NVIDIA Isaac Sim/Lab. — [EqualOcean](https://equalocean.com/news/2026031121786); [Crypto Briefing](https://cryptobriefing.com/lightwheel-raises-145m-robotics-simulation/); [NVIDIA](https://www.nvidia.com/en-us/case-studies/lightwheel/)
- **Other physical-AI data rounds (2026):**
  - Mecka AI: $60M Series B led by Sequoia, human-movement data. — [Analytics Insight](https://www.analyticsinsight.net/amp/story/news/mecka-ai-raises-usd-60-million-as-humanoid-robot-race-fuels-data-demand)
  - Ropedia: $30M pre-A, wearable human-experience capture, Jul 2026. — [Tech Startups](https://techstartups.com/2026/07/23/ropedia-raises-30m-to-build-the-data-infrastructure-powering-physical-ai-and-robotics/)
  - Axis Robotics: $12M seed led by Hack VC. — [Bloomingbit](https://en.bloomingbit.io/feed/news/117048)
  - Mosaico: €7.5M seed, open-source robotics sensor data, Nov 2026. — [CASRAI](https://casrai.org/news/mosaico-seven-million-seed-robotics-sensor-data-2026)
  - Embra AI: $1M pre-seed for dataset discovery and evaluation. — [MBJ](https://www.massachusettsbusinessjournal.com/agp-article/943102322-embra-ai-raises-1-million-to-build-robotics-data-infrastructure)
- **Customer-side context:** Physical Intelligence raised $600M at about a $5.6B valuation (2025). — [Wikipedia](https://en.wikipedia.org/wiki/Physical_Intelligence_Inc.)

### Inferences
- **Business-model pattern:** open-source core plus paid cloud/database (Rerun, Foxglove's free tiers, AutoEval/RoboArena open source), then usage-based SaaS (seats, devices, storage, labelling hours), then custom enterprise contracts with on-prem options and forward-deployed engineers. Academics get it free everywhere. So **academic labs are a distribution channel, not revenue**.
- **Natural integration points for the product:** export per-frame meshes and uncertainty into **Rerun / Foxglove** (visualisation), or as labels and metrics into **Encord / Scale / Segments** pipelines. The product's "viewer" probably should not compete with Rerun or Foxglove.
- **Possible price anchors (speculative):**
  - Seat-based tools: $40–50 per user per month (Foxglove's developer seat).
  - Annotation billed per hour of work: about $2.7/h of tool usage (Segments).
  - Enterprise robotics-data deals: likely five to six figures a year. Foxglove's annual-commit threshold is $10k/month; no other contract values are public.

### Gaps
- No public pricing for Scale, Encord, Labelbox or Lightwheel evaluation services.
- I did not fetch current pages for Labelbox's robotics offering, NVIDIA Cosmos evaluators / Isaac Lab-Arena details, or Hugging Face LeRobot. LeRobot is open source (free); I have no fetched source on its evaluation features.
- I found no vendor offering cloth or deformable state estimation as a product.

## Q4. Market size and physical-AI data-infrastructure funding (2024–2026)

### Takeaway
No credible market report sizes "robot evaluation tooling" as its own market. The adjacent annotation and labelling estimates are **$1–5B (2025)** and vary hugely by vendor. Better evidence is the **venture funding**: more than $400M went into physical-AI data/eval infrastructure rounds in Nov 2025–Nov 2026 among the companies listed here.

### Cited Findings
- Robotics-perception annotation tools: about $2.8B (2025), about $14.2B by 2034 (23.4% CAGR) per Market Intelo. Low-credibility publisher. — [Market Intelo](https://marketintelo.com/report/annotation-tools-for-robotics-perception-market)
- "Physical AI data annotation software": $3.1B (2025), $26.4B by 2034 (27% CAGR) per Market Intelo. Low credibility. — [Market Intelo](https://marketintelo.com/report/physical-ai-data-annotation-software-market)
- Robotics data labelling **services**: $4.8B (2025), $18.6B by 2033 (17.8% CAGR) per Dataintelo. Low credibility. — [Dataintelo](https://dataintelo.com/report/robotics-data-labeling-services-market)
- Overall physical-AI market: MarketsandMarkets puts it at **$0.89B (2025) → $15.28B (2032), 47.2% CAGR**. Other firms' 2025 estimates range from about $5B to $33B+. — [MarketsandMarkets](https://www.marketsandmarkets.com/ResearchInsight/physical-ai-market-outlook.asp); [Fortune BI](https://www.fortunebusinessinsights.com/physical-ai-market-119097)
- **Funding tally from Q3 sources (my sum):**

  | Company | Round |
  |---|---|
  | Foxglove | $40M |
  | Encord | $60M |
  | Lightwheel | ~$138M |
  | Mecka | $60M |
  | Ropedia | $30M |
  | Axis | $12M |
  | Mosaico | ~$8M |
  | Rerun | $17M (Mar 2025) |

  Total: about $365M in the Nov 2025–Nov 2026 window, about $382M including Rerun, and more than $400M if Scale's internal investment is counted (Scale's figure is unknown). — sources in Q3

### Inferences
- The robotics money is mostly going into **data collection and data plumbing**, not evaluation. Evaluation-specific companies are at the YC-seed stage (Robocurve, Instance, Embra's $1M).
- For a cloth-only state-estimation tool, the addressable market is a niche inside a niche. The relevant buyers are the handful of teams working on laundry/garment manipulation: PI, Figure, 1X, Google DeepMind, TRI, some Chinese humanoid firms, academic cloth labs, and possibly Lightwheel/RoboFolDeX-type benchmark operators. This is my judgement; I found no source that counts them.

### Gaps
- No reputable (Gartner/IDC/McKinsey-grade) number for robot-evaluation tooling.
- No public revenue for Foxglove, Rerun or Encord in robotics specifically (Sacra has paywalled estimates).

## Q5. Price points and business models: fit judgement for the product

### Takeaway
The reachable models are open-core with free academic use, usage-based SaaS, and enterprise/pilot contracts. Evidence suggests the product's best wedge is **evaluation or benchmark operators and cloth-focused robotics teams**, sold as a metric layer that plugs into existing tools, not as a standalone platform.

### Cited Findings
- **Seat plus usage:** Foxglove at $42/user/month and $20/device/month, with an annual commit threshold of $10k/month. — [Foxglove pricing](https://foxglove.dev/pricing)
- **Hours of labelling:** Segments.ai at about $2.67/h with unlimited seats. — [Segments pricing](https://segments.ai/pricing)
- **Quote-only enterprise:** Scale, Encord, Lightwheel. — [Scale](https://scale.com/robotics); [Sacra/Encord](https://sacra.com/c/encord)
- **Open source as default for evaluation tools:** AutoEval (MIT), RoboArena (open), Robocurve's Inspect Robots (OSS). — [AutoEval GitHub](https://github.com/zhouzypaul/auto_eval); [RoboArena](https://arxiv.org/html/2506.18123v2); [Robocurve](https://www.ycombinator.com/companies/robocurve)
- **Evaluation as a hosted service** (submit a policy, get a report): AutoEval's public cells, RoboFolDeX's platform, and Robocurve's stated goal. — [AutoEval](https://arxiv.org/abs/2503.24278); [RoboFolDeX](https://arxiv.org/abs/2609.10243)

### Inferences (fit for the product described)
- **Strengths against the market:**
  1. It produces something none of these tools produce: real-world 3-D garment state, including occluded parts, with uncertainty.
  2. It addresses the documented weakness of 2-D coverage/IoU metrics (UniFolding).
  3. It runs offline on recordings, so it fits the "recordings → per-run report" shape that AutoEval and RoboArena-style operators already use.
- **Weaknesses against the market:**
  1. Validated only on T-shirts and in simulation (2.5 cm hidden-part error), while buyers care about real-garment metrics across categories.
  2. Needs a garment mesh template and gripper positions, which current evaluation set-ups (single RGB/RGB-D video) may not record.
  3. Buyers currently want pass/fail and rankings, so dense state must be converted into scores evaluators recognise.
  4. Evaluation startups are free/OSS or pre-revenue, so willingness to pay is unproven.
  5. The team has no robot, while every credible evaluation offering (AutoEval, RoboArena, Robocurve, RoboFolDeX) is built around physical hardware.
- **Plausible go-to-market (speculative):**
  1. Open-source CLI with a free academic tier to get cited in cloth papers.
  2. Partner with an evaluation operator (RoboFolDeX team, Robocurve, Lightwheel's RoboFinals) or a visualisation platform (Rerun/Foxglove export).
  3. Paid pilots with one or two garment-focused humanoid or foundation-model teams, priced per hour of processed recording or as an annual licence. Reference points: Foxglove's $10k/month annual-commit threshold is a ceiling for tooling of this class; a seed-stage tool would more likely land in the low five figures per year per team. No source confirms that figure.

### Gaps
- No direct evidence of what a robotics team would pay for a per-run evaluation metric. There are no public prices for evaluation services (AutoEval and RoboArena are free).
- No interviews or surveys of robotics teams about evaluation spending were found.
