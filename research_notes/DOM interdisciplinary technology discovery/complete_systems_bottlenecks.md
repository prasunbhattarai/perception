# Complete DOM systems (research and commercial) and the bottlenecks to real-world deployment

Researcher notes, 3 Dec 2026. These notes **extend** `Cloth state estimation new directions/manipulation_round2.md` ("round 2") and do not repeat it. Where round 2 already holds a number (SpeedFolding Table I, Cloth Funnels, FlingBot, DextAIRity, UniFolding, GarmentLab, FoldBack, pi0 and pi0.6, Gemini Robotics, SSFold, Right-Side-Out, RotateIt!, Instant-Fold, FoldNet++, the ICRA 2024 Cloth Competition, MEDOR, Cloth-Splatting, simulator-in-the-loop), I refer to it as "(round 2)" and add only new facts.

**Labels used**
- **PUBLISHED:** a number taken from the named source.
- **DERIVED:** my own arithmetic, shown in full.
- **MARKETING:** a company or press claim with no independent check.
- Where only an abstract page was read, the note says so.

**Sources this round:**
- Full HTML read: CoRL 2025 in-air system (arXiv 2509.03889); tactile layer singulation (arXiv 2207.11196); Longhini et al. Annual Review (arXiv 2407.01361).
- Abstract pages only: TCAM / WBCD 2026; LeHome 2026; SpeedFolding; RoboCook; XR-2.
- Company and press pages: Weave, Dyna, Figure, Tesla, 1X, Seven Dreamers, FoldiMate, JENSEN / Inwatec, Sewbo.

---

## Q1. Full-stack research systems: architecture, state passed between modules, throughput, success, failures

### Takeaway
Every working research system follows the same loop: **perceive, then make the garment visible, then act on visible features, then verify.** The state passed between modules is always small and task-specific:
- a heatmap of grasp points;
- a few keypoints, or a template registered to the image;
- a coverage or "smooth enough" flag;
- a confidence scalar;
- a tactile grasp-outcome class (empty, one layer, too many layers).

None of them passes a full 3-D mesh with uncertainty through to the planner. MEDOR, Cloth-Splatting and simulator-in-the-loop do pass full geometry, but only in lab benchmarks (round 2).

Published throughput is low:
- SpeedFolding: 30–40 folds per hour. Before it, 3–6.
- pi0.6: about 54 successes per hour (round 2).
- Fastest learned-policy figure: about 23 s per T-shirt attempt (TCAM, WBCD 2026).

The best systems with failure breakdowns still lose most trials to **grasp errors**: wrong point, empty grasp, too many layers.

### Cited Findings

**A. Text architecture diagrams (only modules and interfaces confirmed in the sources)**

```
SpeedFolding (IROS 2022) – round 2 for success numbers
 PhoXi gray+depth 256x192x2 ─► BiMaMa-Net ─► {primitive type, 2 pick poses, 2 place poses}
                                   │
 1080p webcam ─► coverage ─► "Sufficiently Smoothed" classifier (binary) ─► switch to folding
 folding: template mask --affine registration (PSO)--> fold lines in image ─► bimanual pick-place
 Throughput: 30–40 folds/h (FPH) vs 3–6 FPH prior work; <120 s per garment avg, 93% success (abstract)
```
- Throughput, time and success are from the abstract — [arXiv 2208.10552](https://arxiv.org/abs/2208.10552)

```
CoRL 2025 in-air reactive system (Reactive In-Air Clothing Manipulation, arXiv 2509.03889)
 Azure Kinect RGB-D ─► dense correspondence net (distributional loss) ─► confidence-weighted heatmaps
                                                                            (shoulder/sleeve/bottom)
                    ─► visuotactile affordance net ─► per-pixel graspability
 State machine: pick query point only if confidence > threshold (6e-6); else ROTATE garment 30° and retry
 Grasp ─► GelSight Wedge (5 tactile depth images) ─► classifier {success, too little fabric, too many layers}
       ─► tactile marker shear = tension signal; vision confirms cloth still in grip; corner alignment for final fold
 Hardware: 2× UR5, parallel jaws + GelSight Wedge each, 1 Kinect Azure
```
- Folding (fine-tuned affordance): **6/10**. Failures: incorrect correspondence 1, diagonal-feature grasp 2, excess layers 1.
- Folding without affordance fine-tuning: **3/10**. Hanging: **7/10**, with 3 failures from incorrect correspondence.
- Tactile classifier accuracy: 99.7% (right arm) and 98.8% (left), over 350 grasps on about 20 shirts. It caught 6 empty grasps out of 30 during folding.
- Correspondence correct-region rate: 73.3% (suspended-only network), 62.2% (combined network), 70% (table scenes).
- Seams ablation (hanging): 73.3% with seams vs 42.2% without.
- Time per garment is **not reported**.
- Source: [arXiv 2509.03889 HTML](https://arxiv.org/html/2509.03889v1)

```
TCAM / RMC2 – WBCD 2026 Track 4 champion (arXiv 2608.10718, abstract read; round 2 has the camera argument)
 4 wrist cams (upper fisheye ×2 context, lower close-range RGB ×2 contact) + proprio
   ─► multi-view VLA backbone ─► 30-step end-effector delta-pose action chunks ─► dual ARX X5
 custom 3D-printed single-layer-separation gripper
 Outer loop ("Causal Action Model"): analyse each trajectory for the physical causes of its outcome
   ─► targeted data recollection ─► fine-tune (UMI-style handheld demos + real-robot demos)
 Task: pick one T-shirt off a stack ─► load onto print pallet ─► align collar ─► smooth print area
```
- Results: 25 shirts in the final, about 23 s per attempt, 22/25 met the smoothness requirement, 1st place — [arXiv 2608.10718](https://arxiv.org/abs/2608.10718)
- DERIVED: 3,600 s ÷ 23 s ≈ 157 attempts per hour; × 22/25 ≈ 138 successful loads per hour. This is an upper bound: it ignores reset and stack-refill time.

```
LeHome Challenge 2026 (ICRA 2026) – 1st online / 2nd real (arXiv 2606.27163)
 3 RGB (overhead + 2 wrist) + 12-D joint state ─► π0.5 VLA (SigLIP + Gemma-2B + 300M flow-matching action expert,
   30-step chunks) + auxiliary heads {success prob, task completion, garment type, keypoint distances}
   ─► best-of-N (2–3) candidate selection using own value heads; RECAP-style advantage conditioning (CFG ≈7–9)
 Robot: bimanual SO-ARM101 (2×6-DoF), 30 Hz sim / 20 Hz real
```
- Online (sim) round: **79.63%** overall success, 1st of 62 teams; per-type 70.0–93.5% (shorts highest).
- Real final: top 8 teams, 5 garments per type (3 seen, 2 unseen), partial credit, jury-scored. This team placed 2nd.
- Data: ≈12,500 sim rollouts (4.3M frames), 792 self-collected real episodes plus the organisers' 500.
- The author calls it "an engineering case study, not a controlled experiment".
- Source: [HF papers 2606.27163](https://huggingface.co/papers/2606.27163)

```
Tactile layer singulation (Tirumala et al., IROS 2022, arXiv 2207.11196)
 ReSkin on one Franka fingertip ─► layer-count classifier {0,1,2,3} ─► feedback policy: adjust grasp height, regrasp
```
- Classifier per-class accuracy: 0 layers 1.000, 1 layer 0.999, 2 layers 0.866, **3 layers 0.478**. Balanced accuracy 0.84±0.06.
- Grasping exactly 1 layer, feedback-tactile vs feedback-image:
  - Training (gray) cloth: 10/10 vs 8/10.
  - Unseen white: 8/10 vs 3/10.
  - Unseen patterned: 7/10 vs 2/10.
- Grasping exactly 2 layers, same pair:
  - Gray: 7/10 vs 9/10.
  - White: 4/10 vs 0/10.
  - Patterned: 1/10 vs 0/10.
- Mean attempts needed: 3.1 for 1 layer and 6.4 for 2 layers.
- Grasp failures make up about 2/3 of the 2-layer failures.
- Source: [ar5iv 2207.11196](https://ar5iv.labs.arxiv.org/html/2207.11196)

```
MEDOR (RSS 2022) – numbers in round 2
 single top-down depth ─► full-mesh reconstruction (canonical-space + test-time fine-tune) ─► learned GNN dynamics
   ─► sampling planner over pick-place ─► repeat (3/5/10 picks)
```
- The only named system that passes a **full estimated mesh** to the planner — [arXiv 2206.02881](https://arxiv.org/abs/2206.02881)

```
RoboCook (2023, arXiv 2306.14447; abstract read)
 point cloud scene ─► GNN tool-object dynamics ─► tool classifier + self-supervised policy ─► plan
 ~20 min real interaction data per tool; tasks: dumplings, alphabet cookies
```
- No success numbers on the abstract page — [arXiv 2306.14447](https://arxiv.org/abs/2306.14447)

**B. Other systems.** UniFolding, GarmentLab (UGM pipeline), Cloth Funnels, FoldBack and FlingBot: architectures, state and success numbers are in round 2, Q1.

**C. Generalist VLA systems.** pi0 / pi0.6 / Gemini are in round 2. Additional fact: the π0.5 "new homes" evaluation covered *laundry-to-basket*, not folding — [PI blog π0.5](https://pi.website/blog/pi05) (search summary; the page itself was not opened).

### Inferences
- **Module interfaces converge on four signals:**
  - **"Where to grasp"**: a heatmap, keypoints, or a template registration.
  - **"Is it ready for the next stage"**: smoothness or coverage, or a confidence threshold.
  - **"Did the grasp work"**: tactile or visual verification.
  - **A retry or reveal action** (rotate 30°, fling, drag) taken when confidence is low.
- This "confidence-gated state machine plus verify-after-grasp" pattern is the de-facto deployable architecture. An SDK should expose these four signals as first-class outputs alongside our 225-point state.
- **Throughput rose about 10× twice:** about 5 FPH (pre-2022), to 30–40 FPH (SpeedFolding), to ≈54–157 per hour (2025–26 VLAs, DERIVED or read from figures). Humans still fold faster. Dyna says it runs at 60% of human speed (MARKETING); the Q2 section has the details.
- **Layer-count sensing is the strongest gated module.** Touch reaches about 99% at the gripper for 0 and 1 layers, but falls to 48% at 3 layers. That fits our brief: touch solves "how many layers did I grab", not where buried cloth is.

### Gaps
- No time per garment for the CoRL 2025 in-air system.
- TCAM: no comparison with other teams' scores and no failure taxonomy (only the abstract was read).
- RoboCook numbers were not extracted.
- No published hardware cost for any of the research systems.
- I could not find a "ClothCode" *system* paper with real-robot numbers. Search shows only "ClothCode: Generative Modeling for Garment State Estimation and Dynamics Prediction" ([arXiv 2610.14200](https://arxiv.org/pdf/2610.14200)), which feeds MPC; its results were not opened.
- "GarmentLab pipelines" beyond UGM: nothing new was found.

---

## Q2. Commercial and startup laundry / garment-handling robots, 2015–2026: performance, price, fate

### Takeaway
- **Every all-in-one consumer folding machine failed before volume shipping.** Laundroid went bankrupt in 2019; FoldiMate stopped in 2021.
- **The 2026 consumer entrants depend on remote human operators.** Weave Isaac 0/1 ships at $7,999 with remote specialists stepping in; 1X NEO costs $20,000 and requires teleoperator "Expert Mode".
- **Humanoid laundry demos are marketing videos without success statistics.** One (Tesla Optimus, January 2024) was not autonomous.
- **The commercially proven automation is industrial**, and it is semi-automatic: robot separators deliver single pieces from a heap at 1,200–1,500 pieces per hour, and humans still feed the folders.
- The most quantified autonomous claim is Dyna's: **99.4% success on napkin folding over 24 h at 60% of human speed** (MARKETING).

### Cited Findings

| System (company) | Date | Architecture / human role | Published performance | Price | Fate / status |
|---|---|---|---|---|---|
| **Laundroid** (Seven Dreamers, JP; partners Panasonic, Daiwa House) | Shown 2015 at CEATEC; launch target slipped 2017→2019 | Washer, dryer and folder cabinet; overnight working time estimated | No independent folding numbers found | "$16,000" (headline of a Verge article cited by Wikipedia) | Bankruptcy April 2019; ≈$20M debt to ≈200 creditors (Teikoku Databank, via Engadget); ¥2.2bn debt (Japan Times) |
| **FoldiMate** (US) | Kickstarter 2013; CES 2017–18 | **User clips each garment onto two hooks**, then rollers and arms fold it | MARKETING: "fold a full wash in less than 4 minutes"; cannot handle underwear or sheets | Estimated $700–980 | Ceased operations July 2021 (Wikipedia), and customers with deposits were refunded (search summary); 8,000 pre-orders at $85 deposit by Jan 2018; foldimate.com domain owned by Miele as of 2025 |
| **Tesla Optimus** shirt-fold video | 15 Jan 2024 | Musk's follow-up: "Optimus cannot yet do this autonomously" | none | n/a | Demo; observers spotted a control glove |
| **Dyna Robotics DYNA-1** | 29 Apr 2025 | Two stationary arms; foundation model | MARKETING: 99.4% success with no human intervention, 60% of human throughput, ran >24 h; napkin count reported as 700+, 800+ or 900+ depending on outlet | not found | Commercial pilots claimed; napkin folding is "not an industry-accepted benchmark" |
| **Figure 02 + Helix** | Aug 2025 | Same Helix VLA, "the only addition was the dataset" | Video: about 22 s per towel for 6 towels (CNET via search) | n/a | Demo; no failure rate or trial count published |
| **1X NEO** | Pre-orders Oct 2025; US delivery target 2026 | Humanoid; **"Expert Mode": remote 1X operators supervise or teleoperate** | WSJ reviewer (via search summary): one sweater took about 2 min | $20,000, or $499/month | Delivery to customers not confirmed in what I found (latest item May 2026) |
| **Weave Isaac 0** (stationary) / **Isaac 1** (mobile) | Isaac 0 announced 11 Feb 2026; Isaac 1 pre-orders mid-2026 | π0.x-family VLA (PI partner post); head and wrist cameras; **remote specialists make 5–10 s corrections** | MARKETING / press: "30 to 90 minutes" per load; "won't be perfect all the time"; no blankets or sheets | $7,999, or $450/month (Isaac 1: $449/month) | Shipping in the Bay Area (Feb 2026 press) |
| **Inwatec / JENSEN THOR separator** (industrial) | in production | Robot picks single pieces from a soiled heap and routes them | 1,200–1,500 pieces/h, size-dependent (vendor); one Dutch laundry ran 1,200–1,400/h with one robot and ≥2,000/h with two | not found | Commercial, in use |
| **JENSEN THOR Towel** (industrial) | in production | Automatically delivers single towels; **an operator still feeds the folder by hand** | 1,200–1,500 pieces/h "depending on operator speed"; vendor claims +50% vs fully manual feeding | not found | Commercial |
| **Sewbo** (garment manufacturing) | 2016 demo | **Stiffens fabric with water-soluble PVA**, handles it as a rigid sheet (suction cups), then washes the PVA out | Demo T-shirt; ARM Institute-funded 3-D sewing project | not found | Not established as a product, by what I found |

Sources by row:
- Laundroid: [Engadget 23 Apr 2019](https://www.engadget.com/2019/04/23/laundroid-robot-seven-dreamers-bankruptcy); [Japan Times](https://www.japantimes.co.jp/news/2019/04/24/business/corporate-business/tokyo-based-developer-laundry-folding-robot-files-bankruptcy); [Wikipedia Laundroid](https://en.wikipedia.org/wiki/Laundroid)
- FoldiMate: [Wikipedia FoldiMate](https://en.wikipedia.org/wiki/FoldiMate). The July 2021 date is from the Laundroid / laundry-folding-machine article; the FoldiMate article itself has no shutdown date.
- Tesla: [TechCrunch 15 Jan 2024](https://techcrunch.com/2024/01/15/elons-tesla-robot-is-sort-of-ok-at-folding-laundry-in-pre-scripted-demo); [New Atlas](https://newatlas.com/robotics/tesla-optimus-folds-shirt)
- Dyna: [PR Newswire release](https://www.prnewswire.com/news-releases/dyna-robotics-unveils-dyna-1-the-first-commercial-ready-robot-foundation-model-offering-fully-autonomous-round-the-clock-dexterity-302441437.html); [SiliconANGLE](https://siliconangle.com/2025/04/29/dyna-robotics-debuts-dyna-1-foundation-model-powering-robots); [The AI Economy](https://theaieconomy.substack.com/p/dyna-robotics-new-model-aims-to-get)
- Figure: [Figure "Helix learns to fold laundry"](https://www.figure.ai/news/helix-learns-to-fold-laundry). The 22 s per towel figure comes from search-summarised press coverage and was not seen on Figure's page.
- 1X: [BusinessWire launch](https://www.businesswire.com/news/home/20251027434628/en/1X-Launches-NEO-The-Robot-Redefining-Life-at-Home); [Notebookcheck May 2026](https://notebookcheck.net/1x-neo-household-robot-set-to-launch-by-the-end-of-2026-but-with-a-controversial-catch.1295772.0.html)
- Weave: [eWeek 13 Feb 2026](https://www.eweek.com/news/weave-8k-laundry-robot-needs-humans/); [The Next Web, Isaac 1](https://thenextweb.com/news/weave-robotics-isaac-1-home-robot)
- Inwatec / JENSEN: [Inwatec THOR](https://inwatec.dk/products/thor-robot-separator); [Inwatec case study](https://inwatec.dk/growing-piece-by-piece-how-wasserij-van-der-kleij-engineered-the-blueprint-for-scalable-laundry-automation/); [JENSEN THOR Towel](https://www.jensen-group.com/products/flatwork-finishing-technology/handling-and-sorting/thor-towel)
- Sewbo: [ASME](https://asme.org/Topics-Resources/Content/AI-and-Thermoplastics-Helps-Robot-Sew); [Wikipedia Sewbo](https://en.wikipedia.org/wiki/Sewbo); [USPTO 10132027](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10132027)

Also relevant:
- JENSEN case study: one operator handling three lanes, at about 1,350 napkins per lane per hour, through automatic folders. This shows the human-feeds-machine split at industrial speed — [JENSEN search result](https://old.jensen-group.com/news/news-innovations/detail/a-visit-to-white-plains-linen-usa.html) (search snippet; page not opened).
- PI partner post: Weave compared π0.5 SFT with π0.6 SFT for autonomous folding at a customer site and reports that π0.6 is better. The values are only in a chart; I could not fetch the page (HTTP 429) — [PI partner blog](https://www.pi.website/blog/partner)

### Inferences
- **Failure pattern of consumer products:**
  - FoldiMate removed perception entirely by making the human singulate and clip each garment.
  - Laundroid did everything inside a cabinet, at a price ($16k headline) that no household market supports.
  - Both died before volume shipping.
  - The 2026 generation removes the reliability gap with **remote human correction**. That is shared autonomy sold as a subscription, not full autonomy.
- **Industrial laundries split the work at the hardest step.** The robot does singulation, picking one piece from a heap; humans still do the spreading and feeding into folders, which are 1950s-style mechanical machines that need a flat, oriented input. At 1,200–1,500 pieces per hour this beats any learned folding system by about an order of magnitude. DERIVED: 1,350 ÷ ≈54–157 per hour ≈ 9–25×.
- **Dyna's claim, if accurate, gives the best autonomy figure, but on the easiest item:** square, single-ply napkins. DERIVED rate: 800 napkins ÷ 24 h ≈ 33 per hour. With 700 it is ≈29 per hour; with 900, ≈37.5 per hour.

### Gaps
- No independent (third-party) success-rate measurement exists for any commercial folding robot.
- Weave and 1X intervention rates are not published.
- Whether 1X NEO units shipped by Dec 2026: not found.
- Laundroid's per-garment time and FoldiMate's shutdown reason: not found from primary sources.
- Dexai (food robotics) has no laundry product that I found. Other names often linked to laundry (e.g. "Monarch") are not laundry robots, and I found nothing to include.
- THOR's grasping and vision mechanism is not described on vendor pages. Prices of industrial systems were not found.

---

## Q3. Competitions and benchmarks for full tasks

### Takeaway
Full-task competitions now exist every year:
- **ICRA 2024 Cloth Competition:** in-air unfolding; best average coverage 0.60 (round 2).
- **LeHome 2026 (ICRA):** flat-garment folding on low-cost SO-101 arms; best sim success 79.6% among 62 teams.
- **WBCD 2026 Track 4:** T-shirt from a stack to a print pallet; champion 22/25 at about 23 s per attempt.
- **RoboCup@Home German Open 2026:** included unloading a washing machine and folding.

The winners in 2026 are **VLA policies with outer correction loops** (RL/RECAP, DAgger, causal data recollection) plus **task-specific hardware** (a single-ply gripper, wrist and close-range cameras). None uses explicit 3-D garment state estimation.

### Cited Findings
- **ICRA 2024 Cloth Competition** (11 teams, 176 trials; coverage 0.35–0.60; grasp success 0.70 on shirts and 0.53 on towels): see round 2 — [arXiv 2508.16749](https://arxiv.org/abs/2508.16749)
- **LeHome Challenge 2026:**
  - Scoring: binary per-garment success in sim (20 garments per type: 10 seen, 10 unseen); partial credit and jury scoring in the real final.
  - Winning online score: 79.63%.
  - Source: [HF 2606.27163](https://huggingface.co/papers/2606.27163)
  - Another team, LaundryNauts, reports rank 54 with a 40.00% score — [project page](https://kjyothiswaroop.github.io/project/lehome-challenge/) (search snippet).
- **WBCD 2026 Track 4 (Deformable Manipulation):** RMC2/TCAM won with 22/25 at about 23 s per attempt — [arXiv 2608.10718](https://arxiv.org/abs/2608.10718). Other teams' results: not found. Competition site: [wbcdcompetition.github.io](https://wbcdcompetition.github.io/)
- **WBCD 2025 (ICRA 2025):** its tracks (table service, packing) were not cloth tracks. CMU ICL won the Packing track ($60k) — [CMU news](https://icontrol.ri.cmu.edu/news/icra2025-wbcd.html)
- **RoboCup@Home German Open 2026:**
  - The preliminary round required removing laundry from a washing machine and folding it.
  - NimbRo (Bonn) won overall with 200 points vs 57 for ToBi. No laundry-specific score was published.
  - Robot: two arms, three-fingered tactile hands, omnidirectional base.
  - Source: [Uni Bonn 16 Mar 2026](https://www.uni-bonn.de/en/news/044-2026)
- **Benchmark landscape (Longhini et al., Annual Review of Control, Robotics, and Autonomous Systems 8:295–322, 2025):**
  - Lists real-world benchmark proposals (Garcia-Camacho et al., three cloth tasks; Clark et al., four end-effector tasks) and a textile YCB extension used in the IROS cloth competition.
  - The number of test objects per method in its Table 1 ranges from 1 to 25.
  - Its conclusion: "Standardizing test sets and benchmarks remains a significant problem."
  - Source: [arXiv 2407.01361](https://arxiv.org/html/2407.01361v2)

### Inferences
- Competition tasks are designed so the hidden state is irrelevant or easy: flat start, one garment, in-air unfolding, top-of-stack picking. Even so, best scores are 60–90%, and real-final scoring uses partial credit.
- There is still no competition that scores **state estimation** or **recovery after failure** on its own. This is a gap that a DOM testing SDK could fill.

### Gaps
- Full leaderboards for LeHome real-final and WBCD 2026 Track 4: not found.
- RoboCup@Home laundry-task details: not found.
- I found no ICRA 2025 or 2026 Cloth Competition follow-up with numbers.

---

## Q4. Why DOM is hard to deploy: bottleneck table with evidence

### Takeaway
The quantitative evidence points to **grasp reliability and layer control** as the dominant failure source:
- FlingBot: 100% of real failures were grasps (round 2).
- Doumanoglou: 68% of errors were gripper errors (round 2).
- The ICRA 2024 competition grasp success was 0.53–0.70 (round 2).
- The CoRL 2025 in-air system lost 3 of its 4 folding failures to grasp choice or layers.
- Touch classifies 3 layers correctly only 48% of the time.

After grasping come speed, generalisation to unseen textiles (tactile singulation falls from 10/10 to 7/10 on patterned cloth; image-based from 8/10 to 2/10), and evaluation (no standard benchmark).

Commercial history adds **cost** and **the need for a human fallback** as decisive. Every 2026 consumer product ships with remote operators.

The surveys name generalisation, property perception and benchmarks as the grand challenges, but give few numbers.

### Cited Findings (the bottleneck table)

| Bottleneck | Evidence (numbers, with source) | Fundamental or engineering? | Fields that might address it |
|---|---|---|---|
| **Grasp reliability** (miss, slip, wrong point) | FlingBot: all real failures were grasps, success 45–78% (round 2); ICRA 2024 competition: grasp success 0.70 shirts / 0.53 towels (round 2); CoRL 2025: folding 6/10, 2 failures from diagonal-feature grasps and 1 from excess layers; 7 of 80 grasp attempts were affordance failures ([2509.03889](https://arxiv.org/html/2509.03889v1)); SpeedFolding: "most grasp failures… losing the grip during the stretching motion" (round 2) | Mostly **engineering**: gripper design, verification and retry. The cloth's stochastic response adds an irreducible part | Gripper and end-effector design (TCAM's custom gripper; industrial needle and pinch grippers); tactile sensing; textile handling in apparel manufacturing |
| **Single-ply separation / layer count** | Touch classifier: 1 layer 0.999, 2 layers 0.866, 3 layers 0.478; exactly-2-layer grasp 1/10 on patterned cloth ([2207.11196](https://ar5iv.labs.arxiv.org/html/2207.11196)); UniFolding: two-layer grasp loop on folded-in-half garments (round 2); TCAM needed a custom gripper plus lower wrist cameras to reduce "double-picking" ([2608.10718](https://arxiv.org/abs/2608.10718)) | **Partly fundamental**: layers in contact are not separable by a top view; the signal at the gripper saturates as layers increase. Partly engineering: gripper geometry | Tactile sensing; industrial ply separation (needle and electro-adhesion grippers in textile manufacturing, not covered here); fabric stiffening (Sewbo PVA) |
| **Perception of crumpled / occluded state** | MEDOR: visible-only state 0.39 vs estimated mesh 0.65 vs ground-truth mesh 0.80 normalised improvement (round 2); correspondence correct-region rate only 62–73% on hanging shirts ([2509.03889](https://arxiv.org/html/2509.03889v1)); our project: 98% of hidden directions have <1% observability (brief) | **Fundamental** for buried cloth (unobservable); **engineering** for visible-surface correspondence | Active perception and POMDP methods (round 2); multi-view sensing; generative shape priors |
| **Speed / throughput** | 3–6 FPH before 2022 → 30–40 FPH with SpeedFolding ([2208.10552](https://arxiv.org/abs/2208.10552)); pi0.6 ≈54 successes/h (round 2); TCAM ≈23 s per attempt; Dyna: 60% of human throughput (MARKETING); Weave: "30–90 min" per load; 1X: ≈2 min per sweater (press); industrial separator with human-fed folder: 1,200–1,500 per hour | **Engineering**: dynamic primitives, faster policies | Industrial laundry machinery; dynamic manipulation (fling); high-rate control |
| **Generalisation across garments and textiles** | Image-based single-layer grasp 8/10 on train cloth → 2/10 patterned; tactile 10/10 → 7/10 ([2207.11196](https://ar5iv.labs.arxiv.org/html/2207.11196)); UniFolding per-garment results 0/10 to 8/10 (round 2); LeHome per-type success 70.0–93.5% ([2606.27163](https://huggingface.co/papers/2606.27163)); Longhini: "limited amount of work demonstrating effective generalization", and textiles change with wear, wetness and dirt ([2407.01361](https://arxiv.org/html/2407.01361v2)) | Mixed: data scale (engineering) plus material variability (fundamental) | Large-scale data (VLA); textile metrology; material ID through touch |
| **Recovery from failure** | CoRL 2025 tactile check caught 6 empty grasps in 30 ([2509.03889](https://arxiv.org/html/2509.03889v1)); FoldBack's structured repair raises success 62.9% → 75.2% (round 2); Doumanoglou detected 14 of 22 errors (round 2); 2026 commercial systems use remote humans for 5–10 s corrections ([eWeek](https://www.eweek.com/news/weave-8k-laundry-robot-needs-humans/)) | **Engineering**: detection plus retry policies | Fault detection and isolation (FDI) from process control; teleoperation and shared autonomy |
| **Evaluation / benchmarks** | Test objects per method range from 1 to 25 (Longhini Table 1); "Standardizing test sets and benchmarks remains a significant problem" ([2407.01361](https://arxiv.org/html/2407.01361v2)); Dyna's napkin task "is not an industry-accepted benchmarking standard" ([AI Economy](https://theaieconomy.substack.com/p/dyna-robotics-new-model-aims-to-get)); competition real finals use jury and partial-credit scoring (LeHome) | **Engineering / community** | Test standardisation (ISO-style protocols as in other robotics); this project's SDK |
| **Cost / business model** | Laundroid: "$16,000" headline, bankrupt with ≈$20M debt; FoldiMate: $700–980 estimate, never shipped, ceased 2021; Weave $7,999; 1X $20,000 ([sources in Q2](https://www.engadget.com/2019/04/23/laundroid-robot-seven-dreamers-bankruptcy)) | Economic, not technical | Low-cost arms (SO-101 used in LeHome); subscription and remote-ops models |
| **Hidden / multi-layer state after folding** | Layer order ambiguous in 26–85% of multi-fold states; real trackers re-identify only 35–44% of points hidden and moved (brief); SSFold multi-layer tasks 66.7–83.3% vs 100% single-layer (round 2) | **Fundamental** from a single top view | New measurements (touch at the grasp, extra views), reveal actions, priors (see brief) |

### Inferences
- The two fundamental bottlenecks are buried-cloth state and layer count beyond 2. **Every commercial and competition winner avoids them through task design:**
  - one item at a time, flat start, top-of-stack picking;
  - a custom gripper;
  - a human fallback.
- Every remaining bottleneck is engineering: grasp verification, retry, speed, data, benchmarks.
- For an SDK, the deployment value of buried-state estimation is therefore not proven by any commercial system. It is proven only by lab ladders (MEDOR, Cloth-Splatting, simulator-in-the-loop in round 2).

### Gaps
- No industry interview or workshop report with quantitative deployment-failure data was found this round.
- The PMC systematic review "Deep learning-based robotic cloth manipulation applications: systematic review, challenges and opportunities for physical AI" (PMC12921407) was blocked by a browser check. Its statistics were not extracted.
- Longhini's review gives no numbers on grasp success, layer separation or speed.

---

## Q5. Architectures that differ from perceive→estimate→plan→act

### Takeaway
Six non-standard patterns appear in working systems, each with at least one number:
1. **Confidence-gated reactive state machines with reveal actions** (rotate 30° and retry): the CoRL 2025 system; Doumanoglou's POMDP in round 2.
2. **Verify-after-act with touch.** Tactile grasp check is 98.8–99.7% accurate.
3. **End-to-end VLA with auxiliary value and state heads, plus outer improvement loops.** LeHome: π0.5 with heads for success, garment type and keypoint distances, used for best-of-N selection. pi0.6 RECAP lifts throughput from ≈7 to ≈54 per hour (round 2). TCAM uses causal trajectory analysis to drive data recollection.
4. **Environment and material shaping.** Sewbo stiffens fabric with PVA; FoldiMate has humans clip garments onto hooks; industrial separators deliver single pieces to folders.
5. **Human-in-the-loop / shared autonomy as the product.** Weave uses 5–10 s remote corrections; 1X Expert Mode.
6. **Task-specific hardware in place of state estimation.** TCAM's single-ply gripper and lower wrist cameras.

### Cited Findings
- **Reactive confidence gating plus tactile verify** — [arXiv 2509.03889](https://arxiv.org/html/2509.03889v1)
  - The only quantified ablation is affordance fine-tuning: 6/10 vs 3/10 folding. Gating itself is not ablated numerically.
- **VLA with explicit-state side channels:**
  - LeHome winner's auxiliary heads predict success probability, task completion, garment type and keypoint distances. These feed candidate selection; RECAP-style advantage conditioning steers the policy at inference — [2606.27163](https://huggingface.co/papers/2606.27163)
  - TCAM: a multi-view VLA plus a "Causal Action Model" outer loop — [2608.10718](https://arxiv.org/abs/2608.10718)
  - XR-2: 1,500 h of bimanual household demonstrations plus DAgger on-policy corrections; success "improves steadily" with data (abstract only, no laundry numbers) — [arXiv 2609.03591](https://arxiv.org/abs/2609.03591)
- **Environment shaping:**
  - Sewbo: PVA stiffening lets rigid-object robots (suction) handle fabric; the stiffener washes out in warm water; not usable on leather or waterproof fabric — [ASME](https://asme.org/Topics-Resources/Content/AI-and-Thermoplastics-Helps-Robot-Sew), [Wikipedia](https://en.wikipedia.org/wiki/Sewbo)
  - FoldiMate: the user clips each garment, removing singulation and perception — [Wikipedia](https://en.wikipedia.org/wiki/FoldiMate)
- **Human-robot split in industry:** THOR Towel delivers single towels and an operator feeds the folder; the vendor claims +50% productivity over fully manual feeding — [JENSEN](https://www.jensen-group.com/products/flatwork-finishing-technology/handling-and-sorting/thor-towel)
- **Shared autonomy (commercial):**
  - Weave remote specialists make 5–10 s corrections using head and wrist camera feeds — [eWeek](https://www.eweek.com/news/weave-8k-laundry-robot-needs-humans/)
  - 1X Expert Mode: a remote expert supervises at scheduled times — [Notebookcheck](https://notebookcheck.net/1x-neo-household-robot-set-to-launch-by-the-end-of-2026-but-with-a-controversial-catch.1295772.0.html)
- **Interactive perception / POMDP** (round 2 Q2): Doumanoglou recognition is 100% with active rotation vs ≈90% passive; Monsó pile separation is 70% (POMDP) vs 20% (MDP) under total occlusion.

### Inferences
- The patterns that reach deployment **replace estimation of hidden state with something else:**
  - reveal actions (rotate, fling);
  - local verification (touch at the grasp);
  - outer data loops (RECAP, DAgger, causal recollection);
  - shaping the input (clip, stiffen, singulate);
  - a human.
- For our SDK, the natural place for the 225-point EnKF state is a **side channel** next to such policies. Two uses:
  - It supplies the uncertainty that drives gating and reveal decisions, by triggering a reveal when hidden-particle spread exceeds a threshold. That mirrors the correspondence-confidence gate in 2509.03889.
  - It acts as an evaluation instrument for benchmarks.
- Its ensemble spread is the quantity those systems approximate with a single confidence scalar. Whether that improves task success is untested. It is the same open experiment as in round 2's Q3 inference.

### Gaps
- No paper ablates "VLA alone" against "VLA plus explicit 3-D garment state channel" on a real folding task.
- No published intervention rates for shared-autonomy laundry products.
- No quantified comparison of confidence gating on vs off.
