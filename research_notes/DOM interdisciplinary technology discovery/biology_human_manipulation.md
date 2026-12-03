# Biology and human manipulation of deformable objects: principles that could be built into a complete DOM system

Researcher notes, 3 Dec 2026. Scope: human cloth handling, haptics and touch, motor control, learning, non-human flexible manipulators, and human data collection for robot learning. Every fact carries a source URL. Each principle is written as a block adapted from the brief's format: mechanism in biology, computational/robotic translation, PUBLISHED facts, DOM component informed, robotics attempts so far, and fit with our measured bottleneck.

**Limits of this pass:**
- About 20 search and fetch calls were made.
- Several primary PDFs could not be read in full. A Flat'n'Fold fetch returned only a figure. The Borràs graph paper returned only its abstract.
- Some numbers come from abstracts or search snippets of primary papers. These are marked "(abstract/snippet)".
- Topics with no source found are listed under Gaps, not filled in.

---

## Q1. How do humans actually handle and fold cloth (motion capture, eye tracking, finding corners and edges, regrasping, shaking, industrial time-and-motion)?

### Takeaway
There is surprisingly little quantitative human-science literature on cloth folding:
- I found no eye-tracking study of laundry folding.
- I found no published laundry-industry time-and-motion data.

The usable human evidence comes from robotics groups that recorded people as a source of demonstrations: Flat'n'Fold, Verleysen et al., and the Borràs/Alenyà/Torras IRI group. Their main lesson is that people use many grasp types and rely heavily on contact with the table and the environment. Robot systems mostly use one pinch grasp.

### Cited findings

**Block 1.1: Human cloth-grasp diversity and environment contact (Borràs, Alenyà, Torras, IRI-CSIC)**
- *Mechanism in biology/humans.* People switch among several grasp types on cloth. The grasp types are classified by the geometry of the contact patch on the fabric (pinch, wide pinch, use of the table as a second finger, and so on).
- *Computational/robotic translation.*
  - A cloth-specific grasp taxonomy based on contact geometry — [Borràs et al., "A Grasping-centered Analysis for Cloth Manipulation", arXiv 1906.08202](https://arxiv.org/abs/1906.08202); companion paper [arXiv 2009.14681](https://arxiv.org/pdf/2009.14681v1.pdf).
  - A graph of states and transitions that encodes the alternative strategies for a task, learned from "an experiment with human subjects with video and motion data" (abstract) — [Borràs, Alenyà, Torras, "Encoding cloth manipulations using a graph of states and transitions", arXiv 2009.14681v2](https://arxiv.org/abs/2009.14681v2).
- *PUBLISHED facts.*
  - The authors find that most published robotic cloth manipulations rely on a single grasp type, and that some tasks need more grasp variety (abstract/snippet) — [arXiv 1906.08202](https://arxiv.org/abs/1906.08202).
  - In an XSens full-body motion-capture study, a subject wore different gripper types while folding a T-shirt in the air. When the gripper gave more support surface along the shoulders, the fold needed less acceleration (snippet) — [arXiv 1906.08202](https://arxiv.org/pdf/1906.08202).
- *DOM component informed.* Grasp primitive library; grasp-point selection; planner state graph.
- *Robotics attempts.* The taxonomy and graph are proposals. I found no closed-loop robot success rates attributable to them in this pass.
- *Fit with our bottleneck.* Indirect. A wider support surface (line contact rather than point pinch) reduces uncontrolled sag of the carried cloth. Sag drives the "in-plane drift of carried buried cloth" that our earlier research identified as the wrong-layer error.

**Block 1.2: Human folding datasets (Flat'n'Fold; Verleysen et al. video dataset)**
- *Mechanism.* People flatten a crumpled garment first, then fold it, using many strategies and variants within one folding method.
- *Translation.* Human demonstrations are recorded as RGB-D video with annotated grasp points, used for imitation learning and as a benchmark.
- *PUBLISHED facts.*
  - Flat'n'Fold has 20 human participants and 1,212 human flattening and folding sequences. Its annotations include grasping points and timing (snippet). I could not read the per-garment timing figures — [Flat'n'Fold, arXiv 2409.18297](https://arxiv.org/pdf/2409.18297).
  - Verleysen et al. recorded people at a public library folding a basket of textiles: 6.5 hours of demonstrations. Trousers were excluded "as they are hard to flatten from a sitting position" (snippet) — [imec publication](https://imec-publications.be/bitstreams/e2652228-593b-4169-abf9-81e10e6aa9a0/download).
  - Hand-tracking pipelines detect a grasp when the thumb and index tips come within a distance threshold. Pick and place locations are the mean fingertip positions at grasp and release — [Lee et al., arXiv 2211.02832](https://arxiv.org/pdf/2211.02832). A monocular camera with YOLOv10 finger tracking infers grasp/release events without markers or motion capture — [SSFold, arXiv 2411.02608](https://arxiv.org/html/2411.02608).
  - The ICRA 2024 Cloth Competition includes a "grasp imitation" category that trains networks to copy grasp locations chosen by human annotators — [arXiv 2508.16749](https://arxiv.org/pdf/2508.16749).
- *DOM component informed.* Data acquisition, evaluation baselines (human time and strategy as a reference), grasp-point priors.
- *Fit.* Human data is mostly flatten-then-fold. People expose the cloth before folding, which matches the brief's finding that working robots "make the cloth visible first".

**Block 1.3: Finding corners and edges by sliding along them (visuotactile edge tracing)**
- *Mechanism (human).* I found no study that quantifies how people find corners. The candidate mechanism is grasping an edge and sliding the fingers along it to the corner, using touch to stay on the edge. The robotics paper below is built on this idea.
- *Translation.* A visuotactile edge-grasp affordance network, followed by real-time tactile pose estimation and control to slide along the edge to an adjacent corner — [Sunil, Wang, She, Adelson, Rodriguez, "Visuotactile Affordances for Cloth Manipulation with Local Control", CoRL 2022, arXiv 2212.05108](https://arxiv.org/abs/2212.05108).
- *PUBLISHED facts.*
  - Edge-grasp success is about 90% (abstract) — [arXiv 2212.05108](https://arxiv.org/abs/2212.05108).
  - I found no numeric success rate for the sliding step.
  - A 2026 follow-up, ViTac-Tracing (visual-tactile imitation for tracing 1-D and 2-D deformables), reports 80% success on seen objects and 65% on unseen objects (snippet) — [arXiv 2603.10609](https://arxiv.org/pdf/2603.10609).
- *DOM component informed.* Corner finding without full-state estimation; re-identification of edges after occlusion.
- *Robotics attempts.* Yes, see the facts above. The approach has been tried and partly works.
- *Fit.* Strong. Touch localises the cloth along the gripper's own path, which sidesteps the camera's inability to see buried cloth for the region that is being touched. It still does not inform cloth far from the gripper, consistent with the brief.

### Inferences
- The human pattern is: expose (flatten) → use contact with the environment and wide grasps → fold. A DOM system copying the principle would make "regain observability" an explicit action before folding, not a pre-processing accident.
- Human strategy variety, such as the table as a second finger or sliding along edges, is under-used in robots. The cited taxonomy paper says this directly.

### Gaps
- **Eye tracking during cloth folding:** none found. A dedicated search returned only motion and hand-tracking work.
- **How often humans regrasp or shake per garment:** not found as a published statistic. Flat'n'Fold may hold the data, but its text was not readable via fetch.
- **Laundry-industry time-and-motion studies** (folding cycle times per garment from industrial engineering): not found in this pass.

---

## Q2. Haptic exploration, tactile fabric perception, slip detection, and visuo-haptic integration

### Takeaway
Human touch is organised as purpose-specific exploratory movements:
- The movement chosen matches the property sought (Lederman & Klatzky).
- Slip triggers an automatic grip correction in about 74 ms (Johansson & Westling).
- Vision and touch are combined with weights inversely proportional to their variances (Ernst & Banks).

All three translate directly into robot components. Slip detection and inverse-variance fusion are mature in robotics. Exploratory-procedure selection for cloth is mostly untried.

### Cited findings

**Block 2.1: Exploratory procedures (EPs) (Lederman & Klatzky 1987)**
- *Mechanism in biology.* Hand movements during haptic exploration fall reliably into stereotyped "exploratory procedures", each tied to the property being sought:
  - lateral motion for texture;
  - contour following for shape;
  - pressure for hardness;
  - enclosure;
  - unsupported holding for weight;
  - static contact for temperature.

  The frequency of each EP tracks the object knowledge the task requires — [Lederman & Klatzky, "Hand Movements: A Window into Haptic Object Recognition", Cognitive Psychology 19:342–368 (1987), PDF](https://web.eecs.umich.edu/~stellayu/teach/2023action/papers/1987klatzkyHandMovements.pdf). Lateral motion for texture and contour following for shape are restated in [PMC review](https://pmc.ncbi.nlm.nih.gov/articles/pmid/25101014).
- *Staging.* Exploration is staged: an initial grasp-and-lift gives coarse information, and specific EPs follow — [Klatzky & Lederman 1992, Perception & Psychophysics 52(6):661–670](https://link.springer.com/article/10.3758/BF03211702).
- *Conflict.* Secondary sources disagree on the number of EPs:
  - "eight" — [PMC3166994](https://pmc.ncbi.nlm.nih.gov/articles/PMC3166994);
  - "six" in textbook material — [OUP Wolfe](https://learninglink.oup.com/public/files/cdn/wolfe4e/wa13.06.html) and [arXiv 2203.11544](https://arxiv.org/pdf/2203.11544).

  I did not resolve this from the primary PDF.
- *Computational/robotic translation.* An action library indexed by the property to be estimated, for example:
  - "pinch-and-rub" (lateral motion) → material and texture ID;
  - "squeeze" (pressure) → thickness and layer count;
  - "lift and hold" → mass and drape;
  - "trace edge" (contour following) → edge and corner location.

  This is active perception: choose the EP that minimises uncertainty about the quantity that currently matters. Robotics use of EPs is reviewed in [Visuo-Haptic Object Perception for Robots: An Overview, arXiv 2203.11544](https://arxiv.org/pdf/2203.11544).
- *DOM component informed.* Active perception / information-gathering actions; material identification; layer counting.
- *Robotics attempts in DOM.*
  - Edge tracing (Block 1.3).
  - Tactile layer counting (Block 2.4).
  - I found no DOM system that selects among multiple EPs by expected information gain.
- *Fit.* High. The brief's conclusion is that "only new MEASUREMENTS, ACTIONS that reveal cloth, or better PRIORS" can help. EPs are exactly purpose-chosen measurement actions.

**Block 2.2: Grip-force control and slip reflex (Johansson & Westling)**
- *Mechanism in biology.*
  - Grip force is scaled to the friction at the fingertips.
  - When slip starts, the grip-to-load force ratio is changed automatically after 74 ± 9 ms. This is about half the minimum latency of intended grip changes triggered by finger stimulation (abstract) — [Johansson & Westling, Exp Brain Res, doi 10.1007/BF00236210](https://link.springer.com/doi/10.1007/BF00236210).
  - FA I afferents respond vigorously in the early phase of lifts — [Westling & Johansson 1987, doi 10.1007/BF00236209](https://link.springer.com/doi/10.1007/BF00236209).
  - All tactile afferents respond to slip. FA-I afferents most faithfully track the compressive strain that accompanies slip, and their responses signal a local loss of grip — [PMC8169108](https://pmc.ncbi.nlm.nih.gov/articles/PMC8169108).
  - Under restraint (external load), FA I units tracked the rate of load-force change. Slowly adapting units responded before the grip response, so they may trigger it — [doi 10.1007/BF00242913](https://doi.org/10.1007/BF00242913).
  - Hand-muscle EMG to tangential loads shows a long-latency response of about 60 ms. Some subjects also show a weaker response at about 35 ms — [Exp Brain Res, s00221-003-1421-9](https://link.springer.com/article/10.1007/s00221-003-1421-9).
  - Older adults' grip adjustments to new surfaces are delayed by about 100 ms, partly linked to FA I afferent loss — [PMC6782297](https://pmc.ncbi.nlm.nih.gov/articles/PMC6782297).
- *Computational/robotic translation.* An incipient-slip detector feeding a fast grip loop, with a reflex layer separate from the deliberative planner.
  - Vision-based tactile sensors (GelSight/GelSlim) detect incipient slip from the marker-displacement (shear) field. Slip occurs first at the periphery of the contact.
  - GelSlim incipient-slip prediction was used to adjust grip force in a closed-loop bottle-cap screwing task — [Dong et al., "Maintaining Grasps within Slipping Bound by Monitoring Incipient Slip", arXiv 1810.13381](https://arxiv.org/pdf/1810.13381). See also [GelSight ICRA15](https://people.csail.mit.edu/yuan_wz/GelSight1/ICRA15_2740_FI.pdf) and [entropy-based slip detection, arXiv 2303.00935](https://arxiv.org/pdf/2303.00935).
  - Reported sensing rates: one study at 83 Hz, later improved to 1.9 kHz with slip-feedback grip control; another at about 1 kHz on a PR2 (snippet; the attribution of each number to its paper was not verified). These are sensing rates, not end-to-end reflex latencies.
- *DOM component informed.* "Detect a failed grasp" and "grasp-slip recovery". The brief notes that grasp failures dominate robot failure counts.
- *Robotics attempts.* Mature for rigid objects. For cloth, slip of a thin ply through a parallel gripper is the relevant case. I found no cloth-specific slip-reflex result in this pass.
- *Fit.* Secondary to the buried-state bottleneck, but it attacks the largest failure class of working robots (grasp failures). It also matters for the estimator: a cloth patch that slips out of the gripper violates the filter's "gripper-attached" constraint without warning.

**Block 2.3: Statistically optimal visuo-haptic cue combination (Ernst & Banks 2002)**
- *Mechanism in biology.*
  - People combine visual and haptic estimates of size in a way well predicted by a maximum-likelihood (inverse-variance-weighted) integrator.
  - The combined estimate has lower variance than either cue alone.
  - Vision dominates when its variance is lower than the haptic variance.

  Source: [Ernst & Banks, "Humans integrate visual and haptic information in a statistically optimal fashion", Nature 415:429–433 (2002), doi 10.1038/415429a; PDF](https://www.cns.nyu.edu/~david/courses/perceptionGrad/Readings/ErnstBanks-Nature2002.pdf).
- With real objects, observers shift weight toward touch as vision becomes less reliable (follow-up study snippet) — [Exp Brain Res 10.1007/s00221-006-0814-y](https://link.springer.com/content/pdf/10.1007%2Fs00221-006-0814-y.pdf).
- *Computational translation.* This is exactly the Kalman/ensemble-Kalman measurement update, with each sensor contributing according to its calibrated noise. For a weighted average of two cues: w_v = σ_h² / (σ_v² + σ_h²) and σ² = σ_v² σ_h² / (σ_v² + σ_h²). These are the standard MLE formulas the paper tests.
- *DOM component informed.* Sensor fusion in the state estimator.
- *Robotics attempts.* Our project already does this: the EnKF fuses tracker observations with the motion prior. The biological lesson adds no new algorithm. Its value is a requirement: per-cue noise must be calibrated and condition-dependent. The paper's subjects reweighted when visual noise was manipulated.
- *Fit.* The estimator is already optimal given its inputs. The brief shows that the bottleneck is lack of information, not fusion. Low marginal value except as a check on calibration.

**Block 2.4: Tactile layer counting (robot counterpart of the human pinch-and-rub)**
- *Mechanism.* People rub two layers of fabric between finger and thumb to tell one ply from two. I found no human psychophysics study of this specifically.
- *Translation.*
  - A ReSkin magnetic tactile sensor on a Franka fingertip, plus a classifier of how many layers are held, used to grasp exactly one or two layers.
  - Evaluated over 180 physical trials. It beat no-touch baselines and generalised better to unseen cloth than image classifiers (abstract) — [Tirumala et al., "Learning to Singulate Layers of Cloth using Tactile Feedback", IROS 2022, arXiv 2207.11196](https://arxiv.org/abs/2207.11196v1); [CMU news](https://www.cs.cmu.edu/news/2022/robots-folding-laundry).
  - ReSkin is a low-cost, replaceable elastomer with magnetic particles that gives 3-axis signals — [Meta AI blog](https://ai.meta.com/blog/reskin-a-versatile-replaceable-low-cost-skin-for-ai-research-on-tactile-perception/).
- *DOM component informed.* "Layer count at grasp", "grasp a single ply". The brief cites up to about 98% in narrow tests; the per-layer accuracy was not re-verified here.
- *Fit.* Real but local: it resolves layer ambiguity only at the gripper.

**Block 2.5: Fabric hand evaluation (Kawabata / KES-F) — the textile industry's model of "how cloth feels"**
- *Mechanism.*
  - Expert human judges' "hand" ratings were standardised in Japan from 1972 under Kawabata.
  - Hand is decomposed into primary hands:
    - KOSHI (stiffness);
    - NUMERI (smoothness);
    - FUKURAMI (fullness/softness), the term most tied to softness, in compression;
    - SHARI (crispness), which replaces NUMERI for summer fabrics.
  - These are predicted from low-stress mechanical tests: tensile, bending, shear, compression, and surface roughness and friction. The first translation formulas appeared in 1975 — [NCSU TPACC, Kawabata Evaluation System](https://textiles.ncsu.edu/tpacc/comfort-performance/kawabata-evaluation-system); [Taylor & Francis overview](https://taylorandfrancis.com/knowledge/Engineering_and_technology/Materials_science/Kawabata_Evaluation_System).
  - Subjective softness of crepe fabrics related closely to bending rigidity B and thickness T0 (snippet) — [J-STAGE, Sen'i Kikai Gakkaishi](https://www.jstage.jst.go.jp/article/transjtmsj1972/39/3/39_3_T33/_article).
- *Computational translation.* Material ID through a small set of mechanically grounded parameters: bending rigidity, shear, compression, friction. These map onto simulator parameters (bending stiffness, shear stiffness, friction). This is a "better PRIORS" route: a short pinch, squeeze or drape probe estimates per-garment parameters before folding.
- *DOM component informed.* Material identification; simulator and dynamics-model conditioning.
- *Robotics attempts.* I found no DOM robot result that uses KES-style parameters as conditioning in this pass.
- *Fit.* Moderate. Our learned dynamics have random scatter of about 14% of the carry distance and real repeat-to-repeat spread up to 118 mm (brief). Per-garment parameters could narrow the motion prior. Whether they reduce scatter that is intrinsically stochastic is unproven.

### Inferences
- The strongest transferable idea is *purposeful, property-specific probing* (EPs), combined with an estimator that already knows each probe's noise (Ernst & Banks / Kalman).
- In biology, slip handling sits in a fast reflex loop of about 60–75 ms, below conscious control. A robot architecture should likewise keep grasp-security monitoring out of the slow planning loop.

### Gaps
- No human psychophysics found for counting fabric layers by touch, or for the accuracy of rubbing a corner to find it.
- No published end-to-end latency for a GelSight slip-to-grip loop; only sensor sampling rates.
- The exact KES softness equation coefficients were not retrieved.

---

## Q3. Motor control principles: forward models and efference copy, optimal feedback control, synergies, impedance, predictive vs reactive control

### Takeaway
The brain predicts the sensory consequences of its own actions and acts on the mismatch (forward models), and corrects only deviations that matter to the goal (optimal feedback control). For a DOM system these become:
- **Predict what the camera and tactile sensors should see after each action, and flag surprise.** This is the most transferable principle.
- **Spend corrective effort only on task-relevant state dimensions.** Biology does not try to know everything precisely, and this matches our unobservability finding.

### Cited findings

**Block 3.1: Predictive grip-force control via internal models (Flanagan & Wing 1997)**
- *Mechanism.* During self-generated arm movements with a held object, grip force rises and falls in parallel with load force, across very different load profiles. The grip change anticipates the load instead of reacting to it. This is attributed to an internal model of the arm and the external load — [Flanagan & Wing, "The Role of Internal Models in Motion Planning and Control", J Neurosci 17(4):1519–1528 (1997)](https://www.jneurosci.org/lookup/ijlink/YTozOntzOjQ6InBhdGgiO3M6MTQ6Ii9sb29rdXAvaWpsaW5rIjtzOjU6InF1ZXJ5IjthOjQ6e3M6ODoibGlua1R5cGUiO3M6NDoiQUJTVCI7czoxMToiam91cm5hbENvZGUiO3M6Njoiam5ldXJvIjtzOjU6InJlc2lkIjtzOjk6IjE3LzQvMTUxOSI7czo0OiJhdG9tIjtzOjIyOiIvam5ldXJvLzM1LzMvMTEwNi5hdG9tIjt9czo4OiJmcmFnbWVudCI7czowOiIiO30=); also cited in [Flanagan, King, Wolpert, Johansson 2001](https://wolpertlab.neuroscience.columbia.edu/sites/default/files/content/papers/FlaKinWol01.pdf).
- *Contrast with reactive control.* The reactive slip correction takes about 74 ms (Block 2.2). Predictive coupling removes that delay for self-caused loads.
- *Translation.* Feed-forward grip and impedance scheduling from the planned trajectory and a predicted cloth load. For example, increase grip force before a fling or fast lift, when the cloth's inertial and drag loads peak.
- *DOM component informed.* Grasp control during dynamic actions (fling, shake); avoiding slip-outs.
- *Fit.* Secondary; reduces grasp failures.

**Block 3.2: Forward model plus efference copy as a surprise detector (Blakemore, Wolpert, Frith 1998)**
- *Mechanism.*
  - A forward model uses a copy of the motor command to predict the sensory result. Predicted self-generated sensation is attenuated, which is why self-tickle feels weaker.
  - The mismatch (prediction error) is the signal that something unexpected happened.
  - fMRI implicates the cerebellum — [Blakemore, Wolpert & Frith, "Central cancellation of self-produced tickle sensation", Nat Neurosci 1:635–640 (1998)](https://link.springer.com/article/10.1038/2870); [PDF](https://web.math.princeton.edu/~sswang/autism/blakemore_frith98_NN.pdf); [Blakemore, Frith, Wolpert 1999](https://wolpertlab.neuroscience.columbia.edu/sites/default/files/content/papers/BlaWolFri99.pdf).
- *Computational translation.* After every action, compare the predicted observation (from the learned dynamics model plus renderer) with the actual observation and tactile readings. Use the innovation, normalised by predicted covariance (Mahalanobis / NIS test), as a failure and surprise detector. Triggers include:
  - cloth left the gripper;
  - a fold slipped;
  - two plies were grasped.

  Our EnKF already computes the innovations. The biological principle says to use them as the *primary failure-detection signal* that triggers recovery, not only for the state update.
- *DOM component informed.* Failure detection; recovery triggering; confidence gating.
- *Robotics attempts in DOM.* I found no DOM paper in this pass that explicitly uses filter innovation as a grasp-failure detector. This is a gap in the search, not proof of absence.
- *Fit.* Medium-high. It cannot recover the unobservable buried state. It can detect when the *visible consequence* of the buried motion disagrees with the prediction, the moment to act (regrasp, re-flatten).

**Block 3.3: Optimal feedback control and the minimal intervention principle (Todorov & Jordan 2002)**
- *Mechanism.*
  - Coordination is modelled as stochastic optimal feedback control.
  - Deviations from the average trajectory are corrected only when they interfere with the task goal, so variability builds up in task-irrelevant (redundant) dimensions.
  - The theory explains task-constrained variability, goal-directed corrections, motor synergies, and discrete coordination modes.
  - Signal-dependent motor noise is central.

  Sources: [Todorov & Jordan, "Optimal feedback control as a theory of motor coordination", Nat Neurosci 5:1226 (2002), PubMed 12404008](https://pubmed.ncbi.nlm.nih.gov/12404008/); [NIPS 2002 "A Minimal Intervention Principle for Coordinated Movement"](https://proceedings.nips.cc/paper_files/paper/2002/file/8c5f6ecd29a0eb234459190ca51c16dd-Paper.pdf); [Liu & Todorov 2007](https://www.cs.washington.edu/homes/todorov/courses/amath533/LiuTodorov07.pdf).
- *Computational translation.*
  - Define the cost only on task-relevant cloth quantities: fold-line position, visible-corner alignment, final silhouette.
  - Let uncertainty in task-irrelevant buried directions stay large.
  - In practice: run LQG / MPC on a reduced task space; set estimation accuracy targets per state dimension by task relevance.
- *DOM component informed.* Planning and control objective; evaluation metric design (what error actually matters).
- *Robotics attempts.* OFC/LQG and iLQR are standard in robotics; Todorov's later MuJoCo and iLQG work comes from this line. In DOM, MPC with learned dynamics is common, but I found no paper that frames cloth control explicitly as minimal intervention on buried state.
- *Fit.* High conceptual fit. Our Gramian result says 98% of hidden directions are nearly unobservable. OFC says a controller need not observe directions that do not affect the goal. The practical question is how many of the unobservable directions are task-relevant for the fold outcome. That can be tested with our own data.

**Block 3.4: Synergies and impedance modulation**
- *Mechanism.* OFC explains synergies as a by-product of minimal intervention (Todorov & Jordan, above). Impedance (stiffness) modulation is a known human strategy for unpredictable loads. I did not retrieve a primary source on impedance in this pass.
- *Translation.*
  - Low-dimensional action spaces: bimanual "fold" primitives parametrised by a few numbers.
  - Compliant (impedance-controlled) grippers or arms for contact with table and cloth.
- *Fit.* Secondary.

### Inferences
- In biology, three loops run at different speeds:
  - a predictive loop (forward model, no delay);
  - a reflex loop (~35–75 ms);
  - a deliberate loop (~150 ms or more for voluntary responses to cutaneous cues: DERIVED as "about twice" 74 ms, from Johansson & Westling's statement that the slip response is about half the minimum voluntary latency).

  A DOM controller can mirror this: feed-forward grip schedule, tactile reflex, then a vision-plus-filter planner.
- "Surprise" (innovation) is the biological trigger for corrective action. It is cheap to compute in our existing EnKF.

### Gaps
- No primary impedance-modulation source retrieved (e.g. Burdet et al. 2001). Not cited.
- No DOM paper found that uses forward-model innovation as the failure detector.

---

## Q4. Learning: human manual skill acquisition, learning new garments, transfer, infant exploration

### Takeaway
Very little direct evidence exists on how fast people learn to handle a *new garment*. Infant studies show that exploration behaviour is matched to object properties and develops with motor capability. Bird nest-building shows learning of material stiffness from building experience. Both support "probe, then adapt the material model" over a fixed model.

### Cited findings

**Block 4.1: Infant exploration matched to properties**
- Infants vary the distribution of investigative and manipulative behaviours according to the object being explored. Younger infants who cannot yet perform the needed manual actions show degraded perception of material properties (snippets via reviews) — [PMC2805173](https://pmc.ncbi.nlm.nih.gov/articles/PMC2805173); [PMC3166994](https://pmc.ncbi.nlm.nih.gov/articles/PMC3166994).
- Bushnell & Boudreau (1991, 1993, 1998) proposed, without testing, a developmental timetable for when Lederman & Klatzky EPs become available. It depends on independent control of the two hands — [PMC4083016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4083016).
- Infants 4–6 months old manually explore soft vs hard objects differently (title) — [PubMed 20628962](https://pubmed.ncbi.nlm.nih.gov/20628962/).
- *Translation.* Curiosity-driven or uncertainty-driven exploration before a task. Perception quality is limited by action repertoire, so a robot with only pick-and-place cannot sense properties that need squeeze or rub.
- *DOM component informed.* Action repertoire design; material ID.

**Block 4.2: Learning material properties by building (zebra finches)**
- After building a complete nest, zebra finches increased their preference for stiff string. Fewer pieces of stiff string were needed for a roofed nest. Preference was shaped by experience, not fixed — [Bailey, Morgan, Bertin, Meddle, Healy, "Physical cognition: birds learn the structural efficacy of nest material", Proc R Soc B 2014, PMC4043081](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4043081/).
- Stiff vs flexible material affects breeding outcomes, a construction-effort trade-off — [Breen, Healy, Guillette 2021](https://research-portal.st-andrews.ac.uk/en/publications/reproductive-consequences-of-material-use-in-avian-nest-construct/).
- *Translation.* Online adaptation of a material model from task outcomes: after each fold, update per-garment dynamics parameters from observed outcome error.
- *Fit.* Aligned with "better PRIORS".

### Inferences
- Both infants and birds learn material properties *through* manipulation outcomes. This argues for online per-garment adaptation, for example using EnKF parameter augmentation to estimate stiffness and friction alongside state.

### Gaps
- **Time for adults to learn a new garment type, or transfer between garments:** no source found.
- **Industrial operator learning curves for folding or ironing:** not found.
- Power-law-of-practice data for manual textile tasks: not found.

---

## Q5. Other biological systems handling flexible material: distributed and morphological computation

### Takeaway
The octopus is the best-documented case of distributed control of a flexible manipulator. The brain picks the movement type and a few parameters. Local arm circuitry generates the detailed motion. Elephant trunks show that skin morphology (wrinkles and folds) is part of grasping. For DOM the transferable idea is hierarchical, parameterised primitives with local feedback. Morphology (gripper surface) is part of the solution.

### Cited findings

**Block 5.1: Octopus arm (Hochner lab)**
- *Mechanism.*
  - About 350 million neurons sit in the arms' peripheral nervous system, distributed among the eight arms (snippet via [Frontiers in Robotics and AI 2022 review](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2022.862391/pdf)).
  - *Fetching:* two waves of muscle activation, one from the base and one from the object's grasp point, meet to form a "pseudo-elbow" at a position set by where the object is held. This is Sumbre et al. 2006 as cited by secondary sources; I did not read the primary text.
  - *Reaching:* the motor program is embedded in the arm's peripheral neuromuscular system. The brain sets parameters such as extension speed and base angle.
  - Lesion studies indicate that higher brain areas are needed for goal-directed movement planning and execution.

  Sources: [PMC9339708](https://pmc.ncbi.nlm.nih.gov/articles/PMC9339708); [Frontiers Physiology 2017](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2017.00164/pdf); ["Octopuses Use a Human-like Strategy to Control Precise Point-to-Point Arm Movements"](https://cris.huji.ac.il/en/publications/octopuses-use-a-human-like-strategy-to-control-precise-point-to-p/).
- *Translation.* A high-level planner chooses a primitive and a few parameters. A local low-level controller with local sensing (wrist force/torque, fingertip touch) shapes the execution. Distributing the computation reduces the dimensionality the planner must handle.
- *DOM component informed.* Controller architecture (hierarchy); action parameterisation.
- *Robotics attempts.* Octopus-inspired soft arms exist (the 2022 review above). I found no cloth-manipulation system derived from them in this pass.
- *Fit.* Architectural; does not touch the buried-state bottleneck.

**Block 5.2: Elephant trunk skin morphology**
- Dorsal trunk skin is folded and 15% more pliable than the wrinkled ventral skin. The folds stretch to allow downward wrapping, the most common gripping style — [Schulz et al., "Skin wrinkles and folds enable asymmetric stretch in the elephant trunk", PNAS 2022](https://ui.adsabs.harvard.edu/abs/2022PNAS..11922563S); [PMC9351381](https://pmc.ncbi.nlm.nih.gov/articles/PMC9351381).
- A zoo elephant lifted 20–60 kg barbells with the trunk alone. Wrinkles affect the wrapping surface area. The authors suggest wrinkled skins for soft grippers — [Hu lab, Georgia Tech](https://hu.gatech.edu/wp-content/uploads/2023/11/Hu23-elephant-grip.pdf).
- *Translation.* Gripper surface texture and compliance as passive, morphological computation, for example ridged or textured finger pads that pinch a single ply or hold fabric without high force.
- *DOM component informed.* Gripper and end-effector design; single-ply grasping.
- *Fit.* Secondary (grasp reliability).

### Inferences
- Biology splits labour: the central system chooses *what* to do with few parameters, and the periphery handles *how* with local feedback. For DOM, the camera-and-filter level should pick primitives. Tactile and force feedback at the gripper should handle local details such as edge following and slip.

### Gaps
- **Spider silk handling** (e.g. how spiders manipulate silk threads with leg setae and claws): not searched successfully; no sources.
- **Insect manipulation of soft material** (e.g. caterpillar silk, ant leaf-handling, weaver ants): no sources found in this pass.
- **Weaver-bird knotting and weaving:** not found.
- The primary Sumbre et al. 2006 paper (Nature/Neuron) was not read.

---

## Q6. Teleoperation and human data collection for robot learning

### Takeaway
Human-data hardware has become cheap and portable:
- UMI: a hand-held GoPro gripper, no robot needed.
- HOMIE: an exoskeleton cockpit, about $500 as stated by its authors.
- ALOHA: under $20k.
- DexCap: mocap glove and SLAM cameras.
- Vision Pro teleop: Open-TeleVision, Bunny-VisionPro.

These systems speed up data collection by roughly 2–3× over conventional teleop, per their authors. None of them measures buried cloth state. They supply action priors (how humans would move), not new observations of hidden layers.

### Cited findings

**Block 6.1: UMI (Universal Manipulation Interface, Stanford/Columbia, RSS 2024)**
- *Hardware.*
  - A trigger-activated, 3D-printed parallel-jaw gripper with soft fingers.
  - A GoPro is the only sensor, with a 155° fisheye lens.
  - The GoPro IMU is used for fast motion at absolute scale.
  - Close-to-zero setup time; open-source.
- *Results.*
  - About 70% success for out-of-distribution tests (snippet).
  - On cup arrangement, over 3× faster than teleoperation, reaching 48% of human-hand speed.

  Sources: [arXiv 2402.10329](https://arxiv.org/pdf/2402.10329); [project page](https://umi-gripper.github.io); [repo](https://github.com/real-stanford/universal_manipulation_interface).
- *Follow-ups.*
  - ActiveUMI reports 70% average in-distribution success, retaining 56% on novel objects and scenes — [arXiv 2510.01607](https://arxiv.org/html/2510.01607v1).
  - Fast-UMI adds a RealSense T265 for pose tracking — [arXiv 2409.19499](https://arxiv.org/pdf/2409.19499v1).
- *Cost.* Not found as a single published figure in this pass. The BOM is in the repo.

**Block 6.2: ALOHA / ACT**
- The whole teleop system costs under $20k. ACT learns 6 fine real-world tasks with 80–90% success from about 10 minutes of demonstrations — [Zhao et al., arXiv 2304.13705](https://arxiv.org/pdf/2304.13705.pdf).
- ALOHA 2 is used in ALOHA Unleashed with non-researcher operators — [arXiv 2410.13126](https://arxiv.org/html/2410.13126v1).
- ALOHA- and GELLO-style puppeteering needs the real robot during collection (snippet).

**Block 6.3: HOMIE (RSS 2025)**
- Isomorphic exoskeleton arms (no inverse kinematics), 15-DoF motion-sensing gloves, and a foot pedal for humanoid loco-manipulation.
- The authors state it is about 2× faster for some tasks and costs $500; open-source — [arXiv 2502.13013](https://arxiv.org/abs/2502.13013); [project](https://homietele.github.io); [RSS](https://roboticsproceedings.org/rss21/p070.html).

**Block 6.4: Apple Vision Pro teleop and mocap gloves**
- Open-TeleVision (Unitree H1, Fourier GR-1): streaming stereoscopic video improves success rate. Exact numbers not retrieved — [arXiv 2407.01512](https://arxiv.org/html/2407.01512v2).
- Bunny-VisionPro: 11% higher success and 45% shorter task time than prior systems on the Telekinesis benchmark (abstract) — [arXiv 2407.03162](https://arxiv.org/html/2407.03162v1).
- DexCap: glove finger tracking plus SLAM wrist tracking at 60 Hz with a chest RGB-D camera. The authors claim about 3× the throughput of teleoperation — [arXiv 2403.07788](https://arxiv.org/html/2403.07788v2); [dex-cap.github.io](https://dex-cap.github.io).
- A vendor page (Manus, about NVIDIA EgoScale) claims up to 88% one-shot shirt-folding success. This is a secondary vendor source with an unclear data source, so treat it as unverified — [Manus](https://www.manus-meta.com/use-cases/nvidia-egoscale-scaling-dexterous-robot-manipulation-with-manus-gloves).

- *DOM component informed.* Data acquisition; imitation-learning policy; human strategy priors.
- *Fit with our constraints.*
  - The project has no robot. UMI-style hand-held grippers or DexCap-style gloves are the only routes to *real* manipulation data without one.
  - None of them measures hidden cloth. A tactile-fingered UMI would add layer and slip signals at the grasp.

### Inferences
- The most economical human-data option compatible with "no robot" is a UMI-type hand-held gripper (3D-printed, GoPro), possibly with a tactile finger (ReSkin-type). An exact cost was not found, so this is ASSUMED to be low-hundreds of dollars and must be checked against the UMI BOM.
- Human demonstrations encode the flatten-first strategy, edge sliding and table contact. Those are the parts of human skill that work around unobservability.

### Gaps
- No published DOM-specific comparison across UMI, ALOHA, gloves and Vision Pro for cloth folding.
- Open-TeleVision's numeric success rates were not retrieved.
- The UMI hardware cost figure was not retrieved.

---

## Cross-cutting summary for the report writer (principle → DOM component → tried in robotics? → attacks the buried-state bottleneck?)

| Principle (biology) | DOM component | Tried in robotics / result | Attacks unobservable buried motion? |
|---|---|---|---|
| Exploratory procedures (Lederman & Klatzky) | Active perception actions | Edge tracing: 90% edge grasp (Sunil 2022); layer singulation, 180 trials (Tirumala 2022); multi-EP selection for cloth: not found | Partly: measures cloth at the gripper only |
| Expose before acting (human flatten-then-fold) | Planner | Standard in working folding robots (brief) | Yes, by making the state visible |
| Slip reflex ~74 ms (Johansson & Westling) | Grasp-failure detection | GelSlim incipient slip with closed-loop grip (rigid objects) | No, but targets the dominant failure class |
| Predictive grip via internal model (Flanagan & Wing) | Feed-forward grip during fling | Not found for cloth | No |
| Forward model / efference copy surprise (Blakemore, Wolpert, Frith) | Failure and surprise detector from EnKF innovation | Not found in DOM | Indirectly: detects when the hidden error shows visible consequences |
| Optimal cue combination (Ernst & Banks) | Sensor fusion | Already in our EnKF | No (estimator already optimal) |
| Minimal intervention / OFC (Todorov & Jordan) | Task-relevant cost and accuracy targets | Not framed this way in DOM (not found) | Yes conceptually: only task-relevant hidden directions need resolving |
| Material learning by experience (finches) / KES hand | Per-garment priors | Not found as KES-conditioned DOM | Yes, via better priors (unproven) |
| Octopus distributed control | Hierarchical primitives + local feedback | Soft-arm research; not cloth | No |
| Elephant skin morphology | Gripper surface design | Proposed for soft grippers | No |
| Cheap human-data rigs (UMI, HOMIE, DexCap, AVP) | Data acquisition | UMI ~70% OOD; ACT 80–90% from ~10 min of demos | No (action priors only) |
