# Brief for every researcher: interdisciplinary technology discovery for a complete DOM system (3 Dec 2026)

## Project in one paragraph
D:\Perception builds a Deformable Object Manipulation (DOM) testing system / SDK, cloth and garments first. Today it
estimates the full 3-D state of a garment (225 tracked points) during folding, including parts hidden under folds,
with calibrated uncertainty: one RGB-D camera + point tracker (TAPNext++), hand/gripper positions given, a template
mesh, a 48-member ensemble Kalman filter with a learned motion model (ParticleFormer). Hardware available today: a
Windows laptop with an RTX 4050 (6 GB) and 15 GB RAM; NO robot and NO sensors in hand — any hardware proposal must
state cost and lead time. Real data: RGBench (two-arm robot, RealSense D455). Simulated data: VR-Folding.

## What the previous research established (research/MASTER_RESEARCH_REPORT.md, §0 and §16)
- The motion of cloth buried under folds is essentially unobservable from a camera: for 98% of hidden directions the
  visible cloth carries < 1% of a direct observation's information (replicated on 208 garments). No estimation
  algorithm can fix this; only new MEASUREMENTS, ACTIONS that reveal cloth, or better PRIORS can.
- Hidden error is random-type scatter (~14% of the distance the cloth was carried), not a correctable bias.
- Layer order is ambiguous from a top view in 26–85% of multi-fold states even with perfect tracking.
- Real cloth is stochastic (repeat-to-repeat spread up to 118 mm); no simulator has been validated on real stacked
  cloth; the benchmark's physics is unknown.
- Working folding robots avoid hidden state: they make the cloth visible first (fling, canonicalise, hang) and act on
  visible features with confidence gating; grasp failures dominate their failure counts; multi-layer grasps are a
  counted failure mode (~39% of categorised failures in one towel study).
- Real point trackers re-identify only 35–44% of cloth points that moved while hidden; tracker error is the largest
  single error source on realistic input.
- Touch counts layers at the gripper (up to ~98% in narrow tests) but cannot sense cloth away from the gripper.

## The mandate for this round
Discover technologies, methods, architectures and engineering principles from ANY field (not only cloth/robotics
papers: hardware, sensors, industrial systems, commercial products, open-source software, patents where relevant,
textile and garment industry, medicine, aerospace, biology, emerging tech) that could be borrowed, adapted or combined
into a complete, reliable, deployable DOM system — perception through grasping, planning, control, feedback, failure
recovery, learning, evaluation and real-time execution.

## Required format for every technology you report (one block each)
- **Name / source** (company, lab, product, paper, patent; with URL or id exactly as found).
- **Original problem and field.**
- **Underlying principle** (the physics / mathematics / mechanism that makes it work).
- **Maturity class:** (1) already used in DOM; (2) used in another robotics domain, transferable; (3) used in a
  different scientific/industrial domain; (4) recent, not yet widely adopted; (5) speculative.
- **DOM problem it could address** (be specific: e.g. "buried-layer position", "layer count at grasp",
  "re-identification after occlusion", "grasp a single ply", "detect a failed grasp", "material ID").
- **What would need to change to adapt it; extra components needed.**
- **Information it provides** (what quantity, what accuracy, through occlusion or not).
- **Published specifications** (resolution, rate, latency, power, size, cost, accuracy) — mark each number
  PUBLISHED (with source) / DERIVED (your calculation, show it) / ASSUMED.
- **Evidence the transfer could work** (positive AND negative evidence; prior attempts in DOM, if any).
- **Remaining limitations.**
- **Fit with our measured facts above** (does it attack the real bottleneck — e.g. unobservable buried motion —
  or something secondary?).

## Rules
- Current date 3 Dec 2026; include 2024–2026 developments. Open primary sources (product pages, datasheets, papers,
  repos); never invent specifications, prices or results; write "not found" rather than guess.
- Investigate negative evidence (products that failed, e.g. why a laundry-folding startup closed).
- Do not prefer AI/software by default; do not assume more sensors are better.
- Save your notes as Markdown in D:\Perception\research_notes\DOM interdisciplinary technology discovery\ (file
  name given in your task). Do not modify any other file.
