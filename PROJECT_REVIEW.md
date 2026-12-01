# Project review: everything so far, and the problems we face

Written 1 Dec 2026, to step back and think. Sources: `PLAN.md` (Phases 0–4), `PHASE4_PLAN.md`, `PHASE5_PLAN.md`,
`IMPLEMENTATION_PLAN.md`, `RESEARCH_BACKLOG.md`, `reports/`, and the stored result files. Every number below is
measured and traceable to those files. Nothing here is a plan; the phase roadmap is on hold.

---

## 1. What we are trying to do

**Goal.** A testing system / SDK for deformable-object manipulation (cloth first) that answers two questions at
every moment while a robot or a person handles the object:

1. **Where is every part of the object, including the parts the camera cannot see** (under a fold, under a hand,
   on the far side)?
2. **How sure are we?** If the system says "this point is here, ±1 cm, 95% sure", the truth must be inside that
   range 95% of the time. We call this **honesty** (coverage).

**The headline number** throughout is the **hidden-part error**: the median distance between the estimated and
true position of hidden points, in particle spacings (1 ≈ the distance between neighbouring tracked points).
Lower is better.

**Honesty number:** **cov95** is how often the truth falls inside the 95% uncertainty range. The target is 0.95;
lower means overconfident, higher means cautious.

---

## 2. The system as it is today

```
camera (depth image + point tracks)          hand / gripper actions (given)
            |                                         |
            v                                         v
   +---------------------------------------------------------------+
   |  48 guesses ("ensemble") of the whole cloth                    |
   |                                                                |
   |  PREDICT: learned motion model (ParticleFormer, sees current   |
   |           AND previous frame)  --blend 60/40-->  physics       |
   |           referee (no stretch, gravity, no passing through)    |
   |           + safety caps (reach cap, broken-guess repair)       |
   |                                                                |
   |  CORRECT: visible points pulled to the camera (point tracks    |
   |           with 80% re-identification after occlusion);         |
   |           hidden points follow their neighbours (localised     |
   |           along the cloth graph); silhouette rule              |
   |                                                                |
   |  HONESTY: uncertainty grows for long-hidden parts; online      |
   |           self-calibration from points that reappear (ACI)     |
   +---------------------------------------------------------------+
            |
            v
   estimate of every point + its uncertainty
```

**Built code (the SDK foundation, `perception/`):**
- **Data adapters:** our simulator, VR-Folding, DOT.
- **Filters:** EnKF, plus Hu et al.'s KF as a baseline.
- **Models:** ParticleFormer variants, and a physics engine (GPU PBD).
- **Observation models:**
  - oracle;
  - L1 unlabelled points;
  - depth only;
  - depth + anchors;
  - point tracks with re-identification.
- **Rendering and calibration:** a depth renderer, and online calibration (ACI).
- **Harness:** every feature is a switch; runs are resumable and cached by config; paired statistics; factorial designs.
- **Reproducibility:** the reference numbers are reproduced exactly (122+ stored run IDs checked at every change).

---

## 3. The data we test on

| Dataset | What it is | Hidden-part ground truth? | Actions | Size |
|---|---|---|---|---|
| **Own simulator** | Square cloth folded by a robot gripper (PBD physics, 15×15 grid) | yes (simulated) | known | 800 train / 217 usable test episodes |
| **VR-Folding** | Real **human** folding motions of T-shirts (motion capture in VR, cloth simulated around the hands), Xue et al. CVPR 2023 | yes (from the mesh) | hands, known | Train was 161 garments, **now 742**; 20 val; 208 test videos |
| **DOT** | Real cloth video (hanging cloth), hidden parts = synthetic occlusion patches | only for the patched points | held corners | 30 sequences (4 test) |

**Important limits of the data:**
- **No public real dataset has folds, actions and hidden-layer ground truth together** (checked in the 26 Nov data survey). So "real folds with real hidden truth" has never been tested; that is what Phase 7 was for.
- **VR is the most realistic test**, but it is still simulated cloth around real hand motion, and observations are simulated from the mesh (truth + noise, rendered visibility).
- **DOT has real images, but no layers or folds.** Its occlusions are artificial patches.

---

## 4. What each phase did and what it gave

### Phase 0 (26 Nov): pilots and the base system
- Re-implemented Hu et al. (CČC graph + KF) and ParticleFormer; built our own simulator; downloaded part of VR-Folding (byte ranges from a 138 GB archive).
- **Base system:** ParticleFormer + EnKF + surface graph.
- **Against prior work (Hu et al.):**
  - simulator **−24%** hidden error;
  - VR-Folding **−61–67%**;
  - DOT: Hu is better (hanging cloth with corner-driven motion suits its model).
- **Findings:**
  - CČC (Hu's graph) helps only when layers are well separated; on VR T-shirts plain kNN is better.
  - Raw uncertainty was badly overconfident (cov95 0.4–0.7).

### Phase 1 (27 Nov): honesty
- **Online self-calibration (ACI):** uses only points that reappear, with no ground truth.
- **Result:** cov95 0.94–0.96 on sim and VR, from a cold start.
- **Failed on DOT (0.68–0.80):** too few reappearing points, and drift over long sequences.

### Phase 2 (27–28 Nov): measurement and uncertainty features (32-config factorial)
- **Kept:**
  - silhouette rule (hidden points must stay inside the visible outline);
  - uncertainty that grows the longer a part is hidden;
  - automatic graph choice.
- **Dropped:** depth layer order, robust inflation.
- **Can't-stretch:** situational (a "simple folds" preset).
- **Results vs the Phase 0/1 base:**
  - sim −13%;
  - VR flat start −3.3%;
  - VR half-folded −3.7%;
  - cov95 0.96 everywhere.
- **Diagnosis written then:** "the remaining VR error is wrong-layer and wrong-spot inside the silhouette, which no Phase 2 feature addresses."

### Phase 3 (28–29 Nov): physics
- **Hybrid:** ParticleFormer predicts, a GPU physics step referees, blend 60/40.
- **Reach cap:** hidden points cannot be impossibly far from visible ones.
- **Material estimation:** per-guess stiffness, damping and gravity.
- **Results vs Phase 2 (full test sets):**
  - sim **−42.5%**;
  - VR flat start −6.7%;
  - VR half-folded −4.0%;
  - DOT −24.8%;
  - zero blow-ups; cov95 0.96–0.97 (DOT 0.66).
- **Physics alone on VR:** +66–76% worse. Real garment physics is unknown, so physics only helps as a referee.
- **Learning curve then (40 / 80 / 161 garments):** more data "flattens inside the filter". That turned out wrong at a larger scale (see 5d).

### Phase 4 (29 Nov): no more cheating with labels
- **Before Phase 4,** the filter was told which point is which. Phase 4 removed that.
- **Winner:** point tracks with 80% re-identification after occlusion, plus a safety net.
- **Full test sets, label-free:**

| | Labelled oracle | Label-free | Ratio |
|---|---|---|---|
| sim | 0.231 | 0.274 | 1.19× |
| VR flat start | 0.644 | 0.693 | 1.08× |
| VR half-folded | 0.686 | 0.746 | 1.09× |

- **Honesty** survives on sim and VR (0.94–0.96).
- **Depth alone fails:** it is provably blind to sliding along the sheet.
- **Plain point clouds** slip by one spacing.
- **Identity (tracking + re-ID) is what makes label-free estimation work.** A perfect tracker matches the oracle (1.01–1.03×).

### Phase 5 (29 Nov – 1 Dec): layers, honesty and dynamics

| Step | What | Result |
|---|---|---|
| 5a | Growth exponent 2; calibration learns only from appearance-based re-IDs; tangent guard; safety net | Adopted (except tangent guard). Small: −0.3% / −0.5% on VR full sets, but removed a blow-up |
| Error breakdown | Split hidden error by type | **~60% of VR hidden error is wrong-layer** (sim 10–14%). Error grows with time hidden (0.44 → 1.48) and distance from visible cloth (0.40 → 1.13) |
| 5b-0 | "Under the surface" depth rule | **Rejected** (up to +24% worse): wrong-layer error is mostly sideways, not depth |
| Diagnostic | Why wrong-layer? | In 60% of wrong-layer cases **all 48 guesses drift onto the wrong layer together**. Hidden motion comes almost entirely from ParticleFormer (physics adds nothing on VR) |
| **5d velocity input** | Model sees the previous frame too | **Adopted.** Full sets: sim **−14.8%**, VR flat start **−4.7%**, VR half-folded **−6.7%**; ~7/10 episodes better; p ≈ 1e-12 or smaller |
| 5d training variants | More noise, 10-step rollouts, hidden-weighted loss | No VR gain |
| Geodesic attention | Model knows distance along the cloth | sim −12%, **VR no gain** |
| Sim pre-training | Start the VR model from the sim model | **VR worse** |
| Uncertainty re-tune | Less added spread | sim up to −8.5% on validation; VR flat start no gain |
| **Floor test** | Replace the motion model with the TRUE motion | **VR error would halve** (0.71 → 0.38 half-folded; 0.66 → 0.32 flat start). Random noise of 0.1/step barely hurts, so the problem is systematic error |
| Filter-state training | Train the model on the filter's own imperfect guesses | **Rejected.** A guess already on the wrong layer carries no information about the true motion |
| **More data (742 T-shirts)** | Downloaded 581 more VR videos (leak-checked) | **Pilot passed:** VR flat start **−9.6%** (90% of episodes better, p ≈ 1e-9); VR half-folded −1.4% median / −3.8% mean (p = 0.018). Full test sets running at the time of writing |
| "See this frame" | Model sees where visible cloth moved THIS frame | Model alone **−44%** hidden error; in the full system only −2.5% / −10.5% (tracker) and −7.5% / −15.4% (perfect observations). Lost through tracker errors and how it is plugged in |
| Not done | Fold-Grammar Bank (5b), DOT calibration (5c), multi-model ensemble, bigger model, Tops data | parked |

---

## 5. Scorecard: Phase 0 → now (full test sets, median hidden error)

| Stage | Sim | VR flat start | VR half-folded | Labels given? | cov95 (sim / VR / VR) |
|---|---|---|---|---|---|
| Phase 0–1 base | 0.461 | 0.714 | 0.741 | **yes** | 0.94 / 0.95 / 0.94 |
| Phase 2 default | 0.402 | 0.690 | 0.714 | yes | 0.96 / 0.96 / 0.96 |
| Phase 3 hybrid | 0.231 | 0.644 | 0.686 | yes | 0.97 / 0.96 / 0.96 |
| Phase 4 (label-free) | 0.274 | 0.693 | 0.746 | **no** | 0.96 / 0.95 / 0.94 |
| Phase 5a | 0.273 | 0.691 | 0.742 | no | 0.96 / 0.96 / 0.95 |
| **Phase 5d velocity (current default)** | **0.232** | **0.659** | **0.693** | no | 0.97 / 0.97 / 0.96 |
| More data (pilot subsets only so far) | — | ≈ −10% further | ≈ −1.4% median, −3.8% mean further | no | — / 0.97 / 0.95 |
| **Change Phase 0 → now** | **−50%** | **−7.7%** (≈ −16% if more data holds) | **−6.5%** | now WITHOUT labels | |
| Floor (perfect motion, pilot subsets) | — | 0.320 | 0.381 | no | |

**DOT** (4 sequences; hidden error / cov95):
- Hu et al. 0.247–0.297 / 0.86–0.91;
- our best: physics + material estimation 0.278 / 0.61; hybrid 0.283 / 0.66;
- label-free tracks 0.354 / 0.66; plain points 0.292 / 0.81.

**Plain reading:**
- **On simulated robot folding,** error is halved, honesty holds, and no labels are needed any more.
- **On human-folded T-shirts (VR),** error moved only 6–8% in five phases (maybe ~15% on flat start with the new data), even though it was the hardest and most important case.
- **On real cloth video (DOT),** we are not clearly better than prior work, and honesty fails (0.6–0.8).

---

## 6. The problems we face

### P1. Folded garments: wrong-layer errors (the core accuracy problem)
- **Size:** ~60% of VR hidden error is a hidden point placed on the wrong layer of a fold.
- **Cause (measured):**
  - The learned motion model makes **systematic** errors on hidden parts, so all 48 guesses drift the same wrong way.
  - The floor test shows **~50% of VR error would disappear with correct hidden motion**.
  - The model lacks information it needs:
    - it only learned from 161 (now 742) shirts;
    - it predicted blind of the current frame;
    - a guess already on the wrong layer cannot know the true motion.
- **What helped:** velocity input, more data.
- **What did not:** training tricks, geodesic attention, sim pre-training, filter-state training.
- **Floor beyond motion:** even with perfect motion, 0.32–0.38 remains. It comes from the starting state (layers already folded when tracking starts) and needs shape/fold priors, not better motion.

### P2. Sim-to-real gap in our own methods
- **Pattern:** many ideas win big on our simulator and do nothing on VR:
  - geodesic attention (−12% vs 0%);
  - physics alone (−68% vs +70%);
  - can't-stretch;
  - the uncertainty re-tune;
  - sim pre-training.
- **Why:** our simulator is a clean square cloth with a robot; VR is irregular garments, human hands, thin closely stacked layers (gap 0.16 spacing vs 0.9 in sim).
- **Consequence:**
  - Sim results overstate progress.
  - For most of Phases 2–4, features were designed and tuned around sim, and VR got whatever carried over.

### P3. Data
- **Training data for VR motion was small (161 garments).** More data (742) is the first change that clearly helps VR.
- **Tops (673 videos) are downloaded but not used yet;** VR-Folding also has ~1,540 trousers and ~460 skirts.
- **No real-world dataset** exists with folds + actions + hidden ground truth. Every hidden-layer number comes from simulated cloth (ours or VR's).
- **Validation is tiny** (20 garments; screens use 8 + 8 episodes). Screening results are noisy:
  - the velocity model showed −11% on validation and −3% on the larger set;
  - more data showed −4% on validation and −1.4% on the larger set for VR half-folded.

  This has cost iterations.

### P4. Honesty on real cloth (DOT)
- **cov95 is 0.61–0.81 on DOT in every phase** (target 0.95). Sim and VR are honest (0.94–0.97).
- **Causes:**
  - very few reappearing points to learn from (~20 updates per sequence);
  - drift over long sequences;
  - which points get revealed is a biased sample;
  - points never revealed cannot be checked from data at all.
- **The planned fix (5c: reveal-probability weighting + "prior only" flag) was never built.**

### P5. The label-free chain rests on assumptions not yet tested on real sensors
- **Simulated observations:** sim/VR observations are truth + noise with rendered visibility, not real camera images.
- **The tracker is simulated:** "80% re-identification after occlusion" is a parameter, not a measured tracker. Phase 4 showed accuracy depends on it (50% re-ID is clearly worse; a perfect tracker matches the oracle).
- **Actions are given:** gripper and hand positions are taken from the data; on a real rig they must be estimated.
- **None of this has been run end to end on real video of folding.**

### P6. Physics does not help on real garments
- **The hybrid helps** on VR (−4–7%) as a referee.
- **Physics on its own is far off** (unknown garment material, thin layers), and material estimation did not help with the hybrid on VR.

### P7. Cost and speed
- The hybrid filter runs 4–22 s per episode (48 guesses, GPU physics, rendering); "see this frame" adds model calls.
- **A full test-set evaluation takes ~1 h per configuration per VR set.** Fine for research; untested for real time.

### P8. How we worked (process problems)
- **Circling:** after the floor test, we tried many model variants on the same problem in quick succession. Some were tested before reasoning them through, e.g. filter-state training could have been predicted to fail from the floor-test logic.
- **Phase order drifted:** 5b was replaced by 5d mid-phase; the original Phase 5–7 plan was overtaken.
- **Time estimates slipped** repeatedly (often 1.5–2× short).
- **Bugs that cost runs:**
  - the PFS velocity bug in the filter;
  - the attention-mask fast-path bug;
  - a non-resumable data collection that had to be restarted.

  All were caught, but each cost time.

---

## 7. What we know for sure (solid findings)

1. **A learned motion model + ensemble filter + surface graph beats prior work** by a wide margin on folding (sim −24%, VR −61–67% vs Hu et al.).
2. **Honest uncertainty without ground truth works on sim and VR** (online calibration from reappearing points, cov95 0.94–0.97), but not on DOT.
3. **Label-free estimation works if the tracker keeps identity** (re-ID ≥ 50%, ideally ~80%); depth or plain points alone do not.
4. **Physics as a referee helps everywhere;** physics as the model helps only when the material is known.
5. **On folded garments, the motion model is the bottleneck,** with ~50% of the error recoverable in principle. The rest of the system is good enough.
6. **The useful information for hidden motion is**:
   - motion history (velocity);
   - more examples (data);
   - the current frame's visible motion (−44% for the model alone).

   **Not** more training tricks on the same inputs.
7. **Our simulator is not a reliable proxy for real garments.**

## 8. What we do not know

- **Real cloth:** how the system performs on real video of real folds, with a real tracker and estimated hand actions.
- **Real tracker:** whether a real point tracker achieves the needed re-identification rate on cloth.
- **Data scaling:** how far more data goes (Tops, trousers, skirts), and whether a bigger model then helps.
- **"See this frame":** how much of its −44% can survive inside the full system with tracker errors.
- **Wrong-layer on real folds:** whether wrong-layer ambiguity dominates on real folds as it does in VR.
- **Real-time:** whether the system can run in real time.

## 9. Possible directions (for thinking, not decided)

| Direction | What it means | Why | Risk / cost |
|---|---|---|---|
| A. Real-world first | Build the capture rig now (glass table, phone above and below, hands): real data with real hidden ground truth | Every big claim is untested on real sensors; sim misleads | Hardware + your time; software ~2–3 days |
| B. Data-first VR dynamics | Use all VR-Folding (T-shirts + Tops + trousers + skirts), then a bigger model, then see-this-frame with tracker-like errors | The two clearest VR wins were information and data | Several training rounds (~1 h each); risk of more circling |
| C. Finish the planned phases | 5c DOT honesty → Phase 6 factorial confirmation → Phase 7 rig | Clean closure, confirmed final configuration | Fold-Grammar Bank and VR accuracy left as-is |
| D. Shape / fold priors | Garment shape prior (e.g. Li et al. UV diffusion on VR shirts) or fold-sequence hypotheses | Targets the 0.32–0.38 that even perfect motion leaves | 1–2 weeks; uncertain |
| E. Productise | Package the current system as an SDK (presets per situation, honesty report, "prior only" flags) | Usable now on sim-like and VR-like settings | Accuracy on real folds still unknown |
| F. Change the problem framing | E.g. estimate only what manipulation needs (grasp points, fold state, layer count) instead of every particle | May be more robust and easier to validate | Re-scoping |

---

## 10. Where everything is

| What | File |
|---|---|
| Every number, Phases 0–4 | `PLAN.md` |
| Phase 4 / 5 plans + results | `PHASE4_PLAN.md`, `PHASE5_PLAN.md` |
| Original experiment design | `IMPLEMENTATION_PLAN.md` |
| Parked ideas | `RESEARCH_BACKLOG.md` |
| Research reports | `reports/*.md` |
| Phase 5–7 roadmap (on hold) | `ROADMAP_TO_PHASE7.md` |
| Animations | `media/current_*.gif` |
| Code | `perception/` (SDK core), `studies/` (experiments), `experiments/` (early pilots, data tools) |
