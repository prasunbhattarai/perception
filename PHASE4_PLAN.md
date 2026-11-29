# Phase 4 plan: honest perception (F9)

Written 29 Nov 2026, after Phase 3 (PLAN.md §8). Status: **plan only, nothing run yet.**

## 1. The problem in plain words

Every result so far uses a shortcut: the camera tells the filter **which particle is which**.
The filter receives "particle 37 is at (x, y, z)" for every visible tracked particle, plus a
ground-truth list of which particles are visible. No real camera does that. A real depth camera
gives an image of the cloth surface with **no labels**.

Phase 4 removes that shortcut and measures what it costs. The target is a system that keeps most
of the Phase 3 accuracy using only what a real camera can deliver.

This matters more than any further accuracy gain: until it is done, none of the numbers transfer
to a real rig (Phase 7).

### What is "oracle" today (checked in the code)

| Oracle input | Where | Removed in Phase 4? |
|---|---|---|
| Identity of each visible particle (`ep.Z[t, idx]` with known `idx`) | `enkf.run` | **Yes**: the main subject |
| Which particles are visible (`ep.V[t]`, from ground truth) | `enkf.run` | **Yes**: the filter must work it out from its own estimate |
| Hand / gripper positions (`ep.g`, `ep.gf`) | transitions, physics | No. Stays ground truth (F8 was not done in Phase 3; see §9) |
| Full labelled cloth at the first frame (`ep.Z[t0]`) | initialisation | No, but stress-tested (§6, run group D) |
| Garment template (flat rest shape) | physics, reach cap | No. A known garment is a stated assumption |

## 2. What we start from

The Phase 3 default: Phase 2 default (silhouette + uncertainty growth + auto graph) + hybrid
backbone (ParticleFormer + physics, alpha 0.6) + reach cap. Full-set medians with oracle IDs:
sim 0.231, VR flat start 0.644, VR half-folded 0.686. These stored runs are the **oracle reference**
for every comparison below. They are not re-run.

Two things already in the code make Phase 4 cheaper than first planned:

- **A dense depth camera exists** for sim and VR (`perception/data/depth.py`): the true full mesh
  rendered each frame with noise, seeded per episode and frame, so every configuration sees the
  same image.
- **The physics backbone carries the full cloth**, including untracked particles
  (`perception/filters/pbd.py`). Each ensemble member can therefore be rendered as a surface,
  not just as scattered tracked points.

## 3. Observation levels (factor F9)

| Level | Name | What the filter receives each frame | Real-world equivalent |
|---|---|---|---|
| L0 | Oracle IDs | Labelled positions of visible particles (today) | none (upper bound) |
| L1 | Unlabelled points | The same visible points, **labels removed**, order shuffled | a point cloud |
| L2 | Depth image | The dense depth image only | a depth camera |
| L3 | Depth + anchors | Depth image plus a few labelled point tracks, with dropout, noise and occasional wrong labels | depth camera + a point tracker (CoTracker-style) |

How each level updates the filter:

- **L1, association.** Each observed point is matched to a particle, then the normal update runs
  with the matched labels. Matching is one-to-one (Hungarian) on the ensemble-mean prediction,
  restricted to particles the filter itself predicts to be visible, with a distance gate.
  Unmatched points are ignored. The danger is matching a point to the wrong **layer**.
- **L2, depth residual.** Every member is rendered to a depth image on the GPU. For each particle
  the member predicts to be on top, the measurement is the camera depth at that particle's pixel.
  This measures along the camera ray only. Sideways information comes from the silhouette (F1),
  already built. Known weakness: cloth sliding in its own plane is invisible in depth.
- **L3, anchors.** L2 plus a labelled update on the anchor particles. Anchor realism is a
  parameter: density (2 / 5 / 10% of particles), dropout 20%, noise 2× the normal observation
  noise, 2% wrong-label rate.

Visibility at L1–L3 is the filter's own prediction (from its rendered members), never `ep.V`.

**Scoring is unchanged.** Hidden error is still measured on the truly hidden particles, using
ground truth, so numbers stay comparable with Phases 2–3. Two metrics are added because visible
particles are no longer pinned: visible error, and association accuracy (fraction of matches with
the right label).

## 4. Hypotheses (written before running)

| # | Statement | Passes if |
|---|---|---|
| H4.1 | Depth + 5% anchors keeps most of the oracle accuracy | hidden error ≤ 1.20 × oracle on sim and both VR sets |
| H4.2 | Silhouette matters more without labels | F1 gain at L2 > F1 gain at L0 (paired, same episodes) |
| H4.3 | Physics matters more without labels | hybrid-vs-learned gain at L2/L3 > the gain at L0 (sim −42%, VR −4 to −7%) |
| H4.4 | A few anchors go a long way | 5% anchors close ≥ 50% of the gap between L2 and L0 |
| H4.5 | Honesty survives | calibrated 95% coverage stays in 0.93–0.97 on sim and VR |

Expected ranking: L0 < L3 < L1 < L2 in error on sim; L1 and L2 may swap on VR, where layers are
close together and association is hardest.

## 5. Build steps

| Step | What | Check before moving on | Est. work |
|---|---|---|---|
| 0 | **Pre-flight measurements, no filter.** (a) Render the *ground-truth* cloth with the new member renderer and compare with the camera image. (b) Association accuracy when matching to ground-truth positions (best case) and to open-loop predictions. (c) Fraction of frames where depth alone cannot tell two layers apart | (a) residual at truth ≈ camera noise (0.1); otherwise the renderer is wrong and nothing after it can be trusted | 2–3 h |
| 1 | **Batched GPU renderer**: 48 members to depth images in one pass (torch scatter-min), plus per-particle "on top" flags | ≤ 10 ms per frame for 48 members; matches the NumPy renderer on 100 random frames | 3–4 h |
| 2 | **L1 association update** behind a config switch `obs_model` | with `obs_model="oracle"` all stored run IDs are unchanged (same check as Phase 3: 96/96 + Phase 3 runs) | 2–3 h |
| 3 | **L2 depth update** | on 5 sim episodes: no blow-ups, visible error below the no-update (predict-only) run | 3–4 h |
| 4 | **L3 anchors** with the realism parameters | anchor stream uses its own seeded generator; filter random streams untouched | 1–2 h |
| 5 | **Calibration without labels** (see §7) | coverage on the sim validation split within 0.93–0.97 at L0 using the new method, i.e. it reproduces the known-good answer first | 2–3 h |

The renderer for VR needs one check in Step 0: the VR physics template is built on the tracked
nodes, which may be too sparse to render as a closed surface. If the residual-at-truth test
fails on VR, the fallback is disc splatting (already used by `camera.depth_buffer`) with a tuned
radius.

## 6. Experiments

Same protocol as Phase 3: tune on the validation split, pilot on the fixed 60-episode subsets,
finalists on the full test sets, all paired by episode with common random numbers, medians and
Wilcoxon tests, blow-up counts, resumable at episode level.

**Tuning (validation split, sim + VR half-folded).** One factor at a time, about 4 values each:
association gate distance; depth measurement noise; anchor weight. Roughly 12 short runs.

**Pilot (60-episode subsets of sim, VR flat start, VR half-folded).**

| Group | Runs | Purpose |
|---|---|---|
| A | L1, L2, L3 (5% anchors), on the hybrid default | the main ladder; L0 comes from stored runs |
| B | L2 and L3 with silhouette **off** | H4.2 |
| C | L2 and L3 with the **learned** backbone | H4.3 |
| D | L3 with anchor density 2% and 10%; L3 with a perturbed first frame (labels correct, positions noised 3×) | H4.4; how fragile the labelled start is |

That is 9 configurations × 3 datasets = 27 pilot runs.

**DOT.** There is no depth image for DOT, so only L1 (unlabelled points) can run there:
1 configuration × 4 sequences, on physics + F7 (the DOT preset).

**Finalists (full test sets).** The best label-free level and the best anchor level, on sim,
VR flat start and VR half-folded: 6 runs, plus L1 on DOT.

## 7. The calibration problem (the main open risk)

The honesty method (ACI, Phase 1) learns from **re-observation events**: a labelled particle
disappears, comes back, and the filter's stated uncertainty is checked against where it really
was. Without labels there are no such events.

Planned replacements, in order of preference:

1. **L3:** run ACI on the anchors only. Fewer events, same method.
2. **L1:** run ACI on matched points, accepting that wrong matches pollute it.
3. **L2:** run ACI on depth residuals at newly uncovered pixels (a 1-D check along the ray).

Each is first validated at L0, where the right answer is known (Step 5). If none reaches
0.93–0.97, the result is reported as it is: accuracy without labels, honesty not yet solved.
That would be a finding, not a failure to hide.

## 8. Decision rules

- **Honest-perception default** = the cheapest level that satisfies all of: hidden error ≤ 1.20 ×
  oracle on sim and VR; calibrated 95% coverage in 0.93–0.97; zero blow-ups; runtime ≤ 2× the
  hybrid default.
- If only L3 passes, the default is L3 and the required anchor density is part of the result
  (it becomes a hardware requirement for Phase 7).
- If nothing passes, report the measured cost of removing labels per level, keep L3 as the working
  default, and carry the gap into Phase 5 (layer hypotheses, F11), which targets exactly the
  wrong-layer errors that label-free matching makes worse.
- Per-situation presets remain allowed: the winner may differ between sim, VR and DOT.

## 9. Out of scope (deliberately)

- **Real trackers and real depth sensors**: Phase 7. Anchors here are simulated from ground truth.
- **Estimated hand actions (F8)**: not done in Phase 3 and not done here. Hands stay ground truth.
  Mixing two new sources of error would make the F9 result unreadable.
- **First-frame registration** (finding the labels at the start with no help): assumed known;
  only stress-tested in group D.
- **Layer hypotheses (F11)**: Phase 5.

## 10. Time and compute

Per-episode cost is expected to be about 1.5–2× the hybrid default (the renderer is the new cost).
Measured hybrid costs: sim 6–22 s, VR 4–8 s per episode.

| Stage | Compute (laptop) |
|---|---|
| Step 0 pre-flight | 20–30 min |
| Tuning (~12 short runs) | 1–1.5 h |
| Pilot (27 runs + DOT) | 4–6 h |
| Finalists (6 runs + DOT) | 3–4 h |
| **Total** | **about 9–12 h**, in resumable pieces |

Build work (Steps 1–5): roughly 12–16 h. These are estimates before Step 0; the renderer timing
measured in Step 1 will fix them.

## 11. Risks

| Risk | Likelihood | What we do |
|---|---|---|
| Depth cannot see in-plane sliding, so L2 drifts | high | expected; anchors (L3) and the silhouette exist for this. L2 is measured, not required to win |
| Association picks the wrong layer on folded VR shirts | high | gate on predicted visibility; report association accuracy; this is the motivation for Phase 5 |
| VR template too sparse to render | medium | residual-at-truth test in Step 0; splat fallback |
| No calibration signal without labels | medium–high | §7; validated at L0 first |
| The filter's own visibility prediction is wrong and feeds back | medium | compare predicted with true visibility in Step 0 and per run (diagnostic only, never used by the filter) |
| Renderer too slow | low–medium | budget 10 ms/frame; reduce resolution to 80×80 for members if needed |
| Old results shift | low | config fields omitted at default, run-ID check as in Phase 3 |

## 12. Deliverables

- `perception/render.py` (batched member renderer), `obs_model` switch in the harness, anchor
  generator, label-free calibration.
- `studies/phase4_preflight.py`, `phase4_tune.py`, `phase4_pilot.py`, `phase4_final.py`, with logs
  and JSON results under `studies/`.
- PLAN.md §9 write-up with the full table in run order, hypotheses marked pass/fail, the decision
  and presets; IMPLEMENTATION_PLAN.md status; pushed to GitHub.

## 13. Step 0 results (pre-flight, 29 Nov 2026)

Script `studies/phase4_preflight.py`, results `studies/results/phase4_preflight.json`, 20 episodes per set, every 5th frame.

| Check | Sim | VR flat start | VR half-folded | Verdict |
|---|---|---|---|---|
| Render at truth vs camera: depth residual (median / 90th pct) | 0.073 / 0.19 | 0.158 / 0.62 | 0.174 / 0.72 | ✅ sim at noise level (0.1); VR close |
| Render at truth vs camera: silhouette overlap (IoU) | 0.96 | 0.93 | 0.92 | ✅ VR misses ~10% garment rim (particles do not reach the edge) |
| Own-render visibility agrees with dataset | 94% | 84% | 83% | ⚠ hidden particles called visible: 21% sim, 38% VR |
| Hidden particles lying under another layer | 63% | 59% | 65% | depth gives only a bound for most hidden particles |
| Renderer, 48 members | 4.1 ms | 11.1 ms | 11.1 ms | ✅ about the 10 ms budget |

Renderer settings fixed by this step: 10 barycentric samples per triangle; VR triangles = 3-cliques of
surface neighbours within 3.2 (1265 triangles). Sparser settings left holes (IoU 0.1–0.8).

**Association without labels** (one-to-one, gate 3, candidates = particles visible in their own rendering),
as a function of the prediction error of the matched particles:

| Prediction error | 0.10 | 0.20 | 0.30 | 0.45 | 0.65 |
|---|---|---|---|---|---|
| Sim: correct label / wrong layer | 90% / 0.9% | 89% / 1.1% | 88% / 1.1% | 83% / 1.8% | 72% / 3.3% |
| VR half-folded: correct label / wrong layer | 89% / 4.9% | 86% / 6.8% | 83% / 7.7% | 75% / 11.8% | 64% / 16.3% |

**What this changes in the plan**

- The plan holds. The renderer is trustworthy on both datasets.
- VR association is the weak point, as expected: even with good predictions about 5% of matches land on the wrong layer, and this rises quickly with prediction error. Wrong-layer matches pull the estimate into the wrong layer, so L1 on VR needs a robust update (down-weight or drop matches with large residuals) and the filter's spread as the gate rather than a fixed 3.0. This is added to tuning.
- Own-render visibility over-reports visible particles (layers touching within 0.15). The visibility tolerance (eps) joins the tuning list, and in L2 a particle counts as "on top" only if no other member layer is within eps in front of it.

## 14. Step 2 results: L1 (unlabelled points) built and tuned (29 Nov 2026)

Code: `perception/filters/observe.py` (Associator: candidates from the filter's own rendering, non-rigid ICP
alignment along the cloth surface, gated one-to-one matching). Oracle path unchanged: 122/122 stored run IDs,
oracle re-runs reproduce stored results with 0.0 difference.

Tuning on the validation split (hybrid default; sim 7 episodes, VR half-folded 8; `studies/phase4_tune_l1.py`):

| # | Setting | Sim hidden | Sim visible | Sim correct / wrong layer | VR-mid hidden | VR-mid visible | VR-mid correct / wrong layer |
|---|---|---|---|---|---|---|---|
| 1 | Oracle | 0.266 | 0.122 | – | 0.704 | 0.138 | – |
| 2 | ICP, gate 0.5–3 | 0.618 | 0.396 | 83% / 2.8% | 1.072 | 0.823 | 80% / 12.5% |
| 3 | No ICP, gate 0.35–1 | 0.662 | 0.738 | 71% / 3.0% | 1.105 | 0.782 | 89% / 6.1% |
| 4 | ICP trim 0.6, gate 0.35–1 | 0.599 | 0.471 | 82% / 2.2% | 1.030 | 0.816 | 92% / 4.4% |
| 5 | ICP trim 0.6, gate 0.35–0.6 | **0.588** | 0.449 | 84% / 1.8% | 1.161 | 0.952 | 95% / 3.3% |
| 6 | ICP trim 1, gate 0.5–1, all candidates | 0.645 | 0.337 | 84% / 4.5% | **0.962** | 0.544 | 89% / 5.7% |

**Finding (L1 fails H4.1 by a wide margin):** without labels the best settings give 2.2× the oracle error on sim and
1.4× on VR. A trace of a sim episode shows the cause: during folds, whole patches slip by exactly one particle
spacing. A uniform particle cloud shifted by one spacing fits the points as well as the truth, so neither gating nor
ICP can undo it. This is the in-plane sliding ambiguity; it needs identity information (texture / point tracks = L3).
L1 is kept as a measured level (best settings: #5 for sim, #6 for VR) but cannot be the default.
