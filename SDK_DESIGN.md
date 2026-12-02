# SDK design (draft, 2 Dec 2026)

Status: **design only.** Built from what has been measured to work (NEXT_STEPS_RESULTS.md), not from what we hope
works. Everything here exists in the repo today as research code; the SDK wraps it behind one stable interface.

## 1. What the SDK does

Given a video of a garment being handled (RGB + depth), the hand/gripper positions, and the garment's template mesh,
it estimates **where every tracked point of the cloth is, including the hidden ones**, with an uncertainty per
point, and reports how trustworthy those estimates are.

## 2. What goes in (proven) and what stays out (tested and rejected)

| Component | In / out | Evidence |
|---|---|---|
| Motion model: velocity ParticleFormer trained on 672 T-shirts | **in** (default) | dev −5 to −11% vs the 161-garment model; real cloth: beats hold-last on moved reappearance on 90% of 30 folds, 7/9 garments at 100% |
| Point tracker: TAPNext++ (Apache-2.0) | **in** | best of three on rendered folding (44% / 35% moved re-ID); CoTracker3 and Track-On2 far worse in the filter |
| Sceptical observation layer (gate 3 sd, noise 0.2, wrong-layer check) | **in** | real-tracker penalty +20% → +7% (pattern), +44% → +16% (plain) |
| Process noise: current setting with real trackers | **in** | best on both protocols with the sceptical layer |
| Calibration (ACI) and honesty report | **in** (existing), revise | observation-based cov95 is contaminated by tracker errors; report truth-free checks too |
| "See this frame" model | out | failed twice in the filter |
| Tops in training / Tops-only model | out | worse on T-shirts; no gain on real tops |
| Coded-print cloth alone | out | read on 12–33% of visible cloth; much worse than a tracker |
| Real-camera free-space push along the ray | out | hurts reappearance on tilted cameras |
| Drop-out pseudo-observations | out | no gain in two rounds |

## 3. Interface (proposal)

```python
from perception.sdk import ClothTracker

tr = ClothTracker(template_mesh, camera=K_and_pose, preset="tshirt")   # presets per situation (memory: user OK'd)
for frame in stream:                       # rgb (H,W,3), depth (H,W) metres, grippers [(pos, closed), ...]
    out = tr.step(frame.rgb, frame.depth, frame.grippers)
    out.positions        # (N, 3) metres, table frame, every tracked point
    out.covariance       # (N, 3, 3)
    out.observed         # (N,) bool: seen this frame (after the sceptical layer)
    out.flags            # per point: "observed" | "predicted" | "never_seen" (prior only)
report = tr.honesty_report()               # coverage on re-observations, truth-free plausibility checks
```

Internally: TAPNext++ online on the RGB stream → back-project with depth → sceptical layer → EnKF with the motion
model and the gripper actions, exactly the `studies/real/` pipeline, which is the reference implementation.

## 4. Known limits to state in the SDK contract

1. **Points hidden at the first frame are not estimated** (only "never seen: prior only"). ClothAtlas-style shape
   priors are the candidate fix; no code available.
2. **Garments other than T-shirts:** on real cloth the filter still beats hold-last for moving cloth on most
   garments, but loses on drop-outs of still cloth.
3. **Real accuracy for hidden parts is unmeasured.** No dataset with hidden ground truth on real cloth is available
   yet; Flat'n'Fold (multi-view) has been requested (draft in research_notes/).
4. **Speed:** TAPNext++ ~17 fps on an RTX 4050; filter ~2–10 s per episode in research code (not yet optimised).
5. **Coverage numbers** from re-observations are optimistic when the tracker is wrong; never-revealed points
   cannot be certified from data alone.

## 5. Build plan

| # | What | Time |
|---|---|---|
| 1 | `perception/sdk/`: ClothTracker wrapping template registration, tracker, sceptical layer, EnKF (streaming, one frame at a time) | ~1 day |
| 2 | Presets: `tshirt` (default), `generic` (same model, conservative noise) | ~2 h |
| 3 | Honesty report: re-observation coverage + truth-free checks (outline, in-front, reappearance vs hold-last) | ~half a day |
| 4 | Example: run on an RGBench fold end-to-end, with an overlay video | ~2 h |
| 5 | Tests: SDK output equals the research pipeline on the same inputs | ~2 h |
