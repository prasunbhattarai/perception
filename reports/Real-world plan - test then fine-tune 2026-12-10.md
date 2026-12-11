# Real-world plan: test on real cloth, then fine-tune on our own recordings (10 Dec 2026)

## 1. Why this is the next step
**Where we are**, on the official VR-Folding test (rendered simulation), from the clip start:

| Hand input | Our error | EPFL 2024 (best published) |
|---|---|---|
| Exact grasp points (robot setting) | 2.21 cm | 2.36 cm |
| Our vision hand tracker, models as before | 2.52 cm | 2.36 cm |
| **Our vision hand tracker + models retrained for hand errors (11 Dec)** | **2.35 cm** | 2.36 cm |

- EPFL still leads on the share of frames under 3 cm and under 5 cm.
- Sources: `reports/AUDIT official benchmark 2026-12-10.md`, `docs/WINNING_MODEL_TECHNICAL_DOCUMENTATION.md`.

The hand-noise-trained models (`acc_A1offN.pt`, `pfvr_officialN.pt`; `docs/WINNING_MODEL_TECHNICAL_DOCUMENTATION.md` §12) are the starting point for the real-world tests, because real hand tracking will also be imperfect.

**What we don't know:** whether the system works on a **real** shirt, with a real camera, real light and real hands. Every number so far comes from rendered simulation.

**Why more simulation work is not enough:**
- The accuracy rounds since 9 Dec gave a small win at best: the plain-camera depth fix, about −3.4%. Better motion models, non-crossing, the corrector, ensembles, settle mode and hand-tracker tuning on renders all failed. They point to an information limit, not a missing trick.
- The remaining gains are worth 0.1–0.2 cm on a simulated benchmark. No customer decides on that.

**Two extra benefits of real recordings:**
1. They are **training data we own** (licence-clean). Today's models are trained on CLOTH3D-derived data, which is non-commercial.
2. They let us adapt the models to real cloth: **pretrain in simulation, fine-tune on real data.**

## 2. Strategy in one line
The simulated T-shirts are the **foundation**: general cloth behaviour, folds, layers. Real recordings **adapt** the models to real fabric, lighting, cameras and hands, and give the honest test.

## 3. Staged investment (keep the risk small)

### Stage A: phone-only feasibility (about Rs 1,000–1,500)
**Buy:**
- plain white cotton T-shirt (×2);
- the marker print (print shop, or iron-on transfer paper for cotton);
- white cotton gloves;
- fabric markers for the fingertips.

**Cameras:** your phone(s), used as webcams (e.g. DroidCam).

**System mode:** plain camera with software depth, the setting adopted on 10 Dec. In simulation: 3.13 / 3.67 cm on test_all.

**Questions it answers:**
1. Does the system follow a real shirt at all (visible points)?
2. Do marker detection and glove detection work on real video?
3. Are the hidden-point estimates plausible when checked at reappearance?

**Go / no-go for stage B:** decided after looking at the stage A results. No numeric threshold is set yet; I will propose one once marker detection works.

### Stage B: depth camera rig (about Rs 9,500 more)
Items and prices: `reports/Shopping list - real cloth test rig 2026-12-10.md`.
- **Main camera:** stereo GXIVISION LSM22100, 4.2 mm, Rs 5,314. It goes about 1–1.2 m overhead on a JMARY KP-2207 tripod with a horizontal arm (Rs 2,790), plus a 5 m USB extension (Rs 590).
- **Support cameras:** two cheap webcams or two phones, low at the table sides, 30–45° up. **Used only to check answers, never fed to the system.**
- Ring light; dark table cover.

**Question it answers:** how close real accuracy gets to the depth-camera numbers (2.2–2.5 cm in simulation).

## 4. Recording protocol
- **Shirt:** ArUco codes about 2.5 cm, every 4–5 cm, about 100–150 per side, with **different code sets on the front and back**; small plain dots in between as stereo texture.
- **Gloves:** thumb and index fingertip coloured, **left green, right magenta**.
- **Calibration** (once per camera setup, about 15 min):
  - a printed checkerboard seen by all cameras;
  - one photo of the empty table (table distance).
- **Sync:** a phone flash or a clap at the start of each recording, plus timestamps.
- **Folds:**
  - 10–30 s each;
  - vary the fold style (halves, thirds, sleeves first), the speed (slow / normal) and the start (flat / crumpled);
  - keep the lighting fixed at first, vary it later.
- **Amount:** stage A, about 10–20 folds; stage B, start with 30–50 folds and grow to a few hundred over time.
- **Held-out test set from day one:** 20–30% of folds, chosen by **recording session** (not random frames), never used for training or tuning. Later add a **second shirt** that is only ever tested on.

## 5. Ground truth from the recordings

| What | How | Limits |
|---|---|---|
| Visible marker positions | detected in the main stereo camera, 3-D from stereo | marker identity from the code |
| Hidden-from-main markers | triangulated from the support cameras where they see them | points hidden from **all** cameras have no label; they are excluded, not guessed |
| Hidden markers (any rig) | position at **reappearance** vs our estimate just before | delayed check; still informative |
| Grasp points | glove fingertip colour blobs, 3-D from stereo | grasp timing must be classified (hand near vs gripping) |

## 6. What each model learns from real data (fine-tuning)

| Component | Trained now on | Fine-tune on real data with | Notes |
|---|---|---|---|
| Motion model (ParticleFormer, ~0.44 M params) | VR-Folding sim (official_train) | marker trajectories + glove grasp points | markers become the tracked particles; start from the sim weights, small learning rate |
| Hidden-state model v2 (~0.58 M params) | VR-Folding sim + real-tracker replays (rendered) | real tracker outputs on real video, labels from markers seen by any camera | loss only on labelled points; keep the A1 recipe (half tracker claims, half clean) |
| Hand tracker | rendered arms (v1) | real gloves | the render-specific failure modes (vertical arms near the camera) disappear |
| Depth | rendered / Depth Anything / stereo | stereo calibration only | no learning |

**Recipe** (each step under the same pre-set-rule discipline as in simulation):
1. **Baseline:** run the simulation-trained system unchanged on the held-out real test folds and record the numbers.
2. **Fine-tune** each model on the real training folds: start from the sim weights, mix real and sim samples so the models don't forget, select on a real validation split.
3. **Re-test once** on the held-out real folds: baseline vs fine-tuned, paired per fold.
4. **Report:** mean error, A3 / A5, wrong layer, hidden-point error (labelled points only), plus failure cases.

**Expected data need:** our models are small, so tens of folds may already help and a few hundred should be solid. *This is an estimate to verify, not a measured result.*

## 7. Software to build while the parts ship (about 3–4 days)
1. A capture script: stereo + 2 support cameras, timestamps, locked exposure and white balance.
2. Calibration: per-camera lens parameters, plus the relative positions of all cameras.
3. Stereo depth: OpenCV SGBM.
4. Detectors: ArUco shirt markers (with layer from the code set), glove fingertips.
5. A real-recording adapter into the SDK (units, template from the first frame, cloth / table separation).
6. Scoring: visible, hidden (support cameras), reappearance.
7. Fine-tuning scripts for both models, with real + sim mixing and held-out splits.
8. Printables: marker sheets (front / back), the glove colour guide, the checkerboard, a one-page recording guide.

## 8. Risks and how we handle them

| Risk | Handling |
|---|---|
| The system works much worse on real cloth | Expected to some degree; that is what stage A measures cheaply. Fine-tuning is the planned answer. |
| Overfitting to one shirt | Held-out sessions; later a second test-only shirt; mix in sim data while fine-tuning. |
| Stereo camera faulty (no reviews, no warranty) | Test on arrival; 14-day return. |
| Laptop memory (15 GB RAM) | One heavy job at a time; compressed video (MJPEG); resumable scripts. |
| Licence | Real recordings are ours; long-term, retrain with sim data from licence-clean garments plus real data. |
| Fooling ourselves | Pre-set rules before every test; held-out real data opened once per finalist; the same leak checks as on 10 Dec. |

## 9. Decisions needed from you
1. Buy the stage A items (about Rs 1,000–1,500)?
2. After stage A: buy the stage B rig (about Rs 9,500)?
3. A print shop or iron-on paper for the markers?
