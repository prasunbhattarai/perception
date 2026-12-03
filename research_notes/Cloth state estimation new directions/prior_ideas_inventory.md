# Inventory of every research idea in the project, with measured outcomes

**Date:** 3 Dec 2026. **Scope:** an internal document review only, with no web search and no new runs. It covers the 12 top-level plans and reports, the 4 files in `reports/` and the 10 top-level files in `research_notes/`. The folder "Cloth state estimation new directions/" was excluded, apart from this file.

**Method.**
- Seven parallel reading passes extracted every idea, number and contradiction from the source files, reading each file in full and in chunks. Their notes were then merged and deduplicated here.
- `DEEP_RESEARCH_REPORT.md`, the latest synthesis, was also read directly.
- Numbers are quoted as written in the source, with the file and section.
- Where a source gives no section heading, the nearest label is used ("Step 4", "§11", "Fact 3").

**Units.** Errors are in particle spacings (1 spacing ≈ 4.1 cm on VR-Folding T-shirts; `deep_vrfolding_sota.md` §1.1), unless stated. "Headline" means the median over episodes of the per-episode hidden error.

## File keys

| Key | File |
|---|---|
| PL | `PLAN.md` (26–29 Nov; research phases P1–P6 §5a–5l, harness Phases 1–4 §6–9) |
| IR | `INNOVATION_ROADMAP.md` (26 Nov; ideas O1–O20, N1–N4) |
| IP | `IMPLEMENTATION_PLAN.md` (26 Nov plan; factors F1–F12; "Status (27 Nov)" table updated to 29 Nov) |
| P4 | `PHASE4_PLAN.md` (29 Nov; §13–14 results) |
| P5 | `PHASE5_PLAN.md` (29 Nov–1 Dec; §11 results) |
| PR | `PROJECT_REVIEW.md` (1 Dec) |
| REP | `REPORT.md` (26 Nov, Phase 0 investigation report) |
| BL | `RESEARCH_BACKLOG.md` (29 Nov, addendum 2 Dec) |
| RM | `ROADMAP_TO_PHASE7.md` (1 Dec) |
| SDK | `SDK_DESIGN.md` (2 Dec) |
| NSP | `NEXT_STEPS_PLAN.md` (1 Dec, status line 2 Dec) |
| NSR | `NEXT_STEPS_RESULTS.md` (2–3 Dec) |
| RES | `reports/Cloth hidden state estimation research.md` (undated, round 1, ≤ 29 Nov) |
| MATH | `reports/Cloth hidden state math deep dive.md` (undated, round 2, ≤ 29 Nov) |
| SYN | `reports/Hidden state of deformable objects research synthesis.md` (29 Nov; merges RES and MATH) |
| LD | `reports/Learned dynamics for hidden cloth.md` (29 Nov) |
| DRR | `research_notes/DEEP_RESEARCH_REPORT.md` (3 Dec, latest synthesis) |
| LCO | `research_notes/lit_cloth_occlusion.md` (3 Dec) |
| LFT | `research_notes/lit_filtering_theory.md` (3 Dec; written without web access) |
| LGT | `research_notes/lit_generative_and_trackers.md` (3 Dec) |
| SFT | `research_notes/deep_sft_isometry.md` (3 Dec; appears truncated, see Contradiction 30) |
| SOTA | `research_notes/deep_vrfolding_sota.md` (3 Dec) |
| VER | `research_notes/verification.md` (3 Dec) |
| CA | `research_notes/clothatlas_2610.16293.md` (2 Dec) |
| FNF | `research_notes/flatnfold_data_request.md` (undated, unsent draft) |

**Chronology.**
1. 26 Nov: REP, PL §1–5l, IR and IP.
2. 27 Nov: Phase 1 calibration.
3. 27–28 Nov: Phase 2 factorial screen.
4. 28–29 Nov: Phase 3 physics.
5. 29 Nov: Phase 4 label-free observation, then RES, MATH, SYN, LD and BL.
6. 29 Nov–1 Dec: Phase 5 (5a, 5d).
7. 1 Dec: PR, RM and NSP.
8. 2 Dec: NSR Steps 0–2f, real cloth and the Step 4 diagnostic; SDK.
9. 3 Dec: NSR Step 4 follow-ups and the multi-model ensemble; LCO, LFT, LGT, SOTA, SFT, VER and DRR.

**Protocol names.**
- PR and P4 say "VR flat start" and "VR half-folded". NSR and DRR say "VR start" and "VR-mid" (tracking starts at 40% of the video, DRR header).
- These are the same two protocols, although no file states the mapping explicitly.

---

## 1. Master table of distinct ideas (156 entries)

**Status vocabulary** (as the project recorded it):
- **adopted**: in the default or the SDK.
- **rejected**: tested and closed.
- **failed go-check**: a pre-written go rule was not met, so the idea was not built.
- **passed go-check / passed**: met its pre-written rule.
- **parked**: tested, or partly tested, and set aside.
- **superseded**: replaced by another design.
- **untested**: proposed and never run.
- **planned**: scheduled but not run.

### 1A. Core architecture, graph and topology

| ID | Idea | Problem targeted | Where proposed | Tested? | Script / result file | Measured outcome (file, section) | Status | Reason given |
|---|---|---|---|---|---|---|---|---|
| A1 | ParticleFormer (PF) learned transformer dynamics as the filter transition | expressive motion model | PL §2.1; REP §2.2 | yes | `experiments/pf_sim.py`; PL §5b/5f/5i | DOT 5-step: "PF faithful (MSE, no velocity) \| 0.130 \| 0.436", "roughly as good as 'hold'" (PL §5b); sim "0.083 \| **0.300**", "cuts 5-step error by about 40%" (PL §5f); VR "0.147 \| 0.432" (PL §5i) | adopted (sim and VR backbone); not better on DOT | "Decision point reached: ParticleFormer does not beat the Hu transition on DOT" (PL §5b); only "5 training sequences" |
| A2 | Hu et al. EKF with corner "grippers" (faithful reproduction) | reference filter | PL §1, §5a | yes | `experiments/hu_ekf.py`, `results/hu_ekf.json` | "Hu faithful (CČC-EGD, hidden Q ×0.5) \| 0.247 \| 0.470 \| 0.96 \| 0.91" (PL §5a); full-length DOT mean 0.297 (PL §8) | adopted as the DOT reference | "best and best-calibrated method so far" on DOT (PL §5a) |
| A3 | Smaller process noise Q for hidden nodes (Hu) | calibration | PL §2.3 called it "Our main contribution target" | yes | as A2 | uniform Q "0.247 \| 0.470 \| 0.57 \| 0.96" vs faithful NEES/3 0.96 (PL §5a) | accepted (earlier critique withdrawn) | "My earlier claim that this choice was 'backwards' was wrong" (PL §5a) |
| A4 | Hu non-manifold / false-edge detection from motion (Eq. 4.17); online graph update | false cross-layer edges | PL §5d(b); IR O14(i); REP | yes | `experiments/p5_ccc.py` | node a₁=0.3: true edges kept 73%, false kept 31%; a₁=0.5: 94% / 55%; edge-level 84% / 28% (PL §5d(b)) | not adopted | "trades away true edges. It needs motion. Top-down CČC is better without any motion" |
| A5 | Pilot constant-velocity KF + graph prior + inextensibility | baseline filter | PL §5 pilot; REP | yes | `pilot_filter.py` | "CV + graph + inextensibility (pilot best) \| 0.262 \| – \| 2.14 \| 0.74"; "Inextensibility gives a 4× lower hidden error; the filter is over-confident" (PL §5a) | superseded | over-confident (NEES/3 2.14) |
| A6 | Damped-velocity (E2) transition inside the EnKF | motion model | PL §5b/5g; REP | yes | PL §5g | "E2 damped + EnKF [CČC] \| 1.632 \| 8.65 \| 33.8 \| 0.35"; "The damped-velocity EnKF diverges" (PL §5g) | rejected | "Velocity computed from noisy members blows up; this is a known pitfall" |
| A7 | EKF with autodiff Jacobian of the learned model | nonlinear filtering | PL §5; REP | yes | `pf_ekf.py` | "It works but takes 1–2 s/frame" | superseded by the EnKF | too slow |
| A8 | Ensemble Kalman filter (32 → 48 members, no Jacobian), stochastic perturbed-observation | filter | PL §3; IP §6.1 | yes | — | standard from P6 on | adopted | — |
| A9 | Graph-geodesic Gaspari–Cohn covariance localisation (plus graph-correlated process noise) | spurious long-range correlations | PL §5g; REP; RES DA section | yes | PL §5g | "D CČC + PF + EnKF \| 0.438" vs "B PF + EnKF (no topology) \| 0.596"; "without it the EnKF diverged (hidden error 1.4)"; "The graph is essential" (PL §5g) | adopted | RES: "graph-geodesic localisation is the right choice and probably explains why your oracle runs work" (an inference, not a test) |
| A10 | CČC graph (Hu) instead of a kNN graph | false cross-layer edges | PL §2.2, §5c–5j; REP | yes | `experiments/vrf_ccc_tune.py`, `results/vr_ccc_tune.json` | sim Hu-EKF "CČC, h = 0.5 \| 0.567" vs kNN 0.656, 74% wins, p < 1e-4 (PL §5d(c)); VR after a fair retune: start kNN 0.709 vs CČC 0.732 (p 4e-6), mid 0.819 vs 0.849 (p 6e-5) (PL §5j) | conditional: CČC on sim, kNN on VR | "CČC is beneficial only when the layer gap is clearly larger than the depth noise" (gap ≈ 0.9 sim vs ≈ 0.16 VR) |
| A11 | F10 automatic graph choice (per dataset, chosen on validation) | graph selection | IP F10; IR O15; PL §7 | yes | `studies/phase2_*` | main effect "−23.2% (86%) * \| 0 \| 0 \| **keep**" (PL §7a) | adopted | equals kNN on VR |
| A12 | O15 per-region gap-vs-noise graph selection | graph selection | IR §2.4 | no | — | — | untested (only the per-dataset version built) | — |
| A13 | O14 online evidence-driven topology (motion pruning, depth-order pruning, learned VCD edges) | wrong edges | IR §2.4; IP F10 | no | — | — | untested | — |
| A14 | O16 attention weights as the localisation graph | localisation | IR §2.4 | no | — | — | untested | counter-evidence: "distance-based tapering is hard to beat (arXiv 2508.18299)" |
| A15 | Template surface-graph localisation and correlated noise (instead of a kNN on 3-D first-frame positions) | kNN links across layers on half-folded starts | NSP §2.5, Step 4; NSR "What Step 4 established" | no | — | — | untested; named "the remaining lever" (NSR, 3 Dec) | "On half-folded starts a kNN graph can link points across layers. Cheap to test" (NSP) |
| A16 | Geodesic attention bias inside ParticleFormer (−λ·geodesic, plus LD's template (u, v) identity) | attention across folds / wrong layer | PL §2.2 (H-CČC); LD #5; P5 §11 | yes (Phase 5) | P5 §11 | "VR start +0.3%, VR-mid +2.2%; sim −11.9%" (P5 §11); PR "sim −12%, VR no gain" | rejected for VR; parked as a sim-only preset (BL) | "VR is the headline metric"; LD had predicted "WL −10 to −25%" |
| A17 | Linear "corner model" (least squares from held corners) / pseudo-actions from held corners (DOT) | DOT motion input | PL §2.3, §5b | yes | PL §5b/5k | "a linear map from the displacements of corner vertices 0 and 14 explains R² = 0.45–0.91"; 5-step "0.278" (best on DOT P2), "0.293" with 20 sequences | adopted for DOT (pseudo-actions) | — |
| A18 | PF loss Chamfer+Hausdorff vs MSE | training loss | PL §5b; REP §2.2; LD | DOT only | PL §5b | CD+HD "0.127 \| 0.478" vs MSE "0.130 \| 0.436" | MSE used | not trained in sim |

### 1B. Calibration, uncertainty and honesty

| ID | Idea | Problem | Where proposed | Tested? | Script / result | Measured outcome (file, section) | Status | Reason |
|---|---|---|---|---|---|---|---|---|
| B1 | Calibrated Q from training residuals + NEES-matched scaling (H-CAL) | over-confidence | PL §2.3, §3 | no (in this form) | — | — | superseded by B2–B4 | — |
| B2 | Post-hoc covariance scaling (global and per-τ-bin) | coverage | PL §5l | yes | `experiments/calibrate.py`, `results/calibration.json` | sim/VR → 0.95–0.96; DOT "0.69 ✗ \| 0.68 ✗"; "τ-bins help a little on VR (0.117 → 0.101)" (PL §5l) | superseded | fails on DOT (validation sequences leaked into PF training) |
| B3 | Quantile recalibration (Kuleshov 2018) | coverage | PL §5l Update | yes | `results_calibration2_log.txt` | "VR: calibration error 0.003–0.008, down from 0.16–0.30; SIM: 0.035–0.040"; DOT held out "still fails: 95% → 0.74" | adopted as the offline reference | needs ground truth |
| B4 | O5/F3 online ACI from re-observation events | label-free calibration | IR O5; IP F3; PL §6 | yes | `studies/phase1_calibration.py`, `perception/calibration.py`, `studies/results/phase1.json` | cov95 SIM kNN ".94 (.021)", VR-start kNN ".95 (.008)", VR-mid kNN ".94 (.032)"; DOT kNN ".68 (.221)" (PL §6) | adopted for sim and VR; "H1 rejected" on DOT | DOT: "Label starvation … about 20 updates in total", drift "0.99 → 0.11–0.31" |
| B5 | ACI warm-start; ACI-τ (binned by time hidden) | ACI variants | PL §6 | yes | as B4 | ACI-τ VR-mid kNN ".94 (.009)"; warm-start DOT kNN ".77 (.141)" | ACI-τ default on VR-mid; warm-start best on DOT but fails | — |
| B6 | Conformal PID | online calibration | IP F3; IR O5 | no | — | — | untested | — |
| B7 | F4 heteroscedastic process noise (built as noise growing with geodesic distance to visible cloth, b = 0.5) | under-dispersion of far-hidden points | IR O6; IP F4; PL §7 | yes | Phase 2 factorial | main effect "+1.3% * \| −1.2% * \| +0.5% (n.s.) \| **keep** for honesty"; raw cov "49% → 56% / 67% → 82%" (PL §7/7a) | adopted | honesty; the planned learned q(τ, d, ‖u‖) head was never built |
| B8 | Revised growth law σ² = σ_b² + σ₀²d² + κd³ (cubic), with a hole/flap switch | wrong shape of uncertainty growth | MATH #12; SYN #12; BL #12; P5 §3 5a | partly | P5 §11 5a pilot | built as "Growth p = 2": "−0.7% (n.s.) / 0.954 \| −0.7% (p = 0.017) / 0.950 \| −1.5% (p = 0.008) / 0.941" (sim / VR start / VR-mid) | adopted (as exponent 2; cubic never built; hole/flap switch untested) | H5.6 never explicitly scored |
| B9 | Gate-independent ("appearance-only") calibration labels | MNAR selection by the χ² gate | MATH #4; SYN #4; P5 5a | yes | P5 §11 | "Appearance-only calibration \| ±0% / 0.954 \| ±0% / 0.950 \| ±0% / 0.936" | adopted | "change nothing measurable at 80% re-identification, but they are the theoretically correct choice" |
| B10 | 1/π-weighted conformal + ACI with a reveal-propensity model fitted in sim (SCRC; 5c; NSP Step 3 IQT update) | DOT coverage 0.61–0.67 | RES Proposal 4; MATH #5; SYN P4; P5 5c; NSP Step 3 | no (project); a note simulation only | — | note simulation "84.3% ± 0.6% at a 90% target; 1/π-weighted 90.2% ± 0.5%" (MATH; not project data) | planned / untested | expected "DOT cov95 ≥ 0.85 (from 0.66)" (P5) |
| B11 | Prior-only flag / contract for never-seen particles | honesty for never-seen layers | RES P4 step 5; MATH #1 ("Could solve (the honesty contract, not accuracy)"); NSP Step 6; SDK | no (design only) | — | — | planned (SDK `"never_seen"` flag) | "Weighted conformal gives no guarantee where π = 0" (MATH) |
| B12 | Finite-ensemble reference for NEES/NIS (3.347; 92.3% coverage at nominal 95%) | honest reporting | MATH #37; SYN #37; BL | yes (reporting) | — | "explains only about 3 points of your 28–34-point coverage shortfall on DOT" (MATH) | adopted as a reporting fix (BL: "applied in Phase 5 tables") | — |
| B13 | Proper-score suite (stratified rank histograms, fair CRPS, energy/variogram scores) | calibration diagnostics | MATH #38; BL #38 | no | — | — | untested | — |
| B14 | Re-observation surprise-rate monitor; Desroziers R; NIS monitors; Γ-sensitivity curve; AR(1) effective sample size | catch wrong-layer associations that keep NIS healthy | RES P4; MATH; SYN §5 | no | — | — | untested | — |
| B15 | Truth-based coverage metric (raw ellipsoid coverage of true hidden positions) | honest metric | NSR Step 2e | yes | NSR Step 2e | "even with the simulated tracker the raw (un-calibrated) coverage of true hidden positions is only 0.53–0.68. The 0.95 figures come from the ACI calibration step" | adopted as a metric | — |
| B16 | Uncertainty re-tune (less spread; growth b ×0.25–0.5) | over-wide spread | PR Phase 5; BL Parked | yes | — | "sim up to −8.5% on validation; VR flat start no gain" (PR) | parked as a sim/VR-mid preset candidate (Phase 6) | validation only |
| B17 | Process-noise re-tune per model (rule 0d; ×0.5 vs current) | noise mismatch | NSP §2.1, Step 0d | yes | NSR §5 | VR-mid more-data model ×0.5 "0.656 (−7.0%)" (simulated tracker); with GRF, "current noise beats ×0.5: VR-mid 0.672 vs 0.702, VR start 0.640 vs 0.685" (NSR Step 1) | adopted (current noise with real trackers; SDK) | — |
| B18 | SDK honesty report (re-observation coverage plus truth-free checks: outline, in-front, reappearance vs hold-last) | real-data honesty | SDK | no | — | — | planned | "observation-based cov95 is contaminated by tracker errors" |
| B19 | Tangential null-space guard / 5a "tangent guard" (silhouette and geometric matches may move a particle only along the normal until confirmed) | in-plane slips, honest tangential uncertainty | RES Proposal 3; MATH #10; SYN P3; P5 5a | yes (5a form) | `studies/phase5_tune.py` | "the tangent guard made VR-mid 4% worse (3, 5 and 10 frames) and is **rejected**" (P5 §11) | rejected | no reason beyond the number; MATH had predicted "Large for honesty, small for accuracy" |

### 1C. Constraints and observation-side rules

| ID | Idea | Problem | Where proposed | Tested? | Script / result | Measured outcome | Status | Reason |
|---|---|---|---|---|---|---|---|---|
| C1 | F1 free-space as a depth push (sparse or dense) | hidden points in front of the surface | IR O1 (bet 1); IP F1; PL §7 | yes | Phase 2 validation | "F1 sparse depth push (best) \| 0.492 \| 0.860 \| worse"; "dense depth, m = 0.6 \| 0.533 \| 0.861 \| worse (+10% / +1%)" (PL §7) | rejected | "81% of the hidden-particle squared error is lateral (xy); only 19% is in depth"; "corrects the wrong direction" |
| C2 | F1 free-space as a silhouette rule (hidden points stay inside the visible outline) | hidden points outside the cloth outline | PL §7 | yes | Phase 2 factorial | "F1 dense silhouette \| 0.468 (−3.4%) \| 0.824 (−3.0%) \| selected"; main effect "−2.9% (win 84%) * \| −2.1% (87%) * \| −1.7% (84%) * \| keep" (PL §7a) | adopted | "'Occlusion is information' works in its silhouette form" |
| C3 | F1 hinge pseudo-observation variant (per-member projection or hinge) | free space | IP F1 | no | — | — | untested | — |
| C4 | F2/O4 depth-order (layer) graph cut: zero localisation between a hidden particle and the visible particle covering it | cross-layer updates | IR O4; IP F2; PL §7 | yes | Phase 2 | main effect "+0.7% * \| +0.2% * \| +0.4% * \| **drop**" (PL §7a) | rejected | "corrects depth, but the error is lateral" |
| C5 | F12 "can't-stretch" inextensibility pseudo-observations | hidden drift | PL §5a; IP F12 | yes | PL §5a, §7a, §8 | DOT "Hu + inext (σ_l = 0.05) \| 0.237 \| … \| 8.74 \| 0.22" (over-confident); Phase 2 main effect "+11.2% * … \| −6.5% * \| +5.8% * \| situational"; on top of physics "redundant and hurts honesty (VR ACI cov95 0.79–0.87)" (PL §8) | situational (simple-fold preset only); dropped under physics | σ_l fix ("σ_l ≈ 0.15") promised for P3 but never recorded |
| C6 | Simple-fold preset (#22 = F1 + F4 + F10 + F12) | preset | PL §7a | yes | PL §7a | "−21.9% \| −6.2% \| +5.7% ✗ \| 0.93 sim only" | situational preset | worse on VR-mid |
| C7 | Phase 2 default trio F1 + F4 + F10 | default | PL §7a | yes | `studies/phase2_trio.py`, `phase2_trio.json` | "0.402 / −12.9% / 58% \| 0.690 / −3.3% / 70% \| 0.714 / −3.7% / 82%", ACI cov95 0.96 ×3 | adopted (Phase 2 default) | — |
| C8 | F5 robust adaptive inflation of the observed components (built instead of a Student-t update) | outliers | IP F5; PL §7 | yes | Phase 2 | main effect "−1.0% * \| +1.9% * \| +1.0% * \| **drop** (also causes divergence)" | rejected | "All divergences (7 episodes in total) occurred in configs with F4 and/or F5" |
| C9 | O7 Student-t / heavy-tailed EnRF ensemble update | outliers, multi-modality | IR O7; IP F5 | no | — | — | untested (C8 is a different mechanism) | — |
| C10 | Reachability safety cap ("1.3 × the cloth surface distance + 1.5") plus `reach_observed` safety net | blow-ups | PL §8; P5 5a | yes | PL §8; P5 §11 | removes blow-ups "up to 1e18"; ground-truth violations "0.000–0.007%"; safety net "1 of 1 fixed, no healthy episode changed > 5%" (P5) | adopted | — |
| C11 | Reach cap as an exact intersection of all visible balls with (1+ε) from measured strain | tighter bound | MATH #28; BL #28 | no | — | — | untested ("Small") | current cap is "a correct, conservative necessary condition" (MATH) |
| C12 | Hu-style physical inequality constraints (table plane, no self-intersection, constrained Kalman gain) | physical validity | PL §3 (H8) | no | — | — | untested | — |
| C13 | 5b-0 "under-surface" depth rule (covered hidden particles kept ≥ h below the visible surface) | wrong layer | P5 §11 | yes | `studies/phase5_under_surface.py` | "VR-mid: +7% at h = 0.2, +20% at h = 0.6; VR start: +5% / +24%; sim: +9% at h = 0.2" | rejected | "wrong-layer error is mostly sideways (≈ 1.1 along the surface vs ≈ 0.67 across it)" |
| C14 | Tether-to-visible projection ‖x_i − x_j‖ ≤ g_ij (cloth cannot stretch) | wrong layer | NSR Step 4 option 2; SFT §1.3 | yes (oracle headroom) | `studies/step4_tether.py` | "VR-mid \| 0.818 \| 0.782 \| −4.4%"; "VR start \| 0.878 \| 0.813 \| −7.4%" (mean over particle-frames, TRUE visible positions) (NSR) | failed go-check (≥ 6% on VR-mid); not built | "a particle placed on the other layer of a fold is about as close to the visible cloth as its true position" (NSR); "hidden cloth is slack" (DRR Fact 4) |
| C15 | Side-memory non-crossing constraint (CDCPD2 eq. 23) per member | layer crossing | LCO Rank 1; DRR §6 | go-check only | `studies/research_cross.py`, `research_cross.json` | crossed estimates carry "36%" (VR-mid) / "37%" (VR start) of wrong-layer error and "22%" / "23%" of ALL hidden error (DRR §6) | passed go-check (≥ 30% of wrong-layer error); rank 3 to build | "check attributes the crossing to the final state; it does not prove the crossing happened during the hidden stretch" (DRR §6) |
| C16 | "Would have been seen" visibility rule with a thickness margin | estimates lying on the visible layer | LCO Rank 5; DRR #15 | go-check only | `studies/research_cross.py` | wrong-layer estimates on a visible layer: "17% (mid) / 24% (start); go ≥ 30%" (DRR §4 #15) | failed go-check; not built | — |
| C17 | Real-camera free-space constraint: (a) outline → nearest cloth pixel; (b) push behind along the camera ray | real data, tilted camera | NSR "Real cloth, round 2"; BL 2 Dec | yes, 2 rounds | `perception/data/real.py RealCameraConstraint` | "(a)+(b) \| 2/5 folds \| 4/5"; "(b) only \| 1/5 folds \| 4/5"; "final shape becomes more plausible (p90 −40%)" | rejected (rule 2) | "camera looks ~60° from vertical, so a push along the camera ray moves a particle mostly sideways" |
| C18 | Free-space push along gravity / the local surface normal (instead of the ray) | as C17 | NSR round 2; BL | no | — | — | untested ("Backlog") | — |
| C19 | Virtual top-down depth image from the real point cloud | tilted-camera depth rules | NSR round 1 verdict | no | — | — | untested | — |
| C20 | P⁻¹-metric constraint projection (instead of the mass-metric PBD correction) | calibration | MATH #16; BL #16 | no | — | — | untested ("Small–moderate") | "PBD correction currently shrinks spread in the wrong directions" (BL) |
| C21 | In-contact / free mixture instead of clamping | calibration near contact | MATH #17; BL #17 | no | — | — | untested | — |

### 1D. Dynamics and the motion model

| ID | Idea | Problem | Where proposed | Tested? | Script / result | Measured outcome | Status | Reason |
|---|---|---|---|---|---|---|---|---|
| D1 | F6 physics-only backbone (GPU PBD, 48 members, CUDA graph) | motion model | IP F6; PL §8 | yes | `perception/filters/pbd.py` | VR "+66% / +76% worse"; sim + F7 0.130 (−67.7%), marked "upper bound … not a real-world claim" (PL §8) | rejected on VR; preset only for calibratable cloth | "Real garment physics is unknown, so physics only helps as a referee" (PR) |
| D2 | Hybrid transition: PF predicts, physics referees, blend α = 0.6 | motion model | PL §8; IP F6 | yes | `HybridTransition` | "sim 0.402 → 0.231 −42.5%, p 2e-37"; VR flat start "0.690 → 0.644 −6.7%"; VR half-folded "0.714 → 0.686 −4.0%"; DOT "0.376 → 0.283 −24.8%"; "zero blow-ups across 637 full-set episodes" (PL §8) | adopted | "alpha 0.6 and 1.0 are similar, and 0.6 is better calibrated on VR" |
| D3 | F7 material estimation (per-member stiffness, damping, gravity; evolutionary copying) | unknown material | IP F7; PL §8 | yes | PL §8 | DOT physics + F7 "0.278 (−26.0%, 2/4)", mean 0.300 vs Hu 0.297; "F7 with the hybrid on VR won only 40% of episodes" | adopted with physics-only; rejected with the hybrid | 60-episode pilot |
| D4 | Learned residual on PBD / per-particle learned or annealed blend weight (replace the fixed 60/40) | blend is "unbenchmarked" | IR O10/N2; IP F6 L3; RES; MATH #20; LD #8; BL #20 | no | — | — | untested; RM excludes "learned physics correction" from Phase 6 | — |
| D5 | Blend sweep α ∈ {0.3, 0.6, 0.9} with per-layer gating | wrong-layer averaging | LD #1 | no | — | — | untested | LD: "WL −5 to −15% if exp 0 shows gap-sitting" |
| D6 | More training data (learning curve 40/80/161, then 742 VR T-shirt videos, 672 without dev) | motion-model error | PL §8; LD #15; P5 §11; NSR §5–6 | yes | `studies/results/phase3_learning_curve.json`; `studies/phase5_data.py`, `phase5_pilot_data.py` | learning curve "161 \| 0.417 \| 0.667 (−1.4% vs 80) \| 0.731 (−1.7%)" (PL §8); 742 finals "VR-mid 0.693 → 0.674 (−2.7%, p = 6×10⁻⁸); VR start 0.659 → 0.597 (−9.4%, p = 3×10⁻²⁷)" (NSR §6) | adopted (672 no-dev model is the reference) | the earlier "flattens" conclusion "turned out wrong at a larger scale" (PR) |
| D7 | 5d velocity input to ParticleFormer (previous-frame velocity) | motion-model error | P5 §11; LD #11 | yes | `studies/phase5_dynamics.py`, `phase5_final_d.py` | finals VR start "0.659 (−4.7%) … 2.1e-12 \| 0.966"; VR-mid "0.693 (−6.7%) … 5.5e-12 \| 0.957"; sim "0.232 (−14.8%) … 4.7e-18" (P5 §11) | adopted | "largest real-garment gain since Phase 0"; fixed bug "the PFS filter transition never passed velocity" |
| D8 | Filter-matched training input noise (0.05 / 0.1) | train/test mismatch | LD #2; P5 §11 | yes | `studies/phase5_dynamics.py` (8 + 8 val) | noise 0.1 "0.440 / 0.644 / 0.737" vs retrained "0.449 / 0.675 / 0.736"; velocity + noise 0.1 "0.428 / 0.626 / 0.727 vs 0.424 / 0.624 / 0.718" | rejected ("No VR gain", PR) | "Retraining alone moves results by about 3% … so smaller differences are noise" |
| D9 | Longer unroll curriculum (10-step) | compounding error | LD #3; P5 §11 | yes | as D8 | "10-step unroll, noise 0.05: 0.449 / 0.697 / 0.771" | rejected | "No VR gain" (PR); LD had predicted −5 to −10% |
| D10 | Occlusion-masked, hidden-weighted loss | hidden-point error | LD #4; P5 §11 | yes | as D8 | "hidden-weighted loss, noise 0.05: 0.444 / 0.644 / 0.797" | rejected | "No VR gain"; unclear whether the masked self-feeding was included (C) |
| D11 | Sim pre-training + VR fine-tune | data | P5 §11 | yes | P5 §11 | "lr 1e-3 VR-mid +5%, lr 3e-4 +10%" | rejected | "VR worse" (PR) |
| D12 | Filter-state (data-assimilation / Brajard-loop) training | train on the filter's own states | LD #12; P5 §11 | yes | `studies/phase5_assim.py` | "filter-state loss 0.064 → 0.056"; "VR start −1.5% median (wins 38%); VR-mid +3.1%" | rejected | "The bias is missing information, not missing training" |
| D13 | "See this frame" model (current-frame visible positions as input), applied as a hidden-only post-correction | use of current observations | P5 §11 | yes | `studies/phase5_see.py`, `phase5_see_oracle.py` | open loop "0.238 … vs 0.422 … −44%"; filter "VR start 0.608 (−2.5%) … VR-mid 0.642 (−10.5% median), mean −3.3%, wins 4/8"; oracle obs "VR-mid 0.651 → 0.551 (−15.4%)" (P5 §11) | parked, then superseded by D14 | "Both causes matter" (tracker errors, plumbing) |
| D14 | Step 1b: see-model trained with tracker-like errors (miss 8.8%, jump 8.6%, false claim 20.7%, σ 0.029) | as D13 with real trackers | NSP Step 1; NSR Step 1 | yes | `studies/step1b_see_tracker.py` | open loop "0.161 vs 0.372 … −57%"; filter "VR-mid 0.672 → 0.677 (+0.7%, p 0.002)"; VR start "0.640 → 0.653" | rejected; "line is closed" (rule 2); SDK "failed twice in the filter" | likely causes "over-trusting noise model in training" and "post-correction plumbing (1d)"; "Neither is tested further" |
| D15 | 1c closed-loop / train-through-filter (AD-EnKF; 20–40-step horizon); O13; LGT R4 | train/test mismatch | IR O13; NSP Step 1c; LGT R4 | no | — | — | untested (line closed after 1b) | LGT guess "perhaps 3 to 8%" |
| D16 | 1d see-model as the motion step inside the blend (not a post-correction) | plumbing | P5 §11; NSP Step 1d | no | — | — | untested (line closed) | — |
| D17 | Tops as extra training data (Step 1a: 672 + 673 Tops) | data | NSP 1a | yes | `studies/step1a_tops.py`, `studies/results/step1a_tops.json` | "VR-mid current: 0.686 vs 0.670 (+2.4% …, p 0.047)"; VR start ×0.5 "+3.4%" (NSR) | rejected, "no second round" | "they appear to take capacity away from T-shirt motion" (not tested) |
| D18 | Tops-only motion model for top-like real garments | real-garment transfer | NSR real data | yes | `studies/real/train_tops.py` | "5/13 and 2/13 ✗"; moved rescoring "73% (11 folds)" vs T-shirt model 90% | rejected | "The Tops category model does not help" |
| D19 | Flattening-task shirts; other VR-Folding categories (trousers ~1,540, skirts ~460); pooled categories | data | NSP §3.1; PR §9 B; LGT | no | — | — | untested | — |
| D20 | Bigger / wider VR model | capacity | P5 §11; BL; NSP §5 | no | `studies/phase5_bigvr.py` (not run) | — | parked | "Only if it UNDERFITS … First run a fit check" |
| D21 | Rest (flat-garment) coordinates as motion-model input (2 rounds; round 2 with an explicit panel label) | identity / wrong layer | NSR Step 4 follow-ups | yes | `studies/step4_rest.py` | round 1 "VR-mid real: 0.649 vs 0.672 (−3.5%, better on 50%, p 1.0)", "VR start real: 0.660 vs 0.640 (+3.1%, p 0.04)"; round 2 "VR-mid real 0.659 (−2.0%, p 0.29)" | rejected (rule 2); both models later reused in E1 | "the one coordinate that separates them is ~0.03 after the 0.1 scale"; DRR: "identity is not the missing information" |
| D22 | Held (gripped) particle distance as motion-model input | carried cloth | P5 §11; NSR Step 4 option 1 | yes (+ oracle) | `studies/step4_held.py`, `step4_held_oracle.py` | "+4.0% to +4.7% (p ≤ 0.004)"; "VR-mid real tracker **0.675** vs reference 0.672" with true held particle | rejected | "the oracle shows a second round has no headroom" |
| D23 | Typed "other-layer" contact token / bias + layer-side loss | wrong layer | LD #6 | no | — | — | untested | — |
| D24 | Heteroscedastic variance head (Gaussian NLL) used as per-particle Q | calibrated forecast spread | LD #7 | no | — | — | untested | — |
| D25 | Stochastic / diffusion / flow-matching dynamics (MeshPriorDiT, UniClothDiff) | multi-modal forecasts | LD #13; NSP §3.1; LGT | no | — | — | untested ("Not now") | "No evidence the samples cover both layers; weeks of work" (NSP) |
| D26 | Grid head (PGND) | dynamics | LD #14 | no | — | — | untested | risk "Smooths across layers" |
| D27 | O12 equivariant backbone (EGNN/SEGNN/GMN) | dynamics | IR §2.3 | no | — | — | untested | — |
| D28 | F8/O11 hand-as-action from video (MediaPipe/HaMeR pinch) | action input | IR O11; IP F8 | no | — | — | untested | — |
| D29 | Motion-coherence kinematics for long-hidden particles (velocity interpolated from visible particles through a geodesic kernel) plus ClothCast rigid-carry | long-horizon drift | LCO Rank 4 | no | — | — | untested (LCO: "3–8%") | — |
| D30 | SPPT / tangential low-frequency Matérn noise growing with time hidden; RTPS/RTPP; resample-move | under-dispersion | LFT §5.2 | no | — | — | untested | "Adding zero-mean spread around a biased forecast does not move the member mean toward the truth" (LFT §5.3) |
| D31 | Perfect-motion floor test (replace the transition with true motion / hold-still) | diagnose the bottleneck | P5 §11 | yes | `studies/phase5_floor.py` | "perfect \| 0.320 (−52%) \| 0.381 (−46%)"; "hold still \| 1.337 (+102%) \| 1.370 (+92%)" (VR start / VR-mid, 60 eps) | diagnostic; "The motion model is the VR bottleneck" | — |
| D32 | Process-noise floor diagnostic (configs A–G, oracle observations) | what limits tracked points | NSP §2.1; NSR §2 | yes | `studies/diag_floor.py` | "C low process noise \| 0.148 \| 0.141"; "F C + oracle obs \| 0.077 \| 0.069"; "About 80% of today's 0.69 is motion-model error" | accepted finding | kills "Direction D (shape priors for tracked points)" |

### 1E. Ensemble forecasting and point reporting

| ID | Idea | Problem | Where proposed | Tested? | Script / result | Measured outcome | Status | Reason |
|---|---|---|---|---|---|---|---|---|
| E1 | Multi-model forecast ensemble (member i moved by model i mod 3: reference + 2 rest-coordinate models) | shared systematic drift | BL Parked (`model_mix`); LFT §5.2, §7 #2; DRR §5 | yes | `studies/phase5_mix.py` (1-episode smoke, earlier); `studies/research_mix.py` → `research_mix.json` | "VR-mid **0.620** \| 0.672 \| **−7.7%** \| 67% \| 0.0005"; "VR start **0.612** \| 0.640 \| **−4.4%** \| 71% \| 7·10⁻⁷" (DRR §5; NSR) | passed (dev 70 only); DRR rank 1 is to confirm on the 208-garment test sets | prediction "−1% to −4%"; pass rule "≥ 3% on VR-mid, p < 0.05, VR start not worse" |
| E2 | More diverse ensemble members (4–6 models: seeds, data orders, held-input model) | as E1 | DRR §10 rank 2; LFT | no | — | — | untested | predicted "further −1% to −4%" |
| E3 | Report the dominant member cluster instead of the mean | wrong layer when members split | NSR Step 4; DRR #1 | yes | `studies/step4_mode.py` | "VR-mid \| 0.672 \| 0.822 (+22.3%, better on 0%) \| 0.739 (+9.9%, better on 1%)"; VR start +17.0% / +7.9% | rejected | "the larger group is more often the wrong one, and averaging hedges"; DRR §3.3 calls the counts "anti-calibrated" |
| E4 | Per-particle geometric (spatial) median report (Weiszfeld) | Euclidean-loss-optimal report | LFT §3; DRR #6 | yes | `studies/research_diag.py` | "+1.6% (coordinate median +1.7%)" (DRR §4) | rejected | "ensemble not a calibrated posterior" |
| E5 | Oracle per-particle min(filter, hold-last) selector | ceiling of any selector | DRR #11 | yes | `research_diag.py` | "−1.8%" | ceiling; closed | — |
| E6 | Hold-last and blends λ·filter + (1−λ)·hold | hidden estimate | DRR #10; SFT Fact 1 | yes | `research_diag.py` | "+379% (hold); +269% / +168% / +71% (λ = 0.25 / 0.5 / 0.75)" | rejected | "cloth moves while hidden" (3.7 / 4.2 spacings mean displacement since last seen) |

### 1F. Observation models, trackers and re-identification

| ID | Idea | Problem | Where proposed | Tested? | Script / result | Measured outcome | Status | Reason |
|---|---|---|---|---|---|---|---|---|
| F1 | L1 unlabelled points + gated Hungarian association + non-rigid ICP | remove oracle labels | P4 §3, §14; PL §9 | yes | `perception/filters/observe.py`, `studies/phase4_tune_l1.py` | validation best "sim #5 0.588 … VR #6 0.962", "2.2× the oracle error on sim and 1.4× on VR" (P4 §14); pilot "0.521 / 2.26× … 0.849 / 1.19×" (PL §9) | rejected as default; "L1 remains the best measured option on DOT" | "whole patches slip by exactly one particle spacing" |
| F2 | L2 rendered-depth residual only | label-free depth | P4 §3; IP F9 (O2) | yes | PL §9 pilot | "1.067 / 4.62× / 0.32 \| 1.110 / 1.75× / 0.46 \| 1.259 / 1.77× / 0.56" | rejected | "Depth alone is provably blind to sliding along the sheet" |
| F3 | L3 depth + sparse identity anchors (5%) as ordinary EnKF observations | identity | P4 §3; IR O3 | yes | PL §9 | "0.778 / 3.37× / 0.91 \| 1.053 / 1.66× / 0.83 \| 1.200 / 1.68× / 0.80" | rejected | MATH: "Your anchors entered the EnKF as ordinary position observations, and Gaspari–Cohn localisation tapers their influence to zero" (inference) |
| F4 | Point tracks with simulated 80% re-ID (and 50%) | realistic identity | PL §9 | yes | `studies/phase4_*.py`, `phase4_final_table.txt` | finals "Sim, 80% \| 0.274 \| 1.19×"; "VR flat start \| 0.693 \| 1.08×"; "VR half-folded \| 0.746 \| 1.09×" (PL §9); perfect tracker "1.01–1.03×" | adopted (Phase 4 default) | "the tracker is simulated … a parameter, not a measured tracker" (PR) |
| F5 | Batched GPU member renderer (torch scatter-min, per-particle "on top" flags) | predicted visibility | P4 §5, §13 | yes | `perception/render.py` | "4.1 ms \| 11.1 ms \| 11.1 ms"; IoU "0.96 \| 0.93 \| 0.92" | adopted | — |
| F6 | Real point trackers on rendered VR-Folding video (TAPNext++, CoTracker3, Track-On2, static) with a moved-point re-ID metric | real perception | NSP Step 2; NSR Step 2 | yes | `studies/step2_render.py`, `step2_trackers.py`, `step2_replay.py`; `step2_trackers.json`, `step2_replay.json` | moved re-ID TAPNext++ "44%" (pattern) / "35%" (plain); filter VR-mid "0.787 (+20%)" / "0.946 (+44%)"; VR start "0.776 (+32%)" / "1.033 (+75%)" | TAPNext++ adopted (SDK) | "The 80% re-ID assumption is not met by any tested tracker" |
| F7 | Sceptical filter GRF (3-sd gate clipped 0.5–3, obs noise 0.2, reject obs > 0.5 in front of the mean) | wrong tracker claims | NSR Step 2e | yes | `studies/step2_robust.py` | pattern "VR-mid 0.702 (+7.0%)", "VR start 0.640 (+8.7%)"; plain "0.761 (+16%)", "0.718 (+22%)"; "rejects 11–21% of … 'visible' claims; 49–65% of the rejected ones were wrong" | adopted | — |
| F8 | Coded-print cloth (ArUco 12×12 / 8×8 per panel) instead of a tracker | identity on plain cloth | BL #3; MATH #3; NSP Step 2 gate; NSR Step 2f | yes | `studies/step2_coded.py` | "Coded cloth alone is worse than TAPNext++ by 38–50%, on 90–99% of garments (p < 10⁻¹¹)"; moved re-ID "4–6%" / "3–4%" | rejected as a replacement | prediction "(VR-mid 0.60–0.66, read rate 40–70%) was wrong" |
| F9 | Hybrid: TAPNext++ for coverage plus markers to confirm identity | identity | NSR Step 2f | no | — | — | untested | — |
| F10 | Fine-tune TAPNext++ on rendered cloth (with AnthroTAP-style ray-cast visibility labels) | tracker re-ID, plain-cloth gap | NSR Step 2 next #2; LGT R3; LCO | no | — | — | untested | VER: BootsTAP gain overstated ("+1.2 AJ on DAVIS"); "the case … must rest on the cloth-specific failure" |
| F11 | Drop labels that disagree with neighbours; depth/layer-inconsistent rejection | tracker errors | NSR Step 2 next #1 | partly (GRF) | — | — | neighbour-disagreement version untested | — |
| F12 | Drop-out pseudo-observations (particle lost at t → last report + neighbours' median displacement) | tracker drop-outs on real cloth | NSR real data; SDK | yes, 2 rounds | `studies/real/compare.py` | "drop-out, round 1 … 41%"; "round 2 … 38%" vs 44% baseline | rejected (rule 2) | "drop-outs that cost the filter are evidently not isolated points inside a still, well-tracked patch" |
| F13 | Per-track R from forward–backward return error; tracker visibility flag as a soft measurement | tracker reliability | RES P2; MATH #21; BL #21 | no | — | — | untested | — |
| F14 | Per-point tracker uncertainty as heteroscedastic R (logits, TTA spread, log-variance head) | tracker noise | LGT R5 | no | — | — | untested | "TAPNext++ outputs no confidence" (DRR §8.4); go rule "Plug it in only if rho > 0.4" |
| F15 | Anchors (gripper / corner) as association-cost terms, not localised observations | in-plane slips | MATH #7; SYN #7; BL #7 | no | — | — | untested ("Moderate–large") | — |
| F16 | Symmetry-group enumeration of one-spacing shifts per patch (Rao–Blackwellised) | in-plane slips (L1) | MATH #6; BL #6 | no | — | — | untested | "mainly helps plain-point (L1) settings" (BL) |
| F17 | Ensemble-as-MHT re-ID (each member samples its own association; Sinkhorn in RES, Gumbel-perturbed Hungarian in MATH) | re-ID | RES P2; MATH #8; SYN P2; BL #8 | no | — | — | untested | MATH: "Entropic-OT marginals are maximum-entropy couplings, not calibrated identity probabilities" |
| F18 | Self-supervised cycle-consistency descriptor; permutation synchronisation; Ultrack windowed integer program; spectral matching | re-ID | MATH #23–25, #35; BL | no | — | — | untested | — |
| F19 | Strain pruning / geodesic gate on identities (White, Crane, Forsyth) | re-ID gating | SFT §4.2 | no | — | — | untested | "strong as a gate on identities … not as a hidden-state prior" |
| F20 | Information-value query placement (spend tracker queries in hidden interiors and near folds) | re-ID | MATH #22; BL #22 | no | — | — | untested | — |
| F21 | Per-pixel canonical (panel, u, v) map from a small image net, assimilated as an observation | drift-free identity, which panel is on top | SOTA a1; LCO C-x1; DRR rank 5 | no | — | — | untested; DRR rank 5 | predicted "−5% to −15% with the real tracker" (DRR); SOTA: "Not the same as the closed 'rest-coordinate input'" |
| F22 | Per-pixel layer-count observation (Mask2Former layer segmentation) | layer-order evidence | LCO Rank 3 | no | — | — | untested | go rule: oracle count map "at least 6% on VR-mid" |
| F23 | Layered depth observation (ClothCast: up to 3 hidden-layer depths per pixel) | covered right-layer error | SOTA a2 | no | — | — | untested | "helps wrong-layer only together with a1" |
| F24 | Learned per-frame shape completion from depth as a pseudo-observation (large R) | non-accumulating evidence | LCO Rank 2; SOTA b'; DRR §8.2 | no | — | — | untested | go rule "≥ 40% of the filter's wrong-layer particle-frames … completion is on the right layer" |
| F25 | Per-frame completion model as a replacement estimator | — | SOTA (b) | no (reasoned) | — | — | rejected by reasoning | "GarmentTracking's all-vertex Dcorr is 0.95 sp, so its hidden-only error is worse than our 0.67 sp median" |
| F26 | History-window amortised estimator (transformer over the last 16–32 frames) as a pseudo-observation | layer decision lives in history | LGT R1 | no | — | — | untested | go rule "≥ 10% lower wrong-layer error … on VR-mid" |
| F27 | Tactile / ultrasonic / capacitive layer counting | direct layer count | RES; MATH #11; BL #11 | no | — | — | untested | "needs hardware outside camera-only SDK" |
| F28 | Boundary heading from a depth-normal strip near the visibility edge | lever-arm error | MATH #29; BL #29 | no | — | — | untested | — |
| F29 | Whole depth cloud as evidence (fold edges, stack thickness) | unused depth information | SOTA §6.1 | no | — | — | untested | "We use depth only as a free-space bound" |

### 1G. Multi-hypothesis and fold models

| ID | Idea | Problem | Where proposed | Tested? | Script / result | Measured outcome | Status | Reason |
|---|---|---|---|---|---|---|---|---|
| G1 | Fold-Bank EnKF: enumerate origami-valid layer orders (Akitaya–Demaine–Ku) as IMM modes | wrong layer | RES Proposal 1 | no | — | — | superseded | MATH: "wastes almost all of the hypothesis budget on orders that real folding never produces (1,392 vs 8 at L = 8)" |
| G2 | O9/F11 fold-hypothesis mixture filter (K ≤ 4, Rao–Blackwellised) | wrong layer | IR bet 4; IP F11 | no | — | — | superseded by G3 | — |
| G3 | Fold-Grammar Bank (5b): fold-event detection, K ≤ 4 grammar hypotheses, mechanics template, 4×12 sub-ensembles, ≤ 6-dim weighting | wrong layer | MATH Proposal 1 rev.; SYN P1; P5 5b; RM | no | — | — | never built; deprioritised | P5: "addresses only the split cases (about 40%)"; NSP: "risky" (arXiv 2604.23060); NSR Step 4 found all-wrong in 58–66%, so the trigger was not met |
| G4 | Mechanics hidden-flap template (mirror across the crease, elastica loop ≤ 0.91 ℓ_eg, touch-down 3.24 ℓ_eg); ℓ_eg from visible loop height | hidden-layer geometry | MATH #9, #30; SYN P5 | no | — | — | untested | "Creased real fabric makes smaller loops than elastic theory predicts" |
| G5 | Covering-number parity / area / self-intersection (GIA) checks; hypothesis-weight hygiene; clutter likelihood; per-mode RTPS; stacking-distogram mode proposal; Flat-Folder fallback | multi-hypothesis support | MATH #18, #19, #27, #33, #34; P5 §9; BL | no | — | — | untested | — |
| G6 | IMM / GMM-EnKF / RBPF / MHT / localised PF weights (window-accumulated, with an AUC gate) | split events | RES DA section; LFT §1.1, §1.5, §7 #5 | no | — | — | untested; DRR: "need a discriminating likelihood that we don't have" | LFT go rule "AUC < 0.6 closes the whole weighting family" (AUC test never run) |
| G7 | Generative member seeding (flow-matching / UV-diffusion / ClothAtlas samples) | all 48 members wrong together | LGT R2; LCO C-x4; SOTA c2; LD #10; DRR rank 7; CA | no | — | — | untested; CA "not actionable now" (no code) | go rule "≥ 50% of wrong-layer events have ≥ 1 of 48 samples on the right layer" |
| G8 | UV-diffusion / panel-chart shape prior (Li et al. 2405.10934) for far-hidden or never-seen parts | never-seen parts | LD #9; PR §9 D; NSP §2.4 | no | — | — | parked ("code release unverified") | — |
| G9 | Best-of-S sample selection by depth fit (ClothAtlas) | hypothesis selection | SOTA c3 | no | — | — | untested | — |
| G10 | CloSE fold parametrisation for 5b | fold hypotheses | LCO C-x5 | no | — | — | untested | "about 10% of VR-Folding second folds are 'improper'" |

### 1H. Smoothing, post-processing and filter-update families

| ID | Idea | Problem | Where proposed | Tested? | Script / result | Measured outcome | Status | Reason |
|---|---|---|---|---|---|---|---|---|
| H1 | Fixed-lag / offline ensemble Kalman smoother (EnKS) at reappearance, realistic | hidden-path correction | MATH #13; BL #13; LFT #1; P5 §9 | yes (post hoc) | `studies/research_diag.py` | "−0.1% overall, −0.9% on reappearing particles" (DRR §4 #7) | rejected | "filter's own estimate at reappearance carries little new information" |
| H2 | Same smoother with ORACLE truth at reappearance (ceiling) | ceiling of smoothing | DRR #8 | yes | `research_diag.py` | "−1.9% overall; −26% on the 19% that reappear" | rejected | "only 19% of hidden particle-frames ever reappear" |
| H3 | Linear-ramp "reappearance bridge" smoother | as H1 | LFT §2; DRR #9 | yes | `research_diag.py` | "−0.1%" | rejected | as H1 |
| H4 | Iterative ensemble smoother (IEnKS / ES-MDA), two-filter smoother | linearisation error of H1 | LFT #3 | no | — | — | ruled out by the same reach limit (DRR §8.3) | "Build only if #1 passes" |
| H5 | Gate-rejection diagnostic and reacquisition rule (inflate P on reappearance) | χ² gate rejecting fixing observations | LFT §2.3, §5.1 | no | — | — | untested | — |
| H6 | Learned corrector / bidirectional refiner (small transformer on filter outputs, out-of-fold, truth targets, Euclidean loss, open-loop first) | systematic drift | LFT #4; VER §3, §4.7; DRR §7 | no (code ready) | `refine_folds.py`, `refine_data.py`, `refine_train.py`, `refine_pipeline.py` | — | prepared, not run ("at the user's request") | predicted "−2% to −8%" after the literature check |
| H7 | Switch to a deterministic LETKF/ETKF | sampling noise | MATH #14; BL #14; P5 §9 | no | — | — | untested; RM excludes it from Phase 6 | "removes about 21% extra sampling noise at 48 members" (BL) |
| H8 | Localisation radius from measured correlation length (≈ 1.9ℓ), or Anderson SEC | localisation tuning | MATH #15; BL #15 | no | — | — | untested | "loc_c = 3.0 should be checked" |
| H9 | Physics-structured hybrid covariance (mesh Laplacian / climatological) | covariance | RES; MATH #26; BL #26 | no | — | — | untested | — |
| H10 | Filter-hygiene bundle (LETKF + measured localisation + P⁻¹ projection + contact mixture + fixed-lag smoother) | calibration | SYN P6; MATH Proposal 6 | no | — | — | untested | — |
| H11 | Particle-flow (Daum–Huang), EnSF / EnFF / score filters, QCEFF / rank-histogram, KalmanNet, SVGD, tempered ES-MDA | update rule | RES; MATH #36, #40, #41; LFT §7; NSP §3.1 | no | — | — | excluded by the literature | "reduce to the EnKF when observations carry no hidden information" (DRR §4) |
| H12 | Score-based data assimilation (SDA) with a cloth-trajectory diffusion prior | smoother + multimodal posterior | LFT #6; LGT | no | — | — | untested | "0% to −15%, speculative"; weeks of work |
| H13 | Learned analysis step (FlowEF / EnFF) trained on real-tracker observations | layer-correcting updates | LGT T-x5 | no | — | — | untested | — |
| H14 | Negative information / occlusion-aware likelihood | visibility evidence | LFT §4 | yes (strongest form = C13) | — | "+7% to +20% worse" | rejected | LFT: "Expected gain: 0 to −2%" |

### 1I. Geometry, Shape-from-Template and rigidity (3 Dec research)

| ID | Idea | Problem | Where proposed | Tested? | Script / result | Measured outcome | Status | Reason |
|---|---|---|---|---|---|---|---|---|
| I1 | Kabsch / ARAP extrapolation of hidden particles from visible tracked neighbours | hidden motion propagation | SFT §2.3; DRR #12 | yes | `studies/research_arap.py`; SFT `diag/gt_rigid*.py` | coverage "0.1–14%" (DRR); SFT Fact 5: "Euclidean neighbours 2.22 / 2.35, geodesic neighbours 2.43 / 2.62 spacings", "2.7-5x worse than the EnKF" | rejected | "buried regions are far from visible tracked cloth" |
| I2 | ARAP with anchors from both panels (true positions), residual-gated selector | as I1 | DRR #13 | yes (3-episode smoke) | `research_arap.py` ARAP_TWO_PANEL, `research_arap_two.json` | "0.72 vs filter 0.70; residual-gated selector −2% to +29%" | rejected | "filter already as good as local rigid geometry" |
| I3 | Front/back "twin" particle as an anchor (laminate offset) | hidden particles under the other panel | SFT Fact 5; DRR #14 | yes (data only) | `studies/research_twin.py` | "twin visible 18% (mid) / 24% (start); gap 1.2 > filter error 0.84"; SFT: "1.34 / 1.48 when the twin is visible" | rejected | "panels not vertex-aligned and slide > 1 spacing" |
| I4 | Other-panel particles as rigid anchors (Fact 8) | coverage of rigid anchors | SFT Fact 8 | yes (GT, optimistic input) | SFT scratch scripts | "coverage 38% / 37%, error 0.94 / 0.84"; with geodesic ≤ 4 anchors "0.71 / 0.68" | not recommended | "only at the level of the filter's average error, with an optimistic input" |
| I5 | Gripper as a rigid anchor (hinge + gripper) | carried flaps | SFT Fact 9; DRR #17 | yes (GT) | SFT | "coverage 3–4%; error rises 0.53 → 0.61" | rejected | "the grasp point does not move rigidly with the flap" |
| I6 | Developable ruling extension; harmonic / thin-plate hole interpolation | hidden points near curved visible cloth or enclosed holes | SFT §3.1, §5.3; DRR #16 | coverage only | SFT Fact 7 | "apply to ~1-2% and ~0.3% of hidden particle-frames" | rejected | "mathematically clean, practically negligible" (accuracy not measured) |
| I7 | SfT / maximum-depth-heuristic convex program (SOCP inextensibility cones) as a pseudo-observation | hidden placement | SFT §1.3, §6.1 | indirectly (via C14) | — | "-4.4% (VR-mid)" tether headroom; "MDH never estimates invisible points" | rejected (do not build) | "Inequalities are slack: 39-43% of near pairs … compressed > 10%" |
| I8 | "Buried cloth is static" (g-fold / freeze-before-cover / hold-last) | hidden motion prior | MATH #31; BL #31; SFT §3.3 | yes (GT) | SFT Fact 1 | "Hold-last error: 3.76 / 4.19 spacings" | rejected for VR | "Backlog item 31 should be closed for VR" (SFT) |
| I9 | Layer-index depth placement z = top-surface depth + layer index · h | out-of-plane placement | SFT §5.3(a)4 | no | — | — | untested | — |
| I10 | History-based hole filling (MeshIK from frames where the region was visible) | hidden regions | SFT §4.2; MATH | no | — | — | untested | — |
| I11 | Pure / partial GW matching; functional maps / HKS / WKS; mmWave / THz see-through | slips, re-ID, layers | MATH #42–44; BL #42–44 | no | — | — | rejected by maths | "provably zero cost difference between the right answer and a slip"; "flat cloth has no curvature"; "about 1 cm depth resolution vs 0.1–1 mm fabric layers" (BL) |

### 1J. Evaluation, data, infrastructure and framing

| ID | Idea | Problem | Where proposed | Tested? | Script / result | Measured outcome | Status | Reason |
|---|---|---|---|---|---|---|---|---|
| J1 | Wrong-layer-rate metric (estimate nearer a part > 3 spacings away along the cloth than its own truth) | diagnose wrong layer | P5 5b, §11 | yes | `studies/error_breakdown_log.txt`; `studies/step4_layers.py` | VR "58% / 60%" (start), "62% / 67%" (mid) of hidden error (oracle / label-free) (P5 §11) | adopted (diagnostic) | SFT Fact 10: the test "fires for any error of roughly half that distance … ~0.4 spacings" |
| J2 | Development set (70 held-out T-shirts) for screening | test-set selection | NSP 0b | yes | `studies/make_dev_split.py` | "open-loop hid_err5 0.377 vs 0.386"; "Holding out 70 garments costs nothing measurable" | adopted | — |
| J3 | Parallel episode runner | speed | NSP 0c | yes | `perception/harness/parallel.py` | "156 s with 3 workers vs 108–115 s serial" | dropped | — |
| J4 | Moved-point re-ID metric (count only points that moved ≥ 1 spacing while hidden) | inflated re-ID counts | NSR Step 2 | yes | — | static baseline "36–45%" under the naive count | adopted | — |
| J5 | VR-Folding-compatible score (Dcorr, A3cm) and a hidden-only metric | comparability with SOTA | RES; SOTA §5.3; DRR rank 6 | no | — | — | untested | "~1–2 h"; "No VR-Folding paper reports a hidden-only error" |
| J6 | RGBench real robot-fold pipeline (template registration, TAPNext++, gripper attach, 672 model + GRF) | real-data check | NSR real cloth | yes | `studies/real/rgbench_io.py`, `build_rgbench.py`, `eval_rgbench.py`, `run_all.py`; `real_all.json`, `real_moved_reappear.json` | round 1: "Reappearance: better on 5/5 folds, by 11–50%"; "In front: worse on 5/5"; all folds "34 \| 41% \| 74%"; moved rescoring "30 \| 90%" | done (finding: "one T-shirt model is not a general garment model", then revised by the post hoc rescoring) | no hidden ground truth |
| J7 | Capture rig (glass table, phones above and below, UV dots, hand pinch) / hidden-layer GT rig (FBG thread, EM coils, projected dots) | real hidden ground truth | IR O18; PL §9; NSP Step 5; RM; MATH #39; SYN P7 | no | — | — | planned; NSR: "no filming is possible" | — |
| J8 | Flat'n'Fold multi-view recordings as real hidden ground truth | real GT | FNF; PL data list | no | — | — | draft request unsent ("SharePoint link … has expired") | — |
| J9 | Second simulator (NVIDIA Newton VBD) cross-check | sim bias | REP A19; PL data | no | — | — | untested | — |
| J10 | 200 three-action multi-fold sim episodes | multi-fold testing | IP Phase 5; P5 §8 | no | — | — | untested | — |
| J11 | Phase 6 full factorial over surviving switches on fresh seeds | final configuration | IP; RM; NSP Step 6 | no | — | — | planned | — |
| J12 | Fractional-factorial screening with CRN, Holm correction, pre-registered keep rules, sequential stopping | experimental design | IP §4 | yes (Phase 2) | — | "All 96 runs complete (26,112 episodes)" (PL §7a) | adopted (sequential stopping not used) | — |
| J13 | Choose presets from observable cues (hidden fraction, layer count, hand contact) | per-scenario presets | PL §7a | no | — | — | untested | — |
| J14 | O17 reduced-order / modal state (PCA, autoencoder, Koopman) | dimension | IR | no | — | — | untested | — |
| J15 | Reframe the problem: estimate only grasp points, fold state and layer count (task-relevant sub-state) | unobservable regions | PR §9 F; RES | no | — | — | untested | — |
| J16 | Filter broken VR-Folding clips (edge-length z-score) | data hygiene | SOTA §2.1 | no | — | — | untested | — |
| J17 | Protocol A (track from a flat start on own sim) | protocol | PL §5g | no | — | — | "stopped and is deferred" | — |

**Totals.** 156 distinct ideas: 18 (1A) + 19 (1B) + 21 (1C) + 32 (1D) + 6 (1E) + 29 (1F) + 10 (1G) + 14 (1H) + 11 (1I) + 17 (1J). Some rows group closely related variants; in each case the row text says so. Cross-document duplicates were merged into one row, with every location listed.

---

## 2. Rejected ideas: why each was rejected, read critically

**Codes.**
- **(a)** hypothesis wrong.
- **(b)** inadequate implementation.
- **(c)** insufficient experimental conditions: small validation set, sim-only, wrong metric, single seed, oracle-only, few rounds.
- **(d)** unclear.

Where more than one code applies, the dominant one is listed first. ⚠ flags a rejection that looks premature or confounded.

| ID | Idea | Code | Evidence (quoted) and critique |
|---|---|---|---|
| A4 | Hu motion-based false-edge detection | (a)/(c) | "trades away true edges. It needs motion" (PL §5d(b)). Tested only on sim edge recall, never on hidden error. Not important now that kNN wins on VR. |
| A6 | Damped-velocity EnKF | (b) | "Velocity computed from noisy members blows up" (PL §5g). This is an implementation pitfall, not a refutation of velocity: velocity as a *learned input* was later adopted (D7, −4.7% / −6.7%). |
| A10 | CČC on VR | (a), condition-specific | "CČC is beneficial only when the layer gap is clearly larger than the depth noise" (PL §5j). A fair retune was done, so the rejection is sound for 0.16-gap VR. Only 20 val / 20 test garments. |
| A16 | Geodesic attention (VR) | (c) ⚠ | "VR start +0.3%, VR-mid +2.2%; sim −11.9%" on **8 + 8 validation episodes**. P5 itself says "Retraining alone moves results by about 3% … smaller differences are noise", so +0.3% and +2.2% are inside noise. No wrong-layer metric was reported. It is also unclear whether LD's template (u, v) identity features were included (C.md D7). This was never retried with the 742-garment data or the velocity model. |
| B19 | Tangent guard | (c)/(b) ⚠ | "made VR-mid 4% worse (3, 5 and 10 frames)" (P5 §11), on the validation split only. It was built as a normal-only rule for *silhouette and geometric matches*, not MATH's design (tangential gain only from slip breakers). Its stated goal was honesty ("Large for honesty, small for accuracy", MATH #10), yet it was judged on accuracy alone, with no tangential-coverage measurement. |
| C1 | Depth push (F1 depth form) | (a) | "81% of the hidden-particle squared error is lateral (xy)" (PL §7). Later confirmed independently: "79% of the squared error of 'wrong-layer' estimates is in-plane" (DRR §2.1). Sound. |
| C4 | Depth-order graph cut (F2) | (a) | "corrects depth, but the error is lateral" (PL §7a). Only the localisation-cut form was tested; O4's other uses (fold-order evidence, topology pruning) were never tried. |
| C5 | Can't-stretch F12 (as a default) | (a)/(b) | "redundant and hurts honesty (VR ACI cov95 0.79–0.87)" (PL §8). The over-confidence fix "σ_l ≈ 0.15" was promised but never recorded (PL §5a), so the rejection partly reflects a known untuned noise level (b). DRR Fact 4 (hidden cloth is slack, "39–43% are < 0.9") later supports the hypothesis being weak. |
| C8 | F5 robust inflation | (b) ⚠ | "drop (also causes divergence)" (PL §7a). The planned Student-t / EnRF update (O7) was never built; a different mechanism was tested and rejected. The heavy-tailed-update idea itself is untested. |
| C13 | Under-surface depth rule | (a) | "+7% at h = 0.2, +20% at h = 0.6" (P5 §11), on validation only, but the mechanism (error is sideways) is confirmed by DRR §2.1. Sound. |
| C14 | Tether projection | (a), with (c) caveats | Upper bound "−4.4%" vs go rule 6% on VR-mid; VR start "−7.4%" vs its 10% rule (NSR). It uses the mean over particle-frames, not the headline median. It is an *oracle upper bound*, so a real build would be lower, making the rejection safe. Geometry explains it: "hidden cloth is slack (Fact 4)" (DRR). |
| C16 | Would-have-been-seen rule | (a) | "17% (mid) / 24% (start); go ≥ 30%" (DRR §4 #15). Sound as a go-check. |
| C17 | Real-camera free-space push along the ray | (b) ⚠ | "a push along the camera ray moves a particle mostly sideways" (NSR round 2): the push direction was wrong, not the hypothesis. Only 5 RGBench folds. The gravity/normal variant (C18) was never run. The final shape did improve ("p90 −40%"). Closed under rule 2 after rounds that shared the same flawed direction. |
| D1 | Physics-only on VR | (a) | "+66% / +76% worse"; "Real garment physics is unknown" (PL §8, PR). Sound for VR; the sim −67.7% is a same-simulator upper bound. |
| D3 | F7 with the hybrid | (c) | "won only 40% of episodes" on a 60-episode pilot (PL §8). F7 with physics-only gave −4 to −5% on VR (90% wins). The doc's own follow-up ("needs a scoring signal that separates the learned error from the physics error") suggests the implementation did not suit the hybrid (b). |
| D8–D10 | Training input noise, 10-step unroll, hidden-weighted loss | (c) ⚠ | All on **8 + 8 validation episodes, single seed** (P5 §11). The noise floor is "about 3%". Input noise 0.1 gave VR start 0.644 vs retrained 0.675 (−4.6%), which is above that floor, yet it was not adopted. These were tested on the 161-garment model before the 742-garment data; with more data the trade-offs may differ. The unroll was 10 steps, not LD's 20-step curriculum. |
| D11 | Sim pre-training | (c)/(a) | "lr 1e-3 VR-mid +5%, lr 3e-4 +10%" on validation only, with 2 learning rates. Plausible (sim-VR gap), but thinly tested. |
| D12 | Filter-state training | (a), plus (c) | "The bias is missing information, not missing training" (P5 §11). 4 epochs, validation only. PR P8 says it "could have been predicted to fail from the floor-test logic". The reasoning is consistent with the later Step 4 and DRR findings. |
| D13/D14 | See-this-frame (post-correction; 1b with tracker-like errors) | (b)/(c) ⚠ | Open loop −44% / −57%, yet the filter result was +0.7% (NSR). NSR names two untested confounds: "over-trusting noise model in training" (training σ 0.029 vs real tracker error ~0.18 on moving points, NSR Step 2 table "0.18") and "post-correction plumbing (1d)". "Neither is tested further, under the rule." The two highest-value fixes (1c, 1d) were never run. This is the most clearly confounded closure in the project. |
| D17 | Tops data in training | (c) ⚠ | One round, one seed. Effects of +1.4% to +3.4% are significant but small. The stated cause ("take capacity away") was not tested, and the bigger-model check (D20) was never run, so capacity and data mismatch cannot be told apart. |
| D18 | Tops-only model on real tops | (c) | 13 folds; reappearance "5/13", but "Final p90 better than the T-shirt model on 10/13" (NSR). The metrics disagree, so the verdict is metric-dependent. |
| D21 | Rest coordinates (2 rounds) | (a) with ⚠ | Round 1 VR-mid real "−3.5%, better on 50%, p 1.0"; round 2 "−2.0%, p 0.29" (NSR). The individual models are neutral, but **the same two models then produced the −7.7% ensemble gain (E1)**. They are not useless; the rejection was of a single-model accuracy gain. The DRR reading ("identity is not the missing information") is well supported by the held-particle oracle (D22). |
| D22 | Held-particle input | (a) | Oracle "0.675 vs 0.672" (NSR). The oracle check makes this rejection robust. |
| E3 | Dominant-cluster report | (a) | "+22.3%, better on 0%" (NSR). Robust. |
| E4 | Geometric median | (a) | "+1.6%" (DRR). Robust; LFT predicted "0% to +5% worse". |
| E6 | Hold-last and blends | (a) | "+379%" (DRR). Robust. |
| F1 | L1 unlabelled points | (a)/(c) | "whole patches slip by exactly one particle spacing" (P4 §14) on 7 + 8 validation episodes, but confirmed on the 60-episode pilot (2.26× sim). The slip-breaking fixes (F15, F16) were never tried, so "L1 can't work" is untested beyond the base design. |
| F2 | L2 depth only | (a) | "provably blind to sliding along the sheet" (PR). Robust (MATH depth Fisher rank 1). |
| F3 | Sparse anchors (L3) | (b) ⚠ | MATH (inference): anchors "entered the EnKF as ordinary position observations, and Gaspari–Cohn localisation tapers their influence to zero beyond a few spacings". The association-cost alternative (F15) was never run. Moot for the SDK (tracks won), but the anchor idea itself is not refuted. |
| F8 | Coded-print cloth | (b)/(c) | "worse than TAPNext++ by 38–50%" (NSR 2f), with single-frame decoding at 1024 px and no temporal decoding, in rendered simulation. Read rates of 12–33% suggest decoding and rendering limits. The hybrid (F9) was untested. Rejected as a *replacement* only. |
| F12 | Drop-out pseudo-observations | (a) | "drop-outs that cost the filter are evidently not isolated points inside a still, well-tracked patch" (NSR). Two rounds, but only 34 real folds and a plain-reappearance metric. |
| H1–H3 | Smoothing / offline EnKS / bridge | (a) | Oracle ceiling "−1.9% overall … only 19% of hidden particle-frames ever reappear" (DRR §4). Robust *for this benchmark and protocol*. The 19% reappearance share depends on episode length and on the VR-Folding motion, and the diagnostics were run on VR-mid only ("not for research_diag (stopped to save 2.5 h)", DRR §11). |
| H14 | Negative information | (a) | Same evidence as C13. |
| I1 | Kabsch/ARAP from visible neighbours | (a) | "2.2–2.6 spacings overall, worse than the filter at every age" (SFT); "78% of hidden particles have no visible member in their rigid piece". Robust (ground-truth geometry). |
| I2 | Two-panel ARAP | (c) ⚠ | **3-episode smoke test** ("ARAP_TWO_PANEL (3-ep smoke)", DRR #13): "0.72 vs filter 0.70". Weak evidence, though consistent with I1 and I3. |
| I3 | Twin anchors | (a) | "gap 1.2 > filter error 0.84"; "panels … slide > 1 spacing" (DRR, SFT). Robust (data-only). |
| I5 | Gripper rigid anchor | (a) | "error rises 0.53 → 0.61" (SFT Fact 9). Robust; consistent with D22. |
| I6 | Ruling extension / hole interpolation | (c) | Coverage only ("~1-2% and ~0.3%"); accuracy not measured. Rejected on reach, which is a valid reason. |
| I7 | SfT convex program | (a) | Inferred from C14 and Fact 4, not directly implemented. Reasonable. |
| I8 | Buried cloth is static | (a) | "Hold-last error: 3.76 / 4.19" (SFT). Robust. |
| I11 | GW / functional maps / mmWave | (a) (maths only) | "provably zero cost difference …" (BL #42). Plausible; never tested. |
| J3 | Parallel runner | n/a (engineering) | slower ("156 s … vs 108–115 s serial"). |
| G3 | Fold-Grammar Bank (deprioritised, not formally rejected) | (d) ⚠ | Deprioritised because "the split cases (about 40%)" (P5) and all-wrong in "58–66%" (NSR). Both statistics rest on the wrong-layer metric, which SFT Fact 10 shows fires at ~0.4 spacings of error. The "all members on the other part" share may therefore count continuous drift rather than discrete layer swaps. The rationale for deprioritising is not wrong, but it is metric-dependent. |
| B16 | Uncertainty re-tune | (c) | "sim up to −8.5% on validation; VR flat start no gain" (PR). Validation only; parked, not rejected. |

**Most premature or confounded closures** (worth a second look):
1. D13/D14 see-this-frame: plumbing and training-noise confound.
2. A16 geodesic attention: inside the noise of 8 + 8 episodes, never retested on the 742 model.
3. D8 training input noise: about 4.6% VR-start gain on validation, not followed up.
4. C17 real-camera free space: wrong push direction.
5. C8 robust inflation stood in for the untested Student-t update.
6. B19 tangent guard: judged on accuracy, although it was meant for honesty.
7. F3 sparse anchors: wrong integration.
8. I2 two-panel ARAP: 3-episode smoke test.
9. D17 Tops: capacity hypothesis untested.

---

## 3. Ideas proposed but never tested

IDs refer to §1. Ideas whose only test was a coverage or geometry count, with no algorithm run, are marked "(coverage only)".

**Graph and topology:** A12 per-region gap-based graph selection; A13 online evidence-driven topology; A14 attention as localisation; **A15 template surface-graph localisation** (NSR: "the remaining lever").

**Calibration and honesty:**
- B1 residual-calibrated Q;
- B6 conformal PID;
- B8 the cubic growth term and the hole/flap switch (only exponent 2 was built);
- **B10 1/π-weighted conformal + reveal model (5c / NSP Step 3)**;
- B11 prior-only flag (designed, not evaluated);
- B13 proper-score suite;
- B14 surprise-rate monitor, Desroziers R, Γ-sensitivity;
- B18 SDK honesty report.

**Constraints:**
- C3 free-space hinge;
- C9 Student-t / EnRF update;
- C11 exact ball-intersection reach cap;
- C12 Hu-style inequality constraints;
- C18 gravity/normal free-space push;
- C19 virtual top-down depth;
- C20 P⁻¹-metric projection;
- C21 in-contact/free mixture;
- **C15 non-crossing constraint** (go-check passed, algorithm not built).

**Dynamics:**
- D4 learned residual / learned blend weight;
- D5 blend sweep with per-layer gating;
- D15 closed-loop / train-through-filter (1c, O13, LGT R4);
- D16 see-model as the motion step (1d);
- D19 flattening shirts and other categories;
- D20 bigger model;
- D23 contact tokens;
- D24 variance head as Q;
- D25 stochastic / diffusion dynamics;
- D26 PGND grid head;
- D27 equivariant backbone;
- D28 hand-as-action;
- D29 motion-coherence kinematics for long-hidden particles;
- D30 SPPT / tangential Matérn noise / RTPS.

**Ensemble and multi-hypothesis:**
- E2 more diverse ensemble members;
- G1–G3 fold banks (all forms);
- G4 elastica flap template;
- G5 parity, area, GIA and hypothesis-weight hygiene;
- G6 IMM / GMM / RBPF / localised-PF weights, including the AUC gate;
- G7 generative member seeding;
- G8 UV-diffusion prior;
- G9 best-of-S selection;
- G10 CloSE.

**Observations and re-ID:**
- F9 tracker + marker hybrid;
- F10 fine-tune TAPNext++;
- F11 neighbour-disagreement label dropping;
- F13 forward–backward per-track R;
- F14 heteroscedastic tracker R;
- F15 anchors as association costs;
- F16 symmetry-group enumeration;
- F17 ensemble-as-MHT re-ID;
- F18 cycle-consistency descriptor, permutation sync, Ultrack, spectral matching;
- F19 geodesic identity gate;
- F20 query placement;
- **F21 per-pixel canonical (panel, u, v) map**;
- F22 per-pixel layer count;
- F23 layered depth;
- F24 per-frame completion as a pseudo-observation;
- F26 history-window amortised estimator;
- F27 tactile / ultrasonic layer counting;
- F28 depth-normal boundary heading;
- F29 whole depth cloud as evidence.

**Filter family and smoothing:**
- H4 IEnKS;
- H5 gate-rejection / reacquisition diagnostic;
- **H6 learned corrector** (code ready, not run);
- H7 LETKF;
- H8 measured localisation radius;
- H9 hybrid covariance;
- H10 hygiene bundle;
- H11 particle flow / EnSF / QCEFF / KalmanNet / SVGD (excluded by the literature);
- H12 SDA;
- H13 learned analysis step.

**Geometry:** I9 layer-index depth placement; I10 history-based hole filling; I11 GW / functional maps / mmWave (rejected by maths); I6 ruling extension and hole interpolation (coverage only).

**Evaluation and data:**
- J5 Dcorr / A3cm and hidden-only metric;
- J7 capture rig / GT rig;
- J8 Flat'n'Fold;
- J9 Newton simulator;
- J10 3-action sim episodes;
- J11 Phase 6 factorial;
- J13 cue-based preset choice;
- J14 modal state;
- J15 task-relevant reframing;
- J16 broken-clip filter;
- J17 protocol A.

**Diagnostics proposed but not run:**
- MATH/SYN "five cheap experiments" 1–5, e.g. re-scoring `cov95_reappearing` vs `cov95_never_reappearing` on DOT, and the symmetry-group slip test on L1;
- LD #0 per-member midpoint-vs-bimodal logging (partly answered by the P5 diag_layers run);
- LFT AUC test for the weighting family;
- LFT ρ measurement before the multi-model run (skipped; the full run was done directly);
- LCO Rank 2/3 go-checks (oracle layer-count map; completion on the right layer);
- LGT R2 oracle coverage of generative samples;
- DRR §5 caveat: cover95 of the multi-model ensemble "has not been checked yet".

---

## 4. Internal contradictions between documents (and which is the latest)

| # | Topic | Earlier statement (file) | Later / conflicting statement (file) | Latest position |
|---|---|---|---|---|
| 1 | Value of more training data | "Doubling training data moved in-filter error only 1.4–1.7%"; expected effect "Tiny" (LD, 29 Nov); "Inside the filter the gain flattens after about 80 garments" (PL §8) | "That turned out wrong at a larger scale" (PR, 1 Dec); finals VR start "−9.4%" (NSR §6) | NSR: more data helps (−9.4% VR start, −2.7% VR-mid) |
| 2 | What limits accuracy after perfect motion | "About 0.32–0.38 remains even with perfect motion … needs shape or fold priors" (P5 §11, 30 Nov; PR P1) | "The true floor on tracked points is about 0.15, not 0.38" (NSP §2.1); "the floor is 0.07–0.08" with oracle observations (NSR §2) | NSR: the floor is process noise; shape priors are not needed for tracked points |
| 3 | Share of error due to the motion model | ~50% implied by the floor test (P5) | "about 80% … not 50%" (NSP §1) | NSP |
| 4 | Step 4 reading | "the motion model lacks information" (NSR Step 4 decision, 2 Dec); P5: "inputs that carry the missing information … the gripped vertex" | "is not supported … the remaining lever is the observation / constraint side" (NSR "What Step 4 established", 3 Dec); then DRR: route (B), a better forecast distribution, was the one that passed | DRR (3 Dec): error is in-plane drift of carried cloth; a multi-model forecast helps |
| 5 | Nature of wrong-layer error | "a median 0.4 spacings too close to the camera … roughly halfway between surfaces" (LD); "15–19% of VR association errors" (P5 §2) framed as a discrete layer problem (RES, MATH, SYN) | "mostly sideways" (P5 5b-0); "79% of the squared error … is in-plane"; "The main error was misdiagnosed" (DRR §0) | DRR: in-plane drift in stacks 0.70 apart |
| 6 | Layer gap on VR | "about 0.16 particle spacings" (PL §5i; PR P2) | "the layer gap is 0.78" (LD; P5 §11 "median gap … 0.78"); "0.70 (p90 1.01)" at wrong-layer events and "0.76" overall (DRR §2.1; SFT Fact 10 "median 0.76") | Different statistics (closest gap vs median nearest other-layer particle); DRR's 0.70–0.76 is the latest measured value |
| 7 | Multi-model ensemble priority | "Low priority" (NSP §5); "1-episode smoke only" (BL/PR); VER: "ρ near 1 … do not quote Hagedorn" | "PASSES … −7.7%" (NSR, DRR §5, 3 Dec) | DRR: passed on dev, test-set confirmation pending |
| 8 | Multi-model bias formula source | "√(ρ + (1−ρ)/M)" attributed to Hagedorn et al. 2005 (LFT §5.2) | "CLAIM NOT IN PAPER (formula)" (VER §1b, §4.2) | VER / DRR §3.5 |
| 9 | Smoothing | "never been tested … ranked #1, −8% to −20% offline" (LFT); C: "already backlog #13" (LCO) | oracle ceiling "−1.9%" (DRR §4 #8) | DRR: ruled out |
| 10 | Training-set size | "742 T-shirts" (PR, RM) | "672 T-shirts" (SDK); 672 = 742 − 70 dev (NSP 0b / NSR §3) | 672 no-dev model is the reference (NSR) |
| 11 | Downloaded new garments | "581" (P5, NSP) | "580 newly downloaded" (NSR §3) | unresolved off-by-one (161 + 511 + 70 = 742 implies 581) |
| 12 | Hu DOT reference | 0.247 (PL §5a, 300 frames; REP) | mean 0.297 full-length (PL §8); PR "0.247–0.297" | Both valid for different protocols; IR N2 / IP H3.1 "< 0.247" was never shown to be met |
| 13 | Our best on DOT | "our best is 0.362" (REP §1) | "physics + material estimation 0.278 / 0.61" (PR §5) | PR |
| 14 | Gain over Hu on VR | "−67%" (REP §1) | "−61–67%" (PR; PL §5i) | range in PR |
| 15 | Gain over Hu on sim | "+24% better" (PL §5k) | "about 23% below" (PL §5g) | rounding |
| 16 | Phase 0 VR numbers | VR-mid D-kNN 0.824 (REP §8; 20 test garments) | PR scorecard VR half-folded base 0.741 (208 videos, median); Phase 1 mean 0.781 | Test set and statistic changed; PR median is the latest base |
| 17 | Hu's small hidden Q | "Our main contribution target" (PL §2.3) | "My earlier claim … was wrong" (PL §5a) | PL §5a |
| 18 | CČC test design | H-CČC as attention bias (PL §2.2) | tested as EnKF localisation (PL §5g); attention bias tested only in Phase 5 as geodesic attention (P5) | P5 result (VR no gain) |
| 19 | Pre-registered keep rules | O1 "Falsified if the gain is under 5%" (IR); N1 kill rule; IP §4.4 "≥ 5%" | F1 silhouette kept at −2.9% / −2.1% / −1.7%; F4 kept despite "+1.3% *" (PL §7a) | rules were not applied as written |
| 20 | Status headers | P4, P5 "plan only, nothing run yet"; IP "nothing here is implemented yet"; NSP "Steps 1b, 3 onward not started"; NSR header "Steps 1b–1d have not started" | results follow in the same files; 1b failed and Step 4 was run (NSR) | NSR body (3 Dec) |
| 21 | Fold-Grammar Bank expectation | main 5b experiment; "halving the wrong-layer error would be worth roughly 25–30% (upper bound)" (P5) | "revised down" (split ~40%); "risky" (NSP); trigger not met (NSR) | not built; DRR does not rank it |
| 22 | Geodesic attention | "Rejected on VR validation" (P5 §11) | same §11 "Next: surface-aware (geodesic) attention …" | leftover; parked sim-only (BL, NSP §5) |
| 23 | Step 1 pass rule | "VR-mid ≤ 0.634" (NSR §1) | "VR-mid ≤ 0.667" (NSR Step 1b) | changed silently when the reference switched to the real tracker |
| 24 | Reference VR-mid number (same model) | 0.656 (×0.5 noise, simulated tracker, Step 2/2e) | 0.670 (current noise, Step 2f/4); 0.664 (Step 4 diagnostic) | real-tracker reference 0.672 (NSR, DRR) |
| 25 | Real-cloth plain reappearance | "all \| 34 \| 41%" (NSR all-garment table) | "round 1 filter \| — \| 44%" (NSR drop-out table) | unexplained 3-point difference |
| 26 | Real-garment transfer verdict | "one T-shirt model is not a general garment model" (41%) | moved-point rescoring "90%" (post hoc) (NSR; SDK) | SDK quotes 90%; flagged post hoc |
| 27 | 80% re-ID assumption | Phase 4/5 default (P5 §1); BL "consistent with expectation" (RES) | measured "44% / 35%" moved re-ID (NSR Step 2); predicted tracker cost "+3 to +10%" (NSP) vs measured "+20/+32%" (NSR) | NSR |
| 28 | Coded cloth | "could solve RID in the rig" (BL #3, MATH #3); NSP gate "Under 50%: identity must come from a printed coded cloth" | "does NOT replace a tracker" (NSR 2f; SDK) | NSR / SDK |
| 29 | See-this-frame | "promising" / parked with next steps (P5, BL, RM) | "out \| failed twice in the filter" (SDK); line closed (NSR) | closed |
| 30 | SfT note completeness | SFT refers to "Section 5.5 decomposes the filter's own errors" and promises ranked candidates | the file has no §5.5 and only §6.1 ("do not build"); it appears truncated | unresolved |
| 31 | What "0.67" means in the SOTA comparison | SFT: 0.672 / 0.640 are the real-tracker "headline averaging" | SOTA treats 0.67 as if it were the simulated-tracker figure and adds "+20% to +75%" for a real tracker ("~2.2–4.0 cm") | NSR/DRR: 0.672 is real tracker (TAPNext++ + GRF); SOTA's real-tracker range is therefore double-counted, and DRR §8.1 repeats it |
| 32 | Wrong-layer event split | LCO Rank 3 "53–69% of wrong-layer events where some members are right" | LCO header and LFT "58–66%" all-wrong, i.e. 34–42% split; SOTA "4-7% of wrong-layer events" with some members right (`diag_layers.json`) | NSR Step 4: all-wrong 58–66%; LCO's 53–69% and SOTA's 4–7% are inconsistent with it |
| 33 | Depth-rule penalty | "+5% to +24%" (LFT header) | "+7% to +20%" (LFT §4) | P5 §11 table: VR-mid +7 / +20%, VR start +5 / +24% (both subsets of one table) |
| 34 | Wrong-layer magnitudes | "12–37% of depth readings" (RES, L2 depth-only); "15–19%" (MATH, P5) | "58–67% of hidden error" (P5 §11); "53–61%" (NSR Step 4) | Different quantities (readings / associations / error share); NSR Step 4 is the latest error share |
| 35 | Growth law | planned cubic κd³ (P5 §3, MATH #12) | adopted "exponent p = 2" (P5 §11) | p = 2 |
| 36 | DOT coverage | "0.66" (P5 §1) | "DOT 0.61–0.81" (NSP §3.2); "0.61–0.67" (RES/MATH/SYN) | per-sequence vs aggregate; not reconciled |
| 37 | Runtime | "4–22 s per episode" (PR, LD) | "~2–10 s per episode" (SDK) | SDK |
| 38 | Phase 6 scope | learned residual "for Phase 6" (BL #20, LD #8) | "Not in scope: new methods (LETKF, learned physics correction)" (RM) | RM |
| 39 | Ensemble size | "an ensemble of 32 copies" (PL §3) | 48 members (IP §6.1 onward) | 48 |
| 40 | T definition | "per-frame filter cost … about 5 s per episode" (MATH, SYN) | — | internal unit inconsistency |
| 41 | Floor-test numbers | perfect motion 0.320 / 0.381 (P5, 60 eps) | diag_floor A 0.324 / 0.390 (NSR, 12 eps) | consistent within subset |
| 42 | Velocity | "Velocity-based transitions inside the EnKF diverge" (REP §11) | velocity *input* adopted (P5 5d) | different mechanisms; P5 |
| 43 | Effect shrinkage | velocity "−11% on validation"; more data "−4%" on validation | full sets −4.7% / −6.7% and −1.4% / −2.7% (PR P3; NSR) | final full-set numbers (NSR §6, P5 finals) |
| 44 | ClothAtlas / ClothCode literature numbers | LCO "26.6% lower … (fabric 0.890 vs 1.384 cm)" (implies ~36%) | LGT "T-shirt: 1.21 cm, against 1.97 cm … 26.6%"; ClothAtlas p90 "25.6 vs 36.1" vs "24.8 vs 35.5" | VER: both p90 pairs correct, different protocols |
| 45 | Citation identifiers | LFT had 6 wrong identifiers (EnKS 2000 DOI, QCEFF, Daum–Huang 2007, Wyffels & Campbell, RBMCDA, FlowDAS arXiv) | corrected in VER §1a | VER |

---

## 5. Key measured numbers

**Statistic.** The headline is the median over episodes of hidden-particle error, in spacings, unless "mean" is stated.

**Test sets.**
- sim: 217 episodes;
- VR full sets: 208 garment-videos each;
- dev: 70 held-out T-shirts;
- DOT: 4 sequences.

### 5.1 Headline error by stage (full test sets unless noted)

| Stage | Sim | VR flat start (VR start) | VR half-folded (VR-mid) | DOT | Source |
|---|---|---|---|---|---|
| REP Phase 0, D CČC/kNN + PF + EnKF (old protocol, 50 sim eps, 20 VR garments) | 0.438 (CČC, mean) | 0.712 (kNN) | 0.824 (kNN) | 0.469 (kNN), 0.362 (D+) | PL §5g, §5i, §5k; REP §8 |
| Hu et al. reference | 0.567 (Hu CČC + KF) | 2.164 (kNN) | 2.101 (kNN) | 0.247 (300 frames); mean 0.297 full length | PL §5a, §5g, §5i, §8 |
| Phase 1 CRN baseline (mean) | 0.504 kNN / 0.466 CČC | 0.742 kNN | 0.781 kNN | — | PL §6 |
| Phase 0–1 base (median) | 0.461 | 0.714 | 0.741 | — | PL §7a; PR §5 |
| Phase 2 default (trio) | 0.402 (−12.9%) | 0.690 (−3.3%) | 0.714 (−3.7%) | — | PL §7a |
| Phase 3 hybrid (oracle labels) | 0.231 (−42.5%) | 0.644 (−6.7%) | 0.686 (−4.0%) | 0.283 (−24.8%); physics + F7 0.278 | PL §8 |
| Phase 4 label-free (tracks + 80% re-ID) | 0.274 (1.19×) | 0.693 (1.08×) | 0.746 (1.09×) | 0.354 (1.25×) | PL §9; P5 §1 |
| Phase 5a | 0.273 | 0.691 | 0.742 | — | P5 §11 finals; PR §5 |
| Phase 5d velocity model | 0.232 (−14.8%, p 4.7e-18) | 0.659 (−4.7%, p 2.1e-12) | 0.693 (−6.7%, p 5.5e-12) | — | P5 §11 |
| More data (742 videos), finals | — | 0.597 (−9.4%, p 3×10⁻²⁷) | 0.674 (−2.7%, p 6×10⁻⁸) | — | NSR §6 |
| Dev, 672 no-dev model, simulated tracker | — | 0.589 (current noise) | 0.670 (current) / 0.656 (×0.5) | — | NSR §5 |
| Dev, real TAPNext++ face value (pattern / plain) | — | 0.776 (+32%) / 1.033 (+75%) | 0.787 (+20%) / 0.946 (+44%) | — | NSR Step 2 |
| Dev, TAPNext++ + GRF sceptical filter (pattern) = best realistic single model | — | **0.640** (+8.7%) | **0.672** (+7.0%) | — | NSR Step 1 / 2e |
| Dev, plain cloth + GRF | — | 0.718 (+22%) | 0.761 (+16%) | — | NSR 2e |
| **Dev, 3-model ensemble + TAPNext++ + GRF (current best)** | — | **0.612** (−4.4%, p 7·10⁻⁷) | **0.620** (−7.7%, p 0.0005) | — | DRR §5; NSR |
| Mean over hidden particle-frames, same real-tracker runs | — | 0.878 | 0.818 | — | SFT §5.4; NSR tether |

### 5.2 Calibration (cov95, target 0.95)

| Setting | Value | Source |
|---|---|---|
| Online ACI sim / VR (Phase 1) | 0.94–0.96 | PL §6 |
| Phase 4 default sim / VR start / VR-mid / DOT | 0.96 / 0.95 / 0.94 / 0.66 (never-reappearing on DOT 0.21) | P5 §1 |
| Phase 5d finals | 0.973 (sim), 0.966 (VR start), 0.957 (VR-mid) | P5 §11 |
| Real trackers, face value | 0.74–0.93 | NSR Step 2 |
| Raw (uncalibrated) truth coverage, simulated tracker | 0.53–0.68 | NSR Step 2e |
| DOT, every option | 0.61–0.67 (Phase 3); ACI warm-start best 0.77–0.80 | PL §8, §6 |
| Multi-model ensemble | not checked | DRR §5 |

### 5.3 Tracker numbers (rendered VR-Folding, dev)

| Tracker | Moved re-ID pattern / plain | Filter VR-mid / VR start (pattern) | fps | Source |
|---|---|---|---|---|
| TAPNext++ | 44% / 35% | 0.787 (+20%) / 0.776 (+32%) | 17 | NSR Step 2 |
| CoTracker3 online | 30% / 17% | 1.119 (+71%) / 1.104 (+87%) | 20 | NSR Step 2 |
| Track-On2 | 28% / 23% | 1.162 (+85%) / 0.992 (+71%) | 8 | NSR Step 2 |
| Static baseline | 7% | — | — | NSR Step 2 |
| Coded ArUco 12×12 (alone) | 4–6% | 38–50% worse than TAPNext++ | — | NSR 2f |
| GRF sceptical filter cuts the penalty | pattern +20% → +7%; plain +44% → +16% | — | — | SDK; NSR 2e |

### 5.4 Floor and oracle tests

| Test | Result | Source |
|---|---|---|
| Perfect motion replaces the learned model (60 eps) | VR start 0.320 (−52%), VR-mid 0.381 (−46%); hold still 1.337 / 1.370 | P5 §11 |
| Process-noise floor, oracle observations (12 eps) | C low noise 0.148 / 0.141; F low noise + oracle obs 0.077 / 0.069 | NSR §2 |
| Label removal cost | perfect tracker 1.01–1.03× oracle; tracks + 80% re-ID 1.08–1.19× | PL §9 |
| Held particle, true value | 0.675 vs 0.672 | NSR Step 4 |
| Tether with true visible positions (mean metric) | −4.4% VR-mid, −7.4% VR start | NSR Step 4 option 2 |
| Smoother with truth at reappearance | −1.9% overall; −26% on the 19% that reappear | DRR §4 #8 |
| Oracle min(filter, hold-last) | −1.8% | DRR §4 #11 |
| "See this frame" with oracle observations (8 eps) | VR-mid 0.651 → 0.551 (−15.4%); VR start −7.5% | P5 §11 |
| Rigid transport from ≥ 3 visible anchors (radius 2.6) | 0.36 spacings, but only 4% coverage; 78% of hidden particle-frames have no visible particle in their rigid piece | SFT Fact 3; DRR §2.3 |

### 5.5 Error anatomy (latest, VR-mid dev, real tracker)

| Quantity | Value | Source |
|---|---|---|
| Wrong-layer share of hidden error | 61% (VR-mid and VR start) | NSR Step 4; DRR §6 |
| All 48 members on the other part | 62–66% of wrong-layer events (real tracker); 58–66% overall | NSR Step 4 |
| Right-layer / wrong-layer error | ~0.42–0.45 / 1.05–1.15 | NSR Step 4 |
| In-plane share of the squared error of wrong-layer estimates | 79% | DRR §2.1 |
| Median gap to the nearest other layer at wrong-layer events | 0.70 (p90 1.01) | DRR §2.1 |
| Error / ensemble spread at wrong-layer events | 0.94 (spread matches error) | DRR §2.1 |
| Particles hidden 11–40 frames | 57% of hidden error; move 2.6–5.5 spacings while hidden | DRR §2.2 |
| Local rigidity of hidden motion | Kabsch residual 0.245 vs 3.7–4.2 displacement (> 90% rigid) | SFT Fact 2; DRR §2.3 |
| Hidden cloth slack | \|x_i − x_j\|/g median 0.92; 39–43% < 0.9 | SFT Fact 4 |
| Crossed estimates | 22–23% of all hidden error | DRR §6 |
| Hidden particle-frames that ever reappear | 19% | DRR §4 #8 |
| Motion-model share of error | "About 80% of today's 0.69" | NSR §2 |
| Sim wrong-layer share | 10–14% | P5 §11 |

### 5.6 Real-data results (RGBench, 36 folds / 9 garments, no hidden ground truth)

| Result | Value | Source |
|---|---|---|
| Round 1 (5 T-shirt / shirt folds) | reappearance better than hold-last on 5/5 by 11–50%; final p90 better 5/5; "in front" worse 5/5 (12–24% vs 2–5%) | NSR real cloth round 1 |
| All 34 scored folds, plain reappearance | filter beats hold-last on 41%; final p90 on 74% | NSR; `real_all.json` |
| Moved-point reappearance rescoring (post hoc) | 90% of 30 folds; "7/9 garments at 100%" | NSR; SDK; `real_moved_reappear.json` |
| Tops-only model | reappearance 5/13 and 2/13; moved 73% (11 folds); final p90 better 10/13 | NSR |
| Real-camera free-space push | reappearance better on 2/5 or 1/5; p90 −40% | NSR round 2 |
| Registration error | 0.7–0.9 cm median, 1.6 cm p95 | NSR |

### 5.7 External SOTA comparison (VR-Folding Shirt Folding, all-surface Dcorr; external numbers, verified in VER)

| Method | Dcorr cm (spacings) | Source |
|---|---|---|
| GarmentNets | 6.40 (1.56) | SOTA §4; DRR §8.1 |
| GarmentTracking | 3.88 (0.95) | same |
| GaPT-DAR | 3.85 (0.94) | same |
| Guided Deformation Prior (Li et al.) | 2.36 (0.58) | same |
| Ours (estimate, not like-for-like) | hidden-only median 0.67 (~2.7 cm); estimated all-particle ~1.8–2.3 cm "with the simulated tracker" | DRR §8.1 (see Contradiction 31) |
