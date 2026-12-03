# The tracker, not the filter, limits speed

**Date:** 3 Dec 2026. **Project:** `D:\Perception`, a testing system / SDK for deformable object manipulation (DOM), cloth and garments first.

**What this document is.** A quantitative engineering assessment of the six architectures in `COMPLETE_DOM_ARCHITECTURE.md` (A1 to A6) and of the technologies on the ranked shortlist in `TECHNOLOGY_DISCOVERY.md`: computation, memory, sensor resolution and sampling, data throughput, communication latency, power, hardware cost, mechanical constraints, calibration, integration complexity, operating frequency, scalability and real-time feasibility. It contains a per-frame latency budget for the laptop and Jetson-class boards, a multi-rate design, bills of materials for the A3 instrumented test bench and a minimal A1/A2 robot cell, and trade-off tables. One gap that every earlier document flagged, the split of filter time between the motion-model forecast and the analysis step, was closed for this document with a microbenchmark on the project laptop (`studies/nd_feas_profile.py`, result `studies/results/nd_feas_profile.json`). All other arithmetic is in `studies/nd_feas_calc.py` (output `studies/results/nd_feas_calc.json`) and is quoted from its printout.

**Sibling documents.** `COMPLETE_DOM_ARCHITECTURE.md` (A1–A6), `TECHNOLOGY_DISCOVERY.md` (catalogue and 15-item shortlist), `TECHNOLOGY_TRANSFER_ANALYSIS.md` (TTA: how each of fifteen transfers T1–T15 would be done, with compatibility checks), `INNOVATION_OPPORTUNITIES.md` (hypotheses I-1 to I-19), `SYSTEM_BOTTLENECKS.md` (B1 to B12), `CROSS_DISCIPLINARY_EXPERIMENTS.md` (pre-registered tests, IDs X-01 to X-25), `EXPERIMENTAL_ROADMAP.md` (earlier experiments S1-01 to S6-04), `MATHEMATICAL_ANALYSIS.md` (earlier compute measurements, §11), `MASTER_RESEARCH_REPORT.md` (MASTER §n). Research notes are cited by file name from `research_notes/DOM interdisciplinary technology discovery/`.

**Evidence labels used everywhere.**

| Label | Meaning |
|---|---|
| **MEASURED** | Measured in this project. "MEASURED (microbenchmark)" means `studies/nd_feas_profile.py` on synthetic inputs with the real model architecture and random weights, on the project laptop (RTX 4050 Laptop GPU 6 GB, AMD Ryzen 5 8645HS 6-core CPU, 15 GB usable RAM) |
| **PUBLISHED** | Stated in the cited source; "(search summary)" means the note saw it only in a search excerpt; VENDOR CLAIM marks a company's own figure |
| **DERIVED** | Calculated here or in a note; the script and line of output are named |
| **ASSUMED** | Not sourced; a stated input or a judgement |
| **not found** | Searched for in this round's notes and not found. No price or specification below was invented |

---

**Bottom line.** The architecture this project can build first (A2, the belief-gated pipeline) is computationally feasible on the existing laptop at 5–10 Hz updates with 30 Hz prediction, but only after one engineering change and with one hard limit. The microbenchmark shows that the learned motion model is cheap: one 48-member ParticleFormer forecast step takes **5.9–10.5 ms** (MEASURED, microbenchmark), far inside a 33 ms frame, so predict-only steps at 30 Hz cost about a third of the GPU. The analysis step, which runs in float64 NumPy on the CPU in today's code, costs **23–129 ms** per frame depending on how many coordinates are observed, and dominates the filter; the same algebra in float32 on the GPU takes **2.7–7.4 ms**, a **16× speed-up** at a typical size (MEASURED, microbenchmark). With that port, the filter core fits in **69–77 ms** per frame including the tracker, **13–14.5 Hz** serially; without it the serial budget stays at the earlier **87–279 ms (3.6–11.4 Hz)**. The hard limit is the point tracker: TAPNext++ at **58.8 ms** per frame (MEASURED, ~17 fps) alone exceeds a 30 Hz period, so 30 Hz is reachable only by prediction between 5–8 Hz tracker updates; running tracker, 30 Hz prediction and updates at 10 Hz would occupy **83–98%** of the laptop GPU (DERIVED), which breaks the project's own rule of not saturating the GPU, so **5–8 Hz updates (53–84% busy)** is the realistic design. Jetson AGX Orin buys nothing over the laptop (bandwidth ratio about 1.07, DERIVED with an ASSUMED 192 GB/s for the laptop GPU), and Jetson AGX Thor about 1.4× on bandwidth-bound stages; only Thor's 128 GB memory matters, and only for a VLA (A4). Sensor bandwidth is never the constraint (one 1280×720 RGB-D stream is **138 MB/s**, an EM tracker with 32 coils about **0.04 MB/s**, DERIVED); the constraints are physical: metal near electromagnetic fields, cables in a test garment, and the unknown price of the EM tracker, which dominates the A3 bench and was **not found** in any note. Every other bench component with a published price sums to **$260–$1,198** (DERIVED); a minimal bimanual robot cell has published upper references of **$20,060–$32,998** for arms plus tactile fingertips (DERIVED from ALOHA under $20k and Mobile ALOHA $32k). The final N10 result sets the scaling of in-garment sensing: the gain is close to linear at **≈1.2–1.3% per beacon on VR-mid** (DERIVED fit), so 32 coils would extrapolate to roughly **−39% to −43% on VR-mid and −30% to −33% on VR start** (EXTRAPOLATION, not measured), which is a strong ground-truth instrument and a weak, expensive deployment sensor.

---

## 1. Measured compute splits the filter into a cheap forecast and a costly CPU analysis

### 1.1 What was measured, and how it agrees with earlier numbers

Before this round every budget in the package rested on two project measurements: TAPNext++ at about 17 fps on the RTX 4050, and 4–22 s per 100–140-frame filter episode in research code (MEASURED, brief; `computing_software_systems` Q9). Both notes and the architecture document listed the split between forecast and analysis as unmeasured. The microbenchmark measures the two kernels separately. It uses the exact ParticleFormer architecture of `perception/models/particleformer.py` (d = 128, 3 layers, 4 heads, feed-forward 256, two gripper tokens) with random weights, and the exact linear algebra of `perception/filters/enkf.py` (Laplacian-Cholesky process noise, cross-covariance, innovation covariance, Gaspari–Cohn localisation products, dense solve, perturbed update, per-point covariance for the recorder). It leaves out the tracker, association and sceptical gate, free-space and depth-order checks, the PBD physics referee and Python bookkeeping, so the real filter costs more per frame than the sum shown here.

| Kernel (48 members, 225 particles unless stated) | Median | p95 | Peak GPU memory | Label |
|---|---|---|---|---|
| Forecast, plain attention, fp32 | **5.9 ms** | 6.7 ms | 46 MiB (first run) | MEASURED (microbenchmark) |
| Forecast, 3-model split (16 members per model, as `MixTransition`) | 7.3 ms | 12.2 ms | 18 MiB | MEASURED (microbenchmark) |
| Forecast, surface-aware "geo" attention, fp32 | 10.5 ms | 11.0 ms | 117 MiB | MEASURED (microbenchmark) |
| Forecast, plain / geo, fp16 autocast | 6.2 / 5.7 ms | 6.7 / 6.3 ms | 32 / 100 MiB | MEASURED (microbenchmark) |
| Analysis, CPU float64, observed coordinates m = 150 / 337 / 675 / 1,300 | **22.8 / 36.1 / 61.7 / 128.8 ms** | 34 / 40 / 94 / 177 ms | host memory | MEASURED (microbenchmark) |
| Analysis, GPU float32, m = 337 / 675 / 1,300 | **2.7 / 3.8 / 7.4 ms** | 2.8 / 4.1 / 7.7 ms | — | MEASURED (microbenchmark; a port that does not exist in the repository) |
| Analysis, GPU float64, m = 675 | 12.5 ms | 12.6 ms | — | MEASURED (microbenchmark) |

Three cross-checks hold. The forecast time agrees with the earlier `MATHEMATICAL_ANALYSIS.md` §11 measurement on the real checkpoint (5.62 ms, 46.3 MiB at Q = 225, batch 48), and the achieved rate of **2.2 TFLOP/s** for the analytic 13.1 GFLOP per frame (DERIVED, `nd_feas_calc.py` §2) matches that document's ~2.3 TFLOP/s. The CPU analysis at m = 337 (36 ms) is in line with that document's 36.8 ms at p = 3 × 150. And the sum of forecast and analysis at a typical m of 337–675 (42–72 ms) sits inside the brief's 28.6–220 ms per research-code frame. Two warnings apply. Run-to-run variation is about **±20%** (the m = 675 CPU analysis measured 76.2 ms in a first run and 61.7 ms in the second; MEASURED). And the number of frames per episode is inconsistent across project documents: the brief says 100–140 frames, while `MATHEMATICAL_ANALYSIS.md` §11 reports 69 frames on average for dev with about 41 processed under VR-mid. With the latter, this session's dev runs (14 min for 70 VR-mid episodes, 27 min for 70 VR-start episodes, two processes sharing the GPU; MEASURED) correspond to **≈ 293 ms (VR-mid) and ≈ 335 ms (VR start) per frame** (DERIVED, `nd_feas_calc.py` §3), above the brief's range. The gap between the 42–72 ms core and the 293–335 ms observed per frame is the unprofiled remainder (physics referee, rendering for association, Python, GPU sharing); `MATHEMATICAL_ANALYSIS.md` §11 inferred the same without profiling. Profiling the real pipeline end to end is the first step of X-05 in `CROSS_DISCIPLINARY_EXPERIMENTS.md`.

### 1.2 Inside the CPU analysis: the solve and the process noise

At m = 675 the CPU analysis breaks down as follows (MEASURED, microbenchmark): dense solve **28.8 ms**, process-noise draw through the dense 225 × 225 Laplacian Cholesky factor **14.2 ms**, localisation products 6.9 ms, cross- and innovation covariances 3.2 ms, update 0.9 ms, recorder covariance 0.5 ms. The process-noise term is a pure implementation cost (a NumPy `einsum` that does not reach the BLAS library); the solve is algorithmic. Both move to the GPU cleanly, which is why the float32 port is 16× faster. Whether float32 changes the filter's numbers is not known; the port needs an equivalence test against the stored reference runs (the harness already reproduces reference numbers exactly, `COMPLETE_DOM_ARCHITECTURE.md` §1.4).

### 1.3 Per-frame latency budget, laptop and Jetson-class

All Jetson rows scale the GPU stages by memory bandwidth (laptop 192 GB/s, ASSUMED: 96-bit bus × 16 Gbps; `nvidia-smi` on this laptop reports a maximum memory clock of 8,001 MHz, which is consistent with 16 Gbps GDDR6 but does not report the bus width; AGX Orin 204.8 GB/s and AGX Thor 273 GB/s, PUBLISHED, `computing_software_systems` Q5). Bandwidth scaling is an ASSUMPTION: no TAPNext++ or ParticleFormer timing on any Jetson was found. CPU analysis is not scaled, because no measurement on a Neoverse CPU exists.

| Stage | Laptop RTX 4050 | Jetson AGX Orin 64 GB (×0.94) | Jetson AGX Thor T5000 (×0.70) | Label |
|---|---|---|---|---|
| Capture staleness (30 fps camera) | 0–33.3 ms | same | same | DERIVED (1000/30); sensor and USB latency **not found** |
| Transport, RGB-D 1280×720 frame (4.6 MB), zero-copy | ≈ 0.2 ms per hop | same | same | DERIVED from 0.045 ms per MB (PUBLISHED, [OSRF report](https://osrf.github.io/TSC-RMW-Reports/humble/sony-test-results/ROS-2_Fast-DDS_interprocess_performance-test-result.pdf)), linear scaling ASSUMED |
| Tracker (TAPNext++) | **58.8 ms** | ≈ 55 ms | ≈ 41 ms; ≈ 13 ms if TensorRT NVFP4 gave the 3.1× seen for GR00T (ASSUMED transferable) | MEASURED (laptop); DERIVED (Jetson) |
| Forecast (48 members) | 5.9–10.5 ms | 5.6–9.8 ms | 4.1–7.3 ms | MEASURED (microbenchmark); DERIVED |
| Analysis, today (CPU float64) | 36–129 ms (m = 337–1,300) | not measured | not measured | MEASURED (microbenchmark) |
| Analysis, proposed (GPU float32) | 2.7–7.4 ms | ≈ 2.5–6.9 ms | ≈ 1.9–5.2 ms | MEASURED (microbenchmark); DERIVED |
| Planning / supervisor | not measured | — | — | ASSUMED asynchronous |
| **Serial, today's research code** | **87–279 ms → 3.6–11.4 Hz** | 82–261 ms → 3.8–12.2 Hz | 62–196 ms → 5.1–16.3 Hz | DERIVED (`nd_feas_calc.py` §3) |
| **Serial, core with CPU analysis** | 102–198 ms → 5.0–9.8 Hz | — | — | DERIVED |
| **Serial, core with GPU analysis** | **69–77 ms → 13.0–14.5 Hz** | 65–72 ms → 13.9–15.5 Hz | 48–54 ms → 18.5–20.7 Hz | DERIVED |
| Sensing-to-estimate latency (core, GPU analysis, + staleness) | 69–110 ms | — | — | DERIVED |

The table settles three questions. A serial 10 Hz pipeline is reachable on the laptop once the analysis moves to the GPU and the research-code overhead is removed; a serial 30 Hz pipeline is not reachable on any listed board without cutting the tracker, because its time alone exceeds 33.3 ms everywhere except under an untested TensorRT conversion on Thor. And edge hardware gains little: Orin is the laptop's equal, Thor about 1.4×, consistent with `computing_software_systems` Q5's conclusion that Thor's advantage is memory capacity, FP4/FP8 cores and power envelope, not speed for this pipeline.

### 1.4 The multi-rate design that fits

Folding is quasi-static and no source showed that cloth folding needs 30 Hz state estimation (`computing_software_systems` Q9 Gaps), so the design runs four clocks and connects them through timestamped latest-value buffers rather than queues, so that a slow frame never blocks control (`computing_software_systems` Q1).

| Loop | Rate | Hardware | Cost per tick | Duty | Label |
|---|---|---|---|---|---|
| Servo, grip force, safety filter | ~1 kHz | robot controller or PREEMPT_RT Linux box, never the laptop (Windows has no hard real-time kernel, ASSUMED) | PREEMPT_RT worst case < 225 µs on a Pi 5; OSCBF > 1,000 Hz | — | PUBLISHED ([arXiv 2604.19275](https://arxiv.org/html/2604.19275); [arXiv 2503.06736](https://arxiv.org/pdf/2503.06736)) |
| Tactile reflex | 60–400 Hz | gripper electronics | ReSkin 400 Hz; GelSight controller 60 Hz | — | PUBLISHED (`sensing_instrumentation` Block 9; [arXiv 1910.02860](https://arxiv.org/abs/1910.02860)) |
| Predict (forecast only, known gripper pose) | 30 Hz | laptop GPU | 5.9–10.5 ms | 18–31% of the GPU | MEASURED (microbenchmark); DERIVED |
| Update (tracker + gate + analysis) | **5–8 Hz** | laptop GPU (+ CPU for the gate) | 58.8 ms + 2.7–7.4 ms | 31–53% of the GPU | MEASURED; DERIVED |
| Deliberate (planner, VLA chunks) | 1–10 Hz | laptop CPU, or a second GPU / server for a VLA | not measured; pi0 naive 105 ms, optimised 27.3 ms on an RTX 4090 | — | PUBLISHED ([arXiv 2510.26742](https://arxiv.org/html/2510.26742v1)) |
| Learn | offline | any | ~2–4 h per new motion-model member | — | MEASURED (`EXPERIMENTAL_ROADMAP.md` §0.3) |

Total GPU occupancy for tracker, 30 Hz prediction and GPU analysis on one GPU without overlap (ASSUMED no concurrency) is **53–64% at 5 Hz updates, 71–84% at 8 Hz, 83–98% at 10 Hz and 127–144% at the tracker's full 17 Hz** (DERIVED, `nd_feas_calc.py` §4). Keeping the CPU analysis instead would occupy the CPU for 18–64% of wall time at 5 Hz and 36–129% at 10 Hz (DERIVED; BLAS threading not measured). The recommended preset is therefore **predict 30 Hz, update 5 Hz by default and 8 Hz as the maximum**, with the analysis on the GPU; tracking on garment crops or every second frame (`computing_software_systems` Q9) is the lever for anything faster. Whether predict-only steps between updates lose accuracy is I-1, pre-registered as X-05.

---

## 2. Members scale linearly, particles do not, and sensors scale through the solve

### 2.1 Complexity derived from the code

Let N be the number of ensemble members, Q the number of tracked particles (state dimension n = 3Q), L = Q + 2 the number of transformer tokens, d = 128 the model width, and m the number of scalar observations in one analysis (three per observed particle plus pseudo-observations such as edge lengths, depth-only rows or beacon coordinates). From `perception/models/particleformer.py` and `perception/filters/enkf.py`:

| Component | Operation count (DERIVED from the code) | Dominant term at Q = 225 | Memory |
|---|---|---|---|
| Forecast (one step) | N · 2[L(f·d + d²) + 3(8·L·d² + 2·L²·d) + Q(d² + 3d)] (eq. 11.1 of `MATHEMATICAL_ANALYSIS.md`) | 13.1 GFLOP per frame for N = 48; attention share 0.29 | attention N · 4 heads · L² · 4 B per layer = **40 MB** at Q = 225, **625 MB** at Q = 900 |
| Process noise | 2 · Q² · 3 · N (dense Cholesky factor) | 14 ms on CPU (implementation-bound) | Q² floats |
| Cross-covariance and innovation covariance | 2·n·N·m + 2·m²·N | small | n·m and m² doubles: 3.6 MB each at m = 675 |
| Localisation | element products over n·m and m² | 6.9 ms on CPU (index gathers) | as above |
| Solve | (2/3)·m³ + 2·m²·n | **28.8 ms** of 54.5 ms at m = 675 | m² |
| Total analysis FLOP | — | 0.25 / 0.97 / 4.1 GFLOP at m = 337 / 675 / 1,300; 55 GFLOP at Q = 900, m = 2,700 | Sm 58 MB at m = 2,700 |

### 2.2 Measured exponents

| Scaling | Measured times | Log-log slope | Reading |
|---|---|---|---|
| Forecast vs members N (Q = 225) | 3.1 / 5.9 / 11.4 / 24.0 ms at N = 24 / 48 / 96 / 192 | **0.98** | Linear: members are cheap and batch cleanly |
| Forecast vs particles Q (N = 48) | 5.9 / 15.4 / 44.2 ms at Q = 225 / 450 / 900; geo attention 93 ms and 1.35 GB at Q = 900 | **1.45** | Between linear and quadratic; the L² attention term takes over as Q grows |
| CPU analysis vs m (Q = 225, N = 48) | 22.8 / 36.1 / 61.7 / 128.8 ms at m = 150 / 337 / 675 / 1,300 | **0.79** | Below the asymptotic m³ in this range because fixed costs (process noise) dominate small m |
| CPU analysis vs N (m = 675) | 52.1 / 61.7 / 73.4 / 106.1 ms at N = 24 / 48 / 96 / 192 | **0.33** | The solve does not depend on N |
| CPU analysis vs Q at fixed m = 1,350 | 199 → 409 ms for Q = 450 → 900 | ≈ 1.0 | State dimension enters linearly through the right-hand sides |
| GPU analysis (float32) | 2.7 / 3.8 / 7.4 ms at m = 337 / 675 / 1,300; 26.9 ms at Q = 900, m = 2,700 | ≈ 0.75 | Feasible at four times today's particle count |

All rows MEASURED (microbenchmark); slopes DERIVED (`nd_feas_calc.py` §2).

### 2.3 What the exponents mean for the three ways the system would grow

**More members.** Doubling members from 48 to 96 adds about 5.5 ms of forecast and 12 ms of CPU analysis (MEASURED, microbenchmark), so member count is not a speed problem. Halving to 24 saves about 3 ms, which is not worth it statistically: under a Gaussian assumption the relative standard error of the spread-based variance estimate is √(2/(N−1)), which is 0.21 at 48 members, 0.30 at 24 and 0.15 at 96 (DERIVED, `nd_feas_calc.py` §2; Gaussian ASSUMED). The earlier advice to cut members to 24 for speed (`computing_software_systems` Q9) is therefore withdrawn: the measured forecast is not the bottleneck, and a noisier spread would weaken exactly the gate (I-2, X-06) that A2 depends on.

**More particles.** Going from 225 to 900 particles multiplies the forecast by 7.5 (MEASURED) and the CPU analysis by about 7–11 (409–707 ms at m = 1,350–2,700, MEASURED), and the surface-aware attention variant reaches 1.35 GB of GPU memory. A finer mesh is affordable only with the GPU analysis (27 ms at m = 2,700) and plain attention (44 ms), giving a forecast-plus-analysis core of about 71 ms before the tracker (DERIVED) — 7.5 Hz with the tracker at its current speed. The textile note gives a reason not to bother: typical apparel bending lengths of 0.8–1.7 cm are already below the current 3.6–5.0 cm template spacing (DERIVED, `textile_garment_industry` Q1), so a finer mesh buys resolution for a property the camera cannot constrain under folds.

**More sensors.** Every new measurement enters the analysis as extra rows of m, so its cost runs through the solve. Thirty-two EM coils add 96 rows (5-DoF coils give position; the two angles would add 64 more), a tactile layer count adds one discrete reweighting per grasp, a depth-only or normal-only channel adds one row per pixel group. At today's CPU slope, 96 extra rows cost roughly 10 ms (DERIVED by interpolation between m = 675 and m = 1,300); on the GPU, under 1 ms. The value side of the same question is the final N10 result (`own_experiments.md`): K = 4 / 8 / 16 always-observed points moved the VR-mid headline by **−6.1% / −12.2% / −20.3%** and VR start by **−1.7% / −7.8% / −15.2%** (MEASURED). A least-squares line through the origin gives **−1.33% per beacon on VR-mid and −0.93% on VR start**; fitting only K ≥ 4 gives −1.16% and −1.10% per beacon (DERIVED, `nd_feas_calc.py` §5). Extrapolated linearly to the 32-coil limit of one NDI Aurora unit, the gain would be about **−39% to −43% on VR-mid and −30% to −33% on VR start**; reaching −30% would need about 23–24 coils on VR-mid and 29–32 on VR start (all EXTRAPOLATION, not measured; the measured range ends at K = 16). The cost side of the same line is unknown because the tracker price is not found, but its shape is clear: one Aurora unit carries at most 32 five-DoF coils (PUBLISHED, search summary, [NDI](https://www.ndigital.com/?p=180)), so anything beyond 32 points means a second unit and a second field generator in the same volume, which the notes do not cover.

---

## 3. Sensors: bandwidth is easy, physics and metal are hard

### 3.1 Data throughput

Raw rates, before compression (DERIVED, `nd_feas_calc.py` §1; byte sizes per sample are ASSUMED where marked).

| Stream | Raw rate | Per hour | Notes |
|---|---|---|---|
| RGB-D 1280×720 at 30 fps (8-bit RGB + 16-bit depth, ASSUMED formats) | **138.2 MB/s** | 498 GB | RGB alone 82.9 MB/s; 848×480: 61.1 MB/s; 640×480: 46.1 MB/s |
| Three RGB-D cameras at 1280×720 (A3 multi-view) | 414.7 MB/s | 1.49 TB | Needs separate USB controllers (ASSUMED) |
| DIGIT 360, one finger (PUBLISHED maximum, USB 3.0, [arXiv 2411.02479](https://ar5iv.labs.arxiv.org/html/2411.02479)) | 148 MB/s | 533 GB | Two fingers 296 MB/s; four (bimanual) 592 MB/s |
| NDI Aurora, 32 coils × 40 Hz × 32 B per record (record size ASSUMED) | **0.041 MB/s** | 0.15 GB | Bandwidth trivial; the rate is the limit (25 ms between samples, DERIVED) |
| Polhemus Viper, 16 sensors × 960 Hz × 32 B (ASSUMED) | 0.49 MB/s | 1.8 GB | — |
| ReSkin, 400 Hz × 15 values × 4 B | 0.024 MB/s | 0.09 GB | 15-D reading as used in [arXiv 2207.11196](https://arxiv.org/html/2207.11196) |
| XELA uSPa 44, 16 taxels × 3 axes × 500 Hz × 2 B (2 B ASSUMED) | 0.048 MB/s | 0.17 GB | — |
| Wrist force/torque, 6 axes × 500 Hz × 4 B | 0.012 MB/s | 0.04 GB | 500 Hz as in [arXiv 2509.26308](https://arxiv.org/abs/2509.26308) |
| Event camera at its peak 1.06 Gev/s × 4 B per event (4 B ASSUMED) | 4,240 MB/s | — | A peak sensor rate, not a sustained USB rate; real scenes produce far fewer events (ASSUMED) |
| Polarisation camera, 2448×2048 at 8 bits | 5.0 MB per frame | — | Frame rate **not found** |
| Ensemble state 48 × 225 × 3 fp32 at 30 / 10 Hz | 3.9 / 1.3 MB/s | 14.0 / 4.7 GB | The recorded bus for replay CI (`computing_software_systems` Q8) |
| Belief summary (225 × position + 3×3 covariance, fp32) at 30 Hz | 0.32 MB/s | 1.2 GB | The SDK's client interface |

USB 3.0 at 5 Gbit/s gives about 500 MB/s of payload after 8b/10b coding (ASSUMED, general knowledge), so one 1280×720 RGB-D stream uses about 28% and one DIGIT 360 finger about 30% of a controller (DERIVED). Transport between processes is negligible: zero-copy shared memory moves a 4.6 MB RGB-D frame in about 0.2 ms (DERIVED from 0.045 ms per MB, linear scaling ASSUMED). Storage, not bandwidth, is the data-engineering cost: raw RGB-D is about half a terabyte per camera-hour, so LeRobot v3's MP4 encoding (`computing_software_systems` Q6) is required for any multi-hour bench campaign; its compression ratio and storage cost per hour were **not found**.

### 3.2 Sensor specifications that decide feasibility

| Sensor (role) | Resolution / accuracy | Sampling, latency | Power | Price | Mechanical constraints | Calibration | Source |
|---|---|---|---|---|---|---|---|
| RGB-D camera, D455 class (all architectures) | not found in the notes | 30 fps capture; capture-to-host latency **not found** | not found | **not found** | needs a stable overhead mount | intrinsics, extrinsics to table and robot | brief; `computing_software_systems` Q9 Gaps |
| NDI Aurora V3 EM tracker (A3 ground truth) | 5-DoF **0.70 mm RMS** (1.40 mm 95% CI) cube / **1.10 mm RMS** (2.00 mm 95% CI) dome, in an EM-clean environment | **40 Hz**; latency not found; max **32 five-DoF** or 16 six-DoF coils | not found | **not found** | coils as small as **ø0.3 × 2.5 mm**; one cable per coil out of the garment; metal distorts the field; field-generator working volume **not found** | EM-to-camera registration (hand-eye style); distortion map near any metal | PUBLISHED (search summary), [NDI](https://www.ndigital.com/?p=180), [small sensor](https://ndigital.com/aurora-small-sensor) |
| Polhemus Viper (alternative EM) | **not found** | 240 Hz (VIPER 4), up to 960 Hz (VIPER 8/16); latency "as low as 1 ms" | not found | **not found** | sensor size not found | as Aurora | PUBLISHED, vendor, [Polhemus](https://www.polhemus.com/viper) |
| ReSkin / AnySkin (tactile layer count) | layer count 0/1/2/3 correct 1.000 / 0.999 / 0.866 / **0.478** (ReSkin kNN) | ReSkin **400 Hz**; AnySkin rate not found | not found | ReSkin **< $30** per skin (search summary); AnySkin not found | skin **< 3 mm** thick; magnetic: would conflict with an EM tracker or magnets nearby (ASSUMED) | per-skin classifier; AnySkin transfers zero-shot with a 13% drop vs 43% for ReSkin | PUBLISHED, [arXiv 2207.11196](https://arxiv.org/html/2207.11196), [arXiv 2409.08276](https://arxiv.org/html/2409.08276v2) |
| GelSight Mini / Wedge (grasp verification) | Wedge classifier 99.7% / 98.8% over 350 grasps | frame rate not found | not found | Mini **$499 at launch** (Sept 2022) | 32 mm wide × 28 mm thick | gel replacement (interval not found) | PUBLISHED, [arXiv 2509.03889](https://arxiv.org/html/2509.03889v1); `sensing_instrumentation` Block 9 |
| DIGIT 360 (multimodal fingertip) | ~8.3 M taxels; 7 µm features; force error 1.01 / 1.27 mN (normal / shear) | camera 240 fps, 4.17 ms frame delay; reflex 0.68–1.2 ms; vibration to 10 kHz; up to 148 MB/s | not found | **not stated** | area 2,340 mm² | per-sensor (not found) | PUBLISHED, [arXiv 2411.02479](https://ar5iv.labs.arxiv.org/html/2411.02479) |
| XELA uSPa 44 | 16 taxels × 3 axes, 0.1 gf resolution, up to 1,500 gf per point | 500 Hz, CAN bus | not found | not found | 22.6 × 24.6 × 5.5 mm | per-taxel (not found) | PUBLISHED by reseller, [Knoxlabs](https://www.knoxlabs.com/products/xela-robotics-uskin-uspa-44-tactile-patch) |
| Wrist force/torque (I-19) | not found | 500 Hz in the anomaly benchmark; detection latency 0–182 ms | not found | **not found** | adds wrist mass (not found) | nominal-demonstration windows per skill | PUBLISHED, [arXiv 2509.26308](https://arxiv.org/abs/2509.26308) |
| Event camera, Prophesee IMX636 / EVK4 | 1280×720 | latency < 100 µs at 1,000 lux; > 86 dB dynamic range | USB 3 bus-powered | **not found** | EVK4 30 × 30 × 36 mm, 40 g | event-to-frame alignment | PUBLISHED, [Prophesee](https://prophesee.ai/wp-content/uploads/2024/05/IMX636-Product-Brief-2024-v3.0.pdf) |
| Light table (transillumination, optional) | per-pixel ply count, no DOM spec; own N11: no gain as a location constraint | camera rate | not found | **ASSUMED low, not looked up** | translucent, non-metallic work surface; HDR exposure; dark fabrics block light (ASSUMED by analogy to NIR) | transmission per ply per fabric | `sensing_instrumentation` Block 11; own N11 |
| UV-fluorescent markers (A3 visible ground truth) | no spec | alternating UV / visible frames halve the effective rate | UV LEDs (not found) | **not looked up** | printed or inked on the test garment | marker detection and ID rate (to be measured) | [arXiv 2308.13678](https://arxiv.org/html/2308.13678v2) |
| THz time-domain scanner (static ground truth only) | axial 37.5 µm in air (DERIVED c/2B at 4 THz); 28 of 30 × 0.1 mm sheets resolved | raster: 50 × 50 cm garment **6.2 s** at 2 mm pixels and 10⁴ px/s, **25 s** at 1 mm; **27–108 s** with a 2,320 px/s line scanner (DERIVED) | not found | **from €100,000** | 18 mm focal lenses in the cited study | per-material refractive index | PUBLISHED, [PMC10550239](https://pmc.ncbi.nlm.nih.gov/articles/PMC10550239), [Fraunhofer HHI](https://www.hhi.fraunhofer.de/en/departments/pc/technologies-and-solutions/terahertz-sensors-and-systems/terawave-time-domain-spectrometer.html) |
| X-ray micro-CT (frozen states only) | 4.13 µm voxels ≈ 2.5 h; 0.53 µm ≈ 7.5 h (Rigaku nano3DX) | hours per scan | not found | **not found** (facility access) | shielded cabinet, ≤ 0.5 mR/h at 5 cm (21 CFR 1020.40) | radio-opaque threads for contrast | PUBLISHED, [Rigaku](https://www.rigaku.com/applications/xct2101), [21 CFR 1020.40](https://www.law.cornell.edu/cfr/text/21/1020.40) |
| 60 GHz FMCW radar (rejected) | range resolution **3.75 cm** at 4 GHz (DERIVED c/2B; matches TI) | — | — | not found | — | — | PUBLISHED, [TI](https://www.ti.com/document-viewer/lit/html/SWRA753) |
| UWB / UHF RFID (identity only) | UWB < 10 cm ranging, < 30 cm 3-D; RFID cm to < 30 cm | — | UWB tag needs a battery | RFID tag ~5 US cents (search summary) | one tag per garment | — | PUBLISHED, [Qorvo](https://www.qorvo.com/products/p/DWM3000), [Sensors 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4970029) |

The table makes one ratio explicit. The current VR-mid headline error of the best configuration, 0.620 particle spacings, is about **2.5 cm** (DERIVED: 0.620 × ~4 cm; MEASURED baseline B1 in `EXPERIMENTAL_ROADMAP.md` §0.4). An Aurora coil in a clean field is **23–35× finer** (DERIVED, `nd_feas_calc.py` §5), so even a degraded EM reading near a gripper has a large margin as ground truth. The same comparison rules out UWB and RFID (10–30 cm) as point sensors and confirms the radar rejection (3.75 cm range resolution versus 0.3–3 mm plies).

### 3.3 Calibration and synchronisation requirements

| Requirement | Why | Method in the notes | Measured accuracy |
|---|---|---|---|
| Camera intrinsics and extrinsics (table, robot, other cameras) | Every architecture back-projects tracks with depth | Standard (not detailed in the notes) | not found |
| EM-to-camera registration | Coil positions must land in the filter's frame and at template vertex IDs | Hand-eye-style calibration (`sensing_instrumentation` Block 1) | To be measured in X-22 |
| EM distortion near metal | Surgical studies found accuracy worse than datasheet near metal; one judged EM incompatible with a stereotactic setting | Static test with and without a gripper-sized metal object (I-11) | not found; X-22 measures it |
| Time synchronisation | Streams at 30 fps (camera), 40 Hz (Aurora), 400–500 Hz (tactile), 1 kHz (servo) must share one clock | Timestamped latest-value buffers on a recorded bus (`computing_software_systems` Q1, Q8) | not found |
| Tactile classifier per skin | Magnetic skins drift and differ between units | Per-skin training; AnySkin's zero-shot transfer (13% drop) vs ReSkin (43%) | PUBLISHED, [arXiv 2409.08276](https://arxiv.org/html/2409.08276v2) |
| Transmission per ply (light table) | T^n model needs T per fabric | Calibrate on the flat garment (1 ply known) | not found; X-19 measures it |
| Per-garment template and material preset | Motion model and gate thresholds depend on garment class | RFID identity lookup (A5), first flat view (A1/A2) | — |
| Gate thresholds | Even AUROC > 0.98 gave F1 21–89 with a fixed threshold in cabling | Set on dev, frozen for test (X-06, X-12) | PUBLISHED, [arXiv 2509.26308](https://arxiv.org/abs/2509.26308) |

### 3.4 Communication latency between modules

Transport inside one machine is effectively free: Fast DDS zero-copy about 0.045 ms per MB, iceoryx2 on a 0–800 ns scale, dora-rs claiming 10–17× faster than ROS 2 Python with no absolute numbers (PUBLISHED, `computing_software_systems` Q1). The latencies that matter are scheduling and application jitter: PREEMPT_RT worst case under 225 µs on a Pi 5 versus 13.4 ms worst case without RT under stress (the latter from a low-confidence secondary note), and about 3 ms spikes in a 1 ms ros2_control loop caused by per-cycle logging ([ros2_control #808](https://github.com/ros-controls/ros2_control/issues/808)). A remote VLA server (A4) adds network round-trip time, which was **not found** for any setup. Sensor-side latencies with published numbers: DIGIT 360 frame delay 4.17 ms, event camera < 100 µs, Viper ~1 ms; Aurora's latency was not found, but its 40 Hz rate alone means up to 25 ms between samples (DERIVED).

---

## 4. Six architectures, costed against the same budget

### 4.1 Feasibility profile per architecture

"Fits the laptop" uses the budget of §1.3. Integration complexity is a judgement (ASSUMED) from the number of new hardware interfaces and software modules each needs; costs use only published prices.

| Dimension | A1 Visibility-first | A2 Belief-gated | A3 Instrumented bench | A4 VLA + critic | A5 Process cell | A6 Supervised |
|---|---|---|---|---|---|---|
| Computational core | correspondence / keypoint network + classifiers; ResNet-34 forward 8–9 ms at 480×640 (MEASURED, `MATHEMATICAL_ANALYSIS.md` §11) | tracker 58.8 ms + forecast 5.9–10.5 ms + analysis 2.7–129 ms (MEASURED) | A2 offline at any speed + EM capture | A2 + VLA: pi0 naive 105 ms, optimised 27.3 ms on an RTX 4090; GR00T N1.7 39.9 ms on Thor (PUBLISHED) | PLC sequencing, photocells (rates not found) | A2 + operator UI |
| Memory | small (no ensemble) | ensemble 0.26 MB; GPU tens to hundreds of MiB for the forecast (MEASURED); tracker VRAM **not measured** | as A2 + recording (≈ 0.5 TB per camera-hour raw, DERIVED) | pi0 inference **> 8 GB**; OpenVLA ~15 GB bf16 (PUBLISHED) | small | as A2 |
| Sensors and sampling | 1 overhead RGB-D at 30 fps; wrist cameras optional; tactile at grasp (60–400 Hz) | A1 + belief at 5–8 Hz update, 30 Hz predict | 2–3 RGB-D + EM 40 Hz (≤ 32 coils) + UV frames + tactile | A1 cameras (TCAM: 4 wrist cameras) | photocells, suction ΔP, EA capacitance, RFID | as A2 |
| Data throughput | 46–138 MB/s per camera (DERIVED) | same + 1.3–3.9 MB/s ensemble | 415 MB/s for three cameras; EM 0.04 MB/s | same as A1 + VLA images | event-scale | as A2 + operator video (not found) |
| Operating frequency | one decision per primitive | update 5–8 Hz, predict 30 Hz, decisions per stroke | capture 30 fps / 40 Hz; evaluation offline | VLA chunks 1–10 Hz executed at 20–30 Hz | industrial items/h: 600–1,500 (VENDOR CLAIM) | autonomy as A2; human seconds (Weave 5–10 s corrections) |
| Real-time feasibility on the laptop | **yes** (no ensemble) | **yes at 5–8 Hz** after the GPU analysis port; 3.6–11.4 Hz today | **yes** (no real-time requirement) | **no**: pi0 does not fit 6 GB with the tracker; Thor ($3,499) or a server | n/a (PLC) | **yes** (as A2) |
| Power | robot + laptop (laptop GPU power **not found**; `nvidia-smi` reports N/A) | same | EM tracker power not found | Thor 40–130 W; Orin 15–60 W (PUBLISHED / secondary) | industrial machines not found | as A2 |
| Hardware cost (published only) | arms $20k–$32k upper references; tactile < $30–$499 | same as A1 | EM **not found**; known items $260–$1,198 | A1 + Thor $3,499 | **not found** (Grabit Stackit robots reportedly $100,000 each) | A2 + teleop $250–$20k |
| Mechanical constraints | gripper geometry; single-ply fingertip on crumpled garments unproven | same | **no metal near the field**; cables in the garment; non-metallic table | as A1 | fixtures, suction table, folding board (specs **not found**) | operator station |
| Calibration | camera–robot | + gate thresholds, ACI, tracker noise model | + EM registration and distortion map, time sync | + VLA fine-tuning (LoRA > 22.5 GB) | per-SKU programs | + help-request thresholds |
| Integration complexity (ASSUMED judgement) | medium: robot, gripper, state machine | medium: A1 + supervisor (most software exists) | high: EM, multi-camera sync, garment sewing | high: VLA serving, data pipeline, robot | high (mechanical), low (software) | medium: UI and intervention logging |
| Scalability | more garment types need data | members cheap; particles 1.45 power; sensors through m (§2) | ≤ 32 coils per Aurora; more needs a second unit | VLA data scale (LeHome winner: ≈12,500 sim rollouts + 792 own + 500 organiser real episodes) | one cell per item stream | operator hours scale with interventions |
| Verdict | feasible; needs a robot | **feasible now offline; online after port** | feasible except for an unknown price and metal risk | not feasible on owned hardware | out of scope for a research budget | feasible as a mode of A2 |

### 4.2 Feasibility of the shortlist technologies

Shortlist ranks from `TECHNOLOGY_DISCOVERY.md`. Compute figures are MEASURED or DERIVED above; cost is the cheapest published figure.

| Rank | Technology | Compute / rate | Hardware cost | Main engineering constraint | Real-time feasible? | Experiment |
|---|---|---|---|---|---|---|
| 1 | Reveal / verify scheduling from EnKF spread | spread is free inside the analysis; a reveal costs robot time: holding 4 cm needs 29 reveals/min, i.e. **2.4–9.7× real time** at an ASSUMED 5–20 s per reveal (DERIVED) | $0 software | only between strokes; at 1–3 reveals of 5–10 s per garment a 90–120 s cycle drops from 30–40 to **24–38 FPH** (DERIVED, ASSUMED reveal times) | yes (per stroke) | X-06, X-07 |
| 2 | EM-coil test-kit garment | 40 Hz, 0.04 MB/s; +96 analysis rows | **not found** | metal, cables, 32-coil cap | yes for recording | X-22, X-23 |
| 3 | Constrain-and-pin folding | none | fixtures **not found** | needs a robot or jig | yes | X-15 |
| 4 | Log-at-covering prior | negligible (per-region switch) | $0 | only valid where buried cloth does not move | yes | X-09 |
| 5 | Tactile layer-count fingertip | 400 Hz; one reweighting per grasp | < $30 (ReSkin) to $499 (GelSight Mini) | 0.478 at 3 layers; magnetic skins near EM | yes | X-13, X-20 |
| 6 | Single-ply gripper | gripper-local | Schmalz, Grabit, EA fingertip prices **not found** | crumpled-garment success not published | yes | needs a robot (A1/A2 cell) |
| 7 | Innovation (NIS) monitor + BT recovery | negligible (innovations already computed) | $0 | threshold selection | yes | X-12 |
| 8 | Confidence-gated state machine | per decision | $0 | gate on/off never ablated | yes | X-06, X-25 |
| 9 | Hang-and-regrasp reset | robot time (not found) | needs a robot | slow action | per stroke | X-07 (simulated) |
| 10 | UV-fluorescent marker garment | alternating frames halve rate | not looked up | ink visible to the tracker? (`EXPERIMENTAL_ROADMAP.md` S5-02) | yes | S5-02, X-23 |
| 11 | Task-relevant observability | offline Gramian: 0.2 s per hidden-only window (MEASURED), ≈ 3.2 s and 1.2 GB peak per full window (estimate), `MATHEMATICAL_ANALYSIS.md` §11 | $0 | — | offline | X-10 |
| 12 | Multi-rate execution on a recorded bus | §1.4 | $0 | analysis port; tracker rate | yes at 5–8 Hz | X-05 |
| 13 | Knit/woven + friction-class prior | none at run time | $0 | PBD friction not physical (ASSUMED) | yes | X-16 |
| 14 | Pattern-aware template | none at run time | $0 | annotation | yes | X-18 |
| 15 | UMI-type hand-held gripper + tactile finger | — | ≈ $200 (secondary) + < $30 | primary BOM not opened | yes | X-20, X-23 |

---

## 5. Bills of materials: the bench costs little except the one instrument that matters

### 5.1 (a) A3 instrumented test bench, human-manipulated configuration (A3-H)

| Item | Qty | Specification | Unit price | Label / source |
|---|---|---|---|---|
| EM tracking system (NDI Aurora V3 class: field generator, control unit, sensor interface units) | 1 | 32 five-DoF coils max, 40 Hz, 0.70 / 1.10 mm RMS | **not found** | `sensing_instrumentation` Block 1 |
| Five-DoF micro-coils sewn at template vertices | 8 (pilot) – 32 | smallest ø0.3 × 2.5 mm | **not found** | [NDI small sensor](https://ndigital.com/aurora-small-sensor) |
| Alternative: Polhemus Viper | 1 | 240–960 Hz, ~1 ms latency; accuracy not found | **not found** | [Polhemus](https://www.polhemus.com/viper) |
| RGB-D cameras (D455 class), top + oblique | 2–3 | 30 fps | **not found** | brief |
| UV-fluorescent ink and UV LED illumination | 1 set | alternating UV / visible | **not looked up** | [arXiv 2308.13678](https://arxiv.org/html/2308.13678v2) |
| Non-metallic work table and camera rig | 1 | no metal within the EM volume | **not found** | `COMPLETE_DOM_ARCHITECTURE.md` §4 |
| Light panel under a translucent top (optional, X-19) | 1 | LED panel + diffuser | **ASSUMED low, not looked up** | `sensing_instrumentation` Block 11 |
| UMI-type hand-held gripper | 1 | GoPro-based, 3D-printed | **≈ $200** | secondary source, `hardware_mechanisms` Q4 |
| Tactile fingertip, ReSkin class | 2 | 400 Hz, < 3 mm thick | **< $30** each | PUBLISHED (search summary), [arXiv 2111.00071](https://arxiv.org/pdf/2111.00071.pdf) |
| or GelSight Mini | 2 | 32 × 28 mm | **$499** each at launch (2022) | PUBLISHED, `sensing_instrumentation` Block 9 |
| Test garments (several identical copies, instrumented and plain) | 4+ | — | **not found** | — |
| PVA stiffener for control conditions (X-21) | per shirt | water-soluble | **< $0.10** per shirt (founder estimate) | [Wikipedia: Sewbo](https://en.wikipedia.org/wiki/Sewbo) |
| Micro-CT session for one frozen folded state (optional) | 1–3 | hours per scan | **not found** (facility access) | `medical_scientific_emerging` T3 |
| THz scan table (not recommended) | — | from €100,000 | **€100,000+** | [Fraunhofer HHI](https://www.hhi.fraunhofer.de/en/departments/pc/technologies-and-solutions/terahertz-sensors-and-systems/terawave-time-domain-spectrometer.html) |
| Compute | — | existing laptop | owned | — |
| **Known-price subtotal** | | | **$260 (ReSkin path) / $1,198 (GelSight path)** | DERIVED, `nd_feas_calc.py` §8 |

Lead times: **not found** for every item. Running the bench for a statistically useful real comparison needs roughly **60–130 paired episodes** to detect a 5% effect (DERIVED, MASTER §15 via `SYSTEM_BOTTLENECKS.md`); at an ASSUMED 3–10 minutes per episode including reset, two arms of that comparison take **6–43 hours of bench time** (DERIVED, `nd_feas_calc.py` §9).

### 5.2 (b) Minimal A1/A2 robot cell

| Item | Qty | Specification | Unit price | Label / source |
|---|---|---|---|---|
| Bimanual arms, low-cost (SO-ARM101 class, as in LeHome 2026) | 2 | 6-DoF | **not found** | `complete_systems_bottlenecks` Q1 |
| or ALOHA teleoperation system | 1 | whole teleop system | **under $20k** | PUBLISHED, [arXiv 2304.13705](https://arxiv.org/pdf/2304.13705.pdf) |
| or Mobile ALOHA (upper reference, includes base, batteries, cameras, GPU) | 1 | — | **$32k** | PUBLISHED, [arXiv 2401.02117](https://arxiv.org/pdf/2401.02117.pdf) |
| or ViperX 300 arms (vendor breakdown, secondary) | 2 | — | ≈ $7,000 each | secondary, [roboticscenter.ai](https://www.roboticscenter.ai/blog/mobile-aloha-cost) |
| UR5 / Franka / xArm (as in CoRL 2025 and others) | 2 | — | **not found** | `hardware_mechanisms` Q4 |
| Parallel-jaw grippers or a single-ply gripper (TCAM-style 3D-printed; EA fingertip; Schmalz SNG-M 80 g) | 2 | — | **not found** | `hardware_mechanisms` Q1 |
| Tactile fingertips | 2–4 | ReSkin / GelSight Mini | < $30 / $499 each | as §5.1 |
| Overhead RGB-D camera; optional wrist cameras | 1 + 2–4 | 30 fps | **not found** | — |
| Wrist force/torque sensor (only for X-24) | 2 | 500 Hz | **not found** | `control_automation_fieldrobotics` Q3 |
| Real-time controller (Linux PREEMPT_RT box) | 1 | < 225 µs worst case on a Pi 5 | **not found** | [arXiv 2604.19275](https://arxiv.org/html/2604.19275) |
| Folding board, pins, suction table (A5 fixtures) | — | — | **not found** (no product specs) | `hardware_mechanisms` Q3 Gaps |
| Edge compute (only if the laptop cannot ride on the robot) | 1 | AGX Orin 64 GB | **$1,999** | PUBLISHED, [Newegg](https://www.newegg.com/nvidia-jetson-agx-orin-developer-kit-64gb-256-bit-lpddr5-204-8gb-s/p/N82E16813190036) |
| A4 add-on: Jetson AGX Thor dev kit | 1 | 128 GB, 40–130 W | **$3,499** | PUBLISHED, [Hackster](https://www.hackster.io/news/nvidia-tells-resellers-to-open-jetson-agx-thor-developer-kit-orders-at-3-499-06e8cbf52441) |
| A6 add-on: GELLO leader arms | 2 | — | ≈ $250 each (secondary) | `hardware_mechanisms` Q4 |
| **Known-price subtotals** | | | ALOHA + 2 ReSkin **$20,060**; Mobile ALOHA + 2 GelSight Mini **$32,998**; + Orin $1,999; + Thor $3,499 | DERIVED, `nd_feas_calc.py` §8 |

Lead times and current availability: **not found** for every platform. The project memory records that no robot exists today; every robot-dependent experiment (X-24, X-25) waits for this cell.

---

## 6. Trade-offs: accuracy, reliability, cost and complexity pull in different directions

### 6.1 Measuring buried cloth

| Option | Accuracy | Reliability evidence | Cost | Complexity | Own test |
|---|---|---|---|---|---|
| EM coils (Aurora class) | 0.70–1.10 mm RMS clean field (PUBLISHED) | degraded near metal (search summaries) | not found | high (sewing, cables, registration) | N10: ≈ 1.2–1.3% per point on VR-mid in simulation (DERIVED fit) |
| Capacitive e-textile | 1 cm on 22.5 cm patches, lab (PUBLISHED) | one group; no robot validation | not found | high (per-garment learned model) | — |
| IMU array in fabric | orientation only; accuracy not found | preprint | not found | high | — |
| Transillumination | ply count, no position | no DOM study | ASSUMED low | medium (translucent table, HDR) | N11: **+3.0% / +6.0% worse** as a location constraint (MEASURED) |
| THz scanner | 37.5 µm axial (DERIVED) | no garment study | ≥ €100k | high; 6–108 s per garment | — |
| Micro-CT | µm voxels | trivial layer separation | not found | offline only; hours per scan | — |
| Reveal actions | resets buried error at a reveal | standard in industry and working robots | robot time | low (software) + robot | N12: 29/min for ~4 cm; 0/min median at ~8 cm (MEASURED) |
| Pinning / fixtures | removes carried drift by design (hypothesis) | industrial practice | fixtures not found | medium | X-15 pending |

### 6.2 Verifying a grasp

| Option | Accuracy | Rate | Cost | Constraint |
|---|---|---|---|---|
| ReSkin layer count | 0.999 (1 layer), 0.866 (2), 0.478 (3) | 400 Hz | < $30 | magnetic; per-skin calibration |
| GelSight Wedge outcome classifier | 98.8–99.7% over 350 grasps | not found | Mini $499 at launch | gel wear (not found) |
| EA self-sensing capacitance | contact, adhesion, drop (validated closed loop) | not found | not found | needs an EA gripper; parasitic capacitance |
| Suction ΔP | grip and multi-ply detection (numbers paywalled) | not found | not found | porous fabric |
| Wrist F/T anomaly detection | AUROC > 0.96 for large anomalies, 0.14–0.37 for subtle ones | 500 Hz; 0–182 ms latency | not found | cloth forces may be in the subtle regime (X-24) |
| Vision only | image-based single-layer grasp 8/10 → 2/10 on unseen patterned cloth | camera rate | $0 | generalisation |

### 6.3 Compute platform

| Platform | Memory | Bandwidth | Price | Power | Serial core (GPU analysis) | Use |
|---|---|---|---|---|---|---|
| Laptop RTX 4050 (owned) | 6 GB VRAM, 15 GB RAM | 192 GB/s (ASSUMED) | owned | not found | 69–77 ms (DERIVED) | A1, A2, A3, A6 |
| Jetson AGX Orin 64 GB | 64 GB | 204.8 GB/s | $1,999 | 15–60 W (secondary) | ≈ 65–72 ms (DERIVED, bandwidth-scaled) | on-robot A2 only |
| Jetson AGX Thor T5000 | 128 GB | 273 GB/s | $3,499 dev kit | 40–130 W | ≈ 48–54 ms (DERIVED, bandwidth-scaled) | A4 on-robot |
| Remote GPU server | — | — | **not found** | — | — | A4 off-robot (LeRobot / openpi client-server) |
| Hailo-10H | 8 GB | — | not found | < 2.5 W typical | cannot run a custom EnKF | fixed CNNs only |

### 6.4 Estimator configuration

| Setting | Forecast | CPU analysis | GPU analysis | Spread noise (rel. SE of variance) | Verdict |
|---|---|---|---|---|---|
| 24 members, 225 particles | 3.1 ms | 52 ms | — | 0.30 | saves 3 ms, costs 43% noisier spread: no |
| **48 members, 225 particles (today)** | **5.9–10.5 ms** | **36–129 ms** | **2.7–7.4 ms** | **0.21** | keep; port analysis to GPU |
| 96 members, 225 particles | 11.4 ms | 73 ms | not measured | 0.15 | affordable if the gate needs a steadier spread |
| 48 members, 900 particles | 44–93 ms | 409–707 ms | 27 ms | 0.21 | only with GPU analysis; little value below bending length |

All MEASURED (microbenchmark) or DERIVED; spread noise assumes Gaussian members (ASSUMED).

### 6.5 Architecture

| Architecture | Accuracy on buried cloth | Reliability evidence | Known cost | Complexity (ASSUMED) |
|---|---|---|---|---|
| A1 | none (avoids it) | lab / competition | $20k–$33k cell | medium |
| A2 | calibrated estimate, ~2.5 cm VR-mid today | none for spread gating | same + $0 software | medium |
| A3 | ≤ 32 points at ~1 mm | none (no bench exists) | EM not found + $260–$1,198 | high |
| A4 | VLA implicit | competition 2026 | cell + $3,499 | high |
| A5 | removed by design | industrial | not found | high mechanically |
| A6 | human | commercial | cell + $250–$20k teleop | medium |

---

## 7. Where this document departs from the spine and the sibling documents

| Item | Earlier statement | Evidence now | Resolution |
|---|---|---|---|
| "EnKF predict ≥ 30 Hz" (spine §4) | Unmeasured; forecast/analysis split "needs profiling" | Forecast 5.9–10.5 ms per 48-member step (MEASURED, microbenchmark) | Feasible in isolation; research-code overhead still unprofiled (X-05) |
| Laptop serial budget 87–279 ms (spine §4, `COMPLETE_DOM_ARCHITECTURE.md` §1.3) | Treated as the ceiling | Core with GPU analysis 69–77 ms (DERIVED from MEASURED kernels); dev-run per-frame cost 293–335 ms with two processes sharing the GPU (DERIVED, frame counts from `MATHEMATICAL_ANALYSIS.md`) | The 87–279 ms range is neither a floor nor a ceiling; the real pipeline has 150–250 ms of unprofiled overhead per frame, and the core can reach 13–14.5 Hz |
| "Reduce members from 48 to 24" (`computing_software_systems` Q9) | Proposed speed lever | Forecast is not the bottleneck; spread noise +43% | Withdrawn |
| Episode length | Brief: 100–140 frames | `MATHEMATICAL_ANALYSIS.md` §11: 69 frames mean on dev, ≈ 41 processed under VR-mid | Unresolved inconsistency; per-frame figures derived from per-episode times differ by up to 3× depending on which is right |
| N10 in `COMPLETE_DOM_ARCHITECTURE.md` and `INNOVATION_OPPORTUNITIES.md` | Partial (K = 8 VR start and K = 16 pending) | Final: −6.1 / −12.2 / −20.3% (VR-mid), −1.7 / −7.8 / −15.2% (VR start); go rule failed; ≈ 1% per beacon | Coils are a ground-truth instrument; 32 coils extrapolate to −30% to −43% (EXTRAPOLATION) |
| RTX 4050 bandwidth 192 GB/s | ASSUMED | `nvidia-smi` maximum memory clock 8,001 MHz is consistent with 16 Gbps GDDR6; bus width not reported | Still ASSUMED |
| Spine §1: EM is "a test-kit / ground-truth instrument" | — | Consistent with N10's linear gain and the missing price | Confirmed |
| TTA §8: K = 16 is the largest accuracy gain the project has measured, which argues for a live-measurement mode on the bench | `COMPLETE_DOM_ARCHITECTURE.md` §12 left live coils out of every architecture | Compute cost of a live mode is small (96 extra analysis rows: ≈ 10 ms CPU, < 1 ms GPU, DERIVED §2.3); its value is ≈ 1% per coil | Feasible at no extra compute on the A3 bench; it stays a bench mode, not a deployment sensor |

---

## Conclusion

The compute question this project has carried for months has a concrete answer: the learned motion model is not the problem, a float64 CPU solve and an unoptimised noise draw are, and both disappear with a GPU port that the microbenchmark says is worth about 16×. That moves the real-time limit to the tracker, which no affordable edge board fixes, and it turns the multi-rate design from an aspiration into a budget: 30 Hz prediction, 5–8 Hz updates, half to four-fifths of one laptop GPU. Members are cheap and should stay at 48 or rise; particles and sensors are paid for through the analysis, which is also where any new measurement will land.

The money question has a sharper answer than the compute one. Almost everything a test bench needs is cheap or owned, and almost everything a robot cell needs has a published upper reference in the tens of thousands of dollars; the single item that decides the project's most distinctive product, an electromagnetic tracker, has no published price and a documented weakness near metal. The first purchase decision is therefore not a purchase but a quote and a metal test (X-22), and the final N10 line already says what the instrument is worth: about one percent of headline error per coil as a sensor, and the only route to real hidden ground truth as an instrument.
