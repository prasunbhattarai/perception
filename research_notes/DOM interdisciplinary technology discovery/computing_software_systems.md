# Computing architectures, software frameworks and systems engineering for a real-time modular DOM system (as of 3 Dec 2026)

Scope note: this round used about 26 search and fetch calls. Every number below is marked PUBLISHED (with source), DERIVED (arithmetic shown) or ASSUMED. Where a primary source was not opened this round, the item is in Gaps, not stated as fact. Several technologies the task named (Taichi, SAPIEN/ManiSkill3 cloth, Drake/LCM, Ceres, iSAM2 timings, JAX filter libraries, Apple silicon and AMD/Intel NPUs, SpiNNaker2, runtime-monitor tools) had no verified numbers this round. They are listed under Gaps so a later round can close them.

---

## Q1. Robot middleware, real-time data flow, deterministic scheduling

### Takeaway
For a one-machine, GPU-heavy perception→estimation→control pipeline, the transport is not the bottleneck: shared-memory zero-copy paths move megabyte frames in tens of microseconds (Fast DDS SHM, about 0.045 ms at 1 MB) or less (iceoryx2, nanoseconds). The compute stages take tens to hundreds of milliseconds. Pick middleware for modularity, recording and replay, and an easy path to a real robot (ROS 2 and ros2_control, or dora-rs with its ROS 2 bridge), not for raw speed. Hard real-time matters only in the inner joint-control loop (PREEMPT_RT, 1 kHz), which stays separate from the 10–30 Hz perception loop.

### Cited Findings

**Block: ROS 2 with zero-copy transports (Fast DDS SHM / loaned messages, rmw_zenoh, rmw_iceoryx2)**
- Name / source: ROS 2 middleware layer (RMW) implementations. Fast DDS report [OSRF TSC report](https://osrf.github.io/TSC-RMW-Reports/humble/sony-test-results/ROS-2_Fast-DDS_interprocess_performance-test-result.pdf); [rmw_iceoryx2](https://github.com/ekxide/rmw_iceoryx2); [rmw_zenoh](https://index.ros.org/r/rmw_zenoh).
- Original problem / field: inter-process messaging for robots and autonomous driving.
- Principle: publish/subscribe. Zero-copy means the publisher writes into a shared-memory segment ("loaned message") and subscribers get a pointer, so there is no serialisation or copy.
- Maturity class: (1)/(2). ROS 2 is used in DOM labs. Zero-copy is used in autonomous driving.
- DOM problem: moving RGB-D frames (about 640×480×(3+2) bytes ≈ 1.5 MB, DERIVED) and 225-point × 48-member ensembles between tracker, estimator, planner and controller processes, without copies, and recording them.
- Published specs:
  - Fast DDS localhost, 1 MB buffer: zero-copy about 0.045 ms vs UDP about 0.67 ms (PUBLISHED, [OSRF/Sony report](https://osrf.github.io/TSC-RMW-Reports/humble/sony-test-results/ROS-2_Fast-DDS_interprocess_performance-test-result.pdf), via search summary).
  - iceoryx2 latency is plotted on a 0–800 ns scale on an i7-13700H and a Raspberry Pi 4B (PUBLISHED, [RoSCon 2024 talk](https://roscon.ros.org/2024/talks/iceoryx2__A_Journey_to_Becoming_a_First-Class_RMW_Alternative.pdf)).
  - rmw_iceoryx2 v0.1.0 is an alpha targeting Rolling ([ROS Discourse](https://discourse.openrobotics.org/t/rmw-iceoryx2-v0-1-0-release/40996)). Its README says the ROS 2 stack adds overhead above iceoryx2's nanosecond floor ([repo](https://github.com/ekxide/rmw_iceoryx2)).
  - rmw_zenoh pre-built binaries exist for Humble, Jazzy and Lyrical. Humble and Jazzy+ nodes discover each other but silently fail to communicate, because a type hash is embedded in the Zenoh keys ([Stereolabs docs](https://docs.stereolabs.com/docs/integrations/ros-2/using-zenoh-as-middleware)).
  - A 2025 paper reports that the remaining ROS 2 zero-copy DDS paths keep conversions and copies along the sensor-to-application path, and that tail latency stays sensitive to background load. Its custom SIM transport shows up to 98% lower transport latency than Fast DDS SHM and Zenoh on a Jetson Orin Nano ([arXiv 2510.11448](https://arxiv.org/html/2510.11448v1)).
- Licence: Apache-2.0 for ROS 2 core and most RMWs (ASSUMED. Licence files were not opened this round).
- Evidence for transfer: the transport cost is negligible next to the stages. 0.045 ms vs a 33 ms frame period is 0.14% (DERIVED: 0.045/33.3).
- Limitations: tail latency under load (above); distro incompatibilities (rmw_zenoh); rmw_iceoryx2 is alpha.
- Fit: a secondary concern. Moving data is solved. The bottleneck is compute in the tracker and the EnKF.
- Where it sits: the backbone bus between all modules, plus rosbag2 or MCAP recording for replay-based CI.

**Block: dora-rs (Dataflow-Oriented Robotic Architecture)**
- Name / source: [github.com/dora-rs/dora](https://github.com/dora-rs/dora); paper [arXiv 2602.13252](https://arxiv.org/html/2602.13252v1).
- Principle: a declarative dataflow graph (YAML). Messages above 4 KB go over zero-copy shared memory (Zenoh SHM data plane, nodes publish directly and bypass the daemon). Payloads are encoded as Apache Arrow IPC.
- Maturity: (4). It is used with LeRobot-class hobby arms. I found no DOM use.
- Published specs:
  - "dora 1.0 is out". The linked post filename suggests 2026-09-02, so the date is unconfirmed.
  - Licence Apache-2.0.
  - The README claims "10-17x faster than ROS2 Python", with no absolute latencies or message sizes given. It also claims flat latency from 4 KB to 4 MB, again with no numbers.
  - Rust and Python ≥3.11 are first-class, C/C++ are supported, and there is an experimental ROS 2 bridge (all PUBLISHED, [repo README](https://github.com/dora-rs/dora)).
  - The paper reports "up to 31.4×" lower transmission latency and "effectively negligible" (de)serialisation overhead. The baseline was not visible in the snippet ([arXiv 2602.13252](https://arxiv.org/html/2602.13252v1)).
- Fit: attractive for a Python- and PyTorch-heavy research SDK, because Arrow buffers map cleanly to numpy and torch. Its ecosystem (drivers, ros2_control equivalents) is thinner than ROS 2.
- Where it sits: an alternative backbone for the perception and estimation graph. Bridge to ROS 2 for robot drivers.

**Block: Real-time kernel and control loop (PREEMPT_RT + ros2_control)**
- Published specs:
  - PREEMPT_RT on a Raspberry Pi 5 cut worst-case scheduling latency by about 88%, to under 225 µs. The remaining jitter is driven mainly by memory contention ([arXiv 2604.19275](https://arxiv.org/html/2604.19275)).
  - One study reports worst-case latency of 13.4 ms without RT vs 159 µs with RT under stress. The source is a secondary note: [jeffliulab notes](https://jeffliulab.github.io/ai-notes/en/Embodied_Intelligence/09_Deployment/%E5%AE%9E%E6%97%B6%E7%B3%BB%E7%BB%9F/). Treat it as low-confidence.
  - A ros2_control 1 ms loop on a 5.15 RT kernel showed about 3 ms spikes. The maintainer attributed them to per-cycle logging, and the reporter reduced them by editing the trajectory controller ([ros2_control issue #808](https://github.com/ros-controls/ros2_control/issues/808)).
- Fit: needed only for the joint and gripper servo loop (about 1 kHz), which must never wait on the GPU pipeline. Application code (logging, Python garbage collection) causes jitter beyond what the kernel alone sets.

### Inferences
- Architecture principle (DERIVED from the numbers above): split into three rate domains.
  1. Hard real-time servo loop at 1 kHz on an RT core (ros2_control).
  2. A soft real-time "state and plan" loop at 10–30 Hz on the GPU.
  3. Asynchronous slow loops: re-planning, VLA or task reasoning, learning.
  - Connect them with timestamped, latest-value buffers, not queues, so that a slow perception frame never blocks control.
- The Windows development laptop has no PREEMPT_RT. Any hard real-time loop on it is impossible. Use it for the soft-RT perception loop only, and put the servo loop on the robot controller (or a Linux RT box). This follows from the absence of an RT kernel on Windows (ASSUMED, general knowledge, not sourced this round).
- For an SDK, record everything (frames, tracks, ensemble state, commands) on the bus. Replay-based CI (Q8) depends on this.

### Gaps
- Isaac ROS NITROS (type adaptation and GPU-resident zero-copy) latency numbers were not retrieved.
- Drake/LCM: no numbers retrieved.
- No direct, independent dora-rs vs ROS 2 benchmark with absolute numbers was found. The ROS 2 comparison example in the repo was not opened.
- ROS 2 Lyrical (May 2026) release details and support window were not verified.

---

## Q2. GPU simulation and physics frameworks for cloth and digital twins

### Takeaway
As of Dec 2026, the most active open cloth-capable GPU stack is NVIDIA Newton: Apache-2.0, built on Warp, with a VBD (Vertex Block Descent) cloth solver plus a simplified Style3D cloth solver. It has monthly releases (v1.5.0 on 11 Aug 2026 through v1.8.0 on 11 Nov 2026) and is integrated experimentally into Isaac Lab. MuJoCo Warp has cloth and flex only as "experimental". Genesis World (Apache-2.0, v1.x in 2026) has PBD cloth. GarmentLab (Isaac Sim, FEM+PBD) is the main garment benchmark. None of these has been validated on real stacked cloth. The previous research established that this, not speed, is the binding constraint.

### Cited Findings

**Block: NVIDIA Newton (VBD + Style3D cloth)**
- Name / source: [github.com/newton-physics/newton](https://github.com/newton-physics/newton/releases); [NVIDIA blog, 29 Sep 2025](https://developer.nvidia.com/blog/train-a-quadruped-locomotion-policy-and-simulate-cloth-manipulation-with-nvidia-isaac-lab-and-newton); [Isaac Lab VBD docs](https://docs.nvidia.com/isaaclab/isaac-lab/vbd-solver).
- Original field: GPU robotics simulation (NVIDIA, Google DeepMind and Disney collaboration), built on NVIDIA Warp.
- Principle: VBD is a block-coordinate implicit-Euler solver over vertices, with penetration-free contact handling. Robots use Featherstone articulated-body dynamics.
- Maturity: (4). Cloth+Franka demos exist. I found no published DOM state-estimation use.
- DOM problem: (a) generating training data for the motion model (ParticleFormer) and the tracker; (b) a digital twin for planning ("what if I lift here"); (c) a physics prior or ensemble forecast member in the EnKF.
- Published specs:
  - Licence Apache 2.0 (PUBLISHED, [NVIDIA blog](https://developer.nvidia.com/blog/train-a-quadruped-locomotion-policy-and-simulate-cloth-manipulation-with-nvidia-isaac-lab-and-newton)).
  - Franka+cloth demo at about 30 FPS, penetration-free, on an RTX 4090. NVIDIA calls it "over 300x faster than GPU-IPC" (PUBLISHED, vendor).
  - Coupling is one-way: the robot affects the cloth, but the cloth does not affect the robot (PUBLISHED, same).
  - The Style3D solver is "simplified". APIs for millions of vertices were planned (PUBLISHED, same).
  - Releases (PUBLISHED, [GitHub releases](https://github.com/newton-physics/newton/releases)):
    - v1.5.0 (11 Aug 2026): cable shear and twist, VBD.
    - v1.6.0 (10 Sep 2026): compliant ALM mode for SolverVBD; mentions anisotropic Style3D cloth.
    - v1.6.1 (5 Oct 2026): faster CUDA VBD and soft contact.
    - v1.7.0 (14 Oct 2026): experimental particle-body attachments and VBD contact-force output.
    - v1.8.0 (11 Nov 2026): import authored cloth rest shapes; skinned deformable visuals; "40 cables for 30 frames takes 26% less time on GH200".
  - A Newton 1.0 GA at GTC 2026 is reported only by a secondary source ([blockchain.news](https://blockchain.news/news/nvidia-newton-physics-engine-industrial-robotics-gtc-2026)), so it is unverified.
- What must change: a cloth-parameter identification loop against real RGBench or own captures. Two-way coupling if gripper forces matter.
- Information provided: simulated vertex positions, contact forces (v1.7+). These are not measurements.
- Evidence: negative. No simulator has been validated on real stacked cloth (project fact). Newton's cloth speed claims are vendor-reported.
- Limitations: one-way coupling (as of the 2025 blog); speed figures are vendor-only; no published cloth accuracy vs real garments.
- Fit: secondary for the unobservability bottleneck. A sim cannot measure buried cloth. It can supply better priors (ensemble spread shaped by physics) and support action planning toward "reveal" actions. That is relevant to the project's main fact: only priors, measurements or actions help.
- Where it sits: an offline data generator and an optional in-loop forecast model (too slow for 48 members in real time on a 6 GB GPU. See the budget in Q9).

**Block: MuJoCo Warp (MJWarp) / MJX**
- Source: [github.com/google-deepmind/mujoco_warp](https://github.com/google-deepmind/mujoco_warp); [MuJoCo docs 3.3.7](https://mujoco.readthedocs.io/en/3.3.7/mjwarp/).
- Published specs:
  - The project notes cover rigid bodies with contacts through to soft bodies and cloth, but flex support is "experimental". One docs version lists flex-flex and self-collision as unsupported (PUBLISHED, via search summary of the README and docs).
  - Includes a cloth benchmark scene (`benchmarks/run.py -f cloth`). No published cloth throughput was found.
  - PyPI `mujoco-warp 3.8.0.1` exists ([PyPI](https://pypi.org/project/mujoco-warp/3.8.0.1/)).
  - NVIDIA reports MJWarp "up to 152x faster than MJX for locomotion and up to 313x for manipulation" on an RTX 4090 (PUBLISHED, vendor, [NVIDIA blog](https://developer.nvidia.com/blog/train-a-quadruped-locomotion-policy-and-simulate-cloth-manipulation-with-nvidia-isaac-lab-and-newton)).
  - AMD ROCm docs also host MJWarp ([ROCm docs](https://rocm.docs.amd.com/projects/mujoco-warp/en/docs-26.10/what-is-mujoco-warp.html)), so it is not NVIDIA-only.
- Maturity: (2) for rigid bodies. (4) for cloth.
- Fit: good for rigid robot and gripper RL. Missing cloth self-collision makes it unsuitable for multi-layer folding.

**Block: Genesis World**
- Source: [github.com/Genesis-Embodied-AI/genesis-world](https://github.com/Genesis-Embodied-AI/genesis-world); [PyPI 1.1.2](https://pypi.org/project/genesis-world/1.1.2/).
- Published specs:
  - Apache 2.0.
  - PBD solver with cloth and cloth-on-rigid coupling demos.
  - Renamed Genesis World, v1.1.x on PyPI. Citation metadata references a May 2026 Genesis World 1.0 post.
  - README claims ">43 million FPS" for a Franka arm on one RTX 4090. That is a rigid-body, many-environment figure, not cloth (PUBLISHED, project claim).
- No cloth-specific throughput was found.
- Fit: a PBD cloth alternative. PBD stiffness depends on iteration count and time step, which hurts physical calibration (ASSUMED, general PBD property).

**Block: GarmentLab**
- Source: [arXiv 2411.01200](https://arxiv.org/html/2411.01200v3) (NeurIPS 2024).
- Published: built on Omniverse Isaac Sim with FEM and PBD; 20 tasks in 5 groups; 11 garment categories from ClothesNet; a reproducible real-world benchmark. Current algorithms "struggle even on simple tasks such as unfolding".
- Maturity: (1). It is DOM-specific.
- Fit: a source of garment assets and tasks. It inherits Isaac Sim's licence and hardware weight (Isaac Sim needs an RTX GPU; whether 6 GB VRAM is enough is not verified).

**Block: Isaac Lab (with the Newton backend)**
- Published: Isaac Lab documents VBD as a Newton solver for cloth and soft bodies ([Isaac Lab VBD docs](https://docs.nvidia.com/isaaclab/isaac-lab/vbd-solver)). The Newton integration was "experimental" as of Sep 2025 ([NVIDIA blog](https://developer.nvidia.com/blog/train-a-quadruped-locomotion-policy-and-simulate-cloth-manipulation-with-nvidia-isaac-lab-and-newton)). "Newton adds contact-rich manipulation" is a later NVIDIA post ([NVIDIA blog](https://developer.nvidia.com/blog/newton-adds-contact-rich-manipulation-and-locomotion-capabilities-for-industrial-robotics)); its contents were not opened.

### Inferences
- For this project, Newton (pip-installable, Warp-based, Apache-2.0, actively released) is the lowest-friction way to get a GPU cloth sim on the laptop without the full Isaac Sim stack. Warp kernels can also be called from PyTorch, so a VBD step could become one EnKF forecast model. This is an inference from the Warp/Newton architecture and was not tested.
- Throughput is not the issue. Calibration is. A 30 FPS single-scene demo on an RTX 4090 implies that a 48-member physics ensemble in real time on an RTX 4050 is unlikely without heavy mesh reduction. DERIVED: 48 scenes at real time need about 48× the single-scene work rate. Batching helps, but it was not measured.

### Gaps
- Taichi: no 2026 maintenance or cloth status retrieved.
- SAPIEN / ManiSkill3 cloth support: not retrieved. ManiSkill3 is believed to be rigid-body-focused (ASSUMED).
- SoftGym successors: not retrieved.
- No independent cloth benchmark (accuracy vs real) exists for any of these engines. This matches the prior finding.
- Newton's exact cloth throughput (vertices × steps/s) on consumer GPUs was not found.

---

## Q3. Estimation and optimisation libraries; can the EnKF be a factor graph?

### Takeaway
Yes, in a well-defined sense. Eliminating a linear-Gaussian chain factor graph gives the RTS smoother, whose forward pass is the Kalman filter. Equivalences between sliding-window factor-graph optimisation and EKF variants are an active topic. An EnKF analysis step can therefore be written as one linearised factor-graph update, with the ensemble supplying the prior covariance and the linearisation. The practical gain is modularity: new sensors (tactile layer count at the gripper, gripper pose, non-crossing constraints, depth) become new factors. The cost is moving from a sample-based to an optimisation-based core. A hybrid is the low-risk path: keep the ensemble for forecasting and uncertainty, and use a factor-graph-style "measurement registry" for the analysis step. Theseus, which is PyTorch, batched and GPU-capable, fits the existing code better than GTSAM, which is C++ with BSD licence and still at 4.3 pre-release.

### Cited Findings

**Block: GTSAM / iSAM2**
- Source: [borglab/gtsam](https://www.github.com/borglab/gtsam).
- Principle: factor graphs over variables. MAP estimation by sparse nonlinear least squares. iSAM2 does incremental re-linearisation with a Bayes tree.
- Published:
  - BSD licence; finds a MAP estimate of all variables (via search summary of the [README](https://raw.githubusercontent.com/borglab/gtsam/develop/README.md)).
  - The develop branch has been in "Pre 4.3" mode since Jan 2023. A 4.3a1 pre-release exists ([release note mirror](https://github-users.yhajoa.workers.dev/borglab/gtsam/releases/tag/4.3a1)). A 2026-dated `gtsam-develop` is on [PyPI](https://pypi.org/project/gtsam-develop/). No final 4.3 was confirmed.
- Maturity: (2). It is standard in SLAM.
- Fit: excellent for multi-sensor fusion and fixed-lag smoothing. It is CPU-centric C++ with Python wrappers, which is a poor match for 48×225×3 batched GPU tensors (ASSUMED from its architecture).

**Block: Theseus (Meta)**
- Source: [arXiv 2207.09442](https://arxiv.org/abs/2207.09442v3), NeurIPS 2022.
- Published: PyTorch library for differentiable nonlinear least squares. Sparse solvers, automatic vectorisation, batching, GPU, implicit differentiation. Gauss-Newton, Levenberg-Marquardt and Dogleg optimisers.
- Fit: lets the project learn factor weights (for example measurement noise per tracker confidence) end-to-end through the estimator. Batching would let 48 members or many episodes be optimised in parallel.
- Maintenance status in 2026 was not verified (Gap).

**Block: theory linking filters and factor graphs**
- Eliminating a discrete-time linear chain factor graph recovers the RTS smoother, whose forward pass is the KF ([arXiv 2605.09073](https://arxiv.org/pdf/2605.09073)).
- A 2025 preprint studies the conditions under which sliding-window factor-graph optimisation and EKF variants coincide ([arXiv 2511.00306](https://arxiv.org/abs/2511.00306v1)).
- The ensemble RTS smoother equals the ensemble Kalman smoother even in nonlinear, non-Gaussian cases. Inflation and localisation break the equivalence ([Raanes, EGU 2016](https://meetingorganizer.copernicus.org/EGU2016/EGU2016-1868.pdf)).
- Transport-map smoothing frameworks recover Kalman-type smoothers as special cases ([arXiv 2210.17000](https://www.arxiv.org/pdf/2210.17000)).

### Inferences
- How to express the project's EnKF as a factor graph (DERIVED from the cited equivalences and standard EnKF algebra):
  - Variables: per-frame garment state x_t (225×3).
  - Factors:
    - Prior/motion: x_t − f(x_{t−1}, u_t), with covariance taken from the ensemble spread of ParticleFormer forecasts.
    - Tracker observation: visible point pixels and depth, weighted by tracker confidence.
    - Gripper: grasped vertices are tied to gripper pose.
    - Inextensibility and edge length.
    - Non-crossing / layer order. A prior report found non-crossing addresses 22–23% of hidden error.
    - Tactile layer count at the grasp.
  - The EnKF analysis is one Gauss-Newton step on this graph, linearised by ensemble regression, with sample covariance.
  - Benefit: sensors and constraints become plug-in modules with a common interface (residual, Jacobian or ensemble-regression, noise model). That is what an SDK needs.
- What it does NOT fix: the Gramian result (98% of hidden directions get <1% of direct-observation information) is a property of the measurements, not of the solver. A factor graph only helps if it carries new factors: touch, actions that reveal cloth, physics priors.
- Recommended form: keep the ensemble (it gives calibrated uncertainty cheaply and handles the learned non-differentiable motion model). Put the analysis step behind a "factor" interface so that a GTSAM or Theseus backend can be swapped in later for fixed-lag smoothing over the last N frames. Smoothing can revise buried-cloth estimates when cloth is revealed, which a filter cannot do.

### Gaps
- Ceres Solver, JAX-based filter libraries (for example dynamax) and the GPU-filtering literature: no numbers retrieved this round.
- No published work implements an EnKF inside GTSAM or Theseus. None was found.
- iSAM2 timing on problems of size 225×3×N frames: not retrieved.

---

## Q4. Robot foundation models / VLA stacks: needs, latency, placement relative to an explicit estimator

### Takeaway
VLA inference latency now ranges from about 25 to 125 ms per call on desktop and Thor-class GPUs, after heavy optimisation. Naive openpi pi0 takes about 105 ms on an RTX 4090; optimised versions reach about 27 ms. GR00T N1.7 on Jetson Thor goes from 125 ms to 39.9 ms with TensorRT NVFP4. Memory is at least 8 GB for pi0 inference (official) and 15 GB in bf16 for OpenVLA. None fits comfortably on the 6 GB RTX 4050. All of them consume images, not a calibrated 3-D state with hidden-layer uncertainty. The natural placement is above the estimator, as a slow (1–10 Hz) task and action-chunk proposer. The estimator's state, uncertainty and layer-order beliefs then gate or condition the VLA's actions, for example "confidence gating" as working folding robots do.

### Cited Findings

**Block: openpi (pi0 / pi0.5, Physical Intelligence)**
- Source: [openpi README](https://cdn.jsdelivr.net/gh/Physical-Intelligence/openpi/README.md).
- Memory (PUBLISHED): inference >8 GB (RTX 4090); LoRA fine-tune >22.5 GB; full fine-tune >70 GB (A100 or H100 80 GB).
- A user reports about 37 GB used when loading a fine-tuned pi0 in the policy server on a 48 GB GPU ([openpi issue #599](https://github.com/Physical-Intelligence/openpi/issues/599)). This conflicts with the 8 GB figure, probably because of the JAX memory preallocation default (ASSUMED).
- Latency (PUBLISHED, [arXiv 2510.26742 "Running VLAs at Real-time Speed"](https://arxiv.org/html/2510.26742v1)): naive pi0 on one RTX 4090 takes 105.0 ms with 1 view and 106.5 ms with 2 views (63-step chunk, empty prompt). The optimised pipeline takes 27.3 ms with 2 views.
- Another paper notes about 46 ms in the KV-cache prefill for 3B pi0 on an RTX 4090 ([arXiv 2506.07339](https://arxiv.org/pdf/2506.07339v2); snippet truncated).
- A community forum post claims pi0 at 18–24 ms on an RTX 5090 and 46 ms on Jetson AGX Thor with a custom engine ([NVIDIA forum](https://forums.developer.nvidia.com/t/real-time-inference-on-thor-rtx-pi0-5-gr00t-n1-6-1-7-thor-23-hz-rtx-5090-50-80hz/368788)). Not independently verified.

**Block: NVIDIA Isaac GR00T N1.x**
- GR00T N1.7 on Jetson AGX Thor, from the NVIDIA Jetson AI Lab tutorial ([tutorial](https://www.jetson-ai-lab.com/tutorials/groot_n17_on_thor/)) (PUBLISHED):
  - PyTorch eager: about 126 ms (8.0 Hz).
  - torch.compile: about 105 ms (9.5 Hz).
  - TensorRT mixed NVFP4: 39.9 ms (25 Hz), down from 125 ms.
  - Settings: JetPack 7.2, MAXN, batch 1, 4 denoising steps.
- NVIDIA states that about 10 Hz inference can sustain about 30 FPS execution via action chunking and asynchronous inference ([NVIDIA GR00T LLM info](https://developer.nvidia.com/isaac/gr00t/llm-info.md)).
- N1.5 runs on Thor ([Seeed wiki](https://wiki.seeedstudio.com/fine_tune_gr00t_n1.5_for_lerobot_so_arm_and_deploy_on_jetson_thor/)), with no latency given.

**Block: OpenVLA / Octo / MiniVLA**
- OpenVLA 7B: about 15 GB in bf16, about 6 Hz on an RTX 4090. int4 uses 7.0 GB vs 16.8 GB with similar success (71.9% vs 71.3%). These come from secondary summaries of the OpenVLA paper ([arXiv 2406.09246](https://arxiv.org/html/2406.09246v3)); the exact table was not opened.
- MiniVLA (1B) runs at 12.5 Hz vs 5 Hz for OpenVLA on an L40s ([Stanford AI blog](https://ai.stanford.edu/blog/minivla)).
- OpenVLA-OFT (L1-regression fine-tuning) reports faster inference ([arXiv 2502.19645](https://arxiv.org/html/2502.19645v1)).
- Octo: 27M (Small) / 93M (Base) parameters, about 10–30 Hz. These come from an unverified secondary page ([roboticscenter.ai](https://www.roboticscenter.ai/vla-models/compare/openvla-vs-octo/)), so they are low-confidence.

**Block: Gemini Robotics On-Device (Google DeepMind)**
- On-device, network-independent, "low-latency" ([DeepMind blog, 24 Jun 2025](https://deepmind.google/blog/gemini-robotics-on-device-brings-ai-to-local-robotic-devices/)). An "On-Device 2" page exists ([DeepMind](https://deepmind.google/models/gemini-robotics/on-device/)). No millisecond figures are published. It is closed weights, with access through a trusted-tester programme (ASSUMED, not verified).

**Block: data scale behind VLAs**
- Open X-Embodiment has 1M+ trajectories from 22 embodiments and 21 institutions, in RLDS ([arXiv 2310.08864](https://arxiv.org/pdf/2310.08864)).

### Inferences
- Placement options (DERIVED from the latencies above and the project's facts):
  - (a) VLA above the estimator: the VLA proposes action chunks at 1–10 Hz from images plus language. The explicit estimator provides state and uncertainty for (i) gating (refuse a grasp if layer-order ambiguity is high), (ii) choosing reveal actions, (iii) failure detection. This uses the estimator where VLAs are blind (calibrated hidden-state uncertainty).
  - (b) Estimator as VLA input: add the 225-point state and uncertainty as a proprio-like token stream. This needs fine-tuning data with estimator outputs, so it costs data.
  - (c) VLA below a planner: a planner picks pick and place points, and the VLA executes the local grasp. The previous research found grasp failures dominate, so (c) aims at the right bottleneck.
- On the RTX 4050 (6 GB), co-hosting TAPNext++, a 48-member EnKF and a VLA is not feasible. pi0 alone needs >8 GB (PUBLISHED). A VLA would require either a second GPU or Jetson Thor (128 GB), or a remote policy server (openpi and LeRobot both support client-server inference).
- VLA latency is the same order as the tracker and EnKF stages (25–125 ms). Action chunking and asynchronous execution are the standard way to decouple them, and the explicit-estimator loop should copy that pattern.

### Gaps
- No published VLA has been evaluated on multi-layer garment folding with hidden-state metrics.
- No measured latencies for any VLA on an RTX 4050-class 6 GB laptop GPU.
- Gemini Robotics latency and licence terms are not published.
- pi0.5 and GR00T N1.6 data requirements for fine-tuning (number of demos) were not retrieved.

---

## Q5. Edge compute hardware and neuromorphic processing

### Takeaway
Jetson AGX Thor T5000 (128 GB, 273 GB/s, 40–130 W, $3,499 dev kit) is the only edge board with enough memory to host tracker + EnKF + VLA together. Its memory bandwidth is only about 1.4× the RTX 4050 laptop's (ASSUMED 192 GB/s), so bandwidth-bound stages such as transformer trackers and batched ensemble forecasts will not get much faster than on the laptop. Jetson AGX Orin 64 GB (275 TOPS, 204.8 GB/s, $1,999) is roughly laptop-class in bandwidth. Orin Nano Super ($249, 67 sparse / 33 dense TOPS) and Hailo-10H (40 TOPS INT4, <2.5 W, 8 GB) are too small for this pipeline. Neuromorphic hardware (Loihi 2 / Hala Point) is research-only and not available for purchase. Its natural DOM use would be event-camera or tactile preprocessing, not the estimator.

### Cited Findings

**Block: NVIDIA Jetson AGX Thor (T5000 / T4000)**
- Source: [NVIDIA Jetson Thor page](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor.md).
- PUBLISHED:

| | T5000 | T4000 |
|---|---|---|
| AI performance | 2070 TFLOPS FP4 sparse | 1200 TFLOPS FP4 sparse |
| GPU | 2560-core Blackwell, 1.57 GHz | 1536-core Blackwell, 1.53 GHz |
| CPU | 14-core Neoverse-V3AE | 12-core Neoverse-V3AE |
| Memory | 128 GB 256-bit LPDDR5X, 273 GB/s | 64 GB, 273 GB/s |
| Power | 40–130 W | 40–70 W |

- NVIDIA claims Thor gives "7.5× the performance and 3.5× the energy efficiency of AGX Orin".
- Price: dev kit $3,499 ([Hackster](https://www.hackster.io/news/nvidia-tells-resellers-to-open-jetson-agx-thor-developer-kit-orders-at-3-499-06e8cbf52441)). Module $2,999 (T5000) / $1,999 (T4000) at 1k units ([Monoist](https://monoist.itmedia.co.jp/mn/articles/2508/26/news058_2.html)). Retail $3,749–$5,959 ([Waveshare](https://www.waveshare.com/product/ai/boards-kits/jetson-orin/jetson-thor-t5000.htm)).
- Measured workloads: GR00T N1.7 39.9 ms (TensorRT NVFP4). Isaac ROS nvblox TSDF figures exist for Thor (Q7).
- Lead time: not found.

**Block: NVIDIA Jetson AGX Orin 64 GB**
- PUBLISHED: 275 TOPS ([SparkFun](https://www.sparkfun.com/nvidia-jetson-agx-orin-64gb-developer-kit.html)); 64 GB 256-bit LPDDR5, 204.8 GB/s; $1,999 ([Newegg](https://www.newegg.com/nvidia-jetson-agx-orin-developer-kit-64gb-256-bit-lpddr5-204-8gb-s/p/N82E16813190036)).
- Power: 15–60 W per [Monoist](https://monoist.itmedia.co.jp/mn/spv/2508/26/news058_2.html) (secondary).

**Block: NVIDIA Jetson Orin Nano Super**
- PUBLISHED: $249; 67 TOPS sparse / 33 TOPS dense INT8 ([Tom's Hardware](https://www.tomshardware.com/tech-industry/artificial-intelligence/nvidia-launches-new-usd249-ai-development-board-that-does-67-tops)). Tariff-driven price adjustments are noted by SparkFun.
- Memory 8 GB (ASSUMED, not opened).
- Isaac ROS docs warn that the Orin Nano 4 GB lacks memory for many packages ([Isaac ROS nvblox](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/index.html)).

**Block: Hailo-10H**
- PUBLISHED: 40 TOPS INT4 / 20 TOPS INT8; typical <2.5 W; M.2 2280 Key M, PCIe Gen3 x4 ([Hailo product page](https://hailo.ai/products/ai-accelerators/hailo-10h-ai-accelerator/)); 8 GB LPDDR4 on module ([Hackster](https://hackster.io/news/hailo-s-latest-accelerator-the-hailo-10h-promises-on-device-gen-ai-in-a-sub-5w-power-envelope-77b9a9eca624)).
- Price: not found.
- Fit: offload a fixed CNN (segmentation, a grasp-success classifier) at low power. It cannot run a custom EnKF loop.

**Block: Intel Loihi 2 / Hala Point (neuromorphic)**
- PUBLISHED ([Intel newsroom](https://newsroom.intel.com/artificial-intelligence/intel-builds-worlds-largest-neuromorphic-system-to-enable-more-sustainable-ai); [AnandTech](https://www.anandtech.com/show/21355/intel-and-sandia-national-laboratories-roll-out-hala-point-neuromorphic-research-system)):
  - Hala Point: 1,152 Loihi 2 chips, about 1.15 B neurons, 128 B synapses, 140,544 cores, max 2,600 W.
  - Loihi 2: Intel 4 process, about 31 mm², 2.3 B transistors, up to 1 M neurons and about 120 M synapses per chip.
  - Research-only, not commercially available ([AnandTech](https://www.anandtech.com/show/21355/intel-and-sandia-national-laboratories-roll-out-hala-point-neuromorphic-research-system)).
- Maturity: (5) for DOM.
- Fit: event-driven processing of event cameras or high-rate tactile arrays (slip detection at the grasp) is the only plausible use. It does not address buried-cloth observability.

### Inferences
- DERIVED bandwidth ratios (the RTX 4050 Laptop's 192 GB/s is ASSUMED: 96-bit bus × 16 Gbps / 8 = 192 GB/s, not sourced this round):
  - Thor / 4050 = 273 / 192 = 1.42.
  - Orin / 4050 = 204.8 / 192 = 1.07.
  - Cross-check of bandwidth-boundness: nvblox TSDF takes 0.2 ms on an RTX 4090 vs 0.8 ms on AGX Orin (PUBLISHED, Q7), a ratio of 4.0. The 4090's about 1008 GB/s (ASSUMED) / 204.8 = 4.9. The fairly close match is consistent with memory-bound kernels.
- Thor's real advantage over the laptop is memory capacity (128 GB vs 6 GB VRAM), FP4/FP8 tensor cores, and power envelope and form factor. Raw speed for this pipeline is not where it gains.
- Recommendation: no edge purchase is needed until a robot exists. The laptop is a fair proxy for AGX Orin. Buy Thor only if a VLA must run on-robot.

### Gaps
- Apple M4/M5 silicon, AMD Ryzen AI (XDNA 2) and Intel Lunar Lake/Panther Lake NPU TOPS, memory and price: searched once, with no results. Not verified.
- SpiNNaker2 specs: not retrieved.
- Thor lead times in Dec 2026: not found.
- Hailo-10H price: not found.

---

## Q6. Data infrastructure: episode stores, formats, continual and fleet learning

### Takeaway
LeRobot Dataset v3 (Parquet + MP4, many episodes per file, Parquet metadata, streaming from the Hugging Face Hub) has become the de facto open format. OXE data is mirrored in it. RLDS/TFDS (Open X-Embodiment, 1M+ trajectories, 22 embodiments) remains the legacy standard. For this project, adopting LeRobot v3 for real and sim episodes would make the data usable by VLA stacks (openpi, GR00T and LeRobot all read it). Custom per-episode fields (ensemble state, tracker confidences, hidden-point ground truth) would go in extra Parquet columns.

### Cited Findings
- LeRobot v3 (PUBLISHED, [LeRobot docs](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)):
  - Many episodes per Parquet or MP4 file (v2 used one per episode).
  - Metadata moved from JSON Lines to Parquet.
  - `StreamingLeRobotDataset` streams from the Hub.
  - A conversion script exists for v2.1 to v3.0.
- Ray Data has a `read_lerobot` reader ([Ray docs](https://docs.ray.io/en/master/data/api/doc/ray.data.read_lerobot.html)). Rerun has a LeRobot v3 importer ([docs.rs re_importer](https://docs.rs/crate/re_importer/latest/source/src/lerobot/datasetv3.rs)).
- LeRobot paper (ICLR 2026): a generalised asynchronous inference stack that decouples action planning from control execution, so the policy can run on a separate machine ([arXiv 2602.22818](https://arxiv.org/pdf/2602.22818.pdf)).
- Open X-Embodiment: 1M+ trajectories, 22 embodiments, 21 institutions, RLDS episode format ([arXiv 2310.08864](https://arxiv.org/pdf/2310.08864)). Mirrored in LeRobot format on the HF Hub ([HF](https://huggingface.co/datasets/lerobot/toto)).

### Inferences
- An SDK data layer should include:
  1. The raw sensor episode in LeRobot v3.
  2. Derived-state sidecars: tracks, ensembles and estimates, keyed by episode and frame.
  3. Evaluation labels: hidden-point ground truth where sim provides it.
  - This allows replay-based evaluation of any estimator version on any stored episode. The project already has per-episode caches, so it would be a format migration.
- Continual learning in deployment: the existing per-episode caches plus Parquet make "log every deployment episode and periodically re-fit ParticleFormer" straightforward. The risk is distribution drift and catastrophic forgetting. No DOM-specific continual-learning system was found this round.

### Gaps
- Continual learning and fleet learning systems (for example published fleet-learning frameworks, and commercial fleet data engines): not retrieved this round.
- Storage cost per hour of RGB-D in LeRobot v3: not found.

---

## Q7. Real-time 3-D representations (TSDF/voxel hashing, nvblox, Gaussian-splatting SLAM)

### Takeaway
GPU TSDF fusion is effectively free at these rates. nvblox integrates a frame in 0.6–0.8 ms on AGX Orin and 0.2 ms on an RTX 4090 at 5 cm voxels. However, TSDF assumes a static scene, and 5 cm voxels are far coarser than cloth layers (millimetres). Gaussian-splatting SLAM ranges from 0.78 FPS (SplaTAM on edge) to about 107 FPS (GS-ICP-SLAM, desktop), and is likewise built for static scenes. Neither replaces the template-mesh EnKF for deforming cloth. Their DOM use is a static workspace and table map (collision geometry, table plane), and possibly dense depth residual factors.

### Cited Findings

**Block: nvblox (NVIDIA Isaac ROS)**
- Source: [Isaac ROS nvblox](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/index.html); [github.com/nvidia-isaac/nvblox](https://github.com/nvidia-isaac/nvblox); paper [arXiv 2311.00626](https://arxiv.org/html/2311.00626v2).
- PUBLISHED: TSDF integration at a 0.05 m voxel size takes about 0.8 ms (Replica) and 0.6 ms (Redwood) on AGX Orin, and about 0.2 ms on an RTX 4090 (Replica). A newer table includes Thor, but its columns were not parsed (Gap).
- Maturity: (2).
- Fit: workspace map, collision avoidance for the arm. Not useful for the cloth state.

**Block: Gaussian-splatting SLAM family**
- SplaTAM about 0.78 FPS on an edge GPU. MonoGS <5 FPS. Photo-SLAM >30 FPS in one table but 8.3–9.4 FPS overall on an edge GPU. GS-ICP-SLAM up to 107 FPS. RGS-SLAM mapping up to 925 FPS (mapping only). All from [RTGS arXiv 2510.06644](https://arxiv.org/pdf/2510.06644) and survey tables in [arXiv 2410.00486](https://arxiv.org/html/2410.00486v4); hardware differs across figures.
- Sources disagree on what counts as real-time. RTGS states that existing 3DGS-SLAM remains below 30 FPS on edge hardware.
- Maturity: (4) for robotics. (5) for deformable cloth state.

### Inferences
- Dynamic or deformable Gaussian splatting (Gaussians attached to the template mesh) could act as a dense rendering-based observation factor for the EnKF. It uses all visible pixels, not just tracked points. It does not see buried cloth, so it attacks tracker error (the largest source on realistic input) and not unobservability. Cost on 6 GB is unknown (Gap).

### Gaps
- Throughput of dynamic or deformable Gaussian-splatting trackers for cloth was not retrieved.
- The nvblox Thor column mapping was not parsed.

---

## Q8. Software reliability practices for robotics

### Takeaway
Few hard numbers were retrieved. The established practices are: an RT kernel for the servo loop (worst-case latency in the hundreds of µs), replay-based regression tests on recorded episodes, simulation-in-the-loop CI, and runtime monitors on timing and on estimator health. The one concrete lesson in the sources is that application-level behaviour (per-cycle logging) caused about 3 ms spikes in a 1 ms ros2_control loop, so monitors and tests must measure the deployed configuration.

### Cited Findings
- ros2_control logging-induced jitter ([issue #808](https://github.com/ros-controls/ros2_control/issues/808)).
- PREEMPT_RT worst case under 225 µs on a Pi 5. The residual jitter is memory contention ([arXiv 2604.19275](https://arxiv.org/html/2604.19275)).
- The ROS 2 `performance_test` tool measures zero-copy paths via LoanedSamples ([docs.ros.org](https://docs.ros.org/en/jazzy/p/performance_test/)). It can be used in CI to catch transport regressions.

### Inferences
- Concrete practices for this SDK (inferences, not sourced claims):
  1. A golden-episode regression suite. Every estimator change runs on a fixed set of RGBench and VR-Folding episodes and reports VR-mid / VR start. This extends the existing pipeline.
  2. Timing budget tests that fail CI if the p95 per-frame latency exceeds its budget (Q9).
  3. Runtime monitors:
     - Ensemble spread vs innovation consistency (NIS test) to detect filter divergence.
     - Tracker-confidence collapse.
     - Deadline misses.
     - Each should trigger a safe action (pause, re-observe, "make the cloth visible" routine).
  4. Sim CI with Newton or Genesis scenes for planner logic, with no claim of physical fidelity.

### Gaps
- Runtime-verification frameworks (ROSMonitoring, others) and simulation-based CI case studies: not retrieved this round.
- No published reliability statistics (MTBF, intervention rate) for cloth-folding systems were found in this topic's searches.

---

## Q9. Per-frame latency budget: capture → tracking → EnKF → planning → control at 10 Hz and 30 Hz (laptop vs Jetson)

### Takeaway
On the RTX 4050 laptop, serial per-frame compute for tracking plus estimation is about 88–279 ms. That gives about 3.6–11.4 Hz state updates, so 10 Hz is reachable only at the best-case end of the EnKF range, and 30 Hz is impossible: the tracker alone (58.8 ms) exceeds the 33.3 ms period. 30 Hz control is achievable only by decoupling. Run the servo and trajectory loop at ≥30 Hz from the latest estimate plus EnKF prediction-only steps, while the tracker and analysis run at 5–10 Hz, the same pattern NVIDIA uses for VLAs (about 10 Hz inference → about 30 FPS execution via chunking). A Jetson AGX Orin is roughly equal to the laptop (bandwidth ratio 1.07). Thor is about 1.4× faster on bandwidth-bound stages (ASSUMED scaling), so even Thor does not reach a serial 30 Hz without algorithmic cuts.

### Cited Findings
- Tracker: TAPNext++ about 17 fps on the RTX 4050 (project-measured, from the brief).
- EnKF: 4–22 s per 100–140-frame episode in research code (project-measured, from the brief).
- RealSense D455 is used by RGBench (brief). Capture-to-host latency: not found (Gap).
- Bandwidths: Thor 273 GB/s ([NVIDIA](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor.md)); AGX Orin 204.8 GB/s ([Newegg](https://www.newegg.com/nvidia-jetson-agx-orin-developer-kit-64gb-256-bit-lpddr5-204-8gb-s/p/N82E16813190036)).
- Action chunking: about 10 Hz inference sustains about 30 FPS execution ([NVIDIA GR00T info](https://developer.nvidia.com/isaac/gr00t/llm-info.md)).
- Transport cost about 0.045 ms per 1 MB message with SHM zero-copy ([OSRF report](https://osrf.github.io/TSC-RMW-Reports/humble/sony-test-results/ROS-2_Fast-DDS_interprocess_performance-test-result.pdf)).

### Inferences (all DERIVED unless marked)

**Stage times on the laptop (RTX 4050, 6 GB):**
- Control periods: 10 Hz → 1000/10 = 100 ms. 30 Hz → 1000/30 = 33.3 ms.
- Capture: D455 at 30 fps gives a frame interval of 33.3 ms. The age of the newest frame when processing starts is 0–33 ms plus sensor and USB latency (ASSUMED unknown; not found). Budget 0 ms of compute, but count up to 33 ms of staleness.
- Tracking: 1000 / 17 = 58.8 ms per frame.
- EnKF per frame:
  - Fastest: 4,000 ms / 140 frames = 28.6 ms.
  - Slowest: 22,000 ms / 100 frames = 220 ms.
  - Brief's typical range: 4,000/100 = 40 ms to 22,000/140 = 157 ms.
- Transport: 3 hops × 0.045 ms ≈ 0.14 ms, which is negligible.
- Planning: no measured number exists in the project (ASSUMED 0 ms if planning runs asynchronously, otherwise unknown).
- Low-level control: on a separate RT controller, not on the frame path.

**Serial sum on one shared GPU (tracker and EnKF cannot overlap well on one 6 GB GPU, ASSUMED):**
- Best: 58.8 + 28.6 = 87.4 ms → 1000/87.4 = 11.4 Hz.
- Typical: 58.8 + 40 to 58.8 + 157 = 98.8–215.8 ms → 10.1–4.6 Hz.
- Worst: 58.8 + 220 = 278.8 ms → 3.6 Hz.
- Add frame staleness (≤33 ms). Sensing-to-estimate latency is then 87–312 ms.

**Budget verdicts on the laptop:**
- 10 Hz (100 ms): met only at the fastest EnKF settings, with no slack for planning. Not met at typical or worst settings.
- 30 Hz (33.3 ms): impossible serially. The tracker alone is 58.8 ms (176% of budget: 58.8/33.3 = 1.76).

**Pipelined throughput, if the stages ran on separate devices:** throughput = 1 / max(stage) = 1000 / max(58.8, 28.6–220) → 17 Hz down to 4.5 Hz. Latency stays at the sum.

**Jetson-class estimates (ASSUMED memory-bandwidth-bound scaling from the laptop; the RTX 4050 Laptop's 192 GB/s is ASSUMED):**
- AGX Orin: factor 192/204.8 = 0.94.
  - Tracker ≈ 58.8 × 0.94 = 55 ms. EnKF ≈ 27–206 ms. Serial 82–261 ms → 12.2–3.8 Hz.
  - If Orin is compute-bound instead (its Ampere GPU has far fewer tensor cores than a 4050, ASSUMED), it could be slower than the laptop. This must be measured.
- AGX Thor: factor 192/273 = 0.70.
  - Tracker ≈ 41 ms. EnKF ≈ 20–155 ms. Serial 61–196 ms → 16.4–5.1 Hz.
  - FP8/FP4 TensorRT could cut the tracker further. The GR00T N1.7 example shows 3.1× from TensorRT NVFP4 vs eager. Applying 3.1× to the tracker (ASSUMED transferable) gives 41/3.1 ≈ 13 ms. 30 Hz serial would then need EnKF ≤ 33.3 − 13 = 20 ms, which is at the edge of the best case.
- Orin Nano Super: 8 GB (ASSUMED) and much lower bandwidth (not retrieved). Not a candidate.

**What would make 10 Hz and 30 Hz feasible (DERIVED design rules):**
1. Multi-rate estimation. Run the EnKF predict step (ParticleFormer forecast with the known gripper pose) at 30 Hz, and the analysis (tracker update) at 5–10 Hz. The predict cost is a fraction of the per-frame EnKF cost (not measured; needs profiling). Control reads the latest predicted state.
2. Cut EnKF cost. Profile predict vs analysis. Reduce members from 48 to 24, which roughly halves forecast cost (ASSUMED linear). Use fp16 or TensorRT for ParticleFormer. Avoid Python per-member loops.
3. Tracker at a lower rate or on a crop. TAPNext++ on garment crops, and/or every 2nd or 3rd frame (17 fps already exceeds 10 Hz).
4. Planning asynchronous (action chunks), with a deadline monitor (Q8).
5. Folding is quasi-static, so 10 Hz state updates with 30 Hz+ interpolated control are adequate. No published evidence was found that cloth folding needs 30 Hz state estimation (Gap). Working folding robots act on visible features with confidence gating (project fact).

### Gaps
- No published TAPNext/TAPNext++ latency on any Jetson. All Jetson numbers above are scaled estimates, not measurements.
- The RTX 4050 Laptop memory bandwidth and the RTX 4090 bandwidth used for scaling were not sourced this round.
- RealSense D455 end-to-end capture latency: not found.
- The split of EnKF cost between ParticleFormer forecast and analysis is not known from the brief. It needs profiling in the repo.
