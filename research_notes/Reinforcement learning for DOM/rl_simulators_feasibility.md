# RL simulators, environments and compute for cloth: feasibility on this project's laptop (RTX 4050 6 GB, 15 GB RAM, no robot)

Written 4 Dec 2026. Labels: **PR** = peer-reviewed, **PP** = preprint only. **MEASURED** = timed on this laptop today. **DERIVED** = arithmetic from cited or measured numbers. **ASSUMED** = my assumption, not sourced.
Repository dates, licences and versions come from the GitHub REST API (`api.github.com/repos/<owner>/<repo>`), queried on 4 Dec 2026.

## Q1. Is there any cloth RL environment that runs usefully on a 6 GB laptop GPU?

### Takeaway
None of the garment benchmarks with RL baselines is a good fit for this laptop. The Isaac Sim ones (GarmentLab, LeHome) need more than the laptop has: the minimum spec is 16 GB of GPU memory and 32 GB of RAM. LeHome's cloth also runs on the CPU only and takes about 30 s per episode. DaXBench's JAX has no GPU support on native Windows. SoftGym/FleX is unmaintained (last push Nov 2022) and was tested on CUDA 9.2 and Ubuntu 16.04. The newer GPU engines (Newton VBD, Genesis PBD, MuJoCo Warp flex) are Apache-2.0, current and installable. None of them publishes cloth throughput for small GPUs, and none ships a cloth RL environment with baselines. The project's own PBD simulator is the most practical RL environment here: a bare episode takes 28 ms/frame and about 2 s (MEASURED), but it is a square cloth, not a garment.

### Cited Findings

**Environment table (cloth model, garments, rendering, speed, memory, parallel envs, licence, last activity, RL baselines, sim-to-real)**

- **SoftGym** (CoRL 2020, **PR**)
  - Cloth model: NVIDIA FleX particle cloth. Each particle has springs to its 8 neighbours plus bending springs to particles two steps away — [SoftGym paper §3](https://arxiv.org/abs/2011.07215).
  - Tasks: DropCloth, FoldCloth, SpreadCloth, FoldCrumpledCloth, DropFoldCloth, plus rope and fluid tasks. Cloth is a square grid with w, l sampled from randint(60,120) particles. No garments — [paper App.](https://arxiv.org/abs/2011.07215); [repo](https://github.com/Xingyu-Lin/softgym).
  - Rendering: RGB, with depth added in the 12/06/2021 update. Needs `--headless` on servers — [repo README](https://github.com/Xingyu-Lin/softgym).
  - Speed: "On a Nvidia 2080Ti GPU, all SoftGym tasks run about 4x faster than real time, with rendering. One million simulation steps takes 6 hours (wall-clock time) and corresponds to at least 35 hours for a real robot to collect." — [paper §4](https://arxiv.org/abs/2011.07215).
  - GPU memory and parallel envs: not published (I found none). Each environment is a single simulation per process — [DaXBench Table 1](https://arxiv.org/abs/2210.13066).
  - Licence: BSD-3-Clause. Last push 14 Nov 2022, no releases. Tested on "Ubuntu 16.04 LTS, CUDA 9.2 and Nvidia driver version 440.64", with a Docker image provided — [repo](https://github.com/Xingyu-Lin/softgym); GitHub API.
  - RL baselines: SAC (state), CURL-SAC, DrQ, PlaNet, Wu et al. pick-and-place, and CEM with a dynamics oracle, each trained for 10^6 steps (PlaNet 5×10^5). Image-based RL is "far below the optimal performance … especially … SpreadCloth, and FoldCloth". The Full State Oracle "performs poorly on all tasks". Numbers are only in Fig. 2 (normalised performance) — [paper §6.2](https://arxiv.org/abs/2011.07215).
  - Sim-to-real: qualitative only (§6.4, "Reality Gap"). They show similar cloth behaviour in sim and on a real robot, and state that "direct sim2real transfer of learned policies is still expected to present a challenge" — [paper §6.4](https://arxiv.org/abs/2011.07215).
- **DaXBench** (ICLR 2023, **PR**)
  - Cloth model: MLS-MPM in JAX, differentiable, with "lazy dynamic update" of the active region and checkpointing to save memory — [paper §3](https://arxiv.org/abs/2210.13066).
  - Tasks: Fold-Cloth-1/3, Fold-T-shirt, Unfold-Cloth-1/3 (horizon 10 macro-actions); also rope and liquid tasks.
  - Speed: "an iteration (both forward and backward pass) for 128 rollouts with 80 timesteps on a server with 4 2080-Ti GPUs in 3 seconds" (App. A.3). DERIVED: about 3,400 env-steps/s on 4 GPUs, forward + backward.
  - Parallel envs: batched; "Multiple" simulations per process — Table 1.
  - Licence: Apache-2.0. Last push 1 Nov 2023, no releases — GitHub API.
  - RL results (Table 4, 20 seeds), PPO / APG / SHAC:
    - Fold Cloth 1: 0.40 / 0.36 / 0.34
    - Fold Cloth 3: 0.21 / 0.19 / 0.22
    - Fold T-shirt: 0.61 / 0.40 / 0.44
    - Unfold Cloth 1: 0.72 / 0.42 / 0.50
    - Unfold Cloth 3: 0.56 / 0.39 / 0.48
  - Expert scores are 0.85–0.91, and CEM-MPC scores 0.57–0.74 (Table 3).
  - Training budget: learning curves to about 2,000 iterations "in the same number of batched environments" (Fig. 3). The env count per batch for RL is not stated in the text I read — [paper](https://arxiv.org/abs/2210.13066).
  - Sim-to-real: one CEM-MPC Push-Rope demo on a Kinova Gen3 (App. B). No cloth sim-to-real.
  - JAX on Windows: native Windows NVIDIA GPU support is "no", and WSL2 is "experimental" — [JAX install docs](https://docs.jax.dev/en/latest/installation.html).
- **GarmentLab** (arXiv 2411.01200. The brief cites NeurIPS 2024, and the NeurIPS proceedings host the PDF, so **PR** — [NeurIPS PDF](https://papers.neurips.cc/paper_files/paper/2024/file/15f80ec0fed53885d2ca6272edb96ede-Paper-Conference.pdf))
  - Cloth model: Isaac Sim / PhysX5, with PBD for large garments and FEM for small elastic ones (gloves, socks), §3.3.
  - Garments: ClothesNet, 11 categories (App. A). 20 tasks in 5 groups.
  - Rendering: RGB-D, segmentation, normals, ray tracing, multi-view (§3.1).
  - Parallelism: "multiple agents on GPU at the same time" via IsaacGym, with no env count given. No FPS published.
  - Hardware: baselines trained on an RTX 3090. UGM needed about 22 GB and about 12 h + 1–2 h + 0.5 h; Affordance about 16 GB and about 18 h per category; DIFT inference about 20 GB (App. B.4).
  - RL baselines: PPO, with the value net replaced by ground-truth success. Fold success, tops / trousers / skirts:
    - RL-State: 14.8 / 12.5 / 9.8
    - RL-Vision: 6.7 / 8.2 / 3.2
    - UGM: 61.5 / 62.1 / 59.8
  - No RL step budget reported (Table 5).
  - Sim-to-real: UGM T-shirt folding 10/15 real trials; ablation without point-cloud alignment 2/15 (Table 6) — [arXiv HTML v3](https://arxiv.org/html/2411.01200v3).
  - Repo: based on Isaac Sim 4.0.0. Last push 2 Mar 2025, no licence field set — [repo README](https://github.com/GarmentLab/GarmentLab); GitHub API.
- **Isaac Sim hardware (affects GarmentLab, LeHome and Isaac Lab cloth)**
  - Minimum is a GeForce RTX 4080 with **16 GB VRAM, 32 GB RAM**, 4 cores. "GPUs with less than 16GB VRAM may be insufficient to run a complex scene rendering more than 16MP per frame." The page applies to Isaac Sim 6.0 and was updated 14 Oct 2026 — [Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html).
  - An older forum answer gave a minimum of RTX 3070 8 GB (secondary source) — [NVIDIA forum](https://forums.developer.nvidia.com/t/gpu-requirement/305727/2).
- **LeHome Challenge 2026 (ICRA 2026)**
  - Setup: Isaac Lab 2.3.1 / Isaac Sim 5.1.0, licence Apache-2.0, last push 29 Apr 2026. "the simulation currently only supports CPU devices." — [lehome-challenge README](https://github.com/lehome-official/lehome-challenge); GitHub API.
  - Garments: four types (long and short-sleeved tops, long pants, shorts). Bimanual SO-ARM101, binary success, 62 teams — [challenge site](https://lehome-challenge.github.io/).
  - Winner (**PP**, arXiv 2606.27163 v3): π0.5 VLA plus AWR/RECAP-style advantage conditioning, DAgger and rollouts in Isaac Sim. 79.63% overall sim success, 1st of 62 online, 2nd in the real final.
    - "an episode takes about 30 s in Isaac Sim", with "3–5 parallel Isaac Sim instances" per rollout machine.
    - Training: "a single H200 … batch size 192 — around 300k steps in total", after a 20k-step BC warm-up. Rollouts ran "mostly on RTX PRO 6000 GPU".
    - Real phase: 792 own real episodes (about 451k frames); real pool about 1,292 episodes / 638k frames, plus 1,723 sim success-replay episodes — [Larchenko 2026](https://arxiv.org/abs/2606.27163).
- **Isaac Lab + Newton (VBD cloth)**
  - Status: Newton integration in Isaac Lab is "experimental", on the `feature/newton` branch. The cloth demo is standalone Newton (`cloth_franka`, VBD cloth + Featherstone arm) and "runs around 30 FPS on an RTX 4090". Claimed ">300x" faster than GPU-IPC (vendor claim). No cloth RL training workflow; the only RL example is ANYmal locomotion — [NVIDIA blog, 29 Sep 2025](https://developer.nvidia.com/blog/train-a-quadruped-locomotion-policy-and-simulate-cloth-manipulation-with-nvidia-isaac-lab-and-newton).
  - Newton: Apache-2.0, v1.8.0 (11 Nov 2026), last push 4 Dec 2026. Requirements: "NVIDIA GPU (Turing or newer), driver R580 or newer (CUDA 13)", runs on Windows/Linux, macOS on CPU — [Newton README](https://github.com/newton-physics/newton); GitHub API. An RTX 4050 (Ada) meets the Turing+ requirement.
- **FabricBench** (**PP**, arXiv 2611.31577, 23 Nov 2026)
  - Solver: "open-source solver built on Newton" with redesigned cloth-rigid contact. 6 bimanual tasks (garments, silk, bags), 10,000 assets. Grasp-hold-release 45/45 vs 0 for baseline configurations.
  - Policies: best policy averages 77%. "No policy exceeds 36% on T-shirt folding", and 6–14% on the most deformed starts. Zero-shot π0.5 on a real robot keeps the task-difficulty ordering (Spearman ρ = 0.94).
  - Evaluates VLA / world-action models; no RL baselines in the abstract. Speed, GPU and licence are not in the abstract — [arXiv 2611.31577](https://arxiv.org/abs/2611.31577).
- **ClothDojo** (**PP**, arXiv 2611.01190, 31 Oct 2026): a simulation platform for bimanual garment flattening and folding over "hundreds of garments". A VLA fine-tuned on human demonstrations and corrections generates "nearly 8,000 successful trajectories". It is validated in simulation only. The abstract names no RL algorithm, solver, speed or GPU — [arXiv 2611.01190](https://arxiv.org/abs/2611.01190).
- **RoboFolDeX** (**PP**, arXiv 2609.10243, Sep 2026): "a physical-world benchmark built entirely from real-robot data". It has 20+ tasks, 10+ embodiments and 2,000+ hours of real data. **No simulator, no RL baselines** — [arXiv 2609.10243](https://arxiv.org/abs/2609.10243).
- **ClothesNet** (ICCV 2023, **PR**): an asset repository, not an RL benchmark. About 4,400 garment models in 11 categories (some listings say about 4,000) with boundary lines and keypoints, plus simulated environments for rearranging, folding, hanging and dressing — [ICCV open access](https://openaccess.thecvf.com/content/ICCV2023/html/Zhou_ClothesNet_An_Information-Rich_3D_Garment_Model_Repository_with_Simulated_Clothes_ICCV_2023_paper.html); [arXiv 2308.09987](https://arxiv.org/pdf/2308.09987).
- **Genesis** (genesis-world)
  - Solvers: Rigid, FEM, MPM, PBD/SPH, IPC (uipc). Examples: "PBD: cloth", "IPC: robot cloth teleop", "Coupler: cloth on rigid". Licence Apache-2.0, v1.5.0 (23 Nov 2026) — [Genesis README](https://github.com/Genesis-Embodied-AI/genesis-world); GitHub API.
  - Published speed is rigid-body only. The "43 million FPS" Franka claim is batched; a single serial env runs at "a few thousand FPS" (secondary vendor blog) — [Spheron blog](https://www.spheron.network/blog/deploy-genesis-physics-engine-gpu-cloud-robot-simulation/). No PBD-cloth throughput found.
- **MuJoCo Warp**
  - Cloth support: "simulates … soft bodies, cloth …" and ships `cloth` and `aloha_cloth` benchmark scenes. The `cloth` scene is a 30×30 flexcomp towel on a mannequin. "**Flex: experimental** — not all features are implemented or optimized yet" — [MJWarp README](https://github.com/google-deepmind/mujoco_warp); [cloth scene.xml](https://github.com/google-deepmind/mujoco_warp/tree/main/benchmarks/cloth).
  - Licence Apache-2.0, v4.1.0 (1 Dec 2026) — GitHub API. No published cloth steps/s found.
- **PyBullet cloth**
  - Used by Matas et al. (CoRL 2018, **PR**): "Among the widely used simulators, only Pybullet implements some" deformable support. Three cloth tasks with DDPGfD-style RL, sim-to-real with domain randomisation (numbers in Q2) — [arXiv 1806.07851](https://arxiv.org/abs/1806.07851).
  - bullet3's last tagged release is 3.25 (24 Apr 2022); repo still pushed Oct 2026 — GitHub API.
- **Brax**: no cloth. "Only `brax/training` is actively being maintained as of 0.13.0 … If you want to use Brax for physics simulation, please use MJX … or MuJoCo Warp" — [Brax README](https://github.com/google/brax). Its 4 pipelines are rigid-body.
- **RGBench / GarmentDynamics** (**PP**, arXiv 2511.06434)
  - Speed: Isaac Sim takes 26.6 ms/step at 40k vertices. GarmentDynamics is 3.0–7.0× faster than Isaac Sim (minimum 2.7 ms/step), about 65× faster than MuJoCo at 20k vertices, and about 16× faster than PyBullet at 40k. "MuJoCo fails entirely at 40k vertices." (Fig. 4; GPU model not named)
  - Accuracy: about 46% lower Chamfer distance than FleX on BCM quasi-static (Table 1) — [arXiv HTML](https://arxiv.org/html/2511.06434).
- **Project's own PBD simulator** (`D:\Perception\experiments\cloth_sim.py`): 15×15 particles, Jacobi PBD with 12 iterations, 10 substeps/frame at 10 Hz, self-collision via a KD-tree, one gripper, z-buffer visibility. Pure NumPy/SciPy on the CPU.
  - **MEASURED** today (project venv, OPENBLAS 1 thread, 20 random pick-place/drag episodes): **28.3 ms/frame including visibility** (physics alone 24.6 ms, visibility 1.9 ms), about 72 frames/episode, **2.04 s/episode**, single process. The machine has 12 logical cores.
- **Project filter cost**
  - Hybrid filter on the simulator: "4–22 s per episode" before the speed fixes — [PLAN.md:880 / PROJECT_REVIEW.md:251, local].
  - SDK filter (48-member EnKF + hybrid physics, CUDA-graph replay): **31–32 ms/frame**; live end to end 88.5 ms (about 11 fps) — [git commit c24f924, local].

### Inferences
- **The Isaac Sim family is out on this hardware.** The laptop has 6 GB of GPU memory and 15 GB of RAM, against a stated minimum of 16 GB and 32 GB. GarmentLab's own baselines used 16–22 GB of GPU memory. LeHome's garment physics runs on the CPU at about 30 s/episode even on the organisers' setup. DERIVED: at 30 s/episode, a 10^5-episode RL run needs about 35 days per sim process.
- **DaXBench would need WSL2.** Its JAX GPU stack is unsupported on native Windows and only "experimental" under WSL2. Its paper used 4× 2080 Ti (44 GB total). Whether one of its cloth tasks fits in 6 GB is unknown (ASSUMED possibly yes for small batches, given checkpointing). Its own RL results are weak: PPO reaches 0.21–0.72 against expert 0.85–0.91.
- **SoftGym probably runs but is risky to install.** FleX scenes are small (60–120² particles), so it probably runs in 6 GB (ASSUMED; no memory number published). But it is unmaintained since 2022 and built for CUDA 9.2 and Ubuntu 16.04, so on Windows it would mean Docker or WSL2 with GPU passthrough, which is an install risk. Its results are also negative: image RL "far below optimal" on cloth after 10^6 steps.
- **Newton, Genesis and MuJoCo Warp should install on the RTX 4050 but are unmeasured.** Newton/VBD needs Turing+ and CUDA 13 (ASSUMED it installs; not verified here). It is the only engine shown with a robot arm and cloth (30 FPS on a 4090 for one scene). On a 4050, ASSUMED roughly 3–4× slower (from typical FP32 throughput ratios, not measured), so about 8–10 FPS, too slow for 10^6-step RL. Genesis and MuJoCo Warp have no published cloth throughput. All three would need building an RL environment, rewards and garment assets from scratch.
- **The project's own simulator is the most usable RL environment.** It is already validated against the project's filter and runs at about 35 frames/s per CPU process (MEASURED). That leaves 11 cores free, and the GPU stays available for the filter. Its limits: a square cloth, not a garment, and simplistic contact.

### Gaps
- No published GPU-memory figures for SoftGym, DaXBench, Genesis PBD cloth, Newton VBD or MuJoCo Warp flex. No published cloth steps/s for Genesis, MuJoCo Warp or Newton on any GPU below a 4090.
- GarmentLab's PPO training budget (env steps, envs, hours) is not reported in the parts I read (first 100k characters of the arXiv HTML). The remaining 56k characters were not read.
- FabricBench and ClothDojo full papers were not read (abstracts only): speed, GPU, licence and any RL baselines are unknown.
- I did not install or time any external simulator on this laptop. Every external-simulator laptop speed is an assumption.
- SoftGym's "one million simulation steps" may mean either low-level sim steps or policy steps (with action repeat 8). The paper does not disambiguate in the passage read.

## Q2. How many environment steps do published cloth RL results need, and how long would that take here?

### Takeaway
Published cloth RL budgets run from about 80k transitions plus 20 demonstrations (Matas, 24 h on one GTX TITAN) to 10^6 env steps (SoftGym: 6 h of simulation alone on a 2080 Ti; PlaNet about 120 h; Hietala SAC: 10^6 steps). DaXBench's batched GPU runs use about 2,000 iterations. The LeHome winner needed a datacenter GPU (H200) for about 300k training steps, plus multi-GPU rollouts at about 30 s per episode. At the project simulator's measured 35 frames/s per process, 10^6 frames take about 8 h on one core, or about 1–1.5 h with 8 workers. With the 32 ms/frame filter in the loop, 10^6 frames take about 9 h of GPU time.

### Cited Findings
- **SoftGym** (CoRL 2020, PR): all methods trained for 10^6 time steps (PlaNet 5×10^5), action repetition 8, cloth horizons 100 (Spread/Fold) and 15 (Drop). 5 seeds. 2080 Ti, 4 vCPUs, 40 GB RAM. "training PlaNet for 1M steps takes around 120 hours". CEM-oracle uses 21K env steps per decision — [arXiv 2011.07215, §6.1, App. B, Tables 2–3](https://arxiv.org/abs/2011.07215).
- **Matas et al.** (CoRL 2018, PR, PyBullet)
  - Training: DDPG extended with demos (DDPGfD, TD3, prioritised replay, BC loss, auxiliary predictions), 20 demos. "Each experiment took approximately 24 hours to run on one GeForce GTX TITAN". Success came "after approximately 80k transitions".
  - Sim success: diagonal folding 90%, hanging 77%, tape 86% (Table 1).
  - Real, zero-shot: diagonal folding d ≤ 0.05 m 20% (grasp 66.6%); hanging full success 46.6%; tape d ≤ 0.05 m 43% (Table 2) — [arXiv 1806.07851](https://arxiv.org/abs/1806.07851).
  - Also: plain "DDPG was not successful in solving any of the problems" — same source, §5.
- **Hietala et al.** (IROS 2022, PR; MuJoCo, SAC, dynamic sideways folding): "training is performed for 100 epochs, where each epoch consists of 10^4 environment time steps" (exponent lost in PDF text extraction; read as 10^4, consistent with the stated 10^5 replay buffer). That is about 10^6 env steps. Episodes are 250 steps; the policy runs at 10 Hz and the controller at 100 Hz. Each epoch has 1,000 gradient steps; one demo plus about 10% real successful demos were added to the buffer. Transfer to real fabrics needed dynamics domain randomisation over 20 identified cloth parameter sets — [arXiv 2109.04771](https://arxiv.org/abs/2109.04771).
- **DaXBench** (ICLR 2023, PR): RL curves to about 2,000 iterations. The throughput reference is 128 rollouts × 80 steps (forward + backward) in 3 s on 4× 2080 Ti — [arXiv 2210.13066](https://arxiv.org/abs/2210.13066).
- **GarmentLab** (NeurIPS 2024): PPO budget not reported; PPO fold success 3.2–14.8% — [arXiv 2411.01200](https://arxiv.org/html/2411.01200v3).
- **LeHome winner** (PP): about 300k training steps at batch 192 on one H200, after a 20k-step BC warm-up. Rollouts "about 30 s" per episode, 3–5 Isaac Sim processes per machine, mostly on RTX PRO 6000 (96 GB class card; model name from paper, memory size not stated in the text read). Result: 79.63% sim success — [arXiv 2606.27163](https://arxiv.org/abs/2606.27163).
- **Lee et al. 2020** (arXiv 2010.03209; venue not stated on the arXiv page read): goal-conditioned pick-and-place fabric folding learned from about 1 hour of self-supervised real-robot experience, with sparse reward and goal images. No metrics in the abstract — [arXiv 2010.03209](https://arxiv.org/abs/2010.03209).
- **Wu et al.** (arXiv 1910.13439): model-free visual RL with Maximal Value under Placing (MVP) for cloth/rope coverage, transferred to a PR2 with domain randomisation. Budget and venue are not on the abstract page — [arXiv 1910.13439](https://arxiv.org/abs/1910.13439).

**Laptop time for these budgets (DERIVED unless marked)**

| Budget | Bare project sim, 1 process (28.3 ms/frame, MEASURED) | Bare sim, 8 CPU workers (ASSUMED 6× effective) | Sim + 32 ms/frame filter in loop (GPU-bound, 1 stream) |
|---|---|---|---|
| 8×10^4 frames (Matas scale) | 38 min | 6 min | 43 min filter + sim in parallel ≈ 45 min |
| 10^6 frames (SoftGym / Hietala scale) | 7.9 h | 1.3 h | 8.9 h |
| 8×10^6 frames (10^6 policy steps × action-repeat 8, SoftGym reading) | 63 h | 10.5 h | 71 h (3 days) |
| 10^5 Isaac-Sim-style 30 s episodes (LeHome-like, for contrast) | — | — | 833 h per process (35 days) |

### Inferences
- **The comparison is not like-for-like.** For RL budgets that count "env steps" with action repeat (SoftGym's ×8) or at 10 Hz policy over a 100 Hz controller (Hietala), the cost depends on frames, not decisions. The project simulator's 10 Hz frame equals one policy step only if decisions are made every frame.
- **SoftGym-scale model-free RL from pixels is affordable but uninformative.** It costs about 1–3 days on this laptop with workers. SoftGym itself showed image RL plateaus far below optimal on cloth at that budget. GarmentLab's PPO got 3–15% where correspondence methods got about 60%. DaXBench's PPO got 0.21–0.72 against an expert's 0.85–0.91.
- **Two patterns recur:**
  - Successful cloth RL relies on demonstrations or behaviour-cloning warm starts: Matas (20 demos, BC loss), Hietala (demos in buffer), LeHome (20k-step BC, DAgger).
  - Sim-to-real needed dynamics domain randomisation (Hietala, Matas), and zero-shot real success is still low: Matas 20–46%, GarmentLab UGM 10/15.

### Gaps
- No RL budget for GarmentLab PPO, ClothDojo or FabricBench.
- I could not verify Lee et al. 2020's venue or its exact number of pick-place actions; Wu et al.'s budget is unknown.
- The 8-worker scaling factor (6×) is an assumption. The PBD code is single-threaded NumPy; memory per worker was not measured, but the simulator holds only 225 particles (ASSUMED < 300 MB per process, within the 15 GB RAM limit). The memory note says no more than 2 *heavy* jobs at once.

## Q3. Which RL experiment, if any, is affordable and informative for this project?

### Takeaway
(a) An active-perception "reveal" policy in the project's own PBD simulator is the only candidate that is truly sequential and affordable. About 10^4–10^5 decisions take about 1–9 h with the filter in the loop (DERIVED). It must beat a tuned threshold-on-ensemble-spread baseline to be informative.
(b) Gating tracker observations on recorded data is not really RL. Gating does not change the world, so the full counterfactual can be replayed. A supervised mis-identification classifier, or a few-parameter search over gate thresholds by replay, is cheaper and better posed than a bandit.
(c) RL fine-tuning of the supervised motion model with a filter-level reward is the worst value. Gradient-free or REINFORCE estimates over a large network would need thousands of filtered episodes per useful update. The measured unobservability (about 14% scatter, no update rule fixes it) caps what any reward can recover.

### Cited Findings
- Measured local facts (brief, `00_brief.md`):
  - Buried motion: 98% of hidden directions receive less than 1% of a direct observation's information, so hidden error is about 14% random scatter of the distance carried.
  - Real tracker: +20% to +75% hidden error, re-ID 35–44%. The fixed sceptical gate gives +20% → +7% patterned and +44% → +16% plain.
  - Reveals would be needed about every 2 s to keep buried error under about 4 cm.
- Throughput: bare simulator 28.3 ms/frame, about 2 s per episode (MEASURED today). SDK filter 31–32 ms/frame (commit c24f924, local). Historical hybrid 4–22 s/episode (PLAN.md:880, local). Simulator data generation about 1.4 s/episode, filter about 5 s/episode in the Phase 4 pilot (IMPLEMENTATION_PLAN.md:355–362, local).
- The LeHome winner itself used "a Thompson-sampling bandit during rollout collection", i.e. a bandit for choosing which garments to roll out, not for control — [arXiv 2606.27163](https://arxiv.org/abs/2606.27163).
- Demonstration and BC warm-starts plus small decision spaces were what made cloth RL work: Matas 80k transitions with 20 demos; DaXBench PPO best on short-horizon macro-action tasks (10 steps), where "PPO performs consistently better than the differentiable RL methods" — [Matas 2018](https://arxiv.org/abs/1806.07851); [DaXBench §4.2](https://arxiv.org/abs/2210.13066).

**Derived cost sheets (all DERIVED from the measured 28 ms/frame simulator and 32 ms/frame filter; assumptions marked)**

(a) Reveal policy in the project simulator
- Episode: about 100 frames at 10 Hz. A decision every 10 frames (1 s) gives 10 decisions per episode (ASSUMED design). Action ∈ {continue, reveal}.
- State: ensemble spread summaries and time since the last reveal. Reward: −(hidden error) − c·(reveals).
- The filter must run in the loop, because the reward depends on the estimate and a reveal changes the cloth.
- Per episode: sim 2.8 s (CPU) and filter 3.2 s (GPU) run as a pipeline, so about 3.2 s per episode is GPU-bound.
- Rate: about 1,100 episodes per hour, or about 11,000 decisions per hour.
- Budgets:
  - 10^4 decisions ≈ 1 h
  - 10^5 decisions ≈ 9 h (one overnight run)
  - 10^6 decisions ≈ 90 h (about 4 days)
- A tuned baseline (spread threshold × fixed period, a 2-D grid of about 20 × 5 settings × 50 paired episodes) costs 5,000 episodes ≈ 4.5 h.
- The simulator needs a "reveal" macro (lay flat). Not present in `cloth_sim.py` today (MEASURED by reading the code: only pick-place and drag).
- Informative test: does a learned policy beat the tuned threshold at an equal number of reveals? Report hidden error at equal reveal rate, paired episodes, multiple seeds.
- Expected outcome (inference): with a 1-D trigger signal, the policy will likely reduce to a threshold. A null result would itself be informative.

(b) Accept/reject gate for tracker observations, from recorded data
- The world is fixed. Gating changes only the estimate, so each gate setting can be evaluated exactly by replay: there is no exploration problem and no off-policy bias.
- Cost per full evaluation: about 140 paired VR episodes (number from NEXT_STEPS_RESULTS.md:234, local) × about 100 frames (ASSUMED) × 32 ms ≈ 7.5 min.
  - 200 gate settings (bandit or Bayesian optimisation over 2–4 thresholds) ≈ 25 h.
  - A per-point supervised classifier labelled by "|observation − ground truth| > k·spacing" on VR-Folding needs one filter pass to log features: about 7.5 min, plus minutes of training.
- Only VR-Folding (simulated ground truth) gives labels or rewards. RGBench real folds have no per-point hidden ground truth (ASSUMED from brief: "real hidden accuracy is unmeasured", COMPLETE_DOM_ARCHITECTURE.md:126, local).

(c) RL fine-tuning of ParticleFormer with a filter-level reward
- The reward needs a full 48-member filtered episode, about 3.2 s.
- Evolution strategies with 50 perturbations per update ≈ 160 s per update. 1,000 updates ≈ 44 h for one run (ASSUMED ES settings).
- REINFORCE over a deterministic dynamics model would need an injected stochastic policy over predictions, with the same per-sample cost.
- The alternative is to backpropagate through the EnKF analysis (differentiable filter training), which is supervised and needs no RL.
- The ceiling is set by unobservability: the about 14% scatter is irreducible according to the brief.

### Inferences
- **The only RL-shaped experiment that is affordable and also scientifically clean is (a).** It needs about 1 day of build (ASSUMED: reveal macro plus gym wrapper plus a small PPO/DQN or CEM policy) and 1–2 overnight runs.
  - Cheapest version: treat the policy as 2–3 parameters (spread threshold, minimum gap) and optimise with CEM or Bayesian optimisation. That is about 5,000 episodes ≈ 4.5 h, and an equal-budget deep-RL run (10^5 decisions ≈ 9 h) checks whether richer state helps.
  - Value is likely small. The brief's finding that reveals are needed about every 2 s means the main lever is timing within a narrow band.
  - It speaks to the "manipulation side" only in this toy simulator: square cloth, no garment transfer, and no robot to validate on.
- **(b) is affordable (about 1 day) and informative, but it should be framed as supervised or replay optimisation, not RL.** Its upside is bounded by the gap between the fixed gate (+7% / +16%) and a perfect tracker (0%).
- **(c) is not recommended.** It costs about 2+ days per run, the gradient estimates are noisy, and the irreducible floor is about 14% scatter. Differentiable end-to-end filter training is the non-RL alternative if model fine-tuning is wanted.
- **External garment RL environments are not worth porting before (a) is done.** Isaac Sim, GarmentLab and LeHome do not meet the hardware minimum. If garment-level RL ever matters, Newton/VBD (or FabricBench, which is built on it) on Windows with CUDA 13 is the most plausible candidate. Measure its FPS on the 4050 first; a 30-minute install-and-time test is the deciding experiment.

### Gaps
- The reveal macro, its physical realism (how fast a robot can lay a garment flat) and its cost in seconds are not defined in the project. The "every 2 s" figure is from the brief, not re-measured here.
- Number of frames per VR-Folding test episode is not checked (100 assumed).
- Not measured: filter speed on the square-cloth simulator after the CUDA-graph change (31–32 ms/frame is the SDK T-shirt figure), and parallel filter streams on 6 GB (GPU memory per filter instance unknown).
- No published work found that trains an RL policy for *when to reveal or re-observe* hidden cloth state. Active-perception RL for cloth state estimation appears absent in what I searched (search was not exhaustive on this point).
