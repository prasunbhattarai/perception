# NEDO vs our hidden-state system: technical assessment (13 Dec 2026)

**Subject:** Neural Deformable Optimizer (NeDO), Zhou, Zhou, Cao, Macklin, Chen (Dalian Univ. of Technology + NVIDIA), released 4–8 Dec 2026.
- Code: https://github.com/zhojyu/nedo (Apache-2.0). Read at the default branch, shallow clone of 13 Dec 2026.
- Paper: https://zhoujingyu.com/nedo.pdf (22 pages, read in full). Project page: https://zhoujingyu.com/nedo/

**Evidence labels used below**
- **[paper]**: stated in the NEDO paper.
- **[code]**: read in the NEDO source, with file and line.
- **[ours]**: read in our repository or result files.
- **[inferred]**: my reasoning, not measured.
- **[unverified]**: a claim nobody has checked on our setup.

**What I could not do.** Running NEDO's released code on this machine was blocked by the permission system. So **no NEDO number in this report was reproduced here.** Every runtime and accuracy figure for NEDO comes from the paper. Experiment E1 (§10) is the smoke test that would close that gap; it needs your OK to run third-party code.

---

## 1. Executive summary

**In one line:** NEDO is a very good **physics solver**. Our bottleneck is **missing information about buried cloth**, not solver quality. So NEDO does not fix our main problem. Two of its parts are still worth something to us, in places other than the filter's core loop.

**What NEDO is.** A 113k-parameter graph network that acts as the *update rule* of an iterative optimiser for one implicit-Euler cloth time step. It reads only the energy gradient plus one step of history, and outputs a vertex displacement. It is trained with no simulation data: the incremental potential is the loss. Penetration-free contact comes from "Divide and Truncate" (DAT) applied after every iteration. It is a simulator. It does no perception, no state estimation, no observations and no uncertainty.

**Why it does not attack our bottleneck (evidence, not opinion):**
1. **Our motion round closed on 9 Dec for lack of information** [ours, `reports/Motion model decision 2026-12-09.md` §7]. Perfect motion would give −36%. But four realistic routes to it failed:
   - a visible-cloth low-mode fit (LAP6V) was +24% / +38% worse;
   - a non-crossing constraint was worse even with the true sides;
   - a learned low-dimensional corrector reached R² 0.07–0.12;
   - extra inputs changed open-loop error by about ±0.3%.

   NEDO adds no new observation. It computes the same implicit-Euler answer that Newton's VBD (already in our `.venv`, Newton 1.8) computes, only faster.
2. **The VR-Folding "truth" is not implicit-Euler cloth.** It was generated in Unity with the **Obi** particle-based (PBD-family) cloth engine (UniFolding, arXiv 2311.01267, describing the VR-Garment system). A solver that converges better to a Neo-Hookean implicit-Euler solution is not, by that fact, closer to Obi's motion. On VR-Folding, physics accuracy in NEDO's sense is not our accuracy.
3. **Physics is already our weakest forecast component.** On VR, our calibrated PBD alone scores 0.27–0.35 / 0.95–0.98, against ParticleFormer's 0.126 / 0.362 [ours, `studies/results/phase3_physics_params.json`; the two numbers are the file's two horizons]. The learned model carries the forecast. Physics is a 40% "referee" (α = 0.6 blend).
4. **NEDO's headline feature conflicts with filtering.**
   - DAT needs an intersection-free start state and then forbids crossings [paper §3.2; code `nedo/collision/dat.py`].
   - Our Kalman update moves particles freely, and ~30% of our hidden error is **wrong layer**. Fixing a wrong-layer point *requires* crossing the other layer.
   - Our own test of "keep points on their side" was worse even with the true side (+3.5% / +12.7%, 0 of 8 garments better) [ours, decision doc §5].
5. **Compute does not fit the filter budget** (§4.6). At NEDO's trained 1/300 s step, one 6 fps VR frame is 50 sub-steps for each of 48 members. On the paper's own 4090 timings that is roughly 0.15–2 s per frame [inferred], against our ~55–66 ms per step.

**What is worth taking (ranked):**

| Rank | Component | Use for us | Status |
|---|---|---|---|
| 1 | **Physics completion with soft attachments**: minimise elasticity + contact + Σ wᵢ‖xᵢ − μᵢ‖², and optionally DAT, on the full mesh | Turn our ~110 estimated particles into a **whole, intersection-free garment mesh**, including the never-seen half. This targets our "partial scoring" limitation and enables a like-for-like whole-surface comparison with EPFL (2.36 cm). Post-processing only, never fed back into the filter | Untested. Can first be prototyped with Newton VBD, no NEDO needed |
| 2 | **NEDO as a fast, Apache-2.0 data-generation solver**, retrainable self-supervised on licence-clean meshes | Our licence-clean sim pipeline (Style3D, BSD) currently costs ~60 s per episode with VBD (~17 h per 1,000 episodes). NEDO claims 6.6× cheaper iterations than VBD | **Low priority.** Our sim data has never helped yet (sim realism FAIL, 6 Dec; sim pretraining +2.6–4.1% worse, 5 Dec). Speed is not the blocker; realism is |
| 3 | A gated **physics-forecast test** (E0) using VBD, not NEDO | Decide once whether real physics predicts **post-release drift** (70% of bad frames) better than ParticleFormer | Untested. If it fails, NEDO has no role in the forecast |
| — | Learned optimiser in the filter's update, DAT in the filter, replacing ParticleFormer with NEDO | — | **Not recommended** (§6, §11) |

**Final recommendation (§12).** Do **not** integrate NEDO into the filter. Run E0 (~½ day, VBD only) and E2 (whole-garment completion, ~1–1.5 days, VBD first). Bring in NEDO only if E2 works and VBD is too slow there, or once the sim-realism problem is solved and generation speed becomes the bottleneck.

---

## 2. Our existing system: architecture and current capabilities

Sources: `docs/WINNING_MODEL_TECHNICAL_DOCUMENTATION.md` (11 Dec), `reports/HANDOFF.md`, and the code below. I read the code for the physics part myself; for the rest I rely on the technical record, which cites its own result files.

### 2.1 Pipeline (implemented and validated)

```mermaid
flowchart LR
    RGB[RGB frame] --> TAP[TAPNext++ point tracker<br>frozen, third_party]
    DEP[depth image<br>rendered, ideal] --> BP[back-projection]
    TAP --> BP --> SG[sceptical gate<br>perception/filters/observe.py]
    HT[hand tracker v1<br>studies/hand_tracker.py] --> FC
    subgraph EnKF["EnKF, 48 members (perception/filters/enkf.py)"]
      FC[forecast: HybridTransition<br>ParticleFormer + PBD, α=0.6<br>perception/filters/pbd.py:370] --> KU[localised Kalman update<br>hetero noise, Gaspari–Cohn]
      KU --> FS[free-space silhouette]
      FS --> HS[hidden-state model v2<br>4 hypotheses, resample β=0.25<br>gates min_obs=10, gap=1.0 sp]
      HS --> RG[reach guard + repair]
    end
    SG --> KU
    HT --> HS
    RG --> OUT[mean + covariance<br>for the Q tracked particles]
```

**State.** `x_t ∈ R^{Q×3}`, Q = the farthest-point particles visible at t0: on average 110 of 225 for start, 76 for mid. Units are particle spacings. The PBD physics also carries all 225 particles per member as latent state (`pbd.py` docstring, lines 1–9).

**Physics component (the part NEDO would touch).** `perception/filters/pbd.py`:
- Constraints: geodesic-neighbour distance constraints (stiffness 1.0) and bending pairs (0.15), from `geodesic_template`, line 63.
- Solver: Jacobi-style PBD with SOR 1.5 (`_constraints`, line 233).
- Collisions: sphere particle collisions by an O(N²) `torch.cdist` (`_collide`, line 250).
- Gravity: calibrated to **0.0** on VR (`phase3_physics_params.json`).
- Hybrid frame (`_hybrid_frame`, line 393): tracked particles are driven along the learned prediction like grippers, then a short unpinned relaxation follows, then a blend `out = learned + 0.6·(relaxed − learned)`.
- Speed: captured as a CUDA graph (`HYBRID_GRAPH`).

### 2.2 What is validated (numbers verified in the technical record)

| Claim | Number | Source |
|---|---|---|
| Hidden-state model v2 + gates vs none, test_all 208 (clean) | median hidden −10.0% (mid, p = 2e-27) / −17.5% (start, p = 2e-33); wrong layer −13.0% / −18.5% | `ens_combo.json` |
| Official VR-Folding test, ground-truth grasps (robot setting) | 2.21 cm per-frame mean (start-visible points); A3cm 76.0%, A5cm 92.7% | `official_bench.json` |
| Official test, estimated hands + hand-noise-trained models | 2.35 cm (EPFL 2024: 2.36 cm, whole garment, 4 views) | `hand_noise.json` |
| Without hand information | 6.16 cm | `official_audit.json` |
| Robustness | 24/24 fault runs | `tests/test_robustness.py` |

### 2.3 Validated weaknesses (what limits accuracy)

| # | Weakness | Evidence | Is it information or processing? |
|---|---|---|---|
| W1 | Hidden points drift while unseen; **~70% of bad frames are post-release drift**, concentrated in a few garments | `official_badframes.json`; technical record §8 | Information: damping it hurts as much as it helps ("the motion is real and unobserved") |
| W2 | Wrong layer ~30–33%; a floor of ~20% remains **even with perfect motion** | `ceiling_motion.json` | Observation side (tracker claims, start state) |
| W3 | Only start-visible particles are estimated and scored (49% / 34%); the never-seen half is not output | technical record §10.2 | Output-side gap, partly processing |
| W4 | Privileged inputs: ideal depth, perfect silhouette, ground-truth start state and template, render-given grasp timing | §10.1 | Information |
| W5 | Simulation only; no real camera | §10.4 | Information |
| W6 | Licence: CLOTH3D-derived training data, so research-only | HANDOFF §6 | Data |
| W7 | Licence-clean sim data: crumple sim realism **FAIL** (sim wrong layer 52% vs real 29% mid); sim pretraining made VR-mid +2.6% to +4.1% worse | `crumple_realism_check.json`; `reports/Sim pick-place for hidden cloth - plan.md` | Simulator realism (scene/action distribution and material), not solver speed |
| W8 | Physics referee is crude: 225 particles, springs, sphere collisions, gravity 0 | `pbd.py`; `phase3_physics_params.json` | Processing, but see §4.4 for why upgrading it is not obviously useful |

### 2.4 Proposed but unverified on our side (kept separate)
- Learned target, then physics (rank 3 in the decision doc). Not recommended without new information.
- Real-world rig and fine-tuning plan (`reports/Real-world plan - test then fine-tune 2026-12-10.md`). Not started.
- Style3D licence-clean generator: `garment_sim.load_rest("style3d:...")` works (smoke test), but no validated data.

---

## 3. NEDO: research and implementation analysis

### 3.1 The problem it solves
NEDO solves one **implicit-Euler cloth time step** quickly and robustly. It minimises the incremental potential [paper Eq. 1]:

$$X^{t+1}=\arg\min_X G(X)=\arg\min_X \frac{1}{2h^2}\lVert X-Y\rVert_M^2+E(X),\qquad Y=X^t+hV^t+h^2a_g$$

E(X) has four parts:
- stable Neo-Hookean membrane without the log term [paper §3; code `nedo/energy/kernels.py:21` `stretching`];
- hinge-angle bending [`kernels.py:53`];
- cubic contact energy E_p = k_c·max(r_c − d_p, 0)³ for vertex–triangle and edge–edge pairs [paper Eq. 10; `kernels.py:228`];
- smoothed Coulomb friction [paper Eq. 14–15].

It is **not** a perception, tracking or estimation method. There are no observations, no state uncertainty and no camera model anywhere in the code.

### 3.2 The learned update [paper §3.1; code `nedo/nn/network.py`]

Per iteration k:

$$\Delta X^{(k)}=s^{(k)}\,d^{(k)},\qquad d_i^{(k)}=\tanh\!\big(\mathrm{MLP}_d(\mathrm{LN}(v_i^{(k)}))\big),\qquad s^{(k)}=s^{(k-1)}\exp\!\big(l^{(k)}\big),\quad l^{(k)}=\mathrm{MLP}_l\Big(\tfrac{1}{|V|}\textstyle\sum_i v_i^{(k)}\Big)$$

**Node features** (`feature_channels`, `network.py:25`): the current gradient, the previous gradient and the previous *applied* update. Each is soft-clipped with 10·tanh(·/10):
- gradients are divided by one mesh-wide RMS of the current gradient (`free_rms`, line 16);
- the previous update is divided by the previous scale.

**Network** (`LearnedOptimizer`, line 121):
- encoder: Linear(9, 96) → SiLU → Linear;
- **one** mean-aggregation graph block over the mesh one-ring plus self-loops (`MeanGraphBlock`, line 107; graph built in `solver.py` `Solver.__init__`);
- direction head: tanh output in [−1, 1]³;
- scale head: mean-pooled, output 2·tanh(·/2) − 1, so each iteration changes the log-scale by between −3 and +1.

The final direction and scale layers are zero-initialised, and the scale bias starts at log 3 (lines 134–137).

**Training trick** (`NormalizeBackward`, line 78): each instance's backward gradient is normalised to unit norm. This balances instances that sit at very different energy scales.

**Where the code differs from the paper:**
- **History length.** The paper says "We use k_his = 3" (§3.1.1, §4.6). But the released encoder takes **9 input channels** (`network.py:129`), i.e. current gradient + 1 previous gradient + 1 previous update. That is **k_his = 1**, the paper's ablation reference model. The paper's own Table 2 shows the difference is small (ratio 0.046 vs 0.044).
- **Scale.** The paper describes a scalar global scale s. The code keeps a **per-axis** log-scale of shape (…, 1, 3) (`state.py` `History.zeros`; scale head outputs 3 values).

Neither difference matters for us, but both show the paper is not an exact description of the release.

**What the network learned** [paper §5, measured by the authors]:
- a per-vertex step ∝ g/c^q with fitted q settling near 1, i.e. Jacobi preconditioning learned without a Hessian;
- momentum at a CG-like convergence rate;
- a scale at ~0.97 of the exact line-search step.

One NeDO step removes 0.34 of the remaining energy, against 0.32 for one Jacobi-PCG step.

### 3.3 Solver loop and contact handling [paper Alg. 1; code `nedo/solver/solver.py`]
1. **Initial guess** (`_predict_step`, `solver.py:18`): Y with VBD's "adaptive" gravity scaling. **Gravity is hard-wired along −y** (`kernels.py` `vertex_energy`: `gravity * mass * x[1]`). We use +z, so a frame change would be needed.
2. **Contact pairs:** detected within the query radius; re-detected when any vertex leaves half the DAT radius (`DAT.project` returns `needs_refresh`; `Solver._truncate`).
3. **Each iteration:** gradient (Warp kernels, `nedo/energy/physical.py:186`) → network → proposal `current + update` → pins written (`constrain`) → **DAT truncation** (`nedo/collision/dat.py:219`: per-pair division planes, per-vertex step fraction `t`, plus the max-displacement clamp) → history updated with the **actually applied** (truncated) displacement (`evaluate_update`).
4. **Log-scale cap:** capped at log(0.5·γ·r_q) so the learned scale cannot run away against DAT (`Solver.__init__`, `max_log_scale`).
5. **Extra energies** enter only through `energy.gradient`:
   - `StitchEnergy` (`nedo/energy/stitch.py`) adds quadratic stitches;
   - it also adds **quadratic attachments of chosen vertex ids to target points**: 0.5·k‖x_id − target‖² (lines 27–32).

   This attachment hook is the mechanism §6 builds on.

### 3.4 Training [paper §3.3 + App. A; code `nedo/train/runner.py`, `pool.py`, `batch.py`; `train.yaml`]

$$\mathcal{L}=\frac{1}{|B|}\sum_b G_b\!\big(X_b+\Delta X_b(\theta)\big)$$

The loss is the incremental potential after one learned step. Backpropagation goes through one iteration only; there is no teacher solver.

| Item | Value |
|---|---|
| Instance pool | 12 instances; batch 8; each sampled instance advances one iteration and returns to the pool (DAgger-like: it trains on its own iterates) |
| Horizon curriculum | {1, …, 128} time steps, unlocked every 5k steps |
| Contact stiffness ramp | from 1/300 over 100k steps |
| Iteration budget per instance | {10, 20, 30} |
| Material randomisation | density 0.1–1.0; μ 5–25; λ 10–50; bending 1e-6–5e-3; friction 0.1–1.5 |
| Optimiser | Muon + AdamW, cosine schedule 1e-4 → 1e-7, 500k steps |
| **DAT during training** | **Off** (`runner.train` raises if `solver.dat`) |
| Data | 15 garments (HOOD, ContourCraft), 56 CMU/AMASS motions as **SMPL** bodies, VTO dataset |
| Cost | 48–98 min on an RTX 4090 (README vs paper); "~9–10 GB GPU memory" (README) |

### 3.5 Claimed results (all [paper], none reproduced)

| Claim | Number |
|---|---|
| Residual vs VBD at equal wall-clock | 2 orders lower; vs Newton-CG 4 orders lower (Fig. 24, four scenes) |
| Cost per iteration | 0.37 ms vs VBD 2.43 ms (6.6×) |
| Intersections | zero intersecting triangle pairs in every completed run; ContourCraft / SENC accumulate hundreds to thousands (Tab. 1) |
| Two-layer outfit | 23k vertices; 65 effective FPS with 5 iterations, 28 FPS with 20, on a 4090 (Tab. 1) |
| Breakdancing | fails at 5 iterations (locks, then diverges); succeeds at 20 |
| Generalisation without retraining | stitching, plasticity, tetrahedral Neo-Hookean, fracture, Franka folding |
| Resolution robustness | beam at 501k vertices: 12% too long vs VBD 160% |
| Time breakdown | collision detection 53.5% and DAT 11.4% dominate; the network is 15.8% (Fig. 32) |

**Gaps in NEDO's evidence that matter to us:**
- **No accuracy comparison against real cloth.** All references are converged numerical solutions of the same model.
- The **Franka folding** demo (Fig. 15) is qualitative: four images, no metric.
- No test with **large time steps** (everything is 1/300 s, except 25 µs for glass).
- No test of the network under **added energy terms with large stiffness** (attachments or observation springs). Stitches are the closest case, with no reported convergence plot.
- **No study of what happens when the starting state is intersecting**, which DAT cannot handle. Training simply tolerates it [paper §3.3].
- **Platform:** tested on Linux + CUDA 12 only; `resolve_device` raises without CUDA (`nedo/config.py`). Our `.venv` has warp-lang 1.20 and torch 2.15 on Windows, which satisfy `pyproject.toml` (warp ≥ 1.10, torch ≥ 2.5). Whether it runs is **[unverified]**.

### 3.6 Licence
- **Code:** Apache-2.0, commercially usable.
- **Pretrained checkpoint:** trained on **SMPL** bodies (SMPL licence is non-commercial) plus HOOD / ContourCraft garments. Its commercial status is **unclear [unverified]**.
- Training is self-supervised, so we can retrain on our own licence-clean meshes and scenes (grippers, a table) without any dataset licence. For the *physics* part this is a real advantage over learned simulators that need trajectories. It does nothing for our CLOTH3D problem, which sits in the *motion and hidden-state* models' training data.

---

## 4. Detailed technical comparison

### 4.1 They solve different problems

| | Our system | NEDO |
|---|---|---|
| Question answered | "Where is every point of *this* garment now, including hidden ones, and how sure are we?" | "Given forces and boundary motion, what does physics say the next state is?" |
| Inputs | RGB-D video, point tracks, hands, template | Mesh, material, prescribed body / pin trajectories |
| Output | Q particle means + covariance + ambiguity score | Full mesh positions (no uncertainty) |
| Learned part | Motion prior (ParticleFormer, ~0.44 M parameters); hidden-layer prior (4-hypothesis transformer, ~0.58 M) | Optimiser update rule (113k parameters) |
| Training signal | Ground-truth positions (VR-Folding) | Physics energy, no data |
| Ground truth it aims at | Human-recorded VR-Folding (Obi-simulated) | Converged implicit-Euler solution |

They overlap in exactly **one** component: our physics referee inside `HybridTransition`. Everything else has no NEDO counterpart.

### 4.2 Component by component

| Component | Ours | NEDO | Verdict |
|---|---|---|---|
| Geometry | 225 farthest-point particles plus a geodesic constraint graph; no triangles | Triangle (or tet) mesh, thousands of vertices | NEDO needs a mesh. Our particles would need re-triangulation, or we work on the full VR mesh (6–7k vertices) |
| Material | Distance springs (stiffness 1.0 / 0.15), calibrated per dataset | Stable Neo-Hookean + hinge bending + friction, physical units | NEDO is far more faithful *to real cloth physics* [paper]; **not shown to be closer to Obi / VR-Folding** |
| Contact | Sphere particles, radius 0.25 sp, O(N²) | Vertex–triangle / edge–edge cubic penalty plus DAT; penetration-free | NEDO is better physics. But penetration-freedom conflicts with state correction (§4.5) |
| Solver | PBD, 10 sub-steps × 12 iterations, Jacobi + SOR | Learned preconditioned descent, 5–30 iterations per 1/300 s step | NEDO converges far better [paper]; ours is cheap and batched over 48 members |
| Gripper / hand coupling | Pins (`_pin_targets`) | Pins (`Model.pinned` + `Control.pin_targets`, but the pin set is fixed per Model); kinematic body meshes; attachments | Compatible. Grasp changes need a rebuild or attachment springs [code; engineering only] |
| Uncertainty | 48-member ensemble, localisation, inflation, calibrated cover95 | None | Ours only |
| Observation use | EnKF update, sceptical gate, free-space | None | Ours only |
| Learned prior over hidden layers | Hidden-state model v2 (the main source of our gains) | None | Ours only |
| Training data need | VR-Folding trajectories (licence problem) | None (energy loss) | NEDO's self-supervision is a genuine advantage, but for physics only |
| Speed | ~55–66 ms per filter step (the whole system) | 3–10 ms per 1/300 s step for 14–23k vertices on a 4090 [paper Tab. 4] | See §4.6 |

### 4.3 What NEDO does better
1. **Physics fidelity and robustness:** converged implicit Euler, real material laws, friction, penetration-free multi-layer contact [paper; supported by Tab. 1 and Fig. 24].
2. **Speed at a given accuracy, against VBD** [paper]. This is relevant to our data generator, which uses Newton VBD (`studies/garment_sim.py:131`, `SolverVBD`).
3. **No training data needed.**
4. **Extensibility:** a new energy can be added as a gradient without retraining [paper, shown for stitches, plasticity, tets; **not** shown for observation-like terms].

### 4.4 What we do that NEDO does not, and where ours is already better
- All the estimation machinery: uncertainty, observations, gating, learned hidden prior.
- **For forecasting VR-Folding, our learned model already beats physics by a wide margin** (PFS 0.126 / 0.362 vs best calibrated PBD ≈ 0.27 / 0.95 [ours, `phase3_physics_params.json`]). The question "would *better* physics close that gap?" is open, and the Obi point (§1) makes it doubtful on this dataset. On real cloth the answer could differ; there is no data yet.

### 4.5 Fundamentally incompatible techniques
1. **DAT inside the filter.**
   - DAT assumes the current state is intersection-free and only truncates *motion toward* contact.
   - The EnKF analysis step, the hidden-model resample and the member repair all move particles without regard for contact. So the states DAT would receive are routinely "intersecting".
   - The sharper problem: a wrong-layer estimate can only be fixed by moving it *through* the other layer, and DAT would block exactly that.
   - Evidence: the non-crossing constraint (a weaker form of the same idea) was worse on 8 of 8 garments even with true sides [ours]. **Do not put DAT in the loop.**
2. **NEDO as the full forecast for 48 members at 1/300 s.** The compute (§4.6) and the Obi mismatch make it unattractive.
3. **"Iterate to convergence" as the estimator.** A MAP point estimate from an energy minimiser removes ensemble spread. Pull mode already showed what happens when the ensemble collapses: cover95 0.44 → 0.08 [ours].

### 4.6 Compute estimate for NEDO inside the filter [inferred from paper Tab. 4]
Paper timings are on an RTX 4090:
- 14k vertices, 5 iterations: ~3.6 ms per 1/300 s step;
- 23k vertices, 5 iterations: ~3.1 ms (contact-heavy scenes vary).

VR-Folding stored frames are 6 fps (`garment_sim.py` `REC = 5`; technical record §2.3). So 1 frame = 50 steps of 1/300 s.

| Variant | Vertices per frame call | Rough time per frame, 4090 | Rough time on our RTX 4050 laptop (assume 3–4× slower) |
|---|---|---|---|
| 225-vertex coarse mesh × 48 members, batched | ~10.8k | 50 × ~3 ms ≈ 150 ms | ≈ 0.5 s |
| Full VR mesh (~6.5k) × 48 | ~310k | 50 × ~30–40 ms ≈ 1.5–2 s | ≈ 5–8 s |
| Budget now | — | — | ~0.06 s for the whole step |

Larger time steps would cut this, but NEDO was trained and tested only at 1/300 s. Its behaviour at 1/30 s is **[unverified]**. The 3–4× GPU factor is a rough guess, not a measurement.

---

## 5. Weaknesses and opportunities in our system, mapped to NEDO

| Our weakness | Does NEDO address it? | Why |
|---|---|---|
| W1 post-release drift | **Possibly, untested.** Real gravity + friction + table could predict how released flaps settle; our PBD runs with gravity 0 | But the truth is Obi, and settle-mode damping failed because the motion is real. Testable cheaply **with VBD** (E0). NEDO only matters if E0 passes and speed is then the issue |
| W2 wrong layer | **No;** DAT works against it (§4.5) | — |
| W3 never-seen half not output | **Yes, as post-processing:** physics completion of the full mesh from our estimates (§6.C) | The attachment-energy mechanism exists in the code (`stitch.py`). Untested on estimates |
| W4 privileged inputs; W5 no real camera | No | Information, not processing |
| W6 licence of the motion / hidden models | No | Their training data is human motion, not physics |
| W7 sim realism / sim data hurts | Indirectly at most. A better contact solver may make layered piles more plausible | But the 6 Dec failure is the scene/action distribution (sim 1–5% wrong layer at stage 0 vs 30–48% real) and seams. Speed is secondary |
| W8 crude physics referee | Yes in principle | But physics is the weak part of the forecast, and the round closed on information grounds |

---

## 6. Integration strategies

### A. Direct integration (no architecture change)

**A1. Replace the PBD referee in `HybridTransition` with a NEDO step on a coarse mesh.**

| Aspect | Assessment |
|---|---|
| Problem addressed | W8, and possibly W1 |
| What NEDO contributes | Converged implicit-Euler physics with friction, gravity and contact |
| What we do now | 10 × 12 PBD sweeps on 225 particles, α = 0.6 blend |
| What would change | Triangulate the 225 particles on the template (e.g. a geodesic Delaunay of the FPS samples); per member, pin the tracked particles to the learned targets (as `_hybrid_frame` does) and run NEDO steps; then the unpinned relax + blend. Gravity rotated to +z. Pin sets that change with the grasp need a Model rebuild or attachment springs |
| Benefits | Physical layer separation; gravity-driven settling |
| Failure cases | Coarse triangulation (225 vertices) is far outside NEDO's training resolution (971–12,146 vertices); intersecting member states break DAT; ensemble members hitting different contact sets break batching; physics fidelity vs Obi unproven |
| Compute / data | ~0.5 s per frame on the 4050 [inferred]; no data needed |
| Complexity | High (≈ 3–5 days): mesh, unit and frame conversion, batching 48 members (the training-time packed path in `nedo/train/batch.py` exists, but inference `Solver` is single-scene), Windows build |
| Evaluation | **Only after E0 passes.** Dev 70, real tracker, pre-set rule (§10) |
| **Recommendation** | **No** (gated on E0) |

**A2. Use NEDO instead of VBD in `studies/garment_sim.py` / `crumple_sim.py`.**

| Aspect | Assessment |
|---|---|
| Problem | Generation time (~60 s per episode, ~17 h per 1,000) and layered-contact robustness |
| What changes | Swap `SolverVBD` for NEDO's `Solver`, or for Newton's own `SolverNeDO` once [newton-neural PR #8](https://github.com/newton-physics/newton-neural/pull/8) lands (README claim). The Newton route reuses our existing Newton scene code |
| Benefits | Claimed several-times-faster steps; zero intersections |
| Failures | Does not fix realism (the actual blocker); checkpoint licence unclear (retrain); 6 GB GPU vs the "9–10 GB" training footprint |
| Complexity | Medium (1–2 days) |
| Evaluation | E1 (speed / stability), then the **existing** `crumple_sim.py check` realism test |
| **Recommendation** | Later, only when realism is fixed and speed becomes the limit |

### B. Hybrid architecture

There is a justified hybrid. **NEDO-style physics sits *beside* the filter, not inside its update loop**, with two roles:

```mermaid
flowchart TB
    subgraph Online["Online (unchanged core)"]
      OBS[camera + tracker + hands] --> ENKF[EnKF + ParticleFormer/PBD + hidden-state model v2]
      ENKF -->|"Q particle means μ_i, covariances Σ_i, ambiguity a_i"| COMP
      subgraph COMP["Physics completion (new, post-processing, never fed back)"]
        direction TB
        INIT[full template mesh,<br>skinned from the previous completed mesh] --> MIN["minimise E_elastic + E_contact (+E_table)<br>+ Σ_i ½ w_i ‖x_i − μ_i‖²,  w_i ∝ 1/tr Σ_i<br>pins at grasped vertices"]
        MIN --> DATS[DAT keeps the completed mesh<br>intersection-free frame to frame]
      end
      COMP --> MESH[whole-garment mesh output<br>+ per-vertex confidence from attachment distance]
    end
    subgraph Offline["Offline"]
      GEN[licence-clean scene generator<br>Style3D / GarmentCode meshes] --> SOLV[physics solver: VBD now,<br>NEDO / SolverNeDO if E1 shows it is faster]
      SOLV --> CHECK[existing sim-vs-real realism check] --> TRAIN[train motion / hidden models]
    end
```

**Who is responsible for what:**
- **Filter (ours):** all inference, uncertainty, observation handling. Its state and outputs are unchanged, so every validated number above stays valid.
- **Completion layer:** turns ~110 particle estimates into a full, physically plausible, intersection-free mesh. Points never seen get positions from elasticity and contact, not from data. Their confidence must be reported as low.
  - **Why physics and not interpolation:** skinning or ARAP from 110 points cannot stop the reconstructed back panel from passing through the front panel; DAT + contact can.
  - **Why it can carry DAT here when it cannot in the filter:** the completion state evolves smoothly frame to frame from its *own* previous intersection-free mesh. Only the attachment targets jump. If a target sits on the "wrong side", the attachment spring simply stays stretched, and the stretch is itself a useful conflict flag.
- **Offline generator:** whichever solver is fastest at passing the realism check.

### C. Architectural improvements suggested by NEDO's ideas

| Idea | Problem it would address | Assessment |
|---|---|---|
| **C1. Physics completion with soft attachments** (the hybrid above) | W3; the like-for-like benchmark | **Recommended to test (E2).** Prototype with Newton VBD + attachment springs first: same objective, already installed, no new dependency. NEDO is only needed if VBD is too slow or intersects |
| C2. A learned *optimiser* for our estimation objective (observation likelihood + physics prior + hidden-model prior), trained self-supervised like NEDO | Make estimation an iterative, compute-scalable process | **Not recommended.** It optimises the same information. The 9 Dec round (LAP6V, corrector R² 0.07) says processing is not the limit. Convergent MAP also kills spread |
| C3. Train the motion / hidden models on **states the filter itself visits** (NEDO's instance pool trains on its own iterates) | Train/test mismatch | Partly done already: A1 trains on real tracker claims, which was the winning recipe. The low-dimensional corrector trained on filter states failed (R² 0.07). Low expected value; cheap if done as part of a retrain |
| C4. RMS-normalised gradient inputs and per-instance gradient normalisation (`NormalizeBackward`) | Balancing multi-garment training | We already normalise by spacing. Negligible |
| C5. Torch-compile + CUDA graph + FP16 | Speed | We already CUDA-graph the physics (`c24f924`). Nothing new |

---

## 7. Recommended hybrid architecture

**Justified only in the "beside the filter" form of §6.B, and only if E2 passes.** The core filter stays exactly as validated.

The completion objective per output frame t (solved with VBD or NEDO, warm-started from frame t−1):

$$X^{\star}_t=\arg\min_X\;\underbrace{\tfrac{1}{2h^2}\lVert X-Y_t\rVert_M^2}_{\text{inertia (optional, for temporal smoothness)}}+E_{\text{elastic}}(X)+E_{\text{contact}}(X)+E_{\text{table}}(X)+\sum_{i\in\mathcal{T}}\tfrac{k}{2}\,w_i\,\lVert x_{\pi(i)}-\mu_{i,t}\rVert^2$$

- 𝒯: the tracked particles. π(i): their mesh vertex (the FPS index map from `experiments/vrf_convert.py`).
- μ: the ensemble means. w_i = 1 / (tr Σ_i + σ²), clipped.
- Grasped vertices are pinned to the hand estimate.

In NEDO this is literally `StitchEnergy` with `attachment_ids = π(𝒯)` and `targets = μ_t` [code `nedo/energy/stitch.py`]. Two caveats:
- The released attachment term has **one scalar stiffness**. Per-point weights need a small kernel change.
- Whether the gradient-only network stays well-behaved when a stiff, data-driven term dominates the energy is **[unverified]**; the paper never tests it.

**Outputs:** the full mesh, plus per-vertex "support" = geodesic distance to the nearest attached vertex and the residual attachment stretch. Never-seen vertices must be marked as physically plausible, not observed.

---

## 8. Specific algorithms and components worth reusing

| NEDO file / function | Reuse? | How |
|---|---|---|
| `nedo/energy/stitch.py` `_stitch_constraints` (attachment term) | **Study, adapt** | Template for per-point-weighted observation attachments (a few lines in Warp) |
| `nedo/collision/dat.py` `DAT.project` | **Study, reuse only for the completion layer** | Penetration-free output meshes. Never inside the EnKF |
| `nedo/energy/kernels.py` (stable Neo-Hookean `stretching`, `bending`, cubic contact, friction) | Study; reuse if we write our own completion energy | Newton VBD already has equivalent terms; compare before copying |
| `nedo/nn/network.py` `LearnedOptimizer` + `nedo/solver/solver.py` `Solver` | Reuse as a black box **only if** E1 shows a clear speed win over VBD | Prefer Newton's `SolverNeDO` when available, since it fits our Newton scene code |
| `nedo/train/*` (self-supervised training) | Only if the pretrained checkpoint's licence blocks use | Retrain on Style3D / GarmentCode meshes with gripper and table scenes. The 6 GB GPU needs a smaller pool and batch (README: 9–10 GB at pool 12, batch 8) |
| `examples/scenes.py`, `infer.py` | Reference for building scenes with pins and kinematic bodies | — |
| Everything else (CUDA-graph plumbing, body BVH, SMPL helpers, renderer) | No | — |

**Must be written from scratch for us:**
- an FPS-particle ↔ mesh-vertex index map (exists in conversion code; needs exposing);
- the frame and units change (spacing units and +z gravity vs metres and −y);
- grasp-dependent pin / attachment switching;
- the whole-surface scoring code (all mesh vertices vs truth, VR-Folding style);
- per-point attachment weights.

---

## 9. Implementation roadmap (with priorities and time estimates)

| Priority | Step | Needs NEDO? | Time | Gate to the next step |
|---|---|---|---|---|
| **P0** | **E0: physics-forecast go-check** with Newton VBD on full VR meshes (`garment_sim.GarmentSim`), open-loop from the true state with true grasps, vs ParticleFormer open-loop, on dev post-release windows | No | ~½ day (≈ 2 h code, 2–3 h GPU) | Pre-set rule in §10. FAIL → close "physics forecast" for VR-Folding, and NEDO's in-filter role with it |
| **P1** | **E2: whole-garment completion prototype**, with VBD + attachment springs, run on saved filter outputs (official_val20 first) | No | ~1–1.5 days | Beats the skinning / ARAP baselines on whole-surface error (rule in §10) |
| P2 | **E1: NEDO smoke and speed test on our machine** (sphere scene; a pinned and dropped Style3D T-shirt; a completion frame) | Yes, needs your OK to run third-party code | ~2–3 h | Runs on Windows / 6 GB; ≥ 2× faster than VBD at matched residual, with no NaN or intersections |
| P3 | Swap the completion solver to NEDO, only if P1 passed and P2 shows the speed win | Yes | ~1 day | Same accuracy as P1, at lower latency |
| P4 | NEDO / `SolverNeDO` in the licence-clean generator, only after the sim realism check passes with any solver | Yes | 1–2 days | Existing `crumple_sim.py check` |
| P5 | A1 (NEDO as the in-filter referee), only if E0 passes strongly | Yes | 3–5 days | Full pre-set rule on dev, then one test opening |

Dependency: P0 and P1 are independent and can run in either order. Heavy GPU jobs run one at a time (RAM limit).

---

## 10. Proposed experiments and metrics (rules written before any run)

**E0: does real physics forecast hidden VR-Folding cloth better than ParticleFormer?**
- **Data:** dev 70, windows starting at each hand release (grasp flag 1 → 0) and at the start of each hidden stretch; horizons of 5, 10 and 30 frames.
- **Arms:**
  - (a) ParticleFormer open-loop;
  - (b) Newton VBD on the full mesh, gravity on, table, friction 0.25 (current `garment_sim` defaults), driven by the true grasp vertices;
  - (c) our PBD referee alone.

  All start from the true state.
- **Metric:** mean error of hidden particles (spacings) at each horizon, and the wrong-layer share.
- **Pass:** (b) is ≥ 10% lower than (a) at 10 frames on post-release windows, paired Wilcoxon p < 0.05, and not worse than +5% on the other windows.
- **Fail:** stop all physics-forecast work for VR-Folding. Note in the result that Obi generated the truth.

**E1: NEDO feasibility on our hardware** (needs permission).
- **Metrics:** ms per 1/300 s step; peak GPU memory; intersecting pairs per frame (`infer.compute_metrics` has edge-ratio and penetration-depth stats); energy residual vs a 200-iteration VBD reference on the same scenes.
- **Pass:** runs on Windows with the 6 GB GPU, no NaN, and ≥ 2× faster than VBD at equal residual.

**E2: whole-garment completion.**
- **Data:** official_val20 for development; the official test is opened **once**, by the finalist.
- **Inputs:** saved filter outputs (v2 + gates, estimated hands).
- **Truth:** all mesh vertices of the VR-Folding frame.
- **Arms:**
  - (i) template skinning: linear blend from the tracked particles, using geodesic weights;
  - (ii) ARAP from the tracked particles;
  - (iii) VBD + attachments (+ contact);
  - (iv) (iii) + DAT, later with NEDO.
- **Metrics:** whole-surface per-frame mean error (cm), A3cm and A5cm (the published definitions), on moving frames; the same split into ever-seen and never-seen vertices; intersecting triangle pairs per frame; latency.
- **Pass:** (iii) beats the better of (i) and (ii) by ≥ 5% on the whole-surface mean (paired per video, p < 0.05), with no more than 2% of frames worse by > 50%. Report the never-seen-vertex error separately and honestly.
- **Value either way:** this produces our first **like-for-like whole-surface number** against EPFL's 2.36 cm. It is worth doing even if physics does not win and skinning is used.

**E3: in-filter referee** (only if E0 passes). The project's standard pre-set rule plus the tail guard, against v2 + gates, on dev with the real tracker; then one opening on a fresh test set.

---

## 11. Risks, limitations and technical challenges

1. **Benchmark transfer.** NEDO's numbers measure agreement with its *own* converged model, not with real or Obi cloth. Nothing in the paper predicts our hidden-point error.
2. **Out-of-distribution use.** Every use we would make is outside NEDO's training: 225-vertex meshes, stiff attachment terms, large time steps, grippers instead of SMPL bodies. The paper's generalisation claims (stitches, tets, a Franka) are encouraging but qualitative for cloth manipulation.
3. **DAT preconditions.** It needs an intersection-free start. Filter states are not. It must stay out of the update loop.
4. **Compute.** The paper's timings come from a desktop 4090 with CUDA graphs on Linux. Our laptop 4050 with 6 GB on Windows is unknown, and training was reported at 9–10 GB.
5. **Code maturity.** One week old; the paper and code disagree (history length, scale shape); integration into Newton is a pending PR.
6. **Licence.** Code is Apache-2.0. The checkpoint was trained on SMPL (non-commercial) data, so retraining is likely needed for a product.
7. **Our own evidence weighs against physics-forecast gains.**
   - Physics alone is 2–3× worse than the learned model on VR.
   - Sim data hurt twice.
   - Non-crossing hurt.
   - The motion round closed on information grounds.

   E0 is designed to settle this once rather than reopen the round on hope.
8. **Missing evidence before any architecture decision:**
   - E0 (physics vs learned on post-release windows);
   - E1 (does it run here, and how fast);
   - E2 (does completion beat simple baselines);
   - any real-camera data at all (independent of NEDO).

---

## 12. Final recommendation

1. **Do not integrate NEDO into the estimation loop** (forecast, update or constraints). It is a solver for a problem we do not have as our bottleneck. Its penetration-free guarantee conflicts with correcting wrong-layer estimates, which our own non-crossing test already showed is harmful. Its compute does not fit a 48-member filter on this laptop [inferred].
2. **Take one idea now: physics completion with soft attachments** (§6.B, §7). It targets a real, documented gap: we output and score only the start-visible ~half of the garment, so the EPFL comparison is not like-for-like. Prototype it with **Newton VBD**, which we already have (E2, ~1–1.5 days).
3. **Run E0 (~½ day, VBD only)** before anyone proposes physics in the forecast again. If real physics cannot beat ParticleFormer open-loop on post-release windows given the true state and true grasps, NEDO has no forecast role here.
4. **Keep NEDO on the shelf as a faster solver** for two later uses:
   - the completion layer, if VBD is too slow;
   - licence-clean data generation, once the realism check passes.

   Prefer Newton's `SolverNeDO` when it lands. Budget for self-supervised retraining because of the checkpoint licence.
5. **Accuracy on hidden cloth still needs new information:** a real camera, real recordings, licence-clean varied data. That is the existing plan (`reports/Real-world plan - test then fine-tune 2026-12-10.md`), and NEDO does not change it.

---

### Sources
- NEDO code: https://github.com/zhojyu/nedo. Files read: `README.md`, `config.yaml`, `train.yaml`, `pyproject.toml`, `environment.yml`, `nedo/nn/network.py`, `nedo/model.py`, `nedo/state.py`, `nedo/solver/solver.py`, `nedo/energy/physical.py`, `nedo/energy/stitch.py`, `nedo/energy/kernels.py` (parts), `nedo/collision/dat.py` (parts), `nedo/config.py`, `nedo/scene.py`, `nedo/train/runner.py`, `examples/scenes.py`, `examples/configs/{franka,sphere}.yaml`, `infer.py`.
- NEDO paper: https://zhoujingyu.com/nedo.pdf; project page https://zhoujingyu.com/nedo/
- VR-Folding generation (Unity + Obi): [UniFolding, arXiv 2311.01267](https://arxiv.org/pdf/2311.01267); [GarmentTracking, arXiv 2303.13913](https://arxiv.org/abs/2303.13913); [VR-Folding dataset card](https://huggingface.co/datasets/robotflow/vr-folding)
- Ours: `docs/WINNING_MODEL_TECHNICAL_DOCUMENTATION.md`, `reports/HANDOFF.md`, `reports/Motion model decision 2026-12-09.md`, `reports/Sim pick-place for hidden cloth - plan.md`, `perception/filters/pbd.py`, `studies/garment_sim.py`, `studies/sim_validate.py`, `studies/results/{phase3_physics_params,crumple_realism_check}.json`.

---

## 13. Test results (13 Dec 2026, evening): all three experiments run

Every pass rule was written into the script docstring before its run. Scripts:
- `studies/e0_physics_forecast.py`
- `studies/e2_completion.py` (chain: `studies/e2_chain.sh`)
- scratch scripts for E1 in the session scratchpad (NEDO lives outside the repo)

Results:
- `studies/results/e0_physics_forecast.json` (+ per-video folder)
- `studies/results/e0_contact_calib.json`
- `studies/results/e2_completion.json` (+ per-video folders)
- `studies/results/e2_estimates/`

### 13.1 E0: physics vs the learned motion model, open-loop from the true state with true grasps → **FAIL**

**Setup finding first (changes the reading of everything below).**
- From a still VR-Folding frame, Newton VBD drops the cloth by ~2.1 cm within 3 sim frames (0.1 s), while the truth does not move.
- Measured on 5 official_val20 videos (`e0_layers.py`, scratch): stacked layers in still VR cloth sit a **median 2.1–2.7 cm apart** (p10 0.4–1.7, p90 4.3–7.4 cm). Real fabric would be 1–2 mm. This is how Obi (the engine that generated VR-Folding) holds layers apart.
- One bounded calibration round of VBD's contact thickness on still val frames (not dev):

  | Contact margin | 2-frame drift |
  |---|---|
  | 0.3 cm (default) | 2.55 cm |
  | 0.75 cm | 2.92 cm |
  | 1.25 / 2.0 cm | explode (44.9 / 65.2 cm) |
  | **1.0 cm with 2.5 cm rest-shape exclusion (chosen)** | **2.52 cm** |
  | 2.0 cm with 5.0 cm exclusion | 2.66 cm |

  **No setting holds VR cloth still.**
- NEDO's contact model (2 mm radius by default) would face the same mismatch.

**Dev run** (stopped at the user's request after 9 of 70 garments: VBD was worse on every garment, p = 0.0039, i.e. 9 of 9). Values are mean hidden-particle error in spacings:

| Window / horizon | ParticleFormer | VBD | Freeze (no motion) | VBD / PF |
|---|---|---|---|---|
| after release, +5 frames | 0.41 | 1.79 | 0.70 | 4.3× |
| **after release, +10 frames** (rule bar: ≤ 0.90×) | **0.64** | **3.28** | 1.06 | **5.2×** |
| after release, +30 frames | 1.12 | 5.63 | 3.44 | 5.0× |
| other, +10 frames | 0.55 | 2.10 | 2.45 | 3.8× |

Wrong layer after release at +10 frames: PF 33%, VBD 70%.

**Reading:**
- On VR-Folding, implicit-Euler thin-shell physics is not a usable motion forecast. It is worse than the learned model and worse than not moving at all, because the truth is Obi cloth with ~2 cm layer gaps.
- This closes physics-in-the-forecast for this dataset, and with it NEDO's in-filter role, because NEDO solves the same objective as VBD.
- **It says nothing about real cloth.** On real fabric (thin layers) the comparison could come out differently. Retest on the first real recordings.

### 13.2 E1: NEDO on our machine → **runs; 4–5× faster than VBD**

- **Setup needed:** NEDO's collision detection is Triton code (`nedo/collision/hash.py`, `hash_kernels.py`), and official Triton has no Windows build. The community build `triton-windows==3.9.0.post30` was installed into an isolated scratch folder (not the `.venv`). It must use its bundled TinyCC compiler (`CC=.../triton/runtime/tcc/tcc.exe`); an old MinGW gcc on the PATH fails.
- **Sphere scene** (13k vertices, 5 layers, 15 iterations, DAT on, 900 steps): stable, zero body penetration, no bad edges, 273 MB peak GPU memory, ~21 ms per step while sharing the GPU with another job.
- **Same sewn VR T-shirt** (4,057 vertices, 7,928 triangles), dropped 30 cm onto a table, dt 1/300 s, 600 steps, timed after warm-up, GPU otherwise idle:

  | Solver | Iterations | ms / step | Wall s per simulated s | Max stretch | Resting mean height |
  |---|---|---|---|---|---|
  | **NEDO** | 5 | **1.21** | **0.36** | 1.11 | 0.61 cm |
  | NEDO | 10 | 1.96 | 0.59 | 1.08 | 0.61 cm |
  | VBD (`garment_sim`) | 5 | 5.36 | 1.61 | 1.06 | 0.83 cm |
  | VBD | 10 | 9.72 | 2.92 | 1.04 | 0.91 cm |

- **Caveats:**
  - material parameters differ (NEDO defaults vs `garment_sim` defaults);
  - VBD's timing includes our per-frame Python pin/floor kernels, while NEDO runs captured CUDA graphs;
  - no equal-residual or equal-accuracy comparison was made;
  - no grasps.

  So this is **speed and stability only**.
- **What it means:** the data-generation cost (~60 s per episode with VBD, ~17 h per 1,000) could drop by roughly 4×. The blocker there is still sim realism, not speed.

### 13.3 E2: whole-garment completion → **physics NOT adopted; skinning chosen**

**Oracle check** (skinning from perfect particle positions, 5 val videos): 2.01 cm whole surface (0.80 near tracked, 2.92 far), A5 100%. That is the floor of skinning from the ~110 start-visible points.

**Validation** (official_val20; 14 of 20 videos have the needed tracker replays and estimated hands; realistic setting; start protocol; moving frames; all mesh vertices):

| Arm | Whole surface | A3 | A5 | Near tracked | Far |
|---|---|---|---|---|---|
| **LBS (skinning)** | **2.50 cm** | **73.4%** | 91.4% | 2.13 | 2.80 |
| PHYS (VBD, tracked vertices pinned to estimates) | 2.91 cm (**+15.2%**, p = 0.025) | 65.1% | 91.5% | 2.41 | 3.32 |
| LBSR (skinning + 2 VBD relax frames) | 2.94 cm (**+17.8%**, p = 1e-4) | 65.4% | 89.9% | 2.46 | 3.32 |

- Frames more than 50% worse than LBS: PHYS 29.7%, LBSR 23.6%.
- Physics is worse everywhere, near and far, for the same Obi-thickness reason as E0.

**Official test, chosen arm (LBS), opened once.**
- Validity check: the saved estimates reproduce the known tracked-point result exactly (2.350 cm, A3 73.5%, A5 91.3%).

| | Whole surface (all mesh vertices) | A3 | A5 |
|---|---|---|---|
| **Ours: realistic setting + LBS completion** | **2.81 cm** | **64.2%** | **87.6%** |
| (ours, start-visible points only, same run) | 2.35 cm | 73.5% | 91.3% |
| EPFL 2024 (published; whole garment, 4 views, no template) | 2.36 cm | 84.7% | 97.9% |
| GarmentTracking (published, GT init) | 3.88 cm | 29.8% | 85.8% |

Error near tracked points: 2.41 cm. Far parts: 3.14 cm.

**Reading:**
- **This is our first like-for-like whole-garment number:** 2.81 cm. It is **worse than EPFL (2.36 cm)** and better than GarmentTracking (3.88 cm).
- The earlier "tie with EPFL" holds only for the start-visible half.
- We still keep advantages EPFL lacks: ideal depth, render-given grasp timing, the true start mesh. EPFL keeps 4 views.
- Gap breakdown: about 0.45 cm of whole-surface error comes from the never-seen half. The oracle shows skinning alone costs ~2.0 cm even with a perfect filter.

### 13.4 Updated recommendation (replaces §12 where they differ)

1. **NEDO in the filter: closed** (E0). Physics of any implicit-Euler kind cannot forecast VR-Folding cloth; it is 5× worse than the learned model.
2. **Physics completion: closed on VR-Folding** (E2: +15% worse). **Skinning completion is adopted as the whole-garment output.** It gives the honest whole-surface benchmark: 2.81 cm vs EPFL 2.36 cm.
3. **NEDO as a simulator: confirmed 4–5× faster than our VBD** on our hardware (E1). Keep it for licence-clean data generation once sim realism passes. Prefer Newton's `SolverNeDO` when it lands, to avoid the Triton-on-Windows workaround.
4. **Re-test physics (E0 and E2) on real cloth recordings.** The negative results are tied to Obi's thick layers, not to physics in general.
5. **New, larger gap exposed:** whole-garment accuracy. The never-seen half costs ~0.45 cm on the test set. The biggest lever is estimating more of the garment, not completing it better from the visible half. A learned completion could be trained like the hidden-state model.

### 13.5 Follow-up: whole-garment tracking GO-CHECK → **GO** (13 Dec, late evening)

**Question:** what if the filter tracks all 225 particles and uses the cloth that becomes visible later?
- Official-test facts: 51% of particles are hidden at t0; 75% of those appear later; 18% of their particle-frames are visible.
- Today, those observations are discarded.

**Script:** `studies/wg_check.py`, rule fixed in its docstring. Results: `studies/results/wg_check.json`.

**Setting:** official_val20, 14 videos, realistic setting, skinning completion, whole surface, moving frames.

| Arm | Whole surface | A3 | A5 | Near / far | Start-tracked points | vs BASE |
|---|---|---|---|---|---|---|
| BASE (today) | 2.50 cm | 73.4% | 91.4% | 2.13 / 2.80 | 1.95 | — |
| **WGBIRTH** (late points tracked from first appearance until first occlusion, then lost) | **1.77 cm** | 86.5% | 98.1% | 1.74 / 1.87 | 1.66 | **−29.5%** (p = 1e-4, 14 of 14 videos) |
| WGOPT (late points re-found perfectly) | 1.46 cm | 93.1% | 100% | 1.43 / 1.63 | 1.51 | −40.3% |

**Verdict:** GO (bar: ≤ −10%). The extra particles also help the start-tracked points (1.95 → 1.66 cm), because they add anchors.

**Optimism to remove before any claim:**
- The late half used a **simulated** tracker: truth + 0.1 sp noise, correct identity at first appearance, no false "visible" claims.
- Real TAPNext++ claims 15–34% of hidden points as visible and re-identifies only 30–60% of reappearing points.
- The real gain will therefore be smaller than −29.5%.
- These are validation numbers; the official test has not been opened for this.

**Next build:**
- start TAPNext++ queries for late particles at their first-visible frame, at the true pixel (the same privilege as today's t0 queries);
- new tracker runs on the A1 training subset and the official test;
- retrain A1 on all-particle episodes;
- one official-test opening.

### 13.6 Whole-garment build, stage 1: real tracker → **GO** (13 Dec, night)

**Tracker** (`studies/wg_tracks.py`): one TAPNext++ pass per video. Every particle gets a query at its first visible stored frame, at its true pixel (the same privilege as today's t0 queries). TAPNext++'s online mode inserts each query when the stream reaches its frame.
- Smoke test: late particles 92% "good while visible", against 93% for the t0 set; 10% false-visible on hidden late particles.
- Cost: ~27 s per video.

**Filter** (`studies/wg_check.py`, arm WGREAL; current models, no retraining). Validation, 14 videos:

| Arm | Whole surface | A3 | A5 | Start-tracked points | vs BASE |
|---|---|---|---|---|---|
| BASE (today) | 2.50 cm | 73.4% | 91.4% | 1.95 | — |
| **WGREAL** | **1.73 cm** | **87.5%** | **100%** | 1.62 | **−30.6%** (p = 1e-4, 14 of 14 videos) |

**Queued** (`studies/wg_chain.sh`, log `studies/wg_chain_log.txt`):
1. test tracks;
2. 300 official-train tracks;
3. retrain the hidden-state model on whole-garment data (`studies/wg_train.py`);
4. choose on val (retrained adopted only at ≤ −3%, p < 0.05);
5. **one** official-test opening of the chosen arm.

### 13.7 Whole-garment build, stage 2: retrained model + official test → **1.78 cm** (14 Dec, 08:18)

**Retrained hidden-state model** (`experiments/results/acc_A1offN_wg.pt`):
- Trained on 781 official-train videos; 300 of them have whole-garment tracks.
- 30k steps, 21 min.
- Best result on its own 20-video check set: hidden-point error 0.593, wrong layer 13.7%.

**Choice on validation** (14 videos, pre-set rule ≤ −3%, p < 0.05):

| Arm | Whole surface | A3 | A5 | Start-tracked points |
|---|---|---|---|---|
| WGREAL (current model) | 1.73 cm | 87.5% | 100% | 1.62 |
| **WGREALT (retrained)** | **1.52 cm** | 89.9% | 100% | 1.48 |

The retrained model is −11.5% against the current model (p = 1e-4), so **WGREALT is chosen**.

**Official test, opened once** (95 videos, WGREALT):

| | Whole surface | A3 | A5 | Start-tracked points |
|---|---|---|---|---|
| Today's system (E2 LBS) | 2.81 cm | 64.2% | 87.6% | 2.35 |
| **Whole-garment build** | **1.78 cm** | **87.1%** | **98.0%** | **1.73** |
| EPFL 2024 (front-visible points only) | 2.36 cm | 84.7% | 97.9% | — |

- Against today's whole-garment score: −38.4% (per-video paired, p = 2.6e-17).
- The like-for-like comparison with EPFL is start-tracked points: 1.73 vs 2.36. Our whole surface (1.78) is a harder target and also beats 2.36.

**Caveats (do not drop these when quoting the number):**
1. **True-pixel queries.** Late queries are placed at the true pixel where a particle first appears. A deployed system must find new cloth itself, so 1.78 is an upper bound. The next test is filter-placed queries.
2. **Perfect depth.** As with every official number here (see benchmarks note), depth is perfect; hands are estimated by the vision hand tracker.
3. **Tracker false-visible rate.** Late tracks are falsely visible about 14% of the time on test; the filter's gate absorbs this, and the score includes it.

### 13.8 Realistic version: filter-placed late queries (no true pixels) → val GO; official **2.32 cm** (14 Dec, 11:21)

**Method** (`studies/wg_fp.py`, arms WGFPA/B/C in `studies/wg_check.py`, chain `studies/wgfp_chain.sh`):
- The base filter's estimate, completed by LBS, is projected into the camera.
- A hidden particle is born after 2 consecutive frames where both hold:
  - its estimate lies at most TAU behind the depth-map surface;
  - the surface point is more than OWN from every point today's tracker reports visible.
- The query goes at the predicted pixel. No truth is used to place late queries.
- **Revised before any filter run:** the first rule (depth test only) produced only 4–6 good births out of 104–119 on the first validation video. Layers sit about 0.6 sp apart, and the estimate error is 0.3–0.5 sp, so the depth test cannot separate them. The ownership test was added.
- Rule chosen by validation score among three pre-set rules (OWN, TAU): A (1.0, 0.5), B (1.5, 0.5), C (0.5, 0.5). The retrained model was used throughout.

**Birth quality on validation** (good = truly visible and within 1 sp of truth): A 19%, B 31%, C 8%.

**Validation, 14 videos:**

| Arm | Whole surface | A3 | A5 | Start-tracked points | vs BASE |
|---|---|---|---|---|---|
| BASE | 2.50 | 73.4% | 91.4% | 1.95 | — |
| **WGFPA** | **2.06** | 79.7% | 96.4% | 1.78 | **−18.3%** (p = 1e-4) |
| WGFPB | 2.07 | 76.7% | 95.6% | 1.82 | −18.4% |
| WGFPC | 2.25 | 78.7% | 96.0% | 1.81 | −10.9% |
| WGREALT (true pixel) | 1.52 | 89.9% | 100% | 1.48 | −38.6% |

Verdict: GO, rule A chosen.

**Official test, rule A, opened once (95 videos):**

| | Whole garment | A3 | A5 | Start-visible points (per-video mean / pooled) | Start-visible A3 / A5 (pooled, moving frames) |
|---|---|---|---|---|---|
| Today (E2 LBS) | 2.81 | 64.2% | 87.6% | — / 2.35 | 73.4% / 86.8% |
| **Realistic (WGFPA)** | **2.32** | 74.7% | 93.7% | 2.08 / 2.18 | 75.7% / 88.8% |
| True-pixel bound (WGREALT) | 1.78 | 87.1% | 98.0% | 1.73 / 1.82 | 82.9% / 93.3% |
| EPFL 2024 | — | — | — | 2.36 | 84.7% / 97.9% |

Against today's whole-garment score: −19.5%, p = 9e-16.

**Reading the result:**
- **Real gain.** Whole-garment error drops 2.81 → 2.32 cm without truth for late queries.
- **Against EPFL the result is mixed, not a win.**
  - Mean error on the start-visible points is lower: 2.08–2.18 vs 2.36.
  - Within-3 cm accuracy is clearly lower: about 76% vs 84.7%.
  - Within-5 cm accuracy is lower too: about 89% vs 97.9%.
  - Caution: our start-visible A3/A5 here are pooled over moving frames. Today's harness number is 2.35 / 73.5 / 91.3, so the A5 definitions differ somewhat; compare as ratios.
- **Remaining gap to the true-pixel bound:** 2.32 vs 1.78. It comes from birth quality (about 19% good births) and false-visible late tracks (about 60%). Better new-cloth detection is the lever, e.g. appearance-based detection, or a learned birth classifier trained on train-split truth.

### 13.9 Learned birth detector → **NOT adopted** (15 Dec, 20:47)

**Detector** (`studies/wg_birth.py`; chain `studies/wgfpl_chain.sh`):
- Model: a small MLP. scikit-learn is not installed, so it is written in torch.
- Features: 10 truth-free features (depth fit, ownership, density, neighbour tracker state, depth roughness, …).
- Training: 69 official-train videos (522k rows; base filter estimates dumped for these, `e2_estimates/official_train`).
- Val AUC 0.905. At threshold 0.3: precision 0.45, recall 0.61 (rule A row precision ≈ 0.3).
- Late-track quality on val: on-target while visible 77% vs 72% for rule A; false-visible 48% vs 66%.

**Validation, 14 videos** (pre-set: adopt only at ≤ 0.97 × WGFPA, p < 0.05):

| Arm | Whole | A3 | A5 | Start-tracked |
|---|---|---|---|---|
| WGFPA (rule A) | 2.06 | 79.7% | 96.4% | 1.78 |
| WGFPL3 | 2.09 | 79.7% | 95.2% | 1.82 |
| WGFPL5 | 2.16 | 78.2% | 95.3% | 1.90 |
| WGFPL7 | 2.16 | 78.7% | 92.5% | 1.93 |

Best learned arm vs rule A: +0.6%, p = 0.76. **Not adopted; the official test was not opened.** The official realistic number stays at **2.32 cm** whole garment (start-visible points 2.18 cm / A3 77.0% / A5 94.6% on the benchmark per-frame metric; EPFL 2.36 / 84.7 / 97.9).

**Lesson:** cleaner births did not lower the error. Rule A's extra, noisier births appear to carry as much useful information as the detector's cleaner, fewer ones. So the gap to the true-pixel bound (2.06 vs 1.52 on val) is probably not mainly about **which** births happen. More likely it is about:
- (a) the query being placed at the predicted pixel, about 0.5 sp off the particle, so the track follows a neighbouring point labelled as this particle;
- (b) birth timing.

Next lever, untested: snap the predicted query to the best-matching image location, or re-associate each born track to particles by the filter's posterior instead of a fixed label.

### 13.10 Query snapping → small real gain, **below the adoption bar** (15 Dec)

`studies/wg_snap.py`. A hidden particle has never been seen, so snapping is geometric.

**Offline query error on val rule-A births** (sp):

| Method | Mean | Median | Within 1 sp |
|---|---|---|---|
| S0 (today) | 0.70 | 0.45 | 80% |
| **S1** (nearest-surface-point snap) | **0.62** | 0.43 | 82% |
| S2 (anchored fit + snap) | 0.63 | 0.43 | 82% |

S1 was chosen.

**Validation** (arm WGFPAS1, rule A births, S1 queries):
- Result: 2.02 cm whole, A3 79.8%, A5 97.2%, start-tracked 1.75.
- Against rule A's 2.06: −1.7%, p = 0.042.
- **Not adopted** (pre-set bar ≤ −3%). The official test was not opened, and the official realistic number stays at **2.32 cm**.

**Conclusion of the births line:** three changes moved validation by 0–2%, against a 0.54 cm gap to the true-pixel bound (2.06 vs 1.52). The changes were cleaner births (13.9), better query placement (13.10), and the rule variants (13.8). None of them is the main cause of the gap. A cheap oracle-ablation on val would identify the cause before any more building. It would give each truth ingredient alone: birth timing, query location, and which particles get born.

### 13.11 Oracle ablation: the gap is the QUERY POSITION (16 Dec)

Validation only; diagnostic arms, never tested. Each arm is rule A plus one truth ingredient (`studies/wgfpo_chain.sh`).

| Arm | Truth given | Whole | A3 | A5 | Start-tracked | Share of the A → bound gap (2.06 → 1.52) |
|---|---|---|---|---|---|---|
| WGFPA | none | 2.06 | 79.7% | 96.4% | 1.78 | 0% |
| WGFPOT | birth timing | 2.05 | 78.6% | 96.6% | 1.78 | 2% |
| WGFPOP | which particles (drop never-visible) | 2.04 | 79.3% | 96.5% | 1.78 | 4% |
| WGFPOTP | which + timing | 2.02 | 77.8% | 96.5% | 1.78 | 7% |
| **WGFPOW** | **query pixel** | **1.64** | **88.6%** | **100%** | **1.51** | **78%** |
| WGREALT | all three | 1.52 | 89.9% | 100% | 1.48 | 100% |

**Finding:** ~78% of the gap comes from **where** the late query is placed: the label/position offset between the query and the particle it is reported as. Who is born and when barely matter. The false-visible rate does not explain the gap either: WGFPOW keeps rule A's 66% false-visible and still recovers 78%. This corrects my reading of the track statistics in 13.9–13.10.

**Snapping (13.10)** reduced the mean query error only 0.70 → 0.62 sp and gained 1.7%. Query error must fall a lot further, towards 0 sp, to approach 1.64.

**Next:** re-associate a born track to the particle whose estimated trajectory best fits the track's observed 3-D trajectory over its first frames. This uses the motion as extra information.
- Cheap offline check first: relabel accuracy on val from the saved rule-A tracks.
- Alternative: treat late observations as point-on-surface measurements instead of particle-labelled ones.

### 13.12 Re-labelling by trajectory fit → **no gain** (16 Dec)

`studies/wg_relabel.py`, offline on the val rule-A tracks.
- **Method:** after W frames, each born track is relabelled to the late particle whose estimated trajectory best fits the track's observed trajectory (unique greedy assignment, candidates within 2 sp).
- **Measure:** label error = observed point vs the true position of the label, averaged over the track's first 10 visible frames.

| Labels | Mean | Median | Within 0.5 sp | Within 1 sp | Kept original label |
|---|---|---|---|---|---|
| Rule A original | 0.71 | 0.47 | 54% | 80% | — |
| W = 1 | 0.70 | 0.47 | 54% | 79% | 91% |
| W = 3 | 0.69 | 0.48 | 54% | 80% | 92% |
| W = 5 | 0.70 | 0.47 | 54% | 80% | 90% |
| W = 10 | 0.72 | 0.48 | 54% | 79% | 86% |

**Why it fails:** neighbouring hidden particles move almost identically (cloth is locally rigid), so motion does not discriminate between them. Every truth-free placement or labelling we tried is bounded by the whole-garment estimate's own error (~0.5 sp median): snapping, relabelling, and the detector. Beating it needs information about **where on the garment** a newly visible point is, which the estimate does not have. No validation run was made.

### 13.13 Surface-only update for late tracks → **not adopted** (16 Dec)

Arm WGFPAN uses rule A tracks. Late observations keep only their component along the local surface normal; the tangential part is set to the ensemble mean.

| Arm | Val whole | A3 | A5 | Start-tracked |
|---|---|---|---|---|
| WGFPA | 2.06 | 79.7% | 96.4% | 1.78 |
| WGFPAN | 2.08 | 78.5% | 97.0% | 1.79 |

The change is +0.9% (p = 0.17), so it is not adopted and the official test was not opened. Round summary: `reports/Whole-garment tracking 2026-12-16.md`.
