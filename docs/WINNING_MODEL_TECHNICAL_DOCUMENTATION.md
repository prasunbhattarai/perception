# Winning model: technical documentation

*Hidden garment state estimation, folding T-shirts (VR-Folding). Written 10 Dec 2026 from the repository at commit `eaa8583`, plus the uncommitted audit files listed in §9.6. This is a documentation-only record: no code, result, checkpoint or research file was changed to write it.*

**Conventions.**

| Unit | Meaning |
|---|---|
| spacing (sp) | the garment's particle spacing, the median nearest-neighbour distance of its 225 particles; 0.024–0.056 m on the official test set, median 0.039 m |
| cm | centimetres; all comparisons with published work use cm |
| start / mid | the two evaluation protocols (§4.4) |

Every number below carries its source file. "Verified" means I re-read it from the result file while writing. "Reported" means it is quoted from a repository report. "Inferred" or "unverified" is labelled as such.

---

## 0. Summary

| Question | Answer |
|---|---|
| Winning configuration | **"v2 + gates"**: the shipped real-tracker pipeline (TAPNext++ point tracker → sceptical gate → 48-member ensemble Kalman filter with a hybrid learned + physics motion model) plus the **hidden-state model v2 ("A1")**. A1 is a 4-hypothesis transformer trained on the real tracker's outputs, plugged in by **resample, β = 0.25**, with two safety gates (**min_obs = 10**, **gap = 1.0 sp**). |
| Code revision | model v2 + gates introduced in `090657f`. Clean re-test in `77af9aa`. Official-split head-to-head in `74d117e`. |
| Strongest verified results | **Official VR-Folding test split** (95 of 98 garments, every model retrained on official-train garments only): **2.21 cm** per-frame mean error (start), A3cm 76.0%, A5cm 92.7%, against 2.55 cm without the hidden-state model (per-video −12.8%, p = 5e-15). **Clean internal test set** (208 garments unseen by every model): median hidden error −10.0% (mid, p = 2e-27) / −17.5% (start, p = 2e-33), wrong layer −13.0% / −18.5%. |
| Against the best published method | **Not a like-for-like win.** The 2.21 cm uses ground-truth hand grasp positions and scores only the ~49% of each garment visible at the start; the papers score the whole surface with no hand input. With a 1 cm hand error: 2.27 cm. **Without hand information: 6.16 cm.** EPFL 2024 reports 2.36 cm, A3cm 84.7%, A5cm 97.9% (4 views, whole garment, no template). |
| What is genuinely supported | (1) The hidden-state model gives a large, statistically very strong, tail-safe improvement over the same pipeline without it, on three independent test sets. (2) In the robot setting (known grasp points, one ideal depth camera), mean error on the start-visible part of the garment is at the level of the best published whole-garment mean error. |

---

## 1. How the winner was identified

### 1.1 Candidates and decision rule
Every learned change was judged by a **pre-set rule**, written before any test run (`studies/acc_plan.py` docstring, `perception/sdk/README.md`). Against the same tracker without a model, on held-out real folding garments with the real tracker (TAPNext++ + sceptical):

| Criterion | Bar |
|---|---|
| Wrong-layer rate | ≤ −10% |
| VR-mid median hidden error | ≤ −3%, paired Wilcoxon p < 0.05 |
| VR start median hidden error | ≤ +2% |
| 95% coverage drop | ≤ 0.03 |
| **Tail guard** (added 8 Dec after a heavy-tail failure) | mean per-garment error not worse on both protocols, and ≤ 5% of garments more than 50% worse |

### 1.2 Candidate table (hidden-state integration)

| Candidate | Commit | Test set | Mid median | Start median | Wrong layer (mid / start) | Tail | Verdict | Source |
|---|---|---|---|---|---|---|---|---|
| v1 (`hidden_R`), pull, no gates | `c428826` | test_all 208 | −8.6% | −6.8% | −14.5% | **18 / 33 garments >50% worse; mean +1.8% / +15.9%** | fails tail guard | SDK README table (reported) |
| R0 (retrained v1 architecture on `train_nodev_v2`), no gates | `090657f` | test_fold2 70 | −5.6% (p 0.92) | **+8.2%** | −10.9% / −7.5% | – | NO WIN | `studies/results/acc_plan.json` `rule.R0` (verified) |
| R0 + gates (min_obs 10, gap 1.0) | `090657f` | test_fold2 70 | −8.2% (p 3e-4) | −5.3% | −8.3% / −14.3% | 0 / 0 | **NO WIN** (wrong layer missed −10%) | `studies/results/tail_fix.json` `rule` (verified) |
| **A1 (v2) + gates, resample β 0.25** | `090657f` | test_fold2 70 | **−8.1% (p 1.4e-7)** | **−11.0% (p 8.7e-8)** | **−10.2% / −15.6%** | 0 / 0 | **WIN** | `acc_plan.json` `rule.A1` (verified) |
| A1 + gates, clean re-test | `77af9aa` | test_all 208 | **−10.0% (p 2.4e-27)** | **−17.5% (p 2.1e-33)** | −13.0% / −18.5% | 1 / 0 (worst +63%) | **WIN** | `studies/results/ens_combo.json` `verdict.BASE` (verified) |
| A2 (model vetoes re-appearances) | `9e32102` | dev | – | – | – | – | NOT ADOPTED (stopped on dev) | commit message |
| 3-model motion ensemble | `4db14c2` | test_all 208 | −2.2% | −5.1% | – | – | rule failed | commit message (reported) |
| Settle mode (damp hidden motion after release) | `1bdc873` | dev 70 | – | – | – | – | NOT ADOPTED (+0.4 A5 points against a +1 bar) | `studies/results/settle_mode.json` |

A1 beats R0 head-to-head on test_fold2 VR-mid: **−2.7%, p = 3.2e-4** (`acc_plan.json` `rule.A1.vs_R0_mid`). A1 is the only candidate that passes the full rule, and it passes on two test sets. It was chosen for the full rule (median + tail + coverage + wrong layer), not for one favourable metric.

⚠ **test_fold2 caveat (found 9 Dec):** the motion model `pfvr_p5_train_tshirt_nodev.pt` was trained on all 70 test_fold2 garments. Its A1 numbers are therefore not fully held out. The test_all re-test (`77af9aa`) is the clean replacement, and its effect is larger.

---

## 2. Architecture

### 2.1 Pipeline

```mermaid
flowchart LR
    subgraph Inputs[per frame t]
        V[RGB video frame] --> TR
        D[depth image<br/>rendered, noise-free] --> BP
        H[hand grasp positions g_t, flags gf_t<br/>ground truth: action_source=gt]
    end
    TR[TAPNext++ point tracker<br/>pretrained, frozen] -->|pixel tracks + 'visible' claims| BP[back-projection<br/>pixel + depth -> 3-D]
    BP --> SG[Sceptical gate<br/>gate_k=3, front=0.5]
    subgraph EnKF[Ensemble Kalman filter, Ne=48]
        F[Forecast: hybrid motion model<br/>ParticleFormer + PBD physics, alpha=0.6] --> U[Kalman update<br/>localised, hetero noise]
        U --> FS[free-space silhouette constraint]
        FS --> HS[Hidden-state model v2<br/>resample beta=0.25 + gates]
        HS --> RG[reach guard + member repair]
    end
    H --> F
    H --> HS
    SG --> U
    RG -->|mean, covariance per particle| OUT[estimate of all tracked particles<br/>incl. hidden ones + uncertainty]
```

The learned parts:
- **ParticleFormer motion model** (`PFS`): `experiments/pf_sim.py`, loaded via `perception/models/particleformer.py`.
- **Hidden-state network** (`HiddenNet`): `studies/hidden_model.make_net`, packaged identically in `perception/models/hidden_state.py`.

Everything else is classical: the EnKF (`perception/filters/enkf.py`), the physics (`perception/filters/pbd.py`) and the observation model (`perception/filters/observe.Replay`). TAPNext++ is third-party (`third_party/tapnet`, checkpoint `third_party/checkpoints/tapnextpp_ckpt.pt`) and is not trained here.

### 2.2 State and data representation
- **State:** the 3-D positions of the Q tracked particles, `x_t ∈ R^{Q×3}`, in the camera frame, in spacing units.
  - **Q** = the particles visible at the protocol's start frame t0. Official test: on average 109.9 of 225 (49%) for start, 76.4 (34%) for mid (`studies/results/official_audit.json` `checks.coverage`).
  - **Particles:** 225 farthest-point samples of the garment mesh (`experiments/vrf_convert.py`, `fps`, seed 0).
- **Camera frame:** top-down camera at the origin looking along +z. The table is at z = 30 sp (`Z_TABLE = 30.0`). Units are divided by the garment's spacing.
- **Ensemble:** `ens ∈ R^{Ne×Q×3}` with Ne = 48. Initialised as `Z[t0] + 0.1·N(0, I)`, where `Z = X + 0.1·N` is the truth plus noise (`perception/data/vr.py` `build`, `enkf.run_iter` line 61).

### 2.3 Observation model (`perception/filters/observe.Replay`)
1. **Tracking:** TAPNext++ runs on rendered video (`studies/step2_render.py`: 512 px; pattern texture with different prints on the front and back panels; mesh linearly interpolated ×5 between stored frames, like a 30 fps camera).
   - Its queries are the true pixels of the t0-visible particles.
2. **Back-projection:** pixels become 3-D using the **rendered depth** (`studies/step2_trackers.cmd_obs`, `backproject`). This is an ideal depth camera.
3. **Sceptical gate** (`obs_params = {gate_k: 3.0, front: 0.5}`). A claimed-visible observation is rejected when it is:
   - farther than `clip(3·sqrt(var + r²), 0.5, 3.0)` sp from the ensemble mean (`r = r_obs = 0.2`), or
   - more than 0.5 sp **in front of** the mean, i.e. the tracker is reporting the covering layer.

### 2.4 Motion model: ParticleFormer `PFS` (`experiments/pf_sim.py:56`)
**Tokens:** Q particle tokens plus G = 2 hand tokens. Features, relative to the particle centroid `c`:

| Token | Features | Dim (use_vel=True) |
|---|---|---|
| particle | `x − c` (3), type one-hot [1,0] (2), zeros (3), 0 (1), velocity `x_t − x_{t−1}` (3) | 12 |
| hand | `g − c` (3), type one-hot [0,1] (2), hand displacement `u·gf` (3), grasp flag (1), zeros (3) | 12 |

**Network:**
```
proj:  Linear(12,128) → GELU → Linear(128,128)
dyn:   TransformerEncoder, 3 layers, d=128, 4 heads, FF 256, pre-norm, dropout 0
pred:  LayerNorm → Linear(128,128) → GELU → Linear(128,3), applied to particle tokens; output ×0.3
```
**One step:** `Δx = 0.3 · pred(dyn(proj(tokens)))[:Q]`, then `x_{t+1} = x_t + Δx`. The rollout feeds its own output back for k = 5 steps.

**Size:** 1.75 MB, about 0.44 M parameters (inferred from the file size; parameter count not computed).

**Hybrid with physics** (`perception/filters/pbd.HybridTransition`, `alpha = 0.6`, `relax_iters = 8`):
1. The learned prediction drives the tracked particles.
2. Position-based-dynamics substeps move the full cloth (constraints, collisions, table).
3. A short unpinned relaxation follows.
4. Output: `x̂ = x_learned + α (x_relaxed − x_learned)`.

Physics parameters (`phys_params`): `grav 0.0, iters 12, damp 0.9, stiff_scale 1.0, coll_r 0.25, rest_mode initial`.

### 2.5 EnKF (`perception/filters/enkf.run_iter`), configuration actually used
Configuration printed from `studies/step4_layers.configs()[(ds,'TAPNext++ + sceptical')]`, the one passed to `hidden_model.tracker_run`.

| Field | vr_start | vr_mid | Meaning |
|---|---|---|---|
| `filter / update` | enkf / enkf | same | stochastic EnKF |
| `ne` | 48 | 48 | ensemble size |
| `q` | **0.06** | **0.12** | process-noise scale |
| `noise_model` | hetero (b 0.5, d0 3.0, dmax 6.0, p 2.0) | same | noise grows with geodesic distance d to the nearest visible particle: `g_i = 1 + b·(min(d,dmax)/d0)^p` |
| `corr_noise`, `graph` | True, knn k=6 | same | graph-Laplacian-correlated process noise |
| `loc_c` | 3.0 | same | Gaspari–Cohn localisation radius (geodesic) |
| `infl` | 1.05 | same | multiplicative inflation |
| `r_obs` | 0.2 | same | observation noise (sp) |
| `free_space` | silhouette (margin 0.25, splat 2.5 px) | same | hidden particles may not lie over empty background; uses a silhouette rendered from the full true mesh (`vr._depth_camera`) |
| `reach_guard` | on (factor 1.3, margin 1.5, observed on) | same | particles cannot be farther from observed / held particles than the cloth surface allows |
| `backbone`, `hybrid_alpha` | hybrid, 0.6 | same | §2.4 |
| `action_source` | **gt** | same | **ground-truth hand positions and grasp flags** |
| `obs_model` | replay (tapnextpp, pattern) | same | §2.3 |
| `rng_mode`, `seed` | crn, 1 | same | common random numbers across arms |
| `model_path` | `experiments/results/pfvr_p5_train_tshirt_nodev.pt` (official run: `pfvr_official.pt`) | same | motion weights |

### 2.6 Hidden-state network v2 (`HiddenNet`, `studies/hidden_model.py:171`; identical copy in `perception/models/hidden_state.py`)
**Inputs** (`features`, `perception/models/hidden_state.py`). All positions are relative to `c`, the centroid of the currently observed particles (fallback: of the last-seen positions if fewer than 3 are observed).

| Token | Features | Dim |
|---|---|---|
| particle (padded to QMAX = 225, with a mask) | template `X_0 − mean(X_0)` (3); observation `z_t − c` if observed, else 0 (3); observed flag (1); last-seen position `ℓ − c` (3); frames since last seen `min(age,30)/10` (1) | **11** |
| hand ×2 | `g_t − c` if grasping, else 0 (3); grasp flag (1) | 4 |

**Network:**
```
node:  Linear(11,128) → GELU → Linear(128,128)        hand: Linear(4,128) → GELU → Linear(128,128)
enc:   TransformerEncoder, 4 layers, d=128, 4 heads, FF 256, pre-norm, dropout 0, key-padding mask
out:   Linear(128, 3K) per particle → P ∈ R^{B×K×Q×3},  P += last-seen position (residual)
logit: Linear(128, K) on the mask-mean-pooled particle tokens → K hypothesis scores
K = 4
```
**Output:** K = 4 whole-garment hypotheses `H_k ∈ R^{Q×3}` (absolute after adding `c`), with probabilities `π = softmax(logit)`.

**Size:** 2.3 MB (`perception/sdk/models/hidden_tshirt_v2.pt`), about 0.58 M parameters (inferred from the file size).

**Loss** (`loss_fn`, `studies/hidden_model.py`). Winner-takes-all with a soft spread:

$$w_i = \mathbb{1}[\text{hidden}_i] + 0.1\,\mathbb{1}[\text{visible}_i],\qquad e_k = \frac{\sum_i w_i \lVert P_{k,i} - Y_i\rVert}{\sum_i w_i}$$

$$k^\* = \arg\min_k e_k,\qquad \mathcal{L} = (1-\varepsilon)\,e_{k^\*} + \varepsilon\,\tfrac1K\textstyle\sum_k e_k + 0.1\,\mathrm{CE}(\text{logit}, k^\*),\quad \varepsilon = 0.05$$

**Why K hypotheses:** which layer a hidden point lies on is often ambiguous. A single regression would average the layers and be wrong both ways. WTA lets each hypothesis specialise.

### 2.7 Plug-in into the filter: resample + gates (`HiddenStateConstraint.__call__`, `perception/models/hidden_state.py`; research copy `make_constrain`)
The plug-in runs after each Kalman update and the free-space step, on the hidden particles only. Let `ens_h ∈ R^{Ne×h×3}`, with mean `m` and deviations `δ_n = ens_{h,n} − m`.

1. **Gate 1 (min_obs = 10):** if fewer than 10 particles are observed (and used) this frame, return `ens_h` unchanged. The last-seen bookkeeping is still updated.
2. Run the network. Take the hidden-particle parts `Hh_k`.
3. **Resample:** each member n draws `k_n ~ Categorical(π)` and moves part-way toward that hypothesis, keeping its own deviation:
$$\text{out}_n = (1-\beta)\,\text{ens}_{h,n} + \beta\,(Hh_{k_n} + \delta_n),\qquad \beta = 0.25$$
4. **Gate 2 (gap = 1.0 sp):** for any particle whose mean would move more than 1 sp, keep it unchanged.
5. Update the last-seen positions and ages of observed particles.

**Why resample and not pull.** The 6 Dec "pull" mode (every member to its nearest hypothesis) collapsed the ensemble spread: cover95 fell 0.44 → 0.08 (`perception/models/hidden_state.py` docstring). Resampling keeps each member's deviation, so the reported uncertainty survives.

**Why the gates.** `studies/tail_diag.py` found that every v1 blow-up began on frames where the tracker had almost no observed points. The unanchored model proposed 2–3.5 sp moves each frame, and errors grew to about 20 cm. The gate values were chosen on dev only (`studies/results/tail_fix.json` `chosen = {min_obs: 10, gap: 1.0}`).

β = 0.25 in resample mode was chosen on folding VAL with the simulated tracker, from the grid resample {0.25, 0.5, 1.0} × shift {0.5, 1.0} (`acc_plan.verdict`, `acc_plan.json` `chosen.A1 = resample 0.25`).

**Read-only extra:** a layer-ambiguity score, `sqrt(Σ_k π_k‖Hh_k − mh‖²)`. It changes nothing in the estimate.

---

## 3. What makes v2 different from v1: training on the real tracker's mistakes
**v1** (R / R0) trained only on clean "simulated tracker" samples: truth plus noise, with random dropout of the observed flag. With the real tracker its gain shrank: −22% with the simulated tracker against −8% with TAPNext++ (HANDOFF §5).

The reason: TAPNext++ reports 15–34% of hidden points as "visible", and re-identifies only 30–60% of reappearing points correctly (Step 2 tracker study, reported).

**A1 design** (fixed before training; `studies/acc_plan.py` `sample_replay`, `a1_batch`, `train_a1`):
- **Half of each batch comes from real tracker runs.** For training garments with TAPNext++ replays (`studies/results/step2/tapnextpp__<video>__pattern__{start,mid}_obs.npz`):
  - **inputs** are the tracker's claims: the observation is the tracker's 3-D point wherever it claims visible; last-seen and age are computed from its claims;
  - **targets** are the truth;
  - the **loss weight** uses true visibility.

  So false "visible" claims on hidden points are corrected rather than learned.
- **The other half are standard samples from all training garments:**
  - random t0 in [0, L/2);
  - noise σ ~ U(0.05, 0.2) sp;
  - dropout of the observed flag, rate ~ U(0, 0.15).
- **Requirement:** at least 250 training garments with replays (assert in `train_a1`). Shipped A1: the replay subset `train_a1_subset` of 300 garments. Official A1off: 520 of 781 official-train videos.

---

## 4. Data and experimental setup

### 4.1 Dataset
- **VR-Folding**, T-shirt folding category (garments from CLOTH3D). Human folding recorded in VR with gloves; mesh sequences at stored frames.
- **Converted** by `experiments/vrf_convert.py` to:
  - 225 FPS particles;
  - camera-frame positions in spacing units;
  - top-down mesh z-buffer visibility plus vertical hand cylinders (radius 1.2 sp);
  - grasp positions = the true gripped mesh vertex, per hand;
  - geodesic distances.
- **Raw videos:** `data_dl/vrfolding/{videos,videos_extra,videos_more}/*.npz`.
- **Licence:** the dataset is MIT on Hugging Face, but its garments come from CLOTH3D, which is non-commercial. The models are therefore research-only (SDK README).

### 4.2 Splits (all by garment instance)

| Split | Videos / garments | Role | File |
|---|---|---|---|
| `train_tshirt_big_nodev` | 672 / 670 | trains the shipped motion model | `experiments/vr/*.npz` (git-ignored) |
| `train_nodev_v2` | 602 / 600 | trains shipped A1 / R0 (= the 672 minus test_fold2) | same |
| `train_a1_subset` | 300 | real-tracker replays for A1 | same |
| `val` | 20 | model selection (simulated tracker) | same |
| `dev` | 70 | tuning and screening | same |
| `test_fold2` | 70 | one opening per finalist (⚠ motion model trained on it) | same |
| `test_all` | 208 | reserved; **clean** final re-test (unseen by every model) | same |
| **Official** (GarmentTracking split, reproduced exactly: 989 instances / 66,830 samples, train / val / test 793 / 98 / 98) | `official_train` 781 / 779; `official_val20` 20; `official_test` **95 / 95** (3 garments never downloaded) | head-to-head | `experiments/vrf_official_split.py`, `experiments/vrf_official_data.py`, `experiments/vr/official_*_garments.txt` |

**Leakage checks:**
- **0 official-test garments in `official_train` or `official_val20`** (`official_audit.json` `checks.leak`, verified).
- Every split builder asserts that its splits are disjoint (`make_dev_split.py`, `make_test2_split.py`, `vrf_official_data.py`).

### 4.3 Is the winning result on unseen data?
- **Official split:** yes for every learned weight: `pfvr_official.pt` and `acc_A1off.pt` were trained from scratch on official-train only and selected on `official_val20`.
- **But 39 of the 95 official-test garments had been touched by our earlier tuning or selection sets:**

  | Set | Garments |
  |---|---|
  | dev | 10 |
  | val | 3 |
  | test_all | 21 |
  | test_fold2 | 5 |

  Recomputing on the 56 untouched garments gives 2.129 vs 2.120 cm (A1off start) and 2.211 vs 2.248 cm (mid). No measurable effect (`official_audit.json` `checks.per_video_means`).
- **test_all:** clean for all models (`77af9aa`).

### 4.4 Protocols and metrics
- **Protocols** (`perception/data/vr.build`):
  - **start:** t0 = 0;
  - **mid:** t0 = int(0.4 L). This restarts from ground truth at 40% of the clip, so **mid is not comparable with published methods.**
  - In both, the tracked particles are those truly visible at t0.
- **Internal metrics** (`perception/metrics.Recorder`):
  - **err_hidden:** per garment, the mean over frames of the mean hidden-particle error (sp). Rules use the **median across garments**, with a paired Wilcoxon test.
  - **wrong layer:** the share of hidden particle-frames whose estimate is closer to a true particle more than 3 geodesic spacings away than to its own true position.
  - **cover95:** the share of hidden particles inside their 95% χ²₃ region.
- **Published-style metrics** (`hidden_model.tracker_run` `inspect` hook → `H.BENCH`; aggregation in `studies/official_bench.run`):
  - **per-frame mean error:** the mean over the tracked particles of ‖ensemble mean − truth‖ × spacing × 100 (cm);
  - **averaging:** mean over frames pooled across videos;
  - **A3cm / A5cm:** share of frames under 3 / 5 cm;
  - **"moving frames":** the true mean particle motion since the previous stored frame is above 0.02 sp. This removes 580 of 6,594 start frames and makes our number slightly *worse* (all frames 2.05 cm vs moving 2.21 cm, start).
- **Unit check** (independent review): spacing is stored in metres; the stored vertices are in the same metric frame as the dataset's point clouds (5.8 mm median agreement).

### 4.5 Environment

| Item | Value |
|---|---|
| OS | Windows 11 Home |
| Python | 3.12.5 |
| PyTorch | 2.15.0+cu132 |
| NumPy / SciPy | 2.5.4 / 1.18.1 |
| GPU | NVIDIA GeForce RTX 4050 Laptop (6 GB) |
| RAM | 15.3 GB |
| Other | moderngl (rendering), open3d, opencv-python; TAPNext++ from `third_party/tapnet` |

---

## 5. Training configuration

### 5.1 Hidden-state model (A1 shipped = `experiments/results/acc_A1.pt` = `perception/sdk/models/hidden_tshirt_v2.pt`; official = `experiments/results/acc_A1off.pt`)

| Parameter | Value | Source |
|---|---|---|
| Optimiser | AdamW, weight decay 1e-4 | `acc_plan.train` |
| Learning rate / schedule | 5e-4, OneCycleLR, pct_start 0.05 | same |
| Steps / batch | 30,000 / 64 (32 replay + 32 standard) | `train`, `a1_batch` |
| Gradient clipping | global norm 1.0 | same |
| Seed | torch.manual_seed(0), numpy default_rng(0) | same |
| Episode sampling | standard half: weighted by clip length; replay half: uniform over garments with replays | `a1_batch` |
| Checkpoint selection | every 4,000 steps on a fixed validation set (1,500 samples; top view; t0 ∈ {0, 0.4L}; noise 0.1; seed 7); keep the lowest `err_top` (hidden error of the most probable hypothesis) | `train`, `fixed_val` |
| Validation set | shipped: `val` (20); official: `official_val20` | `acc_plan`, `official_bench.a1` |
| Early stopping | none (best checkpoint kept) | – |
| Dropout | 0 | `make_net` |
| Best validation | shipped A1 0.684 sp (R0: 0.612; ⚠ simulated-tracker validation, where A1 is expected to be worse); A1off **0.588 sp** at step 30,000, wrong layer 14.1% | `acc_plan.json` `train`; `official_bench_train.json` (verified) |
| Training time | A1off: 22 min on the RTX 4050 | `studies/official_bench_log.txt` |
| A1off validation curve (err_top sp / wrong layer) | 4k 0.814 / 20.8% · 8k 0.704 / 16.9% · 12k 0.664 / 16.8% · 16k 0.640 / 15.5% · 20k 0.614 / 14.7% · 24k 0.597 / 14.5% · 28k 0.589 / 14.1% · 30k 0.588 / 14.1% | `official_bench_train.json` (verified) |

### 5.2 Motion model (shipped `experiments/results/pfvr_p5_train_tshirt_nodev.pt` = SDK `tshirt_v1.pt`; official `experiments/results/pfvr_official.pt`)

| Parameter | Value | Source |
|---|---|---|
| Architecture | PFS, d 128, 4 heads, 3 layers, use_vel True | `step0_retrain_nodev.py`, `official_bench.motion` |
| Optimiser | AdamW, lr 1e-3, weight decay 1e-4, OneCycleLR pct_start 0.1 | `studies/phase5_dynamics.train` |
| Epochs / batch | 20 / 64 | same |
| Rollout length / input noise | k = 5 / 0.05 sp (Gaussian, on both previous and current input) | same |
| Loss | MSE summed over xyz, mean over particles, steps and batch | same |
| Gradient clipping | 1.0 | same |
| Checkpoint selection | best mean 5-step rollout error on validation windows (stride 2); shipped: `val`, official: `official_val20` | same |
| Training windows | stride 1; official: 48,402 windows from 781 videos | `official_bench_log.txt` |
| Seed | torch.manual_seed(0) | `phase5_dynamics.train` |
| Training time | official: 42 min (about 126 s per epoch); shipped: 43.8 min | log; `step0_retrain_nodev.json` |
| Official validation | 0.2574 sp (5-step mean) at epoch 19 | `official_bench_log.txt` (verified) |

### 5.3 Filter and plug-in settings: see §2.5 and §2.7. Seeds at test time:
- `torch.manual_seed(1000 + e)` per episode;
- config seed 1 with common random numbers;
- plug-in sampler `default_rng(t0 + Q)`.

---

## 6. Experimental history (what led here)

| Stage | Change | Hypothesis | Result | Status | Source |
|---|---|---|---|---|---|
| Phase 2–5 (26 Nov–3 Dec) | EnKF + ParticleFormer + PBD hybrid; free-space, hetero noise, reach guard; real tracker + sceptical gate | Physics and learned motion help hidden parts; the real tracker needs scepticism | Became the base pipeline | adopted | `docs/history/*`, commits to `fcb5fe7` |
| v1 hidden-state model (6–7 Dec) | 4-hypothesis transformer, clean samples, pull mode | Learned prior over hidden layers | Median win on test_all; heavy tail (mean worse) | superseded | `c428826` |
| Resample plug-in (7 Dec) | Keep member deviations | Pull collapses uncertainty | cover95 preserved | adopted | `hidden_state.py` docstring |
| Tail-fix gates (8 Dec) | min_obs 10, gap 1.0 | Blow-ups come from unanchored frames | Tail removed (0 garments >50% worse) | adopted | `tail_fix.json` |
| **A1 = v2 (8 Dec)** | Train on real-tracker claims | Model must see the tracker's real errors | **WIN** on test_fold2 | **adopted** | `090657f` |
| A2 (8 Dec) | Model vetoes reappearance claims | Wrong re-identification drives wrong layer | stopped on dev | rejected | `9e32102` |
| C1 / C4 (8–9 Dec) | Ambiguity score; recalibration | Hypothesis spread flags bad points | AUROC 0.82 / 0.83 as information; no change to estimates | info only | `6245a3f` |
| Motion ceiling (9 Dec) | Perfect motion model | Headroom check | −36% possible (P0) | information | `60d07fb` |
| Better motion (9 Dec) | LAP6V local model; non-crossing; low-dimensional corrector; ensemble | Recover the ceiling | +24% / +38% worse; +3.5% / +12.7% worse; R² 0.12 / 0.07; −1.6% / −3.3% (fails the bar) | all rejected; round closed as an information bottleneck | `06ad318`, `77af9aa` |
| Clean re-test (9 Dec) | v2 + gates on test_all | Confirm without the test_fold2 leak | WIN, larger effect | confirmed | `77af9aa` |
| Official split (9 Dec) | Retrain on official train; their metric | Head-to-head | 2.21 / 2.36 cm | reported; audited §7 | `74d117e` |
| Settle mode (9 Dec) | Damp hidden motion after release | 70% of bad frames drift after release | +0.4 A5 points (bar +1) | rejected | `1bdc873` |
| Plain-camera depth (9–10 Dec) | Depth Anything V2 Small + self-anchoring + shrink 0.5 | Run without a depth camera | test_all 3.26 → 3.13 cm (start), 3.81 → 3.67 cm (mid), p < 1e-8; still far from 2.2 | adopted for the plain-camera mode only | `eaa8583`, `studies/mono_fixes.py` (uncommitted) |

---

## 7. Evidence against the industry best (critical)

### 7.1 Published reference numbers
VR-Folding Shirt folding, official split. Source: `research_notes/deep_vrfolding_sota.md` §1, 4, 5, which records the papers' tables.

| Method | Input | Init / template | A3cm | A5cm | Dcorr |
|---|---|---|---|---|---|
| GarmentTracking (CVPR 2023, arXiv 2303.13913), GT init | 4-view coloured point cloud | GT first frame + GT canonical mesh | 29.8% | 85.8% | 3.88 cm |
| GarmentTracking, perturbed init | same | perturbed | 29.0% | 85.9% | 3.88 cm |
| Guided Deformation Prior (EPFL, arXiv 2405.10934) | 4-view coloured point cloud, per frame | **no template, no init** | **84.7%** | **97.9%** | **2.36 cm** |

These are reported by their authors. **We did not reproduce either published method.**

### 7.2 Our official-split numbers
Verified from `studies/results/official_bench.json` (commit `74d117e`). Moving frames.

| Run | Frames | Mean | Hidden pts | A3cm | A5cm | Wrong layer |
|---|---|---|---|---|---|---|
| no hidden-state model, start | 6,014 | 2.55 cm | 3.02 cm | 68.7% | 90.2% | 37.5% |
| **v2 + gates, start** | 6,014 | **2.21 cm** | 2.53 cm | **76.0%** | **92.7%** | 29.6% |
| no model, mid | 3,932 | 2.57 cm | 2.94 cm | 67.6% | 89.6% | 38.7% |
| v2 + gates, mid | 3,932 | 2.36 cm | 2.65 cm | 72.2% | 91.6% | 33.3% |

**Effect of the model** (per-video mean error, paired Wilcoxon):
- start: **−12.8%, p = 5.1e-15**;
- mid: **−9.5%, p = 9.2e-13**.

**Reproducibility:** an independent re-run gave 2.212 / 2.356 cm, against 2.211 / 2.355 (`official_badframes_log.txt`).

### 7.3 Comparability, item by item
Audit: `reports/AUDIT official benchmark 2026-12-10.md`; code `studies/official_audit.py`; results `studies/results/official_audit.json`. An independent agent reviewed the code.

| Question | Finding |
|---|---|
| Same dataset and split? | Yes: official split reproduced exactly; 95 / 98 test garments |
| Same metric? | Same definition (per-frame mean, A3 / A5, static frames removed); different point sets (below) |
| Hand information | **Ours uses ground-truth grasp positions every frame; the papers use none.** This is the decisive difference (§7.4) |
| Points scored | Ours: particles visible at t0 (49% start / 34% mid). Theirs: ~6,000 points over the whole surface, including never-seen parts |
| Initialisation | Start: GT first frame + exact template (like GarmentTracking's GT init; EPFL uses none). Mid: GT restart at 40%, **not comparable** |
| Depth / silhouette | Rendered and noise-free for everyone (fair); 1 view (ours) vs 4 (theirs) is against us |
| Tracker input | Our own non-repeating print texture and ×5 interpolated video: probably in our favour |
| Statistical significance vs published | Not testable (their per-video data unavailable) |
| Reproduced independently | Our numbers yes (re-run); theirs no |

### 7.4 Hand-information ablation (official test, official models, v2 + gates)
Verified from `official_audit.json` `ablations`.

| Hand input | Start: mean / A3 / A5 | Mid: mean / A3 / A5 |
|---|---|---|
| Ground truth (reported) | 2.21 / 76.0% / 92.7% | 2.36 / 72.2% / 91.6% |
| + 1 cm Gaussian noise | 2.27 / 75.2% / 92.2% | 2.43 / 71.2% / 90.8% |
| + 2 cm noise | 2.46 / 71.9% / 89.9% | 2.59 / 67.4% / 88.9% |
| **none** (grasp flags off) | **6.16 / 29.8% / 52.5%** | **6.46 / 33.0% / 48.9%** |

### 7.5 What can and cannot be claimed
- **Demonstrated:**
  - The hidden-state model improves the same pipeline by 10–18% median (test_all) and 9.5–12.8% mean (official), with no heavy tail.
  - In the robot setting (known grasp points), the official-split start error on the start-visible particles is 2.21 cm (2.27 cm with a 1 cm hand error).
- **Not demonstrated:**
  - A like-for-like win over EPFL 2024: whole surface, no hand input. On A3cm and A5cm EPFL leads in every one of our conditions (84.7% / 97.9% against 76.0% / 92.7%).
  - Any real-camera result: everything is rendered.
- **Inferred, unverified:** our whole-surface error would be higher than 2.21 cm, because never-seen parts are not estimated. Not measured.

---

## 8. Ablations and technical insights

| Ablation | Result | Source |
|---|---|---|
| Hidden-state model off (same pipeline) | official 2.55 vs 2.21 cm (start); test_all median −10.0% / −17.5% | `official_bench.json`, `ens_combo.json` |
| v2 vs v1 architecture, both with gates (test_fold2) | A1 vs R0 mid −2.7%, p = 3e-4; R0 + gates misses the wrong-layer bar (−8.3%) | `acc_plan.json`, `tail_fix.json` |
| Gates off (v1, test_all) | mean +1.8% / +15.9%; 18 / 33 garments >50% worse | SDK README (reported) |
| Pull vs resample | pull: cover95 0.44 → 0.08 | `hidden_state.py` docstring (reported) |
| Hand information | §7.4: 2.21 → 6.16 cm without hands | `official_audit.json` |
| Depth: perfect vs monocular (dev, start / mid) | 2.49 / 2.59 → 3.29 / 3.67 cm (self-anchored) → 3.16 / 3.49 cm (+shrink 0.5); test_all with shrink 3.13 / 3.67 cm | `mono_depth_obs.json` (verified) |
| Damping after release (8 variants, dev) | best +0.4 A5 points; freezing −5.4 points | `settle_mode.json` |
| Perfect motion model (ceiling) | −36% hidden error | `60d07fb` (reported) |

**What the ablations reveal:**
1. **Visible points are effectively solved.** In frames over 5 cm, hidden particles carry 5.8 of 6.5 cm of the error (`official_badframes.json`).
2. **About 70% of bad frames are post-release drift,** in a few garments (the worst 10 hold 55–60% of them). Damping it hurts as much as it helps: the motion is real and unobserved.
3. **The system is action-driven:** without grasp information it fails.
4. **The gains come from three sources:** the learned hidden prior (v2 data recipe), safety engineering (gates, resample), and privileged inputs (hands, ideal depth). They are not from model scale: both networks are about 0.5 M parameters.

---

## 9. Reproducibility

### 9.1 Requirements
- **Data:** VR-Folding T-shirt folding raw videos in `data_dl/vrfolding/...`, converted with `experiments/vrf_convert.py`. Fetch instructions are in the repository `README.md`.
- **Tracker:** TAPNext++ in `third_party/tapnet`, with `third_party/checkpoints/tapnextpp_ckpt.pt`.
- **Python env:** `.venv` (§4.5). Always run with `python -I`.
- **Memory:** 15 GB RAM machine. Run **one heavy job at a time**: two runs were stopped by low memory on 9 Dec.

### 9.2 Official-split head-to-head (recorded in `74d117e`)
```sh
python -I experiments/vrf_official_split.py        # writes experiments/vr/official_{train,val,test}_garments.txt; asserts 989 / 66830
python -I experiments/vrf_official_data.py         # writes official_train / official_val20 / official_test .npz
# TAPNext++ replays for test videos that lack them (31 here). official_test_missing.npz was built by an
# UNCOMMITTED scratch script: the subset of official_test without both start and mid replay files.
STEP2_SPLIT=official_test_missing STEP2_TEXTURES=pattern python -u -I studies/step2_trackers.py run tapnextpp 1000
python -u -I studies/step2_trackers.py obs
python -u -I studies/official_bench.py motion     # -> experiments/results/pfvr_official.pt   (~42 min)
python -u -I studies/official_bench.py a1         # -> experiments/results/acc_A1off.pt       (~22 min)
python -u -I studies/official_bench.py run        # -> studies/results/official_bench.json    (~20 min)
python -I studies/official_bench.py table
# or: sh studies/official_bench_chain2.sh  (motion -> a1 -> run; DEADLINE_AT=HH:MM optional)
```
**Expected:**
- `A1off_vr_start`: mean 2.211 cm, A3 76.0%, A5 92.7%;
- `none_vr_start`: 2.55 cm;
- per-video −12.8%.

### 9.3 Audit and ablations
```sh
python -I studies/official_audit.py checks         # leakage, tuning contact, coverage
python -u -I studies/official_audit.py ablate      # hand noise 1 / 2 cm, hands off (~45 min)
```

### 9.4 Shipped model (A1, internal splits)
```sh
python -I studies/make_test2_split.py              # test_fold2 + train_nodev_v2
python -I studies/acc_plan.py train A1             # needs TAPNext++ replays for >= 250 train garments (tools/a1_tracks.sh)
python -I studies/acc_plan.py verdict A1           # test_fold2, pre-set rule + tail guard
python -I studies/ens_combo.py test                # clean test_all re-test (BASE = v2 + gates; usage: dev | test | all)
```

### 9.5 Using the model (SDK)
```python
from perception.sdk import DeformableTracker
tr = DeformableTracker(V, F, K, W2C, preset="tshirt", hidden_model="tshirt")
# defaults: hidden_pull=0.25, hidden_mode="resample", hidden_min_obs=10, hidden_gap=1.0
```
Weights: `perception/sdk/models/hidden_tshirt_v2.pt` (= `acc_A1.pt`); motion `tshirt_v1.pt`. Equivalence with the research code: `tests/test_hidden_state.py`.

### 9.6 Files not yet committed at writing time
- `studies/official_audit.py`, `official_audit_log.txt`, `studies/results/official_audit.json`
- `reports/AUDIT official benchmark 2026-12-10.md`
- the plain-camera fix files (`studies/mono_fixes.py`, the `mono_self.py` changes)
- `studies/dot_real_occlusion.py`
- the scratch script that built `official_test_missing.npz`

---

## 10. Limitations and failure cases
1. **Privileged inputs:**
   - ground-truth grasp positions (6.16 cm without them);
   - ideal rendered depth (plain camera: 3.13 / 3.67 cm on test_all);
   - a perfect cloth silhouette;
   - a ground-truth start state and exact template.
2. **Partial scoring:** only particles visible at t0 are estimated and scored. The never-seen back panel is not estimated.
3. **Failure mode:** post-release drift of hidden particles in the folded end state.
   - On a bad frame 90% of tracked particles are hidden, and the wrong-layer rate is 63% (against 21% in good frames).
   - Bad frames are concentrated in a few garments.
4. **Simulation only:** VR-Folding meshes, rendered video with our own texture. **No real-camera evaluation.** The DOT real-cloth data on disk has 0% self-occlusion and cannot test hidden state (`studies/dot_real_occlusion.py`).
5. **Scope:** one category (T-shirts), one task (folding). QMAX = 225 is fixed.
6. **Licence:** trained on CLOTH3D-derived data, so research-only.
7. **Compute:** the hybrid physics referee dominated filter time (~93% before the CUDA-graph speed-up, `c24f924`). With the tracker, the live SDK runs at about 11 fps (reported in `c24f924`).
8. **Experiments still needed:**
   - a real recording with ground truth (marker-printed shirt; stereo or depth camera);
   - a hand tracker instead of ground-truth grasps;
   - whole-garment estimation and scoring;
   - the plain texture;
   - reproducing a published method on our pipeline's inputs.

---

## 11. Final technical assessment
- **Winning configuration:** shipped tracker pipeline (§2.5) + hidden-state network v2 (A1 recipe) + resample β 0.25 + gates (min_obs 10, gap 1.0 sp).
  - Shipped weights: `hidden_tshirt_v2.pt` with `pfvr_p5_train_tshirt_nodev.pt`.
  - Official-split weights: `acc_A1off.pt` with `pfvr_official.pt`.
- **Why it won:**
  1. It learns a multi-hypothesis prior over hidden layers from the **real tracker's mistakes**.
  2. It injects that prior without collapsing the ensemble's uncertainty (resample).
  3. It refuses to act when unanchored (gates).

  Each was isolated by a pre-registered test (§1.2, §8).
- **Strongest supported results:**
  - test_all (208 unseen garments): −10.0% / −17.5% median hidden error, −13% / −18.5% wrong layer, p < 1e-26.
  - official split: 2.21 cm start (mean over start-visible particles, moving frames), −12.8% vs the same pipeline without the model.
- **Against the previous best:** GarmentTracking 3.88 cm and EPFL 2024 2.36 cm are whole-garment numbers with no hand input. Our 2.21 cm is not on the same footing. The fair statement is in the audit: **in the robot setting with one ideal depth camera, mean error on the start-visible part matches the best published mean error. EPFL leads on A3 and A5, and without hand information we are not competitive.**
- **Novelty (cautious):**
  - training a hidden-state prior on a real point tracker's failure modes;
  - using it inside an ensemble filter by probability-weighted resampling that keeps member deviations, with unanchored-frame gating.

  No literature search for prior art on this exact combination was done for this document.
- **Unproven:**
  - real-world performance;
  - whole-surface accuracy;
  - performance with estimated hands;
  - other garment categories;
  - commercial usability (licence).
