# Perception SDK v0.2: how to run it

This is the full guide, from installing to running on a real camera. Every command here was checked on this machine
(Windows 11, RTX 4050 laptop) on 16 Dec 2026, except where a section says **untested**.

Contents:
1. What you need
2. Install
3. Check the machine
4. First run in 5 minutes (bundled recordings)
5. Use it from Python
6. Run on a real camera
7. Use it on a robot (grippers, ROS 2)
8. Run settings (YAML)
9. The testbench (batches, reports, comparisons)
10. Task outputs and the handoff monitor
11. Export (Rerun, Foxglove/MCAP, LeRobot)
12. Troubleshooting
13. Limits

---

## 1. What you need

| Item | Needed for | Notes |
|---|---|---|
| Python 3.11+ (tested on 3.12) | everything | |
| PyTorch with CUDA | speed | CPU works for replays, but it is slow |
| NVIDIA GPU, at least 4 GB | the live point tracker | RTX 4050 laptop: about 13–15 camera fps |
| TAPNext++ code and checkpoint | live tracking | already in `third_party/` in this repository |
| An RGB-D camera | real use | RealSense or Orbbec (code written, untested on hardware) |
| A printed ChArUco board | camera-to-table calibration | `perception calib board` makes the image |
| A template mesh of the object | every run | a `.obj` in metres, or make one from the first frame (`--flat-template`) |
| Hand or gripper positions | good hidden-part accuracy | without them the error is about 3x worse (section 13) |

## 2. Install

**Inside this repository** (development install, already done in `.venv`):

```powershell
cd D:\Perception
.venv\Scripts\activate
pip install -e ".[all]"            # re-run after pulling: refreshes the version (0.2.0) and the optional extras
```

**On another machine** (wheel):

```powershell
# 1. Install PyTorch with CUDA for your GPU from pytorch.org first. Then:
pip wheel . --no-deps -w dist                      # on the build machine
pip install dist\perception_dom-0.2.0-py3-none-any.whl
pip install "perception_dom[all]"                  # OpenCV, Rerun, MCAP, YAML
pip install pyrealsense2                           # if you use a RealSense camera
pip install pyorbbecsdk2                           # if you use an Orbbec camera
# Live point tracker (not on PyPI):
git clone https://github.com/google-deepmind/tapnet
set PERCEPTION_TAPNET_DIR=C:\path\to\tapnet
set PERCEPTION_TAPNEXT_CKPT=C:\path\to\tapnextpp_ckpt.pt
```

The models (T-shirt motion model and hidden-state models, about 2 MB each) ship inside the package.

## 3. Check the machine

```powershell
perception doctor
```

Every line should read `[OK]`, except optional camera SDKs you don't use, which read `[WARN]`. Doctor checks:
- Python, NumPy, SciPy and PyTorch;
- the GPU and its free memory;
- each model file (with a hash, so you can say exactly which weights ran);
- the TAPNext++ code and checkpoint;
- the optional packages;
- free memory. On Windows that is the commit limit; see section 12.

## 4. First run in 5 minutes (bundled recordings)

`bench/recordings/` holds 46 ready recordings:
- 10 simulated T-shirt folds with ground truth (`Tshirt_*`);
- 36 real robot folds from RGBench (`green_tshirt_fold_*`, `beige_hoodie_fold_*`, ...).

**a) Run one recording, get a report and a viewer page:**

```powershell
perception run bench\recordings\Tshirt_00074_000013 --whole-object --open
```

This writes `bench\runs\Tshirt_00074_000013\`:

| File | Contents |
|---|---|
| `report.md` / `report.json` | visibility, uncertainty, honesty check, grasps, shape change, accuracy against ground truth (simulated recordings only), task outputs |
| `estimates.npz` | per frame: positions (T,225,3) m, covariance (T,225,3,3) m², flags |
| `tasks.json` | keypoints over time, layers, coverage, predicates, grasp candidates |
| `viewer.html` | interactive page (opens with `--open`) |

**b) Watch it run live, frame by frame, in a window:**

```powershell
perception live bench\recordings\green_tshirt_fold_2025-07-28-18-21-20
```

**c) Look at the 3-D state in Rerun:**

```powershell
perception export bench\runs\Tshirt_00074_000013 --rerun run.rrd
rerun run.rrd
```

The Rerun view shows:
- the points: green = seen, orange = hidden and estimated, grey = never seen;
- the 95% uncertainty ellipsoids of hidden points;
- the deformed mesh, the grippers and the camera image.

**d) The quick-start script** (whole garment, keypoints, layers, Rerun file):

```powershell
python examples\sdk_v2_quickstart.py bench\recordings\Tshirt_00074_000013 --rrd quick.rrd
```

## 5. Use it from Python

### 5.1 The tracking loop

```python
import numpy as np
from perception.sdk import DeformableTracker

tr = DeformableTracker(
    V, F,                      # template mesh: (V,3) metres, (F,3) int. Table frame: z up, table surface at z = 0,
                               #   placed where the object lies at the FIRST frame (see 6.4 for making one)
    K=(fx, fy, cu, cv),        # colour-camera intrinsics in pixels (or a 3x3 matrix)
    W2C=W2C,                   # (4,4) table -> camera, from `perception calib table` (section 6.2)
    whole_object=True,         # track the whole garment, including parts hidden at the start (recommended
                               #   when the template is the object's true start shape)
)

for k, (rgb, depth, grippers) in enumerate(camera):
    # rgb (H,W,3) uint8 RGB; depth (H,W) float metres aligned to rgb (0 / nan / inf = no depth)
    # grippers: one entry per hand or gripper: (xyz in metres, table frame, or None if unknown, closed: bool)
    if k % 5:                  # optional: camera at 30 fps, filter at 6 fps (the validated ratio)
        tr.advance(rgb)        #   the point tracker sees every frame, the filter only every 5th
        continue
    out = tr.step(rgb, depth, grippers)      # the first call initialises
```

### 5.2 What `step` returns

| Field | Shape | Meaning |
|---|---|---|
| `out.positions` | (225, 3) | metres, table frame. NaN = not estimated |
| `out.covariance` | (225, 3, 3) | m², calibrated, so the 95% region really holds about 95% |
| `out.observed` | (225,) bool | an observation of the point was used this frame |
| `out.flags` | (225,) str | `observed` / `predicted` (hidden, estimated) / `never_seen` / `not_estimated` |
| `out.ambiguity` | (225,) m | for hidden points, how much the learned model's hypotheses disagree. High means the point may be on another layer, so don't grasp it blind |
| `tr.mesh(out)` | (V, 3) | every template vertex (dense mesh), skinned from the 225 points |
| `tr.honesty_report()` | dict | truth-free check: the share of re-appearing points that fell inside their predicted 95% region (target 0.88, because tracker identity errors count as misses) |
| `tr.pidx` | (225,) | which template vertex each point is |

### 5.3 Main options

| Option | Default | Meaning |
|---|---|---|
| `preset` | `"tshirt"` | v2 models. `"tshirt_v1"` = the 8 Dec models. `"generic"` = more sceptical, not validated |
| `whole_object` | `False` | `True`: estimate all 225 points and start tracking hidden cloth when it appears |
| `hidden_model` | `"auto"` | learned hidden-state model (on for T-shirts). `None` turns it off |
| `silhouette` | `True` | hidden points may not sit over pixels showing no object. Pass `step(..., mask=...)` if you have a segmentation |
| `calibrate` | `True` | online uncertainty calibration |
| `session` | `"sdk"` | name that seeds the randomness; same session + same inputs = same result in deterministic mode |
| `capacity` | 3000 | maximum filter frames per tracker; create a new tracker per manipulation episode |
| `point_tracker` | TAPNext++ | any object with `start(rgb, queries_xy)` / `step(rgb)`; `ReplayPointTracker(xy, vis)` for recorded tracks |

`from perception.sdk import LEGACY_V1; DeformableTracker(..., **LEGACY_V1)` reproduces the pre-16-Dec pipeline exactly.

**Exact repeatability.** GPU runs differ by about 0.5 mm between runs. For bit-identical results:

```python
import torch; torch.use_deterministic_algorithms(True)     # and set CUBLAS_WORKSPACE_CONFIG=:4096:8
```

## 6. Run on a real camera

### 6.1 Mount and list the camera
- Mount the camera looking down at the table, about 0.6–1.0 m above it, with the whole object in view.
- RealSense D4xx/D405 or Orbbec Gemini/Femto.

```powershell
perception sources
```

This lists the connected cameras and their serial numbers.

### 6.2 Calibrate the camera to the table (once per camera position)

```powershell
perception calib board --out board.png --squares 7x5 --square-mm 30      # A4: print at 100% scale (no "fit to page")
```

Measure a printed square with a ruler. If it is not 30.0 mm, pass the measured value to `--square-mm` below. Lay the board
flat on the table where the object will lie, then run:

```powershell
perception calib table --source realsense --squares 7x5 --square-mm 30 --out calib.json
```

This prints the corner count, the reprojection RMS (aim for under 0.5 px), the depth-plane residual (aim for a few mm)
and the camera height. The table frame is the board: origin at its centre, z up. Remove the board afterwards.
Details and a first-session checklist: `docs/CAMERAS_AND_CALIBRATION.md`.

### 6.3 Track live

```powershell
# flat garment on the table, template made from the first frame, live 3-D view:
perception track --source realsense --calib calib.json --flat-template --rerun

# with your own template, whole garment, save the run and an MCAP file:
perception track --source realsense --calib calib.json --template shirt.obj --whole-object `
                 --seconds 30 --out bench\live\try1 --mcap try1.mcap
```

| Flag | Meaning |
|---|---|
| `--source` | `realsense[:serial]`, `orbbec[:serial]`, a recording folder, or an image folder |
| `--filter-every N` | filter on every Nth camera frame, tracker on all of them. The validated research ratio was 5 at a 30 fps render |
| `--rerun` / `--rrd F` | live viewer / save a Rerun file |
| `--mcap F` | Foxglove file |
| `--out DIR` | `estimates.npz` + `summary.json` |
| `--monitor m.json` | print handoff alerts (section 10) |
| `--config run.yaml` | settings file (section 8) |

Speed on the RTX 4050 laptop: about 13–15 camera fps, with the filter at about 3 Hz at a 5:1 ratio. It is not real time
at 30 fps; the point tracker (about 60 ms per frame) is the bottleneck.

### 6.4 Record first, track later (recommended for evaluation)

```powershell
perception record --source realsense --calib calib.json --seconds 20 --out bench\recordings\my_fold_01 --flat-template
perception check  bench\recordings\my_fold_01
perception run    bench\recordings\my_fold_01 --whole-object --open
```

A recording can be re-run with any setting later, so you capture once and compare many times. The format is in
`docs/RECORDING_FORMAT.md`; to bring your own data, write that folder layout.

**Template options:**
- `--flat-template` builds a planar mesh from the object mask in the first frame. It is right for a garment lying flat.
- `--template F.obj` uses your mesh: metres, table frame, in the object's start pose.
- In Python, `perception.io.template.register_template(V, F, mask, K, W2C)` places a given flat mesh onto the
  observed mask (rotation, shift and scale) and returns an IoU confidence. Check that IoU is above about 0.9 before trusting a run.

**Hands.** A camera recording has no hand positions unless you add them. Without hands, hidden-part estimates drift
much more (section 13).

## 7. Use it on a robot

**Python:** pass the gripper TCP positions every frame, in the TABLE frame, with the open/closed state:

```python
T_table_base = ...   # 4x4: robot base -> table frame (fixed; measure once, e.g. touch the board corners with the TCP)
tcp_table = (T_table_base @ np.r_[tcp_base_xyz, 1])[:3]
out = tr.step(rgb, depth, [(tcp_table, gripper_closed), (None, False)])
```

**ROS 2 node** (Jazzy; written but **untested on a live ROS graph**). Full parameter table: `docs/EXPORT_AND_ROS2.md`.

```bash
ros2 launch perception/ros2/launch/perception.launch.py template_obj:=/path/shirt.obj calib_json:=/path/calib.json
# or
python -m perception.ros2.perception_node --ros-args -p template_obj:=/path/shirt.obj \
    -p gripper_frames:="['tool0']" -p gripper_state_topics:="['/gripper/closed']" \
    -r ~/color:=/camera/color/image_raw -r ~/depth:=/camera/aligned_depth_to_color/image_raw \
    -r ~/camera_info:=/camera/color/camera_info
```

- **Inputs:** colour, aligned depth and CameraInfo; table→camera from TF (`table_frame`, `camera_frame`) or `calib_json`; gripper
  positions from TF frames; closed state from Bool or JointState topics.
- **Outputs:**
  - `~/state`: PointCloud2 with fields x y z sigma_m, the covariance terms, ambiguity, vertex_id and flag;
  - `~/markers`: mesh plus uncertainty spheres;
  - `~/status`: JSON.

## 8. Run settings (YAML)

```yaml
# run.yaml
preset: tshirt
whole_object: true
hidden_model: auto        # auto | none | path/to/weights.pt
silhouette: true
calibrate: true
tracker_every: 5          # filter every 5th camera frame
```

```powershell
perception track --source realsense --calib calib.json --flat-template --config run.yaml
```

The resolved settings are saved into `summary.json` with each run.

## 9. The testbench (batches, reports, comparisons)

```powershell
perception check   bench\recordings\REC1 bench\recordings\REC2   # validate recordings
perception batch   bench\recordings --out bench\runs_v2      # every recording, resumable, index.html + summary.csv
perception compare bench\runs\NAME bench\runs_v2\NAME        # two runs side by side
perception run     REC --recorded-tracks                     # use the recording's stored tracks (no GPU tracker)
perception convert rgbench --all                             # (research repo only) rebuild the bundled recordings
```

Read `docs/TESTBENCH.md` for every score in the report.

## 10. Task outputs and the handoff monitor

```powershell
perception tasks bench\runs\Tshirt_00074_000013                       # writes tasks.json (runs do this automatically)
perception monitor calibrate bench\runs\good1 bench\runs\good2 ... --out monitor.json --alpha 0.05
perception track --source realsense --calib calib.json --flat-template --monitor monitor.json
```

In Python:

```python
from perception.tasks import tshirt_keypoints, KeypointTracker, TemplateDeformer, layer_map, layer_stats, \
    tshirt_predicates, grasp_candidates, UncertaintyMonitor
kt  = KeypointTracker(tr.pidx, tr.V, tshirt_keypoints(tr.V, tr.F), F=tr.F)
kps = kt.step(out)       # collar, shoulders, sleeve ends, armpits, hem corners: position, covariance, sigma_cm, visible
Vd  = TemplateDeformer(tr.V, tr.F, tr.pidx)(out.positions)
lm  = layer_map(Vd, tr.F, tr.V); print(layer_stats(lm))      # how many fabric layers per 1 cm cell
cands = grasp_candidates(out, Vd, tr.F, tr.pidx, tr.V, keypoints=kps)   # ranked: visible, top layer, low sigma
mon = UncertaintyMonitor.load("monitor.json"); alert = mon.update(out)  # None, or an Alert: regrasp / hand off
```

- **Monitor calibration:** calibrate it on runs that went well, from the **same setup** (camera, garment type). The
  false-alarm rate then matches alpha.
- **How many runs:** alpha 0.05 needs at least 19 good runs, and alpha 0.1 needs 9. With fewer, the threshold is
  infinite and the monitor never alarms (the command warns you).
- **Measured accuracy** of every task output (keypoints 1.8 cm median, 5.0 cm when hidden): `docs/TASK_OUTPUTS.md`.

## 11. Export

```powershell
perception export bench\runs\NAME --rerun run.rrd          # Rerun (view: rerun run.rrd)
perception export bench\runs\NAME --mcap run.mcap          # Foxglove Studio: open the file
perception export bench\runs\NAME --npz features.npz       # fixed-size float32 features (LeRobot-style)
```

- **Live logging from Python:** `perception.export.rerun_log.RerunLogger` and `perception.export.mcap_export.McapStateWriter`
  (see `perception/sdk/livecli.py` for a complete loop).
- **Formats and the LeRobot writer** (untested; lerobot is not installed here): `docs/EXPORT_AND_ROS2.md`.

## 12. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `CUDA out of memory`, `paging file is too small`, `Unable to allocate ... MiB` with GPU memory free | Windows commit limit. Close other heavy programs (databases, other GPU jobs); `perception doctor` shows the free commit. Run one heavy job at a time |
| `TAPNext++ checkpoint not found` | set `PERCEPTION_TAPNEXT_CKPT`, or use `--recorded-tracks` / `ReplayPointTracker` |
| `only N template particles visible at the first frame` | template not where the object is: check `W2C` (re-calibrate) and the template placement (`perception check` on a recording warns about this) |
| Estimates drift badly while the object is moved | no hand/gripper positions given, or the gripper position is in the wrong frame (it must be the table frame) |
| Results differ by ~0.5 mm between identical runs | GPU non-determinism; see 5.3 for deterministic mode |
| Honesty check far below 0.88 | uncertainty too small for this setup: likely a different object type than the preset, or a bad calibration |
| `perception: command not found` | activate the venv, or use `python -m perception.testbench.cli ...` |

## 13. Limits

These are measured, not guessed.

- **Validated object:** T-shirts, folded by hand or robot, seen by a top-down camera. Other objects need their own trained
  models; `generic` is not validated.
- **Accuracy:** VR-Folding official test, realistic setting:
  - **2.32 cm** whole garment; 2.18 cm on the points visible at the start;
  - A3 77% / A5 94.6% (the best published method, EPFL 2024: 2.36 cm / 84.7% / 97.9%);
  - the live SDK matches the research pipeline on validation (2.01 vs 2.06 cm).
  - All of these use **perfect depth**; real camera depth noise is not measured yet.
- **Hands:** without hand or gripper input the official error is 6.16 cm instead of 2.35 cm. There is no vision hand
  tracker for real cameras yet (the research one only works on rendered video).
- **Speed:** about 13–15 camera fps on an RTX 4050 laptop; not real time at 30 fps.
- **Cameras and ROS 2:** the RealSense, Orbbec and ROS 2 code paths have not run on hardware or a live ROS graph.
- **Licence:** the shipped weights were trained on VR-Folding (CLOTH3D garments) and are **research-only** until the
  licence is cleared.
