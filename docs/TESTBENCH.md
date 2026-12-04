# Perception testbench: testing cloth-manipulation runs

**What it is.** Recordings of a garment being handled, by a robot or by people, go in. For each run you get:

- the garment's 3-D state at every frame, **including parts hidden under folds**;
- how sure that estimate is;
- scores for the run;
- a readable report;
- an interactive viewer page.

The engine underneath is the Perception SDK (`perception.sdk.DeformableTracker`).

**Status (4 Dec 2026): version 0.1, research grade.**
- **Validated:** T-shirts only.
- **Simulated accuracy:** hidden-part error about 2.5 cm.
- **Real accuracy:** hidden parts on real cloth have no ground truth anywhere, so it can't be measured.
- **Other garments** run with the `generic` preset and are labelled experimental in every report.

## Install

From a checkout of this repository:

```
pip install -e .[viewer]
```

Install the CUDA build of PyTorch first. The live point tracker needs TAPNext++; see `perception/sdk/README.md`.
Installing adds the `perception` command; `python -m perception` does the same.

## Commands

| command | what it does |
|---|---|
| `perception check <recording>...` | validates recording folders: shapes, units, camera, template placement |
| `perception run <recording>... [--open]` | runs the SDK and writes `bench/runs/<name>/`: report, viewer, estimates |
| `perception batch <folder> [--open]` | every recording in a folder, resumable (skips finished runs), plus `summary.md`, `summary.csv`, `index.html` |
| `perception compare <run_a> <run_b>` | two runs side by side |
| `perception live <recording> [--save]` | **live mode**: frames go through the engine one at a time at camera speed, with a window that updates every frame |
| `perception convert rgbench --all` | the 36 RGBench real robot folds → recordings (this repository only) |
| `perception convert vrfolding --dev 10` | simulated VR-Folding folds with ground truth → recordings (held-out garments) |

Options for `run` and `batch`:

| option | effect |
|---|---|
| `--out DIR` | output folder (default `bench/runs`) |
| `--preset tshirt\|generic` | default: from `object_type` |
| `--recorded-tracks` | replay `tracks.npz` instead of the live tracker |
| `--whole-object` | estimate never-seen points too; only for flat starts, see the SDK README |
| `--no-viewer` | skip the viewer page |

## Live mode

`perception live bench/recordings/green_tshirt_fold_2025-07-28-18-21-20` opens a window and plays the recording as if it
were a camera: each frame reaches the engine only when its time comes, and the engine never sees ahead.

**The window:**
- **Left:** the camera image. Green dots are points seen now, red dots are hidden points (estimated), circles show the 1-sd uncertainty, blue dots are the grippers (filled = closed).
- **Right:** a top-down view of the whole estimate. Grey crosses are the ground truth, on simulated recordings only.
- **Status bar:**
  - engine time per frame and whether it keeps up with the camera ("REAL TIME OK" or "BEHIND by x s");
  - seen / hidden counts and the hidden points' uncertainty;
  - the honesty check so far;
  - hidden error against the truth, on simulated recordings;
  - a grasp alert whenever a gripper closes: on visible cloth, on hidden cloth, or "RISKY".

Keys: space pause, h hidden only, u uncertainty circles, t ground truth, q / Esc quit.

| option | effect |
|---|---|
| `--speed 2` | play at twice the camera speed |
| `--fast` | as fast as the engine can go |
| `--drop-late` | behave like a real camera: when a newer frame has already arrived, skip the stale one (the report then covers the processed frames and gives `frames_dropped`; needs the live tracker) |
| `--save` | also write the usual report |
| `--video out.mp4` | record the window |
| `--headless` | no window |

On this laptop the engine takes about 88 ms per frame (about 11 fps). The recordings arrive at 4–8 fps, so it keeps up in real time with room to spare. Without `--drop-late`, a slower engine still processes every frame, just later and later; a real 30 fps camera would deliver frames the engine has no time for, so use `--drop-late` (or `--speed`) to see that case.

**Live camera:** not built yet. It needs an RGB-D camera to build and test. It plugs in as a frame source in
`perception/testbench/live.py` (`CameraSource`), and also needs calibration, the garment's starting mesh and the gripper positions (see `RECORDING_FORMAT.md`).

## What a run reports

`bench/runs/<name>/report.md` (also as `report.json`) contains:

| section | measures | needs ground truth? |
|---|---|---|
| What was seen | share of the garment tracked from the start, ever seen, hidden per frame | no |
| How sure | 1-sd radius of hidden points per frame (median, 90th percentile), frames where hidden cloth is uncertain (> 3 cm) | no |
| Honesty check | share of re-appearing points that fell inside their 95% region; should be ≈ 0.95 | no |
| Grasps | every gripper closing: was the grasped point hidden just before, how uncertain, **risky** (hidden and > 3 cm) | no |
| Shape change | top-down footprint, height and extent at the start and end, footprint ratio | no |
| Accuracy | error of all, hidden and visible points; share of frames < 3 / 5 cm; uncertainty coverage against the truth; shape measures on the truth | yes (simulated recordings) |

`estimates.npz` holds the raw per-frame output:
- `positions` (T, 225, 3), in metres;
- `covariance` (T, 225, 3, 3);
- `flags`: 0 = observed, 1 = predicted (hidden), 2 = never seen, 3 = not estimated;
- `vertex_ids`: the template vertices that were sampled.

## Known limits (read before trusting a number)

- **Garments:** T-shirts only are validated. The motion model does not transfer to other real garments.
- **Uncertainty on simulated folds:** the honesty check reads about 0.95 on real T-shirt folds, but against ground truth on simulated folds, hidden points fall inside their 95% regions less often (first batch below). The uncertainty is somewhat too narrow on simulated cloth.
- **Grasp risk:** the "risky grasp" rule uses the estimate's own uncertainty, so an overconfident estimate is not flagged. The first simulated run had a hidden grasp target 8 cm off while reporting a 0.7 cm 1-sd radius.
- **Shape change:** these are geometric measures, not a fold-quality score. A rubric score needs calibrating against human ratings first.
- **Never-seen points:** without `--whole-object`, only points visible in the first frame are estimated.
- **Speed:** about 89 ms per frame (≈ 11 fps) on an RTX 4050 laptop with the live tracker; about 32 ms with recorded tracks.

## Where things live

| path | what |
|---|---|
| `perception/sdk/` | the SDK (estimator) |
| `perception/testbench/` | recording format, converters, scores, reports, command line |
| `docs/RECORDING_FORMAT.md` | the recording format |
| `tests/test_testbench.py`, `tests/test_sdk.py` | tests (`python tests/test_testbench.py`) |
| `bench/` | your recordings and runs (not in git) |
