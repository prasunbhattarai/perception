# Cameras and calibration: running the SDK on a real RGB-D rig

This page covers getting from a camera on a stand to a recording the SDK can run on: mount, print a board,
calibrate the camera to the table, record, run. Code: `perception/io/` (sources, calib, record, template).
Recording format: [RECORDING_FORMAT.md](RECORDING_FORMAT.md).

> **Untested on hardware.** The RealSense and Orbbec backends are written against the public SDK APIs
> (pyrealsense2 2.5x, pyorbbecsdk v2) but have not been run on a real camera yet. Calibration, recording,
> image-folder input and template building are tested on synthetic images (`python -m tests.test_io`).
> The first session with a camera should follow the checks in step 4 below.

## 1. Hardware and mounting

| | Intel RealSense D435 / D455 / D415 | Orbbec Femto Bolt / Gemini 2 / 330 |
|---|---|---|
| install | `pip install pyrealsense2` | `pip install pyorbbecsdk2` (imported as `pyorbbecsdk`) |
| source spec | `realsense` or `realsense:<serial>` | `orbbec` or `orbbec:<serial>` |
| default mode | 640x480 colour + depth, 30 fps | 1280x720 colour, default depth, 30 fps |

* Mount the camera **0.5 to 0.9 m above the table**, looking down at 30 to 60 degrees from vertical. Straight down
  works too. Closer gives less depth noise, but the whole garment has to stay in view through the manipulation,
  including a lifted garment hanging from a gripper.
* The mount must be **rigid**. If the camera or table moves after calibration, every result is wrong by that much.
  Calibrate again after any bump.
* Use a matte table surface with even lighting. Avoid black or shiny tabletops, because stereo depth gives no data on them.
* `perception sources` lists the connected cameras and their serial numbers.

## 2. Print the calibration board

```
perception calib board --out board.png --squares 7x5 --square-mm 30
```

* The PNG stores its DPI. Print it at **100 % / "actual size"**, not "fit to page". A 7x5 board with 30 mm squares fits
  on A4 or Letter. Larger boards (for example 10x7 with 40 mm squares, which is more accurate at 0.8 m or more) need A3.
* Glue the print flat onto stiff card or foam board. A wavy board costs millimetres.
* **Measure a square with a ruler** and pass the measured size to `--square-mm`. A 2 % printer scale error becomes a
  2 % error in the camera distance.
* Defaults: ArUco dictionary `DICT_5X5_100`, marker = 0.73 x square (22 mm for 30 mm squares). Use the same
  `--squares/--square-mm/--marker-mm/--dict` for printing and for calibrating.

## 3. Calibrate the camera to the table

Lay the board **flat on the table** where the garment will be, fully in view, then run:

```
perception calib table --source realsense --out calib.json --squares 7x5 --square-mm 30 --marker-mm 22
```

What it does:

1. It grabs 15 frames (`--frames`). The ChArUco corners are found with the OpenCV ≥ 4.7 API (`CharucoDetector.detectBoard`,
   `board.matchImagePoints`), and `solvePnP` (IPPE, then LM refinement) gives the board pose.
2. The **table frame** is the board plane: metres, z up toward the camera, table surface at z = 0. The origin is the board
   centre, or the top-left inner corner with `--origin corner`. x runs along the printed rows and y toward the printed top edge.
3. **Depth refinement**: a robust plane is fitted to the median depth inside the board. The pose is then tilted and shifted
   so that z = 0 is the plane the depth camera measures, keeping the PnP yaw and position. The SDK compares depth with
   z = 0, so the depth camera's own plane is the one that has to be right. `--no-depth-refine` keeps the pure PnP pose.
   The PnP pose is stored as `W2C_pnp` either way.
4. `calib.json` stores K, W2C (table -> camera), the board spec, residuals and the date (`perception-calibration/1`).

Read the printed report:

| field | good | if not |
|---|---|---|
| corners | ≥ 70 % of all | board too far or too oblique, glare, blur |
| reprojection RMS | < 0.5 px (warning > 1 px) | motion blur, board not flat, wrong intrinsics |
| depth plane residual | < 2 mm at 0.6 m | noisy depth; move closer, or use more frames |
| angle board vs depth plane | < 1 degree (warning > 2) | depth not aligned to colour, wrong K |
| offset board vs depth plane | < 5 mm (warning > 10) | wrong `--square-mm`, wrong depth scale, colour/depth misalignment |
| PnP spread over frames | < 1 mm | unstable detection; improve lighting |

**Then remove the board.** The table surface is now z = 0.

## 4. First session on real hardware: checks (not yet done)

These have never been run on a real camera. Do them once per camera model:

* `perception record --source realsense --calib calib.json --frames 30 --out bench/recordings/empty --flat-template` with a
  flat sheet of paper on the table. Then `perception check bench/recordings/empty`. Depth must be in **metres**, and the
  check warns if the median is above 10. The template area should match the paper within about 5 %.
* Hold a ruler-known object (a box) on the table. Its top should come out at the right height in the recorded depth
  (`template.depth_to_table`).
* Orbbec: confirm that `get_depth_scale()` gives millimetres per unit (the code multiplies by it and divides by 1000), and
  that the aligned depth frame has the colour resolution.
* RealSense: if the colour stream at 640x480 is not offered at your fps, pass `--width/--height/--fps`. Calibrate and record
  at the **same resolution**, because K depends on it. `record` warns when the source K differs from the calibration K.

## 5. Record

```
perception record --source realsense --calib calib.json --seconds 20 --out bench/recordings/fold01 --object tshirt --flat-template
perception record --source realsense --calib calib.json --seconds 20 --out bench/recordings/fold01 --template tshirt_placed.obj
```

* The garment must be in view, lying still, in the **first frame**. The SDK starts from the template placed there.
* `--flat-template` (garment lying flat): it finds the object from depth (pixels at least 3 mm above z = 0, largest blob),
  triangulates its silhouette on the table plane (≥ 600 vertices, about 1 cm spacing), and writes it as `template.obj`.
  The mesh has the garment's outline but no garment structure. For a known garment mesh, use
  `perception.io.register_template(V, F, mask, K, W2C)`. It finds the 2-D rotation, shift and scale that best match the
  mask (IoU is returned as the confidence; above 0.85 is good), and the result can be saved as the `--template` obj.
* **Grippers.** The CLI records no gripper positions (NaN / not closed). From Python, pass
  `grippers_fn(frame) -> [(xyz_table_m or None, closed), ...]` to `perception.io.record(...)`. Robot gripper positions must
  be expressed in the table frame, so you need a robot-base -> table transform (hand-eye or touch-the-board-corners).
  Without gripper input the SDK has no idea what is lifted, and estimates stay near the start.
* Memory: frames are kept in RAM until the end. That is about 1.2 MB per 640x480 frame, so 20 s at 30 fps is about
  0.7 GB. Use `--every N` to keep every N-th frame.

## 6. Run

```
perception check bench/recordings/fold01
perception run bench/recordings/fold01 --open
```

Or live in Python (frames straight from the camera into the tracker):

```python
from perception.io import open_source, load_calibration
from perception.sdk import DeformableTracker
cal = load_calibration("calib.json")
with open_source("realsense") as src:
    tr = DeformableTracker(V, F, K=cal["K"], W2C=cal["W2C"], ...)
    for f in src:
        out = tr.step(f.rgb, f.depth, grippers=robot.grippers())
```

## Depth noise notes

* **Stereo IR (RealSense D4xx, Orbbec Gemini).** The RMS error grows with distance squared, roughly 1 to 2 mm at 0.5 m and
  4 to 8 mm at 1 m for a D435. The D415 and D455 are better at range. Cloth edges and folds produce "flying pixels" between
  the garment and the table. The SDK's benchmarks assumed perfect depth, so expect real numbers to be worse.
* **Time-of-flight (Femto Bolt / Azure Kinect class).** Lower noise (about 1 mm) on matte cloth, but multipath errors
  in concave folds, and invalid pixels on black or shiny fabric.
* The on-camera spatial, temporal and hole-filling filters are **off**. They smear the garment edges into the table.
  Turn them on only after comparing with and without.
* Thin cloth lying flat is 1 to 3 mm high, which is at the depth noise level. `object_mask_from_depth(min_height=3 mm)`
  can miss a flat dark garment. Then pass a mask from colour segmentation instead (`mask_fn=` in `record`, or `mask=` in
  `flat_template_from_mask`).
* Depth is aligned to colour (`rs.align` / `AlignFilter`). Pixels hidden from the depth camera but seen by the colour
  camera get 0 (no data), which is expected and handled.

## Python API summary

| module | main calls |
|---|---|
| `perception.io.sources` | `Frame`, `FrameSource`, `RecordingSource(path, realtime)`, `FolderSource(path)`, `RealSenseSource(serial, width, height, fps)`, `OrbbecSource(...)`, `open_source(spec)`, `list_cameras()`, `write_folder(path, frames, K)` |
| `perception.io.calib` | `BoardSpec`, `generate_board_image(path, spec)`, `calibrate_table(rgb, K, spec, depth)`, `calibrate_from_source(src, spec)`, `save_calibration`, `load_calibration`, `summary` |
| `perception.io.record` | `record(source, out_path, seconds/frames, object_type, template_obj / template / flat_template, grippers_fn, calib)` |
| `perception.io.template` | `object_mask_from_depth`, `flat_template_from_mask`, `register_template`, `render_mask`, `depth_to_table`, `pixels_to_plane` |

Image-folder input (`FolderSource`): `rgb/` (or `color/`) PNG/JPG, plus `depth/` `.npy` in metres or 16-bit PNG in mm,
plus `intrinsics.json` `{"K": [fx, fy, cu, cv], "depth_scale": 0.001, "fps": 30, "W2C": optional}`. Files are paired in
sorted-name order.
