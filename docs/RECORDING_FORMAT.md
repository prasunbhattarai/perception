# Recording format (`perception-recording/1`)

A **recording** is one folder holding one manipulation run: camera frames, the camera's calibration, the garment's mesh and
the grippers' positions. The testbench (`perception run`) reads only this format. Converters exist for RGBench and
VR-Folding (`perception convert`). Recordings from your own setup are made by writing these files directly (example below).

```
<name>/
  recording.json      metadata
  streams.npz         the per-frame data
  template.obj        the object's mesh, placed where it lies in the first frame
  ground_truth.npz    optional: true vertex positions (simulated recordings)
  tracks.npz          optional: precomputed 2-D point tracks (fast replays)
```

## Coordinate frame

Everything 3-D is in the **table frame**: metres, z up, the table surface at z = 0. The camera pose `W2C` maps table
points to camera points: `camera = W2C @ [x, y, z, 1]`. The camera frame is the usual pinhole frame: x right, y down,
z forward. This is the one calibration you have to get right. A printed ArUco/checkerboard marker lying on the table gives it.

## `recording.json`

| key | type | meaning |
|---|---|---|
| `format` | `"perception-recording/1"` | format version |
| `name` | str | run name (used for output folders) |
| `object_type` | str | `tshirt` (validated) or anything else (runs with the experimental `generic` preset) |
| `fps` | float | frames per second of the stored frames |
| `camera.K` | `[fx, fy, cu, cv]` | pinhole intrinsics in pixels |
| `camera.W2C` | 4×4 list | table → camera transform (metres) |
| `camera.width`, `camera.height` | int | image size |
| `source`, `notes` | str | free text (where the run came from) |

## `streams.npz`

| array | shape, type | meaning |
|---|---|---|
| `rgb` | (T, H, W, 3) uint8 | colour images |
| `depth` | (T, H, W) float32 | depth in **metres** along the camera z axis; `inf`, `nan` or 0 = no measurement. Note: the converted RGBench and VR-Folding recordings have depth **only on the garment** (everything else `inf`); raw camera depth also covers the table and the robot. Tested with synthetic raw depth (table filled in at the cloth's height; `studies/raw_depth.py`): the engine's gate rejects table points (simulated hidden error +0.7%, real folds 17 off-garment observations accepted out of 128,000). Robot arms and edge "flying pixels" are not tested yet |
| `gripper_pos` | (T, G, 3) float32 | gripper positions in the table frame (`nan` when unknown / open; a gripper that is closed with an unknown position keeps its last known position) |
| `gripper_closed` | (T, G) bool | gripper holding the object |
| `mask` | (T, H, W) bool, optional | pixels showing the object (default: every pixel with depth) |

G is the number of grippers or hands (typically 2). A human hand counts as a gripper: its position while pinching cloth.

## `template.obj`

A triangle mesh of the object in metres, in the table frame, **placed where the object lies in the first frame**
(vertices and faces only; at least 225 vertices). The SDK samples 225 points on it and tracks those that the camera sees in
the first frame. Sources: a scan, a CAD or sewing-pattern mesh, or a dataset mesh registered to the first frame.

## `ground_truth.npz` (optional)

| array | shape | meaning |
|---|---|---|
| `verts` | (T, V, 3) float32 | true positions of every template vertex, table frame |
| `visible` | (T, V) bool | optional: vertex visible to the camera |
| `visible_known` | (V,) bool | optional: vertices for which `visible` is meaningful |

With it, reports add the estimation error and the coverage of the uncertainty against the truth.

## `tracks.npz` (optional)

`xy` (T, Q, 2) pixels and `vis` (T, Q) bool, for the Q points the SDK starts tracking (its own first-frame choice).
`perception run --recorded-tracks` replays them instead of running the point tracker. Only use tracks made for that
recording by this SDK; others will not line up.

## Writing a recording from your own data

```python
import numpy as np
from perception.testbench import save

save("bench/recordings/my_run_001",
     dict(name="my_run_001", object_type="tshirt", fps=10.0, source="lab RealSense D435, robot arm X",
          camera=dict(K=[fx, fy, cu, cv], W2C=W2C.tolist(), width=W, height=H)),
     template_vertices, template_faces,                       # metres, table frame, first-frame pose
     dict(rgb=rgb, depth=depth_m, gripper_pos=gripper_xyz, gripper_closed=closed))
```

Then `perception check bench/recordings/my_run_001` lists any problems: shapes, units, a template behind the camera
or off the image, depth not in metres, and so on.
