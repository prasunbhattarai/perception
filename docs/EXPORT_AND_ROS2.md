# Exporting estimates: Rerun, MCAP (Foxglove), LeRobot features, ROS 2

The SDK (`perception.sdk.DeformableTracker`) gives, per frame, a position, a calibrated 3x3 covariance and a flag
for each of N particles (225 by default) of the object template. This page covers how to get that state out of
Python and into the tools robotics teams already use.

| Target | Module | Use it for | Tested here |
|---|---|---|---|
| Rerun `.rrd` / live viewer | `perception/export/rerun_log.py` | looking at a run: 3-D state, ellipsoids, mesh, camera, metrics over time | yes (file written and read back) |
| MCAP with Foxglove schemas | `perception/export/mcap_export.py` | Foxglove / Lichtblick, log storage, and tools that read MCAP | yes (read back, schema-validated, values exact) |
| LeRobot / npz features | `perception/export/lerobot.py` | training policies on the object state | npz yes; LeRobot writer **untested** (lerobot not installed) |
| ROS 2 node | `perception/ros2/perception_node.py` | live use on a robot | conversions yes; node **untested on a live ROS graph** |

Installed and tested against: `rerun-sdk 0.46.1`, `mcap 1.7.0`, `jsonschema 4.26.0` (tests only), Python 3.12,
numpy 2.5, Windows 11. Minimum: `rerun-sdk >= 0.23` (uses `rr.set_time(..., sequence=/duration=)` and `rr.Scalars`;
older versions used `set_time_sequence` / `rr.Scalar`). Reading `.rrd` files back uses `rerun.chunk.RrdReader`,
which only exists in recent versions; 0.46.1 has it.

```
pip install "rerun-sdk>=0.23" "mcap>=1.2"      # lerobot only for add_to_lerobot_dataset
```

## Command line

```
perception export bench/runs/<name> --rerun run.rrd          # open with: rerun run.rrd
perception export bench/runs/<name> --mcap run.mcap          # open in Foxglove (File > Open)
perception export bench/runs/<name> --npz features.npz
    [--recording bench/recordings/<name>] [--no-images] [--depth]
```
Without `--recording`, the recording comes from `report.json`'s `info.recording`, or `bench/recordings/<name>`.
Without a recording, the export has only the state, ellipsoids and metrics: no camera, images, grippers or mesh.
Standalone: `python -m perception.export.cli <run_dir> --mcap out.mcap`.
File sizes for 91 frames: a simulated 512x512 run gives 31 MB of `.rrd` (with depth) and 18 MB of MCAP. A real
RGBench run gives 57 MB of `.rrd` and 87 MB of MCAP. The MCAP is larger because the deformed mesh is written as JSON
every frame, and a dense template makes that big. Each export takes 5-30 s. Recording frames are streamed from
`streams.npz` one at a time, so memory use stays low.

## Data layout shared by every exporter

Point state record (MCAP `foxglove.PointCloud` and ROS `sensor_msgs/PointCloud2`, little-endian, 52 bytes per point,
one point per particle, always N points in the same order):

| field | offset | type | meaning |
|---|---|---|---|
| x, y, z | 0, 4, 8 | float32 | metres, table frame (z up, table z = 0); NaN = not estimated |
| sigma_m | 12 | float32 | 1-sd radius sqrt(trace(C)/3), metres |
| cxx cxy cxz cyy cyz czz | 16-36 | float32 | covariance, m^2 (calibrated) |
| ambiguity | 40 | float32 | layer-ambiguity score in metres (hidden model only, else NaN) |
| vertex_id | 44 | uint32 | template vertex the particle sits on (`tracker.pidx`) |
| flag | 48 | uint8 | 0 observed, 1 predicted, 2 never_seen, 3 not_estimated |

The numeric type codes are different in the two systems: Foxglove `NumericType` uses FLOAT32 = 7, UINT32 = 5,
UINT8 = 1. ROS `PointField` uses FLOAT32 = 7, UINT32 = 6, UINT8 = 2. Each exporter writes its own system's codes.

**Uncertainty ellipsoids** are the 95% regions {x : x^T C^-1 x <= 7.815} (7.815 is the chi-square 95% quantile
with 3 degrees of freedom). From C = R diag(l) R^T (R is made a proper rotation, det +1): half sizes are
sqrt(7.815 * l), and the orientation is the quaternion of R (x, y, z, w). By default only *predicted* points get
one, because observed points are pinned by the camera.

**Deformed mesh**: each template vertex moves with an inverse-distance weighted average of the displacements of its
4 nearest estimated particles (nearest on the template's rest shape). This is for display only. It does not know
about layers, so a vertex far from every particle between two layers can be pulled the wrong way.

**Status** (per frame; Rerun scalars, MCAP `perception.Status`, ROS `~/status` JSON): counts per flag,
`hidden_share` = (predicted + never_seen) / estimated, `hidden_sigma_cm_median` / `_max` = 1-sd radius of hidden
points in cm, `honesty` = share of re-appearing points that fell inside their 95% region (target 0.88 by default), and
`alerts`. The alerts are: median hidden 1-sd above 3 cm, or no point observed in the frame. Saved runs also add the
grasp events from `report.json`, marked RISKY when risky. For saved runs, `honesty` is the whole-run value. It is
not stored per frame.

## Rerun

```python
from perception.export.rerun_log import RerunLogger
log = RerunLogger("perception", spawn=True, fps=30)        # and/or save_path="run.rrd"
log.log_setup(tr.V, tr.F, K, W2C, (W, H), pidx=tr.pidx)    # after the tracker exists (pidx = particle vertex ids)
for k, (rgb, depth, grippers) in enumerate(stream):
    out = tr.step(rgb, depth, grippers)
    log.log_frame(k, out, rgb=rgb, depth=depth, grippers=grippers, honesty=tr.honesty_report(),
                  keypoints={"left_shoulder": out.positions[12]}, alerts=None)
log.close()
```
Entities: `world` (right-handed z-up), `world/table`, `world/camera` (pose) with `world/camera/image` (pinhole, RGB
as JPEG, projected points), `world/camera/depth`, `world/object/{points,uncertainty,mesh}`, `world/grippers`
(red = closed), `world/keypoints`, `metrics/{hidden_share,hidden_sigma_cm,honesty}`, `alerts` (text log), `report`
(text). Timelines: `frame` (sequence) and `time` (seconds = frame / fps).

## MCAP / Foxglove

```python
from perception.export.mcap_export import McapStateWriter
with McapStateWriter("live.mcap", K=K, W2C=W2C, size=(W, H), V=tr.V, F=tr.F, pidx=tr.pidx, fps=30) as w:
    ...
    w.write_frame(k, out, rgb=rgb, grippers=grippers, honesty=tr.honesty_report())   # ns= for real timestamps
```
Topics: `/perception/state` (foxglove.PointCloud, frame `table`), `/perception/scene` (foxglove.SceneUpdate: entity
`mesh` as an indexed triangle list, entity `uncertainty` as spheres with a size and orientation per axis =
ellipsoids), `/camera/image` (foxglove.CompressedImage, jpeg, frame `camera`), `/camera/calibration`
(foxglove.CameraCalibration), `/tf` (foxglove.FrameTransform table -> camera), `/perception/status`
(perception.Status, custom JSON schema). Encoding: JSON with `jsonschema`. The schemas are the official ones from
foxglove-sdk, copied unchanged into `perception/export/schemas/` (MIT). Chunks are zstd-compressed.
`read_mcap(path)` and `decode_pointcloud(msg)` read files back.

In Foxglove, colour the point cloud by the `flag` field (or by `sigma_m`) in the 3D panel.

**Known limitation: reflected camera poses.** The 10 simulated VR-Folding recordings in `bench/recordings`
(`Tshirt_*`) have a W2C whose rotation part has determinant -1. W2C = diag(1, 1, -1) plus a translation, so the
table frame and the camera frame have different handedness (Unity is left-handed). A FrameTransform (or a ROS TF)
cannot express a reflection. The MCAP writer therefore warns and leaves out `/tf` for these recordings. Everything
else is written, but Foxglove cannot draw the camera or overlay the 3-D state on the image. The 36 real RGBench
recordings have det +1 and export fully. Rerun takes the 3x3 matrix as it is. Its display of the camera for the
reflected recordings has not been checked visually. Real fix: the VR-Folding converter (`perception/testbench/
convert.py`) should mirror one table axis so that W2C is a proper rigid transform.

## LeRobot / npz features

```python
from perception.export.lerobot import state_features, lerobot_features, add_to_lerobot_dataset, export_npz_features
f = state_features(out)                    # {"observation.object_state": (3N,), ".object_sigma": (N,), ".object_visible": (N,)}
f = state_features(out, keypoints=[3, 17, 40])       # fixed subset of particle rows
features = {**robot_features, **lerobot_features(225)}            # for LeRobotDataset.create(..., features=features)
add_to_lerobot_dataset(ds, "bench/runs/<name>", task="fold the shirt", frame_fn=lambda k: robot_frame(k))
ds.finalize()
export_npz_features("bench/runs/<name>", "features.npz")         # tested; keys use "__" for "."
```
All values are float32 with no NaN. Points that are not estimated get position 0 and `object_sigma` = 1 m ("unknown").
`object_visible` is 1.0 only for points observed this frame. `add_to_lerobot_dataset` follows the LeRobot v3 writer
API (`add_frame(frame)` with `frame["task"]`, `save_episode()`, `finalize()`), checked against lerobot's `main`
source in Dec 2026. It is **untested** because lerobot is not installed here.

## ROS 2 node

**Untested against a live ROS 2 graph.** ROS 2 cannot be installed in this Windows development environment. The pure
conversion layer (`perception/ros2/convert.py`: PointCloud2 packing, markers, image decoding, transforms) is covered
by `tests/test_export.py`. The node itself (`rclpy`, `message_filters`, `tf2_ros`) has only been checked to import
cleanly without ROS. Target: **Jazzy**. The APIs used (`message_filters.Subscriber(node, type, topic,
qos_profile=...)`, `ApproximateTimeSynchronizer`, `tf2_ros.Buffer/TransformListener`, `PointCloud2`, `MarkerArray`)
are the same in Humble. Kilted and Lyrical should also work, but this has not been checked.

```
source /opt/ros/jazzy/setup.bash
pip install -e /path/to/Perception          # same Python as ROS (3.12 on Jazzy / Ubuntu 24.04)
python -m perception.ros2.perception_node --ros-args \
    -p template_obj:=/data/tshirt_template.obj -p table_frame:=table \
    -p camera_frame:=camera_color_optical_frame \
    -p gripper_frames:="['left_tcp','right_tcp']" \
    -p gripper_state_topics:="['/left_gripper/closed','/right_gripper/closed']" \
    -r ~/color:=/camera/camera/color/image_raw \
    -r ~/depth:=/camera/camera/aligned_depth_to_color/image_raw \
    -r ~/camera_info:=/camera/camera/color/camera_info
# or: ros2 launch perception/ros2/launch/perception.launch.py template_obj:=/data/tshirt_template.obj
```

| Parameter | Default | Meaning |
|---|---|---|
| template_obj | (required) | object template, metres, table frame, placed where the object lies at the first frame |
| preset, n_particles, whole_object, hidden_model | tshirt, 225, false, "" | passed to DeformableTracker |
| table_frame, camera_frame | table, camera_color_optical_frame | TF frames; camera_frame must be the **optical** frame (x right, y down, z forward) |
| calib_json | "" | instead of TF: JSON with `W2C` (4x4 table -> camera optical), e.g. a recording.json |
| gripper_frames | [] | TF frames whose origins are the gripper (grasp) points |
| gripper_state_topics, gripper_state_type | [], bool | one topic per gripper: `std_msgs/Bool` (true = closed) or `joint_state` |
| joint_name, closed_threshold, closed_below | "", 0.01, true | for JointState: closed when the joint position is below (or above) the threshold |
| sync_slop | 0.03 s | ApproximateTimeSynchronizer slop |
| depth_scale_16u | 0.001 | 16UC1 depth units -> metres (RealSense, Azure Kinect: millimetres) |
| publish_markers | true | MarkerArray on/off |

Inputs: colour `rgb8`/`bgr8` (rectified), depth `16UC1` or `32FC1` **registered to the colour image**, and the
colour CameraInfo (`k` only; distortion is ignored, so use rectified images). Outputs: `~/state` (PointCloud2 with the
fields above, `is_dense` false), `~/markers` (DELETEALL, then mesh TRIANGLE_LIST, then one SPHERE per predicted
point scaled and rotated to its 95% ellipsoid), and `~/status` (`std_msgs/String` JSON, plus `ms` processing time).
The table -> camera transform is read once, when the tracker starts (the camera is assumed fixed). The node drops
frames that arrive while a frame is still being processed, so it never builds a queue. A GPU is needed for the
default TAPNext++ point tracker, at about 90 ms per frame on the development laptop (`report.json` ms_per_frame).

What a robot integrator still has to provide: the template placed in the table frame at the first frame (no
automatic registration yet), a table frame in TF, and gripper TCP frames.
