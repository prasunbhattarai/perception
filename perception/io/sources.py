"""Frame sources: everything that yields aligned RGB-D frames to the SDK, one at a time.

    with open_source("realsense") as src:          # or "realsense:<serial>", "orbbec", "orbbec:<serial>",
        for f in src:                              #    a recording folder, an image folder
            out = tracker.step(f.rgb, f.depth, grippers)

Frame: rgb (H,W,3) uint8 RGB; depth (H,W) float32 METRES aligned to the colour image (0 / nan / inf = no surface);
K = (fx, fy, cu, cv) of the colour image; t = seconds since the first frame; index = frame number.
Recording frames also carry grippers / mask (the SDK's gripper list and object mask) when the recording has them.

FrameSource protocol: context manager (opens / releases the device), iterable of Frame, attributes .K and .size (W, H),
.fps (nominal), and optionally .W2C (when the source already knows the camera -> table pose, e.g. a recording).

Backends
  RecordingSource  a perception-recording/1 folder (perception/testbench/recording.py), optionally paced at real time
  FolderSource     rgb/ (or color/) PNG/JPG + depth/ .npy (metres) or 16-bit PNG (millimetres) + intrinsics.json
  RealSenseSource  Intel RealSense D4xx via pyrealsense2 (pip install pyrealsense2)  - UNTESTED ON HARDWARE
  OrbbecSource     Orbbec Femto / Gemini via pyorbbecsdk2 (pip install pyorbbecsdk2) - UNTESTED ON HARDWARE

intrinsics.json (FolderSource): {"K": [fx, fy, cu, cv]} (or "fx","fy","cx","cy"), optional "depth_scale" (metres per
PNG unit, default 0.001), "fps", "W2C" (4x4 table -> camera).
"""
import glob, json, os, time
from dataclasses import dataclass
from typing import Iterator, Protocol, runtime_checkable
import numpy as np

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")


@dataclass
class Frame:
    rgb: np.ndarray                 # (H, W, 3) uint8 RGB
    depth: np.ndarray               # (H, W) float32 metres, aligned to rgb; 0 / nan / inf = none
    K: tuple                        # (fx, fy, cu, cv) of the colour image
    t: float                        # seconds since the first frame
    index: int                      # frame number from this source
    grippers: list = None           # [(xyz or None, closed), ...] table frame (recordings only)
    mask: np.ndarray = None         # (H, W) bool object mask (recordings only)


@runtime_checkable
class FrameSource(Protocol):
    K: tuple
    size: tuple                     # (W, H)
    fps: float

    def __enter__(self): ...
    def __exit__(self, *exc): ...
    def __iter__(self) -> Iterator[Frame]: ...


class _Base:
    W2C = None

    def __enter__(self):
        self.open(); return self

    def __exit__(self, *exc):
        self.close(); return False

    def open(self):
        pass

    def close(self):
        pass


def _pace(t0, k, fps):
    """sleep until frame k is due (k / fps seconds after t0)."""
    dt = t0 + k / fps - time.perf_counter()
    if dt > 0:
        time.sleep(dt)


class RecordingSource(_Base):
    """Plays a perception-recording/1 folder as a camera. realtime=True paces frame k at k / (fps * speed) seconds."""

    def __init__(self, path, realtime=False, speed=1.0):
        from perception.testbench import recording as rec_io
        self.r = rec_io.load(path) if isinstance(path, str) else path
        self.realtime, self.speed = bool(realtime), float(speed)
        self.fps = float(self.r.meta["fps"]); self.K = self.r.K; self.W2C = self.r.W2C
        H, W = self.r.streams["rgb"].shape[1:3]; self.size = (W, H)

    def __len__(self):
        return self.r.T

    def __iter__(self):
        s = self.r.streams; t0 = time.perf_counter()
        for k in range(self.r.T):
            if self.realtime:
                _pace(t0, k, self.fps * self.speed)
            yield Frame(s["rgb"][k], s["depth"][k].astype(np.float32), self.K, k / self.fps, k, self.r.grippers(k),
                        s["mask"][k] if "mask" in s else None)


def _read_intrinsics(path):
    j = json.load(open(path, encoding="utf-8"))
    K = j.get("K") or [j["fx"], j["fy"], j.get("cx", j.get("cu")), j.get("cy", j.get("cv"))]
    K = np.asarray(K, float)
    if K.shape == (3, 3):                                              # accept a 3x3 matrix too
        K = np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]])
    return tuple(float(x) for x in K), j


class FolderSource(_Base):
    """Image folder:  <folder>/intrinsics.json, <folder>/rgb|color/*.png|jpg, <folder>/depth/*.npy|png.
    Colour and depth files are paired in sorted-name order (counts must match). Depth .npy = metres (float) or, if an
    integer array, units of depth_scale; depth .png = 16-bit, units of depth_scale (default 0.001 = millimetres)."""

    def __init__(self, path, realtime=False, fps=None):
        self.path = path
        self.K, j = _read_intrinsics(os.path.join(path, "intrinsics.json"))
        self.depth_scale = float(j.get("depth_scale", 0.001)); self.fps = float(fps or j.get("fps", 30.0))
        self.W2C = np.array(j["W2C"], float) if "W2C" in j else None
        cdir = next((os.path.join(path, d) for d in ("rgb", "color", "colour") if os.path.isdir(os.path.join(path, d))), None)
        if cdir is None:
            raise FileNotFoundError(f"{path}: no rgb/ (or color/) folder")
        self.rgb_files = sorted(f for f in glob.glob(os.path.join(cdir, "*")) if f.lower().endswith(IMG_EXT))
        self.depth_files = sorted(f for f in glob.glob(os.path.join(path, "depth", "*")) if f.lower().endswith((".npy", ".png")))
        if not self.rgb_files or len(self.rgb_files) != len(self.depth_files):
            raise ValueError(f"{path}: {len(self.rgb_files)} colour vs {len(self.depth_files)} depth files (need equal, > 0)")
        self.realtime = bool(realtime)
        import cv2
        h, w = cv2.imread(self.rgb_files[0], cv2.IMREAD_UNCHANGED).shape[:2]; self.size = (w, h)

    def __len__(self):
        return len(self.rgb_files)

    def _depth(self, f):
        import cv2
        d = np.load(f) if f.endswith(".npy") else cv2.imread(f, cv2.IMREAD_UNCHANGED)
        return d.astype(np.float32) if np.issubdtype(d.dtype, np.floating) else d.astype(np.float32) * self.depth_scale

    def __iter__(self):
        import cv2
        t0 = time.perf_counter()
        for k, (fc, fd) in enumerate(zip(self.rgb_files, self.depth_files)):
            if self.realtime:
                _pace(t0, k, self.fps)
            rgb = cv2.cvtColor(cv2.imread(fc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            yield Frame(rgb, self._depth(fd), self.K, k / self.fps, k)


def write_folder(path, frames, K, fps=30.0, W2C=None, depth_png=True):
    """Write frames (iterable of Frame or (rgb, depth) pairs) as a FolderSource folder; depth as 16-bit mm PNG
    (depth_png=True; values beyond 65.5 m / invalid -> 0) or float .npy metres."""
    import cv2
    os.makedirs(os.path.join(path, "rgb"), exist_ok=True); os.makedirs(os.path.join(path, "depth"), exist_ok=True)
    n = 0
    for k, f in enumerate(frames):
        rgb, d = (f.rgb, f.depth) if isinstance(f, Frame) else f
        cv2.imwrite(os.path.join(path, "rgb", f"{k:06d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if depth_png:
            mm = np.where(np.isfinite(d) & (d > 0), np.round(d * 1000), 0)
            cv2.imwrite(os.path.join(path, "depth", f"{k:06d}.png"), np.clip(mm, 0, 65535).astype(np.uint16))
        else:
            np.save(os.path.join(path, "depth", f"{k:06d}.npy"), d.astype(np.float32))
        n += 1
    j = {"K": [float(x) for x in K], "depth_scale": 0.001, "fps": float(fps)}
    if W2C is not None:
        j["W2C"] = np.asarray(W2C, float).tolist()
    json.dump(j, open(os.path.join(path, "intrinsics.json"), "w", encoding="utf-8"), indent=1)
    return n


# ------------------------------------------------------------------------------------------------ Intel RealSense
def _import_rs():
    try:
        import pyrealsense2 as rs
    except ImportError as e:
        raise ImportError("Intel RealSense support needs pyrealsense2:  pip install pyrealsense2") from e
    return rs


class RealSenseSource(_Base):
    """Intel RealSense (D415 / D435 / D455 / D405 ...) via pyrealsense2 (>= 2.54; written for 2.59).
    Colour RGB8 + Z16 depth at (width, height, fps); depth aligned to colour with rs.align; depth_scale from the
    depth sensor; K = factory intrinsics of the colour stream (distortion of the D4xx colour stream is small and ignored).
    Optional on-camera filters (spatial / temporal / hole filling) are OFF by default: they smear cloth edges.
    UNTESTED ON HARDWARE: written against the public pyrealsense2 API."""

    def __init__(self, serial=None, width=640, height=480, fps=30, laser_power=None, warmup=30, max_frames=None):
        self.serial, self.fps, self.size = serial, float(fps), (int(width), int(height))
        self.laser_power, self.warmup, self.max_frames = laser_power, int(warmup), max_frames
        self.pipe = None; self.K = None

    def open(self):
        rs = _import_rs()
        self.rs = rs; self.pipe = rs.pipeline(); cfg = rs.config()
        if self.serial:
            cfg.enable_device(str(self.serial))
        W, H = self.size
        cfg.enable_stream(rs.stream.color, W, H, rs.format.rgb8, int(self.fps))
        cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, int(self.fps))
        prof = self.pipe.start(cfg)
        dev = prof.get_device(); ds = dev.first_depth_sensor()
        self.depth_scale = float(ds.get_depth_scale())                      # metres per z16 unit (D4xx: 0.001)
        if self.laser_power is not None and ds.supports(rs.option.laser_power):
            ds.set_option(rs.option.laser_power, float(self.laser_power))
        self.align = rs.align(rs.stream.color)
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = (float(intr.fx), float(intr.fy), float(intr.ppx), float(intr.ppy))
        self.device_name = dev.get_info(rs.camera_info.name); self.device_serial = dev.get_info(rs.camera_info.serial_number)
        for _ in range(self.warmup):                                         # auto-exposure settles
            self.pipe.wait_for_frames()

    def close(self):
        if self.pipe is not None:
            try:
                self.pipe.stop()
            finally:
                self.pipe = None

    def __iter__(self):
        if self.pipe is None:
            raise RuntimeError("open the source first: `with RealSenseSource() as src:`")
        k, t0 = 0, None
        while self.max_frames is None or k < self.max_frames:
            fs = self.align.process(self.pipe.wait_for_frames())
            c, d = fs.get_color_frame(), fs.get_depth_frame()
            if not c or not d:
                continue
            ts = c.get_timestamp() / 1000.0; t0 = ts if t0 is None else t0
            rgb = np.asanyarray(c.get_data()).copy()
            depth = np.asanyarray(d.get_data()).astype(np.float32) * self.depth_scale      # 0 = no data
            yield Frame(rgb, depth, self.K, ts - t0, k); k += 1


# ------------------------------------------------------------------------------------------------ Orbbec
def _import_ob():
    try:
        import pyorbbecsdk as ob
    except ImportError as e:
        raise ImportError("Orbbec support needs the Orbbec SDK v2 Python wrapper:  pip install pyorbbecsdk2") from e
    return ob


class OrbbecSource(_Base):
    """Orbbec Femto Bolt / Mega, Gemini 2 / 330 ... via pyorbbecsdk2 (import name pyorbbecsdk, SDK v2).
    Colour (RGB if the camera offers it, else MJPG decoded) + depth, software AlignFilter to the colour stream,
    full-frame aggregate output; depth (uint16) x frame depth scale = millimetres; K from the pipeline's camera param
    (rgb_intrinsic). UNTESTED ON HARDWARE: written against the public pyorbbecsdk v2 examples."""

    def __init__(self, serial=None, width=1280, height=720, fps=30, warmup=30, max_frames=None):
        self.serial, self.fps, self.size = serial, float(fps), (int(width), int(height))
        self.warmup, self.max_frames = int(warmup), max_frames
        self.pipe = None; self.K = None

    def _color_profile(self, ob, plist):
        W, H = self.size
        for fmt in (ob.OBFormat.RGB, ob.OBFormat.MJPG):
            try:
                return plist.get_video_stream_profile(W, H, fmt, int(self.fps))
            except Exception:                                              # noqa: BLE001 - profile not offered
                pass
        return plist.get_default_video_stream_profile()

    def open(self):
        ob = _import_ob(); self.ob = ob
        dev = None
        if self.serial:
            dev = ob.Context().query_devices().get_device_by_serial_number(str(self.serial))
        self.pipe = ob.Pipeline(dev) if dev is not None else ob.Pipeline()
        cfg = ob.Config()
        cp = self._color_profile(ob, self.pipe.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR))
        dp = self.pipe.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR).get_default_video_stream_profile()
        cfg.enable_stream(cp); cfg.enable_stream(dp)
        cfg.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
        self.pipe.enable_frame_sync()
        self.pipe.start(cfg)
        self.align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
        ci = self.pipe.get_camera_param().rgb_intrinsic
        self.K = (float(ci.fx), float(ci.fy), float(ci.cx), float(ci.cy)); self.size = (int(ci.width), int(ci.height))
        for _ in range(self.warmup):
            self.pipe.wait_for_frames(1000)

    def close(self):
        if self.pipe is not None:
            try:
                self.pipe.stop()
            finally:
                self.pipe = None

    def _rgb(self, c):
        import cv2
        ob = self.ob; w, h = c.get_width(), c.get_height(); buf = np.asanyarray(c.get_data())
        fmt = c.get_format()
        if fmt == ob.OBFormat.RGB:
            return buf.reshape(h, w, 3).copy()
        if fmt == ob.OBFormat.BGR:
            return cv2.cvtColor(buf.reshape(h, w, 3), cv2.COLOR_BGR2RGB)
        if fmt == ob.OBFormat.MJPG:
            return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if fmt == ob.OBFormat.YUYV:
            return cv2.cvtColor(buf.reshape(h, w, 2), cv2.COLOR_YUV2RGB_YUYV)
        raise ValueError(f"unsupported Orbbec colour format {fmt}")

    def __iter__(self):
        if self.pipe is None:
            raise RuntimeError("open the source first: `with OrbbecSource() as src:`")
        k, t0 = 0, None
        while self.max_frames is None or k < self.max_frames:
            fs = self.pipe.wait_for_frames(1000)
            if fs is None:
                continue
            fs = self.align.process(fs)
            if fs is None:
                continue
            fs = fs.as_frame_set(); c, d = fs.get_color_frame(), fs.get_depth_frame()
            if c is None or d is None:
                continue
            ts = c.get_timestamp_us() / 1e6; t0 = ts if t0 is None else t0
            h, w = d.get_height(), d.get_width()
            depth = np.frombuffer(d.get_data(), np.uint16).reshape(h, w).astype(np.float32) * (d.get_depth_scale() / 1000.0)
            yield Frame(self._rgb(c), depth, self.K, ts - t0, k); k += 1


# ------------------------------------------------------------------------------------------------ discovery
def list_cameras():
    """[(backend, serial, name)] of connected RGB-D cameras; backends whose SDK is not installed are skipped."""
    out = []
    try:
        rs = _import_rs()
        for d in rs.context().query_devices():
            out.append(("realsense", d.get_info(rs.camera_info.serial_number), d.get_info(rs.camera_info.name)))
    except ImportError:
        pass
    try:
        ob = _import_ob(); dl = ob.Context().query_devices()
        for i in range(dl.get_count()):
            info = dl.get_device_by_index(i).get_device_info()
            out.append(("orbbec", info.get_serial_number(), info.get_name()))
    except ImportError:
        pass
    return out


def open_source(spec, **kw):
    """'realsense' | 'realsense:<serial>' | 'orbbec' | 'orbbec:<serial>' | recording folder | image folder.
    Extra keywords go to the backend (e.g. width, height, fps, realtime)."""
    if isinstance(spec, str):
        head, _, arg = spec.partition(":")
        if head.lower() in ("realsense", "rs"):
            return RealSenseSource(serial=arg or None, **kw)
        if head.lower() == "orbbec":
            return OrbbecSource(serial=arg or None, **kw)
        if os.path.isdir(spec):
            if os.path.exists(os.path.join(spec, "recording.json")):
                return RecordingSource(spec, **kw)
            if os.path.exists(os.path.join(spec, "intrinsics.json")):
                return FolderSource(spec, **kw)
            raise ValueError(f"{spec}: neither a recording (recording.json) nor an image folder (intrinsics.json)")
    raise ValueError(f"unknown source {spec!r}: use realsense[:serial], orbbec[:serial], a recording or an image folder")
