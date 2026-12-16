"""`perception doctor`: check that this machine can run the SDK, and say what to fix.

Checks: Python and NumPy/SciPy/PyTorch versions; CUDA GPU and free memory; the shipped model files (size + SHA-256
prefix, so a support request can name exactly which weights ran); the TAPNext++ point tracker (code + checkpoint);
optional integrations (camera SDKs, Rerun, MCAP, OpenCV, ROS 2); free memory (on Windows the commit limit, which made
CUDA allocations fail on the 15 GB development laptop when other programs held memory).
"""
import hashlib, importlib, os, platform, sys

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
OPTIONAL = [("cv2", "OpenCV (viewer pages, calibration)", "pip install opencv-python"),
            ("rerun", "Rerun export / live view", "pip install rerun-sdk"),
            ("mcap", "MCAP / Foxglove export", "pip install mcap"),
            ("pyrealsense2", "Intel RealSense cameras", "pip install pyrealsense2"),
            ("pyorbbecsdk", "Orbbec cameras", "pip install pyorbbecsdk2"),
            ("rclpy", "ROS 2 node", "install ROS 2 (Jazzy) and source its setup script"),
            ("yaml", "YAML run configs", "pip install pyyaml")]


def _sha(path, n=12):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:n]


def checks():
    """Yields (status, name, detail): status in OK | WARN | FAIL."""
    yield ("OK" if sys.version_info >= (3, 11) else "FAIL", "python", platform.python_version())
    for mod in ("numpy", "scipy"):
        try:
            m = importlib.import_module(mod); yield ("OK", mod, m.__version__)
        except ImportError:
            yield ("FAIL", mod, f"missing: pip install {mod}")
    try:
        import torch
        yield ("OK", "torch", torch.__version__)
        if torch.cuda.is_available():
            free, tot = torch.cuda.mem_get_info()
            yield ("OK" if free > 1.5e9 else "WARN", "gpu",
                   f"{torch.cuda.get_device_name(0)}, {free / 1e9:.1f} of {tot / 1e9:.1f} GB free")
        else:
            yield ("WARN", "gpu", "no CUDA GPU: the filter runs on CPU (slower); the live point tracker needs CUDA for camera speed")
    except ImportError:
        yield ("FAIL", "torch", "missing: install PyTorch from pytorch.org (CUDA build for your GPU)")
    for f in sorted(os.listdir(MODELS)):
        if f.endswith(".pt"):
            p = os.path.join(MODELS, f)
            yield ("OK", f"model {f}", f"{os.path.getsize(p) / 1e6:.1f} MB, sha256 {_sha(p)}")
    from ..paths import ROOT
    tap = os.environ.get("PERCEPTION_TAPNET_DIR", str(ROOT / "third_party" / "tapnet"))
    ck = os.environ.get("PERCEPTION_TAPNEXT_CKPT", os.path.join(str(ROOT), "third_party", "checkpoints", "tapnextpp_ckpt.pt"))
    ok_code = os.path.isdir(os.path.join(tap, "tapnet", "tapnextpp"))
    try:
        importlib.import_module("tapnet.tapnextpp"); ok_code = True
    except ImportError:
        pass
    yield ("OK" if ok_code else "WARN", "TAPNext++ code", tap if ok_code else
           "not found: git clone google-deepmind/tapnet and set PERCEPTION_TAPNET_DIR (needed for live tracking; "
           "replay of recorded tracks works without it)")
    yield ("OK" if os.path.exists(ck) else "WARN", "TAPNext++ checkpoint", ck if os.path.exists(ck) else
           f"not found at {ck}: set PERCEPTION_TAPNEXT_CKPT")
    for mod, what, how in OPTIONAL:
        try:
            m = importlib.import_module(mod)
            yield ("OK", f"optional: {what}", getattr(m, "__version__", "installed"))
        except Exception:                                                  # noqa: BLE001 - any import failure
            yield ("WARN", f"optional: {what}", f"not installed ({how})")
    if os.name == "nt":
        try:
            import ctypes
            class MS(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong),
                            ("ap", ctypes.c_ulonglong), ("tf", ctypes.c_ulonglong), ("af", ctypes.c_ulonglong),
                            ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
            m = MS(); m.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            yield ("OK" if m.af > 4e9 else "WARN", "memory",
                   f"RAM {m.ap / 1e9:.1f} GB free, commit {m.af / 1e9:.1f} GB free"
                   + ("" if m.af > 4e9 else " - low: close other programs (CUDA allocations may fail)"))
        except Exception:                                                  # noqa: BLE001
            pass
    yield ("OK", "licence", "shipped T-shirt weights are research-only until the VR-Folding/CLOTH3D licence is cleared "
           "(perception/sdk/README.md)")


def main():
    bad = 0
    for st, name, det in checks():
        print(f"[{st:4s}] {name}: {det}")
        bad += st == "FAIL"
    print("doctor:", "problems found" if bad else "ready")
    return 1 if bad else 0
