"""Exporters for the SDK's estimates: Rerun (.rrd / live viewer), MCAP (Foxglove), LeRobot / npz features.
Heavy dependencies (rerun-sdk, mcap, lerobot) are imported only by the module that needs them. See
docs/EXPORT_AND_ROS2.md."""
from .common import (FLAG, STATE_DTYPE, FrameState, SavedRun, load_run, state_records, covariance_ellipsoids,  # noqa: F401
                     ellipsoid_to_covariance, MeshDeformer, frame_status)
from .lerobot import state_features, export_npz_features, add_to_lerobot_dataset, lerobot_features  # noqa: F401


def __getattr__(name):                                                    # lazy: rerun / mcap only when used
    if name in ("RerunLogger", "export_run_rrd"):
        from . import rerun_log
        return getattr(rerun_log, name)
    if name in ("McapStateWriter", "export_run_mcap"):
        from . import mcap_export
        return getattr(mcap_export, name)
    raise AttributeError(name)
