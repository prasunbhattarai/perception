"""Perception SDK: streaming hidden-state estimation for deformable objects (cloth first).

    from perception.sdk import DeformableTracker
See perception/sdk/tracker.py for the interface, presets.py for what is validated, and research/FINDINGS_SUMMARY.md
for measured accuracy and known limits.
"""
from .tracker import DeformableTracker, TrackerOutput, PointTracker, TAPNextTracker, ReplayPointTracker, LEGACY_V1
from .presets import make_config, VALIDATED

__all__ = ["DeformableTracker", "TrackerOutput", "PointTracker", "TAPNextTracker", "ReplayPointTracker",
           "make_config", "VALIDATED", "LEGACY_V1"]
