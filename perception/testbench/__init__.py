"""Perception testbench: test cloth-manipulation recordings with the SDK.

    perception run bench/recordings/<name>        (command line, see cli.py)
    from perception.testbench import run, batch, check
Recording format: recording.py / docs/RECORDING_FORMAT.md. Scores: metrics.py.
"""
from .recording import load, check, save, Recording
from .runner import run, batch, summary, compare

__all__ = ["load", "check", "save", "Recording", "run", "batch", "summary", "compare"]
