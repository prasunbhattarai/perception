"""Launcher for the perception harness (works in isolated mode, python -I).

Usage: python -I harness.py <config.json> [<config.json> ...]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perception.harness.run import main

if __name__ == "__main__":
    main(sys.argv[1:])
