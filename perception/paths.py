from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # repository root
SIM_DIR = ROOT / "experiments" / "sim"
VR_DIR = ROOT / "experiments" / "vr"
DOT_FILE = ROOT / "experiments" / "data" / "dot_clean.npz"
MODEL_DIR = ROOT / "experiments" / "results"
RESULTS_DIR = ROOT / "harness_results"
