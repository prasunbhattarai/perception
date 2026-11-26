"""Collect the clean DOT cloth sequences into one file.

Excluded (see PLAN.md 5e): glitched GT C09, C18, C19, C28, C29; duplicate C30 (= C16).
Positions are stored raw (dataset units) and normalised by each sequence's rest grid
spacing (median edge length in frame 0), as used by all experiments.
Split: test = C06, C07, C08, C10 (unchanged from P1/P2); train = the other 20 clean ones.
Usage: python -I prep_dot.py <out.npz> <root1> [<root2> ...]
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_stats
from data_stats import load_seq, grid_edges

EXCLUDE = {"C09", "C18", "C19", "C28", "C29", "C30"}
TEST = ["C06", "C07", "C08", "C10"]

if __name__ == "__main__":
    out, roots = sys.argv[1], sys.argv[2:]
    E = grid_edges(15); seqs = {}
    for root in roots:
        data_stats.ROOT = root
        for s in sorted(os.listdir(root)):
            if s.startswith("C") and "-" not in s and s not in EXCLUDE and os.path.isdir(os.path.join(root, s, "coordinates")):
                X = load_seq(s)
                spacing = np.median(np.linalg.norm(X[0, E[:, 0]] - X[0, E[:, 1]], axis=1))
                seqs[s] = (X.astype(np.float32), float(spacing))
    names = sorted(seqs)
    train = [s for s in names if s not in TEST]
    np.savez_compressed(out, names=np.array(names), train=np.array(train), test=np.array(TEST),
                        **{f"X_{s}": seqs[s][0] for s in names}, **{f"spacing_{s}": seqs[s][1] for s in names})
    print(f"saved {len(names)} clean sequences -> {out}")
    print("train:", train); print("test :", TEST)
    print("frames total:", sum(len(seqs[s][0]) for s in names))
