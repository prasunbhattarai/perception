"""N9b: bound the VR-Folding stored-frame rate with hand speeds (attached hands) and video durations."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT]
import numpy as np
from perception.data import vr
v = []; dur = []
for s in ("dev", "test_all"):
    d = vr.load(s)
    for e in range(len(d["X"])):
        L = int(d["length"][e]); sp = float(d["spacing"][e]); G = d["gpos"][e][:L].astype(float); F = d["gflag"][e][:L]; dur.append(L)
        for h in range(2):
            ok = F[1:, h] & F[:-1, h] & np.isfinite(G[1:, h]).all(1) & np.isfinite(G[:-1, h]).all(1)
            v += (np.linalg.norm(G[1:, h] - G[:-1, h], axis=1)[ok] * sp).tolist()
v = np.array(v); dur = np.array(dur)
for fps in (10, 6, 2):
    p = np.percentile(v, [50, 90, 99]) * fps
    print(f"{fps} fps: attached-hand speed m/s p50 {p[0]:.2f} p90 {p[1]:.2f} p99 {p[2]:.2f} max {v.max()*fps:.2f} | median video {np.median(dur)/fps:.1f} s")
