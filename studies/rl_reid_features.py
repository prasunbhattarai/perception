"""RL research R6 (4 Dec 2026): forecast-INDEPENDENT evidence for the observation gate — visual re-identification.

R5: correct observations far from the forecast are worth ~3% and cannot be told from wrong ones by forecast-based
features. Here, for every tracker report, two appearance features computed from the rendered video the tracker saw
(step2_render.render_video, deterministic per garment):
  ncc_query  normalised cross-correlation (RGB, 11x11 patch) between the patch at the report and the patch at the
             point's query location in the protocol's first frame; best over +-2 px shifts
  ncc_prev   the same against the patch at the point's report one stored frame earlier (0 if not reported then)
Aligned with the TAPNext++ pattern-texture replay files (studies/results/step2/tapnextpp__<name>__pattern__<prot>.npz:
xy (frames from t0, Q, 2)). Cached per garment in studies/results/rl_reid/<name>.npz (resumable).
Usage: python -I studies/rl_reid_features.py [n_garments]
"""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
from perception.data import vr

STEP2 = os.path.join(ROOT, "studies", "results", "step2")
OUT = os.path.join(ROOT, "studies", "results", "rl_reid")
R, SH = 5, 2          # patch half-size (11x11), shift search +-2 px


def patch(img, x, y, r=R):
    H, W, _ = img.shape
    xi, yi = int(round(x)), int(round(y))
    if xi - r < 0 or yi - r < 0 or xi + r >= W or yi + r >= H:
        return None
    return img[yi - r:yi + r + 1, xi - r:xi + r + 1].astype(np.float32).ravel()


def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 1e-6 else 0.0


def best_ncc(img, x, y, ref):
    best = -1.0
    for dx in range(-SH, SH + 1):
        for dy in range(-SH, SH + 1):
            p = patch(img, x + dx, y + dy)
            if p is not None:
                best = max(best, ncc(p, ref))
    return best


def garment(name, video):
    out = {}
    for prot in ("mid", "start"):
        f = os.path.join(STEP2, f"tapnextpp__{name}__pattern__{prot}.npz")
        if not os.path.exists(f):
            continue
        tr = np.load(f); xy, vis, t0 = tr["xy"], tr["vis"].astype(bool), int(tr["t0"])
        Tk, Q = vis.shape
        frame = lambda k: video["rgb"][video["stored"][t0 + k]]
        ref = [patch(frame(0), *xy[0, j]) for j in range(Q)]
        q = np.zeros((Tk, Q), np.float32); pv = np.zeros((Tk, Q), np.float32)
        for k in range(1, Tk):
            img = frame(k); prev = frame(k - 1)
            for j in np.flatnonzero(vis[k] & np.isfinite(xy[k]).all(1)):
                x, y = xy[k, j]
                if ref[j] is not None:
                    q[k, j] = best_ncc(img, x, y, ref[j])
                if vis[k - 1, j] and np.isfinite(xy[k - 1, j]).all():
                    pp = patch(prev, *xy[k - 1, j])
                    if pp is not None:
                        pv[k, j] = best_ncc(img, x, y, pp)
        out[f"ncc_query_{prot}"] = q; out[f"ncc_prev_{prot}"] = pv
    return out


def main(n):
    from step2_render import render_video
    os.makedirs(OUT, exist_ok=True)
    d = vr.load("dev")
    names = [str(x) for x in d["names"]][:n]
    for name in names:
        fn = os.path.join(OUT, f"{name}.npz")
        if os.path.exists(fn):
            continue
        t = time.time()
        video = render_video(name, "pattern")
        out = garment(name, video)
        np.savez_compressed(fn, **out)
        print(f"{name}: {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10_000)
