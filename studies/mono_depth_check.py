"""9 Dec 2026: can monocular depth (Depth Anything V2 Small, Apache-2.0) replace the depth camera our pipeline assumes?
Our replay observations back-project tracker pixels with the RENDERED (perfect) depth (studies/step2_trackers.cmd_obs),
so every benchmark number so far assumes a perfect RGB-D camera. Quick quality check on rendered dev videos: on
cloth pixels, fit the model's relative output to true depth with an affine map on inverse depth
  (a) per frame, using the truth (ORACLE scale: best case)
  (b) fixed per video from frame 0 (one calibration at the start), then applied to all frames
and report depth error in spacings (1 spacing ~ 4 cm; camera ~30 spacings above the table; our current tracking error
~0.55 spacings). Usage: python -I studies/mono_depth_check.py [n_videos]
"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np, torch
from step2_render import render_video
CK = os.path.join(ROOT, "third_party", "checkpoints", "depth_anything_v2_small")


def model():
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    return AutoImageProcessor.from_pretrained(CK), AutoModelForDepthEstimation.from_pretrained(CK).to("cuda").eval()


@torch.no_grad()
def predict(proc, net, rgb):
    x = proc(images=list(rgb), return_tensors="pt").to("cuda")
    out = net(**x).predicted_depth                              # relative inverse depth (disparity-like)
    return torch.nn.functional.interpolate(out[:, None], size=rgb.shape[1:3], mode="bicubic")[:, 0].cpu().numpy()


def fit(d, z):
    A = np.c_[d, np.ones_like(d)]; return np.linalg.lstsq(A, 1.0 / z, rcond=None)[0]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    names = [str(x) for x in np.load(os.path.join(ROOT, "experiments", "vr", "dev.npz"))["names"]][:n]
    proc, net = model(); res = []
    for nm in names:
        v = render_video(nm, "pattern"); st = v["stored"]
        fr = st[np.linspace(0, len(st) - 1, 8).astype(int)]
        D = np.concatenate([predict(proc, net, v["rgb"][fr[i:i + 4]]) for i in range(0, len(fr), 4)])
        m0 = np.isfinite(v["depth"][fr[0]]); c0 = fit(D[0][m0], v["depth"][fr[0]][m0])
        for j, f in enumerate(fr):
            z = v["depth"][f]; m = np.isfinite(z)
            co = fit(D[j][m], z[m])
            for tag, c in (("oracle", co), ("fixed", c0)):
                zp = 1.0 / np.clip(c[0] * D[j][m] + c[1], 1e-6, None)
                e = np.abs(zp - z[m])
                res.append(dict(video=nm, frame=int(f), k=j, fit=tag, med=float(np.median(e)), p90=float(np.percentile(e, 90)),
                                relief=float(np.percentile(z[m], 95) - np.percentile(z[m], 5))))
        print(nm, " ".join(f"{r['fit'][0]}{r['k']}:{r['med']:.2f}" for r in res if r["video"] == nm), flush=True)
        del v
    for tag in ("oracle", "fixed"):
        R = [r for r in res if r["fit"] == tag]
        print(f"{tag}: depth error median {np.median([r['med'] for r in R]):.2f} spacings, p90 {np.median([r['p90'] for r in R]):.2f}; "
              f"cloth relief (p95-p5 of true depth) {np.median([r['relief'] for r in R]):.2f}")
    json.dump(res, open(os.path.join(ROOT, "studies", "results", "mono_depth_check.json"), "w"), indent=1)
