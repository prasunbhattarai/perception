"""SDK example: run DeformableTracker on a recorded RGBench real robot fold, with the REAL TAPNext++ tracker running
online frame by frame, and write an overlay video (estimated points over the RGB frames: green = observed this frame,
red = predicted / hidden) plus a JSON summary.

Inputs (made by studies/real/build_rgbench.py): studies/results/real/<seq>_meta.json, _video.npz, _episode.npz;
the garment mesh from data_dl/rgbench. Needs the TAPNext++ checkpoint (third_party/checkpoints/tapnextpp_ckpt.pt).
Usage: python -I examples/sdk_rgbench_demo.py [sequence]
"""
import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies", "real")]
import numpy as np
import cv2

SEQ = "green_tshirt_fold_2025-07-28-18-21-20"
OUT = os.path.join(ROOT, "studies", "results", "real")


def main(seq=SEQ):
    import rgbench_io as io
    from build_rgbench import INIT
    from perception.sdk import DeformableTracker
    meta = json.load(open(os.path.join(OUT, f"{seq}_meta.json")))
    video = dict(np.load(os.path.join(OUT, f"{seq}_video.npz"))); ep = np.load(os.path.join(OUT, f"{seq}_episode.npz"))   # video loaded once: indexing a compressed npz re-decompresses on every access
    V, F = io.read_obj(io.mesh_path(meta["garment"]))
    K = (meta["f"], meta["f"], meta["cu"], meta["cv"])
    tr = DeformableTracker(V + INIT, F, K, np.array(meta["W2C"]), preset="tshirt", session=seq)
    gpos, gflag = ep["gpos"][0].astype(np.float64), ep["gflag"][0]
    S = meta["size"]
    vw = cv2.VideoWriter(os.path.join(OUT, f"{seq}_sdk_overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 4, (S, S))
    times = []
    for k in range(int(meta["frames"])):
        grips = [(tr.frames.to_table(gpos[k, h]) if gflag[k, h] else None, bool(gflag[k, h])) for h in range(gpos.shape[1])]
        t0 = time.time()
        out = tr.step(video["rgb"][k], video["depth"][k], grips, mask=video["mask"][k])
        times.append(time.time() - t0)
        img = cv2.cvtColor(video["rgb"][k], cv2.COLOR_RGB2BGR)
        est = out.positions[tr.nodes]
        _, uv = tr.frames.project(est)
        for (u, v), o in zip(uv, out.observed[tr.nodes]):
            if np.isfinite(u) and 0 <= u < S and 0 <= v < S:
                cv2.circle(img, (int(u), int(v)), 3, (0, 200, 0) if o else (0, 0, 230), -1)
        vw.write(img)
    vw.release()
    summary = dict(sequence=seq, frames=int(meta["frames"]), tracked=int(len(tr.nodes)),
                   ms_per_frame_median=float(np.median(times[1:]) * 1000), honesty=tr.honesty_report())
    json.dump(summary, open(os.path.join(OUT, f"{seq}_sdk_demo.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
