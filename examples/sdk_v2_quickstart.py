"""SDK v2 quick start: whole-garment tracking of a recording, task outputs, Rerun file.

    python examples/sdk_v2_quickstart.py bench/recordings/Tshirt_00074_000013 [--rrd out.rrd]

Uses the recording's camera calibration, template and gripper stream; prints per-frame status, then the honesty
report, the keypoints and the layer statistics of the last frame. With ground truth (simulated recordings) it also
prints the whole-mesh error.
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("recording"); ap.add_argument("--rrd", default=None)
    ap.add_argument("--start-only", action="store_true", help="track first-frame-visible points only")
    a = ap.parse_args()
    from perception.testbench import recording as rec_io
    from perception.sdk import DeformableTracker
    from perception.tasks import tshirt_keypoints, KeypointTracker, TemplateDeformer, layer_map, layer_stats
    r = rec_io.load(a.recording); s = r.streams
    tr = DeformableTracker(r.V, r.F, r.K, r.W2C, session=r.name, whole_object=not a.start_only, capacity=r.T + 2)
    kt = None; rr = None
    if a.rrd:
        from perception.export.rerun_log import RerunLogger
        rr = RerunLogger("perception-quickstart", save_path=a.rrd, fps=float(r.meta["fps"]))
        rr.log_setup(r.V, r.F, r.K, r.W2C, s["rgb"].shape[2:0:-1], pidx=tr.pidx)
    err = []
    for k in range(r.T):
        t0 = time.perf_counter()
        out = tr.step(s["rgb"][k], s["depth"][k], r.grippers(k), mask=s["mask"][k] if "mask" in s else None)
        ms = 1000 * (time.perf_counter() - t0)
        if kt is None:
            kt = KeypointTracker(tr.pidx, tr.V, tshirt_keypoints(tr.V, tr.F), F=tr.F)
        kps = kt.step(out)
        if rr is not None:
            rr.log_frame(k, out, rgb=s["rgb"][k], grippers=r.grippers(k), keypoints=kps, honesty=tr.honesty_report())
        if r.ground_truth is not None and k > 0:
            err.append(float(np.linalg.norm(tr.mesh(out) - r.ground_truth["verts"][k], axis=1).mean() * 100))
        if k % 10 == 0:
            n = {f: int((out.flags == f).sum()) for f in ("observed", "predicted", "never_seen")}
            print(f"frame {k:3d}: {ms:5.0f} ms  {n}" + (f"  whole-mesh error {err[-1]:.2f} cm" if err else ""))
    if rr is not None:
        rr.close(); print("wrote", a.rrd)
    print("honesty:", {k: v for k, v in tr.honesty_report().items() if k != "note"})
    print("keypoints (last frame):")
    for n, d in kps.items():
        print(f"  {n:18s} sigma {d['sigma_cm']:5.1f} cm  {'visible' if d['visible'] else 'hidden'}")
    Vd = TemplateDeformer(tr.V, tr.F, tr.pidx)(out.positions)
    print("layers (last frame):", layer_stats(layer_map(Vd, tr.F, tr.V)))
    if err:
        print(f"whole-mesh mean error over the run: {np.mean(err):.2f} cm (ground truth)")


if __name__ == "__main__":
    main()
