"""SDK equivalence test (SDK_DESIGN.md item 5): the streaming SDK must reproduce the research pipeline on a recorded
real fold (RGBench), frame by frame.

Research side: studies/real/eval_rgbench.config(seq) through harness.runner.run (whole sequence, Replay observations).
SDK side:      DeformableTracker fed one frame at a time with the same recorded RGB-D video, the same recorded
               TAPNext++ output (ReplayPointTracker, so the comparison does not depend on tracker nondeterminism) and the
               robot grippers converted to metres.
Both run with PyTorch deterministic algorithms (repeat runs are then bit-identical; see research/CONTINUATION.md §7).
Two checks:
  strict   the SDK is given the research episode's exact stored arrays (float32 template, geodesics, grippers, tracker
           observations): positions must be identical up to the floating-point round trip the test itself does when it
           converts SDK output from metres back to spacings (measured 1.8e-15; tolerance 1e-12) -> same logic.
  native   the SDK computes everything itself in float64 from the mesh, camera and tracker pixels: inputs then differ
           from the stored float32 ones by ~1e-6 spacings and the nonlinear filter amplifies that over the sequence
           (measured: 3e-6 at frame 1 growing to 0.004 spacings = 0.17 mm at frame 47); pass if < 0.01 spacings.
Usage (from the repository root, with .venv): CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m tests.test_sdk [sequence]
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies"), os.path.join(ROOT, "studies", "real")]
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False

SEQ = "green_tshirt_fold_2025-07-28-18-21-20"
OUT = os.path.join(ROOT, "studies", "results", "real")
TOL = 1e-2


def research(seq):
    import eval_rgbench as E
    from perception import metrics
    from perception.harness.runner import run
    est = {}
    orig = metrics.Recorder.frame

    def frame(self, t, m, cov, truth, vis):
        est[t] = np.array(m, copy=True)
        return orig(self, t, m, cov, truth, vis)
    metrics.Recorder.frame = frame
    try:
        run(E.config(seq))
    finally:
        metrics.Recorder.frame = orig
    return est


def sdk(seq, strict=False):
    import rgbench_io as io
    from build_rgbench import INIT
    from perception.sdk import DeformableTracker, ReplayPointTracker, LEGACY_V1
    meta = json.load(open(os.path.join(OUT, f"{seq}_meta.json")))
    video = dict(np.load(os.path.join(OUT, f"{seq}_video.npz"))); ep = np.load(os.path.join(OUT, f"{seq}_episode.npz"))   # video loaded once: indexing a compressed npz re-decompresses on every access
    obs = np.load(os.path.join(OUT, f"tapnextpp__{seq}__real__start_obs.npz"))
    V, F = io.read_obj(io.mesh_path(meta["garment"]))
    tr = DeformableTracker(V + INIT, F, (meta["f"], meta["f"], meta["cu"], meta["cv"]), np.array(meta["W2C"]),
                           point_tracker=ReplayPointTracker(obs["xy"], obs["vis"]), session=seq, **LEGACY_V1)
    gpos, gflag = ep["gpos"][0].astype(np.float64), ep["gflag"][0]
    if strict:                                         # use the research episode's stored float32 inputs verbatim
        tr.X0_all = ep["X"][0, 0].astype(np.float64); tr.geo = ep["geo"][0].astype(np.float64)
        Pst = obs["P"]
        tr.frames.backproject = lambda xy, depth, _P=Pst, _tr=tr: _P[_tr.k].astype(np.float64)
        def grips_exact(grippers, _tr=tr):
            k = max(_tr.k, 0); g = np.empty((gpos.shape[1], 3)); f = np.zeros(gpos.shape[1], bool)
            for h in range(gpos.shape[1]):
                if gflag[k, h]:
                    _tr._g_last[h] = gpos[k, h]; f[h] = True
                g[h] = _tr._g_last[h]
            return g, f
        tr._grippers = grips_exact
    est = {}
    for k in range(int(meta["frames"])):
        grips = [(tr.frames.to_table(gpos[k, h]) if gflag[k, h] else None, bool(gflag[k, h])) for h in range(gpos.shape[1])]
        out = tr.step(video["rgb"][k], video["depth"][k], grips, mask=video["mask"][k])
        if k > 0:
            est[k] = tr.frames.to_filter(out.positions[tr.nodes])
    return est, tr, obs["nodes_global"]


def main(seq=SEQ):
    a = research(seq)
    res = {"sequence": seq}
    ok = True
    for mode, tol in (("strict", 1e-12), ("native", TOL)):   # strict: only the test's own metres<->spacing round trip (~1e-15)
        b, tr, nodes = sdk(seq, strict=(mode == "strict"))
        same_nodes = np.array_equal(tr.nodes, nodes)
        diffs = [float(np.abs(a[t] - b[t]).max()) for t in sorted(a) if t in b]
        m_ok = same_nodes and len(diffs) == len(a) and max(diffs) <= tol
        ok &= m_ok
        res[mode] = dict(frames=len(diffs), same_tracked_particles=bool(same_nodes), max_abs_diff_spacings=max(diffs),
                         tolerance=tol, result="PASS" if m_ok else "FAIL")
    res["honesty_report_native"] = tr.honesty_report()
    res["result"] = "PASS" if ok else "FAIL"
    print(json.dumps(res, indent=1))
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:]) else 1)
