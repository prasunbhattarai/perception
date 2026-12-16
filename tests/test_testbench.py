"""Testbench tests (no pytest needed): python tests/test_testbench.py

1. recording format: save -> load round trip; check() accepts a good synthetic recording and reports each broken one
2. run scores on synthetic arrays with known answers (zero error, grasp detection, footprint ratio, coverage)
3. end to end on a converted RGBench recording with its recorded tracks (skipped when bench/recordings lacks it)
"""
import os, shutil, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from perception.testbench import recording as rec
from perception.testbench.metrics import run_scores, FLAG

FAILS = []


def expect(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def synthetic(path, T=5, size=256):
    g = np.linspace(-0.2, 0.2, 20); X, Y = np.meshgrid(g, g)
    V = np.c_[X.ravel(), Y.ravel(), np.full(X.size, 0.002)]
    F = []
    for i in range(19):
        for j in range(19):
            a = i * 20 + j; F += [[a, a + 1, a + 20], [a + 1, a + 21, a + 20]]
    W2C = [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 1.0], [0, 0, 0, 1]]           # camera 1 m above, looking down
    depth = np.full((T, size, size), 0.998, np.float32)
    rgb = np.random.default_rng(0).integers(0, 255, (T, size, size, 3), dtype=np.uint8)
    gp = np.full((T, 1, 3), np.nan, np.float32); gc = np.zeros((T, 1), bool); gc[2:, 0] = True; gp[2:, 0] = V[0]
    rec.save(path, dict(name="synthetic", object_type="tshirt", fps=5.0,
                        camera=dict(K=[500, 500, size / 2, size / 2], W2C=W2C, width=size, height=size), source="test"),
             V, np.array(F), dict(rgb=rgb, depth=depth, gripper_pos=gp, gripper_closed=gc),
             ground_truth=dict(verts=np.repeat(V[None], T, 0).astype(np.float32)))
    return V


def test_format():
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, "ok"); V = synthetic(p)
        r = rec.load(p)
        expect(r.T == 5 and np.allclose(r.V, V, atol=1e-6) and r.ground_truth is not None, "round trip save/load")
        P, W = rec.check(p)
        expect(not P, f"good recording passes check (problems: {P})")
        g = r.grippers(3)
        expect(g[0][1] and np.allclose(g[0][0], V[0], atol=1e-6) and r.grippers(0)[0] == (None, False), "gripper list")
        # broken variants
        cases = {"missing template": lambda q: os.remove(os.path.join(q, "template.obj")),
                 "behind camera": lambda q: _edit_meta(q, lambda m: m["camera"].update(W2C=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -1.0], [0, 0, 0, 1]])),
                 "depth shape": lambda q: _edit_streams(q, lambda s: s.update(depth=s["depth"][:, :10])),
                 "bad K": lambda q: _edit_meta(q, lambda m: m["camera"].update(K=[500, 500]))}
        for name, f in cases.items():
            q = os.path.join(d, name.replace(" ", "_")); shutil.copytree(p, q); f(q)
            P, _ = rec.check(q)
            expect(bool(P), f"check reports '{name}' ({P[:1]})")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _edit_meta(q, f):
    import json
    m = json.load(open(os.path.join(q, "recording.json"))); f(m); json.dump(m, open(os.path.join(q, "recording.json"), "w"))


def _edit_streams(q, f):
    s = dict(np.load(os.path.join(q, "streams.npz"))); f(s); np.savez(os.path.join(q, "streams.npz"), **s)


def test_scores():
    T, N = 6, 50
    rng = np.random.default_rng(1)
    P0 = np.c_[rng.uniform(0, 0.4, (N, 2)), np.zeros(N)]
    pos = np.repeat(P0[None], T, 0).copy()
    pos[-1, :, :2] = P0[:, :2] * 0.5                                            # end: half the size -> area x 0.25
    cov = np.repeat((np.eye(3) * 0.01 ** 2)[None, None], T, 0).repeat(N, 1)       # 1 cm sd
    flags = np.zeros((T, N), int); flags[1:, :20] = FLAG["predicted"]
    gp = np.full((T, 1, 3), np.nan); gc = np.zeros((T, 1), bool); gc[3:, 0] = True; gp[3:, 0] = P0[5] + [0, 0, 0.01]
    S = run_scores(pos, cov, flags, gp, gc, {"coverage95_calibrated": 0.95}, gt=pos.copy())
    expect(abs(S["outcome"]["footprint_ratio"] - 0.25) < 1e-6, f"footprint ratio 0.25 ({S['outcome']['footprint_ratio']})")
    expect(S["grasps"]["n"] == 1 and S["grasps"]["events"][0]["point"] == 5 and S["grasps"]["events"][0]["hidden_before"],
           "grasp onset found at the right point, hidden before")
    expect(not S["grasps"]["events"][0]["risky"], "1 cm sd grasp is not risky (threshold 3 cm)")
    expect(abs(S["uncertainty"]["hidden_sd_cm_median"] - 1.0) < 1e-6, "hidden 1-sd radius 1.0 cm")
    # pooled vs per-frame summary: frame 1 has 1 hidden point (1 cm), frame 2 has 3 (3 cm)
    fl = np.zeros((3, 4), np.int8); fl[1, 0] = FLAG["predicted"]; fl[2, :3] = FLAG["predicted"]
    cv = np.zeros((3, 4, 3, 3)); cv[1, 0] = np.eye(3) * 1e-4; cv[2, :3] = np.eye(3) * 9e-4
    U = run_scores(np.random.default_rng(0).normal(size=(3, 4, 3)), cv, fl, np.zeros((3, 1, 3)), np.zeros((3, 1), bool),
                   {})["uncertainty"]
    expect(abs(U["hidden_sd_cm"] - 3.0) < 1e-6 and abs(U["hidden_sd_cm_median"] - 2.0) < 1e-6,
           f"pooled hidden sd weighs every hidden point (3.0 cm) vs per-frame median (2.0 cm): got {U['hidden_sd_cm']}, "
           f"{U['hidden_sd_cm_median']}")
    expect(S["ground_truth"]["err_all_cm"] == 0 and S["ground_truth"]["hidden_coverage95"] == 1.0, "zero error, full coverage")
    expect(abs(S["visibility"]["mean_hidden_share"] - 0.4) < 1e-9, "hidden share 0.4")
    cov2 = cov * 1e-6                                                             # tiny covariance + 1 cm error -> outside
    S2 = run_scores(pos + [0.01, 0, 0], cov2, flags, gp, gc, {}, gt=pos)
    expect(S2["ground_truth"]["hidden_coverage95"] == 0.0 and abs(S2["ground_truth"]["err_all_cm"] - 1.0) < 1e-9,
           "overconfident estimate detected against truth")


def test_end_to_end():
    p = os.path.join(ROOT, "bench", "recordings", "green_tshirt_fold_2025-07-28-18-21-20")
    if not (rec.is_recording(p) and os.path.exists(os.path.join(p, "tracks.npz"))):
        print("SKIP end to end (convert with: perception convert rgbench green_tshirt_fold_2025-07-28-18-21-20)"); return
    from perception.testbench.runner import run, load_report
    from perception.sdk import DeformableTracker, LEGACY_V1
    d = tempfile.mkdtemp(); d0 = tempfile.mkdtemp()
    out0 = run(p, d0, recorded_tracks=True, viewer=False, log=lambda *a: None)     # v2 defaults (hidden model, silhouette)
    e0 = np.load(os.path.join(out0, "estimates.npz")); R0 = load_report(out0)
    expect(np.isfinite(e0["positions"][e0["flags"] < 3]).all() and R0["scores"]["honesty"]["reobservations"] > 0,
           "v2 defaults run end to end (finite estimates, honesty check)")
    shutil.rmtree(d0, ignore_errors=True)
    legacy_init = DeformableTracker.__init__                                         # numbers below: v1 pipeline
    DeformableTracker.__init__ = lambda self, *a, **k: legacy_init(self, *a, **{**k, **LEGACY_V1})
    try:
        out = run(p, d, recorded_tracks=True, viewer=False, log=lambda *a: None)
        R = load_report(out); S = R["scores"]
        e = np.load(os.path.join(out, "estimates.npz"))
        expect(e["positions"].shape == (49, 225, 3) and set(np.unique(e["flags"])) <= {0, 1, 2, 3}, "estimates saved")
        h = S["honesty"]
        expect(h.get("events") == "claims" and h.get("reobservations") == 148 and h.get("target") == 0.88
               and abs(h.get("coverage95_calibrated") - 0.8986) < 1e-3 and abs(h.get("calibration_scale") - 11.382) < 1e-2,
               f"duration-shaped calibration = offline replay (studies/sdk_calib_tau.py, s0 14, beta 0.65, gamma 0.075, "
               f"target 0.88: 148, 0.899, 11.382; got {h.get('reobservations')}, {h.get('coverage95_calibrated')}, "
               f"{h.get('calibration_scale')})")
        from perception.testbench import runner as RN
        from perception.sdk import DeformableTracker
        orig = DeformableTracker.__init__
        DeformableTracker.__init__ = lambda self, *a, **k: orig(self, *a, **{**k, "cal_events": "accepted"})
        try:
            d2 = tempfile.mkdtemp(); out2 = RN.run(p, d2, recorded_tracks=True, viewer=False, log=lambda *a: None)
            h2 = load_report(out2)["scores"]["honesty"]
            expect(h2["reobservations"] == 114 and abs(h2["coverage95_calibrated"] - 0.9474) < 1e-3,
                   f"cal_events='accepted' reproduces the old honesty check (114, 0.947; got {h2['reobservations']}, "
                   f"{h2['coverage95_calibrated']})")
            e2 = np.load(os.path.join(out2, "estimates.npz"))
            expect(np.allclose(np.nan_to_num(e2["positions"]), np.nan_to_num(e["positions"]), atol=1e-3),
                   "calibration rule does not change positions")
        finally:
            DeformableTracker.__init__ = orig; shutil.rmtree(d2, ignore_errors=True)
        expect(R["info"]["validated"] and S["grasps"]["n"] >= 1, "validated T-shirt run with grasps")
        expect(os.path.exists(os.path.join(out, "report.md")), "report.md written")
    finally:
        DeformableTracker.__init__ = legacy_init
        shutil.rmtree(d, ignore_errors=True)


def test_sdk_inputs():
    """Review fixes (4 Dec): missing depth (0) is no observation; a closed gripper with unknown position holds."""
    from perception.sdk.geometry import Frames
    from perception.sdk import DeformableTracker
    W2C = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 1.0], [0, 0, 0, 1.]])
    g = np.stack(np.meshgrid(np.linspace(-.2, .2, 20), np.linspace(-.2, .2, 20)), -1).reshape(-1, 2)
    V = np.c_[g, np.full(len(g), 0.01)]
    fr = Frames(V, W2C, 600, 600, 320, 240)
    d = np.full((480, 640), 0.99, np.float32); d[240, 320] = 0.0
    out = fr.backproject(np.array([[320., 240.], [100., 100.]]), d)
    expect(np.isnan(out[0]).all() and np.isfinite(out[1]).all(), "depth 0 = no observation")
    F = np.array([[i * 20 + j, i * 20 + j + 1, (i + 1) * 20 + j] for i in range(19) for j in range(19)])
    tr = DeformableTracker(V, F, (600, 600, 320, 240), W2C, n_particles=100)
    tr._g_last = np.zeros((2, 3)); tr._g_known = np.zeros(2, bool)
    gpos, f = tr._grippers([((0.05, 0.0, 0.02), True), (None, True)])
    expect(f.tolist() == [True, False], "closed gripper with position attaches; never-located one stays unattached")
    g2, f2 = tr._grippers([(None, True), (None, False)])
    expect(f2.tolist() == [True, False] and np.allclose(g2[0], gpos[0]), "closed gripper, position lost: holds last position")
    _, f3 = tr._grippers([((0.05, 0.0, np.nan), True), (None, False)])
    expect(f3[0], "NaN position counts as unknown (holds)")


def test_live():
    """Live mode, headless: same estimates as the batch runner; --drop-late skips frames like a real camera."""
    p = os.path.join(ROOT, "bench", "recordings", "green_tshirt_fold_2025-07-28-18-21-20")
    if not (rec.is_recording(p) and os.path.exists(os.path.join(p, "tracks.npz"))):
        print("SKIP live"); return
    from perception.testbench.live import live
    from perception.testbench.runner import run, load_report
    d1, d2 = tempfile.mkdtemp(), tempfile.mkdtemp()
    try:
        import torch                                  # GPU run-to-run noise (~0.5 mm batch vs batch with the hidden-state
        det = torch.are_deterministic_algorithms_enabled()   # model on) -> compare in deterministic mode: must be exact
        torch.use_deterministic_algorithms(True)
        try:
            a = run(p, d1, recorded_tracks=True, viewer=False, log=lambda *a: None)
            b = live(p, fast=True, save=True, out=d2, headless=True, recorded_tracks=True, log=lambda *a: None)
        finally:
            torch.use_deterministic_algorithms(det)
        ea, eb = np.load(os.path.join(a, "estimates.npz")), np.load(os.path.join(b, "estimates.npz"))
        dmax = float(np.nanmax(np.abs(ea["positions"] - eb["positions"])))
        expect(dmax < 1e-6, f"live (headless) = batch runner, deterministic mode (max diff {dmax * 1000:.4f} mm)")
        Ra, Rb = load_report(a), load_report(b)
        expect([e["frame"] for e in Ra["scores"]["grasps"]["events"]] == [e["frame"] for e in Rb["scores"]["grasps"]["events"]],
               "live and batch find the same grasps")
    finally:
        shutil.rmtree(d1, ignore_errors=True); shutil.rmtree(d2, ignore_errors=True)
    q = os.path.join(ROOT, "bench", "recordings", "Tshirt_00564_000076")
    if not rec.is_recording(q):
        print("SKIP drop-late"); return
    d3 = tempfile.mkdtemp()
    try:
        c = live(q, speed=20.0, save=True, out=d3, headless=True, drop_late=True, log=lambda *a: None)
        R = load_report(c); e = np.load(os.path.join(c, "estimates.npz")); fi = e["frame_index"]
        T = rec.load(q).T
        expect(R["info"]["frames_dropped"] > 0 and fi[0] == 0 and fi[-1] == T - 1 and (np.diff(fi) > 0).all()
               and R["info"]["frames"] + R["info"]["frames_dropped"] == T,
               f"drop-late at 20x: {R['info']['frames']} processed, {R['info']['frames_dropped']} dropped of {T}")
        expect(all(ev["frame"] in set(fi.tolist()) for ev in R["scores"]["grasps"]["events"]),
               "grasp frames refer to processed recording frames")
    finally:
        shutil.rmtree(d3, ignore_errors=True)


if __name__ == "__main__":
    test_format(); test_scores(); test_sdk_inputs(); test_end_to_end(); test_live()
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED'}")
    sys.exit(1 if FAILS else 0)
