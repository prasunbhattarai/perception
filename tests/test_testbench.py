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
    d = tempfile.mkdtemp()
    try:
        out = run(p, d, recorded_tracks=True, viewer=False, log=lambda *a: None)
        R = load_report(out); S = R["scores"]
        e = np.load(os.path.join(out, "estimates.npz"))
        expect(e["positions"].shape == (49, 225, 3) and set(np.unique(e["flags"])) <= {0, 1, 2, 3}, "estimates saved")
        h = S["honesty"].get("coverage95_calibrated")
        expect(h is not None and 0.85 <= h <= 1.0, f"honesty coverage plausible ({h})")
        expect(R["info"]["validated"] and S["grasps"]["n"] >= 1, "validated T-shirt run with grasps")
        expect(os.path.exists(os.path.join(out, "report.md")), "report.md written")
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    test_format(); test_scores(); test_end_to_end()
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED'}")
    sys.exit(1 if FAILS else 0)
