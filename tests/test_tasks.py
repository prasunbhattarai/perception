"""Task-output tests (no pytest needed): python -m tests.test_tasks

1. keypoints on a synthetic flat T-shirt, under rotations and a mirror flip (left/right swap with the mirror)
2. template deformation: rigid motion reproduced exactly; a half fold reproduced from its particles
3. layer map / coverage / fold line on a sheet folded in half; coverage of the flat template = 1
4. predicates on synthetic sleeve-folded / sleeve-tucked / folded-in-half T-shirts
5. grasp candidates (top layer, normal up) and point risk
6. monitor: conformal threshold arithmetic, empirical false-alarm rate on i.i.d. synthetic runs, alerts, save/load
7. real data (skipped when bench/ lacks it): keypoint placement and tracking error on two VR-Folding runs
"""
import os, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from perception.tasks import (tshirt_keypoints, extreme_keypoints, KeypointTracker, TemplateDeformer, Grid, layer_map,
                              layer_stats, coverage, flatness, fold_line, iou_with_target, tshirt_predicates,
                              grasp_candidates, point_risk, UncertaintyMonitor, conformal_threshold, windowed)


def fps(P, m):
    """Farthest-point sampling (as perception.sdk.geometry.fps; local so the test does not import torch)."""
    idx = [0]; d = np.linalg.norm(P - P[0], axis=1)
    for _ in range(m - 1):
        i = int(d.argmax()); idx.append(i); d = np.minimum(d, np.linalg.norm(P - P[i], axis=1))
    return np.array(idx)

FAILS = []


def expect(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def grid_mesh(inside, lo=(-0.5, -0.4), hi=(0.5, 0.35), h=0.01):
    """Triangulated 1 cm grid of the cells whose 4 corners satisfy inside(x, y)."""
    xs, ys = np.arange(lo[0], hi[0] + 1e-9, h), np.arange(lo[1], hi[1] + 1e-9, h)
    X, Y = np.meshgrid(xs, ys); nx = len(xs)
    ok = inside(X, Y).ravel()
    F = []
    for j in range(len(ys) - 1):
        for i in range(nx - 1):
            a = j * nx + i; q = [a, a + 1, a + nx, a + nx + 1]
            if ok[q].all():
                F += [[a, a + 1, a + nx + 1], [a, a + nx + 1, a + nx]]
    F = np.array(F); used = np.unique(F); remap = -np.ones(len(ok), int); remap[used] = np.arange(len(used))
    V = np.c_[X.ravel(), Y.ravel(), np.full(X.size, 0.002)][used]
    return V, remap[F]


def tshirt_mesh():
    e = 1e-9
    return grid_mesh(lambda x, y: ((np.abs(x) <= 0.25 + e) & (y >= -0.35 - e) & (y <= 0.30 + e)) |
                     ((np.abs(x) <= 0.45 + e) & (y >= 0.10 - e) & (y <= 0.30 + e)))


EXPECT = {"collar": (0, 0.30), "hem_centre": (0, -0.35), "left_sleeve_end": (-0.45, 0.30),
          "right_sleeve_end": (0.45, 0.30), "left_shoulder": (-0.25, 0.30), "right_shoulder": (0.25, 0.30),
          "left_armpit": (-0.25, 0.10), "right_armpit": (0.25, 0.10), "left_hem_corner": (-0.25, -0.35),
          "right_hem_corner": (0.25, -0.35)}


def test_keypoints():
    V, F = tshirt_mesh()
    for ang, mirror in ((0, False), (37, False), (145, False), (270, False), (61, True)):
        a = np.radians(ang); R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        M = np.diag([-1.0, 1, 1]) if mirror else np.eye(3)
        W = V @ (R @ M).T + [0.3, -0.2, 0]
        kp = tshirt_keypoints(W, F[:, ::-1] if mirror else F)
        err = {}
        for k, xy in EXPECT.items():
            kk = k.replace("left", "@").replace("right", "left").replace("@", "right") if mirror else k
            err[k] = np.linalg.norm(V[kp[kk], :2] - xy)            # compare in the unrotated template
        worst = max(err, key=err.get)
        expect(err[worst] < 0.035, f"T-shirt keypoints at rotation {ang} deg{' + mirror' if mirror else ''}: worst "
               f"{worst} {err[worst] * 100:.1f} cm off (< 3.5 cm)")
    ek = extreme_keypoints(V)
    expect(len(ek) == 4 and len(set(ek.values())) == 4, "extreme_keypoints: 4 distinct OBB corners")


def fold_half(V, x0=0.0, h=0.01):
    """Fold the part x > x0 over onto x < x0 (rotation about the line x = x0), `h` above."""
    W = V.copy(); m = V[:, 0] > x0
    W[m, 0] = 2 * x0 - V[m, 0]; W[m, 2] = V[m, 2] + h
    return W


def test_deform_and_layers():
    V, F = grid_mesh(lambda x, y: (np.abs(x) <= 0.2 + 1e-9) & (np.abs(y) <= 0.3 + 1e-9), (-0.2, -0.3), (0.2, 0.3))
    pidx = fps(V, 225)
    D = TemplateDeformer(V, F, pidx)
    a = 0.7; R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    W = V @ R.T + [0.1, 0.05, 0.03]
    expect(np.abs(D(W[pidx]) - W).max() < 1e-6, "deform_template reproduces a rigid motion exactly")
    pos = W[pidx].copy(); pos[:20] = np.nan
    expect(np.isfinite(D(pos)).all() and np.abs(D(pos) - W).max() < 1e-6, "deform_template: NaN particles skipped")
    G = fold_half(V)
    Vd = D(G[pidx]); e = np.linalg.norm(Vd - G, axis=1)
    expect(np.median(e) < 0.002 and np.percentile(e, 95) < 0.02,
           f"half fold from 225 particles: vertex error median {np.median(e) * 100:.2f} cm, p95 {np.percentile(e, 95) * 100:.2f} cm")
    expect(abs(coverage(V, F, V0=V)[0] - 1) < 1e-9, "coverage of the flat template = 1.0")
    cv = coverage(G, F, V0=V)[0]
    expect(abs(cv - 0.5) < 0.04, f"coverage of the half fold = {cv:.3f} (0.5)")
    lm = layer_map(G, F, V); st = layer_stats(lm)
    expect(st["max_layers"] == 2 and st["frac2"] > 0.9, f"half fold layer map: max 2 layers, 2 layers over {st['frac2']:.0%} of the area")
    lmf = layer_map(V, F, V)
    expect(layer_stats(lmf)["max_layers"] == 1, "flat sheet: 1 layer everywhere")
    lmz = layer_map(G, F, V, method="z")
    expect(layer_stats(lmz)["frac2"] > 0.9, "half fold layer map (height-gap method): 2 layers")
    expect(flatness(lmf)["height_sd_cm"] < 1e-6, "flat sheet: height sd 0")
    fl = fold_line(G, F, V, body_axis0=np.array([0.0, 1.0]))
    expect(fl["folded"] and abs(fl["point"][0]) < 0.01 and fl["angle_to_body_axis_deg"] < 3,
           f"fold line recovered: x = {fl['point'][0] * 100:.2f} cm (0), angle to body axis {fl['angle_to_body_axis_deg']:.1f} deg (0)")
    G2 = fold_half(V @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]).T)          # template turned 90 deg, fold across
    G2 = G2 @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]).T
    fl2 = fold_line(G2, F, V, body_axis0=np.array([0.0, 1.0]))
    expect(fl2["folded"] and abs(fl2["angle_to_body_axis_deg"] - 90) < 3, f"fold across the body axis: {fl2['angle_to_body_axis_deg']:.1f} deg (90)")
    expect(not fold_line(V, F, V)["folded"], "flat sheet: no fold line")
    a2 = 1.1; R2 = np.array([[np.cos(a2), -np.sin(a2), 0], [np.sin(a2), np.cos(a2), 0], [0, 0, 1]])
    iou, ang, _ = iou_with_target(G @ R2.T + [0.2, 0.1, 0], F, G)
    expect(iou > 0.9, f"IoU after rigid alignment of a rotated + shifted copy: {iou:.3f} (> 0.9)")
    expect(iou_with_target(V, F, G)[0] < 0.6, "IoU flat vs half-folded < 0.6")
    return V, F, G, pidx, D


def _gauss(kp, Vd, sd=0.003):
    return {k: dict(vid=v, position=Vd[v], covariance=sd ** 2 * np.eye(3)) for k, v in kp.items()}


def test_predicates():
    V, F = tshirt_mesh()
    kp, fr = tshirt_keypoints(V, F, return_frame=True)
    P = tshirt_predicates(V, F, V, _gauss(kp, V), fr)
    expect(all(P[k] < 0.05 for k in P), f"flat T-shirt: all predicates ~0 ({ {k: round(v, 2) for k, v in P.items()} })")
    S = fold_half(V, x0=0.25)                                                       # right sleeve folded onto the torso
    P = tshirt_predicates(S, F, V, _gauss(kp, S), fr)
    expect(P["right_sleeve_folded_in"] > 0.95 and P["right_sleeve_tucked_under"] < 0.05 and P["left_sleeve_folded_in"] < 0.05,
           f"right sleeve folded in: P = {P['right_sleeve_folded_in']:.2f}, tucked {P['right_sleeve_tucked_under']:.2f}")
    U = S.copy(); m = V[:, 0] > 0.25; U[~m, 2] += 0.012; U[m, 2] = 0.002            # ... and pushed under instead
    P = tshirt_predicates(U, F, V, _gauss(kp, U), fr)
    expect(P["right_sleeve_tucked_under"] > 0.95 and P["right_sleeve_folded_in"] < 0.05,
           f"right sleeve tucked under: P = {P['right_sleeve_tucked_under']:.2f}")
    P = tshirt_predicates(U, F, V, _gauss(kp, U, sd=0.02), fr)
    expect(0.05 < P["right_sleeve_tucked_under"] < 0.95, f"... with a 2 cm keypoint sd the probability is graded: {P['right_sleeve_tucked_under']:.2f}")
    H = fold_half(V, x0=0.0)
    P = tshirt_predicates(H, F, V, _gauss(kp, H), fr)
    expect(P["folded_in_half"] > 0.95 and P["folded_in_half_lateral"] > 0.95, f"folded in half (left onto right): P = {P['folded_in_half']:.2f}")


def test_grasp(V, F, G, pidx, D):
    N = len(pidx)
    cov = np.repeat((0.005 ** 2 * np.eye(3))[None], N, 0)
    out = dict(positions=V[pidx], covariance=cov, flags=np.zeros(N, int))
    c = grasp_candidates(out, D(V[pidx]), F, pidx, V, k=5, prefer="edge")
    expect(len(c) == 5 and all(x["top_layer"] and x["normal"][2] > 0.99 for x in c), "flat sheet: 5 top-layer candidates, normal up")
    expect(all(x["edge_cm"] < 3 for x in c), "prefer='edge': candidates at the outline")
    flags = np.zeros(N, int); under = (V[pidx, 0] < -0.05)                         # left half lies under the flap
    flags[under] = 1
    out = dict(positions=G[pidx], covariance=cov, flags=flags)
    Vd = D(G[pidx]); lm = layer_map(Vd, F, V)
    c = grasp_candidates(out, Vd, F, pidx, V, k=10, lm=lm)
    expect(all(x["top_layer"] for x in c) and not any(under[x["point"]] for x in c if x["point"] is not None),
           "half fold: no candidate under the flap")
    i = int(np.flatnonzero(under)[0]); r = point_risk(out, i, lm)
    expect(r["top_layer"] is False and r["risky"], f"point_risk of a covered point: top_layer {r['top_layer']}, risky {r['risky']}")


def test_monitor():
    expect(conformal_threshold(np.arange(1, 20), 0.1) == 18, "conformal threshold: n=19, alpha=0.1 -> 18th smallest")
    expect(conformal_threshold(np.arange(1, 20), 0.01) == np.inf, "conformal threshold: too few runs for alpha -> inf")
    expect(np.allclose(windowed([1, 2, 3, 4], 2), [1.5, 2.5, 3.5]), "windowed mean")
    rng = np.random.default_rng(1)
    run = lambda: rng.gamma(2, 1, 40)
    m = UncertaintyMonitor(lambda **k: 0.0, alpha=0.1, window=5)
    far = []
    for _ in range(200):
        m.calibrate([run() for _ in range(30)])
        far.append(np.mean([len(m.run_alarms(run())) > 0 for _ in range(20)]))
    expect(0.04 < np.mean(far) <= 0.11, f"i.i.d. runs: empirical false-alarm rate {np.mean(far):.3f} <= alpha 0.1 (expected 1-28/31 = 0.097)")

    class Out:
        def __init__(s, sd, t):
            s.positions = np.zeros((10, 3)); s.covariance = np.repeat((sd ** 2 * np.eye(3))[None], 10, 0)
            s.flags = np.array(["predicted"] * 5 + ["observed"] * 5); s.frame = t
    mon = UncertaintyMonitor("hidden_p90_sd", alpha=0.2, window=3)
    mon.calibrate([np.full(20, 1.0), np.full(20, 1.5), np.full(20, 2.0), np.full(20, 1.2)])
    al = [mon.update(Out(0.01 if t < 10 else 0.03, t)) for t in range(15)]   # 1 cm, then 3 cm from frame 10
    first = next((a for a in al if a is not None), None)
    expect(first is not None and first.frame == 11 and first.region == [0, 1, 2, 3, 4],
           f"alert once the 3-frame mean exceeds the threshold (2 cm) at frame 11: frame {first.frame if first else None}, region {first.region if first else None}")
    p = os.path.join(tempfile.mkdtemp(), "mon.json"); mon.save(p)
    m2 = UncertaintyMonitor.load(p)
    expect(m2.threshold == mon.threshold and m2.window == 3, "monitor save / load")


def test_real():
    from perception.tasks import validate
    runs = validate._runs()
    vr = [x for x in runs if x[0].startswith("Tshirt_") and os.path.exists(os.path.join(x[2], "ground_truth.npz"))]
    if not vr:
        print("SKIP real-data checks: no VR-Folding runs in bench/")
        return
    pl = validate.placement(runs, n_rot=2)
    ok = [v for v in pl.values() if "no_sleeves" not in v["quality"]]
    print(f"  placement: {len(pl)} T-shirt-like templates, {len(ok)} with two sleeves found; sleeves outside hem corners "
          f"{np.mean([v['sleeves_outside_hem'] for v in ok]):.0%}; same keypoints under rotation/flip "
          f"{np.mean([v['same_under_rotation_flip'] for v in pl.values()]):.0%}")
    expect(np.mean([v["same_under_rotation_flip"] for v in pl.values()]) > 0.8, "real templates: keypoints stable under rotation / flip (> 80%)")
    tr = validate.tracking(vr[:2])
    print(f"  tracking ({vr[0][0]}, {vr[1][0]}): keypoint error median {tr['median_cm']:.2f} cm, hidden {tr['hidden_median_cm']:.2f} cm, "
          f"95% coverage {tr['coverage95']:.2f} (hidden {tr['hidden_coverage95']:.2f})")
    expect(tr["median_cm"] < 5 and tr["coverage95"] > 0.6, "real data: keypoint median error < 5 cm and 95% coverage > 0.6")


if __name__ == "__main__":
    test_keypoints()
    V, F, G, pidx, D = test_deform_and_layers()
    test_predicates()
    test_grasp(V, F, G, pidx, D)
    test_monitor()
    test_real()
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED'}")
    sys.exit(1 if FAILS else 0)
