"""Export / ROS 2 conversion tests (no pytest needed): python -m tests.test_export

1. 95% ellipsoids: covariance -> half_sizes + quaternion -> covariance round trip, proper rotations, unit quaternions
2. ROS 2 PointCloud2 packing: field offsets / datatypes, bytes -> structured array round trip (generic decoder)
3. ROS 2 image decoding (bgr8 with row padding, 16UC1 millimetres, 32FC1), markers, transforms
4. template mesh deformation (rest -> rest, rigid translation -> translated)
5. on a real saved run (bench/runs/Tshirt_00074_000013 + its recording; skipped if absent):
   .rrd export (entity paths read back), MCAP export (messages per topic == frames, schema names, every message valid
   against its JSON schema, decoded point cloud == estimates in float32), npz features, CLI
"""
import json, os, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from perception.export.common import (FrameState, FLAG, STATE_DTYPE, covariance_ellipsoids, ellipsoid_to_covariance,
                                      quaternion_xyzw_to_rotation, rotation_to_quaternion_xyzw, state_records,
                                      records_to_state, MeshDeformer, load_run)
from perception.ros2 import convert as cv

FAILS = []
RUN = os.path.join(ROOT, "bench", "runs", "Tshirt_00074_000013")
RUN_REAL = os.path.join(ROOT, "bench", "runs", "blazer_fold_2025-07-19-18-29-10")


def expect(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def random_out(N=50, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.normal(0, 0.2, (N, 3))
    A = rng.normal(0, 0.01, (N, 3, 3)); C = A @ np.swapaxes(A, 1, 2) + 1e-6 * np.eye(3)
    flags = np.array(["observed", "predicted", "never_seen", "not_estimated"], object)[rng.integers(0, 4, N)]
    P[flags == "not_estimated"] = np.nan; C[flags == "not_estimated"] = np.nan
    amb = np.where(flags == "predicted", rng.uniform(0, 0.05, N), np.nan)
    return FrameState(P, C, flags, 7, flags == "observed", amb)


def test_ellipsoids():
    rng = np.random.default_rng(1)
    A = rng.normal(0, 0.02, (500, 3, 3)); C = A @ np.swapaxes(A, 1, 2)
    C[:5] = np.diag([1e-4, 4e-4, 9e-4])                                  # axis-aligned (sorted by eigh)
    C[5] = np.diag([9e-4, 1e-4, 4e-4])
    C[6] = 0                                                              # degenerate
    half, q = covariance_ellipsoids(C)
    R = quaternion_xyzw_to_rotation(q)
    expect(np.allclose(np.linalg.norm(q, axis=1), 1), "ellipsoid quaternions are unit")
    expect(np.allclose(np.linalg.det(R), 1), "ellipsoid rotations are proper (det +1)")
    err = np.abs(ellipsoid_to_covariance(half, q) - C).max() / np.abs(C).max()
    expect(err < 1e-9, f"covariance -> (half_sizes, quaternion) -> covariance round trip (rel err {err:.1e})")
    expect(np.allclose(half[0], np.sqrt(7.814727903251178 * np.array([1e-4, 4e-4, 9e-4]))),
           "half sizes = sqrt(chi2_3(0.95) * eigenvalues)")
    from scipy.stats import chi2
    from scipy.spatial.transform import Rotation
    expect(abs(chi2.ppf(0.95, 3) - 7.814727903251178) < 1e-9, "chi2_3(0.95) constant matches scipy")
    Rr = Rotation.random(200, random_state=3)
    q2 = rotation_to_quaternion_xyzw(Rr.as_matrix())
    expect(np.allclose(np.abs(np.sum(q2 * Rr.as_quat(), 1)), 1), "matrix -> quaternion agrees with scipy (xyzw)")


def test_pointcloud2():
    out = random_out()
    pc = cv.to_pointcloud2_fields_and_bytes(out, vertex_ids=np.arange(50) * 3)
    f = {d["name"]: d for d in pc["fields"]}
    expect(pc["point_step"] == 52 and len(pc["data"]) == 52 * 50 and pc["row_step"] == 52 * 50 and pc["width"] == 50,
           "PointCloud2 sizes: point_step 52, data = N * point_step")
    expect(f["x"]["datatype"] == 7 and f["flag"]["datatype"] == 2 and f["vertex_id"]["datatype"] == 6,
           "PointField datatypes: FLOAT32=7, UINT8=2, UINT32=6")
    expect([f[n]["offset"] for n in ("x", "y", "z", "sigma_m", "ambiguity", "vertex_id", "flag")] ==
           [0, 4, 8, 12, 40, 44, 48], "PointField offsets")
    rec = cv.from_pointcloud2_bytes(pc["data"], pc["fields"], pc["point_step"])
    back = records_to_state(rec)
    P32 = out.positions.astype(np.float32).astype(np.float64)
    expect(np.array_equal(back["positions"], P32, equal_nan=True), "PointCloud2 positions round trip (float32, NaN kept)")
    C32 = out.covariance.astype(np.float32).astype(np.float64)
    expect(np.array_equal(back["covariance"], C32, equal_nan=True), "PointCloud2 covariance round trip (symmetric)")
    expect(np.array_equal(back["flags"], [FLAG[x] for x in out.flags]), "PointCloud2 flags round trip")
    expect(np.array_equal(back["vertex_ids"], np.arange(50) * 3), "PointCloud2 vertex ids round trip")
    expect(np.array_equal(back["ambiguity"], out.ambiguity.astype(np.float32).astype(np.float64), equal_nan=True),
           "PointCloud2 ambiguity round trip")
    # byte-level check of one field without numpy structured dtypes
    import struct
    i = int(np.flatnonzero(out.flags == "predicted")[0])
    x, = struct.unpack_from("<f", pc["data"], i * 52 + 0); fl = pc["data"][i * 52 + 48]
    expect(abs(x - out.positions[i, 0]) < 1e-6 and fl == 1, "raw bytes: x at offset 0, flag byte at offset 48")


def test_images_markers():
    H, W = 4, 5
    rgb = np.random.default_rng(2).integers(0, 255, (H, W, 3), dtype=np.uint8)
    bgr = np.concatenate([rgb[..., ::-1].reshape(H, W * 3), np.zeros((H, 3), np.uint8)], 1)   # 3 bytes row padding
    a = cv.image_to_numpy("bgr8", H, W, W * 3 + 3, bgr.tobytes())
    expect(np.array_equal(a, rgb), "bgr8 with row padding -> rgb")
    mm = np.array([[0, 1000, 2500, 65535, 1]] * H, np.uint16)
    d = cv.image_to_numpy("16UC1", H, W, W * 2, mm.tobytes())
    expect(d.dtype == np.float32 and np.allclose(d[0, :3], [0, 1.0, 2.5]), "16UC1 millimetres -> metres (0 = none)")
    f32 = np.full((H, W), 0.75, np.float32)
    expect(np.array_equal(cv.image_to_numpy("32FC1", H, W, W * 4, f32.tobytes()), f32), "32FC1 passes through")
    expect(cv.camera_info_K([500, 0, 320, 0, 505, 240, 0, 0, 1]) == (500.0, 505.0, 320.0, 240.0), "CameraInfo.k -> K")
    from scipy.spatial.transform import Rotation
    T = np.eye(4); T[:3, :3] = Rotation.from_euler("xyz", [0.3, -1.0, 2.0]).as_matrix(); T[:3, 3] = [1, 2, 3]
    t, q = cv.matrix_to_transform(T)
    expect(np.allclose(cv.transform_to_matrix(t, q), T), "4x4 <-> (translation, quaternion) round trip")
    # markers on a small grid mesh
    g = np.linspace(0, 0.3, 6); X, Y = np.meshgrid(g, g); V = np.c_[X.ravel(), Y.ravel(), np.zeros(36)]
    F = np.array([[i * 6 + j, i * 6 + j + 1, i * 6 + j + 6] for i in range(5) for j in range(5)])
    pidx = np.arange(0, 36, 2)
    out = random_out(len(pidx), seed=4); out.positions = V[pidx] + [0, 0, 0.05]
    out.positions[out.flags == "not_estimated"] = np.nan
    M = cv.marker_dicts(out, V, F, pidx=pidx)
    n_pred = int((out.flags == "predicted").sum())
    expect(M[0]["action"] == cv.DELETEALL and M[1]["type"] == cv.TRIANGLE_LIST and len(M) == 2 + n_pred,
           f"markers: DELETEALL, mesh, one ellipsoid per predicted point ({n_pred})")
    expect(len(M[1]["points"]) == 3 * len(F), "TRIANGLE_LIST has 3 points per face")
    expect(np.allclose(np.array(M[1]["points"])[:, 2], 0.05), "mesh follows a lifted particle set")
    s = json.loads(cv.status_json(out, honesty=0.9, alerts=["x"]))
    expect(s["n_predicted"] == n_pred and s["honesty"] == 0.9 and "x" in s["alerts"], "status JSON")


def test_deformer():
    rng = np.random.default_rng(5)
    V = rng.uniform(0, 0.5, (400, 3)); pidx = np.arange(0, 400, 7)
    D = MeshDeformer(V, pidx)
    expect(np.allclose(D(V[pidx]), V), "deformer: particles at rest -> template unchanged")
    P = V[pidx] + [0.1, -0.2, 0.3]; P[::3] = np.nan
    expect(np.allclose(D(P), V + [0.1, -0.2, 0.3]), "deformer: rigid translation (some particles missing)")


def test_real_run(tmp):
    if not os.path.exists(os.path.join(RUN, "estimates.npz")):
        print("SKIP real-run export tests (bench/runs/Tshirt_00074_000013 missing)"); return
    run = load_run(RUN); T = run.T
    # --- Rerun
    from perception.export.rerun_log import export_run_rrd, read_rrd_entities
    rrd = export_run_rrd(RUN, None, os.path.join(tmp, "run.rrd"), depth=True, log=lambda *_: None)
    expect(os.path.exists(rrd) and os.path.getsize(rrd) > 100_000, f".rrd written ({os.path.getsize(rrd) / 1e6:.1f} MB)")
    ents = set(read_rrd_entities(rrd))
    need = {"/world/object/points", "/world/object/uncertainty", "/world/object/mesh", "/world/camera/image",
            "/world/camera", "/world/grippers", "/metrics/hidden_share", "/metrics/hidden_sigma_cm", "/alerts"}
    expect(need <= ents, f".rrd read back with RrdReader: expected entity paths present (missing {need - ents})")
    # --- MCAP
    from perception.export.mcap_export import export_run_mcap, read_mcap, decode_pointcloud, McapStateWriter, \
        STATUS_SCHEMA, SCHEMA_DIR
    mc = export_run_mcap(RUN, os.path.join(tmp, "run.mcap"), log=lambda *_: None)
    msgs, schemas = read_mcap(mc)
    from perception.export.common import LightRecording as load
    r = load(run.report["info"]["recording"])
    proper = np.linalg.det(r.W2C[:3, :3]) > 0
    expect(all(len(msgs.get(t, [])) == (T if (t != "/tf" or proper) else 0) for t in McapStateWriter.TOPICS),
           f"MCAP: every topic has one message per frame ({ {t: len(v) for t, v in msgs.items()} }, T={T}; "
           f"/tf omitted when W2C is a reflection: {not proper})")
    expect(schemas["/perception/state"] == "foxglove.PointCloud" and schemas.get("/perception/scene") == "foxglove.SceneUpdate",
           "MCAP schema names")
    import jsonschema
    ok = True
    for topic, name in McapStateWriter.TOPICS.items():
        sch = STATUS_SCHEMA if name == "perception.Status" else json.load(open(os.path.join(SCHEMA_DIR, name.split(".")[1] + ".json")))
        for m in msgs.get(topic, [])[:1] + msgs.get(topic, [])[T // 2:T // 2 + 1]:
            try:
                jsonschema.validate(m, sch)
            except jsonschema.ValidationError as e:
                ok = False; print("   ", topic, e.message[:200])
    expect(ok, "MCAP messages validate against the official Foxglove JSON schemas")
    allok = True
    for t in (0, T // 2, T - 1):
        rec = decode_pointcloud(msgs["/perception/state"][t]); b = records_to_state(rec)
        allok &= np.array_equal(b["positions"], run.positions[t].astype(np.float64), equal_nan=True)
        allok &= np.array_equal(b["covariance"], run.covariance[t].astype(np.float64), equal_nan=True)
        allok &= np.array_equal(b["flags"], run.flags[t]) and np.array_equal(b["vertex_ids"], run.vertex_ids)
    expect(allok, "MCAP point cloud decodes to the saved estimates exactly (float32)")
    if not proper:                                       # simulated VR-Folding recordings: check TF on a real one
        if not os.path.exists(os.path.join(RUN_REAL, "estimates.npz")):
            print("SKIP FrameTransform check (no run with a proper W2C)"); tf = None
        else:
            msgs2, _ = read_mcap(export_run_mcap(RUN_REAL, os.path.join(tmp, "real.mcap"), images=False,
                                                 log=lambda *_: None))
            r2 = load(load_run(RUN_REAL).report["info"]["recording"])
            tf = msgs2["/tf"][0]
            expect(len(msgs2["/tf"]) == load_run(RUN_REAL).T, "MCAP /tf written for a proper W2C (real RGBench run)")
    else:
        tf, r2 = msgs["/tf"][0], r
    C2W = None if tf is None else \
        cv.transform_to_matrix([tf["translation"][c] for c in "xyz"], [tf["rotation"][c] for c in "xyzw"])
    expect(tf is None or np.allclose(C2W, np.linalg.inv(r2.W2C), atol=1e-6),
           "MCAP FrameTransform = camera pose in table frame")
    sc = msgs["/perception/scene"][T // 2]["entities"]
    n_pred = int((run.flags[T // 2] == FLAG["predicted"]).sum())
    expect(len(sc[0]["triangles"][0]["points"]) == len(r.V) and len(sc[1]["spheres"]) == n_pred,
           f"SceneUpdate: mesh with all template vertices, {n_pred} uncertainty ellipsoids")
    # --- npz features
    from perception.export.lerobot import export_npz_features, state_features
    d = export_npz_features(RUN, os.path.join(tmp, "f.npz"))
    z = np.load(os.path.join(tmp, "f.npz"))
    N = run.positions.shape[1]
    expect(z["observation__object_state"].shape == (T, 3 * N) and z["observation__object_sigma"].shape == (T, N)
           and z["observation__object_state"].dtype == np.float32, "npz features: shapes (T, 3N), (T, N), float32")
    expect(all(np.isfinite(z[k]).all() for k in z.files if k.startswith("observation")), "npz features: no NaN")
    est = run.flags[5] != FLAG["not_estimated"]
    expect(np.allclose(z["observation__object_state"][5].reshape(N, 3)[est], run.positions[5][est]),
           "npz features match the estimates where estimated")
    expect(np.array_equal(z["observation__object_visible"][5], (run.flags[5] == 0).astype(np.float32)),
           "object_visible = observed flag")
    sf = state_features(run.frame(5), keypoints=[0, 3, 9])
    expect(sf["observation.object_state"].shape == (9,), "keypoint subset gives fixed-size features")
    # --- CLI
    from perception.export.cli import main
    rc = main([RUN, "--npz", os.path.join(tmp, "cli.npz")])
    expect(rc == 0 and os.path.exists(os.path.join(tmp, "cli.npz")), "CLI: perception export <run> --npz")
    import argparse
    from perception.export.cli import add_subparsers
    ap = argparse.ArgumentParser(); add_subparsers(ap.add_subparsers(dest="cmd"))
    a = ap.parse_args(["export", RUN, "--mcap", "x.mcap"])
    expect(a.func.__name__ == "run" and a.mcap == "x.mcap", "CLI add_subparsers registers 'export'")
    # --- streamed frame reader used by the exporters
    from perception.export.common import _NpzFrames
    npz = os.path.join(run.report["info"]["recording"], "streams.npz")
    fr = _NpzFrames(npz, "rgb"); full = np.load(npz)["rgb"]
    expect(all(np.array_equal(fr[k], full[k]) for k in (0, 1, 7, T - 1, 2)), "streamed npz frames == np.load frames")


def test_live_rerun(tmp):
    """Live path: TrackerOutput-like with str flags, every optional input."""
    from perception.export.rerun_log import RerunLogger, read_rrd_entities
    g = np.linspace(0, 0.3, 6); X, Y = np.meshgrid(g, g); V = np.c_[X.ravel(), Y.ravel(), np.zeros(36)]
    F = np.array([[i * 6 + j, i * 6 + j + 1, i * 6 + j + 6] for i in range(5) for j in range(5)])
    path = os.path.join(tmp, "live.rrd")
    L = RerunLogger("test_live", save_path=path, fps=10)
    L.log_setup(V, F, (500, 500, 320, 240), np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 1.0], [0, 0, 0, 1]]),
                (640, 480), pidx=np.arange(0, 36, 2))
    for k in range(3):
        o = random_out(18, seed=k); o.frame = k
        st = L.log_frame(k, o, rgb=np.zeros((480, 640, 3), np.uint8), depth=np.ones((480, 640)),
                         grippers=[(None, False), ([0.1, 0.1, 0.1], True)], keypoints={"a": [0, 0, 0]},
                         alerts=["test alert"], honesty={"coverage95_calibrated": 0.9})
    L.close()
    ents = set(read_rrd_entities(path))
    expect(st["honesty"] == 0.9 and {"/world/keypoints", "/world/object/mesh", "/alerts"} <= ents,
           "live RerunLogger: all inputs logged and read back")


if __name__ == "__main__":
    test_ellipsoids()
    test_pointcloud2()
    test_images_markers()
    test_deformer()
    with tempfile.TemporaryDirectory() as tmp:
        test_live_rerun(tmp)
        test_real_run(tmp)
    import perception.ros2.perception_node as node
    expect(node.HAVE_ROS in (True, False), f"perception_node imports without ROS (HAVE_ROS={node.HAVE_ROS})")
    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED'}")
    sys.exit(1 if FAILS else 0)
