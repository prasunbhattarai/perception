"""RGBench real captures (data_dl/rgbench): readers and frame conventions.
Frames: camera = the RealSense frame the point clouds are stored in (metres); world = table frame (z up, table z=0),
camera = W2C @ world (calibration/world_to_camera_transform.json). Arm bases at world (0, +-0.25, 0), no rotation
(RGBench simulator code)."""
import glob, json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data_dl", "rgbench")
MESH = {"green_tshirt": "meshes/Green_Tshirt/green_tshirt_10k.obj", "white_shirt": "meshes/White_Shirt/white_shirt_30k.obj"}


def mesh_path(garment):
    """Mesh for a garment: the fixed choice above, else the smallest .obj in meshes/<folder matching the name>."""
    if garment in MESH:
        return os.path.join(DATA, MESH[garment])
    for d in os.listdir(os.path.join(DATA, "meshes")):
        if d.lower() == garment.lower():
            objs = sorted(glob.glob(os.path.join(DATA, "meshes", d, "*.obj")), key=os.path.getsize)
            if objs:
                return objs[0]
    raise FileNotFoundError(f"no mesh for {garment}")
BASE = {"left": np.array([0.0, 0.25, 0.0]), "right": np.array([0.0, -0.25, 0.0])}


def read_pcd(p):
    b = open(p, "rb").read(); i = b.index(b"DATA binary\n") + len(b"DATA binary\n")
    n = int([l for l in b[:i].decode().split("\n") if l.startswith("POINTS")][0].split()[1])
    a = np.frombuffer(b[i:i + 16 * n], np.float32).reshape(n, 4)
    rgb = a[:, 3].copy().view(np.uint32)
    return a[:, :3].astype(np.float64), np.stack([(rgb >> 16) & 255, (rgb >> 8) & 255, rgb & 255], 1).astype(np.uint8)


def read_obj(p):
    V, F = [], []
    for line in open(p, encoding="latin-1"):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            for k in range(1, len(idx) - 1):
                F.append([idx[0], idx[k], idx[k + 1]])
    return np.array(V), np.array(F)


def sequence(seq):
    hits = glob.glob(os.path.join(DATA, "*", seq))                 # folder names do not always match (grey_sunwear/sunwear_...)
    d = hits[0] if hits else os.path.join(DATA, seq.split("_fold")[0], seq)
    files = sorted(glob.glob(os.path.join(d, "segment_pcds", "*.pcd")))
    times = np.array([float(os.path.basename(f).split("_")[1]) for f in files])
    W2C = np.array(json.load(open(os.path.join(d, "calibration", "world_to_camera_transform.json"))))
    lm = json.load(open(os.path.join(d, "calibration", "landmarks.json")))
    return dict(dir=d, garment=os.path.basename(os.path.dirname(d)), files=files, times=times, W2C=W2C, model_points=np.array(lm["model_points"]),
                scan_points=np.array(lm["scan_points"]))


def to_world(P_cam, W2C):
    return (np.c_[P_cam, np.ones(len(P_cam))] @ np.linalg.inv(W2C).T)[:, :3]


def arm(seq_dir, side):
    """(time, end-effector world position (3,), gripper opening) arrays from the end-pose CSV."""
    import csv
    rows = list(csv.DictReader(open(os.path.join(seq_dir, "joints", f"{side}_arm_joint_states_and_end_pose.csv"))))
    t = np.array([float(r["time"]) for r in rows])
    p = np.array([[float(r["pos_x"]), float(r["pos_y"]), float(r["pos_z"])] for r in rows]) + BASE[side]
    g = np.array([float(r["pos_gripper"]) for r in rows])
    return t, p, g


def kabsch(A, B):
    """R, t minimising |R A + t - B| (rows are points)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca
