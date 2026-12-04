"""Raw camera depth: does the engine survive depth that also shows the table, and does an estimate-silhouette mask help?

Today every recording has depth ONLY on the garment (RGBench point clouds are pre-segmented; VR-Folding renders show
only cloth), so a track that slips off the cloth back-projects to "no depth" and is dropped. A real RGB-D camera also
sees the table: the same slip becomes a plausible 3-D point. RGBench has no raw scene depth, so it is synthesised:
every no-depth pixel gets the depth of the table plane along its ray, the plane placed at the cloth's own resting
height (5th percentile of first-frame garment height) so a slipped track lands at the same height as flat cloth, as on a
real table. Robot arms are NOT simulated (no arm geometry in the data). The first frame still gets the garment mask
(a real system needs a first-frame segmentation anyway).

Conditions (all 46 recordings: 10 simulated T-shirts with live TAPNext++ and ground truth, 36 real folds with recorded
TAPNext++ tracks):
  M   masked depth (as recorded)                          RS  raw depth + estimate-silhouette mask
  R   raw depth (table filled), no mask                   MS  masked depth + estimate-silhouette mask
Estimate-silhouette mask (SDK obs_mask="estimate", fixed at 1.0 particle spacing, not tuned): reject a tracker report
whose pixel is farther than one spacing from the projection of every point of the previous estimate.
PREDICTION (written before): R costs simulated hidden error a few % (the gate rejects most table points); real folds
accept some off-garment points under R.
ADOPT obs_mask="estimate" AS DEFAULT if all hold: (1) RS recovers >= 75% of the simulated hidden-error loss R - M;
(2) on real folds RS cuts accepted off-garment observations by >= 75% vs R; (3) MS worsens simulated hidden error vs M
by <= 1%.
Resumable: one result file per (condition, recording) in studies/results/raw_depth/<cond>/; `all` skips done ones and
runs one process per item (RAM).
Usage: python studies/raw_depth.py all | analyse | run1 <cond> <recording>
"""
import glob, json, os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np

OUTD = os.path.join(ROOT, "studies", "results", "raw_depth")
CONDS = ("M", "R", "RS", "MS")


def table_fill(depth, K, W2C, z_table):
    """Depth of the plane z = z_table (table frame) along every pixel ray, where the image has no depth."""
    H, W = depth.shape; fx, fy, cu, cv = K
    u, v = np.meshgrid(np.arange(W) + 0.0, np.arange(H) + 0.0)
    ray = np.stack([(u - cu) / fx, (v - cv) / fy, np.ones_like(u)], -1)           # camera frame, z = 1
    Rm, t = W2C[:3, :3], W2C[:3, 3]
    n = Rm @ np.array([0.0, 0, 1]); p0 = Rm @ np.array([0.0, 0, z_table]) + t       # plane in camera frame
    den = ray @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        zz = np.where(np.abs(den) > 1e-9, (p0 @ n) / den, np.inf)
    zz = np.where(zz > 0, zz, np.inf).astype(np.float32)
    have = np.isfinite(depth) & (depth > 0)
    return np.where(have, depth, zz)


def garment_heights(depth, K, W2C):
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0)); z = depth[v, u]; fx, fy, cu, cv = K
    cam = np.c_[(u - cu) * z / fx, (v - cv) * z / fy, z, np.ones(len(z))]
    return (cam @ np.linalg.inv(W2C).T)[:, 2]


def run1(cond, path):
    from perception.testbench import recording as rec_io
    from perception.testbench.metrics import FLAG, run_scores
    from perception.sdk import DeformableTracker, ReplayPointTracker
    r = rec_io.load(path); s = r.streams; T = r.T
    out = os.path.join(OUTD, cond, r.name + ".json")
    raw = cond in ("R", "RS")
    mask0 = s["mask"][0] if "mask" in s else (np.isfinite(s["depth"][0]) & (s["depth"][0] > 0))
    z_table = float(np.percentile(garment_heights(s["depth"][0], r.K, r.W2C), 5))
    pt = ReplayPointTracker(r.tracks["xy"], r.tracks["vis"]) if r.tracks is not None else None
    preset = "tshirt" if r.meta.get("object_type") == "tshirt" else "generic"
    tr = DeformableTracker(r.V, r.F, r.K, r.W2C, preset=preset, point_tracker=pt, session=r.name, warn_unvalidated=False,
                           capacity=max(3000, T + 1), obs_mask="estimate" if cond in ("RS", "MS") else None)
    N = 225; pos = np.full((T, N, 3), np.nan); cov = np.full((T, N, 3, 3), np.nan); flags = np.full((T, N), 3, np.int8)
    n_acc = n_off = n_bad = n_rej = 0; times = []
    for k in range(T):
        d = s["depth"][k]
        orig = np.isfinite(d) & (d > 0)
        if raw:
            d = table_fill(d, r.K, r.W2C, z_table)
        t0 = time.time()
        o = tr.step(s["rgb"][k], d, r.grippers(k), mask=mask0 if k == 0 else None)
        times.append(time.time() - t0)
        if k == 0 and pt is not None and len(tr.nodes) != r.tracks["xy"].shape[1]:
            raise RuntimeError("recorded tracks do not match the tracked points")
        pos[k], cov[k] = o.positions, o.covariance; flags[k] = [FLAG[str(f)] for f in o.flags]
        if k > 0:
            xy, v, off = tr.last_track
            used = tr.obs.last_used[tr._trk_rows]                       # accepted observations of tracked points
            n_rej += int((v & off).sum()); n_acc += int(used.sum())
            ui = np.round(xy[used]).astype(int); H, W = orig.shape
            ins = (ui[:, 0] >= 0) & (ui[:, 0] < W) & (ui[:, 1] >= 0) & (ui[:, 1] < H)
            on = np.zeros(len(ui), bool); on[ins] = orig[ui[ins, 1], ui[ins, 0]]
            n_off += int((~on).sum())
            if r.ground_truth is not None:
                truth = tr.frames.to_filter(r.ground_truth["verts"][k][tr.pidx[tr.state]])
                Pk = tr.obs.P[k][tr._trk_rows][used]; Tk = truth[tr._trk_rows][used]
                n_bad += int((np.linalg.norm(Pk - Tk, axis=1) >= 1.0).sum())
    gt = gt_vis = None
    if r.ground_truth is not None:
        gt = r.ground_truth["verts"][:, tr.pidx].astype(np.float64)
        if "visible" in r.ground_truth and r.ground_truth.get("visible_known", np.ones(len(r.V), bool))[tr.pidx].all():
            gt_vis = r.ground_truth["visible"][:, tr.pidx]
    S = run_scores(pos, cov, flags, s["gripper_pos"].astype(np.float64), s["gripper_closed"].astype(bool),
                   tr.honesty_report(), gt, gt_vis)
    res = dict(cond=cond, name=r.name, sim=gt is not None, object_type=r.meta.get("object_type"), frames=T,
               z_table_cm=z_table * 100, accepted=n_acc, accepted_off_garment=n_off, accepted_wrong=n_bad if gt is not None else None,
               mask_rejected=n_rej, honesty=S["honesty"].get("coverage95_calibrated"),
               hidden_sd_cm=S["uncertainty"].get("hidden_sd_cm"), ms_per_frame=float(np.median(times[1:]) * 1000))
    if gt is not None:
        g = S["ground_truth"]; res.update(err_hidden_cm=g["err_hidden_cm"], err_observed_cm=g["err_observed_cm"],
                                          err_all_cm=g["err_all_cm"], truth_cov95=g["hidden_coverage95"])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out[:-5] + ".npz", positions=pos.astype(np.float32))
    json.dump(res, open(out, "w"), indent=1)                          # written last = complete
    print(f"{cond} {r.name}: done", flush=True)


def cmd_all():
    recs = sorted(glob.glob(os.path.join(ROOT, "bench", "recordings", "*")))
    sim = [p for p in recs if os.path.basename(p).startswith("Tshirt")]; real = [p for p in recs if p not in sim]
    for group in (sim, real):
        for c in CONDS:
            for p in group:
                if os.path.exists(os.path.join(OUTD, c, os.path.basename(p) + ".json")):
                    continue
                rc = subprocess.run([sys.executable, os.path.abspath(__file__), "run1", c, p]).returncode
                if rc:
                    print(f"FAILED {c} {os.path.basename(p)} (exit {rc}); rerun `all` to retry", flush=True)


def cmd_analyse():
    R = {c: {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(OUTD, c, "*.json"))} for c in CONDS}
    common = set.intersection(*[set(v) for v in R.values()]) if all(R.values()) else set()
    sim = sorted(n for n in common if R["M"][n]["sim"]); real = sorted(n for n in common if not R["M"][n]["sim"])
    res = dict(n_sim=len(sim), n_real=len(real), conds={})
    for c in CONDS:
        a = dict()
        if sim:
            for k in ("err_hidden_cm", "err_observed_cm", "err_all_cm", "truth_cov95", "honesty", "hidden_sd_cm"):
                a["sim_" + k] = float(np.mean([R[c][n][k] for n in sim]))
            a["sim_accepted_wrong"] = int(sum(R[c][n]["accepted_wrong"] for n in sim))
            a["sim_accepted_off_garment"] = int(sum(R[c][n]["accepted_off_garment"] for n in sim))
            a["sim_accepted"] = int(sum(R[c][n]["accepted"] for n in sim))
        if real:
            a["real_accepted"] = int(sum(R[c][n]["accepted"] for n in real))
            a["real_accepted_off_garment"] = int(sum(R[c][n]["accepted_off_garment"] for n in real))
            a["real_mask_rejected"] = int(sum(R[c][n]["mask_rejected"] for n in real))
            a["real_honesty_median"] = float(np.median([R[c][n]["honesty"] for n in real if R[c][n]["honesty"] is not None]))
            sh = []
            for n in real:                                              # shift of the estimate vs condition M (cm)
                A = np.load(os.path.join(OUTD, "M", n + ".npz"))["positions"]; B = np.load(os.path.join(OUTD, c, n + ".npz"))["positions"]
                sh.append(float(np.nanmean(np.linalg.norm(A - B, axis=-1)) * 100))
            a["real_shift_vs_M_cm_median"] = float(np.median(sh)); a["real_shift_vs_M_cm_max"] = float(np.max(sh))
        a["ms_per_frame_median"] = float(np.median([R[c][n]["ms_per_frame"] for n in sim + real]))
        res["conds"][c] = a
        print(c, json.dumps(a), flush=True)
    if sim and real:
        C = res["conds"]; loss = C["R"]["sim_err_hidden_cm"] - C["M"]["sim_err_hidden_cm"]
        rec = (C["R"]["sim_err_hidden_cm"] - C["RS"]["sim_err_hidden_cm"]) / loss if loss > 0 else None
        cut = 1 - C["RS"]["real_accepted_off_garment"] / max(C["R"]["real_accepted_off_garment"], 1)
        safe = C["MS"]["sim_err_hidden_cm"] / C["M"]["sim_err_hidden_cm"] - 1
        res["rule"] = dict(sim_hidden_loss_R_vs_M_pct=100 * loss / C["M"]["sim_err_hidden_cm"], recovered_share=rec,
                           real_off_garment_cut=cut, MS_vs_M_hidden_pct=100 * safe,
                           adopt=bool(rec is not None and rec >= 0.75 and cut >= 0.75 and safe <= 0.01))
        print("rule", json.dumps(res["rule"]), flush=True)
    json.dump(res, open(os.path.join(ROOT, "studies", "results", "raw_depth.json"), "w"), indent=1)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "all":
        cmd_all()
    elif c == "analyse":
        cmd_analyse()
    elif c == "run1":
        run1(sys.argv[2], sys.argv[3])
