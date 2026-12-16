"""Validation of the task outputs against ground truth / label-free checks on bench/ data (16 Dec 2026).

    python -m perception.tasks.validate [--out results.json] [--quick] [--parts placement,tracking,metrics,grasp,monitor]

A. keypoint placement on every T-shirt-like template (no labels): sleeve ends farther from the body axis than the hem
   corners; left/right symmetry; the same vertices found after random in-plane rotations and a mirror flip.
B. keypoint tracking error vs truth (verts[t, vid]) on the VR-Folding runs, all frames >= 1, with 95%-region coverage.
C. cloth-state metrics from the estimate vs the same metric on the truth mesh (every 5th frame + last frame); the
   "interp" rows use TRUE particle positions through the same interpolation, to separate interpolation from estimation.
D. monitor: leave-one-run-out empirical run-level false-alarm rate vs alpha on all saved runs; AUROC of the windowed
   score against true windowed error > 5 cm on the VR-Folding runs, next to a 'clock' baseline (time into the run).
E. grasp candidates: true error of the chosen points; share truly on the top layer (truth mesh) vs random particles.
Numbers in docs/TASK_OUTPUTS.md come from this script.
"""
import glob, json, os, sys
import numpy as np

from ..paths import ROOT
from .keypoints import tshirt_keypoints, KeypointTracker, inside95, TSHIRT
from .metrics import layer_map, layer_stats, flatness, fold_line, iou_with_target, tshirt_predicates, Grid
from .monitor import UncertaintyMonitor, windowed, auroc, keypoint_sd_score, hidden_p90_sd
from .report import TaskContext, load_light

BENCH = os.path.join(ROOT, "bench")
TSHIRTLIKE = ("Tshirt_", "green_tshirt", "white_shirt")


def _runs():
    out = []
    for d in sorted(glob.glob(os.path.join(BENCH, "runs", "*"))):
        n = os.path.basename(d); r = os.path.join(BENCH, "recordings", n)
        if os.path.exists(os.path.join(d, "estimates.npz")) and os.path.exists(os.path.join(r, "template.obj")):
            out.append((n, d, r))
    return out


def _est(d):
    e = np.load(os.path.join(d, "estimates.npz"))
    return e["positions"].astype(np.float64), e["covariance"].astype(np.float64), e["flags"], e["vertex_ids"]


def placement(runs, n_rot=4, seed=0):
    """A. Label-free keypoint placement checks per distinct T-shirt-like template."""
    rng = np.random.default_rng(seed); res = {}
    for n, _, r in runs:
        key = n.split("_fold")[0]
        if not n.startswith(TSHIRTLIKE) or key in res:
            continue
        _, V, F, _ = load_light(r)
        kp, fr = tshirt_keypoints(V, F, return_frame=True)
        uv = lambda vid: np.array([(V[vid, :2] - fr["centre"]) @ fr["u"], (V[vid, :2] - fr["centre"]) @ fr["v"]])
        sl, sr, hl, hr = (uv(kp[k]) for k in ("left_sleeve_end", "right_sleeve_end", "left_hem_corner", "right_hem_corner"))
        h = 2 * fr["half"][1]
        out = dict(quality=fr["quality"],
                   sleeves_outside_hem=bool(min(abs(sl[0]), abs(sr[0])) > max(abs(hl[0]), abs(hr[0]))),
                   sleeve_lateral_asym=float(abs(abs(sl[0]) - abs(sr[0])) / max(abs(sl[0]), abs(sr[0]))),
                   sleeve_height_diff_frac=float(abs(sl[1] - sr[1]) / h))
        agree = []
        for j in range(n_rot + 1):                         # j = n_rot: mirror flip + rotation
            a = rng.uniform(0, 2 * np.pi); R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            M = np.diag([-1.0, 1, 1]) if j == n_rot else np.eye(3)
            W = V @ (R @ M).T; Fm = F[:, ::-1] if j == n_rot else F
            k2 = tshirt_keypoints(W, Fm)
            if j == n_rot:
                k2 = {(k.replace("left", "@").replace("right", "left").replace("@", "right")): v for k, v in k2.items()}
            agree += [np.linalg.norm(V[kp[k], :2] - V[k2[k], :2]) < 0.03 for k in TSHIRT]
        out["same_under_rotation_flip"] = float(np.mean(agree))
        res[key] = out
    return res


def tracking(vr):
    """B. Keypoint error vs truth over all frames >= 1."""
    E, I, H, per = [], [], [], {k: [] for k in TSHIRT}
    for n, d, r in vr:
        _, V, F, G = load_light(r); pos, cov, fl, pidx = _est(d)
        kp = tshirt_keypoints(V, F); kt = KeypointTracker(pidx, V, kp, F=F)
        for t in range(1, len(pos)):
            for k, o in kt(pos[t], cov[t], fl[t]).items():
                if not np.isfinite(o["position"]).all():
                    continue
                e = float(np.linalg.norm(o["position"] - G[t, o["vid"]]) * 100)
                E.append(e); I.append(inside95(G[t, o["vid"]], o["position"], o["covariance"])); H.append(not o["visible"])
                per[k].append(e)
    E, I, H = np.array(E), np.array(I), np.array(H)
    return dict(n=int(len(E)), median_cm=float(np.median(E)), mean_cm=float(E.mean()), p90_cm=float(np.percentile(E, 90)),
                coverage95=float(I.mean()), hidden_share=float(H.mean()), hidden_median_cm=float(np.median(E[H])),
                hidden_coverage95=float(I[H].mean()), visible_median_cm=float(np.median(E[~H])),
                visible_coverage95=float(I[~H].mean()),
                per_keypoint_median_cm={k: float(np.median(v)) for k, v in per.items() if v})


def metric_agreement(vr, every=5):
    """C. Metric from the estimate (and from true particles through the interpolation) vs the truth mesh."""
    rows, last = [], []
    for n, d, r in vr:
        _, V, F, G = load_light(r); pos, cov, fl, pidx = _est(d)
        ctx = TaskContext(V, F, pidx)
        T = len(pos)
        for t in sorted(set(range(every, T, every)) | {T - 1}):
            kps = ctx.kt(pos[t], cov[t], fl[t])
            gk = {k: dict(o, position=G[t, o["vid"]], covariance=1e-10 * np.eye(3)) for k, o in kps.items()}
            out = {}; Ve, Vi = ctx.deform(pos[t]), ctx.deform(G[t, ctx.pidx])
            g = Grid.around(G[t], Ve, Vi)                                     # one grid: cell-by-cell comparison
            for lab, Vd, kk in (("est", Ve, kps), ("interp", Vi, None), ("truth", G[t], gk)):
                lm = layer_map(Vd, F, V, grid=g)
                ls = layer_stats(lm)
                o = dict(coverage=float((lm["layers"] > 0).sum() * 1e-4 / ctx.flat_area), multi=1 - ls["frac1"],
                         maxL=ls["max_layers"], flat=flatness(lm)["height_sd_cm"], L=lm["layers"])
                if kk is not None:
                    o["pred"] = tshirt_predicates(Vd, F, V, kk, ctx.frame, lm=lm)
                if t == T - 1:
                    o["fold"] = fold_line(Vd, F, V, ctx.frame["v"])
                    if lab == "est":
                        o["iou"] = iou_with_target(Vd, F, G[t], n_rot=36)[0]
                out[lab] = o
            row = dict(run=n, t=t, last=t == T - 1)
            for lab in ("est", "interp"):
                L, Lt = out[lab]["L"], out["truth"]["L"]; u = (L > 0) | (Lt > 0)
                row[lab] = dict(coverage_abs_err=abs(out[lab]["coverage"] - out["truth"]["coverage"]),
                                layer_exact=float((L[u] == Lt[u]).mean()),
                                layer_multi=float(((L[u] >= 2) == (Lt[u] >= 2)).mean()),
                                multi_frac_abs_err=abs(out[lab]["multi"] - out["truth"]["multi"]),
                                maxL_diff=out[lab]["maxL"] - out["truth"]["maxL"],
                                flat_abs_err_cm=abs(out[lab]["flat"] - out["truth"]["flat"]))
            row["pred"] = {k: (out["est"]["pred"][k], out["truth"]["pred"][k]) for k in out["truth"]["pred"]
                           if out["est"]["pred"].get(k) is not None and out["truth"]["pred"][k] is not None}
            if t == T - 1:
                fe, ft = out["est"]["fold"], out["truth"]["fold"]
                row["fold"] = dict(est=fe.get("angle_to_body_axis_deg"), truth=ft.get("angle_to_body_axis_deg"),
                                   interp=out["interp"]["fold"].get("angle_to_body_axis_deg"))
                row["iou_est_vs_truth"] = out["est"]["iou"]
                row["truth_cov"] = out["truth"]["coverage"]; row["est_cov"] = out["est"]["coverage"]
            rows.append(row)
    def agg(sel):
        R = [r for r in rows if sel(r)]
        a = {lab: {k: float(np.mean([r[lab][k] for r in R])) for k in R[0][lab]} for lab in ("est", "interp")}
        P = [(k, pe, pt) for r in R for k, (pe, pt) in r["pred"].items()]
        a["predicates"] = {}
        for k in sorted({p[0] for p in P}):
            x = np.array([(pe, pt) for kk, pe, pt in P if kk == k])
            a["predicates"][k] = dict(n=len(x), truth_positive_rate=float(x[:, 1].mean()),
                                      accuracy=float(((x[:, 0] > 0.5) == (x[:, 1] > 0.5)).mean()),
                                      brier=float(((x[:, 0] - x[:, 1]) ** 2).mean()),
                                      auroc=auroc(x[:, 0], x[:, 1] > 0.5))
        return a
    res = dict(all_frames=agg(lambda r: True), last_frame=agg(lambda r: r["last"]))
    L = [r for r in rows if r["last"]]
    res["last_frame"]["fold_angle"] = [r["fold"] for r in L]
    res["last_frame"]["iou_est_vs_truth"] = float(np.mean([r["iou_est_vs_truth"] for r in L]))
    res["last_frame"]["coverage_pairs"] = [(round(r["est_cov"], 3), round(r["truth_cov"], 3)) for r in L]
    return res


def grasp_eval(vr, every=10, k=5):
    """E. Grasp candidates vs truth: position error of the chosen points and whether the TRUE mesh has them on top."""
    from .grasp import grasp_candidates, _top
    E, top, vis, rnd_top = [], [], [], []
    rng = np.random.default_rng(0)
    for n, d, r in vr:
        _, V, F, G = load_light(r); pos, cov, fl, pidx = _est(d)
        ctx = TaskContext(V, F, pidx)
        for t in range(every, len(pos), every):
            Vd = ctx.deform(pos[t]); lt = layer_map(G[t], F, V)
            c = grasp_candidates(dict(positions=pos[t], covariance=cov[t], flags=fl[t]), Vd, F, pidx, V, k=k)
            for x in c:
                E.append(np.linalg.norm(x["position"] - G[t, x["vid"]]) * 100); vis.append(x["visible"])
                top.append(bool(_top(lt, G[t, x["vid"]][None])[0]))
            j = rng.choice(np.flatnonzero(np.isfinite(pos[t, :, 0])), k)      # baseline: random estimated particles
            rnd_top += list(_top(lt, G[t, pidx[j]]))
    E = np.array(E)
    return dict(n=int(len(E)), err_median_cm=float(np.median(E)), err_p90_cm=float(np.percentile(E, 90)),
                truly_top_layer=float(np.mean(top)), visible=float(np.mean(vis)),
                random_particle_truly_top=float(np.mean(rnd_top)))


def monitor_eval(runs, alphas=(0.05, 0.1, 0.2), window=5):
    """D. Leave-one-run-out false alarms; AUROC vs true windowed error on VR-Folding runs."""
    seqs = {"hidden_p90_sd": {}, "keypoint_sd": {}}; err = {}
    for n, d, r in runs:
        meta, V, F, G = load_light(r); pos, cov, fl, pidx = _est(d)
        tsh = meta.get("object_type") == "tshirt" and n.startswith(TSHIRTLIKE)
        from .keypoints import extreme_keypoints
        kt = KeypointTracker(pidx, V, tshirt_keypoints(V, F) if tsh else extreme_keypoints(V), F=F)
        ks = keypoint_sd_score(kt)
        seqs["hidden_p90_sd"][n] = np.array([hidden_p90_sd(pos[t], cov[t], fl[t]) for t in range(1, len(pos))])
        seqs["keypoint_sd"][n] = np.array([ks(pos[t], cov[t], fl[t]) for t in range(1, len(pos))])
        if G is not None:
            e = np.linalg.norm(pos[1:] - G[1:, pidx], axis=2) * 100
            kerr = np.array([max(np.linalg.norm(o["position"] - G[t, o["vid"]]) * 100
                                 for o in kt(pos[t], cov[t], fl[t]).values()) for t in range(1, len(pos))])
            err[n] = dict(mean=np.nanmean(e, 1), p90=np.nanpercentile(e, 90, axis=1), kp_max=kerr)
    names = list(seqs["hidden_p90_sd"]); sim = [n for n in names if n in err]
    res = dict(n_runs=len(names), n_sim=len(sim), window=window, far={}, auroc={})
    real = [n for n in names if n not in err]
    def loo(S, pool, a):                       # calibrate on pool minus the held-out run; alarm rate on held-out runs
        out = []
        for h in pool:
            m = UncertaintyMonitor(lambda **k: 0.0, alpha=a, window=window)
            m.calibrate([S[n] for n in pool if n != h])
            out.append(bool(len(m.run_alarms(S[h]))))
        return np.array(out)
    for sc, S in seqs.items():
        for a in alphas:
            al = loo(S, names, a); isim = np.array([n in err for n in names])
            res["far"][f"{sc}@{a}"] = dict(pooled_all=float(al.mean()), pooled_on_sim=float(al[isim].mean()),
                                           pooled_on_real=float(al[~isim].mean()),
                                           real_only=float(loo(S, real, a).mean()), sim_only=float(loo(S, sim, a).mean()))
        for lab in ("mean", "p90", "kp_max"):
            s = np.concatenate([windowed(S[n], window) for n in sim])
            y = np.concatenate([windowed(err[n][lab], window) > 5 for n in sim])
            clock = np.concatenate([np.linspace(0, 1, len(windowed(S[n], window))) for n in sim])   # baseline: time
            per = [auroc(windowed(S[n], window), windowed(err[n][lab], window) > 5) for n in sim]
            per = [x for x in per if x is not None]
            res["auroc"][f"{sc} vs {lab}_err>5cm"] = dict(auroc=auroc(s, y), clock_baseline=auroc(clock, y),
                                                         within_run_mean=float(np.mean(per)) if per else None,
                                                         within_run_n=len(per), positive_rate=float(y.mean()), n=int(len(y)))
    return res


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--parts", default="placement,tracking,metrics,grasp,monitor", help="comma list; merged into --out")
    a = ap.parse_args(argv)
    runs = _runs(); vr = [x for x in runs if x[0].startswith("Tshirt_") and os.path.exists(os.path.join(x[2], "ground_truth.npz"))]
    if a.quick:
        vr = vr[:3]
    R = json.load(open(a.out)) if a.out and os.path.exists(a.out) else {}
    fns = dict(placement=lambda: placement(runs), tracking=lambda: tracking(vr), metrics=lambda: metric_agreement(vr),
               monitor=lambda: monitor_eval(runs), grasp=lambda: grasp_eval(vr))
    dflt = lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
    for p in a.parts.split(","):
        R[p] = fns[p]()
        if a.out:
            json.dump(R, open(a.out, "w"), indent=1, default=dflt)
    print(json.dumps({p: R[p] for p in a.parts.split(",")}, indent=1, default=dflt))
    return R


if __name__ == "__main__":
    main(sys.argv[1:])
