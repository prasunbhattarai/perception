"""Real-data demo, part 2: run the filter on real RGBench folds (real TAPNext++ observations, real robot grippers,
sceptical filter "GRF", the 672-garment VR model) and score it WITHOUT hidden ground truth (single camera).

Label-free checks, for particles the tracker does not report at a frame ("hidden"):
  silhouette  share of hidden estimates that project OUTSIDE the observed cloth outline (dilated 4 px): impossible,
              anything there would be seen
  in front    share of hidden estimates more than 3 cm IN FRONT of the observed surface at their pixel: impossible
  reappear    when the tracker reports a particle again after >= 2 unreported frames: distance (cm) between the
              estimate one frame before and that report (tracker errors included, same for both methods)
  final       last frame: distance (cm) from every estimated particle to the nearest point of the real cloud
Baseline "hold last": unreported particles stay where they were last reported (no motion model, no filter).

Prediction (written 2 Dec 2026, before any run): the filter beats hold-last on reappearance (by 20-40%) and on the
final shape, and has fewer silhouette / in-front violations; absolute errors a few cm (spacing is 4.4 cm).
Usage: python -I studies/real/eval_rgbench.py <sequence> [...]
"""
import dataclasses, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import cv2
from scipy.spatial import cKDTree
import rgbench_io as io

OUT = os.path.join(ROOT, "studies", "results", "real")
EST = []


def _capture():
    from perception import metrics
    orig = metrics.Recorder.frame

    def frame(self, t, est, cov, truth, vis):
        EST.append((t, np.array(est, copy=True)))
        return orig(self, t, est, cov, truth, vis)
    metrics.Recorder.frame = frame


def config(seq):
    import step0_reference as S0
    base = [c for d_, m_, n_, c in S0.configs() if d_ == "vr_start" and m_.startswith("more data") and n_ == "noise current"][0]
    if os.environ.get("REAL_MODEL"):                       # e.g. a category model (studies/real/train_tops.py)
        base = dataclasses.replace(base, model_path=os.environ["REAL_MODEL"])
    return dataclasses.replace(base, name=f"real_{seq}", dataset="real", protocol="start", split=seq, episodes=[0],
                               obs_model="replay", r_obs=0.2, free_space="off", depth_order="off",
                               obs_params=dict(tracker="tapnextpp", texture="real", dir=OUT, gate_k=3.0, front=0.5,
                                               **json.loads(os.environ.get("REAL_OBS", "{}"))))


def to_camera(Xv, meta):
    sp, cx, cy = meta["spacing_m"], meta["cx"], meta["cy"]
    W = np.stack([Xv[..., 0] * sp + cx, Xv[..., 1] * sp + cy, (30.0 - Xv[..., 2]) * sp], -1)
    W2C = np.array(meta["W2C"])
    return W @ W2C[:3, :3].T + W2C[:3, 3]


def score(est, obs, meta, video, seq):
    """est (T, Q, 3) filter frame; obs: replay file (P, vis)."""
    f, cu, cv_, S = meta["f"], meta["cu"], meta["cv"], meta["size"]
    T = len(est); claim = obs["vis"]; P = obs["P"]
    sil, front, n_hid = 0, 0, 0
    for t in range(1, T):
        h = ~claim[t]
        if not h.any():
            continue
        C = to_camera(est[t, h], meta); u = np.round(np.c_[f * C[:, 0] / C[:, 2] + cu, f * C[:, 1] / C[:, 2] + cv_]).astype(int)
        ins = (u >= 0).all(1) & (u < S).all(1)
        m = cv2.dilate(video["mask"][t].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        on = np.zeros(len(C), bool); on[ins] = m[u[ins, 1], u[ins, 0]]
        D = np.full(len(C), np.inf); D[ins] = video["depth"][t][u[ins, 1], u[ins, 0]]
        sil += int((~on).sum()); front += int((on & np.isfinite(D) & (C[:, 2] < D - 0.03)).sum()); n_hid += len(C)
    rea = []
    for j in range(claim.shape[1]):
        gap = 0
        for t in range(1, T):
            if not claim[t, j]:
                gap += 1; continue
            if gap >= 2 and np.isfinite(P[t, j]).all():
                rea.append(np.linalg.norm(est[t - 1, j] - P[t, j]) * meta["spacing_m"] * 100)
            gap = 0
    s = io.sequence(seq); Pc, _ = io.read_pcd(s["files"][T - 1])
    fin = cKDTree(Pc).query(to_camera(est[T - 1], meta))[0] * 100
    return dict(hidden_estimates=n_hid, silhouette_violation=sil / max(n_hid, 1), in_front_violation=front / max(n_hid, 1),
                reappear_cm_median=float(np.median(rea)) if rea else float("nan"), reappear_events=len(rea),
                final_cm_median=float(np.median(fin)), final_cm_p90=float(np.percentile(fin, 90)))


def hold_last(obs, X0):
    P, v = obs["P"].astype(np.float64), obs["vis"]
    est = np.empty_like(P); cur = X0.copy()
    for t in range(len(P)):
        ok = v[t] & np.isfinite(P[t, :, 0]); cur[ok] = P[t, ok]; est[t] = cur
    return est


def main(seqs):
    from perception.harness.runner import run
    from perception.data import real as REAL
    key = "filter" + (("_" + os.environ["REAL_KEY"]) if os.environ.get("REAL_KEY") else "")
    if seqs and seqs[0] == "--constrain":                   # round 2: real-camera free-space constraint
        REAL.CONSTRAIN = True; key = "filter_constrained"; seqs = seqs[1:]
    elif seqs and seqs[0] == "--front-only":                # round 2b: only "not in front of the observed surface"
        REAL.CONSTRAIN = "front_only"; key = "filter_front_only"; seqs = seqs[1:]
    _capture()
    res = json.load(open(os.path.join(OUT, "eval.json"))) if os.path.exists(os.path.join(OUT, "eval.json")) else {}
    for seq in seqs:
        meta = json.load(open(os.path.join(OUT, f"{seq}_meta.json")))
        video = np.load(os.path.join(OUT, f"{seq}_video.npz"))
        obs = np.load(os.path.join(OUT, f"tapnextpp__{seq}__real__start_obs.npz"))
        ep = np.load(os.path.join(OUT, f"{seq}_episode.npz")); nodes = obs["nodes_global"]
        EST.clear(); rows, _ = run(config(seq))
        T = int(meta["frames"]); est = np.full((T, len(nodes), 3), np.nan); est[0] = ep["X"][0, 0, nodes]
        for t, e in EST:
            est[t] = e
        hl = hold_last(obs, ep["X"][0, 0, nodes].astype(np.float64))
        r = res.get(seq, {})
        r.update({key: score(est, obs, meta, video, seq), "hold_last": score(hl, obs, meta, video, seq),
                  "frames": T, "seconds": meta["seconds"], "tracked": int(len(nodes)), "spacing_cm": meta["spacing_m"] * 100,
                  "observed_share": float(obs["vis"].mean())})
        res[seq] = r
        np.save(os.path.join(OUT, f"{seq}_{key}_est.npy"), est)
        print(f"{seq}: tracked {len(nodes)}, observed {r['observed_share']:.2f}", flush=True)
        for k in [x for x in tuple(sorted(k for k in r if k.startswith("filter"))) + ("hold_last",) if x in r]:
            x = r[k]
            print(f"   {k:18s} reappear {x['reappear_cm_median']:.1f} cm (n={x['reappear_events']})  final {x['final_cm_median']:.1f} cm "
                  f"(p90 {x['final_cm_p90']:.1f})  outside outline {x['silhouette_violation']:.3f}  in front {x['in_front_violation']:.3f}", flush=True)
    json.dump(res, open(os.path.join(OUT, "eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
