"""Hidden-state model in the SDK (7 Dec 2026).

1. equivalence: perception.models.hidden_state.HiddenStateConstraint (packaged) gives the same output as the research plug-in
   that passed the pre-set tests (studies/hidden_model.make_constrain), for modes resample / shift / pull, on the shipped
   weights and random inputs over several frames (tolerance 1e-9 spacings).
2. sdk: DeformableTracker(hidden_model="tshirt") runs on the recorded real fold (RGBench, recorded TAPNext++ output):
   every frame finite positions and covariances, hidden particles differ from the default tracker, observed ones are
   unaffected at frame 1, the honesty report runs, and the layer-ambiguity score is NaN on observed points and
   present on predicted ones (None without the model).
3. misuse: n_particles != 225 is rejected.
Usage (repository root, .venv): CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m tests.test_hidden_state
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies"), os.path.join(ROOT, "studies", "real")]
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False

WEIGHTS = os.path.join(ROOT, "perception", "sdk", "models", "hidden_tshirt_v2.pt")


def equivalence():
    import hidden_model as H
    from perception.models import hidden_state as HS
    net, dev = HS.load_net(WEIGHTS)
    rng = np.random.default_rng(0); Q, T, Ne = 180, 6, 48
    X = np.cumsum(rng.normal(0, 0.3, (T, Q, 3)), 0) + rng.normal(0, 5, (1, Q, 3)); X[..., 2] += 28
    g = rng.normal(0, 3, (T, 2, 3)); gf = rng.random((T, 2)) < 0.5
    worst = {}
    # every mode without gates, and the shipped setting (resample 0.25 + gates min_obs 10, gap 1.0); some frames with
    # almost nothing observed so the min_obs gate is exercised
    cases = [(m, 0.5, 0, None) for m in ("resample", "shift", "pull")] + [("resample", 0.25, 10, 1.0)]
    for mode, beta, mo, gp in cases:
        H.PLUG_MODE = mode; H.GATE_MIN_OBS, H.GATE_GAP = mo, (gp if gp else np.inf)
        ref = H.make_constrain(net, X, np.arange(Q), g, gf, 0, X[0].copy(), beta)
        pkg = HS.HiddenStateConstraint(net, dev, X[0], g, gf, 0, X[0].copy(), beta=beta, mode=mode, min_obs=mo, gap=gp)
        d = 0.0
        for t in range(1, T):
            vis = rng.random(Q) < (0.6 if t % 3 else 0.03); Zt = np.where(vis[:, None], X[t] + rng.normal(0, 0.1, (Q, 3)), np.nan)
            ens = X[t][~vis][None] + rng.normal(0, 0.5, (Ne, (~vis).sum(), 3))
            a = ref(t, ens.copy(), vis, Zt); b = pkg(t, ens.copy(), vis, Zt)
            d = max(d, float(np.abs(a - b).max()))
        worst[f"{mode}_b{beta}_minobs{mo}_gap{gp}"] = d
    H.PLUG_MODE = "pull"; H.GATE_MIN_OBS, H.GATE_GAP = 0, np.inf
    return worst, all(v <= 1e-9 for v in worst.values())


def sdk_run(seq="green_tshirt_fold_2025-07-28-18-21-20"):
    import rgbench_io as io
    from build_rgbench import INIT
    from perception.sdk import DeformableTracker, ReplayPointTracker
    OUT = os.path.join(ROOT, "studies", "results", "real")
    meta = json.load(open(os.path.join(OUT, f"{seq}_meta.json")))
    video = dict(np.load(os.path.join(OUT, f"{seq}_video.npz"))); ep = np.load(os.path.join(OUT, f"{seq}_episode.npz"))
    obs = np.load(os.path.join(OUT, f"tapnextpp__{seq}__real__start_obs.npz"))
    V, F = io.read_obj(io.mesh_path(meta["garment"]))
    gpos, gflag = ep["gpos"][0].astype(np.float64), ep["gflag"][0]
    outs = {}
    for hm in (None, "tshirt"):
        tr = DeformableTracker(V + INIT, F, (meta["f"], meta["f"], meta["cu"], meta["cv"]), np.array(meta["W2C"]),
                               preset="tshirt", point_tracker=ReplayPointTracker(obs["xy"], obs["vis"]), session=seq, hidden_model=hm)
        P, C, O, AM = [], [], [], []
        for k in range(int(meta["frames"])):
            grips = [(tr.frames.to_table(gpos[k, h]) if gflag[k, h] else None, bool(gflag[k, h])) for h in range(gpos.shape[1])]
            o = tr.step(video["rgb"][k], video["depth"][k], grips, mask=video["mask"][k])
            P.append(o.positions[tr.nodes]); C.append(o.covariance[tr.nodes]); O.append(o.observed[tr.nodes])
            AM.append(None if o.ambiguity is None else o.ambiguity[tr.nodes])
        outs[hm] = (np.array(P), np.array(C), np.array(O), tr, AM)
    P0, _, O0, _, AM0 = outs[None]; P1, C1, O1, tr1, AM1 = outs["tshirt"]
    finite = bool(np.isfinite(P1[1:]).all() and np.isfinite(C1[1:]).all())
    hid = ~O1[1:]
    moved = float(np.nanmax(np.linalg.norm(P1[1:] - P0[1:], axis=-1)[hid])) if hid.any() else 0.0
    obs1 = O1[1] & O0[1]
    same_obs_f1 = float(np.abs(P1[1][obs1] - P0[1][obs1]).max()) if obs1.any() else 0.0
    rep = tr1.honesty_report()
    # layer-ambiguity score: None without the model; with it, NaN on observed points, finite >= 0 on some predicted ones
    A1 = np.array(AM1[1:]); hidA = ~O1[1:]
    amb_ok = (all(a is None for a in AM0) and np.isnan(A1[~hidA]).all() and np.isfinite(A1[hidA]).any()
              and (A1[np.isfinite(A1)] >= 0).all())
    amb = dict(ok=bool(amb_ok), predicted_with_score=float(np.isfinite(A1[hidA]).mean()) if hidA.any() else 0.0,
               median_m=float(np.nanmedian(A1)) if np.isfinite(A1).any() else None)
    ok = finite and moved > 1e-4 and same_obs_f1 < 1e-9 and amb_ok
    return dict(frames=len(P1), finite=finite, max_hidden_change_m=moved, max_observed_change_frame1_m=same_obs_f1,
                honesty_report=rep, ambiguity=amb), ok


def misuse():
    from perception.sdk import DeformableTracker
    V = np.random.default_rng(0).normal(0, 0.1, (400, 3)); F = np.array([[0, 1, 2]])
    try:
        DeformableTracker(V, F, (500, 500, 320, 240), np.eye(4), n_particles=100, hidden_model="tshirt")
    except ValueError:
        return True
    return False


def main():
    res = {}
    res["equivalence_max_abs_diff"], e_ok = equivalence()
    res["sdk"], s_ok = sdk_run()
    m_ok = misuse(); res["misuse_rejected"] = m_ok
    ok = e_ok and s_ok and m_ok
    res["result"] = "PASS" if ok else "FAIL"
    print(json.dumps(res, indent=1, default=str))
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
