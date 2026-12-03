"""N10 (3 Dec 2026, interdisciplinary round): value of THROUGH-OCCLUSION beacons sewn into the garment.

Technology transfer being tested: surgical electromagnetic trackers (NDI Aurora / Polhemus class, mm accuracy through
non-metallic material), magnet + magnetometer localisation, UWB / RFID tags. All observe a few garment points even when
they are buried under folds. Previous research: buried-cloth motion is almost unobservable from the camera (Gramian:
98% of hidden directions get < 1% of a direct observation's information). Question: how many always-observed points
does the full 48-member EnKF (with covariance localisation, which spreads a point's information to its neighbours)
need to materially reduce hidden error?

Method: the simulated-tracker reference configuration (more-data model, current noise; dev 70; step4_layers configs),
unchanged except that K "beacon" particles are never occluded (ep.V[:, beacon] = True), so the tracks observation
model always observes and identifies them with the ordinary observation noise (r_obs 0.1 + tracker noise ≈ 4–8 mm:
EM-tracker class). Beacons = K particles spread over the garment by farthest-point sampling of the frame-0 positions
of the tracked nodes. Beacons drop out of the hidden-error set (they are never hidden); K ≤ 16 of ~90–220 nodes.
PREDICTION (written before the run): K = 8 lowers median hidden error by 10–25%, K = 16 by 20–40%, K = 4 by 5–12%.
GO RULE: K = 8 ≥ 15% better on both protocols (paired Wilcoxon p < 0.05) -> through-cloth point tracking is worth a
hardware test-kit study (EM / magnetic); < 5% -> the filter cannot spread point information into buried patches and
dense sensing would be needed.
Usage: python -I studies/nd_beacons.py run <vr_mid|vr_start> | table
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
import step4_layers as S4
from perception.data import vr

OUT = os.path.join(ROOT, "studies", "results", "nd_beacons.json")
KS = (4, 8, 16)


def fps_idx(P, k):
    idx = [int(np.argmin(P[:, 1]))]
    d = np.linalg.norm(P - P[idx[0]], axis=1)
    for _ in range(k - 1):
        j = int(d.argmax()); idx.append(j); d = np.minimum(d, np.linalg.norm(P - P[j], axis=1))
    return np.array(idx)


def patch_build(K):
    orig = vr.build

    def build(dd, e, protocol, rng):
        ep = orig(dd, e, protocol, rng)
        if ep is None or K == 0:
            return ep
        b = fps_idx(ep.X[0], min(K, ep.Q))
        V = ep.V.copy(); V[:, b] = True
        ep = dataclasses.replace(ep, V=V)
        ep.meta["beacons"] = b
        return ep
    return orig, build


def configs(ds):
    ref = S4.configs()[(ds, "simulated tracker")]
    return ref, {K: dataclasses.replace(ref, name=f"ndbeacon{K}_{ds}") for K in KS}


def cmd_run(ds):
    from perception.harness.runner import run
    from perception.harness import store
    ref, cfgs = configs(ds)
    for K, cfg in [(0, ref)] + list(cfgs.items()):
        d = store.run_dir(cfg)
        if (d / "meta.json").exists():
            continue
        orig, build = patch_build(K)
        vr.build = build
        try:
            rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
        finally:
            vr.build = orig
        print(f"done K={K} {cfg.name} median hid={np.median([r['err_hidden'] for r in rows]):.4f}", flush=True)


def cmd_table():
    from scipy.stats import wilcoxon
    import phase4_pilot as P
    res = {}
    for ds in ("vr_mid", "vr_start"):
        ref, cfgs = configs(ds)
        try:
            b_ = P.load(ref)
        except Exception as ex:
            print(ds, "reference missing", ex); continue
        pb = {r["episode"]: r["err_hidden"] for r in b_[0]}
        res[ds] = {"ref_median": float(np.median(list(pb.values())))}
        for K, cfg in cfgs.items():
            try:
                a_ = P.load(cfg)
            except Exception:
                continue
            if not a_ or a_[0] is None:
                continue
            pa = {r["episode"]: r["err_hidden"] for r in a_[0]}
            k = sorted(set(pa) & set(pb)); a = np.array([pa[e] for e in k]); b = np.array([pb[e] for e in k])
            cov = [r.get("cov95") for r in a_[0] if r.get("cov95") is not None]
            res[ds][f"K{K}"] = dict(n=len(k), median=float(np.median(a)), change=float(np.median(a) / np.median(b) - 1),
                                    wins=float(np.mean(a < b)), p=float(wilcoxon(a, b).pvalue),
                                    cov95=float(np.mean(cov)) if cov else None)
        print(ds, json.dumps(res[ds]))
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        cmd_run(sys.argv[2])
    else:
        cmd_table()
