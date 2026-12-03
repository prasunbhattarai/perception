"""Step 4 option 2, headroom check BEFORE building: can "cloth does not stretch" tethers to the VISIBLE particles
localise hidden ones? A hidden particle i and a visible particle j satisfy |x_i - x_j| <= G_ij (along-cloth distance).
Read-only (inspect hook) on today's best setup (real tracker, current noise, dev 70):
  violation   max_j (|m_i - x_j| - G_ij) of the member mean m_i, at wrong-layer and right-layer particle-frames
  projected   error after projecting m_i onto the tether constraints (20 averaged-correction sweeps), using TRUE
              visible positions (upper bound for a real filter, which sees noisy tracker positions)
Truth itself is also checked (calibration: violation should be ~0).
Prediction (written 3 Dec 2026, before the run): wrong-layer means violate by > 0.5 spacing in 30-50% of events;
projection cuts the hidden error by 5-12% (upper bound).
Go rule: build the in-filter constraint only if the projected (upper-bound) error is >= 6% lower on VR-mid.
Usage: python -I studies/step4_tether.py [episodes]
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
from perception.data import vr
from perception.harness.runner import run
import step4_layers as S4

OUT = os.path.join(ROOT, "studies", "results", "step4_tether.json")


def project(m, Xv, Gv, sweeps=20):
    """m (h,3), Xv (v,3), Gv (h,v) -> m moved so |m_i - Xv_j| <= Gv_ij (averaged corrections)."""
    for _ in range(sweeps):
        d = m[:, None] - Xv[None]; r = np.linalg.norm(d, axis=-1) + 1e-9
        ex = np.maximum(r - Gv, 0); k = (ex > 0).sum(1)
        if not k.any():
            break
        corr = -(ex / r)[..., None] * d
        m = m + corr.sum(1) / np.maximum(k, 1)[:, None]
    return m


def main(n):
    d = vr.load("dev"); orig = vr.build; A = {k: [] for k in ("err", "proj", "wrong", "viol", "tviol")}

    def build(dd, e, protocol, rng):
        ep = orig(dd, e, protocol, rng)
        if ep is None:
            return None
        nodes = np.asarray(ep.meta["nodes"]); Xf = dd["X"][e].astype(np.float64); G = dd["geo"][e].astype(np.float64)
        G = np.where(np.isfinite(G), G, G[np.isfinite(G)].max())

        def inspect(t, ens):
            vis = ep.V[t]; hid = np.flatnonzero(~vis)
            if not len(hid) or vis.sum() < 3:
                return
            gi, gv = nodes[hid], nodes[vis]; Xt = Xf[t]; m = ens[:, hid].mean(0)
            own = np.linalg.norm(m - Xt[gi], axis=1)
            dm = np.linalg.norm(m[:, None] - Xt[None], axis=-1); k = dm.argmin(1)
            wrong = (G[gi, k] > S4.WRONG) & (dm.min(1) < own)
            Gv = G[np.ix_(gi, gv)]; Xv = Xt[gv]
            viol = (np.linalg.norm(m[:, None] - Xv[None], axis=-1) - Gv).max(1)
            tviol = (np.linalg.norm(Xt[gi][:, None] - Xv[None], axis=-1) - Gv).max(1)
            pm = project(m.copy(), Xv, Gv)
            A["err"].append(own); A["proj"].append(np.linalg.norm(pm - Xt[gi], axis=1))
            A["wrong"].append(wrong); A["viol"].append(viol); A["tviol"].append(tviol)
        ep.meta["inspect"] = inspect
        return ep
    vr.build = build
    res = {}
    for (ds, tag), cfg in S4.configs().items():
        if tag != "TAPNext++ + sceptical":
            continue
        for k in A:
            A[k] = []
        rows, _ = run(dataclasses.replace(cfg, name=f"s4t_{ds}", episodes=list(range(n))), data=d)[:2]
        e, p, w, v, tv = (np.concatenate(A[k]) for k in ("err", "proj", "wrong", "viol", "tviol"))
        r = dict(particle_frames=int(len(e)), mean_err=float(e.mean()), mean_err_projected=float(p.mean()),
                 change=float(p.mean() / e.mean() - 1), change_wrong_layer=float(p[w].mean() / e[w].mean() - 1),
                 change_right_layer=float(p[~w].mean() / e[~w].mean() - 1),
                 wrong_viol_gt_0p5=float((v[w] > 0.5).mean()), right_viol_gt_0p5=float((v[~w] > 0.5).mean()),
                 truth_viol_p99=float(np.percentile(tv, 99)))
        res[ds] = r
        print(f"{ds:8s} hidden err (mean over particle-frames) {r['mean_err']:.3f} -> projected {r['mean_err_projected']:.3f} "
              f"({r['change'] * 100:+.1f}%; wrong-layer {r['change_wrong_layer'] * 100:+.1f}%, right-layer "
              f"{r['change_right_layer'] * 100:+.1f}%) | violation > 0.5: wrong-layer {r['wrong_viol_gt_0p5']:.0%}, "
              f"right-layer {r['right_viol_gt_0p5']:.0%} | truth violation p99 {r['truth_viol_p99']:.2f}", flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    vr.build = orig


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 70)
