"""9 Dec 2026: realistic plain-RGB depth: Depth Anything V2 Small, scale anchored ONLINE with no ground truth.
(Companion of studies/mono_depth_obs.py, whose 'anchored' variant used the robot arm and failed: 17 spacings error.)

Depth Anything gives relative inverse depth d per pixel. Per frame we need 1/z = a*(d - d_table) + 1/Z_TABLE:
  - shift from the TABLE (known distance; d_table = median model output on table pixels)
  - slope a from the FILTER ITSELF: least squares between the model output at the pixels the tracker claims visible
    and the depth the filter currently predicts for those points (forecast ensemble mean), 2 rounds of outlier
    removal (3 x MAD), then smoothed over time (a = 0.5 a_prev + 0.5 a_new); kept from the last frame if too few
    points (< 5) or too little relief. No ground truth is used. (Cloth / table pixel masks come from the render, i.e.
    a perfect cloth segmentation is assumed; the start frame t0 is initialised as in every benchmark.)
obs   writes studies/results/step2_mono_self/tapnextpp__<video>__pattern__<prot>_obs.npz with xy, dpix, dtab
eval  runs the shipped system on dev with MonoReplay (patched in for perception.filters.observe.Replay)
Usage: python -I studies/mono_self.py obs | eval
"""
import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
import mono_depth_obs as MD

OUT = os.path.join(ROOT, "studies", "results", "step2_mono_self")
Z_TABLE = 30.0
# Software fixes (9 Dec evening, user-approved), all default OFF = the measured "self" setting:
#   slope_ema  weight of the previous slope in the time smoothing of a (0.5 = original)
#   res_ema    per-point smoothing over time of the residual r = z_mono - z_forecast (0 = off)
#   shrink     use z = z_forecast + shrink * r_smoothed (1 = off; < 1 trusts the depth model less)
FIX = dict(slope_ema=0.5, res_ema=0.0, shrink=1.0)   # ADOPTED 10 Dec for plain-camera use: shrink=0.5 (studies/mono_fixes.py)
ADOPTED = dict(slope_ema=0.5, res_ema=0.0, shrink=0.5)


def obs():
    import torch
    from step2_render import render_video
    from mono_depth_check import model, predict
    os.makedirs(OUT, exist_ok=True)
    names = [str(x) for x in np.load(os.path.join(ROOT, "experiments", "vr", f"{os.environ.get('MONO_SPLIT', MD.SPLIT)}.npz"))["names"]]
    proc, net = model()
    for i, nm in enumerate(names):
        prots = [p for p in ("start", "mid") if not os.path.exists(os.path.join(OUT, f"tapnextpp__{nm}__pattern__{p}_obs.npz"))]
        if not prots:
            continue
        t1 = time.time(); g = render_video(nm, "pattern"); st = g["stored"]; size = g["rgb"].shape[1]
        D = np.concatenate([predict(proc, net, g["rgb"][st[j:j + 8]]) for j in range(0, len(st), 8)])
        Z = g["depth"][st]
        for p in prots:
            z0 = np.load(os.path.join(MD.STEP2, f"tapnextpp__{nm}__pattern__{p}.npz")); t0 = int(z0["t0"]); xy = z0["xy"]
            nf, Q = xy.shape[:2]; dpix = np.full((nf, Q), np.nan); dtab = np.zeros(nf)
            for k in range(nf):
                u = np.round(xy[k]).astype(int); ok = np.isfinite(xy[k]).all(1) & (u >= 0).all(1) & (u < size).all(1)
                surf = np.isfinite(Z[t0 + k]); ok[ok] &= surf[u[ok, 1], u[ok, 0]]
                dpix[k, ok] = D[t0 + k][u[ok, 1], u[ok, 0]]; dtab[k] = float(np.median(D[t0 + k][~surf]))
            np.savez_compressed(os.path.join(OUT, f"tapnextpp__{nm}__pattern__{p}_obs.npz"),
                                P=np.full((nf, Q, 3), np.nan, np.float32), vis=z0["vis"], nodes_global=z0["nodes"], t0=t0,
                                xy=xy.astype(np.float32), dpix=dpix.astype(np.float32), dtab=dtab.astype(np.float32), size=size)
        print(f"{i + 1}/{len(names)} {nm} ({time.time() - t1:.0f}s)", flush=True)
        del g, D, Z
        torch.cuda.empty_cache()


def make_mono_replay():
    from perception.filters import observe
    from step2_render import FOCAL, SIZE
    Base = observe.Replay

    class MonoReplay(Base):
        def __init__(self, ep, params=None, D=None, r_obs=0.1):
            super().__init__(ep, params, D, r_obs)
            prot = "start" if ep.t0 == 0 else "mid"
            z = np.load(os.path.join(OUT, f"tapnextpp__{ep.name}__pattern__{prot}_obs.npz"))
            self.xy, self.dpix, self.dtab, self.size = z["xy"], z["dpix"], z["dtab"], int(z["size"])
            self.P = self.P.copy(); self.a = None; self.f = FOCAL * self.size / SIZE
            self.r = np.full(len(self.V[0]), np.nan)

        def __call__(self, t, ens, trans):
            k = t - self.ep.t0
            d, dt = self.dpix[k].astype(np.float64), float(self.dtab[k])
            claim = self.V[k].astype(bool) & np.isfinite(d)
            x = d - dt; mz = ens.mean(0)[:, 2]; y = 1.0 / mz - 1.0 / Z_TABLE
            sel = claim & np.isfinite(y)
            a_new = None
            for _ in range(3):
                if sel.sum() < 5 or np.sum(x[sel] ** 2) < 1e-9:
                    a_new = None; break
                a_new = float(np.sum(x[sel] * y[sel]) / np.sum(x[sel] ** 2))
                r = np.abs(a_new * x - y); mad = np.median(r[sel]) + 1e-12
                sel = sel & (r <= 3 * 1.4826 * mad)
            if a_new is not None and np.isfinite(a_new) and a_new > 0:
                self.a = a_new if self.a is None else FIX["slope_ema"] * self.a + (1 - FIX["slope_ema"]) * a_new
            P = np.full((len(d), 3), np.nan)
            if self.a is not None:
                zz = 1.0 / np.clip(self.a * x + 1.0 / Z_TABLE, 1.0 / 60, 1.0 / 5)
                if FIX["res_ema"] > 0 or FIX["shrink"] < 1:
                    r = zz - mz
                    b = FIX["res_ema"]
                    rs = np.where(np.isfinite(self.r) & np.isfinite(r), b * self.r + (1 - b) * r, r)
                    self.r = np.where(np.isfinite(r), rs, np.nan)
                    zz = mz + FIX["shrink"] * rs
                ok = np.isfinite(zz) & np.isfinite(self.xy[k]).all(1)
                P[ok] = np.c_[(self.xy[k][ok] - self.size / 2) * zz[ok, None] / self.f, zz[ok]]
            self.P[k] = P
            return super().__call__(t, ens, trans)
    return MonoReplay


def evaluate():
    import dataclasses
    from perception.filters import observe
    import step4_layers as S4
    import settle_mode as SM
    res = json.load(open(MD.RES)); E = res.setdefault("eval", {})
    split = os.environ.get("MONO_SPLIT", MD.SPLIT); tag = os.environ.get("MONO_TAG", "self")
    orig_cfg, orig_rep = S4.configs, observe.Replay
    S4.configs = lambda: {k: (dataclasses.replace(c, obs_params={**c.obs_params, "dir": OUT}) if c.obs_model == "replay" else c)
                          for k, c in orig_cfg().items()}
    observe.Replay = make_mono_replay()
    try:
        for ds in ("vr_start", "vr_mid"):
            key = f"{tag}_{ds}" if split == "dev" else f"{split}__{tag}_{ds}"
            if key in E:
                continue
            E[key] = SM.evaluate(split, None, ds, "A1"); json.dump(res, open(MD.RES, "w"), indent=1)
            r = E[key]
            print(f"{key}: mean {r['mean_cm']:.3f} cm, A3 {r['a3']:.1%}, A5 {r['a5']:.1%}, median hidden {r['median_hidden']:.3f}, "
                  f"wrong layer {r['wrong_layer']:.1%} ({r['minutes']:.1f} min)", flush=True)
    finally:
        S4.configs, observe.Replay = orig_cfg, orig_rep


if __name__ == "__main__":
    {"obs": obs, "eval": evaluate}[sys.argv[1]]()
