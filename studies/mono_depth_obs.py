"""9 Dec 2026 (user-approved): how much accuracy do we lose with an ORDINARY camera + software depth?

Every replay benchmark back-projects the tracker's pixels with the RENDERED, perfect depth
(studies/step2_trackers.cmd_obs), i.e. it assumes a perfect depth camera. Here the same TAPNext++ pixel tracks are
back-projected with depth from Depth Anything V2 Small (Apache-2.0, third_party/checkpoints/depth_anything_v2_small)
run on the same rendered RGB the tracker saw. Its output is relative inverse depth, so each frame needs an affine map
1/z = a*d + b:
  A "oracle"    fitted per frame to the TRUE depth of the cloth pixels: best case for this depth model
  B "anchored"  fitted per frame using only what a real robot setup knows: the table (known distance, z = 30) and
                the robot arm (known geometry; arm pixels and their depth from the render); frames with no arm in view
                keep the last arm frame's slope and refit the shift on the table (before the first arm frame: the
                video's median slope over its arm frames, a small look-ahead, stated)
Writes studies/results/step2_mono_{oracle,anchored}/tapnextpp__<video>__pattern__<prot>_obs.npz (same format as
step2), plus depth-error stats at the tracked visible points. Then runs the shipped system (TAPNext++ + sceptical,
v2 + gates, resample 0.25) on dev with each, vs perfect depth (baseline: studies/results/settle_mode.json dev base).
Measurement only. Usage: python -I studies/mono_depth_obs.py obs | eval | table   (log studies/mono_depth_log.txt)
"""
import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np

SPLIT = "dev"; Z_TABLE = 30.0; ARM_MAX_Z = 5.0
STEP2 = os.path.join(ROOT, "studies", "results", "step2")
OUT = {v: os.path.join(ROOT, "studies", "results", f"step2_mono_{v}") for v in ("oracle", "anchored")}
RES = os.path.join(ROOT, "studies", "results", "mono_depth_obs.json")


def fit(d, inv):
    return np.linalg.lstsq(np.c_[d, np.ones_like(d)], inv, rcond=None)[0]


def obs():
    import torch
    from step2_render import render_video
    from step2_trackers import backproject
    from mono_depth_check import model, predict
    for d in OUT.values():
        os.makedirs(d, exist_ok=True)
    names = [str(x) for x in np.load(os.path.join(ROOT, "experiments", "vr", f"{SPLIT}.npz"))["names"]]
    proc, net = model(); res = json.load(open(RES)) if os.path.exists(RES) else {}; S = res.setdefault("depth_err", {})
    rng = np.random.default_rng(0)
    for i, nm in enumerate(names):
        prots = [p for p in ("start", "mid") if not all(os.path.exists(os.path.join(OUT[v], f"tapnextpp__{nm}__pattern__{p}_obs.npz")) for v in OUT)]
        if not prots:
            continue
        t1 = time.time(); g = render_video(nm, "pattern"); st = g["stored"]
        D = np.concatenate([predict(proc, net, g["rgb"][st[j:j + 8]]) for j in range(0, len(st), 8)])   # (T, H, W)
        Z = g["depth"][st]; coef = {"oracle": [], "anchored": []}; arm_a = []
        for k in range(len(st)):
            z, d = Z[k], D[k]
            cloth = np.isfinite(z) & (z >= ARM_MAX_Z); arm = np.isfinite(z) & (z < ARM_MAX_Z); table = ~np.isfinite(z)
            coef["oracle"].append(fit(d[cloth], 1.0 / z[cloth]))
            if arm.sum() >= 50:
                ti = rng.choice(np.flatnonzero(table.ravel()), min(5000, int(table.sum())), replace=False)
                ai = np.flatnonzero(arm.ravel())
                c = fit(np.r_[d.ravel()[ti], d.ravel()[ai]], np.r_[np.full(len(ti), 1 / Z_TABLE), 1.0 / z.ravel()[ai]])
                coef["anchored"].append(c); arm_a.append(c[0])
            else:
                coef["anchored"].append(None)
        a0 = float(np.median(arm_a)) if arm_a else None
        last = a0
        for k in range(len(st)):                                         # frames without the arm: last slope, table shift
            c = coef["anchored"][k]
            if c is None:
                tab = ~np.isfinite(Z[k])
                a = last if last is not None else 0.0
                b = 1 / Z_TABLE - a * float(np.median(D[k][tab]))
                coef["anchored"][k] = np.array([a, b])
            else:
                last = c[0]
        for p in prots:
            z0 = np.load(os.path.join(STEP2, f"tapnextpp__{nm}__pattern__{p}.npz")); t0 = int(z0["t0"]); xy = z0["xy"]
            for v in OUT:
                P = []
                for k in range(len(xy)):
                    a, b = coef[v][t0 + k]
                    zm = 1.0 / np.clip(a * D[t0 + k] + b, 1.0 / 200, None)          # depth image from mono depth (<= 200)
                    zm = np.where(np.isfinite(Z[t0 + k]), zm, np.inf)               # no surface where the render has none
                    P.append(backproject(xy[k], zm, g["rgb"].shape[1]))
                P = np.stack(P)
                Ptrue = np.stack([backproject(xy[k], Z[t0 + k], g["rgb"].shape[1]) for k in range(len(xy))])
                ok = np.isfinite(P[..., 2]) & np.isfinite(Ptrue[..., 2]) & z0["vis"].astype(bool)
                e = np.abs(P[..., 2] - Ptrue[..., 2])[ok]
                S.setdefault(v, []).append(dict(video=nm, prot=p, med=float(np.median(e)) if len(e) else None,
                                                p90=float(np.percentile(e, 90)) if len(e) else None))
                np.savez_compressed(os.path.join(OUT[v], f"tapnextpp__{nm}__pattern__{p}_obs.npz"), P=P.astype(np.float32),
                                    vis=z0["vis"], nodes_global=z0["nodes"], t0=t0)
        json.dump(res, open(RES, "w"), indent=1)
        last_rows = {v: S[v][-1] for v in OUT}
        print(f"{i + 1}/{len(names)} {nm}: depth err at tracked pts median oracle {last_rows['oracle']['med']:.2f} / anchored "
              f"{last_rows['anchored']['med']:.2f} spacings ({time.time() - t1:.0f}s)", flush=True)
        del g, D, Z
        torch.cuda.empty_cache()


def evaluate():
    import dataclasses
    import step4_layers as S4
    import settle_mode as SM
    res = json.load(open(RES)); E = res.setdefault("eval", {})
    orig = S4.configs
    for v, d in OUT.items():
        if v not in os.environ.get("MONO_EVAL", "oracle,anchored").split(","):
            continue
        S4.configs = lambda _d=d: {k: (dataclasses.replace(c, obs_params={**c.obs_params, "dir": _d}) if c.obs_model == "replay" else c)
                                   for k, c in orig().items()}
        try:
            for ds in ("vr_start", "vr_mid"):
                key = f"{v}_{ds}"
                if key in E:
                    continue
                E[key] = SM.evaluate(SPLIT, None, ds, "A1"); json.dump(res, open(RES, "w"), indent=1)
                r = E[key]
                print(f"{key}: mean {r['mean_cm']:.3f} cm, A3 {r['a3']:.1%}, A5 {r['a5']:.1%}, median hidden {r['median_hidden']:.3f}, "
                      f"wrong layer {r['wrong_layer']:.1%} ({r['minutes']:.1f} min)", flush=True)
        finally:
            S4.configs = orig
    table()


def table():
    res = json.load(open(RES)); base = json.load(open(os.path.join(ROOT, "studies", "results", "settle_mode.json")))["dev"]
    for v in OUT:
        R = [r for r in res["depth_err"].get(v, []) if r["med"] is not None]
        if R:
            print(f"depth error at tracked visible points, {v}: median {np.median([r['med'] for r in R]):.2f} spacings, "
                  f"p90 {np.median([r['p90'] for r in R]):.2f} (1 spacing ~ 4 cm)")
    print("\nDEV (70 garments), shipped system (TAPNext++ + sceptical, v2 + gates), moving frames")
    print("depth source | start: mean cm / A3 / A5 | mid: mean cm / A3 / A5")
    rows = [("perfect depth camera (all benchmarks so far)", base.get("base_vr_start"), base.get("base_vr_mid"))]
    rows += [(f"Depth Anything Small, {v}", res.get("eval", {}).get(f"{v}_vr_start"), res.get("eval", {}).get(f"{v}_vr_mid")) for v in OUT]
    for name, s, m in rows:
        f = lambda r: f"{r['mean_cm']:.2f} / {r['a3']:.1%} / {r['a5']:.1%}" if r else "-"
        print(f"{name} | {f(s)} | {f(m)}")


if __name__ == "__main__":
    {"obs": obs, "eval": evaluate, "table": table}[sys.argv[1]]()
