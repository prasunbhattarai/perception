"""SDK v2 acceptance test: does the SHIPPED streaming SDK reproduce the research pipeline's official realistic numbers?

The research arm (studies/wg_check.py WGFPA, reports/Whole-garment tracking 2026-12-16.md) ran offline in two passes.
The SDK runs live, one frame at a time (perception/sdk/wholegarment.py lists the differences). Same inputs as research:
VR-Folding official_val20 (the 14 validation videos of the research round), pattern texture rendered at 5x the stored
rate (TAPNext++ sees every rendered frame via tr.advance, the filter steps on stored frames), perfect rendered depth,
vision-hand-tracker hands (studies/results/hands_est_official_val20), true first-frame mesh as the template.
Score = the research scorer (studies/e2_completion.complete_video): every mesh vertex, moving frames, cm.

PRE-SET RULE (16 Dec 2026, before any run): the SDK port is ACCEPTED if its whole-garment mean on these 14 videos is at
most +3% worse than the research arm (research WGFPA val 2.06 cm) and per-video paired Wilcoxon does not show it worse
at p < 0.05 with a mean difference > +3%. Otherwise the port is not equivalent and the differences must be fixed.

Arms: wg      whole_object=True (late tracks, rule A births, whole-garment model), the v2 default for whole garments
      start   whole_object=False (first-frame-visible particles + skinning), compare research official_val20 (LBS)

Usage: python -I studies/sdk_v2_val.py run [arm] [n]   |   python -I studies/sdk_v2_val.py table
"""
import glob, json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
OUT = os.path.join(ROOT, "studies", "results", "sdk_v2_val.json")
RES = os.path.join(ROOT, "studies", "results", "e2_completion")
HANDS = os.path.join(ROOT, "studies", "results", "hands_est_official_val20")
REF = {"wg": "official_val20_WGFPA", "start": "official_val20"}
Z_TABLE, MOVE_THR = 30.0, 0.02


def names():
    return sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(RES, REF["wg"], "*.json")))


def run_video(name, arm):
    import torch
    import step2_render as R, e0_physics_forecast as E0
    from scipy.spatial import cKDTree
    from vrf_convert import fps
    from perception.sdk import DeformableTracker
    raw = np.load(E0.raw_file(name)); V = raw["verts"].astype(np.float64); F = raw["faces"].astype(np.int64)
    pidx = fps(V[0], 225); s = float(np.median(cKDTree(V[0, pidx]).query(V[0, pidx], 2)[0][:, 1]))
    y_tab = V[..., 1].min(); cx, cz = V[0, :, 0].mean(), V[0, :, 2].mean()
    Vt = np.stack([V[..., 0], V[..., 2], V[..., 1] - y_tab], -1)                         # table frame, metres
    W2C = np.array([[1, 0, 0, -cx], [0, 1, 0, -cz], [0, 0, -1, Z_TABLE * s], [0, 0, 0, 1]])
    vid = R.render_video(name, "pattern", interp=5)
    depth = vid["depth"]; depth *= np.float32(s)                                         # in place (memory)
    h = np.load(os.path.join(HANDS, f"{name}.npz")); G, GF = h["g"], h["gf"]
    T = len(vid["stored"])
    tr = DeformableTracker(Vt[0], F, (R.FOCAL, R.FOCAL, R.SIZE / 2, R.SIZE / 2), W2C, preset="tshirt", session=name,
                           whole_object=(arm == "wg"), capacity=T + 2)
    Xc = np.stack([(V[:, pidx, 0] - cx) / s, (V[:, pidx, 2] - cz) / s, Z_TABLE - (V[:, pidx, 1] - y_tab) / s], -1)
    sc, moving, ms = [], [], []
    st = list(vid["stored"])
    for k in range(min(T, len(G))):
        grip = [((G[k, j, 0] * s + cx, G[k, j, 1] * s + cz, (Z_TABLE - G[k, j, 2]) * s) if GF[k, j] else None, bool(GF[k, j]))
                for j in range(2)]
        if k > 0:
            for f in range(st[k - 1] + 1, st[k]):
                tr.advance(vid["rgb"][f])
        t0 = time.time()
        o = tr.step(vid["rgb"][st[k]], depth[st[k]], grip)
        ms.append(time.time() - t0)
        if k == 0:
            continue
        M = tr.mesh(o)
        e = np.linalg.norm(M - Vt[k], axis=1) * 100
        sc.append(float(e.mean()))
        moving.append(bool(np.linalg.norm(Xc[k] - Xc[k - 1], axis=1).mean() > MOVE_THR))
    torch.cuda.empty_cache()
    n_born = int(tr.births.born.sum() - tr._trk_rows.size) if tr.births is not None else 0
    return dict(name=name, scores=sc, moving=moving, step_ms=float(np.median(ms[1:]) * 1000), born=n_born,
                tracked0=int(len(tr.nodes)))


def ref_video(name, arm):
    r = json.load(open(os.path.join(RES, REF[arm], f"{name}.json")))
    return float(np.mean([x[0] for x, m in zip(r["scores"]["LBS"], r["moving"]) if m]))


def cmd_run(arm="wg", n=None):
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    A = res.setdefault(arm, {})
    for nm in names()[: int(n) if n else None]:
        if nm in A:
            continue
        t0 = time.time(); r = run_video(nm, arm)
        mv = [x for x, m in zip(r["scores"], r["moving"]) if m]
        r["mean_cm"] = float(np.mean(mv)); r["ref_cm"] = ref_video(nm, arm)
        A[nm] = r; json.dump(res, open(OUT, "w"), indent=1)
        print(f"{arm} {nm}: SDK {r['mean_cm']:.2f} cm vs research {r['ref_cm']:.2f} | births {r['born']} | "
              f"{r['step_ms']:.0f} ms/filter step | {time.time() - t0:.0f}s", flush=True)
    cmd_table()


def cmd_table():
    from scipy.stats import wilcoxon
    res = json.load(open(OUT))
    for arm, A in res.items():
        if not A:
            continue
        R = list(A.values())
        allf = np.array([x for r in R for x, m in zip(r["scores"], r["moving"]) if m])
        refs = [json.load(open(os.path.join(RES, REF[arm], f"{r['name']}.json"))) for r in R]
        rall = np.array([x[0] for q in refs for x, m in zip(q["scores"]["LBS"], q["moving"]) if m])
        a, b = np.array([r["mean_cm"] for r in R]), np.array([r["ref_cm"] for r in R])
        p = float(wilcoxon(a, b).pvalue) if len(a) > 5 else float("nan")
        d = allf.mean() / rall.mean() - 1
        ok = d <= 0.03 and not (p < 0.05 and d > 0.03)
        print(f"{arm}: {len(R)} videos | SDK {allf.mean():.2f} cm, A3 {np.mean(allf < 3):.1%}, A5 {np.mean(allf < 5):.1%} | "
              f"research {rall.mean():.2f} cm, A3 {np.mean(rall < 3):.1%}, A5 {np.mean(rall < 5):.1%} | diff {d:+.1%} "
              f"(per-video p = {p:.2g}) | step {np.median([r['step_ms'] for r in R]):.0f} ms | "
              f"{'ACCEPTED' if ok else 'NOT EQUIVALENT'} (pre-set: <= +3%)")
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "table"
    if cmd == "run":
        cmd_run(*(sys.argv[2:4]))
    else:
        cmd_table()
