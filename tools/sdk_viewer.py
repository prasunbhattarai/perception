"""SDK viewer: run the Perception SDK on a recorded fold and open an interactive page in the browser.

    python -I tools/sdk_viewer.py                       # list the prepared recordings
    python -I tools/sdk_viewer.py <sequence> [...]      # run the SDK on them and write viewer pages
    python -I tools/sdk_viewer.py --all                 # every prepared recording (slow: ~1-2 min each)
Options: --recorded-tracker  use the stored TAPNext++ output instead of running the tracker live (faster)
         --whole-object      estimate every template point (see perception/sdk/README.md before using)
         --no-open           do not open the browser
         --force             with --all: redo recordings that already have a page (default: skip them, so --all resumes)

Output: viewer/<sequence>.html (self-contained: images, estimates and the player in one file) and viewer/index.html.
Recordings: RGBench real robot folds prepared by studies/real/build_rgbench.py (studies/results/real/<seq>_*.npz/json).
"""
import base64, html, json, os, sys, time, webbrowser
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies", "real")]
import numpy as np

REAL = os.path.join(ROOT, "studies", "results", "real")
OUT = os.path.join(ROOT, "viewer")


def sequences():
    return sorted(f[:-10] for f in os.listdir(REAL) if f.endswith("_meta.json"))


from perception.testbench.viewer import jpeg_b64, page_html


def run(seq, recorded_tracker=False, whole_object=False):
    import rgbench_io as io
    from build_rgbench import INIT
    from perception.sdk import DeformableTracker, ReplayPointTracker
    meta = json.load(open(os.path.join(REAL, f"{seq}_meta.json")))
    video = dict(np.load(os.path.join(REAL, f"{seq}_video.npz"))); ep = np.load(os.path.join(REAL, f"{seq}_episode.npz"))   # video loaded once: indexing a compressed npz re-decompresses on every access
    V, F = io.read_obj(io.mesh_path(meta["garment"]))
    pt = None
    if recorded_tracker:
        obs = np.load(os.path.join(REAL, f"tapnextpp__{seq}__real__start_obs.npz"))
        pt = ReplayPointTracker(obs["xy"], obs["vis"])
    tr = DeformableTracker(V + INIT, F, (meta["f"], meta["f"], meta["cu"], meta["cv"]), np.array(meta["W2C"]),
                           preset="tshirt", point_tracker=pt, session=seq, whole_object=whole_object)
    gpos, gflag = ep["gpos"][0].astype(np.float64), ep["gflag"][0]
    frames, times = [], []
    T = int(meta["frames"])
    for k in range(T):
        grips = [(tr.frames.to_table(gpos[k, h]) if gflag[k, h] else None, bool(gflag[k, h])) for h in range(gpos.shape[1])]
        t0 = time.time()
        out = tr.step(video["rgb"][k], video["depth"][k], grips, mask=video["mask"][k])
        times.append(time.time() - t0)
        est = out.positions
        ok = np.isfinite(est[:, 0])
        uv = np.full((len(est), 2), np.nan); zc = np.full(len(est), np.nan)
        if ok.any():
            C, uv[ok] = tr.frames.project(est[ok]); zc[ok] = C[:, 2]
        sd = np.full(len(est), np.nan)
        if np.isfinite(out.covariance).any():
            sd[ok] = np.sqrt(np.clip(np.trace(out.covariance[ok], axis1=1, axis2=2) / 3, 0, None))
        rpx = np.where(np.isfinite(sd) & (zc > 0), tr.frames.fx * sd / np.where(zc > 0, zc, 1), 0.0)   # 1 sd in pixels
        code = {"observed": 0, "predicted": 1, "never_seen": 2, "not_estimated": 3}
        gp = [[round(float(c), 4) for c in tr.frames.to_table(tr.ep.g[k, h])] + [int(tr.ep.gf[k, h])] for h in range(tr.ep.g.shape[1])]
        frames.append(dict(img=jpeg_b64(video["rgb"][k]),
                           p=np.round(np.nan_to_num(est, nan=0.0), 4).tolist(),
                           uv=np.round(np.nan_to_num(uv, nan=-1.0), 1).tolist(),
                           sd=np.round(np.nan_to_num(sd, nan=0.0) * 100, 2).tolist(),     # cm
                           r=np.round(np.nan_to_num(rpx, nan=0.0), 1).tolist(),
                           f=[code[str(x)] for x in out.flags], g=gp))
    sdk_ms = float(np.median(times[1:]) * 1000) if len(times) > 1 else None
    info = dict(sequence=seq, garment=meta["garment"], frames=T, seconds=meta.get("seconds"),
                spacing_cm=round(meta["spacing_m"] * 100, 2), tracked=int(len(tr.nodes)), points=int(len(tr.pidx)),
                tracker="recorded TAPNext++ output" if recorded_tracker else "TAPNext++ (live)",
                whole_object=bool(whole_object), ms_per_frame=round(sdk_ms, 1) if sdk_ms else None,
                honesty=tr.honesty_report(), size=int(meta["size"]),
                fps=round(T / meta["seconds"], 2) if meta.get("seconds") else 4)
    return info, frames





def write_page(info, frames):
    os.makedirs(OUT, exist_ok=True)
    fn = os.path.join(OUT, f"{info['sequence']}.html")
    page = page_html(info, frames)
    open(fn, "w", encoding="utf-8").write(page)
    return fn


def write_index():
    done = sorted(f[:-5] for f in os.listdir(OUT) if f.endswith(".html") and f != "index.html")
    rows = "".join(f'<li><a href="{html.escape(s)}.html">{html.escape(s)}</a></li>' for s in done)
    todo = [s for s in sequences() if s not in done]
    more = "".join(f"<li>{html.escape(s)}</li>" for s in todo)
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>SDK viewer — recordings</title>
<style>body{{font-family:system-ui,Segoe UI,sans-serif;max-width:900px;margin:30px auto;color:#1d2433}}li{{margin:4px 0}}
code{{background:#eef0f3;padding:1px 5px;border-radius:3px}}</style></head><body>
<h1>Perception SDK viewer</h1><p>Real robot folds (RGBench). Research-grade; validated for T-shirts only.</p>
<h2>Ready to view</h2><ul>{rows or '<li>none yet</li>'}</ul>
<h2>Prepared but not yet run</h2><p>Run <code>python -I tools/sdk_viewer.py &lt;name&gt;</code> to add one.</p><ul>{more}</ul></body></html>"""
    fn = os.path.join(OUT, "index.html"); open(fn, "w", encoding="utf-8").write(page)
    return fn


def main(argv):
    flags = {a for a in argv if a.startswith("--")}; names = [a for a in argv if not a.startswith("--")]
    if "--all" in flags:
        names = sequences()
    if not names:
        print("Prepared recordings (python -I tools/sdk_viewer.py <name>):")
        for s in sequences():
            print("  ", s)
        return
    last = None
    for s in names:
        if "--all" in flags and "--force" not in flags and os.path.exists(os.path.join(OUT, f"{s}.html")):
            print(f"skip {s} (page exists; --force to redo)", flush=True); continue
        print(f"running SDK on {s} ...", flush=True)
        info, frames = run(s, "--recorded-tracker" in flags, "--whole-object" in flags)
        last = write_page(info, frames)
        print(f"  {info['frames']} frames, {info['ms_per_frame']} ms/frame, honesty {info['honesty'].get('coverage95_calibrated')} -> {last}", flush=True)
    idx = write_index()
    if "--no-open" not in flags:
        webbrowser.open("file:///" + (last if len(names) == 1 else idx).replace(os.sep, "/"))


if __name__ == "__main__":
    main(sys.argv[1:])
