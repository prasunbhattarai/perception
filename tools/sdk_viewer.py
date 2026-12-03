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


def jpeg_b64(rgb, q=80):
    import cv2
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf.tobytes()).decode()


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


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>SDK viewer — __TITLE__</title>
<style>
 body{margin:0;font-family:system-ui,Segoe UI,sans-serif;background:#f4f5f7;color:#1d2433}
 header{padding:10px 16px;background:#fff;border-bottom:1px solid #dde1e7;display:flex;gap:16px;align-items:baseline;flex-wrap:wrap}
 header h1{font-size:17px;margin:0} header a{font-size:13px;color:#3b5bdb}
 .warn{font-size:12px;color:#8a5a00;background:#fff4d6;border:1px solid #f0d58c;padding:3px 8px;border-radius:4px}
 main{display:grid;grid-template-columns:auto auto 300px;gap:12px;padding:12px;align-items:start}
 .card{background:#fff;border:1px solid #dde1e7;border-radius:8px;padding:8px}
 .card h2{font-size:13px;margin:2px 4px 8px;color:#4a5568;font-weight:600}
 canvas{display:block;border-radius:4px;background:#111}
 #view3d{background:#fafbfc;cursor:grab}
 .ctrl{display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:8px 12px;background:#fff;border-top:1px solid #dde1e7;position:sticky;bottom:0}
 button{font:inherit;padding:5px 12px;border:1px solid #c5cbd5;background:#fff;border-radius:5px;cursor:pointer}
 button:hover{background:#eef1f6}
 input[type=range]{flex:1;min-width:200px}
 label{font-size:13px;user-select:none}
 table{border-collapse:collapse;width:100%;font-size:12.5px} td{padding:3px 4px;border-bottom:1px solid #eef0f3;vertical-align:top}
 td:first-child{color:#5a6475;white-space:nowrap}
 .dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:-1px}
 .note{font-size:11.5px;color:#5a6475;line-height:1.45}
</style></head><body>
<header><h1>Perception SDK viewer — __TITLE__</h1><a href="index.html">all recordings</a>
<span class="warn">Research-grade · validated for T-shirts only · hidden points are predictions, not measurements</span></header>
<main>
 <div class="card"><h2>Camera view with estimated points</h2><canvas id="cam"></canvas></div>
 <div class="card"><h2>3-D estimate (drag to rotate, wheel to zoom)</h2><canvas id="view3d" width="520" height="520"></canvas></div>
 <div class="card"><h2>This frame</h2><table id="stats"></table>
  <h2 style="margin-top:14px">Legend</h2>
  <div class="note"><span class="dot" style="background:#22a447"></span>observed this frame (tracker point used)<br>
  <span class="dot" style="background:#e03131"></span>predicted (not observed now — hidden or rejected)<br>
  <span class="dot" style="background:#f08c00"></span>never seen (whole-object mode: prior only)<br>
  <span class="dot" style="background:#4263eb"></span>gripper (filled = closed)<br>
  Circles (uncertainty on) = 1 standard deviation of the estimate.</div>
  <h2 style="margin-top:14px">Session</h2><table id="session"></table>
  <h2 style="margin-top:14px">What this can and cannot tell you</h2>
  <div class="note">Hidden points come mostly from the motion model: a camera carries almost no information about cloth
  buried under folds. On simulated T-shirts the hidden error is ≈ 2.5 cm; on real cloth it is unmeasured (no ground
  truth exists). Honesty check: share of re-appearing points that fell inside their 95% region (target 0.95).
  See perception/sdk/README.md.</div></div>
</main>
<div class="ctrl"><button id="play">▶ Play</button><button id="prev">◀</button><button id="next">▶|</button>
 <input type="range" id="slider" min="0" value="0"><span id="fr" style="font-size:13px;min-width:90px"></span>
 <label>speed <select id="speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select></label>
 <label><input type="checkbox" id="hidonly"> hidden only</label>
 <label><input type="checkbox" id="unc" checked> uncertainty</label>
 <label><input type="checkbox" id="trail"> trails</label></div>
<script>
const INFO=__INFO__, F=__FRAMES__;
const COL=["#22a447","#e03131","#f08c00","#9aa3ae"];
const cam=document.getElementById("cam"), cx=cam.getContext("2d"); cam.width=INFO.size; cam.height=INFO.size;
const v3=document.getElementById("view3d"), vx=v3.getContext("2d");
const slider=document.getElementById("slider"); slider.max=F.length-1;
let k=0, playing=false, timer=null, yaw=-0.6, pitch=0.55, zoom=1.0, drag=null;
const imgs=F.map(f=>{const i=new Image(); i.src="data:image/jpeg;base64,"+f.img; return i;});
// 3-D scale from all estimated points
let lo=[1e9,1e9,1e9], hi=[-1e9,-1e9,-1e9];
F.forEach(f=>f.p.forEach((p,i)=>{ if(f.f[i]<3) for(let d=0;d<3;d++){lo[d]=Math.min(lo[d],p[d]);hi[d]=Math.max(hi[d],p[d]);} }));
const ctr=[(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,0], span=Math.max(hi[0]-lo[0],hi[1]-lo[1],0.2);
function proj(p){ const x=p[0]-ctr[0], y=p[1]-ctr[1], z=p[2]-ctr[2];
  const cy=Math.cos(yaw), sy=Math.sin(yaw), cp=Math.cos(pitch), sp=Math.sin(pitch);
  const x1=cy*x-sy*y, y1=sy*x+cy*y; const y2=cp*y1-sp*z, z2=sp*y1+cp*z;
  const s=0.8*v3.width/span*zoom; return [v3.width/2+s*x1, v3.height/2-s*z2, y2]; }
function draw(){
  const f=F[k], hid=document.getElementById("hidonly").checked, unc=document.getElementById("unc").checked, tr=document.getElementById("trail").checked;
  cx.drawImage(imgs[k],0,0,cam.width,cam.height);
  if(tr){ for(let j=Math.max(0,k-6);j<k;j++){ const g=F[j]; cx.globalAlpha=0.15+0.1*(j-k+6);
      g.uv.forEach((u,i)=>{ if(g.f[i]==3||u[0]<0) return; if(hid&&g.f[i]==0) return; cx.fillStyle=COL[g.f[i]]; cx.fillRect(u[0]-1,u[1]-1,2,2);}); } cx.globalAlpha=1; }
  f.uv.forEach((u,i)=>{ const c=f.f[i]; if(c==3||u[0]<0) return; if(hid&&c==0) return;
    if(unc&&f.r[i]>0){ const r=f.r[i]; cx.strokeStyle=COL[c]+"88"; cx.beginPath(); cx.arc(u[0],u[1],Math.min(r,60),0,7); cx.stroke(); }
    cx.fillStyle=COL[c]; cx.beginPath(); cx.arc(u[0],u[1],3,0,7); cx.fill(); });
  // 3-D
  vx.clearRect(0,0,v3.width,v3.height);
  vx.strokeStyle="#e3e7ee"; for(let g=-1;g<=1.001;g+=0.25){ let a=proj([ctr[0]+g*span,ctr[1]-span,0]), b=proj([ctr[0]+g*span,ctr[1]+span,0]);
    vx.beginPath(); vx.moveTo(a[0],a[1]); vx.lineTo(b[0],b[1]); vx.stroke(); a=proj([ctr[0]-span,ctr[1]+g*span,0]); b=proj([ctr[0]+span,ctr[1]+g*span,0]);
    vx.beginPath(); vx.moveTo(a[0],a[1]); vx.lineTo(b[0],b[1]); vx.stroke(); }
  const pts=[]; f.p.forEach((p,i)=>{ const c=f.f[i]; if(c==3) return; if(hid&&c==0) return; const q=proj(p); pts.push([q,c,f.sd[i]]); });
  pts.sort((a,b)=>b[0][2]-a[0][2]);
  pts.forEach(([q,c,sd])=>{ if(unc&&sd>0){ const s=0.8*v3.width/span*zoom*sd/100; vx.strokeStyle=COL[c]+"55"; vx.beginPath(); vx.arc(q[0],q[1],Math.min(s,50),0,7); vx.stroke(); }
    vx.fillStyle=COL[c]; vx.beginPath(); vx.arc(q[0],q[1],3.2,0,7); vx.fill(); });
  f.g.forEach(g=>{ const q=proj(g); vx.strokeStyle="#4263eb"; vx.fillStyle=g[3]?"#4263eb":"#fff"; vx.lineWidth=2; vx.beginPath(); vx.arc(q[0],q[1],7,0,7); vx.fill(); vx.stroke(); vx.lineWidth=1; });
  // stats
  const n=[0,0,0]; f.f.forEach(c=>{ if(c<3) n[c]++; });
  const sds=f.sd.filter((s,i)=>f.f[i]==1&&s>0); const med=sds.length?sds.sort((a,b)=>a-b)[Math.floor(sds.length/2)]:0;
  document.getElementById("stats").innerHTML=
   `<tr><td>frame</td><td>${k+1} / ${F.length}</td></tr><tr><td>observed</td><td>${n[0]}</td></tr>`+
   `<tr><td>predicted (hidden)</td><td>${n[1]}</td></tr>`+(n[2]?`<tr><td>never seen</td><td>${n[2]}</td></tr>`:"")+
   `<tr><td>median uncertainty, hidden</td><td>${med.toFixed(1)} cm (1 sd)</td></tr>`+
   `<tr><td>grippers</td><td>${f.g.map((g,i)=>(i?"right ":"left ")+(g[3]?"closed":"open")).join(", ")}</td></tr>`;
  document.getElementById("fr").textContent=`frame ${k+1}/${F.length}`; slider.value=k; }
function session(){ const h=INFO.honesty||{}; document.getElementById("session").innerHTML=
  `<tr><td>garment</td><td>${INFO.garment}</td></tr><tr><td>frames</td><td>${INFO.frames} (${INFO.seconds?INFO.seconds.toFixed(1)+" s":""})</td></tr>`+
  `<tr><td>points</td><td>${INFO.points} sampled, ${INFO.tracked} tracked from frame 1</td></tr><tr><td>point spacing</td><td>${INFO.spacing_cm} cm</td></tr>`+
  `<tr><td>tracker</td><td>${INFO.tracker}</td></tr><tr><td>whole-object mode</td><td>${INFO.whole_object?"on":"off"}</td></tr>`+
  `<tr><td>SDK time</td><td>${INFO.ms_per_frame??"–"} ms / frame</td></tr>`+
  `<tr><td>honesty check</td><td>${h.coverage95!==undefined?(h.coverage95*100).toFixed(0)+"% inside 95% region ("+h.reobservations+" re-appearances)":"not enough re-appearances"}</td></tr>`; }
function step(d){ k=(k+d+F.length)%F.length; draw(); }
function play(){ playing=!playing; document.getElementById("play").textContent=playing?"⏸ Pause":"▶ Play";
  clearInterval(timer); if(playing) timer=setInterval(()=>step(1), 1000/(INFO.fps*parseFloat(document.getElementById("speed").value))); }
document.getElementById("play").onclick=play; document.getElementById("prev").onclick=()=>step(-1); document.getElementById("next").onclick=()=>step(1);
document.getElementById("speed").onchange=()=>{ if(playing){ play(); play(); } };
slider.oninput=()=>{ k=+slider.value; draw(); };
["hidonly","unc","trail"].forEach(id=>document.getElementById(id).onchange=draw);
v3.onmousedown=e=>{drag=[e.clientX,e.clientY]; v3.style.cursor="grabbing";};
window.onmouseup=()=>{drag=null; v3.style.cursor="grab";};
window.onmousemove=e=>{ if(!drag) return; yaw+=(e.clientX-drag[0])*0.01; pitch=Math.max(-1.5,Math.min(1.5,pitch+(e.clientY-drag[1])*0.01)); drag=[e.clientX,e.clientY]; draw(); };
v3.onwheel=e=>{ e.preventDefault(); zoom*=e.deltaY<0?1.1:1/1.1; draw(); };
document.onkeydown=e=>{ if(e.key===" "){e.preventDefault(); play();} if(e.key==="ArrowRight") step(1); if(e.key==="ArrowLeft") step(-1); };
const m=location.hash.match(/frame=(\d+)/); if(m) k=Math.min(F.length-1,Math.max(0,+m[1]-1));
imgs[k].onload=draw; session(); draw();
</script></body></html>"""


def write_page(info, frames):
    os.makedirs(OUT, exist_ok=True)
    fn = os.path.join(OUT, f"{info['sequence']}.html")
    page = (PAGE.replace("__TITLE__", html.escape(info["sequence"]))
                .replace("__INFO__", json.dumps(info)).replace("__FRAMES__", json.dumps(frames, separators=(",", ":"))))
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
        print(f"  {info['frames']} frames, {info['ms_per_frame']} ms/frame, honesty {info['honesty'].get('coverage95')} -> {last}", flush=True)
    idx = write_index()
    if "--no-open" not in flags:
        webbrowser.open("file:///" + (last if len(names) == 1 else idx).replace(os.sep, "/"))


if __name__ == "__main__":
    main(sys.argv[1:])
