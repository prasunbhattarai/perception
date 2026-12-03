"""ND-FEAS calc (3 Dec 2026): every nontrivial number in research/ENGINEERING_FEASIBILITY.md and the effort column of
research/CROSS_DISCIPLINARY_EXPERIMENTS.md. Pure arithmetic; inputs are labelled at the point of use:
  PUB = published (source in the notes), MEAS = measured in this project, ASM = assumed (stated), MB = microbenchmark
  (studies/results/nd_feas_profile.json, written by studies/nd_feas_profile.py).
Usage: python -I studies/nd_feas_calc.py  (prints sections; writes studies/results/nd_feas_calc.json)
"""
import json, os, math
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROF = json.load(open(os.path.join(ROOT, "studies", "results", "nd_feas_profile.json")))
OUT = os.path.join(ROOT, "studies", "results", "nd_feas_calc.json")
R = {}
MB_ = 1e6


def sec(t):
    print("\n=== " + t)


# ---------------------------------------------------------------- 1. data throughput
sec("1. data throughput")
thr = {}
def rgbd(w, h, fps, rgb_b=3, d_b=2):                      # ASM: 8-bit RGB, 16-bit depth
    return w * h * (rgb_b + d_b) * fps
thr["RGB-D 1280x720 @30 (RGB8 + depth16), one camera"] = rgbd(1280, 720, 30)
thr["  of which RGB only"] = 1280 * 720 * 3 * 30
thr["RGB-D 848x480 @30, one camera"] = rgbd(848, 480, 30)
thr["RGB-D 640x480 @30, one camera"] = rgbd(640, 480, 30)
thr["RGB-D 1280x720 @30, three cameras (A3 multi-view)"] = 3 * rgbd(1280, 720, 30)
thr["DIGIT 360 max, one finger (PUB 148 MB/s)"] = 148e6
thr["DIGIT 360 max, two fingers"] = 2 * 148e6
thr["DIGIT 360 max, four fingers (bimanual)"] = 4 * 148e6
thr["NDI Aurora 32 coils x 40 Hz x 32 B/record (record size ASM)"] = 32 * 40 * 32
thr["Polhemus Viper 16 sensors x 960 Hz x 32 B (record size ASM)"] = 16 * 960 * 32
thr["ReSkin 400 Hz x 15 values x 4 B"] = 400 * 15 * 4
thr["XELA uSPa 44: 16 taxels x 3 axes x 500 Hz x 2 B (2 B ASM)"] = 16 * 3 * 500 * 2
thr["Wrist F/T 6 axes x 500 Hz x 4 B (500 Hz as in arXiv 2509.26308)"] = 6 * 500 * 4
thr["Event camera peak 1.06 Gev/s x 4 B/event (4 B ASM)"] = 1.06e9 * 4
thr["Polarisation camera 2448x2048 8-bit, per FRAME (rate not found)"] = 2448 * 2048
thr["Ensemble state 48x225x3 fp32 @30 Hz"] = 48 * 225 * 3 * 4 * 30
thr["Ensemble state 48x225x3 fp32 @10 Hz"] = 48 * 225 * 3 * 4 * 10
thr["Belief summary 225 x (3 pos + 9 cov) fp32 @30 Hz"] = 225 * 12 * 4 * 30
for k, v in thr.items():
    print(f"{k:70s} {v / MB_:12.4f} MB/s   {v * 3600 / 1e9:10.3f} GB/h")
USB3 = 5e9 / 8                                            # ASM: USB 3.0 5 Gbit/s signalling, before 8b/10b overhead
print("USB 3.0 line rate (ASM 5 Gbit/s):", USB3 / MB_, "MB/s; 8b/10b payload ceiling:", 0.8 * USB3 / MB_, "MB/s")
print("share of 8b/10b ceiling: 1 RGB-D 1280x720:", thr["RGB-D 1280x720 @30 (RGB8 + depth16), one camera"] / (0.8 * USB3),
      " DIGIT360 one finger:", 148e6 / (0.8 * USB3))
tr = 0.045 / 1.0                                          # PUB: Fast DDS SHM ~0.045 ms per 1 MB; linear scaling ASM
fr = 1280 * 720 * 5 / MB_
print(f"RGB-D frame {fr:.2f} MB -> zero-copy transport ~{fr * tr:.3f} ms (ASM linear); 3 hops {3 * fr * tr:.3f} ms")
R["throughput_MBps"] = {k: v / MB_ for k, v in thr.items()}

# ---------------------------------------------------------------- 2. microbenchmark summary and fits
sec("2. microbenchmark fits (MB)")
F = PROF["forecast"]; A = PROF["analysis"]; G = PROF["analysis_gpu"]
def fsel(**kw):
    return [r for r in F if all(r[k] == v for k, v in kw.items())]
def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])
fb = fsel(Q=225, geo=False, fp16=False, split=1)
xb = [r["B"] for r in fb]; yb = [r["ms_median"] for r in fb]
fq = fsel(B=48, geo=False, fp16=False, split=1)
xq = [r["Q"] for r in fq]; yq = [r["ms_median"] for r in fq]
s_fB, s_fQ = slope(xb, yb), slope(xq, yq)
print("forecast vs members B:", list(zip(xb, yb)), "log-log slope", round(s_fB, 2))
print("forecast vs particles Q:", list(zip(xq, yq)), "log-log slope", round(s_fQ, 2))
an = [r for r in A if r["Q"] == 225 and r["ne"] == 48]
s_am = slope([r["m"] for r in an], [r["ms_median"] for r in an])
ae = [r for r in A if r["Q"] == 225 and r["m"] == 675]
s_ae = slope([r["ne"] for r in ae], [r["ms_median"] for r in ae])
print("CPU analysis vs obs dim m (Q 225, 48 members):", [(r["m"], r["ms_median"]) for r in an], "slope", round(s_am, 2))
print("CPU analysis vs members (m 675):", [(r["ne"], r["ms_median"]) for r in ae], "slope", round(s_ae, 2))
a_q = [r for r in A if r["m"] == 1350]
print("CPU analysis vs Q at m 1350:", [(r["Q"], r["ms_median"]) for r in a_q])
print("GPU analysis:", [(r["m"], r["dtype"], r["ms_median"]) for r in G])
cpu675 = [r for r in A if r["Q"] == 225 and r["ne"] == 48 and r["m"] == 675][0]["ms_median"]
gpu675 = [r for r in G if r["m"] == 675 and r["dtype"] == "float32"][0]["ms_median"]
print(f"GPU fp32 speed-up of the analysis at m 675: {cpu675 / gpu675:.1f}x")
print("breakdown at m 675 (ms):", PROF["analysis_breakdown_m675"],
      "sum", round(sum(PROF["analysis_breakdown_m675"].values()), 1))
R["fits"] = dict(forecast_vs_B=s_fB, forecast_vs_Q=s_fQ, cpu_analysis_vs_m=s_am, cpu_analysis_vs_ne=s_ae,
                 gpu_speedup_m675=cpu675 / gpu675)

# analytic FLOPs (eq. 11.1 of MATHEMATICAL_ANALYSIS.md for the PF; standard dense algebra for the analysis)
def pf_flops(Q, d=128, f=12, layers=3):
    L = Q + 2
    return 2 * (L * (f * d + d * d) + layers * (L * 4 * d * d + 2 * L * L * d + L * 4 * d * d) + Q * (d * d + 3 * d))
def an_flops(Ne, Q, m):
    n = 3 * Q
    return (2 * Q * Q * 3 * Ne          # process noise (dense Laplacian Cholesky)
            + 2 * n * Ne * m + 2 * m * m * Ne   # PHt, Sm
            + (2 / 3) * m ** 3 + 2 * m * m * n  # LU solve with n right-hand sides
            + 2 * Ne * m * n)                   # update
for Q in (225, 450, 900):
    print(f"PF FLOP per frame, 48 members, Q={Q}: {48 * pf_flops(Q) / 1e9:.2f} GFLOP")
for (Ne, Q, m) in [(48, 225, 337), (48, 225, 675), (48, 225, 1300), (48, 900, 2700)]:
    print(f"analysis FLOP Ne={Ne} Q={Q} m={m}: {an_flops(Ne, Q, m) / 1e9:.3f} GFLOP")
fb48 = fsel(B=48, Q=225, geo=False, fp16=False, split=1)[0]["ms_median"]
print(f"achieved PF throughput at Q 225: {48 * pf_flops(225) / (fb48 / 1e3) / 1e12:.2f} TFLOP/s")
# memory
for (Ne, Q, m) in [(48, 225, 675), (48, 900, 2700)]:
    n = 3 * Q
    mem = dict(ensemble_f64=Ne * n * 8, Sm_f64=m * m * 8, PHt_f64=n * m * 8, rho_so_f64=n * m * 8,
               attn_per_layer_f32=Ne * 4 * (Q + 2) ** 2 * 4)
    print(f"memory Ne={Ne} Q={Q} m={m} (MB):", {k: round(v / MB_, 2) for k, v in mem.items()})
# ensemble-size statistics (ASM Gaussian): relative standard error of a variance estimate = sqrt(2/(N-1))
for N in (16, 24, 48, 96, 192):
    print(f"N={N}: rel. SE of member-spread variance sqrt(2/(N-1)) = {math.sqrt(2 / (N - 1)):.3f}")

# ---------------------------------------------------------------- 3. latency budgets
sec("3. latency budgets (ms)")
TRK = 1000 / 17                                           # MEAS TAPNext++ ~17 fps on RTX 4050
EN_LO, EN_HI = 4000 / 140, 22000 / 100                    # MEAS 4-22 s per 100-140-frame episode (brief)
fc_plain = fb48
fc_geo = fsel(B=48, Q=225, geo=True, fp16=False, split=1)[0]["ms_median"]
fc_mix = fsel(B=48, Q=225, geo=False, fp16=False, split=3)[0]["ms_median"]
an_cpu_lo = [r for r in A if r["Q"] == 225 and r["ne"] == 48 and r["m"] == 337][0]["ms_median"]
an_cpu_hi = [r for r in A if r["Q"] == 225 and r["ne"] == 48 and r["m"] == 1300][0]["ms_median"]
an_gpu_lo = [r for r in G if r["m"] == 337][0]["ms_median"]
an_gpu_hi = [r for r in G if r["m"] == 1300][0]["ms_median"]
print(f"tracker {TRK:.1f}; research EnKF per frame {EN_LO:.1f}-{EN_HI:.1f}; forecast plain/geo/3-model {fc_plain}/{fc_geo}/{fc_mix};"
      f" CPU analysis m337-1300 {an_cpu_lo}-{an_cpu_hi}; GPU analysis {an_gpu_lo}-{an_gpu_hi}")
# dev-run cross-check (MEAS: 14 / 27 min per configuration on dev 70, two processes sharing the GPU)
for name, mins, frames in [("VR-mid", 14, 41), ("VR start", 27, 69)]:   # frames: MATHEMATICAL_ANALYSIS.md (69 mean dev; VR-mid ~41)
    per_ep = mins * 60 / 70
    print(f"dev run {name}: {per_ep:.1f} s per episode; at {frames} frames -> {1000 * per_ep / frames:.0f} ms per frame "
          f"(two processes sharing one GPU)")
budgets = {}
cases = {
    "today, research code (brief)": (TRK, EN_LO, EN_HI),
    "core only, CPU analysis (MB)": (TRK, fc_mix + an_cpu_lo, fc_geo + an_cpu_hi),
    "core only, GPU fp32 analysis (MB)": (TRK, fc_mix + an_gpu_lo, fc_geo + an_gpu_hi),
}
for k, (t, lo, hi) in cases.items():
    s_lo, s_hi = t + lo, t + hi
    budgets[k] = (s_lo, s_hi)
    print(f"{k:38s} serial {s_lo:6.1f}-{s_hi:6.1f} ms -> {1000 / s_hi:5.1f}-{1000 / s_lo:5.1f} Hz;"
          f" + staleness 0-33.3 -> sensing-to-estimate {s_lo:.0f}-{s_hi + 33.3:.0f} ms")
# Jetson scaling (ASM: GPU stages memory-bandwidth bound; RTX 4050 Laptop 192 GB/s ASM, nvidia-smi max mem clock 8001 MHz)
for dev, bw in [("AGX Orin 64GB", 204.8), ("AGX Thor T5000", 273.0)]:
    f = 192 / bw
    for k in ("core only, GPU fp32 analysis (MB)",):
        lo = TRK * f + (fc_mix + an_gpu_lo) * f; hi = TRK * f + (fc_geo + an_gpu_hi) * f
        print(f"{dev}: factor {f:.2f}; {k}: {lo:.1f}-{hi:.1f} ms -> {1000 / hi:.1f}-{1000 / lo:.1f} Hz")
    lo = (TRK + EN_LO) * f; hi = (TRK + EN_HI) * f
    print(f"{dev}: today's research code scaled (all stages, ASM): {lo:.1f}-{hi:.1f} ms -> {1000 / hi:.1f}-{1000 / lo:.1f} Hz")
print("Thor tracker with TensorRT NVFP4 x3.1 (GR00T example, ASM transferable):", round(TRK * 192 / 273 / 3.1, 1), "ms")
R["budgets"] = budgets

# multi-rate GPU duty cycle (one shared GPU; no overlap ASM)
sec("4. multi-rate duty cycle on the laptop GPU (fraction of each second)")
duty = {}
for ft in (5, 8, 10, 17):
    for fu, an in ((ft, an_gpu_hi),):
        g = (ft * TRK + 30 * fc_geo + fu * an) / 1000
        g2 = (ft * TRK + 30 * fc_mix + fu * an_gpu_lo) / 1000
        duty[f"track {ft} Hz, predict 30 Hz, update {fu} Hz (GPU analysis)"] = (g2, g)
        print(f"tracker {ft:2d} Hz + predict 30 Hz + GPU update {fu} Hz: GPU busy {100 * g2:.0f}-{100 * g:.0f}%")
for fu in (5, 10):
    print(f"CPU analysis at {fu} Hz occupies the CPU {fu * an_cpu_lo / 10:.0f}-{fu * an_cpu_hi / 10:.0f}% of wall time "
          f"(multithreaded BLAS; share of cores not measured)")
R["duty"] = duty

# ---------------------------------------------------------------- 5. beacons (N10)
sec("5. N10 beacon fits")
K = np.array([0, 4, 8, 16]); mid = np.array([0, -6.1, -12.2, -20.3]); st = np.array([0, -1.7, -7.8, -15.2])
for name, y in (("VR-mid", mid), ("VR start", st)):
    b0 = float((K @ y) / (K @ K))                       # through origin
    p = np.polyfit(K[1:], y[1:], 1)                     # K >= 4
    print(f"{name}: through-origin {b0:.2f} %/beacon; K>=4 OLS slope {p[0]:.2f} %/beacon, intercept {p[1]:.2f};"
          f" extrapolated K=32: {b0 * 32:.1f}% (origin) / {np.polyval(p, 32):.1f}% (OLS)")
    for target in (-15, -30):
        print(f"   K for {target}%: origin {target / b0:.1f}; OLS {(target - p[1]) / p[0]:.1f}")
    R[f"beacon_{name}"] = dict(origin=b0, ols=p.tolist())
print("coil coverage: 32 of 225 points =", round(32 / 225, 3), "; 16 of 225 =", round(16 / 225, 3))
hid_cm = 0.620 * 4.0                                     # MEAS B1 VR-mid 0.620 spacings x ~4 cm
print(f"current VR-mid hidden error ~{hid_cm:.2f} cm vs Aurora 0.070-0.110 cm RMS -> {hid_cm / 0.110:.0f}-{hid_cm / 0.070:.0f}x finer")

# ---------------------------------------------------------------- 6. imaging physics checks
sec("6. physics checks")
c = 3e8
print("FMCW range resolution c/2B at 4 GHz:", c / (2 * 4e9), "m; THz at 4 THz:", c / (2 * 4e12) * 1e6, "um")
for px_mm, rate in [(2, 1e4), (1, 1e4), (2, 2320), (1, 2320)]:
    npx = (500 / px_mm) ** 2
    print(f"THz raster 50x50 cm at {px_mm} mm pixels, {rate:.0f} px/s: {npx / rate:.1f} s")

# ---------------------------------------------------------------- 7. reveal / throughput arithmetic (N12)
sec("7. reveal cost vs throughput")
for t_rev in (5, 10, 20):                                # ASM seconds per reveal
    print(f"29 reveals/min x {t_rev} s = {29 * t_rev} s of reveal per minute ({29 * t_rev / 60:.1f}x real time)")
for cyc in (90, 120):                                    # SpeedFolding <120 s per garment; 30-40 FPH -> 90-120 s
    for nrev, t_rev in ((1, 5), (3, 5), (1, 10), (3, 10)):
        print(f"cycle {cyc} s + {nrev} reveal(s) x {t_rev} s -> {3600 / (cyc + nrev * t_rev):.1f} FPH (from {3600 / cyc:.1f})")

# ---------------------------------------------------------------- 8. bills of materials (known prices only)
sec("8. BOM known-price subtotals (USD)")
bom = {
    "A3-H minimal (UMI ~$200 secondary + 2 ReSkin < $30 each)": 200 + 2 * 30,
    "A3-H with 2 GelSight Mini ($499 at launch each) + UMI": 200 + 2 * 499,
    "A1/A2 cell, upper reference: Mobile ALOHA $32k + 2 GelSight Mini": 32000 + 2 * 499,
    "A1/A2 cell, ALOHA teleop < $20k + 2 ReSkin": 20000 + 2 * 30,
    "A1/A2 + AGX Orin 64GB $1,999 edge option": 1999,
    "A4 add-on: AGX Thor dev kit $3,499": 3499,
    "GELLO leader arms x2 (~$250 each, secondary)": 500,
}
for k, v in bom.items():
    print(f"{k:70s} ${v:,}")
R["bom"] = bom

# ---------------------------------------------------------------- 9. compute effort for experiments
sec("9. compute effort per filter configuration")
dev_mid, dev_st = 14, 27                                 # MEAS min per config on dev 70 (two processes sharing the GPU)
f208 = 208 / 70
print(f"dev: VR-mid {dev_mid} min, VR start {dev_st} min; both in parallel ~{max(dev_mid, dev_st)} min wall")
print(f"test 208 (x{f208:.2f}): VR-mid {dev_mid * f208:.0f} min, VR start {dev_st * f208:.0f} min; "
      f"both in parallel ~{max(dev_mid, dev_st) * f208:.0f} min wall")
for ncfg in (1, 2, 3, 4, 6):
    print(f"{ncfg} configs, both protocols, dev (2 parallel jobs): {ncfg * max(dev_mid, dev_st) / 60:.1f} h; "
          f"test: {ncfg * max(dev_mid, dev_st) * f208 / 60:.1f} h")
# real-world sample size (MASTER sec. 15: 60-130 paired episodes for a 5% effect) x ASM minutes per episode
for mins in (3, 5, 10):
    print(f"60-130 paired episodes x 2 arms x {mins} min (ASM) = {2 * 60 * mins / 60:.0f}-{2 * 130 * mins / 60:.0f} h of bench time")

with open(OUT, "w") as f:
    json.dump(R, f, indent=1, default=float)
print("\nwrote", OUT)
