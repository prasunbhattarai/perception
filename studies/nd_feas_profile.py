"""ND-FEAS profile (3 Dec 2026, engineering-feasibility round): forecast vs analysis cost split of the EnKF.

Why: every note says the split of EnKF time between the ParticleFormer forecast and the analysis step is UNMEASURED
("needs profiling", computing_software_systems Q9 Gaps), and the multi-rate design (predict >= 30 Hz, update 5-10 Hz)
depends on it. This is a MICROBENCHMARK on synthetic inputs, not a run of the real filter:
  - forecast  = one PFS.step (same architecture as perception/models/particleformer.py: d 128, 3 layers, 4 heads,
                FF 256; random weights; plain and surface-aware 'geo' attention paths), batch B members, Q particles,
                2 gripper tokens, on the GPU (fp32, and fp16 autocast as the proposed speed-up);
  - analysis  = the linear algebra of perception/filters/enkf.py run() for one frame on the CPU (float64 numpy):
                process noise (Laplacian-Cholesky einsum), PHt, Sm, localisation products, solve, perturbed update,
                per-point covariance for the recorder.
It omits the tracker, the observation model (association / sceptical gate), free-space and depth-order checks, the
PBD physics referee and Python bookkeeping, so the real per-frame cost is HIGHER than forecast + analysis here.
PREDICTION (written before running): forecast (B=48, Q=225, fp32) 3-15 ms; analysis with ~all points observed
(m = 675) 5-40 ms; analysis cost grows ~m^3 and is independent of B in the solve; forecast grows ~linearly in B.
No go rule: descriptive measurement for ENGINEERING_FEASIBILITY.md.
Usage: python -I studies/nd_feas_profile.py   (writes studies/results/nd_feas_profile.json)
"""
import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
import numpy as np
import torch
from perception.models.particleformer import PFS, DEV

OUT = os.path.join(ROOT, "studies", "results", "nd_feas_profile.json")


def t_gpu(fn, reps=30, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(ts)), 1e3 * float(np.percentile(ts, 95))


def t_cpu(fn, reps=10, warm=2):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(ts)), 1e3 * float(np.percentile(ts, 95))


def forecast(B, Q, geo=False, half=False, split=1):
    torch.manual_seed(0)
    m = PFS(use_vel=True, geo=geo).to(DEV).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    x = torch.randn(B, Q, 3, device=DEV); ee = torch.randn(B, 2, 3, device=DEV)
    u = 0.01 * torch.randn(B, 2, 3, device=DEV); gf = torch.ones(B, 2, device=DEV); v = 0.01 * torch.randn(B, Q, 3, device=DEV)
    Gd = torch.rand(1, Q, Q, device=DEV) * 10 if geo else None
    b = B // split

    @torch.no_grad()
    def run():
        with torch.autocast("cuda", dtype=torch.float16, enabled=half):
            for s in range(split):          # split > 1 mimics MixTransition (member i -> model i % M)
                sl = slice(s * b, (s + 1) * b)
                m.step(x[sl], ee[sl], u[sl], gf[sl], v[sl], Gd)
    med, p95 = t_gpu(run)
    mem = torch.cuda.max_memory_allocated() / 2 ** 20
    torch.cuda.reset_peak_memory_stats()
    return med, p95, mem


def analysis(ne, Q, m_obs, loc=True, seed=0):
    rng = np.random.default_rng(seed)
    n = 3 * Q
    A = rng.standard_normal((Q, Q)); Lc = np.linalg.cholesky(A @ A.T / Q + np.eye(Q))
    ens = rng.standard_normal((ne, Q, 3))
    obs_idx = np.sort(rng.choice(n, size=min(m_obs, n), replace=False)) if m_obs <= n else None
    rho = np.exp(-rng.random((Q, Q)))
    zz = rng.standard_normal(m_obs); rr = np.full(m_obs, 0.01)

    def run():
        w = 0.05 * np.einsum("ij,njk->nik", Lc, rng.standard_normal((ne, Q, 3)))     # process noise
        E = ens + w
        Xa = E.reshape(ne, -1)
        if obs_idx is not None:
            Hx = Xa[:, obs_idx]; oloc = obs_idx // 3
        else:                                                                      # extra pseudo-observations
            Hx = Xa[:, rng.integers(0, n, m_obs)] + 0.0; oloc = rng.integers(0, Q, m_obs)
        Xa_ = Xa - Xa.mean(0); Ha_ = Hx - Hx.mean(0)
        PHt = Xa_.T @ Ha_ / (ne - 1); Sm = Ha_.T @ Ha_ / (ne - 1)
        if loc:
            sloc = np.repeat(np.arange(Q), 3)
            PHt = PHt * rho[np.ix_(sloc, oloc)]; Sm = Sm * rho[np.ix_(oloc, oloc)]
        Sm = Sm + np.diag(rr)
        K = np.linalg.solve(Sm, PHt.T).T
        pert = zz[None] + np.sqrt(rr)[None] * rng.standard_normal((ne, m_obs))
        Ea = (Xa + (pert - Hx) @ K.T).reshape(ne, Q, 3)
        d = Ea - Ea.mean(0)
        np.einsum("nqi,nqj->qij", d, d)                                            # recorder covariance
    return t_cpu(run)


def analysis_breakdown(ne=48, Q=225, m_obs=675, reps=10):
    """Per-part CPU times (ms, median) of the same analysis, to see what dominates."""
    rng = np.random.default_rng(1)
    n = 3 * Q
    A = rng.standard_normal((Q, Q)); Lc = np.linalg.cholesky(A @ A.T / Q + np.eye(Q))
    ens = rng.standard_normal((ne, Q, 3)); obs_idx = np.sort(rng.choice(n, size=m_obs, replace=False))
    rho = np.exp(-rng.random((Q, Q))); zz = rng.standard_normal(m_obs); rr = np.full(m_obs, 0.01)
    parts = {k: [] for k in ("process_noise", "anomalies_PHt_Sm", "localisation", "solve", "update", "recorder_cov")}
    for _ in range(reps):
        t = time.perf_counter(); w = 0.05 * np.einsum("ij,njk->nik", Lc, rng.standard_normal((ne, Q, 3))); E = ens + w
        parts["process_noise"].append(time.perf_counter() - t)
        t = time.perf_counter(); Xa = E.reshape(ne, -1); Hx = Xa[:, obs_idx]; oloc = obs_idx // 3
        Xa_ = Xa - Xa.mean(0); Ha_ = Hx - Hx.mean(0); PHt = Xa_.T @ Ha_ / (ne - 1); Sm = Ha_.T @ Ha_ / (ne - 1)
        parts["anomalies_PHt_Sm"].append(time.perf_counter() - t)
        t = time.perf_counter(); sloc = np.repeat(np.arange(Q), 3)
        PHt = PHt * rho[np.ix_(sloc, oloc)]; Sm = Sm * rho[np.ix_(oloc, oloc)] + np.diag(rr)
        parts["localisation"].append(time.perf_counter() - t)
        t = time.perf_counter(); K = np.linalg.solve(Sm, PHt.T).T; parts["solve"].append(time.perf_counter() - t)
        t = time.perf_counter(); pert = zz[None] + np.sqrt(rr)[None] * rng.standard_normal((ne, m_obs))
        Ea = (Xa + (pert - Hx) @ K.T).reshape(ne, Q, 3); parts["update"].append(time.perf_counter() - t)
        t = time.perf_counter(); d = Ea - Ea.mean(0); np.einsum("nqi,nqj->qij", d, d)
        parts["recorder_cov"].append(time.perf_counter() - t)
    return {k: round(1e3 * float(np.median(v)), 3) for k, v in parts.items()}


def analysis_gpu(ne=48, Q=225, m_obs=675, dtype=torch.float32):
    """The same analysis algebra in torch on the GPU (proposed port; not in the repository)."""
    g = torch.Generator(device=DEV).manual_seed(0)
    n = 3 * Q
    A = torch.randn(Q, Q, device=DEV, dtype=torch.float64, generator=g)
    Lc = torch.linalg.cholesky(A @ A.T / Q + torch.eye(Q, device=DEV, dtype=torch.float64)).to(dtype)
    ens = torch.randn(ne, Q, 3, device=DEV, dtype=dtype, generator=g)
    obs_idx = (torch.randperm(n, device=DEV, generator=g)[:m_obs].sort().values if m_obs <= n
               else torch.randint(0, n, (m_obs,), device=DEV, generator=g))      # > n: extra pseudo-observations
    rho = torch.exp(-torch.rand(Q, Q, device=DEV, dtype=dtype, generator=g))
    zz = torch.randn(m_obs, device=DEV, dtype=dtype, generator=g); rr = torch.full((m_obs,), 0.01, device=DEV, dtype=dtype)
    sloc = torch.arange(Q, device=DEV).repeat_interleave(3); oloc = obs_idx // 3
    rho_so = rho[sloc][:, oloc]; rho_oo = rho[oloc][:, oloc]

    def run():
        w = 0.05 * torch.einsum("ij,njk->nik", Lc, torch.randn(ne, Q, 3, device=DEV, dtype=dtype, generator=g))
        Xa = (ens + w).reshape(ne, -1); Hx = Xa[:, obs_idx]
        Xa_ = Xa - Xa.mean(0); Ha_ = Hx - Hx.mean(0)
        PHt = (Xa_.T @ Ha_ / (ne - 1)) * rho_so; Sm = (Ha_.T @ Ha_ / (ne - 1)) * rho_oo + torch.diag(rr)
        K = torch.linalg.solve(Sm, PHt.T).T
        pert = zz[None] + rr.sqrt()[None] * torch.randn(ne, m_obs, device=DEV, dtype=dtype, generator=g)
        Ea = (Xa + (pert - Hx) @ K.T).reshape(ne, Q, 3)
        d = Ea - Ea.mean(0); torch.einsum("nqi,nqj->qij", d, d)
    return t_gpu(run, reps=20, warm=3)


def main():
    res = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "numpy": np.__version__,
           "forecast": [], "analysis": [], "analysis_breakdown_m675": None, "analysis_gpu": []}
    print(res["device"])
    res["analysis_breakdown_m675"] = analysis_breakdown(); print("breakdown", res["analysis_breakdown_m675"])
    for (ne, Q, m_obs, dt) in [(48, 225, 337, torch.float32), (48, 225, 675, torch.float32), (48, 225, 1300, torch.float32),
                               (48, 225, 675, torch.float64), (48, 900, 2700, torch.float32)]:
        med, p95 = analysis_gpu(ne, Q, m_obs, dt)
        row = dict(ne=ne, Q=Q, m=m_obs, dtype=str(dt).split(".")[-1], ms_median=round(med, 3), ms_p95=round(p95, 3))
        res["analysis_gpu"].append(row); print("analysis_gpu", row)
    for (B, Q, geo, half, split) in [(48, 225, False, False, 1), (48, 225, False, False, 3), (48, 225, True, False, 1),
                                     (48, 225, False, True, 1), (48, 225, True, True, 1),
                                     (24, 225, False, False, 1), (96, 225, False, False, 1), (192, 225, False, False, 1),
                                     (48, 450, False, False, 1), (48, 900, False, False, 1), (48, 900, True, False, 1)]:
        med, p95, mem = forecast(B, Q, geo, half, split)
        row = dict(B=B, Q=Q, geo=geo, fp16=half, split=split, ms_median=round(med, 3), ms_p95=round(p95, 3),
                   peak_MiB=round(mem, 1))
        res["forecast"].append(row); print("forecast", row)
    for (ne, Q, m_obs) in [(48, 225, 150), (48, 225, 337), (48, 225, 675), (48, 225, 1300),
                           (24, 225, 675), (96, 225, 675), (192, 225, 675),
                           (48, 450, 675), (48, 450, 1350), (48, 900, 1350), (48, 900, 2700)]:
        med, p95 = analysis(ne, Q, m_obs)
        row = dict(ne=ne, Q=Q, m=m_obs, ms_median=round(med, 3), ms_p95=round(p95, 3))
        res["analysis"].append(row); print("analysis", row)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
