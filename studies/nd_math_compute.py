"""nd_math_compute (3 Dec 2026) -- computational cost of candidate solutions (MATHEMATICAL_ANALYSIS.md section 11).

1. Analytic FLOPs of one ParticleFormer step (re-implementation in perception/models/particleformer.py:
   d = 128, 4 heads, 3 pre-norm encoder layers, feed-forward 2d, full self-attention over L = Q + G tokens,
   G = 2 hand tokens) for Q = 75, 100, 110, 225 particles.
2. Measured GPU latency and peak memory of one forward step with the real reference checkpoint for batch sizes
   48 (one filter step), 96, 144 (3-model ensemble needs 3 x 16 = 48, so no change), 1350 (one Gramian batch for
   225 particles) on the RTX 4050 laptop GPU.
3. Measured CPU latency of one stochastic-EnKF analysis (as in perception/filters/enkf.py: sample cross-covariance,
   localisation Schur product, p x p solve) for state 3 x Q and p = 3 x n_visible observations, Ne = 48.
4. Measured latency of a ResNet-34 forward pass (torchvision, random weights) at 256 x 256 and 480 x 640 as a proxy
   for a per-pixel canonical-correspondence network (the CoRL 2025 in-air system uses a ResNet-34 backbone).
Usage: .venv/Scripts/python.exe -I studies/nd_math_compute.py      Writes no files.
"""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
import torch
from perception.models import particleformer
from nd_shrink import MODEL

D, LAYERS, G = 128, 3, 2


def flops_step(Q, fin=12):
    L = Q + G
    proj = L * (fin * D + D * D)
    per_layer = L * (4 * D * D) + 2 * L * L * D + L * (2 * D * 2 * D)
    pred = Q * (D * D + 3 * D)
    return 2 * (proj + LAYERS * per_layer + pred)        # FLOPs = 2 x multiply-adds


def bench_pf(model, B, Q, reps=30):
    dev = particleformer.DEV
    x = torch.randn(B, Q, 3, device=dev); ee = torch.randn(B, G, 3, device=dev); u = torch.zeros(B, G, 3, device=dev)
    gf = torch.zeros(B, G, device=dev); v = torch.zeros(B, Q, 3, device=dev)
    with torch.no_grad():
        for _ in range(5):
            model.step(x, ee, u, gf, v)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        for _ in range(reps):
            model.step(x, ee, u, gf, v)
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1e3, torch.cuda.max_memory_allocated() / 2 ** 20


def bench_enkf(Q, nv, ne=48, reps=20, rng=np.random.default_rng(0)):
    n, p = 3 * Q, 3 * nv
    Xa = rng.standard_normal((ne, n)); Hx = Xa[:, :p] + 0.1 * rng.standard_normal((ne, p))
    rho = np.exp(-rng.random((n, n)))
    sloc = np.arange(n); oloc = np.arange(p)
    t = time.perf_counter()
    for _ in range(reps):
        Xa_ = Xa - Xa.mean(0); Ha_ = Hx - Hx.mean(0)
        PHt = Xa_.T @ Ha_ / (ne - 1); Sm = Ha_.T @ Ha_ / (ne - 1)
        PHt = PHt * rho[np.ix_(sloc, oloc)]; Sm = Sm * rho[np.ix_(oloc, oloc)] + 0.04 * np.eye(p)
        K = np.linalg.solve(Sm, PHt.T).T
        pert = Hx + 0.2 * rng.standard_normal((ne, p))
        Xa2 = Xa + (pert - Hx) @ K.T
    return (time.perf_counter() - t) / reps * 1e3


def main():
    print("1. analytic FLOPs per ParticleFormer step, per member:")
    for Q in (75, 100, 110, 225):
        f = flops_step(Q)
        print(f"   Q={Q:3d}: {f/1e6:6.1f} MFLOP/member; x48 members = {48*f/1e9:5.2f} GFLOP per frame; "
              f"attention share {2*LAYERS*2*(Q+G)**2*D/f:.2f}")
    model = particleformer.load("pfs", MODEL, use_vel=particleformer.uses_velocity(MODEL))
    model.eval()
    print("2. measured forward-step latency (ms) and peak GPU memory (MiB), RTX 4050 laptop:")
    for Q in (75, 110, 225):
        for B in (1, 48, 144, 1350):
            ms, mb = bench_pf(model, B, Q)
            print(f"   Q={Q:3d} batch={B:5d}: {ms:7.2f} ms   peak {mb:7.1f} MiB   ({B*flops_step(Q)/ms/1e6:6.1f} GFLOP/s achieved)")
    print("3. measured EnKF analysis latency (ms, CPU numpy, Ne=48):")
    for Q, nv in ((75, 40), (110, 60), (225, 100), (225, 150)):
        n, p = 3 * Q, 3 * nv
        fl = 2 * (n * 48 * p + p * 48 * p) + (2 / 3) * p ** 3 + 2 * n * p * p
        print(f"   state 3x{Q}, obs p=3x{nv}: {bench_enkf(Q, nv):7.2f} ms   (~{fl/1e6:.0f} MFLOP)")
    import torchvision
    net = torchvision.models.resnet34(weights=None).to(particleformer.DEV).eval()
    print("4. ResNet-34 forward (random weights), batch 1:")
    for hw in ((256, 256), (480, 640)):
        x = torch.randn(1, 3, *hw, device=particleformer.DEV)
        with torch.no_grad():
            for _ in range(5):
                net(x)
            torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(30):
                net(x)
            torch.cuda.synchronize()
        print(f"   {hw}: {(time.perf_counter()-t)/30*1e3:.2f} ms")


if __name__ == "__main__":
    main()
