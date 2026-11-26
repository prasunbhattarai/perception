"""ParticleFormer on the simulated cloth (real gripper actions, 800 training episodes).

Same architecture as pf2_dynamics.PF2 (faithful ParticleFormer: [x, m, u] tokens, 3 full
self-attention layers, per-particle displacement decoder, k=5 autoregressive training).
End-effector particle = the simulated gripper; u = gripper displacement for the step.
Documented addition: a binary 'grasping' channel on the end-effector token (open/closed
gripper state is part of the robot action; proximity alone is ambiguous after release).
When the gripper is not attached it is parked at its last position with u = 0.

Baselines: hold, damped velocity, Hu et al. WRM transition with (i) Euclidean distance and
(ii) geodesic distance on the true rest mesh (oracle topology) -- note WRM has no gravity
(Hu et al. Assumption 4.2: no deformation without external force).
Metrics: per-particle error after 1 and 5 steps (all particles; hidden-at-target particles;
folded windows).

Usage: python -I pf_sim.py <sim_dir> <results_dir>
"""
import json, os, sys, time
import numpy as np
import torch, torch.nn as nn
from scipy.sparse.csgraph import dijkstra
from scipy import sparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cloth_sim as cs
from pf2_dynamics import chamfer_hausdorff
from hu_ekf import wrm_matrix

N, K = 225, 5
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- data
def load_windows(path, stride, k=K):
    d = np.load(path)
    X, V, GR, H, L = d["X"], d["vis"], d["grip"], d["held"], d["length"]
    Pv, C, EE, GF, Y, VY, FOLD = [], [], [], [], [], [], []
    for e in range(len(X)):
        g = GR[e].copy()
        last = X[e, 0].mean(0) + np.array([0, 0, -10.0])                 # parked before 1st grasp
        for t in range(len(g)):
            if np.isnan(g[t]).any(): g[t] = last
            else: last = g[t]
        far = np.argwhere(np.triu(cs.HOPS >= 4))
        for t in range(1, L[e] - k, stride):
            Pv.append(X[e, t - 1]); C.append(X[e, t]); Y.append(X[e, t + 1:t + 1 + k])
            EE.append(g[t:t + k + 1][:, None])                             # (k+1,1,3)
            GF.append((H[e, t + 1:t + 1 + k] >= 0).astype(np.float32)[:, None])   # (k,1)
            VY.append(V[e, t + 1:t + 1 + k])
            dmin = np.linalg.norm(X[e, t, far[:, 0]] - X[e, t, far[:, 1]], axis=1).min()
            FOLD.append(dmin < 1.2)
    T = lambda a, dt=torch.float32: torch.tensor(np.stack(a), dtype=dt)
    return dict(Pv=T(Pv), C=T(C), EE=T(EE), GF=T(GF), Y=T(Y), VY=T(VY, torch.bool), FOLD=T(FOLD, torch.bool))


# ----------------------------------------------------------------------------- model
class PFS(nn.Module):
    def __init__(self, d=128, heads=4, layers=3, use_vel=False):
        super().__init__()
        self.use_vel = use_vel
        fin = 3 + 2 + 3 + 1 + (3 if use_vel else 0)
        self.proj = nn.Sequential(nn.Linear(fin, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.dyn = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.pred = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))
        self.scale = 0.3

    def step(self, x, ee, u, gf, v=None):
        B, G, n = x.shape[0], ee.shape[1], x.shape[1]      # n may be < 225 (partial sets)
        c = x.mean(1, keepdim=True)
        mo = torch.zeros(B, n, 2, device=x.device); mo[..., 0] = 1
        me = torch.zeros(B, G, 2, device=x.device); me[..., 1] = 1
        fo = [x - c, mo, torch.zeros_like(x), torch.zeros(B, n, 1, device=x.device)]
        fe = [ee - c, me, u * gf[..., None], gf[..., None]]
        if self.use_vel: fo.append(v); fe.append(torch.zeros_like(u))
        tok = torch.cat([torch.cat(fo, -1), torch.cat(fe, -1)], 1)
        return self.scale * self.pred(self.dyn(self.proj(tok))[:, :n])

    def rollout(self, prev, cur, ee, gf, k=K):
        x, xp, out = cur, prev, []
        for j in range(k):
            dx = self.step(x, ee[:, j], ee[:, j + 1] - ee[:, j], gf[:, j], x - xp if self.use_vel else None)
            xp, x = x, x + dx; out.append(x)
        return torch.stack(out, 1)


def batches(D, idx):
    return [D[k][idx] for k in ("Pv", "C", "EE", "GF", "Y")]


def train(model, tr, va, loss_kind, epochs=15, bs=64, lr=1e-3, noise=0.01, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(tr["C"]); steps = epochs * ((n + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    vb = [a.to(DEV) for a in batches(va, slice(None))]
    best, state = 1e9, None
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n); t0 = time.time()
        for i in range(0, n, bs):
            Pv, C, EE, GF, Y = [a.to(DEV) for a in batches(tr, perm[i:i + bs])]
            nz = noise * torch.randn_like(C)
            pred = model.rollout(Pv + nz, C + nz, EE, GF)
            loss = ((pred - Y) ** 2).sum(-1).mean() if loss_kind == "mse" else \
                chamfer_hausdorff(pred.flatten(0, 1), Y.flatten(0, 1))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
        model.eval()
        with torch.no_grad():
            vl = np.mean([(model.rollout(*[a[j:j + 512] for a in vb[:4]]) - vb[4][j:j + 512]).norm(dim=-1).mean().item()
                          for j in range(0, len(vb[1]), 512)])
        if vl < best: best, state = vl, {k: v.clone() for k, v in model.state_dict().items()}
        print(f"  ep {ep:2d} loss {loss.item():.4f} val_err(5-step mean) {vl:.4f}  {time.time()-t0:.0f}s", flush=True)
    model.load_state_dict(state)
    return model


# ----------------------------------------------------------------------------- baselines
def hold_fn(Pv, C, EE, GF, k=K):
    return C[:, None].repeat(1, k, 1, 1)


def damped_fn(d):
    def f(Pv, C, EE, GF, k=K):
        x, v, out = C.clone(), C - Pv, []
        for _ in range(k): v = d * v; x = x + v; out.append(x)
        return torch.stack(out, 1)
    return f


def mesh_geodesic():
    E = np.vstack([cs.STRUCT, cs.SHEAR])
    w = np.linalg.norm(cs.IJ[E[:, 0]] - cs.IJ[E[:, 1]], axis=1).astype(float)
    G = sparse.coo_matrix((w, (E[:, 0], E[:, 1])), shape=(N, N)).tocsr()
    return dijkstra(G, directed=False)


def hu_fn(R, geo=None):
    """Hu WRM transition; gripper = extra source at the held particle (EGD of that particle)."""
    def f(Pv, C, EE, GF, k=K):
        out = []
        for b in range(len(C)):
            x = C[b].numpy().astype(np.float64); v = x - Pv[b].numpy(); traj = []
            ee = EE[b, :, 0].numpy(); gf = GF[b, :, 0].numpy()
            for j in range(k):
                D = geo if geo is not None else np.linalg.norm(x[:, None] - x[None], axis=-1)
                if gf[j] > 0:
                    near = int(np.argmin(np.linalg.norm(x - ee[j], axis=1)))
                    Dg = D[near] + np.linalg.norm(ee[j] - x[near])
                    Da = np.vstack([np.hstack([D, Dg[:, None]]), np.append(Dg, 0)[None]])
                    Pa = np.vstack([x, ee[j][None]])
                    Psi = wrm_any(Pa, np.arange(N + 1), Da, R)[:N]
                    v = Psi @ np.vstack([v, (ee[j + 1] - ee[j])[None]])
                else:
                    v = wrm_any(x, np.arange(N), D, R) @ v
                x = x + v; traj.append(x)
            out.append(np.stack(traj))
        return torch.tensor(np.stack(out), dtype=torch.float32)
    return f


def wrm_any(P, src, D, R):
    import hu_ekf
    old = hu_ekf.N; hu_ekf.N = len(P)
    try: return wrm_matrix(P, src, D, R)
    finally: hu_ekf.N = old


@torch.no_grad()
def evaluate(fn, D, chunk=256, gpu=False, limit=None):
    n = len(D["C"]) if limit is None else min(limit, len(D["C"]))
    preds = []
    for i in range(0, n, chunk):
        a = batches(D, slice(i, min(i + chunk, n)))[:4]
        if gpu: a = [t.to(DEV) for t in a]
        preds.append(fn(*a).cpu())
    P = torch.cat(preds); Y = D["Y"][:n]; VY = D["VY"][:n]; F = D["FOLD"][:n]
    e = (P - Y).norm(dim=-1)                                     # (B,k,N)
    hid = ~VY
    return dict(err1=e[:, 0].mean().item(), err5=e[:, -1].mean().item(),
                hid_err1=(e[:, 0][hid[:, 0]]).mean().item(), hid_err5=(e[:, -1][hid[:, -1]]).mean().item(),
                fold_err5=e[F][:, -1].mean().item(), n=n)


if __name__ == "__main__":
    sd, rd = sys.argv[1], sys.argv[2]; os.makedirs(rd, exist_ok=True)
    tr = load_windows(os.path.join(sd, "train.npz"), stride=2)
    va = load_windows(os.path.join(sd, "val.npz"), stride=4)
    te = load_windows(os.path.join(sd, "test.npz"), stride=2)
    print(f"windows: train {len(tr['C'])} val {len(va['C'])} test {len(te['C'])} (folded test {int(te['FOLD'].sum())})", flush=True)
    res = {}
    bd = min((0.0, 0.5, 0.8, 0.9, 1.0), key=lambda d: evaluate(damped_fn(d), tr, limit=3000)["err5"])
    geo = mesh_geodesic()
    bestR = {}
    for tag, g in (("Euclid", None), ("mesh", geo)):
        bestR[tag] = min((1.5, 2.5, 4.0), key=lambda R: evaluate(hu_fn(R, g), va, limit=300)["err1"])
    for name, fn, lim in [("hold", hold_fn, None), (f"damped velocity ({bd})", damped_fn(bd), None),
                          (f"Hu WRM, Euclidean (R={bestR['Euclid']})", hu_fn(bestR["Euclid"]), 1500),
                          (f"Hu WRM, mesh geodesic (R={bestR['mesh']})", hu_fn(bestR["mesh"], geo), 1500)]:
        t0 = time.time(); res[name] = evaluate(fn, te, limit=lim)
        print(name, {k: round(v, 4) for k, v in res[name].items()}, f"{time.time()-t0:.0f}s", flush=True)
    for name, use_vel, loss in [("PF faithful (MSE)", False, "mse"), ("PF + velocity (MSE)", True, "mse"),
                                ("PF faithful (CD+HD)", False, "cdhd")]:
        print(name, flush=True)
        m = PFS(use_vel=use_vel).to(DEV); train(m, tr, va, loss); m.eval()
        res[name] = evaluate(lambda *a, m=m: m.rollout(*a), te, gpu=True)
        tag = {"PF faithful (MSE)": "faith_mse", "PF + velocity (MSE)": "vel_mse", "PF faithful (CD+HD)": "faith_cdhd"}[name]
        torch.save(m.state_dict(), os.path.join(rd, f"pfsim_{tag}.pt"))
        print(" ", {k: round(v, 4) for k, v in res[name].items()}, flush=True)
        json.dump(res, open(os.path.join(rd, "pf_sim.json"), "w"), indent=1)
    print("\nOpen-loop prediction on simulated test episodes (grid units)")
    print(f"{'model':38s} {'1-step':>7s} {'5-step':>7s} {'hidden@1':>9s} {'hidden@5':>9s} {'folded@5':>9s}")
    for k_, v in res.items():
        print(f"{k_:38s} {v['err1']:7.3f} {v['err5']:7.3f} {v['hid_err1']:9.3f} {v['hid_err5']:9.3f} {v['fold_err5']:9.3f}")
