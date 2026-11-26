"""P2: Faithful ParticleFormer re-implementation on DOT with held-corner pseudo-actions.

ParticleFormer (Huang et al., CoRL 2025, arXiv:2506.23126), Eq. 1-6:
    x_{t+1} = f(x_t, u_t, M)
    z_t(i)  = f_proj([x_t(i), m(i), u_t(i)])          projector (MLP)
    z'      = f_dyn(z_t)                               L=3 full self-attention layers, no pos. enc.
    dx(i)   = f_pred(z'(i)),  x_{t+1}(i) = x_t(i) + dx(i)
    loss    = a*Chamfer + (1-a)*Hausdorff(differentiable approx.), k=5 autoregressive rollout
    object particles: u=0, m=material one-hot; end-effector particles: u = ee motion, m=0.
Here:
  * object particles = the 225 DOT cloth vertices (material 'cloth');
  * end-effector particles = 2 extra particles at the held top corners (vertices 0, 14)
    with u = upcoming corner displacement (the control). NO velocity input (faithful).
Documented deviations: positions are expressed relative to the cloth centroid (the paper
feeds raw positions; DOT sequences sit at very different camera distances); a=0.5 (not
given in the paper); soft-max approximation of Hausdorff (paper cites Charpiat et al.).
Variants trained:
  PF-faithful (CD+HD)   -- the paper's recipe
  PF-faithful (MSE)     -- same model, correspondence (ID) loss
  PF + velocity (MSE)   -- ablation: adds x_t - x_{t-1} to the token (not in the paper)
Baselines (open loop, same windows):
  hold; damped velocity; linear corner-regression world model; Hu et al. WRM transition.

Usage: python -I pf2_dynamics.py <C01-10 root> <results_dir>
"""
import json, os, sys, time
import numpy as np
import torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_stats
from pf_dynamics import normalised, TRAIN, TEST, DEV
from hu_ekf import wrm_matrix, GRIP

N, K = 225, 5


# ----------------------------------------------------------------------------- data
def windows(Xs, k=K):
    """prev (B,N,3), cur (B,N,3), ee (B,k+1,G,3) positions at t..t+k, target (B,k,N,3)."""
    Pv, C, EE, Y = [], [], [], []
    for X in Xs:
        for t in range(1, len(X) - k):
            Pv.append(X[t - 1]); C.append(X[t]); EE.append(X[t:t + k + 1][:, GRIP]); Y.append(X[t + 1:t + 1 + k])
    return [torch.tensor(np.stack(a), dtype=torch.float32) for a in (Pv, C, EE, Y)]


# ----------------------------------------------------------------------------- model
class PF2(nn.Module):
    def __init__(self, d=128, heads=4, layers=3, use_vel=False):
        super().__init__()
        self.use_vel = use_vel
        fin = 3 + 2 + 3 + (3 if use_vel else 0)          # x, material one-hot, u, (v)
        self.proj = nn.Sequential(nn.Linear(fin, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.dyn = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.pred = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))
        self.scale = 0.1

    def step(self, x, ee, u, v=None, bias=None):
        """x (B,N,3) cloth, ee (B,G,3) ee positions, u (B,G,3) ee motion -> dx (B,N,3)."""
        B, G = x.shape[0], ee.shape[1]
        c = x.mean(1, keepdim=True)
        mo = torch.zeros(B, N, 2, device=x.device); mo[..., 0] = 1                  # cloth
        me = torch.zeros(B, G, 2, device=x.device); me[..., 1] = 1                  # end-effector tag
        # (paper: m=0 for ee; we use a separate one-hot slot -> equivalent information)
        fo = [x - c, mo, torch.zeros_like(x)]
        fe = [ee - c, me, u]
        if self.use_vel:
            fo.append(v); fe.append(torch.zeros_like(u))
        tok = torch.cat([torch.cat(fo, -1), torch.cat(fe, -1)], 1)
        z = self.dyn(self.proj(tok), mask=bias)
        return self.scale * self.pred(z[:, :N])

    def rollout(self, prev, cur, ee, k=K, bias=None):
        x, xp, out = cur, prev, []
        for j in range(k):
            dx = self.step(x, ee[:, j], ee[:, j + 1] - ee[:, j], x - xp if self.use_vel else None, bias)
            xp, x = x, x + dx
            out.append(x)
        return torch.stack(out, 1)


# ----------------------------------------------------------------------------- losses
def chamfer_hausdorff(a, b, alpha=0.5, beta=10.0):
    """a, b: (B,N,3). Chamfer (mean NN dist both ways) + soft Hausdorff (log-mean-exp of NN dists)."""
    d = torch.cdist(a, b)
    d1, d2 = d.min(2).values, d.min(1).values
    cd = d1.mean(1) + d2.mean(1)
    soft = lambda z: torch.logsumexp(beta * z, 1) / beta - np.log(z.shape[1]) / beta
    hd = torch.maximum(soft(d1), soft(d2))
    return (alpha * cd + (1 - alpha) * hd).mean()


def train(model, tr, va, loss_kind, epochs=60, bs=32, lr=1e-3, noise=0.01, seed=0):
    torch.manual_seed(seed)
    Pv, C, EE, Y = [a.to(DEV) for a in tr]
    VPv, VC, VEE, VY = [a.to(DEV) for a in va]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, state = 1e9, None
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(C), device=DEV)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            n = noise * torch.randn_like(C[b])
            pred = model.rollout(Pv[b] + n, C[b] + n, EE[b])
            if loss_kind == "mse":
                loss = ((pred - Y[b]) ** 2).sum(-1).mean()
            else:
                loss = chamfer_hausdorff(pred.flatten(0, 1), Y[b].flatten(0, 1))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sch.step(); model.eval()
        with torch.no_grad():
            vl = (model.rollout(VPv, VC, VEE) - VY).norm(dim=-1).mean().item()   # ID error (selection only)
        if vl < best: best, state = vl, {k: v.clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"  ep {ep:3d} loss {loss.item():.4f} val_err(5-step mean) {vl:.4f}", flush=True)
    model.load_state_dict(state)
    return model


# ----------------------------------------------------------------------------- baselines
def hold_fn(Pv, C, EE, k=K):
    return C[:, None].repeat(1, k, 1, 1)


def damped_fn(d):
    def f(Pv, C, EE, k=K):
        x, v, out = C.clone(), C - Pv, []
        for _ in range(k):
            v = d * v; x = x + v; out.append(x)
        return torch.stack(out, 1)
    return f


def linear_fn(W):
    """Linear world model: dx(all nodes) = [u_corners, 1] @ W, fitted by least squares on train."""
    Wt = torch.tensor(W, dtype=torch.float32)
    def f(Pv, C, EE, k=K):
        x, out = C.clone(), []
        for j in range(k):
            u = (EE[:, j + 1] - EE[:, j]).reshape(len(C), -1)
            x = x + (torch.cat([u, torch.ones(len(C), 1)], 1) @ Wt).reshape(len(C), N, 3); out.append(x)
        return torch.stack(out, 1)
    return f


def fit_linear(tr):
    Pv, C, EE, Y = tr
    U = (EE[:, 1] - EE[:, 0]).reshape(len(C), -1).numpy()
    D = (Y[:, 0] - C).reshape(len(C), -1).numpy()
    A = np.hstack([U, np.ones((len(U), 1))])
    return np.linalg.lstsq(A, D, rcond=None)[0]


def hu_fn(R=5.0):
    """Hu et al. WRM transition, all nodes visible at t (open loop afterwards)."""
    def f(Pv, C, EE, k=K):
        out = []
        for b in range(len(C)):
            x = C[b].numpy().astype(np.float64); v = x - Pv[b].numpy()
            ee = EE[b].numpy(); traj = []
            src = np.concatenate([np.arange(N), GRIP])
            for j in range(k):
                Xs = x.copy(); Xs[GRIP] = ee[j]
                D = np.linalg.norm(x[:, None] - x[None], axis=-1)   # Euclidean == CCC on DOT (P1)
                Psi = wrm_matrix(Xs, src, D, R)
                v = Psi @ np.vstack([v, ee[j + 1] - ee[j]]); x = x + v; traj.append(x)
            out.append(np.stack(traj))
        return torch.tensor(np.stack(out), dtype=torch.float32)
    return f


@torch.no_grad()
def evaluate(fn, data, chunk=256):
    """Mean per-vertex ID error at step 1 and 5, plus Chamfer at step 5 (grid units)."""
    Pv, C, EE, Y = data
    preds = torch.cat([fn(Pv[i:i + chunk], C[i:i + chunk], EE[i:i + chunk]).cpu() for i in range(0, len(C), chunk)])
    err = (preds - Y).norm(dim=-1).mean(-1)              # (B,k)
    d = torch.cdist(preds[:, -1], Y[:, -1]); cd = (d.min(2).values.mean(1) + d.min(1).values.mean(1)) / 2
    return dict(err1=err[:, 0].mean().item(), err5=err[:, -1].mean().item(), chamfer5=cd.mean().item())


if __name__ == "__main__":
    data_stats.ROOT = sys.argv[1]; rd = sys.argv[2]; os.makedirs(rd, exist_ok=True)
    D = {s: normalised(s) for s in TRAIN + TEST}
    tr = windows([D[s][:int(0.85 * len(D[s]))] for s in TRAIN])
    va = windows([D[s][int(0.85 * len(D[s])):] for s in TRAIN])
    te = windows([D[s] for s in TEST])
    print(f"windows: train {len(tr[1])}  val {len(va[1])}  test {len(te[1])}", flush=True)
    res = {}
    damps = [0.0, 0.5, 0.75, 0.9, 1.0]
    bd = min(damps, key=lambda d: evaluate(damped_fn(d), tr)["err5"])
    W = fit_linear(tr)
    for name, fn in [("hold", hold_fn), (f"damped velocity ({bd})", damped_fn(bd)),
                     ("linear corner model", linear_fn(W)), ("Hu WRM transition (R=5)", hu_fn(5.0))]:
        t0 = time.time(); res[name] = evaluate(fn, te); print(name, res[name], f"{time.time()-t0:.0f}s", flush=True)
    for name, use_vel, loss in [("PF faithful (CD+HD)", False, "cdhd"), ("PF faithful (MSE)", False, "mse"),
                                ("PF + velocity (MSE)", True, "mse")]:
        print(name, flush=True); t0 = time.time()
        m = PF2(use_vel=use_vel).to(DEV)
        train(m, tr, va, loss)
        m.eval()
        fn = lambda Pv, C, EE, m=m: m.rollout(Pv.to(DEV), C.to(DEV), EE.to(DEV))
        res[name] = evaluate(fn, te)
        torch.save(m.state_dict(), os.path.join(rd, "pf2_" + name.split("(")[0].strip().replace(" ", "_").replace("+", "plus") + "_" + loss + ".pt"))
        print(" ", res[name], f"{time.time()-t0:.0f}s", flush=True)
        json.dump(res, open(os.path.join(rd, "pf2_dynamics.json"), "w"), indent=1)
    json.dump(res, open(os.path.join(rd, "pf2_dynamics.json"), "w"), indent=1)
    print("\nOpen-loop prediction on DOT test (C06,C07,C08,C10), grid units")
    print(f"{'model':32s} {'1-step':>8s} {'5-step':>8s} {'Chamfer@5':>10s}")
    for k_, v in res.items():
        print(f"{k_:32s} {v['err1']:8.3f} {v['err5']:8.3f} {v['chamfer5']:10.3f}")
