"""ParticleFormer-style learned dynamics on DOT cloth (no actions available).

Faithful to ParticleFormer (Huang et al., CoRL 2025, arXiv:2506.23126) where possible:
  * every particle attends to every other particle (L=3 self-attention layers),
  * no edges / no graph, per-particle tokens, shared decoder predicting a per-particle
    displacement, multi-step (k=5) autoregressive training.
Deliberate deviations (documented):
  * loss = MSE on corresponding particles (DOT gives persistent IDs; the EKF needs IDs),
    instead of ParticleFormer's Chamfer+Hausdorff set loss;
  * no robot/action particles (DOT cloth is moved by hand; no actions recorded);
  * token = [position - centroid, velocity] (one frame of history so velocity is defined);
  * optional learned vertex-ID embedding ('id' variant) -- this lets the model learn
    mesh structure implicitly and is *not* in ParticleFormer.
All positions in units of the sequence's rest grid spacing.

Usage: python -I pf_dynamics.py <C01-10 root> <out_dir>
"""
import json, os, sys, time
import numpy as np
import torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_stats
from data_stats import load_seq, grid_edges

N = 225
E = grid_edges(15)
TRAIN, TEST = ["C01", "C02", "C03", "C04", "C05"], ["C06", "C07", "C08", "C10"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def normalised(seq):
    X = load_seq(seq)
    s = np.median(np.linalg.norm(X[0, E[:, 0]] - X[0, E[:, 1]], axis=1))
    return (X / s).astype(np.float32)


class PFLite(nn.Module):
    def __init__(self, d=128, heads=4, layers=3, use_id=False, attn_bias=None):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(6, d), nn.GELU(), nn.Linear(d, d))
        self.id = nn.Embedding(N, d) if use_id else None
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))
        # optional additive attention mask (N,N) e.g. from a structural graph (used later for CCC)
        self.register_buffer("bias", attn_bias if attn_bias is not None else torch.zeros(0))
        self.scale = 0.1

    def accel(self, p, v):
        """p, v: (B,N,3) -> acceleration a (B,N,3); next v = v + a, next p = p + v + a."""
        c = p.mean(1, keepdim=True)
        h = self.inp(torch.cat([p - c, v], -1))
        if self.id is not None:
            h = h + self.id.weight[None]
        mask = self.bias if self.bias.numel() else None
        return self.scale * self.out(self.enc(h, mask=mask))

    def rollout(self, p, v, k):
        ps = []
        for _ in range(k):
            a = self.accel(p, v); v = v + a; p = p + v; ps.append(p)
        return torch.stack(ps, 1)


def windows(Xs, k):
    P0, P1, Y = [], [], []
    for X in Xs:
        for t in range(1, len(X) - k):
            P0.append(X[t - 1]); P1.append(X[t]); Y.append(X[t + 1:t + 1 + k])
    return [torch.tensor(np.stack(a)) for a in (P0, P1, Y)]


def train(model, Xs_tr, Xs_val, k=5, epochs=60, bs=32, lr=1e-3, noise=0.02, seed=0):
    torch.manual_seed(seed)
    P0, P1, Y = [a.to(DEV) for a in windows(Xs_tr, k)]
    V0, V1, VY = [a.to(DEV) for a in windows(Xs_val, k)]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state = 1e9, None
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(P0), device=DEV)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            p1 = P1[b] + noise * torch.randn_like(P1[b])           # noise injection (GNS-style)
            v = p1 - P0[b]
            pred = model.rollout(p1, v, k)
            loss = ((pred - Y[b]) ** 2).sum(-1).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = ((model.rollout(V1, V1 - V0, k) - VY) ** 2).sum(-1).sqrt().mean().item()
        if vl < best: best, best_state = vl, {kk: vv.clone() for kk, vv in model.state_dict().items()}
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"  ep {ep:3d} train_mse {loss.item():.4f} val_err5 {vl:.4f}", flush=True)
    model.load_state_dict(best_state)
    return best


@torch.no_grad()
def eval_openloop(predict_fn, Xs, k=5):
    """Mean per-vertex position error after 1 and k steps (grid units)."""
    e1, ek = [], []
    for X in Xs:
        P0, P1, Y = windows([X], k)
        pred = predict_fn(P1.to(DEV), (P1 - P0).to(DEV), k).cpu()
        err = (pred - Y).norm(dim=-1).mean(-1)  # (B,k)
        e1.append(err[:, 0].mean().item()); ek.append(err[:, -1].mean().item())
    return float(np.mean(e1)), float(np.mean(ek))


def cv_fn(damp):
    def f(p, v, k):
        ps = []
        for _ in range(k):
            v = damp * v; p = p + v; ps.append(p)
        return torch.stack(ps, 1)
    return f


if __name__ == "__main__":
    data_stats.ROOT = sys.argv[1]; out = sys.argv[2]; os.makedirs(out, exist_ok=True)
    D = {s: normalised(s) for s in TRAIN + TEST}
    tr = [D[s][:int(0.85 * len(D[s]))] for s in TRAIN]
    va = [D[s][int(0.85 * len(D[s])):] for s in TRAIN]
    te = [D[s] for s in TEST]
    res = {}
    # analytic baselines; damping chosen on training data
    damps = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
    bd = min(damps, key=lambda d: eval_openloop(cv_fn(d), tr)[1])
    for name, d in [("hold (zero-vel)", 0.0), ("const-vel", 1.0), (f"damped-vel {bd}", bd)]:
        res[name] = eval_openloop(cv_fn(d), te)
    for variant, use_id in [("PFLite (no ID, faithful)", False), ("PFLite + vertex-ID emb", True)]:
        print(variant, flush=True); t0 = time.time()
        m = PFLite(use_id=use_id).to(DEV)
        train(m, tr, va)
        m.eval(); res[variant] = eval_openloop(lambda p, v, k: m.rollout(p, v, k), te)
        tag = "pf_id" if use_id else "pf_noid"
        torch.save(m.state_dict(), os.path.join(out, tag + ".pt"))
        # one-step residual std on training data -> process-noise scale for the EKF
        with torch.no_grad():
            P0, P1, Y = [a.to(DEV) for a in windows(tr, 1)]
            r = (m.rollout(P1, P1 - P0, 1)[:, 0] - Y[:, 0]).cpu().numpy()
        res[variant + " | train 1-step resid std"] = float(r.std())
        print(f"  {time.time()-t0:.0f}s  params={sum(p.numel() for p in m.parameters())}", flush=True)
    # same statistic for damped velocity
    P0, P1, Y = windows(tr, 1)
    r = (cv_fn(bd)(P1, P1 - P0, 1)[:, 0] - Y[:, 0]).numpy()
    res["damped-vel | train 1-step resid std"] = float(r.std()); res["best_damp"] = bd
    json.dump(res, open(os.path.join(out, "pf_dynamics.json"), "w"), indent=1)
    print("\nOpen-loop prediction error on test seqs (grid units): [1-step, 5-step]")
    for kk, vv in res.items(): print(f"  {kk:45s} {vv}")
