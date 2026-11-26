"""ParticleFormer-style transformer dynamics (Huang et al., CoRL 2025; re-implementation).

PFS  : end-effector tokens carry motion u and a grasp flag (simulator, VR-Folding).
PF2  : end-effector tokens carry motion u only (DOT, held corners as pseudo-grippers).
Both: tokens [x - centroid, material one-hot, u, (flag), (velocity)], 3 full self-attention
layers, per-particle displacement decoder. Weights trained by the experiments/ scripts.
"""
import torch
import torch.nn as nn

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class _Base(nn.Module):
    def __init__(self, fin, d=128, heads=4, layers=3, scale=0.1):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(fin, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.dyn = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.pred = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))
        self.scale = scale


class PFS(_Base):
    def __init__(self, use_vel=False, **kw):
        super().__init__(3 + 2 + 3 + 1 + (3 if use_vel else 0), scale=0.3, **kw)
        self.use_vel = use_vel

    def step(self, x, ee, u, gf, v=None):
        B, G, n = x.shape[0], ee.shape[1], x.shape[1]
        c = x.mean(1, keepdim=True)
        mo = torch.zeros(B, n, 2, device=x.device); mo[..., 0] = 1
        me = torch.zeros(B, G, 2, device=x.device); me[..., 1] = 1
        fo = [x - c, mo, torch.zeros_like(x), torch.zeros(B, n, 1, device=x.device)]
        fe = [ee - c, me, u * gf[..., None], gf[..., None]]
        if self.use_vel: fo.append(v); fe.append(torch.zeros_like(u))
        tok = torch.cat([torch.cat(fo, -1), torch.cat(fe, -1)], 1)
        return self.scale * self.pred(self.dyn(self.proj(tok))[:, :n])


class PF2(_Base):
    def __init__(self, use_vel=False, **kw):
        super().__init__(3 + 2 + 3 + (3 if use_vel else 0), scale=0.1, **kw)
        self.use_vel = use_vel

    def step(self, x, ee, u, v=None):
        B, G, n = x.shape[0], ee.shape[1], x.shape[1]
        c = x.mean(1, keepdim=True)
        mo = torch.zeros(B, n, 2, device=x.device); mo[..., 0] = 1
        me = torch.zeros(B, G, 2, device=x.device); me[..., 1] = 1
        fo = [x - c, mo, torch.zeros_like(x)]
        fe = [ee - c, me, u]
        if self.use_vel: fo.append(v); fe.append(torch.zeros_like(u))
        tok = torch.cat([torch.cat(fo, -1), torch.cat(fe, -1)], 1)
        return self.scale * self.pred(self.dyn(self.proj(tok))[:, :n])


def load(kind, path, use_vel=False):
    m = {"pfs": PFS, "pf2": PF2}[kind](use_vel=use_vel).to(DEV)
    m.load_state_dict(torch.load(path, map_location=DEV)); m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m
