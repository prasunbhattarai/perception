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
    """geo=True (Phase 5d): surface-aware attention. Each head h adds -alpha_h * g_ij to the attention logits
    between particles i and j, where g_ij is their distance ALONG the cloth (template geodesic). alpha_h >= 0 is
    learned (init 0 / 0.3 / 1 / 3: one head stays global), so layers that touch in 3-D but are far apart along
    the cloth can be kept apart. Gripper tokens are unbiased. Checkpoints with geo store 'geo_raw'."""
    GEO_INIT = (1e-3, 0.3, 1.0, 3.0)

    HELD_TAU = 2.0        # spacings
    ZDIM = 4              # stoch=True: random input per sample and step (stage 2, spread-producing forecast)
    REST_SCALE = 0.1      # rest (flat-garment) coordinates are ~ +-10 spacings

    def __init__(self, use_vel=False, geo=False, see=False, rest=False, rest_v2=False, held=False, stoch=False, **kw):
        super().__init__(3 + 2 + 3 + 1 + (3 if use_vel else 0) + (4 if see else 0) + (3 if rest else 0) + (2 if held else 0)
                         + (self.ZDIM if stoch else 0), scale=0.3, **kw)
        self.held = held
        self.stoch = stoch
        if stoch:  # stage 2: a fresh N(0, I) vector per sample (ensemble member) and step, shared by its particles
            self.register_buffer("stoch_on", torch.ones(1))
        if held:   # Step 4 option 1: per gripper, exp(-along-cloth distance to the HELD particle / HELD_TAU), 0 if not holding
            self.register_buffer("held_on", torch.ones(1))
        self.use_vel, self.geo, self.heads, self.see, self.rest = use_vel, geo, kw.get("heads", 4), see, rest
        if rest:   # Step 4 follow-up 2: each particle's position on the flat garment (template), centred on the garment
            self.register_buffer("rest_on", torch.ones(1))
        self.rest_v2 = rest and rest_v2
        if self.rest_v2:   # round 2: in-plane rest coords x0.1 + explicit layer label (upper / lower panel, -1..1)
            self.register_buffer("rest_v2_on", torch.ones(1))
        if geo:
            a = torch.tensor(self.GEO_INIT[:self.heads], dtype=torch.float32)
            self.geo_raw = nn.Parameter(torch.log(torch.expm1(a)))          # softplus^-1

    def _mask(self, Gd, B, n, L):
        """Gd (B or 1, n, n) along-cloth distances -> additive attention mask (B * heads, L, L)."""
        a = nn.functional.softplus(self.geo_raw)                              # (H,)
        m = torch.zeros(Gd.shape[0], self.heads, L, L, device=Gd.device)
        m[:, :, :n, :n] = -a[None, :, None, None] * Gd[:, None]
        return m.expand(B, -1, -1, -1).reshape(B * self.heads, L, L)

    def step(self, x, ee, u, gf, v=None, Gd=None, ob=None, R=None, H=None):
        """see=True ("see this frame", Phase 5d): ob (B, n, 4) = [seen flag, observed position at the TARGET frame
        minus x] for particles observed in the target frame, zeros otherwise; None = nothing observed."""
        B, G, n = x.shape[0], ee.shape[1], x.shape[1]
        c = x.mean(1, keepdim=True)
        mo = torch.zeros(B, n, 2, device=x.device); mo[..., 0] = 1
        me = torch.zeros(B, G, 2, device=x.device); me[..., 1] = 1
        fo = [x - c, mo, torch.zeros_like(x), torch.zeros(B, n, 1, device=x.device)]
        fe = [ee - c, me, u * gf[..., None], gf[..., None]]
        if self.use_vel: fo.append(v); fe.append(torch.zeros_like(u))
        if self.see:
            fo.append(ob if ob is not None else torch.zeros(B, n, 4, device=x.device))
            fe.append(torch.zeros(B, G, 4, device=x.device))
        if self.rest:      # R (B or 1, n, 3): rest position minus the garment's rest centroid
            if self.rest_v2:
                z = R[..., 2:]; z = (3.0 * (z - z.median(dim=1, keepdim=True).values)).clamp(-1, 1)
                feat = torch.cat([self.REST_SCALE * R[..., :2], z], -1)
            else:
                feat = self.REST_SCALE * R
            fo.append(feat.expand(B, -1, -1)); fe.append(torch.zeros(B, G, 3, device=x.device))
        if self.held:      # H (B or 1, n, 2)
            fo.append(H.expand(B, -1, -1)); fe.append(torch.zeros(B, G, 2, device=x.device))
        if self.stoch:
            z = torch.randn(B, 1, self.ZDIM, device=x.device)
            fo.append(z.expand(B, n, self.ZDIM)); fe.append(torch.zeros(B, G, self.ZDIM, device=x.device))
        tok = torch.cat([torch.cat(fo, -1), torch.cat(fe, -1)], 1)
        if not self.geo:
            return self.scale * self.pred(self.dyn(self.proj(tok))[:, :n])
        # the inference fast path of nn.TransformerEncoder mishandles a per-head (B * heads, L, L) float mask
        # (eval output differed from train output by up to 0.07); run the standard path instead
        fp = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            h = self.dyn(self.proj(tok), mask=self._mask(Gd, B, n, n + G))
        finally:
            torch.backends.mha.set_fastpath_enabled(fp)
        return self.scale * self.pred(h[:, :n])

    def rollout(self, prev, cur, ee, gf, k=5, Gd=None, R=None, H=None):
        x, xp, out = cur, prev, []
        for j in range(k):
            dx = self.step(x, ee[:, j], ee[:, j + 1] - ee[:, j], gf[:, j], x - xp if self.use_vel else None, Gd, None, R,
                           None if H is None else H[:, j])
            xp, x = x, x + dx; out.append(x)
        return torch.stack(out, 1)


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


def uses_velocity(path):
    """True if a PFS checkpoint was trained with velocity input (input width 12, or 16 with see)."""
    sd = torch.load(path, map_location="cpu")
    return sd["proj.0.weight"].shape[1] - (3 if "rest_on" in sd else 0) - (2 if "held_on" in sd else 0)         - (PFS.ZDIM if "stoch_on" in sd else 0) in (12, 16)


def load(kind, path, use_vel=False):
    sd = torch.load(path, map_location=DEV)
    extra = {"geo": True} if "geo_raw" in sd else {}                         # surface-aware attention checkpoint
    if "stoch_on" in sd:                                                      # spread-producing checkpoint (stage 2)
        extra["stoch"] = True
    elif "held_on" in sd:                                                     # held-particle checkpoint (Step 4 option 1)
        extra["held"] = True
    elif "rest_on" in sd:                                                     # rest-coordinate checkpoint (Step 4)
        extra["rest"] = True
        extra["rest_v2"] = "rest_v2_on" in sd
    elif kind == "pfs" and sd["proj.0.weight"].shape[1] == 16:                 # "see this frame" checkpoint (vel + 4)
        extra["see"] = True
    d = sd["proj.0.weight"].shape[0]
    layers = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("dyn.layers."))
    if d != 128 or layers != 3:                                                # bigger / smaller model checkpoint
        extra.update(d=d, layers=layers)
    m = {"pfs": PFS, "pf2": PF2}[kind](use_vel=use_vel, **extra).to(DEV)
    m.load_state_dict(sd); m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m


def held_features(G, held, tau=PFS.HELD_TAU):
    """G (n, n) along-cloth distances, held (2,) particle index per gripper or -1 -> (n, 2) features."""
    import numpy as np
    out = np.zeros((G.shape[0], len(held)), np.float32)
    for h, i in enumerate(held):
        if i >= 0:
            out[:, h] = np.exp(-G[i] / tau)
    return out


def held_track(gf, g, X, prev=None):
    """One step of the held-particle bookkeeping shared by training and the filter. gf (2,) grasp flags now,
    g (2, 3) gripper positions now, X (n, 3) particle positions (truth in training, member mean in the filter),
    prev (2,) last held indices -> (2,) new indices: kept while holding, chosen as the particle nearest the
    gripper when a grasp starts, -1 when not holding."""
    import numpy as np
    out = np.full(len(gf), -1) if prev is None else np.array(prev)
    for h in range(len(gf)):
        if not gf[h]:
            out[h] = -1
        elif out[h] < 0:
            out[h] = int(np.linalg.norm(X - g[h], axis=1).argmin())
    return out
