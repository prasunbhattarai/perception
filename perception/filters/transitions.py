"""Ensemble transition plug-ins.

Called as trans(ens, ensp, ep, t) and returning the next positions (Ne, Q, 3) for the step
t-1 -> t. ens and ensp are the current and previous member positions.
"""
import numpy as np
import torch
from ..models.particleformer import DEV


class PFTransition:
    """ParticleFormer.

    PFS: grippers with grasp flags.
    PF2: held corners, optional velocity input.
    """

    def __init__(self, model, kind):
        self.m, self.kind = model, kind

    @torch.no_grad()
    def __call__(self, ens, ensp, ep, t):
        n = len(ens)
        x = torch.tensor(ens, dtype=torch.float32, device=DEV)
        g0, g1 = ep.g[t - 1], ep.g[t]
        ee = torch.tensor(g0, dtype=torch.float32, device=DEV)[None].expand(n, -1, -1)
        u = torch.tensor(g1 - g0, dtype=torch.float32, device=DEV)[None].expand(n, -1, -1)
        if self.kind == "pfs":
            f = torch.tensor((ep.gf[t - 1] & ep.gf[t]).astype(np.float32), device=DEV)[None].expand(n, -1)
            v = torch.tensor(ens - ensp, dtype=torch.float32, device=DEV) if self.m.use_vel else None
            if getattr(self.m, "geo", False):
                if getattr(self, "_geo_ep", None) is not ep:                   # along-cloth distances of the tracked particles
                    T = ep.meta["template"]
                    self._geo = torch.tensor(T.surface_distance(np.asarray(ep.meta["nodes"])), dtype=torch.float32, device=DEV)[None]
                    self._geo_ep = ep
                dx = self.m.step(x, ee, u, f, v, self._geo)
            else:
                dx = self.m.step(x, ee, u, f, v)
        else:
            v = torch.tensor(ens - ensp, dtype=torch.float32, device=DEV) if self.m.use_vel else None
            dx = self.m.step(x, ee, u, v)
        return ens + dx.double().cpu().numpy()


class DampedTransition:
    def __init__(self, damp=0.8):
        self.damp = damp

    def __call__(self, ens, ensp, ep, t):
        return ens + self.damp * (ens - ensp)
