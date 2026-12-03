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
            if getattr(self.m, "see", False):                                # "see this frame" model
                ob = None
                zs = getattr(self, "obs_now", None)                            # (Q, 3), NaN = not observed this frame
                if zs is not None:
                    seen = np.isfinite(zs[:, 0])
                    d = np.where(seen[:, None], np.nan_to_num(zs)[None] - ens, 0.0)   # (Ne, Q, 3)
                    ob = torch.tensor(np.concatenate([np.broadcast_to(seen[None, :, None], (n, len(seen), 1)), d], -1),
                                      dtype=torch.float32, device=DEV)
                dx = self.m.step(x, ee, u, f, v, None, ob)
            elif getattr(self.m, "held", False):                                # held-particle input (Step 4 option 1)
                from ..models.particleformer import held_features, held_track
                if getattr(self, "_held_ep", None) is not ep:
                    T = ep.meta["template"]; G = T.surface_distance(np.asarray(ep.meta["nodes"]))
                    self._G = np.where(np.isfinite(G), G, np.nanmax(np.where(np.isfinite(G), G, np.nan)))
                    self._held, self._held_ep = None, ep
                ref = ep.X[t] if getattr(self, "held_oracle", False) else ens.mean(0)   # oracle: diagnostic only
                self._held = held_track(np.asarray(ep.gf[t]), np.asarray(ep.g[t]), ref, self._held)
                H = torch.tensor(held_features(self._G, self._held), device=DEV)[None]
                dx = self.m.step(x, ee, u, f, v, None, None, None, H)
            elif getattr(self.m, "rest", False):                                # flat-garment coordinates (Step 4)
                if getattr(self, "_rest_ep", None) is not ep:
                    T = ep.meta["template"]; nodes = np.asarray(ep.meta["nodes"])
                    self._R = torch.tensor(T.rest[nodes] - T.rest.mean(0), dtype=torch.float32, device=DEV)[None]
                    self._rest_ep = ep
                dx = self.m.step(x, ee, u, f, v, None, None, self._R)
            elif getattr(self.m, "geo", False):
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


class MixTransition:
    """Multi-model ensemble (Phase 5d): member i is moved by model i % M, so the models' different systematic
    errors spread across the ensemble instead of all members drifting the same way."""

    def __init__(self, trans):
        self.trans = trans

    def __call__(self, ens, ensp, ep, t):
        out = np.empty_like(ens)
        M = len(self.trans)
        for j, tr in enumerate(self.trans):
            idx = np.arange(j, len(ens), M)
            out[idx] = tr(ens[idx], ensp[idx], ep, t)
        return out


class DampedTransition:
    def __init__(self, damp=0.8):
        self.damp = damp

    def __call__(self, ens, ensp, ep, t):
        return ens + self.damp * (ens - ensp)
