"""Batched GPU depth rendering of particle cloth (Phase 4, honest perception).

Every ensemble member is a full cloth (all template particles). render() turns many members into
depth images in one pass: triangles are sampled at fixed barycentric points, projected with the
shared top-down camera (perception.camera) and reduced per pixel with a scatter-min.

Triangles: the simulator grid has known triangles (sim._tris). VR particles were sampled from the
garment mesh without connectivity, so triangles are rebuilt as 3-cliques of SURFACE neighbours
(geodesic distance <= near): front and back layers of a shirt are never joined.
"""
import numpy as np
import torch

from . import camera

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG, FOCAL = camera.IMG, camera.FOCAL


def surface_triangles(geo, near=3.2):
    """3-cliques of the graph 'geodesic distance <= near' (geo: (N, N) surface distances)."""
    A = (geo <= near) & np.isfinite(geo)
    np.fill_diagonal(A, False)
    tris = []
    for i in range(len(A)):
        nb = np.flatnonzero(A[i]); nb = nb[nb > i]
        for a in range(len(nb)):
            j = nb[a]
            ks = nb[a + 1:][A[j, nb[a + 1:]]]
            tris.extend((i, j, k) for k in ks)
    return np.asarray(tris, dtype=np.int64).reshape(-1, 3)


class Renderer:
    """render(P) for P (B, N, 3) -> depth (B, IMG*IMG), inf where no cloth."""

    def __init__(self, tris, samples=10, dtype=torch.float32):
        u = np.linspace(0, 1, samples); uu, vv = np.meshgrid(u, u); m = (uu + vv) <= 1 + 1e-9
        W = np.stack([1 - uu[m] - vv[m], uu[m], vv[m]], -1)                    # (S, 3) barycentric weights
        self.W = torch.as_tensor(W, dtype=dtype, device=DEV)
        self.tris = torch.as_tensor(np.asarray(tris), device=DEV)
        self.dtype = dtype

    def samples(self, P):
        T = P[:, self.tris]                                                     # (B, F, 3, 3)
        return torch.einsum("sk,bfkd->bfsd", self.W, T).reshape(P.shape[0], -1, 3)

    def render(self, P):
        P = torch.as_tensor(P, dtype=self.dtype, device=DEV)
        if P.dim() == 2:
            P = P[None]
        B = P.shape[0]
        S = self.samples(P)
        z = S[..., 2]
        px = torch.floor(FOCAL * S[..., :2] / z.clamp(min=1e-3)[..., None] + IMG / 2).long()
        ok = (px >= 0).all(-1) & (px < IMG).all(-1) & (z > 1e-3)
        lin = px[..., 1] * IMG + px[..., 0] + torch.arange(B, device=DEV)[:, None] * IMG * IMG
        D = torch.full((B * IMG * IMG,), float("inf"), dtype=self.dtype, device=DEV)
        D.scatter_reduce_(0, lin[ok], z[ok], reduce="amin")
        return D.view(B, IMG * IMG)

    @staticmethod
    def lookup(D, P):
        """Depth image value at each particle's pixel: D (B, IMG*IMG), P (B, N, 3) -> (B, N), inf outside."""
        P = torch.as_tensor(P, dtype=D.dtype, device=D.device)
        px = torch.floor(FOCAL * P[..., :2] / P[..., 2:3].clamp(min=1e-3) + IMG / 2).long()
        inside = (px >= 0).all(-1) & (px < IMG).all(-1)
        lin = (px[..., 1] * IMG + px[..., 0]).clamp(0, IMG * IMG - 1)
        out = torch.gather(D, 1, lin)
        return torch.where(inside, out, torch.full_like(out, float("inf")))

    def visible(self, P, eps=0.15):
        """Particles on the top surface of their own rendering: depth within eps of the image."""
        P = torch.as_tensor(P, dtype=self.dtype, device=DEV)
        if P.dim() == 2:
            P = P[None]
        D = self.render(P)
        return P[..., 2] <= self.lookup(D, P) + eps
