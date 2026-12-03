"""nd_math_subset (3 Dec 2026) -- why does estimating only the tracked subset hurt the learned forecast? (N7 mechanism;
MATHEMATICAL_ANALYSIS.md section 10)

The reference ParticleFormer was trained on windows of the WHOLE garment (experiments/vrf_pipeline.windows_vr uses
X[t] with all 225 particles). Its tokens are [x - c, ...] and [hand - c, ...] with c = mean of the particles it is
given (perception/models/particleformer.py). Running it on the tracked subset (particles visible at t0) changes the
input distribution in two separable ways:
  (i)  centroid shift: c_subset != c_full, so every token's position feature is offset by c_full - c_subset;
  (ii) missing context: the folded-under / back-panel particles are absent from attention.
Descriptive part (ground truth, dev 70): Q/225, |c_subset - c_full| over the episode, and for hidden tracked particles
the share of their 3-D neighbours (within 1.5 spacings) that are NOT in the state.
Mechanism test (same semi-closed-loop rollout as nd_revealed.py; perfect observations of visible tracked particles):
  A0   subset state, model centroid = subset mean (today)
  A0c  subset state, model centroid replaced by the TRUE full-garment centroid at t-1 (oracle; isolates (i))
  A    full state (all 225), never-seen particles start at TRUE t0 positions (as N7)
Error on hidden tracked particles (mean, spacings). If A0c ~ A, the loss is the centroid convention (cheap to fix);
if A0c ~ A0, it is missing context (needs the full-garment state).
PREDICTION (written before the run): A0c recovers less than half of the A0 -> A gap (context dominates).
Usage: .venv/Scripts/python.exe -I studies/nd_math_subset.py [episodes]     (~2-4 min GPU; writes no files)
"""
import os, sys
from dataclasses import replace
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
import torch
from scipy.stats import wilcoxon, spearmanr
from perception.data import vr
from perception.models import particleformer
from perception.filters.transitions import PFTransition
from nd_shrink import MODEL

DEV = particleformer.DEV


@torch.no_grad()
def step_with_centroid(m, ens, ensp, ep, t, c_np):
    """Plain velocity-model path of PFS.step, but with an externally given centroid c (Ne, 1, 3)."""
    n_e = len(ens)
    x = torch.tensor(ens, dtype=torch.float32, device=DEV)
    ee = torch.tensor(ep.g[t - 1], dtype=torch.float32, device=DEV)[None].expand(n_e, -1, -1)
    u = torch.tensor(ep.g[t] - ep.g[t - 1], dtype=torch.float32, device=DEV)[None].expand(n_e, -1, -1)
    gf = torch.tensor((ep.gf[t - 1] & ep.gf[t]).astype(np.float32), device=DEV)[None].expand(n_e, -1)
    v = torch.tensor(ens - ensp, dtype=torch.float32, device=DEV)
    c = torch.tensor(c_np, dtype=torch.float32, device=DEV)
    B, G, n = x.shape[0], ee.shape[1], x.shape[1]
    mo = torch.zeros(B, n, 2, device=DEV); mo[..., 0] = 1
    me = torch.zeros(B, G, 2, device=DEV); me[..., 1] = 1
    fo = [x - c, mo, torch.zeros_like(x), torch.zeros(B, n, 1, device=DEV), v]
    fe = [ee - c, me, u * gf[..., None], gf[..., None], torch.zeros_like(u)]
    tok = torch.cat([torch.cat(fo, -1), torch.cat(fe, -1)], 1)
    dx = m.scale * m.pred(m.dyn(m.proj(tok))[:, :n])
    return ens + dx.double().cpu().numpy()


def roll(fn, ep, reset):
    X = ep.X; t0 = ep.t0
    est = X[t0].copy(); estp = X[max(t0 - 1, 0)].copy(); E = {}
    for t in range(t0 + 1, ep.L):
        pred = fn(est[None], estp[None], ep, t)[0]
        m = reset(t); pred[m] = X[t][m]
        estp, est = est, pred
        E[t] = np.linalg.norm(est - X[t], axis=1)
    return E


def main(n):
    d = vr.load("dev")
    model = particleformer.load("pfs", MODEL, use_vel=particleformer.uses_velocity(MODEL)); model.eval()
    assert not (model.geo or model.see or model.rest or model.held)
    trans = PFTransition(model, "pfs")
    # sanity: the re-implemented step with c = subset mean must equal the library step
    for prot in ("mid", "start"):
        rows = []; acc = {"A0": [], "A0c": [], "A": []}
        for e in range(min(n, len(d["X"]))):
            ep = vr.build(d, e, prot, np.random.default_rng(e))
            if ep is None:
                continue
            nodes = np.asarray(ep.meta["nodes"]); L = ep.L
            Xall = d["X"][e][:L].astype(np.float64); Vall = d["vis"][e][:L].astype(bool)
            full = replace(ep, X=Xall, V=Vall, Z=Xall)
            trk = np.zeros(225, bool); trk[nodes] = True
            if e == 0 and prot == "mid":
                a = trans(ep.X[ep.t0 + 1][None], ep.X[ep.t0][None], ep, ep.t0 + 2)
                b = step_with_centroid(model, ep.X[ep.t0 + 1][None], ep.X[ep.t0][None], ep, ep.t0 + 2,
                                       ep.X[ep.t0 + 1].mean(0)[None, None])
                print(f"sanity: max |library - reimplemented| = {np.abs(a - b).max():.2e}")
            E0 = roll(trans, ep, lambda t: ep.V[t])
            Ec = roll(lambda en, enp, ep_, t: step_with_centroid(model, en, enp, ep_, t, Xall[t - 1].mean(0)[None, None]),
                      ep, lambda t: ep.V[t])
            EA = roll(trans, full, lambda t: Vall[t] & trk)
            e0, ec, ea = [], [], []
            for t in E0:
                hn = ~ep.V[t]; h = ~Vall[t] & trk
                e0 += E0[t][hn].tolist(); ec += Ec[t][hn].tolist(); ea += EA[t][h].tolist()
            # descriptive quantities
            off = np.linalg.norm(Xall[ep.t0:, nodes].mean(1) - Xall[ep.t0:].mean(1), axis=1).mean()
            miss = []
            for t in range(ep.t0 + 1, L, 3):
                hid = nodes[~Vall[t, nodes]]
                if len(hid):
                    D = np.linalg.norm(Xall[t, hid][:, None] - Xall[t][None], axis=-1)
                    nb = (D < 1.5) & (D > 0)
                    tot = nb.sum(1); un = (nb & ~trk[None]).sum(1)
                    ok = tot > 0
                    if ok.any():
                        miss.append((un[ok] / tot[ok]).mean())
            if e0:
                acc["A0"] += e0; acc["A0c"] += ec; acc["A"] += ea
                rows.append((len(nodes) / 225, off, np.mean(miss) if miss else np.nan, np.mean(e0), np.mean(ec), np.mean(ea)))
        R = np.array(rows)
        m0, mc, ma = (np.mean(acc[k]) for k in ("A0", "A0c", "A"))
        print(f"VR {prot}: episodes {len(R)} | Q/225 median {np.median(R[:,0]):.2f} | centroid offset |c_sub - c_full| median "
              f"{np.median(R[:,1]):.2f} spacings (p90 {np.percentile(R[:,1],90):.2f}) | hidden tracked: share of 3-D neighbours "
              f"(<1.5) not in state, median {np.nanmedian(R[:,2]):.2f}")
        print(f"   mean error on hidden tracked: A0 {m0:.3f} | A0c (oracle full centroid) {mc:.3f} ({100*(mc/m0-1):+.1f}%) | "
              f"A full state {ma:.3f} ({100*(ma/m0-1):+.1f}%); share of the A0->A gap closed by A0c: {(m0-mc)/(m0-ma):.2f}")
        gain = R[:, 5] / R[:, 3] - 1
        print(f"   per-episode gain A vs A0: median {100*np.median(gain):+.1f}%, better on {np.mean(gain<0):.2f}, Wilcoxon p "
              f"{wilcoxon(R[:,3], R[:,5]).pvalue:.2g}; A0c vs A0 better on {np.mean(R[:,4]<R[:,3]):.2f}")
        for k, name in ((0, "Q/225"), (1, "centroid offset"), (2, "missing-neighbour share")):
            ok = np.isfinite(R[:, k])
            r, p = spearmanr(R[ok, k], gain[ok])
            print(f"   Spearman(gain, {name}) = {r:+.2f} (p {p:.2g})")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10_000)
