"""Depth-only garment-coordinate CORRECTION network: go/no-go check (16 Dec 2026).

Design (research: scratchpad research/garment_coord_net_design.md; MEDOR, GarmentNets, DensePose, EPFL UV mapper):
  input  (8, 256, 256): depth (cloth-median-centred), cloth mask, prior u, prior v, prior panel one-hot (2),
         prior valid, prior depth minus depth. The prior is the filter's whole-garment estimate rendered as garment
         coordinates (studies/gcoord_data.py). NO colour (our print encodes garment position).
  net    ResNet-18 encoder (random init, 8-channel stem) + U-Net decoder.
  output panel logits (2) + per panel 64-bin logits for u and v + per panel in-bin offsets (u, v).
  loss   cross-entropy on panel; cross-entropy on the true panel's u and v bins with Gaussian-smoothed targets
         (sigma 1 bin); 0.5 x smooth-L1 on the offsets. Cloth pixels only.
  train  the 69 official_train videos with base-filter estimates; the prior is corrupted on the fly (smooth layout
         warps, panel-flip blobs, blanked blobs, depth noise) because train-set priors are better than val ones.

GO/NO-GO (pre-set, before any training): on official_val20 (14 videos), at the pixels where rule A starts late
trackers (studies/results/step2_wgfpA, birth frame and query pixel), compare the garment-coordinate error (layout
distance in particle spacings, against the TRUE label at that pixel) of
   A    rule A's label (the particle's own coordinates: what the system uses today)
   NET  the network's prediction at that pixel.
GO only if median(NET) <= 0.7 x median(A) AND NET's panel accuracy >= A's.

Usage: python -I studies/gcoord_net.py train [epochs]      python -I studies/gcoord_net.py eval
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
DATA = os.path.join(ROOT, "studies", "results", "gcoord")
CKPT = os.path.join(ROOT, "experiments", "results", "gcoord_net.pt")
RES = os.path.join(ROOT, "studies", "results", "gcoord_gonogo.json")
NB, S = 64, 256


def make_net():
    import torch, torch.nn as nn, torchvision
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            r = torchvision.models.resnet18(weights=None)
            r.conv1 = nn.Conv2d(8, 64, 7, 2, 3, bias=False)
            self.l0 = nn.Sequential(r.conv1, r.bn1, r.relu)                  # 1/2, 64
            self.l1 = nn.Sequential(r.maxpool, r.layer1)                      # 1/4, 64
            self.l2, self.l3, self.l4 = r.layer2, r.layer3, r.layer4          # 1/8 128, 1/16 256, 1/32 512
            def up(ci, cs, co):
                return nn.ModuleDict(dict(c=nn.Sequential(nn.Conv2d(ci + cs, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(),
                                                          nn.Conv2d(co, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU())))
            self.u3, self.u2, self.u1, self.u0 = up(512, 256, 256), up(256, 128, 128), up(128, 64, 96), up(96, 64, 64)
            self.uf = nn.Sequential(nn.Conv2d(64 + 8, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU())
            self.head = nn.Conv2d(64, 2 + 4 * NB + 4, 1)

        def forward(self, x):
            import torch.nn.functional as Fn
            e0 = self.l0(x); e1 = self.l1(e0); e2 = self.l2(e1); e3 = self.l3(e2); e4 = self.l4(e3)
            def U(m, a, b):
                a = Fn.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False)
                return m["c"](torch.cat([a, b], 1))
            d = U(self.u3, e4, e3); d = U(self.u2, d, e2); d = U(self.u1, d, e1); d = U(self.u0, d, e0)
            d = Fn.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
            return self.head(self.uf(torch.cat([d, x], 1)))
    import torch
    return Net()


def features(depth, prior, pdepth, cloth):
    """Numpy (B,S,S) / (B,S,S,3) -> (B, 8, S, S) float32 network input."""
    B = len(depth); x = np.zeros((B, 8, S, S), np.float32)
    for b in range(B):
        d = depth[b].astype(np.float32); m = cloth[b]
        med = np.median(d[m]) if m.any() else 30.0
        x[b, 0] = np.where(np.isfinite(d), np.clip(d - med, -5, 5) / 2.0, 0.0)
        x[b, 1] = m
        p = prior[b].astype(np.float32); pv = np.isfinite(p[..., 0])
        x[b, 2] = np.where(pv, p[..., 0], 0); x[b, 3] = np.where(pv, p[..., 1], 0)
        x[b, 4] = pv & (np.nan_to_num(p[..., 2]) < 0.5); x[b, 5] = pv & (np.nan_to_num(p[..., 2]) >= 0.5); x[b, 6] = pv
        pd = pdepth[b].astype(np.float32)
        ok = pv & np.isfinite(pd) & np.isfinite(d)
        x[b, 7] = np.where(ok, np.clip(pd - d, -3, 3) / 3.0, 0.0)
    return x


_BANK = {}


def _field(kind, rng):
    """Random smooth field from a pre-computed bank (rolled / transposed), unit std. kind: warp (sigma 24) | blob (12)."""
    if kind not in _BANK:
        from scipy.ndimage import gaussian_filter
        r = np.random.default_rng(123); sig = 24 if kind == "warp" else 12
        B = np.stack([gaussian_filter(r.standard_normal((S, S)), sig, mode="wrap") for _ in range(48)])
        _BANK[kind] = (B / B.std(axis=(1, 2), keepdims=True)).astype(np.float32)
    f = _BANK[kind][rng.integers(len(_BANK[kind]))]
    f = np.roll(f, (int(rng.integers(S)), int(rng.integers(S))), (0, 1))
    return f.T if rng.random() < 0.5 else f


def corrupt(prior, pdepth, rng, span):
    """On-the-fly prior corruption (train only): smooth layout warp ~N(0, 0.5 sp), panel-flip and blank blobs."""
    p = prior.astype(np.float32).copy(); pd = pdepth.astype(np.float32).copy()
    amp = rng.uniform(0.0, 0.8) / span                                   # up to 0.8 spacings, in layout units
    for c in (0, 1):
        p[..., c] += amp * _field("warp", rng)
    def blob(frac):
        f = _field("blob", rng)
        return f > np.quantile(f, 1 - frac)
    if rng.random() < 0.5:
        fl = blob(rng.uniform(0.02, 0.10)); p[..., 2] = np.where(fl, 1 - p[..., 2], p[..., 2])
    if rng.random() < 0.5:
        bl = blob(rng.uniform(0.05, 0.30)); p[bl] = np.nan; pd[bl] = np.inf
    return p, pd


def targets(gc):
    """(B,S,S,3) true labels -> panel (B,S,S) int, ubin, vbin, uoff, voff, valid mask."""
    g = gc.astype(np.float32); valid = np.isfinite(g[..., 0])
    u = np.clip(np.nan_to_num(g[..., 0]), 0, 0.9999); v = np.clip(np.nan_to_num(g[..., 1]), 0, 0.9999)
    pan = np.nan_to_num(g[..., 2]).astype(np.int64)
    ub = (u * NB).astype(np.int64); vb = (v * NB).astype(np.int64)
    return pan, ub, vb, u * NB - ub - 0.5, v * NB - vb - 0.5, valid


def loss_fn(out, pan, ub, vb, uo, vo, valid):
    import torch, torch.nn.functional as Fn
    m = valid.float(); n = m.sum().clamp(min=1)
    lp = (Fn.cross_entropy(out[:, :2], pan, reduction="none") * m).sum() / n
    def binloss(logits_all, b):
        lg = torch.where(pan[:, None] == 0, logits_all[:, :NB], logits_all[:, NB:])   # (B, NB, S, S) true panel
        ar = torch.arange(NB, device=lg.device)[None, :, None, None].float()
        tgt = torch.exp(-0.5 * (ar - b[:, None].float()) ** 2); tgt = tgt / tgt.sum(1, keepdim=True)
        return (-(tgt * Fn.log_softmax(lg.float(), 1)).sum(1) * m).sum() / n
    lu = binloss(out[:, 2:2 + 2 * NB], ub); lv = binloss(out[:, 2 + 2 * NB:2 + 4 * NB], vb)
    off = out[:, 2 + 4 * NB:]
    ou = torch.where(pan == 0, off[:, 0], off[:, 2]); ov = torch.where(pan == 0, off[:, 1], off[:, 3])
    lo = ((Fn.smooth_l1_loss(ou.float(), uo, reduction="none") + Fn.smooth_l1_loss(ov.float(), vo, reduction="none")) * m).sum() / n
    return lp + lu + lv + 0.5 * lo


def decode(out):
    """Network output (B, C, S, S) torch -> numpy (B, S, S, 3) predicted (u, v, panel) and panel prob."""
    import torch
    pp = torch.softmax(out[:, :2].float(), 1); pan = pp.argmax(1)
    def axis(lg_all, offc):
        lg = torch.where(pan[:, None] == 0, lg_all[:, :NB], lg_all[:, NB:])
        b = lg.argmax(1).float()
        o = torch.where(pan == 0, out[:, 2 + 4 * NB + offc], out[:, 2 + 4 * NB + 2 + offc]).float().clamp(-0.5, 0.5)
        return (b + 0.5 + o) / NB
    u = axis(out[:, 2:2 + 2 * NB], 0); v = axis(out[:, 2 + 2 * NB:2 + 4 * NB], 1)
    pred = torch.stack([u, v, pan.float()], -1).cpu().numpy()
    return pred, pp.max(1).values.cpu().numpy()


def cmd_train(epochs=12, bs=8, seed=0):
    import torch
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    dev = "cuda"
    net = make_net().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    files = sorted(os.path.join(DATA, "official_train", f) for f in os.listdir(os.path.join(DATA, "official_train")))
    nfr = sum(len(np.load(f)["k"]) for f in files)
    steps = int(epochs) * (nfr // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    print(f"train: {len(files)} videos, {nfr} frames, {epochs} epochs, {steps} steps", flush=True)
    st = 0; t1 = time.time()
    for ep in range(int(epochs)):
        tot = 0; nb = 0
        for fi in rng.permutation(len(files)):
            z = np.load(files[fi]); d = {k: z[k] for k in ("k", "gc", "prior", "pdepth", "depth")}; span = float(z["span"])
            idx = rng.permutation(len(d["k"]))
            for b0 in range(0, len(idx) - bs + 1, bs):
                j = np.sort(idx[b0:b0 + bs])
                gc = d["gc"][j]; cloth = np.isfinite(gc[..., 0].astype(np.float32))
                pr, pdp = zip(*[corrupt(d["prior"][i], d["pdepth"][i], rng, span) for i in j])
                dep = d["depth"][j].astype(np.float32) + rng.normal(0, 0.03, (len(j), S, S)).astype(np.float32)
                x = torch.from_numpy(features(dep, np.stack(pr), np.stack(pdp), cloth)).to(dev)
                tg = [torch.from_numpy(a).to(dev) for a in targets(gc)]
                with torch.autocast("cuda", dtype=torch.float16):
                    out = net(x)
                loss = loss_fn(out, *tg)
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                if st < steps - 1:
                    sch.step()
                st += 1; tot += loss.item(); nb += 1
            del d
        torch.save(net.state_dict(), CKPT)
        print(f"  epoch {ep+1}/{epochs}: loss {tot/max(nb,1):.3f} ({(time.time()-t1)/60:.1f} min)", flush=True)


def cmd_eval():
    import torch, gcoord_render as G, step2_render as R
    net = make_net().cuda(); net.load_state_dict(torch.load(CKPT)); net.eval()
    vd = os.path.join(DATA, "official_val20"); A, N, PA, PN, PP = [], [], [], [], []; allp, alln = [], []
    for f in sorted(os.listdir(vd)):
        name = f[:-4]; d = np.load(os.path.join(vd, f)); span = float(d["span"]); ks = list(d["k"])
        Vc, F, grip, pidx, s = R.load_mesh(name); pg, _ = G.particle_gc(Vc, F, pidx)
        tr = np.load(os.path.join(ROOT, "studies", "results", "step2_wgfpA", f"tapnextpp__{name}__pattern__start.npz"))
        kb, xy = tr["birth"], tr["xy"]
        preds = {}
        with torch.no_grad():
            for b0 in range(0, len(ks), 8):
                sl = slice(b0, b0 + 8); gc = d["gc"][sl]; cloth = np.isfinite(gc[..., 0].astype(np.float32))
                x = torch.from_numpy(features(d["depth"][sl].astype(np.float32), d["prior"][sl], d["pdepth"][sl], cloth)).cuda()
                with torch.autocast("cuda", dtype=torch.float16):
                    out = net(x)
                pr, _ = decode(out)
                for j, k in enumerate(ks[sl]):
                    preds[k] = pr[j]
                # all-cloth comparison (prior vs net) on these frames
                g = gc.astype(np.float32); p = d["prior"][sl].astype(np.float32)
                both = cloth & np.isfinite(p[..., 0])
                allp += list(np.linalg.norm(g[..., :2][both] - p[..., :2][both], axis=-1) * span)
                alln += list(np.linalg.norm(g[..., :2][both] - pr[..., :2][both], axis=-1) * span)
        for i in np.flatnonzero(kb > 0):
            k = int(kb[i])
            if k not in preds:
                continue
            u = np.round(xy[k, i] / 2.0).astype(int)                     # tracking pixels are 512-res
            if not ((u >= 0).all() and (u < S).all()):
                continue
            j = ks.index(k); tru = d["gc"][j, u[1], u[0]].astype(np.float32)
            if not np.isfinite(tru).all():
                continue
            net_lab = preds[k][u[1], u[0]]
            A.append(np.linalg.norm(pg[i, :2] - tru[:2]) * span); PA.append(pg[i, 2] == tru[2])
            N.append(np.linalg.norm(net_lab[:2] - tru[:2]) * span); PN.append(net_lab[2] == tru[2])
            pri = d["prior"][j, u[1], u[0]].astype(np.float32)
            PP.append(np.linalg.norm(pri[:2] - tru[:2]) * span if np.isfinite(pri).all() else np.nan)
    A, N, PP = np.array(A), np.array(N), np.array(PP)
    res = dict(n_births=len(A), A=dict(median=float(np.median(A)), mean=float(A.mean()), panel=float(np.mean(PA))),
               NET=dict(median=float(np.median(N)), mean=float(N.mean()), panel=float(np.mean(PN))),
               PRIOR_AT_PIXEL=dict(median=float(np.nanmedian(PP))),
               all_cloth=dict(prior_median=float(np.median(allp)), net_median=float(np.median(alln))))
    res["GO"] = bool(res["NET"]["median"] <= 0.7 * res["A"]["median"] and res["NET"]["panel"] >= res["A"]["panel"])
    json.dump(res, open(RES, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"train": cmd_train, "eval": cmd_eval}[sys.argv[1]](*sys.argv[2:])
