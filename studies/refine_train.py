"""Learned refiner, step 3 (3 Dec 2026): a network that corrects the filter's estimate of particles it is NOT
observing, trained on the filter's own outputs on training garments (out-of-fold motion models, simulated tracker;
studies/refine_data.py). Motivation (research_notes/DEEP_RESEARCH_REPORT.md): the remaining hidden error is the
systematic part of carried, buried cloth motion (in-plane, grows with frames hidden); smoothing, robust reporting and
local geometry were ruled out; theory (RTSNet / learned model-error correction) says a learned correction of the
analysis can remove systematic bias.

Tokens: one per tracked particle [m - c, member std, filter-visible flag, min(frames since observed, 60)/20,
last observed mean - m, m - m(previous frame)] and one per gripper [g - c, grasp flag]; c = centroid of m.
Transformer (d 128, 3 layers, 4 heads), last layer zero-initialised (starts as the identity map).
Output: displacement added to m for particles the filter does not observe this frame (observed ones unchanged).
Loss: mean EUCLIDEAN error (the score's loss, not squared) over those particles.
Validation: 10% of training episodes. Model saved to experiments/results/refiner.pt.
Prediction (written before training): reporting-only on dev VR-mid -5% to -12% (simulated and real tracker).
Pass rule: dev VR-mid with the real tracker >= 3% better (median of per-episode hidden error), paired p < 0.05,
VR start not worse.
Resumable: per-epoch checkpoint (refiner.pt.ckpt); skips if refiner.pt exists.
Usage: python -I studies/refine_train.py train | eval
"""
import glob, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np, torch
from torch import nn

DEV = "cuda" if torch.cuda.is_available() else "cpu"
RD = os.path.join(ROOT, "studies", "results", "refine")
MODEL = os.path.join(ROOT, "experiments", "results", "refiner.pt")
FIN, QMAX = 14, 225


class Refiner(nn.Module):
    def __init__(self, d=128, layers=3, heads=4):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(FIN + 2, d), nn.GELU(), nn.Linear(d, d))
        lay = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(lay, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def forward(self, tok, pad):
        return self.out(self.enc(self.proj(tok), src_key_padding_mask=pad))


def frames(path):
    """npz from refine_data -> list of per-frame dicts with tokens, target and masks (numpy)."""
    z = np.load(path, allow_pickle=True)
    ep, t = z["ep"], z["t"]; out = []
    for j in range(len(t)):
        m = z["m"][j].astype(np.float32); Q = len(m)
        prev = z["m"][j - 1].astype(np.float32) if j > 0 and ep[j - 1] == ep[j] and t[j - 1] == t[j] - 1 else m
        c = m.mean(0)
        vf = z["vf"][j].astype(bool)
        f = np.concatenate([m - c, z["s"][j], vf[:, None], np.minimum(z["since"][j], 60)[:, None] / 20.0,
                            z["last"][j] - m, m - prev], 1).astype(np.float32)
        g = np.concatenate([z["g"][j] - c, z["gf"][j][:, None]], 1).astype(np.float32)
        out.append(dict(f=f, g=g, m=m, X=z["X"][j].astype(np.float32), vf=vf, V=z["V"][j].astype(bool), ep=int(ep[j])))
    return out


def batch(fr):
    B = len(fr); L = QMAX + 2
    tok = np.zeros((B, L, FIN + 2), np.float32); pad = np.ones((B, L), bool)
    m = np.zeros((B, QMAX, 3), np.float32); X = np.zeros_like(m); upd = np.zeros((B, QMAX), bool); hid = np.zeros((B, QMAX), bool)
    for b, r in enumerate(fr):
        Q = len(r["m"])
        tok[b, :Q, :FIN] = r["f"]; tok[b, :Q, FIN] = 1
        tok[b, QMAX:, :3] = r["g"][:, :3]; tok[b, QMAX:, 3] = r["g"][:, 3]; tok[b, QMAX:, FIN + 1] = 1
        pad[b, :Q] = False; pad[b, QMAX:] = False
        m[b, :Q] = r["m"]; X[b, :Q] = r["X"]; upd[b, :Q] = ~r["vf"]; hid[b, :Q] = ~r["V"]
    T = lambda a: torch.tensor(a, device=DEV)
    return T(tok), T(pad), T(m), T(X), T(upd), T(hid)


def apply(net, fr, bs=64):
    """refined positions for each frame (numpy list)."""
    out = []
    net.eval()
    with torch.no_grad():
        for i in range(0, len(fr), bs):
            tok, pad, m, X, upd, hid = batch(fr[i:i + bs])
            r = m + net(tok, pad)[:, :QMAX] * upd[..., None]
            for b, f in enumerate(fr[i:i + bs]):
                out.append(r[b, :len(f["m"])].cpu().numpy())
    return out


def cmd_train():
    if os.path.exists(MODEL):
        print("refiner exists, skipping training", flush=True); return
    fr = []
    for p in sorted(glob.glob(os.path.join(RD, "fold*_*.npz"))):
        fr += [dict(r, ep=(os.path.basename(p), r["ep"])) for r in frames(p)]
    eps = sorted({r["ep"] for r in fr}); rng = np.random.default_rng(0)
    val_eps = set(map(tuple, np.array(eps, dtype=object)[rng.permutation(len(eps))[:len(eps) // 10]]))
    tr = [r for r in fr if r["ep"] not in val_eps]; va = [r for r in fr if r["ep"] in val_eps]
    print(f"{len(tr)} training frames, {len(va)} validation frames", flush=True)
    torch.manual_seed(0); net = Refiner().to(DEV)
    epochs, bs = 15, 32; steps = epochs * ((len(tr) + bs - 1) // bs)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.1)

    def val():
        R = apply(net, va); e0 = e1 = n = 0.0
        for r, x in zip(va, R):
            h = r["V"] == False
            e0 += np.linalg.norm(r["m"][h] - r["X"][h], axis=1).sum(); e1 += np.linalg.norm(x[h] - r["X"][h], axis=1).sum(); n += h.sum()
        return e0 / n, e1 / n
    base, best = val(); state = None; t0 = time.time(); start = 0
    ck = MODEL + ".ckpt"                                      # resumable: checkpoint after every epoch
    if os.path.exists(ck):
        c = torch.load(ck, map_location=DEV, weights_only=False)
        net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); sch.load_state_dict(c["sch"])
        start, best, state = c["epoch"] + 1, c["best"], c["state"]; rng = c["rng"]
        print(f"resumed after epoch {c['epoch']}", flush=True)
    print(f"validation hidden error: filter {base:.4f}", flush=True)
    for ep in range(start, epochs):
        net.train(); perm = rng.permutation(len(tr)); tl = []
        for i in range(0, len(tr), bs):
            tok, pad, m, X, upd, hid = batch([tr[j] for j in perm[i:i + bs]])
            err = (m + net(tok, pad)[:, :QMAX] - X).norm(dim=-1)
            loss = (err * upd).sum() / upd.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); tl.append(loss.item())
        _, v = val()
        if v < best:
            best, state = v, {k: x.clone() for k, x in net.state_dict().items()}
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), epoch=ep, best=best, state=state, rng=rng), ck + ".tmp")
        os.replace(ck + ".tmp", ck)
        print(f"  ep {ep:2d} train {np.mean(tl):.4f}  val hidden: filter {base:.4f} refined {v:.4f} ({v / base - 1:+.1%})  {time.time() - t0:.0f}s", flush=True)
    torch.save(state if state is not None else net.state_dict(), MODEL + ".tmp"); os.replace(MODEL + ".tmp", MODEL)
    json.dump(dict(val_filter=base, val_refined=best, minutes=(time.time() - t0) / 60),
              open(os.path.join(ROOT, "studies", "results", "refine_train.json"), "w"), indent=1)


def cmd_eval():
    from scipy.stats import wilcoxon
    net = Refiner().to(DEV); net.load_state_dict(torch.load(MODEL, map_location=DEV)); res = {}
    for p in sorted(glob.glob(os.path.join(RD, "dev_*.npz"))):
        fr = frames(p); R = apply(net, fr); per = {}
        for r, x in zip(fr, R):
            h = ~r["V"]
            if h.any():
                a = per.setdefault(r["ep"], [[], []])
                a[0].append(np.linalg.norm(r["m"][h] - r["X"][h], axis=1).mean()); a[1].append(np.linalg.norm(x[h] - r["X"][h], axis=1).mean())
        b = np.array([np.mean(v[0]) for v in per.values()]); n = np.array([np.mean(v[1]) for v in per.values()])
        tag = os.path.basename(p)[4:-4]
        res[tag] = dict(episodes=len(b), filter=float(np.median(b)), refined=float(np.median(n)), change=float(np.median(n) / np.median(b) - 1),
                        better_on=float(np.mean(n < b)), p=float(wilcoxon(n, b).pvalue))
        print(tag, json.dumps(res[tag]), flush=True)
    json.dump(res, open(os.path.join(ROOT, "studies", "results", "refine_eval.json"), "w"), indent=1)


if __name__ == "__main__":
    {"train": cmd_train, "eval": cmd_eval}[sys.argv[1]]()
