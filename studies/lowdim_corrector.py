"""Rank 2 of reports/Motion model decision 2026-12-09.md: a LEARNED LOW-DIMENSIONAL CORRECTOR (9 Dec 2026).

Why: the hidden error of the filter is smooth along the cloth. Its projection on the 6 smoothest cloth modes (18 numbers
per frame) carries ~79% of the perfect-motion ceiling (studies/ceiling_parts.py, LAP6). It is NOT inferable from the
visible cloth by a smooth fit (LAP6V: +24% / +38% worse). Can a network predict it from what the filter knows (its
estimate, the observations, when each point was last seen, the grippers, the template)?

Base system: learned motion, NO hidden-state model, TAPNext++ + sceptical (the same base as the LAP oracles).
Steps:
  log    run the base filter and log, every 2nd frame with hidden particles: ensemble mean, used observations (claims
         after the gate), frames since last used, grippers, truth. Splits: train_a1_subset (300 garments with real
         TAPNext++ replays; the motion model has seen these garments, so their filter states are somewhat optimistic)
         and dev (70; unseen by every model). Per-episode files in studies/results/ldc_logs/ (git-ignored).
  train  network = the v2 transformer layout; input per particle: template (centred), filter mean, observation + flag,
         last-used position, age, filter-hidden flag (all relative to the centroid of what is observed now); hands.
         Output: a per-particle field f. Correction = the K-mode ridge fit of f on the hidden particles (graph prior
         weight lambda_k + 0.05), so it is LOW-DIMENSIONAL by construction. Loss = squared error of that correction
         vs the true hidden error e = truth - mean. 10% of the training garments held out for early stopping.
  check  dev 70, open loop (the GO-CHECK OF THE FIX, written before running):
         S  = the true smooth part of the hidden error (ridge K-mode fit of e on the hidden particles)
         S^ = the predicted correction
         R2 = 1 - sum ||S^ - S||^2 / sum ||S||^2 over hidden particle-frames.   GO if R2 >= 0.30 on BOTH protocols.
         Also reported: share of hidden squared error removed by S^ (and by the oracle S), and median per-point error
         change if S^ were applied once.
If GO: in-filter test on dev (stacked rule of the decision doc), then one test opening. If not: stop.
Usage: python -I studies/lowdim_corrector.py log | train | check | all
"""
import glob, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_model as H

LOGDIR = os.path.join(H.ROOT, "studies", "results", "ldc_logs")
RES = os.path.join(H.ROOT, "studies", "results", "lowdim_corrector.json")
MODEL = os.path.join(H.ROOT, "experiments", "results", "ldc_K6.pt")
TAG = "TAPNext++ + sceptical"; K = 6; EVERY = 2; F_IN = 15


# ------------------------------------------------------------------ modes (as studies/ceiling_parts.py)
def lap_modes(X0, K=K):
    from scipy.spatial import cKDTree
    Q = len(X0); _, nb = cKDTree(X0).query(X0, 7); W = np.zeros((Q, Q))
    for i in range(Q):
        W[i, nb[i, 1:]] = 1.0
    W = np.maximum(W, W.T); w, U = np.linalg.eigh(np.diag(W.sum(1)) - W)
    return U[:, :K], w[:K]


def ridge_fit(Bh, Y, lam):
    """K-mode coefficients of field Y (h, 3) on rows Bh (h, K) with the graph prior; returns the fitted field Bh c."""
    c = np.linalg.solve(Bh.T @ Bh + np.diag(lam + 0.05), Bh.T @ Y)
    return Bh @ c


# ------------------------------------------------------------------ log
def log_split(split, ds):
    from perception.data import vr
    os.makedirs(LOGDIR, exist_ok=True)
    d = vr.load(split); n = len(d["X"])
    todo = [e for e in range(n) if not os.path.exists(os.path.join(LOGDIR, f"{split}_{ds}_{e:04d}.npz"))]
    if not todo:
        return
    orig = vr.build

    def build(dd, e, protocol, rng):
        ep = orig(dd, e, protocol, rng)
        if ep is None:
            return None
        nodes = np.asarray(ep.meta["nodes"]); Xf = dd["X"][e].astype(np.float64)
        st = dict(Z=None, lab=None, last=ep.Z[ep.t0].copy(), tl=np.full(len(nodes), float(ep.t0)), rows=[])

        def veto(t, ens, vis, Zt, lab_prev):                  # pre-update: stash this frame's used claims
            st["Z"] = Zt.copy(); st["lab"] = vis & np.isfinite(Zt[:, 0]); return None

        def post(t, ens, vis):                                 # post-update: log the state, then update last-used
            lab = st["lab"] if st["lab"] is not None else np.zeros(len(nodes), bool)
            if t % EVERY == 0 and (~vis).any():
                st["rows"].append(dict(t=t, mean=ens.mean(0).astype(np.float32), lab=lab.copy(),
                                       Z=np.where(lab[:, None], st["Z"], np.nan).astype(np.float32),
                                       last=st["last"].astype(np.float32), age=(t - st["tl"]).astype(np.float32),
                                       fhid=(~vis).copy(), truth=Xf[t][nodes].astype(np.float32),
                                       g=np.asarray(ep.g[t], np.float32), gf=np.asarray(ep.gf[t], bool)))
            st["last"] = np.where(lab[:, None], st["Z"], st["last"]); st["tl"] = np.where(lab, t, st["tl"])
            if t == ep.L - 1:
                save()                                         # episode finished: write its file (resumable)
            return ens

        def save():
            if os.path.exists(os.path.join(LOGDIR, f"{split}_{ds}_{e:04d}.npz")):
                return
            R = st["rows"]
            if R:
                np.savez_compressed(os.path.join(LOGDIR, f"{split}_{ds}_{e:04d}.npz"), X0=Xf[0][nodes].astype(np.float32),
                                    **{k: np.stack([r[k] for r in R]) for k in R[0]})
            else:
                np.savez_compressed(os.path.join(LOGDIR, f"{split}_{ds}_{e:04d}.npz"), X0=Xf[0][nodes].astype(np.float32), t=np.zeros(0))
        ep.meta["veto"] = veto; ep.meta["noncross"] = post; ep.meta["_ldc_save"] = save; ST[e] = save
        return ep
    ST = {}
    vr.build = build
    H.GATE_MIN_OBS, H.GATE_GAP = 0, np.inf
    try:
        rows, wl = H.tracker_run(None, 0.0, ds, TAG, split, episodes=todo, name_extra=f"_ldc_log_{split}")
    finally:
        vr.build = orig
    for e in todo:
        if e in ST:
            ST[e]()
    print(f"logged {split} {ds}: {len(todo)} episodes (median hidden {np.median([r['err_hidden'] for r in rows]):.3f})", flush=True)


def cmd_log():
    for split in ("dev", "train_a1_subset"):
        for ds in ("vr_mid", "vr_start"):
            log_split(split, ds)


# ------------------------------------------------------------------ dataset
def load_frames(split):
    out = []
    for f in sorted(glob.glob(os.path.join(LOGDIR, f"{split}_*.npz"))):
        z = dict(np.load(f))
        if len(z["t"]) == 0:
            continue
        B, lam = lap_modes(z["X0"].astype(np.float64))
        out.append((os.path.basename(f), z, B, lam))
    return out


def frame_inputs(z, i):
    lab = z["lab"][i]; mean = z["mean"][i].astype(np.float64)
    obs = np.nan_to_num(z["Z"][i].astype(np.float64))
    c = obs[lab].mean(0) if lab.sum() >= 3 else mean.mean(0)
    X0 = z["X0"].astype(np.float64)
    node = np.concatenate([X0 - X0.mean(0), mean - c, np.where(lab[:, None], obs - c, 0.0), lab[:, None],
                           z["last"][i] - c, np.minimum(z["age"][i], 30)[:, None] / 10.0, z["fhid"][i][:, None]], 1)
    hand = np.concatenate([np.where(z["gf"][i][:, None], np.nan_to_num(z["g"][i]) - c, 0.0), z["gf"][i][:, None]], 1)
    e = z["truth"][i].astype(np.float64) - mean
    return node.astype(np.float32), hand.astype(np.float32), e.astype(np.float32)


def make_net(d=128, layers=4):
    import torch.nn as nn, torch

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.node = nn.Sequential(nn.Linear(F_IN, d), nn.GELU(), nn.Linear(d, d))
            self.hand = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, batch_first=True, norm_first=True), layers)
            self.out = nn.Linear(d, 3)

        def forward(self, node, hand, mask):
            h = torch.cat([self.node(node), self.hand(hand)], 1)
            pad = torch.cat([~mask, torch.zeros(mask.shape[0], 2, dtype=torch.bool, device=mask.device)], 1)
            return self.out(self.enc(h, src_key_padding_mask=pad)[:, :H.QMAX])
    return Net()


def batch(frames, idx):
    """idx: list of (file index, row). Returns tensors + per-sample (Bh, lam, hidden mask)."""
    n = len(idx); NODE = np.zeros((n, H.QMAX, F_IN), np.float32); HAND = np.zeros((n, 2, 4), np.float32)
    MASK = np.zeros((n, H.QMAX), bool); E = np.zeros((n, H.QMAX, 3), np.float32); HID = np.zeros((n, H.QMAX), bool)
    Bs = np.zeros((n, H.QMAX, K), np.float32); L = np.zeros((n, K), np.float32)
    for a, (fi, r) in enumerate(idx):
        _, z, B, lam = frames[fi]; node, hand, e = frame_inputs(z, r); q = len(node)
        NODE[a, :q] = node; HAND[a] = hand; MASK[a, :q] = True; E[a, :q] = e; HID[a, :q] = z["fhid"][r]
        Bs[a, :q] = B; L[a] = lam
    return NODE, HAND, MASK, E, HID, Bs, L


def smooth_fit_t(F, Bs, HID, L):
    """torch: ridge K-mode fit of field F on hidden rows, per sample; returns fitted field (n, QMAX, 3)."""
    import torch
    Bh = Bs * HID[..., None]                                   # zero non-hidden rows
    A = Bh.transpose(1, 2) @ Bh + torch.diag_embed(L + 0.05)   # (n, K, K)
    c = torch.linalg.solve(A, Bh.transpose(1, 2) @ F)          # (n, K, 3)
    return Bs @ c


def cmd_train(steps=20000, B=48, lr=3e-4):
    import torch
    from perception.models.particleformer import DEV
    torch.manual_seed(0); rng = np.random.default_rng(0)
    frames = load_frames("train_a1_subset")
    gar = sorted({nm.split("_")[-1] for nm, *_ in frames}); rng.shuffle(gar); hold = set(gar[: max(1, len(gar) // 10)])
    tr = [(fi, r) for fi, (nm, z, *_) in enumerate(frames) if nm.split("_")[-1] not in hold for r in range(len(z["t"]))]
    va = [(fi, r) for fi, (nm, z, *_) in enumerate(frames) if nm.split("_")[-1] in hold for r in range(len(z["t"]))]
    print(f"train frames {len(tr)}, held-out frames {len(va)} ({len(hold)} garments)", flush=True)
    net = make_net().to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    T = lambda a: torch.from_numpy(a).to(DEV)

    def loss_on(idx):
        NODE, HAND, MASK, E, HID, Bs, L = batch(frames, idx)
        Ft = net(T(NODE), T(HAND), T(MASK)); S = smooth_fit_t(Ft, T(Bs), T(HID).float(), T(L))
        St = smooth_fit_t(T(E), T(Bs), T(HID).float(), T(L))           # the true smooth part (target)
        hm = T(HID).float()[..., None]
        return (((S - St) ** 2) * hm).sum() / hm.sum().clamp(min=1), (((St) ** 2) * hm).sum() / hm.sum().clamp(min=1)
    best, t0 = 1e9, time.time()
    for s in range(steps):
        net.train(); idx = [tr[i] for i in rng.integers(0, len(tr), B)]
        l, _ = loss_on(idx); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if (s + 1) % 1000 == 0:
            net.eval(); num = den = 0.0
            with torch.no_grad():
                for k in range(0, min(len(va), 3000), B):
                    a, b = loss_on(va[k:k + B]); num += float(a); den += float(b)
            r2 = 1 - num / max(den, 1e-12)
            if num < best:
                best = num; torch.save(net.state_dict(), MODEL)
            print(f"step {s + 1}: train {float(l):.4f} held-out R2 {r2:.3f} ({(time.time() - t0) / 60:.0f} min)", flush=True)


def cmd_check():
    import torch
    from perception.models.particleformer import DEV
    net = make_net().to(DEV); net.load_state_dict(torch.load(MODEL, map_location=DEV)); net.eval()
    res = json.load(open(RES)) if os.path.exists(RES) else {}
    out = {}
    for ds in ("vr_mid", "vr_start"):
        frames = [f for f in load_frames("dev") if f"_{ds}_" in f[0]]
        num = den = rem_p = rem_o = tot = 0.0; med_before, med_after = [], []
        for fi, (nm, z, Bf, lam) in enumerate(frames):
            for r in range(len(z["t"])):
                node, hand, e = frame_inputs(z, r); q = len(node); hid = z["fhid"][r]
                if hid.sum() < 3:
                    continue
                NODE = np.zeros((1, H.QMAX, F_IN), np.float32); NODE[0, :q] = node
                MASK = np.zeros((1, H.QMAX), bool); MASK[0, :q] = True
                with torch.no_grad():
                    Fp = net(torch.from_numpy(NODE).to(DEV), torch.from_numpy(hand[None]).to(DEV), torch.from_numpy(MASK).to(DEV))[0, :q].cpu().numpy()
                Bh = Bf[hid]; eh = e[hid].astype(np.float64)
                S = ridge_fit(Bh, eh, lam); Sp = ridge_fit(Bh, Fp[hid].astype(np.float64), lam)
                num += ((Sp - S) ** 2).sum(); den += (S ** 2).sum()
                tot += (eh ** 2).sum(); rem_p += (eh ** 2).sum() - ((eh - Sp) ** 2).sum(); rem_o += (eh ** 2).sum() - ((eh - S) ** 2).sum()
                med_before.append(np.median(np.linalg.norm(eh, axis=1))); med_after.append(np.median(np.linalg.norm(eh - Sp, axis=1)))
        r2 = 1 - num / den
        out[ds] = dict(R2=float(r2), sq_err_removed_pred=float(rem_p / tot), sq_err_removed_oracle=float(rem_o / tot),
                       median_err_change_once=float(np.median(med_after) / np.median(med_before) - 1), frames=len(med_before))
        print(f"DEV {ds}: R2 {r2:.3f} | hidden squared error removed: predicted {rem_p / tot:+.1%}, oracle smooth part {rem_o / tot:+.1%} "
              f"| median per-frame hidden error if applied once {out[ds]['median_err_change_once']:+.1%} ({len(med_before)} frames)", flush=True)
    go = all(out[ds]["R2"] >= 0.30 for ds in out)
    res["check"] = out; res["go"] = bool(go); json.dump(res, open(RES, "w"), indent=1)
    print(f"GO-CHECK (R2 >= 0.30 on both): {'GO' if go else 'STOP'}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("log", "all"):
        cmd_log()
    if cmd in ("train", "all"):
        cmd_train()
    if cmd in ("check", "all"):
        cmd_check()
