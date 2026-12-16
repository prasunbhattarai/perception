"""Hidden-state model trained on the garment pick-up simulation (the user's idea; see
reports/Pick-up and reverse - the idea and how to build it.md).

What it learns: given the tracked points the camera sees NOW (noisy), where each point was last seen and how long ago,
the garment template (frame-0 shape) and the hand positions, predict where EVERY tracked point is now, hidden ones
included. It outputs K=4 whole-garment hypotheses + their probabilities, because which layer a hidden point is on is
often ambiguous (stage 1: ~30% of that is predictable).

How it helps the tracker: after each filter update, every one of the 48 members is pulled part-way (beta) toward the
hypothesis nearest to it, for its hidden points only (enkf 'constrain' hook). Members thus stay spread over the
plausible layers the model proposes, instead of drifting.

Arms (pre-set, so a gain can be attributed):
  R    real VR-Folding training data only (it also has hidden truth): the model type alone
  S    simulated garments only (400 episodes, 5 camera views)
  RS   real + simulated
  RSr  real + simulated + the simulated clips played in reverse (the user's reverse-video idea)

Commands: prep (wait for generation, convert with 5 views) | train <arm> | val (standalone, real VR val) |
          beta (tune pull strength on real VR val, simulated tracker) | eval (dev 70, pre-set rule) | all
"""
import glob, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "studies")):
    sys.path.insert(0, p)
SIMRAW = os.path.join(ROOT, "data_dl", "vrfolding", "sim_garment")
OUT = os.path.join(ROOT, "studies", "results", "hidden")
CACHE = os.path.join(OUT, "cache")
RES = os.path.join(ROOT, "studies", "results", "hidden_model.json")
N_TRAIN, TRAIN_SEED, VAL_SEED = 400, 10, 2
K, WRONG = 4, 3.0
Z_TABLE = 30.0
PIVOT = np.array([0.0, 0.0, Z_TABLE])
MODEL = {a: os.path.join(ROOT, "experiments", "results", f"hidden_{a}.pt") for a in ("R", "S", "RS", "RSr", "SR", "Rp", "RSp")}
# SR = sim first, then fine-tune on real (added 6 Dec at the user's request after the preview; init from S, 15k real steps, lr 2e-4)
# *p = quick preview arms (8k steps; RSp uses the sim episodes that existed at the time): standalone only, not tuned/evaluated
FULL = ("R", "S", "RS", "RSr", "SR")


def view_rots():
    """Top-down + 45 deg tilts at 4 azimuths (as studies/rev1_reversibility.py)."""
    R = [np.eye(3)]
    for az in (0, 90, 180, 270):
        a = np.deg2rad(az); ax = np.array([np.cos(a), np.sin(a), 0.0]); th = np.deg2rad(45)
        Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        R.append(np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx)
    return R


# ------------------------------------------------------------------ data
def convert_multiview(fn, M=225):
    """Same as experiments/vrf_convert.convert_video (top view incl. hand occlusion) + 4 tilted views."""
    import vrf_convert as VC
    from scipy.spatial import cKDTree
    import cloth_sim as cs
    d = np.load(fn); V = d["verts"].astype(np.float64); F = d["faces"]; grip = d["grip"]; T = len(V)
    pidx = VC.fps(V[0], M); s = np.median(cKDTree(V[0, pidx]).query(V[0, pidx], 2)[0][:, 1])
    y_tab = V[..., 1].min(); cx, cz = V[0, :, 0].mean(), V[0, :, 2].mean()
    Vc = np.stack([(V[..., 0] - cx) / s, (V[..., 2] - cz) / s, cs.Z_TABLE - (V[..., 1] - y_tab) / s], -1)
    gpos = np.full((T, 2, 3), np.nan, np.float32); gflag = grip >= 0
    for h in range(2):
        ok = grip[:, h] >= 0
        gpos[ok, h] = Vc[np.flatnonzero(ok), grip[ok, h]]
    vis = np.zeros((5, T, M), bool)
    for v, R in enumerate(view_rots()):
        for t in range(T):
            P = Vc[t] if v == 0 else (Vc[t] - PIVOT) @ R.T + PIVOT
            g = [x for x in gpos[t] if not np.isnan(x).any()] if v == 0 else []
            vis[v, t] = VC.visibility_mesh(P, F, pidx, g)
    geo = VC.garment_geodesic(V[0], F, pidx) / s
    return dict(X=Vc[:, pidx].astype(np.float32), vis=vis, gpos=gpos, gflag=gflag, geo=geo.astype(np.float32),
                length=T, spacing=s)


def prep(wait=True):
    """Convert every generated episode (train seed 10 + sim val seed 2), one cache file each (resumable). With
    wait=True keeps going until all N_TRAIN training episodes exist (generation runs in parallel)."""
    os.makedirs(CACHE, exist_ok=True); t00 = time.time()
    while True:
        files = sorted(glob.glob(os.path.join(SIMRAW, f"*_sim{TRAIN_SEED}.npz")) + glob.glob(os.path.join(SIMRAW, f"*_sim{VAL_SEED}.npz")))
        todo = [f for f in files if not os.path.exists(os.path.join(CACHE, os.path.basename(f)))]
        for f in todo:
            e = convert_multiview(f); out = os.path.join(CACHE, os.path.basename(f))
            np.savez_compressed(out + ".tmp.npz", **e); os.replace(out + ".tmp.npz", out)
        n_tr = len(glob.glob(os.path.join(CACHE, f"*_sim{TRAIN_SEED}.npz")))
        if todo:
            print(f"  prep: {n_tr}/{N_TRAIN} training episodes converted ({time.time() - t00:.0f}s)", flush=True)
        if not wait or n_tr >= N_TRAIN:
            break
        time.sleep(60)
    print("PREP COMPLETE", flush=True)


def load_sim(seed):
    eps = []
    for f in sorted(glob.glob(os.path.join(CACHE, f"*_sim{seed}.npz"))):
        d = np.load(f); eps.append({k: d[k] for k in ("X", "vis", "gpos", "gflag", "geo")} | dict(L=int(d["length"])))
    return eps


def load_real(split):
    z = np.load(os.path.join(ROOT, "experiments", "vr", f"{split}.npz")); eps = []
    d = {k: z[k] for k in ("X", "vis", "gpos", "gflag", "geo", "length")}          # read each array once
    for e in range(len(d["X"])):
        L = int(d["length"][e])
        eps.append(dict(X=d["X"][e, :L], vis=d["vis"][e, :L][None], gpos=d["gpos"][e, :L], gflag=d["gflag"][e, :L],
                        geo=d["geo"][e], L=L))
    return eps


def reverse(ep):
    return dict(X=ep["X"][::-1].copy(), vis=ep["vis"][:, ::-1].copy(), gpos=ep["gpos"][::-1].copy(),
                gflag=ep["gflag"][::-1].copy(), geo=ep["geo"], L=ep["L"])


# ------------------------------------------------------------------ samples
QMAX = 225
F_NODE = 11            # template 3, obs 3, obs flag 1, last seen 3, age 1


def features(tmpl, obs, oflag, last, age, gpos, gflag):
    """All positions relative to the centroid of what is observed now (fallback: of the last-seen positions)."""
    c = obs[oflag].mean(0) if oflag.sum() >= 3 else last.mean(0)
    node = np.concatenate([tmpl - tmpl.mean(0), np.where(oflag[:, None], obs - c, 0.0), oflag[:, None],
                           last - c, np.minimum(age, 30)[:, None] / 10.0], 1)
    hand = np.concatenate([np.where(gflag[:, None], np.nan_to_num(gpos) - c, 0.0), gflag[:, None]], 1)
    return node.astype(np.float32), hand.astype(np.float32), c


def sample(ep, rng, view=None, t0=None, t=None, noise=None):
    """One training example from an episode: start frame t0 (tracked nodes = visible at t0 in this view), current
    frame t. Observations: truth + noise, a few dropped. Returns features, target (rel. to centroid), hidden mask."""
    L = ep["L"]; nv = ep["vis"].shape[0]
    v = int(rng.integers(nv)) if view is None else view
    for _ in range(20):
        t0_ = int(rng.integers(0, max(1, L // 2))) if t0 is None else t0
        nodes = np.flatnonzero(ep["vis"][v, t0_])
        if len(nodes) >= 10 and L - t0_ >= 3:
            break
    else:
        return None
    t_ = int(rng.integers(t0_ + 1, L)) if t is None else t
    sig = rng.uniform(0.05, 0.2) if noise is None else noise
    X = ep["X"]; V = ep["vis"][v, t0_:t_ + 1][:, nodes]                  # (t-t0+1, n)
    Z = lambda tt: X[tt, nodes] + sig * rng.standard_normal((len(nodes), 3))
    oflag = V[-1] & (rng.random(len(nodes)) > (rng.uniform(0, 0.15) if noise is None else 0.0))
    seen = V[:-1]; last_i = seen.shape[0] - 1 - np.argmax(seen[::-1], 0)     # last seen before t (t0 always seen)
    last = X[t0_ + last_i, nodes] + sig * rng.standard_normal((len(nodes), 3)); age = (t_ - t0_ - last_i).astype(np.float64)
    node, hand, c = features(X[0, nodes], Z(t_), oflag, last, age, ep["gpos"][t_], ep["gflag"][t_])
    return node, hand, (X[t_, nodes] - c).astype(np.float32), ~V[-1], nodes, c


def batch(eps, rng, B, weights=None, **kw):
    out = []
    while len(out) < B:
        e = int(rng.choice(len(eps), p=weights)); s = sample(eps[e], rng, **kw)
        if s is not None:
            out.append((e,) + s)
    n = len(out); NODE = np.zeros((n, QMAX, F_NODE), np.float32); HAND = np.zeros((n, 2, 4), np.float32)
    Y = np.zeros((n, QMAX, 3), np.float32); HID = np.zeros((n, QMAX), bool); MASK = np.zeros((n, QMAX), bool)
    meta = []
    for i, (e, node, hand, y, hid, nodes, c) in enumerate(out):
        q = len(nodes); NODE[i, :q] = node; HAND[i] = hand; Y[i, :q] = y; HID[i, :q] = hid; MASK[i, :q] = True
        meta.append((e, nodes, c))
    return NODE, HAND, Y, HID, MASK, meta


# ------------------------------------------------------------------ model
def make_net():
    import torch, torch.nn as nn

    class HiddenNet(nn.Module):
        def __init__(self, d=128, layers=4):
            super().__init__()
            self.node = nn.Sequential(nn.Linear(F_NODE, d), nn.GELU(), nn.Linear(d, d))
            self.hand = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, batch_first=True, norm_first=True), layers)
            self.out = nn.Linear(d, 3 * K); self.logit = nn.Linear(d, K)

        def forward(self, node, hand, mask):
            h = torch.cat([self.node(node), self.hand(hand)], 1)
            pad = torch.cat([~mask, torch.zeros(mask.shape[0], 2, dtype=torch.bool, device=mask.device)], 1)
            h = self.enc(h, src_key_padding_mask=pad)
            hn = h[:, :QMAX]
            P = self.out(hn).view(*hn.shape[:2], K, 3).permute(0, 2, 1, 3)         # (B, K, Q, 3)
            P = P + node[:, None, :, 7:10]                                          # residual on the last-seen position
            pooled = (hn * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            return P, self.logit(pooled)
    return HiddenNet()


def loss_fn(P, logit, Y, HID, MASK, eps=0.05):
    import torch
    w = (HID.float() + 0.1 * (~HID & MASK).float())[:, None]                       # hidden 1, visible 0.1
    e = ((P - Y[:, None]).norm(dim=-1) * w).sum(-1) / w.sum(-1)                    # (B, K)
    best = e.argmin(1)
    wta = e.gather(1, best[:, None]).squeeze(1)
    return ((1 - eps) * wta + eps * e.mean(1)).mean() + 0.1 * torch.nn.functional.cross_entropy(logit, best)


def metrics(P, logit, Y, HID, MASK, meta, eps_list):
    """Hidden error of the most probable hypothesis, of the best of K (oracle), of 'stay where last seen', and the
    wrong-layer rate of the most probable hypothesis (nearer a true point >3 geodesic spacings away than its own)."""
    import torch
    top = logit.argmax(1)
    Pt = P[torch.arange(len(P)), top]
    eh = ((Pt - Y).norm(dim=-1)); eo = (P - Y[:, None]).norm(dim=-1).min(1).values
    el = None
    wl, n = 0, 0
    Pt_np, Y_np, H_np = Pt.cpu().numpy(), Y.cpu().numpy(), HID.cpu().numpy()
    for i, (e, nodes, c) in enumerate(meta):
        h = np.flatnonzero(H_np[i, :len(nodes)])
        if not len(h):
            continue
        G = eps_list[e]["geo"]; q = len(nodes)
        dm = np.linalg.norm(Pt_np[i, h][:, None] - Y_np[i, :q][None], axis=-1); k = dm.argmin(1)
        own = np.linalg.norm(Pt_np[i, h] - Y_np[i, h], axis=1)
        wl += int(((G[nodes[h], nodes[k]] > WRONG) & (dm.min(1) < own)).sum()); n += len(h)
    hm = HID.float()
    return dict(err_top=float((eh * hm).sum() / hm.sum()), err_best_of_K=float((eo * hm).sum() / hm.sum()),
                wrong_layer_top=wl / max(n, 1))


def last_seen_error(Y, HID, NODE):
    import torch
    hm = HID.float(); return float(((NODE[..., 7:10] - Y).norm(dim=-1) * hm).sum() / hm.sum())


def fixed_val(eps, n=1500, seed=7):
    """Fixed evaluation samples: top view, t0 in {0, 0.4L} (VR start / mid protocols), noise 0.1, no dropout."""
    rng = np.random.default_rng(seed); out = []
    for i in range(n):
        e = int(rng.integers(len(eps))); L = eps[e]["L"]; t0 = 0 if i % 2 == 0 else int(0.4 * L)
        if L - t0 < 3:
            continue
        s = sample(eps[e], rng, view=0, t0=t0, t=int(rng.integers(t0 + 1, L)), noise=0.1)
        if s is not None:
            out.append((e,) + s)
    NODE = np.zeros((len(out), QMAX, F_NODE), np.float32); HAND = np.zeros((len(out), 2, 4), np.float32)
    Y = np.zeros((len(out), QMAX, 3), np.float32); HID = np.zeros((len(out), QMAX), bool); MASK = np.zeros((len(out), QMAX), bool); meta = []
    for i, (e, node, hand, y, hid, nodes, c) in enumerate(out):
        q = len(nodes); NODE[i, :q] = node; HAND[i] = hand; Y[i, :q] = y; HID[i, :q] = hid; MASK[i, :q] = True; meta.append((e, nodes, c))
    return NODE, HAND, Y, HID, MASK, meta


def evaluate_fixed(net, V, eps):
    import torch
    from perception.models.particleformer import DEV
    NODE, HAND, Y, HID, MASK, meta = V; Ps, Ls = [], []
    net.eval()
    with torch.no_grad():
        for j in range(0, len(NODE), 256):
            P, lg = net(*(torch.from_numpy(a[j:j + 256]).to(DEV) for a in (NODE, HAND)), torch.from_numpy(MASK[j:j + 256]).to(DEV))
            Ps.append(P); Ls.append(lg)
    t = lambda a: torch.from_numpy(a).to(DEV)
    m = metrics(torch.cat(Ps), torch.cat(Ls), t(Y), t(HID), t(MASK), meta, eps)
    m["err_last_seen"] = last_seen_error(t(Y), t(HID), t(NODE))
    return m


def train(arm, steps=30000, B=64, lr=5e-4, seed=0):
    import torch
    from perception.models.particleformer import DEV
    if os.path.exists(MODEL[arm]):
        print(f"arm {arm}: model exists", flush=True); return
    real = load_real("train_tshirt_big_nodev") if "R" in arm else []
    sim = load_sim(TRAIN_SEED) if "S" in arm and arm != "SR" else []
    if arm == "RSr":
        sim = sim + [reverse(e) for e in sim]
    eps = real + sim
    fr = sum(e["L"] for e in real); fs = sum(e["L"] for e in sim)
    wts = np.array([e["L"] for e in eps], float)
    if real and sim:                                  # equal share of real and simulated frames per batch
        wts = np.array([e["L"] / fr * 0.5 for e in real] + [e["L"] / fs * 0.5 for e in sim])
    wts /= wts.sum()
    vr_val = load_real("val"); V = fixed_val(vr_val)
    print(f"arm {arm}: {len(real)} real episodes ({fr} frames) + {len(sim)} simulated ({fs} frames)", flush=True)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = make_net().to(DEV)
    if arm == "SR":                                    # start from the sim-only model, then fine-tune on real
        net.load_state_dict(torch.load(MODEL["S"], map_location=DEV)); print("arm SR: initialised from S", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    CK = MODEL[arm] + ".ckpt"; s0, best, state, hist = 0, 1e9, None, []
    if os.path.exists(CK):
        ck = torch.load(CK, map_location=DEV, weights_only=False)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"])
        s0, best, state, hist = ck["step"], ck["best"], ck["state"], ck["hist"]; rng = np.random.default_rng([seed, s0])
        print(f"arm {arm}: resumed at step {s0}", flush=True)
    t0 = time.time()
    for st in range(s0, steps):
        net.train()
        NODE, HAND, Y, HID, MASK, _ = batch(eps, rng, B, weights=wts)
        t = lambda a: torch.from_numpy(a).to(DEV)
        P, lg = net(t(NODE), t(HAND), t(MASK))
        loss = loss_fn(P, lg, t(Y), t(HID), t(MASK))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if (st + 1) % 4000 == 0:
            m = evaluate_fixed(net, V, vr_val); hist.append(dict(step=st + 1, **m))
            if m["err_top"] < best:
                best, state = m["err_top"], {k: v.detach().clone() for k, v in net.state_dict().items()}
            print(f"  step {st + 1:6d} loss {loss.item():.4f} | real VR val: hidden err top {m['err_top']:.3f} best-of-{K} "
                  f"{m['err_best_of_K']:.3f} (stay-where-last-seen {m['err_last_seen']:.3f}) wrong layer {m['wrong_layer_top']:.1%} "
                  f"| {time.time() - t0:.0f}s", flush=True)
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), step=st + 1, best=best,
                            state=state, hist=hist), CK + ".tmp")
            os.replace(CK + ".tmp", CK)
    torch.save(state, MODEL[arm] + ".tmp"); os.replace(MODEL[arm] + ".tmp", MODEL[arm])
    res = json.load(open(RES)) if os.path.exists(RES) else {}
    res.setdefault("train", {})[arm] = dict(real_frames=fr, sim_frames=fs, best_val_err_top=best, hist=hist)
    json.dump(res, open(RES, "w"), indent=1)
    print(f"arm {arm}: trained, best real-val hidden error {best:.3f} ({(time.time() - t0) / 60:.0f} min)", flush=True)


def load_net(arm):
    import torch
    from perception.models.particleformer import DEV
    net = make_net().to(DEV); net.load_state_dict(torch.load(MODEL[arm], map_location=DEV)); net.eval()
    return net


def standalone():
    """Model alone (no tracker) on real VR val and on held-out simulated garments (seed 2)."""
    res = json.load(open(RES)) if os.path.exists(RES) else {}
    sets = dict(real_val=load_real("val"), sim_val=load_sim(VAL_SEED))
    for arm in MODEL:
        if not os.path.exists(MODEL[arm]):
            continue
        net = load_net(arm)
        for nm, eps in sets.items():
            if not eps:
                continue
            m = evaluate_fixed(net, fixed_val(eps), eps)
            res.setdefault("standalone", {}).setdefault(arm, {})[nm] = m
            print(f"{arm:4s} {nm:8s}: hidden err top {m['err_top']:.3f}  best-of-{K} {m['err_best_of_K']:.3f}  "
                  f"stay-where-last-seen {m['err_last_seen']:.3f}  wrong layer {m['wrong_layer_top']:.1%}", flush=True)
    json.dump(res, open(RES, "w"), indent=1)


# ------------------------------------------------------------------ in the tracker
PLUG_MODE = "pull"     # how the hypotheses enter the ensemble (7 Dec): pull | shift | resample | inflate
# Tail fix (8 Dec, studies/tail_diag.py): every blow-up started when the tracker had (almost) no observed points - the
# model, with no anchor, proposed 2-3.5 spacing moves every frame and errors grew to ~20 cm.
GATE_MIN_OBS = 0       # skip the model on frames with fewer observed (used) points than this (0 = off)
GATE_GAP = np.inf      # skip points whose target is farther than this (spacings) from the ensemble mean (inf = off)
# A2 (8 Dec): veto re-appearance claims (point not used last frame, claimed now) that are far from ALL K model
# hypotheses (model run with the re-appearing claims masked out). VETO_T in spacings (None = off). VETO_ENS: also
# require the claim to be far (> VETO_T) from the ensemble mean. VETO_LOG: per-claim diagnostics when a list.
VETO_T = None
VETO_ENS = False
VETO_LOG = None
# C1 (8 Dec): per hidden point-frame diagnostics after the plug-in (list = on): garment, t, error of the ensemble mean
# (3), ensemble covariance (6: xx yy zz xy xz yz), the model's probability-weighted hypothesis covariance (6), and the
# distance from the ensemble mean to the nearest hypothesis, frames since last seen. Every C1_EVERY-th frame.
C1_LOG = None
MODEL_MIX = None       # 9 Dec: extra motion-model paths for the multi-model ensemble (config model_mix); None = off
C1_EVERY = 2
# 16 Dec (reports/Beat EPFL plan 2026-12-16.md, lever 1): hypothesis persistence for PLUG_MODE "resample".
#   STICKY_P > 0: each member keeps its previous hypothesis index with this probability (else re-draws).
#   ACCUM_A  > 0: members draw from accumulated weights log w_k <- ACCUM_A * log w_k + log p_k(t) (evidence over time).
STICKY_P = 0.0
ACCUM_A = 0.0


def make_constrain(net, Xall, nodes, g, gf, t0, Z0, beta, truth=None, gid=-1):
    """enkf 'constrain' hook: pull each member's hidden points part-way toward the model hypothesis nearest to it."""
    import torch
    from perception.models.particleformer import DEV
    tmpl = Xall[0, nodes]; st = dict(last=Z0.copy(), tlast=np.full(len(nodes), float(t0)),   # filter starts from Z[t0]
                                     rng=np.random.default_rng(int(t0) + len(nodes)), kprev=None, logw=None)

    def hyps(t, Zt, lab):
        node, hand, c = features(tmpl, np.nan_to_num(Zt), lab, st["last"], t - st["tlast"], g[t], gf[t])
        with torch.no_grad():
            NODE = np.zeros((1, QMAX, F_NODE), np.float32); NODE[0, :len(nodes)] = node
            MASK = np.zeros((1, QMAX), bool); MASK[0, :len(nodes)] = True
            P, lg = net(torch.from_numpy(NODE).to(DEV), torch.from_numpy(hand[None]).to(DEV), torch.from_numpy(MASK).to(DEV))
        return P[0, :, :len(nodes)].cpu().numpy() + c, lg

    def veto(t, ens, vis, Zt, lab_prev, truth=None):
        """A2: returns the claims to drop (bool, Q). Uses the same last-seen state as con (updated by con, after)."""
        lab = vis & np.isfinite(Zt[:, 0]); new = lab & ~lab_prev
        if not new.any() or lab.sum() < GATE_MIN_OBS:
            return None
        keep = lab & ~new
        H, _ = hyps(t, np.where(keep[:, None], Zt, np.nan), keep)
        j = np.flatnonzero(new)
        dmod = np.linalg.norm(H[:, j] - Zt[j][None], axis=-1).min(0)
        dens = np.linalg.norm(ens[:, j].mean(0) - Zt[j], axis=-1)
        if VETO_LOG is not None and truth is not None:
            err = np.linalg.norm(Zt[j] - truth[j], axis=-1)
            VETO_LOG.extend(zip(dmod.tolist(), dens.tolist(), err.tolist()))
        if VETO_T is None:
            return None
        bad = dmod > VETO_T
        if VETO_ENS:
            bad &= dens > VETO_T
        drop = np.zeros(len(lab), bool); drop[j[bad]] = True
        return drop

    def con(t, ens_h, vis, Zt):
        lab = vis & np.isfinite(Zt[:, 0])
        if lab.sum() < GATE_MIN_OBS:                              # tail fix: no anchor -> leave the filter alone
            st["last"] = np.where(lab[:, None], Zt, st["last"]); st["tlast"] = np.where(lab, t, st["tlast"])
            return ens_h
        lastp = st["last"]; age = t - st["tlast"]
        node, hand, c = features(tmpl, np.nan_to_num(Zt), lab, lastp, age, g[t], gf[t])
        with torch.no_grad():
            NODE = np.zeros((1, QMAX, F_NODE), np.float32); NODE[0, :len(nodes)] = node
            MASK = np.zeros((1, QMAX), bool); MASK[0, :len(nodes)] = True
            P, lg = net(torch.from_numpy(NODE).to(DEV), torch.from_numpy(hand[None]).to(DEV), torch.from_numpy(MASK).to(DEV))
        H = P[0, :, :len(nodes)].cpu().numpy() + c                # (K, Q, 3) absolute
        hid = np.flatnonzero(~vis); Hh = H[:, hid]                # (K, h, 3)
        m = ens_h.mean(0); dev = ens_h - m                        # ensemble mean and member deviations (hidden points)
        if PLUG_MODE == "shift":                                  # A: move everyone by the same vector -> spread unchanged
            kb = ((m[None] - Hh) ** 2).sum(-1).sum(-1).argmin()
            out = ens_h + beta * (Hh[kb] - m)
        elif PLUG_MODE == "resample":                             # B: each member draws a hypothesis by the model's
            pr = torch.softmax(lg[0], 0).cpu().numpy().astype(np.float64); pr /= pr.sum()   # probabilities, keeps its deviation
            if ACCUM_A > 0:                                       # evidence accumulated over frames
                lw = np.log(np.maximum(pr, 1e-12)) + (ACCUM_A * st["logw"] if st["logw"] is not None else 0.0)
                st["logw"] = lw; pr = np.exp(lw - lw.max()); pr /= pr.sum()
            k = st["rng"].choice(len(pr), size=len(ens_h), p=pr)
            if STICKY_P > 0 and st["kprev"] is not None and len(st["kprev"]) == len(k):
                keep = st["rng"].random(len(k)) < STICKY_P
                k = np.where(keep, st["kprev"], k)
            st["kprev"] = k
            out = (1 - beta) * ens_h + beta * (Hh[k] + dev)
        else:
            d = ((ens_h[:, None] - Hh[None]) ** 2).sum(-1).sum(-1)    # (Ne, K)
            k = d.argmin(1)
            out = (1 - beta) * ens_h + beta * Hh[k]
            if PLUG_MODE == "inflate":                            # C: pull, then restore each point's pre-pull spread
                mo = out.mean(0); so = (out - mo).std(0) + 1e-9; sp = dev.std(0)
                out = mo + (out - mo) * (sp / so)
        if np.isfinite(GATE_GAP):                                 # tail fix: skip points the model wants to move too far
            far = np.linalg.norm(out.mean(0) - m, axis=1) > GATE_GAP
            out[:, far] = ens_h[:, far]
        if C1_LOG is not None and truth is not None and t % C1_EVERY == 0:
            pr = torch.softmax(lg[0], 0).cpu().numpy().astype(np.float64); pr /= pr.sum()
            mo = out.mean(0); do = out - mo; Ce = np.einsum("nqi,nqj->qij", do, do) / (len(out) - 1)
            mh = np.einsum("k,kqi->qi", pr, Hh); dh = Hh - mh[None]; Ch = np.einsum("k,kqi,kqj->qij", pr, dh, dh)
            iu = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2])
            err = mo - truth(t)[hid]; dn = np.linalg.norm(Hh - mo[None], axis=-1).min(0)
            C1_LOG.append(np.concatenate([np.full((len(hid), 1), gid), np.full((len(hid), 1), t), err,
                                          Ce[:, iu[0], iu[1]], Ch[:, iu[0], iu[1]], dn[:, None], (t - st["tlast"][hid])[:, None]], 1).astype(np.float32))
        st["last"] = np.where(lab[:, None], Zt, st["last"]); st["tlast"] = np.where(lab, t, st["tlast"])
        return out
    con.veto = veto
    return con


BENCH = {}   # per-frame (episode, t, mean error all tracked points cm, mean error hidden points cm) of the LAST tracker_run


def tracker_run(arm, beta, ds, tag, split, episodes=None, name_extra=""):
    """Run the tracker with (arm, beta) or without (arm=None) the hidden-state model. Returns per-garment rows,
    wrong-layer rate."""
    import dataclasses, torch
    from perception.data import vr
    from perception.harness.runner import run
    import step4_layers as S4, rev2_train as R2
    d = vr.load(split); orig = vr.build; acc = {}
    net = load_net(arm) if arm else None

    def build(dd, e, protocol, rng):
        ep = orig(dd, e, protocol, rng)
        if ep is None:
            return None
        torch.manual_seed(1000 + e)
        nodes = np.asarray(ep.meta["nodes"]); Xf = dd["X"][e].astype(np.float64); Ds = dd["geo"][e].astype(np.float64)
        if net is not None:
            ep.meta["constrain"] = make_constrain(net, Xf, nodes, ep.g, ep.gf, ep.t0, ep.Z[ep.t0], beta,
                                                  truth=lambda t: Xf[t][nodes], gid=e); ep.meta["constrain_obs"] = True
            if VETO_T is not None or VETO_LOG is not None:
                cv = ep.meta["constrain"].veto
                ep.meta["veto"] = lambda t, ens, vis, Zt, lp, _cv=cv: _cv(t, ens, vis, Zt, lp, Xf[t][nodes])

        sp_cm = float(dd["spacing"][e]) * 100.0                          # 1 spacing in cm (benchmark metrics)

        def inspect(t, ens):
            if t > ep.t0:                                                # per-frame errors for VR-Folding-style metrics
                err = np.linalg.norm(ens.mean(0) - Xf[t][nodes], axis=1) * sp_cm
                BENCH.setdefault("frames", []).append((e, t, float(err.mean()), float(err[~ep.V[t]].mean()) if (~ep.V[t]).any() else np.nan))
            hid = np.flatnonzero(~ep.V[t])
            if not len(hid):
                return
            gi = nodes[hid]; m = ens[:, hid].mean(0); own = np.linalg.norm(m - Xf[t][gi], axis=1)
            dm = np.linalg.norm(m[:, None] - Xf[t][None], axis=-1); k = dm.argmin(1)
            acc.setdefault("wl", []).append((Ds[gi, k] > WRONG) & (dm.min(1) < own))
        ep.meta["inspect"] = inspect
        return ep
    vr.build = build
    BENCH.clear()
    try:
        cfg = S4.configs()[(ds, tag)]
        c = dataclasses.replace(cfg, name=f"hidden_{arm}_{beta}_{ds}_{split}{name_extra}",
                                model_path=os.path.relpath(R2.MODEL["A"], ROOT).replace("\\", "/"),
                                model_mix=list(MODEL_MIX) if MODEL_MIX else cfg.model_mix,
                                episodes=list(range(len(d["X"]))) if episodes is None else episodes)
        rows, _ = run(c, data=d)
    finally:
        vr.build = orig
    wl = np.concatenate(acc["wl"]) if acc.get("wl") else np.zeros(0)
    return rows, float(wl.mean()) if len(wl) else float("nan")


def tune_beta():
    """Pull strength per arm, chosen on REAL VR val (20 garments; simulated tracker: no TAPNext++ files for val),
    VR-mid + VR start median hidden error summed. beta 0 = no model."""
    res = json.load(open(RES)) if os.path.exists(RES) else {}; T = res.setdefault("beta", {})
    for ds in ("vr_mid", "vr_start"):
        if f"none_{ds}" not in T:
            rows, wl = tracker_run(None, 0.0, ds, "simulated tracker", "val")
            T[f"none_{ds}"] = dict(median_hidden=float(np.median([r["err_hidden"] for r in rows])), wrong_layer=wl)
            json.dump(res, open(RES, "w"), indent=1)
    for arm in FULL:
        if not os.path.exists(MODEL[arm]):
            continue
        for beta in (0.1, 0.25, 0.5):
            for ds in ("vr_mid", "vr_start"):
                key = f"{arm}_{beta}_{ds}"
                if key in T:
                    continue
                rows, wl = tracker_run(arm, beta, ds, "simulated tracker", "val")
                T[key] = dict(median_hidden=float(np.median([r["err_hidden"] for r in rows])), wrong_layer=wl)
                print(f"val {key}: median hidden {T[key]['median_hidden']:.3f} wrong layer {wl:.1%} "
                      f"(no model {T['none_' + ds]['median_hidden']:.3f} / {T['none_' + ds]['wrong_layer']:.1%})", flush=True)
                json.dump(res, open(RES, "w"), indent=1)
        best = min((0.1, 0.25, 0.5), key=lambda b: T[f"{arm}_{b}_vr_mid"]["median_hidden"] + T[f"{arm}_{b}_vr_start"]["median_hidden"])
        T[f"chosen_{arm}"] = best; print(f"arm {arm}: beta {best}", flush=True)
        json.dump(res, open(RES, "w"), indent=1)


def evaluate():
    """Dev 70, headline tracker (TAPNext++ + sceptical gate), each arm at its chosen beta vs no model. Pre-set rule
    (same as stage 2): wrong layer <= -10% AND VR-mid hidden <= -3% (p < 0.05) AND VR start <= +2% AND coverage drop
    <= 0.03. Sim data helps = RS or RSr wins AND beats R on VR-mid hidden (paired Wilcoxon p < 0.05)."""
    from scipy.stats import wilcoxon
    res = json.load(open(RES)); E = res.setdefault("eval", {}); tag = "TAPNext++ + sceptical"
    for ds in ("vr_mid", "vr_start"):
        for arm in [None] + [a for a in FULL if os.path.exists(MODEL[a])]:
            key = f"{arm or 'none'}_{ds}"
            if key in E:
                continue
            beta = res["beta"][f"chosen_{arm}"] if arm else 0.0
            rows, wl = tracker_run(arm, beta, ds, tag, "dev", name_extra="_dev")
            h = [r["err_hidden"] for r in rows]; cov = [r["cover95"] for r in rows if r.get("cover95") == r.get("cover95")]
            E[key] = dict(beta=beta, per_garment=h, median_hidden=float(np.median(h)), wrong_layer=wl,
                          cover95=float(np.mean(cov)) if cov else None)
            print(f"dev {key}: median hidden {np.median(h):.4f} wrong layer {wl:.1%} cover95 {E[key]['cover95']}", flush=True)
            json.dump(res, open(RES, "w"), indent=1)
    verdict = {}
    for arm in [a for a in FULL if f"{a}_vr_mid" in E]:
        r = {}
        for ds in ("vr_mid", "vr_start"):
            a, b = np.array(E[f"none_{ds}"]["per_garment"]), np.array(E[f"{arm}_{ds}"]["per_garment"])
            r[ds] = dict(rel=float(np.median(b) / np.median(a) - 1), p=float(wilcoxon(b, a).pvalue),
                         wl=float(E[f"{arm}_{ds}"]["wrong_layer"] / E[f"none_{ds}"]["wrong_layer"] - 1), better_on=float(np.mean(b < a)))
        ca, cb = E["none_vr_mid"]["cover95"], E[f"{arm}_vr_mid"]["cover95"]
        win = (r["vr_mid"]["wl"] <= -0.10 and r["vr_mid"]["rel"] <= -0.03 and r["vr_mid"]["p"] < 0.05 and r["vr_start"]["rel"] <= 0.02
               and (ca is None or cb is None or cb >= ca - 0.03))
        verdict[arm] = dict(**r, verdict="WIN" if win else "NO WIN")
        print(f"RULE {arm}: VR-mid hidden {r['vr_mid']['rel']:+.1%} (p={r['vr_mid']['p']:.3g}, better on {r['vr_mid']['better_on']:.0%}), "
              f"wrong layer {r['vr_mid']['wl']:+.1%}, VR start {r['vr_start']['rel']:+.1%} -> {verdict[arm]['verdict']}", flush=True)
    for arm in ("RS", "RSr", "SR"):
        if arm in verdict and "R" in verdict:
            a, b = np.array(E["R_vr_mid"]["per_garment"]), np.array(E[f"{arm}_vr_mid"]["per_garment"])
            p = float(wilcoxon(b, a).pvalue); rel = float(np.median(b) / np.median(a) - 1)
            helps = verdict[arm]["verdict"] == "WIN" and rel < 0 and p < 0.05
            verdict[f"sim_helps_{arm}"] = dict(rel_vs_R=rel, p=p, verdict="YES" if helps else "NO")
            print(f"SIM DATA ({arm} vs R): VR-mid hidden {rel:+.1%} (p={p:.3g}) -> {'YES' if helps else 'NO'}", flush=True)
    res["verdict"] = verdict; json.dump(res, open(RES, "w"), indent=1)
    print("HIDDEN MODEL COMPLETE", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("prep", "all"):
        prep(wait=True)
    if cmd == "train":
        train(sys.argv[2], **({"steps": int(sys.argv[3])} if len(sys.argv) > 3 else {}))
    if cmd == "all":
        for a in ("R", "S", "RS", "RSr"):
            train(a)
        train("SR", steps=15000, lr=2e-4)
    if cmd in ("val", "all"):
        standalone()
    if cmd in ("beta", "all"):
        tune_beta()
    if cmd in ("eval", "all"):
        evaluate()
