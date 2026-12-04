"""RL research, own experiment R2 (4 Dec 2026): a LEARNED gate for real tracker observations, trained supervised.

R1 (rl_oracle_gate.py) showed headroom: an oracle that accepts exactly the correct tracker observations beats today's
hand-set sceptical gate (GRF) by 7.1% on VR-mid, mostly because GRF rejects many CORRECT observations. The research
(research_notes/Reinforcement learning for DOM/) says: when ground-truth labels exist, learn the decision supervised
first (NG-RANSAC / DSAC needed supervised pre-training; RL policy-gradient only as optional fine-tuning).

Features per tracker claim at frame t (no ground truth): z (distance to ensemble mean / sqrt(member variance + r^2)),
front (ensemble-mean depth minus report depth, + = in front), ensemble sd, raw distance, reappearing (claimed now, not
at t-1), frames since last claim (capped 20), tracker jump since its previous report, neighbour consistency (report
displacement minus median displacement of surface neighbours within 2.5 spacings claimed at t-1 and t), share of
neighbours claimed. Label: report within 1 spacing of the truth.
Data: features logged while running today's GRF filter on dev (70 garments, both protocols, TAPNext++ patterned).
Model: MLP 9-32-32-1 (PyTorch), trained per fold. 5-fold CROSS-VALIDATION BY GARMENT: each garment's episodes are
filtered with a model that never saw that garment. Gate: no hand rules; accept a claim iff p(correct) >= THETA = 0.5.
PREDICTION (written before): classifier AUC 0.90–0.95 (vs GRF rule as a classifier ~0.85); learned gate −2% to −4%
on VR-mid and −2% to −5% on VR start vs GRF (30–60% of the oracle headroom).
PASS RULE: >= 3% better on VR-mid (paired Wilcoxon p < 0.05) and VR start not worse -> candidate for the SDK, to be
checked on real RGBench folds (label-free) before adoption.

R3 (added 4 Dec, after R2 failed; written before running): R2's extra accepts were only 70-75% correct and a wrong
acceptance costs more than a right one gains. Two fixes, same features, same folds:
  soft2 / soft4  soft trust: reject only p < 0.2; every accepted observation's noise variance is scaled by (1/p)^k,
                 k = 2 or 4 (needs the enkf "obs_var_scale" hook; off by default). Standard classifier.
  cs3            cost-sensitive training: wrong observations weighted 3x in the loss; hard gate p >= 0.5.
PREDICTION: soft2 −1% to −3%, soft4 −1% to −4%, cs3 −0% to −2% vs GRF on both protocols.
PASS RULE (as R2): >= 3% better on VR-mid (p < 0.05) and VR start not worse. POSITIVE SIGN (user: worth more
experiments): better than GRF on both protocols.
R6 (added 4 Dec, written before running): variants reid (hard gate p >= 0.5) and reid_soft2 add the two appearance
features (ncc_query, ncc_prev; rl_reid_features.py). Separation check (46 garments): appearance AUC 0.82/0.85 vs forecast
0.63/0.65 for z 1–3, 0.60/0.74 vs 0.59/0.58 for z 3–6.
PREDICTION: reid −1% to −3% vs GRF on both protocols; reid_soft2 similar or better.
POSITIVE SIGN: better than GRF on both protocols. PASS RULE as R2.
Usage: python -I studies/rl_learned_gate.py collect <vr_mid|vr_start> | train [cs3|reid] | run <vr_mid|vr_start> [variant] | table
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import numpy as np
import torch
import step4_layers as S4
from perception.filters import observe

OUT = os.path.join(ROOT, "studies", "results", "rl_learned_gate.json")
DATA = os.path.join(ROOT, "studies", "results", "rl_learned_gate")
NF = 9
THETA = 0.5
NB_R = 2.5

_orig_init, _orig_call = observe.Replay.__init__, observe.Replay.__call__


def _init(self, ep, params=None, D=None, r_obs=0.1):
    _orig_init(self, ep, params, D, r_obs)
    p = params or {}
    self.gate_model = p.get("learned_gate")           # path to a trained model (None = no learned gate)
    self.log_features = bool(p.get("log_features"))
    self.f_prevP = None; self.f_prevraw = np.zeros(len(self.V[0]), bool); self.f_last_t = np.full(len(self.V[0]), -99)
    self.f_log = []
    self.f_net = None
    self.soft_k = float(p.get("soft_k", 0.0)); self.reject_below = float(p.get("reject_below", 0.2))
    self.reid = None
    if p.get("reid"):                                   # R6: forecast-independent appearance features (rl_reid_features.py)
        prot = "start" if ep.t0 == 0 else "mid"
        R = np.load(os.path.join(ROOT, "studies", "results", "rl_reid", f"{ep.name}.npz"))
        self.reid = (R[f"ncc_query_{prot}"], R[f"ncc_prev_{prot}"])
    if self.gate_model:
        self.f_net = load_net(self.gate_model)


def features(self, t, ens, P, raw):
    """(Q, NF) features for every claim (rows for unclaimed points are unused)."""
    m = ens.mean(0); var = ens.var(0, ddof=1).mean(-1)
    sd = np.sqrt(var + self.r2)
    dist = np.linalg.norm(np.nan_to_num(P) - m, axis=1)
    z = dist / sd
    front = m[:, 2] - np.nan_to_num(P[:, 2], nan=m[:, 2])
    reap = raw & ~self.f_prevraw
    since = np.minimum(t - self.f_last_t, 20).astype(float)
    jump = np.zeros(len(P)); cons = np.zeros(len(P)); nshare = np.zeros(len(P))
    if self.f_prevP is not None:
        both = raw & self.f_prevraw
        disp = np.where(both[:, None], np.nan_to_num(P) - np.nan_to_num(self.f_prevP), np.nan)
        jump = np.where(both, np.linalg.norm(np.nan_to_num(disp), axis=1), 0.0)
        if self.Dsurf is not None:
            Dn = (self.Dsurf <= NB_R) & ~np.eye(len(P), dtype=bool)
            for i in np.flatnonzero(raw):
                nb = np.flatnonzero(Dn[i])
                if len(nb):
                    nshare[i] = raw[nb].mean()
                    nbb = nb[both[nb]]
                    if len(nbb) and both[i]:
                        cons[i] = np.linalg.norm(disp[i] - np.median(disp[nbb], axis=0))
    F = np.stack([z, front, np.sqrt(var), dist, reap.astype(float), since, jump, cons, nshare], 1)
    if getattr(self, "reid", None) is not None:
        k = t - self.ep.t0
        F = np.c_[F, self.reid[0][k], self.reid[1][k]]
    return F


def _call(self, t, ens, trans):
    k = t - self.ep.t0
    P = self.P[k].astype(np.float64); raw = self.V[k].astype(bool) & np.isfinite(P[:, 0])
    F = features(self, t, ens, P, raw) if (self.log_features or self.f_net is not None) else None
    if self.log_features:
        err = np.linalg.norm(np.nan_to_num(P) - self.ep.X[t], axis=1)
        idx = np.flatnonzero(raw)
        self.f_log.append(np.c_[F[idx], (err[idx] < 1.0).astype(float)])
    v, Zt = _orig_call(self, t, ens, trans)
    if self.f_net is not None:
        with torch.no_grad():
            p = torch.sigmoid(self.f_net(torch.as_tensor(F, dtype=torch.float32))).numpy()[:, 0]
        k_soft = float(getattr(self, "soft_k", 0.0))
        v = raw & (p >= (getattr(self, "reject_below", 0.2) if k_soft > 0 else THETA))
        Zt = np.where(v[:, None], P, np.nan)
        self.prev_v = v.copy()
        if k_soft > 0:
            self.f_prevraw = raw.copy(); self.f_last_t = np.where(raw, t, self.f_last_t)
            self.f_prevP = np.where(raw[:, None], P, self.f_prevP if self.f_prevP is not None else np.nan)
            return v, Zt, None, {"obs_var_scale": (1.0 / np.maximum(p, 1e-3)) ** k_soft}
    self.f_prevraw = raw.copy(); self.f_last_t = np.where(raw, t, self.f_last_t)
    self.f_prevP = np.where(raw[:, None], P, self.f_prevP if self.f_prevP is not None else np.nan)
    return v, Zt


observe.Replay.__init__, observe.Replay.__call__ = _init, _call


class Net(torch.nn.Module):
    def __init__(self, mu, sd):
        super().__init__()
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32)); self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32))
        self.f = torch.nn.Sequential(torch.nn.Linear(len(mu), 32), torch.nn.ReLU(), torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))

    def forward(self, x):
        return self.f((x - self.mu) / self.sd)


def load_net(path):
    sd = torch.load(path, map_location="cpu")
    n = Net(sd["mu"].numpy(), sd["sd"].numpy()); n.load_state_dict(sd); n.eval()
    return n


def base(ds):
    return S4.configs()[(ds, "TAPNext++ + sceptical")]


def folds():
    """5 folds of dev garments (episode indices 0..69), fixed."""
    rng = np.random.default_rng(7); e = rng.permutation(70)
    return [sorted(e[k::5].tolist()) for k in range(5)]


def cmd_collect(ds):
    from perception.harness.runner import run
    os.makedirs(DATA, exist_ok=True)
    fn = os.path.join(DATA, f"features_{ds}.npz")
    if os.path.exists(fn):
        print("exists", fn); return
    cfg = dataclasses.replace(base(ds), name=f"rlgate_collect_{ds}", obs_params={**base(ds).obs_params, "log_features": True})
    logs = {}
    orig = observe.Replay.summary

    def summ(self):
        logs[self.ep.name] = np.concatenate(self.f_log) if self.f_log else np.zeros((0, NF + 1))
        return orig(self)
    observe.Replay.summary = summ
    rows, _ = run(cfg)[:2]
    observe.Replay.summary = orig
    name2ep = {r["episode_name"]: r["episode"] for r in rows}
    out = {f"ep{name2ep[n]}": a for n, a in logs.items() if n in name2ep}
    np.savez_compressed(fn, **out)
    print(f"collected {sum(len(a) for a in out.values())} claims from {len(out)} episodes ({ds})", flush=True)


def auc(y, s):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def reid_join(ds):
    """Logged GRF claims (9 features + label) joined with the appearance features, same claim order."""
    import rl_reid_check as RC
    from perception.data import vr
    prot = "mid" if ds == "vr_mid" else "start"
    d = vr.load("dev"); F = dict(np.load(os.path.join(DATA, f"features_{ds}.npz"))); out = {}
    for e in range(len(d["X"])):
        key, name = f"ep{e}", str(d["names"][e])
        R = np.load(os.path.join(RC.REID, f"{name}.npz"))
        obs = np.load(os.path.join(RC.STEP2, f"tapnextpp__{name}__pattern__{prot}_obs.npz"))
        P, V = obs["P"].astype(np.float64), obs["vis"].astype(bool)
        q, pv = R[f"ncc_query_{prot}"], R[f"ncc_prev_{prot}"]
        nq = np.concatenate([q[k, np.flatnonzero(V[k] & np.isfinite(P[k, :, 0]))] for k in range(1, len(V))])
        npv = np.concatenate([pv[k, np.flatnonzero(V[k] & np.isfinite(P[k, :, 0]))] for k in range(1, len(V))])
        A = F[key]
        assert len(A) == len(nq), name
        out[key] = np.c_[A[:, :NF], nq, npv, A[:, NF]]
    return out


def cmd_train(variant=""):
    w_bad = 3.0 if variant == "cs3" else 1.0
    sfx = f"_{variant}" if variant else ""
    D = ({ds: reid_join(ds) for ds in ("vr_mid", "vr_start")} if variant == "reid"
         else {ds: dict(np.load(os.path.join(DATA, f"features_{ds}.npz"))) for ds in ("vr_mid", "vr_start")})
    nf = NF + 2 if variant == "reid" else NF
    res = {}
    for k, test in enumerate(folds()):
        tr = np.concatenate([a for ds in D for e, a in D[ds].items() if int(e[2:]) not in test])
        te = np.concatenate([a for ds in D for e, a in D[ds].items() if int(e[2:]) in test])
        X, y = tr[:, :nf], tr[:, nf]
        torch.manual_seed(k)
        net = Net(X.mean(0), X.std(0) + 1e-6)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        Xt, yt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)[:, None]
        for ep_ in range(30):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), 4096):
                b = perm[i:i + 4096]
                wts = torch.where(yt[b] > 0.5, 1.0, w_bad)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xt[b]), yt[b], weight=wts)
                opt.zero_grad(); loss.backward(); opt.step()
        torch.save(net.state_dict(), os.path.join(DATA, f"gate_fold{k}{sfx}.pt"))
        with torch.no_grad():
            s = torch.sigmoid(net(torch.as_tensor(te[:, :nf], dtype=torch.float32))).numpy()[:, 0]
        yte = te[:, nf].astype(int)
        res[f"fold{k}"] = dict(n_train=int(len(tr)), n_test=int(len(te)), good_share=float(yte.mean()), auc=auc(yte, s),
                               auc_z_rule=auc(yte, -te[:, 0]), acc_at_theta=float(((s >= THETA) == yte).mean()),
                               accept_share=float((s >= THETA).mean()), precision=float(yte[s >= THETA].mean()))
        print(k, json.dumps(res[f"fold{k}"]), flush=True)
    all_ = json.load(open(OUT)) if os.path.exists(OUT) else {}
    all_["classifier" + sfx] = res
    json.dump(all_, open(OUT, "w"), indent=1)


VARIANTS = {"": dict(model="", extra={}), "soft2": dict(model="", extra={"soft_k": 2.0}),
            "soft4": dict(model="", extra={"soft_k": 4.0}), "cs3": dict(model="_cs3", extra={}),
            "reid": dict(model="_reid", extra={"reid": True}), "reid_soft2": dict(model="_reid", extra={"reid": True, "soft_k": 2.0})}


def gate_configs(ds, variant=""):
    v = VARIANTS[variant]; tag = f"_{variant}" if variant else ""
    return [dataclasses.replace(base(ds), name=f"rlgate_learned{tag}_f{k}_{ds}", episodes=f,
                                obs_params={**base(ds).obs_params, "gate_k": 0.0, "front": 0.0,
                                            "learned_gate": os.path.join(DATA, f"gate_fold{k}{v['model']}.pt"), **v["extra"]})
            for k, f in enumerate(folds())]


def cmd_run(ds, variants=("",)):
    from perception.harness.runner import run
    from perception.harness import store
    for cfg in [c for v in variants for c in gate_configs(ds, v)]:
        d = store.run_dir(cfg)
        if not (d / "meta.json").exists():
            rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
        print(f"done {cfg.name}", flush=True)


def cmd_table():
    from scipy.stats import wilcoxon
    import phase4_pilot as P
    all_ = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for ds, variant in [(d_, v_) for d_ in ("vr_mid", "vr_start") for v_ in VARIANTS]:
        b = {r["episode"]: r["err_hidden"] for r in P.load(base(ds))[0]}
        a = {}
        for cfg in gate_configs(ds, variant):
            try:
                x = P.load(cfg)
                if x and x[0] is not None:
                    a.update({r["episode"]: r for r in x[0]})
            except Exception:
                pass
        k = sorted(set(a) & set(b))
        if len(k) < 10:
            print(ds, "only", len(k)); continue
        x = np.array([a[e]["err_hidden"] for e in k]); y = np.array([b[e] for e in k])
        all_[ds + (f"_{variant}" if variant else "")] = dict(n=len(k), learned=float(np.median(x)), grf=float(np.median(y)), change=float(np.median(x) / np.median(y) - 1),
                        wins=float(np.mean(x < y)), p=float(wilcoxon(x, y).pvalue),
                        obs_share=float(np.mean([a[e].get("replay_obs_share", np.nan) for e in k])))
        print(ds, variant or "hard", json.dumps(all_[ds + (f"_{variant}" if variant else "")]))
    json.dump(all_, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    {"collect": lambda: cmd_collect(sys.argv[2]), "train": lambda: cmd_train(*sys.argv[2:3]),
     "run": lambda: cmd_run(sys.argv[2], tuple(sys.argv[3:]) or ("",)),
     "table": cmd_table}[sys.argv[1]]()
