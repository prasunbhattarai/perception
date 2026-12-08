"""Stage 2 (reports/Sim pick-place for hidden cloth - plan.md): a motion model that outputs a RANGE of outcomes.

Model: PFS (velocity input) with stoch=True: a fresh N(0, I) 4-vector per sample and step is appended to every
particle token, so each ensemble member draws its own outcome (perception/models/particleformer.py).
Loss: energy score with M=2 samples, per particle and unroll step:  ES = mean|X_m - y| - 0.5 |X_1 - X_2|
(a proper scoring rule: rewards a correct spread, not only a correct mean). 5-step unroll, input noise 0.05,
20 epochs, best checkpoint on the VR validation energy score. Same VR data as the reference model.

Arms:
  A   reference deterministic model (experiments/results/pfvr_p5_train_tshirt_nodev.pt)
  S1  stochastic model, VR only (672 garments)            -> effect of the loss alone
  S2  stochastic model, VR + simulated perturbed repeats  -> effect of outcome-spread data
Simulated repeats (experiments/cloth_sim.py, as studies/stage1_spread.py, condition 'all'): N_START once-folded
starts x REPS repeats of one pick-place with perturbed hidden state, grasp, material and action; frames from the
3 settle frames to the end of the action; windows every SIM_STRIDE frames; second VR hand parked.

Evaluation: full tracker (TAPNext++ + sceptical gate, dev 70 garments, VR-mid and VR start). Configs:
A at current noise; S1 and S2 at current noise and at process noise x0.5 (q and growth b, as Step 0), since the model
now supplies its own spread. Hidden error per garment, wrong-layer rate (studies/step4_layers.py rule), truth-based
95% coverage. torch is seeded per episode so runs are repeatable.
RULE (plan, written before): an arm wins if, at one noise setting chosen on VR-mid, VR-mid wrong-layer rate is >= 10%
lower than A AND VR-mid hidden error (median over garments) >= 3% lower with paired Wilcoxon p < 0.05, VR start
not worse by more than 2%, and coverage not lower by more than 0.03.
PREDICTION: S1 within +-3% of A; S2 hidden -1 to -4%, wrong-layer -5 to -10% (most likely below the bar,
because 2a showed members already cover the grasp point).

Usage: python -I studies/stage2_spread.py data | train S1 | train S2 | eval | all   (each stage resumable)
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studies"), os.path.join(ROOT, "experiments")):
    sys.path.insert(0, p)
import numpy as np

RES = os.path.join(ROOT, "studies", "results")
SIMD = os.path.join(RES, "stage2_simrep.npz")
OUT = os.path.join(RES, "stage2.json")
MODEL = {"A": os.path.join(ROOT, "experiments", "results", "pfvr_p5_train_tshirt_nodev.pt"),
         "S1": os.path.join(ROOT, "experiments", "results", "pfvr_stage2_S1_es.pt"),
         "S2": os.path.join(ROOT, "experiments", "results", "pfvr_stage2_S2_es_sim.pt")}
N_START, REPS, SIM_STRIDE, K = 300, 8, 4, 5


# ------------------------------------------------------------------ simulated perturbed repeats
def make_sim():
    import cloth_sim as C
    import stage1_spread as S1
    if os.path.exists(SIMD):
        return
    Xs, Gs, Hs = [], [], []; t0 = time.time()
    for s in range(N_START):
        rng = np.random.default_rng([23, s]); x0, v0, a = S1.make_start(rng)
        for r in range(REPS):
            X, G, H = [], [], []
            orig = C.Sim.step_frame

            def rec(self, g, _o=orig):
                _o(self, g); X.append(self.x.copy()); G.append(self.grip.copy() if self.grip is not None else np.full(3, np.nan)); H.append(self.held)
            C.Sim.step_frame = rec
            try:
                S1.repeat(x0, v0, a, "all", np.random.default_rng([23, s, r]))
            finally:
                C.Sim.step_frame = orig
            Xs.append(np.array(X, np.float32)); Gs.append(np.array(G, np.float32)); Hs.append(np.array(H))
        if (s + 1) % 25 == 0:
            print(f"sim starts {s + 1}/{N_START}, {time.time() - t0:.0f} s", flush=True)
    lens = np.array([len(x) for x in Xs]); T = lens.max()
    pad = lambda a, f: np.concatenate([a, np.repeat(a[-1:] if f is None else np.full_like(a[-1:], f), T - len(a), 0)])
    np.savez_compressed(SIMD + ".tmp.npz", X=np.stack([pad(x, None) for x in Xs]), G=np.stack([pad(g, None) for g in Gs]),
                        H=np.stack([pad(h, -1) for h in Hs]), length=lens)
    os.replace(SIMD + ".tmp.npz", SIMD)


def sim_windows():
    import torch
    import cloth_sim as C
    d = np.load(SIMD); far = np.argwhere(np.triu(C.HOPS >= 4))
    d = {k: d[k] for k in ("X", "G", "H", "length")}                # read once (npz re-reads the whole array per access)
    Pv, Cc, EE, GF, Y, VY, FOLD = [], [], [], [], [], [], []
    for e in range(len(d["X"])):
        L = int(d["length"][e]); X, G, H = d["X"][e][:L], d["G"][e][:L].copy(), d["H"][e][:L]
        park = X[0].mean(0) + np.array([0, 0, -10.0], np.float32); last = park
        for t in range(L):                                       # park the gripper while not holding (as VR / pf_sim)
            if np.isnan(G[t]).any(): G[t] = last
            else: last = G[t]
        for t in range(1, L - K, SIM_STRIDE):
            Pv.append(X[t - 1]); Cc.append(X[t]); Y.append(X[t + 1:t + 1 + K])
            EE.append(np.stack([G[t:t + K + 1], np.repeat(park[None], K + 1, 0)], 1))
            GF.append(np.stack([(H[t + 1:t + 1 + K] >= 0).astype(np.float32), np.zeros(K, np.float32)], 1))
            VY.append(np.ones((K, X.shape[1]), bool))
            FOLD.append(np.linalg.norm(X[t, far[:, 0]] - X[t, far[:, 1]], axis=1).min() < 1.0)
    T = lambda a, dt=torch.float32: torch.tensor(np.stack(a), dtype=dt)
    return dict(Pv=T(Pv), C=T(Cc), EE=T(EE), GF=T(GF), Y=T(Y), VY=T(VY, torch.bool), FOLD=T(FOLD, torch.bool))


# ------------------------------------------------------------------ training (energy score)
def energy(model, Pv, C, EE, GF, Y, noise=0.0):
    import torch
    B = len(C)
    rep = lambda a: torch.cat([a, a])
    nz = noise * torch.randn_like(C)
    pred = model.rollout(rep(Pv + nz), rep(C + nz), rep(EE), rep(GF))          # (2B, k, N, 3), independent draws
    p1, p2 = pred[:B], pred[B:]
    return ((p1 - Y).norm(dim=-1) + (p2 - Y).norm(dim=-1)).mean() / 2 - 0.5 * (p1 - p2).norm(dim=-1).mean(), p1, p2


def train_arm(arm, epochs=20, bs=64, lr=1e-3, noise=0.05, seed=0):
    import torch, torch.nn as nn
    from vrf_pipeline import windows_vr, load_vr
    from perception.models.particleformer import PFS, DEV
    if os.path.exists(MODEL[arm]):
        print(f"arm {arm}: model exists"); return
    VR = os.path.join(ROOT, "experiments", "vr")
    tr = windows_vr(load_vr(os.path.join(VR, "train_tshirt_big_nodev.npz")), 1)
    va = windows_vr(load_vr(os.path.join(VR, "val.npz")), 2)
    n_vr = len(tr["C"]); n_sim = 0
    if arm == "S2":
        sim = sim_windows(); n_sim = len(sim["C"]); tr = {k: torch.cat([tr[k], sim[k]]) for k in tr}; del sim
    print(f"arm {arm}: {n_vr} VR + {n_sim} simulated windows", flush=True)
    torch.manual_seed(seed)
    m = PFS(use_vel=True, stoch=True).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    n = len(tr["C"]); steps = epochs * ((n + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    best, state, t00 = 1e9, None, time.time()
    keys = ("Pv", "C", "EE", "GF", "Y"); CK = MODEL[arm] + ".ckpt"; ep0 = 0
    if os.path.exists(CK):                                             # resume after a crash / killed session
        ck = torch.load(CK, map_location=DEV, weights_only=False)
        m.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"])
        best, state, ep0 = ck["best"], ck["state"], ck["ep"] + 1
        torch.set_rng_state(ck["rng"]); torch.cuda.set_rng_state(ck["cuda_rng"]) if torch.cuda.is_available() else None
        print(f"arm {arm}: resumed after epoch {ck['ep']}", flush=True)
    for ep in range(ep0, epochs):
        m.train(); perm = torch.randperm(n); t0 = time.time()
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss, _, _ = energy(m, *[tr[k][idx].to(DEV) for k in keys], noise=noise)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        m.eval(); vs, ve, vsp = [], [], []
        with torch.no_grad():
            torch.manual_seed(1234)
            for j in range(0, len(va["C"]), 256):
                b = [va[k][j:j + 256].to(DEV) for k in keys]
                es, p1, p2 = energy(m, *b)
                vs.append(es.item()); ve.append(((p1 + p2) / 2 - b[4]).norm(dim=-1).mean().item()); vsp.append((p1 - p2).norm(dim=-1).mean().item())
        v = float(np.mean(vs))
        if v < best:
            best, state = v, {kk: t.clone() for kk, t in m.state_dict().items()}
        torch.save(dict(ep=ep, model=m.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), best=best, state=state,
                        rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None), CK + ".tmp")
        os.replace(CK + ".tmp", CK)
        print(f"  ep {ep:2d} loss {loss.item():.4f} val energy {v:.4f}  mean-of-2 err {np.mean(ve):.4f}  spread {np.mean(vsp):.4f}  {time.time() - t0:.0f}s", flush=True)
    m.load_state_dict(state); torch.save(m.state_dict(), MODEL[arm] + ".tmp"); os.replace(MODEL[arm] + ".tmp", MODEL[arm])
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res.setdefault("train", {})[arm] = dict(vr_windows=n_vr, sim_windows=n_sim, minutes=(time.time() - t00) / 60, best_val_energy=best)
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"arm {arm}: trained in {(time.time() - t00) / 60:.0f} min", flush=True)


# ------------------------------------------------------------------ evaluation in the tracker
def evaluate(arms=("S1", "S2")):
    import torch
    from scipy.stats import wilcoxon
    from perception.data import vr
    from perception.harness.runner import run
    import step4_layers as S4
    d = vr.load("dev"); orig = vr.build; WRONG = 3.0
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}; E = res.setdefault("eval", {})
    acc = {}

    def build(dd, e, protocol, rng):
        ep = orig(dd, e, protocol, rng)
        if ep is None:
            return None
        torch.manual_seed(1000 + e)
        nodes = np.asarray(ep.meta["nodes"]); Xf = dd["X"][e].astype(np.float64); Ds = dd["geo"][e].astype(np.float64)

        def inspect(t, ens):
            hid = np.flatnonzero(~ep.V[t])
            if not len(hid):
                return
            gi = nodes[hid]; m = ens[:, hid].mean(0); own = np.linalg.norm(m - Xf[t][gi], axis=1)
            dm = np.linalg.norm(m[:, None] - Xf[t][None], axis=-1); k = dm.argmin(1)
            acc.setdefault("wl", []).append((Ds[gi, k] > WRONG) & (dm.min(1) < own))
        ep.meta["inspect"] = inspect
        return ep
    vr.build = build
    for (ds, tag), cfg in S4.configs().items():
        if tag != "TAPNext++ + sceptical":
            continue
        per = {}
        for arm, nf in (("A", 1.0), ("S1", 1.0), ("S1", 0.5), ("S2", 1.0), ("S2", 0.5)):
            key = f"{arm} noise x{nf}"
            if arm != "A" and (arm not in arms or not os.path.exists(MODEL[arm])):
                continue
            if key in E.get(ds, {}) and "per_garment" in E[ds][key]:
                per[key] = np.array(E[ds][key]["per_garment"]); continue
            acc.clear()
            c = dataclasses.replace(cfg, name=f"st2_{arm}_n{nf}_{ds}", model_path=os.path.relpath(MODEL[arm], ROOT).replace("\\", "/"),
                                    q=cfg.q * nf, hetero_b=cfg.hetero_b * nf, episodes=list(range(70)))
            rows, _ = run(c, data=d)
            per[key] = np.array([r["err_hidden"] for r in rows])
            wl = np.concatenate(acc["wl"])
            cov95 = [r["cover95"] for r in rows if r.get("cover95") == r.get("cover95")]       # truth-based, NaN dropped
            E.setdefault(ds, {})[key] = dict(median_hidden=float(np.median(per[key])), wrong_layer=float(wl.mean()),
                                            cover95=float(np.mean(cov95)) if cov95 else None, per_garment=per[key].tolist())
            print(f"{ds} {key:16s}: median hidden {np.median(per[key]):.4f}  wrong layer {wl.mean():.1%}  "
                  f"cover95 {E[ds][key]['cover95']}", flush=True)
            json.dump(res, open(OUT, "w"), indent=1)
        a = per["A noise x1.0"]
        for key in per:
            if key.startswith("A"):
                continue
            rel = np.median(per[key]) / np.median(a) - 1; p = float(wilcoxon(per[key], a).pvalue)
            wlr = E[ds][key]["wrong_layer"] / E[ds]["A noise x1.0"]["wrong_layer"] - 1
            E[ds][key].update(vs_A=float(rel), p=p, wrong_layer_vs_A=float(wlr), better_on=float(np.mean(per[key] < a)))
            print(f"{ds} {key:16s} vs A: hidden {rel:+.1%} (p={p:.3g}, better on {np.mean(per[key] < a):.0%}), wrong layer {wlr:+.1%}", flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    vr.build = orig
    for arm in [a for a in ("S1", "S2") if any(k.startswith(a) for k in E["vr_mid"])]:
        best = min((k for k in E["vr_mid"] if k.startswith(arm)), key=lambda k: E["vr_mid"][k]["median_hidden"])
        m, s = E["vr_mid"][best], E["vr_start"][best]; ca, cb = E["vr_mid"]["A noise x1.0"]["cover95"], m["cover95"]
        win = (m["wrong_layer_vs_A"] <= -0.10 and m["vs_A"] <= -0.03 and m["p"] < 0.05 and s["vs_A"] <= 0.02
               and (ca is None or cb is None or cb >= ca - 0.03))
        E[f"verdict_{arm}"] = dict(setting=best, verdict="WIN" if win else "NO WIN")
        print(f"RULE {arm} ({best}): VR-mid hidden {m['vs_A']:+.1%} (p={m['p']:.3g}), wrong layer {m['wrong_layer_vs_A']:+.1%}, "
              f"VR start {s['vs_A']:+.1%} -> {'WIN' if win else 'NO WIN'}")
    json.dump(res, open(OUT, "w"), indent=1)
    print("STAGE 2 COMPLETE")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("data", "all"):
        make_sim()
    if cmd == "train":
        train_arm(sys.argv[2])
    if cmd == "all":
        train_arm("S1"); train_arm("S2")
    if cmd in ("eval", "all"):
        evaluate(tuple(sys.argv[2].split(",")) if cmd == "eval" and len(sys.argv) > 2 else ("S1", "S2"))
