"""Step 1 (NEXT_STEPS_PLAN.md), variant 1a+1b: "see this frame" (Phase 5d) retrained on all 672 T-shirts (no dev
garments) with TRACKER-LIKE observations instead of clean ones, then judged inside the filter with REAL TAPNext++
output (replay + the sceptical filter "GRF", studies/step2_robust.py).

Observation model during training (rates measured on 60 TRAINING garments, TAPNext++, pattern; never the dev set):
  visible particle:  missed with p_miss; otherwise observed at truth + N(0, sigma^2) per coordinate, except that
                     with p_lost it is observed at a random visible particle 1-3 spacings away (track jumped)
  hidden particle:   with p_false the tracker claims it visible: observed at its own image position on the COVERING
                     layer (x, y of the truth; depth of the visible particle nearest in the image plane) + noise
  20% of training steps get no observations at all (keeps the plain "without" prediction good).
Warm start: experiments/results/pfvr_p5_train_tshirt_nodev.pt (the Step 0 reference), new input weights zero.
Same recipe otherwise (velocity input, input noise 0.05, 5-step unroll, MSE, 20 epochs).

Prediction (written 2 Dec 2026, before training):
  open-loop hidden err5 on VR test windows WITH tracker-like observations: below the plain model by 25-40%
  (Phase 5d clean observations gave -44%).
  dev, real TAPNext++ replay + GRF, vs the same without the see model (0.702 VR-mid x0.5, 0.640 VR start):
  VR-mid -4% to -8%, VR start -2% to -5%.
Pass rule (stop rule agreed 2 Dec): VR-mid <= 0.667 (-5%) at its best noise setting, truth-based coverage not lower
than the reference by more than 0.03, no blow-ups. Otherwise this line stops (second and last round of the idea).

Usage: python -I studies/step1b_see_tracker.py rates | train | run | table
"""
import dataclasses, glob, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import numpy as np

OUT = os.path.join(ROOT, "studies", "results", "step1b_see_tracker.json")
RATES_DIR = os.path.join(ROOT, "studies", "results", "step2_train")
BASE = os.path.join(ROOT, "experiments", "results", "pfvr_p5_train_tshirt_nodev.pt")
MODEL = os.path.join(ROOT, "experiments", "results", "pfvr_s1b_see_tracker.pt")
TRAIN = os.path.join(ROOT, "experiments", "vr", "train_tshirt_big_nodev.npz")
NO_OBS = 0.2


def cmd_rates():
    R = [json.load(open(f)) for f in glob.glob(os.path.join(RATES_DIR, "tapnextpp__*.json"))]
    sm = lambda k: sum(r[k] for r in R)
    err = np.concatenate([np.array(r["err_tracked"]) for r in R])
    good = err[err < 1.0]
    rates = dict(garments=len(R), p_miss=sm("n_missed") / sm("n_vis"), p_lost=sm("n_lost") / sm("n_vis"),
                 p_false=sm("n_false_vis") / sm("n_hid"),
                 sigma=float(np.median(good) / 1.538))            # median of a 3-D Gaussian norm = 1.538 sigma
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res["rates"] = rates; json.dump(res, open(OUT, "w"), indent=1)
    print("tracker error rates (TAPNext++, training garments):", {k: round(v, 4) for k, v in rates.items()})


def tracker_obs(torch, x, Y, VY, rates, training):
    """Tracker-like observation input [seen, z - x] for one step. x: current state (B,N,3); Y, VY: truth at target."""
    B, N, _ = Y.shape
    r = lambda: torch.rand(B, N, device=Y.device)
    z = Y + rates["sigma"] * torch.randn_like(Y)
    seen_v = VY & (r() > rates["p_miss"])
    # jumps: a visible particle 1-3 spacings away (xy), else stay
    dxy = torch.cdist(Y[..., :2], Y[..., :2])                                  # (B,N,N)
    cand = VY[:, None, :] & (dxy >= 1.0) & (dxy <= 3.0)
    pick = torch.where(cand, torch.rand_like(dxy), torch.full_like(dxy, -1.0)).argmax(-1)  # random candidate
    has = cand.any(-1)
    lost = seen_v & has & (r() < rates["p_lost"] / max(1 - rates["p_miss"], 1e-6))
    zj = torch.gather(Y, 1, pick[..., None].expand(-1, -1, 3)) + rates["sigma"] * torch.randn_like(Y)
    z = torch.where(lost[..., None], zj, z)
    # false "visible" claims for hidden particles: the covering layer at the same pixel
    dv = torch.where(VY[:, None, :], dxy, torch.full_like(dxy, 1e9))
    top = dv.argmin(-1); ok = dv.min(-1).values < 1.5
    ztop = torch.gather(Y[..., 2], 1, top)
    false = ~VY & ok & (r() < rates["p_false"])
    zf = torch.stack([Y[..., 0], Y[..., 1], ztop], -1) + rates["sigma"] * torch.randn_like(Y)
    z = torch.where(false[..., None], zf, z)
    seen = seen_v | false
    ob = torch.cat([seen[..., None].float(), torch.where(seen[..., None], z - x, torch.zeros_like(x))], -1)
    if training:
        ob = ob * (torch.rand(B, 1, 1, device=Y.device) > NO_OBS)
    return ob


def cmd_train():
    import torch
    from torch import nn
    from vrf_pipeline import windows_vr, load_vr
    from perception.models.particleformer import PFS, DEV
    import phase5_see as S5
    rates = json.load(open(OUT))["rates"]
    m = PFS(use_vel=True, see=True).to(DEV)
    sd = torch.load(BASE, map_location=DEV)
    w = sd["proj.0.weight"]; sd["proj.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], 4, device=w.device)], 1)
    m.load_state_dict(sd)

    def rollout(m, Pv, C, EE, GF, Y, VY, k=5, observe=True):
        x, xp, out = C, Pv, []
        for j in range(k):
            ob = tracker_obs(torch, x, Y[:, j], VY[:, j], rates, m.training) if observe else None
            dx = m.step(x, EE[:, j], EE[:, j + 1] - EE[:, j], GF[:, j], x - xp, None, ob)
            xp, x = x, x + dx; out.append(x)
        return torch.stack(out, 1)
    S5.rollout = rollout                                   # phase5_see.train uses the module-level rollout
    d = load_vr(TRAIN); tr = windows_vr(d, 1); va = windows_vr(load_vr(os.path.join(ROOT, "experiments", "vr", "val.npz")), 2)
    print(f"training on {len(d['X'])} videos, {len(tr['C'])} windows; rates {rates}", flush=True)
    t0 = time.time(); S5.train(m, tr, va, ckpt=MODEL + ".ckpt"); m.eval(); torch.save(m.state_dict(), MODEL)
    del tr, d
    te = windows_vr(load_vr(os.path.join(ROOT, "experiments", "vr", "test.npz")), 1)
    torch.manual_seed(0); w_obs = S5.hidden_open_loop(m, te, True); wo = S5.hidden_open_loop(m, te, False)
    res = json.load(open(OUT)); res["train"] = dict(minutes=(time.time() - t0) / 60, open_loop_with_tracker_obs=w_obs, open_loop_without=wo)
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"done; open-loop hidden err5 with tracker-like obs {w_obs:.4f}, without {wo:.4f} (reference model 0.3767)", flush=True)


def configs():
    """GRF replay (TAPNext++, pattern) with the see model, at 2 noise settings per protocol, paired with the same
    GRF replay using the reference model."""
    import step2_robust as SR, step0_reference as S0
    out = []
    grf = {ds: c for ds, tag, ref, face, c in SR.configs("pattern") if tag == "GRF"}
    for ds, c in grf.items():
        q_ref = c.q; b_ref = c.hetero_b
        base0 = [x for d_, m_, n_, x in S0.configs() if d_ == ds and m_.startswith("more data") and n_ == "noise current"][0]
        for ntag, f in (("noise current", 1.0), ("noise x0.5", 0.5)):
            q, b = base0.q * f, base0.hetero_b * f
            ref = dataclasses.replace(c, name=f"s1b_ref_{ntag.split()[-1]}_{ds}", q=q, hetero_b=b)
            if abs(q - q_ref) < 1e-12 and abs(b - b_ref) < 1e-12:
                ref = c                                       # the stored GRF run at the reference noise
            new = dataclasses.replace(c, name=f"s1b_see_{ntag.split()[-1]}_{ds}", q=q, hetero_b=b,
                                      model_path=os.path.relpath(MODEL, ROOT).replace("\\", "/"))
            out.append((ds, ntag, ref, new))
    return out


def cmd_run():
    from perception.harness.runner import run
    from perception.harness import store
    for ds, ntag, ref, new in configs():
        for cfg in (ref, new):
            d = store.run_dir(cfg)
            if (d / "meta.json").exists():
                continue
            t0 = time.time(); rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
            print(f"done {cfg.name} median hid={np.median([r['err_hidden'] for r in rows]):.4f} n={len(rows)} ({time.time() - t0:.0f}s)", flush=True)


def cmd_table():
    from scipy.stats import wilcoxon
    import phase4_pilot as P
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for ds, ntag, ref, new in configs():
        a_, b_ = P.load(new), P.load(ref)
        if a_ is None or b_ is None:
            continue
        pa = {r["episode"]: r for r in a_[0]}; pb = {r["episode"]: r for r in b_[0]}
        k = sorted(set(pa) & set(pb))
        a = np.array([pa[e]["err_hidden"] for e in k]); b = np.array([pb[e]["err_hidden"] for e in k])
        tc = lambda p: float(np.nanmean([p[e]["cover95"] for e in k]))
        r = dict(n=len(k), median=float(np.median(a)), ref_median=float(np.median(b)), change=float(np.median(a) / np.median(b) - 1),
                 mean_change=float(a.mean() / b.mean() - 1), wins=float(np.mean(a < b)), p=float(wilcoxon(a, b).pvalue),
                 truth_cover=tc(pa), ref_truth_cover=tc(pb), blowups=int((a > 5).sum()))
        res.setdefault("dev", {}).setdefault(ds, {})[ntag] = r
        print(f"{ds:8s} {ntag:14s} n={r['n']} see+tracker-trained {r['median']:.4f} vs reference {r['ref_median']:.4f} "
              f"({r['change'] * 100:+.1f}%, mean {r['mean_change'] * 100:+.1f}%, wins {r['wins']:.0%}, p={r['p']:.2g})  "
              f"truth coverage {r['truth_cover']:.3f} (ref {r['ref_truth_cover']:.3f})  blow-ups {r['blowups']}")
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    {"rates": cmd_rates, "train": cmd_train, "run": cmd_run, "table": cmd_table}[sys.argv[1]]()
