"""Phase 5d: retrain the VR ParticleFormer to reduce drift of hidden parts.

Diagnostic (studies/diag_layers.py): wrong-layer errors on VR come from gradual drift of hidden particles
(ParticleFormer motion error ~0.2 per step; physics alone is 3x worse and the blend ~= ParticleFormer), and in
60% of wrong-layer cases the whole ensemble agrees on the wrong part. Candidate training changes from the
dynamics research (reports/Learned dynamics for hidden cloth.md):

  retrained baseline : same recipe as the deployed model (5-step unroll, input noise 0.01, MSE, 20 epochs, 161 garments)
  noise 0.05 / 0.1   : input noise closer to the filter's real state uncertainty (model must cope with imperfect states)
  unroll 10          : 10-step self-fed rollouts in training (compounding error)
  hidden-weighted    : loss weight x3 on particles hidden in the target frames (where the filter relies on the model)
  velocity input     : previous frame as input (the deployed model sees only the current positions)

Each model is evaluated open-loop on the test windows and INSIDE the Phase 5 default filter on the VR validation
episodes (paired, same seeds). Resumable: trained models are kept in experiments/results/pfvr_p5_<tag>.pt.
Usage: python -I studies/phase5_dynamics.py
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import numpy as np
import torch
from torch import nn
from vrf_pipeline import windows_vr, load_vr
from pf_sim import PFS, DEV, evaluate
import phase5_under_surface as U
import phase4_pilot as P
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "phase5_dynamics.json")
VR = os.path.join(ROOT, "experiments", "vr")
VARIANTS = [
    ("deployed model (original)", dict(path="experiments/results/pfvr_faith_mse.pt")),
    ("retrained baseline", dict()),
    ("noise 0.05", dict(noise=0.05)),
    ("noise 0.1", dict(noise=0.1)),
    ("unroll 10, noise 0.05", dict(noise=0.05, k=10)),
    ("hidden-weighted, noise 0.05", dict(noise=0.05, hidden_w=3.0)),
    ("velocity input, noise 0.05", dict(noise=0.05, use_vel=True)),
    ("velocity input, noise 0.1", dict(noise=0.1, use_vel=True)),          # follow-up: combine the two best changes
]
EPS = {"vr_start": list(range(8)), "vr_mid": list(range(8))}


def train(model, tr, va, k=5, noise=0.01, hidden_w=1.0, epochs=20, bs=64, lr=1e-3, seed=0):
    """Same as experiments/pf_sim.train (AdamW + one-cycle, best validation checkpoint), plus unroll length k and
    an optional extra weight on particles hidden in the target frames."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(tr["C"]); steps = epochs * ((n + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    best, state = 1e9, None
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n); t0 = time.time()
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            Pv, C, EE, GF, Y, VY = [tr[key][idx].to(DEV) for key in ("Pv", "C", "EE", "GF", "Y", "VY")]
            nz = noise * torch.randn_like(C)
            pred = model.rollout(Pv + nz, C + nz, EE, GF, k=k)
            se = ((pred - Y) ** 2).sum(-1)                                   # (B, k, N)
            w = torch.where(VY, 1.0, hidden_w) if hidden_w != 1.0 else 1.0
            loss = (se * w).mean() if hidden_w != 1.0 else se.mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
        model.eval()
        with torch.no_grad():
            vl = []
            for j in range(0, len(va["C"]), 512):
                b = [va[key][j:j + 512].to(DEV) for key in ("Pv", "C", "EE", "GF", "Y")]
                vl.append((model.rollout(*b[:4], k=b[4].shape[1]) - b[4]).norm(dim=-1).mean().item())
            vl = float(np.mean(vl))
        if vl < best:
            best, state = vl, {kk: v.clone() for kk, v in model.state_dict().items()}
        print(f"  ep {ep:2d} loss {loss.item():.4f} val_err(5-step mean) {vl:.4f}  {time.time() - t0:.0f}s", flush=True)
    model.load_state_dict(state)
    return model


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    tr_all = load_vr(os.path.join(VR, "train.npz"))
    va = windows_vr(load_vr(os.path.join(VR, "val.npz")), 2)
    te = windows_vr(load_vr(os.path.join(VR, "test.npz")), 1)
    wins = {}
    for tag, opt in VARIANTS:
        R = res.setdefault(tag, {})
        slug = tag.replace(" ", "_").replace(",", "").replace(".", "")
        path = os.path.join(ROOT, opt["path"]) if "path" in opt else os.path.join(ROOT, "experiments", "results", f"pfvr_p5_{slug}.pt")
        use_vel = opt.get("use_vel", False)
        if not os.path.exists(path):
            k = opt.get("k", 5)
            if k not in wins:
                wins[k] = windows_vr(tr_all, 1, k=k)
            print(f"[{tag}] training on {len(wins[k]['C'])} windows (unroll {k})", flush=True)
            t0 = time.time()
            m = PFS(use_vel=use_vel).to(DEV)
            train(m, wins[k], va, k=k, noise=opt.get("noise", 0.01), hidden_w=opt.get("hidden_w", 1.0))
            m.eval(); torch.save(m.state_dict(), path)
            R["train_minutes"] = (time.time() - t0) / 60
        if "open_loop" not in R:
            m = PFS(use_vel=use_vel).to(DEV); m.load_state_dict(torch.load(path, map_location=DEV)); m.eval()
            R["open_loop"] = {kk: float(v) for kk, v in evaluate(lambda *a: m.rollout(*a), te, gpu=True).items()}
        for ds, eps in EPS.items():
            if ds in R:
                continue
            base = dataclasses.replace(U.phase5_default(ds), name=f"p5d_{ds}", split="val", episodes=eps)
            cfg = dataclasses.replace(base, model_path=os.path.relpath(path, ROOT).replace("\\", "/"), model_use_vel=use_vel)
            d = store.run_dir(cfg)
            rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
            _, cal = P.load(cfg)
            R[ds] = dict(median=float(np.median([r["err_hidden"] for r in rows])), mean=float(np.mean([r["err_hidden"] for r in rows])),
                         cov95=cal["coverage"]["95%"], per_episode={int(r["episode"]): r["err_hidden"] for r in rows})
        json.dump(res, open(OUT, "w"), indent=1)
        ol = R["open_loop"]
        print(f"[{tag:28s}] open-loop hid_err5 {ol['hid_err5']:.4f} | in filter (validation): VR start {R['vr_start']['median']:.4f} "
              f"(cov95 {R['vr_start']['cov95']:.2f})  VR mid {R['vr_mid']['median']:.4f} (cov95 {R['vr_mid']['cov95']:.2f})", flush=True)
    print("DYNAMICS STUDY COMPLETE")


if __name__ == "__main__":
    main()
