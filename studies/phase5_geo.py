"""Phase 5d step 3: surface-aware (geodesic) attention for ParticleFormer, against wrong-layer drift.

The velocity-input model (current default) still attends by 3-D position, so two layers of a fold that touch in
3-D mix. Here every attention head gets a learned penalty -alpha_h * g_ij on particle pairs that are far apart
ALONG the cloth (template geodesic; perception/models/particleformer.PFS(geo=True)). Same recipe as the
default otherwise (velocity input, input noise 0.05, 5-step unroll, MSE, 20 epochs).

Evaluated open-loop on the test windows and inside the current default filter on validation (sim 0-11, VR start
0-7, VR-mid 0-7), paired with the velocity model's stored validation runs (same seeds).
Resumable: models in experiments/results/pf{sim,vr}_p5_geo.pt.   Usage: python -I studies/phase5_geo.py
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import numpy as np
import torch
from torch import nn
from perception.models.particleformer import PFS, DEV
import vrf_pipeline as V
import pf_sim as S
import phase5_retune as RT
import phase4_pilot as P
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "phase5_geo.json")
RES = os.path.join(ROOT, "experiments", "results")
EPS = {"sim": list(range(12)), "vr_start": list(range(8)), "vr_mid": list(range(8))}
REF = {"sim": ("phase5_dynamics_sim.json", "velocity input, noise 0.05", "sim"),
       "vr_start": ("phase5_dynamics.json", "velocity input, noise 0.05", "vr_start"),
       "vr_mid": ("phase5_dynamics.json", "velocity input, noise 0.05", "vr_mid")}


def clean_geo(g):
    g = g.astype(np.float32).copy()
    fin = np.isfinite(g)
    g[~fin] = g[fin].max()
    return g


def vr_windows(d, stride, k=5):
    """vrf_pipeline.windows_vr + the episode index of each window (to look up its garment's geodesics)."""
    W = V.windows_vr(d, stride, k=k)
    ep = []
    for e in range(len(d["X"])):
        ep += [e] * len(range(1, d["length"][e] - k, stride))
    W["ep"] = torch.tensor(ep)
    assert len(W["ep"]) == len(W["C"])
    W["G"] = torch.tensor(np.stack([clean_geo(g) for g in d["geo"]]))       # (E, N, N)
    return W


def sim_windows(path, stride):
    W = S.load_windows(path, stride)
    ij = np.stack(np.meshgrid(np.arange(15), np.arange(15), indexing="ij"), -1).reshape(-1, 2).astype(np.float32)
    W["ep"] = torch.zeros(len(W["C"]), dtype=torch.long)
    W["G"] = torch.tensor(np.linalg.norm(ij[:, None] - ij[None], axis=-1))[None]   # grid template: rest distance
    return W


def geo_of(W, idx):
    return W["G"].to(DEV)[W["ep"][idx].to(DEV)]


def train(model, tr, va, k=5, noise=0.05, epochs=20, bs=64, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(tr["C"]); steps = epochs * ((n + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    best, state = 1e9, None
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n); t0 = time.time()
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            Pv, C, EE, GF, Y = [tr[key][idx].to(DEV) for key in ("Pv", "C", "EE", "GF", "Y")]
            nz = noise * torch.randn_like(C)
            loss = ((model.rollout(Pv + nz, C + nz, EE, GF, k=k, Gd=geo_of(tr, idx)) - Y) ** 2).sum(-1).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
        model.eval(); vl = []
        with torch.no_grad():
            for j in range(0, len(va["C"]), 256):
                idx = torch.arange(j, min(j + 256, len(va["C"])))
                b = [va[key][idx].to(DEV) for key in ("Pv", "C", "EE", "GF", "Y")]
                vl.append((model.rollout(*b[:4], k=b[4].shape[1], Gd=geo_of(va, idx)) - b[4]).norm(dim=-1).mean().item())
        vl = float(np.mean(vl))
        if vl < best:
            best, state = vl, {kk: v.clone() for kk, v in model.state_dict().items()}
        a = nn.functional.softplus(model.geo_raw).detach().cpu().numpy().round(3)
        print(f"  ep {ep:2d} loss {loss.item():.4f} val_err(5-step mean) {vl:.4f}  alpha {a}  {time.time() - t0:.0f}s", flush=True)
    model.load_state_dict(state)
    return model


@torch.no_grad()
def open_loop(model, te):
    """hid_err5 / err5 like experiments/pf_sim.evaluate."""
    e5, h5 = [], []
    for j in range(0, len(te["C"]), 256):
        idx = torch.arange(j, min(j + 256, len(te["C"])))
        b = [te[key][idx].to(DEV) for key in ("Pv", "C", "EE", "GF", "Y", "VY")]
        e = (model.rollout(*b[:4], k=b[4].shape[1], Gd=geo_of(te, idx)) - b[4]).norm(dim=-1)[:, -1]
        e5.append(e.flatten().cpu()); h5.append(e[~b[5][:, -1]].cpu())
    return dict(err5=float(torch.cat(e5).mean()), hid_err5=float(torch.cat(h5).mean()))


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for kind in ("sim", "vr"):
        path = os.path.join(RES, f"pf{kind}_p5_geo.pt")
        R = res.setdefault(kind, {})
        te = None
        if not os.path.exists(path):
            if kind == "sim":
                tr = sim_windows(os.path.join(S_DIR, "train.npz"), 2); va = sim_windows(os.path.join(S_DIR, "val.npz"), 4)
            else:
                tr = vr_windows(V.load_vr(os.path.join(VR_DIR, "train.npz")), 1); va = vr_windows(V.load_vr(os.path.join(VR_DIR, "val.npz")), 2)
            print(f"[{kind} geodesic attention] training on {len(tr['C'])} windows", flush=True)
            t0 = time.time()
            m = PFS(use_vel=True, geo=True).to(DEV)
            train(m, tr, va)
            m.eval(); torch.save(m.state_dict(), path)
            R["train_minutes"] = (time.time() - t0) / 60
            del tr, va
        if "open_loop" not in R:
            te = sim_windows(os.path.join(S_DIR, "test.npz"), 2) if kind == "sim" else vr_windows(V.load_vr(os.path.join(VR_DIR, "test.npz")), 1)
            m = PFS(use_vel=True, geo=True).to(DEV); m.load_state_dict(torch.load(path, map_location=DEV)); m.eval()
            R["open_loop"] = open_loop(m, te)
            R["alpha"] = nn.functional.softplus(m.geo_raw).detach().cpu().tolist()
        json.dump(res, open(OUT, "w"), indent=1)
        for ds in (["sim"] if kind == "sim" else ["vr_start", "vr_mid"]):
            if ds in R:
                continue
            base = dataclasses.replace(RT.default(ds), name=f"p5d_{ds}" if ds != "sim" else "p5d_sim", split="val", episodes=EPS[ds])
            cfg = dataclasses.replace(base, model_path=os.path.relpath(path, ROOT).replace("\\", "/"))
            d = store.run_dir(cfg)
            rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
            _, cal = P.load(cfg)
            pe = {str(r["episode"]): r["err_hidden"] for r in rows if r["err_hidden"] is not None}
            f, tag, key = REF[ds]
            ref = {str(k): v for k, v in json.load(open(os.path.join(ROOT, "studies", "results", f)))[tag][key]["per_episode"].items()}
            common = sorted(set(pe) & set(ref))
            a = np.array([pe[e] for e in common]); b = np.array([ref[e] for e in common])
            R[ds] = dict(median=float(np.median(a)), mean=float(a.mean()), ref_median=float(np.median(b)), ref_mean=float(b.mean()),
                         wins=float(np.mean(a < b)), n=len(common), cov95=cal["coverage"]["95%"], per_episode=pe)
            json.dump(res, open(OUT, "w"), indent=1)
        ol = R["open_loop"]
        print(f"[{kind} geodesic attention] open-loop hid_err5 {ol['hid_err5']:.4f}  alpha {np.round(R['alpha'], 3)}", flush=True)
        for ds in (["sim"] if kind == "sim" else ["vr_start", "vr_mid"]):
            r = R[ds]
            print(f"   {ds:8s} in filter (validation, n={r['n']}): median {r['median']:.4f} vs velocity model {r['ref_median']:.4f} "
                  f"({(r['median'] / r['ref_median'] - 1) * 100:+.1f}%)  mean {r['mean']:.4f} vs {r['ref_mean']:.4f}  "
                  f"wins {r['wins']:.0%}  cov95 {r['cov95']:.2f}", flush=True)
    print("GEO STUDY COMPLETE")


S_DIR = os.path.join(ROOT, "experiments", "sim")
VR_DIR = os.path.join(ROOT, "experiments", "vr")

if __name__ == "__main__":
    main()
