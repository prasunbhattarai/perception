"""VR lever: train ParticleFormer on the FILTER'S OWN states (data-assimilation training, Brajard et al. 2020 style).

Floor test (studies/phase5_floor.py): with the TRUE displacement applied to the filter's own (imperfect) members,
VR-mid hidden error drops 0.712 -> 0.381, and random per-step noise (0.05) barely matters, so the remaining
error is SYSTEMATIC motion error on the states the filter actually feeds the model. The model is trained only
on clean ground-truth states. Here:
  1. collect: run the current default filter on the VR TRAIN garments (start + mid protocols) and record, at
     every step, 6 random prior members (current + previous positions), the grippers and the TRUE displacement
     of each tracked particle (X_t - X_{t-1});
  2. fine-tune the VR velocity model on a mix of (a) these filter states -> true displacement (1 step) and
     (b) the usual clean 5-step windows (so it does not forget), 4 epochs;
  3. evaluate inside the filter on VR validation (paired with the VR velocity model).
Resumable (collection cached in experiments/results/vr_assim_<protocol>.npz). Usage: python -I studies/phase5_assim.py
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import numpy as np
import torch
from torch import nn
from vrf_pipeline import windows_vr, load_vr
from pf_sim import PFS, DEV, evaluate
import phase5_retune as RT
import phase4_pilot as P
from perception.filters import transitions
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "phase5_assim.json")
RES = os.path.join(ROOT, "experiments", "results")
VR = os.path.join(ROOT, "experiments", "vr")
BASE = os.path.join(RES, "pfvr_p5_velocity_input_noise_005.pt")
MEMBERS = 6
EPS = {"vr_start": list(range(8)), "vr_mid": list(range(8))}
REC = []
_orig = transitions.PFTransition.__call__


def _rec(self, ens, ensp, ep, t):
    out = _orig(self, ens, ensp, ep, t)
    if REC is not None and REC.__class__ is list and getattr(_rec, "on", False):
        k = np.random.default_rng(t * 7919 + len(REC)).choice(len(ens), MEMBERS, replace=False)
        REC.append(dict(x=ens[k].astype(np.float32), xp=ensp[k].astype(np.float32),
                        ee=ep.g[t - 1].astype(np.float32), u=(ep.g[t] - ep.g[t - 1]).astype(np.float32),
                        f=(ep.gf[t - 1] & ep.gf[t]).astype(np.float32), dx=(ep.X[t] - ep.X[t - 1]).astype(np.float32),
                        hid=~ep.V[t]))
    return out


transitions.PFTransition.__call__ = _rec


def collect(ds):
    """Resumable: one chunk file per training garment in experiments/results/vr_assim_<ds>/, merged at the end."""
    path = os.path.join(RES, f"vr_assim_{ds}.npz")
    if os.path.exists(path):
        return list(np.load(path, allow_pickle=True)["rec"])
    cdir = os.path.join(RES, f"vr_assim_{ds}"); os.makedirs(cdir, exist_ok=True)
    base = dataclasses.replace(RT.default(ds), name=f"p5assim_collect_{ds}", split="train", log_events=False)
    n = len(load_vr(os.path.join(VR, "train.npz"))["X"])
    t0 = time.time()
    for e in range(n):
        f = os.path.join(cdir, f"{e:04d}.npz")
        if os.path.exists(f):
            continue
        REC.clear(); _rec.on = True
        run(dataclasses.replace(base, episodes=[e]))
        _rec.on = False
        tmp = f + ".tmp.npz"
        np.savez(tmp, rec=np.array(list(REC), dtype=object)); os.replace(tmp, f)       # atomic: no half-written chunks
        REC.clear()
        if e % 10 == 0:
            print(f"  {ds}: garment {e + 1}/{n} collected ({(time.time() - t0) / 60:.0f} min)", flush=True)
    rec = [r for e in range(n) for r in np.load(os.path.join(cdir, f"{e:04d}.npz"), allow_pickle=True)["rec"]]
    np.savez(path, rec=np.array(rec, dtype=object))
    print(f"collected {len(rec)} filter steps on VR train ({ds}) in {(time.time() - t0) / 60:.0f} min", flush=True)
    return rec


def finetune(rec, tr, va, epochs=4, lr=3e-4, acc=8, seed=0, ckpt=None):
    """ckpt: path prefix; the model + optimiser are saved after every epoch and training resumes from the last one."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = PFS(use_vel=True).to(DEV); m.load_state_dict(torch.load(BASE, map_location=DEV))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    nw = len(tr["C"]); start = 0
    if ckpt and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=DEV)
        m.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); start = st["epoch"] + 1
        rng = np.random.default_rng(seed + start); torch.manual_seed(seed + start)
        print(f"  resuming fine-tune after epoch {st['epoch']}", flush=True)
    for ep in range(start, epochs):
        m.train(); t0 = time.time(); order = rng.permutation(len(rec)); la, lw = [], []
        for j, i in enumerate(order):
            r = rec[i]
            T = lambda a: torch.tensor(a, device=DEV)
            x, xp = T(r["x"]), T(r["xp"]); n = len(x)
            ee, u, f = T(r["ee"])[None].expand(n, -1, -1), T(r["u"])[None].expand(n, -1, -1), T(r["f"])[None].expand(n, -1)
            dx = m.step(x, ee, u, f, x - xp)
            la.append(((dx - T(r["dx"])[None]) ** 2).sum(-1).mean())
            if (j + 1) % acc == 0:                                       # + one clean 5-step batch per update
                idx = torch.randint(0, nw, (32,))
                Pv, C, EE, GF, Y = [tr[k][idx].to(DEV) for k in ("Pv", "C", "EE", "GF", "Y")]
                nz = 0.05 * torch.randn_like(C)
                lc = ((m.rollout(Pv + nz, C + nz, EE, GF) - Y) ** 2).sum(-1).mean()
                loss = torch.stack(la).mean() + lc
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                lw.append((float(torch.stack(la).mean()), float(lc))); la = []
        m.eval()
        with torch.no_grad():
            vl = float(np.mean([(m.rollout(*[va[k][s:s + 512].to(DEV) for k in ("Pv", "C", "EE", "GF")]) - va["Y"][s:s + 512].to(DEV)).norm(dim=-1).mean().item()
                                for s in range(0, len(va["C"]), 512)]))
        a = np.array(lw)
        print(f"  ep {ep} filter-state loss {a[:, 0].mean():.4f}  clean loss {a[:, 1].mean():.4f}  clean val_err {vl:.4f}  {time.time() - t0:.0f}s", flush=True)
        if ckpt:
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), epoch=ep), ckpt + ".tmp"); os.replace(ckpt + ".tmp", ckpt)
    return m


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    rec = collect("vr_mid") + collect("vr_start")
    print(f"{len(rec)} filter steps in total", flush=True)
    path = os.path.join(RES, "pfvr_p5_assim.pt")
    R = res.setdefault("filter-state fine-tune", {})
    if not os.path.exists(path):
        tr = windows_vr(load_vr(os.path.join(VR, "train.npz")), 1); va = windows_vr(load_vr(os.path.join(VR, "val.npz")), 2)
        m = finetune(rec, tr, va, ckpt=path + ".ckpt"); torch.save(m.state_dict(), path)
    if "open_loop" not in R:
        te = windows_vr(load_vr(os.path.join(VR, "test.npz")), 1)
        m = PFS(use_vel=True).to(DEV); m.load_state_dict(torch.load(path, map_location=DEV)); m.eval()
        R["open_loop"] = {k: float(v) for k, v in evaluate(lambda *a: m.rollout(*a), te, gpu=True).items()}
    json.dump(res, open(OUT, "w"), indent=1)
    ref = json.load(open(os.path.join(ROOT, "studies", "results", "phase5_dynamics.json")))["velocity input, noise 0.05"]
    for ds, eps in EPS.items():
        if ds not in R:
            cfg = dataclasses.replace(RT.default(ds), name=f"p5d_{ds}", split="val", episodes=eps,
                                      model_path=os.path.relpath(path, ROOT).replace("\\", "/"))
            d = store.run_dir(cfg)
            rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
            _, cal = P.load(cfg)
            pe = {str(r["episode"]): r["err_hidden"] for r in rows}
            rp = {str(k): v for k, v in ref[ds]["per_episode"].items()}
            c = sorted(set(pe) & set(rp)); a = np.array([pe[e] for e in c]); b = np.array([rp[e] for e in c])
            R[ds] = dict(median=float(np.median(a)), mean=float(a.mean()), ref_median=float(np.median(b)), ref_mean=float(b.mean()),
                         wins=float(np.mean(a < b)), cov95=cal["coverage"]["95%"], per_episode=pe)
            json.dump(res, open(OUT, "w"), indent=1)
        r = R[ds]
        print(f"   {ds:8s} median {r['median']:.4f} vs velocity model {r['ref_median']:.4f} ({(r['median'] / r['ref_median'] - 1) * 100:+.1f}%)  "
              f"mean {r['mean']:.4f} vs {r['ref_mean']:.4f}  wins {r['wins']:.0%}  cov95 {r['cov95']:.2f}", flush=True)
    print(f"open-loop hid_err5 {R['open_loop']['hid_err5']:.4f} (VR velocity model 0.4240)")
    print("ASSIM STUDY COMPLETE")


if __name__ == "__main__":
    main()
