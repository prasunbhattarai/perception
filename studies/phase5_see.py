"""VR lever: "see this frame". The model predicts the step t-1 -> t knowing where the VISIBLE particles are at t.

Filter-state training failed because a member on the wrong layer carries no information about the true motion.
The current frame's observations do: hidden cloth moves with the visible cloth around it. The model gets 4 extra
inputs per particle: [seen-at-target flag, observed position at the target frame minus current state].
Inside the filter (perception/filters/enkf.py) the step is re-predicted after the observations arrive and only
HIDDEN particles are moved by the difference (with obs - without obs); the physics blend is not re-run.

Training: warm start from the VR velocity model (new input weights zero = identical at start), velocity input,
noise 0.05, 5-step unroll, 20 epochs. Observations in training: targets of visible particles + N(0, 0.1^2)
(the observation noise), 20% of visible particles dropped (tracking misses), and 20% of steps without any
observation (so the "without" pass stays a good plain model).
Usage: python -I studies/phase5_see.py [train_set]   (default: train = 161 garments)
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import numpy as np
import torch
from torch import nn
from vrf_pipeline import windows_vr, load_vr
from perception.models.particleformer import PFS, DEV
import phase5_retune as RT
import phase4_pilot as P
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "phase5_see.json")
VR = os.path.join(ROOT, "experiments", "vr")
BASE = os.path.join(ROOT, "experiments", "results", "pfvr_p5_velocity_input_noise_005.pt")
EPS = {"vr_start": list(range(8)), "vr_mid": list(range(8))}
R_OBS, DROP, NO_OBS = 0.1, 0.2, 0.2


def warm_start():
    m = PFS(use_vel=True, see=True).to(DEV)
    sd = torch.load(BASE, map_location=DEV)
    w = sd["proj.0.weight"]; sd["proj.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], 4, device=w.device)], 1)
    m.load_state_dict(sd)
    return m


def rollout(m, Pv, C, EE, GF, Y, VY, k=5, observe=True):
    x, xp, out = C, Pv, []
    for j in range(k):
        ob = None
        if observe:
            seen = VY[:, j].clone()
            if m.training:
                seen &= torch.rand_like(seen, dtype=torch.float32) > DROP
            z = Y[:, j] + R_OBS * torch.randn_like(x)
            ob = torch.cat([seen[..., None].float(), torch.where(seen[..., None], z - x, torch.zeros_like(x))], -1)
            if m.training:
                ob = ob * (torch.rand(len(x), 1, 1, device=x.device) > NO_OBS)
        dx = m.step(x, EE[:, j], EE[:, j + 1] - EE[:, j], GF[:, j], x - xp, None, ob)
        xp, x = x, x + dx; out.append(x)
    return torch.stack(out, 1)


def train(m, tr, va, epochs=20, bs=64, lr=5e-4, noise=0.05, seed=0, ckpt=None):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    n = len(tr["C"]); steps = epochs * ((n + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    best, state, start = 1e9, None, 0
    if ckpt and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=DEV)
        m.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sch.load_state_dict(st["sch"])
        best, state, start = st["best"], st["state"], st["epoch"] + 1
        print(f"  resuming after epoch {st['epoch']}", flush=True)
    for ep in range(start, epochs):
        m.train(); perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed + ep)); t0 = time.time()
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            Pv, C, EE, GF, Y, VY = [tr[k][idx].to(DEV) for k in ("Pv", "C", "EE", "GF", "Y", "VY")]
            nz = noise * torch.randn_like(C)
            loss = ((rollout(m, Pv + nz, C + nz, EE, GF, Y, VY) - Y) ** 2).sum(-1).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        m.eval(); hv = []
        with torch.no_grad():
            for s in range(0, len(va["C"]), 512):
                b = [va[k][s:s + 512].to(DEV) for k in ("Pv", "C", "EE", "GF", "Y", "VY")]
                e = (rollout(m, *b) - b[4]).norm(dim=-1)
                hv.append(e[~b[5]].mean().item())                      # hidden-particle error WITH observations
        vl = float(np.mean(hv))
        if vl < best:
            best, state = vl, {k: v.clone() for k, v in m.state_dict().items()}
        print(f"  ep {ep:2d} loss {loss.item():.4f} val hidden err (5-step, with obs) {vl:.4f}  {time.time() - t0:.0f}s", flush=True)
        if ckpt:
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), best=best, state=state, epoch=ep), ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
    m.load_state_dict(state)
    return m


@torch.no_grad()
def hidden_open_loop(m, te, observe):
    h = []
    for s in range(0, len(te["C"]), 512):
        b = [te[k][s:s + 512].to(DEV) for k in ("Pv", "C", "EE", "GF", "Y", "VY")]
        e = (rollout(m, *b, observe=observe) - b[4]).norm(dim=-1)[:, -1]
        h.append(e[~b[5][:, -1]].cpu())
    return float(torch.cat(h).mean())


def main(tset):
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    tag = f"see this frame ({tset})"; R = res.setdefault(tag, {})
    path = os.path.join(ROOT, "experiments", "results", f"pfvr_p5_see_{tset}.pt")
    if not os.path.exists(path):
        d = load_vr(os.path.join(VR, f"{tset}.npz"))
        tr = windows_vr(d, 1); va = windows_vr(load_vr(os.path.join(VR, "val.npz")), 2)
        print(f"[{tag}] training on {len(d['X'])} videos, {len(tr['C'])} windows", flush=True)
        m = warm_start(); t0 = time.time()
        train(m, tr, va, ckpt=path + ".ckpt"); m.eval(); torch.save(m.state_dict(), path)
        R["train_minutes"] = (time.time() - t0) / 60
        del tr, d
    if "open_loop" not in R:
        te = windows_vr(load_vr(os.path.join(VR, "test.npz")), 1)
        m = PFS(use_vel=True, see=True).to(DEV); m.load_state_dict(torch.load(path, map_location=DEV)); m.eval()
        base = warm_start().eval()
        R["open_loop"] = dict(with_obs=hidden_open_loop(m, te, True), without_obs=hidden_open_loop(m, te, False),
                              velocity_model=hidden_open_loop(base, te, False))
    json.dump(res, open(OUT, "w"), indent=1)
    ol = R["open_loop"]
    print(f"[{tag}] open-loop hidden err5: with obs {ol['with_obs']:.4f}  without obs {ol['without_obs']:.4f}  "
          f"(velocity model {ol['velocity_model']:.4f})", flush=True)
    ref = json.load(open(os.path.join(ROOT, "studies", "results", "phase5_dynamics.json")))["velocity input, noise 0.05"]
    for ds, eps in EPS.items():
        if ds not in R:
            cfg = dataclasses.replace(RT.default(ds), name=f"p5d_{ds}", split="val", episodes=eps,
                                      model_path=os.path.relpath(path, ROOT).replace("\\", "/"))
            dd = store.run_dir(cfg)
            rows, _, _ = run(cfg, resume_dir=dd); store.finalize(cfg, dd, rows)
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
    print("SEE STUDY COMPLETE")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "train")
