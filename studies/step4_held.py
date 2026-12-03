"""Step 4 option 1: tell the motion model WHICH particle each gripper is holding.
Step 4 + follow-ups: wrong-layer error is ~60% of the hidden error, and per-particle identity (rest coordinates,
upper/lower-panel label) did not help. What the model cannot see is which particle is held: a gripper resting on a
two-layer corner gives the same tokens whether it holds the upper or the lower layer, yet only the held layer follows.
New input per particle and gripper: exp(-along-cloth distance to the held particle / 2 spacings), 0 when not holding
(perception/models/particleformer.py held_features / held_track). Held particle = the particle nearest the gripper when
the grasp starts (training: true positions; filter: the ensemble mean). Same data, recipe and validation as the
672-garment model.
Prediction (written 3 Dec 2026, before training): open-loop hidden err5 -3% to -8% vs 0.3767; dev VR-mid with the
real tracker -2% to -6%; VR start similar.
Pass rule: dev VR-mid with the real tracker (TAPNext++ + sceptical, current noise) >= 3% better median, paired
p < 0.05, VR start not worse; reported also with the simulated tracker. At most two rounds.
Usage: python -I studies/step4_held.py train | run | table
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import numpy as np

OUT = os.path.join(ROOT, "studies", "results", "step4_held.json")
MODEL = "experiments/results/pfvr_held_nodev.pt"
VR = os.path.join(ROOT, "experiments", "vr")


def windows(d, stride, k=5):
    """experiments/vrf_pipeline.windows_vr plus H (k, n, 2): held-particle features for each rollout step
    (step j moves frame t+j -> t+j+1 with grasp flags of frame t+1+j, so it uses the held state of frame t+1+j)."""
    import torch
    from vrf_pipeline import windows_vr
    from perception.models.particleformer import held_features, held_track
    w = windows_vr(d, stride, k)
    H = []
    for e in range(len(d["X"])):
        L = int(d["length"][e]); X = d["X"][e]; gf = d["gflag"][e].astype(bool)
        G = d["geo"][e].astype(np.float64); fin = np.isfinite(G); G = np.where(fin, G, G[fin].max())
        feats, held = [], None
        for t in range(L):
            held = held_track(gf[t], d["gpos"][e][t], X[t], held); feats.append(held_features(G, held))
        feats = np.stack(feats)
        H += [feats[t + 1:t + 1 + k] for t in range(1, L - k, stride)]
    w["H"] = torch.tensor(np.stack(H), dtype=torch.float32)
    assert len(w["H"]) == len(w["C"])
    return w


def cmd_train():
    import torch
    from torch import nn
    from vrf_pipeline import load_vr
    from perception.models.particleformer import PFS, DEV
    from pf_sim import evaluate
    tr = windows(load_vr(os.path.join(VR, "train_tshirt_big_nodev.npz")), 1); va = windows(load_vr(os.path.join(VR, "val.npz")), 2)
    print(f"training on {len(tr['C'])} windows", flush=True)
    torch.manual_seed(0); m = PFS(use_vel=True, held=True).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4); bs, epochs = 64, 20
    n = len(tr["C"]); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * ((n + bs - 1) // bs), pct_start=0.1)
    best, state, t0 = 1e9, None, time.time()
    for ep in range(epochs):
        m.train(); perm = torch.randperm(n); t1 = time.time()
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            Pv, C, EE, GF, Y, H = [tr[key][idx].to(DEV) for key in ("Pv", "C", "EE", "GF", "Y", "H")]
            nz = 0.05 * torch.randn_like(C)
            loss = ((m.rollout(Pv + nz, C + nz, EE, GF, k=5, H=H) - Y) ** 2).sum(-1).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        m.eval(); vl = []
        with torch.no_grad():
            for j in range(0, len(va["C"]), 512):
                b = [va[key][j:j + 512].to(DEV) for key in ("Pv", "C", "EE", "GF", "Y", "H")]
                vl.append((m.rollout(*b[:4], k=b[4].shape[1], H=b[5]) - b[4]).norm(dim=-1).mean().item())
        vl = float(np.mean(vl))
        if vl < best:
            best, state = vl, {kk: v.clone() for kk, v in m.state_dict().items()}
        print(f"  ep {ep:2d} loss {loss.item():.4f} val_err(5-step mean) {vl:.4f}  {time.time() - t1:.0f}s", flush=True)
    m.load_state_dict(state); m.eval(); torch.save(m.state_dict(), os.path.join(ROOT, MODEL))
    te = windows(load_vr(os.path.join(VR, "test.npz")), 1)
    with torch.no_grad():                     # hidden error after 5 steps, as pf_sim.evaluate's hid_err5
        h = []
        for j in range(0, len(te["C"]), 512):
            b = [te[key][j:j + 512].to(DEV) for key in ("Pv", "C", "EE", "GF", "Y", "H", "VY")]
            e = (m.rollout(*b[:4], k=5, H=b[5]) - b[4]).norm(dim=-1)[:, -1]
            h.append(e[~b[6][:, -1]].cpu())
    hid5 = float(torch.cat(h).mean())
    json.dump(dict(minutes=(time.time() - t0) / 60, best_val=best, open_loop_hid_err5=hid5), open(OUT, "w"), indent=1)
    print(f"done in {(time.time() - t0) / 60:.0f} min; val {best:.4f} (reference 0.2745); open-loop hid_err5 {hid5:.4f} (reference 0.3767)", flush=True)


def configs():
    import step4_layers as S4
    out = []
    for (ds, tag), ref in S4.configs().items():
        out.append((ds, tag, ref, dataclasses.replace(ref, name=f"s4h_{tag[:4]}_{ds}", model_path=MODEL)))
    return out


def cmd_run():
    from perception.harness.runner import run
    from perception.harness import store
    for ds, tag, ref, new in configs():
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
    for ds, tag, ref, new in configs():
        a_, b_ = P.load(new), P.load(ref)
        if a_ is None or b_ is None:
            continue
        pa = {r["episode"]: r["err_hidden"] for r in a_[0]}; pb = {r["episode"]: r["err_hidden"] for r in b_[0]}
        k = sorted(set(pa) & set(pb)); a = np.array([pa[e] for e in k]); b = np.array([pb[e] for e in k])
        r = dict(n=len(k), median=float(np.median(a)), ref=float(np.median(b)), change=float(np.median(a) / np.median(b) - 1),
                 wins=float(np.mean(a < b)), p=float(wilcoxon(a, b).pvalue), blowups=int((a > 5).sum()))
        res.setdefault("dev", {}).setdefault(ds, {})[tag] = r
        print(f"{ds:8s} {tag:22s} n={r['n']} held-input {r['median']:.4f} vs reference {r['ref']:.4f} ({r['change'] * 100:+.1f}%, "
              f"better on {r['wins']:.0%}, p={r['p']:.2g})  blow-ups {r['blowups']}")
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    {"train": cmd_train, "run": cmd_run, "table": cmd_table}[sys.argv[1]]()
