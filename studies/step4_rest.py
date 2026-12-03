"""Step 4 follow-up 2: give the motion model each particle's position on the FLAT garment (the known template:
frame 0 of the video), centred on the garment and scaled by 0.1 (perception/models/particleformer.py PFS(rest=True)).
Step 4: ~60% of the hidden error is wrong-layer error and in 58-66% of those events all members are wrong together,
i.e. the model lacks information. Today it sees only 3-D positions, so two particles a few millimetres apart on
different panels look the same; their flat-garment positions differ (different panel / place on the garment).

Only the input changes: same data (672 T-shirts, no dev garments), recipe (velocity input, input noise 0.05, 5-step
unroll, MSE, 20 epochs, lr 1e-3, batch 64), validation (val.npz).
Prediction (written 3 Dec 2026, before training): open-loop hidden err5 -3% to -10% vs 0.377; dev hidden error with
the real tracker -3% to -8% on VR-mid; wrong-layer share of the error down by a few points.
Pass rule: dev VR-mid with the real tracker (TAPNext++ + sceptical, current noise) >= 3% better median, paired
p < 0.05, VR start not worse; reported also with the simulated tracker.
Round 2 (REST_V2=1, written 3 Dec 2026 after round 1 failed): frame 0 is flat but front and back panels overlap, so
the only coordinate separating them (height) was ~0.03 after scaling. Round 2 keeps in-plane x, y (x0.1) and replaces
height by an explicit layer label clamp(3 * (z - median z), -1, 1): upper panel ~ +1, lower ~ -1.
Prediction: open-loop hidden err5 -2% to -6% vs 0.3767; dev VR-mid real tracker -2% to -6%. Same pass rule. Last round.
Usage: [REST_V2=1] python -I studies/step4_rest.py train | run | table
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import numpy as np

V2 = os.environ.get("REST_V2") == "1"     # round 2: explicit layer label (see PFS rest_v2)
OUT = os.path.join(ROOT, "studies", "results", "step4_rest_v2.json" if V2 else "step4_rest.json")
MODEL = "experiments/results/pfvr_rest_v2_nodev.pt" if V2 else "experiments/results/pfvr_rest_nodev.pt"
VR = os.path.join(ROOT, "experiments", "vr")


def windows(d, stride, k=5):
    """experiments/vrf_pipeline.windows_vr plus R: the video's frame-0 positions minus their centroid."""
    import torch
    from vrf_pipeline import windows_vr
    from perception.data.episode import park
    w = windows_vr(d, stride, k)
    R = []
    for e in range(len(d["X"])):
        L = d["length"][e]; r0 = d["X"][e][0] - d["X"][e][0].mean(0)
        R += [r0] * len(range(1, L - k, stride))
    w["R"] = torch.tensor(np.stack(R), dtype=torch.float32)
    assert len(w["R"]) == len(w["C"])
    return w


def cmd_train():
    import torch
    from torch import nn
    from vrf_pipeline import load_vr
    from perception.models.particleformer import PFS, DEV
    from pf_sim import evaluate
    tr = windows(load_vr(os.path.join(VR, "train_tshirt_big_nodev.npz")), 1); va = windows(load_vr(os.path.join(VR, "val.npz")), 2)
    print(f"training on {len(tr['C'])} windows", flush=True)
    torch.manual_seed(0); m = PFS(use_vel=True, rest=True, rest_v2=V2).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4); bs, epochs = 64, 20
    n = len(tr["C"]); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * ((n + bs - 1) // bs), pct_start=0.1)
    best, state, t0 = 1e9, None, time.time()
    for ep in range(epochs):
        m.train(); perm = torch.randperm(n); t1 = time.time()
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            Pv, C, EE, GF, Y, R = [tr[key][idx].to(DEV) for key in ("Pv", "C", "EE", "GF", "Y", "R")]
            nz = 0.05 * torch.randn_like(C)
            loss = ((m.rollout(Pv + nz, C + nz, EE, GF, k=5, R=R) - Y) ** 2).sum(-1).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        m.eval(); vl = []
        with torch.no_grad():
            for j in range(0, len(va["C"]), 512):
                b = [va[key][j:j + 512].to(DEV) for key in ("Pv", "C", "EE", "GF", "Y", "R")]
                vl.append((m.rollout(*b[:4], k=b[4].shape[1], R=b[5]) - b[4]).norm(dim=-1).mean().item())
        vl = float(np.mean(vl))
        if vl < best:
            best, state = vl, {kk: v.clone() for kk, v in m.state_dict().items()}
        print(f"  ep {ep:2d} loss {loss.item():.4f} val_err(5-step mean) {vl:.4f}  {time.time() - t1:.0f}s", flush=True)
    m.load_state_dict(state); m.eval(); torch.save(m.state_dict(), os.path.join(ROOT, MODEL))
    te = windows(load_vr(os.path.join(VR, "test.npz")), 1)
    with torch.no_grad():                     # hidden error after 5 steps, as pf_sim.evaluate's hid_err5
        h = []
        for j in range(0, len(te["C"]), 512):
            b = [te[key][j:j + 512].to(DEV) for key in ("Pv", "C", "EE", "GF", "Y", "R", "VY")]
            e = (m.rollout(*b[:4], k=5, R=b[5]) - b[4]).norm(dim=-1)[:, -1]
            h.append(e[~b[6][:, -1]].cpu())
    hid5 = float(torch.cat(h).mean())
    json.dump(dict(minutes=(time.time() - t0) / 60, best_val=best, open_loop_hid_err5=hid5), open(OUT, "w"), indent=1)
    print(f"done in {(time.time() - t0) / 60:.0f} min; val {best:.4f} (reference 0.2745); open-loop hid_err5 {hid5:.4f} (reference 0.3767)", flush=True)


def configs():
    import step4_layers as S4
    out = []
    for (ds, tag), ref in S4.configs().items():
        out.append((ds, tag, ref, dataclasses.replace(ref, name=f"s4r{2 if V2 else ''}_{tag[:4]}_{ds}", model_path=MODEL)))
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
        print(f"{ds:8s} {tag:22s} n={r['n']} rest-input {r['median']:.4f} vs reference {r['ref']:.4f} ({r['change'] * 100:+.1f}%, "
              f"better on {r['wins']:.0%}, p={r['p']:.2g})  blow-ups {r['blowups']}")
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    {"train": cmd_train, "run": cmd_run, "table": cmd_table}[sys.argv[1]]()
