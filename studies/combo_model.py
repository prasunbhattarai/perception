"""7 Dec: one hidden-state model trained on BOTH real folding (672 train garments) and real flattening (313 train clips).

Pre-set (written before running):
  model "RF": 30k steps, B 64, lr 5e-4, batches drawn in proportion to frames; best checkpoint on FOLDING VAL (20 garments,
    the headline task).
  plug-in: same selection as studies/fold_verdict.py on folding VAL (cover95 drop <= 0.03, min mid + start hidden).
  headline: folding dev 70, TAPNext++ + sceptical, pre-set rule; "combined helps" = RF WINS and beats R on VR-mid hidden
    (paired Wilcoxon p < 0.05, same dev garments).
  secondary: fresh flattening test (flat_test2, simulated tracker) RF vs Rf with Rf's plug-in (resample 0.5), Wilcoxon.
Results: studies/results/combo_model.json
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_model as H, flat_model as FM, fold_verdict as FV
from scipy.stats import wilcoxon

MODEL = os.path.join(H.ROOT, "experiments", "results", "hidden_RF.pt")
H.MODEL["RF"] = MODEL
RES = os.path.join(H.ROOT, "studies", "results", "combo_model.json")


def train(steps=30000, B=64, lr=5e-4, seed=0):
    import torch
    from perception.models.particleformer import DEV
    if os.path.exists(MODEL):
        print("RF: model exists", flush=True); return
    eps = H.load_real("train_tshirt_big_nodev") + FM.load_real("train")
    wts = np.array([e["L"] for e in eps], float); wts /= wts.sum()
    val = H.load_real("val"); V = H.fixed_val(val)
    print(f"RF: {len(eps)} real clips ({int(sum(e['L'] for e in eps))} frames: folding + flattening); folding val {len(val)}", flush=True)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = H.make_net().to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    CK = MODEL + ".ckpt"; s0, best, state, hist = 0, 1e9, None, []
    if os.path.exists(CK):
        ck = torch.load(CK, map_location=DEV, weights_only=False)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"])
        s0, best, state, hist = ck["step"], ck["best"], ck["state"], ck["hist"]; rng = np.random.default_rng([seed, s0])
        print(f"RF: resumed at step {s0}", flush=True)
    t0 = time.time()
    for st in range(s0, steps):
        net.train()
        NODE, HAND, Y, HID, MASK, _ = H.batch(eps, rng, B, weights=wts)
        t = lambda a: torch.from_numpy(a).to(DEV)
        P, lg = net(t(NODE), t(HAND), t(MASK))
        loss = H.loss_fn(P, lg, t(Y), t(HID), t(MASK))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if (st + 1) % 4000 == 0 or st + 1 == steps:
            m = H.evaluate_fixed(net, V, val); hist.append(dict(step=st + 1, **m))
            if m["err_top"] < best:
                best, state = m["err_top"], {k: v.detach().clone() for k, v in net.state_dict().items()}
            print(f"  step {st + 1:6d} | folding VAL: hidden err top {m['err_top']:.3f} wrong layer {m['wrong_layer_top']:.1%} "
                  f"(R best 0.600) | {time.time() - t0:.0f}s", flush=True)
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), step=st + 1, best=best,
                            state=state, hist=hist), CK + ".tmp"); os.replace(CK + ".tmp", CK)
    torch.save(state, MODEL + ".tmp"); os.replace(MODEL + ".tmp", MODEL)
    print(f"RF: trained, best folding-val hidden error {best:.3f} ({(time.time() - t0) / 60:.0f} min)", flush=True)


def headline():
    FV.OUT = os.path.join(H.ROOT, "studies", "results", "fold_verdict_RF.json"); FV.ARM = "RF"
    FV.main()
    a = json.load(open(os.path.join(H.ROOT, "studies", "results", "fold_verdict.json")))["dev"]
    b = json.load(open(FV.OUT)).get("dev", {})
    res = json.load(open(RES)) if os.path.exists(RES) else {}
    for ds in ("vr_mid", "vr_start"):
        if f"RF_{ds}" not in b:
            continue
        x, y = np.array(a[f"R_{ds}"]["per_clip"]), np.array(b[f"RF_{ds}"]["per_clip"])
        p = float(wilcoxon(y, x).pvalue); rel = float(np.median(y) / np.median(x) - 1)
        res[f"RF_vs_R_{ds}"] = dict(rel=rel, p=p)
        print(f"HEADLINE RF vs R {ds}: {np.median(y):.4f} vs {np.median(x):.4f} ({rel:+.1%}, p={p:.3g})", flush=True)
    rule = json.load(open(FV.OUT)).get("rule", {}).get("verdict")
    r = res.get("RF_vs_R_vr_mid", {})
    res["combined_helps"] = "YES" if (rule == "WIN" and r.get("rel", 0) < 0 and r.get("p", 1) < 0.05) else "NO"
    print(f"COMBINED HELPS (pre-set): {res['combined_helps']} (RF rule: {rule})", flush=True)
    json.dump(res, open(RES, "w"), indent=1)


def flattening():
    import flat_verdict2 as V
    P = json.load(open(FM.PLUG_RES)); P["RF"] = {"chosen": P["Rf"]["chosen"]}; json.dump(P, open(FM.PLUG_RES, "w"), indent=1)
    V.verdict("flat_test2", arm="RF")
    E = json.load(open(V.OUT))["flat_test2"]; res = json.load(open(RES)) if os.path.exists(RES) else {}
    for ds in ("vr_mid", "vr_start"):
        x, y = np.array(E[f"Rf_{ds}"]["per_clip"]), np.array(E[f"RF_{ds}"]["per_clip"])
        p = float(wilcoxon(y, x).pvalue); rel = float(np.median(y) / np.median(x) - 1)
        res[f"RF_vs_Rf_flat_{ds}"] = dict(rel=rel, p=p)
        print(f"FLATTENING RF vs Rf {ds}: {np.median(y):.3f} vs {np.median(x):.3f} ({rel:+.1%}, p={p:.3g})", flush=True)
    json.dump(res, open(RES, "w"), indent=1)


if __name__ == "__main__":
    train(); headline(); flattening()
