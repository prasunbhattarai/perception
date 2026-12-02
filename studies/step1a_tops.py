"""Step 1a (NEXT_STEPS_PLAN.md): does adding Tops to the training data help T-shirt tracking?

Hypothesis: training on T-shirts (672, dev garments excluded) + Tops (673 VR-Folding Tops videos, converted by
experiments/vrf_convert_train_more.py -> experiments/vr/train_top_new.npz) improves the VR velocity model on T-shirts.
Only the data changes; same recipe as studies/phase5_data.py (velocity input, input noise 0.05, 5-step unroll,
MSE, 20 epochs). Reference: experiments/results/pfvr_p5_train_tshirt_nodev.pt (T-shirts only), same dev episodes,
same noise settings (studies/step0_reference.py).

Prediction (written 2 Dec 2026, before any run): Tops are a different garment shape, so the effect is small.
  open-loop T-shirt test hid_err5: 0.36-0.39 (reference 0.377)
  dev, current noise: VR start -3% to +1%, VR-mid -2% to +1% (median hidden error, paired vs reference)
Pass rule (keep Tops in the training data for steps 1b-1d): on the dev set at the current noise,
  VR-mid median not worse than the reference (<= +0.5%) AND at least one protocol better with wins > 55% and paired
  Wilcoxon p < 0.05; cov95 within 0.93-0.97; no blow-ups (hidden error > 5).
Otherwise Tops are dropped (one round only; rule 2).

Usage: python -I studies/step1a_tops.py train | run | table
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import numpy as np
import step0_reference as S0
import phase4_pilot as P
from perception.harness.runner import run
from perception.harness import store

VR = os.path.join(ROOT, "experiments", "vr")
TRAIN = os.path.join(VR, "train_tshirt_nodev_top.npz")
MODEL = "experiments/results/pfvr_p5_train_tshirt_nodev_top.pt"
REF_TAG = "more data (672 garments, no dev)"
OUT = os.path.join(ROOT, "studies", "results", "step1a_tops.json")


def cmd_train():
    import torch
    from make_dev_split import videos
    from vrf_convert_extra import save
    from vrf_pipeline import windows_vr, load_vr
    from pf_sim import PFS, DEV, evaluate
    from phase5_dynamics import train
    if not os.path.exists(TRAIN):
        ts, tp = videos(os.path.join(VR, "train_tshirt_big_nodev.npz")), videos(os.path.join(VR, "train_top_new.npz"))
        assert all(e["name"].startswith("Top_") for e in tp) and not any(e["name"].startswith("Top_") for e in ts)
        save(TRAIN, ts + tp); print(f"training set: {len(ts)} T-shirt + {len(tp)} Tops videos", flush=True); del ts, tp
    d = load_vr(TRAIN)
    tr = windows_vr(d, 1); va = windows_vr(load_vr(os.path.join(VR, "val.npz")), 2)
    print(f"training on {len(d['X'])} videos, {len(tr['C'])} windows", flush=True)
    m = PFS(use_vel=True).to(DEV)
    t0 = time.time(); train(m, tr, va, noise=0.05); m.eval(); torch.save(m.state_dict(), os.path.join(ROOT, MODEL))
    mins = (time.time() - t0) / 60; del tr, d
    te = windows_vr(load_vr(os.path.join(VR, "test.npz")), 1)
    ol = {k: float(v) for k, v in evaluate(lambda *a: m.rollout(*a), te, gpu=True).items()}
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res.update(train_minutes=mins, open_loop=ol); json.dump(res, open(OUT, "w"), indent=1)
    print(f"done in {mins:.0f} min; open-loop T-shirt hid_err5 {ol['hid_err5']:.4f} (reference 0.3767)", flush=True)


def configs():
    """(ds, noise tag, Tops config, reference config) on the dev set."""
    out = []
    for ds, mtag, ntag, ref in S0.configs():
        if mtag == REF_TAG:
            out.append((ds, ntag, ref, dataclasses.replace(ref, name=ref.name.replace("s0ref_m1", "s1a_top"), model_path=MODEL)))
    return out


def cmd_run():
    for ds, ntag, ref, cfg in configs():
        d = store.run_dir(cfg)
        if (d / "meta.json").exists():
            continue
        t0 = time.time()
        rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
        print(f"done {ds:8s} {ntag:14s} median hid={np.median([r['err_hidden'] for r in rows]):.4f} n={len(rows)} "
              f"({time.time() - t0:.0f}s)", flush=True)
    print("STEP1A RUN COMPLETE")


def cmd_table():
    from scipy.stats import wilcoxon
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for ds, ntag, ref, cfg in configs():
        a_, b_ = P.load(cfg), P.load(ref)
        if a_ is None or b_ is None:
            print(f"{ds:8s} {ntag:14s} not finished"); continue
        pa = {r["episode"]: r["err_hidden"] for r in a_[0]}; pb = {r["episode"]: r["err_hidden"] for r in b_[0]}
        k = sorted(set(pa) & set(pb)); a = np.array([pa[e] for e in k]); b = np.array([pb[e] for e in k])
        r = dict(n=len(k), median=float(np.median(a)), ref_median=float(np.median(b)), mean=float(a.mean()), ref_mean=float(b.mean()),
                 change_median=float(np.median(a) / np.median(b) - 1), wins=float(np.mean(a < b)), p=float(wilcoxon(a, b).pvalue),
                 cov95=a_[1]["coverage"]["95%"], ref_cov95=b_[1]["coverage"]["95%"], blowups=int((a > 5).sum()))
        res.setdefault("dev", {}).setdefault(ds, {})[ntag] = r
        print(f"{ds:8s} {ntag:14s} n={r['n']} Tops+T-shirts {r['median']:.4f} vs T-shirts {r['ref_median']:.4f} "
              f"({r['change_median'] * 100:+.1f}%)  mean {r['mean']:.4f} vs {r['ref_mean']:.4f}  wins {r['wins']:.0%}  p={r['p']:.2g}  "
              f"cov95 {r['cov95']:.3f} (ref {r['ref_cov95']:.3f})  blow-ups {r['blowups']}")
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    {"train": cmd_train, "run": cmd_run, "table": cmd_table}[sys.argv[1]]()
