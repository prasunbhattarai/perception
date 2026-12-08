"""8 Dec 2026: accuracy / confidence plan (reports/AUDIT_2026-12-07.md section 3; user-approved order):
  1. new untouched folding test set test_fold2 (studies/make_test2_split.py); baseline R0 retrained without it
  2. A1: train on the real tracker's mistakes
  3. C1 + C4: uncertainty from hypothesis disagreement + re-calibration
  4. A2: the model vetoes implausible re-appearance claims
Every candidate is trained on train_nodev_v2 only, selected/tuned on dev + val, and opened ONCE on test_fold2 with the
headline tracker (TAPNext++ + sceptical) under the pre-set rule (wrong layer <= -10%, VR-mid hidden <= -3% p < 0.05,
VR start <= +2%, cover95 drop <= 0.03) PLUS the TAIL GUARD added 8 Dec after the heavy-tail finding (user-approved):
mean per-garment hidden error not worse on BOTH protocols AND <= 5% of garments more than 50% worse - vs the same tracker
without a model, and vs R0 (paired Wilcoxon p < 0.05).

Commands: train R0 | train A1 | verdict R0 | verdict A1 | bench (VR-Folding-style metrics table)   (log: studies/acc_plan_log.txt)
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_model as H

TRAIN = "train_nodev_v2"
MODEL = {a: os.path.join(H.ROOT, "experiments", "results", f"acc_{a}.pt") for a in ("R0", "A1", "A1lite")}
H.MODEL.update(MODEL)
RES = os.path.join(H.ROOT, "studies", "results", "acc_plan.json")


def train(arm, steps=30000, B=64, lr=5e-4, seed=0, sample_fn=None):
    """Same recipe as hidden_model.train (R): 30k steps, B 64, lr 5e-4, best checkpoint on folding VAL hidden error."""
    import torch
    from perception.models.particleformer import DEV
    if os.path.exists(MODEL[arm]):
        print(f"{arm}: model exists", flush=True); return
    eps = H.load_real(TRAIN); wts = np.array([e["L"] for e in eps], float); wts /= wts.sum()
    val = H.load_real("val"); V = H.fixed_val(val)
    print(f"{arm}: {len(eps)} training videos ({TRAIN}); folding val {len(val)}", flush=True)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = H.make_net().to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    CK = MODEL[arm] + ".ckpt"; s0, best, state, hist = 0, 1e9, None, []
    if os.path.exists(CK):
        ck = torch.load(CK, map_location=DEV, weights_only=False)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"])
        s0, best, state, hist = ck["step"], ck["best"], ck["state"], ck["hist"]; rng = np.random.default_rng([seed, s0])
        print(f"{arm}: resumed at step {s0}", flush=True)
    t0 = time.time()
    for st in range(s0, steps):
        net.train()
        NODE, HAND, Y, HID, MASK, _ = H.batch(eps, rng, B, weights=wts) if sample_fn is None else sample_fn(eps, rng, B, wts)
        t = lambda a: torch.from_numpy(a).to(DEV)
        P, lg = net(t(NODE), t(HAND), t(MASK))
        loss = H.loss_fn(P, lg, t(Y), t(HID), t(MASK))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if (st + 1) % 4000 == 0 or st + 1 == steps:
            m = H.evaluate_fixed(net, V, val); hist.append(dict(step=st + 1, **m))
            if m["err_top"] < best:
                best, state = m["err_top"], {k: v.detach().clone() for k, v in net.state_dict().items()}
            print(f"  {arm} step {st + 1:6d} | folding VAL: hidden {m['err_top']:.3f} wrong layer {m['wrong_layer_top']:.1%} | {time.time() - t0:.0f}s", flush=True)
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), step=st + 1, best=best,
                            state=state, hist=hist), CK + ".tmp"); os.replace(CK + ".tmp", CK)
    torch.save(state, MODEL[arm] + ".tmp"); os.replace(MODEL[arm] + ".tmp", MODEL[arm])
    res = json.load(open(RES)) if os.path.exists(RES) else {}
    res.setdefault("train", {})[arm] = dict(best_val=best, hist=hist); json.dump(res, open(RES, "w"), indent=1)
    print(f"{arm}: trained, best folding-val hidden {best:.3f} ({(time.time() - t0) / 60:.0f} min)", flush=True)


# ------------------------------------------------------------------ A1: train on the real tracker's mistakes
STEP2 = os.path.join(H.ROOT, "studies", "results", "step2")


def load_replays(eps):
    """Attach the real TAPNext++ outputs (studies/step2_trackers.py, pattern texture) to the training episodes that
    have them: ep["rep"] = {t0: (P (frames from t0, Q, 3) filter frame, claimed-visible (frames, Q), nodes (Q,))}."""
    names = [str(n) for n in np.load(os.path.join(H.ROOT, "experiments", "vr", f"{TRAIN}.npz"))["names"]]
    n = 0
    for e, nm in zip(eps, names):
        rep = {}
        for prot in ("start", "mid"):
            f = os.path.join(STEP2, f"tapnextpp__{nm}__pattern__{prot}_obs.npz")
            if os.path.exists(f):
                z = np.load(f); rep[int(z["t0"])] = (z["P"].astype(np.float64), z["vis"], z["nodes_global"])
        if rep:
            e["rep"] = rep; n += 1
    return n


def sample_replay(ep, rng):
    """One example whose INPUTS are the tracker's claims: observation = tracker position where it claims visible;
    last-seen = the last claimed position before t; age from claims. Template and TARGET = truth. Loss weight uses
    TRUE visibility (hidden 1, visible 0.1) so false 'visible' claims on hidden points are corrected."""
    t0 = int(rng.choice(list(ep["rep"]))); P, Vc, nodes = ep["rep"][t0]; L = ep["L"]; nf = len(P)
    if nf < 3:
        return None
    k = int(rng.integers(1, min(nf, L - t0))); t = t0 + k
    seen = Vc[:k]; ever = seen.any(0)
    last_i = np.where(ever, k - 1 - np.argmax(seen[::-1], 0), 0)            # last claimed frame before t (index from t0)
    last = P[last_i, np.arange(len(nodes))]
    last = np.where(np.isfinite(last), last, ep["X"][t0, nodes])           # never claimed -> start position
    age = (k - last_i).astype(np.float64)
    obs = np.nan_to_num(P[k]); oflag = Vc[k] & np.isfinite(P[k][:, 0])
    X = ep["X"]
    node, hand, c = H.features(X[0, nodes], obs, oflag, last, age, ep["gpos"][t], ep["gflag"][t])
    hid_true = ~ep["vis"][0, t][nodes]
    return node, hand, (X[t, nodes] - c).astype(np.float32), hid_true, nodes, c


def a1_batch(eps, rng, B, wts):
    """Half the batch from tracker-claim samples (episodes with replays), half standard samples (all episodes)."""
    rep_idx = [i for i, e in enumerate(eps) if "rep" in e]
    out = []
    while len(out) < B // 2:
        e = int(rng.choice(rep_idx)); s = sample_replay(eps[e], rng)
        if s is not None:
            out.append((e,) + s)
    while len(out) < B:
        e = int(rng.choice(len(eps), p=wts)); s = H.sample(eps[e], rng)
        if s is not None:
            out.append((e,) + s)
    n = len(out); NODE = np.zeros((n, H.QMAX, H.F_NODE), np.float32); HAND = np.zeros((n, 2, 4), np.float32)
    Y = np.zeros((n, H.QMAX, 3), np.float32); HID = np.zeros((n, H.QMAX), bool); MASK = np.zeros((n, H.QMAX), bool)
    for i, (e, node, hand, y, hid, nodes, c) in enumerate(out):
        q = len(nodes); NODE[i, :q] = node; HAND[i] = hand; Y[i, :q] = y; HID[i, :q] = hid; MASK[i, :q] = True
    return NODE, HAND, Y, HID, MASK, None


def train_a1():
    eps_probe = H.load_real(TRAIN); n = load_replays(eps_probe)
    assert n >= 250, f"A1 needs tracker outputs for >= 250 training garments, found {n}"
    print(f"A1: {n} training videos have real TAPNext++ outputs", flush=True)
    orig = H.load_real
    H.load_real = lambda split, _e=eps_probe: _e if split == TRAIN else orig(split)   # reuse the episodes with replays
    try:
        train("A1", sample_fn=a1_batch)
    finally:
        H.load_real = orig


# ------------------------------------------------------------------ verdict on test_fold2 (ONE opening per finalist)
GRID = {"resample": (0.25, 0.5, 1.0), "shift": (0.5, 1.0)}


def verdict(arm):
    """Plug-in chosen on folding VAL (simulated tracker; same rule as studies/fold_verdict.py), then test_fold2 with
    TAPNext++ + sceptical: none vs arm (pre-set rule) and arm vs R0 (paired Wilcoxon)."""
    from scipy.stats import wilcoxon
    tf = os.path.join(H.ROOT, "studies", "results", "tail_fix.json")        # tail-fix gates chosen on dev (8 Dec), if any
    ch = (json.load(open(tf)).get("chosen") if os.path.exists(tf) else None) if arm != "R0" else None
    gates = (ch["min_obs"], ch["gap"] if ch["gap"] is not None else np.inf) if ch else (0, np.inf)
    if ch:
        print(f"{arm}: using tail-fix gates min_obs {gates[0]}, gap {gates[1]}", flush=True)
    res = json.load(open(RES)) if os.path.exists(RES) else {}; T = res.setdefault("val", {}); E = res.setdefault("test_fold2", {})
    def summ(rows, wl):
        out = dict(per_clip=[r["err_hidden"] for r in rows], median_hidden=float(np.median([r["err_hidden"] for r in rows])),
                   wrong_layer=wl, cover95=float(np.nanmean([r.get("cover95", np.nan) for r in rows])), n=len(rows))
        fr = H.BENCH.get("frames", [])
        if fr:                                   # VR-Folding-style metrics over tracked points (see benchmark_table)
            a = np.array([f[2] for f in fr]); hcm = np.array([f[3] for f in fr])
            out["bench"] = dict(frames=len(a), mean_err_all_cm=float(a.mean()), mean_err_hidden_cm=float(np.nanmean(hcm)),
                                acc_3cm=float((a < 3).mean()), acc_5cm=float((a < 5).mean()))
        return out
    for ds in ("vr_mid", "vr_start"):
        if f"none_{ds}" not in T:
            H.PLUG_MODE = "pull"; T[f"none_{ds}"] = summ(*H.tracker_run(None, 0.0, ds, "simulated tracker", "val", name_extra="_acc"))
            json.dump(res, open(RES, "w"), indent=1)
    for mode, betas in GRID.items():
        for beta in betas:
            for ds in ("vr_mid", "vr_start"):
                key = f"{arm}_{mode}_{beta}_{ds}"
                if key not in T:
                    H.PLUG_MODE = mode; H.GATE_MIN_OBS, H.GATE_GAP = gates
                    T[key] = summ(*H.tracker_run(arm, beta, ds, "simulated tracker", "val", name_extra=f"_acc_{mode}"))
                    json.dump(res, open(RES, "w"), indent=1)
                    print(f"VAL {key}: hidden {T[key]['median_hidden']:.3f} wrong {T[key]['wrong_layer']:.1%} cover {T[key]['cover95']:.2f}", flush=True)
    ok = [(m, b) for m, bs in GRID.items() for b in bs
          if all(T[f"{arm}_{m}_{b}_{ds}"]["cover95"] >= T[f"none_{ds}"]["cover95"] - 0.03 for ds in ("vr_mid", "vr_start"))]
    mode, beta = min(ok, key=lambda mb: T[f"{arm}_{mb[0]}_{mb[1]}_vr_mid"]["median_hidden"] + T[f"{arm}_{mb[0]}_{mb[1]}_vr_start"]["median_hidden"])
    res.setdefault("chosen", {})[arm] = dict(mode=mode, beta=beta); print(f"{arm}: chosen {mode} {beta}", flush=True)
    for ds in ("vr_mid", "vr_start"):
        for a in (None, arm):
            key = f"{a or 'none'}_{ds}"
            if key not in E:
                H.PLUG_MODE = mode if a else "pull"; H.GATE_MIN_OBS, H.GATE_GAP = gates if a else (0, np.inf)
                E[key] = summ(*H.tracker_run(a, beta if a else 0.0, ds, "TAPNext++ + sceptical", "test_fold2", name_extra=f"_acc_t2_{mode}"))
                json.dump(res, open(RES, "w"), indent=1)
                print(f"TEST_FOLD2 {key}: hidden {E[key]['median_hidden']:.4f} wrong {E[key]['wrong_layer']:.1%} cover {E[key]['cover95']:.2f} (n={E[key]['n']})", flush=True)
    r = {}
    for ds in ("vr_mid", "vr_start"):
        a, b = np.array(E[f"none_{ds}"]["per_clip"]), np.array(E[f"{arm}_{ds}"]["per_clip"])
        r[ds] = dict(rel=float(np.median(b) / np.median(a) - 1), p=float(wilcoxon(b, a).pvalue),
                     wl=float(E[f"{arm}_{ds}"]["wrong_layer"] / E[f"none_{ds}"]["wrong_layer"] - 1),
                     cov_drop=float(E[f"none_{ds}"]["cover95"] - E[f"{arm}_{ds}"]["cover95"]))
    for ds in ("vr_mid", "vr_start"):                       # TAIL GUARD (user-approved 8 Dec, after the heavy-tail finding)
        a, b = np.array(E[f"none_{ds}"]["per_clip"]), np.array(E[f"{arm}_{ds}"]["per_clip"])
        r[ds].update(mean_rel=float(b.mean() / a.mean() - 1), share_50pct_worse=float(np.mean(b / a - 1 > 0.5)),
                     worst=float(np.max(b / a - 1)))
    median_win = (r["vr_mid"]["wl"] <= -0.10 and r["vr_mid"]["rel"] <= -0.03 and r["vr_mid"]["p"] < 0.05 and r["vr_start"]["rel"] <= 0.02
                  and r["vr_mid"]["cov_drop"] <= 0.03)
    tail_ok = all(r[ds]["mean_rel"] <= 0.0 and r[ds]["share_50pct_worse"] <= 0.05 for ds in ("vr_mid", "vr_start"))
    win = median_win and tail_ok
    out = dict(**r, median_rule=median_win, tail_guard=tail_ok, verdict="WIN" if win else "NO WIN")
    if arm != "R0" and "R0_vr_mid" in E:
        x, y = np.array(E["R0_vr_mid"]["per_clip"]), np.array(E[f"{arm}_vr_mid"]["per_clip"])
        out["vs_R0_mid"] = dict(rel=float(np.median(y) / np.median(x) - 1), p=float(wilcoxon(y, x).pvalue))
    res.setdefault("rule", {})[arm] = out; json.dump(res, open(RES, "w"), indent=1)
    print(f"RULE {arm} on test_fold2: VR-mid {r['vr_mid']['rel']:+.1%} (p={r['vr_mid']['p']:.3g}), wrong layer {r['vr_mid']['wl']:+.1%}, "
          f"start {r['vr_start']['rel']:+.1%}, cover drop {r['vr_mid']['cov_drop']:+.2f} | MEAN mid {r['vr_mid']['mean_rel']:+.1%} start {r['vr_start']['mean_rel']:+.1%}, "
          f">50% worse mid {r['vr_mid']['share_50pct_worse']:.0%} start {r['vr_start']['share_50pct_worse']:.0%} (median rule {median_win}, tail guard {tail_ok}) -> {out['verdict']}"
          + (f" | vs R0 mid {out['vs_R0_mid']['rel']:+.1%} (p={out['vs_R0_mid']['p']:.3g})" if "vs_R0_mid" in out else ""), flush=True)


def benchmark_table():
    """Our numbers in the VR-Folding metrics next to published ones (market study notes, competing_approaches.md).
    NOT a like-for-like comparison: our split (test_fold2, same dataset), one camera + real TAPNext++ tracker, 225
    tracked points (no full mesh, so no Chamfer), online; published methods: official split, multi-view point clouds."""
    res = json.load(open(RES)); E = res.get("test_fold2", {})
    print("method | mean err all tracked pts (cm) | hidden pts (cm) | frames <3 cm | frames <5 cm")
    print("GarmentTracking (CVPR 2023, published) | 3.88 | - | - | 85.8%")
    print("EPFL 2024 (published) | 2.36 | - | - | 97.9%")
    for k in sorted(E):
        b = E[k].get("bench")
        if b:
            print(f"ours {k} | {b['mean_err_all_cm']:.2f} | {b['mean_err_hidden_cm']:.2f} | {b['acc_3cm']:.1%} | {b['acc_5cm']:.1%}")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train_a1() if sys.argv[2] == "A1" else train(sys.argv[2])
    elif sys.argv[1] == "verdict":
        verdict(sys.argv[2])
    elif sys.argv[1] == "bench":
        benchmark_table()
