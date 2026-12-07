"""MAIN plan (6 Dec): hidden-state model trained with the user's crumpled / full-lift / reverse simulation, tested on
REAL VR-Folding flattening clips. Same model, loss and tracker plug-in as studies/hidden_model.py (imported).

Data
  real flattening clips (data_dl/vrflattening/videos), split by garment instance: id % 5 == 0 TEST (never used to
    build, tune or select anything), id % 5 == 1 VAL (checkpoint selection + pull strength), others TRAIN.
    Top-view visibility (experiments/vrf_convert.py), like the real folding data.
  sim (studies/crumple_sim.py make_hang, seed 400, 200 episodes; garments exclude test AND val instances):
    hanging -> lowered into a pile -> lift until fully in the air -> hold -> the lift played backwards; 5 camera views.

Arms (each 30k steps, B 64, lr 5e-4; best checkpoint on real VAL hidden error, top view):
  Rf        real flattening train only (baseline)
  RfRev     + the same real clips played backwards        (user's reverse idea on real motion)
  C         sim only                                      (transfer of the sim alone)
  RfC       real + sim (equal frame share per batch)
  RfCnoRev  real + sim WITHOUT the reversed half          (does the reverse half of the sim add anything?)
  CRf       start from C, fine-tune on real only (15k steps, lr 2e-4)

Test (pre-set, written 6 Dec before any result): flattening TEST clips, simulated tracker (no TAPNext++ replay files
exist for flattening), protocols VR-mid / VR start, each arm at its VAL-chosen beta vs the same tracker without a model.
  WIN (per arm)  : wrong layer <= -10% AND VR-mid median hidden <= -3% (paired Wilcoxon p < 0.05)
                   AND VR start <= +2% AND coverage drop <= 0.03
  SIM HELPS      : RfC or CRf WINS and beats Rf on VR-mid hidden (Wilcoxon p < 0.05)
  REVERSE HELPS  : (real) RfRev beats Rf, or (sim) RfC beats RfCnoRev, on VR-mid hidden (Wilcoxon p < 0.05)

Commands: convert | prep | train <arm> [steps] | val | beta | eval | all
"""
import glob, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "studies")):
    sys.path.insert(0, p)
import hidden_model as H

FLAT = os.path.join(ROOT, "data_dl", "vrflattening", "videos")
CRAW = os.path.join(ROOT, "data_dl", "vrfolding", "sim_crumple")
SIM_SEED, N_SIM = 400, 290          # 290 ATTEMPTS: ~70% pass studies/sim_validate.py -> ~200 usable (user: 200)
N_SIM_MIN = 160
OUT = os.path.join(ROOT, "studies", "results", "flat")
RCACHE, SCACHE = os.path.join(OUT, "real"), os.path.join(OUT, "sim")
RES = os.path.join(ROOT, "studies", "results", "flat_model.json")
ARMS = ("Rf", "RfRev", "C", "RfC", "RfCnoRev", "CRf", "Rf5")
# Rf5 (7 Dec, user): real TRAIN clips with 5 camera views (top + 4 tilted 45 deg, hidden_model.convert_multiview) -
# tests the user's "many angles" idea on real motion. VAL / TEST stay top view. "Angles help" = Rf5 beats Rf on TEST
# VR-mid median hidden (paired Wilcoxon p < 0.05). Written before running.
RCACHE5 = os.path.join(OUT, "real5")
MODEL = {a: os.path.join(ROOT, "experiments", "results", f"flat_{a}.pt") for a in ARMS}
H.MODEL.update(MODEL)                                   # so H.load_net / H.tracker_run find these arms


def split_of(name):
    i = int(os.path.basename(name).split("_")[1]) % 5
    return "test" if i == 0 else ("val" if i == 1 else "train")


# ------------------------------------------------------------------ data
def convert_real():
    """Each real clip -> RCACHE/<name>.npz (resumable), then experiments/vr/flat_{train,val,test}.npz."""
    import vrf_convert as VC
    os.makedirs(RCACHE, exist_ok=True); t0 = time.time()
    files = sorted(glob.glob(os.path.join(FLAT, "*.npz")))
    for i, f in enumerate(files):
        out = os.path.join(RCACHE, os.path.basename(f))
        if os.path.exists(out):
            continue
        try:
            e = VC.convert_video(f, 225)
        except Exception as err:
            print(f"  SKIP {os.path.basename(f)}: {type(err).__name__}: {err}", flush=True); continue
        np.savez_compressed(out + ".tmp.npz", **e); os.replace(out + ".tmp.npz", out)
        if (i + 1) % 25 == 0:
            print(f"  converted {i + 1}/{len(files)} ({time.time() - t0:.0f}s)", flush=True)
    for split in ("train", "val", "test"):
        fs = sorted(f for f in glob.glob(os.path.join(RCACHE, "*.npz")) if split_of(f) == split)
        L = [dict(np.load(f)) | dict(name=os.path.basename(f)[:-4]) for f in fs]
        Tm = max(int(e["length"]) for e in L)
        pad = lambda a: np.concatenate([a, np.repeat(a[-1:], Tm - len(a), 0)])
        np.savez_compressed(os.path.join(ROOT, "experiments", "vr", f"flat_{split}.npz"),
                            **{k: np.stack([pad(e[k]) for e in L]) for k in ("X", "vis", "gpos", "gflag")},
                            geo=np.stack([e["geo"] for e in L]), length=np.array([int(e["length"]) for e in L]),
                            spacing=np.array([float(e["spacing"]) for e in L]), names=np.array([e["name"] for e in L]))
        print(f"flat_{split}: {len(L)} clips, frames median {np.median([int(e['length']) for e in L]):.0f}", flush=True)


def convert_real5():
    """TRAIN real clips -> 5-view cache RCACHE5/<name>.npz (resumable)."""
    os.makedirs(RCACHE5, exist_ok=True); t0 = time.time()
    files = [f for f in sorted(glob.glob(os.path.join(FLAT, "*.npz"))) if split_of(f) == "train"]
    for i, f in enumerate(files):
        out = os.path.join(RCACHE5, os.path.basename(f))
        if os.path.exists(out):
            continue
        try:
            e = H.convert_multiview(f)
        except Exception as err:
            print(f"  SKIP {os.path.basename(f)}: {type(err).__name__}: {err}", flush=True); continue
        np.savez_compressed(out + ".tmp.npz", **e); os.replace(out + ".tmp.npz", out)
        if (i + 1) % 25 == 0:
            print(f"  5-view converted {i + 1}/{len(files)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"REAL5 COMPLETE: {len(glob.glob(os.path.join(RCACHE5, '*.npz')))} train clips with 5 views", flush=True)


def load_real5():
    eps = []
    for f in sorted(glob.glob(os.path.join(RCACHE5, "*.npz"))):
        d = np.load(f); L = int(d["length"])
        eps.append(dict(X=d["X"], vis=d["vis"], gpos=d["gpos"], gflag=d["gflag"], geo=d["geo"], L=L))
    return eps


def load_real(split):
    return H.load_real(f"flat_{split}")


def prep_sim(wait=True):
    """Sim episodes -> 5-view cache (resumable). Only episodes that pass studies/sim_validate.py checks are used."""
    import sim_validate as SV
    os.makedirs(SCACHE, exist_ok=True); t00 = time.time(); bad = set()
    while True:
        files = sorted(glob.glob(os.path.join(CRAW, f"*_h{SIM_SEED}.npz")))
        for f in files:
            out = os.path.join(SCACHE, os.path.basename(f)); rej = out[:-4] + ".rejected"
            if os.path.exists(out) or os.path.exists(rej):
                continue
            o = SV.check_episode(f)
            keys = ("sane", "seam", "stretch", "lifted", "reverse", "grip", "convert_ok", "camera", "lowered")
            failed = [k for k in keys if not o[k]]
            if failed:
                open(rej, "w").write(",".join(failed)); print(f"  REJECTED {os.path.basename(f)}: {failed}", flush=True); continue
            e = H.convert_multiview(f); d = np.load(f)
            e.update(n_fwd=int(d["n_fwd"]), i_lift=int(d["i_lift"]), n_crumple=int(d["n_crumple"]))
            np.savez_compressed(out + ".tmp.npz", **e); os.replace(out + ".tmp.npz", out)
        n_ok = len(glob.glob(os.path.join(SCACHE, "*.npz"))); n_rej = len(glob.glob(os.path.join(SCACHE, "*.rejected")))
        print(f"  prep: {n_ok} sim episodes ready, {n_rej} rejected, {len(files)}/{N_SIM} generated ({time.time() - t00:.0f}s)", flush=True)
        if not wait or len(files) >= N_SIM:
            break
        time.sleep(120)
    print("SIM PREP COMPLETE", flush=True)


def load_sim(no_rev=False):
    eps = []
    for f in sorted(glob.glob(os.path.join(SCACHE, "*.npz"))):
        d = np.load(f); L = int(d["n_fwd"]) if no_rev else int(d["length"])
        eps.append(dict(X=d["X"][:L], vis=d["vis"][:, :L], gpos=d["gpos"][:L], gflag=d["gflag"][:L], geo=d["geo"], L=L))
    return eps


# ------------------------------------------------------------------ training
def arm_data(arm):
    real = load_real("train") if arm in ("Rf", "RfRev", "RfC", "RfCnoRev", "CRf") else []
    if arm == "Rf5":
        real = load_real5(); assert len(real) >= 300, f"Rf5: only {len(real)} 5-view train clips"
    if arm == "RfRev":
        real = real + [H.reverse(e) for e in real]
    sim = load_sim(no_rev=(arm == "RfCnoRev")) if arm in ("C", "RfC", "RfCnoRev") else []
    return real, sim


def train(arm, steps=30000, B=64, lr=5e-4, seed=0):
    import torch
    from perception.models.particleformer import DEV
    if os.path.exists(MODEL[arm]):
        print(f"arm {arm}: model exists", flush=True); return
    if arm == "CRf":
        steps, lr = 15000, 2e-4
    real, sim = arm_data(arm); eps = real + sim
    assert eps, f"arm {arm}: no training data"
    if arm in ("C", "RfC", "RfCnoRev"):
        assert len(sim) >= N_SIM_MIN, f"arm {arm}: only {len(sim)} usable sim episodes (need >= {N_SIM_MIN})"
    fr = sum(e["L"] for e in real); fs = sum(e["L"] for e in sim)
    wts = np.array([e["L"] for e in eps], float)
    if real and sim:
        wts = np.array([e["L"] / fr * 0.5 for e in real] + [e["L"] / fs * 0.5 for e in sim])
    wts /= wts.sum()
    val = load_real("val"); V = H.fixed_val(val)
    print(f"arm {arm}: {len(real)} real clips ({fr} frames) + {len(sim)} sim episodes ({fs} frames); val {len(val)} clips", flush=True)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = H.make_net().to(DEV)
    if arm == "CRf":
        assert os.path.exists(MODEL["C"]), "CRf needs C trained first"
        net.load_state_dict(torch.load(MODEL["C"], map_location=DEV)); print("arm CRf: initialised from C", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    CK = MODEL[arm] + ".ckpt"; s0, best, state, hist = 0, 1e9, None, []
    if os.path.exists(CK):
        ck = torch.load(CK, map_location=DEV, weights_only=False)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"])
        s0, best, state, hist = ck["step"], ck["best"], ck["state"], ck["hist"]; rng = np.random.default_rng([seed, s0])
        print(f"arm {arm}: resumed at step {s0}", flush=True)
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
            print(f"  step {st + 1:6d} loss {loss.item():.4f} | real flattening VAL: hidden err top {m['err_top']:.3f} best-of-{H.K} "
                  f"{m['err_best_of_K']:.3f} (stay-where-last-seen {m['err_last_seen']:.3f}) wrong layer {m['wrong_layer_top']:.1%} "
                  f"| {time.time() - t0:.0f}s", flush=True)
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), step=st + 1, best=best,
                            state=state, hist=hist), CK + ".tmp")
            os.replace(CK + ".tmp", CK)
    torch.save(state, MODEL[arm] + ".tmp"); os.replace(MODEL[arm] + ".tmp", MODEL[arm])
    res = json.load(open(RES)) if os.path.exists(RES) else {}
    res.setdefault("train", {})[arm] = dict(real_frames=fr, sim_frames=fs, best_val_err_top=best, hist=hist)
    json.dump(res, open(RES, "w"), indent=1)
    print(f"arm {arm}: trained, best real-val hidden error {best:.3f} ({(time.time() - t0) / 60:.0f} min)", flush=True)


def standalone():
    res = json.load(open(RES)) if os.path.exists(RES) else {}
    sets = dict(real_val=load_real("val"))
    for arm in ARMS:
        if not os.path.exists(MODEL[arm]):
            continue
        net = H.load_net(arm)
        for nm, eps in sets.items():
            m = H.evaluate_fixed(net, H.fixed_val(eps), eps)
            res.setdefault("standalone", {}).setdefault(arm, {})[nm] = m
            print(f"{arm:8s} {nm}: hidden err top {m['err_top']:.3f}  best-of-{H.K} {m['err_best_of_K']:.3f}  "
                  f"stay-where-last-seen {m['err_last_seen']:.3f}  wrong layer {m['wrong_layer_top']:.1%}", flush=True)
    json.dump(res, open(RES, "w"), indent=1)


# ------------------------------------------------------------------ in the tracker
TAG = "simulated tracker"
N_TUNE = 30          # pull strength tuned on the first 30 VAL clips (all 102: ~10 min per tracker run, ~9 h for 6 arms);
                     # decided 6 Dec 14:20 before any tracker result; TEST still uses all clips


def tune_beta():
    res = json.load(open(RES)) if os.path.exists(RES) else {}; T = res.setdefault("beta", {})
    for ds in ("vr_mid", "vr_start"):
        if f"none_{ds}" not in T:
            rows, wl = H.tracker_run(None, 0.0, ds, TAG, "flat_val", episodes=list(range(N_TUNE)))
            T[f"none_{ds}"] = dict(median_hidden=float(np.median([r["err_hidden"] for r in rows])), wrong_layer=wl)
            json.dump(res, open(RES, "w"), indent=1)
    for arm in ARMS:
        if not os.path.exists(MODEL[arm]):
            continue
        for beta in (0.1, 0.25, 0.5):
            for ds in ("vr_mid", "vr_start"):
                key = f"{arm}_{beta}_{ds}"
                if key in T:
                    continue
                rows, wl = H.tracker_run(arm, beta, ds, TAG, "flat_val", episodes=list(range(N_TUNE)))
                T[key] = dict(median_hidden=float(np.median([r["err_hidden"] for r in rows])), wrong_layer=wl)
                print(f"val {key}: median hidden {T[key]['median_hidden']:.3f} wrong layer {wl:.1%} "
                      f"(no model {T['none_' + ds]['median_hidden']:.3f} / {T['none_' + ds]['wrong_layer']:.1%})", flush=True)
                json.dump(res, open(RES, "w"), indent=1)
        best = min((0.1, 0.25, 0.5), key=lambda b: T[f"{arm}_{b}_vr_mid"]["median_hidden"] + T[f"{arm}_{b}_vr_start"]["median_hidden"])
        T[f"chosen_{arm}"] = best; print(f"arm {arm}: beta {best}", flush=True)
        json.dump(res, open(RES, "w"), indent=1)


PLUG_RES = os.path.join(ROOT, "studies", "results", "flat_plugin.json")
PLUG_GRID = {"pull": (0.5,), "shift": (0.5, 1.0, 1.5), "resample": (0.25, 0.5, 1.0), "inflate": (0.25, 0.5, 1.0)}


def tune_plugin(arm="Rf"):
    """7 Dec: choose how the model enters the ensemble WITHOUT the coverage collapse. VAL only (first N_TUNE clips).
    Pre-set selection (written before running): among (mode, beta) whose cover95 drop vs no model is <= 0.03 on BOTH
    protocols, the lowest VR-mid + VR start median hidden error. 'pull 0.5' (6 Dec plug-in) is included as reference."""
    res = json.load(open(PLUG_RES)) if os.path.exists(PLUG_RES) else {}; T = res.setdefault(arm, {})
    summ = lambda rows, wl: dict(median_hidden=float(np.median([r["err_hidden"] for r in rows])), wrong_layer=wl,
                                 cover95=float(np.nanmean([r.get("cover95", np.nan) for r in rows])))
    for ds in ("vr_mid", "vr_start"):
        if f"none_{ds}" not in T:
            H.PLUG_MODE = "pull"; rows, wl = H.tracker_run(None, 0.0, ds, TAG, "flat_val", episodes=list(range(N_TUNE)), name_extra="_plug")
            T[f"none_{ds}"] = summ(rows, wl); json.dump(res, open(PLUG_RES, "w"), indent=1)
            print(f"VAL none {ds}: {T[f'none_{ds}']}", flush=True)
    for mode, betas in PLUG_GRID.items():
        for beta in betas:
            for ds in ("vr_mid", "vr_start"):
                key = f"{mode}_{beta}_{ds}"
                if key in T:
                    continue
                H.PLUG_MODE = mode
                rows, wl = H.tracker_run(arm, beta, ds, TAG, "flat_val", episodes=list(range(N_TUNE)), name_extra=f"_plug_{mode}")
                T[key] = summ(rows, wl); json.dump(res, open(PLUG_RES, "w"), indent=1)
                n = T[f"none_{ds}"]
                print(f"VAL {arm} {key}: hidden {T[key]['median_hidden']:.3f} (none {n['median_hidden']:.3f}), wrong layer "
                      f"{T[key]['wrong_layer']:.1%} ({n['wrong_layer']:.1%}), cover95 {T[key]['cover95']:.2f} ({n['cover95']:.2f})", flush=True)
    H.PLUG_MODE = "pull"
    ok = [(m, b) for m, bs in PLUG_GRID.items() for b in bs
          if all(T[f"{m}_{b}_{ds}"]["cover95"] >= T[f"none_{ds}"]["cover95"] - 0.03 for ds in ("vr_mid", "vr_start"))]
    if ok:
        best = min(ok, key=lambda mb: T[f"{mb[0]}_{mb[1]}_vr_mid"]["median_hidden"] + T[f"{mb[0]}_{mb[1]}_vr_start"]["median_hidden"])
        T["chosen"] = dict(mode=best[0], beta=best[1])
        print(f"CHOSEN for {arm}: {best[0]} beta {best[1]} (candidates keeping coverage: {ok})", flush=True)
    else:
        T["chosen"] = None; print(f"NO plug-in variant keeps coverage within 0.03 for {arm}", flush=True)
    json.dump(res, open(PLUG_RES, "w"), indent=1)


def evaluate():
    from scipy.stats import wilcoxon
    res = json.load(open(RES)); E = res.setdefault("eval", {})
    for ds in ("vr_mid", "vr_start"):
        for arm in [None] + [a for a in ARMS if os.path.exists(MODEL[a])]:
            key = f"{arm or 'none'}_{ds}"
            if key in E:
                continue
            beta = res["beta"][f"chosen_{arm}"] if arm else 0.0
            rows, wl = H.tracker_run(arm, beta, ds, TAG, "flat_test", name_extra="_test")
            h = [r["err_hidden"] for r in rows]; cov = [r["cover95"] for r in rows if r.get("cover95") == r.get("cover95")]
            E[key] = dict(beta=beta, per_clip=h, names=[r.get("name") for r in rows], median_hidden=float(np.median(h)),
                          wrong_layer=wl, cover95=float(np.mean(cov)) if cov else None)
            print(f"test {key}: median hidden {np.median(h):.4f} wrong layer {wl:.1%} cover95 {E[key]['cover95']} (n={len(h)})", flush=True)
            json.dump(res, open(RES, "w"), indent=1)
    V = {}
    pw = lambda a, b: (float(np.median(np.array(b)) / np.median(np.array(a)) - 1), float(wilcoxon(np.array(b), np.array(a)).pvalue))
    for arm in [a for a in ARMS if f"{a}_vr_mid" in E]:
        r = {}
        for ds in ("vr_mid", "vr_start"):
            rel, p = pw(E[f"none_{ds}"]["per_clip"], E[f"{arm}_{ds}"]["per_clip"])
            r[ds] = dict(rel=rel, p=p, wl=float(E[f"{arm}_{ds}"]["wrong_layer"] / E[f"none_{ds}"]["wrong_layer"] - 1))
        ca, cb = E["none_vr_mid"]["cover95"], E[f"{arm}_vr_mid"]["cover95"]
        win = (r["vr_mid"]["wl"] <= -0.10 and r["vr_mid"]["rel"] <= -0.03 and r["vr_mid"]["p"] < 0.05 and r["vr_start"]["rel"] <= 0.02
               and (ca is None or cb is None or cb >= ca - 0.03))
        V[arm] = dict(**r, verdict="WIN" if win else "NO WIN")
        print(f"RULE {arm}: VR-mid hidden {r['vr_mid']['rel']:+.1%} (p={r['vr_mid']['p']:.3g}), wrong layer {r['vr_mid']['wl']:+.1%}, "
              f"VR start {r['vr_start']['rel']:+.1%} -> {V[arm]['verdict']}", flush=True)

    def beats(a, b):
        if f"{a}_vr_mid" not in E or f"{b}_vr_mid" not in E:
            return None
        rel, p = pw(E[f"{b}_vr_mid"]["per_clip"], E[f"{a}_vr_mid"]["per_clip"]); return dict(rel=rel, p=p, yes=rel < 0 and p < 0.05)
    for a in ("RfC", "CRf"):
        b = beats(a, "Rf")
        if b:
            V[f"sim_helps_{a}"] = dict(**b, verdict="YES" if (b["yes"] and V.get(a, {}).get("verdict") == "WIN") else "NO")
            print(f"SIM HELPS ({a} vs Rf): VR-mid {b['rel']:+.1%} (p={b['p']:.3g}) -> {V[f'sim_helps_{a}']['verdict']}", flush=True)
    for a, b_ in (("RfRev", "Rf"), ("RfC", "RfCnoRev")):
        b = beats(a, b_)
        if b:
            V[f"reverse_helps_{a}_vs_{b_}"] = dict(**b, verdict="YES" if b["yes"] else "NO")
            print(f"REVERSE HELPS ({a} vs {b_}): VR-mid {b['rel']:+.1%} (p={b['p']:.3g}) -> {'YES' if b['yes'] else 'NO'}", flush=True)
    res["verdict"] = V; json.dump(res, open(RES, "w"), indent=1)
    print("FLAT MODEL COMPLETE", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "plugin":
        tune_plugin(sys.argv[2] if len(sys.argv) > 2 else "Rf")
    if cmd == "convert5":
        convert_real5()
    if cmd == "convert":
        convert_real()
    if cmd == "prep":
        prep_sim(wait=True)
    if cmd == "train":
        train(sys.argv[2], **({"steps": int(sys.argv[3])} if len(sys.argv) > 3 else {}))
    if cmd == "all":
        for a in ARMS:
            train(a)
    if cmd in ("val", "all"):
        standalone()
    if cmd in ("beta", "all"):
        tune_beta()
    if cmd in ("eval", "all"):
        evaluate()
