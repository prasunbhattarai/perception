"""Phase 3 pilot: motion backbone (F6) inside the full filter, on a subset of the test data.

Backbones: learned (ParticleFormer; the Phase 2 default), physics (calibrated PBD), hybrid
(ParticleFormer + physics consistency, alpha 0.6 and 1.0), and hybrid + can't-stretch (F12) to test
whether physics makes F12 redundant (H3.4).

Base filter per dataset = the Phase 2 default where it applies:
  sim / VR : silhouette (F1) + uncertainty growth (F4) + auto graph (F10)
  DOT      : Phase 1 EnKF set-up (CCC graph, PF2 with velocity); F1 is not valid on DOT (synthetic
             occlusion patches), so the base is F4 + CCC.
Pilot size: about 60 applicable episodes per dataset (all 4 test sequences on DOT). CRN seeds, so every
row pairs episode by episode. Resumable at episode level. Physics settings: calibrated on training data
(studies/results/phase3_physics_params.json + the rest-length fix); simulator uses the generator's own
settings (model-matched, therefore optimistic: flagged in every report).

Usage: python -I studies/phase3_pilot.py run | status | table
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase2_screen as P
from perception.harness.config import Config
from perception.harness.runner import run, summarize
from perception.harness import store
from perception import calibration as cal

PARAMS = json.load(open(os.path.join(ROOT, "studies", "results", "phase3_physics_params.json")))
PHYS = {
    "sim": dict(grav=0.5, iters=12, damp=0.98, stiff_scale=1.0, coll_r=0.45),               # generator settings
    "vr": dict(grav=0.0, iters=12, damp=0.9, stiff_scale=1.0, coll_r=0.25, rest_mode="initial"),
    "dot": dict(grav=0.05, iters=12, damp=0.98, stiff_scale=1.0, coll_r=0.25, rest_mode="initial",
                gravity=PARAMS["dot"]["gravity_dir"]),
}
BACKBONES = [("learned", {}), ("physics", dict(backbone="physics")),
             ("hybrid a0.6", dict(backbone="hybrid", hybrid_alpha=0.6)),
             ("hybrid a1.0", dict(backbone="hybrid", hybrid_alpha=1.0)),
             ("hybrid a0.6 + can't-stretch", dict(backbone="hybrid", hybrid_alpha=0.6, inext=True, sig_l=0.15))]
N_PILOT = {"sim": list(range(110)), "vr_start": list(range(60)), "vr_mid": list(range(60)), "dot": "all"}


def base_config(ds):
    if ds == "dot":
        return Config(name="p3_dot", dataset="dot", protocol="full", split="test", rng_mode="crn", seed=1,
                      model_kind="pf2", model_path="experiments/results/pfdot17_vel.pt", model_use_vel=True,
                      graph="ccc", graph_params=dict(r=0.8, h=1.0), q=0.03, loc_c=3.0, log_events=True,
                      noise_model="hetero", hetero_b=0.5)
    trio = {"F1": 1, "F2": -1, "F4": 1, "F5": -1, "F10": 1, "F12": -1}
    c = P.make_config(trio, ds, P.tuned())
    return dataclasses.replace(c, name=f"p3_{ds}")


def configs():
    out = []
    for ds in ("sim", "vr_start", "vr_mid", "dot"):
        b = base_config(ds)
        phys = PHYS["dot" if ds == "dot" else "vr" if ds.startswith("vr") else "sim"]
        for tag, over in BACKBONES:
            extra = dict(over)
            if over.get("backbone") in ("physics", "hybrid"):
                extra["phys_params"] = phys
            name = f"{b.name}_{tag.replace(' ', '_').replace('+', 'p').replace(chr(39), '')}"
            out.append((ds, tag, dataclasses.replace(b, name=name, episodes=N_PILOT[ds], **extra)))
    return out


def cmd_run():
    for ds, tag, cfg in configs():
        d = store.run_dir(cfg)
        if (d / "meta.json").exists():
            continue
        t0 = time.time()
        rows, _, complete = run(cfg, resume_dir=d)
        store.finalize(cfg, d, rows)
        s = summarize(rows)
        print(f"done {ds:8s} {tag:28s} median hid={np.median([r['err_hidden'] for r in rows]):.4f} "
              f"raw cov95={s['cover95']:.2f} {s['runtime_s']:.1f}s/ep ({time.time() - t0:.0f}s)", flush=True)
    print("PILOT COMPLETE")


def cmd_status():
    cf = configs(); done = sum((store.run_dir(c) / "meta.json").exists() for _, _, c in cf)
    eps = sum(store.episodes_done(store.run_dir(c)) for _, _, c in cf)
    print(f"pilot runs complete: {done}/{len(cf)}   episodes stored: {eps}")


def cmd_table():
    res = {}
    for ds, tag, cfg in configs():
        d = store.run_dir(cfg)
        if not (d / "meta.json").exists():
            print(f"{ds:8s} {tag:28s} (not finished)"); continue
        rows = [json.loads(l) for l in open(d / "rows.jsonl")]
        ev = {}
        for f in (d / "ep").glob("*.npz"):
            z = np.load(f); ev[int(f.stem)] = {k: z[k] for k in z.files}
        c = cal.evaluate(ev, "aci", gamma=0.1)
        e = {r["episode"]: r["err_hidden"] for r in rows}
        res.setdefault(ds, {})[tag] = (e, rows, c)
    for ds, R in res.items():
        if "learned" not in R: continue
        base = R["learned"][0]
        print(f"\n=== {ds} ({len(base)} episodes) ===")
        for tag, (e, rows, c) in R.items():
            common = sorted(set(e) & set(base))
            a = np.array([e[k] for k in common]); b = np.array([base[k] for k in common])
            med = np.median(a); ch = np.median(a) / np.median(b) - 1
            win = np.mean(a < b) if tag != "learned" else float("nan")
            div = int(np.sum(a > 5))
            print(f"  {tag:28s} median {med:.4f} ({ch * 100:+5.1f}% vs learned)  wins {win:4.0%}  "
                  f"raw cov95 {np.mean([r['cover95'] for r in rows]):.2f}  ACI cov95 {c['coverage']['95%']:.2f}  "
                  f"div {div}  {np.mean([r['runtime_s'] for r in rows]):.1f}s/ep")


if __name__ == "__main__":
    {"run": cmd_run, "status": cmd_status, "table": cmd_table}[sys.argv[1] if len(sys.argv) > 1 else "status"]()
