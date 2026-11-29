"""Phase 4 pilot: observation levels without oracle labels, on the Phase 3 pilot subsets (paired by episode).

All runs use the Phase 3 default (Phase 2 default + hybrid backbone + reach cap) unless stated.
The oracle reference (labelled observations, dataset visibility) is the stored Phase 3 full-set
hybrid run, restricted to the same episodes. Settings come from validation tuning
(studies/phase4_tune_l1.py, phase4_tune_depth.py, phase4_tune_tracks.py).

Resumable at episode level. Usage: python -I studies/phase4_pilot.py run | status | table
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase3_final as F
import phase3_pilot as S
from perception.harness.runner import run
from perception.harness import store
from perception import calibration as cal

OUT = os.path.join(ROOT, "studies", "results", "phase4_pilot.json")
L1_BEST = {"sim": dict(icp_trim=0.6, gmin=0.35, gmax=0.6), "vr": dict(icp_trim=1.0, gmin=0.5, gmax=1.0, cand="all"),
           "dot": dict(icp_trim=1.0, gmin=0.5, gmax=1.0, cand="all")}
REID = dict(reid=0.8)


def levels(ds):
    fam = "dot" if ds == "dot" else "vr" if ds.startswith("vr") else "sim"
    if ds == "dot":                     # no depth image; synthetic occlusion patches (no self-occlusion to render)
        return [("L1 unlabelled points", dict(obs_model="assoc", obs_params=L1_BEST["dot"])),
                ("tracks + re-ID 80%", dict(obs_model="tracks", obs_params=dict(REID, cand="all")))]
    return [
        ("L1 unlabelled points", dict(obs_model="assoc", obs_params=L1_BEST[fam])),
        ("L2 depth only", dict(obs_model="depth", obs_params=None)),
        ("L3 depth + 5% anchors", dict(obs_model="depth", obs_params=dict(anchor_frac=0.05))),
        ("tracks, geometry only", dict(obs_model="tracks", obs_params=None)),
        ("tracks + re-ID 80%", dict(obs_model="tracks", obs_params=REID)),
        ("tracks + re-ID 50%", dict(obs_model="tracks", obs_params=dict(reid=0.5))),
        ("tracks + re-ID 80%, perfect tracker", dict(obs_model="tracks", obs_params=dict(REID, track_noise=1.0, drift=0.0, jump=0.0))),
        ("tracks + re-ID 80%, silhouette off", dict(obs_model="tracks", obs_params=REID, free_space="off")),
        ("tracks + re-ID 80%, learned backbone", dict(obs_model="tracks", obs_params=REID, backbone="learned", phys_params=None)),
    ]


def oracle(ds):
    return [c for d, t, c in F.configs() if d == ds and t == "hybrid"][0]


def configs():
    out = []
    for ds in ("sim", "vr_start", "vr_mid", "dot"):
        b = oracle(ds)
        for tag, over in levels(ds):
            name = f"p4p_{ds}_{tag.split(',')[0].replace(' ', '_')}"
            out.append((ds, tag, dataclasses.replace(b, name=name, episodes=S.N_PILOT[ds], **over)))
    return out


def cmd_run():
    for ds, tag, cfg in configs():
        d = store.run_dir(cfg)
        if (d / "meta.json").exists():
            continue
        t0 = time.time()
        rows, _, _ = run(cfg, resume_dir=d)
        store.finalize(cfg, d, rows)
        print(f"done {ds:8s} {tag:40s} median hid={np.median([r['err_hidden'] for r in rows]):.4f} n={len(rows)} "
              f"({time.time() - t0:.0f}s)", flush=True)
    print("PILOT RUNS COMPLETE")


def cmd_status():
    cf = configs(); done = sum((store.run_dir(c) / "meta.json").exists() for _, _, c in cf)
    eps = sum(store.episodes_done(store.run_dir(c)) for _, _, c in cf)
    print(f"pilot runs complete: {done}/{len(cf)}   episodes stored: {eps}")


def load(cfg, episodes=None):
    d = store.RESULTS_DIR / store.run_id(cfg)
    if not (d / "meta.json").exists():
        return None
    rows = [json.loads(l) for l in open(d / "rows.jsonl")]
    keep = None if episodes is None else set(episodes)
    if keep is not None:
        rows = [r for r in rows if r["episode"] in keep]
    ev = {}
    for f in (d / "ep").glob("*.npz"):
        if keep is None or int(f.stem) in keep:
            z = np.load(f); ev[int(f.stem)] = {k: z[k] for k in z.files}
    return rows, cal.evaluate(ev, "aci", gamma=0.1)


def cmd_table():
    from perception.harness import analysis
    res = {}
    for ds in ("sim", "vr_start", "vr_mid", "dot"):
        eps = [c for d, t, c in configs() if d == ds][0].episodes
        ref = load(oracle(ds), None if eps == "all" else eps)
        if ref is None:
            continue
        rb = {r["episode"]: r for r in ref[0]}
        print(f"\n=== {ds} ({len(rb)} episodes) ===")
        print(f"  {'oracle (labels)':40s} median {np.median([r['err_hidden'] for r in ref[0]]):.4f}  "
              f"visible {np.median([r['err_vis'] for r in ref[0]]):.3f}  ACI cov95 {ref[1]['coverage']['95%']:.2f}")
        for d2, tag, cfg in configs():
            if d2 != ds:
                continue
            got = load(cfg)
            if got is None:
                print(f"  {tag:40s} (not finished)"); continue
            rows, c = got
            common = sorted(set(r["episode"] for r in rows) & set(rb))
            by = {r["episode"]: r for r in rows}
            a = np.array([by[e]["err_hidden"] for e in common]); b = np.array([rb[e]["err_hidden"] for e in common])
            p = analysis._wilcoxon(a - b) if len(common) > 5 else float("nan")
            ratio = np.median(a) / np.median(b)
            print(f"  {tag:40s} median {np.median(a):.4f} ({ratio:4.2f}x oracle)  visible {np.median([by[e]['err_vis'] for e in common]):.3f}  "
                  f"better than oracle in {np.mean(a < b):4.0%}  ACI cov95 {c['coverage']['95%']:.2f}  blow-ups {int(np.sum(a > 5))}  "
                  f"{np.mean([r['runtime_s'] for r in rows]):.1f}s/ep")
            res.setdefault(ds, {})[tag] = dict(median=float(np.median(a)), oracle=float(np.median(b)), ratio=float(ratio),
                                              p=float(p), aci95=c["coverage"]["95%"], blowups=int(np.sum(a > 5)))
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    {"run": cmd_run, "status": cmd_status, "table": cmd_table}[sys.argv[1] if len(sys.argv) > 1 else "status"]()
