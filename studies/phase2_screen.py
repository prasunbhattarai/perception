"""Phase 2, step 2: screening of six features on top of the winner, with interactions.

Factors (all on top of the Phase-1 winner, online ACI calibration applied in analysis):
  F1  free-space constraints            off | project   (settings tuned on validation)
  F2  depth-order localisation cut      off | on        (only with F1 on)
  F4  heteroscedastic process noise     scalar | hetero (tuned)
  F5  robust adaptive inflation         enkf | robust   (tuned)
  F10 graph                             static kNN | auto (graph chosen per dataset on validation)
  F12 inextensibility                   off | on
Design: base factors F1, F2, F4, F5, F10 with generator F12 = F1*F2*F4*F5*F10, a 2^(6-1)
resolution-VI half fraction (32 runs). In rows with F1 = off, F2 is forced off: F2 needs F1
(IMPLEMENTATION_PLAN.md §2.1). The F1 = off half then becomes a full 2^4 factorial in F4, F5, F10
and F12, and F2 is analysed within F1 = on.
Datasets: simulator test_big (protocol B) and VR test_all (protocols start and mid), all with
common random numbers, so every configuration sees identical episodes and noise.

RESUMABLE. Every finished episode is stored immediately. Usage:
  python -I studies/phase2_screen.py run --hours 2     # work for up to 2 h, then stop cleanly
  python -I studies/phase2_screen.py status            # progress + time estimate
  python -I studies/phase2_screen.py analyze           # main effects, interactions, guardrails (uses what is done)
Killing the process at any moment loses at most the episode in progress.
"""
import dataclasses, itertools, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from perception.harness.config import Config
from perception.harness.runner import run, summarize
from perception.harness import store, design, analysis
from perception import calibration as cal

HERE = os.path.dirname(os.path.abspath(__file__))
TUNE = os.path.join(HERE, "results", "phase2_tune.json")
OUT = os.path.join(HERE, "results", "phase2_screen.json")
FACTORS = ["F1", "F2", "F4", "F5", "F10", "F12"]
DATASETS = {
    "sim": dict(dataset="sim", protocol="B", split="test_big", model_kind="pfs",
                model_path="experiments/results/pfsim_faith_mse.pt", q=0.06, loc_c=3.0),
    "vr_start": dict(dataset="vr", protocol="start", split="test_all", model_kind="pfs",
                     model_path="experiments/results/pfvr_faith_mse.pt", q=0.06, loc_c=3.0),
    "vr_mid": dict(dataset="vr", protocol="mid", split="test_all", model_kind="pfs",
                   model_path="experiments/results/pfvr_faith_mse.pt", q=0.12, loc_c=3.0),
}
# F10 "auto": graph picked per dataset from the Phase-1 calibration-split (validation) accuracy
AUTO_GRAPH = {"sim": ("ccc", dict(r=0.8, h=0.5)), "vr_start": ("knn", dict(k=6)), "vr_mid": ("knn", dict(k=6))}
KNN = ("knn", dict(k=6))


def tuned():
    """Best setting per feature from validation (sim + vr_mid): lowest mean relative error."""
    t = json.load(open(TUNE))
    base = {ds: t[ds]["baseline"]["err_hidden"] for ds in t}
    def pick(prefix):
        cands = sorted({k for ds in t for k in t[ds] if k.startswith(prefix)})
        score = {k: np.mean([t[ds][k]["err_hidden"] / base[ds] for ds in t if k in t[ds]]) for k in cands}
        return min(score, key=score.get), score
    out = {}
    for f, prefix in (("F1", "F1d "), ("F4", "F4 "), ("F5", "F5 ")):
        k, sc = pick(prefix); out[f] = (k, sc[k])
    return out


def parse(tag):
    kv = dict(p.split("=") for p in tag.split()[1:])
    return {k: (float(v) if k != "mode" else v) for k, v in kv.items()}


def design_rows():
    names, M = design.fractional_factorial(["F1", "F2", "F4", "F5", "F10"], {"F12": "F1*F2*F4*F5*F10"})
    rows = []
    for r in M:
        lv = dict(zip(names, r))
        if lv["F1"] < 0: lv["F2"] = -1                       # F2 requires F1
        rows.append(lv)
    return rows


def make_config(lv, ds, tz):
    over = dict(DATASETS[ds])
    g, gp = AUTO_GRAPH[ds] if lv["F10"] > 0 else KNN
    over.update(graph=g, graph_params=gp, topology_mode="auto" if lv["F10"] > 0 else "static")
    if lv["F1"] > 0:
        p = parse(tz["F1"][0]); over.update(free_space=p["mode"], fs_margin=p["m"])
    if lv["F2"] > 0: over.update(depth_order="on")
    if lv["F4"] > 0: over.update(noise_model="hetero", hetero_b=parse(tz["F4"][0])["b"])
    if lv["F5"] > 0: over.update(update="robust", robust_cap=parse(tz["F5"][0])["cap"])
    if lv["F12"] > 0: over.update(inext=True, sig_l=0.15)
    tag = "".join(f"{f}{'+' if lv[f] > 0 else '-'}" for f in FACTORS)
    return Config(name=f"p2_{ds}_{tag}", rng_mode="crn", seed=1, log_events=True, **over)


def all_configs():
    tz = tuned()
    return [(lv, ds, make_config(lv, ds, tz)) for lv in design_rows() for ds in DATASETS]


def cmd_run(hours):
    deadline = time.time() + hours * 3600 if hours else None
    for lv, ds, cfg in all_configs():
        d = store.run_dir(cfg)
        if (d / "meta.json").exists():
            continue
        t0 = time.time()
        rows, _, complete = run(cfg, resume_dir=d, deadline=deadline)
        if not complete:
            print(f"[stopped: time budget] in {cfg.name} -- run again to resume", flush=True); return
        store.finalize(cfg, d, rows)
        s = summarize(rows)
        print(f"done {cfg.name}: hid={s['err_hidden']:.4f} cov95(raw)={s['cover95']:.2f} n={s['n_episodes']} "
              f"({time.time()-t0:.0f}s this session)", flush=True)
    print("ALL PHASE-2 RUNS COMPLETE")


def cmd_status():
    cfgs = all_configs()
    from perception.harness.runner import DATASETS as MODS, episode_indices
    n_eps = {}
    done_runs, eps_done, eps_total, secs = 0, 0, 0, []
    for lv, ds, cfg in cfgs:
        if ds not in n_eps:
            mod = MODS[cfg.dataset]; n_eps[ds] = len(episode_indices(cfg, mod.n_episodes(mod.load(cfg.split))))
        d = store.run_dir(cfg); k = store.episodes_done(d)
        eps_done += k; eps_total += n_eps[ds]; done_runs += (d / "meta.json").exists()
        for f in (d / "ep").glob("*.json"):
            r = json.loads(f.read_text())["row"]
            if r: secs.append(r["runtime_s"] * (n_eps[ds] / max(1, n_eps[ds])))
    mean_s = np.mean(secs) if secs else float("nan")
    left_h = (eps_total - eps_done) * (mean_s if secs else 2.0) / 3600 * 0.6   # ~40% of episodes are not applicable/fast
    print(f"runs complete: {done_runs}/{len(cfgs)}   episodes stored: {eps_done}/{eps_total}   "
          f"approx. compute left: {left_h:.1f} h")


def cell_rows(per_cfg, factor_a, factor_b, ds, restrict=None):
    """Per episode, the MEDIAN over all design runs in each (A, B) cell -> four row lists.

    Median (not mean) so that a few diverged episodes (error in the thousands) in one run cannot
    swamp the effect sizes; the Wilcoxon tests are rank-based either way."""
    cells = {}
    for lv, rows in per_cfg[ds]:
        if restrict and not restrict(lv): continue
        key = (lv[factor_a] > 0, lv[factor_b] > 0) if factor_b else (lv[factor_a] > 0,)
        for r in rows:
            cells.setdefault(key, {}).setdefault(r["episode"], []).append(r["err_hidden"])
    to_rows = lambda m: [dict(episode=e, err_hidden=float(np.median(v))) for e, v in m.items()]
    return {k: to_rows(v) for k, v in cells.items()}


def cmd_analyze():
    cfgs = all_configs()
    per_cfg, calib, runtime = {}, {}, {}
    for lv, ds, cfg in cfgs:
        d = store.RESULTS_DIR / store.run_id(cfg)
        if not (d / "meta.json").exists():
            continue
        rows = [json.loads(l) for l in open(d / "rows.jsonl")]
        per_cfg.setdefault(ds, []).append((lv, rows))
        ev = {}
        for f in (d / "ep").glob("*.npz"):
            z = np.load(f); ev[int(f.stem)] = {k: z[k] for k in z.files}
        r = cal.evaluate(ev, "aci", gamma=0.1)
        calib[(ds, cfg.name)] = r
        runtime[(ds, cfg.name)] = np.mean([x["runtime_s"] for x in rows])
    report = {}
    for ds in per_cfg:
        n = len(per_cfg[ds])
        print(f"\n=== {ds}: {n}/32 design runs complete ===")
        if n < 32:
            print("  (analysis is preliminary until all 32 runs are complete)")
        base = [rows for lv, rows in per_cfg[ds] if all(lv[f] < 0 for f in FACTORS)]
        effects = {}
        for f in FACTORS:
            restrict = (lambda lv: lv["F1"] > 0) if f == "F2" else None
            c = cell_rows(per_cfg, f, None, ds, restrict)
            if (True,) in c and (False,) in c:
                effects[f] = analysis.paired(c[(True,)], c[(False,)])
        pv = [effects[f]["p"] for f in effects]
        keep = analysis.holm(pv) if pv else []
        print("  main effects (negative = feature lowers hidden error):")
        for (f, e), k in zip(effects.items(), keep):
            print(f"    {f:4s} {e['rel_change']*100:+6.1f}%  win {e['win_rate']:.0%}  p={e['p']:.2g}  {'SIGNIFICANT' if k else ''}")
        inter = {}
        for a, b in itertools.combinations(FACTORS, 2):
            if "F2" in (a, b) and "F1" in (a, b): continue          # F2 nested in F1
            restrict = (lambda lv: lv["F1"] > 0) if "F2" in (a, b) else None
            c = cell_rows(per_cfg, a, b, ds, restrict)
            if len(c) == 4:
                inter[f"{a}x{b}"] = analysis.interaction(c[(False, False)], c[(True, False)], c[(False, True)], c[(True, True)])
        flagged = {k: v for k, v in inter.items() if v["cls"] != "none"}
        print("  interactions (S+ synergy / R redundant / A- antagonistic):")
        for k, v in sorted(flagged.items(), key=lambda kv: kv[1]["p"]):
            print(f"    {k:8s} {v['cls']:3s} interaction {v['interaction']:+.4f}  p={v['p']:.2g}  cells 00/10/01/11 = "
                  f"{v['mean']['y00']:.3f}/{v['mean']['y10']:.3f}/{v['mean']['y01']:.3f}/{v['mean']['y11']:.3f}")
        if not flagged: print("    none significant")
        med = lambda rows: float(np.median([r["err_hidden"] for r in rows if r["err_hidden"] == r["err_hidden"]]))
        div = lambda rows: int(sum(r["err_hidden"] > 5 for r in rows))
        ranked = sorted(((med(rows), lv, div(rows)) for lv, rows in per_cfg[ds]), key=lambda x: x[0])
        b0 = med(base[0]) if base else float("nan")
        print(f"  baseline (all off) median hid={b0:.4f};  all configurations, best first (median error):")
        for v, lv, nd in ranked:
            name = "".join(f"{f}{'+' if lv[f] > 0 else '-'}" for f in FACTORS)
            cr = [calib[k] for k in calib if k[0] == ds and k[1].endswith(name)][0]
            rt = [runtime[k] for k in runtime if k[0] == ds and k[1].endswith(name)][0]
            print(f"    {name}  hid={v:.4f} ({(v/b0-1)*100:+.1f}%)  diverged={nd}  ACI cov95={cr['coverage']['95%']:.2f} "
                  f"cal.err={cr['cal_error']:.3f}  {rt:.1f}s/ep")
        report[ds] = dict(main_effects=effects, interactions=inter, baseline=b0,
                          ranking=[(float(v), {k: int(x) for k, x in lv.items()}, nd) for v, lv, nd in ranked],
                          calibration={k[1]: v for k, v in calib.items() if k[0] == ds})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(report, open(OUT, "w"), indent=1, default=str)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "run":
        h = float(sys.argv[sys.argv.index("--hours") + 1]) if "--hours" in sys.argv else None
        cmd_run(h)
    elif cmd == "status":
        cmd_status()
    elif cmd == "analyze":
        cmd_analyze()
