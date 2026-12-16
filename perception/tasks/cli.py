"""`perception tasks` and `perception monitor` commands.

    perception tasks <run_dir>... [--recording R] [--every 5] [--monitor m.json]   task report -> <run_dir>/tasks.json
    perception monitor calibrate <good_run_dir>... --out monitor.json [--alpha 0.05] [--window 5]
        conformal threshold from runs that SUCCEEDED (FIPER-style; docs/TASK_OUTPUTS.md). Calibrate per setup: pooling
        simulated and real runs broke the false-alarm guarantee (sim runs alarmed at 0.1-0.7).
"""
import json, os
import numpy as np


def _rec_of(run_dir, given=None):
    if given:
        return given
    rep = os.path.join(run_dir, "report.json")
    if os.path.exists(rep):
        return json.load(open(rep, encoding="utf-8"))["info"]["recording"]
    raise SystemExit(f"{run_dir}: no report.json; pass --recording")


def cmd_tasks(a):
    from .report import task_report
    for d in a.runs:
        R = task_report(d, _rec_of(d, a.recording), every=a.every, monitor=a.monitor)
        p = os.path.join(d, "tasks.json"); json.dump(R, open(p, "w", encoding="utf-8"), indent=1, default=float)
        L = R.get("last", {})
        keys = [k for k in ("coverage", "max_layers", "frac_multi_layer", "height_sd_cm") if k in L]
        print(f"{d}: tasks.json written | last frame " + ", ".join(f"{k} {L[k]:.3g}" for k in keys
                                                                     if isinstance(L[k], (int, float))))
    return 0


def cmd_monitor(a):
    from .monitor import UncertaintyMonitor
    m = UncertaintyMonitor(score=a.score, alpha=a.alpha, window=a.window)
    seqs = []
    for d in a.runs:
        e = np.load(os.path.join(d, "estimates.npz"))
        seqs.append(m.sequence(e["positions"].astype(np.float64), e["covariance"].astype(np.float64), e["flags"]))
    import math
    need = math.ceil(1 / a.alpha) - 1                      # smallest n with ceil((n+1)(1-alpha)) <= n
    if len(seqs) < need:
        print(f"WARNING: alpha {a.alpha} needs at least {need} good runs (got {len(seqs)}); the threshold will be "
              f"infinite (never alarms). Add runs or raise --alpha (e.g. {1 / (len(seqs) + 1):.2f}).")
    m.calibrate(seqs); m.save(a.out)
    print(f"monitor threshold {m.threshold:.3f} from {len(seqs)} good runs (alpha {a.alpha}, window {a.window}) -> {a.out}")
    return 0


def add_subparsers(sub):
    p = sub.add_parser("tasks", help="task report (keypoints, layers, coverage, predicates, grasp candidates) of saved runs")
    p.add_argument("runs", nargs="+"); p.add_argument("--recording", default=None)
    p.add_argument("--every", type=int, default=5); p.add_argument("--monitor", default=None)
    p.set_defaults(func=cmd_tasks)
    m = sub.add_parser("monitor", help="calibrate the uncertainty handoff monitor on successful runs")
    ms = m.add_subparsers(dest="monitor_cmd", required=True)
    c = ms.add_parser("calibrate"); c.add_argument("runs", nargs="+"); c.add_argument("--out", required=True)
    c.add_argument("--alpha", type=float, default=0.05); c.add_argument("--window", type=int, default=5)
    c.add_argument("--score", default="hidden_p90_sd", choices=["hidden_p90_sd", "keypoint_sd"])
    c.set_defaults(func=cmd_monitor)
