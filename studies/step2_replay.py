"""Step 2d (NEXT_STEPS_PLAN.md): the filter with REAL tracker output instead of the simulated tracker.

Reference (simulated tracker, re-ID 80%): the Step 0 reference runs of the more-data model on the dev set at the
reference noise (VR-mid: q and growth x0.5; VR start: current), studies/step0_reference.py.
Candidates: the same configuration with obs_model "replay" (perception/filters/observe.py Replay), fed by the
recorded output of each tracker on each texture (studies/step2_trackers.py run + obs). Paired on the same episodes.

Prediction (written 2 Dec 2026, before any full run; one-episode check: TAPNext++ pattern 0.593 vs simulated 0.568):
  - TAPNext++ pattern: hidden error +3% to +10% vs the simulated tracker; plain: +5% to +15%.
  - CoTracker3 online: worse than TAPNext++ by a few percent more.
  - cov95 drops below 0.93 with real trackers (their 'visible' claims for covered points are not in the noise model).
Decision use (plan step 2 gate is on the measured re-ID, studies/step2_trackers.py): this run gives the ACCURACY cost
of a real tracker. If the best real tracker costs <= 5% the simulated tracker is an acceptable stand-in for Step 1;
otherwise Step 1b trains with the measured error pattern.

Usage: python -I studies/step2_replay.py run <tracker> [texture ...] | table
"""
import dataclasses, glob, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import step0_reference as S0
import phase4_pilot as P
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "step2_replay.json")
REF_MODEL = "more data (672 garments, no dev)"
REF_NOISE = {"vr_mid": "noise x0.5", "vr_start": "noise current"}
STEP2 = os.path.join(ROOT, "studies", "results", "step2")
TRACKERS = ("tapnextpp", "cotracker3_online", "trackon2")
TEXTURES = ("pattern", "plain")


def ref_configs():
    return {ds: c for ds, m, n, c in S0.configs() if m == REF_MODEL and n == REF_NOISE[ds]}


def dev_index():
    names = [str(x) for x in np.load(os.path.join(ROOT, "experiments", "vr", "dev.npz"))["names"]]
    return {n: i for i, n in enumerate(names)}


def configs(tracker, texture):
    """Replay configs restricted to the dev episodes for which this tracker has replay files on both protocols."""
    idx = dev_index(); out = []
    for ds, ref in ref_configs().items():
        prot = "mid" if ds == "vr_mid" else "start"
        have = {os.path.basename(f).split("__")[1] for f in glob.glob(os.path.join(STEP2, f"{tracker}__*__{texture}__{prot}_obs.npz"))}
        eps = sorted(idx[g] for g in have if g in idx)     # other splits (e.g. test_all, 7 Dec) also have replay files now
        out.append((ds, ref, dataclasses.replace(ref, name=f"s2rep_{tracker}_{texture}_{ds}", episodes=eps, obs_model="replay",
                                                 obs_params=dict(tracker=tracker, texture=texture))))
    return out


def cmd_run(tracker, textures):
    for tx in textures:
        for ds, ref, cfg in configs(tracker, tx):
            if not cfg.episodes:
                print(f"{tracker} {tx} {ds}: no replay files yet"); continue
            d = store.run_dir(cfg)
            if (d / "meta.json").exists():
                continue
            t0 = time.time()
            rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
            print(f"done {tracker} {tx} {ds} median hid={np.median([r['err_hidden'] for r in rows]):.4f} n={len(rows)} "
                  f"({time.time() - t0:.0f}s)", flush=True)


def cmd_table():
    from scipy.stats import wilcoxon
    res = {}
    for trk in TRACKERS:
        for tx in TEXTURES:
            for ds, ref, cfg in configs(trk, tx):
                a_, b_ = P.load(cfg), P.load(ref)
                if a_ is None or b_ is None:
                    continue
                pa = {r["episode"]: r for r in a_[0]}; pb = {r["episode"]: r["err_hidden"] for r in b_[0]}
                k = sorted(set(pa) & set(pb)); a = np.array([pa[e]["err_hidden"] for e in k]); b = np.array([pb[e] for e in k])
                r = dict(n=len(k), median=float(np.median(a)), ref_median=float(np.median(b)), change=float(np.median(a) / np.median(b) - 1),
                         mean_change=float(a.mean() / b.mean() - 1), worse_on=float(np.mean(a > b)), p=float(wilcoxon(a, b).pvalue) if len(k) > 5 else float("nan"),
                         cov95=a_[1]["coverage"]["95%"], ref_cov95=b_[1]["coverage"]["95%"],
                         err_vis=float(np.median([pa[e]["err_vis"] for e in k])),
                         obs_share=float(np.mean([pa[e]["replay_obs_share"] for e in k])),
                         obs_good=float(np.mean([pa[e]["replay_obs_good"] for e in k])),
                         obs_on_hidden=float(np.mean([pa[e]["replay_obs_on_hidden"] for e in k])), blowups=int((a > 5).sum()))
                res.setdefault(trk, {}).setdefault(tx, {})[ds] = r
                print(f"{trk:18s} {tx:7s} {ds:8s} n={r['n']:2d} real {r['median']:.4f} vs simulated {r['ref_median']:.4f} "
                      f"({r['change'] * 100:+.1f}%, mean {r['mean_change'] * 100:+.1f}%, worse on {r['worse_on']:.0%}, p={r['p']:.2g})  "
                      f"cov95 {r['cov95']:.3f} (sim {r['ref_cov95']:.3f})  obs/particle {r['obs_share']:.2f}  good {r['obs_good']:.2f}  "
                      f"on-hidden {r['obs_on_hidden']:.2f}  blow-ups {r['blowups']}")
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        cmd_run(sys.argv[2], sys.argv[3:] or list(TEXTURES))
    else:
        cmd_table()
