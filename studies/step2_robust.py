"""Step 2e: make the filter sceptical of real-tracker observations (perception/filters/observe.py Replay options).
TAPNext++ output (the best tracker), dev set, both protocols, reference noise; paired against
  (a) the same tracker taken at face value (studies/step2_replay.py), and
  (b) the simulated tracker (Step 0 reference).

Variants (one change at a time, cumulative):
  G   gate: reject observations farther than 3 sd (ensemble spread + observation noise) from the ensemble mean
      (clipped to 0.5-3 spacings)
  GR  G + observation noise 0.2 instead of 0.1 (TAPNext++'s error while tracking well is ~0.18)
  GRF GR + wrong-layer check: reject observations more than 0.5 spacings in front of the ensemble mean

Prediction (written 2 Dec 2026, before the full run; 4-episode smoke test: gate rescues one 1.66 episode):
  pattern, VR-mid: face value +20% vs simulated -> G about +12%, GR about +10%, GRF +8 to +10%; VR start similar
  share of the loss recovered. cov95: 0.885 -> GR/GRF about 0.92-0.94.
Target: TAPNext++ pattern penalty vs the simulated tracker under +10% on VR-mid with cov95 >= 0.93 (both protocols
reported). The best variant is then run on plain cloth too.

Usage: python -I studies/step2_robust.py run [texture] | table
"""
import dataclasses, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import step2_replay as R
import phase4_pilot as P
from perception.harness.runner import run
from perception.harness import store

OUT = os.path.join(ROOT, "studies", "results", "step2_robust.json")
TRACKER = "tapnextpp"
VARIANTS = [("G", dict(gate_k=3.0), None),
            ("GR", dict(gate_k=3.0), 0.2),
            ("GRF", dict(gate_k=3.0, front=0.5), 0.2)]


def configs(texture, variants=VARIANTS):
    out = []
    for ds, ref, face in R.configs(TRACKER, texture):
        for tag, kw, ro in variants:
            c = dataclasses.replace(face, name=f"s2rob_{tag}_{texture}_{ds}", obs_params={**face.obs_params, **kw},
                                    **({"r_obs": ro} if ro else {}))
            out.append((ds, tag, ref, face, c))
    return out


def cmd_run(textures):
    for tx in textures:
        for ds, tag, ref, face, cfg in configs(tx):
            d = store.run_dir(cfg)
            if (d / "meta.json").exists():
                continue
            t0 = time.time()
            rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
            print(f"done {tag:4s} {tx} {ds} median hid={np.median([r['err_hidden'] for r in rows]):.4f} n={len(rows)} ({time.time() - t0:.0f}s)", flush=True)


def cmd_table():
    from scipy.stats import wilcoxon
    res = {}
    for tx in ("pattern", "plain"):
        for ds, tag, ref, face, cfg in configs(tx):
            a_, s_, f_ = P.load(cfg), P.load(ref), P.load(face)
            if a_ is None:
                continue
            pa = {r["episode"]: r for r in a_[0]}; ps = {r["episode"]: r["err_hidden"] for r in s_[0]}
            pf = {r["episode"]: r["err_hidden"] for r in f_[0]}
            k = sorted(set(pa) & set(ps) & set(pf))
            a = np.array([pa[e]["err_hidden"] for e in k]); s = np.array([ps[e] for e in k]); f = np.array([pf[e] for e in k])
            r = dict(n=len(k), median=float(np.median(a)), sim=float(np.median(s)), face=float(np.median(f)),
                     vs_sim=float(np.median(a) / np.median(s) - 1), vs_face=float(np.median(a) / np.median(f) - 1),
                     better_than_face_on=float(np.mean(a < f)), p_vs_face=float(wilcoxon(a, f).pvalue),
                     cov95=a_[1]["coverage"]["95%"], face_cov95=f_[1]["coverage"]["95%"], blowups=int((a > 5).sum()),
                     rejected=float(np.mean([pa[e]["replay_rejected"] for e in k])),
                     rejected_were_bad=float(np.mean([pa[e]["replay_rejected_were_bad"] for e in k])),
                     bad_kept=float(np.mean([pa[e]["replay_bad_kept"] for e in k])))
            res.setdefault(tx, {}).setdefault(ds, {})[tag] = r
            print(f"{tx:7s} {ds:8s} {tag:4s} n={r['n']} {r['median']:.4f}  vs simulated {r['vs_sim'] * 100:+.1f}% (face value was "
                  f"{(r['face'] / r['sim'] - 1) * 100:+.1f}%)  vs face value {r['vs_face'] * 100:+.1f}% better on {r['better_than_face_on']:.0%} "
                  f"p={r['p_vs_face']:.2g}  cov95 {r['cov95']:.3f} (face {r['face_cov95']:.3f})  rejected {r['rejected']:.2f} "
                  f"(bad {r['rejected_were_bad']:.2f})  bad kept {r['bad_kept']:.3f}  blow-ups {r['blowups']}")
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        cmd_run(sys.argv[2:] or ["pattern"])
    else:
        cmd_table()
