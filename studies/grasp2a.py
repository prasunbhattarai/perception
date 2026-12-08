"""2a (reports/Sim pick-place for hidden cloth - plan.md, game plan after stage 1): does the tracker hold the RIGHT
cloth point in the hand, and do its 48 members already disagree about it?

Today's backbone (hybrid) has no explicit grasp assignment: the learned model gets hand positions + grasp flags and
decides which cloth follows. So the de-facto grasped point of a member = its tracked particle nearest the hand.

Per hand-held frame (dev set, analysis ensemble via the read-only inspect hook):
  true grasp g*   tracked particle whose TRUE position is nearest the hand at grasp onset (or at the first frame
                  of the run if the hand is already closed), kept until release
  member right    member's particle nearest the hand is within 1 spacing of g* along the cloth (geodesic)
  covered         >= 10% of members right;  majority wrong  < 50% right;  all wrong  0% right
  distinct        number of different particles the 48 members hold (nearest the hand)
Per grasp event (onset..release): covered if covered on >= 50% of its held frames; majority-wrong likewise.
Error link: hidden error and wrong-layer rate (studies/step4_layers.py rule) on held frames, majority-right vs
majority-wrong, and in the 10 frames after release.

DECISION RULE (written 5 Dec 2026, before the run):
  STOP  if >= 50% of grasp events are covered (members already include the true grasp: more grasp variety adds little)
  GO to 2b if median distinct <= 2 AND majority-wrong in >= 25% of events AND hidden error on majority-wrong frames
           >= 1.2x majority-right frames
  otherwise: report, no 2b.
PREDICTION: members mostly agree (median distinct 1-3); majority-wrong 15-30% of events (VR hands are palms, the
nearest-particle truth is itself fuzzy); error link weak (< 1.2x), because the Step 4 oracle held-particle input gave
no gain (0.675 vs 0.672).

Usage: python -I studies/grasp2a.py [episodes]       Output: studies/results/grasp2a.json, log via tee
"""
import dataclasses, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
from perception.data import vr
from perception.harness.runner import run
import step4_layers as S4

OUT = os.path.join(ROOT, "studies", "results", "grasp2a.json")
WRONG = 3.0
F = []          # per held frame rows
E = []          # per hidden particle-frame after release: (err, wrong)


def main(n):
    d = vr.load("dev"); orig = vr.build; res = {}

    def build(dd, e, protocol, rng):
        ep = orig(dd, e, protocol, rng)
        if ep is None:
            return None
        nodes = np.asarray(ep.meta["nodes"]); Xf = dd["X"][e].astype(np.float64); Ds = dd["geo"][e].astype(np.float64)
        st = dict(gstar={}, ev={}, since_release=10 ** 9)

        def hidden_stats(t, ens):
            hid = np.flatnonzero(~ep.V[t])
            if not len(hid):
                return np.nan, np.nan
            gi = nodes[hid]; m = ens[:, hid].mean(0); own = np.linalg.norm(m - Xf[t][gi], axis=1)
            dm = np.linalg.norm(m[:, None] - Xf[t][None], axis=-1); k = dm.argmin(1)
            wrong = (Ds[gi, k] > WRONG) & (dm.min(1) < own)
            return float(own.mean()), float(wrong.mean())

        def inspect(t, ens):
            g, gf = np.asarray(ep.g[t]), np.asarray(ep.gf[t]).astype(bool)
            held_any = False
            for h in range(len(gf)):
                if not gf[h]:
                    if h in st["gstar"]:
                        st["gstar"].pop(h); st["since_release"] = 0
                    continue
                held_any = True
                if h not in st["gstar"]:
                    q = int(np.linalg.norm(Xf[t][nodes] - g[h], axis=1).argmin())
                    st["gstar"][h] = q; st["ev"][h] = f"{ep.name}:{t}:{h}"
                q = st["gstar"][h]
                mq = np.linalg.norm(ens - g[h][None, None], axis=-1).argmin(1)          # (Ne,) member's held particle
                right = Ds[nodes[mq], nodes[q]] <= 1.0
                err, wl = hidden_stats(t, ens)
                F.append(dict(ev=st["ev"][h], frac_right=float(right.mean()), distinct=int(len(np.unique(mq))),
                              onset_dist=float(np.linalg.norm(Xf[t][nodes[q]] - g[h])), err=err, wl=wl))
            if not held_any:
                st["since_release"] += 1
                if st["since_release"] <= 10:
                    err, wl = hidden_stats(t, ens)
                    if np.isfinite(err):
                        E.append((st["last_major_wrong"], err, wl)) if "last_major_wrong" in st else None
            else:
                fr = [r for r in F[-len(gf):] if r["ev"].startswith(ep.name)]
                if fr:
                    st["last_major_wrong"] = min(r["frac_right"] for r in fr) < 0.5
        ep.meta["inspect"] = inspect
        return ep

    vr.build = build
    for (ds, tag), cfg in S4.configs().items():
        if tag != "TAPNext++ + sceptical":
            continue
        F.clear(); E.clear()
        cfg = dataclasses.replace(cfg, name=f"g2a_{ds}", episodes=list(range(n)))
        rows, _ = run(cfg, data=d)
        fr = np.array([r["frac_right"] for r in F]); dist = np.array([r["distinct"] for r in F])
        err = np.array([r["err"] for r in F]); wl = np.array([r["wl"] for r in F]); ok = np.isfinite(err)
        evs = {}
        for r in F:
            evs.setdefault(r["ev"], []).append(r["frac_right"])
        cov_ev = np.mean([np.mean(np.array(v) >= 0.1) >= 0.5 for v in evs.values()])
        mw_ev = np.mean([np.mean(np.array(v) < 0.5) >= 0.5 for v in evs.values()])
        mw = fr < 0.5
        Ea = np.array([(a, b, c) for a, b, c in E], float) if E else np.zeros((0, 3))
        r = dict(episodes=len(rows), median_hidden_err=float(np.median([x["err_hidden"] for x in rows])),
                 held_frames=int(len(F)), grasp_events=len(evs),
                 median_distinct=float(np.median(dist)), mean_frac_right=float(fr.mean()),
                 frames_covered=float(np.mean(fr >= 0.1)), frames_majority_wrong=float(mw.mean()), frames_all_wrong=float(np.mean(fr == 0)),
                 events_covered=float(cov_ev), events_majority_wrong=float(mw_ev),
                 onset_dist_median=float(np.median([x["onset_dist"] for x in F])),
                 err_held_majority_right=float(err[ok & ~mw].mean()), err_held_majority_wrong=float(err[ok & mw].mean()) if (ok & mw).any() else float("nan"),
                 wl_held_majority_right=float(wl[ok & ~mw].mean()), wl_held_majority_wrong=float(wl[ok & mw].mean()) if (ok & mw).any() else float("nan"),
                 err_after_release_right=float(Ea[Ea[:, 0] == 0, 1].mean()) if (Ea[:, 0] == 0).any() else float("nan"),
                 err_after_release_wrong=float(Ea[Ea[:, 0] == 1, 1].mean()) if (Ea[:, 0] == 1).any() else float("nan"))
        ratio = r["err_held_majority_wrong"] / r["err_held_majority_right"]
        verdict = ("STOP (members already cover the true grasp)" if r["events_covered"] >= 0.5 else
                   "GO to 2b" if (r["median_distinct"] <= 2 and r["events_majority_wrong"] >= 0.25 and ratio >= 1.2) else "no 2b")
        r["error_ratio"] = ratio; r["verdict"] = verdict
        res[ds] = r
        print(f"\n=== {ds} | {tag} | {r['episodes']} episodes, {r['grasp_events']} grasp events, {r['held_frames']} held hand-frames ===")
        for k, v in r.items():
            if k not in ("episodes",):
                print(f"  {k:28s} {v if isinstance(v, str) else round(v, 4)}")
        json.dump(res, open(OUT, "w"), indent=1)
    vr.build = orig
    print("2a COMPLETE")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 70)
