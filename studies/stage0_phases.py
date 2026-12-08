"""Stage 0 (reports/Sim pick-place for hidden cloth - plan.md): where is hidden-point error CREATED, by manipulation phase?

Offline, CPU only, from the stored runs used by studies/error_breakdown.py (no tracker re-run).

Phase of frame t, from the gripper/hand step t-1 -> t (height axis = -z, table at z ~ 30):
  lift    a hand is attached at t-1 and t and moves mainly up      (|dz| >= |dxy| and dz up,   speed > MOVE)
  lower   same, mainly down
  carry   attached, mainly sideways (|dxy| > |dz|, speed > MOVE)
  hold    attached but speed <= MOVE (incl. grasp / release frames)
  settle  no hand attached, within SETTLE frames after the last attachment
  rest    no hand attached otherwise
  (VR has two hands: the attached hand with the largest step decides.)

Per phase, over hidden tracked particle-frames:
  share of frames / of hidden events / of summed hidden error;
  mean error, wrong-layer rate (same rule as error_breakdown.py: estimate nearer to a true particle > 3 spacings away
  along the cloth than to its own truth);
  ERROR ADDED: mean of |d_t| - |d_{t-1}| for particles hidden at both t-1 and t (where error is created);
  WRONG-LAYER ONSETS per 100 hidden particle-frames (right layer at t-1, wrong at t).

PREDICTION (written 5 Dec 2026, before the run): error is added mostly while cloth is carried/lifted (lift + carry
together >= 50% of the summed error added); wrong-layer onsets per hidden particle-frame are highest in lower and
settle (put-down creates layers), at least 1.5x the rest-phase rate.

Usage: python -I studies/stage0_phases.py [max_episodes_per_dataset]
Output: studies/results/stage0_phases.json, studies/stage0_phases_log.txt (via tee)
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import phase4_final as F4
import phase4_pilot as P
from perception.harness import store
from perception.data import sim, vr

OUT = os.path.join(ROOT, "studies", "results", "stage0_phases.json")
SETS = {"sim": (sim, "test_big", "B"), "vr_mid": (vr, "test_all", "mid"), "vr_start": (vr, "test_all", "start")}
PHASES = ("lift", "lower", "carry", "hold", "settle", "rest")
WRONG, MOVE, SETTLE = 3.0, 0.15, 5


def hands(mod, d, e, L):
    """(L, H, 3) positions and (L, H) attached flags."""
    if mod is sim:
        return d["grip"][e][:L, None].astype(np.float64), (d["held"][e][:L] >= 0)[:, None]
    return d["gpos"][e][:L].astype(np.float64), d["gflag"][e][:L].astype(bool)


def phases(G, F):
    L = len(F); ph = np.empty(L, dtype=object); ph[0] = "rest"; last = -10 ** 9
    if F[0].any():
        ph[0] = "hold"; last = 0
    for t in range(1, L):
        att = [h for h in range(F.shape[1]) if F[t, h] and F[t - 1, h]]
        if F[t].any():
            last = t
        if not att:
            ph[t] = "hold" if F[t].any() else ("settle" if t - last <= SETTLE else "rest"); continue
        steps = [G[t, h] - G[t - 1, h] for h in att]
        s = max(steps, key=np.linalg.norm)
        up, dxy = -s[2], np.linalg.norm(s[:2])
        if np.linalg.norm(s) <= MOVE:
            ph[t] = "hold"
        elif abs(up) >= dxy:
            ph[t] = "lift" if up > 0 else "lower"
        else:
            ph[t] = "carry"
    return ph


def analyse(ds, cfg, max_eps):
    mod, split, prot = SETS[ds]
    d = mod.load(split)
    run_dir = store.RESULTS_DIR / store.run_id(cfg)
    files = sorted((run_dir / "ep").glob("*.npz"), key=lambda f: int(f.stem))[:max_eps]
    A = {p: dict(frames=0, ev=0, err=0.0, wrong=0, add=[], pairs=0, onset=0) for p in PHASES}
    n = 0
    for f in files:
        e = int(f.stem); ev = np.load(f)
        if "t" not in ev.files or len(ev["t"]) == 0:
            continue
        ep = mod.build(d, e, prot, np.random.default_rng(0))
        if ep is None:
            continue
        T = ep.meta["template"]; nodes = np.asarray(ep.meta["nodes"])
        Dsurf = T.surface_distance(np.arange(len(T.rest)))
        L = int(d["length"][e]); Xall = d["X"][e].astype(np.float64)
        G, F = hands(mod, d, e, L); ph = phases(G, F)
        tt, ii, dd = ev["t"], ev["i"], ev["d"]
        prev = {}                                                    # particle -> (err, wrong) at t-1
        for t in range(int(tt.min()), int(tt.max()) + 1):
            p = ph[t]; A[p]["frames"] += 1
            sel = tt == t
            if not sel.any():
                prev = {}; continue
            i, dv = ii[sel], dd[sel]; Xt = Xall[t]; gi = nodes[i]
            est = Xt[gi] + dv; err = np.linalg.norm(dv, axis=1)
            dist = np.linalg.norm(est[:, None] - Xt[None], axis=-1); k = dist.argmin(1)
            wrong = (Dsurf[gi, k] > WRONG) & (dist[np.arange(len(k)), k] < err)
            a = A[p]; a["ev"] += len(i); a["err"] += float(err.sum()); a["wrong"] += int(wrong.sum())
            cur = {}
            for j, (pi, ej, wj) in enumerate(zip(i.tolist(), err.tolist(), wrong.tolist())):
                if pi in prev:
                    pe, pw = prev[pi]; a["add"].append(ej - pe); a["pairs"] += 1; a["onset"] += int(wj and not pw)
                cur[pi] = (ej, wj)
            prev = cur
        n += 1
    tot_f = sum(a["frames"] for a in A.values()); tot_ev = sum(a["ev"] for a in A.values())
    tot_err = sum(a["err"] for a in A.values()); tot_add = sum(float(np.sum(a["add"])) for a in A.values())
    out = dict(episodes=n, phases={})
    for p, a in A.items():
        add = np.asarray(a["add"])
        out["phases"][p] = dict(
            share_frames=a["frames"] / max(tot_f, 1), share_events=a["ev"] / max(tot_ev, 1),
            share_error=a["err"] / max(tot_err, 1e-12), mean_err=a["err"] / a["ev"] if a["ev"] else float("nan"),
            wrong_rate=a["wrong"] / a["ev"] if a["ev"] else float("nan"),
            err_added_mean=float(add.mean()) if len(add) else float("nan"),
            share_err_added=float(add.sum()) / tot_add if tot_add else float("nan"),
            onsets_per100=100 * a["onset"] / a["pairs"] if a["pairs"] else float("nan"), pairs=a["pairs"])
    return out


def main():
    max_eps = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 9
    res = {}
    for ds in SETS:
        runs = [("tracks + 80% re-ID", [c for d_, t, c in F4.configs() if d_ == ds and t == "tracks + re-ID 80%"][0]),
                ("oracle (labels)", P.oracle(ds))]
        for tag, cfg in runs:
            r = analyse(ds, cfg, max_eps); res.setdefault(ds, {})[tag] = r
            print(f"\n=== {ds} | {tag} | {r['episodes']} episodes ===")
            print(f"  {'phase':7s} {'frames':>7s} {'hidden ev':>9s} {'error':>7s} {'mean err':>8s} {'wrong':>6s} "
                  f"{'err added/fr':>12s} {'share added':>11s} {'WL onsets/100':>13s}")
            for p, v in r["phases"].items():
                print(f"  {p:7s} {v['share_frames']:7.1%} {v['share_events']:9.1%} {v['share_error']:7.1%} {v['mean_err']:8.3f} "
                      f"{v['wrong_rate']:6.1%} {v['err_added_mean']:12.4f} {v['share_err_added']:11.1%} {v['onsets_per100']:13.2f}", flush=True)
            json.dump(res, open(OUT, "w"), indent=1)
    print("STAGE 0 COMPLETE")


if __name__ == "__main__":
    main()
