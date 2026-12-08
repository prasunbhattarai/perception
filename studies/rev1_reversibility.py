"""Reverse-video Step 1 (user's idea, 5 Dec 2026): is a pick-up clip PLAYED BACKWARDS a good stand-in for really
putting the cloth back down the same way?

For each trial (simulator experiments/cloth_sim.py, spacing 1 unit ~ 2 cm):
  start   flat cloth on the table ("flat") or a cloth already folded once ("folded", has buried layers)
  forward grab a random particle (anywhere on the cloth), lift by U(3,7) over 5-8 frames, then for path "lift+move"
          carry sideways U(4,14) over 15-30 frames; stop. Gripper targets g_1..g_T recorded.
  (a) reversed clip   X_rev[k] = X_fwd[T-k]
  (b) real put-down   from the stopped state, the gripper goes back through exactly g_{T-1}..g_0 at the same pace,
                      releases at the original grasp position, cloth settles 10 frames.
Compared frame by frame (k = 0..T) and at the end (b after settling vs the true start state X_fwd[0]).
Hidden = not visible in the REVERSED clip's frame, from 5 camera views: top-down, and tilted 45 deg at 4 azimuths
(scene rotated about the table point under the camera; the robot-arm occlusion is applied in the top view only).

Measures (spacings):
  gap_hidden   mean distance (a) vs (b) over hidden particles, averaged over the reversed frames and the 5 views
  gap_all      same over all particles
  end_gap      mean distance after settling vs the true start;  end_off1 share of particles > 1 spacing off
  new_fold     the put-down leaves a fold that was not there at the start (closest far-pair distance < 1.0)

RULE (written before the run, per start x path):
  reversed clip is a GOOD stand-in   if median gap_hidden < 0.5 spacing
  POOR                               if median gap_hidden > 1.0
  otherwise PARTIAL
PREDICTION: flat + lift-only GOOD (< 0.3); flat + lift+move PARTIAL-POOR (dragged cloth lands differently);
folded starts worse than flat; end_off1 > 30% for lift+move.

Usage: python -I studies/rev1_reversibility.py [n_trials_per_cell]
Output: studies/results/rev1/trial_*.npz (forward clips + views, reusable for training), studies/results/rev1.json
"""
import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments")); sys.path.insert(0, os.path.join(ROOT, "studies"))
import numpy as np
import cloth_sim as C
import stage1_spread as S1

OUT_DIR = os.path.join(ROOT, "studies", "results", "rev1")
OUT = os.path.join(ROOT, "studies", "results", "rev1.json")
CELLS = [("flat", "lift"), ("flat", "lift+move"), ("folded", "lift"), ("folded", "lift+move")]
PIVOT = np.array([0.0, 0.0, C.Z_TABLE])


def view_rots():
    R = [np.eye(3)]
    for az in (0, 90, 180, 270):
        a = np.deg2rad(az); axis = np.array([np.cos(a), np.sin(a), 0.0]); th = np.deg2rad(45)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        R.append(np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K)
    return R


ROTS = view_rots()


def views(X, grip):
    return np.stack([C.visibility((X - PIVOT) @ R.T + PIVOT, grip if i == 0 else None) for i, R in enumerate(ROTS)])


def start_state(kind, rng):
    if kind == "flat":
        sim = C.Sim(C.flat_cloth(rng))
        for _ in range(5):
            sim.step_frame(None)
        return sim
    x0, v0, _ = S1.make_start(rng)
    sim = C.Sim(x0); sim.v = v0; sim.L0 = S1.REST_L0
    return sim


def trial(kind, path, rng):
    sim = start_state(kind, rng)
    k = int(rng.integers(C.N)); sim.held = k; sim.grip = sim.x[k].copy(); g0 = sim.grip.copy()
    lift = rng.uniform(3, 7); targets = [g0 + np.array([0, 0, -lift * s]) for s in C.smooth(int(rng.integers(5, 9)))]
    if path == "lift+move":
        ang = rng.uniform(0, 2 * np.pi); L = rng.uniform(4, 14); top = targets[-1]
        targets += [top + np.array([np.cos(ang) * L * s, np.sin(ang) * L * s, 0]) for s in C.smooth(int(rng.integers(15, 31)))]
    Xf, Gf = [sim.x.copy()], [g0.copy()]
    for g in targets:
        sim.step_frame(g); Xf.append(sim.x.copy()); Gf.append(sim.grip.copy())
    T = len(targets)
    Xb = [sim.x.copy()]                                           # (b) real put-down along the same path, same pace
    for g in [g0] if T == 1 else list(reversed(targets[:-1])) + [g0]:
        sim.step_frame(g); Xb.append(sim.x.copy())
    sim.held = -1
    for _ in range(10):
        sim.step_frame(None)
    Xend = sim.x.copy()
    Xf, Xb = np.array(Xf), np.array(Xb)                          # both (T+1, N, 3); Xb[k] pairs with Xf[T-k]
    Xr = Xf[::-1]
    Vr = np.stack([views(Xr[i], Gf[T - i]) for i in range(T + 1)])           # (T+1, 5, N) hidden from the reversed clip
    d = np.linalg.norm(Xr - Xb, axis=-1)                                      # (T+1, N)
    hid = ~Vr
    gap_h = float((d[:, None] * hid).sum() / max(hid.sum(), 1))
    far = np.argwhere(np.triu(C.HOPS >= 4))
    fold = lambda X: np.linalg.norm(X[far[:, 0]] - X[far[:, 1]], axis=1).min() < 1.0
    e = np.linalg.norm(Xend - Xf[0], axis=1)
    return dict(gap_hidden=gap_h, gap_all=float(d.mean()), end_gap=float(e.mean()), end_off1=float((e > 1).mean()),
                new_fold=bool(fold(Xend) and not fold(Xf[0])), hidden_share=float(hid.mean()), T=T), \
        dict(Xf=Xf.astype(np.float32), Gf=np.array(Gf, np.float32), Xb=Xb.astype(np.float32), Xend=Xend.astype(np.float32),
             Vf=np.stack([views(Xf[i], Gf[i]) for i in range(T + 1)]), k=k)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    os.makedirs(OUT_DIR, exist_ok=True); t0 = time.time(); rows = {f"{a}|{b}": [] for a, b in CELLS}
    for ci, (kind, path) in enumerate(CELLS):
        for i in range(n):
            f = os.path.join(OUT_DIR, f"trial_{kind}_{path.replace('+', '_')}_{i:03d}.npz")
            if os.path.exists(f):
                z = np.load(f, allow_pickle=True); rows[f"{kind}|{path}"].append(z["metrics"].item()); continue
            m, data = trial(kind, path, np.random.default_rng([7, ci, i]))
            np.savez_compressed(f + ".tmp.npz", metrics=np.array(m, dtype=object), **data); os.replace(f + ".tmp.npz", f)
            rows[f"{kind}|{path}"].append(m)
        print(f"{kind} {path}: {n} trials done, {time.time() - t0:.0f} s", flush=True)
    res = {}
    print(f"\n=== Reversed clip vs real put-down ({n} trials per cell; spacings) ===")
    print(f"  {'start':7s} {'path':10s} {'gap hidden med':>14s} {'p90':>6s} {'gap all':>8s} {'end gap':>8s} {'end >1sp':>8s} {'new fold':>8s} {'hidden':>7s}  verdict")
    for key, rs in rows.items():
        g = np.array([r["gap_hidden"] for r in rs])
        v = dict(gap_hidden_median=float(np.median(g)), gap_hidden_p90=float(np.percentile(g, 90)),
                 gap_all_median=float(np.median([r["gap_all"] for r in rs])), end_gap_median=float(np.median([r["end_gap"] for r in rs])),
                 end_off1_mean=float(np.mean([r["end_off1"] for r in rs])), new_fold=float(np.mean([r["new_fold"] for r in rs])),
                 hidden_share=float(np.mean([r["hidden_share"] for r in rs])))
        v["verdict"] = "GOOD" if v["gap_hidden_median"] < 0.5 else "POOR" if v["gap_hidden_median"] > 1.0 else "PARTIAL"
        res[key] = v; a, b = key.split("|")
        print(f"  {a:7s} {b:10s} {v['gap_hidden_median']:14.3f} {v['gap_hidden_p90']:6.2f} {v['gap_all_median']:8.3f} {v['end_gap_median']:8.3f} "
              f"{v['end_off1_mean']:8.1%} {v['new_fold']:8.1%} {v['hidden_share']:7.1%}  {v['verdict']}")
    json.dump(dict(n=n, results=res), open(OUT, "w"), indent=1)
    print("REV1 COMPLETE")


if __name__ == "__main__":
    main()
