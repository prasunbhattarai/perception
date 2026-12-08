"""Stage 1 (reports/Sim pick-place for hidden cloth - plan.md): does the same pick-and-place, started from slightly
different states, send BURIED cloth to clearly different places?

Simulator: experiments/cloth_sim.py (PBD T-shirt-sized square, 15x15, spacing 1 unit, deterministic given the state).
For each of N_START start states (one random pick-place fold already done, so layers exist) one nominal second action is
drawn (pick a visible particle, lift, carry, lower, release, settle). It is repeated K times under each condition:

  tiny      all particles +- 0.01 (numerical-chaos control)
  hidden    hidden particles N(0, 0.5), visible N(0, 0.1)       (about the filter's own uncertainty)
  grasp     grasp particle replaced by a random visible grid neighbour (incl. itself)
  material  bend stiffness x U(0.8,1.2), collision radius U(0.40,0.50), damping U(0.97,0.99)
  action    lift and carry length x U(0.9,1.1), carry direction +- U(0.1) rad
  all       hidden + grasp + material + action
Every repeat (also 'tiny') gets 3 free settle frames after the perturbation, before the action.

Measured at the end of each phase (lift, carry, lower, settle) over particles HIDDEN in the nominal-free sense
(hidden in at least half of the repeats at that moment):
  multi      >= 2 clusters of end positions (single linkage at 1.0 spacing), each holding >= 2 of the K repeats
  midpoint   the mean of the K positions is > 1 spacing from every one of them (a deterministic MSE model's answer
             would be a place no repeat reached)
  spread     RMS distance of the K positions from their mean
  layers     repeats disagree on how many cloth layers lie above the particle (>= 2 values, each in >= 2 repeats)

GO RULE (plan, written before): 'all' condition, end of settle: multi >= 30% of buried particles -> stage 2.
PREDICTION (written 5 Dec 2026, before the run): tiny < 5% multi; hidden 15-35%; all 30-50%; spread grows mostly
during carry; layer disagreement 10-25% under 'all'.

Usage: python -I studies/stage1_spread.py [n_start] [K]      (resumable: one file per start state)
Output: studies/results/stage1_spread/start_XXX.npz, studies/results/stage1_spread.json, log via tee
"""
import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
import cloth_sim as C

OUT_DIR = os.path.join(ROOT, "studies", "results", "stage1_spread")
OUT = os.path.join(ROOT, "studies", "results", "stage1_spread.json")
CONDS = ("tiny", "hidden", "grasp", "material", "action", "all")
PHASE_END = ("lift", "carry", "lower", "settle")
STIFF0 = C.STIFF.copy()
REST_L0 = C.rest_lengths(C.flat_cloth(np.random.default_rng(0)))
NB = np.flatnonzero(np.r_[np.zeros(len(C.STRUCT) + len(C.SHEAR)), np.ones(len(C.BEND))])   # bend edges


def draw_action(sim, rng):
    vis = C.visibility(sim.x)
    border = np.flatnonzero(((C.IJ == 0) | (C.IJ == C.G - 1)).any(1) & vis)
    cand = border if (rng.random() < 0.6 and len(border)) else np.flatnonzero(vis)
    k = int(rng.choice(cand))
    ctr = sim.x.mean(0); dirv = ctr[:2] - sim.x[k, :2]; dirv /= np.linalg.norm(dirv) + 1e-9
    ang = rng.normal(0, 0.5); R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    return dict(k=k, dir=R @ dirv, length=float(rng.uniform(4, 14)), lift=float(rng.uniform(3, 7)),
                n_up=int(rng.integers(5, 9)), n_mv=int(rng.integers(15, 30)), n_dn=int(rng.integers(5, 9)),
                n_settle=int(rng.integers(5, 10)))


def do_action(sim, a, snap=None):
    """Run one pick-place exactly as cloth_sim.run_episode does; snap(phase) is called at the end of each phase."""
    k = a["k"]; sim.held = k; sim.grip = sim.x[k].copy(); start = sim.grip.copy()
    disp = a["dir"] * a["length"]; lift = a["lift"]
    for s in C.smooth(a["n_up"]):
        sim.step_frame(start + np.array([0, 0, -lift * s]))
    snap and snap("lift")
    top = start + np.array([0, 0, -lift])
    for s in C.smooth(a["n_mv"]):
        sim.step_frame(top + np.array([disp[0] * s, disp[1] * s, 0]))
    snap and snap("carry")
    end_top = top + np.array([disp[0], disp[1], 0]); place_z = min(C.Z_TABLE - 0.5, end_top[2] + lift)
    for s in C.smooth(a["n_dn"]):
        sim.step_frame(end_top + np.array([0, 0, (place_z - end_top[2]) * s]))
    snap and snap("lower")
    sim.held = -1
    for _ in range(a["n_settle"]):
        sim.step_frame(None)
    snap and snap("settle")


def make_start(rng):
    while True:
        sim = C.Sim(C.flat_cloth(rng))
        for _ in range(5):
            sim.step_frame(None)
        a1 = draw_action(sim, rng); do_action(sim, a1)
        hid = ~C.visibility(sim.x)
        if hid.sum() >= 10:                                  # layers exist
            return sim.x.copy(), sim.v.copy(), draw_action(sim, rng)


def repeat(x0, v0, a, cond, rng):
    x = x0.copy(); a = dict(a)
    stiff = STIFF0.copy(); coll_r, damp = 0.45, 0.98
    vis = C.visibility(x0)
    if cond == "tiny":
        x += rng.normal(0, 0.01, x.shape)
    if cond in ("hidden", "all"):
        x += np.where(vis[:, None], rng.normal(0, 0.1, x.shape), rng.normal(0, 0.5, x.shape))
    if cond in ("grasp", "all"):
        nb = np.flatnonzero((C.HOPS[a["k"]] <= 1) & vis)
        a["k"] = int(rng.choice(nb)) if len(nb) else a["k"]
    if cond in ("material", "all"):
        stiff[NB] *= rng.uniform(0.8, 1.2); coll_r = rng.uniform(0.40, 0.50); damp = rng.uniform(0.97, 0.99)
    if cond in ("action", "all"):
        a["lift"] *= rng.uniform(0.9, 1.1); a["length"] *= rng.uniform(0.9, 1.1)
        th = rng.uniform(-0.1, 0.1); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); a["dir"] = R @ a["dir"]
    x[:, 2] = np.minimum(x[:, 2], C.Z_TABLE)
    C.STIFF[:] = stiff
    sim = C.Sim(x, coll_r=coll_r, damping=damp); sim.v = v0.copy()
    sim.L0 = REST_L0                                        # true rest lengths (flat grid), not the folded state's
    for _ in range(3):
        sim.step_frame(None)
    out = {}
    do_action(sim, a, snap=lambda p: out.__setitem__(p, (sim.x.copy(), C.visibility(sim.x))))
    C.STIFF[:] = STIFF0
    return out


def layers_above(X):
    """Number of cloth layers above each particle (camera looks along +z: 'above' = smaller z)."""
    dxy = np.linalg.norm(X[:, None, :2] - X[None, :, :2], axis=-1)
    above = (dxy < 0.6) & (X[None, :, 2] < X[:, None, 2] - 0.3) & (C.HOPS >= 3)
    # count distinct layers: cluster the z of covering particles at 0.3 gaps
    n = np.zeros(len(X), int)
    for i in range(len(X)):
        z = np.sort(X[above[i], 2])
        n[i] = 0 if len(z) == 0 else 1 + int((np.diff(z) > 0.3).sum())
    return n


def metrics(P, V):
    """P (K, N, 3) positions, V (K, N) visibility -> per-particle stats for buried particles."""
    K = len(P); buried = (~V).mean(0) >= 0.5
    idx = np.flatnonzero(buried)
    L = np.stack([layers_above(P[r]) for r in range(K)])
    multi, mid, spr, lay = [], [], [], []
    for i in idx:
        Y = P[:, i]; m = Y.mean(0)
        spr.append(np.sqrt(((Y - m) ** 2).sum(1).mean()))
        mid.append(np.linalg.norm(Y - m, axis=1).min() > 1.0)
        lab = fcluster(linkage(Y, "single"), 1.0, "distance")
        multi.append((np.bincount(lab) >= 2).sum() >= 2)
        lay.append((np.bincount(L[:, i]) >= 2).sum() >= 2)
    return dict(n=len(idx), multi=np.array(multi, bool), mid=np.array(mid, bool), spread=np.array(spr), layers=np.array(lay, bool))


def summarise(files):
    agg = {c: {p: dict(n=0, multi=0, mid=0, layers=0, spread=[]) for p in PHASE_END} for c in CONDS}
    for f in files:
        z = np.load(f)
        for c in CONDS:
            for p in PHASE_END:
                m = metrics(z[f"{c}_{p}_X"], z[f"{c}_{p}_V"]); g = agg[c][p]
                g["n"] += m["n"]; g["multi"] += int(m["multi"].sum()); g["mid"] += int(m["mid"].sum())
                g["layers"] += int(m["layers"].sum()); g["spread"] += m["spread"].tolist()
    res = {}
    for c in CONDS:
        res[c] = {p: dict(buried=g["n"], multi=g["multi"] / max(g["n"], 1), midpoint=g["mid"] / max(g["n"], 1),
                          layers=g["layers"] / max(g["n"], 1), spread_median=float(np.median(g["spread"])) if g["spread"] else float("nan"),
                          spread_mean=float(np.mean(g["spread"])) if g["spread"] else float("nan"))
                  for p, g in agg[c].items()}
    return res


def main():
    n_start = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    for s in range(n_start):
        f = os.path.join(OUT_DIR, f"start_{s:03d}.npz")
        if os.path.exists(f):
            continue
        rng = np.random.default_rng(1000 + s)
        x0, v0, a = make_start(rng)
        data = {}
        for c in CONDS:
            reps = [repeat(x0, v0, a, c, np.random.default_rng([1000 + s, CONDS.index(c), r])) for r in range(K)]
            for p in PHASE_END:
                data[f"{c}_{p}_X"] = np.stack([r[p][0] for r in reps]).astype(np.float32)
                data[f"{c}_{p}_V"] = np.stack([r[p][1] for r in reps])
        np.savez_compressed(f + ".tmp.npz", x0=x0, **data); os.replace(f + ".tmp.npz", f)
        print(f"start {s + 1}/{n_start} done, {time.time() - t0:.0f} s elapsed", flush=True)
    files = sorted(os.path.join(OUT_DIR, f) for f in os.listdir(OUT_DIR) if f.startswith("start_") and f.endswith(".npz") and ".tmp" not in f)
    res = summarise(files[:n_start])
    json.dump(dict(starts=len(files[:n_start]), K=K, results=res), open(OUT, "w"), indent=1)
    print(f"\n=== Stage 1: {len(files[:n_start])} start states x {K} repeats ===")
    print(f"  {'condition':9s} {'phase end':9s} {'buried':>7s} {'multi':>6s} {'midpoint':>8s} {'layers':>6s} {'spread med':>10s}")
    for c in CONDS:
        for p in PHASE_END:
            v = res[c][p]
            print(f"  {c:9s} {p:9s} {v['buried']:7d} {v['multi']:6.1%} {v['midpoint']:8.1%} {v['layers']:6.1%} {v['spread_median']:10.3f}")
    g = res["all"]["settle"]["multi"]
    print(f"\nGO RULE ('all', end of settle, multi >= 30%): {g:.1%} -> {'GO' if g >= 0.30 else 'NO GO'}")
    print("STAGE 1 COMPLETE")


if __name__ == "__main__":
    main()
