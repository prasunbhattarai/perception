"""Crumpled garment -> lifted fully into the air -> the clip played in reverse (the user's idea as they meant it,
6 Dec; see reports/Pick-up and reverse - the idea and how to build it.md section 5.1).

Episode:
  1. (recorded, user 6 Dec) the T-shirt settles flat, then is crumpled by 2-3 random drops: grab a random point, lift it
     part-way, swirl it sideways while lowering fast, let go from a few cm; settle -> a messy pile on the table.
  2. (recorded) short rest, then one hand grabs a point on top of the pile and lifts until the ENTIRE garment hangs
     free of the table (lowest point >= CLEAR cm), plus a little extra, with an optional sideways drift; hold while it
     swings.
  3. the recorded pick-up played backwards = the put-down (video-reverse concept).
Saved per episode (raw VR-Folding format so the same converters apply): verts = crumple + lift + reversed lift, plus n_crumple, i_lift, n_fwd (frames
in the forward part) and 'up_only' bookkeeping, so forward-only or physics put-down variants can be added later.

Uses the same Newton VBD + self-contact simulator as studies/garment_sim.py (real VR-Folding T-shirt meshes).
Usage: python -I studies/crumple_sim.py smoke | make <n> [seed] | look [seed]
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warp as wp
wp.config.quiet = True
import garment_sim as GS

ROOT = GS.ROOT
CRAW = os.path.join(ROOT, "data_dl", "vrfolding", "sim_crumple")
FPS, REC = GS.FPS, GS.REC
CLEAR = 2.0                      # cm: "fully in the air" = every vertex at least this high
SOLVER = (20, 10)                # substeps, solver passes. The garment_sim setting (10, 5) stretched a 1.5 cm pinch into a
                                 # 1 m strand on a full lift (max edge strain 25x) and tore the cloth while crumpling (11-38x);
                                 # (20, 10) + stiffer fabric + 3 cm grab -> max 1.5x on a full lift (6 Dec tests)
PILE_ZONE = 25.0                 # cm: cloth below this height counts as 'the pile' for above_pile
TOP_GRAB = True                  # lift grab = highest point of the pile (within 1 cm)
GEO_GRAB = True                  # pinch one layer (geodesic patch); False = everything within GRAB_R in space
GRAB_R = 3.0                     # cm: a hand gathers cloth, not a single point


# self-contact for piles (6 Dec sweep on a real hanging T-shirt dropped into a pile and lifted): default buffers 16/20 +
# margin 0.3 -> max edge stretch 17x; buffers 64 + margin 0.6 / gap 0.2 -> 2.9x (p99 1.09). Thicker (1.0/0.4) -> 32x.
GS.CONTACT.update(particle_vertex_contact_buffer_size=64, particle_edge_contact_buffer_size=64,
                  particle_self_contact_margin=0.6, particle_self_contact_gap=0.2,
                  particle_rest_shape_contact_exclusion_radius=0.5)   # 0.1 (tried 6 Dec) made the flat front/back panels
                  # (closer than the 0.6 cm contact margin) start in contact and lock: 12/16 episodes tore at frame 0
HAND_MAX = 110.0                 # cm: highest hand position. The virtual camera sits ~96-134 cm above the table and real
                                 # flattening garments reach 106 cm (median max) / 115 cm; above that the camera breaks


def solver(sub_it):
    GS.SUB, GS.ITERS = sub_it    # read by GarmentSim.frame (SUB) and _build (ITERS; grab/release rebuild)


class Recorder:
    """Steps the sim and records every frame (positions + which vertices the hands hold)."""

    def __init__(self, sim):
        self.sim, self.frames, self.grip = sim, [], []

    def step(self, tg=None, g=(-1, -1)):
        q = self.sim.frame(tg); self.frames.append(q); self.grip.append(g); return q

    def patch(self, q, v):
        """Cloth the hand pinches at vertex v: within GRAB_R along the cloth (one layer) - see GarmentSim.geo_patch."""
        return self.sim.geo_patch(v, GRAB_R) if GEO_GRAB else np.flatnonzero(np.linalg.norm(q - q[v], axis=1) < GRAB_R)

    def above_pile(self, P, held, margin=2.5, r=6.0, still=5.0):
        """Raise target positions P (held vertices) so the hand stays >= margin cm above any OTHER cloth under it.
        Held vertices are moved kinematically and ignore contact: driving them into a pile threads layers through each
        other and locks them (6 Dec diagnostic: second drop onto a pile -> edge stretch 55x)."""
        q = self.sim.positions(); sp = np.linalg.norm(self.sim.velocities(), axis=1)
        m = np.ones(len(q), bool); m[held] = False
        m &= (q[:, 2] < PILE_ZONE) & (sp < still)  # the pile = cloth lying STILL; the cloth hanging below the hand moves
        o = q[m]                                   # with it (6 Dec review: counting it stopped the hand at ~28 cm)
        c = P.mean(0); near = np.linalg.norm(o[:, :2] - c[:2], axis=1) < r
        floor = (o[near, 2].max() if near.any() else 0.0) + margin
        lift = max(0.0, floor - P[:, 2].min())
        return P + [0, 0, lift]


def scrunch(r, rng):
    """Two hands grab points 25-60 cm apart, lift a little, bring them together and let go: stacks layers."""
    sim = r.sim; q = sim.positions()
    a = int(rng.integers(sim.nv)); d = np.linalg.norm(q[:, :2] - q[a, :2], axis=1); c = np.flatnonzero((d > 25) & (d < 60))
    if not len(c):
        return
    b = int(rng.choice(c)); pa = r.patch(q, a); pb = np.setdiff1d(r.patch(q, b), pa)
    sim.grab(np.r_[pa, pb]); P0 = q[np.r_[pa, pb]].copy()
    mid = (q[a] + q[b]) / 2; tgt = np.where(np.arange(len(P0))[:, None] < len(pa), mid - q[a], mid - q[b])
    H = rng.uniform(8, 20); n = int(rng.uniform(0.8, 1.2) * FPS); f_end = rng.uniform(0.7, 1.0)
    for k in range(n):
        f = (k + 1) / n
        r.step(r.above_pile(P0 + tgt * f * f_end + [0, 0, H * np.sin(np.pi * f) + 2 * f], np.r_[pa, pb]), (a, b))
    sim.release()
    for _ in range(int(0.6 * FPS)):
        r.step()


def drop(r, rng):
    """One hand lifts a random point part-way, swirls sideways while lowering fast, lets go a few cm up."""
    sim = r.sim; q = sim.positions()
    g = int(rng.integers(sim.nv)); patch = r.patch(q, g); sim.grab(patch); p0 = q[patch].copy()
    H = rng.uniform(25, 45); n_up = int(rng.uniform(0.6, 0.9) * FPS)
    for k in range(n_up):
        r.step(p0 + [0, 0, H * (k + 1) / n_up], (g, -1))
    ang = rng.uniform(0, 2 * np.pi); R = rng.uniform(8, 20); n_sw = int(rng.uniform(0.6, 1.0) * FPS)
    turn, h_end = rng.uniform(1.5, 3.0), rng.uniform(2, 6)
    for k in range(n_sw):                         # swirl while dropping to a few cm
        a = ang + (k + 1) / n_sw * turn
        off = np.array([R * np.cos(a) - R * np.cos(ang), R * np.sin(a) - R * np.sin(ang), 0.0])
        r.step(r.above_pile(p0 + off + [0, 0, H + (h_end - H) * (k + 1) / n_sw], patch), (g, -1))
    sim.release()
    for _ in range(int(0.8 * FPS)):
        r.step()


def crumple(r, rng):
    """3-5 random moves (drops with a swirl; scrunches) -> a messy pile. RECORDED (user, 6 Dec)."""
    for _ in range(int(rng.integers(3, 6))):
        (scrunch if rng.random() < 0.4 else drop)(r, rng)
    for _ in range(int(1.0 * FPS)):               # settle
        r.step()


def lift_and_reverse(r, rng, q_flat, F, n_crumple, extra_out):
    """From a pile: rest, one hand grabs the top of the pile, lifts until the ENTIRE garment hangs free (+3-15 cm),
    holds while it swings; then the lift+hold is appended in reverse. Returns the raw-format episode dict."""
    sim = r.sim
    for _ in range(int(rng.uniform(0.3, 0.7) * FPS)):
        r.step()
    q = r.frames[-1]; n_lift0 = len(r.frames)
    if TOP_GRAB:                                  # grab the very top of the pile: nothing lies on it to hook up
        top = np.flatnonzero(q[:, 2] >= q[:, 2].max() - 1.0)
    else:
        top = np.flatnonzero(q[:, 2] >= np.percentile(q[:, 2], 70))      # somewhere on the top 30% of the pile
    g = int(rng.choice(top)); patch = r.patch(q, g)
    sim.grab(patch); p0 = q[patch].copy(); gg = (g, -1)
    speed = rng.uniform(35, 70) / FPS                                    # cm per frame
    drift = np.r_[rng.uniform(-1, 1, 2), 0.0]; drift *= rng.uniform(0, 20) / max(np.linalg.norm(drift), 1e-6) / (1.5 * FPS)
    extra = rng.uniform(3, 15); h, clear_at, k = 0.0, None, 0
    while True:                                   # lift until fully off the table, then a bit more (hand <= HAND_MAX)
        k += 1; h += speed
        q = r.step(p0 + [0, 0, h] + drift * min(k, 1.5 * FPS), gg)
        if clear_at is None and q[:, 2].min() >= CLEAR:
            clear_at = h
        if (clear_at is not None and h >= clear_at + extra) or p0[:, 2].mean() + h >= HAND_MAX:
            break
    for _ in range(int(rng.uniform(0.8, 1.5) * FPS)):                    # hold; it swings
        r.step(p0 + [0, 0, h] + drift * min(k, 1.5 * FPS), gg)
    X = np.array(r.frames)[::REC]; G = np.array(r.grip, dtype=np.int32)[::REC]
    i_lift = -(-n_lift0 // REC)                                          # first recorded frame of the lift
    E = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    L0 = np.maximum(np.linalg.norm(q_flat[E[:, 0]] - q_flat[E[:, 1]], axis=1), 1e-6)
    strain = np.linalg.norm(X[:, E[:, 0]] - X[:, E[:, 1]], axis=2) / L0                    # vs the flat shirt
    up = X[i_lift - 1:]; Xa = np.concatenate([X, up[::-1][1:]]); Ga = np.concatenate([G, G[i_lift - 1:][::-1][1:]])   # back to the still pile
    return dict(verts=GS.to_unity(Xa).astype(np.float32), faces=F, grip=Ga, frame_ids=np.arange(len(Xa)) * REC,
                scale=np.float64(1.0), n_crumple=np.int32(-(-n_crumple // REC)), i_lift=np.int32(i_lift), n_fwd=np.int32(len(X)),
                lift_cm=np.float32(h), lowest_cm_at_top=np.float32(X[-1][:, 2].min()), fully_lifted=np.bool_(clear_at is not None),
                strain_p99=np.float32(np.percentile(strain, 99)), strain_max=np.float32(strain.max()), **extra_out)


def make_episode(name, rng):
    """(Sim crumple; tears on piles in this solver as of 6 Dec, kept for reference.) flat -> crumpling -> lift -> reverse."""
    V, F = GS.load_rest(name)
    solver(SOLVER)
    sim = GS.GarmentSim(V, F, stiff=float(rng.uniform(10, 25)), bend=float(rng.uniform(0.5, 2)), friction=float(rng.uniform(0.15, 0.4)))
    r = Recorder(sim)
    for _ in range(FPS // 2):
        r.step()
    q_flat = r.frames[-1]
    crumple(r, rng)
    return lift_and_reverse(r, rng, q_flat, F, len(r.frames), {})


FLAT = os.path.join(ROOT, "data_dl", "vrflattening", "videos")


def make_episode_real(fn, rng):
    """Start from a REAL VR-Folding flattening clip: frame 0 = the T-shirt hanging in the air from one hand (the
    recordings start there; they contain no crumpled pile). Rest shape = the clip's last frame (flat on the table).
    Recorded: hang briefly -> the hand lowers it onto the table with a sideways drift and lets go -> it falls into a
    pile (the crumpling) -> lift_and_reverse."""
    d = np.load(fn); Vr = d["verts"][-1].astype(np.float64); V0 = d["verts"][0].astype(np.float64); F = d["faces"].astype(np.int32)
    g0 = [int(x) for x in d["grip"][0] if x >= 0]
    solver(SOLVER)
    sim = GS.GarmentSim(Vr, F, stiff=float(rng.uniform(10, 25)), bend=float(rng.uniform(0.5, 2)), friction=float(rng.uniform(0.15, 0.4)))
    to_sim = lambda V: np.stack([V[:, 0], V[:, 2], V[:, 1]], -1) * GS.CM
    Pr = to_sim(Vr); off = np.r_[Pr[:, :2].mean(0), Pr[:, 2].min() - 0.6]
    P0 = to_sim(V0) - off                                                # same table height and centring as the rest shape
    sim.set_positions(P0)
    q_flat = Pr - off             # flat reference for the stretch check
    r = Recorder(sim)
    if not g0:                                                           # no hand at frame 0: hold the highest point
        g0 = [int(np.argmax(P0[:, 2]))]
    patch = np.unique(np.concatenate([r.patch(P0, g) for g in g0])); sim.grab(patch); p0 = P0[patch].copy()
    gg = (g0[0], g0[1] if len(g0) > 1 else -1)
    for _ in range(int(rng.uniform(0.4, 0.8) * FPS)):                    # hang (lets the real mesh settle)
        r.step(p0, gg)
    h0 = p0[:, 2].min(); h_end = rng.uniform(3, 10); n = int(rng.uniform(1.0, 2.0) * FPS)
    mv = np.r_[rng.uniform(-1, 1, 2), 0.0]; mv *= rng.uniform(10, 40) / max(np.linalg.norm(mv), 1e-6)
    for k in range(n):                                                   # lower onto the table while moving sideways
        f = (k + 1) / n
        r.step(r.above_pile(p0 + mv * f + [0, 0, (h_end - h0) * f], patch), gg)
    sim.release()
    for _ in range(int(1.0 * FPS)):                                      # falls into a pile, settles
        r.step()
    return lift_and_reverse(r, rng, q_flat, F, len(r.frames), dict(source=np.str_(os.path.basename(fn))))


def make_episode_hang(name, rng):
    """MAIN episode (6 Dec, after real flattening starts proved pre-stretched: real frame-0 edges up to 3-8x their flat
    length, which snapped back and tangled the cloth). Clean VR-Folding T-shirt mesh, flat on the table.
    Not recorded: one hand grabs a random point and lifts until the whole shirt hangs 15-45 cm clear of the table
    (real flattening clips start like this: lowest point 18-44 cm up), it settles.
    Recorded: hanging -> lowered onto the table with a sideways move, let go -> falls into a pile (the crumpling) ->
    lift_and_reverse (grab the top of the pile, lift until fully in the air, hold, then played backwards)."""
    V, F = GS.load_rest(name)
    solver(SOLVER)
    sim = GS.GarmentSim(V, F, stiff=float(rng.uniform(10, 25)), bend=float(rng.uniform(0.5, 2)), friction=float(rng.uniform(0.15, 0.4)))
    for _ in range(FPS // 2):
        sim.frame()
    q = sim.positions(); q_flat = q.copy(); g = int(rng.integers(len(q)))
    patch = sim.geo_patch(g, GRAB_R) if GEO_GRAB else np.flatnonzero(np.linalg.norm(q - q[g], axis=1) < GRAB_R)
    sim.grab(patch); p0 = q[patch].copy(); clear = rng.uniform(15, 45); h, k = 0.0, 0
    while True:                                                          # pick-up to a hanging start (not recorded)
        k += 1; h += 50.0 / FPS; q = sim.frame(p0 + [0, 0, h])
        if q[:, 2].min() >= clear or p0[:, 2].mean() + h >= HAND_MAX:
            break
    for _ in range(int(0.7 * FPS)):
        q = sim.frame(p0 + [0, 0, h])
    r = Recorder(sim); gg = (g, -1); ph = p0 + [0, 0, h]
    for _ in range(int(rng.uniform(0.3, 0.6) * FPS)):                    # recorded from here: hanging
        r.step(ph, gg)
    h0 = ph[:, 2].min(); h_end = rng.uniform(3, 10); n = int(rng.uniform(1.0, 2.0) * FPS)
    mv = np.r_[rng.uniform(-1, 1, 2), 0.0]; mv *= rng.uniform(10, 40) / max(np.linalg.norm(mv), 1e-6)
    for k in range(n):                                                   # lower onto the table while moving sideways
        f = (k + 1) / n
        r.step(r.above_pile(ph + mv * f + [0, 0, (h_end - h0) * f], patch), gg)
    release_cm = float(r.frames[-1][patch, 2].mean())                    # hand height when it lets go
    sim.release()
    for _ in range(int(1.0 * FPS)):                                      # falls into a pile, settles
        r.step()
    return lift_and_reverse(r, rng, q_flat, F, len(r.frames), dict(source=np.str_(name), start_clear_cm=np.float32(clear),
                                                                    release_cm=np.float32(release_cm)))


def hang_pool():
    """Clean T-shirt meshes for the sim: non-dev VR-Folding garments, excluding the real flattening TEST and VAL
    instances (studies/flat_model.py split: id % 5 == 0 test, == 1 val)."""
    return sorted({n for n in GS.garment_pool() if int(n.split("_")[1]) % 5 not in (0, 1)})   # dedup: 41 names repeat across folders   # not TEST (0) nor VAL (1) instances


def make_hang(n, seed=400, shard=0, nshards=1):
    """n episode attempts on distinct garments -> sim_crumple/<garment>_h<seed>.npz (resumable; per-episode seed).
    shard/nshards: run several workers in parallel on disjoint episodes (k % nshards == shard)."""
    os.makedirs(CRAW, exist_ok=True); pool = hang_pool(); pick = np.random.default_rng(seed).choice(len(pool), n, replace=False)
    t00 = time.time()
    for k, i in enumerate(pick):
        out = os.path.join(CRAW, f"{pool[i]}_h{seed}.npz")
        if k % nshards != shard or os.path.exists(out):
            continue
        t0 = time.time(); ep = make_episode_hang(pool[i], np.random.default_rng([seed, k]))
        np.savez_compressed(out + ".tmp.npz", **ep); os.replace(out + ".tmp.npz", out)
        print(f"  episode {k + 1}/{n} {os.path.basename(out)}: {len(ep['verts'])} frames (pile at {int(ep['n_crumple'])}, "
              f"lift from {int(ep['i_lift'])}, fwd {int(ep['n_fwd'])}), lift {float(ep['lift_cm']):.0f} cm, fully lifted "
              f"{bool(ep['fully_lifted'])}, stretch vs flat p99/max {float(ep['strain_p99']):.2f}/{float(ep['strain_max']):.1f}, "
              f"{time.time() - t0:.0f}s (total {time.time() - t00:.0f}s)", flush=True)


def make_real(files, seed=200, k_per=1):
    """Episodes from real flattening start states -> sim_crumple/<clip>_r<seed>_<j>.npz (resumable)."""
    os.makedirs(CRAW, exist_ok=True); t00 = time.time()
    for i, fn in enumerate(files):
        for j in range(k_per):
            out = os.path.join(CRAW, f"{os.path.basename(fn)[:-4]}_r{seed}_{j}.npz")
            if os.path.exists(out):
                continue
            t0 = time.time(); ep = make_episode_real(fn, np.random.default_rng([seed, i, j]))
            np.savez_compressed(out + ".tmp.npz", **ep); os.replace(out + ".tmp.npz", out)
            print(f"  episode {i + 1}.{j} {os.path.basename(out)}: {len(ep['verts'])} frames (pile at {int(ep['n_crumple'])}, "
                  f"lift from {int(ep['i_lift'])}, fwd {int(ep['n_fwd'])}), lift {float(ep['lift_cm']):.0f} cm, fully lifted "
                  f"{bool(ep['fully_lifted'])}, stretch vs flat p99/max {float(ep['strain_p99']):.2f}/{float(ep['strain_max']):.1f}, "
                  f"{time.time() - t0:.0f}s (total {time.time() - t00:.0f}s)", flush=True)


def make(n=16, seed=100):
    """n episodes on distinct non-dev garments -> data_dl/vrfolding/sim_crumple/<name>_c<seed>.npz (resumable)."""
    os.makedirs(CRAW, exist_ok=True)
    pool = GS.garment_pool(); pick = np.random.default_rng(seed).choice(len(pool), n, replace=False); t00 = time.time()
    for k, i in enumerate(pick):
        out = os.path.join(CRAW, f"{pool[i]}_c{seed}.npz")
        if os.path.exists(out):
            continue
        t0 = time.time(); ep = make_episode(pool[i], np.random.default_rng([seed, k]))
        np.savez_compressed(out + ".tmp.npz", **ep); os.replace(out + ".tmp.npz", out)
        print(f"  episode {k + 1}/{n} {pool[i]}: {len(ep['verts'])} frames (crumple {int(ep['n_crumple'])}, lift from {int(ep['i_lift'])}, fwd {int(ep['n_fwd'])}), lift {float(ep['lift_cm']):.0f} cm, "
              f"lowest point at top {float(ep['lowest_cm_at_top']):.1f} cm, fully lifted {bool(ep['fully_lifted'])}, "
              f"stretch vs flat p99/max {float(ep['strain_p99']):.2f}/{float(ep['strain_max']):.1f}, "
              f"{time.time() - t0:.0f}s (total {time.time() - t00:.0f}s)", flush=True)


def look(seed=100, out=None, pattern=None):
    """Filmstrip of each episode (side view + top view) to check it looks right."""
    import glob
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    files = sorted(glob.glob(os.path.join(CRAW, pattern or f"*_c{seed}.npz")))[:4]
    out = out or os.path.join(ROOT, "studies", "results", "crumple_look.png")
    fig, ax = plt.subplots(2 * len(files), 6, figsize=(18, 6 * len(files)))
    for r, f in enumerate(files):
        d = np.load(f); V = d["verts"]; nu = int(d["n_fwd"]); ts = [0, int(d["n_crumple"]) // 2, int(d["i_lift"]), (int(d["i_lift"]) + nu) // 2, nu - 1, len(V) - 1]
        for c, t in enumerate(ts):
            P = V[t]; lab = "lower+pile" if t < int(d["n_crumple"]) else ("lift" if t < nu else "reverse")
            a = ax[2 * r, c]; a.scatter(P[:, 0], P[:, 1], s=0.3, c=P[:, 2], cmap="viridis"); a.set_aspect("equal")
            a.set_title(f"{os.path.basename(f)[:19]} side, frame {t} ({lab})", fontsize=8)
            a = ax[2 * r + 1, c]; a.scatter(P[:, 0], P[:, 2], s=0.3, c=P[:, 1], cmap="viridis"); a.set_aspect("equal")
            a.set_title("top view (colour = height)", fontsize=8)
    plt.tight_layout(); plt.savefig(out, dpi=70); print("saved", out)


# ------------------------------------------------------------------ realism check vs REAL flattening (main plan, 6 Dec)
def split_flat():
    """Real flattening clips split by garment instance: instance id % 5 == 0 -> TEST (never used to build or tune
    anything), else train/calibration. Returns (train_files, test_files)."""
    import glob
    fs = sorted(glob.glob(os.path.join(FLAT, "*.npz")))
    test = [f for f in fs if int(os.path.basename(f).split("_")[1]) % 5 == 0]
    return [f for f in fs if f not in test], test


def convert_set(files, out_name):
    """Raw clips -> experiments/vr/<out_name>.npz (same converter and format as the real VR data)."""
    sys.path.insert(0, os.path.join(ROOT, "experiments")); import vrf_convert as VC
    L = []
    for f in files:
        e = VC.convert_video(f, 225); e["name"] = os.path.basename(f)[:-4]; L.append(e)
    Tm = max(e["length"] for e in L)
    pad = lambda a: np.concatenate([a, np.repeat(a[-1:], Tm - len(a), 0)])
    np.savez_compressed(os.path.join(ROOT, "experiments", "vr", f"{out_name}.npz"),
                        **{k: np.stack([pad(e[k]) for e in L]) for k in ("X", "vis", "gpos", "gflag")},
                        geo=np.stack([e["geo"] for e in L]), length=np.array([e["length"] for e in L]),
                        spacing=np.array([e["spacing"] for e in L]), names=np.array([e["name"] for e in L]))
    print(f"{out_name}: {len(L)} clips, mean visible {np.mean([e['vis'].mean() for e in L]):.2f}, "
          f"frames {np.mean([e['length'] for e in L]):.0f} each", flush=True)


def tracker_layers(name):
    """Reference tracker (model A, simulated tracker) on dataset experiments/vr/<name>.npz: wrong-layer rate and
    median hidden error per protocol (same measurement as garment_sim.check)."""
    import dataclasses, torch
    sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
    from perception.data import vr
    from perception.harness.runner import run
    import step4_layers as S4, rev2_train as R2
    d = vr.load(name); orig = vr.build; acc = {}; res = {}

    def build(dd, e, protocol, rng):
        ep = orig(dd, e, protocol, rng)
        if ep is None:
            return None
        torch.manual_seed(1000 + e)
        nodes = np.asarray(ep.meta["nodes"]); Xf = dd["X"][e].astype(np.float64); Ds = dd["geo"][e].astype(np.float64)

        def inspect(t, ens):
            hid = np.flatnonzero(~ep.V[t])
            if not len(hid):
                return
            gi = nodes[hid]; m = ens[:, hid].mean(0); own = np.linalg.norm(m - Xf[t][gi], axis=1)
            dm = np.linalg.norm(m[:, None] - Xf[t][None], axis=-1); k = dm.argmin(1)
            acc.setdefault("wl", []).append((Ds[gi, k] > 3.0) & (dm.min(1) < own))
        ep.meta["inspect"] = inspect
        return ep
    vr.build = build
    try:
        for (ds, tag), cfg in S4.configs().items():
            if tag != "simulated tracker":
                continue
            acc.clear()
            c = dataclasses.replace(cfg, name=f"{name}_{ds}", model_path=os.path.relpath(R2.MODEL["A"], ROOT).replace("\\", "/"),
                                    episodes=list(range(len(d["X"]))))
            rows, _ = run(c, data=d)
            h = np.array([r["err_hidden"] for r in rows]); wl = np.concatenate(acc["wl"]) if acc.get("wl") else np.zeros(0)
            res[ds] = dict(median_hidden=float(np.nanmedian(h)), wrong_layer=float(wl.mean()) if len(wl) else None, n=len(rows))
            print(f"  {name} {ds}: median hidden {res[ds]['median_hidden']:.3f}, wrong layer {res[ds]['wrong_layer']:.1%} (n={len(rows)})", flush=True)
    finally:
        vr.build = orig
    return res


def realism_check(n_real=24, n_sim=16, seed=302):
    """Pre-set PASS rule (written before running, same as garment_sim): on both protocols the simulated wrong-layer
    rate is within 0.5x-1.5x of the REAL flattening rate. Real = n_real train-split clips; sim = n_sim episodes
    started from other train-split clips."""
    import json
    tr, te = split_flat(); print(f"real flattening clips: {len(tr)} train/calibration, {len(te)} test (untouched)", flush=True)
    rng = np.random.default_rng(seed); order = rng.permutation(len(tr))
    real = [tr[i] for i in order[:n_real]]
    make_hang(n_sim, seed=seed)
    sims = sorted(os.path.join(CRAW, f) for f in os.listdir(CRAW) if f.endswith(f"_h{seed}.npz"))
    bad = [f for f in sims if float(np.load(f)["strain_max"]) > 6 or not bool(np.load(f)["fully_lifted"])]
    print(f"sim episodes: {len(sims)}, torn (max stretch > 6x) or not fully lifted: {len(bad)}", flush=True)
    convert_set(real, "flat_real_check"); convert_set(sims, "crumple_check")
    R = tracker_layers("flat_real_check"); S = tracker_layers("crumple_check")
    ok = all(S[k]["wrong_layer"] is not None and R[k]["wrong_layer"] and 0.5 * R[k]["wrong_layer"] <= S[k]["wrong_layer"] <= 1.5 * R[k]["wrong_layer"] for k in R)
    out = dict(real=R, sim=S, verdict="PASS" if ok else "FAIL")
    json.dump(out, open(os.path.join(ROOT, "studies", "results", "crumple_realism_check.json"), "w"), indent=1)
    for k in R:
        print(f"{k}: wrong layer real {R[k]['wrong_layer']:.1%} vs sim {S[k]['wrong_layer']:.1%}; median hidden real {R[k]['median_hidden']:.3f} vs sim {S[k]['median_hidden']:.3f}")
    print(f"REALISM CHECK: {out['verdict']}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if cmd == "smoke":
        make_hang(2, seed=399); look(None, pattern="*_h399.npz")
    elif cmd == "smoke_real":
        import glob
        make_real(sorted(glob.glob(os.path.join(FLAT, "*.npz")))[:1], seed=299); look(None, pattern="*_r299_*.npz")
    elif cmd == "gen":                       # gen <n_attempts> <seed> <shard> <nshards>
        make_hang(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    elif cmd == "make":
        make(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 100)
    elif cmd == "check":
        realism_check()
    elif cmd == "look":
        look(int(sys.argv[2]) if len(sys.argv) > 2 else 100)
