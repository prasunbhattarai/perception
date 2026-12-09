"""Garment pick-up / reverse simulator (the user's idea, built properly; see
reports/Pick-up and reverse - the idea and how to build it.md).

Real VR-Folding T-shirt meshes (data_dl/vrfolding/*/<name>.npz, frame 0 = rest shape) simulated with Newton's
VBD cloth solver WITH self-contact (layers can lie on each other), GPU. Output = the raw VR-Folding video format
(verts (T,V,3) metres y-up, faces, grip (T,2) vertex ids or -1, frame_ids, scale), so experiments/vrf_convert.py
turns it into tracker episodes exactly like real recordings.

Episode: settle on the table -> grab a vertex -> lift to a stop height (optional move) -> hold, then either
  'reverse' = the recorded pick-up played backwards (the user's put-down), or
  'putdown' = real physics: lower the grasp along the same path, release, settle.
Usage: python -I studies/garment_sim.py smoke
"""
import os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data_dl", "vrfolding")
OUTD = os.path.join(ROOT, "studies", "results", "garment_sim")

import warp as wp
import newton

CM = 100.0                       # simulate in centimetres (as the Newton T-shirt example)
FPS, SUB, ITERS = 30, 10, 5      # 30 recorded frames per second
# self-contact settings (defaults = what all garment_sim data so far used); studies/crumple_sim.py overrides them
CONTACT = dict(particle_self_contact_margin=0.3, particle_self_contact_gap=0.1, particle_rest_shape_contact_exclusion_radius=0.5,
               particle_vertex_contact_buffer_size=16, particle_edge_contact_buffer_size=20)


@wp.kernel
def _pin(q: wp.array(dtype=wp.vec3), qd: wp.array(dtype=wp.vec3), idx: wp.array(dtype=int), tgt: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    q[idx[i]] = tgt[i]
    qd[idx[i]] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def _floor(q: wp.array(dtype=wp.vec3), qd: wp.array(dtype=wp.vec3), h: float):
    i = wp.tid()
    p = q[i]
    if p[2] < h:
        q[i] = wp.vec3(p[0], p[1], h)
        v = qd[i]
        qd[i] = wp.vec3(v[0], v[1], wp.max(v[2], 0.0))


def load_rest(name):
    if name.startswith("style3d:"):           # licence-clean Style3D garment (BSD-3; experiments/style3d_mesh.py), 9 Dec 2026
        sys.path.insert(0, os.path.join(ROOT, "experiments"))
        import style3d_mesh
        return style3d_mesh.load(name.split(":", 1)[1])
    for sub in ("videos", "videos_extra", "videos_more"):
        f = os.path.join(RAW, sub, name + ".npz")
        if os.path.exists(f):
            d = np.load(f); return d["verts"][0].astype(np.float64), d["faces"].astype(np.int32)
    raise FileNotFoundError(name)


sys.path.insert(0, os.path.join(ROOT, "experiments"))
import mesh_weld as MW
WELD_CM = MW.WELD_M * CM          # 0.05 cm: only exact seams (6 Dec review; 0.4 cm also glued panel interiors / openings)


def weld_map(P, F, tol=WELD_CM):
    return MW.weld_map(P, F, tol)


class GarmentSim:
    """One garment on a table. Positions in cm, z up; table top at z = 0. Seams between mesh pieces are sewn
    (weld_map); every method takes and returns FULL vertex indexing / positions."""

    def __init__(self, V_unity, F, stiff=5.0, bend=1.0, friction=0.25, device="cuda:0"):
        P = np.stack([V_unity[:, 0], V_unity[:, 2], V_unity[:, 1]], -1) * CM      # Unity (x, y up, z) -> (x, z, y up)
        P[:, :2] -= P[:, :2].mean(0); P[:, 2] -= P[:, 2].min() - 0.6               # rest just above the table
        self.F, self.nv = F, len(P)
        self.keep, self.inv = weld_map(P, F)
        Fr = MW.welded_faces(F, self.inv)
        self.nr = len(self.keep); Pr = P[self.keep]; self.P_rest = Pr
        b = newton.ModelBuilder(gravity=(0.0, 0.0, -981.0))
        b.add_cloth_mesh(vertices=[wp.vec3(*p) for p in Pr], indices=Fr.reshape(-1).tolist(), pos=wp.vec3(0.0, 0.0, 0.0),
                         rot=wp.quat_identity(), vel=wp.vec3(0.0, 0.0, 0.0), scale=1.0, density=0.02,
                         tri_ke=1e4 * stiff, tri_ka=1e4 * stiff, tri_kd=1.5e-2, edge_ke=5.0 * bend, edge_kd=5e-1,
                         particle_radius=0.5)
        b.color()
        b.add_ground_plane()
        self.b, self.device = b, device
        self.mass0 = np.array(b.particle_mass, dtype=np.float32)
        self.friction = friction; self.pin_src = np.zeros(0, int)
        self._build(pinned=[])

    def positions(self):
        """Current positions, full vertex indexing (cm)."""
        return self.state.particle_q.numpy()[self.inv]

    def geo_patch(self, v, r):
        """FULL ids of cloth within r cm ALONG THE CLOTH (rest-shape geodesic on the sewn mesh) of full vertex v:
        a hand pinches one layer, not every layer that happens to be within r in space (6 Dec: Euclidean patches
        in a pile grabbed several layers that are far apart along the cloth and tore it on the lift)."""
        if not hasattr(self, "_rg"):
            from scipy.sparse import coo_matrix
            Fr = MW.welded_faces(self.F, self.inv); e = np.vstack([Fr[:, [0, 1]], Fr[:, [1, 2]], Fr[:, [2, 0]]])
            w = np.linalg.norm(self.P_rest[e[:, 0]] - self.P_rest[e[:, 1]], axis=1) + 1e-6
            self._rg = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(self.nr, self.nr)).tocsr()
        from scipy.sparse.csgraph import dijkstra
        dd = dijkstra(self._rg, directed=False, indices=int(self.inv[v]), limit=r)
        return np.flatnonzero(np.isfinite(dd)[self.inv])

    def velocities(self):
        """Current velocities (cm/s), full vertex indexing."""
        return self.state.particle_qd.numpy()[self.inv]

    def set_positions(self, P_full):
        self.state.particle_q.assign(np.asarray(P_full, np.float32)[self.keep]); self.state.particle_qd.zero_()

    def _build(self, pinned):
        """(Re)finalise with the given (REDUCED) vertices kinematic (mass 0); keeps the current positions."""
        m = self.mass0.copy(); m[pinned] = 0.0
        self.b.particle_mass = m.tolist()
        q = self.state.particle_q.numpy() if hasattr(self, "state") else None
        qd = self.state.particle_qd.numpy() if hasattr(self, "state") else None
        self.model = self.b.finalize(device=self.device, requires_grad=False)
        self.model.soft_contact_ke, self.model.soft_contact_kd, self.model.soft_contact_mu = 1e5, 1e2, self.friction
        self.model.edge_rest_angle.zero_()
        self.state, self.state1 = self.model.state(), self.model.state()
        if q is not None:
            self.state.particle_q.assign(q); self.state.particle_qd.assign(qd)
        self.control = self.model.control()
        self.pipe = newton.CollisionPipeline(self.model, soft_contact_gap=0.5)
        self.contacts = self.pipe.contacts()
        self.solver = newton.solvers.SolverVBD(
            self.model, iterations=ITERS, particle_enable_self_contact=True, particle_topological_contact_filter_threshold=1,
            **CONTACT)
        self.pinned = np.asarray(pinned, dtype=np.int32)
        self.pin_idx = wp.array(self.pinned, dtype=int, device=self.device) if len(pinned) else None

    def frame(self, pin_targets=None):
        """Advance one recorded frame; pin_targets (len(pinned),3) cm = where the grasped vertices go this frame."""
        dt = 1.0 / FPS / SUB
        if pin_targets is not None and len(self.pinned):
            pin_targets = np.array([np.asarray(pin_targets)[self.pin_src == k].mean(0) for k in range(len(self.pinned))])
            start = self.state.particle_q.numpy()[self.pinned]
        for s in range(SUB):
            if pin_targets is not None and len(self.pinned):
                tg = start + (np.asarray(pin_targets) - start) * (s + 1) / SUB
                wp.launch(_pin, dim=len(self.pinned), inputs=[self.state.particle_q, self.state.particle_qd, self.pin_idx,
                                                              wp.array(tg.astype(np.float32), dtype=wp.vec3, device=self.device)])
            self.pipe.collide(self.state, self.contacts)
            self.state.clear_forces()
            self.solver.step(self.state, self.state1, self.control, self.contacts, dt)
            self.state, self.state1 = self.state1, self.state
            wp.launch(_floor, dim=self.nr, inputs=[self.state.particle_q, self.state.particle_qd, 0.25])
        return self.positions()

    def grab(self, vids):
        """vids: FULL vertex ids; pin targets passed to frame() follow the same order."""
        red = self.inv[np.asarray(vids, int)]; self.pinned_u, src = np.unique(red, return_inverse=True)
        self._build(list(self.pinned_u)); self.pin_src = src

    def release(self):
        self._build([]); self.pin_src = np.zeros(0, int)


def to_unity(Pcm):
    """cm z-up -> metres Unity (x, y up, z), table at y = 0."""
    P = np.asarray(Pcm) / CM
    return np.stack([P[..., 0], P[..., 2], P[..., 1]], -1)


def smoke(name="Tshirt_00016_000002", settle_s=1, pinch_geo=None):
    """pinch_geo: pinch radius in cm ALONG THE CLOTH (geo_patch) instead of the 1.5 cm Euclidean default (9 Dec)."""
    V, F = load_rest(name)
    t0 = time.time(); sim = GarmentSim(V, F); print(f"built {name}: {sim.nv} vertices, {len(F)} faces, {time.time() - t0:.1f}s", flush=True)
    frames, grip = [], []
    t0 = time.time()
    for _ in range(int(FPS * settle_s)):                                     # settle
        frames.append(sim.frame()); grip.append(-1)
    print(f"settle {settle_s} s: {time.time() - t0:.1f}s wall  max height {frames[-1][:, 2].max():.1f} cm", flush=True)
    q = frames[-1]; g = int(np.argmin(np.linalg.norm(q[:, :2] - q[:, :2].mean(0) - [15.0, 10.0], axis=1)))
    patch = sim.geo_patch(g, pinch_geo) if pinch_geo else np.flatnonzero(np.linalg.norm(q - q[g], axis=1) < 1.5)   # pinch
    sim.grab(patch); p0 = q[patch].copy(); t0 = time.time(); print(f"grasp patch: {len(patch)} vertices", flush=True)
    lift = 40.0; n_up = int(1.5 * FPS)
    for k in range(n_up):                                                    # lift 40 cm in 1.5 s
        frames.append(sim.frame(p0 + [0, 0, lift * (k + 1) / n_up])); grip.append(g)
    for _ in range(FPS // 2):                                                # hold 0.5 s
        frames.append(sim.frame(p0 + [0, 0, lift])); grip.append(g)
    Pl = frames[-1]; E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    L0 = np.linalg.norm(q[E[:, 0]] - q[E[:, 1]], axis=1); L1 = np.linalg.norm(Pl[E[:, 0]] - Pl[E[:, 1]], axis=1)
    print(f"lift + hold: {time.time() - t0:.1f}s wall  grasp height {Pl[g, 2]:.1f} cm  2nd-highest non-grasp "
          f"{np.sort(np.delete(Pl[:, 2], patch))[-1]:.1f} cm  edge stretch median {np.median(L1 / L0):.3f} max {(L1 / L0).max():.2f}", flush=True)
    top = len(frames); t0 = time.time()
    for k in range(n_up):                                                    # real put-down along the same path
        frames.append(sim.frame(p0 + [0, 0, lift * (1 - (k + 1) / n_up)])); grip.append(g)
    sim.release()
    for _ in range(FPS):
        frames.append(sim.frame()); grip.append(-1)
    print(f"put-down + settle: {time.time() - t0:.1f}s wall", flush=True)
    X = np.array(frames)
    print(f"sanity: any NaN {np.isnan(X).any()}  max speed {np.abs(np.diff(X, axis=0)).max():.2f} cm/frame  "
          f"below table {(X[..., 2] < -0.5).mean():.2%}", flush=True)
    rev = X[int(FPS * settle_s):top][::-1]; real = X[top - 1:top - 1 + len(rev)]
    print(f"reverse vs real put-down, final frame: mean gap {np.linalg.norm(rev[-1] - X[-1], axis=1).mean():.2f} cm", flush=True)
    os.makedirs(OUTD, exist_ok=True)
    np.savez_compressed(os.path.join(OUTD, f"smoke_{name.replace(':', '_')}.npz"), verts=to_unity(X).astype(np.float32), faces=F,
                        grip=np.stack([np.array(grip), -np.ones(len(grip), int)], 1).astype(np.int32),
                        frame_ids=np.arange(len(X)), scale=np.float64(1.0))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    for a, (t, lab) in zip(ax, ((int(FPS * settle_s) - 1, "settled"), (top - 1, "lifted (side view)"), (top + n_up - 1, "put down"), (len(X) - 1, "after release"))):
        P = X[t]
        if "side" in lab:
            a.scatter(P[:, 0], P[:, 2], s=0.3, c=P[:, 1], cmap="viridis"); a.set_ylabel("height cm")
        else:
            a.scatter(P[:, 0], P[:, 1], s=0.3, c=P[:, 2], cmap="viridis")
        a.set_title(lab); a.set_aspect("equal")
    fig.savefig(os.path.join(OUTD, f"smoke_{name.replace(':', '_')}.png"), dpi=90); print("saved", os.path.join(OUTD, f"smoke_{name.replace(':', '_')}.png"))


# ------------------------------------------------------------------ episodes (VR-like, real physics put-downs)
REC = 5                                   # keep every 5th simulated frame -> 6 fps, like the VR-Folding frame_ids
SIMRAW = os.path.join(RAW, "sim_garment")


def garment_pool(exclude_dev=True):
    dev = set(open(os.path.join(ROOT, "experiments", "vr", "dev_garments.txt")).read().split())
    out = []
    for sub in ("videos", "videos_extra", "videos_more"):
        for f in sorted(os.listdir(os.path.join(RAW, sub))):
            n = f[:-4]
            if f.endswith(".npz") and not (exclude_dev and n in dev):
                out.append(n)
    return out


def edge_vertices(F, nv):
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    u, c = np.unique(e, axis=0, return_counts=True); b = np.zeros(nv, bool); b[u[c == 1].ravel()] = True
    return b


def make_episode(name, rng, n_actions=3):
    """Settle, then n_actions x [grab, lift, move, put down, release, rest]. Matched to real VR-Folding handling
    (dev garments, measured 5 Dec): two hands in ~70% of actions, ~65% of grasps on/next to an edge, lift 10-30 cm,
    horizontal move 0-25 cm, hand on cloth ~50% of frames. Returns raw-format dict (every REC-th frame)."""
    V, F = load_rest(name)
    sim = GarmentSim(V, F, stiff=float(rng.uniform(3, 8)), bend=float(rng.uniform(0.5, 2)), friction=float(rng.uniform(0.15, 0.4)))
    from scipy.spatial import cKDTree
    q0 = sim.positions(); edge = edge_vertices(F, sim.nv)
    h_edge = 2.0 * np.median(cKDTree(q0).query(q0, 2)[0][:, 1])
    frames, grip = [], []
    rec = lambda q, g: (frames.append(q), grip.append(g))
    for _ in range(FPS // 2):
        rec(sim.frame(), (-1, -1))
    for a in range(n_actions):
        q = frames[-1]
        top = q[:, 2] >= np.percentile(q[:, 2], 60)                          # graspable: upper part of the pile
        near_edge = top & (cKDTree(q[edge]).query(q)[0] <= h_edge)
        pool = lambda: np.flatnonzero(near_edge) if (rng.random() < 0.65 and near_edge.any()) else np.flatnonzero(top)
        g1 = int(rng.choice(pool())); gs = [g1]
        if rng.random() < 0.7:                                               # second hand 15-45 cm away
            c = pool(); dd = np.linalg.norm(q[c, :2] - q[g1, :2], axis=1); ok = c[(dd > 15) & (dd < 45)]
            if len(ok):
                gs.append(int(rng.choice(ok)))
        patch = [np.flatnonzero(np.linalg.norm(q - q[g], axis=1) < 1.5) for g in gs]
        allp = np.concatenate(patch); sim.grab(allp); p0 = q[allp].copy()
        H = rng.uniform(10, 30); mv = np.r_[rng.uniform(-25, 25, 2), 0.0] * (rng.random() < 0.6)
        n_up, n_mv, n_dn = int(rng.uniform(1.0, 1.6) * FPS), int(rng.uniform(0.5, 1.0) * FPS), int(rng.uniform(1.0, 1.6) * FPS)
        gg = (gs[0], gs[1] if len(gs) > 1 else -1)
        for k in range(n_up):
            rec(sim.frame(p0 + [0, 0, H * (k + 1) / n_up]), gg)
        for k in range(n_mv):
            rec(sim.frame(p0 + [0, 0, H] + mv * (k + 1) / n_mv), gg)
        for k in range(n_dn):
            rec(sim.frame(p0 + mv + [0, 0, H * (1 - (k + 1) / n_dn) + 1.0]), gg)
        sim.release()
        for _ in range(int(rng.uniform(1.5, 3.0) * FPS)):
            rec(sim.frame(), (-1, -1))
    X = np.array(frames)[::REC]; G = np.array(grip, dtype=np.int32)[::REC]
    return dict(verts=to_unity(X).astype(np.float32), faces=F, grip=G, frame_ids=np.arange(len(X)) * REC, scale=np.float64(1.0))


def make_check(n=16, seed=0):
    """n simulated episodes on distinct non-dev garments -> data_dl/vrfolding/sim_garment/*.npz (resumable)."""
    os.makedirs(SIMRAW, exist_ok=True)
    rng0 = np.random.default_rng(seed); pool = garment_pool(); pick = rng0.choice(len(pool), n, replace=False)
    t00 = time.time()
    for k, i in enumerate(pick):
        out = os.path.join(SIMRAW, f"{pool[i]}_sim{seed}.npz")
        if os.path.exists(out):
            continue
        t0 = time.time(); ep = make_episode(pool[i], np.random.default_rng([seed, k]))
        np.savez_compressed(out + ".tmp.npz", **ep); os.replace(out + ".tmp.npz", out)
        print(f"  episode {k + 1}/{n} {pool[i]}: {len(ep['verts'])} frames, {time.time() - t0:.0f}s (total {time.time() - t00:.0f}s)", flush=True)


def convert_check(seed=0):
    """Raw sim episodes -> experiments/vr/simgarm_check.npz (same converter as the real data)."""
    sys.path.insert(0, os.path.join(ROOT, "experiments")); import vrf_convert as VC
    files = sorted(f for f in os.listdir(SIMRAW) if f.endswith(f"_sim{seed}.npz"))
    L = []
    for f in files:
        e = VC.convert_video(os.path.join(SIMRAW, f), 225); e["name"] = f[:-4]; L.append(e)
    Tm = max(e["length"] for e in L)
    pad = lambda a: np.concatenate([a, np.repeat(a[-1:], Tm - len(a), 0)])
    np.savez_compressed(os.path.join(ROOT, "experiments", "vr", "simgarm_check.npz"),
                        **{k: np.stack([pad(e[k]) for e in L]) for k in ("X", "vis", "gpos", "gflag")},
                        geo=np.stack([e["geo"] for e in L]), length=np.array([e["length"] for e in L]),
                        spacing=np.array([e["spacing"] for e in L]), names=np.array([e["name"] for e in L]))
    print(f"converted {len(L)} episodes, mean visible {np.mean([e['vis'].mean() for e in L]):.2f}, "
          f"frames {np.mean([e['length'] for e in L]):.0f} each", flush=True)


def check():
    """Validity check: the reference tracker (model A, TAPNext++ + sceptical) on simulated garments vs real dev.
    Real dev reference (stage 2 run, 5 Dec): wrong layer 38.1% (VR-mid) / 38.9% (VR start); median hidden 0.682 / 0.640.
    PASS (pre-set): simulated wrong-layer rate within 0.5x-1.5x of real (19-57%) on both protocols."""
    import dataclasses, json, torch
    sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
    from perception.data import vr
    from perception.harness.runner import run
    import step4_layers as S4, rev2_train as R2
    d = vr.load("simgarm_check"); orig = vr.build; acc = {}; res = {}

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
    for (ds, tag), cfg in S4.configs().items():
        if tag != "simulated tracker":                                   # TAPNext++ needs rendered-video tracker files
            continue
        acc.clear()
        c = dataclasses.replace(cfg, name=f"simgarm_check_{ds}", model_path=os.path.relpath(R2.MODEL["A"], ROOT).replace("\\", "/"),
                                episodes=list(range(len(d["X"]))))
        rows, _ = run(c, data=d)
        h = np.array([r["err_hidden"] for r in rows]); wl = np.concatenate(acc["wl"]) if acc.get("wl") else np.zeros(0)
        res[ds] = dict(median_hidden=float(np.nanmedian(h)), wrong_layer=float(wl.mean()) if len(wl) else None, n=len(rows))
        print(f"{ds}: simulated garments median hidden {res[ds]['median_hidden']:.3f}, wrong layer {res[ds]['wrong_layer']:.1%}  (n={len(rows)})", flush=True)
    vr.build = orig
    REF = dict(vr_mid=0.37, vr_start=0.34)                                # real dev, simulated tracker (step4_layers_log)
    ok = all(r["wrong_layer"] is not None and 0.5 * REF[k] <= r["wrong_layer"] <= 1.5 * REF[k] for k, r in res.items())
    res["verdict"] = "PASS" if ok else "FAIL"
    json.dump(res, open(os.path.join(ROOT, "studies", "results", "garment_sim_check.json"), "w"), indent=1)
    print(f"VALIDITY CHECK: {res['verdict']} (real dev, simulated tracker: wrong layer 37% / 34%, median hidden 0.664 / 0.587)")


if __name__ == "__main__":
    wp.config.quiet = True
    cmd = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if cmd == "smoke":
        smoke(*sys.argv[2:3])
    seed = int(sys.argv[2]) if cmd == "all" and len(sys.argv) > 2 else 0
    if cmd in ("make", "all"):
        make_check(int(sys.argv[2]) if cmd == "make" and len(sys.argv) > 2 else 16, seed=seed)
    if cmd in ("convert", "all"):
        convert_check(seed)
    if cmd in ("check", "all"):
        check()
