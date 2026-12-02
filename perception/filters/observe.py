"""Phase 4 (F9) observation models: what the filter is told about the camera each frame.

oracle : labelled positions of the visible tracked particles + dataset visibility (Phases 0-3).
assoc  : (L1) the same observed points WITHOUT labels. Each frame they are matched one-to-one to
         tracked particles (Hungarian) against the predicted ensemble mean. Candidates are the
         particles the filter itself predicts to be on top (rendering its own cloth estimate).
         A match is accepted only inside a gate of sqrt(chi2 * (ensemble variance + r^2)),
         clipped to [gmin, gmax], so a point cannot pull a particle from far away (wrong layer).
         Before matching, the prediction is aligned to the point cloud with a smooth motion field
         (non-rigid ICP: nearest-point displacements, trimmed, smoothed over the cloth surface),
         so fast coherent motion the dynamics missed does not turn into neighbour swaps.
         Matched particles become the filter's "visible" set; the dataset visibility is used
         ONLY for scoring and for diagnostics (association accuracy), never by the filter.

No random numbers are drawn from the filter streams.
"""
import zlib
import numpy as np
from scipy.optimize import linear_sum_assignment

ASSOC_DEFAULT = dict(gate_chi2=16.27, gmin=0.5, gmax=3.0, vis_eps=0.15, cand="render", wrong_layer=3.0,
                     icp_iters=4, icp_ell=2.0, icp_trim=2.0)


class Associator:
    def __init__(self, ep, params=None, D=None, r_obs=0.1):
        self.p = {**ASSOC_DEFAULT, **(params or {})}
        self.ep, self.r2 = ep, r_obs ** 2
        self.nodes = np.asarray(ep.meta.get("nodes", np.arange(ep.Q)))
        self.D = D                                                 # template surface distance (diagnostic)
        self.R = None
        T = ep.meta.get("template")
        if self.p["cand"] == "render" and T is not None:
            from ..render import Renderer, surface_triangles
            from ..data.sim import _tris
            tris = surface_triangles(T.geo) if T.geo is not None else _tris(int(round(np.sqrt(len(T.rest)))))
            self.N = len(T.rest)
            self.tris_nodes = tris[np.isin(tris, self.nodes).all(1)]    # for backbones without a full cloth
            self.R_full, self.R_nodes = Renderer(tris), Renderer(self.tris_nodes)
        if D is not None:
            Dk = np.where(np.isfinite(D), D, 1e9)
            self.K = np.exp(-Dk ** 2 / (2 * self.p["icp_ell"] ** 2))       # smoothing kernel along the cloth
        else:
            self.K = None
        self.code = zlib.crc32(ep.name.encode()) & 0x7FFFFFFF
        self.stats = dict(n_obs=0, n_match=0, n_correct=0, n_wrong_layer=0)

    def candidates(self, m, trans):
        """Tracked particles predicted to be on top of the cloth (bool, Q)."""
        if self.p["cand"] != "render" or not hasattr(self, "R_full"):
            return np.ones(len(m), bool)
        full = np.zeros((self.N, 3))
        P = getattr(trans, "P", None)
        if P is not None and P.shape[1] == self.N:                     # physics / hybrid: full cloth state
            full[:] = P.mean(0).double().cpu().numpy()
            R = self.R_full
        else:
            R = self.R_nodes
        full[self.nodes] = m
        return R.visible(full, self.p["vis_eps"])[0].cpu().numpy()[self.nodes]

    def __call__(self, t, ens, trans):
        """-> (vis_f (Q,) bool, Zt (Q, 3) with NaN where unmatched)."""
        ep, p = self.ep, self.p
        Q = ep.Q
        src = np.flatnonzero(ep.V[t])                                   # camera points (labels dropped below)
        perm = np.random.default_rng([self.code, int(t), 11]).permutation(len(src))
        obs, lab = ep.Z[t, src[perm]], src[perm]                        # lab: diagnostics only
        Zt = np.full((Q, 3), np.nan); vis = np.zeros(Q, bool)
        if len(obs) == 0:
            return vis, Zt
        m = ens.mean(0)
        s2 = ens.var(0, ddof=1).sum(-1) / 3
        cand = np.flatnonzero(self.candidates(m, trans))
        if len(cand) == 0:
            return vis, Zt
        m = self.align(m, cand, obs)
        gate = np.clip(np.sqrt(p["gate_chi2"] * (s2[cand] + self.r2)), p["gmin"], p["gmax"])
        C = np.linalg.norm(obs[:, None] - m[cand][None], axis=-1)
        Cg = np.where(C <= gate[None], C, 1e6)
        r, c = linear_sum_assignment(Cg)
        keep = Cg[r, c] < 1e6
        r, c = r[keep], cand[c[keep]]
        vis[c] = True; Zt[c] = obs[r]
        st = self.stats
        st["n_obs"] += len(obs); st["n_match"] += len(r); st["n_correct"] += int((c == lab[r]).sum())
        if self.D is not None and len(r):
            st["n_wrong_layer"] += int((self.D[c, lab[r]] > p["wrong_layer"]).sum())
        return vis, Zt

    def align(self, m, cand, obs):
        """Non-rigid ICP of the candidate particles onto the observed points (matching aid only)."""
        if self.p["icp_iters"] <= 0 or len(obs) < 3:
            return m
        from scipy.spatial import cKDTree
        tree = cKDTree(obs)
        K = self.K if self.K is not None else np.exp(-np.linalg.norm(m[:, None] - m[None], axis=-1) ** 2 / (2 * self.p["icp_ell"] ** 2))
        Kc = K[np.ix_(cand, cand)]
        mc = m[cand].copy()
        for _ in range(self.p["icp_iters"]):
            dist, nn = tree.query(mc)
            back = cKDTree(mc).query(obs[nn])[1]                        # mutual nearest neighbours only
            w = ((dist < self.p["icp_trim"]) & (back == np.arange(len(mc)))).astype(float)
            dvec = (obs[nn] - mc) * w[:, None]
            u = (Kc @ dvec) / (Kc @ w + 1e-6)[:, None]
            mc = mc + u
        out = m.copy(); out[cand] = mc
        return out

    def summary(self):
        s = self.stats; n = max(s["n_obs"], 1); k = max(s["n_match"], 1)
        return dict(assoc_matched=s["n_match"] / n, assoc_correct=s["n_correct"] / k, assoc_wrong_layer=s["n_wrong_layer"] / k)


DEPTH_DEFAULT = dict(r_depth=0.2, depth_gate=1.0, vis_eps=0.15, cand="render", wrong_layer=3.0,
                     anchor_frac=0.0, anchor_drop=0.2, anchor_noise=2.0, anchor_wrong=0.02, anchor_wrong_r=3.0)


class DepthAnchors(Associator):
    """L2 (anchor_frac = 0): the dense depth image only. Each tracked particle the filter predicts to be
    on top (its own rendering) is given the camera depth at its predicted pixel as a 1-D observation of
    its depth, if the two agree within depth_gate. Sideways information comes only from the silhouette
    rule (F1), which reads the same image.
    L3 (anchor_frac > 0): plus labelled point tracks on a fixed random subset of the tracked particles
    (like a tracker following texture): each frame an anchor that is truly visible reports its position
    unless it drops out (anchor_drop); noise anchor_noise x the normal observation noise; with
    probability anchor_wrong the track has jumped to another visible particle within anchor_wrong_r.
    Anchor randomness uses its own generator seeded by the episode name."""

    def __init__(self, ep, params=None, D=None, r_obs=0.1):
        super().__init__(ep, {**DEPTH_DEFAULT, **(params or {})}, D, r_obs)
        self.r_obs = r_obs
        g = np.random.default_rng([self.code, 23])
        Q = ep.Q
        self.anchors = np.zeros(Q, bool)
        k = int(round(self.p["anchor_frac"] * Q))
        if k:
            self.anchors[g.choice(Q, k, replace=False)] = True
        self.stats.update(n_depth=0, n_depth_true_top=0, n_anchor=0, n_anchor_wrong=0, frames=0)

    def __call__(self, t, ens, trans):
        ep, p = self.ep, self.p
        Q = ep.Q
        Zt = np.full((Q, 3), np.nan); vis = np.zeros(Q, bool)
        st = self.stats; st["frames"] += 1
        # ---- anchors (labelled tracks)
        if self.anchors.any():
            g = np.random.default_rng([self.code, int(t), 29])
            tv = ep.V[t]
            a = np.flatnonzero(self.anchors & tv)
            keep = g.random(len(a)) >= p["anchor_drop"]
            a = a[keep]
            z = ep.Z[t, a] + np.sqrt(max(p["anchor_noise"] ** 2 - 1, 0)) * self.r_obs * g.standard_normal((len(a), 3))
            wrong = g.random(len(a)) < p["anchor_wrong"]
            if wrong.any() and self.D is not None:
                visn = np.flatnonzero(tv)
                for k in np.flatnonzero(wrong):
                    near = visn[(self.D[a[k], visn] <= p["anchor_wrong_r"]) & (visn != a[k])]
                    if len(near):
                        z[k] = ep.Z[t, g.choice(near)]
                    else:
                        wrong[k] = False
            Zt[a] = z; vis[a] = True
            st["n_anchor"] += len(a); st["n_anchor_wrong"] += int(wrong.sum())
        # ---- depth image
        cam = ep.meta.get("depth")
        di, dz = np.zeros(0, int), np.zeros(0)
        if cam is not None:
            Dimg = cam(t)[0]
            m = ens.mean(0)
            top = self.candidates(m, trans) & ~vis
            cand = np.flatnonzero(top)
            if len(cand):
                from .. import camera
                Dc, _, ins = camera.lookup(Dimg, np.zeros(len(Dimg), int), m[cand])
                ok = ins & np.isfinite(Dc) & (np.abs(Dc - m[cand, 2]) <= p["depth_gate"])
                di, dz = cand[ok], Dc[ok]
                vis[di] = True
                st["n_depth"] += len(di); st["n_depth_true_top"] += int(ep.V[t][di].sum())
        return vis, Zt, (di, dz, p["r_depth"] ** 2)

    def summary(self):
        s = self.stats; f = max(s["frames"], 1)
        return dict(depth_per_frame=s["n_depth"] / f, depth_true_top=s["n_depth_true_top"] / max(s["n_depth"], 1),
                    anchors_per_frame=s["n_anchor"] / f, anchor_wrong=s["n_anchor_wrong"] / max(s["n_anchor"], 1))


TRACK_DEFAULT = dict(track_noise=2.0, drift=0.01, jump=0.002, jump_r=3.0, ratio=0.6, reid=0.0)


class Tracks(Associator):
    """L3-tracks: a point tracker on textured cloth (CoTracker-style), the realistic form of anchors.
    - Every visible surface point is tracked while it stays in view: its observations keep the label
      they had (noise track_noise x the observation noise, plus a slow random-walk drift).
    - A track ends when its point is covered (occlusion). When the point reappears it is a NEW,
      unlabelled track: it is matched to a particle once (the L1 association, restricted to
      reappearing points and to particles without a live track), and keeps that label afterwards.
      A wrong match therefore persists, as with a real tracker, so a label is only given when the match
      is clear-cut (best distance < ratio x second best); otherwise the track stays unlabelled (not
      used by the filter) and is tried again next frame.
    - With probability `jump` per frame a track jumps to a nearby visible point (tracker failure).
    - reid: probability that a reappearing point is re-identified by appearance (texture) at once with
      its correct label; otherwise (and always at reid = 0) the geometric matching above is used.
    At the first frame every visible particle has a correct track (the labelled start, as before).
    Tracker randomness uses its own generator seeded by the episode name.

    Phase 5 options (off by default; with both off the output is exactly the Phase 4 output):
    - guard_frames N > 0 (tangent guard): for the first N frames after a GEOMETRIC re-match, the particle is
      observed only along its surface normal (n . x = n . z). Depth-like evidence cannot fix sliding along
      the sheet, and a fresh geometric match may be a slip, so it may not move the particle tangentially
      until the track has been consistent for N frames. Appearance re-identifications are not guarded.
    - calib_labels = "appearance": calibration events (re-observations used by the honesty check) come only
      from appearance re-identifications, never from geometric matches made through the filter's own gate
      (which can never label a large error and so make coverage look optimistic)."""

    def __init__(self, ep, params=None, D=None, r_obs=0.1):
        super().__init__(ep, {**TRACK_DEFAULT, **(params or {})}, D, r_obs)
        self.r_obs = r_obs
        Q = ep.Q
        self.lbl = np.where(ep.V[ep.t0], np.arange(Q), -1)        # lbl[j] = particle label of the track on point j
        self.drift = np.zeros((Q, 3))
        self.stats.update(n_tracked=0, n_tracked_correct=0, n_new=0, n_new_matched=0, n_new_correct=0, n_jump=0)
        self.guard = np.zeros(Q, int)
        self.lab_prev = ep.V[ep.t0].copy()
        self.extras = bool(self.p.get("guard_frames", 0)) or self.p.get("calib_labels", "all") != "all"

    def normals(self, m, trans):
        """Unit surface normals at the tracked particles, from the filter's mean cloth (own estimate)."""
        full = np.zeros((self.N, 3)); P = getattr(trans, "P", None)
        if P is not None and P.shape[1] == self.N:
            full[:] = P.mean(0).double().cpu().numpy(); tris = self.R_full.tris.cpu().numpy()
        else:
            tris = self.R_nodes.tris.cpu().numpy()
        full[self.nodes] = m
        a, b, c = full[tris[:, 0]], full[tris[:, 1]], full[tris[:, 2]]
        fn = np.cross(b - a, c - a)
        vn = np.zeros_like(full)
        for k in range(3):
            np.add.at(vn, tris[:, k], fn)
        vn = vn[self.nodes]
        nrm = np.linalg.norm(vn, axis=1, keepdims=True)
        return np.where(nrm > 1e-9, vn / np.maximum(nrm, 1e-9), np.array([0.0, 0.0, 1.0]))

    def __call__(self, t, ens, trans):
        ep, p, st = self.ep, self.p, self.stats
        Q = ep.Q
        g = np.random.default_rng([self.code, int(t), 31])
        tv = ep.V[t]
        self.lbl[~tv] = -1                                            # covered: track lost
        self.drift[~tv] = 0.0
        self.drift[tv] += p["drift"] * g.standard_normal((int(tv.sum()), 3))
        # tracker failures: a live track jumps to a nearby visible point (keeps its label)
        live = np.flatnonzero(self.lbl >= 0)
        if len(live) and self.D is not None:
            for j in live[g.random(len(live)) < p["jump"]]:
                near = np.flatnonzero(tv & (self.D[j] <= p["jump_r"]) & (self.lbl < 0))
                if len(near):
                    k = g.choice(near); self.lbl[k], self.lbl[j] = self.lbl[j], -1; st["n_jump"] += 1
        Zt = np.full((Q, 3), np.nan); vis = np.zeros(Q, bool)
        noise = np.sqrt(max(p["track_noise"] ** 2 - 1, 0)) * self.r_obs
        z_all = ep.Z[t] + self.drift + noise * g.standard_normal((Q, 3))
        # live tracks: labelled observations (first track wins if two carry the same label)
        for j in np.flatnonzero(self.lbl >= 0):
            c = self.lbl[j]
            if not vis[c]:
                vis[c] = True; Zt[c] = z_all[j]
                st["n_tracked"] += 1; st["n_tracked_correct"] += int(c == j)
        # new tracks: unlabelled, matched once against the aligned prediction
        new = np.flatnonzero(tv & (self.lbl < 0))
        reid_new = np.zeros(Q, bool); geo_new = np.zeros(Q, bool)
        if p["reid"] > 0 and len(new):
            hit = (g.random(len(new)) < p["reid"]) & ~vis[new]
            for j in new[hit]:
                self.lbl[j] = j; vis[j] = True; Zt[j] = z_all[j]; reid_new[j] = True
            st["n_reid"] = st.get("n_reid", 0) + int(hit.sum())
            new = new[~hit]
        st["n_new"] += len(new)
        if len(new):
            m = ens.mean(0)
            s2 = ens.var(0, ddof=1).sum(-1) / 3
            cand = np.flatnonzero(self.candidates(m, trans) & ~vis)
            if len(cand):
                obs = z_all[new]
                ref = np.flatnonzero(vis)                             # tracked points help the alignment
                ma = self.align(m, np.concatenate([cand, ref]), np.concatenate([obs, Zt[ref]]))
                gate = np.clip(np.sqrt(p["gate_chi2"] * (s2[cand] + self.r2)), p["gmin"], p["gmax"])
                C = np.linalg.norm(obs[:, None] - ma[cand][None], axis=-1)
                Cg = np.where(C <= gate[None], C, 1e6)
                r, c = linear_sum_assignment(Cg)
                keep = Cg[r, c] < 1e6
                if p["ratio"] < 1 and C.shape[1] > 1:                      # clear-cut matches only
                    second = np.partition(C, 1, axis=1)[:, 1]
                    keep &= C[r, c] < p["ratio"] * second[r]
                r, c = r[keep], cand[c[keep]]
                self.lbl[new[r]] = c
                vis[c] = True; Zt[c] = obs[r]; geo_new[c] = True
                st["n_new_matched"] += len(r); st["n_new_correct"] += int((c == new[r]).sum())
        if not self.extras:
            return vis, Zt
        # ---- Phase 5 extras
        lab = vis & np.isfinite(Zt[:, 0])
        if p.get("calib_labels", "all") == "appearance":
            calib = reid_new
        else:
            calib = lab & ~self.lab_prev
        self.lab_prev = lab.copy()
        extra = dict(calib=calib, calib_z=Zt.copy())
        N = int(p.get("guard_frames", 0))
        if N:
            self.guard[~lab] = 0                                      # track lost: guard no longer applies
            self.guard[reid_new] = 0
            self.guard[geo_new] = N
            gd = np.flatnonzero(lab & (self.guard > 0))
            if len(gd):
                n = self.normals(ens.mean(0), trans)[gd]
                extra["proj"] = (gd, n, np.einsum("kd,kd->k", n, Zt[gd]), self.r2)
                Zt[gd] = np.nan                                       # no 3-D observation while guarded
                self.guard[gd] -= 1
                st["n_guarded"] = st.get("n_guarded", 0) + len(gd)
        return vis, Zt, None, extra

    def summary(self):
        s = self.stats
        return dict(tracked_correct=s["n_tracked_correct"] / max(s["n_tracked"], 1),
                    new_matched=s["n_new_matched"] / max(s["n_new"], 1), new_correct=s["n_new_correct"] / max(s["n_new_matched"], 1),
                    tracked_share=s["n_tracked"] / max(s["n_tracked"] + s["n_new"], 1))


class Replay:
    """Step 2d (NEXT_STEPS_PLAN.md): observations from a REAL point tracker run on rendered video of this episode
    (studies/step2_trackers.py), replayed into the filter. Each tracked particle keeps the label of the query it was
    started from; at each frame the tracker's pixel, back-projected with the rendered depth at that pixel, is the
    observation, whenever the tracker flags the point visible. So the filter sees the tracker's real errors: drift,
    jumps, wrong re-identifications, and 'visible' claims for covered points (which back-project onto the covering
    layer). No geometric re-association is done (the tracker's identity is taken as is).
    params: tracker (e.g. "tapnextpp"), texture ("pattern" | "plain"), dir (default studies/results/step2).
    Scepticism options (off by default = the tracker is taken at face value):
      gate_k  > 0 : reject an observation farther from the ensemble mean than gate_k * sqrt(var + r_obs^2) (per
                    particle, var = mean coordinate variance), clipped to [gmin, gmax] spacings.
      front   > 0 : reject an observation lying more than `front` spacings IN FRONT of (closer to the camera than) the
                    ensemble mean: the tracker is reporting the covering layer.
      dropout > 0 : a particle reported at t-1 but not at t, whose surface neighbours (within `dropout` spacings on
                    the cloth) are mostly reported at t-1 and t and moved less than `still` spacings, is treated as a
                    tracker drop-out, not an occlusion: pseudo-observation = its last report + the neighbours' median
                    displacement (real data, 2 Dec 2026)."""

    def __init__(self, ep, params=None, D=None, r_obs=0.1):
        import os
        from ..paths import ROOT
        p = dict(params or {})
        prot = "start" if ep.t0 == 0 else "mid"
        d = p.get("dir") or os.path.join(ROOT, "studies", "results", "step2")
        f = os.path.join(d, f"{p['tracker']}__{ep.name}__{p['texture']}__{prot}_obs.npz")
        z = np.load(f)
        nodes = np.asarray(ep.meta["nodes"])
        if not np.array_equal(z["nodes_global"], nodes) or int(z["t0"]) != ep.t0:
            raise ValueError(f"replay file does not match the episode: {f}")
        self.ep, self.P, self.V = ep, z["P"], z["vis"]          # (frames from t0, Q, 3), (frames from t0, Q)
        self.r2 = r_obs ** 2
        self.gate_k, self.gmin, self.gmax = float(p.get("gate_k", 0)), float(p.get("gmin", 0.5)), float(p.get("gmax", 3.0))
        self.front = float(p.get("front", 0))
        self.dropout, self.still = float(p.get("dropout", 0)), float(p.get("still", 0.5))
        self.nb_share = float(p.get("nb_share", 0.5)); self.prev_raw = np.zeros(len(self.V[0]), bool)
        self.Dsurf = D
        self.last = np.full((len(self.V[0]), 3), np.nan); self.prev_v = np.zeros(len(self.V[0]), bool); self.prev_P = None
        self.stats = dict(n=0, n_obs=0, n_obs_good=0, n_obs_hidden=0, n_claims=0, n_rej=0, n_rej_bad=0, n_kept_bad=0, n_pseudo=0)

    def __call__(self, t, ens, trans):
        k = t - self.ep.t0
        P, v = self.P[k].astype(np.float64), self.V[k].astype(bool)
        v = v & np.isfinite(P[:, 0])
        s = self.stats
        bad = np.linalg.norm(P - self.ep.X[t], axis=1) >= 1.0          # for statistics only (truth)
        s["n_claims"] += int(v.sum())
        if (self.gate_k > 0 or self.front > 0) and v.any():
            m = ens.mean(0); rej = np.zeros(len(v), bool)
            if self.gate_k > 0:
                sd = np.sqrt(ens.var(0, ddof=1).mean(-1) + self.r2)
                g = np.clip(self.gate_k * sd, self.gmin, self.gmax)
                rej |= np.linalg.norm(P - m, axis=1) > g
            if self.front > 0:
                rej |= P[:, 2] < m[:, 2] - self.front              # camera z grows away from the camera
            rej &= v
            s["n_rej"] += int(rej.sum()); s["n_rej_bad"] += int((rej & bad).sum())
            v = v & ~rej
        s["n_kept_bad"] += int((v & bad).sum())
        Zt = np.where(v[:, None], P, np.nan)
        if self.dropout > 0 and self.Dsurf is not None and self.prev_P is not None:
            raw = self.V[k].astype(bool) & np.isfinite(P[:, 0])               # reported now (before scepticism)
            both = raw & self.prev_raw                                          # raw tracker reports at t-1 and t
            for j in np.flatnonzero(self.prev_v & ~raw):
                nb = np.flatnonzero((self.Dsurf[j] <= self.dropout) & (np.arange(len(raw)) != j))
                if len(nb) < 3 or both[nb].mean() < self.nb_share:
                    continue
                nb = nb[both[nb]]
                disp = P[nb] - self.prev_P[nb]
                if np.median(np.linalg.norm(disp, axis=1)) < self.still:
                    Zt[j] = self.last[j] + np.median(disp, axis=0); v[j] = True; s["n_pseudo"] += 1
        self.prev_raw = self.V[k].astype(bool) & np.isfinite(P[:, 0])
        self.last = np.where(v[:, None] & np.isfinite(Zt), Zt, self.last)
        self.prev_v = v.copy(); self.prev_P = np.where(np.isfinite(Zt), Zt, P)
        s["n"] += len(v); s["n_obs"] += int(v.sum())
        if v.any():
            e = np.linalg.norm(P[v] - self.ep.X[t][v], axis=1)
            s["n_obs_good"] += int((e < 1.0).sum()); s["n_obs_hidden"] += int((~self.ep.V[t][v]).sum())
        return v, Zt

    def summary(self):
        s = self.stats
        return dict(replay_obs_share=s["n_obs"] / max(s["n"], 1), replay_obs_good=s["n_obs_good"] / max(s["n_obs"], 1),
                    replay_obs_on_hidden=s["n_obs_hidden"] / max(s["n_obs"], 1),
                    replay_rejected=s["n_rej"] / max(s["n_claims"], 1),
                    replay_rejected_were_bad=s["n_rej_bad"] / max(s["n_rej"], 1),
                    replay_bad_kept=s["n_kept_bad"] / max(s["n_claims"], 1),
                    replay_pseudo=s["n_pseudo"] / max(s["n"], 1))
