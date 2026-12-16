"""DeformableTracker: streaming hidden-state estimation for a deformable object seen by one RGB-D camera.

Object-agnostic interface (any template mesh); the motion model is chosen per object category by the preset. Only the
"tshirt" preset is validated (see presets.py and research/FINDINGS_SUMMARY.md).

    tr = DeformableTracker(template_vertices, template_faces, K, W2C, preset="tshirt")
    for rgb, depth, grippers in stream:              # grippers: [(position_xyz_metres or None, closed_bool), ...]
        out = tr.step(rgb, depth, grippers)          # first call initialises from the template + first frame
        out.positions, out.covariance, out.observed, out.flags
    tr.honesty_report()

The filter is the research pipeline itself: harness.runner.make_transition / episode_iter (+ filters.enkf.run_iter),
with the live observation layer subclassing the validated sceptical Replay. tests/test_sdk.py checks that the SDK
reproduces the research pipeline (studies/real/eval_rgbench.py) on a recorded real fold.
"""
from dataclasses import dataclass
import numpy as np

from ..harness.runner import make_transition, episode_iter
from ..harness.seeds import Streams
from ..filters.pbd import geodesic_template
from .geometry import Frames, fps, garment_geodesic, top_surface_visible, Skinning
from .live import LiveObservations, stream_episode
from .presets import make_config, VALIDATED, HIDDEN
from .wholegarment import BirthRule, SilhouetteConstraint, ChainConstraint

R_OBS0 = 0.1                 # spread of the initial ensemble around the template (as perception.data.real.R_OBS)
# Online calibration of hidden points' covariance: s_t * tau^-beta (tau = frames hidden), log s += gamma * (miss - (1 - target))
# per re-appearance claim. Values per event rule (cal_events):
#   "claims" (default): studies/sdk_calib_tau.py (simulated T-shirts vs truth, tuned on half / scored on the other half,
#      both ways: s0 14/14, beta 0.6/0.7, gamma 0.05/0.1, target 0.88/0.88 -> mean of the two)
#   "accepted" (before 4 Dec 2026): studies/sdk_calib.py (real folds; s0 1.521 / 1.515 halves), one scale for all durations
CAL = {"claims": dict(s0=14.0, gamma=0.075, target=0.88, beta=0.65),
       "accepted": dict(s0=1.517, gamma=0.1, target=0.95, beta=0.0)}
CAL_S0, CAL_GAMMA = CAL["claims"]["s0"], CAL["claims"]["gamma"]
# The 8 Dec 2026 behaviour (v1 models, hidden-state model off, no silhouette): the research pipeline that
# tests/test_sdk.py proves equal and every result before 16 Dec 2026 used. DeformableTracker(..., **LEGACY_V1).
LEGACY_V1 = dict(preset="tshirt_v1", hidden_model=None, silhouette=False)
PARK_UP = 10.0               # an unattached gripper before its first grasp is parked this many units above the cloth


@dataclass
class TrackerOutput:
    positions: np.ndarray    # (N, 3) metres, table frame; NaN for particles the filter does not estimate
    covariance: np.ndarray   # (N, 3, 3) m^2; NaN where not estimated
    observed: np.ndarray     # (N,) bool: an observation of this particle was USED this frame (after scepticism)
    flags: np.ndarray        # (N,) str: "observed" | "predicted" | "never_seen" | "not_estimated"
    frame: int
    # (N,) metres: layer-ambiguity score of predicted points (hidden_model only; NaN elsewhere / when off). How much the
    # learned model's hypotheses disagree: high = the point may be on another layer. Information only (8 Dec 2026).
    ambiguity: np.ndarray = None


class PointTracker:
    """Interface for the 2-D point tracker: start(rgb, queries_xy) once, then step(rgb) -> (xy (Q,2), visible (Q,))."""
    def start(self, rgb, queries_xy): raise NotImplementedError
    def step(self, rgb): raise NotImplementedError


def load_tapnextpp(path, device="cuda", input_resolution=256):
    """TAPNextPP.from_checkpoint, but the 2.5 GB Lightning checkpoint (mostly optimiser state) is memory-mapped instead
    of read into RAM: on a 15 GB Windows laptop the plain load failed with CUDA/commit out-of-memory errors when other
    programs held memory. Same weights, same wrapper."""
    import torch
    from tapnet.tapnextpp.votsp2026.model import TAPNextPP
    from tapnet.tapnext import tapnext_torch
    device = torch.device(device)
    inner = tapnext_torch.TAPNext(image_size=(TAPNextPP.MODEL_SIZE, TAPNextPP.MODEL_SIZE))
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    sd = ck.get("state_dict", ck)
    inner.load_state_dict({k.removeprefix("tapnext."): v for k, v in sd.items()})
    del ck, sd
    inner = inner.to(device).eval()
    return TAPNextPP(inner, device, input_resolution=input_resolution)


class TAPNextTracker(PointTracker):
    """TAPNext++ (Apache-2.0), online, one frame at a time. Needs third_party/tapnet and its checkpoint (see SDK_DESIGN)."""
    def __init__(self, checkpoint=None, device="cuda", input_resolution=256):
        """checkpoint: path to tapnextpp_ckpt.pt; default $PERCEPTION_TAPNEXT_CKPT, else the repository's
        third_party/checkpoints/. The tapnet package is imported if installed, else from $PERCEPTION_TAPNET_DIR or the
        repository's third_party/tapnet (git clone of google-deepmind/tapnet)."""
        import os, sys
        from ..paths import ROOT
        try:
            from tapnet.tapnextpp.votsp2026.model import TAPNextPP
        except ImportError:
            sys.path.insert(0, os.environ.get("PERCEPTION_TAPNET_DIR", str(ROOT / "third_party" / "tapnet")))
            from tapnet.tapnextpp.votsp2026.model import TAPNextPP
        ckpt = (checkpoint or os.environ.get("PERCEPTION_TAPNEXT_CKPT")
                or os.path.join(str(ROOT), "third_party", "checkpoints", "tapnextpp_ckpt.pt"))
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"TAPNext++ checkpoint not found: {ckpt} (pass checkpoint= or set PERCEPTION_TAPNEXT_CKPT)")
        self.m = load_tapnextpp(ckpt, device, input_resolution)
        self.state = None

    NEVER = 1.0e9                # query time of a reserve slot that has not been activated (mask token every frame)

    def start(self, rgb, queries_xy, reserve=0):
        """queries_xy (Q,2) display pixels, tracked from this frame; reserve: extra query slots (columns Q..Q+reserve-1
        of every output) that stay inactive (TAPNext++'s mask token, like a query whose time has not come) until
        activate() gives them a pixel. Inactive slots report visible = False."""
        q = np.asarray(queries_xy, np.float32)
        self.n0, self.active = len(q), np.r_[np.ones(len(q), bool), np.zeros(int(reserve), bool)]
        if reserve:
            q = np.r_[q, np.zeros((int(reserve), 2), np.float32)]
        return self._frame(rgb, q)

    def activate(self, slots, xy):
        """Start tracking reserve slots (indices into the output columns) at the given display pixels from the NEXT
        frame on (the research late queries, studies/wg_tracks.track_late, inserted at their query time)."""
        import torch
        from tapnet.tapnextpp.votsp2026 import utils
        slots = np.asarray(slots, int)
        if not len(slots):
            return
        mp = utils.display_to_model(np.asarray(xy, np.float32), self.hw[0], self.hw[1], self.m.MODEL_SIZE)
        qp = self.state.query_points
        val = torch.tensor(np.c_[np.full(len(slots), float(self.state.step)), mp[:, 1], mp[:, 0]], dtype=qp.dtype,
                           device=qp.device)
        qp[0, torch.as_tensor(slots, device=qp.device)] = val
        self.active[slots] = True

    def step(self, rgb):
        return self._frame(rgb, None)

    def _frame(self, rgb, q):
        import torch
        from tapnet.tapnextpp.votsp2026 import utils
        M = self.m; bgr = np.ascontiguousarray(rgb[..., ::-1]); h, w = bgr.shape[:2]; self.hw = (h, w)
        frame_t = utils.preprocess_frame(bgr, M.device, M.input_resolution)
        q_t = None
        if q is not None:
            mp = utils.display_to_model(q, h, w, M.MODEL_SIZE)
            qq = np.zeros((len(mp), 3), np.float32); qq[:, 1] = mp[:, 1]; qq[:, 2] = mp[:, 0]
            qq[~self.active, 0] = self.NEVER
            q_t = torch.from_numpy(qq).to(M.device)[None]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=str(M.device).startswith("cuda")):
            tracks, _, vis_logits, self.state = M._model(video=frame_t, query_points=q_t, state=self.state if q is None else None)
        p = tracks[0, 0].cpu().float().numpy()[:, ::-1].copy()
        xy = utils.model_to_display(p, h, w, M.MODEL_SIZE)
        v = (vis_logits[0, 0, :, 0] > 0).cpu().numpy() & self.active
        return xy, v


class ReplayPointTracker(PointTracker):
    """Recorded tracker output (xy (T,Q,2), vis (T,Q)); for tests and offline evaluation."""
    def __init__(self, xy, vis):
        self.xy, self.vis, self.k = np.asarray(xy), np.asarray(vis), 0

    def start(self, rgb, queries_xy):
        self.k = 0
        return self.xy[0], self.vis[0]

    def step(self, rgb):
        self.k += 1
        return self.xy[self.k], self.vis[self.k]


class DeformableTracker:
    def __init__(self, template_vertices, template_faces, K, W2C, preset="tshirt", n_particles=225,
                 point_tracker=None, capacity=3000, seed=None, session="sdk", whole_object=False, warn_unvalidated=True,
                 calibrate=True, cal_s0=None, cal_gamma=None, cal_events="claims", cal_beta=None, cal_target=None,
                 obs_mask=None, obs_mask_spacings=1.0, hidden_model="auto", hidden_pull=0.25, hidden_mode="resample",
                 hidden_min_obs=10, hidden_gap=1.0, silhouette=True, late_tracks=None, birth_params=None,
                 **config_overrides):
        """v2 defaults (16 Dec 2026): preset "tshirt" = models trained on the official VR-Folding train split with hand
        noise; hidden_model="auto" = the preset's learned hidden-state model ON (validated WIN on three test sets);
        silhouette=True = hidden particles may not sit over pixels that show no object (as every official number);
        whole_object=True additionally starts point tracks on cloth that comes into view later (late_tracks, needs
        TAPNext++) - the configuration of the official realistic whole-garment number (2.32 cm). See README.
        late_tracks: None = on when whole_object and the point tracker supports activate(); birth_params: dict(own,
        tau, persist) for BirthRule (default rule A: 1.0, 0.5, 2).
        silhouette: the free-space silhouette constraint (perception/sdk/wholegarment.py); uses `mask` from step() or,
        when none is given, pixels with valid depth.

        template_vertices (V,3) metres, table frame, placed where the object lies at the first frame;
        template_faces (F,3) int; K = (fx, fy, cu, cv) pixels or a 3x3 matrix; W2C (4,4) table -> camera;
        capacity: maximum number of frames per session.
        whole_object: estimate ALL template particles, not only those visible at the first frame. Opt-in: on simulated
        T-shirts it lowers hidden error by 3.2% when the template matches the object's first-frame shape (flat start),
        but makes it 50% worse when the object is already folded and the template is not (studies/results/
        sdk_fullstate_summary.md). Particles never observed are flagged "never_seen" (prior only).
        calibrate: online calibration of the reported uncertainty of predicted (hidden) points. A point hidden for
        tau frames gets covariance s_t * tau^-cal_beta * C: points just hidden are far more overconfident than points
        hidden long (needed widening ~10.6x at 1 frame, ~0.9x at 32+). s_t starts at cal_s0 and adapts online from
        re-appearing points (adaptive conformal inference: log s += cal_gamma * (miss - (1 - cal_target)) per
        re-appearance; cal_target < 0.95 because claims include tracker identity errors, which always count as misses).
        Defaults per cal_events in CAL (module top). Simulated T-shirts, held-out halves: hidden points inside their 95%
        region vs truth 0.94-0.97 (before: 0.94 overall but 0.75 early in a run, 0.99 late), every hidden-duration bin
        0.92-0.98 (studies/results/sdk_calib_tau.json). cal_s0 / cal_gamma / cal_beta / cal_target: None = default.
        Positions are not affected.
        cal_events: which re-appearances score the honesty check and drive the calibration.
            "claims" (default): every re-appearance the tracker reports, judged before the sceptical gate (the gate
                rejects exactly the points that came back far from their forecast, so excluding them hides misses).
                Simulated T-shirts, live tracker: hidden points inside their 95% region vs truth 0.94 (0.93-0.96 on
                every fold), honesty check 0.90.
            "accepted": only re-appearances the gate accepted (behaviour before 4 Dec 2026): honesty check 0.97 but
                truth coverage 0.84 (0.71-0.93). Evidence: reports/System review 2026-12-04.md, studies/honesty_variants.py.
        cal_beta: shape of the calibration over hidden duration: a predicted point hidden for tau frames gets
            s * tau^-cal_beta (0 = the same scale for all; studies/sdk_calib_tau.py). Claims mode only.
        obs_mask: None, or "estimate": reject a tracker report whose pixel is farther than obs_mask_spacings particle
            spacings from the image projection of every point of the current estimate (previous frame). Meant for raw
            camera depth (table and robot visible), where a track that slips off the cloth would otherwise become a
            3-D point on the table. Experimental and NOT recommended: with synthetic raw depth (table filled in) the
            sceptical gate already rejects table points (real folds: 17 off-garment observations accepted out of
            128,000; simulated hidden error +0.7%), and this mask removed none of those 17 while discarding ~2,400
            good observations and costing +1.0% hidden error on clean depth (studies/raw_depth.py).
        session: session name. It keys the random streams (with seed) and the physics referee's per-member material
        draws, so the same session name + inputs give the same result (in PyTorch deterministic mode).
        hidden_model: None (default, off) | "tshirt" (shipped model, models/hidden_tshirt_v2.pt) | path to weights.
            A learned estimate of where hidden cloth is (perception/models/hidden_state.py): after each filter update the
            hidden particles of every ensemble member move part-way (hidden_pull) toward one of the model's 4 whole-garment
            hypotheses, drawn with the model's probabilities, keeping the member's own deviation (hidden_mode "resample";
            "shift" moves all members by the same vector). Requires n_particles = 225 and the tshirt preset.
            hidden_min_obs / hidden_gap: tail-fix gates - skip the model on frames with fewer used observations than
            hidden_min_obs, and skip points it would move more than hidden_gap particle spacings in one frame. Without
            them the model blew up about 1 garment in 10 (up to 3x error); every blow-up began with (almost) nothing
            observed. None disables a gate (not recommended).
            Evidence (8 Dec 2026, studies/acc_plan.py, untouched folding test set test_fold2, 70 garments, TAPNext++ +
            sceptical; model hidden_tshirt_v2 = acc_A1, trained on real TAPNext++ outputs; resample 0.25 + gates; pre-set
            rule incl. tail guard): VR-mid hidden error -8.1% (p = 1e-7), wrong layer -10.2%, VR start -11.0%, mean
            per-garment error -5.8% / -9.7%, 0 of 70 garments more than 50% worse, 95% coverage better -> WIN.
            Off by default until reviewed; licence of the training data unresolved (see README)."""
        V = np.asarray(template_vertices, np.float64); F = np.asarray(template_faces, int)
        K = np.asarray(K, np.float64)
        fx, fy, cu, cv = (K[0, 0], K[1, 1], K[0, 2], K[1, 2]) if K.shape == (3, 3) else tuple(K)
        config_overrides.setdefault("split", session)
        self.cfg = make_config(preset, **config_overrides) if seed is None else make_config(preset, seed=seed, **config_overrides)
        self.session = session
        if warn_unvalidated and preset not in VALIDATED:
            import warnings
            warnings.warn(f"preset {preset!r} is not validated; accuracy on this object type is unknown")
        self.V, self.F = V, F
        self.pidx = fps(V, n_particles)
        self.frames = Frames(V[self.pidx], W2C, fx, fy, cu, cv)
        self.X0_all = self.frames.to_filter(V[self.pidx])                       # (N, 3) filter frame
        self.geo = garment_geodesic(V, F, self.pidx) / self.frames.sp                # sewn mesh (seams welded)
        self.tracker = point_tracker
        self.capacity = int(capacity)
        if obs_mask not in (None, "estimate"):
            raise ValueError("obs_mask must be None or 'estimate'")
        self.obs_mask, self.obs_mask_spacings = obs_mask, float(obs_mask_spacings)
        self._last_pos = None; self.last_track = None
        self.k = -1
        self.nodes = None
        self.whole_object = bool(whole_object)
        if cal_events not in CAL:
            raise ValueError("cal_events must be 'claims' or 'accepted'")
        dflt = CAL[cal_events]
        cal_s0 = dflt["s0"] if cal_s0 is None else cal_s0
        cal_beta = dflt["beta"] if cal_beta is None else cal_beta
        cal_target = dflt["target"] if cal_target is None else cal_target
        self.calibrate, self.cal_gamma = bool(calibrate), float(dflt["gamma"] if cal_gamma is None else cal_gamma)
        self.cal_events = cal_events; self._cal_nu = []
        self.cal_beta = float(cal_beta) if cal_events == "claims" else 0.0          # events carry tau in claims mode only
        self.cal_target = float(cal_target)
        self.cal_log_s = float(np.log(cal_s0)) if calibrate else 0.0
        self._cal_seen = 0; self._cal_hits = []; self._raw_hits = []
        self.hidden_net = None
        if hidden_model == "auto":                                              # on for presets that ship a model
            hidden_model = "tshirt" if (preset in HIDDEN and n_particles == 225) else None
        if hidden_model is not None:
            import os
            from ..models.hidden_state import load_net, QMAX
            if n_particles != QMAX:
                raise ValueError(f"hidden_model needs n_particles={QMAX}")
            if hidden_model == "tshirt":
                if preset not in HIDDEN:
                    raise ValueError(f"hidden_model='tshirt' is trained on T-shirts; use preset in {sorted(HIDDEN)}")
                path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models",
                                    HIDDEN[preset][1 if whole_object else 0])
            else:
                path = str(hidden_model)
            self.hidden_net, self.hidden_dev = load_net(path)
            self.hidden_path = path
        self.silhouette = bool(silhouette)
        self.late_tracks = late_tracks; self.birth_params = dict(birth_params or {})
        self._skin = None; self.births = None
        self.hidden_pull, self.hidden_mode = float(hidden_pull), hidden_mode
        self.hidden_min_obs, self.hidden_gap = hidden_min_obs, hidden_gap

    # ------------------------------------------------------------------ helpers
    def _grippers(self, grippers):
        g = np.empty((len(grippers), 3)); f = np.zeros(len(grippers), bool)
        for h, (pos, closed) in enumerate(grippers):
            known = pos is not None and np.isfinite(np.asarray(pos, np.float64)).all()
            if closed and known:
                self._g_last[h] = self.frames.to_filter(np.asarray(pos, np.float64)); self._g_known[h] = True; f[h] = True
            elif closed and self._g_known[h]:          # closed, position momentarily unknown: hold the last known one
                f[h] = True                             # (a gripper never located stays parked and unattached)
            g[h] = self._g_last[h]
        return g, f

    def _output(self, m, cov, used):
        """m, cov, used are over the filter state (self.state)."""
        N = len(self.pidx)
        pos = np.full((N, 3), np.nan); C = np.full((N, 3, 3), np.nan)
        pos[self.state] = self.frames.to_table(m)
        if cov is not None:
            Cs = self.frames.cov_to_table(cov)
            if self.calibrate:                                                  # calibrate predicted points only
                f = np.exp(self.cal_log_s) * np.maximum(self.obs.hidden_for, 1).astype(float) ** (-self.cal_beta)                     if self.k > 0 else np.full(len(used), np.exp(self.cal_log_s))
                Cs = np.where(used[:, None, None], Cs, Cs * f[:, None, None])
            C[self.state] = Cs
        obs = np.zeros(N, bool); obs[self.state] = used
        flags = np.full(N, "not_estimated", dtype=object)
        flags[self.state] = np.where(used, "observed", "predicted")
        never = np.zeros(N, bool); never[self.state] = ~self._tracked_in_state
        flags[never & ~obs] = "never_seen"
        self._last_pos = pos
        amb = None
        con = self.ep.meta.get("constrain") if getattr(self, "ep", None) is not None else None
        if con is not None and hasattr(con, "ambiguity"):
            amb = np.full(N, np.nan)
            if self.k > 0:
                amb[self.state] = np.where(used, np.nan, con.ambiguity * self.frames.sp)
        self._last_out = TrackerOutput(pos, C, obs, flags, self.k, amb)
        return self._last_out

    # ------------------------------------------------------------------ main API
    def start(self, rgb, depth, grippers, mask=None):
        """First frame: choose the tracked particles (template top surface visible to the camera), start the point
        tracker and the filter. mask: (H, W) bool pixels showing the object (default: finite depth)."""
        if mask is None:
            mask = np.isfinite(depth) & (depth > 0)
        vis0, uv = top_surface_visible(self.frames, self.V, self.F, self.pidx, mask)
        self.nodes = np.flatnonzero(vis0)
        if len(self.nodes) < 10:
            raise ValueError(f"only {len(self.nodes)} template particles visible at the first frame; check registration")
        N = len(self.pidx)
        self.state = np.arange(N) if self.whole_object else self.nodes         # particles the filter estimates
        S = len(self.state)
        self._tracked_in_state = np.isin(self.state, self.nodes)               # (S,) observed by the point tracker
        self._trk_rows = np.flatnonzero(self._tracked_in_state)                # rows of tracked particles in the state
        self._g_last = np.tile(self.X0_all.mean(0) + np.array([0, 0, -PARK_UP]), (len(grippers), 1))
        self._g_known = np.zeros(len(grippers), bool)                          # position ever reported
        obs_rng, f_rng = Streams(self.cfg).for_episode(0)
        template = geodesic_template(self.X0_all, self.geo, self.state)
        g0, f0 = self._grippers(grippers)
        self.ep = stream_episode(self.session, self.X0_all[self.state], g0, self.capacity, obs_rng, R_OBS0, template)
        self.ep.meta["nodes"] = self.state
        self.ep.V[0] = self._tracked_in_state                                  # never-seen particles start unobserved
        self.ep.gf[0] = f0
        self.trans = make_transition(self.cfg)
        cons = []
        if self.silhouette:                                                    # free space: before the learned model
            self._sil = SilhouetteConstraint(self.frames, self.ep.g, self.ep.gf); cons.append(self._sil)
        else:
            self._sil = None
        if self.hidden_net is not None:                                        # learned hidden-state plug-in
            from ..models.hidden_state import HiddenStateConstraint
            cons.append(HiddenStateConstraint(
                self.hidden_net, self.hidden_dev, self.X0_all[self.state], self.ep.g, self.ep.gf, 0, self.ep.Z[0],
                beta=self.hidden_pull, mode=self.hidden_mode, min_obs=self.hidden_min_obs, gap=self.hidden_gap))
        if cons:
            self.ep.meta["constrain"] = cons[0] if len(cons) == 1 else ChainConstraint(*cons)
            self.ep.meta["constrain_obs"] = True
        T_ = self.ep.meta["template"]
        self.obs = LiveObservations(self.ep, self.cfg.obs_params, T_.surface_distance(np.asarray(T_.nodes)),
                                    self.cfg.r_obs, self.capacity, S)
        self.rec, self.it, _ = episode_iter(self.cfg, self.ep, self.trans, f_rng, obs=self.obs)
        if self.tracker is None:
            self.tracker = TAPNextTracker()
        late = self.late_tracks
        if late is None:
            late = self.whole_object and hasattr(self.tracker, "activate")
        if late and not self.whole_object:
            raise ValueError("late_tracks needs whole_object=True (late-tracked particles must be in the filter state)")
        if late and not hasattr(self.tracker, "activate"):
            raise ValueError("late_tracks needs a point tracker with activate() (TAPNextTracker)")
        self.late_tracks = bool(late)
        if self.late_tracks:
            self._late_rows = np.flatnonzero(~self._tracked_in_state)          # reserve slot j -> state row
            self.births = BirthRule(S, self._tracked_in_state, **self.birth_params)
            self.tracker.start(rgb, uv[self.nodes], reserve=len(self._late_rows))
            self._col_rows = np.r_[self._trk_rows, self._late_rows]           # tracker column -> state row
        else:
            self.tracker.start(rgb, uv[self.nodes])
            self._col_rows = self._trk_rows
        self._pending = None
        self.k = 0
        Z0 = self.ep.Z[0]
        return self._output(Z0, None, self._tracked_in_state.copy())

    def advance(self, rgb):
        """Feed a camera frame to the point tracker WITHOUT a filter update (e.g. a 30 fps camera with the filter at
        6-10 Hz: call advance() on the frames in between and step() on the filter frames). The research pipeline ran
        TAPNext++ on 5x the filter rate (studies/step2_render.py interp=5)."""
        if self.k < 0:
            raise RuntimeError("call step() on the first frame first")
        self._track(rgb)

    def _track(self, rgb):
        if self._pending is not None:                                          # births of the last filter frame
            ids, px = self._pending; self._pending = None
            slots = len(self._trk_rows) + np.searchsorted(self._late_rows, ids)
            self.tracker.activate(slots, px)
        xy, v = self.tracker.step(rgb)
        return np.asarray(xy, np.float64), np.asarray(v, bool)

    def step(self, rgb, depth, grippers, mask=None):
        """Process one frame. The first call initialises (see start). mask: (H, W) bool pixels showing the object
        (used by the silhouette constraint; default: pixels with valid depth)."""
        if self.k < 0:
            return self.start(rgb, depth, grippers, mask)
        self.k += 1
        if self.k >= self.capacity:
            raise RuntimeError("session capacity reached; create a new tracker or raise `capacity`")
        xy, v = self._track(rgb)
        off = np.zeros(len(v), bool)
        if self.obs_mask == "estimate" and self._last_pos is not None and np.isfinite(self._last_pos[:, 0]).sum() >= 3:
            from scipy.spatial import cKDTree
            Cc, uv = self.frames.project(self._last_pos[np.isfinite(self._last_pos[:, 0])])
            spx = self.frames.fx * self.frames.sp / float(np.median(Cc[:, 2]))      # one particle spacing, pixels
            fin = np.isfinite(xy).all(1)
            d = np.full(len(xy), np.inf); d[fin] = cKDTree(uv).query(xy[fin])[0]
            off = d > self.obs_mask_spacings * spx
        self.last_track = (xy, v, off)                    # raw tracker output and the mask's rejections (diagnostics)
        v = v & ~off
        P = self.frames.backproject(xy, depth)
        S = len(self.state)
        Ps = np.full((S, 3), np.nan); Vs = np.zeros(S, bool)
        Ps[self._col_rows] = P; Vs[self._col_rows] = np.asarray(v, bool) & np.isfinite(P[:, 0])
        self.obs.push(self.k, Ps, Vs)
        g, f = self._grippers(grippers)
        self.ep.g[self.k] = g; self.ep.gf[self.k] = f
        if self._sil is not None:
            self._sil.set_mask(mask if mask is not None else (np.isfinite(depth) & (depth > 0)))
        t, m, cov, _ = next(self.it)
        assert t == self.k
        self._calibrate_update()
        out = self._output(m, cov, self.obs.last_used)
        if self.late_tracks:                              # rule A births from this frame's estimate (causal)
            n0 = len(self._trk_rows)
            cl = P[:n0][np.asarray(self.last_track[1][:n0], bool) & np.isfinite(P[:n0, 0])]   # raw first-frame-set claims
            ids, px = self.births(self.k, self.frames, out.positions[self.state], depth, cl)
            if len(ids):
                self._pending = (ids, px)
                self._tracked_in_state[ids] = True
        return out

    def mesh(self, out=None):
        """Dense template-vertex positions (V, 3), table frame, by skinning from the particle estimate (the completion
        of the official whole-garment number; studies/e2_completion.py LBS). Best with whole_object=True; otherwise
        never-estimated parts move rigidly with their nearest estimated particles."""
        out = out if out is not None else self._last_out
        if self._skin is None:
            self._skin = Skinning(self.V, self.F, self.pidx, self.frames.sp, rows=self.state)
        return self._skin(out.positions)

    def _calibrate_update(self):
        """Prequential online calibration from this frame's re-appearances: each event is first scored with the
        current scale (honesty statistics), then updates it. Events: see cal_events."""
        from scipy.stats import chi2
        if self.cal_events == "accepted":                 # research definition: accepted re-appearances (rec.re)
            re = self.rec.re
            if not re["nu"] or len(re["nu"]) == self._cal_seen:
                return
            new = [(a, b, np.ones(len(a))) for a, b in zip(re["nu"][self._cal_seen:], re["Cp"][self._cal_seen:])]
            self._cal_seen = len(re["nu"])
        else:                                             # every re-appearance claim, before the gate
            cl = self.obs.claims
            if len(cl) == self._cal_seen:
                return
            new = [(c[2], c[3], c[5].astype(float) ** (-self.cal_beta)) for c in cl[self._cal_seen:]]
            self._cal_seen = len(cl)
        R = self.cfg.r_obs ** 2 * np.eye(3); q = chi2.ppf(0.95, 3)
        for nus, Cps, fs in new:                          # fs: duration shape tau^-beta per event (1 = none)
            for nu, Cp, f in zip(nus, Cps, fs):
                self._cal_nu.append(nu)
                for scale, hits in ((1.0, self._raw_hits), (np.exp(self.cal_log_s) * f, self._cal_hits)):
                    hits.append(bool(nu @ np.linalg.solve(scale * Cp + R, nu) <= q))
                if self.calibrate:
                    self.cal_log_s += self.cal_gamma * (float(not self._cal_hits[-1]) - (1 - self.cal_target))

    def honesty_report(self):
        """Truth-free check of the uncertainty: share of re-appearing points that fell inside the 95% region of the
        filter's PRIOR prediction (observation noise included), scored before the online calibration learned from
        that point. Which re-appearances count: cal_events (default: every tracker claim, before the sceptical gate;
        gate-accepted ones only read optimistic, see reports/System review 2026-12-04.md). Re-observations are a
        biased sample: never-revealed particles cannot be certified from data; tracker identity errors count as
        misses, so on real cloth this check errs on the cautious side."""
        n = len(self._raw_hits)
        if not n:
            return dict(reobservations=0, note="no re-observations yet")
        nu = np.asarray(self._cal_nu)
        return dict(reobservations=n, coverage95_raw=float(np.mean(self._raw_hits)),
                    coverage95_calibrated=float(np.mean(self._cal_hits)) if self.calibrate else None,
                    calibration_scale=float(np.exp(self.cal_log_s)), calibrated=self.calibrate,
                    median_reobs_error_m=float(np.median(np.linalg.norm(nu, axis=1)) * self.frames.sp),
                    events=self.cal_events,
                    target=self.cal_target,
                    note=f"target {self.cal_target:.2f} (prequential: each point scored before calibration learned from it)")
