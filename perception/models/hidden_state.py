"""Hidden-state model: a learned estimate of where the HIDDEN parts of a garment are, plugged into the ensemble filter.

Packaged copy of studies/hidden_model.py (network, features) and its tracker plug-in (studies/hidden_model.make_constrain),
so the SDK depends only on the `perception` package. Arithmetic is identical (tests/test_hidden_state.py checks it).

Model: transformer over the tracked particles + 2 hand tokens. Per particle input: template position (frame-0 shape,
centred), current observation + flag, last-seen position, frames since last seen (/10, capped at 30); positions relative to
the centroid of what is observed now. Output: K = 4 whole-garment hypotheses + their probabilities (winner-takes-all
training). Trained on real VR-Folding T-shirt folding clips (672 train garments, no dev garments).

Plug-in (enkf 'constrain' hook, hidden particles only), mode "resample" (default): each ensemble member draws one
hypothesis with the model's probabilities and moves part-way (beta) toward it, keeping its own deviation from the
ensemble mean, so the spread (the reported uncertainty) is not collapsed. The 6 Dec 2026 "pull" plug-in (every member to
its nearest hypothesis) made the filter overconfident (cover95 0.44 -> 0.08) and is kept only for reference.

Evidence (pre-set rule: wrong layer <= -10%, VR-mid hidden <= -3% p < 0.05, VR start <= +2%, cover95 drop <= 0.03):
  real folding dev 70, TAPNext++ + sceptical (SDK headline), resample 0.5: VR-mid hidden -8.1% (p = 0.009, better on 74% of
    garments), wrong layer -14.8%, VR start -0.1%, cover95 0.83 -> 0.85  -> WIN   (studies/fold_verdict.py)
  real flattening, 90 fresh clips, simulated tracker (model trained on flattening): -22.4% / -28.3% / -33.6% -> WIN
    (studies/flat_verdict2.py)
"""
import numpy as np

K = 4                 # hypotheses
QMAX = 225            # particles the network was trained with (SDK n_particles must be 225)
F_NODE = 11           # template 3, obs 3, obs flag 1, last seen 3, age 1


def make_net(d=128, layers=4):
    import torch, torch.nn as nn

    class HiddenNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.node = nn.Sequential(nn.Linear(F_NODE, d), nn.GELU(), nn.Linear(d, d))
            self.hand = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, batch_first=True, norm_first=True), layers)
            self.out = nn.Linear(d, 3 * K); self.logit = nn.Linear(d, K)

        def forward(self, node, hand, mask):
            h = torch.cat([self.node(node), self.hand(hand)], 1)
            pad = torch.cat([~mask, torch.zeros(mask.shape[0], 2, dtype=torch.bool, device=mask.device)], 1)
            h = self.enc(h, src_key_padding_mask=pad)
            hn = h[:, :QMAX]
            P = self.out(hn).view(*hn.shape[:2], K, 3).permute(0, 2, 1, 3)         # (B, K, Q, 3)
            P = P + node[:, None, :, 7:10]                                          # residual on the last-seen position
            pooled = (hn * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            return P, self.logit(pooled)
    return HiddenNet()


def load_net(path, device=None):
    import torch
    import warnings
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                  # nested-tensor notice of TransformerEncoder with norm_first
        net = make_net().to(device)
    net.load_state_dict(torch.load(path, map_location=device)); net.eval()
    return net, device


def features(tmpl, obs, oflag, last, age, gpos, gflag):
    """All positions relative to the centroid of what is observed now (fallback: of the last-seen positions)."""
    c = obs[oflag].mean(0) if oflag.sum() >= 3 else last.mean(0)
    node = np.concatenate([tmpl - tmpl.mean(0), np.where(oflag[:, None], obs - c, 0.0), oflag[:, None],
                           last - c, np.minimum(age, 30)[:, None] / 10.0], 1)
    hand = np.concatenate([np.where(gflag[:, None], np.nan_to_num(gpos) - c, 0.0), gflag[:, None]], 1)
    return node.astype(np.float32), hand.astype(np.float32), c


class HiddenStateConstraint:
    """enkf 'constrain' hook (use with ep.meta['constrain_obs'] = True): called after each filter update with the hidden
    particles' ensemble (Ne, h, 3), this frame's visibility (Q,) and observations (Q, 3); returns the adjusted ensemble.

    tmpl (Q, 3): particle template (frame-0 shape, filter frame); g (T, G, 3), gf (T, G): gripper positions / closed flags
    (may be filled while streaming); t0, Z0 (Q, 3): first frame and its observations; mode: resample | shift | pull."""

    def __init__(self, net, device, tmpl, g, gf, t0, Z0, beta=0.25, mode="resample", seed=None, min_obs=10, gap=1.0):
        if len(tmpl) > QMAX:
            raise ValueError(f"hidden-state model supports at most {QMAX} particles, got {len(tmpl)}")
        if mode not in ("resample", "shift", "pull"):
            raise ValueError("mode must be resample, shift or pull")
        self.net, self.dev, self.tmpl, self.g, self.gf = net, device, np.asarray(tmpl, np.float64), g, gf
        self.beta, self.mode = float(beta), mode
        # Tail-fix gates (8 Dec 2026, studies/tail_fix.py): without them the model blew up ~1 in 10 garments (up to 3x
        # error) - every blow-up began when the tracker had (almost) no observed points and the model, with no anchor,
        # proposed large moves every frame. min_obs: skip the model on frames with fewer used observations;
        # gap: skip points the model would move more than this (particle spacings) in one frame. None / 0 disables.
        self.min_obs = int(min_obs or 0); self.gap = float(gap) if gap else np.inf
        self.last = np.asarray(Z0, np.float64).copy(); self.tlast = np.full(len(tmpl), float(t0))
        self.rng = np.random.default_rng(int(t0) + len(tmpl) if seed is None else seed)
        # Layer-ambiguity score (C1, 8 Dec 2026): per particle, sqrt(trace) of the model's probability-weighted
        # covariance of its K hypotheses (filter units), for the hidden particles of the last call; NaN where not
        # computed (observed particles, or frames the min_obs gate skipped). Information only: it changes nothing.
        # Dev 70, real tracker: ranks bad hidden points (error > 1.5 spacings) with AUROC 0.82 / 0.83 vs 0.76 / 0.74
        # for the ensemble's own spread (studies/c1_confidence.py).
        self.ambiguity = np.full(len(tmpl), np.nan)

    def __call__(self, t, ens_h, vis, Zt):
        import torch
        Q = len(self.tmpl)
        lab = vis & np.isfinite(Zt[:, 0])
        self.ambiguity = np.full(Q, np.nan)
        if lab.sum() < self.min_obs:                              # no anchor: leave the filter alone this frame
            self.last = np.where(lab[:, None], Zt, self.last); self.tlast = np.where(lab, t, self.tlast)
            return ens_h
        node, hand, c = features(self.tmpl, np.nan_to_num(Zt), lab, self.last, t - self.tlast, self.g[t], self.gf[t])
        with torch.no_grad():
            NODE = np.zeros((1, QMAX, F_NODE), np.float32); NODE[0, :Q] = node
            MASK = np.zeros((1, QMAX), bool); MASK[0, :Q] = True
            P, lg = self.net(torch.from_numpy(NODE).to(self.dev), torch.from_numpy(hand[None]).to(self.dev),
                             torch.from_numpy(MASK).to(self.dev))
        H = P[0, :, :Q].cpu().numpy() + c                         # (K, Q, 3) absolute, filter frame
        hid = np.flatnonzero(~vis); Hh = H[:, hid]                # (K, h, 3)
        m = ens_h.mean(0); dev = ens_h - m
        b = self.beta
        pa = torch.softmax(lg[0], 0).cpu().numpy().astype(np.float64); pa /= pa.sum()     # read-only (no RNG)
        mh = np.einsum("k,kqi->qi", pa, Hh)
        self.ambiguity[hid] = np.sqrt(np.einsum("k,kqi->q", pa, (Hh - mh[None]) ** 2))
        if self.mode == "resample":
            pr = torch.softmax(lg[0], 0).cpu().numpy().astype(np.float64); pr /= pr.sum()
            k = self.rng.choice(len(pr), size=len(ens_h), p=pr)
            out = (1 - b) * ens_h + b * (Hh[k] + dev)
        elif self.mode == "shift":
            kb = ((m[None] - Hh) ** 2).sum(-1).sum(-1).argmin()
            out = ens_h + b * (Hh[kb] - m)
        else:                                                     # "pull" (6 Dec): collapses the spread; reference only
            k = ((ens_h[:, None] - Hh[None]) ** 2).sum(-1).sum(-1).argmin(1)
            out = (1 - b) * ens_h + b * Hh[k]
        if np.isfinite(self.gap):                                 # points the model would move too far: unchanged
            far = np.linalg.norm(out.mean(0) - m, axis=1) > self.gap
            out[:, far] = ens_h[:, far]
        self.last = np.where(lab[:, None], Zt, self.last); self.tlast = np.where(lab, t, self.tlast)
        return out
