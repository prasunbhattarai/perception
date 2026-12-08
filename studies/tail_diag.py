"""8 Dec: why does the hidden-state model make some garments much worse? (heavy-tail finding, reports/HANDOFF.md 2b)

Reruns the worst-hurt DEV garments (TAPNext++ + sceptical, R + resample 0.5) and logs per frame, with the model:
  err_model / err_none   hidden-point error (spacings) of the ensemble mean, with vs without the model (same seeds)
  pmax                   model's top hypothesis probability
  hyp_spread             mean over hidden points of the spread (std) across the K hypotheses (spacings)
  pull_gap               mean distance between the ensemble mean and the probability-weighted hypothesis mean on hidden
                         points, before the update (spacings): how far the model wants to move the filter
  n_obs, frac_hidden     observed points used this frame; share hidden
Writes studies/results/tail_diag.json. Diagnostic only (dev, already used for selection; no test set touched).
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hidden_model as H

LOG = []
_orig = H.make_constrain


def make_constrain_logged(net, Xall, nodes, g, gf, t0, Z0, beta):
    import torch
    from perception.models.particleformer import DEV
    con = _orig(net, Xall, nodes, g, gf, t0, Z0, beta)
    tmpl = Xall[0, nodes]; st = dict(last=Z0.copy(), tlast=np.full(len(nodes), float(t0)))

    def wrapped(t, ens_h, vis, Zt):
        lab = vis & np.isfinite(Zt[:, 0])
        node, hand, c = H.features(tmpl, np.nan_to_num(Zt), lab, st["last"], t - st["tlast"], g[t], gf[t])
        with torch.no_grad():
            NODE = np.zeros((1, H.QMAX, H.F_NODE), np.float32); NODE[0, :len(nodes)] = node
            MASK = np.zeros((1, H.QMAX), bool); MASK[0, :len(nodes)] = True
            P, lg = net(torch.from_numpy(NODE).to(DEV), torch.from_numpy(hand[None]).to(DEV), torch.from_numpy(MASK).to(DEV))
        Hk = P[0, :, :len(nodes)].cpu().numpy() + c; pr = torch.softmax(lg[0], 0).cpu().numpy()
        hid = np.flatnonzero(~vis); Hh = Hk[:, hid]
        wmean = (pr[:, None, None] * Hh).sum(0)
        spread = np.sqrt((pr[:, None, None] * (Hh - wmean) ** 2).sum(0).sum(-1)).mean() if len(hid) else 0.0
        gap = np.linalg.norm(ens_h.mean(0) - wmean, axis=1).mean() if len(hid) else 0.0
        LOG.append(dict(t=int(t), pmax=float(pr.max()), hyp_spread=float(spread), pull_gap=float(gap), n_obs=int(lab.sum()),
                        frac_hidden=float(len(hid) / len(nodes))))
        st["last"] = np.where(lab[:, None], Zt, st["last"]); st["tlast"] = np.where(lab, t, st["tlast"])
        return con(t, ens_h, vis, Zt)
    return wrapped


def per_frame_err(rows_bench):
    return {(e, t): h for e, t, a, h in rows_bench}


def run_one(e, ds):
    H.PLUG_MODE = "resample"
    H.tracker_run(None, 0.0, ds, "TAPNext++ + sceptical", "dev", episodes=[e], name_extra="_taildiag")
    base = per_frame_err(H.BENCH.get("frames", []))
    LOG.clear(); H.make_constrain = make_constrain_logged
    try:
        H.tracker_run("R", 0.5, ds, "TAPNext++ + sceptical", "dev", episodes=[e], name_extra="_taildiag")
    finally:
        H.make_constrain = _orig
    mod = per_frame_err(H.BENCH.get("frames", []))
    out = []
    for r in LOG:
        k = (e, r["t"]); out.append(dict(**r, err_none_cm=base.get(k), err_model_cm=mod.get(k)))
    return out


if __name__ == "__main__":
    worst = {"vr_start": [35, 21, 12, 17, 10], "vr_mid": [17, 8, 36]}
    res = {}
    for ds, eps in worst.items():
        for e in eps:
            fr = run_one(e, ds); res[f"{ds}_{e}"] = fr
            f = [x for x in fr if x["err_model_cm"] is not None and x["err_none_cm"] is not None]
            if not f:
                continue
            d = np.array([x["err_model_cm"] - x["err_none_cm"] for x in f])
            k = int(np.argmax(d > 1.0)) if (d > 1.0).any() else -1
            print(f"{ds} ep {e}: frames {len(f)}, final hidden err none {f[-1]['err_none_cm']:.2f} vs model {f[-1]['err_model_cm']:.2f} cm; "
                  f"first frame model >1 cm worse: {f[k]['t'] if k >= 0 else '-'}", flush=True)
            for x in f[max(0, k - 2):k + 4] if k >= 0 else f[:3]:
                print(f"   t {x['t']:3d} none {x['err_none_cm']:.2f} model {x['err_model_cm']:.2f} cm | pmax {x['pmax']:.2f} spread {x['hyp_spread']:.2f} "
                      f"gap {x['pull_gap']:.2f} | obs {x['n_obs']} hidden {x['frac_hidden']:.0%}", flush=True)
            json.dump(res, open(os.path.join(H.ROOT, "studies", "results", "tail_diag.json"), "w"), indent=1)
