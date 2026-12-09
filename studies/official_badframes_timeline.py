"""9 Dec 2026: is the bad-frame error made DURING a fold (while a hand moves the cloth, then frozen in) or does it
grow AFTER release? Uses studies/results/official_badframes.npz (no re-run). Moving frames only.
For each garment: last hand-held moving frame = 'release'. Compares errors at release vs after, and where the
first >= 5 cm frame falls. Usage: python -I studies/official_badframes_timeline.py
"""
import json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
z = np.load(os.path.join(ROOT, "studies", "results", "official_badframes.npz")); R = z["rows"]; names = z["names"]
C = {c: i for i, c in enumerate(z["cols"])}; out = {}
for pi, ds in enumerate(("start", "mid")):
    a = R[R[:, C["prot"]] == pi]; bad = a[:, C["err"]] >= 5
    hand = a[:, C["hand"]] > 0
    print(f"\n=== {ds}: bad frames with a hand holding the cloth {np.mean(hand[bad]):.0%} (all frames {hand.mean():.0%})")
    ge = a[:, C["e"]].astype(int); per = sorted({e: bad[ge == e].sum() for e in np.unique(ge)}.items(), key=lambda kv: -kv[1])
    rows = []
    for e, nb in per[:10]:
        g = a[ge == e]; g = g[np.argsort(g[:, C["t"]])]
        h = g[:, C["hand"]] > 0; err = g[:, C["err"]]; eh = g[:, C["err_hid"]]; wl = g[:, C["wrong_layer"]]
        rel = np.flatnonzero(h)[-1] if h.any() else -1
        first_bad = int(np.flatnonzero(err >= 5)[0])
        # error at release (mean of the 3 frames up to release) vs mean after release
        at = err[max(rel - 2, 0):rel + 1].mean() if rel >= 0 else np.nan
        after = err[rel + 1:].mean() if rel + 1 < len(err) else np.nan
        wl_at = wl[max(rel - 2, 0):rel + 1].mean() if rel >= 0 else np.nan
        wl_after = wl[rel + 1:].mean() if rel + 1 < len(err) else np.nan
        bad_after = float(np.mean(np.arange(len(err))[err >= 5] > rel))
        rows.append(dict(garment=str(names[e]), moving=len(g), bad=int(nb), release_idx=int(rel), first_bad_idx=first_bad,
                         err_at_release=float(at), err_after=float(after), wl_at_release=float(wl_at), wl_after=float(wl_after),
                         share_bad_after_release=bad_after, hidden_err_first=float(np.nanmean(eh[:5])), hidden_err_last=float(np.nanmean(eh[-5:]))))
        r = rows[-1]
        print(f"  {r['garment']}: {r['bad']}/{r['moving']} bad; release at frame {rel}, first bad at {first_bad}; "
              f"err at release {at:.1f} cm -> after {after:.1f}; wrong layer {wl_at:.0%} -> {wl_after:.0%}; bad after release {bad_after:.0%}")
        # compact timeline: err per frame, '*' marks hand-held
        print("    " + " ".join(f"{x:.0f}{'*' if hh else ''}" for x, hh in zip(err, h)))
    out[ds] = dict(bad_with_hand=float(np.mean(hand[bad])), garments=rows)
json.dump(out, open(os.path.join(ROOT, "studies", "results", "official_badframes_timeline.json"), "w"), indent=1)
