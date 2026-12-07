"""Physical / bookkeeping validation of generated cloth episodes BEFORE anything trains on them (6 Dec: 312 episodes
were wasted because the front/back panels were never sewn and nothing checked it).

Run on sim episodes (studies/crumple_sim.py output) and, for reference, on real VR-Folding flattening clips.
Every episode gets PASS/FAIL per check; thresholds are set here, before looking at the new data:

  1 seam      seam gap between mesh pieces (pairs within 0.4 cm in the rest shape): p95 <= 1.0 cm, max <= 5 cm
              (real flattening: p95 0.3 cm, max 14.8 cm over a whole clip)
  2 stretch   edge length / flat length: p99 <= 1.5 and max <= 6 over the whole clip
  3 sane      no NaN/inf; no vertex below the table by more than 0.5 cm
  4 lifted    at the top of the lift every vertex >= 2 cm above the table
  5 reverse   frames after n_fwd are exactly the lift frames played backwards; grip likewise
  6 grip      grip ids in range; whenever the garment hangs (lowest point > 2 cm) the gripped vertex is within 3 cm
              of the top 2% of heights (it is the hand)
  7 convert   after vrf_convert: no NaN, <= 10% of frames with no visible point (real clips have some: the virtual
              camera sits 30 spacings = 66-111 cm up and real cloth goes above it), spacing within the real range,
              geodesic finite share >= 99% (sewn mesh)
  8 drape     reported only (no pass/fail): hanging height span at the top of the lift vs real hanging frames
  9 camera    max cloth height <= 118 cm (virtual camera ~96-134 cm up; real max 115 cm)
  10 lowered  the hand let go of the hanging shirt <= 15 cm above the table (it was dropping it from ~28 cm)
  (seam pairs = exact seams only, mesh_weld 0.05 cm; reverse must end at the still pile with no grip)

Usage: python -I studies/sim_validate.py <glob of raw sim episodes> [n_real=20]
"""
import glob, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
FLAT = os.path.join(ROOT, "data_dl", "vrflattening", "videos")


def edges(F):
    return np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)


def seam_pairs(V0, F):
    import mesh_weld as MW                       # exact seams only (0.05 cm); 0.4 cm also caught non-seam pairs (review)
    keep, inv = MW.weld_map(V0, F, MW.WELD_M)
    grp = {}
    for i, r in enumerate(inv):
        grp.setdefault(r, []).append(i)
    return np.array([(g[0], x) for g in grp.values() if len(g) > 1 for x in g[1:]], int).reshape(-1, 2)


def flat_ref(d, F):
    """Flat reference shape: sim episodes store their source garment (folding rest = frame 0 of its folding video);
    real clips use their own last frame."""
    import garment_sim as GS
    if "source" in d and str(d["source"]).startswith("Tshirt_") and not str(d["source"]).endswith(".npz"):
        return GS.load_rest(str(d["source"]))[0]
    return d["verts"][-1]


def check_episode(fn, real=False):
    d = np.load(fn); V = d["verts"].astype(np.float64); F = d["faces"]; G = d["grip"]; T, n = V.shape[:2]
    out = {}
    tab = 0.0 if not real else V[..., 1].min()
    # 3 sane
    out["sane"] = bool(np.isfinite(V).all() and (V[..., 1] - tab).min() > -0.005)
    # 1 seam
    P = seam_pairs(flat_ref(d, F), F)
    gap = np.linalg.norm(V[:, P[:, 0]] - V[:, P[:, 1]], axis=2) * 100 if len(P) else np.zeros((T, 1))
    out["seam_p95"], out["seam_max"] = float(np.percentile(gap, 95)), float(gap.max())
    out["seam"] = out["seam_p95"] <= 1.0 and out["seam_max"] <= 5.0 and len(P) > 50
    # 2 stretch
    E = edges(F); Vf = flat_ref(d, F)
    L0 = np.maximum(np.linalg.norm(Vf[E[:, 0]] - Vf[E[:, 1]], axis=1), 1e-9)
    S = np.linalg.norm(V[:, E[:, 0]] - V[:, E[:, 1]], axis=2) / L0
    out["stretch_p99"], out["stretch_max"] = float(np.percentile(S, 99)), float(S.max())
    out["stretch"] = out["stretch_p99"] <= 1.5 and out["stretch_max"] <= 6.0
    out["squash_p1"] = float(np.percentile(S, 1))                       # reported: collapsed / inverted cloth
    # 9 camera: every point below the virtual camera (it sits ~96-134 cm up); real max height 106 cm median / 115 max
    out["max_height_cm"] = float((V[..., 1] - tab).max() * 100)
    out["camera"] = out["max_height_cm"] <= 118.0
    # 6 grip
    ok = bool(((G >= -1) & (G < n)).all()); low = (V[..., 1].min(1) - tab) * 100
    for t in np.flatnonzero((G >= 0).any(1) & (low > 2)):               # hanging in the air: the hand is at the top
        for g in G[t]:
            if g >= 0:
                ok &= bool(V[t, g, 1] >= np.percentile(V[t, :, 1], 98) - 0.03)
    out["grip"] = ok
    if not real:
        nf, il = int(d["n_fwd"]), int(d["i_lift"])
        # 4 lifted
        top = V[nf - 1]; out["lowest_top_cm"] = float((top[:, 1] - tab).min() * 100)
        out["lifted"] = bool(d["fully_lifted"]) and out["lowest_top_cm"] >= 2.0
        # 5 reverse
        rev = V[nf:]; want = V[il - 1:nf][::-1][1:]                      # reverse runs back to the still pile
        out["reverse"] = bool(len(rev) == len(want) and np.array_equal(rev, want) and np.array_equal(G[nf:], G[il - 1:nf][::-1][1:])
                              and (G[-1] < 0).all())
        # 10 lowered: the hand really put the shirt down (review: it used to stop at ~28 cm and drop it)
        out["release_cm"] = float(d["release_cm"]) if "release_cm" in d else np.nan
        out["lowered"] = bool(out["release_cm"] <= 15.0)
        out["drape_span_cm"] = float((top[:, 1].max() - top[:, 1].min()) * 100)
    else:
        held = (G >= 0).any(1); low = (V[..., 1].min(1) - tab) * 100
        hang = np.flatnonzero(held & (low > 2))
        out["drape_span_cm"] = float(np.median([(V[t, :, 1].max() - V[t, :, 1].min()) * 100 for t in hang])) if len(hang) else np.nan
    # 7 convert
    import vrf_convert as VC
    e = VC.convert_video(fn, 225)
    out["spacing"] = float(e["spacing"]); out["vis_mean"] = float(e["vis"].mean())
    out["geo_finite"] = float(np.isfinite(e["geo"]).mean())
    out["empty_frames"] = float((~e["vis"].any(1)).mean())     # real flattening also has a few (cloth above the camera)
    out["convert_ok"] = bool(np.isfinite(e["X"]).all() and out["empty_frames"] <= 0.10 and out["geo_finite"] >= 0.99)
    return out


def main(pattern, n_real=20):
    rng = np.random.default_rng(0)
    real_files = sorted(glob.glob(os.path.join(FLAT, "*.npz")))
    real_files = [real_files[i] for i in rng.choice(len(real_files), min(n_real, len(real_files)), replace=False)]
    R = [check_episode(f, real=True) for f in real_files]
    sp = np.array([r["spacing"] for r in R]); lo, hi = np.percentile(sp, [2.5, 97.5])
    print(f"REAL flattening ({len(R)} clips): seam p95 {np.median([r['seam_p95'] for r in R]):.2f} cm (max {max(r['seam_max'] for r in R):.1f}), "
          f"stretch p99 {np.median([r['stretch_p99'] for r in R]):.2f} (max {max(r['stretch_max'] for r in R):.1f}), "
          f"visible {np.mean([r['vis_mean'] for r in R]):.2f}, spacing {lo:.4f}-{hi:.4f} m, max height median {np.median([r['max_height_cm'] for r in R]):.0f} cm, "
          f"squash p1 {np.median([r['squash_p1'] for r in R]):.2f}, hanging span median "
          f"{np.nanmedian([r['drape_span_cm'] for r in R]):.0f} cm, geo finite {np.mean([r['geo_finite'] for r in R]):.2f}", flush=True)
    files = sorted(glob.glob(pattern)); keys = ["sane", "seam", "stretch", "lifted", "reverse", "grip", "convert_ok", "spacing_ok", "camera", "lowered"]
    fails = {k: 0 for k in keys}; rows = []
    for f in files:
        o = check_episode(f); o["spacing_ok"] = bool(lo * 0.8 <= o["spacing"] <= hi * 1.25); rows.append(o)
        bad = [k for k in keys if not o[k]]
        for k in bad: fails[k] += 1
        print(f"  {os.path.basename(f)[:34]:34s} {'PASS' if not bad else 'FAIL ' + ','.join(bad)} | seam p95 {o['seam_p95']:.2f} | "
              f"stretch p99/max {o['stretch_p99']:.2f}/{o['stretch_max']:.1f} | lowest at top {o['lowest_top_cm']:.1f} cm | "
              f"visible {o['vis_mean']:.2f} | span {o['drape_span_cm']:.0f} cm | max h {o['max_height_cm']:.0f} | release {o['release_cm']:.0f} cm | squash p1 {o['squash_p1']:.2f}", flush=True)
    n_ok = sum(all(o[k] for k in keys) for o in rows)
    print(f"SIM: {n_ok}/{len(rows)} episodes pass every check; failures per check: {fails}", flush=True)
    print(f"SIM visible {np.mean([o['vis_mean'] for o in rows]):.2f}, hanging span at top median {np.median([o['drape_span_cm'] for o in rows]):.0f} cm", flush=True)
    return rows


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20)
