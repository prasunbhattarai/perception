"""Step 2f: coded-print cloth, in simulation. Does identity from the print remove the tracker problem?

The garment's OUTSIDE is printed with a grid of unique ArUco markers (OpenCV DICT_4X4_1000; front and back panels get
different IDs; 12 x 12 markers per panel, marker = 72% of its cell, ~2 particle spacings). The inside is unprinted.
Each STORED frame of the 70 dev garments is rendered at 1024 px (no tracking: every frame is decoded on its own), the
markers are detected (on the image and on its mirror, since a panel seen from outside can appear either way round),
and every tracked particle whose marker cell is detected is observed: its texture position mapped through the
marker's homography to the image, back-projected with the rendered depth. Identity is therefore never guessed; a
particle is observed only when its own marker is read.

The observations go into the filter through the same Replay model as the real trackers (tracker "coded"), paired
with: the simulated tracker (Step 0 reference) and real TAPNext++ + sceptical filter (best realistic so far).

Prediction (written 2 Dec 2026, before any run):
  - marker read rate on visible particles 40-70% (small markers, foreshortening, folds); near-zero wrong positions.
  - filter, face value: VR-mid 0.60-0.66 (close to or better than the simulated tracker 0.670 at current noise),
    VR start 0.55-0.60; clearly better than TAPNext++ + GRF (0.672 / 0.640).
Decision use: if coded cloth reaches the simulated-tracker level or better, a printed test cloth becomes the SDK's
high-accuracy mode and the main lever on the observation side.

Usage: python -I studies/step2_coded.py build | run | table
"""
import dataclasses, glob, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import numpy as np
import cv2

CELLS = int(os.environ.get("CODED_CELLS", "12"))          # markers per panel side (12: ~2 spacings; 8: ~3 spacings)
OUT_DIR = os.path.join(ROOT, "studies", "results", f"step2_coded{'' if CELLS == 12 else CELLS}")
OUT = os.path.join(ROOT, "studies", "results", f"step2_coded{'' if CELLS == 12 else CELLS}.json")
PANEL, MARK, SIZE = 2048, 0.72, 1024
GOOD = 1.0
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)


def make_coded_texture():
    """Atlas (PANEL, 2*PANEL, 3) in [0,1] (left = front panel, right = back) and id -> canonical corners (4,2) as
    (col, row) texels in ArUco order (TL, TR, BR, BL of the marker image)."""
    tex = np.full((PANEL, 2 * PANEL), 0.86)
    c = PANEL / CELLS; side = int(round(MARK * c)); table = {}
    for p in range(2):
        for i in range(CELLS):
            for j in range(CELLS):
                mid = p * CELLS * CELLS + i * CELLS + j
                r0 = int(round(i * c + (c - side) / 2)); c0 = int(round(p * PANEL + j * c + (c - side) / 2))
                tex[r0:r0 + side, c0:c0 + side] = 0.05 + 0.9 * (cv2.aruco.generateImageMarker(DICT, mid, side) / 255.0)
                table[mid] = np.array([[c0, r0], [c0 + side, r0], [c0 + side, r0 + side], [c0, r0 + side]], np.float32)
    return np.repeat(tex[..., None], 3, -1), table


def particle_texels(V0, pidx, panel_of_node):
    """Texel (col, row) and marker id of each tracked particle (same uv map as the renderer)."""
    from step2_render import uv_frame
    lo, span = uv_frame(V0)
    uv = (V0[pidx, :2] - lo) / span + 0.02
    col = (uv[:, 0] + panel_of_node) / 2.0 * (2 * PANEL); row = (1.0 - uv[:, 1]) * PANEL
    c = PANEL / CELLS
    j = np.clip(((col - panel_of_node * PANEL) // c).astype(int), 0, CELLS - 1); i = np.clip((row // c).astype(int), 0, CELLS - 1)
    return np.c_[col, row].astype(np.float32), panel_of_node * CELLS * CELLS + i * CELLS + j


def detect(rgb):
    """id -> image corners (4,2), from the image and from its mirror (a printed panel may be seen either way round)."""
    det = cv2.aruco.ArucoDetector(DICT, cv2.aruco.DetectorParameters())
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); W = g.shape[1]; out = {}
    for mirror in (False, True):
        cs, ids, _ = det.detectMarkers(cv2.flip(g, 1) if mirror else g)
        if ids is None:
            continue
        for cc, mid in zip(cs, ids.ravel()):
            cc = cc[0].copy()
            if mirror:
                cc[:, 0] = W - 1 - cc[:, 0]
            out.setdefault(int(mid), cc)
    return out


def garment(name, tex, table, inside):
    """Render stored frames at SIZE, decode, return per-frame observations of ALL 225 particles + ground truth."""
    from step2_render import load_mesh, uv_and_panels, Renderer, FOCAL, SIZE as S0
    import vrf_convert as vc
    Vc, F, grip, pidx, s = load_mesh(name)
    T = len(Vc)
    uvc, panel = uv_and_panels(Vc[0], F)
    fp = np.zeros(len(Vc[0])); cnt = np.zeros(len(Vc[0]))
    np.add.at(fp, F.ravel(), np.repeat(panel, 3)); np.add.at(cnt, F.ravel(), 1)
    pnode = (fp[pidx] / np.maximum(cnt[pidx], 1) > 0.5).astype(int)
    tx, mid = particle_texels(Vc[0], pidx, pnode)
    R = Renderer(SIZE); R.set_texture(tex); R.prog["inside_plain"].value = inside
    f = FOCAL * SIZE / S0
    gpos = [[Vc[t, grip[t, h]] for h in range(2) if grip[t, h] >= 0] for t in range(T)]
    vis = np.stack([vc.visibility_mesh(Vc[t], F, pidx, gpos[t]) for t in range(T)])
    P = np.full((T, len(pidx), 3), np.nan, np.float32); seen = np.zeros((T, len(pidx)), bool); nmark = []
    for t in range(T):
        rgb, dep = R.frame(Vc[t], F, uvc, gpos[t])
        found = detect(rgb); nmark.append(len(found))
        for m, cc in found.items():
            k = np.flatnonzero(mid == m)
            if not len(k) or m not in table:
                continue
            Hm = cv2.getPerspectiveTransform(table[m], cc.astype(np.float32))
            px = cv2.perspectiveTransform(tx[k][None], Hm)[0]
            u = np.round(px).astype(int); ok = (u >= 0).all(1) & (u < SIZE).all(1)
            z = np.full(len(k), np.inf); z[ok] = dep[u[ok, 1], u[ok, 0]]; ok &= np.isfinite(z)
            P[t, k[ok]] = np.c_[(px[ok] - SIZE / 2) * z[ok, None] / f, z[ok]]
            seen[t, k[ok]] = True
    return dict(P=P, seen=seen, vis=vis, X=Vc[:, pidx], nmark=np.array(nmark), T=T)


def choose_inside(tex, table):
    """Which facing is the unprinted inside: the one that lets the flat first frame be decoded (front panel up)."""
    d = np.load(os.path.join(ROOT, "experiments", "vr", "dev.npz")); name = str(d["names"][0])
    n = {s: int(garment(name, tex, table, s)["nmark"][0]) for s in (+1, -1)}
    print(f"markers read on the flat first frame: inside=front-facing {n[1]}, inside=back-facing {n[-1]}", flush=True)
    return max(n, key=n.get)


def cmd_build():
    os.makedirs(OUT_DIR, exist_ok=True)
    tex, table = make_coded_texture()
    inside = choose_inside(tex, table)
    d = np.load(os.path.join(ROOT, "experiments", "vr", "dev.npz"))
    names = [str(x) for x in d["names"]]; L = d["length"]
    for e, name in enumerate(names):
        if os.path.exists(os.path.join(OUT_DIR, f"{name}.json")):
            continue
        t1 = time.time(); g = garment(name, tex, table, inside)
        st = {}
        for prot in ("start", "mid"):
            t0 = 0 if prot == "start" else int(0.4 * int(L[e]))
            nodes = np.flatnonzero(g["vis"][t0])
            np.savez_compressed(os.path.join(OUT_DIR, f"coded__{name}__coded__{prot}_obs.npz"), P=g["P"][t0:, nodes],
                                vis=g["seen"][t0:, nodes], nodes_global=nodes, t0=t0)
            sl = slice(t0 + 1, g["T"]); V = g["vis"][sl][:, nodes]; S = g["seen"][sl][:, nodes]
            E = np.linalg.norm(g["P"][sl][:, nodes] - g["X"][sl][:, nodes], axis=-1)
            ev = []
            for j in range(len(nodes)):
                hid, last = 0, t0
                for k in range(t0 + 1, g["T"]):
                    if not g["vis"][k, nodes[j]]:
                        hid += 1; continue
                    if hid > 0:
                        w = [kk for kk in range(k, g["T"]) if g["vis"][kk, nodes[j]]][:3]
                        ok = any(g["seen"][kk, nodes[j]] and np.linalg.norm(g["P"][kk, nodes[j]] - g["X"][kk, nodes[j]]) < GOOD for kk in w)
                        ev.append((hid, bool(ok), float(np.linalg.norm(g["X"][k, nodes[j]] - g["X"][last, nodes[j]]))))
                    hid = 0; last = k
            st[prot] = dict(n_vis=int(V.sum()), n_hid=int((~V).sum()), n_read=int((V & S).sum()), n_read_hidden=int((~V & S).sum()),
                            n_bad=int((S & (E >= GOOD)).sum()), n_seen=int(S.sum()),
                            err=np.nanmedian(np.where(S, E, np.nan)).item() if S.any() else float("nan"), reid=ev)
        json.dump(dict(garment=name, markers_per_frame=float(g["nmark"].mean()), **st), open(os.path.join(OUT_DIR, f"{name}.json"), "w"))
        s0 = st["start"]
        print(f"{name}: markers/frame {g['nmark'].mean():.0f}  read {s0['n_read'] / max(s0['n_vis'], 1):.2f} of visible  "
              f"bad {s0['n_bad'] / max(s0['n_seen'], 1):.3f}  err {s0['err']:.3f}  ({time.time() - t1:.0f}s)", flush=True)


def configs():
    import step2_robust as SR, step0_reference as S0
    idx = {str(n): i for i, n in enumerate(np.load(os.path.join(ROOT, "experiments", "vr", "dev.npz"))["names"])}
    have = sorted(idx[os.path.basename(f)[:-5]] for f in glob.glob(os.path.join(OUT_DIR, "Tshirt_*.json")))
    out = []
    for ds, tag, ref, face, grf in SR.configs("pattern"):
        if tag != "GRF":
            continue
        sim = [c for d_, m_, n_, c in S0.configs() if d_ == ds and m_.startswith("more data") and n_ == "noise current"][0]
        q, b = sim.q, sim.hetero_b                                           # current noise (best with GRF)
        tap = dataclasses.replace(grf, q=q, hetero_b=b, name=f"s1b_ref_current_{ds}") if ds == "vr_mid" else grf
        if ds == "vr_start":
            tap = grf                                                        # stored GRF run is at current noise
        op = dict(tracker="coded", texture="coded", dir=OUT_DIR)
        face_c = dataclasses.replace(sim, name=f"s2cod{CELLS}_face_{ds}", episodes=have, obs_model="replay", obs_params=op)
        grf_c = dataclasses.replace(sim, name=f"s2cod{CELLS}_grf_{ds}", episodes=have, obs_model="replay", r_obs=0.2,
                                    obs_params={**op, "gate_k": 3.0, "front": 0.5})
        out.append((ds, sim, tap, face_c, grf_c))
    return out


def cmd_run():
    from perception.harness.runner import run
    from perception.harness import store
    for ds, sim, tap, face_c, grf_c in configs():
        for cfg in (face_c, grf_c):
            d = store.run_dir(cfg)
            if (d / "meta.json").exists():
                continue
            t0 = time.time(); rows, _, _ = run(cfg, resume_dir=d); store.finalize(cfg, d, rows)
            print(f"done {cfg.name} median hid={np.median([r['err_hidden'] for r in rows]):.4f} n={len(rows)} ({time.time() - t0:.0f}s)", flush=True)


def cmd_table():
    from scipy.stats import wilcoxon
    import phase4_pilot as P
    res = {}
    J = [json.load(open(f)) for f in glob.glob(os.path.join(OUT_DIR, "Tshirt_*.json"))]
    for prot in ("start", "mid"):
        sm = lambda k: sum(j[prot][k] for j in J)
        ev = [e for j in J for e in j[prot]["reid"]]; mv = [e for e in ev if e[2] >= GOOD]
        r = dict(garments=len(J), read_of_visible=sm("n_read") / max(sm("n_vis"), 1), claims_on_hidden=sm("n_read_hidden") / max(sm("n_hid"), 1),
                 bad_of_observations=sm("n_bad") / max(sm("n_seen"), 1), err_median=float(np.median([j[prot]["err"] for j in J])),
                 reid_all=float(np.mean([e[1] for e in ev])) if ev else float("nan"),
                 reid_moved=float(np.mean([e[1] for e in mv])) if mv else float("nan"), n_moved=len(mv),
                 markers_per_frame=float(np.mean([j["markers_per_frame"] for j in J])))
        res.setdefault("decode", {})[prot] = r
        print(f"decode {prot:5s}: read {r['read_of_visible']:.2f} of visible particles, wrong position {r['bad_of_observations']:.3f}, "
              f"claims on hidden {r['claims_on_hidden']:.3f}, err {r['err_median']:.3f}, re-ID all {r['reid_all']:.2f}, "
              f"moved {r['reid_moved']:.2f} (n={r['n_moved']}), markers/frame {r['markers_per_frame']:.0f}")
    for ds, sim, tap, face_c, grf_c in configs():
        ls = {k: P.load(c) for k, c in (("sim", sim), ("tap", tap), ("face", face_c), ("grf", grf_c))}
        if ls["face"] is None:
            continue
        per = {k: {r["episode"]: r for r in v[0]} for k, v in ls.items() if v is not None}
        k = sorted(set.intersection(*[set(p) for p in per.values()]))
        med = lambda key: float(np.median([per[key][e]["err_hidden"] for e in k]))
        cov = lambda key: float(np.nanmean([per[key][e]["cover95"] for e in k]))
        row = {key: dict(median=med(key), truth_cover=cov(key)) for key in per}
        for key in ("face", "grf"):
            a = np.array([per[key][e]["err_hidden"] for e in k])
            for other in ("sim", "tap"):
                b = np.array([per[other][e]["err_hidden"] for e in k])
                row[key][f"vs_{other}"] = float(np.median(a) / np.median(b) - 1); row[key][f"wins_vs_{other}"] = float(np.mean(a < b))
                row[key][f"p_vs_{other}"] = float(wilcoxon(a, b).pvalue)
        res.setdefault("filter", {})[ds] = dict(n=len(k), **row)
        print(f"{ds:8s} n={len(k)}  simulated {row['sim']['median']:.4f}  TAPNext++ GRF {row['tap']['median']:.4f}  "
              f"coded face {row['face']['median']:.4f} ({row['face']['vs_sim'] * 100:+.1f}% vs sim, {row['face']['vs_tap'] * 100:+.1f}% vs TAPNext++, "
              f"wins {row['face']['wins_vs_tap']:.0%} p={row['face']['p_vs_tap']:.2g})  coded GRF {row['grf']['median']:.4f} "
              f"({row['grf']['vs_sim'] * 100:+.1f}% vs sim, {row['grf']['vs_tap'] * 100:+.1f}% vs TAPNext++)  truth cover: "
              + " ".join(f"{key} {row[key]['truth_cover']:.2f}" for key in ("sim", "tap", "face", "grf")))
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    {"build": cmd_build, "run": cmd_run, "table": cmd_table}[sys.argv[1]]()
