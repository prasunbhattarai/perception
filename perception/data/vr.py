"""VR-Folding T-shirt subset (experiments/vrf_convert.py output), two hands as grippers."""
import numpy as np
from .episode import Episode, park
from ..paths import VR_DIR

R_OBS = 0.1


def load(split):
    d = np.load(VR_DIR / f"{split}.npz")
    return {k: d[k] for k in d.files}


def n_episodes(d):
    return len(d["X"])


def build(d, e, protocol, rng):
    """protocol 'start': nodes visible at frame 0; 'mid': start at 40% of the video."""
    X, L = d["X"][e].astype(np.float64), int(d["length"][e])
    t0 = 0 if protocol == "start" else int(0.4 * L)
    nodes = np.flatnonzero(d["vis"][e, t0])
    if len(nodes) < 10 or L - t0 < 6: return None
    Z = X[:L, nodes] + R_OBS * rng.standard_normal((L, len(nodes), 3))
    name = str(d["names"][e])
    return Episode(name=name, X=X[:L, nodes], V=d["vis"][e, :L][:, nodes], Z=Z,
                   g=park(d["gpos"][e], None, X[0])[:L], gf=d["gflag"][e, :L], t0=t0,
                   meta=dict(nodes=nodes, depth=_depth_camera(name, float(d["spacing"][e])), template=_template(d, e, nodes),
                             spacing_m=float(d["spacing"][e])))


def _template(d, e, nodes):
    """Garment template: the flat garment of frame 0 (known template), constraints between surface
    (geodesic) neighbours only; table at z = 30, gravity +z."""
    from ..filters.pbd import geodesic_template
    return geodesic_template(d["X"][e][0].astype(np.float64), d["geo"][e].astype(np.float64), nodes)


def _depth_camera(name, spacing):
    """Dense depth from the FULL garment mesh of the raw video, with the same normalisation as
    experiments/vrf_convert.py (divide by particle spacing; camera frame z = 30 - height)."""
    from ..paths import ROOT
    from .depth import DepthCamera
    for sub in ("videos", "videos_extra", "videos_more", "sim_garment"):
        f = ROOT / "data_dl" / "vrfolding" / sub / f"{name}.npz"
        if f.exists():
            break
    else:
        return None
    raw = np.load(f)
    V = raw["verts"].astype(np.float64)
    y_tab = V[..., 1].min(); cx, cz = V[0, :, 0].mean(), V[0, :, 2].mean()
    Vc = np.stack([(V[..., 0] - cx) / spacing, (V[..., 2] - cz) / spacing, 30.0 - (V[..., 1] - y_tab) / spacing], -1)
    return DepthCamera(lambda t: Vc[t], raw["faces"], name, samples=4)
