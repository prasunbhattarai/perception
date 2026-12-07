"""Step 2a (NEXT_STEPS_PLAN.md): render VR-Folding garment videos as RGB + depth, so real point trackers can be
measured against mesh ground truth without hardware.

Geometry is identical to experiments/vrf_convert.py and the harness: units = particle spacing, top-down pinhole
camera at the origin looking down +z (x -> u, y -> v), table at z = 30, focal 140 px at 160 px (scaled to SIZE).
The 225 tracked particles are the same farthest-point samples (vrf_convert.fps, seed 0), and their visibility is the
same rule (vrf_convert.visibility_mesh: mesh z-buffer + a vertical "arm" cylinder above each gripped vertex).

Appearance:
  texture "pattern": a non-repeating multi-scale colour print; the front and back panels of the garment get
                     DIFFERENT regions of the print (panel = sign of the frame-0 face normal), so layers are not
                     identical by construction.
  texture "plain":   one fabric colour with faint fibre noise; only lighting/shading gives structure.
  hands: each gripping hand is a skin-coloured vertical cylinder (radius 1.2) from the gripped vertex up towards the
         camera, i.e. exactly the occluder the ground-truth visibility assumes.
Frame rate: VR-Folding stores every 5th recorded frame. With interp=5 the mesh is linearly interpolated so the video
has 4 extra frames between stored frames (like a 30 fps camera); scoring uses only the stored frames (index k*interp).

Limits (stated in the results): no motion blur, clean lighting, no sensor noise, simple hand proxies.
Usage (smoke test): python -I studies/step2_render.py <video_name> [pattern|plain]
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
import vrf_convert as vc
import cloth_sim as cs

SIZE = 512
FOCAL = cs.FOCAL * SIZE / cs.IMG
ARM_R = 1.2
SKIN = (0.87, 0.67, 0.55)


def raw_path(name):
    for sub in ("videos", "videos_extra", "videos_more"):
        f = os.path.join(ROOT, "data_dl", "vrfolding", sub, f"{name}.npz")
        if os.path.exists(f):
            return f
    raise FileNotFoundError(name)


def load_mesh(name):
    """Camera-frame vertices (T, V, 3) exactly as vrf_convert, faces, grips, particle ids, spacing."""
    d = np.load(raw_path(name)); V = d["verts"].astype(np.float64); F = d["faces"].astype(np.int64); grip = d["grip"]
    pidx = vc.fps(V[0], 225)
    s = np.median(cKDTree(V[0, pidx]).query(V[0, pidx], 2)[0][:, 1])
    y_tab = V[..., 1].min(); cx, cz = V[0, :, 0].mean(), V[0, :, 2].mean()
    Vc = np.stack([(V[..., 0] - cx) / s, (V[..., 2] - cz) / s, cs.Z_TABLE - (V[..., 1] - y_tab) / s], -1)
    return Vc, F, grip, pidx, s


def make_texture(kind, seed, size=1024):
    """Texture atlas (size, 2*size, 3) float in [0, 1]: left half = front panel, right half = back panel."""
    rng = np.random.default_rng(seed)
    H, W = size, 2 * size
    if kind == "plain":
        base = np.array([0.35, 0.47, 0.70])
        fib = gaussian_filter(rng.standard_normal((H, W)), 1.0); fib /= fib.std()
        return np.clip(base[None, None] * (1 + 0.03 * fib[..., None]), 0, 1)
    img = np.zeros((H, W, 3))
    for sig, amp in ((48, 1.0), (16, 0.8), (5, 0.6), (1.5, 0.35)):
        n = gaussian_filter(rng.standard_normal((H, W, 3)), (sig, sig, 0)); img += amp * n / n.std()
    img = 0.5 + 0.18 * img
    # sparse dark/bright dots: corner-like features (prints usually have some)
    for _ in range(4000):
        y, x = rng.integers(0, H), rng.integers(0, W); r = rng.integers(2, 7)
        img[max(0, y - r):y + r, max(0, x - r):x + r] = rng.random(3)
    return np.clip(img, 0, 1)


def uv_frame(V0):
    """The frame-0 xy -> uv map used for the texture: uv = (xy - lo) / span + 0.02."""
    xy = V0[:, :2]; lo, hi = xy.min(0), xy.max(0)
    return lo, (hi - lo).max() * 1.04


def uv_and_panels(V0, F):
    """Per-corner UVs (len(F)*3, 2) from the flat frame-0 garment; panel 0/1 by the sign of the face normal."""
    a, b, c = V0[F[:, 0]], V0[F[:, 1]], V0[F[:, 2]]
    n = np.cross(b - a, c - a)
    panel = (n[:, 2] > 0).astype(int)            # camera z points down: normal z < 0 faces the camera (front)
    xy = V0[:, :2]; lo, hi = xy.min(0), xy.max(0); span = (hi - lo).max() * 1.04
    uv = (xy - lo) / span + 0.02                 # in [0, 1]
    uvc = uv[F].reshape(-1, 2).copy()            # corners
    uvc[:, 0] = (uvc[:, 0] + np.repeat(panel, 3)) / 2.0      # atlas: front left, back right
    uvc[:, 1] = 1.0 - uvc[:, 1]
    return uvc, panel


def interp_frames(Vc, grip, k):
    """Linear interpolation: k-1 frames between stored frames. Grip of the earlier stored frame."""
    if k <= 1:
        return Vc, grip
    T = len(Vc); out, g = [], []
    for t in range(T - 1):
        for j in range(k):
            w = j / k; out.append((1 - w) * Vc[t] + w * Vc[t + 1]); g.append(grip[t])
    out.append(Vc[-1]); g.append(grip[-1])
    return np.stack(out), np.stack(g)


VS = """
#version 330
uniform float f, cx, cy, W, H, znear, zfar;
in vec3 pos; in vec3 nrm; in vec2 uv;
out vec3 vn; out vec2 vuv; out float vz;
void main() {
    float z = pos.z;
    float u = f * pos.x / z + cx, v = f * pos.y / z + cy;
    float zn = 2.0 * (z - znear) / (zfar - znear) - 1.0;
    gl_Position = vec4((2.0 * u / W - 1.0) * z, (1.0 - 2.0 * v / H) * z, zn * z, z);
    vn = nrm; vuv = uv; vz = z;
}
"""
FS = """
#version 330
uniform sampler2D tex; uniform int mode; uniform vec3 color; uniform vec3 L; uniform int inside_plain;
in vec3 vn; in vec2 vuv; in float vz;
layout(location = 0) out vec4 rgb; layout(location = 1) out float depth;
void main() {
    vec3 n = normalize(vn);
    float shade = 0.35 + 0.65 * abs(dot(n, L));        // two-sided Lambert + ambient
    vec3 a = (mode == 0) ? texture(tex, vuv).rgb : color;
    if (mode == 0 && inside_plain != 0 && (gl_FrontFacing ? 1 : -1) * inside_plain > 0) a = vec3(0.78, 0.77, 0.74);  // unprinted side
    rgb = vec4(a * shade, 1.0); depth = vz;
}
"""


def _vertex_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vnrm = np.zeros_like(V); np.add.at(vnrm, F.ravel(), np.repeat(n, 3, 0))
    return vnrm / (np.linalg.norm(vnrm, axis=1, keepdims=True) + 1e-12)


def _cylinder(g, r=ARM_R, top=0.5, k=24):
    """Vertical cylinder (camera z) from z=top down to the hand at g[2]-0.5: corner positions and normals."""
    a = np.linspace(0, 2 * np.pi, k + 1)
    ring = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], 1)
    P, N = [], []
    for i in range(k):
        p0, p1 = ring[i], ring[i + 1]
        quad = [(p0, top), (p1, top), (p1, g[2] - 0.5), (p0, top), (p1, g[2] - 0.5), (p0, g[2] - 0.5)]
        for q, z in quad:
            P.append([g[0] + r * q[0], g[1] + r * q[1], z]); N.append(q)
    return np.array(P), np.array(N)


class Renderer:
    """OpenGL (moderngl) renderer with the harness pinhole camera. The texture is uploaded once; per frame only the
    vertex buffer changes. (Open3D's offscreen renderer was tried first: it turns black after ~150 frames and
    crashes when a renderer is destroyed.)"""

    def __init__(self, size=SIZE):
        import moderngl
        self.size = size
        self.ctx = moderngl.create_standalone_context()
        self.prog = self.ctx.program(vertex_shader=VS, fragment_shader=FS)
        f = FOCAL * size / SIZE
        for k, v in dict(f=f, cx=size / 2, cy=size / 2, W=size, H=size, znear=0.1, zfar=60.0).items():
            self.prog[k].value = v
        L = np.array([0.3, 0.4, -1.0]); self.prog["L"].value = tuple(L / np.linalg.norm(L))
        self.prog["inside_plain"].value = 0          # +1 / -1: front-facing / back-facing triangles drawn unprinted
        self.col = self.ctx.texture((size, size), 4, dtype="f1")
        self.dep = self.ctx.texture((size, size), 1, dtype="f4")
        self.zb = self.ctx.depth_renderbuffer((size, size))
        self.fbo = self.ctx.framebuffer([self.col, self.dep], self.zb)
        self.tex = None

    def set_texture(self, tex):
        t = (np.clip(tex, 0, 1) * 255).astype(np.uint8)
        if self.tex is not None:
            self.tex.release()
        self.tex = self.ctx.texture((t.shape[1], t.shape[0]), 3, np.ascontiguousarray(t).tobytes())
        self.tex.build_mipmaps(); self.tex.repeat_x = self.tex.repeat_y = False

    def _draw(self, P, N, UV, mode, color=(0, 0, 0)):
        data = np.hstack([P, N, UV]).astype("f4")
        vbo = self.ctx.buffer(data.tobytes())
        vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 2f", "pos", "nrm", "uv")])
        self.prog["mode"].value = mode; self.prog["color"].value = tuple(color)
        vao.render(); vao.release(); vbo.release()

    def frame(self, V, F, uvc, grips):
        import moderngl
        self.fbo.use(); self.ctx.enable(moderngl.DEPTH_TEST); self.ctx.disable(moderngl.CULL_FACE)
        self.fbo.clear(0.92, 0.90, 0.86, 1.0, depth=1.0)
        self.dep.write(np.full((self.size, self.size), np.inf, "f4").tobytes())
        self.tex.use(0); self.prog["tex"].value = 0
        Vn = _vertex_normals(V, F)
        self._draw(V[F].reshape(-1, 3), Vn[F].reshape(-1, 3), uvc, 0)
        for g in grips:
            P, N = _cylinder(g); self._draw(P, N, np.zeros((len(P), 2)), 1, SKIN)
        rgb = np.frombuffer(self.col.read(), np.uint8).reshape(self.size, self.size, 4)[::-1, :, :3].copy()
        dep = np.frombuffer(self.dep.read(), np.float32).reshape(self.size, self.size)[::-1].copy()
        return rgb, dep


def render_video(name, texture="pattern", interp=5, size=SIZE):
    """Returns dict: rgb (T', H, W, 3) uint8, depth (T', H, W) float32 (inf = none), stored (indices of stored frames
    in the video), and ground truth on STORED frames: uv (T, 225, 2) pixels, vis (T, 225), X (T, 225, 3) camera frame,
    pidx, spacing, panel_of_node (225,)."""
    Vc, F, grip, pidx, s = load_mesh(name)
    T = len(Vc)
    gpos = [[Vc[t, grip[t, h]] for h in range(2) if grip[t, h] >= 0] for t in range(T)]
    vis = np.stack([vc.visibility_mesh(Vc[t], F, pidx, gpos[t]) for t in range(T)])
    X = Vc[:, pidx]
    f = FOCAL * size / SIZE
    uv = f * X[..., :2] / X[..., 2:3] + size / 2
    uvc, panel = uv_and_panels(Vc[0], F)
    seed = int.from_bytes(name.encode(), "little") % (2 ** 32)
    tex = make_texture(texture, seed)
    Vi, gi = interp_frames(Vc, grip, interp)
    R = Renderer(size); R.set_texture(tex)
    rgb = dep = None                       # preallocated (7 Dec): list + np.stack needed 2x memory on long clips
    for t in range(len(Vi)):
        g = [Vi[t, gi[t, h]] for h in range(2) if gi[t, h] >= 0]
        a, b = R.frame(Vi[t], F, uvc, g)
        if rgb is None:
            rgb = np.empty((len(Vi),) + a.shape, a.dtype); dep = np.empty((len(Vi),) + b.shape, np.float32)
        rgb[t] = a; dep[t] = b
    # panel of each tracked node: majority panel of its faces
    fp = np.zeros(len(Vc[0])); cnt = np.zeros(len(Vc[0]))
    np.add.at(fp, F.ravel(), np.repeat(panel, 3)); np.add.at(cnt, F.ravel(), 1)
    return dict(rgb=rgb, depth=dep, stored=np.arange(T) * max(interp, 1),
                uv=uv.astype(np.float32), vis=vis, X=X.astype(np.float32), pidx=pidx, spacing=s,
                panel_of_node=(fp[pidx] / np.maximum(cnt[pidx], 1) > 0.5).astype(int))


if __name__ == "__main__":
    import time, imageio
    name = sys.argv[1]; kind = sys.argv[2] if len(sys.argv) > 2 else "pattern"
    t0 = time.time(); v = render_video(name, kind)
    print(f"{name} {kind}: {len(v['rgb'])} frames ({len(v['stored'])} stored) in {time.time() - t0:.1f}s")
    # check: rendered depth at visible nodes equals their camera z (camera alignment)
    errs = []
    for k, t in enumerate(v["stored"]):
        u = np.round(v["uv"][k]).astype(int); ok = v["vis"][k] & (u >= 0).all(1) & (u < SIZE).all(1)
        d = v["depth"][t][u[ok, 1], u[ok, 0]]; errs.append(np.abs(d - v["X"][k, ok, 2]))
    e = np.concatenate(errs); fin = np.isfinite(e)
    print(f"alignment: visible-node depth error median {np.median(e[fin]):.3f} units, p95 {np.percentile(e[fin], 95):.3f}, "
          f"no-depth {1 - fin.mean():.3f}")
    out = os.path.join(os.environ.get("TMPDIR", "."), f"{name}_{kind}.mp4")
    imageio.mimwrite(out, v["rgb"], fps=30, quality=8); print("wrote", out)
