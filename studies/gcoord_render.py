"""Per-pixel garment-coordinate labels for a depth-only garment-position network (16 Dec 2026).

Renders, on the stored frames of a VR-Folding video, from the same pinhole camera as studies/step2_render.py:
  depth (T, S, S) float32, inf = nothing
  gc    (T, S, S, 3) float32: (u, v, panel) of the visible cloth surface, NaN where no cloth (background or arm)
        u, v = the frame-0 flat-layout coordinates in [0, 1] (the same map as the texture: uv_frame), panel 0 = front
        (faces the camera at frame 0), 1 = back. Arms are drawn (they occlude cloth) but get no label.
The canonical template is the garment's frame-0 mesh, which the tracking system is already given (template + init).
The network input must be depth (+ cloth mask) only: our tracker's texture encodes garment position.

Usage: python -I studies/gcoord_render.py check <video> [split]    (label validity check against particle truth)
"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); sys.path.insert(0, os.path.join(ROOT, "experiments"))

FS_GC = """
#version 330
uniform int mode;
in vec3 vn; in vec2 vuv; in float vz;
layout(location = 0) out vec4 gc; layout(location = 1) out float depth;
void main() {
    float keep = 0.0 * (vn.x + vz);                      // reference every input so no driver drops an attribute
    if (mode == 0) gc = vec4(vuv, 1.0, 1.0 + keep); else gc = vec4(0.0, 0.0, 0.0, keep);   // a = 1 marks cloth
    depth = vz;
}
"""


class GCRenderer:
    def __init__(self, size):
        import moderngl
        import step2_render as R
        self.size = size
        self.ctx = moderngl.create_standalone_context()
        self.prog = self.ctx.program(vertex_shader=R.VS, fragment_shader=FS_GC)
        f = R.FOCAL * size / R.SIZE
        for k, v in dict(f=f, cx=size / 2, cy=size / 2, W=size, H=size, znear=0.1, zfar=60.0).items():
            self.prog[k].value = v
        self.col = self.ctx.texture((size, size), 4, dtype="f4")
        self.dep = self.ctx.texture((size, size), 1, dtype="f4")
        self.zb = self.ctx.depth_renderbuffer((size, size))
        self.fbo = self.ctx.framebuffer([self.col, self.dep], self.zb)

    def _draw(self, P, N, UV, mode):
        data = np.hstack([P, N, UV]).astype("f4")
        vbo = self.ctx.buffer(data.tobytes())
        names = [n for n in ("pos", "nrm", "uv") if n in self.prog]          # a driver may drop unused inputs
        fmt = " ".join(f if n in names else f"{f[0]}x4" for n, f in (("pos", "3f"), ("nrm", "3f"), ("uv", "2f")))
        vao = self.ctx.vertex_array(self.prog, [(vbo, fmt, *names)])
        self.prog["mode"].value = mode; vao.render(); vao.release(); vbo.release()

    def frame(self, V, F, uvc, grips):
        import moderngl
        import step2_render as R
        self.fbo.use(); self.ctx.enable(moderngl.DEPTH_TEST); self.ctx.disable(moderngl.CULL_FACE)
        self.fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        self.dep.write(np.full((self.size, self.size), np.inf, "f4").tobytes())
        Vn = R._vertex_normals(V, F)
        self._draw(V[F].reshape(-1, 3), Vn[F].reshape(-1, 3), uvc, 0)
        for g in grips:
            P, N = R._cylinder(g); self._draw(P, N, np.zeros((len(P), 2)), 1)
        gc = np.frombuffer(self.col.read(), np.float32).reshape(self.size, self.size, 4)[::-1].copy()
        dep = np.frombuffer(self.dep.read(), np.float32).reshape(self.size, self.size)[::-1].copy()
        return gc, dep


def atlas_to_gc(gc4):
    """Atlas (u_atlas, v_atlas, 1, a) -> (u, v, panel) with NaN off-cloth. Inverse of uv_and_panels' atlas packing."""
    cloth = gc4[..., 3] > 0.5
    ua, va = gc4[..., 0], gc4[..., 1]
    panel = (ua >= 0.5).astype(np.float32)
    u = ua * 2.0 - panel; v = 1.0 - va
    out = np.stack([u, v, panel], -1).astype(np.float32)
    out[~cloth] = np.nan
    return out


def render_labels(name, size=256, frames=None):
    """Depth and garment coordinates on stored frames (no interpolation)."""
    import step2_render as R
    Vc, F, grip, pidx, s = R.load_mesh(name)
    uvc, panel = R.uv_and_panels(Vc[0], F)
    G = GCRenderer(size); T = len(Vc)
    ks = range(T) if frames is None else frames
    D, GC = [], []
    for t in ks:
        g = [Vc[t, grip[t, h]] for h in range(2) if grip[t, h] >= 0]
        gc4, dep = G.frame(Vc[t], F, uvc, g)
        D.append(dep); GC.append(atlas_to_gc(gc4))
    return np.stack(D), np.stack(GC), dict(Vc=Vc, F=F, pidx=pidx, s=s, panel_faces=panel)


def particle_gc(Vc, F, pidx):
    """(u, v, panel) of each particle from the frame-0 mesh (panel = majority of its faces)."""
    import step2_render as R
    lo, span = R.uv_frame(Vc[0])
    uv = (Vc[0][pidx, :2] - lo) / span + 0.02
    _, panel = R.uv_and_panels(Vc[0], F)
    fp = np.zeros(len(Vc[0])); cnt = np.zeros(len(Vc[0]))
    np.add.at(fp, F.ravel(), np.repeat(panel, 3)); np.add.at(cnt, F.ravel(), 1)
    return np.c_[uv, (fp[pidx] / np.maximum(cnt[pidx], 1) > 0.5).astype(float)], span


def cmd_check(name, split=None):
    """Look up the rendered label at each truly visible particle's projected pixel; compare with the particle's own
    garment coordinates (should agree to within pixel quantisation)."""
    import step2_render as R
    size = 256
    D, GC, m = render_labels(name, size)
    Vc, F, pidx, s = m["Vc"], m["F"], m["pidx"], m["s"]
    pg, span = particle_gc(Vc, F, pidx)
    vis = np.stack([R.vc.visibility_mesh(Vc[t], F, pidx,
                    [Vc[t, g] for g in R.load_mesh(name)[2][t] if g >= 0]) for t in range(len(Vc))])
    f = R.FOCAL * size / R.SIZE
    du, pan_ok, n = [], 0, 0
    for t in range(len(Vc)):
        X = Vc[t, pidx]; uv = f * X[:, :2] / X[:, 2:3] + size / 2; u = np.round(uv).astype(int)
        ok = vis[t] & (u >= 0).all(1) & (u < size).all(1)
        for i in np.flatnonzero(ok):
            lab = GC[t, u[i, 1], u[i, 0]]
            if not np.isfinite(lab).all():
                continue
            n += 1; pan_ok += int(lab[2] == pg[i, 2])
            if lab[2] == pg[i, 2]:
                du.append(np.linalg.norm(lab[:2] - pg[i, :2]) * span)         # Vc is in spacing units
    du = np.array(du)
    print(f"{name}: visible particle-pixels {n}, panel agrees {pan_ok/max(n,1):.1%}, layout distance (spacings) "
          f"median {np.median(du):.3f}, p95 {np.percentile(du,95):.3f}, max {du.max():.2f}; cloth pixels/frame "
          f"{np.isfinite(GC[...,0]).sum((1,2)).mean():.0f}; 1 spacing = {s*100:.2f} cm, layout span = {span:.1f} spacings")


if __name__ == "__main__":
    {"check": cmd_check}[sys.argv[1]](*sys.argv[2:])
