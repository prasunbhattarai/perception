"""Realistic dense depth observations for the simulator and VR-Folding.

A depth camera sees the WHOLE visible cloth surface, not just the tracked particles. Each frame
renders the true full cloth mesh from the shared top-down camera and adds per-pixel Gaussian
depth noise.

The noise generator is seeded from (episode name, frame) only. Every configuration therefore
gets an identical camera image (common random numbers), and the observation and filter random
streams are untouched, so the baseline results do not change.

Approximation: the robot arm or hand is not rendered into the image. Particles under an active
gripper or hand are exempt from the free-space and silhouette rules instead (enkf._arm_exempt).
"""
import zlib
import numpy as np
from .. import camera

DEPTH_NOISE = 0.1


class DepthCamera:
    def __init__(self, frames_fn, faces, name, noise=DEPTH_NOISE, samples=6):
        self.frames_fn, self.faces, self.noise, self.samples = frames_fn, faces, noise, samples
        self.code = zlib.crc32(name.encode()) & 0x7FFFFFFF
        self.cache = {}

    def __call__(self, t):
        """-> (D, nearest_cloth_index) for frame t; D is (IMG*IMG,) with inf where no cloth."""
        if t not in self.cache:
            D = camera.render_depth(self.frames_fn(t), self.faces, self.samples)
            rng = np.random.default_rng([self.code, int(t), 7])
            fin = np.isfinite(D)
            D[fin] += self.noise * rng.standard_normal(fin.sum())
            self.cache = {t: (D, camera.nearest_cloth_index(D))}       # keep only the current frame
        return self.cache[t]
