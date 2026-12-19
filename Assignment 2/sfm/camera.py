"""Shared SIMPLE_RADIAL camera model (f, cx, cy, k1), same as COLMAP."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    width: int
    height: int
    f: float
    cx: float
    cy: float
    k1: float = 0.0

    @classmethod
    def default(cls, width, height, focal=None):
        f = focal if focal is not None else 1.2 * max(width, height)
        return cls(width, height, float(f), width / 2.0, height / 2.0)

    @property
    def K(self):
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])

    def distort(self, xn):
        """Normalized undistorted -> normalized distorted coordinates."""
        r2 = np.sum(xn ** 2, axis=-1, keepdims=True)
        return xn * (1.0 + self.k1 * r2)

    def to_pixels(self, xn):
        return self.f * self.distort(xn) + np.array([self.cx, self.cy])

    def to_normalized(self, uv, iters=10):
        """Pixels -> normalized undistorted coordinates (fixed-point inversion of k1)."""
        xd = (np.asarray(uv, dtype=np.float64) - np.array([self.cx, self.cy])) / self.f
        xn = xd.copy()
        if self.k1 != 0.0:
            for _ in range(iters):
                r2 = np.sum(xn ** 2, axis=-1, keepdims=True)
                xn = xd / (1.0 + self.k1 * r2)
        return xn
