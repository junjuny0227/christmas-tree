"""Camera path shared by every front end: fly in, then orbit."""

from __future__ import annotations

import numpy as np

from .raster import Camera

INTRO_END = 2.8  # camera finishes flying in


def camera_at(t: float) -> Camera:
    p = min(max(t / INTRO_END, 0.0), 1.0)
    ease = p * p * (3 - 2 * p)
    return Camera(
        target=np.array([0.0, 1.04, 0.0]),
        distance=18.0 + (6.2 - 18.0) * ease,
        yaw=0.6 + 0.45 * t,
        pitch=0.2,
        focal=1.95,
    )
