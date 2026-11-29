"""Usagi (the yellow rabbit from Chiikawa) as point clouds, for the ``usagi`` theme.

Local frame as in :mod:`kitty`: standing on y=0, centred on x/z, face
looking towards +z. Face details are sized to whole character cells (small
dot eyes, pink blush ovals); thin lines such as her eyebrows are left out
because they would render as cell-thick bars.
"""

from __future__ import annotations

import numpy as np

from . import geometry as g

Array = np.ndarray

FUR = np.array([250, 215, 105])
FUR_LIGHT = np.array([255, 238, 175])
EYE = np.array([30, 25, 20])
BLUSH = np.array([255, 135, 160])
TAIL = np.array([255, 255, 245])

HEAD_R = np.array([0.17, 0.145, 0.15])
BODY_R = np.array([0.13, 0.115, 0.115])
BODY_Y = 0.115
HEAD_Y = BODY_Y + BODY_R[1] + HEAD_R[1] * 0.55
EAR_R = np.array([0.036, 0.135, 0.03])


def figure(rng: np.random.Generator, scale: float = 1.0) -> tuple[Array, Array, Array]:
    """Chubby round body, round head with face, tall upright ears and a pom-pom tail."""
    pieces: list[tuple[Array, Array, Array]] = []

    body, body_n = g.ellipsoid((0.0, BODY_Y, 0.0), BODY_R, 3200, rng)
    belly = (body[:, 2] > BODY_R[2] * 0.45) & (body[:, 1] < BODY_Y + BODY_R[1] * 0.4)
    pieces.append((body, body_n, np.where(belly[:, None], FUR_LIGHT, FUR)))

    for side in (-1, 1):  # stubby arms
        arm, arm_n = g.ellipsoid((side * 0.12, BODY_Y + 0.03, 0.03), (0.04, 0.03, 0.035), 300, rng)
        pieces.append((arm, arm_n, np.tile(FUR, (len(arm), 1))))

    tail, tail_n = g.ellipsoid((0.0, BODY_Y - 0.02, -BODY_R[2]), (0.045, 0.045, 0.04), 400, rng)
    pieces.append((tail, tail_n, np.tile(TAIL, (len(tail), 1))))

    head_c = np.array([0.0, HEAD_Y, 0.0])
    head, head_n = g.ellipsoid(head_c, HEAD_R, 7500, rng)
    pieces.append((head, head_n, _face_colors(head - head_c)))

    for side in (-1, 1):  # tall ears, standing straight up, leaning out a touch
        ear, ear_n = g.ellipsoid((0.0, 0.0, 0.0), EAR_R, 1400, rng)
        tilt = -side * 0.12
        ear = g.rot_z(ear, tilt) + head_c + np.array([side * 0.07, HEAD_R[1] + EAR_R[1] * 0.8, 0.0])
        pieces.append((ear, g.rot_z(ear_n, tilt), np.tile(FUR, (len(ear), 1))))

    points = np.concatenate([p for p, _, _ in pieces]) * scale
    normals = np.concatenate([n for _, n, _ in pieces])
    colors = np.concatenate([c for _, _, c in pieces]).astype(float)
    return points, normals, colors


def badge(rng: np.random.Generator, size: float = 1.0, n: int = 6000) -> tuple[Array, Array, Array]:
    """Flat Usagi face with ears (for the tree top), centred on the face, facing +z.

    A 2D silhouette extruded to a thin slab, like :func:`kitty.bow`, so the
    scene can billboard it towards the camera.
    """
    hx, hy = HEAD_R[0], HEAD_R[1]
    ex, ey = EAR_R[0] * 1.1, EAR_R[1]
    box = np.array([hx, hy + ey * 2.1])
    xy = (rng.random((n * 3, 2)) * 2 - 1) * box
    x, y = xy[:, 0], xy[:, 1]
    head = (x / hx) ** 2 + (y / hy) ** 2 < 1
    ears = np.zeros(len(xy), dtype=bool)
    for side in (-1, 1):
        cx, cy = side * 0.07, hy + ey * 0.8
        ears |= ((x - cx) / ex) ** 2 + ((y - cy) / ey) ** 2 < 1
    keep = head | ears
    x, y, head = x[keep][:n], y[keep][:n], head[keep][:n]

    side = np.where(rng.random(len(x)) < 0.5, -1.0, 1.0)
    # cushion normals: the face and each ear bulge around their own centres
    ear_cx = np.sign(x) * 0.07
    bulge_x = np.where(head, x / hx, (x - ear_cx) / ex)
    bulge_y = np.where(head, y / hy, (y - (hy + ey * 0.8)) / ey)
    normals = np.stack([bulge_x * 0.45, bulge_y * 0.45, side], axis=1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    points = np.stack([x, y, side * 0.015], axis=1)
    local = np.stack([x, y, np.full(len(x), HEAD_R[2])], axis=1)  # treat the slab as the face
    colors = np.where(head[:, None], _face_colors(local, feature_scale=1.7), FUR)
    return points * size, normals, colors.astype(float)


def _face_colors(local: Array, feature_scale: float = 1.0) -> Array:
    """Dot eyes and pink blush on the front of the head (``local`` = offset from centre).

    ``feature_scale`` enlarges eyes and blush around their positions, so a
    smaller head on screen can still show them as whole character cells.
    """
    x, y, z = local[:, 0], local[:, 1], local[:, 2]
    colors = np.tile(FUR, (len(local), 1)).astype(float)
    front = z > HEAD_R[2] * 0.3

    def oval(cx: float, cy: float, rx: float, ry: float) -> Array:
        rx, ry = rx * feature_scale, ry * feature_scale
        return front & (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 1)

    colors[oval(-0.1, -0.04, 0.03, 0.017) | oval(0.1, -0.04, 0.03, 0.017)] = BLUSH
    colors[oval(-0.055, 0.0, 0.013, 0.02) | oval(0.055, 0.0, 0.013, 0.02)] = EYE
    return colors
