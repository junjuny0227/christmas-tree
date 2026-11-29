"""Usagi (the rabbit from Chiikawa) as point clouds, for the ``usagi`` theme.

Modelled on the official art: one round cream-coloured blob (head and body
are a single shape), two thin ears standing close together with pink
insides, tiny stub arms and feet, small dot eyes and pink blush low on the
face. Local frame as in :mod:`kitty`: standing on y=0, centred on x/z, face
looking towards +z. Thin line details (eyebrow arcs, mouth) are left out
because they would render as cell-thick bars.
"""

from __future__ import annotations

import numpy as np

from . import geometry as g

Array = np.ndarray

FUR = np.array([255, 236, 196])     # pale cream
EAR_INSIDE = np.array([255, 165, 180])
EYE = np.array([35, 25, 25])
BLUSH = np.array([255, 150, 165])

BLOB_R = np.array([0.2, 0.215, 0.18])
BLOB_Y = BLOB_R[1] + 0.02               # resting on its stub feet
EAR_R = np.array([0.03, 0.13, 0.024])
EAR_X = 0.058                           # close together, with a gap one cell wide
EAR_Y = BLOB_Y + BLOB_R[1] * 0.92 + EAR_R[1] * 0.85

# face features relative to the blob centre: (x, y, rx, ry). A character cell
# is about twice as tall as it is wide, so round eyes need rx > ry here.
EYES = [(-0.065, 0.025, 0.021, 0.017), (0.065, 0.025, 0.021, 0.017)]
CHEEKS = [(-0.125, -0.012, 0.034, 0.02), (0.125, -0.012, 0.034, 0.02)]


def figure(rng: np.random.Generator, scale: float = 1.0) -> tuple[Array, Array, Array]:
    pieces: list[tuple[Array, Array, Array]] = []

    centre = np.array([0.0, BLOB_Y, 0.0])
    blob, blob_n = g.ellipsoid(centre, BLOB_R, 11000, rng)
    # slightly pear-shaped: a touch wider towards the bottom
    blob[:, 0] *= 1 + 0.06 * np.clip(-(blob[:, 1] - BLOB_Y) / BLOB_R[1], 0, 1)
    pieces.append((blob, blob_n, _face_colors(blob - centre, feature_scale=1.3)))

    for side in (-1, 1):
        arm, arm_n = g.ellipsoid((side * 0.205, BLOB_Y - 0.03, 0.02), (0.04, 0.025, 0.03), 300, rng)
        foot, foot_n = g.ellipsoid((side * 0.06, 0.02, 0.06), (0.04, 0.025, 0.045), 300, rng)
        pieces += [(arm, arm_n, np.tile(FUR, (len(arm), 1))),
                   (foot, foot_n, np.tile(FUR, (len(foot), 1)))]

        ear_c = np.array([side * EAR_X, EAR_Y, 0.0])
        ear, ear_n = g.ellipsoid(ear_c, EAR_R, 1300, rng)
        pieces.append((ear, ear_n, _ear_colors(ear - ear_c)))

    points = np.concatenate([p for p, _, _ in pieces]) * scale
    normals = np.concatenate([n for _, n, _ in pieces])
    colors = np.concatenate([c for _, _, c in pieces]).astype(float)
    return points, normals, colors


def badge(rng: np.random.Generator, size: float = 1.0, n: int = 7000) -> tuple[Array, Array, Array]:
    """Flat front view of Usagi for the tree top: a thin slab facing +z,
    centred on the blob, with the same silhouette and face as :func:`figure`
    so the scene can billboard it."""
    bx, by = BLOB_R[0], BLOB_R[1]
    ear_cy = EAR_Y - BLOB_Y
    xy = rng.random((n * 3, 2)) * np.array([2 * bx, by + ear_cy + EAR_R[1]]) - np.array([bx, by])
    x, y = xy[:, 0], xy[:, 1]
    body = (x / bx) ** 2 + (y / by) ** 2 < 1
    ears = np.zeros(len(xy), dtype=bool)
    for side in (-1, 1):
        ears |= ((x - side * EAR_X) / EAR_R[0]) ** 2 + ((y - ear_cy) / EAR_R[1]) ** 2 < 1
    keep = body | ears
    x, y, body = x[keep][:n], y[keep][:n], body[keep][:n]

    side = np.where(rng.random(len(x)) < 0.5, -1.0, 1.0)
    # cushion normals so the round face shades softly towards its rim
    bulge = np.where(body[:, None], np.column_stack([x / bx, y / by]), 0.0)
    normals = np.column_stack([bulge * 0.5, side])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    face = _face_colors(np.column_stack([x, y, np.full(len(x), BLOB_R[2])]), feature_scale=1.4)
    ear_local = np.column_stack([x - np.sign(x) * EAR_X, y - ear_cy, np.full(len(x), EAR_R[2])])
    colors = np.where(body[:, None], face, _ear_colors(ear_local))
    points = np.column_stack([x, y, side * 0.015])
    return points * size, normals, colors.astype(float)


def _face_colors(local: Array, feature_scale: float = 1.0) -> Array:
    """Eyes and blush on the front of the blob (``local`` = offset from its centre).

    ``feature_scale`` enlarges features in place, so a smaller on-screen face
    can still show them as whole character cells.
    """
    x, y, z = local[:, 0], local[:, 1], local[:, 2]
    colors = np.tile(FUR, (len(local), 1)).astype(float)
    front = z > BLOB_R[2] * 0.35

    def ovals(specs) -> Array:
        hit = np.zeros(len(local), dtype=bool)
        for cx, cy, rx, ry in specs:
            rx, ry = rx * feature_scale, ry * feature_scale
            hit |= ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 1
        return front & hit

    colors[ovals(CHEEKS)] = BLUSH
    colors[ovals(EYES)] = EYE
    return colors


def _ear_colors(local: Array) -> Array:
    """Pink stripe down the inside (front) of an ear (``local`` = offset from its centre)."""
    x, y, z = local[:, 0], local[:, 1], local[:, 2]
    inside = (z > 0) & (np.abs(x) < EAR_R[0] * 0.5) & (np.abs(y) < EAR_R[1] * 0.75)
    return np.where(inside[:, None], EAR_INSIDE, FUR).astype(float)
