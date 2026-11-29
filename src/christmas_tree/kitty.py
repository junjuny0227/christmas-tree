"""Hello Kitty figures and bows as point clouds (for the ``kitty`` theme).

Everything is built in a local frame: standing on y=0, centred on x/z, face
looking towards +z. Callers rotate and place the result.
"""

from __future__ import annotations

import numpy as np

from . import geometry as g

Array = np.ndarray

WHITE = np.array([252, 252, 252])
BLACK = np.array([25, 20, 25])
NOSE = np.array([255, 205, 40])
BOW = np.array([235, 30, 60])
BOW_KNOT = np.array([200, 20, 50])
OVERALLS = np.array([70, 120, 230])
SHIRT = np.array([235, 30, 60])

# head proportions (before scaling): wide oval, as in the character design
HEAD_R = np.array([0.22, 0.165, 0.17])
BODY_R = np.array([0.12, 0.11, 0.1])
BODY_Y = 0.11
HEAD_Y = BODY_Y + BODY_R[1] + HEAD_R[1] * 0.8


def bow(rng: np.random.Generator, size: float = 1.0, n: int = 2600,
        depth: float = 1.0) -> tuple[Array, Array, Array]:
    """Kitty's bow: two lobes and a knot, centred on the origin, facing +z."""
    lobe = np.array([0.075, 0.06, 0.04 * depth]) * size
    parts = [
        g.ellipsoid((-0.07 * size, 0.0, 0.0), lobe, n * 2 // 5, rng),
        g.ellipsoid((0.07 * size, 0.0, 0.0), lobe, n * 2 // 5, rng),
        g.ellipsoid((0.0, 0.0, 0.01 * size), np.array([0.035, 0.035, 0.03 * depth]) * size,
                    n // 5, rng),
    ]
    points = np.concatenate([p for p, _ in parts])
    normals = np.concatenate([nrm for _, nrm in parts])
    colors = np.concatenate([np.tile(BOW, (len(parts[0][0]) * 2, 1)),
                             np.tile(BOW_KNOT, (len(parts[2][0]), 1))])
    return points, normals, colors


def hello_kitty(rng: np.random.Generator, scale: float = 1.0) -> tuple[Array, Array, Array]:
    """Sitting figure: overalls body, big oval head with face, ears and a bow."""
    pieces: list[tuple[Array, Array, Array]] = []

    body, body_n = g.ellipsoid((0.0, BODY_Y, 0.0), BODY_R, 3000, rng)
    shirt = body[:, 1] > BODY_Y + BODY_R[1] * 0.35
    pieces.append((body, body_n, np.where(shirt[:, None], SHIRT, OVERALLS)))

    for side in (-1, 1):  # paws / feet as small white blobs
        foot, foot_n = g.ellipsoid((side * 0.06, 0.025, 0.06), (0.045, 0.03, 0.05), 350, rng)
        pieces.append((foot, foot_n, np.tile(WHITE, (len(foot), 1))))

    head_c = np.array([0.0, HEAD_Y, 0.0])
    head, head_n = g.ellipsoid(head_c, HEAD_R, 9000, rng)
    pieces.append((head, head_n, _face_colors(head - head_c)))

    for side in (-1, 1):  # rounded triangular ears, tilted outwards
        ear_c = head_c + np.array([side * 0.13, HEAD_R[1] * 0.85, 0.0])
        ear, ear_n = g.ellipsoid((0.0, 0.0, 0.0), (0.06, 0.075, 0.045), 900, rng)
        ear = _tilt_z(ear, -side * 0.45) + ear_c
        pieces.append((ear, _tilt_z(ear_n, -side * 0.45), np.tile(WHITE, (len(ear), 1))))

    # her bow sits on her left ear, which is the viewer's right. Seen from the
    # front (+z) the viewer's right is local -x.
    bow_p, bow_n, bow_c = bow(rng, size=0.95, n=2400)
    bow_p = _tilt_z(bow_p, 0.25) + head_c + np.array([-0.12, HEAD_R[1] * 0.85, 0.06])
    pieces.append((bow_p, _tilt_z(bow_n, 0.25), bow_c))

    points = np.concatenate([p for p, _, _ in pieces]) * scale
    normals = np.concatenate([n for _, n, _ in pieces])
    colors = np.concatenate([c for _, _, c in pieces]).astype(float)
    return points, normals, colors


def _face_colors(local: Array) -> Array:
    """Paint eyes, nose and whiskers onto the head (``local`` = offset from centre)."""
    x, y, z = local[:, 0], local[:, 1], local[:, 2]
    colors = np.tile(WHITE, (len(local), 1)).astype(float)
    front = z > HEAD_R[2] * 0.25

    def oval(cx: float, cy: float, rx: float, ry: float) -> Array:
        return front & (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 1)

    eyes = oval(-0.08, 0.0, 0.024, 0.034) | oval(0.08, 0.0, 0.024, 0.034)
    nose = oval(0.0, -0.035, 0.026, 0.018)

    whiskers = np.zeros(len(local), dtype=bool)
    ax = np.abs(x)
    for y0, slope in ((-0.01, 0.18), (-0.035, 0.0), (-0.06, -0.18)):
        line_y = y0 + slope * (ax - 0.13)
        whiskers |= (ax > 0.13) & (ax < 0.215) & (np.abs(y - line_y) < 0.008) & (z > 0)

    colors[whiskers | eyes] = BLACK
    colors[nose] = NOSE
    return colors


def _tilt_z(points: Array, angle: float) -> Array:
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return points @ rot.T
