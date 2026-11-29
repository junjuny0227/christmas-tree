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
BOW_OUTLINE = np.array([170, 20, 55])  # a deeper red, not black
OVERALLS = np.array([70, 120, 230])
SHIRT = np.array([235, 30, 60])

# head proportions (before scaling): wide oval, as in the character design
HEAD_R = np.array([0.22, 0.165, 0.17])
BODY_R = np.array([0.12, 0.11, 0.1])
BODY_Y = 0.11
HEAD_Y = BODY_Y + BODY_R[1] + HEAD_R[1] * 0.8


# Hello Kitty's bow, in bow-local units (scaled by ``size``)
BOW_W, BOW_H = 0.15, 0.09          # half width / half height of a lobe at its outer end
KNOT_X, KNOT_Y = 0.034, 0.044      # knot half axes
OUTLINE = 0.016                    # dark rim; the character is drawn with outlines


def _bow_shape(x: Array, y: Array, inset: float = 0.0) -> tuple[Array, Array]:
    """(lobe, knot) masks of the bow silhouette, shrunk by ``inset``."""
    ax = np.abs(x)
    w, h = BOW_W - inset, BOW_H - inset
    flare = np.clip((ax - KNOT_X) / (w - KNOT_X), 0, 1)
    half_h = h * (0.34 + 0.66 * flare**0.45) - inset * 0.5 * (1 - flare)
    round_end = ((ax - (w - h)) / h) ** 2 + (y / h) ** 2 < 1
    lobe = (ax > KNOT_X * 0.5) & (np.abs(y) < half_h) & ((ax < w - h) | round_end)
    kx, ky = KNOT_X - inset * 0.6, KNOT_Y - inset * 0.6
    knot = (x / kx) ** 2 + (y / ky) ** 2 < 1
    return lobe, knot


def bow(rng: np.random.Generator, size: float = 1.0, n: int = 2600,
        depth: float = 1.0, tilt: float = 0.0) -> tuple[Array, Array, Array]:
    """Hello Kitty's bow, centred on the origin, facing +z.

    Two big rounded lobes pinched into an oval knot, with a dark outline like
    the character art. Drawn as a 2D silhouette extruded to a thin slab;
    normals bulge like a cushion so each lobe shades bright-to-dark.
    """
    xy = (rng.random((n * 3, 2)) * 2 - 1) * np.array([BOW_W, BOW_H])
    x, y = xy[:, 0], xy[:, 1]
    lobe, knot = _bow_shape(x, y)
    keep = lobe | knot
    x, y, knot = x[keep][:n], y[keep][:n], knot[keep][:n]
    inner_lobe, inner_knot = _bow_shape(x, y, inset=OUTLINE)
    # the knot sits on top of the lobes, so only its own rim is outlined there
    rim = np.where(knot, ~inner_knot, ~inner_lobe)

    lobe_cx = np.sign(x) * (BOW_W * 0.6)
    bulge_x = np.where(knot, x / KNOT_X, (x - lobe_cx) / (BOW_W * 0.5))
    bulge_y = np.where(knot, y / KNOT_Y, y / BOW_H)
    side = np.where(rng.random(len(x)) < 0.5, -1.0, 1.0)
    normals = np.stack([bulge_x * 0.5, bulge_y * 0.5, side], axis=1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    points = np.stack([x, y, side * 0.012 * depth + knot * 0.008], axis=1) * size
    colors = np.where(knot[:, None], BOW_KNOT, BOW).astype(float)
    colors[rim] = BOW_OUTLINE
    # Kitty wears it at an angle; positive tilt raises the local +x lobe
    return _tilt_z(points, tilt), _tilt_z(normals, tilt), colors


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
    bow_p, bow_n, bow_c = bow(rng, size=0.95, n=2400, tilt=0.25)
    bow_p = bow_p + head_c + np.array([-0.12, HEAD_R[1] * 0.85, 0.06])
    pieces.append((bow_p, bow_n, bow_c))

    points = np.concatenate([p for p, _, _ in pieces]) * scale
    normals = np.concatenate([n for _, n, _ in pieces])
    colors = np.concatenate([c for _, _, c in pieces]).astype(float)
    return points, normals, colors


def _face_colors(local: Array) -> Array:
    """Paint eyes and nose onto the head (``local`` = offset from centre).

    Features are sized to 1-2 character cells at the default camera distance.
    Whiskers are deliberately left out: any line is at least one cell thick at
    this resolution, so they rendered as black bars across the face.
    """
    x, y, z = local[:, 0], local[:, 1], local[:, 2]
    colors = np.tile(WHITE, (len(local), 1)).astype(float)
    front = z > HEAD_R[2] * 0.25

    def oval(cx: float, cy: float, rx: float, ry: float) -> Array:
        return front & (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 1)

    eyes = oval(-0.09, -0.005, 0.014, 0.022) | oval(0.09, -0.005, 0.014, 0.022)
    nose = oval(0.0, -0.04, 0.02, 0.014)
    colors[eyes] = BLACK
    colors[nose] = NOSE
    return colors


def _tilt_z(points: Array, angle: float) -> Array:
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return points @ rot.T
