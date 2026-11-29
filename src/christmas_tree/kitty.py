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
BOW_FOLD = np.array([150, 10, 40])
OVERALLS = np.array([70, 120, 230])
SHIRT = np.array([235, 30, 60])

# head proportions (before scaling): wide oval, as in the character design
HEAD_R = np.array([0.22, 0.165, 0.17])
BODY_R = np.array([0.12, 0.11, 0.1])
BODY_Y = 0.11
HEAD_Y = BODY_Y + BODY_R[1] + HEAD_R[1] * 0.8


def bow(rng: np.random.Generator, size: float = 1.0, n: int = 2600,
        depth: float = 1.0) -> tuple[Array, Array, Array]:
    """A ribbon bow, centred on the origin, facing +z.

    Drawn as a 2D silhouette (two flared wings, a knot, two notched tails),
    extruded to a thin slab. Normals are bent like a puffy pillow so the
    wings shade from a bright middle to darker folds instead of looking flat.
    """
    W, H = 0.15, 0.08          # half width of a wing / half height at its outer end
    KNOT_X, KNOT_Y = 0.028, 0.034
    xy = (rng.random((n * 4, 2)) * 2 - 1) * np.array([W, H + 0.12]) - np.array([0.0, 0.06])
    x, y = xy[:, 0], xy[:, 1]
    ax = np.abs(x)

    # wings: narrow at the knot, flaring out, with a rounded outer end
    flare = np.clip((ax - KNOT_X) / (W - KNOT_X), 0, 1)
    half_h = H * (0.32 + 0.68 * flare**0.6)
    round_end = ((ax - (W - H)) / H) ** 2 + (y / H) ** 2 < 1
    wing = (ax > KNOT_X * 0.6) & (np.abs(y) < half_h) & ((ax < W - H) | round_end)
    knot = (x / KNOT_X) ** 2 + (y / KNOT_Y) ** 2 < 1
    # tails: two strips hanging down and outwards from the knot, notched ends
    tail = np.zeros(len(xy), dtype=bool)
    for side in (-1, 1):
        along = -y  # 0 at the knot, grows downwards
        centre_x = side * (0.012 + along * 0.45)
        notch = 0.012 * (1 - np.abs(x - centre_x) / 0.02)
        tail |= (along > 0.01) & (along < 0.12 - notch) & (np.abs(x - centre_x) < 0.02)

    fold = wing & ~knot & (flare < 0.22)  # pinched fabric next to the knot
    keep = (wing | knot | tail)
    x, y, knot, tail, fold = (a[keep][:n] for a in (x, y, knot, tail, fold))

    # pillow normals: wings bulge around their middle, the knot around its own centre
    wing_cx = np.sign(x) * (W * 0.55)
    bulge_x = np.where(knot, x / KNOT_X, (x - wing_cx) / (W * 0.5))
    bulge_y = np.where(knot, y / KNOT_Y, y / H)
    side = np.where(rng.random(len(x)) < 0.5, -1.0, 1.0)
    normals = np.stack([bulge_x * 0.55, bulge_y * 0.55, side], axis=1)
    normals[tail] = np.stack([np.zeros(tail.sum()), np.zeros(tail.sum()), side[tail]], axis=1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    points = np.stack([x, y, side * 0.012 * depth + knot * 0.006], axis=1) * size
    colors = np.where((knot | tail)[:, None], BOW_KNOT, BOW).astype(float)
    colors[fold] = BOW_FOLD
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
