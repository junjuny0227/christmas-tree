"""Scene assembly and the build-up timeline.

The scene is one big point cloud. Every object is added with a start time
(``t0``), a duration and an entrance ``Kind``; :meth:`PointCloud.evaluate`
turns that into animated positions for a given time, fully vectorised.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from . import geometry as g

Array = np.ndarray

# --- timeline (seconds) -----------------------------------------------------
TREE_T0 = 0.8
RUG_T0 = 2.6
STAR_T0 = 3.6
RIBBON_T0 = 4.3
GIFT_T0 = 4.3
ORNAMENT_T0 = 7.2
ORNAMENT_SPAN = 2.6

# --- shape constants --------------------------------------------------------
GROUND_Y = 0.0
TRUNK_TOP = 0.38
TREE_TOP = 1.8
TREE_BASE_R = 0.86
TREE_TIERS = 5

# --- palette (RGB) -----------------------------------------------------------
TREE_DARK = np.array([20, 110, 45])
TREE_LIGHT = np.array([110, 215, 80])
TRUNK = np.array([120, 70, 35])
RIBBON = np.array([225, 30, 40])
STAR = np.array([255, 205, 60])
RUG_LIGHT = np.array([205, 205, 215])
RUG_DARK = np.array([105, 105, 120])
SNOW = np.array([235, 240, 255])
GIFT_COLORS = [
    (np.array([40, 90, 230]), np.array([250, 210, 70])),   # blue / gold
    (np.array([215, 35, 45]), np.array([245, 245, 245])),  # red / white
    (np.array([140, 60, 200]), np.array([255, 170, 210])),  # purple / pink
    (np.array([30, 160, 80]), np.array([230, 40, 50])),    # green / red
    (np.array([240, 240, 240]), np.array([215, 35, 45])),  # white / red
    (np.array([250, 150, 40]), np.array([60, 110, 240])),  # orange / blue
]
ORNAMENT_COLORS = [
    np.array([255, 140, 20]),
    np.array([50, 110, 255]),
    np.array([220, 220, 235]),
    np.array([255, 110, 190]),
    np.array([255, 215, 60]),
]


class Kind(IntEnum):
    GROW = 0    # scale up from an anchor point
    POP = 1     # scale up with overshoot
    DROP = 2    # fall from above and bounce
    REVEAL = 3  # draw progressively along a 0..1 parameter
    STATIC = 4  # always visible; positions are set by the scene each frame


def _ease_out_cubic(p: Array) -> Array:
    return 1 - (1 - p) ** 3


def _ease_out_back(p: Array) -> Array:
    c = 1.9
    return 1 + (c + 1) * (p - 1) ** 3 + c * (p - 1) ** 2


def _ease_out_bounce(p: Array) -> Array:
    n, d = 7.5625, 2.75
    out = np.empty_like(p)
    a = p < 1 / d
    b = ~a & (p < 2 / d)
    c = ~a & ~b & (p < 2.5 / d)
    e = ~a & ~b & ~c
    out[a] = n * p[a] ** 2
    q = p[b] - 1.5 / d
    out[b] = n * q**2 + 0.75
    q = p[c] - 2.25 / d
    out[c] = n * q**2 + 0.9375
    q = p[e] - 2.625 / d
    out[e] = n * q**2 + 0.984375
    return out


@dataclass
class Frame:
    """Everything the renderer needs for one moment in time.

    Only ``points`` and ``visible`` change between frames; the other arrays are
    the cloud's static attributes. ``points`` is a reused buffer, valid until
    the next :meth:`Scene.frame` call.
    """

    points: Array
    visible: Array
    normals: Array
    colors: Array
    spec: Array
    emissive: Array
    glyph: Array  # -1 = shade normally, otherwise an index into raster.FIXED_GLYPHS


class PointCloud:
    DROP_HEIGHT = 1.8

    def __init__(self) -> None:
        self._parts: list[dict[str, Array]] = []

    def add(self, points: Array, normals: Array, color, *, t0: float, dur: float, kind: Kind,
            anchor=None, param: Array | None = None, spec: float = 0.2, emissive: float = 0.0,
            glyph: Array | int = -1) -> slice:
        """Append a part; returns its index range in the finalized arrays."""
        n = len(points)
        start = sum(len(part["points"]) for part in self._parts)
        colors = np.broadcast_to(np.asarray(color, dtype=float), (n, 3))
        anchor = points.mean(axis=0) if anchor is None else np.asarray(anchor, dtype=float)
        self._parts.append({
            "points": points, "normals": normals, "colors": colors,
            "t0": np.full(n, t0), "dur": np.full(n, dur), "kind": np.full(n, int(kind)),
            "anchor": np.broadcast_to(anchor, (n, 3)),
            "param": np.zeros(n) if param is None else param,
            "spec": np.full(n, spec), "emissive": np.full(n, emissive),
            "glyph": np.broadcast_to(glyph, (n,)),
        })
        return slice(start, start + n)

    def finalize(self) -> None:
        """Concatenate all added parts into flat per-point arrays."""
        def cat(key: str) -> Array:
            return np.concatenate([p[key] for p in self._parts])

        self.points, self.normals = cat("points").astype(float), cat("normals").astype(float)
        self.colors, self.anchor = cat("colors").astype(float), cat("anchor").astype(float)
        self.t0, self.dur, self.param = cat("t0"), cat("dur"), cat("param")
        self.spec, self.emissive = cat("spec"), cat("emissive")
        self.kind, self.glyph = cat("kind").astype(int), cat("glyph").astype(int)
        self._reveal = np.flatnonzero(self.kind == Kind.REVEAL)
        self._parts.clear()

    def evaluate(self, t: float, out: Array) -> Array:
        """Write animated positions at time ``t`` into ``out``; return the visibility mask.

        Only points that are mid-animation are transformed, so the cost drops
        to a plain copy once the scene has finished building.
        """
        p = np.clip((t - self.t0) / self.dur, 0.0, 1.0)
        visible = p > 0
        np.copyto(out, self.points)

        moving = np.flatnonzero(visible & (p < 1))
        kinds = self.kind[moving]
        for kind, ease in ((Kind.GROW, _ease_out_cubic), (Kind.POP, _ease_out_back)):
            i = moving[kinds == kind]
            scale = ease(p[i])[:, None]
            out[i] = self.anchor[i] + (self.points[i] - self.anchor[i]) * scale
        i = moving[kinds == Kind.DROP]
        out[i, 1] += self.DROP_HEIGHT * (1 - _ease_out_bounce(p[i]))

        r = self._reveal
        visible[r] &= self.param[r] <= p[r]
        return visible


class Snow:
    """Flakes falling inside a cylinder around the tree; wraps vertically."""

    GLYPHS = np.array([0, 1, 2])  # indexes into raster.FIXED_GLYPHS

    def __init__(self, rng: np.random.Generator, n: int = 450, radius: float = 3.2,
                 bottom: float = -0.6, height: float = 4.2) -> None:
        r = radius * np.sqrt(rng.random(n))
        theta = rng.random(n) * 2 * np.pi
        self.x, self.z = r * np.cos(theta), r * np.sin(theta)
        self.y0 = rng.random(n) * height
        self.speed = 0.25 + rng.random(n) * 0.35
        self.phase = rng.random(n) * 2 * np.pi
        self.glyph = rng.choice(self.GLYPHS, n, p=[0.6, 0.25, 0.15])
        self.bottom, self.height = bottom, height

    def positions(self, t: float) -> Array:
        y = self.bottom + (self.y0 - self.speed * t) % self.height
        sway = 0.05 * np.sin(t * 1.3 + self.phase)
        return np.stack([self.x + sway, y, self.z + sway * 0.5], axis=1)


def tree_radius(y: Array) -> Array:
    """Layered cone profile: each tier flares out at its bottom edge."""
    u = np.clip((y - TRUNK_TOP) / (TREE_TOP - TRUNK_TOP), 0, 1)
    tier = (u * TREE_TIERS) % 1.0
    return TREE_BASE_R * (1 - u) * (0.72 + 0.28 * (1 - tier))


class Scene:
    def __init__(self, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self.cloud = PointCloud()
        self._build_tree(rng)
        self._build_rug(rng)
        self._build_star(rng)
        self._build_ribbon(rng)
        self._build_gifts(rng)
        self._build_ornaments(rng)
        self.snow = Snow(rng)
        n = len(self.snow.glyph)
        self._snow = self.cloud.add(
            self.snow.positions(0.0), np.tile([0.0, 0.0, -1.0], (n, 1)), SNOW,
            t0=-np.inf, dur=1.0, kind=Kind.STATIC, spec=0.0, emissive=0.9, glyph=self.snow.glyph,
        )
        self.cloud.finalize()
        self._pos = np.empty_like(self.cloud.points)

    # --- builders -----------------------------------------------------------
    def _build_tree(self, rng: np.random.Generator) -> None:
        n = 32000
        u = 1 - np.sqrt(rng.random(n))  # denser at the wide bottom
        y = TRUNK_TOP + u * (TREE_TOP - TRUNK_TOP)
        theta = rng.random(n) * 2 * np.pi
        r = tree_radius(y) * (0.88 + 0.12 * rng.random(n)) + rng.normal(0, 0.012, n)
        radial = np.stack([np.cos(theta), np.zeros(n), np.sin(theta)], axis=1)
        points = radial * r[:, None] + np.stack([np.zeros(n), y, np.zeros(n)], axis=1)
        normals = radial + np.array([0.0, 0.55, 0.0]) + rng.normal(0, 0.25, (n, 3))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        mix = rng.random(n)[:, None] ** 1.5
        colors = TREE_DARK + (TREE_LIGHT - TREE_DARK) * mix
        anchor = (0.0, GROUND_Y, 0.0)
        self.cloud.add(points, normals, colors, t0=TREE_T0, dur=1.6, kind=Kind.GROW, anchor=anchor, spec=0.15)

        tp, tn = g.cylinder(0.11, GROUND_Y, TRUNK_TOP + 0.05, 2500, rng)
        self.cloud.add(tp, tn, TRUNK, t0=TREE_T0, dur=1.6, kind=Kind.GROW, anchor=anchor, spec=0.05)

    def _build_rug(self, rng: np.random.Generator) -> None:
        points, normals = g.disk(1.55, 22000, rng, y=GROUND_Y - 0.005)
        ring = np.hypot(points[:, 0], points[:, 2]) // 0.24 % 2
        colors = np.where(ring[:, None] == 0, RUG_LIGHT, RUG_DARK)
        self.cloud.add(points, normals, colors, t0=RUG_T0, dur=0.7, kind=Kind.GROW,
                       anchor=(0.0, GROUND_Y, 0.0), spec=0.05, emissive=0.0)

    def _build_star(self, rng: np.random.Generator) -> None:
        points, normals = g.star_prism(0.14, 0.06, 0.05, 2500, rng)
        points = points + np.array([0.0, TREE_TOP + 0.1, 0.0])
        self.cloud.add(points, normals, STAR, t0=STAR_T0, dur=0.6, kind=Kind.POP,
                       spec=0.6, emissive=0.85)

    def _build_ribbon(self, rng: np.random.Generator) -> None:
        n, turns, width = 9000, 4.5, 0.035
        s = rng.random(n)  # 0 at the top, 1 at the bottom: drawn top-down
        y = (TREE_TOP - 0.12) - s * (TREE_TOP - TRUNK_TOP - 0.18)
        y += (rng.random(n) * 2 - 1) * width
        theta = s * turns * 2 * np.pi
        r = tree_radius(y) + 0.035
        radial = np.stack([np.cos(theta), np.zeros(n), np.sin(theta)], axis=1)
        points = radial * r[:, None] + np.stack([np.zeros(n), y, np.zeros(n)], axis=1)
        normals = radial + np.array([0.0, 0.3, 0.0])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        self.cloud.add(points, normals, RIBBON, t0=RIBBON_T0, dur=2.4, kind=Kind.REVEAL,
                       param=s, spec=0.5, emissive=0.25)

    def _build_gifts(self, rng: np.random.Generator) -> None:
        # (angle, distance from trunk, size, spin)
        layout = [
            (0.3, 1.02, (0.34, 0.26, 0.30), 0.4),
            (1.4, 1.15, (0.26, 0.34, 0.26), -0.3),
            (2.4, 1.05, (0.40, 0.22, 0.32), 0.9),
            (3.5, 1.18, (0.30, 0.30, 0.30), 0.2),
            (4.4, 1.04, (0.24, 0.20, 0.36), -0.7),
            (5.4, 1.20, (0.32, 0.38, 0.28), 0.5),
        ]
        for i, (angle, dist, size, spin) in enumerate(layout):
            body, band = GIFT_COLORS[i % len(GIFT_COLORS)]
            w, h, d = size
            points, normals = g.box_faces(size, step=0.011)
            on_band = (np.abs(points[:, 0]) < w * 0.09) | (np.abs(points[:, 2]) < d * 0.09)
            colors = np.where(on_band[:, None], band, body)

            bow_p, bow_n = [], []
            for dx in (-0.045, 0.045):
                bp, bn = g.sphere((dx, h + 0.035, 0.0), 0.04, 500, rng)
                bow_p.append(bp)
                bow_n.append(bn)
            points = np.concatenate([points, *bow_p])
            normals = np.concatenate([normals, *bow_n])
            colors = np.concatenate([colors, np.tile(band, (1000, 1))])

            offset = np.array([np.cos(angle) * dist, GROUND_Y, np.sin(angle) * dist])
            points = g.rot_y(points, spin) + offset
            normals = g.rot_y(normals, spin)
            self.cloud.add(points, normals, colors, t0=GIFT_T0 + i * 0.45, dur=0.9,
                           kind=Kind.DROP, spec=0.3)

    def _build_ornaments(self, rng: np.random.Generator) -> None:
        count = 34
        golden = np.pi * (3 - np.sqrt(5))
        for i in range(count):
            u = 0.06 + 0.88 * (i + 0.5) / count  # 0 = top, 1 = bottom
            y = TREE_TOP - 0.1 - u * (TREE_TOP - TRUNK_TOP - 0.15)
            theta = i * golden * 3.1
            r = float(tree_radius(np.array([y]))[0]) + 0.02
            centre = (np.cos(theta) * r, y, np.sin(theta) * r)
            radius = 0.055 + 0.015 * rng.random()
            points, normals = g.sphere(centre, radius, 900, rng)
            color = ORNAMENT_COLORS[i % len(ORNAMENT_COLORS)]
            t0 = ORNAMENT_T0 + u * ORNAMENT_SPAN
            self.cloud.add(points, normals, color, t0=t0, dur=0.45, kind=Kind.POP,
                           anchor=centre, spec=0.9, emissive=0.15)

    # --- per-frame ------------------------------------------------------------
    def frame(self, t: float) -> Frame:
        c = self.cloud
        visible = c.evaluate(t, out=self._pos)
        self._pos[self._snow] = self.snow.positions(t)
        return Frame(points=self._pos, visible=visible, normals=c.normals, colors=c.colors,
                     spec=c.spec, emissive=c.emissive, glyph=c.glyph)
