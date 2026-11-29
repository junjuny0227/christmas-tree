"""Animated point cloud: per-point entrance timing, evaluated vectorised.

Every part is added with a start time (``t0``), a duration and an entrance
:class:`Kind`. :meth:`PointCloud.evaluate` turns that into positions and a
visibility mask for a given time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

Array = np.ndarray


class Kind(IntEnum):
    GROW = 0    # scale up from an anchor point
    POP = 1     # scale up with overshoot
    DROP = 2    # fall from above and bounce
    REVEAL = 3  # draw progressively along a 0..1 parameter
    STATIC = 4  # always visible; positions are set by the scene each frame


def ease_out_cubic(p: Array) -> Array:
    return 1 - (1 - p) ** 3


def ease_out_back(p: Array) -> Array:
    c = 1.9
    return 1 + (c + 1) * (p - 1) ** 3 + c * (p - 1) ** 2


def ease_out_bounce(p: Array) -> Array:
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
class Glow:
    """A light source the rasterizer blooms in screen space (after the z-buffer)."""

    center: Array      # world position
    radius: float      # world units at which the halo has mostly faded
    color: Array       # RGB
    strength: float    # 0 = off, 1 = full


@dataclass
class Frame:
    """Everything the rasterizer needs for one moment in time.

    ``points``, ``visible`` and ``emissive`` change between frames; the other
    arrays are the cloud's static attributes. Arrays may be reused buffers,
    valid until the next :meth:`Scene.frame` call.
    """

    points: Array
    visible: Array
    normals: Array
    colors: Array
    spec: Array
    emissive: Array
    glyph: Array  # -1 = shade normally, otherwise an index into raster.FIXED_GLYPHS
    glows: list[Glow] = field(default_factory=list)
    bg_tint: float = 0.3  # cell background = glyph colour * bg_tint (see raster.py)


class PointCloud:
    DROP_HEIGHT = 1.8

    def __init__(self) -> None:
        self._parts: list[dict[str, Array]] = []
        self._size = 0

    def add(self, points: Array, normals: Array, color, *, t0, dur: float, kind: Kind,
            anchor=None, param: Array | None = None, spec: float = 0.2, emissive: float = 0.0,
            glyph: Array | int = -1) -> slice:
        """Append a part and return its index range in the finalized arrays.

        ``color``, ``t0``, ``anchor`` and ``glyph`` may be per-point arrays, so
        many small objects (ornaments, lights) can be added in one call.
        """
        n = len(points)
        anchor = points.mean(axis=0) if anchor is None else np.asarray(anchor, dtype=float)
        self._parts.append({
            "points": points, "normals": normals,
            "colors": np.broadcast_to(np.asarray(color, dtype=float), (n, 3)),
            "t0": np.broadcast_to(np.asarray(t0, dtype=float), (n,)),
            "dur": np.full(n, dur), "kind": np.full(n, int(kind)),
            "anchor": np.broadcast_to(anchor, (n, 3)),
            "param": np.zeros(n) if param is None else param,
            "spec": np.full(n, spec), "emissive": np.full(n, emissive),
            "glyph": np.broadcast_to(glyph, (n,)),
        })
        part = slice(self._size, self._size + n)
        self._size += n
        return part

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
        for kind, ease in ((Kind.GROW, ease_out_cubic), (Kind.POP, ease_out_back)):
            i = moving[kinds == kind]
            scale = ease(p[i])[:, None]
            out[i] = self.anchor[i] + (self.points[i] - self.anchor[i]) * scale
        i = moving[kinds == Kind.DROP]
        out[i, 1] += self.DROP_HEIGHT * (1 - ease_out_bounce(p[i]))

        r = self._reveal
        visible[r] &= self.param[r] <= p[r]
        return visible
