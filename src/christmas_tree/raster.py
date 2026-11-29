"""Backend-agnostic ASCII rasteriser (numpy only).

Turns a :class:`~christmas_tree.cloud.Frame` into a character grid: for every
cell, which glyph to draw, in which colour, on which background. Drawing that grid is left to a
front end (pygame window, browser canvas, ...), so all of them share exactly
the same projection, shading and depth logic.

Pipeline per frame:
1. world -> camera space (orbit camera), perspective projection to cells
2. per-cell z-buffer (nearest point wins; a second pass ignores snow for the background)
3. Lambert + Blinn-Phong shading of the winners -> brightness -> glyph from ``RAMP``
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cloud import Frame, Glow

RAMP = ":=+*oxa%#&@"          # dark -> bright; dense glyphs so shadow != gap
FIXED_GLYPHS = ".*'"           # glyphs callers can force (e.g. snow)
GLYPHS = " " + RAMP + FIXED_GLYPHS  # index 0 = empty cell
FIXED_OFFSET = 1 + len(RAMP)

LIGHT_DIR = np.array([-0.35, 0.55, -0.76])  # camera space, towards the light
LIGHT_DIR = LIGHT_DIR / np.linalg.norm(LIGHT_DIR)
AMBIENT = 0.38
# cell background = glyph colour * BG_TINT, like a terminal background colour;
# keeps shapes solid when thin glyph strokes leave most of a cell empty
BG_TINT = 0.3
SHININESS = 28.0


@dataclass
class Camera:
    target: np.ndarray
    distance: float
    yaw: float
    pitch: float
    focal: float  # in units of the image's shorter side


@dataclass
class Grid:
    glyph: np.ndarray       # (rows, cols) uint8 index into GLYPHS
    color: np.ndarray       # (rows, cols, 3) uint8 RGB glyph colour
    background: np.ndarray  # (rows, cols, 3) uint8 RGB cell background


class Rasterizer:
    def __init__(self, cols: int, rows: int, cell_aspect: float) -> None:
        """``cell_aspect`` is a character cell's height / width in pixels."""
        self.cols, self.rows, self.cell_aspect = cols, rows, cell_aspect
        # focal length in rows, measured against the shorter side of the image:
        # landscape grids keep the tree's height, portrait ones fit its width
        self._focal_rows = min(rows, cols / cell_aspect)

    def rasterize(self, frame: Frame, cam: Camera) -> Grid:
        rot = _rotation(cam.yaw, cam.pitch)
        v = (frame.points - cam.target) @ rot.T
        z = v[:, 2] + cam.distance
        f = cam.focal * self._focal_rows
        with np.errstate(divide="ignore", invalid="ignore"):
            cx = self.cols / 2 + v[:, 0] * f * self.cell_aspect / z
            cy = self.rows / 2 - v[:, 1] * f / z
        col = np.floor(cx).astype(np.int64, copy=False)
        row = np.floor(cy).astype(np.int64, copy=False)
        ok = np.flatnonzero(frame.visible & (z > 0.1) & (col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows))

        size = self.rows * self.cols
        cell = row[ok] * self.cols + col[ok]
        solid = frame.glyph[ok] < 0  # forced glyphs (snow) get no background

        # glyph layer: nearest point of any kind; background layer: nearest
        # solid point, so a snowflake in front of the tree keeps the tree's tint
        fg_cell, fg_idx = _nearest(cell, z[ok], ok, size)
        bg_cell, bg_idx = _nearest(cell[solid], z[ok][solid], ok[solid], size)

        shade = _Shader(frame, rot, z)
        glyph, color = shade(fg_idx)
        _, bg_color = shade(bg_idx)

        shape = (self.rows, self.cols)
        glyph_grid = np.zeros(size, dtype=np.uint8)
        color_grid = np.zeros((size, 3))
        bg_grid = np.zeros((size, 3))
        glyph_grid[fg_cell] = glyph
        color_grid[fg_cell] = color
        bg_grid[bg_cell] = bg_color * BG_TINT
        glyph_grid, color_grid, bg_grid = (
            glyph_grid.reshape(shape), color_grid.reshape(*shape, 3), bg_grid.reshape(*shape, 3))
        for glow in frame.glows:
            self._bloom(glow, rot, cam, glyph_grid, color_grid, bg_grid)
        return Grid(glyph_grid, np.clip(color_grid, 0, 255).astype(np.uint8),
                    np.clip(bg_grid, 0, 255).astype(np.uint8))

    def _bloom(self, glow: Glow, rot: np.ndarray, cam: Camera,
               glyph: np.ndarray, color: np.ndarray, bg: np.ndarray) -> None:
        """Additive halo around a light, drawn over the scene like a lens bloom."""
        if glow.strength <= 0:
            return
        v = (glow.center - cam.target) @ rot.T
        z = v[2] + cam.distance
        if z <= 0.1:
            return
        f = cam.focal * self._focal_rows
        cx = self.cols / 2 + v[0] * f * self.cell_aspect / z
        cy = self.rows / 2 - v[1] * f / z
        reach = glow.radius * f / z  # halo radius in rows

        # only touch the halo's bounding box
        r0, r1 = max(int(cy - reach), 0), min(int(cy + reach) + 1, self.rows)
        c0 = max(int(cx - reach * self.cell_aspect), 0)
        c1 = min(int(cx + reach * self.cell_aspect) + 1, self.cols)
        if r0 >= r1 or c0 >= c1:
            return
        rows, cols = np.mgrid[r0:r1, c0:c1]
        dy = rows + 0.5 - cy
        dx = (cols + 0.5 - cx) / self.cell_aspect  # in row units, so the halo is round
        d = np.hypot(dx, dy) / reach
        falloff = glow.strength * np.clip(1 - d, 0, 1) ** 2.2  # (h, w)

        light = glow.color * falloff[..., None]
        bg[r0:r1, c0:c1] += light * 0.75
        color[r0:r1, c0:c1] += light * 0.6
        # empty cells inside the halo get faint glyphs so the light reads as ASCII too
        box = glyph[r0:r1, c0:c1]
        empty = (box == 0) & (falloff > 0.12)
        box[empty] = 1 + np.minimum((falloff[empty] * 6).astype(np.int64), 3)
        color[r0:r1, c0:c1][empty] = light[empty] * 1.6


def _nearest(cell: np.ndarray, depth: np.ndarray, index: np.ndarray, size: int):
    """Per-cell z-buffer: return occupied cells and the index of their nearest point.

    Uses an unbuffered ufunc instead of sorting all points; everything after
    this runs per cell, not per point, so cost barely grows with cloud size.
    """
    nearest = np.full(size, np.inf)
    np.minimum.at(nearest, cell, depth)
    hit = np.flatnonzero(depth == nearest[cell])
    # exact depth ties: keep the lowest point index so output is deterministic
    cells, first = np.unique(cell[hit], return_index=True)
    return cells, index[hit[first]]


class _Shader:
    """Lambert + Blinn-Phong shading -> (glyph index, RGB) for chosen points."""

    def __init__(self, frame: Frame, rot: np.ndarray, z: np.ndarray) -> None:
        self.frame, self.rot, self.z = frame, rot, z
        half = LIGHT_DIR + np.array([0.0, 0.0, -1.0])
        self.half = half / np.linalg.norm(half)

    def __call__(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f = self.frame
        n = f.normals[idx] @ self.rot.T
        diffuse = np.clip(n @ LIGHT_DIR, 0, 1)
        specular = np.clip(n @ self.half, 0, 1) ** SHININESS * f.spec[idx]
        depth_fade = np.clip(1.25 - self.z[idx] * 0.06, 0.55, 1.0)
        lum = np.maximum(AMBIENT + (1 - AMBIENT) * diffuse, f.emissive[idx]) * depth_fade

        glyph = 1 + np.clip((lum + specular) * len(RAMP), 0, len(RAMP) - 1).astype(np.int64)
        forced = f.glyph[idx] >= 0
        glyph[forced] = FIXED_OFFSET + f.glyph[idx][forced]
        color = np.clip(f.colors[idx] * lum[:, None] + 255 * specular[:, None], 0, 255)
        return glyph, color


def _rotation(yaw: float, pitch: float) -> np.ndarray:
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    # positive pitch tilts the camera down (it orbits above the target)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]])
    return rx @ ry
