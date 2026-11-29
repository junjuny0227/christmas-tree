"""Backend-agnostic ASCII rasteriser (numpy only).

Turns a :class:`~christmas_tree.scene.Frame` into a character grid: for every
cell, which glyph to draw and in which colour. Drawing that grid is left to a
front end (pygame window, browser canvas, ...), so all of them share exactly
the same projection, shading and depth logic.

Pipeline per frame:
1. world -> camera space (orbit camera), perspective projection to cells
2. per-cell z-buffer (nearest point wins)
3. Lambert + Blinn-Phong shading of the winners -> brightness -> glyph from ``RAMP``
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .scene import Frame

RAMP = ".:-=+*o#%@"           # dark -> bright
FIXED_GLYPHS = ".*'"           # glyphs callers can force (e.g. snow)
GLYPHS = " " + RAMP + FIXED_GLYPHS  # index 0 = empty cell
FIXED_OFFSET = 1 + len(RAMP)

LIGHT_DIR = np.array([-0.45, 0.65, -0.62])  # camera space, towards the light
LIGHT_DIR = LIGHT_DIR / np.linalg.norm(LIGHT_DIR)
AMBIENT = 0.22
SHININESS = 28.0


@dataclass
class Camera:
    target: np.ndarray
    distance: float
    yaw: float
    pitch: float
    focal: float  # in units of the image height


@dataclass
class Grid:
    glyph: np.ndarray  # (rows, cols) uint8 index into GLYPHS
    color: np.ndarray  # (rows, cols, 3) uint8 RGB


class Rasterizer:
    def __init__(self, cols: int, rows: int, cell_aspect: float) -> None:
        """``cell_aspect`` is a character cell's height / width in pixels."""
        self.cols, self.rows, self.cell_aspect = cols, rows, cell_aspect

    def rasterize(self, frame: Frame, cam: Camera) -> Grid:
        rot = _rotation(cam.yaw, cam.pitch)
        v = (frame.points - cam.target) @ rot.T
        z = v[:, 2] + cam.distance
        f = cam.focal * self.rows  # focal length measured in rows
        with np.errstate(divide="ignore", invalid="ignore"):
            cx = self.cols / 2 + v[:, 0] * f * self.cell_aspect / z
            cy = self.rows / 2 - v[:, 1] * f / z
        col = np.floor(cx).astype(np.int64, copy=False)
        row = np.floor(cy).astype(np.int64, copy=False)
        ok = np.flatnonzero(frame.visible & (z > 0.1) & (col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows))

        # z-buffer: nearest depth per cell via an unbuffered ufunc (no sort needed),
        # then keep only the points at that depth -- everything below is per cell,
        # not per point, so shading cost no longer scales with the cloud size
        size = self.rows * self.cols
        cell = row[ok] * self.cols + col[ok]
        nearest = np.full(size, np.inf)
        np.minimum.at(nearest, cell, z[ok])
        hit = np.flatnonzero(z[ok] == nearest[cell])
        # exact depth ties: keep the lowest point index so output is deterministic
        cell, first = np.unique(cell[hit], return_index=True)
        idx = ok[hit[first]]

        n = frame.normals[idx] @ rot.T
        diffuse = np.clip(n @ LIGHT_DIR, 0, 1)
        half = LIGHT_DIR + np.array([0.0, 0.0, -1.0])
        half /= np.linalg.norm(half)
        specular = np.clip(n @ half, 0, 1) ** SHININESS * frame.spec[idx]
        depth_fade = np.clip(1.25 - z[idx] * 0.06, 0.55, 1.0)
        lum = np.maximum(AMBIENT + (1 - AMBIENT) * diffuse, frame.emissive[idx]) * depth_fade

        glyph = 1 + np.clip((lum + specular) * len(RAMP), 0, len(RAMP) - 1).astype(np.int64)
        forced = frame.glyph[idx] >= 0
        glyph[forced] = FIXED_OFFSET + frame.glyph[idx][forced]
        color = np.clip(frame.colors[idx] * lum[:, None] + 255 * specular[:, None], 0, 255)

        glyph_grid = np.zeros(size, dtype=np.uint8)
        color_grid = np.zeros((size, 3), dtype=np.uint8)
        glyph_grid[cell] = glyph
        color_grid[cell] = color.astype(np.uint8)
        return Grid(glyph_grid.reshape(self.rows, self.cols),
                    color_grid.reshape(self.rows, self.cols, 3))


def _rotation(yaw: float, pitch: float) -> np.ndarray:
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    # positive pitch tilts the camera down (it orbits above the target)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]])
    return rx @ ry
