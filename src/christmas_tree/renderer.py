"""ASCII rasteriser: project points into a character grid and draw glyphs.

Pipeline per frame:
1. world -> camera space (orbit camera), perspective projection to cells
2. Lambert + Blinn-Phong shading -> brightness -> glyph from ``RAMP``
3. per-cell z-buffer (nearest point wins)
4. compose the image from a pre-rendered glyph atlas with numpy indexing
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pygame

from .scene import Frame

RAMP = ".:-=+*o#%@"           # dark -> bright
FIXED_GLYPHS = ".*'"           # glyphs callers can force (e.g. snow)
ATLAS_CHARS = " " + RAMP + FIXED_GLYPHS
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


class AsciiRenderer:
    def __init__(self, cols: int, rows: int, font_size: int = 13) -> None:
        font = pygame.font.SysFont("menlo,consolas,dejavusansmono,couriernew,monospace", font_size, bold=True)
        self.gw, self.gh = font.size("@")
        self.cols, self.rows = cols, rows
        self.width, self.height = cols * self.gw, rows * self.gh
        self.atlas = self._build_atlas(font)

    def _build_atlas(self, font: pygame.font.Font) -> np.ndarray:
        atlas = np.zeros((len(ATLAS_CHARS), self.gh, self.gw), dtype=np.uint16)
        for i, ch in enumerate(ATLAS_CHARS):
            surf = font.render(ch, True, (255, 255, 255)).convert_alpha()
            alpha = pygame.surfarray.array_alpha(surf).T  # (h, w)
            h, w = min(alpha.shape[0], self.gh), min(alpha.shape[1], self.gw)
            atlas[i, :h, :w] = alpha[:h, :w]
        return atlas

    def render(self, frame: Frame, cam: Camera) -> np.ndarray:
        """Return an ``(height, width, 3)`` uint8 image."""
        rot = _rotation(cam.yaw, cam.pitch)
        v = (frame.points - cam.target) @ rot.T
        z = v[:, 2] + cam.distance
        f = cam.focal * self.height
        with np.errstate(divide="ignore", invalid="ignore"):
            sx = self.width / 2 + v[:, 0] * f / z
            sy = self.height / 2 - v[:, 1] * f / z
        col = np.floor(sx / self.gw).astype(np.int64, copy=False)
        row = np.floor(sy / self.gh).astype(np.int64, copy=False)
        ok = (z > 0.1) & (col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows)

        n = frame.normals[ok] @ rot.T
        diffuse = np.clip(n @ LIGHT_DIR, 0, 1)
        half = LIGHT_DIR + np.array([0.0, 0.0, -1.0])
        half /= np.linalg.norm(half)
        specular = np.clip(n @ half, 0, 1) ** SHININESS * frame.spec[ok]
        depth_fade = np.clip(1.25 - z[ok] * 0.06, 0.55, 1.0)
        lum = np.maximum(AMBIENT + (1 - AMBIENT) * diffuse, frame.emissive[ok]) * depth_fade

        glyph = 1 + np.clip((lum + specular) * len(RAMP), 0, len(RAMP) - 1).astype(np.int64)
        forced = frame.glyph[ok] >= 0
        glyph[forced] = FIXED_OFFSET + frame.glyph[ok][forced]
        color = np.clip(frame.colors[ok] * lum[:, None] + 255 * specular[:, None], 0, 255)

        # z-buffer: sort by (cell, depth) and keep the first point of each cell
        cell = row[ok] * self.cols + col[ok]
        order = np.lexsort((z[ok], cell))
        sorted_cell = cell[order]
        first = np.ones(len(order), dtype=bool)
        first[1:] = sorted_cell[1:] != sorted_cell[:-1]
        win = order[first]

        glyph_grid = np.zeros(self.rows * self.cols, dtype=np.int64)
        color_grid = np.zeros((self.rows * self.cols, 3), dtype=np.uint16)
        glyph_grid[cell[win]] = glyph[win]
        color_grid[cell[win]] = color[win].astype(np.uint16)
        return self._compose(glyph_grid, color_grid)

    def _compose(self, glyph_grid: np.ndarray, color_grid: np.ndarray) -> np.ndarray:
        r, c, gh, gw = self.rows, self.cols, self.gh, self.gw
        masks = self.atlas[glyph_grid.reshape(r, c)]               # (r, c, gh, gw)
        colors = color_grid.reshape(r, c, 1, 1, 3)
        img = (masks[..., None] * colors) >> 8                     # (r, c, gh, gw, 3)
        return img.transpose(0, 2, 1, 3, 4).reshape(r * gh, c * gw, 3).astype(np.uint8)


def _rotation(yaw: float, pitch: float) -> np.ndarray:
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    # positive pitch tilts the camera down (it orbits above the target)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]])
    return rx @ ry
