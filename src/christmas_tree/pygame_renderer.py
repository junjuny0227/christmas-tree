"""pygame front end: draw a :class:`~christmas_tree.raster.Grid` as an image.

Glyphs are pre-rendered once into an alpha atlas; each frame is composed with
numpy indexing instead of blitting thousands of text surfaces.
"""

from __future__ import annotations

import numpy as np
import pygame

from .raster import GLYPHS, Camera, Grid, Rasterizer
from .cloud import Frame

FONT_NAMES = "menlo,consolas,dejavusansmono,couriernew,monospace"


class PygameRenderer:
    def __init__(self, cols: int, rows: int, font_size: int = 13) -> None:
        font = pygame.font.SysFont(FONT_NAMES, font_size, bold=True)
        self.gw, self.gh = font.size("@")
        self.cols, self.rows = cols, rows
        self.width, self.height = cols * self.gw, rows * self.gh
        self.rasterizer = Rasterizer(cols, rows, cell_aspect=self.gh / self.gw)
        self.atlas = self._build_atlas(font)

    def _build_atlas(self, font: pygame.font.Font) -> np.ndarray:
        atlas = np.zeros((len(GLYPHS), self.gh, self.gw), dtype=np.uint16)
        for i, ch in enumerate(GLYPHS):
            surf = font.render(ch, True, (255, 255, 255)).convert_alpha()
            alpha = pygame.surfarray.array_alpha(surf).T  # (h, w)
            h, w = min(alpha.shape[0], self.gh), min(alpha.shape[1], self.gw)
            atlas[i, :h, :w] = alpha[:h, :w]
        return atlas

    def render(self, frame: Frame, cam: Camera) -> np.ndarray:
        return self.compose(self.rasterizer.rasterize(frame, cam))

    def compose(self, grid: Grid) -> np.ndarray:
        """Return an ``(height, width, 3)`` uint8 image."""
        r, c, gh, gw = self.rows, self.cols, self.gh, self.gw
        masks = self.atlas[grid.glyph][..., None]                        # (r, c, gh, gw, 1)
        fg = grid.color.astype(np.int32).reshape(r, c, 1, 1, 3)
        bg = grid.background.astype(np.int32).reshape(r, c, 1, 1, 3)
        img = bg + ((masks * (fg - bg)) >> 8)                            # (r, c, gh, gw, 3)
        return img.transpose(0, 2, 1, 3, 4).reshape(r * gh, c * gw, 3).astype(np.uint8)
