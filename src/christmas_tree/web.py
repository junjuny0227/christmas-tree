"""Browser front end entry point (runs inside Pyodide).

The JavaScript side owns the canvas and the animation loop; Python only
produces the character grid for a given time, packed into one flat buffer so
it crosses the JS boundary in a single copy.
"""

from __future__ import annotations

import numpy as np

from .camera import camera_at
from .raster import GLYPHS, Rasterizer
from .scene import Scene

__all__ = ["GLYPHS", "WebView"]


class WebView:
    def __init__(self, cols: int, rows: int, cell_aspect: float) -> None:
        self.scene = Scene()
        self.rasterizer = Rasterizer(cols, rows, cell_aspect)

    def render(self, t: float) -> np.ndarray:
        """Return ``rows * cols * 4`` uint8 values: glyph index, R, G, B per cell."""
        grid = self.rasterizer.rasterize(self.scene.frame(t), camera_at(t))
        packed = np.empty((*grid.glyph.shape, 4), dtype=np.uint8)
        packed[..., 0] = grid.glyph
        packed[..., 1:] = grid.color
        return packed.reshape(-1)
