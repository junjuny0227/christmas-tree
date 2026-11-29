"""Browser front end entry point (runs inside Pyodide).

The JavaScript side owns the canvas and the animation loop; Python only
produces the character grid for a given time, packed into one flat buffer so
it crosses the JS boundary in a single copy.
"""

from __future__ import annotations

import numpy as np

from . import display
from .camera import camera_at
from .raster import GLYPHS, Rasterizer
from .stage import Stage

__all__ = ["GLYPHS", "WebView", "display"]


class WebView:
    def __init__(self, cols: int, rows: int, cell_aspect: float) -> None:
        self.stage = Stage()
        self.rasterizer = Rasterizer(cols, rows, cell_aspect)

    def resize(self, cols: int, rows: int, cell_aspect: float) -> None:
        """Match a new viewport; the scenes are kept, only the grid changes."""
        self.rasterizer = Rasterizer(cols, rows, cell_aspect)

    def key(self, char: str) -> bool:
        """Forward a typed character (easter egg); True if the theme switched."""
        return self.stage.key(char)

    def render(self, t: float) -> np.ndarray:
        """Return ``rows * cols * 8`` uint8 values.

        First half: glyph index, R, G, B per cell. Second half: background
        as RGBA, laid out so JS can wrap it in an ``ImageData`` directly.
        """
        cam = camera_at(t)
        grid = self.rasterizer.rasterize(self.stage.frame(t, cam.yaw), cam)
        packed = np.empty((2, *grid.glyph.shape, 4), dtype=np.uint8)
        packed[0, ..., 0] = grid.glyph
        packed[0, ..., 1:] = grid.color
        packed[1, ..., :3] = grid.background
        packed[1, ..., 3] = 255
        return packed.reshape(-1)
