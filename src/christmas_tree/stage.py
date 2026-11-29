"""What is on screen right now: the scene for the active theme.

Shared by every front end so the easter egg behaves the same on desktop and
web; front ends only forward typed characters to :meth:`Stage.key`.
"""

from __future__ import annotations

from .cloud import Frame
from .scene import Scene
from .themes import THEMES, ThemeToggle


class Stage:
    def __init__(self, theme: str = "classic") -> None:
        self._toggle = ThemeToggle(THEMES[theme])
        self._scenes: dict[str, Scene] = {}

    @property
    def scene(self) -> Scene:
        # built on first use and kept, so toggling back and forth is instant
        name = self._toggle.theme.name
        if name not in self._scenes:
            self._scenes[name] = Scene(self._toggle.theme)
        return self._scenes[name]

    def key(self, char: str) -> bool:
        """Feed one typed character; return True if the theme switched."""
        return self._toggle.feed(char)

    def frame(self, t: float, facing_yaw: float) -> Frame:
        return self.scene.frame(t, facing_yaw=facing_yaw)
