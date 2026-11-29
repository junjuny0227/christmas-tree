"""Colour themes and the keyboard easter egg that switches between them.

A theme is pure data: palette plus which gift and tree-topper shapes to
build. :class:`~christmas_tree.scene.Scene` reads everything theme-specific
from here, so adding a theme never touches the scene builders.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Array = np.ndarray


@dataclass(frozen=True)
class Theme:
    name: str
    tree_dark: Array
    tree_light: Array
    tree_inside: Array
    trunk: Array
    ribbon: Array
    topper: Array          # star colour (shaped toppers carry their own colours)
    topper_glow: Array
    rug_light: Array
    rug_dark: Array
    snow: Array
    ornament_colors: Array
    light_colors: Array
    gift_colors: tuple[tuple[Array, Array], ...]  # (body, band) per gift box
    gift_style: Literal["box", "kitty", "usagi"]
    gift_emissive: float   # floor on gift brightness; keeps white figures white
    topper_style: Literal["star", "bow", "usagi"]
    topper_emissive: float
    rug_pattern: Literal["rings", "gingham"] = "rings"
    # brightness floors: pastel themes need them, or shading turns pastels muddy
    tree_emissive: float = 0.0
    rug_emissive: float = 0.0
    bg_tint: float = 0.3   # higher = fuller, softer cells (plush look)


def _rgb(*values: int) -> Array:
    return np.array(values)


CLASSIC = Theme(
    name="classic",
    tree_dark=_rgb(25, 125, 50),
    tree_light=_rgb(130, 230, 95),
    tree_inside=_rgb(10, 55, 25),
    trunk=_rgb(120, 70, 35),
    ribbon=_rgb(230, 35, 45),
    topper=_rgb(255, 205, 60),
    topper_glow=_rgb(255, 190, 80),
    rug_light=_rgb(232, 232, 240),
    rug_dark=_rgb(165, 170, 188),
    snow=_rgb(235, 240, 255),
    ornament_colors=np.array([
        [230, 35, 45],     # red
        [255, 190, 40],    # gold
        [50, 110, 255],    # blue
        [255, 120, 190],   # pink
        [215, 220, 235],   # silver
        [255, 130, 30],    # orange
    ]),
    light_colors=np.array([
        [255, 235, 160],   # warm white (most common)
        [255, 235, 160],
        [255, 235, 160],
        [255, 90, 80],
        [110, 200, 255],
        [255, 210, 60],
    ]),
    gift_colors=(
        (_rgb(40, 90, 230), _rgb(250, 210, 70)),    # blue / gold
        (_rgb(215, 35, 45), _rgb(250, 210, 70)),    # red / gold
        (_rgb(140, 60, 200), _rgb(255, 190, 60)),   # purple / amber
        (_rgb(30, 150, 70), _rgb(230, 40, 50)),     # green / red
        (_rgb(240, 240, 240), _rgb(215, 35, 45)),   # white / red
        (_rgb(240, 80, 50), _rgb(255, 220, 120)),   # orange-red / cream
        (_rgb(60, 140, 240), _rgb(245, 245, 245)),  # light blue / white
    ),
    gift_style="box",
    gift_emissive=0.0,
    topper_style="star",
    topper_emissive=0.85,
)

KITTY = Theme(
    name="kitty",
    tree_dark=_rgb(225, 60, 145),
    tree_light=_rgb(255, 160, 210),
    tree_inside=_rgb(105, 25, 70),
    trunk=_rgb(150, 85, 60),
    ribbon=_rgb(235, 30, 60),
    topper=_rgb(235, 30, 60),
    topper_glow=_rgb(170, 60, 115),
    rug_light=_rgb(245, 150, 195),
    rug_dark=_rgb(200, 85, 145),
    snow=_rgb(255, 225, 240),
    ornament_colors=np.array([
        [235, 30, 60],     # kitty red
        [250, 250, 250],   # white
        [255, 215, 70],    # yellow (her nose)
        [120, 170, 255],   # baby blue
        [235, 30, 60],
        [250, 250, 250],
    ]),
    light_colors=np.array([
        [255, 240, 250],
        [255, 240, 250],
        [255, 150, 200],
        [255, 220, 120],
    ]),
    gift_colors=CLASSIC.gift_colors,  # unused with gift_style="kitty"
    gift_style="kitty",
    gift_emissive=0.85,
    topper_style="bow",
    topper_emissive=0.35,
)

USAGI = Theme(
    # pastel, after the official art: butter-yellow gingham, white stars, pink blush
    name="usagi",
    tree_dark=_rgb(245, 195, 70),
    tree_light=_rgb(255, 235, 150),
    tree_inside=_rgb(150, 110, 40),
    tree_emissive=0.78,
    bg_tint=0.55,
    trunk=_rgb(170, 120, 75),
    ribbon=_rgb(255, 255, 255),
    topper=_rgb(255, 236, 196),
    topper_glow=_rgb(220, 190, 110),
    # gingham a few shades deeper than her cream fur, so the figures stand out
    rug_light=_rgb(250, 215, 125),
    rug_dark=_rgb(240, 195, 100),
    rug_pattern="gingham",
    rug_emissive=0.5,
    snow=_rgb(255, 255, 255),
    ornament_colors=np.array([
        [255, 150, 175],   # blush pink
        [140, 195, 255],   # pale blue
        [255, 175, 120],   # peach
        [255, 150, 175],
        [140, 195, 255],
        [200, 165, 255],   # lilac
    ]),
    light_colors=np.array([
        [255, 255, 240],
        [255, 255, 240],
        [255, 235, 150],
        [255, 190, 200],
    ]),
    gift_colors=CLASSIC.gift_colors,  # unused with gift_style="usagi"
    gift_style="usagi",
    gift_emissive=1.0,
    topper_style="usagi",
    topper_emissive=0.6,
)

THEMES = {theme.name: theme for theme in (CLASSIC, KITTY, USAGI)}


class SecretWord:
    """Watches typed characters and fires once each time ``word`` is completed."""

    def __init__(self, word: str) -> None:
        self.word = word
        self._typed = ""

    def feed(self, char: str) -> bool:
        self._typed = (self._typed + char.lower())[-len(self.word):]
        if self._typed == self.word:
            self._typed = ""
            return True
        return False


class ThemeToggle:
    """Typing a theme's name (``kitty``, ``usagi``) switches to it; typing it again
    while it is active goes back to the classic theme."""

    def __init__(self, theme: Theme = CLASSIC) -> None:
        self.theme = theme
        self._secrets = [(SecretWord(name), t) for name, t in THEMES.items() if t is not CLASSIC]

    def feed(self, char: str) -> bool:
        """Return True when the theme changed."""
        # feed every word so each keeps tracking its own progress
        fired = [target for secret, target in self._secrets if secret.feed(char)]
        if not fired:
            return False
        target = fired[0]
        self.theme = CLASSIC if self.theme is target else target
        return True
