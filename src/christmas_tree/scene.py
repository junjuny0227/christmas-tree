"""Scene assembly: what is in the picture and when each part appears."""

from __future__ import annotations

import numpy as np

from . import geometry as g
from . import kitty
from .cloud import Frame, Glow, Kind, PointCloud
from .themes import CLASSIC, Theme

Array = np.ndarray

# --- timeline (seconds) -----------------------------------------------------
TREE_T0 = 0.8
RUG_T0 = 2.6
STAR_T0 = 3.6
RIBBON_T0 = 4.3
GIFT_T0 = 4.3
ORNAMENT_T0 = 7.2
ORNAMENT_SPAN = 2.6
LIGHTS_T0 = 9.6
LIGHTS_SPAN = 1.2

# --- shape constants --------------------------------------------------------
GROUND_Y = 0.0
TRUNK_TOP = 0.42  # lowest branches; high enough to show the trunk under them
TRUNK_R = 0.14
TREE_TOP = 2.02
TREE_BASE_R = 0.88
TREE_TIERS = 6
RUG_R = 1.15

def tree_radius(y: Array) -> Array:
    """Layered cone profile: each tier flares out at its bottom edge."""
    u = np.clip((y - TRUNK_TOP) / (TREE_TOP - TRUNK_TOP), 0, 1)
    tier = (u * TREE_TIERS) % 1.0  # 0 at the bottom edge of a tier
    return TREE_BASE_R * (1 - u) * (0.62 + 0.38 * (1 - tier) ** 1.4)


def _on_surface(u_top: Array, theta: Array, lift: Array | float) -> tuple[Array, Array]:
    """Points on the tree surface; ``u_top`` 0 = tip, 1 = bottom of the foliage."""
    y = TREE_TOP - 0.06 - u_top * (TREE_TOP - TRUNK_TOP - 0.1)
    r = tree_radius(y) + lift
    radial = np.stack([np.cos(theta), np.zeros_like(theta), np.sin(theta)], axis=1)
    return radial * r[:, None] + np.stack([np.zeros_like(y), y, np.zeros_like(y)], axis=1), radial


def _scattered_on_tree(count: int, min_gap: float, rng: np.random.Generator,
                       tries: int = 4000) -> tuple[Array, Array]:
    """Random spots on the tree surface, at least ``min_gap`` apart (dart throwing).

    Candidates are area-uniform on the cone (``sqrt`` on the tip distance), so
    the wide bottom gets proportionally more spots, like a hand-decorated tree.
    """
    u_top = np.sqrt(rng.random(tries)) * 0.9 + 0.06
    theta = rng.random(tries) * 2 * np.pi
    spots, _ = _on_surface(u_top, theta, lift=0.0)
    keep: list[int] = []
    for i in range(tries):
        if all(np.linalg.norm(spots[i] - spots[j]) >= min_gap for j in keep):
            keep.append(i)
            if len(keep) == count:
                break
    else:
        raise ValueError(f"only {len(keep)} of {count} spots fit with min_gap={min_gap}")
    return u_top[keep], theta[keep]


# character builders for themes whose gifts / tree topper are figures
FIGURES = {"kitty": kitty.hello_kitty}
TOPPERS = {
    # Kitty's own bow at the same on-screen angle she wears it: the billboard's
    # local +x is screen right, a camera-facing figure's is screen left, so the
    # tilt sign flips.
    "bow": lambda rng: kitty.bow(rng, size=2.0, n=5000, depth=0.6, tilt=-0.25),
}


class Snow:
    """Flakes falling inside a cylinder around the tree; wraps vertically.

    The cylinder is wide and tall enough to fill a widescreen view edge to
    edge at the orbit camera's distance (it also contains the camera, so some
    flakes drift right past the lens).
    """

    GLYPHS = np.array([0, 1, 2])  # indexes into raster.FIXED_GLYPHS

    def __init__(self, rng: np.random.Generator, n: int = 9000, radius: float = 9.0,
                 bottom: float = -3.5, height: float = 10.0) -> None:
        r = radius * np.sqrt(rng.random(n))
        theta = rng.random(n) * 2 * np.pi
        self.x, self.z = r * np.cos(theta), r * np.sin(theta)
        self.y0 = rng.random(n) * height
        self.speed = 0.22 + rng.random(n) * 0.3
        self.phase = rng.random(n) * 2 * np.pi
        self.glyph = rng.choice(self.GLYPHS, n, p=[0.65, 0.2, 0.15])
        self.bottom, self.height = bottom, height

    def positions(self, t: float) -> Array:
        y = self.bottom + (self.y0 - self.speed * t) % self.height
        sway = 0.05 * np.sin(t * 1.3 + self.phase)
        return np.stack([self.x + sway, y, self.z + sway * 0.5], axis=1)


class Scene:
    def __init__(self, theme: Theme = CLASSIC, seed: int = 7) -> None:
        self.theme = theme
        rng = np.random.default_rng(seed)
        self.cloud = PointCloud()
        self._build_tree(rng)
        self._build_rug(rng)
        self._build_star(rng)
        self._build_ribbon(rng)
        self._build_gifts(rng)
        self._build_ornaments(rng)
        self._build_lights(rng)
        self.snow = Snow(rng)
        n = len(self.snow.glyph)
        self._snow = self.cloud.add(
            self.snow.positions(0.0), np.tile([0.0, 0.0, -1.0], (n, 1)), theme.snow,
            t0=-np.inf, dur=1.0, kind=Kind.STATIC, spec=0.0, emissive=0.9, glyph=self.snow.glyph,
        )
        self.cloud.finalize()
        self._pos = np.empty_like(self.cloud.points)
        self._emissive = self.cloud.emissive.copy()

    # --- builders -----------------------------------------------------------
    def _build_tree(self, rng: np.random.Generator) -> None:
        th = self.theme
        anchor = (0.0, GROUND_Y, 0.0)

        n = 60000
        u = 1 - np.sqrt(rng.random(n))  # more points where the cone is wide
        y = TRUNK_TOP + u * (TREE_TOP - TRUNK_TOP)
        theta = rng.random(n) * 2 * np.pi
        depth = rng.random(n) ** 0.5  # 1 = outer needle tips
        r = tree_radius(y) * (0.84 + 0.16 * depth) + rng.normal(0, 0.008, n)
        radial = np.stack([np.cos(theta), np.zeros(n), np.sin(theta)], axis=1)
        points = radial * r[:, None] + np.stack([np.zeros(n), y, np.zeros(n)], axis=1)
        normals = radial + np.array([0.0, 0.5, 0.0]) + rng.normal(0, 0.3, (n, 3))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        tier_edge = 1 - ((y - TRUNK_TOP) / (TREE_TOP - TRUNK_TOP) * TREE_TIERS) % 1.0
        mix = np.clip(0.55 * depth + 0.35 * tier_edge ** 3 + 0.25 * rng.random(n) - 0.1, 0, 1)
        colors = th.tree_dark + (th.tree_light - th.tree_dark) * mix[:, None]
        self.cloud.add(points, normals, colors, t0=TREE_T0, dur=1.6, kind=Kind.GROW,
                       anchor=anchor, spec=0.12)

        # dark interior so gaps between needles read as shadow, not background
        n = 12000
        y = TRUNK_TOP + (1 - np.sqrt(rng.random(n))) * (TREE_TOP - TRUNK_TOP)
        theta = rng.random(n) * 2 * np.pi
        radial = np.stack([np.cos(theta), np.zeros(n), np.sin(theta)], axis=1)
        r = tree_radius(y) * (0.45 + 0.35 * rng.random(n))
        points = radial * r[:, None] + np.stack([np.zeros(n), y, np.zeros(n)], axis=1)
        self.cloud.add(points, radial, th.tree_inside, t0=TREE_T0, dur=1.6, kind=Kind.GROW,
                       anchor=anchor, spec=0.0)

        tp, tn = g.cylinder(TRUNK_R, GROUND_Y, TRUNK_TOP + 0.12, 8000, rng)
        # bark: vertical grooves (by angle) with a little noise, slightly flared foot
        angle = np.arctan2(tp[:, 2], tp[:, 0])
        groove = (np.sin(angle * 9 + np.sin(tp[:, 1] * 14) * 0.6) > 0.35)
        shade = np.where(groove, 0.62, 1.0) * (0.9 + 0.2 * rng.random(len(tp)))
        foot = 1 + 0.25 * np.clip(1 - tp[:, 1] / 0.12, 0, 1)
        tp[:, [0, 2]] *= foot[:, None]
        self.cloud.add(tp, tn, th.trunk * shade[:, None], t0=TREE_T0, dur=1.6, kind=Kind.GROW,
                       anchor=anchor, spec=0.05)

    def _build_rug(self, rng: np.random.Generator) -> None:
        points, normals = g.disk(RUG_R, 20000, rng, y=GROUND_Y - 0.005)
        dist = np.hypot(points[:, 0], points[:, 2])
        ring = (dist // 0.13 % 2 == 1) | (dist > RUG_R - 0.06)
        colors = np.where(ring[:, None], self.theme.rug_dark, self.theme.rug_light)
        self.cloud.add(points, normals, colors, t0=RUG_T0, dur=0.7, kind=Kind.GROW,
                       anchor=(0.0, GROUND_Y, 0.0), spec=0.05)

    def _build_star(self, rng: np.random.Generator) -> None:
        # a flat topper that Scene.frame turns towards the camera (billboard)
        style = self.theme.topper_style
        if style == "star":
            points, normals = g.star_prism(0.2, 0.085, 0.07, 4000, rng)
            colors = self.theme.topper
        else:
            points, normals, colors = TOPPERS[style](rng)
        self._star_local, self._star_normals = points, normals
        # Height is tuned against the character grid: the star's arm edges are
        # nearly horizontal, and half a row higher they alias into a notch at
        # the shoulders. Re-check the star after changing TREE_TOP or the camera.
        self._star_center = np.array([0.0, TREE_TOP + 0.08, 0.0])
        self._star = self.cloud.add(points + self._star_center, normals, colors, t0=STAR_T0,
                                    dur=0.6, kind=Kind.POP, spec=0.7,
                                    emissive=self.theme.topper_emissive)

    def _build_ribbon(self, rng: np.random.Generator) -> None:
        n, turns, width = 10000, 4.0, 0.035
        s = rng.random(n)  # 0 at the top, 1 at the bottom: drawn top-down
        theta = s * turns * 2 * np.pi
        points, radial = _on_surface(0.04 + 0.92 * s, theta, lift=0.03)
        points[:, 1] += (rng.random(n) * 2 - 1) * width
        normals = radial + np.array([0.0, 0.3, 0.0])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        self.cloud.add(points, normals, self.theme.ribbon, t0=RIBBON_T0, dur=2.4, kind=Kind.REVEAL,
                       param=s, spec=0.6, emissive=0.2)

    # (angle around the trunk, distance from trunk, (w, h, d), spin)
    GIFT_LAYOUT = [
        (0.25, 0.98, (0.40, 0.30, 0.34), 0.4),
        (1.15, 1.08, (0.30, 0.40, 0.30), -0.3),
        (2.05, 0.96, (0.46, 0.26, 0.36), 0.9),
        (2.95, 1.10, (0.34, 0.34, 0.34), 0.2),
        (3.85, 0.98, (0.30, 0.24, 0.42), -0.7),
        (4.75, 1.10, (0.38, 0.44, 0.32), 0.5),
        (5.60, 0.95, (0.28, 0.22, 0.28), 1.2),
    ]

    def _build_gifts(self, rng: np.random.Generator) -> None:
        for i, (angle, dist, size, spin) in enumerate(self.GIFT_LAYOUT):
            if self.theme.gift_style == "box":
                points, normals, colors = self._gift_box(i, size, rng)
            else:
                # a character in place of the box, face turned away from the trunk
                build = FIGURES[self.theme.gift_style]
                points, normals, colors = build(rng, scale=0.62 + 0.8 * size[1])
                spin = np.pi / 2 - angle
                dist += 0.12  # stand clear of the lowest branches
            offset = np.array([np.cos(angle) * dist, GROUND_Y, np.sin(angle) * dist])
            points = g.rot_y(points, spin) + offset
            normals = g.rot_y(normals, spin)
            self.cloud.add(points, normals, colors, t0=GIFT_T0 + i * 0.4, dur=0.9,
                           kind=Kind.DROP, spec=0.35, emissive=self.theme.gift_emissive)

    def _gift_box(self, i: int, size, rng: np.random.Generator) -> tuple[Array, Array, Array]:
        gift_colors = self.theme.gift_colors
        body, band = gift_colors[i % len(gift_colors)]
        w, h, d = size
        points, normals = g.box_faces(size, step=0.011, rng=rng)
        on_band = (np.abs(points[:, 0]) < w * 0.08) | (np.abs(points[:, 2]) < d * 0.08)
        colors = np.where(on_band[:, None], band, body)

        lid_h = 0.05
        lid, lid_n = g.box_faces((w * 1.06, lid_h, d * 1.06), step=0.011, rng=rng)
        lid[:, 1] += h - lid_h * 0.6
        lid_band = (np.abs(lid[:, 0]) < w * 0.08) | (np.abs(lid[:, 2]) < d * 0.08)
        lid_colors = np.where(lid_band[:, None], band, body * 0.85)

        centers = np.array([[-0.05, h + 0.04, 0.0], [0.05, h + 0.04, 0.0], [0.0, h + 0.03, 0.0]])
        bow, bow_n, _ = g.spheres(centers, np.array([0.05, 0.05, 0.025]), 500, rng)
        bow[:, 1] = h + (bow[:, 1] - h) * 0.75  # flatten the loops a little

        return (np.concatenate([points, lid, bow]),
                np.concatenate([normals, lid_n, bow_n]),
                np.concatenate([colors, lid_colors, np.tile(band, (len(bow), 1))]))

    def _build_ornaments(self, rng: np.random.Generator) -> None:
        count, min_gap = 18, 0.32
        u_top, theta = _scattered_on_tree(count, min_gap, rng)
        radii = 0.07 + 0.04 * rng.random(count) * (0.4 + 0.6 * u_top)
        centers, _ = _on_surface(u_top, theta, lift=radii * 0.85)
        points, normals, owner = g.spheres(centers, radii, 700, rng)
        palette = self.theme.ornament_colors
        colors = palette[rng.permutation(np.arange(count) % len(palette))]
        # appear one by one in random order, not along a path
        t0 = ORNAMENT_T0 + rng.permutation(count) / count * ORNAMENT_SPAN
        self.cloud.add(points, normals, colors[owner], t0=t0[owner], dur=0.45, kind=Kind.POP,
                       anchor=centers[owner], spec=1.0, emissive=0.12)

    def _build_lights(self, rng: np.random.Generator) -> None:
        count = 170
        u_top = np.sqrt(rng.random(count)) * 0.95 + 0.03
        theta = rng.random(count) * 2 * np.pi
        centers, _ = _on_surface(u_top, theta, lift=0.015)
        points, normals, owner = g.spheres(centers, np.full(count, 0.014), 30, rng)
        colors = self.theme.light_colors[rng.integers(0, len(self.theme.light_colors), count)]
        t0 = LIGHTS_T0 + u_top * LIGHTS_SPAN
        self._lights = self.cloud.add(points, normals, colors[owner], t0=t0[owner], dur=0.3,
                                      kind=Kind.POP, anchor=centers[owner], spec=0.0, emissive=1.0)
        self._light_phase = (rng.random(count) * 2 * np.pi)[owner]
        self._light_speed = (1.5 + 2.5 * rng.random(count))[owner]

    # --- per-frame ------------------------------------------------------------
    def frame(self, t: float, facing_yaw: float = 0.0) -> Frame:
        """Scene state at ``t``; ``facing_yaw`` is the camera yaw billboards turn to."""
        c = self.cloud
        self._face_star(facing_yaw)
        visible = c.evaluate(t, out=self._pos)
        self._pos[self._snow] = self.snow.positions(t)
        twinkle = 0.5 + 0.5 * np.sin(t * self._light_speed + self._light_phase)
        self._emissive[self._lights] = 0.35 + 0.65 * twinkle**2
        return Frame(points=self._pos, visible=visible, normals=c.normals, colors=c.colors,
                     spec=c.spec, emissive=self._emissive, glyph=c.glyph,
                     glows=[self._star_glow(t)])

    def _star_glow(self, t: float) -> Glow:
        fade_in = np.clip((t - STAR_T0) / 0.8, 0.0, 1.0)
        pulse = 0.82 + 0.18 * np.sin(t * 2.2)
        return Glow(self._star_center, radius=0.65, color=self.theme.topper_glow,
                    strength=fade_in * pulse)

    def _face_star(self, yaw: float) -> None:
        # the camera applies rot_y(yaw); undoing it keeps the star square-on.
        # Rest positions are rewritten so the POP entrance still scales correctly.
        c = self.cloud
        c.points[self._star] = g.rot_y(self._star_local, -yaw) + self._star_center
        c.normals[self._star] = g.rot_y(self._star_normals, -yaw)
