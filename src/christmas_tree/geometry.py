"""Point-cloud primitives.

Every sampler returns ``(points, normals)`` as ``(N, 3)`` float arrays in a
y-up world space. Shapes are sampled densely enough that the ASCII renderer
can fill its character cells without visible holes.
"""

from __future__ import annotations

import numpy as np

Array = np.ndarray


def _normalize(v: Array) -> Array:
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-9)


def rot_y(points: Array, angle: float) -> Array:
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return points @ rot.T


def rot_z(points: Array, angle: float) -> Array:
    """Rotate in the xy plane (positive = counter-clockwise seen from +z)."""
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return points @ rot.T


def sphere(center, radius: float, n: int, rng: np.random.Generator) -> tuple[Array, Array]:
    normals = _normalize(rng.normal(size=(n, 3)))
    return np.asarray(center) + normals * radius, normals


def spheres(centers: Array, radii: Array, n_each: int, rng: np.random.Generator) -> tuple[Array, Array, Array]:
    """Many spheres at once; also returns which sphere each point belongs to."""
    owner = np.repeat(np.arange(len(centers)), n_each)
    normals = _normalize(rng.normal(size=(len(owner), 3)))
    return centers[owner] + normals * radii[owner, None], normals, owner


def ellipsoid(center, radii, n: int, rng: np.random.Generator) -> tuple[Array, Array]:
    """Surface of an axis-aligned ellipsoid with true (gradient) normals."""
    radii = np.asarray(radii, dtype=float)
    unit = _normalize(rng.normal(size=(n, 3)))
    return np.asarray(center) + unit * radii, _normalize(unit / radii)


def disk(radius: float, n: int, rng: np.random.Generator, y: float = 0.0) -> tuple[Array, Array]:
    r = radius * np.sqrt(rng.random(n))
    theta = rng.random(n) * 2 * np.pi
    points = np.stack([r * np.cos(theta), np.full(n, y), r * np.sin(theta)], axis=1)
    normals = np.tile([0.0, 1.0, 0.0], (n, 1))
    return points, normals


def cylinder(radius: float, y0: float, y1: float, n: int, rng: np.random.Generator) -> tuple[Array, Array]:
    theta = rng.random(n) * 2 * np.pi
    y = y0 + rng.random(n) * (y1 - y0)
    normals = np.stack([np.cos(theta), np.zeros(n), np.sin(theta)], axis=1)
    points = normals * radius + np.stack([np.zeros(n), y, np.zeros(n)], axis=1)
    return points, normals


def box_faces(size: tuple[float, float, float], step: float,
              rng: np.random.Generator | None = None) -> tuple[Array, Array]:
    """Grid-sample the six faces of a box resting on y=0, centred on x/z.

    With ``rng`` each sample is jittered inside its grid cell, which avoids
    moire stripes when the grid lines up with the character grid.
    """
    w, h, d = size
    half = np.array([w / 2, h / 2, d / 2])
    centre = np.array([0.0, h / 2, 0.0])
    pts, nrm = [], []
    for axis in range(3):
        u_axis, v_axis = [a for a in range(3) if a != axis]
        u = np.arange(-half[u_axis], half[u_axis] + 1e-9, step)
        v = np.arange(-half[v_axis], half[v_axis] + 1e-9, step)
        uu, vv = np.meshgrid(u, v)
        for sign in (-1.0, 1.0):
            face = np.zeros((uu.size, 3))
            face[:, axis] = sign * half[axis]
            face[:, u_axis] = uu.ravel()
            face[:, v_axis] = vv.ravel()
            if rng is not None:
                jitter = (rng.random((uu.size, 2)) - 0.5) * step
                face[:, u_axis] = np.clip(face[:, u_axis] + jitter[:, 0], -half[u_axis], half[u_axis])
                face[:, v_axis] = np.clip(face[:, v_axis] + jitter[:, 1], -half[v_axis], half[v_axis])
            normal = np.zeros((uu.size, 3))
            normal[:, axis] = sign
            pts.append(face + centre)
            nrm.append(normal)
    return np.concatenate(pts), np.concatenate(nrm)


def star_prism(outer: float, inner: float, depth: float, n: int, rng: np.random.Generator) -> tuple[Array, Array]:
    """Five-pointed star in the xy plane, extruded along z (front/back faces)."""
    xy = (rng.random((n * 3, 2)) * 2 - 1) * outer
    theta = np.arctan2(xy[:, 0], xy[:, 1])  # 0 rad points straight up
    sector = (theta % (2 * np.pi / 5)) / (2 * np.pi / 5)  # 0..1 within one arm
    tri = np.abs(sector * 2 - 1)  # 1 at a tip, 0 between tips
    limit = inner + (outer - inner) * tri**1.6
    xy = xy[np.hypot(xy[:, 0], xy[:, 1]) < limit][:n]
    side = np.where(rng.random(len(xy)) < 0.5, -1.0, 1.0)
    points = np.stack([xy[:, 0], xy[:, 1], side * depth / 2], axis=1)
    normals = np.stack([np.zeros(len(xy)), np.zeros(len(xy)), side], axis=1)
    return points, normals
