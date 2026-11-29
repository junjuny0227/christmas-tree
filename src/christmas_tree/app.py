"""Window loop and CLI.

    uv run christmas-tree                     # open the animated window
    uv run christmas-tree --snapshot out.png --at 13.5   # render one frame headless
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from .scene import Scene

INTRO_END = 2.8  # camera finishes flying in


def camera_at(t: float):
    from .renderer import Camera

    p = min(max(t / INTRO_END, 0.0), 1.0)
    ease = p * p * (3 - 2 * p)
    return Camera(
        target=np.array([0.0, 0.72, 0.0]),
        distance=11.0 + (4.7 - 11.0) * ease,
        yaw=0.6 + 0.45 * t,
        pitch=0.3,
        focal=1.15,
    )


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="ASCII 3D Christmas tree")
    ap.add_argument("--cols", type=int, default=140)
    ap.add_argument("--rows", type=int, default=60)
    ap.add_argument("--font-size", type=int, default=13)
    ap.add_argument("--speed", type=float, default=1.0, help="animation speed multiplier")
    ap.add_argument("--snapshot", metavar="PNG", help="render one frame to a file and exit")
    ap.add_argument("--at", type=float, default=13.5, help="time (s) for --snapshot")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    if args.snapshot:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    import pygame

    from .renderer import AsciiRenderer

    pygame.init()
    pygame.display.set_caption("Christmas Tree")
    pygame.display.set_mode((1, 1))  # needed before convert_alpha() in the atlas
    renderer = AsciiRenderer(args.cols, args.rows, args.font_size)
    screen = pygame.display.set_mode((renderer.width, renderer.height))
    scene = Scene()

    if args.snapshot:
        image = renderer.render(scene.frame(args.at), camera_at(args.at))
        pygame.surfarray.blit_array(screen, image.swapaxes(0, 1))
        pygame.image.save(screen, args.snapshot)
        print(f"saved {args.snapshot} ({renderer.width}x{renderer.height}) at t={args.at}s")
        return

    clock = pygame.time.Clock()
    t, paused, running = 0.0, False, True
    while running:
        dt = clock.tick(60) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    t = 0.0
        if not paused:
            t += dt * args.speed
        image = renderer.render(scene.frame(t), camera_at(t))
        pygame.surfarray.blit_array(screen, image.swapaxes(0, 1))
        pygame.display.flip()
        pygame.display.set_caption(f"Christmas Tree  t={t:4.1f}s  {clock.get_fps():4.0f} fps")
    pygame.quit()
