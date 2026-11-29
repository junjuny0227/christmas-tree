"""Window loop and CLI.

    uv run christmas-tree                     # open the animated window
    uv run christmas-tree --snapshot out.png --at 13.5   # render one frame headless
"""

from __future__ import annotations

import argparse
import os

from . import display
from .camera import camera_at
from .stage import Stage
from .themes import THEMES


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="ASCII 3D Christmas tree")
    ap.add_argument("--cols", type=int, default=display.COLS)
    ap.add_argument("--rows", type=int, default=display.ROWS)
    ap.add_argument("--font-size", type=int, default=display.FONT_SIZE)
    ap.add_argument("--speed", type=float, default=1.0, help="animation speed multiplier")
    ap.add_argument("--snapshot", metavar="PNG", help="render one frame to a file and exit")
    ap.add_argument("--at", type=float, default=13.5, help="time (s) for --snapshot")
    ap.add_argument("--theme", choices=sorted(THEMES), default="classic",
                    help="starting theme (type 'kitty' in the window to toggle)")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    if args.snapshot:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    import pygame

    from .pygame_renderer import PygameRenderer

    pygame.init()
    pygame.display.set_caption("Christmas Tree")
    pygame.display.set_mode((1, 1))  # needed before convert_alpha() in the atlas
    renderer = PygameRenderer(args.cols, args.rows, args.font_size)
    screen = pygame.display.set_mode((renderer.width, renderer.height))
    stage = Stage(args.theme)

    if args.snapshot:
        cam = camera_at(args.at)
        image = renderer.render(stage.frame(args.at, cam.yaw), cam)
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
                elif event.unicode:
                    stage.key(event.unicode)
        if not paused:
            t += dt * args.speed
        cam = camera_at(t)
        image = renderer.render(stage.frame(t, cam.yaw), cam)
        pygame.surfarray.blit_array(screen, image.swapaxes(0, 1))
        pygame.display.flip()
        pygame.display.set_caption(f"Christmas Tree  t={t:4.1f}s  {clock.get_fps():4.0f} fps")
    pygame.quit()
