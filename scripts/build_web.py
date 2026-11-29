"""Build the static web site into ``site/`` (stdlib only, used by CI too).

    python scripts/build_web.py            # build
    python scripts/build_web.py --serve    # build, then serve on http://localhost:8000
"""

from __future__ import annotations

import argparse
import functools
import http.server
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "src" / "christmas_tree"
WEB = ROOT / "web"
SITE = ROOT / "site"


def build() -> None:
    shutil.rmtree(SITE, ignore_errors=True)
    shutil.copytree(WEB, SITE)
    archive = SITE / "christmas_tree.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(PACKAGE.glob("*.py")):
            zf.write(path, f"christmas_tree/{path.name}")
    print(f"built {SITE.relative_to(ROOT)}/ ({archive.stat().st_size // 1024} KiB package)")


def serve(port: int) -> None:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=SITE)
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as httpd:
        print(f"serving http://localhost:{port}")
        httpd.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    build()
    if args.serve:
        serve(args.port)
