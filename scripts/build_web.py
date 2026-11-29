"""Build the static web site into ``site/`` (stdlib only, used by CI too).

    python scripts/build_web.py            # build
    python scripts/build_web.py --serve    # build, then serve on http://localhost:8000
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import http.server
import io
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "src" / "christmas_tree"
WEB = ROOT / "web"
SITE = ROOT / "site"


def _package_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(PACKAGE.glob("*.py")):
            # fixed timestamp: identical sources give an identical zip (and hash)
            info = zipfile.ZipInfo(f"christmas_tree/{path.name}", date_time=(2020, 1, 1, 0, 0, 0))
            zf.writestr(info, path.read_bytes(), zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def build() -> None:
    """Copy web/ and add the Python package under a content-hashed name.

    GitHub Pages serves everything with ``max-age=600`` and a hard reload does
    not reliably refetch files requested later by JS, so the package and
    main.js URLs change whenever their content does.
    """
    shutil.rmtree(SITE, ignore_errors=True)
    shutil.copytree(WEB, SITE)
    package = _package_zip()
    digest = hashlib.sha256(package + (WEB / "main.js").read_bytes())
    build_id = digest.hexdigest()[:10]
    (SITE / f"christmas_tree.{build_id}.zip").write_bytes(package)
    index = SITE / "index.html"
    index.write_text(index.read_text().replace("__BUILD_ID__", build_id))
    print(f"built {SITE.relative_to(ROOT)}/ (build {build_id}, {len(package) // 1024} KiB package)")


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
