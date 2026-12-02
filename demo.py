"""Prepare and open the real-data demo: python demo.py."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading
import webbrowser
from contextlib import suppress
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(args: list[str], *, cwd: Path = ROOT) -> None:
    subprocess.run(args, cwd=cwd, check=True)  # noqa: S603


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-only", action="store_true", help="Export var/site without serving."
    )
    parser.add_argument("--base", default="/", help="Public path, e.g. /anatomy-portal/ for Pages.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true", help="Do not open a browser.")
    args = parser.parse_args()
    if not re.fullmatch(r"/(?:[A-Za-z0-9_.-]+/)*", args.base) or any(
        part in (".", "..") for part in args.base.split("/")
    ):
        parser.error("--base must start and end with / (e.g. /anatomy-portal/)")
    if args.base != "/" and not args.build_only:
        parser.error("Use --base with --build-only for deployment; local preview uses /.")
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if not npm:
        parser.error("Install Node.js 22 or newer, then run this command again.")
    os.chdir(ROOT)
    os.environ.setdefault("ANATOMY_PORTAL_DATA", str(ROOT / "var" / "demo-data"))
    os.environ.setdefault("UV_CACHE_DIR", str(ROOT / "var" / "uv-cache"))
    os.environ.setdefault("UV_PYTHON_INSTALL_DIR", str(ROOT / "var" / "python"))
    os.environ.setdefault("npm_config_cache", str(ROOT / "var" / "npm-cache"))
    uv = shutil.which("uv")
    if not uv:
        tools = ROOT / "var" / "tools"
        uv_path = tools / "bin" / ("uv.exe" if os.name == "nt" else "uv")
        if not uv_path.exists():
            print("Installing uv locally...", flush=True)
            run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "uv==0.13.12",
                    "--target",
                    str(tools),
                    "--cache-dir",
                    str(ROOT / "var" / "pip-cache"),
                    "--no-warn-script-location",
                ]
            )
        uv = str(uv_path)
    print("Preparing Python dependencies...", flush=True)
    run([uv, "sync", "--frozen", "--python", "3.11", "--no-dev", "--managed-python", "--inexact"])
    ap = [uv, "run", "--no-sync", "anatomy-portal"]
    run([*ap, "prepare-demo"])
    web = ROOT / "web"
    stamp = ROOT / "var" / "frontend-dependencies.sha256"
    fingerprint = hashlib.sha256((web / "package-lock.json").read_bytes()).hexdigest()
    if not (web / "node_modules" / ".package-lock.json").exists() or (
        not stamp.exists() or stamp.read_text() != fingerprint
    ):
        print("Installing viewer dependencies...", flush=True)
        run([npm, "ci", "--no-audit", "--no-fund"], cwd=web)
        stamp.write_text(fingerprint)
    print("Building the static viewer...", flush=True)
    run([npm, "run", "build:static", "--", "--base", args.base], cwd=web)
    run([*ap, "export-static", "var/site", "--case", "s1233"])
    print("Static site: var/site", flush=True)
    if args.build_only:
        return
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    url = f"http://127.0.0.1:{args.port}/"
    os.chdir(ROOT / "var" / "site")

    class Handler(SimpleHTTPRequestHandler):
        def handle(self) -> None:
            with suppress(BrokenPipeError, ConnectionResetError):
                super().handle()

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"\nOpen {url}\nPress Ctrl+C to stop.", flush=True)
    if not args.no_open:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(
            "\nPreparation failed. Fix the error above and rerun python demo.py.", file=sys.stderr
        )
        raise SystemExit(exc.returncode) from exc
