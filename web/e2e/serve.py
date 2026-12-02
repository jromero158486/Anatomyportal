"""Portable fixture and HTTP server for Playwright."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from contextlib import suppress
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run(args: list[str], cwd: Path = ROOT) -> None:
    subprocess.run(args, cwd=cwd, check=True)  # noqa: S603


def cli(*args: str) -> None:
    run([sys.executable, "-c", "from anatomy_portal.cli import app; app()", *args])


def fixture() -> Path:
    out = ROOT / "var" / "e2e"
    if (
        not (out / "evaluations/phantom/evaluation.json").exists()
        or not (out / "cases/phantom_mr/meshes.json").exists()
    ):
        cli("phantom", str(out / "raw"), "--axcodes", "LPS")
        cli("preprocess", str(out / "raw"), str(out / "cases/phantom"), "--subject", "phantom")
        cli("mesh", str(out / "cases/phantom"))
        cli("segment", str(out / "cases/phantom"), "--model", "synthetic")
        cli("cryo", str(out / "cases/phantom"), "--synthetic")
        cli("phantom", str(out / "raw_mr"), "--axcodes", "LPS", "--modality", "MRI")
        cli(
            "preprocess",
            str(out / "raw_mr"),
            str(out / "cases/phantom_mr"),
            "--modality",
            "MRI",
            "--subject",
            "phantom",
        )
        cli("mesh", str(out / "cases/phantom_mr"))
        cli(
            "evaluate",
            str(out / "cases/phantom"),
            "--organ",
            "liver",
            "--organ",
            "spleen",
            "--method",
            "nearest",
            "--method",
            "sdf",
            "--method",
            "random-walker",
            "--method",
            "model:synthetic",
            "--root",
            str(out / "evaluations"),
            "--name",
            "phantom",
        )
    return out / "cases"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--static", action="store_true")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    data = Path(os.environ["AP_DATA"]).resolve() if os.environ.get("AP_DATA") else fixture()
    if not args.static:
        cli("serve", "--data", str(data), "--web", "web/dist", "--port", str(args.port))
        return
    base = os.environ.get("AP_BASE", "/anatomy-portal/")
    if (
        not base.startswith("/")
        or not base.endswith("/")
        or any(part in (".", "..") for part in base.split("/"))
    ):
        parser.error("AP_BASE must be an absolute URL path without . or .. segments")
    if os.environ.get("AP_STATIC_SITE"):
        site = Path(os.environ["AP_STATIC_SITE"]).resolve()
        if not (site / "index.html").is_file():
            parser.error("AP_STATIC_SITE must contain the exported site's index.html")

        class Handler(SimpleHTTPRequestHandler):
            def handle(self) -> None:
                with suppress(BrokenPipeError, ConnectionResetError):
                    super().handle()

            def do_GET(self) -> None:
                if not self.path.startswith(base):
                    self.send_error(404)
                    return
                self.path = self.path[len(base) - 1 :]
                super().do_GET()

        server = ThreadingHTTPServer(
            ("127.0.0.1", args.port), partial(Handler, directory=str(site))
        )
        print(f"Serving {site} at {base}", flush=True)
        server.serve_forever()
        return
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if not npm:
        parser.error("npm is required")
    run([npm, "run", "build:static", "--", "--base", base], cwd=ROOT / "web")
    root = ROOT / "var" / "site-e2e"
    destination = (root / base.strip("/")).resolve()
    if not destination.is_relative_to(root.resolve()):
        parser.error("AP_BASE escapes the fixture directory")
    cli(
        "export-static",
        str(destination),
        "--data",
        str(data),
        "--case",
        os.environ.get("AP_CASE", "phantom"),
        "--web",
        "web/dist-static",
    )
    run(
        [
            sys.executable,
            "-m",
            "http.server",
            str(args.port),
            "--bind",
            "127.0.0.1",
            "-d",
            str(root),
        ]
    )


if __name__ == "__main__":
    main()
