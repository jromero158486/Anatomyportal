"""Record input/output hashes, parameters, versions and Git state for processing runs."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from anatomy_portal import __version__
from anatomy_portal.registry import REPO_ROOT


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> dict[str, object]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(  # noqa: S603
                ["git", *args],  # noqa: S607
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
        except FileNotFoundError:
            return ""

    commit = run("rev-parse", "HEAD")
    return {
        "commit": commit or None,
        "dirty": bool(run("status", "--porcelain")) if commit else None,
    }


def environment() -> dict[str, str]:
    return {
        "anatomy_portal": __version__,
        "python": platform.python_version(),
        "nibabel": version("nibabel"),
        "SimpleITK": version("SimpleITK"),
        "numpy": version("numpy"),
    }


def file_entries(paths: list[Path], root: Path) -> list[dict[str, object]]:
    return [
        {
            "path": p.relative_to(root).as_posix(),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        for p in sorted(paths)
    ]


def write_run_record(path: Path, record: dict[str, object]) -> None:
    full = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": git_state(),
        "environment": environment(),
        **record,
    }
    path.write_text(json.dumps(full, indent=2) + "\n", encoding="utf-8")
