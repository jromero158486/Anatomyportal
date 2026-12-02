from __future__ import annotations

from pathlib import Path

import pytest

from anatomy_portal.phantom import write_phantom_case


@pytest.fixture
def phantom_case(tmp_path: Path) -> Path:
    return write_phantom_case(tmp_path / "case")
