from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from anatomy_portal.cli import app

runner = CliRunner()


def test_cli_phantom_validate_preprocess(tmp_path: Path) -> None:
    case = tmp_path / "case"
    assert runner.invoke(app, ["phantom", str(case), "--axcodes", "LPS"]).exit_code == 0
    res = runner.invoke(app, ["validate", str(case), "--json", str(tmp_path / "v.json")])
    assert res.exit_code == 0, res.output
    assert "itk_cross_check" in res.output
    res = runner.invoke(app, ["preprocess", str(case), str(tmp_path / "out"), "--spacing", "3"])
    assert res.exit_code == 0, res.output
    assert "5 structures present" in res.output


def test_cli_datasets_lists_licences() -> None:
    res = runner.invoke(app, ["datasets"])
    assert res.exit_code == 0
    assert "CC-BY-4.0" in res.output and "NOT approved" in res.output
