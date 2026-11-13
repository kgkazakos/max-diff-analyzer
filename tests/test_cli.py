"""Tests for the CLI."""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from max_diff_analyzer.cli import cli

FIXTURES = Path(__file__).parent / "fixtures"


def test_cli_analyse_no_llm(tmp_path: Path) -> None:
    runner = CliRunner()
    out = tmp_path / "report.json"
    result = runner.invoke(
        cli,
        [
            "analyse",
            "--items",
            str(FIXTURES / "items.csv"),
            "--tasks",
            str(FIXTURES / "tasks.csv"),
            "--no-llm",
            "--json-output",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out.exists()
    payload = json.loads(out.read_text())
    assert payload["n_respondents"] == 8
    assert payload["llm_backend"] is None
    assert payload["llm_narrative"] is None


def test_cli_analyse_bad_path(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "analyse",
            "--items",
            "/does/not/exist.csv",
            "--tasks",
            str(FIXTURES / "tasks.csv"),
            "--no-llm",
        ],
    )
    assert result.exit_code != 0


def test_cli_version() -> None:
    runner = CliRunner()
    result = runner.invoke(cli, ["--version"])
    assert result.exit_code == 0


def test_cli_help_lists_backends() -> None:
    runner = CliRunner()
    result = runner.invoke(cli, ["analyse", "--help"])
    assert result.exit_code == 0
    assert "claude-opus-4-7" in result.output
    assert "gpt-5.5" in result.output
    assert "gemini-4-argon" in result.output
