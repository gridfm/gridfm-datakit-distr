"""Smoke tests for the package skeleton and the CLI entry point."""

import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import gridfm_datakit_distr
from gridfm_datakit_distr.cli import app
from gridfm_datakit_distr.networks import fetch
from gridfm_datakit_distr.solve import executor


def test_version_is_pep440_like() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+([.-]?(a|b|rc|dev)\d+)?", gridfm_datakit_distr.__version__)


def test_cli_version_prints_package_version() -> None:
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0, result.output
    assert result.output.strip() == gridfm_datakit_distr.__version__


@pytest.mark.network_data
@pytest.mark.parametrize("dry_run", [["--dry-run"], []])
def test_the_cache_is_verified_before_anything_compiles_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dry_run: list[str]
) -> None:
    def changed(source: Any, root: Any = None) -> None:
        raise fetch.ChecksumError(f"{source.id}: a cached file changed since fetch")

    def compiled(*args: Any) -> list[str]:  # the profiles' check compiles cached networks
        pytest.fail("a cached network compiled before its checksums were verified")

    monkeypatch.setattr(executor, "verify_cached", changed)  # the generation's preflight
    monkeypatch.setattr(executor, "profile_issues", compiled)
    config_path = tmp_path / "c.yaml"
    config_path.write_text(
        "dataset_name: d\nscenarios: {n_scenarios_per_variant: 1}\nsettings: {seed: 1}\n"
        "networks: {include: [ieee13]}\n"
    )
    result = CliRunner().invoke(app, ["generate", str(config_path), *dry_run])
    assert result.exit_code == 1, result.output
    assert "changed since fetch" in result.output
