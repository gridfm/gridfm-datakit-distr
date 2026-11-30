"""Tests for the dry run's counts and the dataset summary."""

from __future__ import annotations

from pathlib import Path

import pytest

from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.stats.compute import summary, summary_text
from tests.test_executor import catalog, config


def test_the_dry_run_counts_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from gridfm_datakit_distr.cli import app
    from gridfm_datakit_distr.networks import cache
    from gridfm_datakit_distr.networks import catalog as catalog_module

    monkeypatch.setattr(catalog_module, "load_catalog", lambda: catalog(tmp_path))
    monkeypatch.setattr(cache, "is_fetched", lambda source, root=None: True)
    path = tmp_path / "c.yaml"
    path.write_text(
        "dataset_name: d\nnetworks: {include: ['t/*']}\nsettings: {seed: 1, chunk_size: 2}\n"
        "variants: {n_variants: 2}\nscenarios: {n_scenarios_per_variant: 3}\n"
    )
    data = tmp_path / "data"
    args = ["generate", str(path), "--cache", str(tmp_path), "--data-dir", str(data), "--dry-run"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    # 2 networks x 2 variants x 2 chunks (3 scenarios in chunks of at most 2)
    assert "2 network(s) x 2 variant(s) x 3 scenarios = 12 scenarios in 8 units of at most 2" in (
        result.output
    )
    assert "  t/feeder: " in result.output
    assert " customers" in result.output
    assert not data.exists()


def test_summary_of_a_dataset(tmp_path: Path) -> None:
    out = tmp_path / "out"
    generate(config(), out, catalog=catalog(tmp_path), root=tmp_path)
    s = summary(out)
    assert s.units == {"done": 12}
    assert sum(sum(c.values()) for c in s.scenarios.values()) == 20
    assert s.views == {}  # no view by default
    text = summary_text(s)
    assert text.startswith("dataset d (schema ")
    assert "t/reg:" in text
