"""``inspect``: the summary of a diagnosed network, and the ``catalog/networks`` row generation
builds without the diagnosis."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gridfm_datakit_distr.cli import app
from gridfm_datakit_distr.networks.catalog import load_catalog
from gridfm_datakit_distr.networks.prepare import inspect_text, network_record, prepare_network
from tests.test_executor import catalog

SNAPSHOT = Path(__file__).parent / "snapshots" / "inspect_ieee13.txt"


def test_inspect_rejects_unknown_networks() -> None:
    result = CliRunner().invoke(app, ["inspect", "no_such_network"])
    assert result.exit_code == 2
    assert "unknown network 'no_such_network'" in result.output


def test_inspect_needs_the_fetched_source(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["inspect", "ieee13", "--cache", str(tmp_path)])
    assert result.exit_code == 1
    assert "fetch epri_ieee" in result.output


@pytest.mark.network_data
def test_inspect_ieee13_snapshot(network_master: Callable[[str], Path]) -> None:
    network_master("ieee13")  # skips without the cache
    result = CliRunner().invoke(app, ["inspect", "ieee13"])
    assert result.exit_code == 0, result.output
    # To refresh after an intended change: gridfm_datakit_distr inspect ieee13 > <SNAPSHOT>
    assert result.output == SNAPSHOT.read_text(encoding="utf-8")


@pytest.mark.network_data
def test_inspect_states_the_recipe(network_master: Callable[[str], Path]) -> None:
    network_master("ieee34")
    cat = load_catalog()
    network = cat.network("ieee34")
    text = inspect_text(prepare_network(network), cat.source(network.source).license)
    assert "recipe: 6 extra commands, base loads as_is" in text
    assert text.endswith("checks: all pass\n")


@pytest.mark.parametrize("network_id", ["t/feeder", "t/reg"])
def test_the_catalog_row_agrees_with_the_diagnosis(tmp_path: Path, network_id: str) -> None:
    """The row ``generate`` writes from the loaded network has the power base and the neutral
    representation the diagnosis reports, and the catalog source's provenance."""
    cat = catalog(tmp_path)
    network = cat.network(network_id)
    prepared = prepare_network(network, root=tmp_path)
    source = cat.source(network.source)
    row = network_record(prepared, source)
    assert row["s_base_va"] == prepared.s_base[0]
    assert row["neutral_representation"] == prepared.neutral.representation
    assert (row["license"], row["citation"], row["source_sha256"]) == (
        source.license, source.citation, source.manifest_sha256,
    )  # fmt: skip
    assert (row["n_nodes"], row["n_elements"]) == (
        prepared.model.n_nodes, len(prepared.model.elements),
    )  # fmt: skip
