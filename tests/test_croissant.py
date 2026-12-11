"""Tests for the Croissant metadata."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from gridfm_datakit_distr.cli import app
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.croissant import (
    CONFORMS_TO,
    PLACEHOLDER,
    RAI_PLACEHOLDERS,
    croissant,
    validate,
    write_croissant,
)
from gridfm_datakit_distr.solve.executor import generate
from tests.test_executor import catalog, config


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("croissant")
    out = root / "out"
    generate(config(), out, catalog=catalog(root), root=root)
    assert not (out / "croissant.json").exists()  # opt-in: written by the CLI only
    return out


def test_the_cli_writes_it(dataset: Path) -> None:
    result = CliRunner().invoke(app, ["croissant", str(dataset)])
    assert result.exit_code == 0, result.output
    assert "valid" not in result.output  # validation is opt-in
    doc = json.loads((dataset / "croissant.json").read_text(encoding="utf-8"))
    assert doc == croissant(dataset)  # deterministic: no date, no machine
    assert doc["conformsTo"] == CONFORMS_TO
    assert doc["name"] == "d"
    assert doc["license"] == ["https://spdx.org/licenses/CC0-1.0.html"]  # the test source's


def test_record_sets_follow_the_schema(dataset: Path) -> None:
    doc = croissant(dataset)
    sets = {r["name"]: r for r in doc["recordSet"]}
    assert {"scenarios/node_results", "states/states"} <= set(sets)
    assert not any(name.startswith("views/") for name in sets)  # no view by default
    for name, record_set in sets.items():
        expected = {**schema.SCENARIO_TABLES, **schema.TABLES}[name]
        assert [f["name"] for f in record_set["field"]] == expected.names, name
    files = {d["@id"]: d for d in doc["distribution"]}
    states = files["states/states-files"]
    assert (states["@type"], states["includes"]) == ("cr:FileSet", "states/states/*.parquet")
    catalog = files["catalog/networks-files"]
    digest = hashlib.sha256((dataset / "catalog" / "networks.parquet").read_bytes()).hexdigest()
    assert (catalog["@type"], catalog["sha256"]) == ("cr:FileObject", digest)
    assert files["scenarios/node_results-files"]["includes"] == "scenarios/node_results/*.parquet"
    assert not any("passport" in d for d in files)
    assert doc["citeAs"] == "-"  # catalog/networks.citation of the test source
    assert all(doc[k] == PLACEHOLDER for k in RAI_PLACEHOLDERS)
    assert doc["rai:dataCollectionType"] == "Simulation"


def test_record_sets_describe_the_stored_columns(dataset: Path, tmp_path: Path) -> None:
    """A dataset of an earlier schema, without a column added since: it is not declared."""
    old = tmp_path / "old"
    shutil.copytree(dataset, old)
    for part in (old / "scenarios" / "scenario_meta").glob("*.parquet"):
        pq.write_table(pq.read_table(part).drop_columns(["n_pv_tripped"]), part)
    sets = {r["name"]: r for r in croissant(old)["recordSet"]}
    names = [f["name"] for f in sets["scenarios/scenario_meta"]["field"]]
    assert "n_pv_tripped" not in names
    assert names == [n for n in schema.SCENARIO_META.names if n != "n_pv_tripped"]


@pytest.mark.filterwarnings("ignore::DeprecationWarning")  # rdflib, inside mlcroissant
def test_it_passes_the_official_validator(dataset: Path) -> None:
    """Validation with mlcroissant (needs the 'croissant' extra, outside the dev environment)."""
    mlc = pytest.importorskip("mlcroissant")
    path = write_croissant(dataset)
    warnings = validate(path)
    assert all("datePublished" in w for w in warnings)  # recommended; a date breaks determinism
    loaded = mlc.Dataset(jsonld=str(path))
    meta = list(loaded.records(record_set="scenarios/scenario_meta"))
    assert len(meta) == 20


def custom_licence(dataset: Path, out: Path) -> Path:
    """A copy of ``dataset`` whose networks carry ``custom``, a custom network's default licence."""
    import pyarrow as pa

    shutil.copytree(dataset, out)
    path = out / "catalog" / "networks.parquet"
    table = pq.read_table(path)
    column = pa.array(["custom"] * table.num_rows, pa.string())
    pq.write_table(
        table.set_column(table.schema.get_field_index("license"), "license", column), path
    )
    return out


def test_a_custom_networks_licence_is_kept_as_given(dataset: Path, tmp_path: Path) -> None:
    """``custom`` is no SPDX id: no spdx.org URL for it."""
    assert croissant(custom_licence(dataset, tmp_path / "c"))["license"] == ["custom"]


@pytest.mark.filterwarnings("ignore::DeprecationWarning")  # rdflib, inside mlcroissant
def test_a_custom_licence_passes_the_official_validator(dataset: Path, tmp_path: Path) -> None:
    pytest.importorskip("mlcroissant")
    path = write_croissant(custom_licence(dataset, tmp_path / "c"))
    assert all("datePublished" in w for w in validate(path))


OPF_TABLES = ("opf/opf_meta", "opf/opf_der", "opf/opf_node_results")


@pytest.fixture(scope="module")
def opf_dataset(dataset: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A copy of ``dataset`` with OPF tables as ``generate`` lays them out (written here: the
    croissant environment has no CasADi)."""
    import pyarrow as pa

    from tests.test_stats import opf_meta

    out = tmp_path_factory.mktemp("croissant_opf") / "out"
    shutil.copytree(dataset, out)
    der = pa.Table.from_pylist(
        [{"scenario_id": 0, "element_idx": 0, "p_w": 1.0, "q_var": 0.0, "q_max_var": 1.0,
          "c1": 0.0, "c2": 0.0}],
        schema=schema.OPF_DER,
    )  # fmt: skip
    nodes = pq.read_table(min((dataset / "scenarios" / "node_results").glob("*.parquet")))
    for name, table in zip(OPF_TABLES, (opf_meta(dataset), der, nodes), strict=True):
        (out / name).mkdir(parents=True)
        pq.write_table(table, out / name / "part-00000-0000.parquet")
    return out


def test_an_opf_dataset_declares_its_opf_tables(opf_dataset: Path) -> None:
    sets = {r["name"]: r for r in croissant(opf_dataset)["recordSet"]}
    for name in OPF_TABLES:
        assert [f["name"] for f in sets[name]["field"]] == schema.SCENARIO_TABLES[name].names
    files = {d["@id"]: d for d in croissant(opf_dataset)["distribution"]}
    assert files["opf/opf_meta-files"]["includes"] == "opf/opf_meta/*.parquet"


@pytest.mark.filterwarnings("ignore::DeprecationWarning")  # rdflib, inside mlcroissant
def test_an_opf_dataset_passes_the_official_validator(opf_dataset: Path) -> None:
    mlc = pytest.importorskip("mlcroissant")
    path = write_croissant(opf_dataset)
    assert all("datePublished" in w for w in validate(path))
    loaded = mlc.Dataset(jsonld=str(path))
    assert len(list(loaded.records(record_set="opf/opf_meta"))) == 20
