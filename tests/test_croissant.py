"""Tests for the Croissant metadata."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from gridfm_datakit_distr.cli import app
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.card import known_limitations, rated_elements
from gridfm_datakit_distr.io.croissant import (
    CONFORMS_TO,
    PLACEHOLDER,
    RAI_FIELDS,
    RAI_PLACEHOLDERS,
    check_rai,
    croissant,
    validate,
    write_croissant,
)
from gridfm_datakit_distr.io.manifest import MANIFEST, Manifest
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
    assert not any(name.startswith(("trajectories/", "plans/")) for name in sets)  # QSTS only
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


def with_config(dataset: Path, out: Path, edit: Callable[[dict[str, Any]], object]) -> Path:
    """A copy of ``dataset`` whose manifest's resolved config ``edit`` changed in place."""
    shutil.copytree(dataset, out)
    data = json.loads((out / MANIFEST).read_text(encoding="utf-8"))
    edit(data["config"])
    (out / MANIFEST).write_text(json.dumps(data), encoding="utf-8")
    return out


def test_the_rai_fields_this_generator_knows(dataset: Path) -> None:
    doc = croissant(dataset)
    catalog = pq.read_table(dataset / "catalog" / "networks.parquet").to_pylist()
    rated = rated_elements(dataset)
    assert doc["rai:dataLimitations"] == known_limitations(Manifest.load(dataset), catalog, rated)
    assert doc["rai:dataLimitations"][-1].startswith("Only 0 of ")  # no ampacity declared
    collection = doc["rai:dataCollection"]
    assert collection.startswith("Simulated with gridfm-datakit-distr and OpenDSS. Published ")
    expected = (
        "2 variant(s) each and",
        "loads from synthetic profiles;",
        "rooftop PV on a clear sky at a drawn latitude and day;",
        "regulator and capacitor controls (static_settle).",
    )
    assert all(text in collection for text in expected), collection
    for text in ("OpenDSS circuits", "topology", "ZIP", "volt-", "wind", "storage", "OPF"):
        assert text not in collection
    assert set(RAI_PLACEHOLDERS) | {"rai:dataCollection", "rai:dataCollectionType"} <= set(
        RAI_FIELDS
    )


def test_the_rai_fields_follow_the_config(dataset: Path, tmp_path: Path) -> None:
    def edit(config: dict[str, Any]) -> None:
        config["variants"]["topology"] = {"switch_reconfigurations": 1, "n_minus_1_outages": 0}
        config["loads"].update(provider="network_loadshapes", zip={})
        config["pv"].update(volt_watt={}, trip={}, reactive={"mode": "volt_var"})
        config.update(wind={"penetration": 0.1}, storage={"share": 0.5}, dg={}, opf={})
        config["scenarios"]["source_unbalance"] = 0.02

    out = with_config(dataset, tmp_path / "all", edit)
    doc = croissant(out)
    expected = (
        "topology changes included",
        "the networks' loadshapes with ZIP voltage",
        "(volt-var, volt-watt, voltage trips)",
        "small wind turbines",
        "battery storage",
        "dispatchable generators",
        "with a negative sequence",
        "OPF labels: the minimum-cost",
    )
    assert all(text in doc["rai:dataCollection"] for text in expected), doc["rai:dataCollection"]
    added = len(doc["rai:dataLimitations"]) - len(croissant(dataset)["rai:dataLimitations"])
    assert added == 5  # profiles, inverter controls, wind, storage, OPF


def test_the_rai_fields_of_an_earlier_config(dataset: Path, tmp_path: Path) -> None:
    """A dataset of an earlier version lacks the keys added since: they count as off."""

    def edit(config: dict[str, Any]) -> None:
        for key in ("wind", "storage", "dg", "opf"):
            del config[key]
        for key in ("trip", "volt_watt", "reactive"):
            del config["pv"][key]
        del config["variants"]["topology"], config["loads"]["zip"]
        del config["scenarios"]["source_unbalance"]

    doc = croissant(with_config(dataset, tmp_path / "old", edit))
    assert doc["rai:dataCollection"] == croissant(dataset)["rai:dataCollection"]
    assert doc["rai:dataLimitations"] == croissant(dataset)["rai:dataLimitations"]


def with_sources(dataset: Path, out: Path, sources: list[str]) -> Path:
    """A copy of ``dataset`` whose networks have the ``catalog/networks.source`` ``sources``."""
    import pyarrow as pa

    shutil.copytree(dataset, out)
    path = out / "catalog" / "networks.parquet"
    table = pq.read_table(path)
    column = pa.array(sources, pa.string())
    pq.write_table(table.set_column(table.schema.get_field_index("source"), "source", column), path)
    return out


def test_custom_networks_in_the_rai_fields(dataset: Path, tmp_path: Path) -> None:
    mixed = croissant(with_sources(dataset, tmp_path / "mixed", ["local", "src"]))
    assert mixed["rai:dataCollection"].startswith(
        "Simulated with gridfm-datakit-distr and OpenDSS. Published distribution network models "
        "and users' own OpenDSS circuits (catalog/networks: "
    )
    assert mixed["rai:dataLimitations"][-1].startswith("Custom networks (source `local`)")
    local = croissant(with_sources(dataset, tmp_path / "local", ["local", "local"]))
    assert local["rai:dataCollection"].startswith(
        "Simulated with gridfm-datakit-distr and OpenDSS. Users' own OpenDSS circuits ("
    )


RAI = {
    "rai:dataBiases": "Feeders of three countries only.",
    "rai:dataUseCases": ["Power-flow surrogates", "State estimation"],
    "rai:dataLimitations": "Our own words.",
    "rai:dataAnnotationProtocol": "None: simulated labels.",
}


def test_the_publisher_sets_rai_fields(dataset: Path) -> None:
    base, doc = croissant(dataset), croissant(dataset, rai=RAI)
    assert {k: doc[k] for k in RAI} == RAI
    assert list(doc) == [*base, "rai:dataAnnotationProtocol"]  # replaced in place, new ones last
    assert {k: v for k, v in doc.items() if k not in RAI} == {
        k: v for k, v in base.items() if k not in RAI
    }
    assert json.loads(write_croissant(dataset, rai=RAI).read_text(encoding="utf-8")) == doc


@pytest.mark.parametrize(
    ("rai", "message"),
    [
        ({"rai:dataBias": "x"}, r"'rai:dataBias' is not a Croissant RAI field$"),
        ({"dataBiases": "x"}, r"\(did you mean 'rai:dataBiases'\?\)"),
        ({"rai:dataBiases": 3}, r"rai:dataBiases: expected a non-empty string or a list of them"),
        ({"rai:dataBiases": " "}, "expected a non-empty string"),
        ({"rai:dataBiases": []}, "expected a non-empty string"),
        ({"rai:dataBiases": ["a", ""]}, "expected a non-empty string"),
        ({"rai:dataBiases": {"a": "b"}}, "expected a non-empty string"),
        (["rai:dataBiases"], "expected a mapping of rai:\\* fields, got list"),
    ],
)
def test_bad_rai_fields_are_refused(dataset: Path, rai: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        check_rai(rai)
    with pytest.raises(ValueError, match=message):
        croissant(dataset, rai=rai)


def test_every_bad_rai_field_is_reported() -> None:
    with pytest.raises(ValueError, match=r"'x' is not .*; 'y' is not "):
        check_rai({"x": "a", "rai:dataBiases": "ok", "y": "b"})


def test_the_cli_takes_rai_fields(dataset: Path, tmp_path: Path) -> None:
    runner = CliRunner()
    yaml_file = tmp_path / "rai.yaml"
    yaml_file.write_text(
        "rai:dataBiases: Feeders of three countries only.\n"
        "rai:dataUseCases:\n  - Power-flow surrogates\n  - State estimation\n"
        "rai:dataLimitations: 'Our own words.'\n"
        "rai:dataAnnotationProtocol: 'None: simulated labels.'\n"
    )
    json_file = tmp_path / "rai.json"
    json_file.write_text(json.dumps(RAI, indent="\t"))  # tabs: JSON, not YAML
    for path in (yaml_file, json_file):
        result = runner.invoke(app, ["croissant", str(dataset), "--rai", str(path)])
        assert result.exit_code == 0, result.output
        written = json.loads((dataset / "croissant.json").read_text(encoding="utf-8"))
        assert written == croissant(dataset, rai=RAI)
    bad = {
        "unknown.yaml": "rai:dataBias: x\n",
        "list.yaml": "- rai:dataBiases\n",
        "broken.yaml": "rai:dataBiases: [unclosed\n",
        "broken.json": "{",
        "empty.yaml": "",
    }
    for name, text in bad.items():
        (tmp_path / name).write_text(text)
    for path in [*(tmp_path / name for name in bad), tmp_path / "missing.yaml"]:
        result = runner.invoke(app, ["croissant", str(dataset), "--rai", str(path)])
        assert result.exit_code == 2, (path.name, result.output)
        assert result.output.startswith(f"error: {path}: "), result.output
    write_croissant(dataset)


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


@pytest.mark.filterwarnings("ignore::DeprecationWarning")  # rdflib, inside mlcroissant
def test_every_rai_field_passes_the_official_validator(dataset: Path, tmp_path: Path) -> None:
    """Each RAI field set by the publisher, a list where the specification allows several."""
    mlc = pytest.importorskip("mlcroissant")
    rai: dict[str, Any] = {key: f"Text of {key}." for key in RAI_FIELDS}
    timeframe = ["2026-01-01", "2026-02-01"]
    rai.update({"rai:dataCollectionTimeframe": timeframe, "rai:dataCollectionTimeFrame": timeframe})
    rai.update(RAI)
    out = tmp_path / "all"
    shutil.copytree(dataset, out)
    path = write_croissant(out, rai=rai)
    assert all("datePublished" in w for w in validate(path))
    metadata = mlc.Dataset(jsonld=str(path)).metadata
    assert metadata.data_biases == [RAI["rai:dataBiases"]]
    assert metadata.data_use_cases == RAI["rai:dataUseCases"]
    assert metadata.data_limitations == [RAI["rai:dataLimitations"]]
    manipulation = rai["rai:dataDataManipulationProtocol"]
    assert metadata.data_manipulation_protocol == manipulation  # mlcroissant's spelling
    assert [d.date().isoformat() for d in metadata.data_collection_timeframe] == timeframe
    generated = mlc.Dataset(jsonld=str(write_croissant(dataset))).metadata
    assert generated.data_limitations == croissant(dataset)["rai:dataLimitations"]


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
