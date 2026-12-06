"""Tests for the Croissant metadata."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.croissant import (
    CONFORMS_TO,
    PLACEHOLDER,
    RAI_PLACEHOLDERS,
    UPSTREAM,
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
    return out


def test_the_executor_writes_it(dataset: Path) -> None:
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
    assert "passports-files" in files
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


PVGIS_RECORD = {
    "source": "PVGIS 5.3 seriescalc, EU Joint Research Centre",
    "attribution": "PVGIS © European Communities, 2001-2026",
    "source_url": "https://joint-research-centre.ec.europa.eu/"
    "photovoltaic-geographical-information-system-pvgis_en",
    "request_url": "https://re.jrc.ec.europa.eu/api/v5_3/seriescalc?lat=53.48&lon=-2.24",
    "latitude": 53.48, "longitude": -2.24, "timezone": "Europe/London", "years": [2020, 2020],
    "radiation_db": "PVGIS-SARAH3", "meteo_db": "ERA5", "slope_deg": 40.0, "azimuth_deg": 0.0,
    "sha256": "0" * 64,
}  # fmt: skip


@pytest.fixture(scope="module")
def pvgis_dataset(dataset: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A copy of ``dataset`` whose manifest records PVGIS series: one network with one series,
    the other with one per orientation class (a list)."""
    out = tmp_path_factory.mktemp("croissant_pvgis") / "out"
    shutil.copytree(dataset, out)
    path = out / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    first, second = data["networks"]
    first["pvgis"] = PVGIS_RECORD
    second["pvgis"] = [PVGIS_RECORD, {**PVGIS_RECORD, "azimuth_deg": 90.0, "sha256": "1" * 64}]
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return out


def test_a_pvgis_dataset_carries_pvgis_licence_and_attribution(
    dataset: Path, pvgis_dataset: Path
) -> None:
    doc = croissant(pvgis_dataset)
    assert doc["license"] == [
        "https://spdx.org/licenses/CC-BY-4.0.html",  # PVGIS's outputs
        "https://spdx.org/licenses/CC0-1.0.html",  # the test source's
    ]
    cites = doc["citeAs"].split("\n\n")
    assert cites == [
        "-",  # the test source's citation
        f"{PVGIS_RECORD['attribution']} ({PVGIS_RECORD['source_url']})",
        UPSTREAM["SARAH"],
        UPSTREAM["ERA5"],
    ]
    assert "EUMETSAT" in cites[2]
    assert "10.5676/EUM_SAF_CM/SARAH/V003" in cites[2]
    assert "Copernicus Climate Change Service" in cites[3]
    assert "ECMWF" in cites[3]
    plain = croissant(dataset)  # without PVGIS series: nothing added
    assert (plain["license"], plain["citeAs"]) == (["https://spdx.org/licenses/CC0-1.0.html"], "-")


def test_only_the_databases_used_are_acknowledged(pvgis_dataset: Path, tmp_path: Path) -> None:
    out = tmp_path / "era5"
    shutil.copytree(pvgis_dataset, out)
    path = out / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for n in data["networks"]:
        n["pvgis"] = {**PVGIS_RECORD, "radiation_db": "PVGIS-ERA5"}
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    assert UPSTREAM["SARAH"] not in croissant(out)["citeAs"]
    assert UPSTREAM["ERA5"] in croissant(out)["citeAs"]


@pytest.mark.filterwarnings("ignore::DeprecationWarning")  # rdflib, inside mlcroissant
@pytest.mark.parametrize("kind", ["opf", "pvgis"])
def test_opf_and_pvgis_datasets_pass_the_official_validator(
    kind: str, request: pytest.FixtureRequest
) -> None:
    mlc = pytest.importorskip("mlcroissant")
    root: Path = request.getfixturevalue(f"{kind}_dataset")
    path = write_croissant(root)
    assert all("datePublished" in w for w in validate(path))
    loaded = mlc.Dataset(jsonld=str(path))
    name = "opf/opf_meta" if kind == "opf" else "scenarios/scenario_meta"
    assert len(list(loaded.records(record_set=name))) == 20
