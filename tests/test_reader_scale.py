"""The reader opens only the parts it needs, keeps bounded caches and reads the OPF tables."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.io import reader as reader_module
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.io.writer import part_key
from gridfm_datakit_distr.model.ids import split_scenario_id
from gridfm_datakit_distr.solve.executor import generate
from tests.test_executor import catalog, config


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("reader_scale")
    generate(config(), root / "out", catalog=catalog(root), root=root)
    return root / "out"


def test_a_variant_and_its_scenarios_read_their_own_parts_only(
    dataset: Path, tmp_path: Path
) -> None:
    """Another variant's parts are not opened: here they are made unreadable."""
    import shutil

    copy = tmp_path / "copy"
    shutil.copytree(dataset, copy)
    meta = DatasetReader(copy).meta.to_pylist()
    first = next(m for m in meta if m["pf_status"] == "converged")
    i, k, _ = split_scenario_id(first["scenario_id"])
    for table in ("variants/source", "variants/source_yprim", "scenarios/node_results",
                  "scenarios/loads", "scenarios/der"):  # fmt: skip
        for part in (copy / table).glob("part-*.parquet"):
            if not part.stem.startswith(f"part-{part_key(i, k)}"):
                part.write_bytes(b"not parquet")
    (sc,) = DatasetReader(copy).scenarios([first["scenario_id"]])
    assert sc.v is not None
    assert sc.variant.variant_id == first["variant_id"]


def test_the_caches_are_bounded(dataset: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reader_module, "MAX_CACHED_VARIANTS", 2)
    r = DatasetReader(dataset)
    ids = [m["scenario_id"] for m in r.meta.to_pylist() if m["pf_status"] == "converged"]
    variants = {m["variant_id"] for m in r.meta.to_pylist()}
    assert len(variants) > 2
    for _ in r.scenarios(ids):
        assert len(r._variants) <= 2


def test_the_opf_tables_of_some_scenarios(tmp_path: Path) -> None:
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.opf.labels import LABEL_STATUSES
    from tests.circuits import opf_catalog
    from tests.test_opf_labels import config as opf_config

    out = tmp_path / "out"
    generate(opf_config(**{"networks.include": ["t/lv"]}), out, catalog=opf_catalog(tmp_path),
             root=tmp_path)  # fmt: skip
    r = DatasetReader(out)
    meta = pq.read_table(out / "opf" / "opf_meta").to_pylist()
    solved = [m["scenario_id"] for m in meta if m["opf_status"] in LABEL_STATUSES][:2]
    assert solved
    tables = r.opf(solved)
    assert sorted(set(tables["opf/opf_meta"].column("scenario_id").to_pylist())) == sorted(solved)
    assert set(tables["opf/opf_der"].column("scenario_id").to_pylist()) <= set(solved)
    nodes = tables["opf/opf_node_results"]
    assert set(nodes.column("scenario_id").to_pylist()) == set(solved)
