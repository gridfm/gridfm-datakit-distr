"""The reader opens only the parts it needs, keeps bounded caches and reads the OPF tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.io import reader as reader_module
from gridfm_datakit_distr.io.model_parquet import YPRIM_STATE
from gridfm_datakit_distr.io.reader import (
    DatasetReader,
    VariantTables,
    node_voltages,
    read_table,
    read_table_or_none,
)
from gridfm_datakit_distr.io.writer import parse_part_key, part_key, read_states
from gridfm_datakit_distr.model.cache import BoundedCache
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
    for table in ("variants/variants", "variants/nodes", "scenarios/node_results",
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


def test_a_bounded_cache_drops_the_least_recently_used() -> None:
    cache: BoundedCache[str, int] = BoundedCache(2)
    made: list[str] = []

    def make(key: str) -> int:
        made.append(key)
        return len(made)

    assert cache.get_or_set("a", lambda: make("a")) == 1
    assert cache.get_or_set("b", lambda: make("b")) == 2
    assert cache.get_or_set("a", lambda: make("a")) == 1  # held: not made again, now recent
    cache.set("c", 3)  # drops b, the least recently used
    assert "b" not in cache
    assert len(cache) == 2
    assert cache.get("b") is None
    assert cache["a"] == 1
    assert made == ["a", "b"]
    with pytest.raises(KeyError):
        cache["b"]


def test_part_keys_round_trip() -> None:
    assert parse_part_key(Path(f"x/part-{part_key(3, 12)}.parquet")) == (3, 12)
    assert parse_part_key(Path(f"part-{part_key(0, 1, 42)}.parquet")) == (0, 1, 42)


def test_node_voltages_take_one_block_per_scenario_in_node_order() -> None:
    def part(sids: list[int], idx: list[int]) -> pa.Table:
        v = np.arange(len(sids), dtype=np.float64)
        return pa.table({"scenario_id": sids, "node_idx": idx, "v_re": v, "v_im": -v})

    sids, v = node_voltages(part([7, 7, 3, 3], [0, 1, 0, 1]), 2, "p")
    assert sids.tolist() == [7, 3]
    assert np.array_equal(v, np.array([[0, 1 - 1j], [2 - 2j, 3 - 3j]]))
    for bad in (part([7, 7, 3], [0, 1, 0]), part([7, 7, 3, 3], [1, 0, 0, 1]),
                part([7, 3, 3, 7], [0, 1, 0, 1])):  # fmt: skip
        with pytest.raises(ValueError, match=r"^p: "):
            node_voltages(bad, 2, "p")


def test_a_missing_table_reads_as_none_and_creates_nothing(tmp_path: Path) -> None:
    assert read_table_or_none(tmp_path / "scenarios" / "scenario_meta") is None
    with pytest.raises(FileNotFoundError):
        read_table(tmp_path / "scenarios" / "scenario_meta")
    assert list(tmp_path.iterdir()) == []


def test_the_model_of_a_scenario_at_its_state(dataset: Path) -> None:
    """The reader's model at a scenario's state is the one rebuilt from the stored tables, the
    same object for every scenario of that state."""
    r = DatasetReader(dataset)
    ids = [m["scenario_id"] for m in r.meta.to_pylist() if m["state_id"] is not None]
    seen = 0
    for sc in r.scenarios(ids):
        key = sc.variant.part_key
        states = read_states(dataset, YPRIM_STATE, key=key)
        expected = VariantTables(dataset, key).model(sc.state_id)
        model = r.state_model(sc)
        assert model == expected
        assert r.state_model(sc) is model
        if states is not None:
            assert all(e.yprim is not None for e in model.elements if e.enabled and e.is_pd)
            seen += 1
    assert seen  # a variant with tap-dependent elements was checked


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
    every = [m["scenario_id"] for m in meta][::-1]
    labels = {o.scenario_id: o for o in r.opf_scenarios(every)}
    assert list(labels) == every
    assert all((o.v is None) == (o.opf_status not in LABEL_STATUSES) for o in labels.values())
    for sid in solved:
        mine = nodes.filter(pc.equal(nodes["scenario_id"], sid)).sort_by("node_idx")
        v = mine["v_re"].to_numpy() + 1j * mine["v_im"].to_numpy()
        assert np.array_equal(labels[sid].v, v)
        der = tables["opf/opf_der"].filter(pc.equal(tables["opf/opf_der"]["scenario_id"], sid))
        assert labels[sid].der_element_idx.tolist() == der["element_idx"].to_pylist()
        assert labels[sid].der_q_var.tolist() == der["q_var"].to_pylist()
