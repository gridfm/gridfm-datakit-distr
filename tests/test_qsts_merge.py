"""Merging QSTS datasets by identity: whole paths appended at the end, networks renumbered, the
same data as a fresh generation of the merged config.

The regulated feeder of :mod:`tests.test_qsts_dataset` at ``R=2, T=7, C=3`` (6 parts per variant,
where ``ceil(R*T/C)`` gives 5), ``residual_sample_rate=1`` (the KCL sample depends on the id).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io.manifest import Manifest
from gridfm_datakit_distr.io.merge import merge
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.model.ids import scenario_id
from gridfm_datakit_distr.networks.catalog import ArchivesSource, Catalog, Network
from gridfm_datakit_distr.solve.executor import generate
from tests.circuits import write_circuit
from tests.test_qsts_dataset import CONFIG, FEEDER, TIMINGS

NETWORKS = ("t/a", "t/b")


def two_networks(root: Path) -> Catalog:
    """Two networks of the same circuit."""
    for name in ("a", "b"):
        write_circuit(root / "src" / name, FEEDER)
    source = ArchivesSource(
        kind="archives", id="src", title="test", homepage="-", license="CC0-1.0",
        citation="-", archives={},
    )  # fmt: skip
    return Catalog(
        sources={"src": source},
        networks={n: Network(id=n, source="src", master=f"{n[2:]}/master.dss") for n in NETWORKS},
    )


def cfg(include: list[str], starts: list[int], name: str = "q", steps: int = 7) -> GenerationConfig:
    data: dict[str, Any] = copy.deepcopy(CONFIG)
    data["dataset_name"] = name
    data["networks"]["include"] = include
    data["scenarios"]["trajectories"]["steps"] = steps
    data["scenarios"]["trajectories"]["start_indices"] = starts
    return GenerationConfig.model_validate(data)


def run(root: Path, include: list[str], starts: list[int], name: str, **kw: Any) -> Path:
    out = root / name
    generate(cfg(include, starts, name, **kw), out, catalog=two_networks(root), root=root)
    return out


def sorted_tables(root: Path) -> dict[str, pa.Table]:
    """Every part table read whole and sorted by all its flat columns (timings aside)."""
    tables = {}
    for directory in sorted({p.parent for p in root.rglob("part-*.parquet")}):
        data = pa.concat_tables(pq.read_table(p) for p in sorted(directory.glob("part-*.parquet")))
        data = data.drop_columns([c for c in data.column_names if c in TIMINGS])
        keys = [(f.name, "ascending") for f in data.schema if not pa.types.is_nested(f.type)]
        tables[str(directory.relative_to(root))] = data.sort_by(keys)
    return tables


def same_as_fresh(merged: Path, fresh: Path) -> None:
    a, b = sorted_tables(merged), sorted_tables(fresh)
    assert sorted(a) == sorted(b)
    for name in a:
        assert a[name].equals(b[name]), name
    ma, mb = Manifest.load(merged), Manifest.load(fresh)
    assert {k: (u.first, u.stop, u.status) for k, u in ma.units.items()} == {
        k: (u.first, u.stop, u.status) for k, u in mb.units.items()
    }
    files = lambda r: sorted(str(p.relative_to(r)) for p in r.rglob("part-*.parquet"))  # noqa: E731
    assert files(merged) == files(fresh)


def test_paths_appended_and_networks_renumbered_equal_a_fresh_run(tmp_path: Path) -> None:
    """Network b with its first path, network a with both, network b with both: their merge is
    the fresh run of both networks with both paths (network b renumbered from 0 to 1)."""
    b_one = run(tmp_path, ["t/b"], [0], "b_one")
    a_two = run(tmp_path, ["t/a"], [0, 6], "a_two")
    b_two = run(tmp_path, ["t/b"], [0, 6], "b_two")
    fresh = run(tmp_path, ["t/a", "t/b"], [0, 6], "fresh")
    merged = merge([b_one, a_two, b_two], tmp_path / "merged")
    assert merged.config["scenarios"]["trajectories"]["start_indices"] == [0, 6]
    assert merged.config["scenarios"]["n_scenarios_per_variant"] == 14
    assert len(merged.units) == 2 * 6  # per-path layout: not 2 * ceil(14 / 3) = 10
    same_as_fresh(tmp_path / "merged", fresh)
    reader = DatasetReader(tmp_path / "merged")
    meta = reader.rows("scenarios/scenario_meta", [scenario_id(1, 0, 13), scenario_id(1, 0, 7)])
    assert sorted(meta["step_idx"].to_pylist()) == [0, 6]
    assert set(meta["network_id"].to_pylist()) == {"t/b"}
    paths = read_table(tmp_path / "merged" / "trajectories" / "paths")
    assert sorted(zip(paths["network_id"].to_pylist(), paths["trajectory_id"].to_pylist(),
                      strict=True)) == [("t/a", 0), ("t/a", 1), ("t/b", 0), ("t/b", 1)]  # fmt: skip


def test_a_prefix_merged_into_its_extension_is_the_extension(tmp_path: Path) -> None:
    one = run(tmp_path, ["t/a"], [0], "one")
    two = run(tmp_path, ["t/a"], [0, 6], "two")
    merge([one, two], tmp_path / "merged")
    same_as_fresh(tmp_path / "merged", two)


def test_paths_that_are_not_a_prefix_are_refused(tmp_path: Path) -> None:
    a = run(tmp_path, ["t/a"], [0, 6], "a")
    b = run(tmp_path, ["t/b"], [6], "b")
    with pytest.raises(ValueError, match="not a prefix"):
        merge([a, b], tmp_path / "merged")


def test_another_window_length_is_refused(tmp_path: Path) -> None:
    a = run(tmp_path, ["t/a"], [0], "a")
    b = run(tmp_path, ["t/b"], [0], "b", steps=6)
    with pytest.raises(ValueError, match="steps"):
        merge([a, b], tmp_path / "merged")


def test_a_shared_path_with_other_inputs_is_refused(tmp_path: Path) -> None:
    """Network a's path 0 in two inputs with another input digest (a changed source profile):
    the overlap is refused rather than one copy chosen."""
    one = run(tmp_path, ["t/a"], [0], "one")
    two = run(tmp_path, ["t/a"], [0, 6], "two")
    part = one / "trajectories" / "paths" / "part-00000-0000-00000.parquet"
    rows = pq.read_table(part)
    digest = pc.binary_join_element_wise(rows["source_digest"], pa.scalar("x"), "")
    pq.write_table(rows.set_column(rows.schema.get_field_index("source_digest"),
                                   rows.schema.field("source_digest"), digest), part)  # fmt: skip
    with pytest.raises(ValueError, match="a trajectory differs"):
        merge([one, two], tmp_path / "merged")
