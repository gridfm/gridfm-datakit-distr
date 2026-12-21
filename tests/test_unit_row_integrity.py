"""Unit-row integrity: exact membership of the scenario unit tables and stored row order.

A scenario's rows of ``scenarios/loads`` and ``scenarios/der`` must name each unit of its
variant exactly once (:func:`~gridfm_datakit_distr.io.reader.check_unit_rows`), and the
streaming stored view must keep per-unit values aligned with the names when a scenario's row
order differs from the reference one (:func:`~gridfm_datakit_distr.views.stored._realign`).
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.io.manifest import Manifest
from gridfm_datakit_distr.io.reader import DatasetReader, unit_rows
from gridfm_datakit_distr.io.writer import parse_part_key, part_key
from gridfm_datakit_distr.model.ids import split_scenario_id
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.views.stored import PosSeqSettings, VariantStore, _realign
from tests.test_executor import catalog, config


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("unit_rows")
    generate(config(), root / "out", catalog=catalog(root), root=root)
    return root / "out"


def _copy(dataset: Path, tmp_path: Path) -> Path:
    copy = tmp_path / "d"
    shutil.copytree(dataset, copy)
    return copy


def _rewrite(root: Path, table: str, change: Callable[[pa.Table], pa.Table]) -> None:
    """Apply ``change`` to every part of the scenario table ``table``."""
    parts = sorted((root / table).glob("*.parquet"))
    assert parts, table
    for part in parts:
        pq.write_table(change(pq.read_table(part)), part)


def _set_column(
    table: pa.Table, name: str, values: list[Any], *, nullable: bool = False
) -> pa.Table:
    """``table`` with column ``name`` replaced by ``values`` (same length, same type);
    ``nullable`` declares the field nullable, so it can hold a null."""
    field = table.schema.field(name)
    if nullable:
        field = pa.field(name, field.type, nullable=True)
    return table.set_column(
        table.schema.get_field_index(name), field, pa.array(values, type=field.type)
    )


# ---------------------------------------------------------------- the corruptions


def _drop_first_row(table: pa.Table) -> pa.Table:
    """Drop the first row: its unit reads as drawing nothing."""
    return table.slice(1)


def _duplicate_first_row(table: pa.Table) -> pa.Table:
    """Append a copy of the first row: the same unit twice, the same set-points."""
    return pa.concat_tables([table, table.slice(0, 1)])


def _conflicting_duplicate(table: pa.Table) -> pa.Table:
    """Append a copy of the first row with another ``p_w``: the same unit twice, conflicting."""
    first = table.slice(0, 1)
    p_w = [float(first.column("p_w")[0].as_py()) + 1.0]
    return pa.concat_tables([table, _set_column(first, "p_w", p_w)])


def _negative_index(table: pa.Table) -> pa.Table:
    """Set the first row's ``element_idx`` to -1."""
    col = table.column("element_idx").to_pylist()
    col[0] = -1
    return _set_column(table, "element_idx", col)


def _null_index(table: pa.Table) -> pa.Table:
    """Set the first row's ``element_idx`` to null (the test field made nullable to hold it)."""
    col = table.column("element_idx").to_pylist()
    col[0] = None
    return _set_column(table, "element_idx", col, nullable=True)


def _unknown_index(table: pa.Table) -> pa.Table:
    """Set the first row's ``element_idx`` to an index no element of the variant has."""
    col = table.column("element_idx").to_pylist()
    col[0] = 2**30
    return _set_column(table, "element_idx", col)


def _count_preserving_duplicate(table: pa.Table) -> pa.Table:
    """Point the second row's ``element_idx`` at the first row's: same row count, one unit
    lost, another duplicated."""
    col = table.column("element_idx").to_pylist()
    if len(col) < 2:
        return table
    col[1] = col[0]
    return _set_column(table, "element_idx", col)


def _reverse_within_scenarios(table: pa.Table) -> pa.Table:
    """Reverse the row order within each scenario of ``table`` (same rows, other order)."""
    data = table.to_pydict()
    groups: dict[Any, list[int]] = {}
    for i, s in enumerate(data["scenario_id"]):
        groups.setdefault(s, []).append(i)
    for col in data:
        for at in groups.values():
            block = [data[col][i] for i in at][::-1]
            for i, v in zip(at, block, strict=True):
                data[col][i] = v
    return pa.Table.from_pydict(data, schema=table.schema)


# ---------------------------------------------------------------- reader path


@pytest.mark.parametrize("table", ["scenarios/loads", "scenarios/der"])
def test_correct_data_passes(dataset: Path, table: str) -> None:
    """An uncorrupted dataset reads through the reader and the stored view without error."""
    reader = DatasetReader(dataset)
    ids = reader.meta.column("scenario_id").to_pylist()
    assert list(reader.scenarios(ids))
    assert reader.rows(table, ids[:2], ["p_w"]).num_rows > 0  # a projected read


@pytest.mark.parametrize(
    ("table", "change", "match"),
    [
        ("scenarios/loads", _drop_first_row, r"has no scenarios/loads row for \d+ load unit"),
        ("scenarios/der", _drop_first_row, r"has no scenarios/der row for \d+ [\w/]+ unit"),
        ("scenarios/loads", _duplicate_first_row, r"scenarios/loads row with a duplicate"),
        ("scenarios/der", _duplicate_first_row, r"scenarios/der row with a duplicate"),
        ("scenarios/loads", _conflicting_duplicate, r"scenarios/loads row with a duplicate"),
        ("scenarios/der", _conflicting_duplicate, r"scenarios/der row with a duplicate"),
        ("scenarios/loads", _negative_index, r"scenarios/loads row with a negative element_idx -1"),
        ("scenarios/der", _negative_index, r"scenarios/der row with a negative element_idx -1"),
        ("scenarios/loads", _null_index, r"scenarios/loads row with a null element_idx"),
        ("scenarios/der", _null_index, r"scenarios/der row with a null element_idx"),
        ("scenarios/loads", _unknown_index, r"scenarios/loads row with an unknown element_idx"),
        ("scenarios/der", _unknown_index, r"scenarios/der row with an unknown element_idx"),
        ("scenarios/loads", _count_preserving_duplicate, r"scenarios/loads row with a duplicate"),
        ("scenarios/der", _count_preserving_duplicate, r"scenarios/der row with a duplicate"),
    ],
)
def test_a_corrupted_unit_table_is_refused(
    dataset: Path, tmp_path: Path, table: str, change: Callable[[pa.Table], pa.Table], match: str
) -> None:
    """A malformed unit table (missing, duplicate, null, negative, unknown index) is refused
    by the reader with a ``ValueError`` naming the scenario, the table and the offending
    unit or index."""
    copy = _copy(dataset, tmp_path)
    _rewrite(copy, table, change)
    reader = DatasetReader(copy)
    ids = reader.meta.column("scenario_id").to_pylist()
    with pytest.raises(ValueError, match=match):
        list(reader.scenarios(ids))
    with pytest.raises(ValueError, match=match):
        reader.rows(table, ids[:2])  # a direct read of the table


@pytest.mark.parametrize(
    ("table", "other"),
    [("scenarios/loads", "scenarios/der"), ("scenarios/der", "scenarios/loads")],
)
def test_a_unit_of_the_other_table_is_refused(
    dataset: Path, tmp_path: Path, table: str, other: str
) -> None:
    """A row naming a unit of the other table (a load in ``scenarios/der``, a DER unit in
    ``scenarios/loads``) is refused: wrong class for the table."""
    copy = _copy(dataset, tmp_path)
    version = Manifest.load(copy).schema_version

    def change(t: pa.Table) -> pa.Table:
        if t.num_rows == 0:
            return t
        sid = int(t.column("scenario_id")[0].as_py())
        i, k, _ = split_scenario_id(sid)
        expected = unit_rows(copy, part_key(i, k), version)
        if not expected[other]:
            return t
        col = t.column("element_idx").to_pylist()
        col[0] = next(iter(expected[other]))
        return _set_column(t, "element_idx", col)

    _rewrite(copy, table, change)
    reader = DatasetReader(copy)
    ids = reader.meta.column("scenario_id").to_pylist()
    with pytest.raises(
        ValueError, match=rf"{table} row with element_idx \d+ .* belongs to {other}"
    ):
        list(reader.scenarios(ids))


def test_repeated_and_projected_reads(dataset: Path) -> None:
    """Repeated scenario ids and projected column reads check the same rows as full reads."""
    reader = DatasetReader(dataset)
    ids = reader.meta.column("scenario_id").to_pylist()
    sid = ids[0]
    got = list(reader.scenarios([sid, sid]))
    assert [sc.scenario_id for sc in got] == [sid, sid]
    assert reader.rows("scenarios/loads", [sid], ["p_w"]).column_names == ["p_w"]


def test_a_scenario_without_draws_is_not_checked(dataset: Path, tmp_path: Path) -> None:
    """A scenario whose draws were not made (``source_v_pu`` null) is not checked: its unit
    rows may be absent without error."""
    copy = _copy(dataset, tmp_path)
    reader = DatasetReader(copy)
    sid = int(reader.meta.column("scenario_id")[0].as_py())
    for part in sorted((copy / "scenarios/scenario_meta").glob("*.parquet")):
        meta = pq.read_table(part)
        sids = meta.column("scenario_id").to_pylist()
        if sid not in sids:
            continue
        col = meta.column("source_v_pu").to_pylist()
        col[sids.index(sid)] = None
        field = meta.schema.field("source_v_pu")
        meta = meta.set_column(
            meta.schema.get_field_index("source_v_pu"), field, pa.array(col, type=field.type)
        )
        pq.write_table(meta, part)
        break

    def drop_sid(table: pa.Table) -> pa.Table:
        keep = [i for i, s in enumerate(table.column("scenario_id").to_pylist()) if s != sid]
        return table.take(pa.array(keep))

    _rewrite(copy, "scenarios/loads", drop_sid)
    _rewrite(copy, "scenarios/der", drop_sid)
    reader = DatasetReader(copy)
    list(reader.scenarios([sid]))  # no error


# ---------------------------------------------------------------- stored path


def test_realign_permutation() -> None:
    """``_realign`` reorders values from the stored row order to the reference order."""
    values = (np.array([10.0, 20.0, 30.0]), np.array([1.0, 2.0, 3.0]))
    # stored order [2, 0, 1], reference [0, 1, 2]: value of unit 0 is at position 1
    out = _realign(values, [2, 0, 1], [0, 1, 2])
    assert out[0].tolist() == [20.0, 30.0, 10.0]
    assert out[1].tolist() == [2.0, 3.0, 1.0]
    # identical orders: nothing changes
    same = _realign(values, [0, 1, 2], [0, 1, 2])
    assert same[0].tolist() == [10.0, 20.0, 30.0]
    # empty values: nothing to reorder
    assert _realign((), [0, 1], [1, 0]) == ()


@pytest.mark.parametrize("table", ["scenarios/loads", "scenarios/der"])
def test_stored_view_remaps_a_different_row_order(
    dataset: Path, tmp_path: Path, table: str
) -> None:
    """A scenario whose rows are stored in a different order than the reference one keeps its
    per-unit values aligned with the names: the stored view remaps them. The name-to-value
    mapping is the same as in the uncorrupted dataset."""
    copy = _copy(dataset, tmp_path)
    # reverse the row order within each scenario of every part but the first of each variant
    # (the first part holds the reference order, :meth:`VariantStore._order`)
    by_variant: dict[tuple[int, ...], list[Path]] = {}
    for part in sorted((copy / table).glob("*.parquet")):
        by_variant.setdefault(parse_part_key(part)[:2], []).append(part)
    reversed_any = False
    for parts in by_variant.values():
        for part in parts[1:]:
            pq.write_table(_reverse_within_scenarios(pq.read_table(part)), part)
            reversed_any = True
    assert reversed_any, f"no multi-part variant for {table}: remapping not exercised"

    def read_mapping(root: Path) -> dict[int, dict[str, float]]:
        reader = DatasetReader(root)
        settings = PosSeqSettings.from_manifest(reader.manifest.config)
        out: dict[int, dict[str, float]] = {}
        variants = {split_scenario_id(s)[:2] for s in reader.meta.column("scenario_id").to_pylist()}
        for i, k in sorted(variants):
            store = VariantStore(root, i, k, settings)
            if store.first_state() is None:
                continue
            variant = store.variant()
            names = (
                variant.customer_elements if table == "scenarios/loads" else variant.der_generators
            )
            for _, chunk in store.chunks():
                for o in chunk:
                    values = o.load_p_w if table == "scenarios/loads" else o.der_p_w
                    if values is not None:
                        out[o.scenario_id] = dict(zip(names, values.tolist(), strict=True))
        return out

    assert read_mapping(copy) == read_mapping(dataset)


@pytest.mark.parametrize(
    ("table", "change", "match"),
    [
        ("scenarios/loads", _drop_first_row, r"has no scenarios/loads row for \d+ load unit"),
        ("scenarios/der", _drop_first_row, r"has no scenarios/der row for \d+ [\w/]+ unit"),
        ("scenarios/loads", _duplicate_first_row, r"scenarios/loads row with a duplicate"),
        ("scenarios/loads", _null_index, r"scenarios/loads row with a null element_idx"),
        ("scenarios/der", _negative_index, r"scenarios/der row with a negative element_idx -1"),
        ("scenarios/der", _unknown_index, r"scenarios/der row with an unknown element_idx"),
    ],
)
def test_the_stored_view_refuses_a_corrupted_unit_table(
    dataset: Path, tmp_path: Path, table: str, change: Callable[[pa.Table], pa.Table], match: str
) -> None:
    """The streaming stored view refuses the same corruptions as the reader, with the same
    informative errors."""
    copy = _copy(dataset, tmp_path)
    _rewrite(copy, table, change)
    reader = DatasetReader(copy)
    settings = PosSeqSettings.from_manifest(reader.manifest.config)
    version = Manifest.load(copy).schema_version
    variants = sorted(
        {split_scenario_id(s)[:2] for s in reader.meta.column("scenario_id").to_pylist()}
    )
    for i, k in variants:
        if not unit_rows(copy, part_key(i, k), version)[table]:
            continue  # no units of this table in this variant
        store = VariantStore(copy, i, k, settings)
        if store.first_state() is None:
            continue
        with pytest.raises(ValueError, match=match):
            list(store.chunks())
        return
    pytest.skip(f"no variant with {table} units and converged scenarios")


def test_a_null_scenario_id_in_a_unit_part_is_refused(dataset: Path, tmp_path: Path) -> None:
    """The stored view groups a part's rows by ``scenario_id`` (:func:`rows_by_key`): a null key
    would upcast the integer column to float64 and lose int64 precision, so it is refused."""
    copy = _copy(dataset, tmp_path)
    part = sorted((copy / "scenarios" / "der").glob("part-*.parquet"))[0]
    rows = pq.read_table(part).to_pylist()
    rows[0]["scenario_id"] = None
    pq.write_table(pa.Table.from_pylist(rows), part)  # inferred schema: the null stays
    reader = DatasetReader(copy)
    settings = PosSeqSettings.from_manifest(reader.manifest.config)
    i, k, _ = parse_part_key(part)
    store = VariantStore(copy, i, k, settings)
    if store.first_state() is None:
        pytest.skip("the corrupted chunk has no converged scenario")
    with pytest.raises(ValueError, match="a null scenario_id"):
        list(store.chunks())
