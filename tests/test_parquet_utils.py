"""Tests for the shared Parquet row grouping (:mod:`gridfm_datakit_distr.io.parquet_utils`) and
the label selection of :func:`gridfm_datakit_distr.io.reader.labelled_ids`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.io.parquet_utils import (
    GroupedRows,
    group_spans,
    key_array,
    spans_of_sorted,
)
from gridfm_datakit_distr.io.reader import labelled_ids, rows_by_key


def test_group_spans_groups_stably_and_takes_empty_input() -> None:
    """One stable sort, then each key's slice; the rows of a key keep their stored order."""
    keys = np.array([3, 1, 3, 2, 1], dtype=np.int64)
    order, spans = group_spans(keys)
    assert keys[order].tolist() == [1, 1, 2, 3, 3]
    assert {k: keys[order][s].tolist() for k, s in spans.items()} == {
        1: [1, 1],
        2: [2],
        3: [3, 3],
    }
    assert order[spans[3]].tolist() == [0, 2]  # stable: the first 3 before the second
    order, spans = group_spans(np.array([], dtype=np.int64))
    assert order.size == 0
    assert spans == {}


def test_group_spans_refuses_a_float_key_column() -> None:
    """A float key array is an integer column upcast by nulls: refused, not silently grouped."""
    with pytest.raises(ValueError, match="float key"):
        group_spans(np.array([1.0, np.nan, 2.0]))
    with pytest.raises(ValueError, match="float key"):
        spans_of_sorted(np.array([1.0, 2.0]))


def test_spans_of_sorted_slices_a_sorted_array() -> None:
    """The spans of an array already sorted ascending, without sorting it again."""
    keys = np.array([1, 1, 2, 3, 3], dtype=np.int64)
    assert spans_of_sorted(keys) == {1: slice(0, 2), 2: slice(2, 3), 3: slice(3, 5)}
    assert spans_of_sorted(np.array([], dtype=np.int64)) == {}


def test_grouped_rows_refuses_a_null_key() -> None:
    """A null key would upcast an integer column to float64 on ``to_numpy()`` and lose int64
    precision, so it is refused with the key named."""
    table = pa.table({"scenario_id": pa.array([1, None, 2], pa.int64()), "v": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="a null scenario_id"):
        GroupedRows(table, "scenario_id")
    with pytest.raises(ValueError, match="a null scenario_id"):
        key_array(table, "scenario_id")
    with pytest.raises(ValueError, match="a null scenario_id"):
        rows_by_key(table, "scenario_id")


def test_grouped_rows_keeps_int64_precision() -> None:
    """Keys of 2**53 and above stay exact Python ints: no float64 upcast on the way."""
    big = 2**53 + 1  # not representable in float64
    table = pa.table(
        {
            "scenario_id": pa.array([big, big + 1, big], pa.int64()),
            "v": [1.0, 2.0, 3.0],
        }
    )
    grouped = GroupedRows(table, "scenario_id")
    assert set(grouped.spans) == {big, big + 1}
    assert all(isinstance(k, int) for k in grouped.spans)
    assert grouped.of(big, "v").tolist() == [1.0, 3.0]  # stored order kept
    assert grouped.of(big + 1, "v").tolist() == [2.0]
    assert grouped.table_of(big).column("v").to_pylist() == [1.0, 3.0]  # type: ignore[union-attr]
    assert grouped.table_of(12345) is None
    assert grouped.of(12345, "v").size == 0
    assert {k: t.column("v").to_pylist() for k, t in rows_by_key(table, "scenario_id").items()} == {
        big: [1.0, 3.0],
        big + 1: [2.0],
    }


def test_grouped_rows_string_keys_and_empty_table() -> None:
    """Any non-integer key reads as ``str``; an empty table groups to nothing."""
    table = pa.table({"k": ["b", "a", "b"], "x": [0, 1, 2]})
    grouped = GroupedRows(table, "k")
    assert set(grouped.spans) == {"a", "b"}
    assert grouped.of("b", "x").tolist() == [0, 2]
    assert {k: t.column("x").to_pylist() for k, t in grouped.tables().items()} == {
        "a": [1],
        "b": [0, 2],
    }
    empty = GroupedRows(table.slice(0, 0), "k")
    assert empty.spans == {}
    assert empty.tables() == {}
    assert empty.of("a", "x").size == 0
    assert empty.table_of("a") is None


def _meta() -> pa.Table:
    """A ``scenario_meta`` table of four scenarios, two of them converged."""
    return pa.table(
        {
            "scenario_id": pa.array([1, 2, 3, 4], pa.int64()),
            "pf_status": ["converged", "failed", "converged", "failed"],
        }
    )


def _write_opf_meta(root: Path, rows: list[dict[str, object]], with_hold: bool = True) -> None:
    """Write ``opf/opf_meta`` as one part, with or without the ``controls_hold`` column."""
    fields = [
        pa.field("scenario_id", pa.int64()),
        pa.field("opf_status", pa.string()),
        pa.field("verified", pa.bool_()),
    ]
    if with_hold:
        fields.append(pa.field("controls_hold", pa.bool_()))
    kept = [{k: v for k, v in r.items() if with_hold or k != "controls_hold"} for r in rows]
    (root / "opf" / "opf_meta").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(kept, schema=pa.schema(fields)),
                   root / "opf" / "opf_meta" / "part-0.parquet")  # fmt: skip


OPF_ROWS: list[dict[str, object]] = [
    {"scenario_id": 1, "opf_status": "Solve_Succeeded", "verified": True, "controls_hold": True},
    {"scenario_id": 2, "opf_status": "Solve_Succeeded", "verified": True, "controls_hold": False},
    {"scenario_id": 3, "opf_status": "fixed_feasible", "verified": True, "controls_hold": None},
    {"scenario_id": 4, "opf_status": "Solve_Succeeded", "verified": None, "controls_hold": False},
    {
        "scenario_id": 5,
        "opf_status": "Infeasible_Problem_Detected",
        "verified": None,
        "controls_hold": None,
    },
]


def test_labelled_ids_pf() -> None:
    """``pf``: the converged scenarios, or every one without ``only_labelled``; the controls
    argument and an unknown task are refused."""
    meta = _meta()
    assert labelled_ids(Path("/nowhere"), meta, "pf").tolist() == [1, 3]
    assert labelled_ids(Path("/nowhere"), meta, "pf", only_labelled=False).tolist() == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="require_controls_hold"):
        labelled_ids(Path("/nowhere"), meta, "pf", require_controls_hold=True)
    with pytest.raises(ValueError, match="task must be"):
        labelled_ids(Path("/nowhere"), meta, "se")  # type: ignore[arg-type]


def test_labelled_ids_opf(tmp_path: Path) -> None:
    """``opf``: the verified labels; ``require_controls_hold`` drops the ``False`` ones and
    keeps ``True`` and null; a dataset without the column leaves none out."""
    _write_opf_meta(tmp_path, OPF_ROWS)
    meta = _meta()
    assert labelled_ids(tmp_path, meta, "opf").tolist() == [1, 2, 3]
    assert labelled_ids(tmp_path, meta, "opf", require_controls_hold=True).tolist() == [1, 3]
    # without only_labelled: every opf_meta row, the controls_hold filter still applied
    assert labelled_ids(tmp_path, meta, "opf", only_labelled=False).tolist() == [1, 2, 3, 4, 5]
    assert labelled_ids(
        tmp_path, meta, "opf", only_labelled=False, require_controls_hold=True
    ).tolist() == [1, 3, 5]


def test_labelled_ids_opf_without_the_controls_hold_column(tmp_path: Path) -> None:
    """A dataset before schema 2.3.0 has no ``controls_hold`` column: none is left out."""
    _write_opf_meta(tmp_path, OPF_ROWS, with_hold=False)
    assert labelled_ids(tmp_path, _meta(), "opf").tolist() == [1, 2, 3]
    assert labelled_ids(tmp_path, _meta(), "opf", require_controls_hold=True).tolist() == [1, 2, 3]


def test_labelled_ids_opf_without_the_opf_table(tmp_path: Path) -> None:
    """No ``opf/opf_meta``: ``FileNotFoundError`` (the reader's method turns it into a
    ``ValueError`` naming the dataset)."""
    with pytest.raises(FileNotFoundError):
        labelled_ids(tmp_path, _meta(), "opf")
