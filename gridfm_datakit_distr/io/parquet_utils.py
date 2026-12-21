"""Row grouping of the Parquet tables, shared by every reader.

Several modules group a table's rows by a key column (``scenario_id``, ``state_id``,
``element_idx``): one stable sort of the rows, then one slice per key. This module holds that
logic once (:func:`key_array`, :func:`group_spans`, :func:`spans_of_sorted`,
:class:`GroupedRows`), with uniform validation of the key column: a null key is refused
everywhere, because an integer column with nulls upcasts to float64 on ``to_numpy()`` and loses
int64 precision (keys of 2**53 and above); integer keys stay exact, any other key reads as
``str``.

Nothing here imports the engine or the OPF (the import graph is tested).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray


def key_array(table: pa.Table, key: str, where: str = "") -> NDArray[Any]:
    """The values of the column ``key`` of ``table`` as a NumPy array: an integer column as
    int64 (exact, never upcast through float64), any other column as strings. ``ValueError``
    on a null key — an integer column with nulls upcasts to float64 on ``to_numpy()`` and loses
    int64 precision —, the message prefixed by ``where`` when given."""
    column = table.column(key)
    if column.null_count:
        raise ValueError(f"{where}: a null {key}" if where else f"a null {key}")
    if pa.types.is_integer(column.type):
        return np.asarray(column.to_numpy(), dtype=np.int64)
    return np.array([str(k) for k in column.to_pylist()])


def spans_of_sorted(keys: NDArray[Any]) -> dict[Any, slice]:
    """Each key's slice of the rows of ``keys``, an array sorted ascending (its rows already
    grouped by key, their order kept). A non-empty float array is refused: it is an integer
    column upcast by nulls, which loses int64 precision."""
    if keys.size == 0:
        return {}
    if keys.dtype.kind == "f":
        raise ValueError(
            "a float key column: an integer column with nulls upcasts to float64 on "
            "to_numpy() and loses int64 precision"
        )
    found, starts = np.unique(keys, return_index=True)
    bounds = np.append(starts, keys.size).tolist()
    return {k: slice(a, b) for k, a, b in zip(found.tolist(), bounds[:-1], bounds[1:], strict=True)}


def group_spans(keys: NDArray[Any]) -> tuple[NDArray[np.intp], dict[Any, slice]]:
    """A stable order of the rows that groups those of each key (their order kept), and each
    key's slice of the sorted rows: ``order`` is the stable argsort of ``keys`` and
    ``spans[key]`` the slice of ``keys[order]`` holding ``key``'s rows. The key validation is
    :func:`spans_of_sorted`'s."""
    order = np.argsort(keys, kind="stable").astype(np.intp, copy=False)
    return order, spans_of_sorted(keys[order])


class GroupedRows:
    """The rows of a table grouped by one key column: a single stable sort (:func:`group_spans`
    of :func:`key_array`), then each key's slice of the sorted rows, their stored order kept.

    ``spans`` maps each key to its slice of the sorted rows and ``order`` is that sort;
    :meth:`table_of` returns a key's rows as a table (None without rows), :meth:`of` the values
    of one of their columns as a NumPy array (empty without rows), and :meth:`tables` every
    group as a table.
    """

    def __init__(self, table: pa.Table, key: str, *, where: str = "") -> None:
        self.key = key
        """The column the rows are grouped by."""
        self.order, self.spans = group_spans(key_array(table, key, where))
        """The stable sort of the rows and each key's slice of the sorted rows."""
        self._table = table.take(self.order)
        self._columns: dict[str, NDArray[Any]] = {}

    def table_of(self, key: Any) -> pa.Table | None:
        """The rows of ``key`` as a table (a slice of the sorted rows), None without rows."""
        span = self.spans.get(key)
        return None if span is None else self._table.slice(span.start, span.stop - span.start)

    def of(self, key: Any, column: str) -> NDArray[Any]:
        """The values of ``column`` of ``key``'s rows, in their stored order (empty without
        rows); each column is read once and kept sorted."""
        values = self._columns.get(column)
        if values is None:
            values = self._columns[column] = self._table.column(column).to_numpy()
        return values[self.spans.get(key, slice(0, 0))]

    def tables(self) -> dict[Any, pa.Table]:
        """Each key's rows as a table, keyed by the key."""
        return {k: self._table.slice(s.start, s.stop - s.start) for k, s in self.spans.items()}
