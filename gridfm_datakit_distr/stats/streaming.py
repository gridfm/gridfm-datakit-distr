"""Streaming reads of the scenario-level tables of a dataset, part by part.

A scenario's network and variant are bits of its ``scenario_id`` (``outputs.md``):
``scenario_id >> NETWORK_SHIFT`` is its network index, ``scenario_id >> VARIANT_SHIFT`` its
variant's key (``network_idx << 16 | variant_idx``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from gridfm_datakit_distr.stats.entropy import histogram
from gridfm_datakit_distr.stats.physics import Histogram

NETWORK_SHIFT, VARIANT_SHIFT = 47, 31
"""``scenario_id >> NETWORK_SHIFT`` is its network index, ``>> VARIANT_SHIFT`` its variant's key
(network and variant index)."""


def lookup(
    keys: NDArray[np.int64], values: NDArray[np.float64], query: NDArray[np.int64]
) -> NDArray[np.float64]:
    """``values`` at ``query`` in the sorted unique ``keys``; NaN where absent."""
    if not keys.size:
        return np.full(query.shape, np.nan)
    pos = np.minimum(np.searchsorted(keys, query), keys.size - 1)
    return np.where(keys[pos] == query, values[pos], np.nan)


def floats(table: pa.Table, name: str) -> NDArray[np.float64]:
    """A numeric column as float64, null as NaN."""
    return np.asarray(table[name].to_numpy(zero_copy_only=False), dtype=np.float64)


def parts(path: Path, columns: Sequence[str], keep: NDArray[np.int64]) -> Iterator[pa.Table]:
    """Each file of the dataset table at ``path`` (its single file, else its parts), with the
    ``columns`` it stores, the rows of the scenarios in ``keep`` (sorted)."""
    single = path.with_suffix(".parquet")
    files = [single] if single.is_file() else sorted(path.glob("part-*.parquet"))
    for f in files:
        names = set(pq.read_schema(f).names)
        t = pq.read_table(f, columns=[c for c in columns if c in names])
        mine = np.isfinite(lookup(keep, np.zeros(keep.size), t["scenario_id"].to_numpy()))
        if mine.any():
            yield t.filter(pa.array(mine))


def _values(
    t: pa.Table, names: Mapping[str, str], networks: Mapping[int, str]
) -> Iterator[tuple[tuple[str, str], NDArray[np.float64]]]:
    """((network id, histogram name), finite values) of the columns ``names`` of rows ``t``."""
    net = t["scenario_id"].to_numpy() >> NETWORK_SHIFT
    for column, name in names.items():
        if column not in t.column_names:
            continue
        v = floats(t, column)
        for i in np.unique(net).tolist():
            x = v[net == i]
            x = x[np.isfinite(x)]
            if x.size:
                yield (networks[i], name), x


def unit_histograms(
    path: Path,
    names: Mapping[str, str],
    extra: Sequence[str],
    keep: NDArray[np.int64],
    networks: Mapping[int, str],
    on_part: Callable[[pa.Table], None] | None = None,
) -> dict[str, dict[str, Histogram]]:
    """Network id -> name -> the histogram of the stored columns ``names`` (column -> name) of the
    rows of the scenarios ``keep``: a first pass for each range, a second for the counts, which
    also calls ``on_part`` on each part's rows (columns ``extra`` too)."""
    columns = ["scenario_id", *names, *extra]
    bounds: dict[tuple[str, str], tuple[float, float]] = {}
    for t in parts(path, columns, keep):
        for key, v in _values(t, names, networks):
            lo, hi = bounds.get(key, (math.inf, -math.inf))
            bounds[key] = (min(lo, float(v.min())), max(hi, float(v.max())))
    out: dict[str, dict[str, Histogram]] = {}
    for (nid, name), (lo, hi) in bounds.items():
        out.setdefault(nid, {})[name] = histogram(lo, hi)
    for t in parts(path, columns, keep):
        for (nid, name), v in _values(t, names, networks):
            out[nid][name].add(v)
        if on_part is not None:
            on_part(t)
    return out


class ScenarioSums:
    """Per-scenario sums of unit columns, part by part (a scenario's rows lie in one part)."""

    def __init__(self, *names: str) -> None:
        self.ids: list[NDArray[np.int64]] = []
        self.sums: dict[str, list[NDArray[np.float64]]] = {n: [] for n in names}

    def add(self, sid: NDArray[np.int64], **columns: NDArray[np.float64]) -> None:
        u, inv = np.unique(sid, return_inverse=True)
        self.ids.append(u)
        for name, v in columns.items():
            total = np.bincount(inv, weights=np.nan_to_num(v), minlength=u.size)
            self.sums[name].append(total.astype(np.float64))

    def at(self, name: str, query: NDArray[np.int64]) -> NDArray[np.float64]:
        """The sums of ``name`` at the scenarios ``query``; NaN for a scenario without rows."""
        if not self.ids:
            return np.full(query.shape, np.nan)
        ids = np.concatenate(self.ids)
        order = np.argsort(ids)
        return lookup(ids[order], np.concatenate(self.sums[name])[order], query)
