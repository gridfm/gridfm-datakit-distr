"""Chronological splits of a QSTS dataset: whole groups of overlapping trajectories, cut in time.

The six regimes of :mod:`gridfm_datakit_distr.io.splits` hash each scenario's key on its own;
the outputs of one trajectory, and of trajectories reading the same rows of a source series, are
correlated, so hashing them apart leaks the test set into training. These regimes are separate
(:data:`TEMPORAL_REGIMES`, never in :data:`~gridfm_datakit_distr.io.splits.REGIMES`), so the
existing splits and their digests do not change.

**Series and intervals.** A trajectory reads the source rows ``[a, a + W + T)`` of its network's
series (warm-up included), the interval ``[a d, (a + W + T) d)`` in seconds of the series. Every
variant of a network reads the same series (the customers' profiles do not depend on the
variant), and so do the networks of one catalog group (``ieee_eulv`` is ENWL's
``n01_f1``), passed as ``groups`` (network id to group; a network outside it is its own).

**Overlap groups.** The trajectories of one series whose intervals overlap, transitively (A
overlaps B and B overlaps C: one group), form a group: the union of their intervals. Groups are
formed on **all** trajectories (``trajectories/paths``), failed ones included, before any output is
masked for lack of a label, so a failure never changes which outputs are kept together.

**Cutoffs.** Two instants ``t1 <= t2`` (seconds of the series; default: the fractions of the span
of all trajectories). ``temporal``: a group ending by ``t1`` is ``train``, one within
``[t1, t2]`` ``val``, one starting at ``t2`` or later ``test``; a group that crosses a cutoff is
left out whole and counted. ``temporal_held_out_feeders``: the trajectories of ``test_networks``
are ``test`` whole; the others are ``train`` before ``t1`` and ``val`` after, and any of them in a
group with a test trajectory (the same source rows: a sibling network or the test network's own
series) is left out as a conflict and named in the report.

Only then are outputs without a label of ``task`` dropped (``only_labelled``). The table has the
schema of the snapshot splits (:data:`~gridfm_datakit_distr.io.splits.SPLIT_SCHEMA`), so
:func:`~gridfm_datakit_distr.io.splits.select_scenarios` and the views read it as they read
those. An empty train or test part is refused unless ``allow_empty``.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from gridfm_datakit_distr.io.reader import (
    labelled_ids,
    published_manifest,
    read_table,
    read_table_or_none,
)
from gridfm_datakit_distr.io.splits import DEFAULT_FRACTIONS, SPLIT_SCHEMA, split_counts
from gridfm_datakit_distr.model.ids import split_scenario_id

__all__ = [
    "TEMPORAL_REGIMES",
    "PathKey",
    "TemporalRegime",
    "TemporalSplitReport",
    "make_temporal_splits",
    "overlap_groups",
]

TemporalRegime = Literal["temporal", "temporal_held_out_feeders"]
TEMPORAL_REGIMES: tuple[str, ...] = get_args(TemporalRegime)
PathKey = tuple[str, str, int]
"""A trajectory: ``(network_id, variant_id, trajectory_id)``."""


@dataclass(frozen=True, slots=True)
class TemporalSplitReport:
    """What a temporal split kept together and left out."""

    cutoffs_s: tuple[int, int]
    """``(t1, t2)`` in seconds of the source series."""
    n_paths: int
    """Trajectories of the dataset, all of them."""
    n_groups: int
    """Overlap groups they form."""
    crossing_paths: int
    """Trajectories left out because their group crosses a cutoff."""
    crossing_outputs: int
    conflicting: tuple[PathKey, ...]
    """``temporal_held_out_feeders``: trajectories left out for sharing a group with a test one."""
    conflicting_outputs: int
    unlabelled_outputs: int
    """Outputs of kept trajectories dropped for lack of a label (``only_labelled``)."""


def overlap_groups(intervals: Mapping[PathKey, tuple[str, int, int]]) -> dict[PathKey, int]:
    """The overlap group of each trajectory: ``intervals`` maps it to ``(series, start, stop)``
    (half-open, seconds); trajectories of one series whose intervals overlap, transitively, share
    a group. Groups are numbered in order of series, then start."""
    order = sorted(intervals, key=lambda p: (intervals[p][0], intervals[p][1], p))
    group: dict[PathKey, int] = {}
    n, series, end = -1, None, 0
    for path in order:
        s, lo, hi = intervals[path]
        if s != series or lo >= end:  # a new series, or a gap: a new group
            n, series, end = n + 1, s, hi
        else:
            end = max(end, hi)
        group[path] = n
    return group


def make_temporal_splits(
    dataset: Path,
    regime: TemporalRegime = "temporal",
    *,
    cutoffs_s: tuple[int, int] | None = None,
    fractions: tuple[float, float, float] = DEFAULT_FRACTIONS,
    test_networks: Collection[str] = (),
    task: Literal["pf", "opf"] = "pf",
    only_labelled: bool = True,
    groups: Mapping[str, str] | None = None,
    allow_empty: bool = False,
) -> tuple[pa.Table, TemporalSplitReport]:
    """The temporal split of the outputs of the QSTS ``dataset`` (module docstring) and its
    report. ``cutoffs_s``: ``(t1, t2)``, default the ``fractions`` (train, val, test) of the
    span of all trajectories. ``ValueError`` on a dataset the reader refuses
    (:func:`~gridfm_datakit_distr.io.reader.published_manifest`: a pending unit, a part not
    recorded), without trajectories, an unknown regime or network, bad cutoffs, and an empty
    train or test part unless ``allow_empty``."""
    if regime not in TEMPORAL_REGIMES:
        raise ValueError(f"unknown temporal regime {regime!r}: one of {TEMPORAL_REGIMES}")
    published_manifest(dataset)
    paths = read_table_or_none(dataset / "trajectories" / "paths")
    if paths is None or paths.num_rows == 0:
        raise ValueError(f"{dataset}: no trajectories/paths (not a QSTS dataset)")
    meta = read_table(
        dataset / "scenarios" / "scenario_meta",
        columns=["scenario_id", "network_id", "variant_id", "trajectory_id", "pf_status"],
    )
    tested = set(test_networks)
    if regime == "temporal_held_out_feeders":
        unknown = tested - set(paths["network_id"].to_pylist())
        if not tested or unknown:
            raise ValueError(f"{regime} needs test_networks of the dataset: {sorted(unknown)}")
    elif tested:
        raise ValueError("test_networks applies to temporal_held_out_feeders alone")
    intervals = _intervals(paths.to_pylist(), groups or {})
    group = overlap_groups(intervals)
    t1, t2 = _cutoffs(intervals, cutoffs_s, fractions)
    split, found = _assign(intervals, group, (t1, t2), tested, meta)
    rows = _rows(meta, split)
    retained = rows.num_rows
    # opf: the labelled ids of the whole dataset, so count what the filter drops from rows
    labelled = labelled_ids(dataset, rows, task, only_labelled=only_labelled)
    rows = rows.filter(pc.is_in(rows["scenario_id"], pa.array(labelled, pa.int64())))
    unlabelled = retained - rows.num_rows
    table = _table(rows, split)
    report = TemporalSplitReport(**found, unlabelled_outputs=unlabelled)
    counts = split_counts(table)
    empty = [name for name in ("train", "test") if not counts[name]]
    if empty and not allow_empty:
        raise ValueError(
            f"{regime}: empty {' and '.join(empty)} split ("
            + ", ".join(f"{name} {n}" for name, n in counts.items())
            + f"; cutoffs {t1}, {t2} s; {report.n_groups} overlap group(s) of {report.n_paths} "
            f"trajectories, {report.crossing_paths} crossing a cutoff, "
            f"{len(report.conflicting)} in conflict): one connected group can make a split "
            "impossible (allow_empty=True returns it)"
        )
    return table, report


def _intervals(
    paths: list[dict[str, Any]], groups: Mapping[str, str]
) -> dict[PathKey, tuple[str, int, int]]:
    """Each trajectory's series and source interval in seconds, warm-up included."""
    out = {}
    for p in paths:
        d = int(p["input_step_s"])
        start = int(p["start_index"]) * d
        m = int(p["output_step_s"]) // d  # input rows per output
        stop = start + (int(p["warmup_steps"]) + m * int(p["steps"])) * d
        series = groups.get(p["network_id"], p["network_id"])
        out[(str(p["network_id"]), str(p["variant_id"]), int(p["trajectory_id"]))] = (
            series, start, stop,
        )  # fmt: skip
    return out


def _cutoffs(
    intervals: Mapping[PathKey, tuple[str, int, int]],
    cutoffs_s: tuple[int, int] | None,
    fractions: tuple[float, float, float],
) -> tuple[int, int]:
    if cutoffs_s is None:
        f = np.asarray(fractions, dtype=np.float64)
        if f.shape != (3,) or not np.all(f >= 0) or abs(f.sum() - 1.0) > 1e-9:
            raise ValueError(f"fractions must be three non-negative numbers summing to 1: {f}")
        lo = min(v[1] for v in intervals.values())
        hi = max(v[2] for v in intervals.values())
        cutoffs_s = (lo + round(f[0] * (hi - lo)), lo + round((f[0] + f[1]) * (hi - lo)))
    t1, t2 = (int(t) for t in cutoffs_s)
    if t1 > t2:
        raise ValueError(f"cutoffs must satisfy t1 <= t2: {cutoffs_s}")
    return t1, t2


def _assign(
    intervals: Mapping[PathKey, tuple[str, int, int]],
    group: Mapping[PathKey, int],
    cutoffs: tuple[int, int],
    tested: set[str],
    meta: pa.Table,
) -> tuple[dict[PathKey, str], dict[str, Any]]:
    """The split of each kept trajectory and the report's counts."""
    t1, t2 = cutoffs
    span: dict[int, tuple[int, int]] = {}
    for path, g in group.items():
        _, lo, hi = intervals[path]
        a, b = span.get(g, (lo, hi))
        span[g] = (min(a, lo), max(b, hi))
    test_groups = {g for path, g in group.items() if path[0] in tested}
    outputs = _outputs_per_path(meta)
    split: dict[PathKey, str] = {}
    crossing: list[PathKey] = []
    conflicting: list[PathKey] = []
    for path, g in sorted(group.items()):
        lo, hi = span[g]
        if path[0] in tested:
            split[path] = "test"
        elif g in test_groups:
            conflicting.append(path)
        elif hi <= t1:
            split[path] = "train"
        elif lo >= t1 and (tested or hi <= t2):  # held out feeders: no chronological test
            split[path] = "val"
        elif not tested and lo >= t2:
            split[path] = "test"
        else:
            crossing.append(path)
    return split, {
        "cutoffs_s": (t1, t2),
        "n_paths": len(group),
        "n_groups": len(span),
        "crossing_paths": len(crossing),
        "crossing_outputs": sum(outputs.get(p, 0) for p in crossing),
        "conflicting": tuple(conflicting),
        "conflicting_outputs": sum(outputs.get(p, 0) for p in conflicting),
    }


def _path_keys(meta: pa.Table) -> list[PathKey | None]:
    """The trajectory of each row of ``meta`` (None: a snapshot scenario)."""
    return [
        None if r is None else (str(n), str(v), int(r))
        for n, v, r in zip(
            meta["network_id"].to_pylist(),
            meta["variant_id"].to_pylist(),
            meta["trajectory_id"].to_pylist(),
            strict=True,
        )
    ]


def _outputs_per_path(meta: pa.Table) -> dict[PathKey, int]:
    counts: dict[PathKey, int] = {}
    for key in _path_keys(meta):
        if key is not None:
            counts[key] = counts.get(key, 0) + 1
    return counts


def _rows(meta: pa.Table, split: Mapping[PathKey, str]) -> pa.Table:
    """The outputs of ``meta`` whose trajectory has a split."""
    return meta.filter(pa.array([key in split for key in _path_keys(meta)], pa.bool_()))


def _table(rows: pa.Table, split: Mapping[PathKey, str]) -> pa.Table:
    out: dict[str, list[object]] = {name: [] for name in SPLIT_SCHEMA.names}
    sids = np.asarray(rows["scenario_id"].to_numpy(), dtype=np.int64).tolist()
    for sid, key in zip(sids, _path_keys(rows), strict=True):
        assert key is not None  # _rows kept trajectories' outputs alone
        _, k, s = split_scenario_id(sid)
        out["network_id"].append(key[0])
        out["variant_idx"].append(k)
        out["s"].append(s)
        out["scenario_id"].append(sid)
        out["split"].append(split[key])
    table = pa.table(out, schema=SPLIT_SCHEMA)
    return table.sort_by([("network_id", "ascending"), ("variant_idx", "ascending"),
                          ("s", "ascending")])  # fmt: skip
