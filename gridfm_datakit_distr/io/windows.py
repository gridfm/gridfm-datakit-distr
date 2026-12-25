"""Planned windows in a dataset: their parts, their reading and their masks
(docs/manual/outputs.md §6.2).

The tables of :data:`~gridfm_datakit_distr.io.schema.WINDOW_TABLES` hold one part per trajectory
and run, ``plans/<table>/part-{i:05d}-{k:04d}-r{r:05d}-{run_id}.parquet`` (``i`` the network, ``k``
the variant, ``r`` the trajectory; :func:`part_name`): a part never depends on the chunk size or
the number of workers, and its rows carry their whole key
(:data:`~gridfm_datakit_distr.io.schema.WINDOW_KEYS`). A part is written atomically and whole
(:func:`write_window_parts`); writing it again replaces it, so a resumed or repeated run leaves the
same rows. Two windows may plan the same target instant: they are told apart by their
``window_id``, never merged.

Two masks keep the training targets apart from what was executed: :func:`verified_plan_mask`, the
rows of complete, verified plans (``plans/windows.plan_verified``), and :func:`executed_mask`, the
live ticks whose command the units delivered unchanged. Neither table holds forecast inputs: a
period's inputs are those of its trajectory's scenario at ``window_steps.step_idx``. No row holds
a ``scenario_id``, whose network bits a merge renumbers.

Nothing here imports the engine or the OPF.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.reader import read_table_or_none
from gridfm_datakit_distr.io.writer import DatasetWriter, part_key

RUN_ID = re.compile(r"[A-Za-z0-9_]+")
"""What a run id may hold: it names the run's parts."""
_WINDOW = ("run_id", "variant_id", "trajectory_id", "window_id")


def part_name(i: int, k: int, r: int, run_id: str) -> str:
    """The part key of trajectory ``r`` of variant ``k`` of network ``i`` in run ``run_id``."""
    if not RUN_ID.fullmatch(run_id):
        raise ValueError(f"run id {run_id!r}: letters, digits and underscores only")
    return f"{part_key(i, k)}-r{r:05d}-{run_id}"


def duplicated_keys(table: pa.Table, keys: tuple[str, ...]) -> int:
    """The rows of ``table`` whose ``keys`` another row also has."""
    if not table.num_rows:
        return 0
    counts = table.group_by(list(keys)).aggregate([([], "count_all")])
    return int(pc.sum(pc.subtract(counts["count_all"], 1)).as_py() or 0)


def write_window_parts(
    root: Path, i: int, k: int, r: int, run_id: str, tables: Mapping[str, pa.Table]
) -> list[str]:
    """Write the tables of one trajectory and run (each of :data:`WINDOW_TABLES`, missing ones
    empty) as its parts; returns their paths from ``root``. ``ValueError``, before any is written,
    on a table of another schema, a row of another run or trajectory, or a key held twice."""
    unknown = set(tables) - set(schema.WINDOW_TABLES)
    if unknown:
        raise ValueError(f"not a plans table: {sorted(unknown)}")
    key = part_name(i, k, r, run_id)
    parts = {name: tables.get(name, s.empty_table()) for name, s in schema.WINDOW_TABLES.items()}
    for name, data in parts.items():  # all checked before any is written
        schema.check_schema(data, schema.WINDOW_TABLES[name], name)
        runs = {str(x) for x in data["run_id"].to_pylist()}
        paths = {int(x) for x in data["trajectory_id"].to_numpy()}
        if runs - {run_id} or paths - {r}:
            raise ValueError(
                f"{name}: rows of runs {sorted(runs)} and trajectories {sorted(paths)} in the "
                f"part of run {run_id!r}, trajectory {r}"
            )
        if n := duplicated_keys(data, schema.WINDOW_KEYS[name]):
            raise ValueError(f"{name}: {n} row(s) repeat a key {schema.WINDOW_KEYS[name]}")
    writer = DatasetWriter(root)
    return [writer.write_part(n, key, d, schema.WINDOW_TABLES[n]) for n, d in parts.items()]


def read_windows(root: Path) -> dict[str, pa.Table]:
    """Every plans table of the dataset at ``root``, sorted by its key; a dataset without plans
    gives empty tables. ``ValueError`` when two parts hold one key."""
    out = {}
    for name, expected in schema.WINDOW_TABLES.items():
        data = read_table_or_none(root / name)
        data = expected.empty_table() if data is None else data.cast(expected)
        keys = schema.WINDOW_KEYS[name]
        if n := duplicated_keys(data, keys):
            raise ValueError(f"{root}: {name} holds {n} row(s) of a repeated key {keys}")
        out[name] = data.sort_by([(c, "ascending") for c in keys])
    return out


def _window_keys(table: pa.Table) -> list[tuple[object, ...]]:
    return list(zip(*(table[c].to_pylist() for c in _WINDOW), strict=True))


def verified_plan_mask(windows: pa.Table, rows: pa.Table) -> NDArray[np.bool_]:
    """Per row of ``rows`` (``plans/window_steps``, ``window_actions`` or ``window_energy``):
    whether its window is a complete plan with ``plan_verified`` in ``windows``."""
    ok = pc.and_(windows["complete"], windows["plan_verified"])
    verified = set(_window_keys(windows.filter(ok)))
    return np.array([key in verified for key in _window_keys(rows)], dtype=np.bool_)


def executed_mask(executions: pa.Table) -> NDArray[np.bool_]:
    """Per row of ``plans/executions``: whether the units delivered its command unchanged."""
    return np.array([o == "executed" for o in executions["outcome"].to_pylist()], dtype=np.bool_)
