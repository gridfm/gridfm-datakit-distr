"""Benchmark splits of a dataset's scenarios, keyed by ``(network_id, variant_idx, s)``.

The split tables and their reading, checking and selection live in ``io/`` so that the views
(:mod:`gridfm_datakit_distr.views.factor_graph`) select scenarios through ``io/`` alone, without
importing :mod:`gridfm_datakit_distr.evaluation`; :mod:`gridfm_datakit_distr.evaluation.splits`
re-exports them and adds the catalog-declared network groups of the ``grouped`` regimes (the one
input this module cannot read itself: ``io/`` sits below ``networks/`` in the layering).

A scenario goes to ``train``, ``val`` or ``test`` by a hash of its key, or of the part of the key
the regime keeps together, never by its row or by the other scenarios of the dataset: a scenario
keeps its split when networks, variants or scenarios are added, and the splits of two datasets
generated with the same configuration agree after merging them. A table also holds the
``scenario_id`` of its dataset, and a merged dataset can have others than its inputs:
:func:`select_scenarios` refuses a table with a row whose key and ``scenario_id`` do not name one
scenario of the dataset, but cannot tell where a table without any was made. The hash is SHA-256
of the JSON array ``[regime, *key]`` (UTF-8); its first 53 bits over ``2^53`` give a number in
``[0, 1)`` that the fractions cut.

Regimes:

- ``in_distribution``: each scenario on its own, ``(network_id, variant_idx, s)``, into
  ``fractions`` (train, val, test);
- ``held_out_variants``: the scenarios of a variant together, ``(network_id, variant_idx)``;
- ``held_out_feeders``: the variants and scenarios of a network together, ``(network_id,)``;
- ``held_out_source``: the networks of the catalog source ``test_source`` (``catalog/networks``
  ``source``) are the test set, the others split into train and val with ``val_fraction``;
- ``wiring``: the networks whose ``neutral_representation`` is ``test_wiring`` (``explicit``:
  four-wire, ``kron``: three-wire) are the test set, the others train and val;
- ``der_bin``: the variants whose share of customers with PV (``scenario_meta.der_penetration``)
  lies in ``[test_der_min, test_der_max]`` are the test set, the other variants train and val by
  ``(network_id, variant_idx)``.

In ``held_out_source`` and ``wiring`` the train/val cut keeps networks together (``val_by``
``network``) or variants (``variant``).

``grouped`` (``held_out_feeders``, ``held_out_source``, ``wiring``) keeps network groups
together, not networks: the networks to which the catalog gives one ``group`` (the feeders of a
CSIRO network, and ``ieee_eulv``, which is ENWL's ``n01_f1``), passed in as the ``groups``
argument of :func:`make_splits` (:mod:`gridfm_datakit_distr.evaluation.splits` reads them from the
catalog); any other network, a user's own included, is alone in a group named by its id, and keeps
its split. ``held_out_feeders`` and the train/val cut by ``network`` hash ``(group,)`` instead of
``(network_id,)``. In ``held_out_source`` and ``wiring`` the networks outside the test set that
share a group with a network of it are left out of the table, and a ``UserWarning`` names them:
adding a network of the test set leaves out the networks of its group, which had a split before.

A split whose train or test part comes out empty is refused (``ValueError``) unless
``allow_empty``: the split of one part of a dataset, such as the dataset of one network before a
merge, is well defined and can leave a part empty.
"""

from __future__ import annotations

import functools
import hashlib
import json
import warnings
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numpy.typing import NDArray

from gridfm_datakit_distr.io.reader import PF_LABEL_STATUS as PF_LABEL_STATUS
from gridfm_datakit_distr.io.reader import (
    DatasetReader,
    check_parts,
    labelled_ids,
    read_table,
    read_table_or_none,
)
from gridfm_datakit_distr.io.schema import check_schema
from gridfm_datakit_distr.io.writer import write_parquet
from gridfm_datakit_distr.model.ids import (
    MAX_SCENARIO_INDEX,
    SCENARIO_BITS,
    VARIANT_BITS,
    split_scenario_id,
)

SplitRegime = Literal[
    "in_distribution",
    "held_out_variants",
    "held_out_feeders",
    "held_out_source",
    "wiring",
    "der_bin",
]
REGIMES: tuple[str, ...] = get_args(SplitRegime)
GROUPED_REGIMES = ("held_out_feeders", "held_out_source", "wiring")
"""The regimes that hold out networks, which ``grouped`` turns into network groups."""
SPLITS = ("train", "val", "test")
DEFAULT_FRACTIONS = (0.70, 0.15, 0.15)
DEFAULT_VAL_FRACTION = 0.15 / (0.70 + 0.15)
"""Share of val among the scenarios outside a held-out test set: the default fractions' ratio."""

_FIELDS: list[pa.Field[Any]] = [
    pa.field("network_id", pa.string(), nullable=False),
    pa.field("variant_idx", pa.int32(), nullable=False),
    pa.field("s", pa.int32(), nullable=False),
    pa.field("scenario_id", pa.int64(), nullable=False),
    pa.field("split", pa.string(), nullable=False),
]
SPLIT_SCHEMA = pa.schema(_FIELDS)
"""A split table: one row per scenario; ``scenario_id`` is the dataset's (it can change when
datasets are merged, the key does not)."""
_KEY = ["network_id", "variant_idx", "s"]
"""The columns that identify a scenario in every dataset that holds its network."""


def bucket(regime: str, *key: str | int) -> float:
    """A number in ``[0, 1)`` fixed by ``regime`` and ``key`` alone (module docstring)."""
    text = json.dumps([regime, *key], ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return (int.from_bytes(digest[:8], "big") >> 11) / 2**53


def _cut(u: float, fractions: tuple[float, float, float]) -> str:
    if u < fractions[0]:
        return "train"
    return "val" if u < fractions[0] + fractions[1] else "test"


def _is_qsts(dataset: Path) -> bool:
    """Whether ``dataset`` holds QSTS trajectories (non-empty ``trajectories/paths``)."""
    paths = read_table_or_none(dataset / "trajectories" / "paths", columns=["trajectory_id"])
    return paths is not None and paths.num_rows > 0


def make_splits(
    dataset: Path,
    regime: SplitRegime = "in_distribution",
    *,
    fractions: tuple[float, float, float] = DEFAULT_FRACTIONS,
    test_source: str | None = None,
    test_wiring: Literal["explicit", "kron"] = "explicit",
    test_der_min: float = 0.5,
    test_der_max: float = 1.0,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    val_by: Literal["network", "variant"] = "network",
    task: Literal["pf", "opf"] = "pf",
    only_labelled: bool = True,
    require_controls_hold: bool = False,
    grouped: bool = False,
    allow_empty: bool = False,
    groups: Mapping[str, str] | None = None,
) -> pa.Table:
    """The split of every scenario of ``dataset`` under ``regime`` (:data:`SPLIT_SCHEMA`, sorted
    by key). ``fractions`` (train, val, test) cut the first three regimes, ``val_fraction`` the
    scenarios outside the test set of the other three. With ``only_labelled``, only the
    scenarios with a label of ``task``: a converged power flow (``pf``), a verified OPF label
    (``opf``, :func:`~gridfm_datakit_distr.io.opf_status.opf_label_mask`). With
    ``require_controls_hold`` (``opf`` only), not the scenarios whose ``opf_meta.controls_hold``
    is False: those without controls (null) and those whose controls hold stay (a dataset before
    schema 2.3.0 has no ``controls_hold`` column: none is left out). Dropping scenarios never
    moves the others. With ``grouped`` (:data:`GROUPED_REGIMES`), network groups
    instead of networks (module docstring), read from ``groups`` (network id to group; required
    then, :mod:`gridfm_datakit_distr.evaluation.splits` provides it from the catalog); a
    ``UserWarning`` names the networks left out. ``ValueError`` on an invalid argument, and on an
    empty train or test part unless ``allow_empty``."""
    _check(regime, fractions, test_wiring, test_der_min, test_der_max, val_fraction, val_by, task)
    if grouped and regime not in GROUPED_REGIMES:
        raise ValueError(f"grouped applies to {GROUPED_REGIMES}, not to {regime!r}")
    if require_controls_hold and task != "opf":
        raise ValueError("require_controls_hold applies to task 'opf' alone")
    if regime == "in_distribution" and _is_qsts(dataset):
        warnings.warn(
            "in_distribution hashes individual scenarios and splits correlated timesteps of a "
            "QSTS trajectory across train/val/test; use make_temporal_splits(..., "
            "regime='temporal') for overlap-safe chronological splits",
            stacklevel=2,
        )
    check_parts(dataset, ["scenarios/scenario_meta"])
    columns = ["scenario_id", "network_id", "pf_status", "der_penetration"]
    meta = read_table(dataset / "scenarios" / "scenario_meta", columns=columns)
    if only_labelled or require_controls_hold:
        # one label rule for the splits, the views and the evaluation (:func:`labelled_ids`);
        # FileNotFoundError propagates: a dataset without opf/opf_meta has no OPF labels
        keep = labelled_ids(
            dataset, meta, task, only_labelled=only_labelled,
            require_controls_hold=require_controls_hold,
        )  # fmt: skip
        meta = meta.filter(pc.is_in(meta["scenario_id"], pa.array(keep)))
    tested: set[str] = set()
    group: dict[str, str] = {}
    if regime in ("held_out_source", "wiring") or grouped:
        catalog = pq.read_table(
            dataset / "catalog" / "networks.parquet",
            columns=["network_id", "source", "neutral_representation"],
        ).to_pylist()
        if grouped:
            if groups is None:
                raise ValueError(
                    "grouped=True needs the catalog's network groups (the groups argument; "
                    "gridfm_datakit_distr.evaluation.splits.make_splits reads them)"
                )
            for r in catalog:  # a network of no declared group (a user's own) is alone
                group[r["network_id"]] = groups.get(r["network_id"], r["network_id"])
        if regime == "held_out_source":
            sources = {str(r["source"]) for r in catalog}
            if test_source not in sources:
                raise ValueError(f"test_source {test_source!r} is not a source of the dataset: "
                                 f"{sorted(sources)}")  # fmt: skip
            tested = {r["network_id"] for r in catalog if r["source"] == test_source}
        elif regime == "wiring":
            tested = {
                r["network_id"] for r in catalog if r["neutral_representation"] == test_wiring
            }
    tested_groups = {group[n] for n in tested} if grouped else set()

    def unit(network_id: str) -> str:  # what the regime keeps together: a network or its group
        return group[network_id] if grouped else network_id

    # the stored share is float32: compare with the bounds rounded the same way (monotone)
    lo, hi = np.float32(test_der_min), np.float32(test_der_max)
    shared = functools.cache(bucket)  # a key of a network or a variant recurs in each scenario

    def split_of(network_id: str, k: int, s: int, share: float) -> str | None:
        if regime == "in_distribution":
            return _cut(bucket(regime, network_id, k, s), fractions)
        if regime == "held_out_variants":
            return _cut(shared(regime, network_id, k), fractions)
        if regime == "held_out_feeders":
            return _cut(shared(regime, unit(network_id)), fractions)
        if regime == "der_bin":
            if lo <= np.float32(share) <= hi:
                return "test"
            key: tuple[str | int, ...] = (network_id, k)
        else:  # held_out_source, wiring
            if network_id in tested:
                return "test"
            if grouped and group[network_id] in tested_groups:
                return None  # left out: it shares a group with the test set
            key = (unit(network_id),) if val_by == "network" else (network_id, k)
        return "val" if shared(regime, *key) < val_fraction else "train"

    rows: dict[str, list[object]] = {name: [] for name in SPLIT_SCHEMA.names}
    left_out: Counter[str] = Counter()
    for sid, network_id, share in zip(
        meta.column("scenario_id").to_numpy().tolist(),
        [str(x) for x in meta.column("network_id").to_pylist()],
        meta.column("der_penetration").to_numpy().tolist(),
        strict=True,
    ):
        _, k, s = split_scenario_id(sid)
        split = split_of(network_id, k, s, share)
        if split is None:
            left_out[network_id] += 1
            continue
        rows["network_id"].append(network_id)
        rows["variant_idx"].append(k)
        rows["s"].append(s)
        rows["scenario_id"].append(sid)
        rows["split"].append(split)
    if left_out:
        warnings.warn(
            f"{regime}, grouped: left out {left_out.total()} scenario(s) of {len(left_out)} "
            f"network(s) outside the test set that share a group with the test set: "
            f"{sorted(left_out)}",
            stacklevel=2,
        )
    table = pa.table(rows, schema=SPLIT_SCHEMA)
    counts = split_counts(table)
    empty = [name for name in ("train", "test") if not counts[name]]
    if empty and not allow_empty:
        more = (
            f"; {left_out.total()} more left out, sharing a group with the test set"
            if left_out
            else ""
        )
        cause = (
            "too few networks, variants or scenarios on each side of the cut"
            if table.num_rows
            else "no scenario to split"
        )
        raise ValueError(
            f"{regime}: empty {' and '.join(empty)} split ("
            + ", ".join(f"{name} {n}" for name, n in counts.items())
            + f" of {table.num_rows} scenarios{more}): {cause} (allow_empty=True returns it)"
        )
    return table.sort_by([("network_id", "ascending"), ("variant_idx", "ascending"),
                          ("s", "ascending")])  # fmt: skip


def _check(
    regime: str,
    fractions: tuple[float, float, float],
    test_wiring: str,
    test_der_min: float,
    test_der_max: float,
    val_fraction: float,
    val_by: str,
    task: str,
) -> None:
    if regime not in REGIMES:
        raise ValueError(f"unknown split regime {regime!r}: one of {REGIMES}")
    f = np.asarray(fractions, dtype=np.float64)
    if f.shape != (3,) or not np.all(np.isfinite(f) & (f >= 0)) or abs(f.sum() - 1.0) > 1e-9:
        raise ValueError(f"fractions must be three non-negative numbers summing to 1: {fractions}")
    if test_wiring not in ("explicit", "kron"):
        raise ValueError(f"test_wiring must be 'explicit' or 'kron', not {test_wiring!r}")
    if not 0.0 <= test_der_min <= test_der_max <= 1.0:
        raise ValueError(
            f"need 0 <= test_der_min <= test_der_max <= 1: {test_der_min}, {test_der_max}"
        )
    if not 0.0 <= val_fraction <= 1.0:
        raise ValueError(f"val_fraction must be in [0, 1]: {val_fraction}")
    if val_by not in ("network", "variant"):
        raise ValueError(f"val_by must be 'network' or 'variant', not {val_by!r}")
    if task not in ("pf", "opf"):
        raise ValueError(f"task must be 'pf' or 'opf', not {task!r}")


def _check_table(table: pa.Table, name: str) -> None:
    """``ValueError`` unless ``table`` has the schema, known split names and no scenario in two
    splits (a row given twice with one split is harmless)."""
    check_schema(table, SPLIT_SCHEMA, name)
    unknown = {str(x) for x in pc.unique(table.column("split")).to_pylist()} - set(SPLITS)
    if unknown:
        raise ValueError(f"{name}: unknown split names {sorted(unknown)}")
    per = table.group_by(_KEY).aggregate([("split", "count_distinct")])
    twice = per.filter(pc.greater(per["split_count_distinct"], pa.scalar(1)))
    if twice.num_rows:
        raise ValueError(
            f"{name}: {twice.num_rows} scenario(s) in more than one split, e.g. "
            f"{_key_text(twice.slice(0, 1))}"
        )


def _key_text(row: pa.Table) -> str:
    return "({})".format(", ".join(str(row[c][0].as_py()) for c in _KEY))


def write_splits(table: pa.Table, path: Path) -> Path:
    """Write a split table (:data:`SPLIT_SCHEMA`) to the Parquet file ``path``, atomically and
    encoded as the dataset's tables; returns it."""
    _check_table(table, str(path))
    write_parquet(path, table)
    return path


def read_splits(path: Path) -> pa.Table:
    """A split table written by :func:`write_splits` (its schema checked)."""
    table = pq.read_table(path)
    _check_table(table, str(path))
    return table


def select_scenarios(
    reader: DatasetReader,
    task: Literal["pf", "opf"],
    splits: pa.Table | Path | None,
    split: str | None,
    *,
    one_split: bool = False,
) -> NDArray[np.int64]:
    """The ``scenario_id`` (sorted) of the rows of ``splits``, a :data:`SPLIT_SCHEMA` table, the
    path of one or None (``make_splits`` of the reader's dataset for ``task``); those of ``split``
    if given. ``ValueError`` unless every row, whatever ``split``, names one scenario of the dataset
    by its key and by its ``scenario_id``, and no scenario is in two splits. The table may hold
    fewer scenarios than the dataset, and may have been made on another whose rows match, such as a
    merge's input whose networks kept their index: it selects that input's scenarios alone.

    With ``one_split`` (the sequence and window views), ``ValueError`` when ``split`` is None and
    the table holds more than one split: pooling them would drop each scenario's split, and a
    window of consecutive outputs could then mix train and test steps."""
    if splits is None:
        if _is_qsts(reader.root):
            raise ValueError(
                f"{reader.root}: QSTS dataset — pass an explicit temporal split table from "
                f"make_temporal_splits(...) via splits=... instead of split={split!r} alone "
                "(the default in_distribution hash splits correlated timesteps of one trajectory)"
            )
        table = make_splits(reader.root, task=task)
    elif isinstance(splits, pa.Table):
        table = splits
        _check_table(table, "splits")
        _check_dataset(table, reader, "splits")
    else:
        table = read_splits(Path(splits))
        _check_dataset(table, reader, str(splits))
    if split is not None:
        table = table.filter(pc.equal(table["split"], pa.scalar(split)))
    elif one_split:
        names = sorted(str(x) for x in pc.unique(table["split"]).to_pylist())
        if len(names) > 1:
            raise ValueError(
                f"the split table holds the splits {names}: pass split=... to select one "
                "(pooling them would let a window of consecutive outputs mix splits)"
            )
    return np.unique(np.asarray(table["scenario_id"].to_numpy(), dtype=np.int64))


def _check_dataset(table: pa.Table, reader: DatasetReader, name: str) -> None:
    """``ValueError`` unless every row of ``table`` is a scenario of the reader's dataset, the
    same one by its key and by its ``scenario_id``: a table made before a merge renumbered the
    networks would select another network's scenarios."""
    index = {str(n["network_id"]): int(n["network_idx"]) for n in reader.manifest.networks}
    i = np.array([index.get(str(n), -1) for n in table["network_id"].to_pylist()], dtype=np.int64)
    sid = np.asarray(table["scenario_id"].to_numpy(), dtype=np.int64)
    ours = (
        (sid >> (VARIANT_BITS + SCENARIO_BITS) == i)
        & ((sid >> SCENARIO_BITS) & ((1 << VARIANT_BITS) - 1) == table["variant_idx"].to_numpy())
        & (sid & MAX_SCENARIO_INDEX == table["s"].to_numpy())
        & np.isin(sid, reader.meta["scenario_id"].to_numpy())
    )
    if not ours.all():
        row = table.slice(int(np.argmin(ours)), 1)
        raise ValueError(
            f"{name}: {np.count_nonzero(~ours)} of {table.num_rows} row(s) without a match in "
            f"{reader.root}, e.g. {_key_text(row)} with scenario_id {row['scenario_id'][0]}. "
            "Make the splits again on this dataset (a merged dataset can have other scenario_id "
            "than its inputs; the split and prediction files saved for them are not updated)"
        )


def split_counts(table: pa.Table) -> dict[str, int]:
    """Scenarios per split: ``{"train": ..., "val": ..., "test": ...}``."""
    counts = Counter(table.column("split").to_pylist())
    return {name: counts.get(name, 0) for name in SPLITS}
