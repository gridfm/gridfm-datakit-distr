"""Benchmark splits of a dataset's scenarios: the catalog-aware :func:`make_splits`.

The split tables, their schema, constants, reading, checking and selection live in
:mod:`gridfm_datakit_distr.io.splits` and are re-exported here, so that the views
(:mod:`gridfm_datakit_distr.views.factor_graph`) select scenarios through ``io/`` alone, without
importing :mod:`gridfm_datakit_distr.evaluation`. This module adds the one input ``io/`` cannot
read itself (``io/`` sits below ``networks/`` in the layering): the network groups the catalog
declares for the ``grouped`` regimes, which :func:`make_splits` passes to
:func:`gridfm_datakit_distr.io.splits.make_splits`, and :func:`make_temporal_splits` to the
temporal splits of a QSTS dataset (:mod:`gridfm_datakit_distr.io.temporal_splits`).
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
from typing import Literal

import pyarrow as pa
import pyarrow.parquet as pq

from gridfm_datakit_distr.io import splits as _io_splits
from gridfm_datakit_distr.io import temporal_splits as _io_temporal
from gridfm_datakit_distr.io.opf_status import LABEL_STATUSES
from gridfm_datakit_distr.io.splits import (
    DEFAULT_FRACTIONS as DEFAULT_FRACTIONS,
)
from gridfm_datakit_distr.io.splits import (
    DEFAULT_VAL_FRACTION as DEFAULT_VAL_FRACTION,
)
from gridfm_datakit_distr.io.splits import (
    GROUPED_REGIMES as GROUPED_REGIMES,
)
from gridfm_datakit_distr.io.splits import (
    PF_LABEL_STATUS as PF_LABEL_STATUS,
)
from gridfm_datakit_distr.io.splits import (
    REGIMES as REGIMES,
)
from gridfm_datakit_distr.io.splits import (
    SPLIT_SCHEMA as SPLIT_SCHEMA,
)
from gridfm_datakit_distr.io.splits import (
    SPLITS as SPLITS,
)
from gridfm_datakit_distr.io.splits import (
    SplitRegime as SplitRegime,
)
from gridfm_datakit_distr.io.splits import (
    bucket as bucket,
)
from gridfm_datakit_distr.io.splits import (
    read_splits as read_splits,
)
from gridfm_datakit_distr.io.splits import (
    select_scenarios as select_scenarios,
)
from gridfm_datakit_distr.io.splits import (
    split_counts as split_counts,
)
from gridfm_datakit_distr.io.splits import (
    write_splits as write_splits,
)
from gridfm_datakit_distr.io.temporal_splits import (
    TEMPORAL_REGIMES as TEMPORAL_REGIMES,
)
from gridfm_datakit_distr.io.temporal_splits import (
    TemporalRegime as TemporalRegime,
)
from gridfm_datakit_distr.io.temporal_splits import (
    TemporalSplitReport as TemporalSplitReport,
)
from gridfm_datakit_distr.networks.catalog import load_catalog

OPF_LABEL_STATUSES = LABEL_STATUSES
"""``opf/opf_meta.opf_status`` values that carry an OPF label when ``verified`` is True
(:func:`~gridfm_datakit_distr.io.opf_status.opf_label_mask`)."""


def _catalog_groups(dataset: Path) -> dict[str, str]:
    """The group of each network of the dataset's catalog: the one the catalog declares for it
    (its source matching the stored one), else the network alone in a group named by its id."""
    rows = pq.read_table(
        dataset / "catalog" / "networks.parquet", columns=["network_id", "source"]
    ).to_pylist()
    known = load_catalog().networks
    groups: dict[str, str] = {}
    for r in rows:  # a network of no catalog source (a user's own) is alone
        n = known.get(r["network_id"])
        declared = n.group if n is not None and n.source == r["source"] else None
        groups[r["network_id"]] = declared or r["network_id"]
    return groups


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
) -> pa.Table:
    """The split of every scenario of ``dataset`` under ``regime`` (:data:`SPLIT_SCHEMA` table):
    :func:`gridfm_datakit_distr.io.splits.make_splits`, with the catalog's network ``groups``
    read and passed when ``grouped`` (the regimes and arguments are documented in
    :mod:`gridfm_datakit_distr.io.splits`)."""
    return _io_splits.make_splits(
        dataset,
        regime,
        fractions=fractions,
        test_source=test_source,
        test_wiring=test_wiring,
        test_der_min=test_der_min,
        test_der_max=test_der_max,
        val_fraction=val_fraction,
        val_by=val_by,
        task=task,
        only_labelled=only_labelled,
        require_controls_hold=require_controls_hold,
        grouped=grouped,
        allow_empty=allow_empty,
        groups=_catalog_groups(dataset) if grouped else None,
    )


def make_temporal_splits(
    dataset: Path,
    regime: TemporalRegime = "temporal",
    *,
    cutoffs_s: tuple[int, int] | None = None,
    fractions: tuple[float, float, float] = DEFAULT_FRACTIONS,
    test_networks: Collection[str] = (),
    task: Literal["pf", "opf"] = "pf",
    only_labelled: bool = True,
    allow_empty: bool = False,
) -> tuple[pa.Table, TemporalSplitReport]:
    """The temporal split of a QSTS dataset and its report:
    :func:`gridfm_datakit_distr.io.temporal_splits.make_temporal_splits`, with the networks of
    one catalog group (copies of one feeder, feeders of one network) read as one source series,
    always: they share source rows, so their overlapping trajectories go together and a held-out
    network's siblings never train on its rows."""
    return _io_temporal.make_temporal_splits(
        dataset,
        regime,
        cutoffs_s=cutoffs_s,
        fractions=fractions,
        test_networks=test_networks,
        task=task,
        only_labelled=only_labelled,
        groups=_catalog_groups(dataset),
        allow_empty=allow_empty,
    )
