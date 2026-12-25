"""Sequences of a QSTS dataset: one trajectory's outputs in order, and windows of consecutive
labelled outputs within one trajectory.

A window never spans two trajectories (their control histories are separate) and never steps over
an output without a power-flow label: a gap between two labelled outputs (a failed label, an
unreachable output after a divergence) ends one window and the next starts after it. Engine-free.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from gridfm_datakit_distr.io.reader import PF_LABEL_STATUS

__all__ = ["path_outputs", "sequence_windows"]


def path_outputs(meta: pa.Table, variant_id: str, trajectory_id: int) -> pa.Table:
    """The rows of ``meta`` (``scenarios/scenario_meta`` with ``variant_id``, ``trajectory_id``
    and ``step_idx``, e.g. ``read_table(root / "scenarios" / "scenario_meta")``) of one
    trajectory, by ``step_idx``: every planned output, labelled or not."""
    mine = meta.filter(
        pc.and_(
            pc.equal(meta["variant_id"], pa.scalar(variant_id)),
            pc.equal(meta["trajectory_id"], pa.scalar(trajectory_id, pa.int32())),
        )
    )
    return mine.sort_by([("step_idx", "ascending")])


def sequence_windows(meta: pa.Table, length: int, *, stride: int = 1) -> list[NDArray[np.int64]]:
    """The ``scenario_id`` of every window of ``length`` consecutive outputs of one trajectory, all
    with a power-flow label, every ``stride`` steps; from ``meta`` (``scenario_id``,
    ``variant_id``, ``trajectory_id``, ``step_idx``, ``pf_status``). Ordered by variant,
    trajectory and first step; snapshot rows (null ``trajectory_id``) have no windows."""
    if length < 1 or stride < 1:
        raise ValueError(f"length and stride must be >= 1, got {length} and {stride}")
    rows = meta.filter(pc.is_valid(meta["trajectory_id"])).sort_by(
        [("variant_id", "ascending"), ("trajectory_id", "ascending"), ("step_idx", "ascending")]
    )
    sid = np.asarray(rows["scenario_id"].to_numpy(), dtype=np.int64)
    variants, paths = rows["variant_id"].to_pylist(), rows["trajectory_id"].to_pylist()
    path = list(zip(variants, paths, strict=True))
    step = np.asarray(rows["step_idx"].to_numpy(), dtype=np.int64)
    good = np.asarray(pc.equal(rows["pf_status"], pa.scalar(PF_LABEL_STATUS)).to_numpy(False))
    windows = []
    for first in range(len(sid) - length + 1):
        last = first + length - 1
        if (
            path[first] == path[last]
            and step[last] - step[first] == length - 1  # no missing step in between
            and step[first] % stride == 0
            and good[first : last + 1].all()
        ):
            windows.append(sid[first : last + 1])
    return windows
