"""The QSTS rules of ``merge`` (:mod:`gridfm_datakit_distr.io.merge`): inputs differ only by whole
trajectories appended at the end, and a trajectory held by several inputs is the same in each.

A path's keys ``s = r * T + j`` hold only while the paths before it are the same, so the inputs'
``trajectories.start_indices`` must be prefixes of the longest; a variant held by several inputs
must have equal ``trajectories/paths`` rows (input and mapping digests, seed, outcome) for every
trajectory they share. Engine-free.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pyarrow.parquet as pq

from gridfm_datakit_distr.io.manifest import Manifest

__all__ = ["check_paths", "same_paths"]


def check_paths(roots: Sequence[Path], manifests: Sequence[Manifest]) -> None:
    """``ValueError`` unless the QSTS inputs' ``start_indices`` are prefixes of the longest one: a
    path's keys ``s = r * T + j`` hold only while the paths before it are the same."""
    starts = [m.config["scenarios"].get("trajectories", {}).get("start_indices") for m in manifests]
    known = [(root, list(s)) for root, s in zip(roots, starts, strict=True) if s is not None]
    if not known:
        return
    longest = max((s for _, s in known), key=len)
    for root, s in known:
        if s != longest[: len(s)]:
            raise ValueError(
                f"{root}: trajectories.start_indices {s} is not a prefix of {longest}: QSTS "
                "datasets merge only by whole paths appended at the end"
            )


def same_paths(a: Path, key_a: str, b: Path, key_b: str) -> bool:
    """Whether the ``trajectories/paths`` rows of a variant held in both datasets (part key
    ``key_a`` in ``a``, ``key_b`` in ``b``) are equal for every ``trajectory_id`` both hold:
    start, cadences, input and mapping digests, seed and outcome. True without such rows."""
    rows = []
    for root, key in ((a, key_a), (b, key_b)):
        parts = sorted((root / "trajectories" / "paths").glob(f"part-{key}-*.parquet"))
        rows.append({r["trajectory_id"]: r for p in parts for r in pq.read_table(p).to_pylist()})
    return all(rows[0][t] == rows[1][t] for t in rows[0].keys() & rows[1].keys())
