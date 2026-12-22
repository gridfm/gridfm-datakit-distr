"""QSTS preflight and scheduling without an engine: the trajectories fitting each network's
source profiles, and the groups of units that run and are recorded together."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from gridfm_datakit_distr.config.load import Issue
from gridfm_datakit_distr.config.schema import GenerationConfig, QstsScenarios
from gridfm_datakit_distr.io.manifest import Manifest, Unit
from gridfm_datakit_distr.scenarios.profiles import ProfileError, read_series

if TYPE_CHECKING:
    from gridfm_datakit_distr.solve.executor import Job


def qsts_range_issues(
    config: GenerationConfig, jobs: Sequence[Job], root: Path | None = None
) -> list[Issue]:
    """Why the QSTS trajectories of ``config`` exceed each network's source profiles.

    For every network, the requested source range ``[min(start_indices),
    max(start_indices) + warmup_steps + steps)`` must fit the available rows of the loadshape
    series, and the series' interval must equal ``input_step_s``. Returns ``(location, reason)``
    issues naming the offending network, the requested range and the available range; empty when
    the config is snapshot mode or every network serves every path.
    """
    if not isinstance(config.scenarios, QstsScenarios):
        return []
    t = config.scenarios.trajectories
    requested_stop = max(t.start_indices) + t.warmup_steps + t.steps
    issues: list[Issue] = []
    for job in jobs:
        try:
            series = read_series(job.network, root)
        except ProfileError as exc:
            issues.append((f"networks.{job.network.id}", str(exc)))
            continue
        available = series.p_w.shape[1]
        if series.interval_s != t.input_step_s:
            issues.append(
                (
                    f"networks.{job.network.id}",
                    f"source interval {series.interval_s} s does not match "
                    f"trajectories.input_step_s {t.input_step_s} s",
                )
            )
        if requested_stop > available:
            issues.append(
                (
                    f"networks.{job.network.id}",
                    f"trajectories request source rows up to {requested_stop} "
                    f"(max start {max(t.start_indices)} + warmup {t.warmup_steps} + steps "
                    f"{t.steps}) but only {available} rows are available",
                )
            )
    return issues


def todo_groups(config: GenerationConfig, manifest: Manifest) -> list[list[Unit]]:
    """The units still to run, in key order, as the groups that run and are recorded together: a
    snapshot unit alone; every part of a QSTS trajectory with a part not done (a trajectory is
    never resumed part way: its parts continue one control history)."""
    units = sorted(manifest.units.values(), key=lambda u: u.key)
    if not isinstance(config.scenarios, QstsScenarios):
        return [[u] for u in units if u.status != "done"]
    steps = config.scenarios.trajectories.steps
    paths: dict[tuple[int, int, int], list[Unit]] = {}
    for unit in units:
        paths.setdefault((unit.network_idx, unit.variant_idx, unit.first // steps), []).append(unit)
    return [group for group in paths.values() if any(u.status != "done" for u in group)]
