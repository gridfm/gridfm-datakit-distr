"""QSTS preflight and scheduling without an engine: the trajectories fitting each network's
source profiles, and the groups of units that run and are recorded together."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from gridfm_datakit_distr.config.load import Issue
from gridfm_datakit_distr.config.schema import GenerationConfig, QstsScenarios, QstsTrajectories
from gridfm_datakit_distr.io.manifest import Manifest, Unit
from gridfm_datakit_distr.scenarios.profiles import ProfileError, read_series

if TYPE_CHECKING:
    from gridfm_datakit_distr.solve.executor import Job


def window_issues(t: QstsTrajectories, available_rows: int, interval_s: int) -> list[str]:
    """Why the trajectories ``t`` do not fit a source of ``available_rows`` rows at
    ``interval_s`` seconds: the source interval must equal ``input_step_s`` and every path's
    consumed rows ``[a[r], a[r] + W + M*T)`` (``M = output_step_s / input_step_s``) must lie
    inside the source (the last valid start is ``available_rows - W - M*T``; a profile is never
    wrapped). Empty when they fit."""
    issues = []
    if interval_s != t.input_step_s:
        issues.append(
            f"source interval {interval_s} s does not match trajectories.input_step_s "
            f"{t.input_step_s} s"
        )
    m = t.output_step_s // t.input_step_s
    requested_stop = max(t.start_indices) + t.warmup_steps + m * t.steps
    if requested_stop > available_rows:
        issues.append(
            f"trajectories request source rows up to {requested_stop} "
            f"(max start {max(t.start_indices)} + warmup {t.warmup_steps} + steps "
            f"{t.steps} x {m} input rows per output) but only {available_rows} rows are available"
        )
    return issues


def qsts_range_issues(
    config: GenerationConfig, jobs: Sequence[Job], root: Path | None = None
) -> list[Issue]:
    """Why the QSTS trajectories of ``config`` exceed each network's source profiles
    (:func:`window_issues` on the network's loadshape series: its shortest multi-point shape
    bounds the window, so one short series exhausted while another continues is refused).
    Returns ``(location, reason)`` issues naming the offending network; empty when the config is
    snapshot mode or every network serves every path.
    """
    if not isinstance(config.scenarios, QstsScenarios):
        return []
    t = config.scenarios.trajectories
    issues: list[Issue] = []
    for job in jobs:
        location = f"networks.{job.network.id}"
        try:
            series = read_series(job.network, root)
        except ProfileError as exc:
            issues.append((location, str(exc)))
            continue
        available = series.p_w.shape[1]
        issues += [(location, r) for r in window_issues(t, available, series.interval_s)]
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
