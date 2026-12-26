"""Run and stage multi-period planned windows (``scenarios.plans``) for a QSTS trajectory.

Called from :func:`~gridfm_datakit_distr.solve.qsts_units.write_trajectory` after the baseline
trajectory's outputs and trajectory tables have been staged, so live replays never affect the
baseline outputs. Each window is planned on the label context, verified per period and jointly,
optionally replayed live, and concatenated into the five ``plans/*`` parts of ``(r, run_id)``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa

from gridfm_datakit_distr.config.plans import QstsPlans, QstsTariff
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.windows import part_name
from gridfm_datakit_distr.io.writer import DatasetWriter
from gridfm_datakit_distr.opf.temporal import Coupling, Tariff
from gridfm_datakit_distr.solve.plan_tables import incomplete_window, window_tables
from gridfm_datakit_distr.solve.qsts import PathLog, QstsOutput, QstsRunner
from gridfm_datakit_distr.solve.qsts_opf import QstsOPF
from gridfm_datakit_distr.solve.qsts_outputs import QstsPath
from gridfm_datakit_distr.solve.qsts_plan import WindowPlanner, replay_window, window_periods

__all__ = ["stage_trajectory_plans", "tariff_of"]


def tariff_of(cfg: QstsTariff, horizon: int) -> Tariff:
    """Convert a validated :class:`QstsTariff` config into a :class:`Tariff` of ``horizon``
    periods."""

    def vec(value: float | list[float]) -> np.ndarray:
        if isinstance(value, list):
            return np.asarray(value, dtype=np.float64)
        return np.full(horizon, float(value), dtype=np.float64)

    return Tariff(
        buy_eur_per_mwh=vec(cfg.buy_eur_per_mwh),
        sell_eur_per_mwh=vec(cfg.sell_eur_per_mwh),
        use_eur_per_mwh=vec(cfg.use_eur_per_mwh),
    )


def stage_trajectory_plans(
    writer: DatasetWriter,
    runner: QstsRunner,
    opf: QstsOPF,
    r: int,
    outputs: list[QstsOutput],
    log: PathLog,
    plans_cfg: QstsPlans,
    i: int,
    k: int,
    *,
    planner: WindowPlanner | None = None,
) -> list[tuple[Path, Path]]:
    """Plan, verify, optionally replay, and stage all ``plans/*`` parts of trajectory ``r``."""
    storage = runner.storage
    assert storage is not None
    path = QstsPath(
        r=r,
        outputs=tuple(outputs),
        events=tuple(log.events),
        storage=tuple(log.storage),
        failure=log.failure,
        source_digest=log.digest.hexdigest(),
    )
    active_planner = WindowPlanner(runner, opf) if planner is None else planner
    tariff = tariff_of(plans_cfg.tariff, plans_cfg.horizon)
    n_bess = storage.limits.n_units
    charging = (
        None
        if plans_cfg.charging is None
        else [[bool(flag)] * n_bess for flag in plans_cfg.charging]
    )
    band_j = (
        None
        if plans_cfg.terminal_soc_band is None
        else (
            storage.limits.e_capacity_j * float(plans_cfg.terminal_soc_band[0]),
            storage.limits.e_capacity_j * float(plans_cfg.terminal_soc_band[1]),
        )
    )
    coupling = Coupling(
        storage=plans_cfg.storage_mode,
        terminal=plans_cfg.terminal_rule,
        tariff=True,
    )
    per_table: dict[str, list[pa.Table]] = {name: [] for name in schema.WINDOW_TABLES}
    for window_id, j0 in enumerate(plans_cfg.window_starts(runner.plan.steps)):
        periods = window_periods(runner, opf, path, j0, plans_cfg.horizon)
        if isinstance(periods, str):
            chunk = incomplete_window(
                runner,
                run_id=plans_cfg.run_id,
                window_id=window_id,
                r=r,
                j0=j0,
                h=plans_cfg.horizon,
                reason=periods,
                coupling=coupling,
            )
        else:
            planned = active_planner.plan(
                periods,
                tariff,
                terminal=plans_cfg.terminal_rule,
                charging=charging,
                terminal_band_j=band_j,
                terminal_value_eur_per_mwh=plans_cfg.terminal_value_eur_per_mwh,
            )
            replay = (
                replay_window(runner, planned)
                if plans_cfg.replay and planned.verdict.solved
                else None
            )
            chunk = window_tables(
                runner,
                opf,
                planned,
                run_id=plans_cfg.run_id,
                window_id=window_id,
                replay=replay,
            )
        for name, table in chunk.items():
            per_table[name].append(table)
    key = part_name(i, k, r, plans_cfg.run_id)
    staged: list[tuple[Path, Path]] = []
    for name, expected in schema.WINDOW_TABLES.items():
        combined = pa.concat_tables(per_table[name]) if per_table[name] else expected.empty_table()
        staged.append(writer.stage_part(name, key, combined, expected))
    return staged
