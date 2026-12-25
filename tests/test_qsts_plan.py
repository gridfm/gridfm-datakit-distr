"""A window planned on a QSTS path, verified outside its solver and replayed live (needs the
``opf`` extra).

The storage lateral of ``test_qsts_feedback`` (one 100 kW customer with 5 kWp of PV and a 2 kW,
2.2 kVA, 10 kWh unit, efficiencies 0.9, 5 kWh at the start of the warm-up, idle baseline) on
900 s rows and 300 s ticks: one warm-up row, then four outputs. The window is the four outputs at
20, 20, 120 and 120 EUR/MWh without export remuneration, charging then discharging, cyclic: the
unit charges 2 kW for half an hour and gives back what it stored. The plan verifies in OpenDSS
and in its joint checks; replayed live from the same warm-up, every planned command is delivered,
the live energy follows the plan's and no observed limit breaks. A plan that the units' limits
cannot deliver keeps its frozen verdict and records an overridden replay.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.opf.temporal import Tariff
from gridfm_datakit_distr.scenarios.storage import J_PER_KWH
from gridfm_datakit_distr.solve.qsts import QstsRunner
from gridfm_datakit_distr.solve.qsts_opf import QstsOPF
from gridfm_datakit_distr.solve.qsts_plan import (
    PlannedWindow,
    WindowPlanner,
    replay_window,
    window_periods,
)
from tests.test_qsts_feedback import ROWS, UNIT
from tests.test_qsts_inverter import NOON, PLAIN
from tests.test_qsts_runner import build
from tests.test_qsts_storage import ENERGY, config

TARIFF = Tariff(buy_eur_per_mwh=[20.0, 20.0, 120.0, 120.0], sell_eur_per_mwh=0.0)
MODES = [[True], [True], [False], [False]]
CAPACITY_J = 10 * J_PER_KWH


def setup(tmp: Path) -> tuple[QstsRunner, QstsOPF]:
    cfg = config(300, energy=ENERGY, steps=4, warmup=1, extra={"opf": {}})
    runner, _, _ = build(tmp, PLAIN, cfg, ROWS, start_time_s=NOON)
    return runner, QstsOPF(runner, runner.config)


def planned(runner: QstsRunner, opf: QstsOPF) -> PlannedWindow:
    path = runner.run_path(0)
    periods = window_periods(runner, opf, path, 0, 4)
    assert not isinstance(periods, str), periods
    return WindowPlanner(runner, opf).plan(periods, TARIFF, charging=MODES)


def test_a_window_on_a_qsts_path_is_planned_verified_and_replayed(tmp_path: Path) -> None:
    runner, opf = setup(tmp_path)
    w = planned(runner, opf)
    v = w.verdict
    assert v.plan_verified, (v.solver_status, v.stage_reason, v.joint and v.joint.reason)
    assert v.max_dv_pu <= 1e-6
    p = w.plan.bess_p_w[:, 0]
    assert w.plan.e_j[0, 0] == pytest.approx(0.5 * CAPACITY_J)  # the warm-up's end
    assert p[:2] == pytest.approx([-2e3, -2e3], abs=0.1)  # cheap: charge at the rating
    assert np.all(p[2:] > 0)  # dear: give back what was stored
    assert w.plan.e_j[-1, 0] == pytest.approx(w.plan.e_j[0, 0], abs=1e-6 * CAPACITY_J)
    assert np.all(w.plan.bess_q_var == 0.0)  # the live path dispatches active power only
    replay = replay_window(runner, w)
    assert replay.status == "ok", replay.reason
    assert replay.changed_periods == ()
    assert replay.n_overridden == 0
    assert replay.n_violations == 0
    assert replay.max_dispatch_gap_va <= 1e-6 * 2.2e3
    assert replay.unserved_j <= 1e-6 * CAPACITY_J
    assert replay.max_energy_gap_j <= 1e-6 * CAPACITY_J
    assert len(replay.executions) == 4 * 3  # four periods of three ticks, one unit
    assert {e.unit for e in replay.executions} == {UNIT}
    assert {e.decision for e in replay.executions} == {0, 1, 2, 3}
    # the frozen verdict is untouched by the replay
    assert w.verdict is v


def test_an_undeliverable_plan_keeps_its_verdict_and_records_an_overridden_replay(
    tmp_path: Path,
) -> None:
    """A plan asking the unit for 3 kW in the second period, beyond its 2 kW rating: the live
    unit delivers 2 kW (clipped by its local limits), the replay is ``overridden`` with the
    undelivered energy, and the frozen verdict is the plan's own."""
    runner, opf = setup(tmp_path)
    w = planned(runner, opf)
    p = w.plan.bess_p_w.copy()
    p[1, 0] = -3e3
    greedy = replace(w, plan=replace(w.plan, bess_p_w=p))
    replay = replay_window(runner, greedy)
    assert replay.status == "overridden", replay.reason
    assert replay.n_overridden == 3  # the three ticks of the period
    assert replay.unserved_j == pytest.approx(1e3 * 900.0, rel=1e-9)
    assert replay.max_dispatch_gap_va == pytest.approx(1e3, rel=1e-9)
    assert greedy.verdict.plan_verified  # the verdict of the solved plan, kept apart


def test_an_incomplete_window_has_no_plan(tmp_path: Path) -> None:
    runner, opf = setup(tmp_path)
    path = runner.run_path(0)
    assert window_periods(runner, opf, path, 2, 4) == "outputs 2..5 outside the path's 4"
    failed = replace(path, outputs=(path.outputs[0], replace(path.outputs[1], state=None),
                                    *path.outputs[2:]))  # fmt: skip
    reason = window_periods(runner, opf, failed, 0, 4)
    assert isinstance(reason, str)
    assert reason.startswith("output 1: no PF label")
