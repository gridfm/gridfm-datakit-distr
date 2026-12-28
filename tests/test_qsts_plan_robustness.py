"""Regressions of planned windows on QSTS paths (needs the ``opf`` extra): what must never cost a
trajectory its baseline, and what bounds a window's replay.

- A tariff the coupled solver refuses is refused by the config, before anything runs.
- A variant without storage units publishes its baseline with an incomplete window.
- A path without a warm-up replays its window from the declared initial energy.
- A unit its warm-up emptied is planned from empty, the ledger's round-off aside.
- A replay stops at its window's last output: a live failure after it changes nothing.
- The storage ledger is indexed once per path.
- The outputs kept for planning carry no node voltages and plan alike.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.engine.context import SolveStatus
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.io.windows import read_windows
from gridfm_datakit_distr.io.writer import DatasetWriter
from gridfm_datakit_distr.opf.temporal import Tariff, TemporalInputs, resolve
from gridfm_datakit_distr.scenarios.storage import StorageLimits
from gridfm_datakit_distr.solve import qsts_plan, qsts_plan_run
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.solve.qsts_plan import (
    WindowPlanner,
    energy_index,
    ledger_energy,
    replay_window,
    window_periods,
)
from gridfm_datakit_distr.solve.qsts_units import planning_view
from tests.test_qsts_dataset import TIMINGS, parquet_files
from tests.test_qsts_feedback import fail_at
from tests.test_qsts_plan import setup
from tests.test_qsts_plans_generate import DEFAULT_PLANS, catalog, plan_config

TWO = {"horizon": 2, "charging": [True, False], "tariff": {"buy_eur_per_mwh": [20.0, 120.0]}}
"""A two-period window: charge at 20, discharge at 120 EUR/MWh, no export remuneration."""


def generated(root: Path, *raws: dict[str, Any]) -> list[Path]:
    """Each config generated into ``root/<i>`` on one catalog, every unit done."""
    cat, outs = catalog(root), []
    for i, raw in enumerate(raws):
        out = root / str(i)
        m = generate(GenerationConfig.model_validate(raw), out, catalog=cat, root=root)
        assert all(u.status == "done" for u in m.units.values()), [
            u.message for u in m.units.values()
        ]
        outs.append(out)
    return outs


def assert_same_baseline(base: Path, planned: Path) -> None:
    """``planned`` holds ``base``'s files, timings aside, plus its ``plans/*``."""
    a = parquet_files(base)
    b = {k: v for k, v in parquet_files(planned).items() if not k.startswith("plans/")}
    assert sorted(a) == sorted(b)
    for rel, path in a.items():
        ta, tb = pq.read_table(path), pq.read_table(b[rel])
        drop = [c for c in ta.column_names if c in TIMINGS]
        assert ta.drop_columns(drop).equals(tb.drop_columns(drop)), rel


def with_and_without_plans(**edit: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """One trajectory's config without and with :data:`DEFAULT_PLANS`, ``edit`` applied to
    ``scenarios.storage``, ``storage`` and ``scenarios.trajectories`` alike."""
    raws = []
    for plans in (None, DEFAULT_PLANS):
        raw = plan_config(start_indices=[40], plans=plans)
        raw["scenarios"]["storage"].update(edit.get("scenario_storage", {}))
        raw["storage"].update(edit.get("storage", {}))
        raw["scenarios"]["trajectories"].update(edit.get("trajectories", {}))
        raws.append(raw)
    return raws[0], raws[1]


# ----------------------------------------------------------------------------- tariffs


@pytest.mark.parametrize(
    ("buy", "sell"),
    [
        ([0.0, 20.0, 120.0, 120.0], 0.0),  # export at import in period 0 only: a mix
        ([20.0, 20.0, 120.0, 120.0], [20.0, 0.0, 0.0, 0.0]),  # a mix
        (20.0, -1.0),  # a negative export price
        (20.0, 30.0),  # an inversion
        ([20.0, 20.0, 120.0, 120.0], 0.0),  # below import in every period
        ([20.0, 20.0, 120.0, 120.0], [20.0, 20.0, 120.0, 120.0]),  # equal in every period
        (0.0, 0.0),
    ],
)
def test_the_config_refuses_exactly_the_tariffs_the_solver_refuses(
    buy: float | list[float], sell: float | list[float]
) -> None:
    raw = plan_config(
        plans={**DEFAULT_PLANS, "tariff": {"buy_eur_per_mwh": buy, "sell_eur_per_mwh": sell}}
    )
    inputs = TemporalInputs(
        dt_s=[900.0] * 4, tariff=Tariff(buy_eur_per_mwh=buy, sell_eur_per_mwh=sell)
    )
    try:
        resolve(inputs, np.full(4, 0.25), 0, 0)
    except ValueError:
        with pytest.raises(ValueError, match="sell_eur_per_mwh"):
            GenerationConfig.model_validate(raw)
    else:
        GenerationConfig.model_validate(raw)


# ----------------------------------------------------------------------------- generate


@pytest.mark.parametrize("prefix", ["scenarios/", "plans/"])
def test_interrupt_during_staging_cleans_up_earlier_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    """Interrupt the second write in a batch, before finalisation can clean up."""
    stage = DatasetWriter.stage_part
    written = 0

    def interrupt(writer: DatasetWriter, table: str, *args: Any) -> tuple[Path, Path]:
        nonlocal written
        if table.startswith(prefix):
            if written:
                raise KeyboardInterrupt
            written += 1
        return stage(writer, table, *args)

    monkeypatch.setattr(DatasetWriter, "stage_part", interrupt)
    cfg = GenerationConfig.model_validate(plan_config(start_indices=[40], plans=DEFAULT_PLANS))
    out = tmp_path / "out"
    with pytest.raises(KeyboardInterrupt):
        generate(cfg, out, catalog=catalog(tmp_path), root=tmp_path)
    assert not list(out.rglob("*.staged"))
    assert not list(out.rglob("part-*.parquet"))


def test_a_variant_without_storage_units_publishes_its_baseline_and_an_incomplete_window(
    tmp_path: Path,
) -> None:
    base, planned = generated(tmp_path, *with_and_without_plans(storage={"share": 0.1}))
    assert pq.read_table(planned / "trajectories/storage").num_rows == 0  # seed 3 drew no unit
    assert_same_baseline(base, planned)
    assert DatasetReader(planned).meta.num_rows == 4
    tables = read_windows(planned)
    rows = tables["plans/windows"].to_pylist()
    assert [(w["complete"], w["plan_verified"], w["failure_reason"]) for w in rows] == [
        (False, False, "no storage units to plan")
    ]
    assert all(t.num_rows == 0 for name, t in tables.items() if name != "plans/windows")


def test_a_path_without_warm_up_replays_its_window_from_the_declared_energy(
    tmp_path: Path,
) -> None:
    _, raw = with_and_without_plans(trajectories={"warmup_steps": 0})
    (out,) = generated(tmp_path, raw)
    tables = read_windows(out)
    rows = tables["plans/windows"].to_pylist()
    assert [(w["plan_verified"], w["replay_status"]) for w in rows] == [(True, "ok")]
    starts = tables["plans/executions"]["start_s"].to_numpy()
    assert starts.min() == 0  # the first period is commanded from the path's start


def test_a_unit_emptied_by_its_warm_up_is_planned_from_empty_and_keeps_its_baseline(
    tmp_path: Path,
) -> None:
    edit = {"policy": "scripted", "schedule": [1.0] * 6, "initial_soc": 0.05}
    base, planned = generated(tmp_path, *with_and_without_plans(scenario_storage=edit))
    assert_same_baseline(base, planned)
    ledger = pq.read_table(planned / "trajectories/storage").to_pylist()
    (e0,) = [row["e_before_j"] for row in ledger if row["step_idx"] == 0]
    assert -1e-8 < e0 < 0.0  # the premise: round-off below empty, recorded as it is
    tables = read_windows(planned)
    (w,) = tables["plans/windows"].to_pylist()
    assert w["complete"], w["failure_reason"]
    energy = tables["plans/window_energy"].to_pylist()
    assert [row["e_planned_j"] for row in energy if row["boundary"] == 0] == [0.0]


def test_the_storage_ledger_is_indexed_once_per_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def once(path: Any) -> Any:
        calls.append(path.r)
        return energy_index(path)

    def never(path: Any) -> Any:
        raise AssertionError("window_periods rebuilt the ledger index")

    monkeypatch.setattr(qsts_plan_run, "energy_index", once)
    monkeypatch.setattr(qsts_plan, "energy_index", never)
    raw = plan_config(start_indices=[40, 44], plans={**DEFAULT_PLANS, **TWO, "stride": 1})
    (out,) = generated(tmp_path, raw)
    assert sorted(calls) == [0, 1]
    rows = read_windows(out)["plans/windows"].to_pylist()
    assert [(w["trajectory_id"], w["start_step"]) for w in rows] == [
        (r, j0) for r in (0, 1) for j0 in (0, 1, 2)
    ]
    assert all(w["plan_verified"] for w in rows)


# ----------------------------------------------------------------------------- in memory


def test_ledger_round_off_moves_onto_the_usable_range_and_nothing_else() -> None:
    cap = np.full(2, 3.6e7)
    limits = StorageLimits(
        e_capacity_j=cap, e_min_j=np.array([0.0, 3.6e6]), e_max_j=np.array([3.6e7, 3.24e7]),
        p_ch_max_w=np.full(2, 2e3), p_dis_max_w=np.full(2, 2e3), eta_c=np.full(2, 0.9),
        eta_d=np.full(2, 0.9), s_rated_va=np.full(2, 2.2e3), q_max_var=np.zeros(2),
    )  # fmt: skip
    rounded = np.array([-5.82e-11, 3.24e7 + 1e-7])  # within 8 eps per tick of 6 ticks
    assert ledger_energy(limits, rounded, 6).tolist() == [0.0, 3.24e7]
    assert rounded.tolist() == [-5.82e-11, 3.24e7 + 1e-7]  # the ledger untouched
    beyond = np.array([-1e-3, 3.6e6 - 1.0])
    assert ledger_energy(limits, beyond, 6).tolist() == beyond.tolist()
    inside = np.array([1.0, 2e7])
    assert ledger_energy(limits, inside, 6).tolist() == inside.tolist()


def test_a_replay_runs_its_window_and_stops_at_its_last_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Outputs 0 and 1 (ends 1800 and 2700 s after a 900 s warm-up, 300 s ticks): the replay
    solves no tick past 2700 s, a failure at 3000 s leaves it as it was, one at 2700 s fails it."""
    runner, opf = setup(tmp_path)
    periods = window_periods(runner, opf, runner.run_path(0), 0, 2)
    assert not isinstance(periods, str), periods
    assert periods.target_s.tolist() == [1800, 2700]
    w = WindowPlanner(runner, opf).plan(
        periods, Tariff(buy_eur_per_mwh=[20.0, 120.0], sell_eur_per_mwh=0.0),
        charging=[[True], [False]],
    )  # fmt: skip
    solved: list[int] = []
    real = runner._solve_tick

    def recorded() -> SolveStatus:
        hour, second = runner.live.ctx.clock()
        solved.append(3600 * hour + second)
        return real()

    monkeypatch.setattr(runner, "_solve_tick", recorded)
    clean = replay_window(runner, w)
    assert clean.status == "ok", clean.reason
    assert max(solved) == 2700
    fail_at(monkeypatch, runner, 3000)
    after = replay_window(runner, w)
    assert after.status == "ok", after.reason

    def trace(x: Any) -> list[tuple[float, ...]]:
        return [(e.start_s, e.p_delivered_w, e.e_after_j) for e in x.executions]

    assert trace(after) == trace(clean)
    assert len(clean.executions) == 2 * 3
    fail_at(monkeypatch, runner, 2700)
    at_end = replay_window(runner, w)
    assert at_end.status == "failed"
    assert "2700" in (at_end.reason or "")


def test_late_window_replays_the_prefix_and_reports_its_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, opf = setup(tmp_path)
    periods = window_periods(runner, opf, runner.run_path(0), 1, 2)
    assert not isinstance(periods, str), periods
    window = WindowPlanner(runner, opf).plan(
        periods, Tariff(buy_eur_per_mwh=[20.0, 120.0], sell_eur_per_mwh=0.0),
        charging=[[True], [False]],
    )  # fmt: skip
    fail_at(monkeypatch, runner, 1200)  # first tick after warm-up, before this window
    replay = replay_window(runner, window)
    assert replay.status == "failed"
    assert "1200" in (replay.reason or "")


def test_the_outputs_kept_for_planning_drop_the_voltages_and_plan_alike(tmp_path: Path) -> None:
    runner, opf = setup(tmp_path)
    path = runner.run_path(0)
    lean = replace(path, outputs=tuple(planning_view(o) for o in path.outputs))
    assert all(o.live_v is not None and o.outcome.pf.v is not None for o in path.outputs)
    assert all(o.live_v is None and o.outcome.pf.v is None for o in lean.outputs)
    full_periods = window_periods(runner, opf, path, 0, 4)
    lean_periods = window_periods(runner, opf, lean, 0, 4, energy_index(path))
    assert not isinstance(full_periods, str)
    assert not isinstance(lean_periods, str)
    tariff = Tariff(buy_eur_per_mwh=[20.0, 20.0, 120.0, 120.0], sell_eur_per_mwh=0.0)
    modes = [[True], [True], [False], [False]]
    planner = WindowPlanner(runner, opf)
    full = planner.plan(full_periods, tariff, charging=modes)
    lean_plan = planner.plan(lean_periods, tariff, charging=modes)
    assert full.verdict.plan_verified
    assert lean_plan.verdict.plan_verified
    np.testing.assert_array_equal(lean_plan.plan.bess_p_w, full.plan.bess_p_w)
    np.testing.assert_array_equal(lean_plan.plan.e_j, full.plan.e_j)
