"""Planned windows in a dataset (``io/windows.py``): one part per trajectory and run whatever the
chunks or workers, overlapping windows kept apart by their id, every key unique, the masks of
verified plans and of executed commands; and the rows of a window planned and replayed on a QSTS
path (``solve/plan_tables.py``, needs the ``opf`` extra) read back as written."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.windows import (
    executed_mask,
    part_name,
    read_windows,
    verified_plan_mask,
    write_window_parts,
)

UNIT = 7  # element_idx of the storage unit


def tables(
    run_id: str, network_id: str, k: int, r: int,
    windows: tuple[tuple[int, int, int, bool], ...] = ((0, 0, 4, True), (1, 2, 2, False)),
    p_w: float = 1e3,
) -> dict[str, pa.Table]:  # fmt: skip
    """Synthetic rows of trajectory ``r`` of variant ``k``: windows ``(window_id, j0, h,
    verified)`` of one storage unit on 900 s periods, each executed by a replay whose decisions
    count from 0 (the replays of two windows are two live runs)."""
    key = {"run_id": run_id, "network_id": network_id, "variant_id": f"{network_id}/v{k:04d}",
           "trajectory_id": r}  # fmt: skip
    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in schema.WINDOW_TABLES}
    for w, j0, h, verified in windows:
        at = key | {"window_id": w}
        rows["plans/windows"].append(at | {
            "issue_time_s": 900 * j0, "start_s": 900 * j0, "start_step": j0, "horizon": h,
            "information": "perfect_foresight", "model_digest": "m", "initial_digest": f"i{j0}",
            "storage_mode": "prescribed", "terminal_rule": "cyclic", "complete": True,
            "solver_status": "Solve_Succeeded", "stage_verified": True,
            "joint_verified": verified, "plan_verified": verified,
            "failure_reason": None if verified else "energy at boundary 1",
        })  # fmt: skip
        for i in range(h):
            p = p_w * (1 if i % 2 else -1) * (w + 1)  # another dispatch at a shared target
            rows["plans/window_steps"].append(at | {
                "k": i, "target_time_s": 900 * (j0 + i + 1), "step_idx": j0 + i, "dt_s": 900.0,
                "state_id": "s", "source_p_w": 5e3 + p, "stage_verified": True,
            })  # fmt: skip
            rows["plans/window_actions"].append(at | {
                "k": i, "element_idx": UNIT, "der_type": "bess", "owner": "storage",
                "p_w": p, "q_var": 0.0, "p_min_w": -2e3, "p_max_w": 2e3, "q_max_var": 0.0,
                "s_rated_va": 2.2e3,
            })  # fmt: skip
            rows["plans/executions"].append(at | {
                "decision_id": i, "segment": 0, "element_idx": UNIT, "k": i,
                "start_s": 900 * (j0 + i), "end_s": 900 * (j0 + i + 1), "p_cmd_w": p,
                "q_cmd_var": 0.0, "p_applied_w": p, "q_applied_var": 0.0, "p_delivered_w": p,
                "q_delivered_var": 0.0, "e_before_j": 0.0, "e_after_j": 0.0,
                "outcome": "executed" if i else "overridden", "override": None if i else "rating",
            })  # fmt: skip
        for b in range(h + 1):
            rows["plans/window_energy"].append(at | {
                "boundary": b, "element_idx": UNIT, "time_s": 900 * (j0 + b), "e_planned_j": 1.0,
                "e_rebuilt_j": 1.0, "error_j": 0.0, "e_lo_j": 0.0, "e_hi_j": 2.0,
            })  # fmt: skip
    return {
        name: pa.Table.from_pylist(rows[name], schema=s) for name, s in schema.WINDOW_TABLES.items()
    }


def sorted_by_key(data: dict[str, pa.Table]) -> dict[str, pa.Table]:
    return {
        name: t.sort_by([(c, "ascending") for c in schema.WINDOW_KEYS[name]])
        for name, t in data.items()
    }


def concat(*parts: dict[str, pa.Table]) -> dict[str, pa.Table]:
    return sorted_by_key({n: pa.concat_tables(p[n] for p in parts) for n in schema.WINDOW_TABLES})


def same(a: dict[str, pa.Table], b: dict[str, pa.Table]) -> None:
    assert sorted(a) == sorted(b)
    for name in a:
        assert a[name].equals(b[name]), name


# --------------------------------------------------------------------------------- engine-free


def test_overlapping_windows_round_trip(tmp_path: Path) -> None:
    """Windows 0 (outputs 0-3) and 1 (outputs 2-3) both plan the targets of outputs 2 and 3, with
    other dispatches: read back as written, apart by their ``window_id``."""
    data = tables("run_a", "t/reg", 0, 0)
    paths = write_window_parts(tmp_path, 0, 0, 0, "run_a", data)
    assert paths == [f"{t}/part-00000-0000-r00000-run_a.parquet" for t in schema.WINDOW_TABLES]
    got = read_windows(tmp_path)
    same(got, sorted_by_key(data))
    steps = got["plans/window_steps"].to_pylist()
    for target in (3 * 900, 4 * 900):
        p = {s["window_id"]: s["source_p_w"] for s in steps if s["target_time_s"] == target}
        assert set(p) == {0, 1}
        assert p[0] != p[1]
    per_window = got["plans/window_actions"].group_by("window_id").aggregate([("k", "count")])
    assert dict(zip(*per_window.to_pydict().values(), strict=True)) == {0: 4, 1: 2}
    assert got["plans/window_energy"].num_rows == 5 + 3


def test_parts_do_not_depend_on_order_repetition_or_leftovers(tmp_path: Path) -> None:
    """Trajectories written in any order, by any process, again (a resume) or next to a killed
    writer's temporary file give the same rows; another run of the same windows keeps its own."""
    a, b = tmp_path / "a", tmp_path / "b"
    first, second = tables("run_a", "t/reg", 0, 0), tables("run_a", "t/reg", 0, 1)
    other_run = tables("run_b", "t/reg", 0, 0, p_w=2e3)
    write_window_parts(a, 0, 0, 0, "run_a", first)
    write_window_parts(a, 0, 0, 1, "run_a", second)
    write_window_parts(a, 0, 0, 0, "run_b", other_run)
    for r, data in ((1, second), (0, first), (1, second)):
        write_window_parts(b, 0, 0, r, "run_a", data)
    write_window_parts(b, 0, 0, 0, "run_b", other_run)
    leftover = b / "plans/windows" / f".part-{part_name(0, 0, 0, 'run_a')}.parquet.123.tmp"
    leftover.write_bytes(b"killed")
    expected = concat(first, second, other_run)
    same(read_windows(a), expected)
    same(read_windows(b), expected)
    assert {p.name for p in (a / "plans/windows").iterdir()} == {
        f"part-{part_name(0, 0, r, run)}.parquet" for r, run in ((0, "run_a"), (1, "run_a"),
                                                                  (0, "run_b"))
    }  # fmt: skip


def test_a_dataset_without_plans_reads_empty_tables(tmp_path: Path) -> None:
    got = read_windows(tmp_path)
    assert {n: t.num_rows for n, t in got.items()} == dict.fromkeys(schema.WINDOW_TABLES, 0)
    assert all(got[n].schema.equals(s) for n, s in schema.WINDOW_TABLES.items())


def test_masks_keep_verified_plans_and_executed_commands_apart(tmp_path: Path) -> None:
    write_window_parts(tmp_path, 0, 0, 0, "run_a", tables("run_a", "t/reg", 0, 0))
    got = read_windows(tmp_path)
    actions = got["plans/window_actions"]
    mask = verified_plan_mask(got["plans/windows"], actions)
    assert mask.dtype == np.bool_
    assert mask.tolist() == [w == 0 for w in actions["window_id"].to_pylist()]
    executions = got["plans/executions"]
    assert executed_mask(executions).tolist() == [k > 0 for k in executions["k"].to_pylist()]
    incomplete = got["plans/windows"].set_column(
        got["plans/windows"].schema.get_field_index("complete"),
        schema.WINDOW_TABLES["plans/windows"].field("complete"),
        pa.array([False, False]),
    )
    assert not verified_plan_mask(incomplete, actions).any()  # verified but incomplete: never


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("unknown", "not a plans table"),
        ("schema", "plans/windows"),
        ("run", "rows of runs"),
        ("trajectory", "trajectories"),
        ("repeated", "repeat a key"),
        ("run_id", "letters, digits and underscores"),
    ],
)
def test_parts_of_another_shape_are_refused(tmp_path: Path, case: str, message: str) -> None:
    data, run_id = tables("run_a", "t/reg", 0, 0), "run_a"
    steps = data["plans/window_steps"]
    if case == "unknown":
        data["plans/forecasts"] = steps
    elif case == "schema":
        data["plans/windows"] = data["plans/windows"].drop_columns(["horizon"])
    elif case == "run":
        data = tables("run_b", "t/reg", 0, 0)
    elif case == "trajectory":
        data = tables("run_a", "t/reg", 0, 3)
    elif case == "repeated":
        data["plans/window_steps"] = pa.concat_tables([steps, steps.slice(0, 1)])
    else:
        run_id = "run-a"
    with pytest.raises(ValueError, match=message):
        write_window_parts(tmp_path, 0, 0, 0, run_id, data)
    assert not (tmp_path / "plans").exists()  # nothing written


def test_a_key_held_by_two_parts_is_refused(tmp_path: Path) -> None:
    write_window_parts(tmp_path, 0, 0, 0, "run_a", tables("run_a", "t/reg", 0, 0))
    part = tmp_path / "plans/windows" / f"part-{part_name(0, 0, 0, 'run_a')}.parquet"
    (part.parent / f"part-{part_name(0, 1, 0, 'run_a')}.parquet").write_bytes(part.read_bytes())
    with pytest.raises(ValueError, match="repeated key"):
        read_windows(tmp_path)


# ----------------------------------------------------------------------------- a QSTS window


def test_the_rows_of_a_window_planned_on_a_qsts_path(tmp_path: Path) -> None:
    """Window 0 (outputs 0-3, replayed), window 1 (outputs 2-3, charging at 20 then discharging
    at 120 EUR/MWh) and window 2 (outputs 2-5, past the path's end): their rows read back as
    written; the planned dispatch, the rebuilt energies and the replay's deliveries are the
    windows'."""
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.opf.temporal import Coupling, Tariff
    from gridfm_datakit_distr.solve.plan_tables import incomplete_window, window_tables
    from gridfm_datakit_distr.solve.qsts_plan import WindowPlanner, replay_window, window_periods
    from tests.test_qsts_plan import MODES, TARIFF, setup

    runner, opf = setup(tmp_path)
    path = runner.run_path(0)
    planner = WindowPlanner(runner, opf)
    whole = window_periods(runner, opf, path, 0, 4)
    late = window_periods(runner, opf, path, 2, 2)
    assert not isinstance(whole, str)
    assert not isinstance(late, str)
    w0 = planner.plan(whole, TARIFF, charging=MODES)
    w1 = planner.plan(late, Tariff(buy_eur_per_mwh=[20.0, 120.0], sell_eur_per_mwh=0.0),
                      charging=[[True], [False]])  # fmt: skip
    assert w0.verdict.plan_verified
    assert w1.verdict.plan_verified
    replay = replay_window(runner, w0)
    reason = window_periods(runner, opf, path, 2, 4)
    assert isinstance(reason, str)
    parts = [
        window_tables(runner, opf, w0, run_id="r1", window_id=0, replay=replay),
        window_tables(runner, opf, w1, run_id="r1", window_id=1),
        incomplete_window(runner, run_id="r1", window_id=2, r=0, j0=2, h=4, reason=reason,
                          coupling=Coupling()),
    ]  # fmt: skip
    data = {n: pa.concat_tables([p.get(n, s.empty_table()) for p in parts])
            for n, s in schema.WINDOW_TABLES.items()}  # fmt: skip
    write_window_parts(tmp_path / "ds", 0, 0, 0, "r1", data)
    got = read_windows(tmp_path / "ds")
    same(got, sorted_by_key(data))

    windows = got["plans/windows"].to_pylist()
    assert [(w["complete"], w["plan_verified"], w["replay_status"]) for w in windows] == [
        (True, True, "ok"),
        (True, True, None),
        (False, False, None),
    ]
    assert windows[2]["failure_reason"] == reason
    assert windows[2]["solver_status"] is None
    assert [w["start_step"] for w in windows] == [0, 2, 2]
    steps = got["plans/window_steps"]
    assert steps["step_idx"].to_pylist() == [0, 1, 2, 3, 2, 3]
    actions = [a for a in got["plans/window_actions"].to_pylist() if a["der_type"] == "bess"]
    assert [a["mode"] for a in actions] == ["charge", "charge", "discharge", "discharge",
                                            "charge", "discharge"]  # fmt: skip
    planned = np.r_[w0.plan.bess_p_w[:, 0], w1.plan.bess_p_w[:, 0]]
    assert [a["p_w"] for a in actions] == pytest.approx(planned, abs=1e-9)
    assert all(a["owner"] == "storage" for a in actions)
    energy = got["plans/window_energy"]
    assert energy.num_rows == 5 + 3
    assert np.abs(energy["error_j"].to_numpy()).max() <= 1e-6 * 10 * 3.6e6
    executions = got["plans/executions"]
    assert executions.num_rows == 12
    assert executed_mask(executions).all()
    assert set(executions["window_id"].to_pylist()) == {0}
    assert verified_plan_mask(got["plans/windows"], steps).all()
