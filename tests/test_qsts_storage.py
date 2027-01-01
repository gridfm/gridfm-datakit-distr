"""Storage units on the QSTS runner: feasible baseline, energy ledger and isolation.

The 8-ohm lateral of ``test_qsts_inverter`` with one customer (100 kW) carrying a 5 kWp PV unit and
a 2 kW, 2.2 kVA, 10 kWh storage unit (efficiencies 0.9, 5 kWh at the start of the warm-up). 900 s
rows: an idle warm-up row, then 2 kW charging and 1.8 kW discharging, solved on 900, 300, 100 and
60 s ticks: the energy goes 5 -> 5.45 -> 4.95 kWh (49.5 %) on each.
"""

from __future__ import annotations

import copy
import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridfm_datakit_distr.engine.context import DssError
from gridfm_datakit_distr.opf.support import TOLERANCE_PU
from gridfm_datakit_distr.scenarios.storage import (
    J_PER_KWH,
    float32_tolerance_j,
    float64_tolerance_j,
    q_limit_var,
    terminal_energies,
    verify_energy_ledger,
)
from gridfm_datakit_distr.solve import qsts_storage
from gridfm_datakit_distr.solve.qsts import QstsPath, QstsRunner
from tests.test_qsts_inverter import NOON, PLAIN, VOLT_VAR
from tests.test_qsts_runner import build, qsts_config

KWH = J_PER_KWH
STORAGE = {"share": 1.0, "kw": 2.0, "inverter_kva_per_kw": 1.1}
ENERGY = {"energy_kwh_per_kw": 5.0, "eta_charge": 0.9, "eta_discharge": 0.9, "initial_soc": 0.5}
HAND = [0.0, -1.0, 0.9]  # idle warm-up row, 2 kW charge, 1.8 kW discharge (fractions of 2 kW)


def config(
    step_s: int = 300,
    *,
    energy: dict[str, Any] | None = None,
    pv: dict[str, Any] | None = None,
    steps: int = 2,
    warmup: int = 1,
    starts: tuple[int, ...] = (0,),
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    spec = {**ENERGY, "policy": "scripted", "schedule": HAND} if energy is None else energy
    unit = {"penetration": 1.0, "kwp": 5.0, "latitude": 40.0, **(pv or {})}
    return qsts_config(
        step_s, steps=steps, warmup=warmup, starts=starts, input_step_s=900,
        extra={"pv": unit, "storage": dict(STORAGE), **(extra or {})},
        extra_scenarios={"solar_day_of_year": 172, "storage": copy.deepcopy(spec)},
    )  # fmt: skip


def runner_of(tmp: Path, cfg: dict[str, Any], rows: list[float] | None = None) -> QstsRunner:
    runner, _, _ = build(tmp, PLAIN, cfg, rows or [100.0] * 8, start_time_s=NOON)
    assert runner.storage is not None
    return runner


def energies(path: QstsPath) -> list[tuple[int | None, float, float]]:
    """(step, before, after) in kWh of the path's storage records."""
    return [(r["step_idx"], r["e_before_j"] / KWH, r["e_after_j"] / KWH) for r in path.storage]


# ------------------------------------------------------- the hand calculation on the live path


@pytest.mark.parametrize("step_s", [900, 300, 100, 60])
def test_hand_calculation_on_the_live_path(tmp_path: Path, step_s: int) -> None:
    """5 -> 5.45 -> 4.95 kWh whatever the tick, the idle warm-up moving nothing; the delivered
    power is the frame's storage set-point (``scenarios/der``) and every label is verified."""
    runner = runner_of(tmp_path, config(step_s))
    path = runner.run_path(0)
    assert path.failure is None
    got = energies(path)
    assert [s for s, _, _ in got] == [None, 0, 1]
    assert got[0][1:] == (5.0, 5.0)  # the warm-up, bitwise
    assert [b for _, b, _ in got[1:]] == pytest.approx([5.0, 5.45], rel=1e-12, abs=0)
    assert [a for _, _, a in got[1:]] == pytest.approx([5.45, 4.95], rel=1e-12, abs=0)
    assert path.storage[-1]["soc"] == pytest.approx(0.495, rel=1e-12)
    assert [r["p_w"] for r in path.storage] == [0.0, -2e3, 1.8e3]
    assert {r["limit_reason"] for r in path.storage} == {None}
    assert {r["q_var"] for r in path.storage} == {0.0}
    # charged and discharged terminal energies of each interval
    assert [(r["e_charge_j"], r["e_discharge_j"]) for r in path.storage] == [
        (0.0, 0.0), pytest.approx((1.8e6, 0.0)), pytest.approx((0.0, 1.62e6))
    ]  # fmt: skip
    for o, p in zip(path.outputs, (-2e3, 1.8e3), strict=True):
        assert o.outcome.pf_status == "converged"
        assert o.outcome.bess_p_w is not None
        assert o.outcome.bess_p_w.tolist() == [p]
        assert o.frozen_gap_pu is not None
        assert o.frozen_gap_pu <= TOLERANCE_PU
    # the live generator holds the delivered power
    runner.live.ctx.api.Generators.Name("bess_ld")
    assert runner.live.ctx.api.Generators.kW() == pytest.approx(1.8)


def test_the_ledger_rebuilds_the_live_records(tmp_path: Path) -> None:
    """The independent ledger rebuilds every record's energy from its terminal energies (float64)
    and from the float32-rounded observed powers (``scenarios/der.p_w``, constant over each row)."""
    path = runner_of(tmp_path, config(100)).run_path(0)
    rows = path.storage
    e0 = rows[0]["e_before_j"]
    ch = [r["e_charge_j"] for r in rows]
    dis = [r["e_discharge_j"] for r in rows]
    after = [r["e_after_j"] for r in rows]
    tol = float64_tolerance_j(27, 10 * KWH, 0.9, 0.9)
    check = verify_energy_ledger(e0, ch, dis, after, eta_c=0.9, eta_d=0.9, tol_j=tol)
    assert check.ok
    assert check.max_error_j <= tol
    # each interval continues the previous one exactly
    assert all(a["e_after_j"] == b["e_before_j"] for a, b in itertools.pairwise(rows))
    p = np.array([float(np.float32(r["p_w"])) for r in rows])
    dt = np.full(p.size, 900.0)
    ch32, dis32 = terminal_energies(p, dt)
    tol32 = tol + float32_tolerance_j(p, dt, 0.9)
    assert verify_energy_ledger(e0, ch32, dis32, after, eta_c=0.9, eta_d=0.9, tol_j=tol32).ok


def test_energy_advances_once_per_accepted_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With volt-var settling every tick on extra controls-off solves, the energy is committed
    exactly once per tick, and the records still match the hand calculation."""
    commits: list[float] = []
    real = qsts_storage.StorageLoop.commit

    def commit(self: qsts_storage.StorageLoop) -> None:
        commits.append(float(self.e[0]))
        real(self)

    monkeypatch.setattr(qsts_storage.StorageLoop, "commit", commit)
    runner = runner_of(tmp_path, config(300, pv={"reactive": VOLT_VAR}))
    assert runner.inverter is not None
    path = runner.run_path(0)
    assert path.failure is None
    assert runner.inverter.inner_solves > len(commits)
    assert len(commits) == 9 == path.live_solves  # 3 rows of 3 ticks
    assert [a for _, _, a in energies(path)] == pytest.approx([5.0, 5.45, 4.95], rel=1e-12)


def test_a_failed_solve_never_advances_the_energy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A solve that fails (after its retry) at the second tick of the discharge row ends the path:
    the energy stays at the last accepted tick and the failed output has no record."""
    runner = runner_of(tmp_path, config(300))
    real = runner._solve_tick

    def solve() -> Any:
        if runner.live.ctx.clock() == (0, 2 * 900 + 600):
            raise DssError("Solve", "forced")
        return real()

    monkeypatch.setattr(runner, "_solve_tick", solve)
    path = runner.run_path(0)
    assert path.failure is not None
    assert "2400 s" in path.failure
    assert [s for s, _, _ in energies(path)] == [None, 0]
    assert runner.storage is not None
    # one accepted discharge tick: 5.45 kWh - 300 s * 1.8 kW / 0.9
    assert float(runner.storage.e[0]) == pytest.approx(5.45 * KWH - 300 * 1.8e3 / 0.9, rel=1e-12)
    assert path.outputs[1].transition == "diverged"
    assert path.outputs[1].outcome.bess_p_w is not None  # its observed row was drawn


def test_paths_restart_from_their_initial_energy(tmp_path: Path) -> None:
    """Each path starts its warm-up at its own initial energy; rerunning a path reproduces it."""
    energy = {**ENERGY, "initial_soc": [0.5, 0.2], "policy": "scripted", "schedule": HAND}
    runner = runner_of(tmp_path, config(300, energy=energy, starts=(0, 3)))
    first, second, again = runner.run_path(0), runner.run_path(1), runner.run_path(0)
    assert energies(first)[0][1] == 5.0
    assert energies(second)[0][1] == 2.0
    assert energies(second)[-1][2] == pytest.approx(2.0 + 0.45 - 0.5, rel=1e-12)
    assert first.storage == again.storage


# ------------------------------------------------------------------ policies and clipping


def test_idle_holds_the_energy(tmp_path: Path) -> None:
    path = runner_of(tmp_path, config(300, energy=ENERGY)).run_path(0)
    assert {(b, a) for _, b, a in energies(path)} == {(5.0, 5.0)}
    assert {r["p_w"] for r in path.storage} == {0.0}


def test_a_saturating_script_is_clipped_and_recorded(tmp_path: Path) -> None:
    """Charging at 2 kW from 9.8 kWh fills the unit (10 kWh) at the warm-up's second tick: the
    delivered power drops, the energy lands on its bound and the limit is recorded."""
    energy = {**ENERGY, "initial_soc": 0.98, "policy": "scripted", "schedule": [-1.0, -1.0, 1.0]}
    path = runner_of(tmp_path, config(300, energy=energy)).run_path(0)
    warm, charge, discharge = path.storage
    assert warm["e_after_j"] == pytest.approx(10 * KWH, rel=1e-15)
    assert warm["limit_reason"] == "energy_max"
    assert warm["n_limited_ticks"] == 2
    assert charge["p_req_w"] == -2e3
    assert charge["p_w"] == pytest.approx(0.0, abs=1e-9)
    assert charge["n_limited_ticks"] == 3
    assert charge["p_ch_limit_w"] == pytest.approx(0, abs=1e-9)
    assert discharge["limit_reason"] is None
    assert path.outputs[0].outcome.bess_p_w is not None
    assert abs(float(path.outputs[0].outcome.bess_p_w[0])) <= 1e-9


def test_strict_refuses_an_infeasible_script_before_running(tmp_path: Path) -> None:
    energy = {**ENERGY, "initial_soc": 0.98, "policy": "scripted", "schedule": [-1.0, -1.0, 1.0],
              "strict": True}  # fmt: skip
    with pytest.raises(ValueError, match=r"Generator\.bess_ld cannot follow .* path 0 at input "
                                         r"row 0 .* energy_max"):  # fmt: skip
        runner_of(tmp_path, config(300, energy=energy))
    feasible = {**ENERGY, "policy": "scripted", "schedule": HAND, "strict": True}
    assert runner_of(tmp_path, config(300, energy=feasible)).run_path(0).failure is None


def test_load_following_requests_the_net_demand(tmp_path: Path) -> None:
    """The request is the customer's demand minus its PV unit's drawn output, held over the row:
    1 kW against about 4 kW of PV charges at the 2 kW rating."""
    energy = {**ENERGY, "policy": "load_following"}
    path = runner_of(tmp_path, config(300, energy=energy), rows=[1.0] * 4).run_path(0)
    for o, rec in zip(path.outputs, path.storage[1:], strict=True):
        draws = o.outcome.draws
        assert draws.pv_p_w is not None
        assert draws.load_p_w is not None
        assert rec["p_req_w"] == pytest.approx(float(draws.load_p_w[0] - draws.pv_p_w[0]))
        assert rec["p_req_w"] < -2e3
        assert rec["p_w"] == -2e3
        assert rec["limit_reason"] == "charge_rating"


# ------------------------------------------------------------------ counterfactual OPF


def test_the_opf_keeps_the_delivered_power_and_never_moves_the_ledger(tmp_path: Path) -> None:
    """The snapshot OPF of each output fixes the storage unit's active power at the delivered
    baseline and dispatches its reactive power within min(Q_max, sqrt(S^2 - P^2)); without OPF,
    and with the reactive dispatch on or off, the live path, its energy records and every PF
    input are the same."""
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.solve.qsts_opf import QstsOPF
    from tests.test_qsts_opf import run, same_live_path

    plain = runner_of(tmp_path / "plain", config(300))
    base, _, base_log, _ = run(plain, None)
    results = {}
    for reactive in (True, False):
        cfg = config(300, extra={"opf": {}})
        cfg["storage"]["reactive_control"] = reactive
        runner = runner_of(tmp_path / str(reactive), cfg)
        outputs, rows, log, _ = run(runner, QstsOPF(runner, runner.config))
        same_live_path(base, outputs)
        assert log.storage == base_log.storage
        for a, b in zip(base, outputs, strict=True):
            assert a.outcome.bess_p_w is not None
            assert b.outcome.bess_p_w is not None
            assert a.outcome.bess_p_w.tolist() == b.outcome.bess_p_w.tolist()
        results[reactive] = list(zip(outputs, rows, strict=True))
    q_max = 0.44 * 2.2e3
    dispatched = 0.0
    for output, row in results[True]:
        assert row.result is not None, row
        p = output.outcome.bess_p_w
        assert p is not None
        np.testing.assert_allclose(row.result.bess_p_w, p, rtol=0, atol=1e-9)
        limit = q_limit_var(q_max, 2.2e3, p)
        assert np.all(np.abs(row.result.bess_q_var) <= limit * (1 + 1e-9))
        dispatched = max(dispatched, float(np.max(np.abs(row.result.bess_q_var))))
    assert dispatched > 1.0  # the reactive dispatch is exercised
    for _, row in results[False]:
        assert row.result is not None, row
        assert np.all(row.result.bess_q_var == 0.0)
