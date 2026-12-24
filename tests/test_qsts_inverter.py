"""The PV inverters' local behaviour on the QSTS runner (B13 E02-E04).

A single-phase 12.47 kV lateral with an 8-ohm line to one customer, whose PV unit (600 kWp at
noon on day 172, latitude 40) lifts its bus above 1.05 pu when the customer draws 100 kW and not
when it draws 900 kW. Synthetic settings: over-voltage 1.05 pu for 20 s, return band 0.95-1.03 pu
for 30 s, 40 s ramp, 10 s ticks, 60 s rows. The regulated variant adds a RegControl (30 s delay)
on the source transformer, set above the compiled voltage so that it raises its tap early on.
"""

from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridfm_datakit_distr.opf.support import TOLERANCE_PU
from gridfm_datakit_distr.scenarios import der
from gridfm_datakit_distr.scenarios.der import LIMITS
from gridfm_datakit_distr.scenarios.inverter import CONNECTED, RECONNECTING, TRIPPED, TripSettings
from gridfm_datakit_distr.solve import qsts_inverter
from gridfm_datakit_distr.solve.qsts import QstsPath, QstsRunner
from tests.test_inverter_state import reference
from tests.test_qsts_runner import NATIVE_INVCONTROL, assert_same_outputs, build, qsts_config

LATERAL = """\
Clear
New Circuit.q basekv=12.47 pu=1.0 phases=3 bus1=src
New Transformer.reg phases=1 windings=2 buses=[src.1 r.1] conns=[wye wye] kvs=[7.2 7.2]
~ kvas=[2000 2000] XHL=2 %LoadLoss=0.5
{reg}New Line.l1 bus1=r.1 bus2=a.1 phases=1 r1=8 x1=2 r0=8 x0=2 c1=0 c0=0 length=1 units=km
New Load.ld bus1=a.1 phases=1 kV=7.2 kW=100 kvar=20 model=1
Set VoltageBases=[12.47]
CalcVoltageBases
"""
REG = "New RegControl.reg transformer=reg winding=2 vreg=122 band=2 ptratio=60 delay=30\n"
PLAIN, REGULATED = LATERAL.format(reg=""), LATERAL.format(reg=REG)
NOON = 12 * 3600
TRIP = {"ov_pu": 1.05, "uv_pu": 0.80}
TIMING = {"ov_delay_s": 20, "uv_delay_s": 20, "reconnect_v_min_pu": 0.95,
          "reconnect_v_max_pu": 1.03, "reconnect_delay_s": 30, "ramp_s": 40}  # fmt: skip
VOLT_VAR = {"mode": "volt_var", "v1_pu": 0.96, "v2_pu": 0.99, "v3_pu": 1.01, "v4_pu": 1.04}
VOLT_WATT = {"v1_pu": 1.03, "v2_pu": 1.07, "p_min_pu": 0.1}
ROWS = [100, 100, 900, 900, 100, 100, 900]  # kW; the first is the warm-up row


def config(
    pv: dict[str, Any], *, steps: int = 6, warmup: int = 1, timing: dict[str, Any] | None = None
) -> dict[str, Any]:
    unit = {"penetration": 1.0, "kwp": 600.0, "latitude": 40.0, **copy.deepcopy(pv)}
    inverter = copy.deepcopy(TIMING) | (timing or {})
    more = {"solar_day_of_year": 172, "inverter": inverter}
    return qsts_config(10, steps=steps, warmup=warmup, extra={"pv": unit}, extra_scenarios=more)


def runner_of(
    tmp: Path, circuit: str, pv: dict[str, Any], rows: list[float] = ROWS, **kw: Any
) -> QstsRunner:
    runner, _, _ = build(tmp, circuit, config(pv, **kw), rows, start_time_s=NOON)
    assert runner.inverter is not None
    return runner


def statuses_at_outputs(path: QstsPath) -> list[int]:
    """The unit's status at each output from its events (connected before the first)."""
    status, out = CONNECTED, []
    events = [e for e in path.events if e.device.startswith("Generator.")]
    for o in path.outputs:
        t = o.clock[0] * 3600 + o.clock[1] if o.clock is not None else None
        assert t is not None
        # a decision at tick t applies from the next tick: the output at t sees the earlier ones
        for e in events:
            if e.engine_time_s < t:
                status = int(e.after)
        events = [e for e in events if e.engine_time_s >= t]
        out.append(status)
    return out


def record_accepts(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, float, float]]:
    """Each call of :meth:`InverterLoop.accept`: its tick and the unit's extreme voltages."""
    calls: list[tuple[int, float, float]] = []
    real = qsts_inverter.InverterLoop.accept

    def accept(self: qsts_inverter.InverterLoop, t: int, dt_s: int, first: int) -> Any:
        if self.trip is not None:
            high, low = self.trip.extremes(self.ctx.ynode_voltages()[self.to_model])
            calls.append((t, float(high[0]), float(low[0])))
        else:
            calls.append((t, np.nan, np.nan))
        return real(self, t, dt_s, first)

    monkeypatch.setattr(qsts_inverter.InverterLoop, "accept", accept)
    return calls


# ------------------------------------------------------------------- E02 · trip and return


def test_trip_return_and_ramp_match_a_hand_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The live path's status changes are those of the independent hand-coded state machine
    driven by the voltages of its accepted ticks, each tick read exactly once."""
    calls = record_accepts(monkeypatch)
    runner = runner_of(tmp_path, PLAIN, {"trip": TRIP})
    path = runner.run_path(0)
    assert path.failure is None
    ticks = [t for t, _, _ in calls]
    assert ticks == list(range(10, 7 * 60 + 1, 10))  # every tick of every row, once
    assert all(high == low for _, high, low in calls)  # one phase-to-ground pair
    s = TripSettings.of((1.05, 0.80), runner.scenarios.inverter)
    hand, _ = reference([high for _, high, _ in calls], s, 10.0)
    codes = {"t": TRIPPED, "r": RECONNECTING, "c": CONNECTED}
    expected = [(ticks[k - 1], codes[hand[k - 1]], codes[hand[k]])
                for k in range(1, len(hand)) if hand[k] != hand[k - 1]]  # fmt: skip
    got = [(e.engine_time_s, int(e.before), int(e.after)) for e in path.events]
    assert got == expected
    assert [e.reason for e in path.events][:3] == ["trip_ov", "reconnect", "ramp_done"]
    assert {e.device for e in path.events} == {"Generator.pv_ld"}
    first_trip = path.events[0].engine_time_s
    assert path.events[1].engine_time_s == first_trip + 30  # the whole dwell in the band


def test_a_tripped_unit_injects_nothing_and_every_label_verifies(tmp_path: Path) -> None:
    """At outputs where the unit is out its set-points are exactly 0 and flagged, its available
    power kept; while ramping the active power is the ramp's share of the rating; every frozen
    label matches the live state at the applied set-points."""
    runner = runner_of(tmp_path, PLAIN, {"trip": TRIP})
    path = runner.run_path(0)
    statuses = statuses_at_outputs(path)
    assert TRIPPED in statuses
    assert RECONNECTING in statuses
    rated = runner.pv.rated[0] if runner.pv is not None else 0.0
    for o, status in zip(path.outputs, statuses, strict=True):
        assert o.transition == "ok"
        assert o.outcome.pf_status == "converged", o.outcome.message
        assert o.frozen_gap_pu is not None
        assert o.frozen_gap_pu < TOLERANCE_PU
        p, q, flags = o.outcome.pv_p_w, o.outcome.pv_q_var, o.outcome.pv_tripped
        assert p is not None
        assert q is not None
        assert flags is not None
        assert o.outcome.draws.pv_p_w is p
        assert bool(flags[0]) == (status == TRIPPED)
        if status == TRIPPED:
            assert (p[0], q[0]) == (0.0, 0.0)
        elif status == RECONNECTING:
            assert 0.0 < p[0] < rated
            assert p[0] / rated == pytest.approx(round(p[0] / rated * 4) / 4, abs=1e-12)
        assert o.outcome.n_off_setpoint == 0


def test_a_timer_started_in_warm_up_trips_in_the_observed_steps(tmp_path: Path) -> None:
    """Over the threshold from the first warm-up tick (10 s) with a 90 s delay: the timer runs
    through the warm-up row (60 s) and the unit trips at 90 s, in the first observed row; the
    first output (120 s) sees it out."""
    runner = runner_of(tmp_path, PLAIN, {"trip": TRIP}, timing={"ov_delay_s": 90})
    path = runner.run_path(0)
    trip = path.events[0]
    assert (trip.engine_time_s, trip.reason) == (90, "trip_ov")
    first = path.outputs[0]
    assert first.clock == (0, 120)
    assert first.outcome.pv_tripped is not None
    assert first.outcome.pv_tripped.tolist() == [True]
    assert first.outcome.pv_p_w is not None
    assert first.outcome.pv_p_w.tolist() == [0.0]


def test_paths_restart_from_a_connected_state(tmp_path: Path) -> None:
    """A path rerun on the same runner, after another path, repeats itself exactly: the units'
    state is reset with the engine."""
    runner = runner_of(tmp_path, PLAIN, {"trip": TRIP}, rows=[*ROWS, 100, 900])
    a = runner.run_path(0)
    runner.run_path(0)
    b = runner.run_path(0)
    assert_same_outputs(a, b)
    assert a.events == b.events


# ---------------------------------------------------------- E03 · algebraic vs physical time


def test_one_time_solve_and_one_state_advance_per_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With trip, volt-var, volt-watt and a regulator, each tick solves once with
    ``ControlMode=TIME`` after its algebraic solves with ``ControlMode=OFF``, the units' state
    advances once, and the tap never moves inside the algebraic phase."""
    calls = record_accepts(monkeypatch)
    modes: list[tuple[int, int]] = []
    real_solve = QstsRunner._solve_tick

    def solve(self: QstsRunner) -> Any:
        hour, sec = self.live.ctx.clock()
        modes.append((3600 * hour + sec, int(self.live.ctx.api.Solution.ControlMode())))
        return real_solve(self)

    taps: list[tuple[float, float]] = []
    real_settle = qsts_inverter.InverterLoop.settle

    def tap(loop: qsts_inverter.InverterLoop) -> float:
        loop.ctx.api.Transformers.Name("reg")
        loop.ctx.api.Transformers.Wdg(2)
        return float(loop.ctx.api.Transformers.Tap())

    def settle(self: qsts_inverter.InverterLoop, drawn: Any, solve_fn: Any) -> Any:
        before = tap(self)
        out = real_settle(self, drawn, solve_fn)
        taps.append((before, tap(self)))
        return out

    monkeypatch.setattr(QstsRunner, "_solve_tick", solve)
    monkeypatch.setattr(qsts_inverter.InverterLoop, "settle", settle)
    pv = {"trip": TRIP, "reactive": VOLT_VAR, "volt_watt": VOLT_WATT}
    runner = runner_of(tmp_path, REGULATED, pv, timing={"ov_delay_s": 60})
    path = runner.run_path(0)
    assert path.failure is None
    grid = list(range(10, 7 * 60 + 1, 10))
    time_solves = Counter(t for t, mode in modes if mode == 2)
    off_solves = Counter(t for t, mode in modes if mode == -1)
    assert {mode for _, mode in modes} == {-1, 2}
    assert sorted(time_solves) == grid
    assert set(time_solves.values()) == {1}
    assert sum(off_solves.values()) > len(grid)  # the curves took several solves at some ticks
    assert max(off_solves.values()) > 1
    assert [t for t, _, _ in calls] == grid
    assert all(before == after for before, after in taps)
    assert path.live_solves == len(grid)
    assert runner.inverter is not None
    assert runner.inverter.inner_solves == sum(off_solves.values())
    assert any(e.device == "Transformer.reg" for e in path.events)  # the regulator acted
    for o in path.outputs:
        assert o.frozen_gap_pu is not None
        assert o.frozen_gap_pu < TOLERANCE_PU


def test_the_algebraic_solves_do_not_move_the_regulator(tmp_path: Path) -> None:
    """Volt-var whose deadband covers every voltage reached (q stays 0) takes OFF solves at every
    tick, yet the regulator's actions, the states and the live voltages are those of the same
    path without any local control."""
    wide = {"mode": "volt_var", "v1_pu": 0.40, "v2_pu": 0.50, "v3_pu": 1.50, "v4_pu": 1.60}
    rows = [900, 900, 900, 100, 100, 900, 900]
    controlled = runner_of(tmp_path, REGULATED, {"reactive": wide}, rows=rows)
    plain, _, _ = build(tmp_path, REGULATED, config({}), rows, name="plain", start_time_s=NOON)
    assert plain.inverter is None
    a, b = controlled.run_path(0), plain.run_path(0)
    assert controlled.inverter is not None
    assert controlled.inverter.inner_solves >= 6 * 7
    assert a.events == b.events
    assert any(e.device == "Transformer.reg" for e in a.events)
    for oa, ob in zip(a.outputs, b.outputs, strict=True):
        assert oa.outcome.state_id == ob.outcome.state_id
        assert oa.live_v is not None
        assert ob.live_v is not None
        np.testing.assert_allclose(oa.live_v, ob.live_v, rtol=1e-9, atol=0)


def test_volt_var_and_volt_watt_settle_at_every_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each settled tick's set-points lie within the tolerance of the curves at the voltages of
    their last algebraic solve (active power priority: volt-watt's ceiling, then volt-var's q on
    the circle); at an output whose tick moved no tap that is also the live, labelled state."""
    settled: dict[int, Any] = {}
    real = qsts_inverter.InverterLoop.settle

    def settle(self: qsts_inverter.InverterLoop, drawn: Any, solve_fn: Any) -> Any:
        x = real(self, drawn, solve_fn)
        hour, sec = self.ctx.clock()
        settled[3600 * hour + sec] = (drawn, x)
        return x

    monkeypatch.setattr(qsts_inverter.InverterLoop, "settle", settle)
    pv = {"reactive": VOLT_VAR, "volt_watt": VOLT_WATT}
    runner = runner_of(tmp_path, PLAIN, pv)
    path = runner.run_path(0)
    assert path.failure is None
    loop = runner.inverter
    assert loop is not None
    tol = runner.scenarios.inverter.tolerance
    limits = set()
    for o in path.outputs:
        assert o.clock is not None
        assert o.live_v is not None
        drawn, x = settled[3600 * o.clock[0] + o.clock[1]]
        assert o.outcome.pv_p_w is not None
        assert o.outcome.pv_q_var is not None
        assert o.outcome.pv_p_w.tolist() == x.p_w.tolist()
        assert loop.control.residual(o.live_v, x, drawn).max() <= tol
        v_pu = loop.control.measured_pu(o.live_v)
        limits.add(LIMITS[int(loop.control.active(v_pu, drawn)[1][0])])
        assert o.frozen_gap_pu is not None
        assert o.frozen_gap_pu < TOLERANCE_PU
    assert "volt_watt" in limits  # curtailed at light load
    assert min(float(o.outcome.pv_q_var[0]) for o in path.outputs  # type: ignore[index]
               if o.outcome.pv_q_var is not None) < 0  # fmt: skip


def test_a_steep_curve_is_damped_and_an_unsettled_one_fails_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Volt-watt over 0.005 pu on this resistive line oscillates undamped (the path fails at the
    cap); the damped loop settles it. With a cap of one step the path stops where the curves do
    not settle, in its warm-up: every output ``unreachable``, all kept, with the reason."""
    steep = {"volt_watt": {"v1_pu": 1.03, "v2_pu": 1.035}}
    runner = runner_of(tmp_path, PLAIN, steep)
    path = runner.run_path(0)
    assert path.failure is None
    assert runner.inverter is not None
    assert runner.inverter.inner_solves > 7 * 6  # several damped steps at some ticks
    for o in path.outputs:
        assert o.frozen_gap_pu is not None
        assert o.frozen_gap_pu < TOLERANCE_PU
    capped = runner_of(tmp_path / "capped", PLAIN, steep, timing={"max_iterations": 1})
    failed = capped.run_path(0)
    assert failed.failure is not None
    assert "warm-up failed" in failed.failure
    assert "not settled in 1 steps" in failed.failure
    assert [o.transition for o in failed.outputs] == ["unreachable"] * 6
    step = der.DroopLoop.step

    def undamped(self: der.DroopLoop, *args: Any) -> Any:
        self._last = None  # no residual to compare with: the damping stays at its maximum
        return step(self, *args)

    monkeypatch.setattr(der.DroopLoop, "step", undamped)
    stiff = runner_of(tmp_path / "undamped", PLAIN, steep, timing={"max_iterations": 60})
    oscillating = stiff.run_path(0)
    assert oscillating.failure is not None
    assert "not settled in 60 steps" in oscillating.failure


def test_an_unsettled_tick_in_the_observed_steps_is_recorded(tmp_path: Path) -> None:
    """The cap binds only once the observed rows reach light load: the output holding that tick
    keeps its inputs and says why, the rest are unreachable."""
    steep = {"volt_watt": {"v1_pu": 1.03, "v2_pu": 1.035}}
    rows = [900, 900, 900, 100, 100, 100, 100]
    capped = runner_of(tmp_path, PLAIN, steep, rows=rows, timing={"max_iterations": 2})
    path = capped.run_path(0)
    assert path.failure is not None
    assert "not settled in 2 steps" in path.failure
    assert "at output j=2, engine time 190 s" in path.failure
    assert [o.transition for o in path.outputs] == (["ok", "ok", "diverged"]
                                                    + ["unreachable"] * 3)  # fmt: skip
    bad = path.outputs[2].outcome
    assert bad.pf_status == "not_converged"
    assert bad.message is not None
    assert "not settled" in bad.message


# ------------------------------------------------------------------------ E04 · owners


def test_the_local_loop_owns_the_pv_commands_and_native_inverter_controls_are_refused(
    tmp_path: Path,
) -> None:
    """The generated PV units are written by the local loop only; wind and uncontrolled PV by
    the input frame. A network's own InvControl is refused before the first solve, naming it:
    its commands would overlap with nothing this path models."""
    runner = runner_of(tmp_path, PLAIN, {"trip": TRIP})
    assert runner.owners.owner("Generator.pv_ld") == "local"
    plain, _, _ = build(tmp_path, PLAIN, config({}), ROWS, name="plain", start_time_s=NOON)
    assert plain.owners.owner("Generator.pv_ld") == "input"
    with pytest.raises(ValueError, match=r"Generator\.pv_ld.*local and input"):
        runner.owners.claim(["Generator.pv_ld"], "input")
    with pytest.raises(Exception, match=r"InvControl\.inv"):
        build(tmp_path, NATIVE_INVCONTROL, config({"trip": TRIP}), ROWS, name="inv")
