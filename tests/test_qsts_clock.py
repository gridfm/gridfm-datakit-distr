"""The event-driven QSTS clock (B13 D05) against the fixed-tick reference.

Between two mandatory stops (an input row's first tick, a reported instant, the first tick at or
after a queued action's due time) the inputs and the controlled devices are unchanged, so every
skipped tick would solve the same network and its controls would sample the same values: the
candidate solves fewer ticks and must reproduce the reference's events, states, statuses, voltages
and interval energies. Each fixture of the D04 tests is replayed with both clocks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gridfm_datakit_distr.opf.support import TOLERANCE_PU
from gridfm_datakit_distr.solve.qsts import QstsPath
from gridfm_datakit_distr.solve.qsts_clock import next_tick
from tests.test_qsts_events import HEAD, TAIL, circuit, run
from tests.test_qsts_runner import PLAIN, build, qsts_config

# ------------------------------------------------------------------- the next tick to solve


def test_next_tick_without_queued_actions() -> None:
    """An observed row ends at its end tick; an unobserved one at the next row's first tick."""
    assert next_tick(1, 60, 1, [], observe_end=True) == 60
    assert next_tick(1, 60, 1, [], observe_end=False) == 61
    assert next_tick(60, 60, 1, [], observe_end=True) == 61  # the row is done
    assert next_tick(10, 60, 10, [], observe_end=True) == 60


def test_next_tick_rounds_a_due_time_up_to_the_grid() -> None:
    """An action executes in the first solve at or after its due time (spike s96): 91.4 on the
    1 s grid is 92, on the 10 s grid 100; an exact due time is that tick."""
    assert next_tick(61, 120, 1, [91.4], observe_end=True) == 92
    assert next_tick(61, 120, 1, [91.0], observe_end=True) == 91
    assert next_tick(70, 120, 10, [91.4], observe_end=True) == 100
    assert next_tick(61, 120, 1, [130.0, 95.0], observe_end=True) == 95


def test_next_tick_never_stands_still_or_passes_the_row() -> None:
    """A due time at or before the current tick (an action the last solve could not execute)
    advances one tick; a due time beyond the row stops at the row's end."""
    assert next_tick(61, 120, 1, [61.0], observe_end=True) == 62
    assert next_tick(61, 120, 1, [50.0], observe_end=False) == 62
    assert next_tick(61, 120, 1, [500.0], observe_end=True) == 120
    assert next_tick(61, 120, 1, [500.0], observe_end=False) == 121


# ------------------------------------------------------------------ fixed vs event-driven


def assert_same_path(fixed: QstsPath, adaptive: QstsPath) -> None:
    """The candidate reproduces the reference: every event exactly, every output's identity,
    transition, status and state, live and frozen voltages and the interval energies within the
    existing tolerance. The energies cannot agree to round-off: after a device moves, the fixed
    clock's next re-solves of the unchanged network still refine the solution by the solver's
    convergence (power by ~5e-11 relative over 2-3 ticks, spike s96), and the candidate weights
    the first solution over the skipped ticks (largest relative gap seen: 1.1e-8)."""
    assert adaptive.events == fixed.events
    assert adaptive.failure == fixed.failure
    assert len(adaptive.outputs) == len(fixed.outputs)
    for a, f in zip(adaptive.outputs, fixed.outputs, strict=True):
        assert a.point == f.point
        assert a.transition == f.transition
        assert a.clock == f.clock
        assert a.outcome.pf_status == f.outcome.pf_status
        assert a.outcome.state_id == f.outcome.state_id
        assert a.state == f.state
        for va, vf in ((a.live_v, f.live_v), (a.outcome.v, f.outcome.v)):
            assert (va is None) == (vf is None)
            if va is not None and vf is not None:
                assert float(np.max(np.abs(va - vf) / np.abs(vf))) <= TOLERANCE_PU
        assert (a.energy_j is None) == (f.energy_j is None)
        if a.energy_j is not None and f.energy_j is not None:
            np.testing.assert_allclose(a.energy_j, f.energy_j, rtol=TOLERANCE_PU, atol=1e-6)


CASES = {
    # name: (circuit, rows kW, input step d, rows per output m)
    "regulator crossing": (circuit(), [100, 700, 700], 60, 1),
    "regulator cancellation": (circuit(), [100, 700, 100, 100], 20, 1),
    "regulator reversal": (circuit(), [1500, 1500, 10, 10], 60, 1),
    "capacitor reversal": (circuit(delay=None, on=20), [700, 700, 10, 10], 60, 1),
    "capacitor dead time": (circuit(delay=None, on=5, off=5), [700, 10, 700, 700, 700], 20, 1),
    "kvar capacitor": (circuit(delay=None, on=20, cap_type="kvar"), [100, 700, 10, 10], 60, 1),
    "simultaneous": (circuit(delay=20, on=20), [100, 700, 700], 60, 1),
    "boundary action": (circuit(delay=None, on=59, off=59), [100, 700, 700], 60, 1),
    "steps within one solve": (circuit(tapdelay=0), [100, 1500, 1500], 60, 1),
    "fractional delays": (circuit(delay=30.4, tapdelay=2.6), [100, 1500, 1500, 10], 60, 1),
    "combined": (circuit(on=20), [100, 700, 300, 900, 50, 50, 600, 1500], 60, 1),
    "no control": (PLAIN, [100, 600, 100], 60, 1),
    "pulse between reports": (circuit(on=20), [100, 1500, 100, 100, 100, 100], 60, 3),
    "thinned combined": (circuit(on=20), [100, 700, 300, 900, 50, 50, 600, 1500], 60, 2),
}


@pytest.mark.parametrize("name", list(CASES))
def test_event_driven_clock_reproduces_one_second_ticks(tmp_path: Path, name: str) -> None:
    text, rows, d, m = CASES[name]
    fixed = run(tmp_path, text, rows, d=d, m=m, name="fixed")
    adaptive = run(tmp_path, text, rows, d=d, m=m, adaptive=True, name="adaptive")
    assert_same_path(fixed, adaptive)
    assert adaptive.live_solves < fixed.live_solves
    assert fixed.live_solves == len(rows) * d  # every 1 s tick of every row


def test_a_pulse_between_reports_moves_devices_and_energy_only(tmp_path: Path) -> None:
    """The 1500 kW row between two reports moves the regulator and the capacitor (events on both
    clocks) and its energy shows in the output that closes it."""
    text, rows, d, m = CASES["pulse between reports"]
    fixed = run(tmp_path, text, rows, d=d, m=m, name="fixed")
    assert any(60 < e.engine_time_s <= 180 for e in fixed.events)
    assert fixed.outputs[0].energy_j is not None
    assert fixed.outputs[1].energy_j is not None
    assert fixed.outputs[0].energy_j[0] > 1.5 * fixed.outputs[1].energy_j[0]


def test_event_driven_clock_on_a_ten_second_grid(tmp_path: Path) -> None:
    """On a 10 s grid the candidate reproduces the 10 s fixed ticks (due times round up to the
    grid as the fixed clock executes them)."""
    text, rows, d, _ = CASES["combined"]
    fixed = run(tmp_path, text, rows, d=d, h=10, name="fixed")
    adaptive = run(tmp_path, text, rows, d=d, h=10, adaptive=True, name="adaptive")
    assert_same_path(fixed, adaptive)
    assert fixed.events  # the fixture is active on this grid too


def test_warmup_and_several_paths(tmp_path: Path) -> None:
    """Warm-up rows and a second path (after the per-path reset) agree too."""
    rows = [100, 700, 300, 900, 50, 50, 600, 1500]
    paths = {}
    for adaptive in (False, True):
        cfg = qsts_config(step_s=1, steps=2, warmup=2, starts=(0, 4))
        cfg["scenarios"]["controls"]["adaptive"] = adaptive
        runner, _, _ = build(tmp_path, circuit(on=20), cfg, rows, name=f"a{adaptive}")
        paths[adaptive] = (runner.run_path(0), runner.run_path(1))
    for f, a in zip(paths[False], paths[True], strict=True):
        assert_same_path(f, a)


# ------------------------------------------------------------------------ support gate

UNSUPPORTED = {
    "time capcontrol": (
        "New Capacitor.c1 bus1=a.1 phases=1 kV=7.2 kvar=300 numsteps=1 states=[0]\n"
        "New CapControl.cc capacitor=c1 element=Line.l1 terminal=1 type=time ON=8 OFF=18\n",
        "CapControl.cc",
    ),
    "reversible regulator": (
        "New RegControl.reg transformer=reg winding=2 vreg=120 band=2 ptratio=60 delay=30 "
        "reversible=yes\n",
        "RegControl.reg",
    ),
    "inverse-time regulator": (
        "New RegControl.reg transformer=reg winding=2 vreg=120 band=2 ptratio=60 delay=30 "
        "inversetime=yes\n",
        "RegControl.reg",
    ),
}


@pytest.mark.parametrize("name", list(UNSUPPORTED))
def test_adaptive_clock_refuses_devices_without_a_known_wake_up(tmp_path: Path, name: str) -> None:
    """An empty control queue certifies an idle interval only for the validated devices: with
    any other enabled control the event-driven clock is refused before the first solve, naming
    the element; the fixed-tick path still runs."""
    extra, element = UNSUPPORTED[name]
    text = HEAD + extra + TAIL
    cfg = qsts_config(step_s=1, steps=2)
    cfg["scenarios"]["controls"]["adaptive"] = True
    with pytest.raises(ValueError, match=f"event-driven clock.*{element}"):
        build(tmp_path, text, cfg, [100, 700], name="adaptive")
    cfg["scenarios"]["controls"]["adaptive"] = False
    runner, _, _ = build(tmp_path, text, cfg, [100, 700], name="fixed")
    assert runner.run_path(0).failure is None
