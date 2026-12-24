"""Control actions of a QSTS live path (B13 D04): one event per device whose state differs at the
end of a solved tick from the tick before.

The fixture is a single-phase 12.47 kV lateral: a source transformer under a delayed RegControl
(band 119-121 V on a 120 V base, tap step 0.00625 pu), a line, a constant-power load and a
300 kvar capacitor under a voltage CapControl at the load bus (close below 118 V, open above
121.5 V). Inputs are rows of ``d`` seconds held constant (q = 0.2 p); the clock ticks every
second. The expected ticks follow from the engine's rules (spike s96): an action is queued at the
first solve that sees its condition, executes in the solve at its due time, and is deleted when a
solve sees the condition cleared before then.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from gridfm_datakit_distr.solve.qsts import QstsPath
from gridfm_datakit_distr.solve.qsts_events import ControlEvent
from tests.test_qsts_runner import PLAIN, build, qsts_config

HEAD = """\
Clear
New Circuit.q basekv=12.47 pu=1.0 phases=3 bus1=src
New Transformer.reg phases=1 windings=2 buses=[src.1 r.1] conns=[wye wye] kvs=[7.2 7.2]
~ kvas=[1000 1000] XHL=4 %LoadLoss=1
New Line.l1 bus1=r.1 bus2=a.1 phases=1 r1=0.5 x1=1.0 r0=0.5 x0=1.0 c1=0 c0=0 length=1 units=km
New Load.ld bus1=a.1 phases=1 kV=7.2 kW=100 kvar=20 model=1
"""
TAIL = "Set VoltageBases=[12.47]\nCalcVoltageBases\n"


def circuit(
    *,
    delay: float | None = 30,
    tapdelay: float = 5,
    on: float | None = None,
    off: float = 20,
    dead: float = 60,
    cap_type: str = "voltage",
) -> str:
    """The lateral with a RegControl (``delay`` None: none) and a switched capacitor under a
    CapControl (``on`` None: none) of type ``voltage`` (at the load bus) or ``kvar`` (into it)."""
    text = HEAD
    if delay is not None:
        text += (
            "New RegControl.reg transformer=reg winding=2 vreg=120 band=2 ptratio=60 "
            f"delay={delay} tapdelay={tapdelay}\n"
        )
    if on is not None:
        settings = {
            "voltage": "element=Line.l1 terminal=2 type=voltage ON=118 OFF=121.5 ptratio=60",
            "kvar": "element=Line.l1 terminal=1 type=kvar ON=100 OFF=-200",
        }[cap_type]
        text += (
            "New Capacitor.c1 bus1=a.1 phases=1 kV=7.2 kvar=300 numsteps=1 states=[0]\n"
            f"New CapControl.cc capacitor=c1 {settings} delay={on} delayoff={off} "
            f"deadtime={dead}\n"
        )
    return text + TAIL


def run(
    tmp_path: Path,
    text: str,
    rows: list[float],
    *,
    d: int = 60,
    h: int = 1,
    m: int = 1,
    warmup: int = 0,
    adaptive: bool = False,
    name: str = "case",
) -> QstsPath:
    """One trajectory over all of ``rows`` (kW): ``W = warmup`` rows, then outputs of ``m``
    rows each."""
    steps = (len(rows) - warmup) // m
    cfg = qsts_config(step_s=h, steps=steps, warmup=warmup, input_step_s=d)
    cfg["scenarios"]["trajectories"]["output_step_s"] = m * d
    cfg["scenarios"]["controls"]["adaptive"] = adaptive
    runner, _, _ = build(tmp_path, text, cfg, rows, name=name)
    path = runner.run_path(0)
    assert path.failure is None, path.failure
    return path


def tap_event(t: int, before: float, after: float, order: int = 0) -> ControlEvent:
    return ControlEvent(t, order, "Transformer.reg", 2, before, after, "RegControl.reg")


def cap_event(t: int, before: int, after: int, order: int = 0) -> ControlEvent:
    return ControlEvent(t, order, "Capacitor.c1", None, before, after, "CapControl.cc")


def test_threshold_crossing(tmp_path: Path) -> None:
    """The load steps up at t=61 (the first tick of row 1): the regulator arms there and moves
    one step at 61 + delay 30 = 91; one step brings the voltage back in band, so the action queued
    at 91 + tapdelay 5 = 96 is dropped without an event."""
    path = run(tmp_path, circuit(), [100, 700, 700])
    assert path.events == (tap_event(91, 1.0, 1.00625),)


def test_cancellation_leaves_no_event(tmp_path: Path) -> None:
    """Rows of 20 s: out of band from t=21, due at 51; the load returns at t=41, before the delay
    expires, and the queued action is deleted: no event. The same first rows held one more row
    move the tap at 51 (the cancellation is what removes it)."""
    held = run(tmp_path, circuit(), [100, 700, 700, 700], d=20, name="held")
    assert held.events == (tap_event(51, 1.0, 1.00625),)
    cancelled = run(tmp_path, circuit(), [100, 700, 100, 100], d=20, name="cancelled")
    assert cancelled.events == ()
    assert [o.state.taps for o in cancelled.outputs if o.state] == [(("reg", (1.0, 1.0)),)] * 4


def test_simultaneous_actions_share_a_tick_in_state_order(tmp_path: Path) -> None:
    """Regulator delay 20 and capacitor ON delay 20, both armed at t=61: both act in the solve at
    81. The engine does not expose their execution order: the events of one tick follow the state
    order (transformer windings, then capacitors)."""
    path = run(tmp_path, circuit(delay=20, on=20), [100, 700, 700])
    assert path.events == (tap_event(81, 1.0, 1.00625, 0), cap_event(81, 0, 1, 1))


def test_reversal(tmp_path: Path) -> None:
    """1500 kW drives the tap up five steps (armed at 1, delay 30, tapdelay 5: 31, 36, ..., 51);
    10 kW from t=121 brings it back down four steps (151, ..., 166). The capacitor closes under
    700 kW (armed at 1, 21) and opens under 10 kW (armed at 121, 141)."""
    taps = [1.0, 1.00625, 1.0125, 1.01875, 1.025, 1.03125]
    up = [tap_event(31 + 5 * k, taps[k], taps[k + 1]) for k in range(5)]
    down = [tap_event(151 + 5 * k, taps[5 - k], taps[4 - k]) for k in range(4)]
    path = run(tmp_path, circuit(), [1500, 1500, 10, 10])
    assert path.events == (*up, *down)
    cap = run(tmp_path, circuit(delay=None, on=20), [700, 700, 10, 10], name="cap")
    assert cap.events == (cap_event(21, 0, 1), cap_event(141, 1, 0))


def test_action_due_exactly_at_an_input_boundary(tmp_path: Path) -> None:
    """Capacitor ON delay 59, armed at t=61: due at 120, the end tick of row 1 and the instant of
    output 1. The end-tick solve executes it before the observation is read, so output 1 already
    holds the closed step and output 0 does not."""
    path = run(tmp_path, circuit(delay=None, on=59, off=59), [100, 700, 700])
    assert path.events == (cap_event(120, 0, 1),)
    states = [o.state.capacitors for o in path.outputs if o.state]
    assert states == [(("c1", (0,)),), (("c1", (1,)),), (("c1", (1,)),)]
    assert path.outputs[1].point.engine_time_s == 120


def test_every_movement_between_two_reports_is_kept(tmp_path: Path) -> None:
    """With one output of three rows, the five tap steps and the capacitor's close and open all
    fall between the path start and the only report: each is an event, and per device every
    event starts where the previous one ended, from the compiled state to the reported one."""
    path = run(tmp_path, circuit(on=20), [1500, 1500, 10], m=3)
    assert len(path.outputs) == 1
    taps = [e for e in path.events if e.device == "Transformer.reg"]
    caps = [e for e in path.events if e.device == "Capacitor.c1"]
    assert len(taps) >= 5
    assert [e.after for e in caps] == [1, 0]
    for events, start in ((taps, 1.0), (caps, 0)):
        assert events[0].before == start
        assert all(a.after == b.before for a, b in itertools.pairwise(events))
        assert all(a.engine_time_s < b.engine_time_s for a, b in itertools.pairwise(events))
    reported = path.outputs[0].state
    assert reported is not None
    assert dict(reported.taps)["reg"][1] == taps[-1].after
    assert sum(dict(reported.capacitors)["c1"]) == caps[-1].after


def test_warmup_actions_are_events_of_the_path(tmp_path: Path) -> None:
    """An action in a warm-up row is an event of the path, at its engine time (before the end of
    warm-up, ``W * d``)."""
    path = run(tmp_path, circuit(), [700, 700, 700], warmup=1)
    assert path.events[0] == tap_event(31, 1.0, 1.00625)
    assert path.events[0].engine_time_s < 60


def test_steps_within_one_solve_are_one_end_of_tick_difference(tmp_path: Path) -> None:
    """Observability limit: with tapdelay 0 the regulator's next step is due in the same solve, so
    five steps happen in the solve at 91 (the engine's free-text event log lists them; the state
    does not): the event is their net end-of-tick difference."""
    path = run(tmp_path, circuit(tapdelay=0), [100, 1500, 1500])
    assert path.events == (tap_event(91, 1.0, 1.03125),)


def test_kvar_capcontrol(tmp_path: Path) -> None:
    """A kvar CapControl closes above 100 kvar into the load bus (700 kW: 140 kvar, armed at 61,
    81) and opens below -200 kvar (10 kW with the capacitor in: -298 kvar, armed at 121, 141)."""
    path = run(tmp_path, circuit(delay=None, on=20, cap_type="kvar"), [100, 700, 10, 10])
    assert path.events == (cap_event(81, 0, 1), cap_event(141, 1, 0))


def test_a_circuit_without_controls_has_no_events(tmp_path: Path) -> None:
    path = run(tmp_path, PLAIN, [100, 600, 100])
    assert path.events == ()


@pytest.mark.parametrize("delay", [30])
def test_events_restart_with_each_path(tmp_path: Path, delay: int) -> None:
    """A path's events never include another path's: the per-path reset restarts the log from the
    compiled state."""
    cfg = qsts_config(step_s=1, steps=2, starts=(0, 2))
    runner, _, _ = build(tmp_path, circuit(delay=delay), cfg, [700, 700, 100, 100])
    first, second = runner.run_path(0), runner.run_path(1)
    assert first.events == (tap_event(31, 1.0, 1.00625),)
    assert second.events == ()
