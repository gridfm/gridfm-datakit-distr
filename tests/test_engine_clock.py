"""Tests for the engine clock and control-queue API (B13 A08).

``ControlMode=TIME`` lets the controls act at the engine clock; :meth:`DssContext.set_clock`
sets the integer hour/second and :meth:`DssContext.clock` reads them back. The engine facts
these tests pin were confirmed by spike s94 (internal/notes/opendss_api.md): ``Set Mode=Snap``
resets the clock to (0, 0) but preserves the control queue, ``Set ControlMode=...`` leaves the
clock alone, a Snap solve does not advance it, and ``CtrlQueue.ClearQueue()`` discards pending
actions (which ``ControlMode=OFF`` does not).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gridfm_datakit_distr.engine.context import DssContext
from tests.circuits import write_circuit

DELAYED = """\
Clear
New Circuit.clk basekv=12.47 pu=1.0 phases=3 bus1=src
New Transformer.reg phases=1 windings=2 buses=[src.1 r.1] conns=[wye wye] kvs=[7.2 7.2]
~ kvas=[1000 1000] XHL=4 %LoadLoss=1
New RegControl.reg transformer=reg winding=2 vreg=120 band=2 ptratio=60 delay=30
New Load.ld bus1=r.1 phases=1 kV=7.2 kW=100 kvar=20 model=1
Set VoltageBases=[12.47]
CalcVoltageBases
"""


@pytest.fixture
def delayed(tmp_path: Path) -> Path:
    return write_circuit(tmp_path / "delayed", {"master.dss": DELAYED})


def _loaded(master: Path) -> DssContext:
    ctx = DssContext.new()
    ctx.load(master)
    ctx.set_options(tolerance=1e-10)
    return ctx


def _tap(ctx: DssContext) -> float:
    api = ctx.api
    api.Transformers.Name("reg")
    api.Transformers.Wdg(2)
    return float(api.Transformers.Tap())


def _queue_action(ctx: DssContext) -> None:
    """Drive the regulated voltage out of band so the regulator queues a delayed action."""
    ctx.command("Set Mode=Snap")
    ctx.command("Set ControlMode=TIME MaxControlIter=100")
    ctx.set_clock(0, 0)
    ctx.api.Loads.Name("ld")
    ctx.api.Loads.kW(600.0)
    ctx.api.Loads.kvar(120.0)
    assert ctx.solve().converged


# ------------------------------------------------------------------ TIME mode and the clock


def test_set_options_accepts_time_mode(delayed: Path) -> None:
    ctx = _loaded(delayed)
    ctx.set_options(tolerance=1e-10, control_mode="TIME")
    ctx.command("Set Mode=Snap")
    ctx.set_clock(0, 0)
    assert ctx.solve().converged


def test_set_clock_roundtrip(delayed: Path) -> None:
    ctx = _loaded(delayed)
    ctx.set_clock(1, 1400)
    assert ctx.clock() == (1, 1400)
    ctx.set_clock(0, 0)
    assert ctx.clock() == (0, 0)
    ctx.set_clock(23, 3599)
    assert ctx.clock() == (23, 3599)


@pytest.mark.parametrize(
    ("hour", "second", "error"),
    [
        (-1, 0, ValueError),
        (0, -1, ValueError),
        (0, 3600, ValueError),
        (1.5, 0, TypeError),
        (0, 1.5, TypeError),
        (True, 0, TypeError),
        (0, False, TypeError),
    ],
)
def test_set_clock_rejects_invalid(
    delayed: Path, hour: object, second: object, error: type
) -> None:
    ctx = _loaded(delayed)
    with pytest.raises(error):
        ctx.set_clock(hour, second)  # type: ignore[arg-type]


def test_snap_mode_resets_the_clock_but_control_mode_does_not(delayed: Path) -> None:
    """Spike s94, SQ2: every ``Set Mode=Snap`` zeroes the clock; ControlMode commands and
    solves leave it where it was set."""
    ctx = _loaded(delayed)
    ctx.command("Set Mode=Snap")
    ctx.command("Set ControlMode=TIME MaxControlIter=100")
    ctx.set_clock(1, 1400)
    ctx.command("Set ControlMode=OFF")
    assert ctx.clock() == (1, 1400)
    ctx.command("Set ControlMode=STATIC")
    assert ctx.clock() == (1, 1400)
    ctx.command("Set ControlMode=TIME")
    assert ctx.clock() == (1, 1400)
    assert ctx.solve().converged
    assert ctx.clock() == (1, 1400)  # a Snap solve does not advance the clock
    ctx.command("Set Mode=Snap")
    assert ctx.clock() == (0, 0)


# ------------------------------------------------------------------ the control queue


def test_snap_preserves_the_queue_and_clearqueue_discards_it(delayed: Path) -> None:
    """Spike s94, SQ1/SQ4: Snap keeps pending actions; ClearQueue discards them (OFF does
    not)."""
    ctx = _loaded(delayed)
    _queue_action(ctx)
    assert ctx.control_queue_size() >= 1
    tap_before = _tap(ctx)
    ctx.command("Set Mode=Snap")  # resets the clock, keeps the queue
    assert ctx.clock() == (0, 0)
    assert ctx.control_queue_size() >= 1
    ctx.clear_control_queue()
    assert ctx.control_queue_size() == 0
    # the discarded action never executes, even when the clock reaches its due time (the
    # still out-of-band regulator may queue a new one; the tap must not move)
    ctx.set_clock(0, 30)
    assert ctx.solve().converged
    assert _tap(ctx) == tap_before


def test_off_keeps_pending_actions_they_fire_late(delayed: Path) -> None:
    """Spike s94, SQ4: ControlMode=OFF does not discard a pending action; it executes late
    when TIME resumes."""
    ctx = _loaded(delayed)
    _queue_action(ctx)
    assert ctx.control_queue_size() >= 1
    tap_before = _tap(ctx)
    ctx.command("Set ControlMode=OFF")
    ctx.set_clock(0, 30)  # the due time passes while OFF
    assert ctx.solve().converged
    assert _tap(ctx) == tap_before  # not executed while OFF
    assert ctx.control_queue_size() >= 1  # still queued
    ctx.command("Set ControlMode=TIME MaxControlIter=100")
    ctx.set_clock(0, 31)
    assert ctx.solve().converged
    assert _tap(ctx) != tap_before  # executed late, at the first TIME solve after the due time
