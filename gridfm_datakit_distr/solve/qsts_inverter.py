"""The local behaviour of a variant's PV inverters on a QSTS live path (B13 E02-E04).

Each accepted control tick has two phases, kept apart:

1. **Algebraic** (:meth:`InverterLoop.settle`, no physical time passes): the set-points the units'
   state (trip, return ramp: :mod:`~gridfm_datakit_distr.scenarios.inverter`) and curves give at
   the tick's inputs, written to the live context. With volt-var or volt-watt it is the damped
   fixed point of :class:`~gridfm_datakit_distr.scenarios.der.DroopLoop` over solves with
   ``ControlMode=OFF``: such a solve neither samples, queues, cancels nor executes a control
   action (spike s98), so no regulator or capacitor steps inside the contraction. It starts from
   the last applied set-points with the protection applied, so a tripped unit stays at exactly 0.
2. **Physical**: the runner solves the tick once with ``ControlMode=TIME`` at those set-points
   (the controls sample and act on that solution), then :meth:`InverterLoop.accept` advances the
   units' state once, on the voltages of that accepted solution.

The units' timers therefore advance exactly once per accepted tick, however many algebraic solves
it took. A tap that moves in the TIME solve leaves the curves off by that tap's effect until the
next tick, as the units sample the voltage once per tick. The live loop is the one writer of the PV
units' set-points (``CommandOwners`` ``local``): the input frame supplies their available power and
the loop's applied set-points are what the live context, ``scenarios/der`` and the frozen label
see.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.config.temporal import QstsInverter
from gridfm_datakit_distr.engine.context import DssContext, SolveStatus
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.scenarios.der import (
    LIMITS,
    DroopLoop,
    InverterControl,
    PVDraw,
    PVOutputs,
    PVUnit,
    VoltageTrip,
)
from gridfm_datakit_distr.scenarios.inverter import (
    InverterState,
    Transition,
    TripSettings,
    advance,
    p_ceiling,
)
from gridfm_datakit_distr.solve.qsts_events import ControlEvent

__all__ = ["TRIPPED_LIMIT", "InnerSolveFailed", "InverterLoop"]

TRIPPED_LIMIT = len(LIMITS)
""":attr:`InverterLoop.limit` of a tripped unit (its command is set by its protection)."""


class InnerSolveFailed(RuntimeError):
    """An algebraic solve of volt-var or volt-watt did not converge."""


class InverterLoop:
    """The local trip, return and volt-var/volt-watt behaviour of a variant's PV units on one live
    context. Per-path state; :meth:`reset` at the start of every trajectory."""

    def __init__(
        self,
        ctx: DssContext,
        model: ElectricalModel,
        outputs: PVOutputs,
        units: Sequence[PVUnit],
        *,
        engine_idx: Sequence[int],
        to_model: NDArray[np.intp],
        thresholds: tuple[float, float] | None,
        timing: QstsInverter,
        voltage_control: bool,
    ) -> None:
        """``engine_idx``: the units' 1-based ``Generators.Idx``; ``to_model``: the context's node
        mapping; ``thresholds``: the variant's ``(ov_pu, uv_pu)`` (``pv.trip``), None without trip;
        ``voltage_control``: volt-var or volt-watt."""
        self.ctx, self.timing = ctx, timing
        self.engine_idx, self.to_model = tuple(engine_idx), to_model
        self.generators = tuple(u.generator for u in units)
        self.control = InverterControl(model, outputs)
        self.rated = outputs.rated
        self.voltage_control = voltage_control
        self.trip = None if thresholds is None else VoltageTrip(model, units, *thresholds)
        self.settings = None if thresholds is None else TripSettings.of(thresholds, timing)
        self._zero_v = np.zeros(len(model.nodes), dtype=np.complex128)
        self.reset()

    def reset(self) -> None:
        """A new trajectory: every unit connected, no timer running, nothing applied yet."""
        n = len(self.generators)
        self.state = InverterState.connected(n)
        self.applied: PVDraw | None = None
        """The set-points of the last settled tick (W, var)."""
        self.limit = np.zeros(n, dtype=np.intp)
        """What set each unit's active power at the last settled tick: an index in
        :data:`~gridfm_datakit_distr.scenarios.der.LIMITS`, or :data:`TRIPPED_LIMIT`."""
        self.inner_solves = 0
        """Algebraic (``ControlMode=OFF``) solves of the path so far."""

    # ------------------------------------------------------------------ phases

    def settle(self, drawn: PVDraw, solve: Callable[[], SolveStatus]) -> PVDraw:
        """The algebraic phase of a tick at the available power of ``drawn``: write and return the
        units' set-points (``drawn`` with ``p_w``, ``q_var`` replaced). ``solve`` solves the live
        context as it is (with retries). ``DroopNotConverged`` (``scenarios/der``) or
        :class:`InnerSolveFailed` when volt-var/volt-watt do not settle."""
        tripped = self.state.tripped
        ceiling = (
            None if self.settings is None else p_ceiling(self.state, self.settings, self.rated)
        )
        if not self.voltage_control:  # the curves do not read the voltage: one evaluation
            p, q = self.control.targets(self._zero_v, drawn, tripped, ceiling)
            x = replace(drawn, p_w=p, q_var=q)
            self._write(x)
            v = self._zero_v
        else:
            x, v = self._fixed_point(drawn, tripped, ceiling, solve)
        _, limit = self.control.active(self.control.measured_pu(v), drawn, ceiling)
        self.limit = np.where(tripped, TRIPPED_LIMIT, limit)
        self.applied = x
        return x

    def accept(self, t: int, dt_s: int, first: int) -> list[ControlEvent]:
        """Advance the units' state once on the accepted solve of tick ``t`` (s), ``dt_s`` long,
        read from the live context; the status changes as ``trajectories/events`` rows numbered
        from ``first`` within the tick. Nothing to advance without a trip."""
        if self.settings is None or self.trip is None:
            return []
        high, low = self.trip.extremes(self.ctx.ynode_voltages()[self.to_model])
        self.state, changes = advance(self.state, self.settings, high, low, float(dt_s))
        return [self._event(c, t, first + k) for k, c in enumerate(changes)]

    def delivered(self, drawn: PVDraw) -> PVDraw:
        """The set-points applied at the last settled tick on the available power of ``drawn``."""
        assert self.applied is not None, "settle first"
        return replace(drawn, p_w=self.applied.p_w, q_var=self.applied.q_var)

    def tripped_flags(self) -> NDArray[np.bool_] | None:
        """Per unit: out at the last settled tick (``scenarios/der.tripped``); None without trip."""
        return None if self.settings is None else self.limit == TRIPPED_LIMIT

    # ------------------------------------------------------------------ helpers

    def _fixed_point(
        self,
        drawn: PVDraw,
        tripped: NDArray[np.bool_],
        ceiling: NDArray[np.float64] | None,
        solve: Callable[[], SolveStatus],
    ) -> tuple[PVDraw, NDArray[np.complex128]]:
        """Volt-var and volt-watt settled with the controls off, from the last applied set-points
        under this tick's protection and ramp (a tripped unit at exactly 0)."""
        start = drawn if self.applied is None else self.applied
        p = start.p_w if ceiling is None else np.minimum(start.p_w, ceiling)
        x = replace(drawn, p_w=np.where(tripped, 0.0, p), q_var=np.where(tripped, 0.0, start.q_var))
        loop = DroopLoop(
            self.control, drawn, p_ceiling_w=ceiling, tol=self.timing.tolerance,
            max_iter=self.timing.max_iterations, omega_max=self.timing.relaxation,
        )  # fmt: skip
        self.ctx.command("Set ControlMode=OFF")
        try:
            while True:
                self._write(x)
                status = solve()
                self.inner_solves += 1
                if not status.converged:
                    raise InnerSolveFailed(
                        f"volt-var/volt-watt solve did not converge after {loop.iterations} steps"
                    )
                v = self.ctx.ynode_voltages()[self.to_model]
                moved = loop.step(v, x, tripped)
                if moved is None:
                    return x, v
                x = moved
        finally:
            self.ctx.command("Set ControlMode=TIME")

    def _write(self, x: PVDraw) -> None:
        """Set the units' generators (W, var) on the live context."""
        gens = self.ctx.api.Generators
        for j, p, q in zip(self.engine_idx, x.p_w, x.q_var, strict=True):
            gens.Idx(j)
            gens.kW(float(p) / 1e3)
            gens.kvar(float(q) / 1e3)

    def _event(self, c: Transition, t: int, order: int) -> ControlEvent:
        return ControlEvent(t, order, self.generators[c.unit], None, float(c.before),
                            float(c.after), c.reason)  # fmt: skip
