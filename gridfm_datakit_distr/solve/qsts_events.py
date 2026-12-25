"""The control actions of a QSTS live path (B13 D04): end-of-tick differences of the controlled
devices, stored in ``trajectories/events``.

After every solved tick the :class:`ControlObserver` reads the taps of the regulated transformers
and the steps of the controlled capacitors (the :class:`~gridfm_datakit_distr.model.state.
NetworkState` of the tick) and logs one :class:`ControlEvent` per device whose value differs from
the previous tick's. What the engine exposes (spike s96): an action executes in the solve at the
first tick at or after its due time, and a cancelled one (its condition cleared before then)
leaves no trace in the state; a device moves at most once per solve while its next action is
delayed (``TapDelay``, ``Delay``, ``DelayOff`` > 0), so then every movement is an event; with a
zero delay a regulator takes several steps in one solve and the event is their net end-of-tick
difference. The order in which simultaneous actions execute is only in the engine's free-text
event log, so the events of one tick follow the state order (transformer windings, then
capacitors), not the execution order.
"""

from __future__ import annotations

from dataclasses import dataclass

from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.model.state import NetworkState
from gridfm_datakit_distr.scenarios.controls import CircuitControls, read_state

__all__ = ["ControlEvent", "ControlObserver", "controllers"]


@dataclass(frozen=True, slots=True)
class ControlEvent:
    """One device whose state changed in one solved tick (``trajectories/events`` row)."""

    engine_time_s: int
    """The tick (s of engine clock since the path's start, warm-up included)."""
    order_in_tick: int
    """Position among the events of the tick, in state order."""
    device: str
    """``Transformer.<name>``, ``Capacitor.<name>`` or a PV unit's ``Generator.pv_<load>``."""
    winding: int | None
    """The transformer winding whose tap moved; None for a capacitor or a PV unit."""
    before: float
    """Tap (pu) or capacitor steps in service at the end of the previous solved tick; a PV unit's
    status code (:data:`~gridfm_datakit_distr.scenarios.inverter.STATUS`)."""
    after: float
    """Tap (pu) or capacitor steps in service at the end of this tick; a PV unit's new status."""
    reason: str
    """The controls acting on the device (``RegControl.<name>``, ``CapControl.<name>``); a PV
    unit's cause (``trip_ov``, ``trip_uv``, ``reconnect``, ``ramp_done``)."""


def controllers(ctx: DssContext) -> dict[tuple[str, int | None], str]:
    """``(device, winding)`` -> the controls acting on it, space-separated: every RegControl
    on its transformer winding and every CapControl on its capacitor (winding None)."""
    api = ctx.api
    found: dict[tuple[str, int | None], list[str]] = {}
    i = api.RegControls.First()
    while i:
        winding: int | None = int(api.RegControls.Winding())
        key = (f"Transformer.{str(api.RegControls.Transformer()).lower()}", winding)
        found.setdefault(key, []).append(f"RegControl.{api.RegControls.Name()}")
        i = api.RegControls.Next()
    i = api.CapControls.First()
    while i:
        key = (f"Capacitor.{str(api.CapControls.Capacitor()).lower()}", None)
        found.setdefault(key, []).append(f"CapControl.{api.CapControls.Name()}")
        i = api.CapControls.Next()
    return {key: " ".join(sorted(names)) for key, names in found.items()}


class ControlObserver:
    """Logs the end-of-tick differences of the controlled devices of a live context."""

    def __init__(self, ctx: DssContext, variant_id: str, controls: CircuitControls) -> None:
        self.ctx, self.variant_id, self.controls = ctx, variant_id, controls
        self.reasons = controllers(ctx)
        self.events: list[ControlEvent] = []
        self._last: NetworkState | None = None

    def reset(self, events: list[ControlEvent]) -> None:
        """Start a path from the context's present state, logging into ``events``."""
        self.events = events
        self._last = self._read()

    def observe(self, t: int) -> None:
        """Log what changed in the solve at tick ``t`` (s) since the previous observation."""
        now, last = self._read(), self._last
        assert last is not None, "reset first"
        if now == last:
            return
        changes: list[tuple[str, int | None, float, float]] = []
        for (name, before), (_, after) in zip(last.taps, now.taps, strict=True):
            for w, (x, y) in enumerate(zip(before, after, strict=True), start=1):
                if x != y:  # both rounded to the state's tap decimals
                    changes.append((f"Transformer.{name}", w, x, y))
        for (name, before_steps), (_, after_steps) in zip(last.capacitors, now.capacitors,
                                                         strict=True):  # fmt: skip
            if before_steps != after_steps:
                changes.append((f"Capacitor.{name}", None, sum(before_steps), sum(after_steps)))
        for order, (device, winding, x, y) in enumerate(changes):
            reason = self.reasons.get((device, winding), "")
            self.events.append(ControlEvent(t, order, device, winding, float(x), float(y), reason))
        self._last = now

    @property
    def state(self) -> NetworkState:
        """The control state at the last observation (or reset)."""
        assert self._last is not None, "reset first"
        return self._last

    def _read(self) -> NetworkState:
        return read_state(self.ctx, self.variant_id, "qsts", self.controls)
