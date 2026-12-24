"""Time-dependent local behaviour of the PV inverters on a QSTS path: trip, return to service and
ramp (B13 E01-E02), and the one owner of each unit's command (E04). Engine-free and deterministic.

**State per unit** (:class:`InverterState`): the connection status (``connected``, ``tripped`` or
``reconnecting``: back in service under the return ramp), the time spent above the over-voltage
and below the under-voltage threshold (the trip timers), the time spent within the return band
while tripped (the dwell timer) and the time since the return (the ramp). No filtered
measurement: the state reads the voltages of the accepted solution of each tick. The last applied
``(P, Q)`` and the bound that set ``P`` (:data:`~gridfm_datakit_distr.scenarios.der.LIMITS`, or
``tripped``) are the live loop's (``solve/qsts_inverter.py``).

**Measurement.** :func:`advance` takes, per unit, the highest and the lowest voltage its protection
reads (:meth:`~gridfm_datakit_distr.scenarios.der.VoltageTrip.extremes`): every terminal branch
(phase to neutral on four-wire feeders, phase to ground where the neutral is the ground, phase to
phase for a delta unit, across the two halves of a split-phase service) and, for a wye unit on
several phases, its phase-to-phase pairs, each per unit of that pair's nominal (line-to-neutral,
√3 or 2 times it: :func:`~gridfm_datakit_distr.model.pairs.branch_nominal_v`). A unit is above
when its highest voltage is strictly above ``ov_pu``, below when its lowest is strictly below
``uv_pu``, within the return band when every voltage it reads lies in
``[reconnect_v_min_pu, reconnect_v_max_pu]`` (edges included).

**Clock.** One call per accepted tick of ``dt_s`` seconds; the solution of a tick stands for the
``dt_s`` seconds that end at it (as the interval energies do), so a timer gains ``dt_s`` for each
accepted tick in its condition and restarts at 0 on the first tick out of it. A decision taken on
the solution of tick ``t`` applies from tick ``t + dt_s``: a unit trips once its timer reaches its
delay (``delay_s`` rounded up to whole ticks, at least one), returns once its dwell reaches
``reconnect_delay_s``, and ``s`` seconds after its return its active power is capped at
``min(1, s / ramp_s)`` of its rating (:func:`p_ceiling`), becoming ``connected`` at ``s >=
ramp_s``. A tripped unit injects nothing. The return band lies strictly inside the trip
thresholds (validated by the config): that is the only hysteresis.

**Command owners.** :class:`CommandOwners` gives every controllable unit exactly one writer of its
``(P, Q)`` on the live context: the input frame (``input``) or the local inverter loop
(``local``); a second claim is refused. The local loop resolves the command in a fixed order:
available power, rating, volt-watt ceiling, return ramp, then the reactive mode at that active
power (active power priority), then protection (a tripped unit's command is 0).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.config.temporal import QstsInverter

__all__ = [
    "CONNECTED",
    "RECONNECTING",
    "STATUS",
    "TRIPPED",
    "CommandOwners",
    "InverterState",
    "Transition",
    "TripSettings",
    "advance",
    "p_ceiling",
]

TRIPPED, RECONNECTING, CONNECTED = 0, 1, 2
STATUS = ("tripped", "reconnecting", "connected")
"""Name of each status code (``trajectories/events.before``, ``after`` of an inverter)."""


@dataclass(frozen=True, slots=True)
class TripSettings:
    """A variant's trip thresholds (pu, ``pv.trip`` drawn per variant) with the QSTS timing
    (``scenarios.inverter``): delays and ramp in seconds."""

    ov_pu: float
    uv_pu: float
    ov_delay_s: float
    uv_delay_s: float
    reconnect_v_min_pu: float
    reconnect_v_max_pu: float
    reconnect_delay_s: float
    ramp_s: float

    def __post_init__(self) -> None:
        values = [getattr(self, f) for f in self.__dataclass_fields__]
        if not all(math.isfinite(x) for x in values):
            raise ValueError(f"non-finite trip settings: {self}")
        if min(self.ov_delay_s, self.uv_delay_s, self.reconnect_delay_s, self.ramp_s) < 0:
            raise ValueError(f"negative delay or ramp: {self}")
        if not self.uv_pu < self.reconnect_v_min_pu < self.reconnect_v_max_pu < self.ov_pu:
            raise ValueError(f"the return band must lie strictly inside the thresholds: {self}")

    @classmethod
    def of(cls, thresholds: tuple[float, float], timing: QstsInverter) -> TripSettings:
        """The settings of a variant's ``(ov_pu, uv_pu)`` under ``timing``."""
        return cls(
            ov_pu=thresholds[0],
            uv_pu=thresholds[1],
            ov_delay_s=timing.ov_delay_s,
            uv_delay_s=timing.uv_delay_s,
            reconnect_v_min_pu=timing.reconnect_v_min_pu,
            reconnect_v_max_pu=timing.reconnect_v_max_pu,
            reconnect_delay_s=timing.reconnect_delay_s,
            ramp_s=timing.ramp_s,
        )


@dataclass(frozen=True, slots=True, eq=False)
class InverterState:
    """The state of a variant's PV units at the start of a tick (times in s)."""

    status: NDArray[np.int8]
    over_s: NDArray[np.float64]
    """Time above the over-voltage threshold, while in service."""
    under_s: NDArray[np.float64]
    """Time below the under-voltage threshold, while in service."""
    dwell_s: NDArray[np.float64]
    """Time within the return band without a break, while tripped."""
    ramp_s: NDArray[np.float64]
    """Time since the return at this tick, while ``reconnecting``."""

    @classmethod
    def connected(cls, n: int) -> InverterState:
        """``n`` units in service, every timer at 0: the start of a path."""
        zeros = np.zeros(n)
        return cls(np.full(n, CONNECTED, dtype=np.int8), zeros, zeros, zeros, zeros)

    @property
    def tripped(self) -> NDArray[np.bool_]:
        out: NDArray[np.bool_] = self.status == TRIPPED
        return out


@dataclass(frozen=True, slots=True)
class Transition:
    """A unit whose status changed at an accepted tick."""

    unit: int
    before: int
    after: int
    reason: str
    """``trip_ov``, ``trip_uv`` (both, space-separated, when both delays are reached),
    ``reconnect`` or ``ramp_done``."""


def advance(
    state: InverterState,
    settings: TripSettings,
    v_max_pu: NDArray[np.float64],
    v_min_pu: NDArray[np.float64],
    dt_s: float,
) -> tuple[InverterState, list[Transition]]:
    """The state for the next tick after an accepted tick of ``dt_s`` seconds whose solution gave
    each unit the extreme voltages ``v_max_pu``, ``v_min_pu`` (pu), and the status changes, in
    unit order. ``ValueError`` on a non-finite voltage or a non-positive ``dt_s``."""
    if not (math.isfinite(dt_s) and dt_s > 0):
        raise ValueError(f"dt_s must be finite and positive, got {dt_s}")
    if not (np.isfinite(v_max_pu).all() and np.isfinite(v_min_pu).all()):
        raise ValueError("non-finite inverter voltage")
    s, status = settings, state.status
    serving = status != TRIPPED
    above, below = serving & (v_max_pu > s.ov_pu), serving & (v_min_pu < s.uv_pu)
    over = np.where(above, state.over_s + dt_s, 0.0)
    under = np.where(below, state.under_s + dt_s, 0.0)
    trip_ov, trip_uv = above & (over >= s.ov_delay_s), below & (under >= s.uv_delay_s)
    trips = trip_ov | trip_uv
    in_band = ~serving & (v_min_pu >= s.reconnect_v_min_pu) & (v_max_pu <= s.reconnect_v_max_pu)
    dwell = np.where(in_band, state.dwell_s + dt_s, 0.0)
    back = in_band & (dwell >= s.reconnect_delay_s)
    ramping = status == RECONNECTING
    ramp = np.where(ramping, state.ramp_s + dt_s, 0.0)
    ramp = np.where(back, dt_s, ramp)  # returned at this tick: dt_s into the ramp at the next
    done = ((ramping & ~trips) | back) & (ramp >= s.ramp_s)
    new = status.copy()
    new[trips] = TRIPPED
    new[back] = RECONNECTING
    new[done] = CONNECTED
    nxt = InverterState(  # a timer runs only in the status it belongs to
        status=new,
        over_s=np.where(new != TRIPPED, over, 0.0),
        under_s=np.where(new != TRIPPED, under, 0.0),
        dwell_s=np.where(new == TRIPPED, dwell, 0.0),
        ramp_s=np.where(new == RECONNECTING, ramp, 0.0),
    )
    changes = []
    for i in np.flatnonzero(new != status):
        if trips[i]:
            reason = " ".join(r for r, hit in (("trip_ov", trip_ov[i]), ("trip_uv", trip_uv[i]))
                              if hit)  # fmt: skip
        else:
            reason = "reconnect" if back[i] else "ramp_done"
        changes.append(Transition(int(i), int(status[i]), int(new[i]), reason))
    return nxt, changes


def p_ceiling(
    state: InverterState, settings: TripSettings, rated: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Each unit's cap on active power (W) at the tick ``state`` applies to: 0 tripped,
    ``min(1, ramp_s / settings.ramp_s)`` of its rating ``rated`` (VA) while reconnecting,
    unbounded when connected."""
    out = np.full(rated.shape, np.inf)
    ramping = state.status == RECONNECTING
    if ramping.any():  # settings.ramp_s > 0 here: a zero ramp returns straight to connected
        out[ramping] = rated[ramping] * np.minimum(1.0, state.ramp_s[ramping] / settings.ramp_s)
    out[state.status == TRIPPED] = 0.0
    return out


class CommandOwners:
    """The one writer of each controllable unit's ``(P, Q)`` command on the live context (B13 E04):
    ``input`` (the input frame's set-point) or ``local`` (the inverter loop); a later stage can add
    a central owner whose target the local loop resolves. Names are case-insensitive."""

    def __init__(self) -> None:
        self._owner: dict[str, str] = {}

    def claim(self, units: Iterable[str], owner: str) -> None:
        """Give ``units`` to ``owner``; ``ValueError`` naming the unit and both owners when one
        already has an owner (a duplicate writer)."""
        for unit in units:
            key = unit.lower()
            if key in self._owner:
                raise ValueError(
                    f"{unit}: its command is written by both {self._owner[key]} and {owner}"
                )
            self._owner[key] = owner

    def owner(self, unit: str) -> str | None:
        """The writer of ``unit``; None when unowned (never written on the live context)."""
        return self._owner.get(unit.lower())
