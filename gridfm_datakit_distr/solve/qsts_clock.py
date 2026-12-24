"""The event-driven clock of a QSTS live path (B13 D05), opt-in with ``controls.adaptive``.

The fixed clock solves every tick of ``h`` seconds. Between two ticks at which nothing can happen
the network is the same: the row's inputs are held, no queued action is due, so no device moves;
every skipped tick would solve the same equations and its controls would sample the same values.
For the validated devices that sampling only queues, keeps or deletes actions in the engine's
control queue (spike s96: a RegControl arms once per excursion and deletes its action when the
voltage returns; a CapControl folds its dead time into the delay it queues), so the earliest
queued due time is their next possible wake-up. The candidate therefore solves only the mandatory
stops (:func:`next_tick`): the first tick of every input row, the end tick of a reported row, and
the first tick of the grid at or after the earliest queued due time; it reproduces the fixed
clock's events, states and voltages, and integrates each interval's energy over the actual width
of every solved segment. An empty queue certifies an idle interval only for those devices: with
any other enabled control (:func:`adaptive_issues`) the clock is refused.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.scenarios.controls import enabled_controls

__all__ = ["CAPCONTROL_TYPES", "adaptive_issues", "next_tick"]

CAPCONTROL_TYPES = {1: "voltage", 2: "kvar"}
"""``CapControls.Mode`` values validated with the event-driven clock (spike s96); ``time``
(a clock-driven switch) and the untested ``current`` and ``pf`` types are refused."""


def next_tick(t: int, end: int, h: int, due_s: Sequence[float], *, observe_end: bool) -> int:
    """The next tick to solve after tick ``t`` (s) of an input row whose last tick is ``end``,
    on the grid of ``h`` s (B13 D05): the first grid tick at or after the earliest due time of
    ``due_s`` (an action executes in the first solve at or after it), else the row's end tick
    when it is reported (``observe_end``), else ``end + h`` — the next row's first tick: the rest
    of the row would repeat the last solution. Never before ``t + h``; ``end + h`` once ``t`` is
    the end tick."""
    stop = end if observe_end and t < end else end + h
    for due in due_s:
        stop = min(stop, max(t + h, math.ceil(due / h) * h))
    return stop


def adaptive_issues(ctx: DssContext) -> list[str]:
    """Why the event-driven clock cannot certify the idle intervals of the circuit in ``ctx``:
    each enabled control outside the validated set (RegControl not inverse-time nor reversible;
    CapControl of a type in :data:`CAPCONTROL_TYPES`), named. Empty when every control is
    validated."""
    api = ctx.api
    issues = []
    for name in enabled_controls(ctx):
        cls, short = name.split(".", 1)
        if cls.lower() == "regcontrol":
            api.RegControls.Name(short)
            if api.RegControls.IsInverseTime() or api.RegControls.IsReversible():
                issues.append(f"{name}: inverse-time and reversible regulators are not validated")
        elif cls.lower() == "capcontrol":
            api.CapControls.Name(short)
            mode = int(api.CapControls.Mode())
            if mode not in CAPCONTROL_TYPES:
                issues.append(f"{name}: CapControl mode {mode} is not validated (voltage, kvar)")
        else:
            issues.append(f"{name}: no conservative wake-up is known for {cls}")
    return issues
