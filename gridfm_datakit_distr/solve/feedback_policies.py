"""Deterministic feedback controllers for storage units on a QSTS path (B13 F05).

:class:`ReplayController` re-issues a recorded run's feasible commands, tick by tick: a baseline
replayed through the feedback loop in a separate context reproduces its own path.
:class:`PeakShaving` is a rule-based closed loop on the measured source import.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from gridfm_datakit_distr.solve.feedback import Command, DecisionContext
from gridfm_datakit_distr.solve.feedback_records import ExecutionRecord

__all__ = ["PeakShaving", "ReplayController"]


class ReplayController:
    """At each decision ``t`` (decide every control step), each unit's feasible command of the
    recorded tick starting at ``t`` (what that run wrote and integrated), in force for that tick
    only. A unit without a record at ``t`` gets no command (the loop's idle fallback)."""

    def __init__(self, executions: Sequence[ExecutionRecord], name: str = "replay") -> None:
        self.name = name
        self.table = {(e.r, e.start_s, e.unit.lower()): e for e in executions}

    def decide(self, context: DecisionContext) -> list[Command]:
        t, seen, h = context.issue_time_s, context.observation.time_s, context.control_step_s
        found = [(u, self.table.get((context.r, t, u.lower()))) for u in context.units]
        return [
            Command(u, e.p_feasible_w, e.q_feasible_var, seen, t, t, t + h, self.name)
            for u, e in found
            if e is not None
        ]


@dataclass(frozen=True, slots=True)
class PeakShaving:
    """Holds the measured source import at ``target_w`` (W): the units' total active power moves
    by the measured excess ``source_w - target_w``, shared equally, effective ``delay_s`` after the
    decision and held ``hold_s`` (the decision step when None). On the declared initial estimate
    (no measurement) the units idle. The units' local limits clip what they cannot hold."""

    target_w: float
    delay_s: int = 0
    hold_s: int | None = None
    name: str = "peak_shaving"

    def decide(self, context: DecisionContext) -> list[Command]:
        obs, t, n = context.observation, context.issue_time_s, len(context.units)
        p = np.zeros(n)
        if obs.source_w is not None:
            p[:] = (float(np.sum(obs.p_w)) + obs.source_w - self.target_w) / n
        start = t + self.delay_s
        end = start + (context.decision_step_s if self.hold_s is None else self.hold_s)
        return [
            Command(u, float(x), 0.0, obs.time_s, t, start, end, self.name)
            for u, x in zip(context.units, p, strict=True)
        ]
