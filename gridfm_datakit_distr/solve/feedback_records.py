"""The records of a QSTS path with storage.

**Records** (one path ``r``, float64 powers in W and var, energies in J, times in seconds of the
engine clock since the start of the path's warm-up):

- :class:`CommandRecord`, keyed by ``(r, decision, unit)``: what a controller requested, its
  observation, issue, effective and expiry times, the fallback that replaced a failed or refused
  decision, and the command's outcome once the path has ended.
- :class:`ExecutionRecord`, keyed by ``(r, interval, segment, unit)``: one accepted control tick
  of one unit (a *segment* of the output interval ``interval``; None in the warm-up). Requested,
  feasible (after the unit's local limits: what was written and integrated) and delivered (read
  back from the engine at the accepted solve) power, the energy before and after, the bounds
  that overrode the request and the fallback in force.
- :class:`SegmentRecord`, keyed by ``(r, interval, segment)``: the tick's reached control state,
  source power, losses and PV power available and delivered.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "CommandRecord",
    "ExecutionRecord",
    "SegmentRecord",
    "position",
]


@dataclass(frozen=True, slots=True)
class CommandRecord:
    """One requested command and its outcome."""

    r: int
    decision: int
    unit: str
    element_idx: int
    """The unit's ``variants/elements`` index; -1 for a refused command naming another unit."""
    controller: str
    measured: bool
    """The decision's observation was measured (False: the declared initial estimate)."""
    observed_state_id: str | None
    """The control state of the observation; None for an estimate."""
    observation_time_s: float
    issue_time_s: float
    effective_time_s: float
    expiry_time_s: float
    p_w: float
    q_var: float
    fallback: bool
    fallback_reason: str | None
    status: str
    """``executed`` (it governed at least one accepted tick), ``superseded`` (a later command was
    in force over its whole window), ``not_reached`` (the path ended before its effective time)
    or ``refused`` (invalid: replaced by the fallback of its decision)."""
    n_segments: int
    """Accepted ticks it governed."""
    n_overridden: int
    """Of those, the ticks at which a local limit changed it."""


@dataclass(frozen=True, slots=True)
class ExecutionRecord:
    """One accepted tick of one storage unit."""

    r: int
    interval: int | None
    segment: int
    unit: str
    element_idx: int
    start_s: int
    end_s: int
    decision: int | None
    """The decision whose command was in force; None for the baseline policy or no command."""
    controller: str
    p_req_w: float
    q_req_var: float
    p_feasible_w: float
    q_feasible_var: float
    p_delivered_w: float
    q_delivered_var: float
    e_before_j: float
    e_after_j: float
    soc_after: float
    override: str | None
    """The local limits that changed the request, ``+``-joined; None when it held."""
    fallback: bool
    fallback_reason: str | None


@dataclass(frozen=True, slots=True)
class SegmentRecord:
    """One accepted tick of the network."""

    r: int
    interval: int | None
    segment: int
    start_s: int
    end_s: int
    state_id: str
    source_w: float
    """Active power delivered by the sources (negative: export)."""
    losses_w: float
    pv_available_w: float
    pv_w: float


def position(
    end_s: int, warmup_end_s: int, output_step_s: int, step_s: int
) -> tuple[int | None, int]:
    """``(interval, segment)`` of the tick ending at ``end_s``: the output interval ``j`` it
    belongs to (None in the warm-up, which ends at ``warmup_end_s``) and its place in it."""
    if end_s <= warmup_end_s:
        return None, end_s // step_s - 1
    j = (end_s - warmup_end_s - 1) // output_step_s
    return j, (end_s - warmup_end_s - j * output_step_s) // step_s - 1
