"""The records of a QSTS path with storage and the paired comparison of two runs (B13 F06).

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

**Pairing** (:func:`paired_summary`). Two :class:`RunRecord` of the same path pair when they
share the exogenous-input identity (:func:`exogenous_id`: the config without execution-only
settings, network, variant and path; the inputs, initial energies and equipment are therefore
the same) under distinct run identities. They are compared on the output intervals both runs
reached; every other interval is reported as missing, with its exposure in seconds, never
dropped.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from gridfm_datakit_distr.io.manifest import config_hash
from gridfm_datakit_distr.opf.support import voltage_excess, vpn_bounds

if TYPE_CHECKING:
    from gridfm_datakit_distr.solve.qsts import QstsRunner
    from gridfm_datakit_distr.solve.qsts_outputs import QstsPath

__all__ = [
    "CommandRecord",
    "ExecutionRecord",
    "PairedSummary",
    "RunRecord",
    "SegmentRecord",
    "exogenous_id",
    "paired_summary",
    "position",
    "run_record",
]

REACHED = ("ok", "verification_failed")
"""Output transitions at which the live path reached a state (a suppressed label still leaves a
valid live path)."""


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


def exogenous_id(runner: QstsRunner, r: int) -> str:
    """SHA-256 of path ``r``'s exogenous inputs: the runner's config without execution-only
    settings (inputs, initial energies, equipment, baseline policy), network, variant and ``r``.
    A controller attached to the runner is not part of the config, so a baseline and a controlled
    run of the same config share it."""
    content = [config_hash(runner.config.model_dump(mode="json")), runner.network_id,
               runner.variant_id, r]  # fmt: skip
    return hashlib.sha256(json.dumps(content).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True, eq=False)
class RunRecord:
    """One run of one path, with the records of its feedback loop."""

    run_id: str
    exogenous_id: str
    controller: str
    path: QstsPath
    commands: tuple[CommandRecord, ...]
    executions: tuple[ExecutionRecord, ...]
    segments: tuple[SegmentRecord, ...]
    warmup_end_s: int
    output_step_s: int
    voltage_excess_pu: tuple[float | None, ...]
    """Per output, the largest excess of a bounded voltage pair over ``networks.voltage_limits``
    (pu of its nominal) at the observation; None where no state was reached."""


def run_record(runner: QstsRunner, path: QstsPath, run_id: str) -> RunRecord:
    """The record of ``path``, just run by ``runner`` with its feedback loop attached."""
    loop = runner.feedback
    if loop is None or loop.r != path.r:
        raise ValueError(f"run {run_id}: path {path.r} was not run with a feedback loop")
    limits = runner.config.networks.voltage_limits
    nev = limits.resolved_v_nev_max_v()
    pairs, lo, hi = vpn_bounds(runner.model, limits.vmin_pu, limits.vmax_pu, nev)
    excess = tuple(
        None if o.live_v is None else voltage_excess(runner.model, o.live_v, pairs, lo, hi)
        for o in path.outputs
    )
    plan = runner.plan
    return RunRecord(
        run_id=run_id,
        exogenous_id=exogenous_id(runner, path.r),
        controller=loop.controller_name,
        path=path,
        commands=tuple(loop.commands),
        executions=tuple(loop.executions),
        segments=tuple(loop.segments),
        warmup_end_s=plan.warmup_steps * plan.input_step_s,
        output_step_s=plan.output_step_s,
        voltage_excess_pu=excess,
    )


@dataclass(frozen=True, slots=True)
class PairedSummary:
    """A baseline and a controlled run compared on the output intervals both reached."""

    exogenous_id: str
    run_ids: tuple[str, str]
    matched_steps: tuple[int, ...]
    missing_steps: tuple[tuple[int, ...], tuple[int, ...]]
    """The output steps each run (baseline, controlled) did not reach."""
    missing_exposure_s: float
    """Duration of the output intervals left out of the comparison (s)."""
    metrics: dict[str, tuple[float, float, float]]
    """Per quantity over the matched intervals: baseline, controlled and their difference
    (controlled - baseline). Energies in J, counts as floats."""


def _metrics(run: RunRecord, matched: set[int]) -> dict[str, float]:
    dt = np.array([e.end_s - e.start_s for e in run.executions if e.interval in matched], float)
    p = np.array([e.p_feasible_w for e in run.executions if e.interval in matched], float)
    seg = [s for s in run.segments if s.interval in matched]
    width = np.array([s.end_s - s.start_s for s in seg], float)
    source = np.array([s.source_w for s in seg], float)
    curtailed = np.array([s.pv_available_w - s.pv_w for s in seg], float)
    moves = {"Transformer.": 0, "Capacitor.": 0}
    for e in run.path.events:
        j, _ = position(e.engine_time_s, run.warmup_end_s, run.output_step_s, 1)
        if j in matched:
            for prefix in moves:
                moves[prefix] += e.device.startswith(prefix)
    excess = [x for j, x in enumerate(run.voltage_excess_pu) if j in matched and x is not None]
    executed = [e for e in run.executions if e.interval in matched]
    return {
        "storage_charge_j": float(np.sum(dt * np.maximum(-p, 0.0))),
        "storage_discharge_j": float(np.sum(dt * np.maximum(p, 0.0))),
        "pv_curtailment_j": float(np.sum(width * curtailed)),
        "source_import_j": float(np.sum(width * np.maximum(source, 0.0))),
        "source_export_j": float(np.sum(width * np.maximum(-source, 0.0))),
        "losses_j": float(np.sum(width * np.array([s.losses_w for s in seg], float))),
        "tap_moves": float(moves["Transformer."]),
        "capacitor_moves": float(moves["Capacitor."]),
        "voltage_violations": float(sum(x > 0 for x in excess)),
        "max_voltage_excess_pu": max(excess, default=0.0),
        "overridden_segments": float(sum(e.override is not None for e in executed)),
        "fallback_segments": float(sum(e.fallback for e in executed)),
    }


def paired_summary(baseline: RunRecord, controlled: RunRecord) -> PairedSummary:
    """Compare ``controlled`` with ``baseline`` on the intervals both reached (module docstring);
    ``ValueError`` unless they share the exogenous-input identity, the path and the output step
    under distinct run identities, or when both completed with different consumed inputs."""
    a, b = baseline, controlled
    if a.exogenous_id != b.exogenous_id:
        raise ValueError(f"runs {a.run_id} and {b.run_id} have different exogenous inputs")
    if a.run_id == b.run_id:
        raise ValueError(f"both runs are {a.run_id}: a pair needs two run identities")
    if (a.path.r, a.output_step_s, len(a.path.outputs)) != (
        b.path.r,
        b.output_step_s,
        len(b.path.outputs),
    ):
        raise ValueError(f"runs {a.run_id} and {b.run_id} are not the same path")
    complete = a.path.failure is None and b.path.failure is None
    if complete and a.path.source_digest != b.path.source_digest:
        raise ValueError(f"runs {a.run_id} and {b.run_id} consumed different input frames")
    reached = [{o.point.j for o in run.path.outputs if o.transition in REACHED} for run in (a, b)]
    steps = [o.point.j for o in a.path.outputs]
    matched = reached[0] & reached[1]
    missing = tuple(tuple(j for j in steps if j not in got) for got in reached)
    ma, mb = _metrics(a, matched), _metrics(b, matched)
    return PairedSummary(
        exogenous_id=a.exogenous_id,
        run_ids=(a.run_id, b.run_id),
        matched_steps=tuple(sorted(matched)),
        missing_steps=(missing[0], missing[1]),
        missing_exposure_s=float((len(steps) - len(matched)) * a.output_step_s),
        metrics={k: (ma[k], mb[k], mb[k] - ma[k]) for k in ma},
    )
