"""Controller experiments on a QSTS path with storage: two controllers, run records and pairing.

None of this is used by the library; the tests drive :class:`~gridfm_datakit_distr.solve.
feedback.FeedbackLoop` with it.

:class:`ReplayController` re-issues a recorded run's feasible commands, tick by tick: a baseline
replayed through the feedback loop in a separate context reproduces its own path.
:class:`PeakShaving` is a rule-based closed loop on the measured source import.

**Pairing** (:func:`paired_summary`). Two :class:`RunRecord` of the same path pair when they
share the exogenous-input identity (:func:`exogenous_id`: the config without execution-only
settings, network, variant and path; the inputs, initial energies and equipment are therefore
the same) under distinct run identities. They are compared on the output intervals both runs
reached; every other interval is reported as missing, with its exposure in seconds, never
dropped. Powers in W and var, energies in J, times in seconds of the engine clock.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from gridfm_datakit_distr.io.manifest import config_hash
from gridfm_datakit_distr.opf.support import voltage_excess, vpn_bounds
from gridfm_datakit_distr.solve.feedback import Command, DecisionContext
from gridfm_datakit_distr.solve.feedback_records import (
    CommandRecord,
    ExecutionRecord,
    SegmentRecord,
    position,
)
from gridfm_datakit_distr.solve.qsts import QstsRunner
from gridfm_datakit_distr.solve.qsts_outputs import QstsPath

REACHED = ("ok", "verification_failed")
"""Output transitions at which the live path reached a state (a suppressed label still leaves a
valid live path)."""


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
