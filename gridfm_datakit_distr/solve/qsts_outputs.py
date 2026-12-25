"""The outputs of a QSTS trajectory: their records and scenario outcomes (B13 A09-A10, D02).

:class:`QstsOutput` is one reported output, :class:`QstsPath` one trajectory, :class:`PathLog`
what a streamed trajectory learns about itself (failure, input digest, drivers). The outcome
builders turn an observation, a live divergence or an unreachable output into the
:class:`~gridfm_datakit_distr.solve.pf_batch.ScenarioOutcome` the writer stores, with the
frame's loads, units and source recorded as a snapshot scenario's
(:func:`~gridfm_datakit_distr.solve.pf_batch.frame_draws`).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.model.seeds import trajectory_path_seed
from gridfm_datakit_distr.model.state import NetworkState
from gridfm_datakit_distr.model.trajectory import TrajectoryPoint
from gridfm_datakit_distr.opf.support import TOLERANCE_PU
from gridfm_datakit_distr.scenarios.drivers import PathDrivers
from gridfm_datakit_distr.solve.frames import InputFrame
from gridfm_datakit_distr.solve.frozen import FrozenLabel, native_outputs_of
from gridfm_datakit_distr.solve.pf_batch import (
    OPFInputs,
    PFResult,
    PFStatus,
    ScenarioDraws,
    ScenarioOutcome,
    frame_draws,
    frame_opf_inputs,
)
from gridfm_datakit_distr.solve.qsts_events import ControlEvent

if TYPE_CHECKING:
    from gridfm_datakit_distr.solve.qsts import QstsRunner

Transition = Literal["ok", "verification_failed", "diverged", "unreachable"]
"""How the live path reached an output (``scenario_meta.transition_status``)."""


@dataclass(frozen=True, slots=True, eq=False)
class QstsOutput:
    """One reported output of a QSTS path (B13 A07-A10)."""

    point: TrajectoryPoint
    """The output's full time-contract mapping."""
    outcome: ScenarioOutcome
    """The scenario outcome (origin ``qsts`` when a state was reached)."""
    state: NetworkState | None
    """The reached control state; None when the live step failed, the output is unreachable or
    the state could not be rebuilt for storage after a label failure."""
    live_v: NDArray[np.complex128] | None
    """The live context's node voltages (V, model order) at the observation."""
    clock: tuple[int, int] | None
    """The live engine clock (hour, second) at the observation."""
    frozen_gap_pu: float | None
    """The live-vs-frozen voltage gap (pu, conventional-zone rules) when both solved."""
    label_suppressed: bool = False
    """The frozen label was suppressed (verification error or label failure): no result is
    presented as verified."""
    transition: Transition = "ok"
    """How the live path reached this output: ``ok`` (a state was reached),
    ``verification_failed`` (reached, but its frozen label disagrees with it), ``diverged`` (the
    live step failed: no state) or ``unreachable`` (the path ended before it)."""
    energy_j: tuple[float, float] | None = None
    """The live path's active energies over the output's interval (J): delivered by the source
    and lost in the network, each the sum over its control ticks of the end-of-tick power times
    the tick; None unless the whole interval was solved."""


@dataclass(frozen=True, slots=True, eq=False)
class QstsPath:
    """The result of one trajectory (B13 A07-A10)."""

    r: int
    outputs: tuple[QstsOutput, ...]
    failure: str | None = None
    """The path-level failure (warm-up or live divergence), with its tick."""
    quarantined: bool = False
    """A frozen label disagreed with the live state: the affected labels are suppressed."""
    source_digest: str = ""
    """SHA-256 of the input frames the path consumed (:class:`PathLog`)."""
    events: tuple[ControlEvent, ...] = ()
    """The control actions of the live path, warm-up included (:class:`PathLog`)."""
    live_solves: int = 0
    """The ticks the live context solved (every tick on the fixed clock)."""
    storage: tuple[dict[str, Any], ...] = ()
    """The storage units' interval records, warm-up first (:class:`PathLog`)."""


@dataclass(slots=True)
class PathLog:
    """What :meth:`QstsRunner.iter_path` learns about its path while it streams the outputs."""

    failure: str | None = None
    """The path-level failure (warm-up or live divergence), with its tick."""
    digest: Any = field(default_factory=hashlib.sha256)
    """SHA-256 over every consumed input frame (source row, P, Q, source voltage; then, when
    present, the source unbalance and the PV and wind set-points), warm-up included, in
    consumption order."""
    drivers: PathDrivers | None = None
    """The path's drivers (their clipping counters and synthetic solar day), once it started."""
    events: list[ControlEvent] = field(default_factory=list)
    """The end-of-tick control actions of the live path, warm-up included (B13 D04)."""
    storage: list[dict[str, Any]] = field(default_factory=list)
    """One ``trajectories/storage`` row per storage unit and closed interval (the warm-up, then
    each reached output), without the path's identity (B13 F03)."""
    timings: dict[str, float] = field(
        default_factory=lambda: {"live_solve_s": 0.0, "label_solve_s": 0.0, "live_solves": 0}
    )
    """Wall time (s) in live tick solves and frozen label solves, and the live ticks solved."""


def base_outcome(runner: QstsRunner, point: TrajectoryPoint) -> dict[str, Any]:
    """The identity fields every output of the runner's variant shares."""
    return {
        "scenario_id": runner.plan.scenario_key(runner.i, runner.k, point.r, point.j),
        "network_id": runner.network_id,
        "variant_id": runner.variant_id,
        "seed": trajectory_path_seed(runner.seed, runner.net, runner.k, point.r),
    }


def _draws(
    runner: QstsRunner,
    point: TrajectoryPoint,
    frame: InputFrame,
    pv_tripped: NDArray[np.bool_] | None = None,
) -> ScenarioDraws:
    return frame_draws(
        frame,
        profile_source=runner.provider_name,
        profile_time_s=point.profile_time_s,
        der_penetration=runner.der_penetration,
        pv_tripped=pv_tripped,
    )


def observed_output(
    runner: QstsRunner,
    point: TrajectoryPoint,
    frame: InputFrame,
    state: NetworkState | None,
    live_v: NDArray[np.complex128],
    clock: tuple[int, int],
    label: FrozenLabel | None,
    gap: float | None,
    note: str | None,
    label_failed: bool = False,
    *,
    energy_j: tuple[float, float] | None = None,
) -> QstsOutput:
    """The scenario outcome of one observation (B13 A09), with its interval's energies; ``state``
    None when the reached state could not be stored (a failed label only)."""
    status: PFStatus = "error"
    v: NDArray[np.complex128] | None = None
    n_off = 0
    iterations = 0
    rel: float | None = None
    message = note
    suppressed = label_failed or note is not None
    native_p = native_q = None
    # the PV units out at the observed tick (the frame carries their applied set-points)
    tripped = None if runner.inverter is None else runner.inverter.tripped_flags()
    if label is not None:
        iterations = label.status.iterations
        rel = label.residual_rel
        if label.report is not None:
            n_off = len(label.report.off)
        if note is not None:
            message = note  # verified disagreement: the label is suppressed
        elif not label.status.converged:
            status, message = "not_converged", "frozen label solve did not converge"
            suppressed = True
        elif label.report is None or not label.report.passes():
            status, message = "off_setpoint", "frozen label solve is off its setpoints"
            suppressed = True
        else:
            status, v = "converged", label.v
        if label.status.converged:
            native_p, native_q = native_outputs_of(runner.label.ctx, runner.native_label)
    outcome = ScenarioOutcome(
        **base_outcome(runner, point),
        draws=_draws(runner, point, frame, tripped),
        pf=PFResult(
            pf_status=status,
            state_id=None if state is None else state.state_id,
            origin=None if state is None else "qsts",
            n_off_setpoint=n_off,
            pf_iterations=iterations,
            residual_rel=rel,
            message=message,
            v=v,
        ),
        opf_inputs=frame_opf_inputs(frame, native_p, native_q),
    )
    # a note with a label is the verified disagreement of the label with the live state
    failed = label is not None and note is not None
    transition: Transition = "verification_failed" if failed else "ok"
    return QstsOutput(point, outcome, state, live_v, clock, gap, suppressed, transition, energy_j)


def diverged_output(
    runner: QstsRunner, point: TrajectoryPoint, frame: InputFrame | None, message: str
) -> QstsOutput:
    """The output whose live step diverged: no state or voltage; its inputs are kept when the
    failing row is the observed one (``frame``), else none are recorded (the observed row was
    never consumed)."""
    if frame is None:
        draws = ScenarioDraws(
            profile_source=runner.provider_name,
            profile_time_s=point.profile_time_s,
            inputs_drawn=False,
        )
    else:
        draws = _draws(runner, point, frame)
    outcome = ScenarioOutcome(
        **base_outcome(runner, point),
        draws=draws,
        pf=PFResult(pf_status="not_converged", message=message),
        opf_inputs=OPFInputs(),
    )
    return QstsOutput(point, outcome, None, None, None, None, True, "diverged")


def unreachable_output(runner: QstsRunner, point: TrajectoryPoint, cause: str) -> QstsOutput:
    """An output the path never reached: planned id and time, no fabricated state."""
    outcome = ScenarioOutcome(
        **base_outcome(runner, point),
        draws=ScenarioDraws(
            profile_source=runner.provider_name,
            profile_time_s=point.profile_time_s,
            inputs_drawn=False,
        ),
        pf=PFResult(pf_status="error", message=f"unreachable: {cause}"),
        opf_inputs=OPFInputs(),
    )
    return QstsOutput(point, outcome, None, None, None, None, True, "unreachable")


def verification_note(runner: QstsRunner, gap: float) -> str | None:
    """The explicit verification error when the frozen label disagrees with the live state
    (voltage gap ``gap`` beyond the existing tolerance, or a native injection that cannot be
    reproduced); None when the label is verified. A gap that is not a number fails."""
    if not gap <= TOLERANCE_PU:
        return (
            f"frozen label disagrees with the live state: voltage gap {gap:.3e} pu "
            f"exceeds {TOLERANCE_PU:.0e} pu"
        )
    if not runner.native_live.units:
        return None
    p_live, q_live = native_outputs_of(runner.live.ctx, runner.native_live)
    p_label, q_label = native_outputs_of(runner.label.ctx, runner.native_label)
    if p_live is None or q_live is None or p_label is None or q_label is None:
        return None
    scale = max(1.0, float(np.max(np.abs(p_live))), float(np.max(np.abs(q_live))))
    dp = float(np.max(np.abs(p_live - p_label))) if p_live.size else 0.0
    dq = float(np.max(np.abs(q_live - q_label))) if q_live.size else 0.0
    if max(dp, dq) > 1e-6 * scale:
        return (
            "frozen label disagrees with the live state: a native unit's "
            f"injection differs by {max(dp, dq):.3e} W/var"
        )
    return None
