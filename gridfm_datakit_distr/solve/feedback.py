"""Causal feedback of storage commands on a QSTS live path (B13 F04-F05).

**Time.** Engine seconds since the start of the path's warm-up. The accepted solve of the tick
ending at ``t`` stands for the interval ``(t - h, t]`` (``h`` the control step), as the interval
energies and inverter timers do. A tick is governed by the command in force at its start
``t - h``.

**Decision instant.** A controller decides at the end of an accepted tick, every
``decision_step_s`` seconds from the end of the warm-up, from a :class:`DecisionContext`: the
last accepted :class:`Observation` (live node voltages, reached control state, source power and
losses, the storage units' energy and delivered power, the PV units' trip flags) and the units it
may command, with their limits. The first decision after the warm-up reads the measured warm-up
endpoint, or a declared initial estimate of the energies (``initial_estimate_j``; required
without a warm-up, which leaves nothing to measure). Inputs of the rows ahead are not part of the
context.

**Command** (:class:`Command`): one unit's ``(P, Q)`` (float64, W and var, positive injected)
with its observation, issue, effective and expiry times, ``observation <= issue <= effective <
expiry``. ``observation <= effective`` is the causal invariant: an end-of-interval measurement
cannot control the interval that produced it, which ends at the observation. A command is in
force for the ticks that start in ``[effective, expiry)`` (:func:`in_force`: the latest issued
wins); a later decision may supersede it, and with none in force the unit holds the declared
fallback, idle ``(0, 0)``, which every unit can always deliver.

**Execution** (:class:`FeedbackLoop`, attached to a :class:`~gridfm_datakit_distr.solve.qsts.
QstsRunner`). Without a controller it only records the baseline. With one, the warm-up runs the
configured baseline policy and every later tick the command in force, resolved by the unit's one
owner (``CommandOwners`` ``storage``: a command for any other unit refuses its decision) through
the unit's local limits (:func:`~gridfm_datakit_distr.scenarios.storage.transition`: ratings,
energy room, apparent power). Generated storage units dispatch active power only on the live
path (their reactive power stays 0, as ``scenarios/der`` records it; the snapshot OPF dispatches
it on the label context): a reactive request is overridden as ``reactive_not_dispatched``. A
controller that raises, or returns a command that is invalid, gets the fallback for its decision
(``fallback_reason`` names why). The feasible command is held through the tick; its delivery is
read back at the accepted solve and checked
(:meth:`~gridfm_datakit_distr.solve.qsts_storage.StorageLoop.check_delivery`), and only then is
the energy integrated, once. A failed solve, a retry, an inner volt-var iteration or an
undelivered command never advances it; a live failure ends the path as any QSTS failure does.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from gridfm_datakit_distr.model.state import NetworkState
from gridfm_datakit_distr.scenarios.storage import StorageLimits, reason_names
from gridfm_datakit_distr.solve.feedback_records import (
    CommandRecord,
    ExecutionRecord,
    SegmentRecord,
    position,
)
from gridfm_datakit_distr.solve.frames import InputFrame

if TYPE_CHECKING:
    from gridfm_datakit_distr.solve.qsts import QstsRunner

__all__ = [
    "IDLE",
    "NO_COMMAND",
    "REACTIVE",
    "Command",
    "Controller",
    "DecisionContext",
    "FeedbackLoop",
    "Observation",
    "idle_commands",
    "in_force",
]

IDLE = "idle"
"""The declared fallback: no active or reactive power."""
NO_COMMAND = "no command in force"
"""Why a unit holds the fallback over a tick that no command governs."""
REACTIVE = "reactive_not_dispatched"
"""The override of a reactive request (module docstring)."""


@dataclass(frozen=True, slots=True, eq=False)
class Observation:
    """What is known of the live path at ``time_s``: measured at an accepted tick, or the declared
    initial estimate (``measured`` False: energies only)."""

    time_s: int
    measured: bool
    energy_j: NDArray[np.float64]
    """Stored energy of each storage unit (J)."""
    p_w: NDArray[np.float64]
    """Active power each unit delivered over the tick ending at ``time_s`` (W; 0 for an
    estimate)."""
    v: NDArray[np.complex128] | None = None
    """Live node voltages (V, model order)."""
    state: NetworkState | None = None
    """The reached control state."""
    source_w: float | None = None
    """Active power delivered by the sources (W, negative when exporting)."""
    losses_w: float | None = None
    pv_tripped: NDArray[np.bool_] | None = None
    """Per PV unit, out of service; None without the local inverter loop."""


@dataclass(frozen=True, slots=True, eq=False)
class DecisionContext:
    """Everything a controller may use at a decision instant."""

    r: int
    decision: int
    issue_time_s: int
    observation: Observation
    units: tuple[str, ...]
    """The storage units it may command (``Generator.<name>``), in the observation's order."""
    limits: StorageLimits
    control_step_s: int
    decision_step_s: int


@dataclass(frozen=True, slots=True)
class Command:
    """One unit's requested ``(P, Q)`` and its times (module docstring); ``ValueError`` when a
    value is not finite or the times are out of order."""

    unit: str
    p_w: float
    q_var: float
    observation_time_s: float
    issue_time_s: float
    effective_time_s: float
    expiry_time_s: float
    controller: str
    fallback: bool = False
    fallback_reason: str | None = None

    def __post_init__(self) -> None:
        values = (self.p_w, self.q_var, self.observation_time_s, self.issue_time_s,
                  self.effective_time_s, self.expiry_time_s)  # fmt: skip
        if not all(math.isfinite(x) for x in values):
            raise ValueError(f"{self.unit}: command values must be finite, got {values}")
        if self.effective_time_s < self.observation_time_s:
            raise ValueError(
                f"{self.unit}: effective at {self.effective_time_s} s, before its observation at "
                f"{self.observation_time_s} s: a measurement cannot control the interval that "
                "produced it"
            )
        if not self.observation_time_s <= self.issue_time_s <= self.effective_time_s:
            raise ValueError(
                f"{self.unit}: times must satisfy observation <= issue <= effective, got "
                f"{self.observation_time_s}, {self.issue_time_s}, {self.effective_time_s} s"
            )
        if self.expiry_time_s <= self.effective_time_s:
            raise ValueError(
                f"{self.unit}: expiry {self.expiry_time_s} s must follow effective "
                f"{self.effective_time_s} s"
            )

    def governs(self, start_s: float) -> bool:
        """Whether a tick starting at ``start_s`` is in this command's window."""
        return self.effective_time_s <= start_s < self.expiry_time_s


def in_force(commands: Sequence[Command], unit: str, start_s: float) -> int | None:
    """The index in ``commands`` (in issue order) of the command governing ``unit`` over a tick
    starting at ``start_s``: the latest issued whose window holds it; None when none does."""
    key = unit.lower()
    for i in range(len(commands) - 1, -1, -1):
        c = commands[i]
        if c.unit.lower() == key and c.governs(start_s):
            return i
    return None


def idle_commands(context: DecisionContext, reason: str) -> list[Command]:
    """The declared fallback of a decision: every unit idle until the next decision."""
    t, seen = context.issue_time_s, context.observation.time_s
    end = t + context.decision_step_s
    return [Command(u, 0.0, 0.0, seen, t, t, end, IDLE, True, reason) for u in context.units]


class Controller(Protocol):
    """A feedback policy: commands for the units of a decision context, from it alone."""

    name: str

    def decide(self, context: DecisionContext) -> Sequence[Command]: ...


@dataclass(slots=True)
class _Issued:
    """A command of the path, with its decision and outcome so far."""

    command: Command
    decision: int
    measured: bool
    state_id: str | None
    """The control state of the decision's observation (None for an estimate)."""
    refused: bool = False
    n_segments: int = 0
    n_overridden: int = 0


@dataclass(slots=True)
class _Tick:
    """The resolution of the tick being solved, per unit."""

    start_s: int
    controller: list[str]
    issued: list[int | None]
    """Index of the command in force in the path's issued commands."""
    fallback: list[str | None]
    """Why the unit holds the fallback; None when it does not."""
    p_req: NDArray[np.float64]
    q_req: NDArray[np.float64]
    e_before: NDArray[np.float64]


class FeedbackLoop:
    """Records the storage units' executions on a runner's live path and, with a controller,
    issues and applies its commands (module docstring). Attaches itself to ``runner``."""

    def __init__(
        self,
        runner: QstsRunner,
        controller: Controller | None = None,
        *,
        decision_step_s: int | None = None,
        initial_estimate_j: ArrayLike | None = None,
    ) -> None:
        storage = runner.storage
        if storage is None:
            raise ValueError(f"{runner.variant_id}: feedback needs placed storage units")
        plan = runner.plan
        self.runner, self.storage, self.controller = runner, storage, controller
        self.h = plan.control_step_s
        self.warmup_end_s = plan.warmup_steps * plan.input_step_s
        self.output_step_s = plan.output_step_s
        self.step = plan.output_step_s if decision_step_s is None else decision_step_s
        if self.step <= 0 or self.step % self.h:
            raise ValueError(
                f"decision_step_s {self.step} must be a positive multiple of the control step "
                f"{self.h} s"
            )
        self.estimate: NDArray[np.float64] | None = None
        if initial_estimate_j is not None:
            self.estimate = storage.limits.check_energy(initial_estimate_j)
        if controller is not None and self.warmup_end_s == 0 and self.estimate is None:
            raise ValueError("without a warm-up the first decision needs initial_estimate_j")
        self.baseline = f"baseline:{storage.spec.policy}"
        self.controller_name = self.baseline if controller is None else controller.name
        self.units = storage.generators
        self.element_idx = [int(x) for x in storage.element_idx]
        for unit in self.units:
            assert runner.owners.owner(unit) == "storage", unit
        runner.feedback = self
        self.r = -1
        """The path being run or last run; -1 before the first."""
        self.executions: list[ExecutionRecord] = []
        self.segments: list[SegmentRecord] = []
        self.commands: list[CommandRecord] = []

    # ------------------------------------------------------------------ path

    def reset(self, r: int) -> None:
        """Start path ``r``: no command, no record; without a warm-up, decide on the estimate."""
        self.r = r
        self.issued: list[_Issued] = []
        self.active: list[int] = []
        """The issued commands not yet expired at the last resolved tick (ticks move forward)."""
        self.decision = 0
        self.executions, self.segments, self.commands = [], [], []
        self.last_start_s = -1
        self.tick: _Tick | None = None
        if self.controller is not None and self.warmup_end_s == 0:
            assert self.estimate is not None
            self._decide(0, self._estimate(0))

    def finish(self) -> None:
        """The path ended: record every command with its outcome (:attr:`commands`)."""
        self.commands = [self._record(x) for x in self.issued]

    # ------------------------------------------------------------------ ticks

    def before_tick(self, start_s: int) -> None:
        """Resolve the request of the tick starting at ``start_s`` into ``storage.request``: the
        baseline policy's in the warm-up or without a controller, else the command in force (the
        idle fallback without one), reactive power overridden."""
        storage, n = self.storage, len(self.units)
        e_before = storage.e.copy()
        if self.controller is None or start_s < self.warmup_end_s:
            self.tick = _Tick(start_s, [self.baseline] * n, [None] * n, [None] * n,
                              storage.request.copy(), np.zeros(n), e_before)  # fmt: skip
            return
        issued = self.issued
        self.active = [i for i in self.active if issued[i].command.expiry_time_s > start_s]
        live = [issued[i].command for i in self.active]
        found = [None if (k := in_force(live, u, start_s)) is None else self.active[k]
                 for u in self.units]  # fmt: skip
        held = [None if i is None else issued[i].command for i in found]
        self.tick = _Tick(
            start_s,
            [IDLE if c is None else c.controller for c in held],
            found,
            [NO_COMMAND if c is None else c.fallback_reason if c.fallback else None for c in held],
            np.array([0.0 if c is None else c.p_w for c in held]),
            np.array([0.0 if c is None else c.q_var for c in held]),
            e_before,
        )
        storage.request = self.tick.p_req.copy()  # reactive power is not dispatched live

    def after_tick(self, end_s: int, frame: InputFrame) -> None:
        """Record the accepted tick ending at ``end_s`` (after its energy was committed), then
        decide when a decision is due."""
        tick, storage, runner = self.tick, self.storage, self.runner
        assert tick is not None, "resolve a tick first"
        assert storage.last is not None, "commit a tick first"
        step, delivered = storage.last, storage.delivered
        interval, segment = position(end_s, self.warmup_end_s, self.output_step_s, self.h)
        for u, unit in enumerate(self.units):
            names = [reason_names(int(step.reasons[u])), REACTIVE if tick.q_req[u] else None]
            override = "+".join(x for x in names if x) or None
            i = tick.issued[u]
            if i is not None:
                self.issued[i].n_segments += 1
                self.issued[i].n_overridden += override is not None
            self.executions.append(ExecutionRecord(
                r=self.r, interval=interval, segment=segment, unit=unit,
                element_idx=self.element_idx[u], start_s=tick.start_s, end_s=end_s,
                decision=None if i is None else self.issued[i].decision,
                controller=tick.controller[u],
                p_req_w=float(tick.p_req[u]), q_req_var=float(tick.q_req[u]),
                p_feasible_w=float(step.p_w[u]), q_feasible_var=float(step.q_var[u]),
                p_delivered_w=float(delivered[u].real), q_delivered_var=float(delivered[u].imag),
                e_before_j=float(tick.e_before[u]), e_after_j=float(step.e_next_j[u]),
                soc_after=float(step.soc_next[u]), override=override,
                fallback=tick.fallback[u] is not None, fallback_reason=tick.fallback[u],
            ))  # fmt: skip
        source_w, losses_w = runner.live.ctx.source_and_losses_w()
        live = runner.live_frame(frame).pv
        self.segments.append(SegmentRecord(
            r=self.r, interval=interval, segment=segment, start_s=tick.start_s, end_s=end_s,
            state_id=runner.observer.state.state_id, source_w=source_w, losses_w=losses_w,
            pv_available_w=0.0 if frame.pv is None else float(np.sum(frame.pv.p_avail_w)),
            pv_w=0.0 if live is None else float(np.sum(live.p_w)),
        ))  # fmt: skip
        self.last_start_s, self.tick = tick.start_s, None
        due = end_s >= self.warmup_end_s and (end_s - self.warmup_end_s) % self.step == 0
        if self.controller is not None and due:
            first = self.decision == 0 and self.estimate is not None
            self._decide(end_s, self._estimate(end_s) if first else self._measure(end_s))

    # ------------------------------------------------------------------ decisions

    def _estimate(self, t: int) -> Observation:
        assert self.estimate is not None
        n = len(self.units)
        return Observation(t, False, self.estimate.copy(), np.zeros(n))

    def _measure(self, t: int) -> Observation:
        """The observation of the accepted tick ending at ``t`` (the engine still holds it)."""
        runner = self.runner
        ctx = runner.live.ctx
        source_w, losses_w = ctx.source_and_losses_w()
        inverter = runner.inverter
        return Observation(
            t, True, self.storage.e.copy(), self.storage.delivered_w(),
            v=ctx.ynode_voltages()[runner.live_wiring.to_model], state=runner.observer.state,
            source_w=source_w, losses_w=losses_w,
            pv_tripped=None if inverter is None else inverter.tripped_flags(),
        )  # fmt: skip

    def _decide(self, t: int, observation: Observation) -> None:
        """One decision at ``t``: the controller's commands, or the fallback with the reason."""
        assert self.controller is not None
        context = DecisionContext(self.r, self.decision, t, observation, self.units,
                                  self.storage.limits, self.h, self.step)  # fmt: skip
        commands: list[Command] = []
        try:
            commands = list(self.controller.decide(context))
            problem = self._invalid(commands, context)
        except Exception as exc:  # a failed planner falls back; the live path goes on
            problem = f"controller failed: {type(exc).__name__}: {exc}"
        seen = (
            observation.measured,
            None if observation.state is None else observation.state.state_id,
        )
        if problem is not None:
            refused = [c for c in commands if isinstance(c, Command)]
            self.issued += [_Issued(c, self.decision, *seen, refused=True) for c in refused]
            commands = idle_commands(context, problem)
        self.active += range(len(self.issued), len(self.issued) + len(commands))
        self.issued += [_Issued(c, self.decision, *seen) for c in commands]
        self.decision += 1

    def _invalid(self, commands: Sequence[Command], context: DecisionContext) -> str | None:
        """Why a decision's commands cannot be applied; None when they can."""
        units = {u.lower() for u in self.units}
        for c in commands:
            if not isinstance(c, Command):
                return f"not a Command: {c!r}"
            if c.unit.lower() not in units:
                owner = self.runner.owners.owner(c.unit)
                return f"{c.unit} is not a storage unit of this path (owner: {owner})"
            if c.issue_time_s != context.issue_time_s:
                return (
                    f"{c.unit}: issued at {c.issue_time_s} s, decided at {context.issue_time_s} s"
                )
            if c.observation_time_s > context.observation.time_s:
                return (
                    f"{c.unit}: observation at {c.observation_time_s} s is later than the last "
                    f"one, {context.observation.time_s} s"
                )
        return None

    def _record(self, x: _Issued) -> CommandRecord:
        c = x.command
        if x.refused:
            status = "refused"
        elif x.n_segments:
            status = "executed"
        elif self.last_start_s < c.effective_time_s:
            status = "not_reached"
        else:
            status = "superseded"
        idx = {u.lower(): i for u, i in zip(self.units, self.element_idx, strict=True)}
        return CommandRecord(
            r=self.r, decision=x.decision, unit=c.unit, element_idx=idx.get(c.unit.lower(), -1),
            controller=c.controller, measured=x.measured, observed_state_id=x.state_id,
            observation_time_s=c.observation_time_s, issue_time_s=c.issue_time_s,
            effective_time_s=c.effective_time_s, expiry_time_s=c.expiry_time_s,
            p_w=c.p_w, q_var=c.q_var, fallback=c.fallback, fallback_reason=c.fallback_reason,
            status=status, n_segments=x.n_segments, n_overridden=x.n_overridden,
        )  # fmt: skip
