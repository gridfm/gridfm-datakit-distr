"""Planned windows on a QSTS path: their periods, their independent verification, their live
replay.

**Window.** ``H`` consecutive outputs ``j0 .. j0 + H - 1`` of a baseline path ``r`` of a
:class:`~gridfm_datakit_distr.solve.qsts.QstsRunner` with generated storage units. Period ``k`` is
output ``j0 + k``: its frozen inputs (loads, source, PV and wind availability, the network's own
units) and the network state the path reached at its end (the recorded end-state approximation),
held over the output step. The window starts at the end of the previous output (the warm-up's for
``j0 = 0``) with the units' energy the path had there (``trajectories/storage``, indexed once per
path by :func:`energy_index`; an energy past a unit's usable range by no more than the float64
ledger's round-off, :func:`~gridfm_datakit_distr.scenarios.storage.float64_tolerance_j`, starts the
plan at that bound, the ledger itself untouched). An output without a reached state or a PF label
leaves the window incomplete: no plan, its reason kept (:func:`window_periods`).

**Plan** (:class:`WindowPlanner`). One coupled horizon over the periods' problems (the label
side's, :meth:`~gridfm_datakit_distr.solve.opf_labeller.OPFLabeller.problem`), kept in a bounded
:class:`~gridfm_datakit_distr.opf.horizon.HorizonCache`; money from a
:class:`~gridfm_datakit_distr.opf.temporal.Tariff`, each period's costs the tie-break terms of the
labeller's preset alone; the storage units' reactive power is held at 0, as the live path
dispatches their active power only. Each period is then verified on the runner's isolated label
context at its frame and state, and the plan's joint checks run outside the solver
(:class:`~gridfm_datakit_distr.opf.plan_verify.PlanVerdict`). Nothing here touches the snapshot
OPF labels of the outputs.

**Replay** (:func:`replay_window`). The runner's live path again from its initial state and
warm-up, the storage units commanded by :class:`PlanController`, each period's planned ``(P, Q)``
from its start for one output step, the controls (taps, capacitors, inverters) free; the path stops
at the window's last output, so nothing after it can change the replay. Without a warm-up the
first decision reads the path's declared initial energies. Reported apart from the frozen
verification (:class:`ReplayOutcome`).
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import islice
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.model.state import NetworkState
from gridfm_datakit_distr.opf.constraints import (
    bounded_lines,
    bounded_transformers,
    line_loadings,
    transformer_loadings,
    voltage_excess_pu,
)
from gridfm_datakit_distr.opf.costs import Costs
from gridfm_datakit_distr.opf.horizon import (
    MAX_CACHED_HORIZONS,
    HorizonCache,
    HorizonResult,
    OPFHorizon,
    devices,
)
from gridfm_datakit_distr.opf.plan import WindowPlan, check_plan, plan_of
from gridfm_datakit_distr.opf.plan_verify import Hold, PlanVerdict, verify_stages
from gridfm_datakit_distr.opf.problem import OPFProblem, SolveInputs
from gridfm_datakit_distr.opf.support import TOLERANCE_PU, FloatArray
from gridfm_datakit_distr.opf.temporal import S_PER_H, Tariff, TemporalInputs, TerminalRule, resolve
from gridfm_datakit_distr.scenarios.controls import apply_state
from gridfm_datakit_distr.scenarios.der import PVDraw
from gridfm_datakit_distr.scenarios.storage import StorageLimits, float64_tolerance_j
from gridfm_datakit_distr.solve.feedback import Command, DecisionContext, FeedbackLoop
from gridfm_datakit_distr.solve.feedback_records import ExecutionRecord
from gridfm_datakit_distr.solve.frames import InputFrame
from gridfm_datakit_distr.solve.qsts_outputs import PathLog

if TYPE_CHECKING:
    from gridfm_datakit_distr.solve.pf_batch import ScenarioOutcome
    from gridfm_datakit_distr.solve.qsts import QstsRunner
    from gridfm_datakit_distr.solve.qsts_opf import QstsOPF
    from gridfm_datakit_distr.solve.qsts_outputs import QstsOutput, QstsPath

EnergyIndex = Mapping[tuple[int, int], float]
"""Each storage unit's energy (J) at the start of each output: ``e_before_j`` by ``(step_idx,
element_idx)`` (:func:`energy_index`)."""

ReplayStatus = Literal["ok", "overridden", "violated", "failed"]
REPLAY_STATUSES: tuple[ReplayStatus, ...] = ("ok", "overridden", "violated", "failed")
"""A live replay's outcome: every command delivered and every observed limit kept (``ok``); a
command clipped or overridden by the units' local limits (``overridden``); a voltage or thermal
limit exceeded at an observed period end (``violated``); the live path failing or ending inside
the window (``failed``). The worst applies."""


def frame_of(o: ScenarioOutcome) -> InputFrame:
    """The input frame an output was labelled with, from its recorded set-points."""

    def unit(
        p_avail: FloatArray | None, p: FloatArray | None, q: FloatArray | None
    ) -> PVDraw | None:
        if p is None or q is None:
            return None
        return PVDraw(p_avail_w=p if p_avail is None else p_avail, p_w=p, q_var=q)

    return InputFrame(
        p_w=o.load_p_w, q_var=o.load_q_var, pv=unit(o.pv_p_avail_w, o.pv_p_w, o.pv_q_var),
        time_s=None, v_src=float(o.source_v_pu), bess=o.bess_p_w, dg=o.dg_p_w,
        u2=float(o.source_u2 or 0.0), u2_angle=o.source_u2_angle_rad,
        wind=unit(o.wind_p_avail_w, o.wind_p_w, o.wind_q_var),
    )  # fmt: skip


def tiebreak_costs(costs: Costs) -> Costs:
    """``costs`` without a price: no ``c1``, no source ``c2``, no export price; the controls'
    ``c2`` and ``cq`` kept (a tariff prices the energy)."""
    c2 = np.array(costs.c2, dtype=np.float64)
    c2[0] = 0.0
    return Costs(c1=np.zeros_like(np.asarray(costs.c1, dtype=np.float64)), c2=c2, cq=costs.cq)


@dataclass(frozen=True, slots=True, eq=False)
class WindowPeriods:
    """The periods of a window on a baseline path (module docstring)."""

    r: int
    j0: int
    inputs: tuple[SolveInputs, ...]
    states: tuple[NetworkState, ...]
    outcomes: tuple[ScenarioOutcome, ...]
    start_s: int
    """The window's start: engine seconds since the path's start, warm-up included."""
    target_s: NDArray[np.int64]
    """Each period's end (engine s)."""
    e0_j: FloatArray
    """The storage units' energy at the start (J), in the problem's order."""

    @property
    def horizon(self) -> int:
        return len(self.inputs)


def energy_index(path: QstsPath) -> EnergyIndex:
    """The :data:`EnergyIndex` of ``path``'s ``trajectories/storage`` rows: build it once per path
    and pass it to every :func:`window_periods` call on that path."""
    return {(row["step_idx"], row["element_idx"]): row["e_before_j"] for row in path.storage}


def ledger_energy(limits: StorageLimits, e_j: FloatArray, n_ticks: int) -> FloatArray:
    """``e_j`` (J), read from a float64 ledger of ``n_ticks`` ticks, on each unit's usable range
    where it lies past it by no more than the ledger's round-off (:func:`~gridfm_datakit_distr.
    scenarios.storage.float64_tolerance_j`); farther past it, unchanged (the planner refuses it).
    A new array: the ledger is never modified."""
    tol = np.array([float64_tolerance_j(n_ticks, float(cap), float(c), float(d))
                    for cap, c, d in zip(limits.e_capacity_j, limits.eta_c, limits.eta_d,
                                         strict=True)])  # fmt: skip
    inside = np.clip(e_j, limits.e_min_j, limits.e_max_j)
    return np.where(np.abs(inside - e_j) <= tol, inside, e_j)


def window_periods(
    runner: QstsRunner,
    opf: QstsOPF,
    path: QstsPath,
    j0: int,
    h: int,
    energy: EnergyIndex | None = None,
) -> WindowPeriods | str:
    """The ``h`` periods from output ``j0`` of ``path``, or why the window is incomplete;
    ``energy``: ``path``'s :func:`energy_index` (None: built here, once per call)."""
    plan, storage = runner.plan, runner.storage
    if storage is None:
        return "no storage units to plan"
    if not (j0 >= 0 and h >= 1 and j0 + h <= len(path.outputs)):
        return f"outputs {j0}..{j0 + h - 1} outside the path's {len(path.outputs)}"
    labeller = opf.labeller
    inputs, states, outcomes = [], [], []
    for j in range(j0, j0 + h):
        out = path.outputs[j]
        o = out.outcome
        if out.state is None or o.pf_status != "converged" or out.label_suppressed:
            return f"output {j}: no PF label ({out.transition}: {o.message})"
        empty = np.zeros(0)
        inputs.append(SolveInputs(
            source_v_pu=o.source_v_pu, load_p_w=o.load_p_w, load_q_var=o.load_q_var,
            pv_p_avail_w=o.pv_p_avail_w if o.pv_p_avail_w is not None else empty,
            pv_s_rated_va=labeller.s_rated_va,
            pv_q_max_var=o.pv_q_max_var if o.pv_q_max_var is not None else empty,
            costs=tiebreak_costs(labeller.costs_of(o.scenario_id)),
            bess_p_w=o.bess_p_w if o.bess_p_w is not None else empty,
            source_u2=o.source_u2, source_u2_angle_rad=o.source_u2_angle_rad,
            wind_p_avail_w=o.wind_p_avail_w if o.wind_p_avail_w is not None else empty,
            wind_s_rated_va=labeller.wind_s_rated_va,
            wind_q_max_var=o.wind_q_max_var if o.wind_q_max_var is not None else empty,
            p_fixed_w=o.native_p_w if o.native_p_w is not None else empty,
            q_fixed_var=o.native_q_var if o.native_q_var is not None else empty,
        ))  # fmt: skip
        states.append(out.state)
        outcomes.append(o)
    first = energy_index(path) if energy is None else energy
    e0 = np.array([first[(j0, int(e))] for e in storage.element_idx], dtype=np.float64)
    n_ticks = (plan.warmup_steps + j0 * plan.rows_per_output) * plan.ticks_per_input_row
    e0 = ledger_energy(storage.limits, e0, n_ticks)
    warmup_end, step = plan.warmup_steps * plan.input_step_s, plan.output_step_s
    start = warmup_end + j0 * step
    target = start + step * np.arange(1, h + 1, dtype=np.int64)
    return WindowPeriods(path.r, j0, tuple(inputs), tuple(states), tuple(outcomes), start,
                         target, e0)  # fmt: skip


@dataclass(frozen=True, slots=True, eq=False)
class PlannedWindow:
    """One window planned and verified, with its timings (s)."""

    periods: WindowPeriods
    temporal: TemporalInputs
    horizon: OPFHorizon
    result: HorizonResult
    plan: WindowPlan
    verdict: PlanVerdict
    t_build_s: float
    """Building or fetching the horizon (its problems and NLP)."""
    t_verify_s: float
    """The stage verification in OpenDSS and the joint checks."""


class WindowPlanner:
    """Plans and verifies windows on one runner's label side, its horizons in a bounded cache."""

    def __init__(self, runner: QstsRunner, opf: QstsOPF, *, size: int = MAX_CACHED_HORIZONS):
        self.runner, self.labeller = runner, opf.labeller
        self.size = size
        self.cache: HorizonCache | None = None
        self._states: dict[str, NetworkState] = {}
        """The current window's states by id: what a problem is built at."""

    def _problem(self, state_id: str, split: bool) -> OPFProblem:
        """The labeller's problem at ``state_id``, its model read on the label context first."""
        state = self._states[state_id]
        apply_state(self.runner.label.ctx, state)
        self.runner.label_evaluator.model_at(state)
        return self.labeller.problem(state_id, split)

    def plan(
        self,
        periods: WindowPeriods,
        tariff: Tariff,
        *,
        terminal: TerminalRule = "cyclic",
        charging: Sequence[Sequence[bool]] | None = None,
        terminal_band_j: tuple[FloatArray, FloatArray] | None = None,
        terminal_value_eur_per_mwh: float | FloatArray | None = None,
    ) -> PlannedWindow:
        """Plan ``periods`` under ``tariff`` and ``terminal`` (``charging``: prescribed modes,
        ``(H, n)``; None: relaxed), then verify the plan (module docstring)."""
        storage = self.runner.storage
        assert storage is not None
        h, step = periods.horizon, float(self.runner.plan.output_step_s)
        # the live path dispatches the units' active power only: a plan it can execute
        limits = replace(storage.limits, q_max_var=np.zeros(storage.limits.n_units))
        temporal = TemporalInputs(
            dt_s=[step] * h, storage=limits, e0_j=periods.e0_j, charging=charging,
            terminal=terminal, terminal_band_j=terminal_band_j,
            terminal_value_eur_per_mwh=terminal_value_eur_per_mwh, tariff=tariff,
        )  # fmt: skip
        prices = resolve(temporal, np.full(h, step / S_PER_H), storage.limits.n_units,
                         len(self.labeller.dg_units)).prices  # fmt: skip
        split = prices is not None and prices.split
        ids = tuple(s.state_id for s in periods.states)
        self._states = {s.state_id: s for s in periods.states}
        t0 = time.perf_counter()
        if self.cache is None:
            p0 = self._problem(ids[0], split)
            self.cache = HorizonCache(self._problem, devices(p0),
                                      zip_objective=self.labeller.zip_objective,
                                      source_power_at=self.labeller.source_power_at,
                                      time_limit_s=self.labeller.time_limit_s,
                                      size=self.size)  # fmt: skip
        horizon = self.cache.horizon(ids, split, [step / S_PER_H] * h, temporal.coupling)
        if tuple(n.lower() for n in horizon.problems[0].bess_names) != tuple(
            g.lower() for g in storage.generators
        ):
            raise ValueError("the OPF's storage units differ from the path's")
        t_build = time.perf_counter() - t0
        result = horizon.solve(periods.inputs, temporal)
        t0 = time.perf_counter()
        plan = plan_of(result, temporal, horizon.problems[0], start_s=periods.start_s,
                       target_s=periods.target_s.astype(np.float64), states=ids,
                       state_ids=ids)  # fmt: skip
        stages = verify_stages(result, [p.bounds for p in horizon.problems],
                               self._hold(periods)) if result.solved else ()  # fmt: skip
        verdict = PlanVerdict(result.status, h, stages, check_plan(plan))
        return PlannedWindow(periods, temporal, horizon, result, plan, verdict, t_build,
                             time.perf_counter() - t0)  # fmt: skip

    def _hold(self, periods: WindowPeriods) -> Hold:
        runner = self.runner

        @contextlib.contextmanager
        def hold(k: int) -> Iterator[DssContext]:
            ctx = runner.label.ctx
            runner.label_evaluator.apply_frame(frame_of(periods.outcomes[k]))
            apply_state(ctx, periods.states[k])
            ctx.command("Set ControlMode=OFF")
            yield ctx

        return hold


class PlanController:
    """Commands each storage unit's planned ``(P, Q)`` of each period of ``plan`` at the
    period's start, in force for that period; nothing outside the window (the loop's idle
    fallback)."""

    def __init__(self, plan: WindowPlan, name: str = "plan") -> None:
        self.name = name
        self.plan = plan
        rules = plan.rules
        starts = np.r_[rules.start_s, rules.target_s[:-1]]
        self._period = {round(float(t)): k for k, t in enumerate(starts)}
        self._units = {u.lower(): i for i, u in enumerate(plan.bess_names)}

    def decide(self, context: DecisionContext) -> list[Command]:
        t = context.issue_time_s
        k = self._period.get(int(t))
        if k is None:
            return []
        end = float(self.plan.rules.target_s[k])
        p, q = self.plan.bess_p_w[k], self.plan.bess_q_var[k]
        seen = context.observation.time_s
        out = []
        for u in context.units:
            i = self._units[u.lower()]
            out.append(Command(u, float(p[i]), float(q[i]), seen, t, t, end, self.name))
        return out


@dataclass(frozen=True, slots=True, eq=False)
class ReplayOutcome:
    """A plan replayed live (module docstring), each finding apart."""

    status: ReplayStatus
    reason: str | None
    changed_periods: tuple[int, ...]
    """The periods whose live state at their end is not the planned one (taps, capacitors)."""
    max_dispatch_gap_va: float
    """Largest ``|S_delivered - S_planned|`` over the window's ticks (VA)."""
    n_overridden: int
    """Unit-ticks whose command the units' local limits or the loop changed."""
    unserved_j: float
    """Planned terminal energy not delivered, summed over the units and ticks (J)."""
    max_energy_gap_j: float
    """Largest gap between the live and the planned energy at a period's end (J)."""
    max_v_excess_pu: float
    """Largest voltage-bound excess at an observed period end (pu; 0 within)."""
    max_loading: float
    """Largest transformer or line loading at an observed period end (1: at its rating)."""
    n_violations: int
    """Observed period ends with a voltage or thermal limit exceeded."""
    executions: tuple[ExecutionRecord, ...]
    """The units' accepted ticks inside the window, each with its command and delivery."""
    t_replay_s: float

    @property
    def replay_ok(self) -> bool:
        return self.status == "ok"


def replay_window(runner: QstsRunner, planned: PlannedWindow) -> ReplayOutcome:
    """Replay ``planned`` on the runner's live path up to the window's last output (module
    docstring); the runner's feedback loop is restored afterwards."""
    periods, plan = planned.periods, planned.plan
    storage, storage_cfg = runner.storage, runner.scenarios.storage
    assert storage is not None
    if periods.j0 != 0 and (storage_cfg is None or storage_cfg.policy != "idle"):
        # a non-idle baseline prefix before j0 would run idle under PlanController alone
        raise ValueError(
            "a live replay starts at the end of the warm-up (j0 = 0) unless storage.policy is idle"
        )
    previous = runner.feedback
    t0 = time.perf_counter()
    # without a warm-up nothing is measured before the first decision: the path's declared start
    estimate = storage.e0[periods.r] if runner.plan.warmup_steps == 0 else None
    loop = FeedbackLoop(runner, PlanController(plan), decision_step_s=runner.plan.output_step_s,
                        initial_estimate_j=estimate)  # fmt: skip
    log = PathLog()
    runner.begin_unit()
    try:  # the outputs up to the window's last: islice never advances the path past it
        outputs = tuple(islice(runner.iter_path(periods.r, log), periods.j0 + periods.horizon))
    finally:
        runner.feedback = previous
    start, end = periods.start_s, int(periods.target_s[-1])
    ex = tuple(e for e in loop.executions if start <= e.start_s < end)
    outcome = _compare(runner, planned, outputs, log.failure, ex)
    return replace(outcome, t_replay_s=time.perf_counter() - t0)


def _compare(
    runner: QstsRunner, planned: PlannedWindow, outputs: Sequence[QstsOutput],
    failure: str | None, ex: tuple[ExecutionRecord, ...],
) -> ReplayOutcome:  # fmt: skip
    """The replay's findings against the plan: ``outputs`` the replayed path's up to the window's
    last, ``failure`` its path-level failure."""
    periods, plan = planned.periods, planned.plan
    units = {u.lower(): i for i, u in enumerate(plan.bess_names)}
    period_of = np.searchsorted(periods.target_s, [e.start_s for e in ex], side="right")
    gap, unserved, overridden, energy = 0.0, 0.0, 0, 0.0
    for e, k in zip(ex, period_of, strict=True):
        u = units[e.unit.lower()]
        p, q = plan.bess_p_w[k, u], plan.bess_q_var[k, u]
        gap = max(gap, abs(complex(e.p_delivered_w - p, e.q_delivered_var - q)))
        unserved += max(abs(p) - abs(e.p_delivered_w), 0.0) * (e.end_s - e.start_s)
        overridden += e.override is not None or e.fallback
        if e.end_s == periods.target_s[k]:
            energy = max(energy, abs(e.e_after_j - plan.e_j[k + 1, u]))
    changed, v_excess, loading, violations, failed = [], 0.0, 0.0, 0, []
    for k in range(periods.horizon):
        out = outputs[periods.j0 + k]
        if out.state is None or out.live_v is None or out.transition != "ok":
            failed.append(f"output {periods.j0 + k}: {out.transition}")
            continue
        if out.state.state_id != plan.state_ids[k]:
            changed.append(k)
        x, worst = _limits(runner, planned, k, out.state, out.live_v)
        v_excess, loading = max(v_excess, x), max(loading, worst)
        violations += not (x <= TOLERANCE_PU and worst <= 1.0 + TOLERANCE_PU)
    status: ReplayStatus = "ok"
    reason = None
    if failed or failure is not None:
        status, reason = "failed", failure or "; ".join(failed)
    elif violations:
        status = "violated"
        reason = f"{violations} period end(s) beyond a limit: {v_excess:.2e} pu, {loading:.4f}"
    elif overridden:
        status, reason = "overridden", f"{overridden} unit-tick(s) overridden"
    return ReplayOutcome(status, reason, tuple(changed), gap, overridden, unserved, energy,
                         v_excess, loading, violations, ex, 0.0)  # fmt: skip


def _limits(
    runner: QstsRunner, planned: PlannedWindow, k: int, state: NetworkState,
    v: NDArray[np.complex128],
) -> tuple[float, float]:  # fmt: skip
    """The live voltages' bound excess (pu) and the worst transformer or line loading at the
    end of period ``k``, the thermal ratings read at the live state's model."""
    bounds = planned.horizon.problems[k].bounds
    apply_state(runner.label.ctx, state)
    model = runner.label_evaluator.model_at(state)
    nominal = bounds.vpn_nominal_v
    excess = voltage_excess_pu(v, bounds.pairs, bounds.vpn_lo_v, bounds.vpn_hi_v, nominal)
    loads = [*transformer_loadings(bounded_transformers(bounds, model), v,
                                   bounds.trafo_thermal_mode).values(),
             *line_loadings(bounded_lines(bounds, model), v).values()]  # fmt: skip
    return float(excess), max(loads, default=0.0)
