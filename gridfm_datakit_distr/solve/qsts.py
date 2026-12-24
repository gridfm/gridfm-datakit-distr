"""The in-memory QSTS runner of one variant (B13 A07-A10).

A :class:`QstsRunner` compiles the same variant edit script into a **live context** and an
**isolated label context** (:func:`check_context_equivalence` verifies they match), then runs
each trajectory on the live context with an external fixed-step clock: ``Mode=Snap`` with
``ControlMode=TIME``, the integer hour/second set before every tick solve (B13 A08). Each
source row holds its input for ticks ``1..d/h``; the end-tick solve processes the control
actions due at that tick before the observation is read, and the next row is installed only
after the current observation is logged (the s91 boundary convention). Queued actions are
retained across input boundaries — ``Set Mode=Snap`` is issued once per path reset, never
inside the tick loop, because it resets the clock (spike s94, SQ1-SQ2).

Every observation is labelled on the isolated label context with the controls OFF
(:class:`~gridfm_datakit_distr.solve.frozen.FrozenLabelEvaluator`): the reached
:class:`~gridfm_datakit_distr.model.state.NetworkState` (origin ``qsts``) and the input frame
are applied there, and the frozen voltages are compared with the live ones under the
conventional-zone rules at the existing tolerance (:data:`TOLERANCE_PU`). A disagreement is an
explicit verification error and suppresses the affected label; the live context is never
disturbed by a label failure (B13 A09, failure handling).

Q1A scope, refused with the offending element named: placed DER units, a source unbalance,
native ``Storage`` units (refused at construction) and ``InvControl`` controls (refused at
compile: the extractor names the unsupported element) — native dynamic elements whose
injection cannot be reproduced exactly — and input providers without indexed reads. Static
reset, load ramp and tap jitter are snapshot controls and are not part of this path at all.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.config.schema import GenerationConfig, QstsScenarios
from gridfm_datakit_distr.engine.context import DssError
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.ground import conventional_zones
from gridfm_datakit_distr.model.seeds import (
    network_key,
    trajectory_input_rng,
    trajectory_path_seed,
)
from gridfm_datakit_distr.model.state import NetworkState
from gridfm_datakit_distr.model.trajectory import TrajectoryPoint
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import LoadedNetwork, customers_of, load_network
from gridfm_datakit_distr.opf.support import TOLERANCE_PU
from gridfm_datakit_distr.opf.verify import voltage_gap
from gridfm_datakit_distr.scenarios.controls import (
    MAX_CONTROL_ITER,
    apply_state,
    read_controls,
    read_state,
)
from gridfm_datakit_distr.scenarios.profiles import (
    LoadDraw,
    SyntheticProvider,
    make_provider,
)
from gridfm_datakit_distr.solve.frames import InputFrame
from gridfm_datakit_distr.solve.frozen import (
    RETRY_FACTOR,
    ContextWiring,
    FrozenLabel,
    FrozenLabelEvaluator,
    apply_frame_to,
    native_outputs_of,
    read_native_units,
    wire_context,
)
from gridfm_datakit_distr.solve.pf_batch import (
    ChunkLayout,
    OPFInputs,
    PFResult,
    PFStatus,
    ScenarioDraws,
    ScenarioOutcome,
    prepare_options,
)
from gridfm_datakit_distr.solve.qsts_schedule import window_issues
from gridfm_datakit_distr.validate.residual import check_this_scenario
from gridfm_datakit_distr.variants.generate import VariantResult
from gridfm_datakit_distr.variants.perturbation import placed_units

Transition = Literal["ok", "verification_failed", "diverged", "unreachable"]
"""How the live path reached an output (``scenario_meta.transition_status``)."""


class IndexedProvider(Protocol):
    """An input provider with deterministic indexed reads (B13 A04, A05)."""

    name: str

    @property
    def n_times(self) -> int: ...

    @property
    def interval_s(self) -> int: ...

    def read_index(self, t: int) -> LoadDraw: ...


@dataclass(frozen=True, slots=True, eq=False)
class QstsOutput:
    """One reported output of a QSTS path (B13 A07-A10)."""

    point: TrajectoryPoint
    """The output's full time-contract mapping."""
    outcome: ScenarioOutcome
    """The scenario outcome (origin ``qsts`` when a state was reached)."""
    state: NetworkState | None
    """The reached control state; None when the live step failed or the output is unreachable."""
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


@dataclass(slots=True)
class PathLog:
    """What :meth:`QstsRunner.iter_path` learns about its path while it streams the outputs."""

    failure: str | None = None
    """The path-level failure (warm-up or live divergence), with its tick."""
    digest: Any = field(default_factory=hashlib.sha256)
    """SHA-256 over every consumed input frame (source row, P, Q, source voltage), warm-up
    included, in consumption order."""


def check_context_equivalence(
    live: LoadedNetwork,
    label: LoadedNetwork,
    variant_id: str,
    load_elements: tuple[str, ...],
    live_wiring: ContextWiring,
    label_wiring: ContextWiring,
) -> None:
    """Verify that two compilations of the same variant edit script match (B13 A07).

    Names, node mapping, compiled taps and capacitor steps, source and voltage bases must
    agree, and each context's independently derived indices must map to the same elements.
    Raises :class:`ValueError` naming every mismatch.
    """
    problems: list[str] = []
    if live.ctx.ynode_order() != label.ctx.ynode_order():
        problems.append("node mapping (YNodeOrder) differs")
    live_nodes = [(n.opendss_node, n.kv_base_ln) for n in live.model.nodes]
    label_nodes = [(n.opendss_node, n.kv_base_ln) for n in label.model.nodes]
    if [n for n, _ in live_nodes] != [n for n, _ in label_nodes]:
        problems.append("model nodes differ")
    elif not np.allclose(
        [b for _, b in live_nodes], [b for _, b in label_nodes], rtol=0.0, atol=1e-12
    ):
        problems.append("voltage bases differ")
    live_elements = [(e.name, e.element_class, e.enabled) for e in live.model.elements]
    label_elements = [(e.name, e.element_class, e.enabled) for e in label.model.elements]
    if live_elements != label_elements:
        problems.append("element names, classes or enabled flags differ")
    state_live = read_state(live.ctx, variant_id, "as_is", read_controls(live.ctx))
    state_label = read_state(label.ctx, variant_id, "as_is", read_controls(label.ctx))
    if state_live.taps != state_label.taps:
        problems.append(f"compiled taps differ: {state_live.taps} vs {state_label.taps}")
    if state_live.capacitors != state_label.capacitors:
        problems.append("compiled capacitor steps differ")
    if live_wiring.source != label_wiring.source:
        problems.append(f"source differs: {live_wiring.source} vs {label_wiring.source}")
    for ctx, wiring, what in (
        (live.ctx, live_wiring, "live"),
        (label.ctx, label_wiring, "label"),
    ):
        names = [n.lower() for n in ctx.api.Loads.AllNames()]
        for idx, element in zip(wiring.load_idx, load_elements, strict=True):
            if names[idx - 1] != element.split(".", 1)[1].lower():
                problems.append(f"{what} context: load index {idx} is not {element}")
    if problems:
        raise ValueError(
            f"{variant_id}: the live and label contexts differ: " + "; ".join(problems)
        )


class QstsRunner:
    """Runs the QSTS trajectories of one variant in memory (B13 A07-A10).

    One live context on the external fixed-step clock and one isolated label context, both
    compiled from the same variant edit script; the immutable variant data (model, customers,
    controls, plan) is cached across paths and the live engine is reset once per trajectory.
    """

    def __init__(
        self,
        network: Network,
        variant: VariantResult,
        config: GenerationConfig,
        i: int,
        *,
        root: Path | None = None,
        provider: IndexedProvider | None = None,
    ) -> None:
        if not isinstance(config.scenarios, QstsScenarios):
            raise ValueError(f"{variant.variant_id}: QstsRunner needs scenarios.mode: qsts")
        if variant.perturbation is None:
            raise ValueError(f"{variant.variant_id} failed: no trajectories to run")
        self.config = config
        self.scenarios = config.scenarios
        self.i, self.k = i, variant.variant_idx
        self.net = network_key(network.id)
        self.variant_id = variant.variant_id
        self.network_id = network.id
        self.options = prepare_options(config)
        self.seed = config.settings.seed
        self.plan = self.scenarios.plan(config.settings.chunk_size)
        # ---- preflight: refuse what Q1A cannot reproduce exactly (B13 A09) --------
        p = variant.perturbation
        for kind, units in placed_units(p):
            if units:
                raise ValueError(
                    f"{self.variant_id}: Q1A runs no placed DER units; found {kind} units "
                    f"({len(units)}): their dispatch arrives in a later stage"
                )
        if self.scenarios.source_unbalance.support()[1] > 0:
            raise ValueError(
                f"{self.variant_id}: Q1A runs a fixed positive-sequence source; "
                "source_unbalance arrives in a later stage"
            )
        # ---- compile the same edit script into the live and the label context -----
        self.live = load_network(
            network, self.options, root, variant_id=self.variant_id, edits=variant.script
        )
        self.label = load_network(
            network, self.options, root, variant_id=self.variant_id, edits=variant.script
        )
        self.model = self.live.model
        self.customers = customers_of(self.live)
        self.load_elements = tuple(c.element for c in self.customers)
        self.live_wiring = wire_context(self.live.ctx, self.model, self.load_elements, ())
        self.label_wiring = wire_context(self.label.ctx, self.label.model, self.load_elements, ())
        check_context_equivalence(
            self.live,
            self.label,
            self.variant_id,
            self.load_elements,
            self.live_wiring,
            self.label_wiring,
        )
        self.native_live = read_native_units(self.live.ctx, self.model, set())
        self.native_label = read_native_units(self.label.ctx, self.label.model, set())
        dynamic = [
            u
            for u, c in zip(self.native_live.units, self.native_live.classes, strict=True)
            if c == "storage"
        ]
        if dynamic:
            raise ValueError(
                f"{self.variant_id}: native dynamic elements are not supported on the Q1A "
                f"path (their injection cannot be reproduced exactly): storage {dynamic}"
            )
        index = {e.name: e.idx for e in self.model.elements}
        self.layout = ChunkLayout(
            load_idx=np.array([index[e] for e in self.load_elements], dtype=np.int32),
            der_idx=np.array([index[u] for u in self.native_live.units], dtype=np.int32),
            der_type=tuple(self.native_live.classes),
            rated=np.asarray(self.native_live.rated_va, dtype=np.float64),
            n_pv=0,
        )
        """The rows of ``scenarios/loads`` and ``scenarios/der``: the customers' loads, then the
        network's own units (Q1 places no DER)."""
        self.controls = read_controls(self.live.ctx)
        self.initial_state = read_state(self.live.ctx, self.variant_id, "as_is", self.controls)
        # ---- inputs -----------------------------------------------------------------
        if provider is None:
            built = make_provider(config.loads, self.customers, network, root, p.variant_scale)
            if isinstance(built, SyntheticProvider):
                raise ValueError(
                    f"{self.variant_id}: QSTS needs indexed input reads; the synthetic "
                    "provider draws randomly"
                )
            provider = built
        window = window_issues(self.scenarios.trajectories, provider.n_times, provider.interval_s)
        if window:  # the preflight refuses this for catalog profiles; here for any provider
            raise ValueError(f"{self.variant_id}: " + "; ".join(window))
        self.provider = provider
        self.provider_name = getattr(provider, "name", type(provider).__name__)
        # ---- label evaluator and comparison data ------------------------------------
        self.label_evaluator = FrozenLabelEvaluator(
            self.label.ctx, self.label.model, self.label_wiring, options=self.options
        )
        self.base_v = self.model.base_v()
        self.zones = [np.array(z, dtype=np.int64) for z in conventional_zones(self.model)]
        self.label.ctx.command("Set ControlMode=OFF")
        self._unit_states: dict[str, tuple[NetworkState, ElectricalModel]] = {}
        """The distinct states the outputs of the current part reached, with their model."""

    # ------------------------------------------------------------------ paths

    def run(self) -> tuple[QstsPath, ...]:
        """Every trajectory of the variant, in order."""
        return tuple(self.run_path(r) for r in range(self.plan.n_paths))

    def run_path(self, r: int) -> QstsPath:
        """One trajectory in memory: reset the live engine, warm up, then report each output."""
        log = PathLog()
        outputs = tuple(self.iter_path(r, log))
        quarantined = any(o.transition == "verification_failed" for o in outputs)
        return QstsPath(r, outputs, log.failure, quarantined, log.digest.hexdigest())

    def iter_path(self, r: int, log: PathLog) -> Iterator[QstsOutput]:
        """Stream the ``T`` outputs of trajectory ``r`` in order (a caller can write them part by
        part without holding the path): reset the live engine, warm up, then observe each output;
        after a failure the remaining outputs are unreachable. ``log`` receives the path-level
        failure and the input digest."""
        plan = self.plan
        if not 0 <= r < plan.n_paths:
            raise IndexError(f"trajectory index r={r} out of range [0, {plan.n_paths})")
        self._reset_live()
        d, h = plan.input_step_s, plan.control_step_s
        ticks = plan.ticks_per_input_row
        j = 0
        # warm-up: consumed, never reported
        for w in range(plan.warmup_steps):
            row = plan.start_index(r) + w
            try:
                frame = self._draw_frame(r, row, log)
            except Exception as exc:
                log.failure = f"warm-up input draw failed at source row {row}: {exc}"
                break
            apply_frame_to(self.live.ctx, self.live_wiring, frame, None)
            bad = self._run_interval(w * d, ticks, h)
            if bad is not None:
                log.failure = f"warm-up failed at source row {row}, engine time {bad} s"
                break
        if log.failure is None:
            for j in range(plan.steps):
                point = plan.point(r, j)
                try:
                    frame = self._draw_frame(r, point.source_row, log)
                except Exception as exc:
                    log.failure = (
                        f"input draw failed at output j={j}, source row {point.source_row}: {exc}"
                    )
                    break
                # the next row is installed only after the previous observation was logged
                apply_frame_to(self.live.ctx, self.live_wiring, frame, None)
                bad = self._run_interval((plan.warmup_steps + j) * d, ticks, h)
                if bad is not None:
                    log.failure = f"live solve diverged at output j={j}, engine time {bad} s"
                    yield self._diverged_output(point, frame, bad)
                    j += 1
                    break
                yield self._observe(r, point, frame)
            else:
                return
        for rest in range(j, plan.steps):  # the remaining outputs are unreachable
            yield self._unreachable_output(plan.point(r, rest), log.failure or "")

    # ------------------------------------------------------------------ states

    def begin_unit(self) -> None:
        """Start an output part: :meth:`new_states` then reports the states its outputs reach
        (the control history of the live context is untouched)."""
        self._unit_states = {}

    def new_states(self) -> dict[str, tuple[NetworkState, ElectricalModel]]:
        """The states reached since :meth:`begin_unit`, with their model (for the writer)."""
        return dict(self._unit_states)

    def _remember(self, state: NetworkState, model: ElectricalModel | None) -> None:
        """Keep a reached state and its model for the current part; without the label's model
        (an isolated label failure), rebuild it on the label context at that state."""
        if state.state_id in self._unit_states:
            return
        if model is None:
            apply_state(self.label.ctx, state)
            model = self.label_evaluator.model_at(state)
        self._unit_states[state.state_id] = (state, model)

    def mapping_digest(self) -> str:
        """SHA-256 of the input mapping: the provider and the customers' load elements in the
        order their columns are read."""
        content = json.dumps([self.provider_name, list(self.load_elements)])
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------ steps

    def _reset_live(self) -> None:
        """Reset the live engine once per trajectory (B13 A07): pending control actions, the
        compiled control state, the clock and the modes. Cached variant data is kept."""
        ctx = self.live.ctx
        ctx.clear_control_queue()
        self.label.ctx.clear_control_queue()
        apply_state(ctx, self.initial_state)
        ctx.command("Set Mode=Snap")  # resets the clock to (0, 0): spike s94, SQ2
        ctx.set_clock(0, 0)
        ctx.command(f"Set ControlMode=TIME MaxControlIter={MAX_CONTROL_ITER}")

    def _draw_frame(self, r: int, row: int, log: PathLog | None = None) -> InputFrame:
        """The immutable input frame of source row ``row`` of path ``r`` (B13 A03, A06), added
        to ``log``'s input digest."""
        draw = self.provider.read_index(row)
        rng = trajectory_input_rng(self.seed, self.net, self.k, r, row, "source_voltage")
        v_src = float(self.scenarios.source_voltage_pu.sample(rng))
        if log is not None:
            log.digest.update(np.int64(row).tobytes())
            log.digest.update(np.ascontiguousarray(draw.p_w, dtype=np.float64).tobytes())
            log.digest.update(np.ascontiguousarray(draw.q_var, dtype=np.float64).tobytes())
            log.digest.update(np.float64(v_src).tobytes())
        return InputFrame(
            p_w=draw.p_w, q_var=draw.q_var, pv=None, time_s=draw.time_s, v_src=v_src, bess=None
        )

    def _run_interval(self, t0: int, ticks: int, h: int) -> int | None:
        """Solve the ticks ``t0+h .. t0+ticks*h`` of one input row; the failing engine time,
        or None. A non-converged tick is retried once at more iterations (deterministic: same
        clock, same frame)."""
        ctx = self.live.ctx
        for tick in range(1, ticks + 1):
            t = t0 + tick * h
            ctx.set_clock(t // 3600, t % 3600)
            try:
                status = ctx.solve()
                if not status.converged:
                    base = self.options.max_iterations
                    ctx.command(f"Set MaxIterations={base * RETRY_FACTOR}")
                    ctx.command(f"Set MaxControlIter={MAX_CONTROL_ITER * RETRY_FACTOR}")
                    try:
                        status = ctx.solve()
                    finally:
                        ctx.command(f"Set MaxIterations={base}")
                        ctx.command(f"Set MaxControlIter={MAX_CONTROL_ITER}")
            except DssError:
                return t
            if not status.converged:
                return t
        return None

    def _observe(self, r: int, point: TrajectoryPoint, frame: InputFrame) -> QstsOutput:
        """Read the reached state and live voltages at the end tick, then label them frozen."""
        ctx = self.live.ctx
        state = read_state(ctx, self.variant_id, "qsts", self.controls)
        live_v = ctx.ynode_voltages()[self.live_wiring.to_model]
        clock = ctx.clock()
        sid = self.plan.scenario_key(self.i, self.k, r, point.j)
        sample = check_this_scenario(sid, self.config.settings.residual_sample_rate)
        try:
            label = self.label_evaluator.evaluate(frame, state, sample_residual=sample)
        except Exception as exc:  # an isolated label failure never disturbs the live context
            self._remember(state, None)
            return self._output(
                point, frame, state, live_v, clock, None, None,
                f"label solve failed: {type(exc).__name__}: {exc}", True,
            )  # fmt: skip
        self._remember(state, label.model)
        gap: float | None = None
        note: str | None = None
        if label.v is not None:
            gap = voltage_gap(live_v, label.v, self.base_v, self.zones)
            note = self._verification_note(gap)
        return self._output(point, frame, state, live_v, clock, label, gap, note)

    def _verification_note(self, gap: float) -> str | None:
        """The explicit verification error when the frozen label disagrees with the live
        state (voltage gap beyond the existing tolerance, or a native injection that cannot
        be reproduced); None when the label is verified."""
        if gap > TOLERANCE_PU:
            return (
                f"frozen label disagrees with the live state: voltage gap {gap:.3e} pu "
                f"exceeds {TOLERANCE_PU:.0e} pu"
            )
        if not self.native_live.units:
            return None
        p_live, q_live = native_outputs_of(self.live.ctx, self.native_live)
        p_label, q_label = native_outputs_of(self.label.ctx, self.native_label)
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

    # ------------------------------------------------------------------ outcomes

    def _base_outcome(self, point: TrajectoryPoint) -> dict[str, object]:
        """The identity fields every output of this variant shares."""
        return {
            "scenario_id": self.plan.scenario_key(self.i, self.k, point.r, point.j),
            "network_id": self.network_id,
            "variant_id": self.variant_id,
            "seed": trajectory_path_seed(self.seed, self.net, self.k, point.r),
        }

    def _output(
        self,
        point: TrajectoryPoint,
        frame: InputFrame,
        state: NetworkState,
        live_v: NDArray[np.complex128],
        clock: tuple[int, int],
        label: FrozenLabel | None,
        gap: float | None,
        note: str | None,
        label_failed: bool = False,
    ) -> QstsOutput:
        """The scenario outcome of one observation (B13 A09)."""
        status: PFStatus = "error"
        v: NDArray[np.complex128] | None = None
        n_off = 0
        iterations = 0
        rel: float | None = None
        message = note
        suppressed = label_failed or note is not None
        native_p = native_q = None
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
                native_p, native_q = native_outputs_of(self.label.ctx, self.native_label)
        outcome = ScenarioOutcome(
            **self._base_outcome(point),  # type: ignore[arg-type]
            draws=ScenarioDraws(
                profile_source=self.provider_name,
                profile_time_s=point.profile_time_s,
                der_penetration=0.0,
                source_v_pu=frame.v_src,
                source_u2=0.0,
                source_u2_angle_rad=None,
                load_p_w=frame.p_w,
                load_q_var=frame.q_var,
                inputs_drawn=True,
            ),
            pf=PFResult(
                pf_status=status,
                state_id=state.state_id,
                origin="qsts",
                n_off_setpoint=n_off,
                pf_iterations=iterations,
                residual_rel=rel,
                message=message,
                v=v,
            ),
            opf_inputs=OPFInputs(native_p_w=native_p, native_q_var=native_q),
        )
        # a note with a label is the verified disagreement of the label with the live state
        failed = label is not None and note is not None
        transition: Transition = "verification_failed" if failed else "ok"
        return QstsOutput(point, outcome, state, live_v, clock, gap, suppressed, transition)

    def _diverged_output(self, point: TrajectoryPoint, frame: InputFrame, bad_t: int) -> QstsOutput:
        """The output whose live step diverged: its inputs are kept, no state or voltage."""
        outcome = ScenarioOutcome(
            **self._base_outcome(point),  # type: ignore[arg-type]
            draws=ScenarioDraws(
                profile_source=self.provider_name,
                profile_time_s=point.profile_time_s,
                source_v_pu=frame.v_src,
                load_p_w=frame.p_w,
                load_q_var=frame.q_var,
                inputs_drawn=True,
            ),
            pf=PFResult(
                pf_status="not_converged",
                message=f"live solve diverged at engine time {bad_t} s",
            ),
            opf_inputs=OPFInputs(),
        )
        return QstsOutput(point, outcome, None, None, None, None, True, "diverged")

    def _unreachable_output(self, point: TrajectoryPoint, cause: str) -> QstsOutput:
        """An output the path never reached: planned id and time, no fabricated state."""
        outcome = ScenarioOutcome(
            **self._base_outcome(point),  # type: ignore[arg-type]
            draws=ScenarioDraws(
                profile_source=self.provider_name,
                profile_time_s=point.profile_time_s,
                inputs_drawn=False,
            ),
            pf=PFResult(pf_status="error", message=f"unreachable: {cause}"),
            opf_inputs=OPFInputs(),
        )
        return QstsOutput(point, outcome, None, None, None, None, True, "unreachable")
