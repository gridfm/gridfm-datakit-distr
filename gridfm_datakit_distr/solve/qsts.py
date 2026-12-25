"""The in-memory QSTS runner of one variant (B13 A07-A10).

A :class:`QstsRunner` compiles the same variant edit script into a **live context** and an
**isolated label context** (:func:`check_context_equivalence` verifies they match), then runs
each trajectory on the live context with an external fixed-step clock: ``Mode=Snap`` with
``ControlMode=TIME``, the integer hour/second set before every tick solve (B13 A08). Each
source row holds its input for ticks ``1..d/h``; the end-tick solve processes the control
actions due at that tick before the observation is read, and the next row is installed only
after the current observation is logged (the s91 boundary convention). Queued actions are
retained across input boundaries — ``Set Mode=Snap`` is issued once per path reset, never
inside the tick loop, because it resets the clock (spike s94, SQ1-SQ2). With
``controls.adaptive`` only the ticks at which something can happen are solved
(:mod:`~gridfm_datakit_distr.solve.qsts_clock`, B13 D05); after every solved tick the control
actions are logged (:mod:`~gridfm_datakit_distr.solve.qsts_events`, B13 D04). With ``pv.trip``,
volt-var or volt-watt the PV units' set-points are the local inverter loop's
(:mod:`~gridfm_datakit_distr.solve.qsts_inverter`, B13 E02-E04): settled before each tick's TIME
solve with the controls off, their trip, return and ramp advanced once on its accepted solution,
their status changes logged as events. With placed storage the units' feasible baseline is written
before each tick's solve and their energy advances once on its accepted solution
(:mod:`~gridfm_datakit_distr.solve.qsts_storage`, B13 F01-F03).

Every observation is labelled on the isolated label context with the controls OFF
(:class:`~gridfm_datakit_distr.solve.frozen.FrozenLabelEvaluator`): the reached
:class:`~gridfm_datakit_distr.model.state.NetworkState` (origin ``qsts``) and the input frame
are applied there, and the frozen voltages are compared with the live ones under the
conventional-zone rules at the existing tolerance (:data:`TOLERANCE_PU`). A disagreement is an
explicit verification error and suppresses the affected label; the live context is never
disturbed by a label failure (B13 A09, failure handling).

The inputs of every source row come from the provider (the meter demand) and the path's
correlated drivers (:class:`~gridfm_datakit_distr.scenarios.drivers.PathDrivers`: source voltage
and unbalance, PV and wind output; B13 D02), applied identically to both contexts. Refused with
the offending element named: placed dispatchable generators (their set-points have no chronology
yet), placed storage without ``scenarios.storage``, native ``Storage`` units (refused at
construction) and ``InvControl``
controls (refused at compile: the extractor names the unsupported element) — native dynamic
elements whose injection cannot be reproduced exactly — and input providers without indexed
reads. Static reset, load ramp and tap jitter are snapshot controls and are not part of this
path at all.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Protocol

import numpy as np

from gridfm_datakit_distr.config.schema import GenerationConfig, QstsScenarios
from gridfm_datakit_distr.engine.context import DssError, SolveStatus
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.ground import conventional_zones
from gridfm_datakit_distr.model.seeds import network_key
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
from gridfm_datakit_distr.scenarios.der import (
    DroopNotConverged,
    PVOutputs,
    StorageSetpoints,
    WindOutputs,
    pv_units,
    storage_units,
    wind_units,
)
from gridfm_datakit_distr.scenarios.drivers import PathDrivers
from gridfm_datakit_distr.scenarios.inverter import CommandOwners
from gridfm_datakit_distr.scenarios.profiles import (
    LoadDraw,
    SyntheticProvider,
    make_provider,
)
from gridfm_datakit_distr.solve.frames import InputFrame, add_negative_sequence_source
from gridfm_datakit_distr.solve.frozen import (
    RETRY_FACTOR,
    ContextWiring,
    FrozenLabelEvaluator,
    apply_frame_to,
    native_outputs_of,
    read_native_units,
    wire_context,
)
from gridfm_datakit_distr.solve.pf_batch import ChunkLayout, prepare_options
from gridfm_datakit_distr.solve.qsts_clock import adaptive_issues, next_tick
from gridfm_datakit_distr.solve.qsts_events import ControlObserver
from gridfm_datakit_distr.solve.qsts_inverter import InnerSolveFailed, InverterLoop
from gridfm_datakit_distr.solve.qsts_outputs import (
    PathLog,
    QstsOutput,
    QstsPath,
    diverged_output,
    observed_output,
    unreachable_output,
)
from gridfm_datakit_distr.solve.qsts_schedule import window_issues
from gridfm_datakit_distr.solve.qsts_storage import StorageLoop
from gridfm_datakit_distr.validate.residual import check_this_scenario
from gridfm_datakit_distr.variants.generate import VariantResult
from gridfm_datakit_distr.variants.perturbation import placed_units

__all__ = ["IndexedProvider", "PathLog", "QstsOutput", "QstsPath", "QstsRunner",
           "check_context_equivalence"]  # fmt: skip


class IndexedProvider(Protocol):
    """An input provider with deterministic indexed reads (B13 A04, A05)."""

    name: str

    @property
    def n_times(self) -> int: ...

    @property
    def interval_s(self) -> int: ...

    def read_index(self, t: int) -> LoadDraw: ...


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
        # ---- preflight: refuse what cannot be reproduced exactly yet (B13 A09) -----
        p = variant.perturbation
        energy = self.scenarios.storage
        for kind, placed in placed_units(p):
            if placed and (kind == "dg" or (kind == "bess" and energy is None)):
                raise ValueError(
                    f"{self.variant_id}: QSTS runs no placed {kind} units "
                    f"{'yet' if kind == 'dg' else 'without scenarios.storage'} ({len(placed)}): "
                    "their set-points have no chronology"
                )
        units = pv_units(p, config.pv)
        self.pv = PVOutputs(units, config.pv, p.pv_latitude) if units else None
        wind = wind_units(p, config.wind) if config.wind is not None else ()
        self.wind = WindOutputs(wind, config.wind) if wind and config.wind else None
        bess = storage_units(p, config.storage) if config.storage is not None else ()
        self.storage_setpoints = (
            StorageSetpoints(bess, config.storage) if bess and config.storage else None
        )
        """The storage units' reactive capability for the snapshot OPF (None without storage)."""
        self.der_generators = tuple(
            [u.generator for u in units] + [u.generator for u in wind] + [u.generator for u in bess]
        )
        """The placed DER generators: PV units, wind units, then storage units (``scenarios/der``
        rows)."""
        # ---- compile the same edit script into the live and the label context -----
        start = perf_counter()
        self.live = load_network(
            network, self.options, root, variant_id=self.variant_id, edits=variant.script
        )
        self.label = load_network(
            network, self.options, root, variant_id=self.variant_id, edits=variant.script
        )
        self.build_timings = {"compile_s": perf_counter() - start, "profile_load_s": 0.0}
        """Wall time (s) compiling both contexts and loading the input provider; reported once,
        with the first path this runner writes."""
        self.adaptive = self.scenarios.controls.adaptive
        if self.adaptive and (issues := adaptive_issues(self.live.ctx)):
            raise ValueError(
                f"{self.variant_id}: the event-driven clock (controls.adaptive) cannot be used: "
                + "; ".join(issues)
            )
        self.model = self.live.model
        self.customers = customers_of(self.live)
        self.load_elements = tuple(c.element for c in self.customers)
        self.unbalance_live = self.unbalance_label = None
        if self.scenarios.source_unbalance.enabled:  # its negative sequence, in both contexts
            self.unbalance_live = add_negative_sequence_source(self.live.ctx, self.model)
            self.unbalance_label = add_negative_sequence_source(self.label.ctx, self.label.model)
        gens = self.der_generators
        self.live_wiring = wire_context(self.live.ctx, self.model, self.load_elements, gens)
        self.label_wiring = wire_context(self.label.ctx, self.label.model, self.load_elements, gens)
        check_context_equivalence(
            self.live,
            self.label,
            self.variant_id,
            self.load_elements,
            self.live_wiring,
            self.label_wiring,
        )
        placed_names = {g.lower() for g in gens}
        self.native_live = read_native_units(self.live.ctx, self.model, placed_names)
        self.native_label = read_native_units(self.label.ctx, self.label.model, placed_names)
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
            der_idx=np.array([index[u] for u in (*gens, *self.native_live.units)], dtype=np.int32),
            der_type=("pv",) * len(units)
            + ("wind",) * len(wind)
            + ("bess",) * len(bess)
            + self.native_live.classes,
            rated=np.r_[
                [u.s_rated_va for u in units],
                [u.s_rated_va for u in wind],
                [u.s_rated_va for u in bess],
                self.native_live.rated_va,
            ],
            n_pv=len(units),
        )
        """The rows of ``scenarios/loads`` and ``scenarios/der``: the customers' loads; the PV
        units, the wind units, the storage units, then the network's own units."""
        self.der_penetration = len(units) / len(self.customers) if self.customers else 0.0
        self.controls = read_controls(self.live.ctx)
        self.initial_state = read_state(self.live.ctx, self.variant_id, "as_is", self.controls)
        self.observer = ControlObserver(self.live.ctx, self.variant_id, self.controls)
        # ---- command owners: the local inverter loop writes the PV units it controls (E04) ----
        local = bool(units) and (config.pv.trip is not None or config.pv.voltage_control)
        self.owners = CommandOwners()
        self.owners.claim([u.generator for u in units], "local" if local else "input")
        self.owners.claim([u.generator for u in wind], "input")
        self.owners.claim([u.generator for u in bess], "storage")
        self.storage: StorageLoop | None = None
        if bess:  # the one writer of their commands and owner of their energy
            assert energy is not None
            first = len(units) + len(wind)
            customer = {e: c for c, e in enumerate(self.load_elements)}
            pv_of = {u.load: n for n, u in enumerate(units)}
            self.storage = StorageLoop(
                self.live.ctx, bess, energy, self.plan,
                engine_idx=self.live_wiring.der_idx[first : first + len(bess)],
                element_idx=self.layout.der_idx[first : first + len(bess)],
                customer_idx=[customer[u.load] for u in bess],
                pv_idx=[pv_of.get(u.load) for u in bess],
            )  # fmt: skip
        self.inverter: InverterLoop | None = None
        if local:
            assert self.pv is not None
            self.inverter = InverterLoop(
                self.live.ctx, self.model, self.pv, units,
                engine_idx=self.live_wiring.der_idx[: len(units)],
                to_model=self.live_wiring.to_model,
                thresholds=p.pv_trip if config.pv.trip is not None else None,
                timing=self.scenarios.inverter,
                voltage_control=config.pv.voltage_control,
            )  # fmt: skip
        self._cause: str | None = None
        """Why the last failed :meth:`_run_interval` failed, when not a diverged solve."""
        # ---- inputs -----------------------------------------------------------------
        start = perf_counter()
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
        self.build_timings["profile_load_s"] = perf_counter() - start
        # ---- label evaluator and comparison data ------------------------------------
        self.label_evaluator = FrozenLabelEvaluator(
            self.label.ctx,
            self.label.model,
            self.label_wiring,
            unbalance=self.unbalance_label,
            options=self.options,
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
        return QstsPath(r, outputs, log.failure, quarantined, log.digest.hexdigest(),
                        tuple(log.events), int(log.timings["live_solves"]),
                        tuple(log.storage))  # fmt: skip

    def iter_path(self, r: int, log: PathLog) -> Iterator[QstsOutput]:
        """Stream the ``T`` outputs of trajectory ``r`` in order (a caller can write them part by
        part without holding the path): reset the live engine, run the ``W`` warm-up rows, then
        the ``M`` rows of each output, observed at the end of its last row with the energies of
        its interval; after a failure the remaining outputs are unreachable. ``log`` receives the
        path-level failure and the input digest."""
        plan = self.plan
        if not 0 <= r < plan.n_paths:
            raise IndexError(f"trajectory index r={r} out of range [0, {plan.n_paths})")
        self._reset_live()
        self.observer.reset(log.events)
        if self.inverter is not None:
            self.inverter.reset()
        storage = self.storage
        if storage is not None:
            storage.reset(r)
        d, h, m = plan.input_step_s, plan.control_step_s, plan.rows_per_output
        a = plan.start_index(r)
        log.drivers = PathDrivers(self.scenarios, seed=self.seed, net=self.net, k=self.k, r=r,
                                  d_s=d, pv=self.pv, wind=self.wind)  # fmt: skip
        reported = 0
        energy = [0.0, 0.0]  # source, losses (J) of the current output's interval
        for row in range(a, a + plan.path_rows):
            n = row - a - plan.warmup_steps  # rows since the end of warm-up; < 0 in it
            point = None if n < 0 else plan.point(r, n // m)
            try:
                frame = self._draw_frame(row, log)
            except Exception as exc:
                at = (
                    "warm-up input draw failed at"
                    if point is None
                    else (f"input draw failed at output j={point.j},")
                )
                log.failure = f"{at} source row {row}: {exc}"
                break
            # the next row is installed only after the previous observation was logged
            apply_frame_to(self.live.ctx, self.live_wiring, self._live_frame(frame),
                           self.unbalance_live)  # fmt: skip
            if n >= 0 and n % m == 0:
                energy = [0.0, 0.0]
                if storage is not None and n == 0 and plan.warmup_steps:
                    log.storage += storage.record(None)  # the warm-up, whole
            if storage is not None:
                storage.begin_row(row - a, frame)
            reports = point is not None and row == point.source_row
            self._cause = None
            bad = self._run_interval((row - a) * d, plan.ticks_per_input_row, h, log,
                                     None if point is None else energy, reports, frame)  # fmt: skip
            if bad is not None:
                cause = self._cause
                if point is None:
                    log.failure = f"warm-up failed at source row {row}, engine time {bad} s"
                    log.failure += f": {cause}" if cause else ""
                else:
                    what = cause or "live solve diverged"
                    log.failure = f"{what} at output j={point.j}, engine time {bad} s"
                    observed = self._with_storage(frame) if row == point.source_row else None
                    message = f"{what} at engine time {bad} s"
                    yield diverged_output(self, point, observed, message)
                    reported += 1
                break
            if point is not None and reports:
                if storage is not None:
                    log.storage += storage.record(point.j)
                yield self._observe(r, point, frame, (energy[0], energy[1]), log)
                reported += 1
        for rest in range(reported, plan.steps):  # the remaining outputs are unreachable
            yield unreachable_output(self, plan.point(r, rest), log.failure or "")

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

    def take_build_timings(self) -> dict[str, float]:
        """The compile and profile-load times, then zero: they are reported with the first path
        this runner writes."""
        taken = self.build_timings
        self.build_timings = dict.fromkeys(taken, 0.0)
        return taken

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

    def _draw_frame(self, row: int, log: PathLog) -> InputFrame:
        """The immutable input frame of source row ``row`` (B13 A03, A06, D02): the provider's
        meter row and the path's drivers (``log.drivers``) at that row, added to ``log``'s input
        digest."""
        assert log.drivers is not None
        draw = self.provider.read_index(row)
        time_s = draw.time_s if draw.time_s is not None else (row + 1) * self.plan.input_step_s
        x = log.drivers.row(row, time_s)
        frame = InputFrame(
            p_w=draw.p_w, q_var=draw.q_var, pv=x.pv, time_s=draw.time_s, v_src=x.v_src,
            bess=None, u2=x.u2, u2_angle=x.u2_angle, wind=x.wind,
        )  # fmt: skip
        digest = log.digest
        digest.update(np.int64(row).tobytes())
        digest.update(np.ascontiguousarray(draw.p_w, dtype=np.float64).tobytes())
        digest.update(np.ascontiguousarray(draw.q_var, dtype=np.float64).tobytes())
        digest.update(np.float64(x.v_src).tobytes())
        if x.u2_angle is not None:  # absent from a balanced source's digest
            digest.update(np.array([x.u2, x.u2_angle], dtype=np.float64).tobytes())
        for unit in (x.pv, x.wind):  # absent without units
            if unit is not None:
                digest.update(np.concatenate([unit.p_w, unit.q_var]).astype(np.float64).tobytes())
        return frame

    def _run_interval(
        self,
        t0: int,
        ticks: int,
        h: int,
        log: PathLog,
        energy: list[float] | None = None,
        observe_end: bool = True,
        frame: InputFrame | None = None,
    ) -> int | None:
        """Solve the ticks ``t0+h .. t0+ticks*h`` of one input row — each one on the fixed clock,
        the mandatory stops of :func:`next_tick` on the event-driven one; the failing engine time,
        or None (:attr:`_cause` says why when it is not a diverged solve). With the inverter loop
        each tick first settles the PV set-points at ``frame``'s available power (the algebraic
        phase, controls off), then solves once with the controls on and advances the units' state
        once (the physical phase). After each solved tick the observer logs its control actions
        and ``energy`` (source, losses in J) gains the end-of-tick powers times the width up to
        the next solved tick (``h`` on the fixed clock: every skipped tick would repeat this
        solution)."""
        ctx, end, t = self.live.ctx, t0 + ticks * h, t0 + h
        inverter, storage = self.inverter, self.storage
        while t <= end:
            ctx.set_clock(t // 3600, t % 3600)
            start = perf_counter()
            try:
                if storage is not None:  # held through the tick, the inner solves included
                    storage.write()
                if inverter is not None:
                    assert frame is not None
                    assert frame.pv is not None
                    inverter.settle(frame.pv, self._solve_tick)
                status = self._solve_tick()
            except DssError:
                return t
            except (DroopNotConverged, InnerSolveFailed) as exc:
                self._cause = str(exc)
                return t
            finally:
                log.timings["live_solve_s"] += perf_counter() - start
                log.timings["live_solves"] += 1
            if not status.converged:
                return t
            if storage is not None:  # once, on the accepted solve
                storage.commit()
            n = len(log.events)
            self.observer.observe(t)
            if inverter is not None:
                log.events.extend(inverter.accept(t, h, len(log.events) - n))
            nxt = t + h
            if self.adaptive:
                nxt = next_tick(t, end, h, ctx.control_queue_due_s(), observe_end=observe_end)
            if energy is not None:
                source_w, losses_w = ctx.source_and_losses_w()
                energy[0] += source_w * (nxt - t)
                energy[1] += losses_w * (nxt - t)
            t = nxt
        return None

    def _with_storage(self, frame: InputFrame) -> InputFrame:
        """``frame`` with the storage units' power delivered at the last accepted tick."""
        if self.storage is None:
            return frame
        return replace(frame, bess=self.storage.delivered_w())

    def _live_frame(self, frame: InputFrame) -> InputFrame:
        """``frame`` with the storage units' delivered power and the PV set-points the inverter
        loop last applied (it owns them); PV as drawn without the loop or before its first
        tick."""
        frame = self._with_storage(frame)
        if self.inverter is None or self.inverter.applied is None or frame.pv is None:
            return frame
        return replace(frame, pv=self.inverter.delivered(frame.pv))

    def _solve_tick(self) -> SolveStatus:
        """Solve at the set clock; a non-converged solve is retried once at more iterations
        (deterministic: same clock, same frame)."""
        ctx = self.live.ctx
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
        return status

    def _observe(
        self,
        r: int,
        point: TrajectoryPoint,
        frame: InputFrame,
        energy_j: tuple[float, float],
        log: PathLog,
    ) -> QstsOutput:
        """Read the reached state and live voltages at the end tick, then label them frozen;
        ``energy_j`` are the live path's energies over the output's interval."""
        ctx = self.live.ctx
        frame = self._live_frame(frame)  # the PV set-points the live path applied
        state = read_state(ctx, self.variant_id, "qsts", self.controls)
        live_v = ctx.ynode_voltages()[self.live_wiring.to_model]
        clock = ctx.clock()
        sid = self.plan.scenario_key(self.i, self.k, r, point.j)
        sample = check_this_scenario(sid, self.config.settings.residual_sample_rate)
        start = perf_counter()
        try:
            label = self.label_evaluator.evaluate(frame, state, sample_residual=sample)
        except Exception as exc:  # an isolated label failure never disturbs the live context
            log.timings["label_solve_s"] += perf_counter() - start
            self._remember(state, None)
            return observed_output(
                self, point, frame, state, live_v, clock, None, None,
                f"label solve failed: {type(exc).__name__}: {exc}", True, energy_j=energy_j,
            )  # fmt: skip
        log.timings["label_solve_s"] += perf_counter() - start
        self._remember(state, label.model)
        gap: float | None = None
        note: str | None = None
        if label.v is not None:
            gap = voltage_gap(live_v, label.v, self.base_v, self.zones)
            note = self._verification_note(gap)
        return observed_output(
            self, point, frame, state, live_v, clock, label, gap, note, energy_j=energy_j
        )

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
