"""Frozen-label evaluation on one isolated engine context (B13 A07-A09).

A frozen label applies an :class:`~gridfm_datakit_distr.solve.frames.InputFrame` and a
reached :class:`~gridfm_datakit_distr.model.state.NetworkState` to a context whose controls
are ``OFF`` and solves it: the setpoint preconditions, the voltage mapping into the model's
node order, the state-dependent Yprims and the residual sampling are the snapshot
:class:`~gridfm_datakit_distr.solve.pf_batch.VariantRunner`'s, factored out here so the QSTS
runner can evaluate the same label on an **isolated label context** while its live context
keeps running the trajectory. The per-context engine indices and node mapping are derived
independently for each context (:func:`wire_context`), never shared between contexts, and
the network's own units are wired per context too (:func:`read_native_units`), so the same
injection can be reproduced and verified on both.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.engine.context import DssContext, SolveStatus, engine_indices
from gridfm_datakit_distr.engine.setpoints import SetpointReport, setpoint_report
from gridfm_datakit_distr.extract.injections import injections
from gridfm_datakit_distr.model.cache import BoundedCache
from gridfm_datakit_distr.model.classes import UNIT_CLASSES
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.extraction import MAX_CACHED_STATES
from gridfm_datakit_distr.model.source import Source
from gridfm_datakit_distr.model.state import NetworkState
from gridfm_datakit_distr.networks.prepare import PrepareOptions
from gridfm_datakit_distr.scenarios.controls import apply_state, model_at_state
from gridfm_datakit_distr.solve.frames import (
    InputFrame,
    der_setpoints,
    negative_sequence_current,
    set_setpoints,
)
from gridfm_datakit_distr.validate.residual import residual

NATIVE_CLASSES = tuple(c for c in UNIT_CLASSES if c != "load")
"""The classes of the network's own units stored in ``scenarios/der``, in their order there."""

RETRY_FACTOR = 5
"""A non-converged frozen solve is retried once with ``MaxIterations`` x this factor."""


class ContextWiring(NamedTuple):
    """The per-context engine indices and node mapping of a compiled variant (B13 A07).

    Derived independently for each context from that context's own engine (:func:`wire_context`):
    never shared between the live and the label context.
    """

    load_idx: tuple[int, ...]
    """Engine indices (1-based) of the customers' loads, in ``load_elements`` order."""
    der_idx: tuple[int, ...]
    """Engine indices (1-based) of the DER generators, in ``der_generators`` order."""
    source: str
    """The voltage source's name."""
    to_model: NDArray[np.intp]
    """Position of each model node in the context's Y-matrix order."""


def wire_context(
    ctx: DssContext,
    model: ElectricalModel,
    load_elements: Sequence[str],
    der_generators: Sequence[str],
) -> ContextWiring:
    """Derive one context's own indices and node mapping (B13 A07)."""
    api = ctx.api
    api.Vsources.First()
    return ContextWiring(
        load_idx=tuple(engine_indices(api.Loads.AllNames(), load_elements)),
        der_idx=tuple(engine_indices(api.Generators.AllNames(), der_generators)),
        source=str(api.Vsources.Name()),
        to_model=ctx.ynode_positions(n.opendss_node for n in model.nodes),
    )


def apply_frame_to(
    ctx: DssContext, wiring: ContextWiring, frame: InputFrame, unbalance: Source | None
) -> None:
    """Apply an input frame to one context via :func:`set_setpoints` (B13 A06, A09).

    The application responsibility shared by the snapshot runner and the QSTS runner: the same
    frame applied to two contexts gives identical setpoints. ``unbalance`` is the context's
    negative-sequence source
    (:func:`~gridfm_datakit_distr.solve.frames.add_negative_sequence_source`),
    None without one.
    """
    pv, wind = frame.pv, frame.wind
    der_p, der_q = der_setpoints(
        pv.p_w if pv is not None else None,
        pv.q_var if pv is not None else None,
        frame.bess,
        frame.dg,
        wind.p_w if wind is not None else None,
        wind.q_var if wind is not None else None,
    )
    i_neg = None
    if unbalance is not None and frame.u2_angle is not None:
        i_neg = negative_sequence_current(unbalance, frame.v_src, frame.u2, frame.u2_angle)
    set_setpoints(
        ctx.api,
        wiring.load_idx,
        frame.p_w,
        frame.q_var,
        wiring.der_idx,
        der_p,
        der_q,
        wiring.source,
        frame.v_src,
        i_neg,
    )


class NativeUnits(NamedTuple):
    """The network's own units of a compiled variant, wired to one context (B13 A09)."""

    generators: tuple[str, ...]
    """The network's own enabled generators (never set here), in name order."""
    units: tuple[str, ...]
    """All the network's own units: generators, then PV systems, then storage units."""
    classes: tuple[str, ...]
    """The model class of each unit in ``units`` order (``generator``, ``pvsystem``,
    ``storage``)."""
    gen_idx: tuple[int, ...]
    """Engine indices (1-based) of the own generators."""
    at: tuple[tuple[str, NDArray[np.intp]], ...]
    """(engine class, positions in its enabled-elements order) of the own PV/storage units."""
    rated_va: NDArray[np.float64]
    """Apparent-power rating (VA) of every unit in ``units`` order."""


def read_native_units(
    ctx: DssContext, model: ElectricalModel, placed: Collection[str]
) -> NativeUnits:
    """The network's own enabled units (every enabled unit the variant did not place).

    ``placed`` holds the lower-cased names of the variant's placed DER generators.
    """
    api = ctx.api
    own = {
        cls: sorted(
            e.name
            for e in model.elements
            if e.element_class == cls and e.enabled and e.name.lower() not in placed
        )
        for cls in NATIVE_CLASSES
    }
    generators = tuple(own["generator"])
    units = tuple(name for cls in NATIVE_CLASSES for name in own[cls])
    classes = tuple(cls for cls in NATIVE_CLASSES for _ in own[cls])
    gen_idx = tuple(engine_indices(api.Generators.AllNames(), generators))
    rated: list[float] = []
    for j in gen_idx:
        api.Generators.Idx(j)
        rated.append(1e3 * float(api.Generators.kVARated()))
    at: list[tuple[str, NDArray[np.intp]]] = []
    for cls, engine_cls in (("pvsystem", "PVSystem"), ("storage", "Storage")):
        if own[cls]:
            place = {n.lower(): j for j, n in enumerate(ctx.enabled_names(engine_cls))}
            pos = np.array([place[n.lower()] for n in own[cls]], dtype=np.intp)
            at.append((engine_cls, pos))
            rated += (1e3 * ctx.enabled_floats(engine_cls, "kVA")[pos]).tolist()
    return NativeUnits(generators, units, classes, gen_idx, tuple(at), np.array(rated))


def native_outputs_of(
    ctx: DssContext, native: NativeUnits
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
    """The network's own units' ``kW`` and ``kvar`` as the engine holds them now (W, var;
    ``units`` order): after a solve, the setpoints the setpoint check holds them to. None,
    None without such units."""
    if not native.units:
        return None, None
    api, p, q = ctx.api, [], []
    for j in native.gen_idx:
        api.Generators.Idx(j)
        p.append(1e3 * float(api.Generators.kW()))
        q.append(1e3 * float(api.Generators.kvar()))
    for cls, at in native.at:
        s = 1e3 * ctx.enabled_outputs(cls)[at]
        p += s.real.tolist()
        q += s.imag.tolist()
    return np.array(p), np.array(q)


@dataclass(frozen=True, slots=True, eq=False)
class FrozenLabel:
    """The outcome of one frozen label solve on an isolated context (B13 A09)."""

    status: SolveStatus
    """The label solve's status."""
    state: NetworkState
    """The reached state the label was evaluated at."""
    report: SetpointReport | None
    """The setpoint preconditions after the solve; None when it did not converge."""
    v: NDArray[np.complex128] | None
    """Node voltages (V) in the model's node order; only when converged at the setpoints."""
    model: ElectricalModel
    """The model at the reached state (its state-dependent Yprims)."""
    residual_rel: float | None
    """The KCL residual (rel) when this output is sampled, else None."""


class FrozenLabelEvaluator:
    """Applies an input frame and a reached state to one context, controls OFF, and evaluates
    the frozen label (B13 A09).

    The label mechanics are the snapshot runner's (:meth:`VariantRunner.run`): ``Set Mode=Snap``
    solves with the controls OFF and one retry at ``MaxIterations`` x :data:`RETRY_FACTOR`, the
    setpoint preconditions gate the voltages, the voltages are mapped into the model's node
    order, the model is rebuilt at the reached state and the KCL residual is sampled on
    request. The context is left solved at the label, controls OFF; nothing else is mutated.
    """

    def __init__(
        self,
        ctx: DssContext,
        model: ElectricalModel,
        wiring: ContextWiring,
        *,
        unbalance: Source | None = None,
        options: PrepareOptions,
    ) -> None:
        self.ctx = ctx
        self.model = model
        self.wiring = wiring
        self.unbalance = unbalance
        self.options = options
        self._states: BoundedCache[str, ElectricalModel] = BoundedCache(MAX_CACHED_STATES)
        """The models at the last states met, keyed by state id."""

    def apply_frame(self, frame: InputFrame) -> None:
        """Apply an input frame to this context (:func:`apply_frame_to`)."""
        apply_frame_to(self.ctx, self.wiring, frame, self.unbalance)

    def solve_frozen(self) -> SolveStatus:
        """One frozen solve: controls OFF, ``Set Mode=Snap``, retried once at more iterations."""
        self.ctx.command("Set ControlMode=OFF")
        self.ctx.command("Set Mode=Snap")
        status = self.ctx.solve()
        if status.converged:
            return status
        base = self.options.max_iterations
        self.ctx.command(f"Set MaxIterations={base * RETRY_FACTOR}")
        try:
            self.ctx.command("Set Mode=Snap")
            return self.ctx.solve()
        finally:
            self.ctx.command(f"Set MaxIterations={base}")

    def model_at(self, state: NetworkState) -> ElectricalModel:
        """The model at a reached state, kept for the last states (state id keyed)."""
        return self._states.get_or_set(state.state_id, lambda: model_at_state(self.model, self.ctx))

    def state_model(self, state_id: str) -> ElectricalModel:
        """The model at a state met by a recent evaluation (the last one's is always kept)."""
        return self._states[state_id]

    def evaluate(
        self, frame: InputFrame, state: NetworkState, *, sample_residual: bool
    ) -> FrozenLabel:
        """Apply ``frame`` and ``state`` to this context and evaluate the frozen label.

        ``sample_residual`` selects the KCL residual sampling for this output (the caller
        owns the scenario key and the sample rate). The label's voltages are None unless the
        solve converged at its setpoints.
        """
        self.apply_frame(frame)
        apply_state(self.ctx, state)
        status = self.solve_frozen()
        report = setpoint_report(self.ctx) if status.converged else None
        v = None
        if report is not None and report.passes():
            v = self.ctx.ynode_voltages()[self.wiring.to_model]
        model = self.model_at(state)
        rel = None
        if v is not None and sample_residual:
            i_pc = injections(self.ctx, model)
            rel = residual(model, v, i_pc, tolerance=self.options.tolerance).rel
        return FrozenLabel(status, state, report, v, model, rel)
