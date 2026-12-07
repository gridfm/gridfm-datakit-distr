"""Verification of an OPF dispatch in OpenDSS.

The dispatch is set on the PV units and DG of a context that holds the scenario (loads, storage
set-points and source voltage set, controls frozen), the power flow is solved with the controls off
at the context's label tolerance, and the solution is checked: every load and generator at its set
point (:func:`setpoint_report`), node voltages equal to the OPF's within :data:`TOLERANCE_PU`
of each node's base (in a zone whose voltage to ground is a numerical convention, the voltages
relative to the zone's first node: its common mode is no label), the bounded voltages
within the OPF's bounds up to :data:`TOLERANCE_PU`, every coil of every transformer the OPF
bounds (:func:`~gridfm_datakit_distr.opf.support.transformer_loading`), every conductor of every
line and switch it bounds (:func:`~gridfm_datakit_distr.opf.support.line_loading`) and every PV
unit within its rating, up to :data:`TOLERANCE_PU` of it (a unit rated 0 VA at zero output, up to
:data:`TOLERANCE_PU` of the NLP's power base). The NLP
and OpenDSS share the admittances, so the two solutions agree to the solvers' accuracy. The
generators get back their outputs afterwards; a failed check is returned, never raised.

:func:`solved_dispatch`, the power flow at a dispatch, is shared with the evaluation of
predicted dispatches (:func:`~gridfm_datakit_distr.evaluation.opf.evaluate_opf_dispatch`).
Importing this module imports the engine, not CasADi.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.opf.support import (
    TOLERANCE_PU,
    line_loading,
    relative_excess,
    transformer_loading,
    voltage_excess,
)
from gridfm_datakit_distr.scenarios.controls import (
    MAX_CONTROL_ITER,
    apply_state,
    has_controls,
    read_state,
)
from gridfm_datakit_distr.validate.setpoints import SetpointReport, setpoint_report

if TYPE_CHECKING:
    from gridfm_datakit_distr.opf.problem import OPFResult


class Verifiable(Protocol):
    """What a verification reads of the problem a dispatch solves (an
    :class:`~gridfm_datakit_distr.opf.problem.OPFProblem` is one)."""

    @property
    def pv_names(self) -> tuple[str, ...]: ...
    @property
    def dg_names(self) -> tuple[str, ...]: ...
    @property
    def pairs(self) -> NDArray[np.int64]: ...
    @property
    def vpn_lo_v(self) -> NDArray[np.float64]: ...
    @property
    def vpn_hi_v(self) -> NDArray[np.float64]: ...
    @property
    def conventional(self) -> Sequence[NDArray[np.int64]]: ...
    @property
    def transformer_names(self) -> tuple[str, ...]: ...
    @property
    def line_names(self) -> tuple[str, ...]: ...
    @property
    def s_base_va(self) -> float: ...


@dataclass(frozen=True, slots=True)
class Verification:
    """The outcome of one verification."""

    verified: bool
    reason: str | None
    """The failed checks, ``None`` when verified."""
    converged: bool
    max_dv_pu: float
    """Largest ``|V_opendss - V_opf|`` per unit of the node's base; NaN without a power flow."""
    max_bound_excess_pu: float
    """Largest excess of ``|V_p - V_n|`` over its bounds, per unit of the phase node's nominal
    voltage; 0 within the bounds, NaN without a power flow."""
    controls_hold: bool | None = None
    """With regulators or switched capacitors: whether, at the solved dispatch, a solve with the
    controls on (``ControlMode=STATIC``) keeps the scenario's taps and steps; None without
    controls. It does not enter ``verified``: the label is the optimum at the frozen state."""


@contextlib.contextmanager
def solved_dispatch(
    ctx: DssContext,
    model: ElectricalModel,
    names: Sequence[str],
    p_w: ArrayLike,
    q_var: ArrayLike,
) -> Iterator[tuple[NDArray[np.complex128], SetpointReport] | None]:
    """The power flow with the generators ``names`` (``Generator.<name>``) at ``p_w`` (W) and
    ``q_var`` (var), solved in Snapshot mode with the controls off: the node voltages (V, in the
    model's node order) and the set-point report, None when it does not converge. The
    generators keep the dispatch inside the block and get back their outputs on leaving it,
    also on an error."""
    api = ctx.api
    before: list[tuple[float, float]] = []
    try:
        for name, p, q in zip(names, np.asarray(p_w), np.asarray(q_var), strict=True):
            api.Generators.Name(name.split(".", 1)[1])
            before.append((float(api.Generators.kW()), float(api.Generators.kvar())))
            api.Generators.kW(float(p) / 1e3)
            api.Generators.kvar(float(q) / 1e3)
        ctx.command("Set ControlMode=OFF")
        ctx.command("Set Mode=Snap")
        if not ctx.solve().converged:
            yield None
            return
        report = setpoint_report(ctx)
        yield ctx.ynode_voltages()[ctx.ynode_positions(n.opendss_node for n in model.nodes)], report
    finally:
        for name, (kw, kvar) in zip(names, before, strict=False):
            api.Generators.Name(name.split(".", 1)[1])
            api.Generators.kW(kw)
            api.Generators.kvar(kvar)


def verify(
    ctx: DssContext, model: ElectricalModel, problem: Verifiable, result: OPFResult
) -> Verification:
    """Check ``result`` (a dispatch of ``problem`` for the scenario ``ctx`` holds) in OpenDSS."""
    names = problem.pv_names + problem.dg_names
    p_set, q_set = np.r_[result.pv_p_w, result.dg_p_w], np.r_[result.pv_q_var, result.dg_q_var]
    with solved_dispatch(ctx, model, names, p_set, q_set) as solved:
        if solved is None:
            return Verification(False, "power flow not converged", False, np.nan, np.nan, None)
        v, report = solved
        hold = _controls_hold(ctx, model.variant_id) if has_controls(ctx) else None
    base_v = np.array([n.kv_base_ln for n in model.nodes]) * 1e3
    dv = voltage_gap(v, result.v, base_v, problem.conventional)
    excess_max = voltage_excess(model, v, problem.pairs, problem.vpn_lo_v, problem.vpn_hi_v)
    bounded = set(problem.transformer_names)
    loading = {
        e.name: transformer_loading(e, v)
        for e in model.elements
        if e.name in bounded and e.rating_va
    }
    over = {name: x for name, x in loading.items() if not x <= 1.0 + TOLERANCE_PU}
    bounded_lines = set(problem.line_names)
    line_load = {
        e.name: line_loading(e, v) for e in model.elements if e.name in bounded_lines and e.rating_a
    }
    over_line = {name: x for name, x in line_load.items() if not x <= 1.0 + TOLERANCE_PU}
    rated = result.pv_s_rated_va  # rated 0 VA: zero output to the NLP's accuracy (its base)
    over_rating = relative_excess(
        np.hypot(result.pv_p_w, result.pv_q_var) - rated, rated, TOLERANCE_PU * problem.s_base_va
    )
    beyond = {
        name: 1.0 + float(x)
        for name, x in zip(problem.pv_names, over_rating, strict=True)
        if not x <= TOLERANCE_PU
    }
    failed = []
    if not report.passes():
        failed.append(f"set points: {len(report.off)} off, worst {report.worst}")
    if not dv <= TOLERANCE_PU:
        failed.append(f"voltages differ from the OPF's by {dv:.2e} pu")
    if not excess_max <= TOLERANCE_PU:
        failed.append(f"voltage bounds exceeded by {excess_max:.2e} pu")
    if over:
        worst = max(over, key=over.__getitem__)
        failed.append(f"transformer rating exceeded: {worst} at {over[worst]:.6f} of it")
    if over_line:
        worst = max(over_line, key=over_line.__getitem__)
        failed.append(f"line ampacity exceeded: {worst} at {over_line[worst]:.6f} of it")
    if beyond:
        worst = max(beyond, key=beyond.__getitem__)
        failed.append(f"inverter rating exceeded: {worst} at {beyond[worst]:.6f} of it")
    reason = "; ".join(failed) or None
    return Verification(reason is None, reason, True, dv, excess_max, hold)


def voltage_gap(
    v: NDArray[np.complex128],
    v_opf: NDArray[np.complex128],
    base_v: NDArray[np.float64],
    zones: Sequence[NDArray[np.int64]],
) -> float:
    """Largest ``|V - V_opf|`` per unit of each node's base; inside each of ``zones`` (voltage to
    ground a numerical convention) the differences relative to the zone's first node, so that a
    common-mode shift of the zone alone passes and any change of a voltage within it does not."""
    gap = v - v_opf
    for zone in zones:
        gap[zone] = gap[zone] - gap[zone[0]]
    return float(np.max(np.abs(gap) / base_v))


def _controls_hold(ctx: DssContext, variant_id: str) -> bool:
    """Whether the controls keep the frozen state at the solved dispatch: one more solve with
    ``ControlMode=STATIC`` from it, then the frozen state and ``ControlMode=OFF`` back."""
    frozen = read_state(ctx, variant_id, "as_is")
    try:
        ctx.command(f"Set ControlMode=STATIC MaxControlIter={MAX_CONTROL_ITER}")
        ctx.command("Set Mode=Snap")
        status = ctx.solve()
        moved = read_state(ctx, variant_id, "as_is")
    finally:
        apply_state(ctx, frozen)
        ctx.command("Set ControlMode=OFF")
    return status.converged and moved.state_id == frozen.state_id
