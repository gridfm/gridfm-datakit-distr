"""Verification of an OPF dispatch in OpenDSS.

The dispatch is set on the PV units, wind units, storage units and DG of a context that holds the
scenario (loads and source voltage set, controls frozen), the power flow is solved with the
controls off at the context's label tolerance, and the solution is checked: every load and
generator at its set point (:func:`setpoint_report`), node voltages equal to the OPF's within
:data:`TOLERANCE_PU` of each node's base (in a zone whose voltage to ground is a numerical
convention, the voltages relative to the zone's first node: its common mode is no label), the
bounded voltages within the OPF's bounds up to :data:`TOLERANCE_PU`, every coil and delta
terminal of every transformer the OPF bounds, in its ``trafo_thermal_mode``
(:func:`~gridfm_datakit_distr.opf.support.transformer_loading`),
every conductor of every line and switch it bounds
(:func:`~gridfm_datakit_distr.opf.support.line_loading`), every PV and wind unit within its
inverter rating and every DG within its capability circle, and every DG and storage unit within
its reactive limit, each up to :data:`TOLERANCE_PU` of it (a limit of 0 at zero output, up to
:data:`TOLERANCE_PU` of the NLP's power base). The NLP and
OpenDSS share the admittances, so the two solutions agree to the solvers' accuracy. The
generators get back their outputs afterwards; a failed check is returned, never raised.

:func:`solved_dispatch`, the power flow at a dispatch, is shared with the evaluation of
predicted dispatches (:func:`~gridfm_datakit_distr.evaluation.opf.evaluate_opf_dispatch`).
A coupled horizon's period carries its planned storage set-point as ``bess_p_set_w`` and the
reactive envelope at it, ``min(Q_max, sqrt(S^2 - P^2))``, as ``bess_q_max_var``, so :func:`verify`
checks its AC dispatch unchanged; :func:`verify_schedule` checks the schedule of the periods
against the units' ratings and energy, without a power flow.

Importing this module imports the engine, not CasADi.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.engine.setpoints import SetpointReport, setpoint_report
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.pairs import pair_nominal_v
from gridfm_datakit_distr.opf.constraints import (
    ScheduleCheck,
    bess_box_excess,
    bounded_lines,
    bounded_transformers,
    capability_circle_excess,
    dg_box_excess,
    inverter_box_excess,
    line_loadings,
    storage_schedule_check,
    transformer_loadings,
    voltage_excess_pu,
)
from gridfm_datakit_distr.opf.support import TOLERANCE_PU, OPFBounds
from gridfm_datakit_distr.scenarios.controls import (
    MAX_CONTROL_ITER,
    apply_state,
    has_controls,
    read_state,
)

if TYPE_CHECKING:
    from gridfm_datakit_distr.opf.problem import OPFResult
    from gridfm_datakit_distr.scenarios.storage import StorageLimits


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
    ctx: DssContext, model: ElectricalModel, bounds: OPFBounds, result: OPFResult
) -> Verification:
    """Check ``result`` (a dispatch under ``bounds`` for the scenario ``ctx`` holds) in
    OpenDSS."""
    names = bounds.control_names
    p_inv = np.r_[result.pv_p_w, result.wind_p_w]
    q_inv = np.r_[result.pv_q_var, result.wind_q_var]
    p_set = np.r_[p_inv, result.bess_p_w, result.dg_p_w]
    q_set = np.r_[q_inv, result.bess_q_var, result.dg_q_var]
    # Backward-compatible defaults for the box-bound fields of an OPFResult built before they
    # existed (a synthetic result in a test): empty arrays mean "no box bound to check".
    n_pv, n_wind = result.pv_p_w.size, result.wind_p_w.size
    n_dg = result.dg_p_w.size
    pv_p_avail = result.pv_p_avail_w if result.pv_p_avail_w.size else np.full(n_pv, np.inf)
    wind_p_avail = result.wind_p_avail_w if result.wind_p_avail_w.size else np.full(n_wind, np.inf)
    pv_q_max = result.pv_q_max_var if result.pv_q_max_var.size else np.full(n_pv, np.inf)
    wind_q_max = result.wind_q_max_var if result.wind_q_max_var.size else np.full(n_wind, np.inf)
    dg_p_max = result.dg_p_max_w if result.dg_p_max_w.size else np.full(n_dg, np.inf)
    bess_p_set = result.bess_p_set_w if result.bess_p_set_w.size else result.bess_p_w
    bess_s_rated = (
        result.bess_s_rated_va
        if result.bess_s_rated_va.size
        else np.maximum(np.abs(result.bess_p_w), result.bess_q_max_var)
    )
    with solved_dispatch(ctx, model, names, p_set, q_set) as solved:
        if solved is None:
            return Verification(False, "power flow not converged", False, np.nan, np.nan, None)
        v, report = solved
        hold = controls_hold(ctx, model.variant_id) if has_controls(ctx) else None
    base_v = model.base_v()
    dv = voltage_gap(v, result.v, base_v, bounds.conventional)
    nominal = bounds.vpn_nominal_v
    if bounds.built_from is not model or nominal.size != bounds.pairs.shape[0]:
        # bounds built by hand or from another model: derive the nominal voltages from this one
        nominal = pair_nominal_v(model, bounds.pairs)
    excess_max = voltage_excess_pu(v, bounds.pairs, bounds.vpn_lo_v, bounds.vpn_hi_v, nominal)
    mode = bounds.trafo_thermal_mode
    loading = transformer_loadings(bounded_transformers(bounds, model), v, mode)
    over = {name: x for name, x in loading.items() if not x <= 1.0 + TOLERANCE_PU}
    line_load = line_loadings(bounded_lines(bounds, model), v)
    over_line = {name: x for name, x in line_load.items() if not x <= 1.0 + TOLERANCE_PU}
    # rated 0 VA: zero output to the NLP's accuracy (its base)
    zero_tol = TOLERANCE_PU * bounds.s_base_va
    over_rating = capability_circle_excess(
        np.r_[p_inv, result.dg_p_w],
        np.r_[q_inv, result.dg_q_var],
        np.r_[result.pv_s_rated_va, result.wind_s_rated_va, result.dg_s_rated_va],
        zero_tol,
    )
    beyond = {
        name: 1.0 + float(x)
        for name, x in zip(bounds.circle_names, over_rating, strict=True)
        if not x <= TOLERANCE_PU
    }
    # Active and reactive box bounds, as the evaluation scores them (opf/constraints.py): PV/wind
    # 0 <= p <= p_avail and |q| <= q_max per unit of the inverter rating; DG 0 <= p <= p_max and
    # |q| <= q_max per unit of p_max; storage |p - p_set| and |q| <= q_max per unit of its rating.
    over_box_inv = inverter_box_excess(
        p_inv,
        q_inv,
        np.r_[pv_p_avail, wind_p_avail],
        np.r_[pv_q_max, wind_q_max],
        np.r_[result.pv_s_rated_va, result.wind_s_rated_va],
        zero_tol,
    )
    beyond_box_inv = {
        name: float(x)
        for name, x in zip(bounds.inverter_names, over_box_inv, strict=True)
        if not x <= TOLERANCE_PU
    }
    over_box_dg = dg_box_excess(
        result.dg_p_w, result.dg_q_var, dg_p_max, result.dg_q_max_var, zero_tol
    )
    beyond_box_dg = {
        name: float(x)
        for name, x in zip(bounds.dg_names, over_box_dg, strict=True)
        if not x <= TOLERANCE_PU
    }
    over_box_bess = bess_box_excess(
        result.bess_p_w,
        result.bess_q_var,
        bess_p_set,
        result.bess_q_max_var,
        bess_s_rated,
        zero_tol,
    )
    beyond_box_bess = {
        name: float(x)
        for name, x in zip(bounds.bess_names, over_box_bess, strict=True)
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
    if beyond_box_inv:
        worst = max(beyond_box_inv, key=beyond_box_inv.__getitem__)
        failed.append(
            f"inverter box bound exceeded: {worst} by {beyond_box_inv[worst]:.2e} of its rating"
        )
    if beyond_box_dg:
        worst = max(beyond_box_dg, key=beyond_box_dg.__getitem__)
        failed.append(f"DG box bound exceeded: {worst} by {beyond_box_dg[worst]:.2e} of its p_max")
    if beyond_box_bess:
        worst = max(beyond_box_bess, key=beyond_box_bess.__getitem__)
        failed.append(
            f"storage box bound exceeded: {worst} by {beyond_box_bess[worst]:.2e} of its rating"
        )
    reason = "; ".join(failed) or None
    return Verification(reason is None, reason, True, dv, excess_max, hold)


def verify_schedule(
    limits: StorageLimits,
    e0_j: ArrayLike,
    dt_s: ArrayLike,
    periods: Sequence[OPFResult],
    names: Sequence[str],
    s_base_va: float,
) -> ScheduleCheck:
    """The storage schedule of ``periods`` (one result per period of ``dt_s`` seconds, their
    ``bess_p_w``, ``bess_q_var`` in ``names`` order) from the energies ``e0_j`` against ``limits``
    (:func:`~gridfm_datakit_distr.opf.constraints.storage_schedule_check`; a unit rated 0 at zero
    output to :data:`TOLERANCE_PU` of ``s_base_va``)."""
    p = np.array([r.bess_p_w for r in periods], dtype=np.float64).reshape(len(periods), -1)
    q = np.array([r.bess_q_var for r in periods], dtype=np.float64).reshape(len(periods), -1)
    return storage_schedule_check(limits, e0_j, dt_s, p, q, names, TOLERANCE_PU * s_base_va)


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


def controls_hold(ctx: DssContext, variant_id: str) -> bool:
    """Whether the controls keep the frozen state at the dispatch ``ctx`` holds: one more solve
    with ``ControlMode=STATIC`` from it, then the frozen state and ``ControlMode=OFF`` back."""
    frozen = read_state(ctx, variant_id, "as_is")
    try:
        ctx.command(f"Set ControlMode=STATIC MaxControlIter={MAX_CONTROL_ITER}")
        ctx.command("Set Mode=Snap")
        status = ctx.solve()
        moved = read_state(ctx, variant_id, "as_is")
    finally:
        apply_state(ctx, frozen)
        ctx.command("Set ControlMode=OFF")
    return status.converged and moved == frozen
