"""OPF evaluation metrics: a predicted dispatch checked by an OpenDSS power flow.

The predicted set-points of the PV units and dispatchable generators are set on a context that
holds the scenario (loads, storage set-points and source voltage set, controls frozen, the label
tolerance), the power flow is solved with the controls off, and the solution is measured
against the OPF's bounds (:mod:`gridfm_datakit_distr.opf.problem`), each as an excess per unit
(0 within the bound):

- voltage: ``|V_p - V_n|`` outside ``[vmin_pu, vmax_pu]`` of the pair's nominal voltage
  (:func:`~gridfm_datakit_distr.opf.support.vpn_bounds`), per unit of that voltage;
- transformers: the largest coil loading above 1
  (:func:`~gridfm_datakit_distr.opf.support.transformer_loading`) of every enabled rated
  transformer;
- lines: the largest conductor current above the ampacity, per unit of it
  (:func:`~gridfm_datakit_distr.opf.support.line_loading`), of every rated line and switch;
- inverters: ``|p + jq|`` of a PV unit above its rating, per unit of it;
- control bounds: ``0 <= p <= p_avail`` and ``|q| <= q_max`` of a PV unit, per unit of its rating;
  ``0 <= p <= p_max`` and ``0 <= q <= p_max`` of a dispatchable generator, per unit of ``p_max``.

A unit whose scale (rating or ``p_max``) is 0 has an infinite excess at any nonzero output. The
dispatch is feasible when the power flow converges, every load and generator meets its set-point
(:func:`~gridfm_datakit_distr.validate.setpoints.setpoint_report`) and every excess is within
the tolerance. Its objective is the OPF's, ``sum c2 p^2 + c1 p`` over the source (the active power
it delivers at the solved voltages,
:func:`~gridfm_datakit_distr.extract.source.source_active_power`), the PV units and the
generators, compared with the label's. The dispatch error needs no power flow
(:func:`dispatch_error`).

Importing this module imports neither the engine nor CasADi; :func:`evaluate_opf_dispatch`
needs an engine context.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.evaluation.metrics import ErrorSummary, _plain
from gridfm_datakit_distr.extract.source import Source, source_active_power
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel
from gridfm_datakit_distr.model.ground import pair_nominal_v
from gridfm_datakit_distr.opf.support import (
    TOLERANCE_PU,
    line_loading,
    rated_lines,
    transformer_loading,
    vpn_bounds,
)

if TYPE_CHECKING:
    from gridfm_datakit_distr.engine.context import DssContext

FloatArray = NDArray[np.float64]


def _empty() -> FloatArray:
    return np.zeros(0)


@dataclass(frozen=True, slots=True, eq=False)
class OPFDispatch:
    """Set-points of the PV units and dispatchable generators (W, var), in the order of
    :attr:`OPFScenarioSpec.pv_names` and :attr:`OPFScenarioSpec.dg_names`."""

    pv_p_w: FloatArray
    pv_q_var: FloatArray
    dg_p_w: FloatArray = field(default_factory=_empty)
    dg_q_var: FloatArray = field(default_factory=_empty)

    @property
    def p_w(self) -> FloatArray:
        """Active powers, PV units then generators."""
        return np.concatenate([self.pv_p_w, self.dg_p_w]).astype(np.float64)

    @property
    def q_var(self) -> FloatArray:
        return np.concatenate([self.pv_q_var, self.dg_q_var]).astype(np.float64)


@dataclass(frozen=True, slots=True, eq=False)
class OPFScenarioSpec:
    """One scenario's OPF: its controls, their limits and costs, the voltage bounds and its
    label (all stored in the dataset: ``scenarios/der``, ``opf/opf_der``, ``opf/opf_meta``,
    ``scenarios/scenario_meta``)."""

    pv_names: tuple[str, ...]
    """Generator names of the PV units, e.g. ``Generator.pv_h2``."""
    dg_names: tuple[str, ...]
    pv_p_avail_w: FloatArray
    pv_s_rated_va: FloatArray
    pv_q_max_var: FloatArray
    dg_p_max_w: FloatArray
    """Each generator's available capacity ``a · P^max`` (W), the bound of its p and q."""
    source_c1: float
    source_c2: float
    der_c1: FloatArray
    """``c1`` of the PV units, then the generators (per W)."""
    der_c2: FloatArray
    source_v_pu: float
    vmin_pu: float
    vmax_pu: float
    label_objective: float
    label_dispatch: OPFDispatch
    source_u2: float = 0.0
    source_u2_angle_rad: float | None = None

    def objective(self, p_source_w: float, p_w: FloatArray) -> float:
        """``c2 p^2 + c1 p`` summed over the source and the controls (``p_w``: PV, then DG)."""
        return float(
            self.source_c1 * p_source_w
            + self.source_c2 * p_source_w**2
            + self.der_c1 @ p_w
            + self.der_c2 @ p_w**2
        )


@dataclass(frozen=True, slots=True)
class DispatchError:
    """Errors of a predicted dispatch against the label, over every PV unit and generator
    (0 without units); ``p_rel_l1 = sum |dp| / sum |p_label|``, NaN when the label is all zero
    and the prediction is not."""

    p_mae_w: float
    p_rmse_w: float
    p_max_w: float
    q_mae_var: float
    q_rmse_var: float
    q_max_var: float
    p_rel_l1: float


def _check(spec: OPFScenarioSpec, d: OPFDispatch, name: str) -> None:
    n_pv, n_dg = len(spec.pv_names), len(spec.dg_names)
    shapes = {
        f"{name}.pv_p_w": (d.pv_p_w, n_pv),
        f"{name}.pv_q_var": (d.pv_q_var, n_pv),
        f"{name}.dg_p_w": (d.dg_p_w, n_dg),
        f"{name}.dg_q_var": (d.dg_q_var, n_dg),
        "spec.pv_p_avail_w": (spec.pv_p_avail_w, n_pv),
        "spec.pv_s_rated_va": (spec.pv_s_rated_va, n_pv),
        "spec.pv_q_max_var": (spec.pv_q_max_var, n_pv),
        "spec.dg_p_max_w": (spec.dg_p_max_w, n_dg),
        "spec.der_c1": (spec.der_c1, n_pv + n_dg),
        "spec.der_c2": (spec.der_c2, n_pv + n_dg),
    }
    for key, (values, n) in shapes.items():
        if np.shape(values) != (n,):
            raise ValueError(f"{key}: expected {n} values, got shape {np.shape(values)}")


def dispatch_error(predicted: OPFDispatch, label: OPFDispatch) -> DispatchError:
    """The :class:`DispatchError` of ``predicted`` against ``label`` (no engine)."""
    p_hat, p = predicted.p_w, label.p_w
    q_hat, q = predicted.q_var, label.q_var
    if p_hat.shape != p.shape or q_hat.shape != q.shape:
        raise ValueError(f"dispatches of different sizes: {p_hat.shape}, {p.shape}")
    if p.size == 0:
        return DispatchError(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    dp, dq = np.abs(p_hat - p), np.abs(q_hat - q)
    total = float(np.sum(np.abs(p)))
    moved = float(np.sum(dp))
    return DispatchError(
        p_mae_w=float(dp.mean()),
        p_rmse_w=float(np.sqrt(np.mean(dp**2))),
        p_max_w=float(dp.max()),
        q_mae_var=float(dq.mean()),
        q_rmse_var=float(np.sqrt(np.mean(dq**2))),
        q_max_var=float(dq.max()),
        p_rel_l1=moved / total if total > 0 else (0.0 if moved == 0 else math.nan),
    )


def _relative(excess: FloatArray, scale: FloatArray) -> float:
    """Largest ``excess / scale`` (0 within bounds); an excess on a unit of scale 0, or of a
    non-finite control, is infinite."""
    excess = np.asarray(excess, dtype=np.float64)
    excess = np.where(np.isnan(excess), np.inf, np.maximum(excess, 0.0))
    scale = np.asarray(scale, dtype=np.float64)
    ratio = np.divide(excess, scale, out=np.where(excess > 0, np.inf, 0.0), where=scale > 0)
    return float(np.max(ratio, initial=0.0))


def inverter_excess(spec: OPFScenarioSpec, d: OPFDispatch) -> float:
    """Largest ``|p + jq| / s_rated - 1`` over the PV units, 0 within the ratings."""
    s = np.hypot(d.pv_p_w, d.pv_q_var)
    return _relative(s - spec.pv_s_rated_va, spec.pv_s_rated_va)


def control_bound_excess(spec: OPFScenarioSpec, d: OPFDispatch) -> float:
    """Largest excess of a control over its box bound (module docstring), 0 within them."""
    pv = np.max(
        [
            -d.pv_p_w,
            d.pv_p_w - spec.pv_p_avail_w,
            np.abs(d.pv_q_var) - spec.pv_q_max_var,
        ],
        axis=0,
        initial=0.0,
    )
    dg = np.max(
        [-d.dg_p_w, d.dg_p_w - spec.dg_p_max_w, -d.dg_q_var, d.dg_q_var - spec.dg_p_max_w],
        axis=0,
        initial=0.0,
    )
    return max(_relative(pv, spec.pv_s_rated_va), _relative(dg, spec.dg_p_max_w))


@dataclass(frozen=True, slots=True)
class OPFScenarioEvaluation:
    """One predicted dispatch after an OpenDSS power flow (excesses per unit, NaN where the
    power flow did not converge; the objective in the label's units)."""

    converged: bool
    setpoints_ok: bool
    feasible: bool
    voltage_excess_pu: float
    transformer_excess_pu: float
    line_excess_pu: float
    inverter_excess_pu: float
    control_bound_excess_pu: float
    objective_pred: float
    objective_gap_abs: float
    """``objective_pred - label_objective``."""
    objective_gap_rel: float
    """``objective_gap_abs / max(|label_objective|, 1)``."""
    dispatch: DispatchError


def evaluate_opf_dispatch(
    ctx: DssContext,
    model: ElectricalModel,
    source: Source,
    spec: OPFScenarioSpec,
    predicted: OPFDispatch,
    *,
    tol_pu: float = TOLERANCE_PU,
) -> OPFScenarioEvaluation:
    """Evaluate ``predicted`` in the scenario ``ctx`` holds (module docstring). ``model`` is the
    variant's model at the scenario's network state (the Yprims of its transformers at their
    taps), ``source`` the variant's (:func:`~gridfm_datakit_distr.extract.source.read_source`,
    or the stored ``variants/source``). The generators get back their outputs afterwards, also
    when the power flow fails. ``ValueError`` on dispatches of the wrong size or a model
    without the Yprim of an enabled power-delivery element."""
    from gridfm_datakit_distr.validate.setpoints import setpoint_report  # needs the engine

    _check(spec, predicted, "predicted")
    _check(spec, spec.label_dispatch, "label_dispatch")
    missing = [e.name for e in model.elements if e.enabled and e.is_pd and e.yprim is None]
    if missing:
        raise ValueError(f"{model.variant_id}: no Yprim for {', '.join(missing[:3])}: pass the "
                         "model at the scenario's network state")  # fmt: skip
    names = spec.pv_names + spec.dg_names
    api = ctx.api
    before: list[tuple[float, float]] = []
    v: NDArray[np.complex128] | None = None
    setpoints_ok = False
    try:
        for name, p_w, q_var in zip(names, predicted.p_w, predicted.q_var, strict=True):
            api.Generators.Name(name.split(".", 1)[1])
            before.append((float(api.Generators.kW()), float(api.Generators.kvar())))
            api.Generators.kW(float(p_w) / 1e3)
            api.Generators.kvar(float(q_var) / 1e3)
        ctx.command("Set ControlMode=OFF")
        ctx.command("Set Mode=Snap")
        if ctx.solve().converged:
            setpoints_ok = setpoint_report(ctx).passes()
            v = ctx.ynode_voltages()[ctx.ynode_positions(n.opendss_node for n in model.nodes)]
    finally:
        for name, (kw, kvar) in zip(names, before, strict=False):
            api.Generators.Name(name.split(".", 1)[1])
            api.Generators.kW(kw)
            api.Generators.kvar(kvar)
    inverter = inverter_excess(spec, predicted)
    control = control_bound_excess(spec, predicted)
    dispatch = dispatch_error(predicted, spec.label_dispatch)
    if v is None:
        nan = math.nan
        return OPFScenarioEvaluation(
            False, False, False, nan, nan, nan, inverter, control, nan, nan, nan, dispatch
        )
    pairs, lo, hi = vpn_bounds(model, spec.vmin_pu, spec.vmax_pu)
    neutral = np.where(pairs[:, 1] == GROUND, 0.0, v[np.maximum(pairs[:, 1], 0)])
    vpn = np.abs(v[pairs[:, 0]] - neutral)
    over = np.maximum(vpn - hi, lo - vpn) / pair_nominal_v(model, pairs)
    voltage = max(float(np.max(over, initial=0.0)), 0.0)
    transformers = [
        transformer_loading(e, v)
        for e in model.elements
        if e.enabled and e.element_class == "transformer" and e.rating_va
    ]
    transformer = max(max(transformers, default=0.0) - 1.0, 0.0)
    line = max(max((line_loading(e, v) for e in rated_lines(model)), default=0.0) - 1.0, 0.0)
    p_source = source_active_power(
        source, v, spec.source_v_pu, spec.source_u2, spec.source_u2_angle_rad
    )
    objective = spec.objective(p_source, predicted.p_w)
    gap = objective - spec.label_objective
    feasible = setpoints_ok and all(
        x <= tol_pu for x in (voltage, transformer, line, inverter, control)
    )
    return OPFScenarioEvaluation(
        converged=True,
        setpoints_ok=setpoints_ok,
        feasible=feasible,
        voltage_excess_pu=voltage,
        transformer_excess_pu=transformer,
        line_excess_pu=line,
        inverter_excess_pu=inverter,
        control_bound_excess_pu=control,
        objective_pred=objective,
        objective_gap_abs=gap,
        objective_gap_rel=gap / max(abs(spec.label_objective), 1.0),
        dispatch=dispatch,
    )


@dataclass(frozen=True, slots=True)
class OPFMetrics:
    """OPF metrics over scenarios. Rates over every scenario; excesses and objective gaps over
    the scenarios where they are defined (the power flow converged; inverter and control bounds
    always), ``feasible_objective_gap_rel`` over the feasible ones; dispatch errors: the
    distribution over scenarios of each scenario's value."""

    n_scenarios: int
    convergence_rate: float
    feasibility_rate: float
    voltage_excess_pu: ErrorSummary
    transformer_excess_pu: ErrorSummary
    line_excess_pu: ErrorSummary
    inverter_excess_pu: ErrorSummary
    control_bound_excess_pu: ErrorSummary
    objective_gap_abs: ErrorSummary
    objective_gap_rel: ErrorSummary
    feasible_objective_gap_rel: ErrorSummary
    p_mae_w: ErrorSummary
    p_rmse_w: ErrorSummary
    p_max_w: ErrorSummary
    q_mae_var: ErrorSummary
    q_rmse_var: ErrorSummary
    q_max_var: ErrorSummary
    p_rel_l1: ErrorSummary
    """Over the scenarios where it is defined (:class:`DispatchError`)."""

    def to_dict(self) -> dict[str, Any]:
        """Plain Python values (``json.dumps`` writes them; NaN where undefined)."""
        out = _plain(self)
        assert isinstance(out, dict)
        return out


def _defined(values: Sequence[float]) -> ErrorSummary:
    return ErrorSummary.of(np.array([x for x in values if not math.isnan(x)], dtype=np.float64))


def aggregate_opf(evaluations: Sequence[OPFScenarioEvaluation]) -> OPFMetrics:
    """The metrics of ``evaluations`` (:class:`OPFMetrics`; rates NaN without scenarios)."""
    n = len(evaluations)

    def rate(count: int) -> float:
        return count / n if n else math.nan

    def summary(name: str) -> ErrorSummary:
        return _defined([float(getattr(e, name)) for e in evaluations])

    def dispatch(name: str) -> ErrorSummary:  # NaN only from a non-finite prediction: kept
        return ErrorSummary.of([float(getattr(e.dispatch, name)) for e in evaluations])

    return OPFMetrics(
        n_scenarios=n,
        convergence_rate=rate(sum(e.converged for e in evaluations)),
        feasibility_rate=rate(sum(e.feasible for e in evaluations)),
        voltage_excess_pu=summary("voltage_excess_pu"),
        transformer_excess_pu=summary("transformer_excess_pu"),
        line_excess_pu=summary("line_excess_pu"),
        inverter_excess_pu=summary("inverter_excess_pu"),
        control_bound_excess_pu=summary("control_bound_excess_pu"),
        objective_gap_abs=summary("objective_gap_abs"),
        objective_gap_rel=summary("objective_gap_rel"),
        feasible_objective_gap_rel=_defined(
            [e.objective_gap_rel for e in evaluations if e.feasible]
        ),
        p_mae_w=dispatch("p_mae_w"),
        p_rmse_w=dispatch("p_rmse_w"),
        p_max_w=dispatch("p_max_w"),
        q_mae_var=dispatch("q_mae_var"),
        q_rmse_var=dispatch("q_rmse_var"),
        q_max_var=dispatch("q_max_var"),
        p_rel_l1=_defined([e.dispatch.p_rel_l1 for e in evaluations]),
    )
