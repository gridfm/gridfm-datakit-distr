"""Dense constrained AC weighted least squares: the reference state estimator for small networks.

Principle. The estimate minimises ``1/2 ||r||^2`` over the present channels, each residual
whitened by its standard deviation, ``r_i = (h_i(V) - z_i) / sigma_i``
(:mod:`~gridfm_datakit_distr.measurements.operators`). The voltages are searched on the
feasible set of the exact linear constraints only, ``x = x0 + N dy``
(:class:`~gridfm_datakit_distr.state_estimation.constraints.LinearConstraints`): every iterate
satisfies them to round-off, whatever the readings, and the unknowns are the ``n_free_vars``
entries of ``dy``. The Jacobian of ``r`` in ``dy`` is analytic,
:func:`~gridfm_datakit_distr.state_estimation.observability.reduced_weighted_jacobian`, and SciPy's
trust-region reflective ``least_squares`` iterates. The start is the projected flat nominal
point ``x0`` (``dy = 0``), or the projection of explicit ``initial_v``; never the truth.

Acceptance. A solve is ``ok`` only once every check passes, in this order: the voltages and
residuals are finite; the reference node sits on the positive real axis; the solution meets the
constraints to ``max_constraint_residual_a``; the reduced Jacobian at the solution has full rank,
no undefined derivative and a condition number within ``cond_threshold``; SciPy reports
convergence. The first failed check names the :data:`WLSStatus` and no voltage is returned.

Sign. Magnitudes and powers read the same at ``-V`` as at ``V``, and the constraints are
homogeneous, so without a phasor channel ``-V`` fits exactly as well: a solution with
``Re V_ref < 0`` is turned round. A phasor channel (``v_re``, ``v_im``, ``i_re``, ``i_im``) reads
``-V`` differently; a solution with a negative reference is then ``ambiguous_reference``.

Estimator-safe input. :func:`model_from_measurement_data` rebuilds, from
:class:`~gridfm_datakit_distr.measurements.types.NetworkMeasurementData` alone, a model with the
same nodes and PD elements and one anonymous unit per allowed device branch: the same
constraints and operators as the network's own model, without unit names or setpoints.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Literal, cast, get_args

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, least_squares

from gridfm_datakit_distr.measurements.operators import CompiledOperators, compile_operators
from gridfm_datakit_distr.measurements.types import (
    MeasurementLayout,
    NetworkMeasurementData,
    ObservationSet,
)
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element, Node
from gridfm_datakit_distr.state_estimation.constraints import (
    ConstraintError,
    LinearConstraints,
    Reference,
    constraint_residual,
    linear_constraints,
)
from gridfm_datakit_distr.state_estimation.observability import (
    ObservabilityReport,
    diagnose_observability,
    reduced_weighted_jacobian,
)

WLSStatus = Literal[
    "ok",
    "no_measurements",
    "rank_deficient",
    "ill_conditioned",
    "ambiguous_reference",
    "unsupported",
    "size_limit",
    "not_converged",
    "invalid_result",
]
Loss = Literal["linear", "huber", "soft_l1"]

SIGN_SENSITIVE_KINDS = frozenset({"v_re", "v_im", "i_re", "i_im"})
"""Channels whose reading changes sign with ``V -> -V``; magnitudes and powers do not."""
REF_IM_REL = 1e-8
"""Largest ``|Im V_ref|`` accepted, per unit of the reference node's base voltage (the
parameterization holds it at exactly 0)."""


@dataclass(frozen=True, slots=True)
class WLSConfig:
    """Settings of :func:`solve_wls_dense`."""

    max_nfev: int = 200
    """Residual evaluations SciPy may spend; reaching it is ``not_converged``."""
    ftol: float = 1e-10
    xtol: float = 1e-10
    gtol: float = 1e-10
    max_dense_nodes: int = 250
    max_memory_mb: float = 128.0
    cond_threshold: float = 1e10
    """Largest condition number of the reduced weighted Jacobian at an accepted solution."""
    rcond: float | None = None
    """Relative singular-value cutoff of the rank (None: NumPy's ``matrix_rank`` default)."""
    max_constraint_residual_a: float = 1e-6
    """Largest current (A) by which an accepted solution may miss the linear constraints."""
    min_ref_pu: float = 1e-4
    """Smallest ``Re V_ref`` (per unit of its base) of an accepted solution."""
    loss: Loss = "linear"
    """SciPy's loss: ``linear`` is weighted least squares; the others are robust to outliers."""
    f_scale: float = 1.345
    """Whitened residual at which a robust loss turns from quadratic to (sub)linear."""

    def __post_init__(self) -> None:
        if self.max_nfev < 1:
            raise ValueError(f"max_nfev must be >= 1, got {self.max_nfev}")
        if self.loss not in get_args(Loss):
            raise ValueError(f"loss must be one of {get_args(Loss)}, not {self.loss!r}")
        positive = {
            "ftol": self.ftol,
            "xtol": self.xtol,
            "gtol": self.gtol,
            "max_memory_mb": self.max_memory_mb,
            "cond_threshold": self.cond_threshold,
            "min_ref_pu": self.min_ref_pu,
            "f_scale": self.f_scale,
        }
        for name, value in positive.items():
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive and finite, got {value}")
        if not (
            math.isfinite(self.max_constraint_residual_a) and self.max_constraint_residual_a >= 0
        ):
            raise ValueError(
                f"max_constraint_residual_a must be finite and >= 0, "
                f"got {self.max_constraint_residual_a}"
            )


@dataclass(frozen=True, slots=True, eq=False)
class WLSResult:
    """The outcome of one estimate. Diagnostics of the last point SciPy reached are filled in
    whenever the solver ran; ``v_est`` only when ``status`` is ``ok``."""

    status: WLSStatus
    wall_time_s: float
    """Wall time of the whole call (s)."""
    v_est: NDArray[np.complex128] | None = None
    """Estimated node voltages (V), read-only; None unless ``status`` is ``ok``."""
    iterations: int = 0
    """Accepted steps: every Jacobian evaluation after the first follows one."""
    nfev: int = 0
    njev: int = 0
    objective: float = math.nan
    """``1/2 sum r_i^2`` at the last point; NaN when the solver did not run."""
    weighted_residual_norm: float = math.nan
    """``||r||_2`` at the last point."""
    optimality: float = math.nan
    """SciPy's first-order optimality, ``||J^T r||_inf`` (loss-weighted)."""
    max_constraint_residual_a: float = math.nan
    relative_constraint_residual: float = math.nan
    observability_start: ObservabilityReport | None = None
    observability_solution: ObservabilityReport | None = None
    weighted_residuals: NDArray[np.float64] | None = None
    """``r`` over the present channels in layout order, read-only."""
    termination_message: str = ""
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        if (self.status == "ok") != (self.v_est is not None):
            raise ValueError("v_est is given exactly when the status is ok")
        for name in ("v_est", "weighted_residuals"):
            array = getattr(self, name)
            if array is not None:
                array = np.array(array, copy=True)
                array.flags.writeable = False
                object.__setattr__(self, name, array)


def model_from_measurement_data(
    data: NetworkMeasurementData, *, layout: MeasurementLayout | None = None
) -> ElectricalModel:
    """The model an estimator may build from ``data``: its nodes, its PD elements (Yprims at
    their element indices), a disabled placeholder at every other index up to the largest one
    ``data`` or ``layout`` names, and after them one anonymous single-branch unit per allowed
    device branch. :func:`linear_constraints` and :func:`compile_operators` read the same
    model as from the network's own (module doc)."""
    grounded = set(data.grounded_nodes.tolist())
    sources = set(data.source_nodes.tolist())
    nodes = [
        Node(k, bus, conductor, f"{bus}.{conductor}", base / 1e3, is_grounded=k in grounded,
             is_source=k in sources, kv_nominal_ln=None if nominal == base else nominal / 1e3)
        for k, (bus, conductor, base, nominal) in enumerate(
            zip(data.node_buses, data.node_conductors, data.base_v.tolist(),
                data.nominal_v.tolist(), strict=True)
        )
    ]  # fmt: skip
    pd = {
        int(idx): Element(int(idx), name, cls, True, [list(t) for t in terminals], yprim)
        for idx, name, cls, terminals, yprim in zip(
            data.pd_element_indices.tolist(), data.pd_element_names, data.pd_element_classes,
            data.pd_terminals, data.pd_yprims, strict=True,
        )
    }  # fmt: skip
    named = [] if layout is None else _element_indices(layout)
    n = 1 + max([*pd, *named], default=-1)
    elements = [
        pd[i] if i in pd else Element(i, f"hidden:{i}", "load", False, [[GROUND]], enabled=False)
        for i in range(n)
    ]
    elements += [
        Element(n + j, f"unit_branch:{j}", "load", False, [[p, q]], n_phases=1, is_delta=False)
        for j, (p, q) in enumerate(data.allowed_device_branches)
    ]
    return ElectricalModel(data.network_id, data.variant_id, nodes, elements)


def solve_wls_dense(
    network: ElectricalModel | NetworkMeasurementData,
    layout: MeasurementLayout,
    observation: ObservationSet,
    *,
    reference: str | None = None,
    config: WLSConfig | None = None,
    y_state: sp.csr_matrix | None = None,
    initial_v: NDArray[np.complex128] | None = None,
) -> WLSResult:
    """The constrained WLS estimate of the node voltages from ``observation`` (module doc).
    ``reference`` defaults to the layout's; ``y_state`` (S) to the model's admittance, or the
    data's for :class:`NetworkMeasurementData`; ``initial_v`` (V) to the flat nominal start.
    ``ValueError`` if ``observation`` is not of ``layout``, the layout does not fit the
    network, or ``initial_v`` is not finite node voltages; every other failure is a status."""
    start = time.perf_counter()
    cfg = config or WLSConfig()
    if observation.channel_ids != layout.channel_ids:
        raise ValueError("the observation set lists other channels than the layout")
    if observation.layout_digest != layout.digest():
        raise ValueError("the observation set belongs to another layout (digest mismatch)")
    if isinstance(network, NetworkMeasurementData):
        model = model_from_measurement_data(network, layout=layout)
        y_state = network.y_state if y_state is None else y_state
    else:
        model = network
    ref = cast(Reference, reference or layout.reference)
    if not observation.present.any():
        return _result(start, "no_measurements", failure_reason="no channel is present")
    try:
        constraints = linear_constraints(
            model,
            ref,
            y_state=y_state,
            max_dense_nodes=cfg.max_dense_nodes,
            max_memory_mb=cfg.max_memory_mb,
        )
    except ConstraintError as err:
        return _result(start, err.status, failure_reason=str(err))
    compiled = compile_operators(model, layout, y_state=constraints.y_state)
    problem = _Problem(compiled, constraints, observation, layout)
    dy0 = (
        np.zeros(constraints.n_free_vars)
        if initial_v is None
        else _projected(constraints, initial_v)
    )
    obs_start = problem.diagnose(
        constraints.to_complex(dy0), cfg, "flat_start" if initial_v is None else "initial_v"
    )
    n_present, n_free = int(observation.present.sum()), constraints.n_free_vars
    if n_present < n_free:
        return _result(
            start,
            "rank_deficient",
            observability_start=obs_start,
            failure_reason=f"{n_present} present channels for {n_free} free variables",
        )
    fit = least_squares(
        problem.residual,
        dy0,
        jac=problem.jacobian,
        method="trf",
        x_scale=1.0,
        loss=cfg.loss,
        f_scale=cfg.f_scale,
        max_nfev=cfg.max_nfev,
        ftol=cfg.ftol,
        xtol=cfg.xtol,
        gtol=cfg.gtol,
    )
    return _verify(start, fit, problem, cfg, obs_start)


@dataclass(frozen=True, slots=True, eq=False)
class _Problem:
    """The whitened residuals and their reduced Jacobian over the present channels."""

    compiled: CompiledOperators
    constraints: LinearConstraints
    observation: ObservationSet
    layout: MeasurementLayout

    def weighted(self, v: NDArray[np.complex128]) -> NDArray[np.float64]:
        """``(h(v) - z) / sigma`` over the present channels, in layout order."""
        obs, keep = self.observation, self.observation.present
        h = self.compiled.evaluate(v)[keep]
        return np.asarray((h - obs.z[keep]) / obs.sigma[keep], dtype=np.float64)

    def residual(self, dy: NDArray[np.float64]) -> NDArray[np.float64]:
        """:meth:`weighted` at ``dy``; NaN where a trial step overflows (SciPy then shrinks
        its trust region)."""
        v = self.constraints.to_complex(dy)
        if not np.isfinite(v).all():
            return np.full(int(self.observation.present.sum()), np.nan)
        return self.weighted(v)

    def jacobian(self, dy: NDArray[np.float64]) -> NDArray[np.float64]:
        """``diag(1 / sigma) Dh N`` at ``dy``; an undefined magnitude derivative is a zero
        row, caught at the solution."""
        v = self.constraints.to_complex(dy)
        return reduced_weighted_jacobian(
            self.compiled, self.constraints, self.observation, v, layout=self.layout
        )[0]

    def diagnose(
        self, v: NDArray[np.complex128], cfg: WLSConfig, point: str
    ) -> ObservabilityReport:
        return diagnose_observability(
            self.compiled,
            self.constraints,
            self.observation,
            v,
            layout=self.layout,
            evaluation_point=point,
            rcond=cfg.rcond,
            cond_threshold=cfg.cond_threshold,
        )

    def sign_sensitive(self) -> bool:
        """Whether a present channel reads ``-V`` differently from ``V`` (module doc)."""
        present = self.observation.present.tolist()
        channels = zip(self.layout.channels, present, strict=True)
        return any(c.kind in SIGN_SENSITIVE_KINDS for c, on in channels if on)


def _verify(
    start: float,
    fit: OptimizeResult,
    problem: _Problem,
    cfg: WLSConfig,
    obs_start: ObservabilityReport,
) -> WLSResult:
    """The acceptance checks of the module doc on SciPy's last point."""
    constraints = problem.constraints
    run: dict[str, Any] = {
        "iterations": max(int(fit.njev) - 1, 0),
        "nfev": int(fit.nfev),
        "njev": int(fit.njev),
        "optimality": float(fit.optimality),
        "observability_start": obs_start,
        "termination_message": str(fit.message),
    }
    v = constraints.to_complex(np.asarray(fit.x, dtype=np.float64))
    if not (np.isfinite(v).all() and np.isfinite(fit.fun).all()):
        return _result(start, "invalid_result", failure_reason="non-finite solution", **run)
    v, reference_failure = _referenced(v, problem, cfg)
    r = problem.weighted(v)
    residual = constraint_residual(constraints, v)
    run |= {
        "objective": 0.5 * float(r @ r),
        "weighted_residual_norm": float(np.linalg.norm(r)),
        "weighted_residuals": r,
        "max_constraint_residual_a": residual.max_current_residual_a,
        "relative_constraint_residual": residual.relative_residual,
    }
    if reference_failure is not None:
        status, reason = reference_failure
        return _result(start, status, failure_reason=reason, **run)
    if residual.max_current_residual_a > cfg.max_constraint_residual_a:
        reason = f"constraints missed by {residual.max_current_residual_a:.3g} A"
        return _result(start, "invalid_result", failure_reason=reason, **run)
    obs = problem.diagnose(v, cfg, "solution")
    run["observability_solution"] = obs
    n_free = constraints.n_free_vars
    if obs.rank < n_free or obs.undefined_channels:
        reason = f"rank {obs.rank} of {n_free} at the solution, undefined channels "
        reason += f"{list(obs.undefined_channels)}"
        return _result(start, "rank_deficient", failure_reason=reason, **run)
    if obs.condition_number > cfg.cond_threshold:
        reason = f"condition number {obs.condition_number:.3g} > {cfg.cond_threshold:.3g}"
        return _result(start, "ill_conditioned", failure_reason=reason, **run)
    if not fit.success:
        return _result(start, "not_converged", failure_reason=str(fit.message), **run)
    return _result(start, "ok", v_est=v, **run)


def _referenced(
    v: NDArray[np.complex128], problem: _Problem, cfg: WLSConfig
) -> tuple[NDArray[np.complex128], tuple[WLSStatus, str] | None]:
    """``v`` turned round when that reads the same and puts ``Re V_ref`` back above 0
    (module doc), and the status and reason of a reference that is still not on the positive
    real axis; no check without reference node."""
    ref = problem.constraints.ref_node_idx
    if ref is None:
        return v, None
    base = float(problem.constraints.coordinates.v_scale[ref])
    if v[ref].real < 0 and not problem.sign_sensitive():
        v = -v
    if abs(v[ref].imag) > REF_IM_REL * base:
        return v, ("invalid_result", f"Im V_ref = {v[ref].imag:.3g} V off the real axis")
    if not v[ref].real > cfg.min_ref_pu * base:
        reason = f"Re V_ref = {v[ref].real:.6g} V: the reference angle is not defined"
        return v, ("ambiguous_reference", reason)
    return v, None


def _projected(
    constraints: LinearConstraints, initial_v: NDArray[np.complex128]
) -> NDArray[np.float64]:
    v = np.asarray(initial_v, dtype=np.complex128)
    if not np.isfinite(v).all():
        raise ValueError("initial_v must be finite")
    return constraints.project(v)


def _element_indices(layout: MeasurementLayout) -> list[int]:
    """Every element index ``layout`` names, by a sensor or a channel."""
    named = [idx for sensor in layout.sensors for idx in sensor.element_indices]
    return named + [c.element_idx for c in layout.channels if c.element_idx is not None]


def _result(start: float, status: WLSStatus, **fields: Any) -> WLSResult:
    return WLSResult(status, time.perf_counter() - start, **fields)
