"""Dense constrained AC weighted least squares: the reference state estimator for small networks.

Principle. The estimate minimises the summed loss of the whitened residuals of the present
channels, ``r = W (h(V) - z)``
(:mod:`~gridfm_datakit_distr.measurements.operators`): ``W = diag(1 / sigma)`` by default, or a
:class:`~gridfm_datakit_distr.measurements.corruptions.WhiteningTransform` of correlated errors
(``W C Wᵀ = I`` over the present channels). The loss is SciPy's: ``linear`` is weighted (or,
whitened, generalized) least squares, ``1/2 ||r||²``; ``huber`` is quadratic up to
``|r| = f_scale`` and linear beyond, so a gross error pulls on the estimate with a bounded
force; ``soft_l1`` is a smooth version of it. Every reading stays in the fit: none is deleted.
The voltages are searched on the feasible set of the exact linear constraints only,
``x = x0 + N dy``
(:class:`~gridfm_datakit_distr.state_estimation.constraints.LinearConstraints`): every iterate
satisfies them to round-off, whatever the readings, and the unknowns are the ``n_free_vars``
entries of ``dy``. The Jacobian of ``r`` in ``dy`` is analytic,
:func:`~gridfm_datakit_distr.state_estimation.observability.reduced_weighted_jacobian`, and SciPy's
trust-region reflective ``least_squares`` iterates. The start is the projected flat nominal
point ``x0`` (``dy = 0``), or the projection of explicit ``initial_v``; never the truth.

Acceptance. A solve is ``ok`` only once every check passes, in this order: the voltages and
residuals are finite; the reference node sits on the positive real axis; the solution meets each
cluster's current balance to ``max_constraint_residual_a``, or to the round-off of the terms it
sums if larger
(:func:`~gridfm_datakit_distr.state_estimation.constraints.constraint_excess`); the reduced
Jacobian at the solution is locally observable (full rank, no undefined derivative) and not near
singular (a condition number within ``cond_threshold`` and a rank that holds with the cutoff
moved tenfold,
:class:`~gridfm_datakit_distr.state_estimation.observability.ObservabilityReport`); SciPy reports
convergence. The first failed check names the :data:`WLSStatus` and no voltage is returned. The
rank and conditioning are read on the ``1 / sigma`` weighting: a whitening changes the
conditioning by at most the condition number of ``W diag(sigma)``, never the rank.

Sign. Magnitudes and powers read the same at ``-V`` as at ``V``, and the constraints are
homogeneous, so without a phasor channel ``-V`` fits exactly as well: a solution with
``Re V_ref < 0`` is turned round. A phasor channel (``v_re``, ``v_im``, ``i_re``, ``i_im``) reads
``-V`` differently; a solution with a negative reference is then ``ambiguous_reference``.

Lost reference. A sample whose synchronized phasors all dropped out has the effective reference
``""`` or ``unsynchronized`` (:mod:`~gridfm_datakit_distr.measurements.noise`): no angle
reference, ``ambiguous_reference``, never the layout's reference in its place.

Estimator-safe input. A :class:`~gridfm_datakit_distr.measurements.types.NetworkMeasurementData`
is read through
:func:`~gridfm_datakit_distr.state_estimation.constraints.model_from_measurement_data`: the same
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

from gridfm_datakit_distr.measurements.corruptions import WhiteningTransform
from gridfm_datakit_distr.measurements.noise import UNSYNCHRONIZED
from gridfm_datakit_distr.measurements.operators import CompiledOperators, compile_operators
from gridfm_datakit_distr.measurements.types import (
    MeasurementLayout,
    NetworkMeasurementData,
    ObservationSet,
)
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.state_estimation.constraints import (
    ConstraintError,
    LinearConstraints,
    Reference,
    constraint_excess,
    constraint_residual,
    linear_constraints,
    model_from_measurement_data,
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
NO_REFERENCE = frozenset({"", UNSYNCHRONIZED})
"""Effective references of a sample that lost its synchronized phasors (module doc)."""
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
    """Largest current (A) by which an accepted solution may miss a cluster's balance, unless
    the round-off of the terms the balance sums is larger
    (:data:`~gridfm_datakit_distr.state_estimation.constraints.CONSTRAINT_ROUNDOFF`)."""
    min_ref_pu: float = 1e-4
    """Smallest ``Re V_ref`` (per unit of its base) of an accepted solution."""
    loss: Loss = "linear"
    """SciPy's loss: ``linear`` is weighted least squares; the others are robust to outliers."""
    f_scale: float = 1.345
    """Whitened residual at which a robust loss turns from quadratic to (sub)linear."""

    def __post_init__(self) -> None:
        for name in ("max_nfev", "max_dense_nodes"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.loss not in get_args(Loss):
            raise ValueError(f"loss must be one of {get_args(Loss)}, not {self.loss!r}")
        positive = {
            "ftol": self.ftol,
            "xtol": self.xtol,
            "gtol": self.gtol,
            "max_memory_mb": self.max_memory_mb,
            "cond_threshold": self.cond_threshold,
            "max_constraint_residual_a": self.max_constraint_residual_a,
            "min_ref_pu": self.min_ref_pu,
            "f_scale": self.f_scale,
        }
        for name, value in positive.items():
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive and finite, got {value}")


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
    """SciPy's cost at the last point, half the summed loss of ``r`` (``1/2 ||r||²`` under the
    ``linear`` loss); NaN when the solver did not run."""
    weighted_residual_norm: float = math.nan
    """``||r||_2`` at the last point."""
    optimality: float = math.nan
    """SciPy's first-order optimality, ``||J^T r||_inf`` (loss-weighted)."""
    max_constraint_residual_a: float = math.nan
    relative_constraint_residual: float = math.nan
    observability_start: ObservabilityReport | None = None
    observability_solution: ObservabilityReport | None = None
    weighted_residuals: NDArray[np.float64] | None = None
    """``r = W (h - z)`` over the present channels in layout order, read-only."""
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


def estimator_inputs(
    network: ElectricalModel | NetworkMeasurementData,
    layout: MeasurementLayout,
    observation: ObservationSet,
    reference: str | None,
    y_state: sp.csr_matrix | None,
) -> tuple[ElectricalModel, sp.csr_matrix | None, Reference | None]:
    """The model and admittance (S) an estimator reads from ``network``, and the angle
    reference: ``layout.reference`` when ``reference`` is None, None when lost
    (:data:`NO_REFERENCE`). ``ValueError`` if ``observation`` is not of ``layout`` or the
    reference is unknown."""
    if observation.channel_ids != layout.channel_ids:
        raise ValueError("the observation set lists other channels than the layout")
    if observation.layout_digest != layout.digest():
        raise ValueError("the observation set belongs to another layout (digest mismatch)")
    ref = layout.reference if reference is None else reference
    if ref not in NO_REFERENCE and ref not in get_args(Reference):
        raise ValueError(f"unknown reference {ref!r}; one of {get_args(Reference)}")
    resolved = None if ref in NO_REFERENCE else cast(Reference, ref)
    if isinstance(network, NetworkMeasurementData):
        model = model_from_measurement_data(network, layout=layout)
        return model, network.y_state if y_state is None else y_state, resolved
    return network, y_state, resolved


def reads_sign(layout: MeasurementLayout, present: NDArray[np.bool_]) -> bool:
    """Whether a present channel reads ``-V`` differently from ``V`` (module doc)."""
    channels = zip(layout.channels, present.tolist(), strict=True)
    return any(c.kind in SIGN_SENSITIVE_KINDS for c, on in channels if on)


def solve_wls_dense(
    network: ElectricalModel | NetworkMeasurementData,
    layout: MeasurementLayout,
    observation: ObservationSet,
    *,
    reference: str | None = None,
    config: WLSConfig | None = None,
    y_state: sp.csr_matrix | None = None,
    initial_v: NDArray[np.complex128] | None = None,
    whitening: WhiteningTransform | None = None,
) -> WLSResult:
    """The constrained WLS estimate of the node voltages from ``observation`` (module doc).
    ``reference`` defaults to the layout's; ``y_state`` (S) to the model's admittance, or the
    data's for :class:`NetworkMeasurementData`; ``initial_v`` (V) to the flat nominal start;
    ``whitening`` to ``diag(1 / sigma)``, and must cover exactly the present channels.
    ``ValueError`` if ``observation`` is not of ``layout``, the layout does not fit the
    network, the reference is unknown, the whitening covers other channels, or ``initial_v``
    is not finite node voltages; every other failure is a status."""
    start = time.perf_counter()
    cfg = config or WLSConfig()
    model, y_state, ref = estimator_inputs(network, layout, observation, reference, y_state)
    present = observation.present
    w = (
        WhiteningTransform.from_observations(observation.sigma, present)
        if whitening is None
        else whitening
    )
    if not np.array_equal(w.present_indices, np.flatnonzero(present)):
        raise ValueError("the whitening covers other channels than the present ones")
    if ref is None:
        reason = f"no angle reference: {reference!r} (the synchronized phasors were lost)"
        return _result(start, "ambiguous_reference", failure_reason=reason)
    if not present.any():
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
    problem = _Problem(compiled, constraints, observation, layout, w)
    dy0 = (
        np.zeros(constraints.n_free_vars)
        if initial_v is None
        else _projected(constraints, initial_v)
    )
    obs_start = problem.diagnose(
        constraints.to_complex(dy0), cfg, "flat_start" if initial_v is None else "initial_v"
    )
    n_present, n_free = int(present.sum()), constraints.n_free_vars
    if n_present < n_free:
        return _result(
            start,
            "rank_deficient",
            observability_start=obs_start,
            failure_reason=f"{n_present} present channels for {n_free} free variables",
        )
    try:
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
    except (ValueError, np.linalg.LinAlgError) as err:  # e.g. a start whose residuals overflow
        return _result(
            start,
            "invalid_result",
            observability_start=obs_start,
            failure_reason=f"solver failed: {err}",
        )
    return _verify(start, fit, problem, cfg, obs_start)


@dataclass(frozen=True, slots=True, eq=False)
class _Problem:
    """The whitened residuals and their reduced Jacobian over the present channels."""

    compiled: CompiledOperators
    constraints: LinearConstraints
    observation: ObservationSet
    layout: MeasurementLayout
    whitening: WhiteningTransform

    def weighted(self, v: NDArray[np.complex128]) -> NDArray[np.float64]:
        """``W (h(v) - z)`` over the present channels, in layout order."""
        obs, keep = self.observation, self.observation.present
        h = self.compiled.evaluate(v)[keep]
        return self.whitening.whiten_residual(h - obs.z[keep])

    def residual(self, dy: NDArray[np.float64]) -> NDArray[np.float64]:
        """:meth:`weighted` at ``dy``; NaN where a trial step overflows (SciPy then shrinks
        its trust region)."""
        v = self.constraints.to_complex(dy)
        if not np.isfinite(v).all():
            return np.full(int(self.observation.present.sum()), np.nan)
        return self.weighted(v)

    def jacobian(self, dy: NDArray[np.float64]) -> NDArray[np.float64]:
        """``W Dh N`` at ``dy``; an undefined magnitude derivative is a zero row, caught at
        the solution."""
        v = self.constraints.to_complex(dy)
        return reduced_weighted_jacobian(
            self.compiled,
            self.constraints,
            self.observation,
            v,
            layout=self.layout,
            whitening=self.whitening,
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
            whitening=self.whitening,
        )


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
        "objective": float(fit.cost),
        "weighted_residual_norm": float(np.linalg.norm(r)),
        "weighted_residuals": r,
        "max_constraint_residual_a": residual.max_current_residual_a,
        "relative_constraint_residual": residual.relative_residual,
    }
    if reference_failure is not None:
        status, reason = reference_failure
        return _result(start, status, failure_reason=reason, **run)
    tol_a = cfg.max_constraint_residual_a
    excess = constraint_excess(constraints.left_null_b, constraints.y_state, v, tol_a)
    if excess > 1.0:
        reason = f"constraints missed by {residual.max_current_residual_a:.3g} A "
        reason += f"({excess:.3g} times the scaled tolerance)"
        return _result(start, "invalid_result", failure_reason=reason, **run)
    obs = problem.diagnose(v, cfg, "solution")
    run["observability_solution"] = obs
    if not obs.is_locally_observable:
        reason = f"rank {obs.rank} of {obs.n_free_vars} at the solution, undefined channels "
        reason += f"{list(obs.undefined_channels)}"
        return _result(start, "rank_deficient", failure_reason=reason, **run)
    if obs.near_singular:
        reason = f"condition number {obs.condition_number:.3g} (threshold "
        reason += f"{cfg.cond_threshold:.3g}), rank cutoff-sensitive: {obs.cutoff_sensitive}"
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
    if v[ref].real < 0 and not reads_sign(problem.layout, problem.observation.present):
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


def _result(start: float, status: WLSStatus, **fields: Any) -> WLSResult:
    return WLSResult(status, time.perf_counter() - start, **fields)
