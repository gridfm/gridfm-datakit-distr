"""Robust constrained state estimation, and bad-data detection calibrated on validation data.

Estimator. The node voltages move on the feasible set ``x = x0 + N dy`` of the exact linear
constraints (:mod:`~gridfm_datakit_distr.state_estimation.constraints`), from the flat start
``dy = 0``. With ``W`` the whitening of the present channels
(:class:`~gridfm_datakit_distr.measurements.corruptions.WhiteningTransform`; ``1 / sigma`` when
none is given), the residual ``r(dy) = W (h(x0 + N dy) - z)`` is standardized, and
:func:`scipy.optimize.least_squares` minimizes ``sum_i rho(r_i)``: ``linear`` is weighted least
squares, ``rho(r) = r²``; ``huber`` is quadratic up to ``|r| = f_scale`` and linear beyond, so a
gross error pulls on the estimate with a bounded force instead of one growing with its size;
``soft_l1`` is a smooth version of the latter. Every reading stays in the fit: none is deleted.

Status. After the fit, the point is checked against the constraints (``invalid_result``), the
solver's convergence (``not_converged``) and the local observability at the solution
(:func:`~gridfm_datakit_distr.state_estimation.observability.diagnose_observability`, weighted
by ``1 / sigma``: a full-rank ``W`` changes the conditioning, never the rank), giving
``rank_deficient`` or ``ill_conditioned``. The estimate and residuals are kept whenever the solver
returned a finite point, but only ``ok`` estimates are trustworthy.

Bad data. A channel is flagged when its whitened residual exceeds a threshold. The threshold is
calibrated on validation samples against their hidden ``bad_data_mask``, never on the test
samples it is then applied to. Flags are reported, never acted on.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast, get_args

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, least_squares

from gridfm_datakit_distr.measurements.corruptions import WhiteningTransform
from gridfm_datakit_distr.measurements.jacobian import dense_jacobian
from gridfm_datakit_distr.measurements.operators import CompiledOperators, compile_operators
from gridfm_datakit_distr.measurements.types import MeasurementLayout, ObservationSet
from gridfm_datakit_distr.model.electrical import ElectricalModel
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
)

Loss = Literal["linear", "huber", "soft_l1"]
RobustStatus = Literal[
    "ok", "no_measurements", "rank_deficient", "ill_conditioned", "ambiguous_reference",
    "unsupported", "size_limit", "not_converged", "invalid_result",
]  # fmt: skip
Criterion = Literal["f1", "fpr"]


@dataclass(frozen=True, slots=True)
class RobustWLSConfig:
    """Settings of :func:`solve_robust_wls` (module doc)."""

    loss: Loss = "huber"
    f_scale: float = 1.345
    """Where the loss turns from quadratic to robust, in standardized residual units."""
    max_nfev: int = 200
    ftol: float = 1e-10
    xtol: float = 1e-10
    gtol: float = 1e-10
    max_dense_nodes: int = 250
    max_memory_mb: float = 128.0
    cond_threshold: float = 1e10
    max_constraint_residual_a: float = 1e-6

    def __post_init__(self) -> None:
        if self.loss not in get_args(Loss):
            raise ValueError(f"unknown loss {self.loss!r}; one of {get_args(Loss)}")
        for name in (
            "f_scale", "ftol", "xtol", "gtol", "max_memory_mb", "cond_threshold",
            "max_constraint_residual_a",
        ):  # fmt: skip
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive and finite, got {value}")
        for name in ("max_nfev", "max_dense_nodes"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")


@dataclass(frozen=True, slots=True, eq=False)
class RobustWLSResult:
    """One estimate (module doc for the status); arrays read-only."""

    status: RobustStatus
    v_est: NDArray[np.complex128] | None
    """Node voltages (V), whenever the solver returned a finite point."""
    whitened_residuals: NDArray[np.float64] | None
    """``W (h - z)`` at the estimate, one per present channel, in layout order."""
    channel_residuals: NDArray[np.float64] | None
    """The whitened residuals spread over every channel, 0 on absent ones."""
    objective: float
    """``least_squares``' cost, half the summed loss; NaN without a fit."""
    max_constraint_residual_a: float
    """``max |Lᵀ Y V|`` (A) at the estimate; NaN without one."""
    observability_solution: ObservabilityReport | None
    wall_time_s: float
    failure_reason: str | None = None


def solve_robust_wls(
    model: ElectricalModel,
    layout: MeasurementLayout,
    observation: ObservationSet,
    *,
    reference: str | None = None,
    whitening: WhiteningTransform | None = None,
    config: RobustWLSConfig | None = None,
    y_state: sp.csr_matrix | None = None,
) -> RobustWLSResult:
    """The estimate of the node voltages from ``observation`` (module doc). ``reference``: the
    angle reference, ``layout.reference`` if None (another value, such as the empty one of a
    lost synchronized reference, gives ``ambiguous_reference``). ``whitening`` must cover
    exactly the present channels. ``ValueError`` if the observation is not of ``layout``."""
    cfg = RobustWLSConfig() if config is None else config
    start = time.perf_counter()
    if (
        observation.channel_ids != layout.channel_ids
        or observation.layout_digest != layout.digest()
    ):
        raise ValueError("observations of another layout")
    present = observation.present
    w = (
        WhiteningTransform.from_observations(observation.sigma, present)
        if whitening is None
        else whitening
    )
    if not np.array_equal(w.present_indices, np.flatnonzero(present)):
        raise ValueError("the whitening covers other channels than the present ones")

    def failed(status: RobustStatus, reason: str) -> RobustWLSResult:
        elapsed = time.perf_counter() - start
        return RobustWLSResult(status, None, None, None, math.nan, math.nan, None, elapsed, reason)

    ref = layout.reference if reference is None else reference
    if ref not in get_args(Reference):
        return failed("ambiguous_reference", f"no usable angle reference {ref!r}")
    if not present.any():
        return failed("no_measurements", "no channel present")
    try:
        constraints = linear_constraints(
            model,
            cast(Reference, ref),
            y_state=y_state,
            max_dense_nodes=cfg.max_dense_nodes,
            max_memory_mb=cfg.max_memory_mb,
        )
    except ConstraintError as error:
        return failed(error.status, str(error))
    compiled = compile_operators(model, layout, y_state=y_state)
    try:
        fit = _fit(compiled, constraints, observation, w, cfg)
    except (ValueError, np.linalg.LinAlgError) as error:
        return failed("invalid_result", f"solver failed: {error}")
    v = constraints.to_complex(np.asarray(fit.x, dtype=np.float64))
    if not np.isfinite(v).all():
        return failed("invalid_result", "non-finite estimate")
    residual_a = constraint_residual(constraints, v).max_current_residual_a
    report = diagnose_observability(
        compiled, constraints, observation, v, layout=layout, evaluation_point="solution",
        cond_threshold=cfg.cond_threshold,
    )  # fmt: skip
    status, reason = _status(fit, v, residual_a, constraints, report, cfg)
    whitened = np.array(fit.fun, dtype=np.float64)
    spread = np.zeros(present.size, dtype=np.float64)
    spread[present] = whitened
    for array in (v, whitened, spread):
        array.flags.writeable = False
    return RobustWLSResult(
        status=status,
        v_est=v,
        whitened_residuals=whitened,
        channel_residuals=spread,
        objective=float(fit.cost),
        max_constraint_residual_a=residual_a,
        observability_solution=report,
        wall_time_s=time.perf_counter() - start,
        failure_reason=reason,
    )


def _fit(
    compiled: CompiledOperators,
    constraints: LinearConstraints,
    observation: ObservationSet,
    w: WhiteningTransform,
    cfg: RobustWLSConfig,
) -> OptimizeResult:
    """``least_squares`` over ``dy`` from the flat start (module doc)."""
    present = observation.present
    z = observation.z[present]
    v_scale = constraints.coordinates.v_scale
    null = constraints.null_basis

    def residual(dy: NDArray[np.float64]) -> NDArray[np.float64]:
        return w.whiten_residual(compiled.evaluate(constraints.to_complex(dy))[present] - z)

    def jacobian(dy: NDArray[np.float64]) -> NDArray[np.float64]:
        v = constraints.to_complex(dy)
        jac, _ = dense_jacobian(compiled, v, v_scale=v_scale, mask=present)
        return w.whiten_jacobian(jac @ null)

    return least_squares(
        residual,
        np.zeros(constraints.n_free_vars, dtype=np.float64),
        jac=jacobian,
        method="trf",
        loss=cfg.loss,
        f_scale=cfg.f_scale,
        max_nfev=cfg.max_nfev,
        ftol=cfg.ftol,
        xtol=cfg.xtol,
        gtol=cfg.gtol,
    )


def _status(
    fit: OptimizeResult,
    v: NDArray[np.complex128],
    residual_a: float,
    constraints: LinearConstraints,
    report: ObservabilityReport,
    cfg: RobustWLSConfig,
) -> tuple[RobustStatus, str | None]:
    """The first failure of: constraints, reference sign, convergence, observability."""
    ref = constraints.ref_node_idx
    if not residual_a <= cfg.max_constraint_residual_a:
        return "invalid_result", f"constraint residual {residual_a:.3g} A"
    if ref is not None and not v[ref].real > 0:
        return "invalid_result", "the reference voltage is not positive"
    if int(fit.status) <= 0:
        return "not_converged", str(fit.message)
    if not report.is_locally_observable:
        return "rank_deficient", f"rank {report.rank} < {report.n_free_vars} at the solution"
    if report.near_singular:
        return "ill_conditioned", f"condition number {report.condition_number:.3g}"
    return "ok", None


def flag_bad_data(
    channel_residuals: NDArray[np.float64], present: NDArray[np.bool_], *, threshold: float
) -> NDArray[np.bool_]:
    """The present channels whose ``|residual|`` exceeds ``threshold``; a new array, the
    observations untouched."""
    r, mask = _aligned(channel_residuals, present)
    if not (math.isfinite(threshold) and threshold >= 0):
        raise ValueError(f"threshold must be finite and >= 0, got {threshold}")
    return np.asarray(mask & (np.abs(r) > threshold), dtype=np.bool_)


def score_bad_data_detection(
    flagged: NDArray[np.bool_], truth_mask: NDArray[np.bool_], present: NDArray[np.bool_]
) -> tuple[int, int, int, int]:
    """``(tp, fp, fn, tn)`` of ``flagged`` against ``truth_mask`` over the present channels."""
    f, b, p = (np.asarray(a) for a in (flagged, truth_mask, present))
    if not (f.dtype == b.dtype == p.dtype == np.bool_ and f.shape == b.shape == p.shape):
        raise ValueError("flagged, truth_mask and present must be boolean arrays of one shape")
    f, b = f[p], b[p]
    return int((f & b).sum()), int((f & ~b).sum()), int((~f & b).sum()), int((~f & ~b).sum())


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Precision, recall and F1; a ratio with a zero denominator is 0."""

    def ratio(a: int, b: int) -> float:
        return a / b if b else 0.0

    return ratio(tp, tp + fp), ratio(tp, tp + fn), ratio(2 * tp, 2 * tp + fp + fn)


@dataclass(frozen=True, slots=True)
class CalibratedThreshold:
    """A bad-data threshold and its scores on the validation channels it was chosen on."""

    threshold: float
    """A channel is flagged when ``|residual| > threshold``."""
    criterion: Criterion
    val_precision: float
    val_recall: float
    val_f1: float
    val_fpr: float
    n_val_channels: int
    n_val_bad: int


def calibrate_bad_data_threshold(
    val_abs_residuals: Sequence[NDArray[np.float64]],
    val_present: Sequence[NDArray[np.bool_]],
    val_bad_masks: Sequence[NDArray[np.bool_]],
    *,
    criterion: Criterion = "f1",
    target_fpr: float = 0.01,
) -> CalibratedThreshold:
    """The threshold, among the pooled present validation residuals, that maximizes F1 (ties to
    the larger threshold) under ``f1``, or the smallest whose false-positive rate is at most
    ``target_fpr`` under ``fpr``. Validation samples only: per sample, the residuals of every
    channel, the present channels and the hidden bad-data mask."""
    if criterion not in get_args(Criterion):
        raise ValueError(f"unknown criterion {criterion!r}; one of {get_args(Criterion)}")
    if not (math.isfinite(target_fpr) and 0.0 <= target_fpr <= 1.0):
        raise ValueError(f"target_fpr must be in [0, 1], got {target_fpr}")
    if not len(val_abs_residuals) == len(val_present) == len(val_bad_masks) > 0:
        raise ValueError("one residual array, present mask and bad-data mask per sample needed")
    pooled_r, pooled_b = [], []
    for r, p, b in zip(val_abs_residuals, val_present, val_bad_masks, strict=True):
        residual, mask = _aligned(r, p)
        bad = np.asarray(b)
        if bad.dtype != np.bool_ or bad.shape != mask.shape:
            raise ValueError("a bad-data mask must be boolean, aligned with its residuals")
        pooled_r.append(np.abs(residual[mask]))
        pooled_b.append(bad[mask])
    r_all, b_all = np.concatenate(pooled_r), np.concatenate(pooled_b)
    n, n_bad = r_all.size, int(b_all.sum())
    if n == 0 or (criterion == "f1" and n_bad == 0) or (criterion == "fpr" and n_bad == n):
        raise ValueError(f"{n} present validation channels, {n_bad} bad: nothing to calibrate")
    order = np.argsort(r_all, kind="stable")
    r_sorted, bad_below = r_all[order], np.concatenate(([0], np.cumsum(b_all[order])))
    candidates = np.unique(r_sorted)  # flag strictly above each; the largest flags nothing
    above = n - np.searchsorted(r_sorted, candidates, side="right")
    tp = n_bad - bad_below[n - above]
    fp = above - tp
    if criterion == "f1":
        f1 = 2 * tp / (2 * tp + fp + (n_bad - tp))
        pick = int(np.flatnonzero(f1 == f1.max())[-1])
    else:
        pick = int(np.flatnonzero(fp <= target_fpr * (n - n_bad))[0])
    t_tp, t_fp = int(tp[pick]), int(fp[pick])
    precision, recall, f1_score = precision_recall_f1(t_tp, t_fp, n_bad - t_tp)
    return CalibratedThreshold(
        threshold=float(candidates[pick]),
        criterion=criterion,
        val_precision=precision,
        val_recall=recall,
        val_f1=f1_score,
        val_fpr=t_fp / (n - n_bad) if n > n_bad else 0.0,
        n_val_channels=n,
        n_val_bad=n_bad,
    )


def _aligned(
    residuals: NDArray[np.float64], present: NDArray[np.bool_]
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    r, p = np.asarray(residuals, dtype=np.float64), np.asarray(present)
    if p.dtype != np.bool_ or r.ndim != 1 or p.shape != r.shape:
        raise ValueError("residuals and a boolean present mask of one 1-D shape needed")
    if not np.isfinite(r[p]).all():
        raise ValueError("present residuals must be finite")
    return r, p
