"""Sparse constrained Gauss-Newton state estimation, for feeders of thousands of nodes.

Problem. Over the scaled coordinates ``x = [Re V; Im V] / v_scale``
(:class:`~gridfm_datakit_distr.state_estimation.constraints.StateCoordinates`), minimize
``rho(r(x))`` subject to the exact linear constraints ``C x = 0``: ``r = (h(x) - z) / sigma``
the whitened residuals of the present channels, ``rho`` half their sum of squares (``linear``)
or the sum of Huber's function of them (``huber``). ``C`` holds the rows of
:mod:`~gridfm_datakit_distr.state_estimation.constraints`, kept sparse instead of turned into an
orthonormal basis: no dense ``(n, n)`` matrix is ever formed, memory grows with the nonzeros.

Iteration. Each step is the Gauss-Newton KKT step

    [ H + mu I   Cᵀ ] [ dx  ]   [ -Jᵀ W r ]
    [ C          0  ] [ lam ] = [ -C x    ],      H = Jᵀ W J,

``J`` the whitened Jacobian, ``W`` the IRLS weights (1, or ``min(1, delta / |r|)`` for
``huber``), solved in augmented-Lagrangian form: ``s Cᵀ`` times the second block row added to
the first (``s`` the mean of ``diag(H)``) turns the upper-left block into ``H + mu I + s CᵀC``
and its right-hand side into ``-Jᵀ W r - s CᵀC x``. Step, ``lam`` and singularity are unchanged
(a null vector needs ``C t = 0`` and ``J t = 0``); the conditioning is not: ``H`` is singular off
the metered nodes and short lines make ``C`` ill-conditioned (1e6 on a CSIRO feeder), which the
plain form compounds into pivot ratios near 1e-16 on states a dense SVD finds well observed. The
matrix is equilibrated (symmetric Ruiz) and factorized by SuperLU. ``C`` being linear, a full
step lands on ``C x = 0`` from any start. A backtracking line search takes the Armijo condition on
the exact penalty ``rho + gamma ||C x||_1``, ``gamma = 2 ||lam||_inf``, which the step descends;
once feasible, on ``rho`` alone. ``mu`` (Levenberg-Marquardt, on ``H`` only: ``C`` is never
relaxed) starts at ``damping_init`` and follows the gain, the actual over the predicted decrease
of the step (Nielsen's rule: down by up to 3 when the model held, up by a growing factor when it
failed). After the first step, the undamped step is taken instead, halved up to
``UNDAMPED_CUTS`` times, at the first length whose gain reaches ``GAIN_LOW``. On a noiseless
state, Gauss-Newton converges quadratically; far from the optimum of a tightly metered feeder,
its step overshoots a few times along a good direction, while damped steps sink into a curved
valley and crawl along it (four times the iterations on a four-wire LV feeder). With noise, a
phase's angle, read without phasors only through the coupling of the conductors, is a nearly
flat direction the model misses: the undamped step overshoots it by up to hundreds of times,
and the damped step holds. A damped step after the first is bent along the valley by its
geodesic acceleration (Transtrum and Sethna: the second-order correction of the residuals along
it, solved with the same factorization). The first step off the infeasible flat start is
damped: a pure one can jump into the basin of a spurious stationary point, which then passes
every gate. That ended ``ok`` far from the optimum the dense estimator found on 7 of 60
four-wire LV states (in one, phases scrambled at 860 times the dense objective).

Verdict. Convergence takes a feasible point (``||C x||_inf <= 1e-9``) of converged optimality
and either an undamped step below ``step_tol``, or a decrease below ``ftol`` (relative to
``max(1, rho)``): predicted for the undamped step after an undamped step held, or both
predicted and made by the last step. The final undamped step is taken unless it ascends. The
undamped KKT matrix at the final point is nonsingular iff ``C`` has full row rank and ``J`` full
column rank on its null space: local observability. SuperLU's pivot ratio
``min |U_ii| / max |U_ii|`` reads it, a heuristic, not a bound: below ``pivot_tol`` the rank is
``deficient``, below ``ill_cond_tol`` ``unknown``, neither ever read as full; no damped solve
decides. An estimate is returned only when every gate of :func:`solve_wls_sparse` holds.

Experimental: a research solver, imported from this module (not the package root). It shares
the input checks, the status vocabulary and the lost-reference handling of
:func:`~gridfm_datakit_distr.state_estimation.wls.solve_wls_dense`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.linalg import splu

from gridfm_datakit_distr.measurements.jacobian import sparse_jacobian
from gridfm_datakit_distr.measurements.operators import CompiledOperators, compile_operators
from gridfm_datakit_distr.measurements.types import (
    MeasurementLayout,
    NetworkMeasurementData,
    ObservationSet,
    _read_only,
    resolve_y_state,
)
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.state_estimation.constraints import (
    ConstraintError,
    ConstraintResidual,
    Reference,
    StateCoordinates,
    _flat_start,
    _injection_clusters,
    check_supported,
    reference_node,
)
from gridfm_datakit_distr.state_estimation.wls import WLSStatus, estimator_inputs, reads_sign

SparseWLSStatus = WLSStatus
"""The dense estimator's statuses; ``size_limit`` is never returned here."""
RankStatus = Literal["full", "deficient", "unknown"]

FEASIBILITY_TOL = 1e-9
"""``||C x||_inf`` (rows of unit norm) at which a point counts as feasible."""
FIRST_DAMPING = 1e-6
"""The default first damping (relative to the mean of ``diag(H)``), and the one tried first
when a pure step fails."""
ARMIJO = 1e-4
GAIN_LOW = 0.25
"""Gain (actual over predicted decrease) below which a step's model failed: an undamped step is
not taken, and the damping rises."""
UNDAMPED_CUTS = 3
"""Halvings of the undamped step tried before a damped one: its direction is kept while an
eighth of it still holds the model."""
GEODESIC_H = 0.1
"""Fraction of a damped step over which the second derivative of the residuals along it is
taken by finite difference."""
GEODESIC_RATIO = 0.75
"""Largest ``2 ||a|| / ||v||`` at which the geodesic acceleration ``a`` corrects a step ``v``
(Transtrum and Sethna's bound)."""
ROUNDOFF_SLACK = 1e-12
"""Relative change of the objective that is round-off: the increase a line-search step may
make."""
CONSTRAINT_ROUNDOFF = 64 * float(np.finfo(np.float64).eps)
"""Relative round-off of a cluster's current balance an estimate may keep."""
RUIZ_SWEEPS = 8


@dataclass(frozen=True, slots=True, eq=False)
class SparseLinearConstraints:
    """The exact linear constraints ``c_eq x = 0`` as sparse rows, and the flat start."""

    coordinates: StateCoordinates
    c_eq: sp.csr_matrix
    """``(n_eq, 2 n_nodes)`` float64: the real current-balance rows of unit norm, then
    ``Im V_ref = 0`` when a reference node is pinned."""
    left: sp.csr_matrix
    """``(n_clusters, n_nodes)``: ``Lᵀ``, the normalised cluster indicators."""
    x0: NDArray[np.float64]
    """Balanced nominal voltages, reference phase at angle 0; infeasible in general."""
    ref_node_idx: int | None
    n_zero_injection_nodes: int
    n_physical_complex_eqs: int
    n_free_vars: int
    """``2 n_nodes - n_eq``: the free variables when the rows are independent."""
    y_state: sp.csr_matrix


def sparse_linear_constraints(
    model: ElectricalModel, reference: Reference, *, y_state: sp.csr_matrix | None = None
) -> SparseLinearConstraints:
    """The rows of :func:`~gridfm_datakit_distr.state_estimation.constraints.linear_constraints`
    built by sparse products, ``Lᵀ Y D``; its errors in its order but for the size guard."""
    if reference not in get_args(Reference):
        raise ValueError(f"unknown reference {reference!r}; one of {get_args(Reference)}")
    check_supported(model)
    clusters, n_zero = _injection_clusters(model)
    ref = reference_node(model, reference)
    y = resolve_y_state(model, y_state)
    coords = StateCoordinates.of(model)
    n = model.n_nodes
    sizes = np.array([len(c) for c in clusters], dtype=np.int64)
    cols = np.array([k for c in clusters for k in c], dtype=np.int64)
    rows_of = np.repeat(np.arange(sizes.size), sizes)
    left = sp.csr_matrix((np.repeat(1.0 / np.sqrt(sizes), sizes), (rows_of, cols)), (sizes.size, n))
    m = sp.csr_matrix(left @ y @ sp.diags(coords.v_scale))
    re, im = sp.csr_matrix(m.real), sp.csr_matrix(m.imag)
    rows = sp.csr_matrix(sp.vstack((sp.hstack((re, -im)), sp.hstack((im, re))), format="csr"))
    norms = np.sqrt(np.asarray(rows.multiply(rows).sum(axis=1)).ravel())
    keep = norms > 0  # an all-zero row is vacuous
    c_eq = sp.csr_matrix(sp.diags(1.0 / norms[keep]) @ rows[keep])
    if ref is not None:
        pin = sp.csr_matrix(([1.0], ([0], [n + ref])), shape=(1, 2 * n))
        c_eq = sp.csr_matrix(sp.vstack((c_eq, pin), format="csr"))
    return SparseLinearConstraints(
        coordinates=coords,
        c_eq=c_eq,
        left=left,
        x0=coords.to_scaled(_flat_start(model, ref)),
        ref_node_idx=ref,
        n_zero_injection_nodes=n_zero,
        n_physical_complex_eqs=len(clusters),
        n_free_vars=2 * n - int(c_eq.shape[0]),
        y_state=y,
    )


def sparse_constraint_residual(
    constraints: SparseLinearConstraints, v: NDArray[np.complex128]
) -> ConstraintResidual:
    """The residual of the node voltages ``v`` (V) against ``constraints``."""
    yv = np.asarray(constraints.y_state @ v)
    current = float(np.abs(constraints.left @ yv).max(initial=0.0))
    x = constraints.coordinates.to_scaled(v)
    ref = constraints.ref_node_idx
    return ConstraintResidual(
        max_current_residual_a=current,
        relative_residual=current / max(1.0, float(np.abs(yv).max(initial=0.0))),
        reference_re_v=None if ref is None else float(v[ref].real),
        reference_im_v=None if ref is None else float(v[ref].imag),
        max_eq_residual=float(np.abs(constraints.c_eq @ x).max(initial=0.0)),
    )


@dataclass(frozen=True, slots=True)
class SparseWLSConfig:
    """Tolerances and limits of :func:`solve_wls_sparse` (module doc)."""

    max_iter: int = 100
    """Cap on Gauss-Newton iterations, rejected steps included."""
    step_tol: float = 1e-9
    """``||dx||_inf`` (per unit) of a converged undamped step."""
    grad_tol: float = 1e-8
    """:attr:`SparseWLSResult.optimality` over the largest curvature ``max(1, max diag H)``
    at a converged point."""
    ftol: float = 1e-8
    """Decrease of ``rho``, over ``max(1, rho)``, that a converged point may still predict for
    its undamped step, or that the last step both predicted and made."""
    min_alpha: float = 1e-12
    max_line_search: int = 20
    max_constraint_residual_a: float = 1e-6
    """Largest cluster current residual (A) of an estimate, unless the round-off of the terms
    the balance sums is larger (``CONSTRAINT_ROUNDOFF``)."""
    min_ref_pu: float = 1e-4
    """Smallest ``|Re V_ref|`` (per unit) whose sign and angle are trusted."""
    pivot_tol: float = 1e-12
    ill_cond_tol: float = 1e-10
    loss: Literal["linear", "huber"] = "linear"
    huber_delta: float = 1.345
    damping_init: float = FIRST_DAMPING
    """Damping of the first step, relative to the mean of ``diag(H)`` (module doc)."""
    max_damping: float = 1e6
    """Relative damping beyond which a failing step ends the iteration."""

    def __post_init__(self) -> None:
        if self.max_iter < 1 or self.max_line_search < 1:
            raise ValueError("max_iter and max_line_search must be >= 1")
        positive = (
            "step_tol", "grad_tol", "ftol", "min_alpha", "max_constraint_residual_a", "min_ref_pu",
            "pivot_tol", "ill_cond_tol", "huber_delta", "max_damping",
        )  # fmt: skip
        for name in positive:
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be finite and > 0, got {value}")
        if not (math.isfinite(self.damping_init) and 0 <= self.damping_init <= self.max_damping):
            raise ValueError(f"damping_init must be in [0, max_damping], got {self.damping_init}")
        if self.pivot_tol > self.ill_cond_tol:
            raise ValueError("pivot_tol must not exceed ill_cond_tol")
        if self.loss not in ("linear", "huber"):
            raise ValueError(f"loss must be 'linear' or 'huber', got {self.loss!r}")


@dataclass(frozen=True, slots=True, eq=False)
class SparseWLSResult:
    """The outcome of :func:`solve_wls_sparse`; NaN where never computed."""

    status: SparseWLSStatus
    v_est: NDArray[np.complex128] | None
    """Complex node voltages (V), read-only; None unless ``ok``."""
    iterations: int
    objective: float
    """``rho`` at the final point."""
    weighted_residual_norm: float
    """``||r||_2`` of the whitened residuals at the final point."""
    optimality: float
    """``||Jᵀ W r + Cᵀ lam||_inf`` of the undamped KKT solve at the final point."""
    max_constraint_residual_a: float
    relative_constraint_residual: float
    rank_status: RankStatus
    min_pivot_ratio: float
    """Of the undamped KKT LU at the final point; 0.0 if singular."""
    n_free_vars: int
    """``2 n_nodes - n_eq``; -1 when the constraints were not built."""
    n_present: int
    weighted_residuals: NDArray[np.float64] | None
    """Whitened residuals of the present channels at the final point, read-only."""
    assembly_time_s: float
    solve_time_s: float
    wall_time_s: float
    termination_message: str
    failure_reason: str | None


@dataclass(frozen=True, slots=True, eq=False)
class _Problem:
    compiled: CompiledOperators
    constraints: SparseLinearConstraints
    present: NDArray[np.bool_]
    z: NDArray[np.float64]
    sigma: NDArray[np.float64]
    cfg: SparseWLSConfig
    ctc: sp.csr_matrix
    """``Cᵀ C``, the augmentation's term."""


@dataclass(frozen=True, slots=True, eq=False)
class _Point:
    x: NDArray[np.float64]
    r: NDArray[np.float64]
    rho: float
    w: NDArray[np.float64]
    cx: NDArray[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class _Step:
    dx: NDArray[np.float64]
    lam: NDArray[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class _Check:
    """The undamped KKT solve at a point (``step`` None if singular), with the whitened
    Jacobian, gradient and undefined channels there."""

    ratio: float
    step: _Step | None
    j: sp.csr_matrix
    g: NDArray[np.float64]
    undefined: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _Progress:
    """The last accepted step: its actual and predicted decrease of ``rho``, and whether it was
    the full undamped step with its model holding (a gain of at least ``GAIN_LOW``)."""

    actual: float
    predicted: float
    undamped: bool


@dataclass(frozen=True, slots=True, eq=False)
class _Run:
    point: _Point | None
    iterations: int
    converged: bool
    message: str
    check: _Check | None = None


def _loss(r: NDArray[np.float64], cfg: SparseWLSConfig) -> tuple[float, NDArray[np.float64]]:
    """``rho(r)`` and the IRLS weights ``w`` (``w r`` is ``rho``'s gradient)."""
    if cfg.loss == "linear":
        return 0.5 * float(r @ r), np.ones_like(r)
    delta, a = cfg.huber_delta, np.abs(r)
    inner = a <= delta
    rho = float(np.where(inner, 0.5 * r * r, delta * a - 0.5 * delta**2).sum())
    return rho, np.where(inner, 1.0, delta / np.maximum(a, delta))


def _point(p: _Problem, x: NDArray[np.float64]) -> _Point | None:
    """Residuals, loss and constraint values at ``x``; None where anything is not finite."""
    with np.errstate(all="ignore"):  # an overflowing trial is rejected, not raised
        v = p.constraints.coordinates.to_complex(x)
        if not np.isfinite(v).all():
            return None
        r = (p.compiled.evaluate(v)[p.present] - p.z) / p.sigma
        if not np.isfinite(r).all():
            return None
        rho, w = _loss(r, p.cfg)
        cx = np.asarray(p.constraints.c_eq @ x, dtype=np.float64)
    return _Point(x, r, rho, w, cx) if math.isfinite(rho) and np.isfinite(cx).all() else None


_Solve = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def _equilibrate(k: sp.csr_matrix) -> NDArray[np.float64]:
    """``d`` such that every row of ``diag(d) |k| diag(d)`` has its largest entry near 1."""
    a = sp.csr_matrix(abs(k))
    d = np.ones(a.shape[0])
    for _ in range(RUIZ_SWEEPS):
        row = sp.csr_matrix(sp.diags(d) @ a @ sp.diags(d)).max(axis=1).toarray().ravel()
        d = d / np.sqrt(np.where(row > 0, row, 1.0))
    return d


def _kkt(
    p: _Problem, point: _Point, j: sp.csr_matrix, g: NDArray[np.float64], damping: float
) -> tuple[float, _Step | None, _Solve | None]:
    """The augmented KKT step at ``point`` (module doc), ``mu`` ``damping`` times the mean of
    ``diag(H)``, the pivot ratio of its LU (0.0, no step, when singular or not finite), and the
    ``dx`` of the same matrix for another gradient, along ``C dx = 0``."""
    c = p.constraints.c_eq
    h = sp.csr_matrix(j.T @ sp.diags(point.w) @ j)
    s = float(h.diagonal().mean()) if h.shape[0] else 0.0
    s = s if s > 0 else 1.0
    upper = sp.csr_matrix(h + s * (p.ctc + damping * sp.identity(h.shape[0])))
    zero = sp.csr_matrix((c.shape[0], c.shape[0]))
    k = sp.csr_matrix(sp.vstack((sp.hstack((upper, c.T)), sp.hstack((c, zero))), format="csr"))
    d = _equilibrate(k)
    try:
        lu = splu(sp.csc_matrix(sp.diags(d) @ k @ sp.diags(d)))
    except RuntimeError:  # an exactly zero pivot
        return 0.0, None, None
    u = np.abs(lu.U.diagonal())
    ratio = float(u.min() / u.max()) if u.size and u.max() > 0 else 0.0
    sol = d * lu.solve(d * np.concatenate((-g - s * (c.T @ point.cx), -point.cx)))
    if not (np.isfinite(sol).all() and math.isfinite(ratio)):
        return 0.0, None, None

    def solve(other: NDArray[np.float64]) -> NDArray[np.float64]:
        rhs = np.concatenate((-other, np.zeros(c.shape[0])))
        return np.asarray(d * lu.solve(d * rhs), dtype=np.float64)[: h.shape[0]]

    return ratio, _Step(sol[: h.shape[0]], sol[h.shape[0] :]), solve


def _check(p: _Problem, point: _Point) -> _Check:
    """The undamped KKT solve at ``point``: the rank verdict's input."""
    coords = p.constraints.coordinates
    jac = sparse_jacobian(
        p.compiled, coords.to_complex(point.x), v_scale=coords.v_scale, mask=p.present
    )
    j = sp.csr_matrix(sp.diags(1.0 / p.sigma) @ jac.matrix)
    g = np.asarray(j.T @ (point.w * point.r), dtype=np.float64)
    ratio, step, _ = _kkt(p, point, j, g, 0.0)
    return _Check(ratio, step, j, g, jac.undefined_channels)


def _optimality(p: _Problem, point: _Point, check: _Check) -> tuple[float, float]:
    """``||g + Cᵀ lam||_inf``, and the same over the largest curvature ``max(1, max diag H)``
    (the step, per unit, cancelling it along the stiffest coordinate): absolute, it never falls
    below ``||H||`` times the round-off of a step, however converged."""
    assert check.step is not None
    opt = float(np.abs(check.g + p.constraints.c_eq.T @ check.step.lam).max(initial=0.0))
    curvature = np.asarray(check.j.multiply(check.j).T @ point.w, dtype=np.float64)
    return opt, opt / max(1.0, float(curvature.max(initial=0.0)))


def _feasible(point: _Point) -> bool:
    return float(np.abs(point.cx).max(initial=0.0)) <= FEASIBILITY_TOL


def _predicted(point: _Point, check: _Check, dx: NDArray[np.float64]) -> float:
    """The decrease of ``rho`` the Gauss-Newton model at ``point`` predicts for the step ``dx``,
    ``-g . dx - dx' H dx / 2``."""
    jdx = check.j @ dx
    return -float(check.g @ dx) - 0.5 * float(jdx @ (point.w * jdx))


def _converged(p: _Problem, point: _Point, check: _Check, last: _Progress | None) -> str | None:
    """Why a feasible ``point`` of converged optimality ends the iteration, else None: its
    undamped step is below ``step_tol``; or it predicts a decrease below ``ftol`` and the
    ``last`` step was undamped, its model holding; or the ``last`` step both predicted and made
    less (MINPACK's test). The prediction is trusted only so: along a weakly observed direction
    (a phase's angle, without phasors) the model misses most of the curvature, and a point
    0.2 pu from the optimum can have its undamped step predict 1e-8 of ``rho``."""
    step = check.step
    if step is None or check.ratio < p.cfg.pivot_tol or not _feasible(point):
        return None
    if _optimality(p, point, check)[1] > p.cfg.grad_tol:
        return None
    tol = p.cfg.ftol * max(1.0, point.rho)
    if float(np.abs(step.dx).max(initial=0.0)) <= p.cfg.step_tol:
        return "converged: step below step_tol"
    if last is None:
        return None
    if last.undamped and _predicted(point, check, step.dx) <= tol:
        return "converged: predicted decrease below ftol"
    if max(abs(last.actual), last.predicted) <= tol:
        return "converged: last decrease below ftol"
    return None


def _line_search(
    p: _Problem, point: _Point, dx: NDArray[np.float64], check: _Check, gamma: float
) -> tuple[_Point, float] | None:
    """Backtracking to the Armijo condition on ``rho + gamma ||C x||_1``, and the gain of the
    full step (actual over predicted decrease of that merit; 0.0 if backtracked); None if no
    finite step down to ``min_alpha`` passes. Every step solves ``C dx = -C x``, so the penalty
    at ``x + alpha dx`` is ``(1 - alpha)`` times the current one, exactly: recomputed, its
    round-off times ``gamma`` would drown a converging decrease. From a feasible point the
    penalty is dropped and a trial must stay feasible: ``gamma`` times the round-off of
    ``||C x||_1`` would admit uphill steps."""
    feasible = _feasible(point)
    gamma = 0.0 if feasible else gamma
    infeasibility = float(np.abs(point.cx).sum())
    merit = point.rho + gamma * infeasibility
    slope = min(float(check.g @ dx) - gamma * infeasibility, 0.0)
    slack = ROUNDOFF_SLACK * max(1.0, abs(merit))
    alpha = 1.0
    for _ in range(p.cfg.max_line_search):
        if alpha < p.cfg.min_alpha:
            break
        trial = _point(p, point.x + alpha * dx)
        if trial is not None and (not feasible or _feasible(trial)):
            trial_merit = trial.rho + gamma * (1.0 - alpha) * infeasibility
            if trial_merit <= merit + ARMIJO * alpha * slope + slack:
                pred = _predicted(point, check, dx) + gamma * infeasibility
                gain = (merit - trial_merit) / pred if alpha == 1.0 and pred > 0 else 0.0
                return trial, gain
        alpha *= 0.5
    return None


def _undamped(p: _Problem, point: _Point, check: _Check) -> tuple[_Point, float, bool] | None:
    """The undamped step from a feasible ``point``, halved at most ``UNDAMPED_CUTS`` times,
    whose gain reaches ``GAIN_LOW``: the trial, its predicted decrease, and whether it is the
    full step; None if no length holds."""
    assert check.step is not None
    if not _feasible(point):
        return None
    for cuts in range(UNDAMPED_CUTS + 1):
        dx = check.step.dx / 2**cuts
        trial = _point(p, point.x + dx)
        pred = _predicted(point, check, dx)
        if trial is None or pred <= 0 or not _feasible(trial):
            continue
        if point.rho - trial.rho >= GAIN_LOW * pred:
            return trial, pred, cuts == 0
    return None


def _accelerated(
    p: _Problem, point: _Point, check: _Check, v: NDArray[np.float64], solve: _Solve
) -> NDArray[np.float64]:
    """``v + a / 2``, ``a`` the geodesic acceleration of the damped step ``v``: the same KKT
    matrix solved for the gradient ``Jᵀ W r_vv`` of the residuals' second derivative along ``v``
    (finite difference over ``GEODESIC_H v``); ``v`` alone where ``a`` is not finite or exceeds
    ``GEODESIC_RATIO``."""
    trial = _point(p, point.x + GEODESIC_H * v)
    if trial is None:
        return v
    r_vv = (2.0 / GEODESIC_H) * ((trial.r - point.r) / GEODESIC_H - check.j @ v)
    a = solve(np.asarray(check.j.T @ (point.w * r_vv), dtype=np.float64))
    if not np.isfinite(a).all() or 2.0 * np.linalg.norm(a) > GEODESIC_RATIO * np.linalg.norm(v):
        return v
    return v + 0.5 * a


def _adapt(damping: float, growth: float, gain: float) -> tuple[float, float]:
    """Nielsen's update of the damping (and of its growth factor) after a step of ``gain``: a
    held model lowers it, by up to 3; a failed one raises it, by a factor doubling while the
    steps keep failing."""
    if gain < GAIN_LOW:
        return (growth * damping if damping > 0 else FIRST_DAMPING), 2.0 * growth
    return damping * max(1.0 / 3.0, 1.0 - (2.0 * gain - 1.0) ** 3), 2.0


def _gauss_newton(p: _Problem, x0: NDArray[np.float64]) -> _Run:
    """Iterate from ``x0`` until converged, stalled or out of iterations (module doc)."""
    cfg = p.cfg
    point = _point(p, x0)
    if point is None:
        return _Run(None, 0, False, "the start has non-finite residuals")
    damping, growth = cfg.damping_init, 2.0
    last: _Progress | None = None
    for it in range(1, cfg.max_iter + 1):
        check = _check(p, point)
        done = _converged(p, point, check, last)
        if done is not None:
            assert check.step is not None  # the last, negligible step is taken unless uphill
            final = _point(p, point.x + check.step.dx)
            if final is not None and final.rho <= point.rho:
                point, check = final, _check(p, final)
            return _Run(point, it, True, done, check)
        usable = check.step is not None and check.ratio >= cfg.pivot_tol
        pure = None if last is None or not usable or damping == 0 else _undamped(p, point, check)
        if pure is not None:  # the Gauss-Newton model holds: the damping waits
            last = _Progress(point.rho - pure[0].rho, pure[1], pure[2])
            point = pure[0]
            continue
        step = check.step if usable and damping == 0 else None
        undamped = step is not None
        if step is None:
            damping = damping if damping > 0 else FIRST_DAMPING
            _, step, solve = _kkt(p, point, check.j, check.g, damping)
            if step is not None and solve is not None and last is not None and _feasible(point):
                step = _Step(_accelerated(p, point, check, step.dx, solve), step.lam)
            del solve  # its LU, before the next one is built
        found = None
        if step is not None:
            gamma = 2.0 * float(np.abs(step.lam).max(initial=0.0))
            found = _line_search(p, point, step.dx, check, gamma)
        if found is None:
            damping = max(10.0 * damping, FIRST_DAMPING)
        else:
            assert step is not None
            pred, gain = _predicted(point, check, step.dx), found[1]
            last = _Progress(point.rho - found[0].rho, pred, undamped and gain >= GAIN_LOW)
            point = found[0]
            if not usable and float(np.abs(step.dx).max(initial=0.0)) <= cfg.step_tol:
                return _Run(point, it, False, "stalled: undamped KKT singular, damped steps vanish")
            damping, growth = _adapt(damping, growth, gain)
        if damping > cfg.max_damping:
            return _Run(point, it, False, "no acceptable step up to the maximum damping")
    return _Run(point, cfg.max_iter, False, f"not converged in {cfg.max_iter} iterations")


@dataclass(frozen=True, slots=True, eq=False)
class _Verdict:
    status: SparseWLSStatus
    rank: RankStatus
    point: _Point | None
    check: _Check | None
    reason: str | None = None


def _verdict(p: _Problem, run: _Run, sign_invariant: bool) -> _Verdict:
    """The gates of :func:`solve_wls_sparse`, in order, at the run's final point."""
    if run.point is None:
        return _Verdict("invalid_result", "unknown", None, None, run.message)
    point, cfg = run.point, p.cfg
    check = run.check if run.check is not None else _check(p, point)
    if check.step is None or check.ratio < cfg.pivot_tol:
        reason = f"undamped KKT singular (pivot ratio {check.ratio:.3g})"
        return _Verdict("rank_deficient", "deficient", point, check, reason)
    if check.ratio < cfg.ill_cond_tol:
        reason = f"pivot ratio {check.ratio:.3g} below ill_cond_tol: rank inconclusive"
        return _Verdict("ill_conditioned", "unknown", point, check, reason)
    if check.undefined:
        reason = f"derivative undefined (magnitude at zero) at channels {list(check.undefined[:5])}"
        return _Verdict("rank_deficient", "unknown", point, check, reason)
    if not run.converged:
        return _Verdict("not_converged", "full", point, check, run.message)
    ref = p.constraints.ref_node_idx
    if ref is not None:
        re_ref = float(point.x[ref])
        if abs(re_ref) <= cfg.min_ref_pu:
            reason = f"Re V_ref at {re_ref:.3g} pu: its angle is undefined"
            return _Verdict("ambiguous_reference", "full", point, check, reason)
        if re_ref < 0:
            if not sign_invariant:
                reason = "Re V_ref < 0 and a present channel reads the sign of V"
                return _Verdict("invalid_result", "full", point, check, reason)
            point = _Point(-point.x, point.r, point.rho, point.w, -point.cx)
    v = p.constraints.coordinates.to_complex(point.x)
    excess = _constraint_excess(p.constraints, v, cfg.max_constraint_residual_a)
    if not (np.isfinite(v).all() and excess <= 1.0):
        reason = f"constraint residual {excess:.3g} times its tolerance"
        return _Verdict("invalid_result", "full", point, check, reason)
    return _Verdict("ok", "full", point, check)


def _constraint_excess(
    constraints: SparseLinearConstraints, v: NDArray[np.complex128], tol_a: float
) -> float:
    """The largest cluster current residual ``|Lᵀ Y V|_k`` (A) over its tolerance: ``tol_a``,
    or the round-off of the terms it sums, ``CONSTRAINT_ROUNDOFF (|L| |Y| |V|)_k``, if larger
    (IEEE 13's 1e7 S switch sums terms of 5e10 A: no solution, the power flow's included, holds
    1e-6 A there)."""
    current = np.abs(constraints.left @ (constraints.y_state @ v))
    terms = abs(constraints.left) @ (abs(constraints.y_state) @ np.abs(v))
    return float((current / np.maximum(tol_a, CONSTRAINT_ROUNDOFF * terms)).max(initial=0.0))


def solve_wls_sparse(
    network: ElectricalModel | NetworkMeasurementData,
    layout: MeasurementLayout,
    observation: ObservationSet,
    *,
    reference: str | None = None,
    config: SparseWLSConfig | None = None,
    y_state: sp.csr_matrix | None = None,
    initial_v: NDArray[np.complex128] | None = None,
) -> SparseWLSResult:
    """Estimate the node voltages (V) of ``network`` from the present channels of
    ``observation`` (module doc): angles against ``reference`` (default the layout's), from
    ``initial_v`` (V; default the flat start), with ``y_state`` (S; default the model's, or the
    measurement data's). A :class:`NetworkMeasurementData` is read through its estimator-visible
    fields only.

    Gates, in order: an angle reference that was not lost (``ambiguous_reference``), a present
    channel (``no_measurements``), a supported network (``unsupported``) and reference
    (``ambiguous_reference``), as many present channels as free
    variables (``rank_deficient``); then, at the final point: an undamped KKT pivot ratio of at
    least ``pivot_tol`` (``rank_deficient``) and ``ill_cond_tol`` (``ill_conditioned``), no
    undefined derivative (``rank_deficient``), convergence (``not_converged``), ``Re V_ref``
    clear of zero (``ambiguous_reference``) and positive, flipped only if every present channel
    is sign-invariant (``invalid_result``), and the constraints held (``invalid_result``).
    ``ValueError`` when the inputs do not fit together."""
    t0 = time.perf_counter()
    cfg = config if config is not None else SparseWLSConfig()
    model, y_state, ref = estimator_inputs(network, layout, observation, reference, y_state)
    present = np.asarray(observation.present, dtype=np.bool_)
    n_present = int(present.sum())

    def early(status: SparseWLSStatus, why: str, n_free: int, rank: RankStatus) -> SparseWLSResult:
        elapsed = time.perf_counter() - t0
        verdict, run = _Verdict(status, rank, None, None, why), _Run(None, 0, False, why)
        return _result(verdict, run, None, n_free, n_present, (elapsed, 0.0, elapsed))

    if ref is None:
        why = f"no angle reference: {reference!r} (the synchronized phasors were lost)"
        return early("ambiguous_reference", why, -1, "unknown")
    if n_present == 0:
        return early("no_measurements", "no present channel", -1, "unknown")
    try:
        constraints = sparse_linear_constraints(model, ref, y_state=y_state)
    except ConstraintError as err:
        return early(err.status, str(err), -1, "unknown")
    n_free = constraints.n_free_vars
    if n_present < n_free:
        why = f"{n_present} present channels for {n_free} free variables"
        return early("rank_deficient", why, n_free, "deficient")
    if initial_v is not None and not np.isfinite(initial_v).all():
        raise ValueError("initial_v must be finite")
    x0 = constraints.x0 if initial_v is None else constraints.coordinates.to_scaled(initial_v)
    c = constraints.c_eq
    problem = _Problem(
        compile_operators(model, layout, y_state=constraints.y_state), constraints, present,
        observation.z[present], observation.sigma[present], cfg, sp.csr_matrix(c.T @ c),
    )  # fmt: skip
    t1 = time.perf_counter()
    run = _gauss_newton(problem, x0)
    verdict = _verdict(problem, run, not reads_sign(layout, present))
    t2 = time.perf_counter()
    return _result(verdict, run, problem, n_free, n_present, (t1 - t0, t2 - t1, t2 - t0))


def _result(
    verdict: _Verdict,
    run: _Run,
    p: _Problem | None,
    n_free: int,
    n_present: int,
    times: tuple[float, float, float],
) -> SparseWLSResult:
    point, check, nan = verdict.point, verdict.check, math.nan
    v = None if p is None or point is None else p.constraints.coordinates.to_complex(point.x)
    res = None if p is None or v is None else sparse_constraint_residual(p.constraints, v)
    optimality = nan
    if p is not None and point is not None and check is not None and check.step is not None:
        optimality = _optimality(p, point, check)[0]
    return SparseWLSResult(
        status=verdict.status,
        v_est=_read_only(v) if verdict.status == "ok" and v is not None else None,
        iterations=run.iterations,
        objective=nan if point is None else point.rho,
        weighted_residual_norm=nan if point is None else float(np.linalg.norm(point.r)),
        optimality=optimality,
        max_constraint_residual_a=nan if res is None else res.max_current_residual_a,
        relative_constraint_residual=nan if res is None else res.relative_residual,
        rank_status=verdict.rank,
        min_pivot_ratio=nan if check is None else check.ratio,
        n_free_vars=n_free,
        n_present=n_present,
        weighted_residuals=None if point is None else _read_only(point.r),
        assembly_time_s=times[0],
        solve_time_s=times[1],
        wall_time_s=times[2],
        termination_message=run.message,
        failure_reason=verdict.reason,
    )
