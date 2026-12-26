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
the exact penalty ``rho + gamma ||C x||_1``, ``gamma = 2 ||lam||_inf``, which the step descends.
``mu`` (Levenberg-Marquardt, on ``H`` only: ``C`` is never relaxed) is 0 unless the pure step is
singular or rejected.

Verdict. Convergence takes a feasible point (``||C x||_inf <= 1e-9``) of converged optimality
and an undamped step from it below ``step_tol`` or predicting a decrease at round-off. The
undamped KKT matrix at the final point is nonsingular iff ``C`` has full row rank and ``J`` full
column rank on its null space: local observability. SuperLU's pivot ratio
``min |U_ii| / max |U_ii|`` reads it, a heuristic, not a bound: below ``pivot_tol`` the rank is
``deficient``, below ``ill_cond_tol`` ``unknown``, neither ever read as full; no damped solve
decides. An estimate is returned only when every gate of :func:`solve_wls_sparse` holds.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Literal, cast, get_args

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
from gridfm_datakit_distr.model.electrical import ElectricalModel, Element, Node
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

SparseWLSStatus = Literal[
    "ok", "no_measurements", "rank_deficient", "ill_conditioned", "ambiguous_reference",
    "unsupported", "size_limit", "not_converged", "invalid_result",
]  # fmt: skip
"""The dense estimator's statuses; ``size_limit`` is never returned here."""
RankStatus = Literal["full", "deficient", "unknown"]

FEASIBILITY_TOL = 1e-9
"""``||C x||_inf`` (rows of unit norm) at which a point counts as feasible."""
FIRST_DAMPING = 1e-6
"""The damping (relative to the mean of ``diag(H)``) tried first when a pure step fails."""
ARMIJO = 1e-4
ROUNDOFF_SLACK = 1e-12
"""Relative change of the objective that is round-off: the increase a line-search step may
make, and the decrease a converged step may still predict."""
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

    max_iter: int = 50
    """Cap on Gauss-Newton iterations, rejected steps included."""
    step_tol: float = 1e-9
    """``||dx||_inf`` (per unit) of a converged undamped step."""
    grad_tol: float = 1e-8
    """:attr:`SparseWLSResult.optimality` over the largest curvature ``max(1, max diag H)``
    at a converged point."""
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
    damping_init: float = 0.0
    """Damping of the first step, relative to the mean of ``diag(H)``."""
    max_damping: float = 1e6
    """Relative damping beyond which a failing step ends the iteration."""

    def __post_init__(self) -> None:
        if self.max_iter < 1 or self.max_line_search < 1:
            raise ValueError("max_iter and max_line_search must be >= 1")
        positive = (
            "step_tol", "grad_tol", "min_alpha", "max_constraint_residual_a", "min_ref_pu",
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
) -> tuple[float, _Step | None]:
    """The augmented KKT step at ``point`` (module doc), ``mu`` ``damping`` times the mean of
    ``diag(H)``, and the pivot ratio of its LU (0.0, no step, when singular or not finite)."""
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
        return 0.0, None
    u = np.abs(lu.U.diagonal())
    ratio = float(u.min() / u.max()) if u.size and u.max() > 0 else 0.0
    sol = d * lu.solve(d * np.concatenate((-g - s * (c.T @ point.cx), -point.cx)))
    if not (np.isfinite(sol).all() and math.isfinite(ratio)):
        return 0.0, None
    return ratio, _Step(sol[: h.shape[0]], sol[h.shape[0] :])


def _check(p: _Problem, point: _Point) -> _Check:
    """The undamped KKT solve at ``point``: the rank verdict's input."""
    coords = p.constraints.coordinates
    jac = sparse_jacobian(
        p.compiled, coords.to_complex(point.x), v_scale=coords.v_scale, mask=p.present
    )
    j = sp.csr_matrix(sp.diags(1.0 / p.sigma) @ jac.matrix)
    g = np.asarray(j.T @ (point.w * point.r), dtype=np.float64)
    ratio, step = _kkt(p, point, j, g, 0.0)
    return _Check(ratio, step, j, g, jac.undefined_channels)


def _optimality(p: _Problem, point: _Point, check: _Check) -> tuple[float, float]:
    """``||g + Cᵀ lam||_inf``, and the same over the largest curvature ``max(1, max diag H)``
    (the step, per unit, cancelling it along the stiffest coordinate): absolute, it never falls
    below ``||H||`` times the round-off of a step, however converged."""
    assert check.step is not None
    opt = float(np.abs(check.g + p.constraints.c_eq.T @ check.step.lam).max(initial=0.0))
    curvature = np.asarray(check.j.multiply(check.j).T @ point.w, dtype=np.float64)
    return opt, opt / max(1.0, float(curvature.max(initial=0.0)))


def _converged(p: _Problem, point: _Point, check: _Check) -> str | None:
    """Why the undamped step from a feasible ``point`` of converged optimality ends the
    iteration: below ``step_tol``, or predicting a decrease ``-g . dx = dx' H dx`` at round-off
    (``dx`` then sits within ~1e-6 standard deviations of the optimum, while a weakly observed
    direction may keep it above ``step_tol``); else None."""
    step = check.step
    if step is None or check.ratio < p.cfg.pivot_tol:
        return None
    if float(np.abs(point.cx).max(initial=0.0)) > FEASIBILITY_TOL:
        return None
    if _optimality(p, point, check)[1] > p.cfg.grad_tol:
        return None
    if float(np.abs(step.dx).max(initial=0.0)) <= p.cfg.step_tol:
        return "converged: step below step_tol"
    if -float(check.g @ step.dx) <= ROUNDOFF_SLACK * max(1.0, point.rho):
        return "converged: predicted decrease at round-off"
    return None


def _line_search(
    p: _Problem, point: _Point, dx: NDArray[np.float64], g: NDArray[np.float64], gamma: float
) -> _Point | None:
    """Backtracking to the Armijo condition on ``rho + gamma ||C x||_1``; None if no finite
    step down to ``min_alpha`` passes. Every step solves ``C dx = -C x``, so the penalty at
    ``x + alpha dx`` is ``(1 - alpha)`` times the current one, exactly: recomputed, its
    round-off times ``gamma`` would drown a converging decrease."""
    infeasibility = float(np.abs(point.cx).sum())
    merit = point.rho + gamma * infeasibility
    slope = min(float(g @ dx) - gamma * infeasibility, 0.0)
    slack = ROUNDOFF_SLACK * max(1.0, abs(merit))
    alpha = 1.0
    for _ in range(p.cfg.max_line_search):
        if alpha < p.cfg.min_alpha:
            break
        trial = _point(p, point.x + alpha * dx)
        if trial is not None:
            trial_merit = trial.rho + gamma * (1.0 - alpha) * infeasibility
            if trial_merit <= merit + ARMIJO * alpha * slope + slack:
                return trial
        alpha *= 0.5
    return None


def _gauss_newton(p: _Problem, x0: NDArray[np.float64]) -> _Run:
    """Iterate from ``x0`` until converged, stalled or out of iterations (module doc)."""
    cfg = p.cfg
    point = _point(p, x0)
    if point is None:
        return _Run(None, 0, False, "the start has non-finite residuals")
    damping = cfg.damping_init
    for it in range(1, cfg.max_iter + 1):
        check = _check(p, point)
        done = _converged(p, point, check)
        if done is not None:
            assert check.step is not None  # the last, negligible step is taken, then checked
            final = _point(p, point.x + check.step.dx)
            point, check = (point, check) if final is None else (final, _check(p, final))
            return _Run(point, it, True, done, check)
        usable = check.step is not None and check.ratio >= cfg.pivot_tol
        step = check.step if usable and damping == 0 else None
        if step is None:
            damping = max(damping, FIRST_DAMPING)
            step = _kkt(p, point, check.j, check.g, damping)[1]
        trial = None
        if step is not None:
            gamma = 2.0 * float(np.abs(step.lam).max(initial=0.0))
            trial = _line_search(p, point, step.dx, check.g, gamma)
        if trial is None:
            damping = max(10.0 * damping, FIRST_DAMPING)
            if damping > cfg.max_damping:
                return _Run(point, it, False, "no acceptable step up to the maximum damping")
            continue
        assert step is not None
        point = trial
        if not usable and float(np.abs(step.dx).max(initial=0.0)) <= cfg.step_tol:
            return _Run(point, it, False, "stalled: undamped KKT singular, damped steps vanish")
        damping = damping / 10.0 if damping >= 10.0 * FIRST_DAMPING else 0.0
    return _Run(point, cfg.max_iter, False, f"not converged in {cfg.max_iter} iterations")


def _model_of(data: NetworkMeasurementData, layout: MeasurementLayout) -> ElectricalModel:
    """The estimator-visible network as a model: its nodes; each PD element at its own index,
    disabled placeholders in the other slots up to the last element the layout names; then one
    single-phase unit per allowed device branch (all the clusters and checks read of units)."""
    sources, grounded = set(data.source_nodes.tolist()), set(data.grounded_nodes.tolist())
    nodes = [
        Node(k, bus, cond, f"{bus}.{cond}", float(data.base_v[k]) / 1e3,
             is_grounded=k in grounded, is_source=k in sources,
             kv_nominal_ln=float(data.nominal_v[k]) / 1e3)
        for k, (bus, cond) in enumerate(zip(data.node_buses, data.node_conductors, strict=True))
    ]  # fmt: skip
    named = [i for s in layout.sensors for i in s.element_indices]
    named += [c.element_idx for c in layout.channels if c.element_idx is not None]
    size = max([*data.pd_element_indices.tolist(), *named], default=-1) + 1
    elements = [Element(i, f"unused#{i}", "load", False, [[0]], enabled=False) for i in range(size)]
    for i, name, cls, terminals, yprim in zip(
        data.pd_element_indices.tolist(), data.pd_element_names, data.pd_element_classes,
        data.pd_terminals, data.pd_yprims, strict=True,
    ):  # fmt: skip
        elements[i] = Element(i, name, cls, True, [list(t) for t in terminals], yprim)
    for p, q in data.allowed_device_branches:
        k = len(elements)
        elements.append(Element(k, f"unit#{k}", "load", False, [[p, q]], n_phases=1,
                                is_delta=False))  # fmt: skip
    return ElectricalModel(data.network_id, data.variant_id, nodes, elements)


def _sign_invariant(layout: MeasurementLayout, present: NDArray[np.bool_]) -> bool:
    """Whether every present channel reads the same at ``-V``: magnitudes and powers, not the
    real or imaginary part of a voltage or current."""
    linear = {"v_re", "v_im", "i_re", "i_im"}
    return not any(c.kind in linear for c, on in zip(layout.channels, present, strict=True) if on)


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

    Gates, in order: a present channel (``no_measurements``), a supported network
    (``unsupported``) and reference (``ambiguous_reference``), as many present channels as free
    variables (``rank_deficient``); then, at the final point: an undamped KKT pivot ratio of at
    least ``pivot_tol`` (``rank_deficient``) and ``ill_cond_tol`` (``ill_conditioned``), no
    undefined derivative (``rank_deficient``), convergence (``not_converged``), ``Re V_ref``
    clear of zero (``ambiguous_reference``) and positive, flipped only if every present channel
    is sign-invariant (``invalid_result``), and the constraints held (``invalid_result``).
    ``ValueError`` when the inputs do not fit together."""
    t0 = time.perf_counter()
    cfg = config if config is not None else SparseWLSConfig()
    if (
        observation.channel_ids != layout.channel_ids
        or observation.layout_digest != layout.digest()
    ):
        raise ValueError("the observation set does not belong to the layout")
    if isinstance(network, NetworkMeasurementData):
        model = _model_of(network, layout)
        y_state = network.y_state if y_state is None else y_state
    else:
        model = network
    ref_name = layout.reference if reference is None else reference
    if ref_name not in get_args(Reference):
        raise ValueError(f"unknown reference {ref_name!r}; one of {get_args(Reference)}")
    present = np.asarray(observation.present, dtype=np.bool_)
    n_present = int(present.sum())

    def early(status: SparseWLSStatus, why: str, n_free: int, rank: RankStatus) -> SparseWLSResult:
        elapsed = time.perf_counter() - t0
        verdict, run = _Verdict(status, rank, None, None, why), _Run(None, 0, False, why)
        return _result(verdict, run, None, n_free, n_present, (elapsed, 0.0, elapsed))

    if n_present == 0:
        return early("no_measurements", "no present channel", -1, "unknown")
    try:
        constraints = sparse_linear_constraints(model, cast(Reference, ref_name), y_state=y_state)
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
    verdict = _verdict(problem, run, _sign_invariant(layout, present))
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
