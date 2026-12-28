"""Local observability and conditioning of the state estimator at one voltage point.

Principle. The estimator moves on the feasible set ``x = x0 + N dy``
(:class:`~gridfm_datakit_distr.state_estimation.constraints.LinearConstraints`), ``x`` the
scaled coordinates. Near node voltages ``v`` a present channel's whitened reading
``h_i / sigma_i`` changes by ``J ddy`` to first order, with

    J = diag(1 / sigma) Dh_scaled(v) N,

``Dh_scaled`` from :mod:`~gridfm_datakit_distr.measurements.jacobian`. The state is locally
observable at ``v`` iff ``J`` has full column rank ``n_free_vars``: no feasible direction leaves
every reading unchanged to first order. Weights ``sigma > 0`` leave the exact rank alone but not
the numerical rank nor the conditioning, which are what a weighted least-squares solver sees.

Numerical rank. The singular values above ``tol = max(J.shape) * eps * s_max`` (NumPy's
``matrix_rank`` default), or ``rcond * s_max`` when ``rcond`` is given. A rank decided close to
the cutoff is fragile: :attr:`ObservabilityReport.cutoff_sensitive` flags a rank that changes
with the cutoff moved by a factor of 10 either way, and :attr:`ObservabilityReport.near_singular`
a full rank that is fragile or whose condition number exceeds ``cond_threshold``.

Priors. A prior (pseudo-measurement, ``ChannelSpec.is_prior``) can make a state observable that
the meters alone leave unobservable, so the rank over the metered channels alone is reported
next to the rank over every present channel.

Undefined derivatives. A magnitude read at zero has no derivative: its row is zero and it is
listed in :attr:`ObservabilityReport.undefined_channels`; while any exists, the point is not
declared observable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.measurements.corruptions import WhiteningTransform
from gridfm_datakit_distr.measurements.jacobian import DEFAULT_MAG_FLOOR, sparse_jacobian
from gridfm_datakit_distr.measurements.operators import CompiledOperators
from gridfm_datakit_distr.measurements.types import MeasurementLayout, ObservationSet
from gridfm_datakit_distr.state_estimation.constraints import LinearConstraints

CUTOFF_FACTOR = 10.0
"""A rank that changes with the cutoff multiplied or divided by this is cutoff-sensitive."""


@dataclass(frozen=True, slots=True, eq=False)
class ObservabilityReport:
    """Rank and conditioning of the reduced weighted Jacobian at one point (module doc)."""

    n_free_vars: int
    n_present_total: int
    n_present_physical: int
    """Present channels that are not priors."""
    n_present_priors: int
    rank: int
    """Numerical rank over every present channel."""
    rank_physical: int
    """Numerical rank over the present channels that are not priors, at their own cutoff."""
    rank_with_priors: int
    """Numerical rank with the priors: :attr:`rank`."""
    is_locally_observable: bool
    """Full rank, no undefined derivative and at least one present channel."""
    is_physically_observable: bool
    """Full physical rank, no undefined derivative among the metered channels and at least one
    present."""
    singular_values: NDArray[np.float64]
    """Singular values of ``J`` over every present channel, descending; read-only."""
    condition_number: float
    """``s_max / s_min`` at full rank with at least one free variable; ``inf`` otherwise."""
    tolerance: float
    """The singular-value cutoff of :attr:`rank`."""
    cutoff_sensitive: bool
    near_singular: bool
    undefined_channels: tuple[int, ...]
    """Layout indices of the present channels whose derivative is undefined at the point."""
    evaluation_point: str
    """Where the Jacobian was taken, e.g. ``flat_start``, ``solution``, ``audit_truth``."""


def reduced_weighted_jacobian(
    compiled: CompiledOperators,
    constraints: LinearConstraints,
    obs: ObservationSet,
    v: NDArray[np.complex128],
    *,
    layout: MeasurementLayout,
    include_priors: bool = True,
    mag_floor: float = DEFAULT_MAG_FLOOR,
    whitening: WhiteningTransform | None = None,
) -> tuple[NDArray[np.float64], tuple[int, ...]]:
    """``J = diag(1 / sigma) Dh_scaled(v) N`` over the present channels (the priors among them
    unless ``include_priors``), rows in layout order, and the undefined channels among them;
    ``W Dh_scaled(v) N`` with a ``whitening`` ``W`` of exactly those rows. ``ValueError``
    unless ``layout``, ``compiled``, ``obs``, ``constraints`` and ``whitening`` agree."""
    prior = _priors(compiled, constraints, obs, layout)
    keep = obs.present if include_priors else obs.present & ~prior
    rows = np.flatnonzero(keep)
    if whitening is not None and not np.array_equal(whitening.present_indices, rows):
        raise ValueError("the whitening covers other channels than the Jacobian's rows")
    return _weighted_jacobian(compiled, constraints, obs, v, keep, mag_floor, whitening)


def diagnose_observability(
    compiled: CompiledOperators,
    constraints: LinearConstraints,
    obs: ObservationSet,
    v: NDArray[np.complex128],
    *,
    layout: MeasurementLayout,
    evaluation_point: str = "custom",
    rcond: float | None = None,
    cond_threshold: float = 1e10,
    mag_floor: float = DEFAULT_MAG_FLOOR,
    whitening: WhiteningTransform | None = None,
) -> ObservabilityReport:
    """The :class:`ObservabilityReport` of the present channels of ``obs`` at node voltages
    ``v`` (V), labelled ``evaluation_point`` (module doc for the rank cutoff). With
    ``whitening`` (covering exactly the present channels), evaluates ``W Dh_scaled(v) N``."""
    if rcond is not None and not (math.isfinite(rcond) and rcond >= 0):
        raise ValueError(f"rcond must be finite and >= 0, got {rcond}")
    if not cond_threshold > 0:
        raise ValueError(f"cond_threshold must be > 0, got {cond_threshold}")
    prior = _priors(compiled, constraints, obs, layout)
    present = obs.present
    if whitening is not None and not np.array_equal(
        whitening.present_indices, np.flatnonzero(present)
    ):
        raise ValueError("the whitening covers other channels than the Jacobian's rows")
    j, undefined = _weighted_jacobian(compiled, constraints, obs, v, present, mag_floor, whitening)
    s = _singular_values(j)
    tol = _cutoff(j.shape, s, rcond)
    rank = _rank(s, tol)
    metered = ~prior[present]  # the physical rows among the present ones, in the same order
    j_physical = j[metered]
    s_physical = _singular_values(j_physical)
    rank_physical = _rank(s_physical, _cutoff(j_physical.shape, s_physical, rcond))
    n_free = constraints.n_free_vars
    n_physical = int(metered.sum())
    full = rank == n_free
    sensitive = _rank(s, tol / CUTOFF_FACTOR) != rank or _rank(s, tol * CUTOFF_FACTOR) != rank
    cond = float(s[0] / s[-1]) if full and n_free > 0 else math.inf
    undefined_physical = [i for i in undefined if not prior[i]]
    s.flags.writeable = False
    return ObservabilityReport(
        n_free_vars=n_free,
        n_present_total=int(present.sum()),
        n_present_physical=n_physical,
        n_present_priors=int(present.sum()) - n_physical,
        rank=rank,
        rank_physical=rank_physical,
        rank_with_priors=rank,
        is_locally_observable=full and not undefined and bool(present.any()),
        is_physically_observable=(
            rank_physical == n_free and not undefined_physical and n_physical > 0
        ),
        singular_values=s,
        condition_number=cond,
        tolerance=tol,
        cutoff_sensitive=sensitive,
        near_singular=full and n_free > 0 and (cond > cond_threshold or sensitive),
        undefined_channels=undefined,
        evaluation_point=evaluation_point,
    )


def _priors(
    compiled: CompiledOperators,
    constraints: LinearConstraints,
    obs: ObservationSet,
    layout: MeasurementLayout,
) -> NDArray[np.bool_]:
    """Which channels are priors, once ``layout``, ``compiled``, ``obs`` and ``constraints``
    are checked to describe the same channels and nodes."""
    if not layout.channel_ids == compiled.channel_ids == obs.channel_ids:
        raise ValueError("layout, compiled operators and observations list different channels")
    if obs.layout_digest != layout.digest():
        raise ValueError("observations of another layout (digest mismatch)")
    if constraints.coordinates.n_nodes != compiled.n_nodes:
        raise ValueError(
            f"constraints over {constraints.coordinates.n_nodes} nodes, "
            f"operators over {compiled.n_nodes}"
        )
    return np.array([c.is_prior for c in layout.channels], dtype=np.bool_)


def _weighted_jacobian(
    compiled: CompiledOperators,
    constraints: LinearConstraints,
    obs: ObservationSet,
    v: NDArray[np.complex128],
    keep: NDArray[np.bool_],
    mag_floor: float,
    whitening: WhiteningTransform | None = None,
) -> tuple[NDArray[np.float64], tuple[int, ...]]:
    result = sparse_jacobian(
        compiled, v, v_scale=constraints.coordinates.v_scale, mask=keep, mag_floor=mag_floor
    )
    reduced = np.asarray(result.matrix @ constraints.null_basis, dtype=np.float64)
    if whitening is not None:
        return whitening.whiten_jacobian(reduced), result.undefined_channels
    return reduced / obs.sigma[keep][:, None], result.undefined_channels


def _singular_values(j: NDArray[np.float64]) -> NDArray[np.float64]:
    """Descending; none for an empty ``j``."""
    return np.asarray(np.linalg.svd(j, compute_uv=False), dtype=np.float64)


def _cutoff(shape: tuple[int, ...], s: NDArray[np.float64], rcond: float | None) -> float:
    s_max = float(s.max(initial=0.0))
    if rcond is not None:
        return rcond * s_max
    return max(shape) * float(np.finfo(np.float64).eps) * s_max


def _rank(s: NDArray[np.float64], tol: float) -> int:
    return int((s > tol).sum())
