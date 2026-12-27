"""Exact linear constraints of distribution-system state estimation, and the parameterization of
the node voltages they leave free.

Principle. ``Y_state`` (:meth:`~gridfm_datakit_distr.model.electrical.ElectricalModel.ybus`)
holds every power-delivery element, shunts and grounding included, and leaves out the units and
the source impedance, so ``Y V = J``: ``J`` the currents the units and the source inject into the
network (A). A unit draws its power through its branches
(:func:`~gridfm_datakit_distr.model.pairs.unit_branches`), each moving an unknown current out of
``p`` into ``q`` (into ground when ``q`` is :data:`GROUND`); a source node takes an unknown current
(its ideal voltage sits behind an impedance outside ``Y_state``, so the terminal is never pinned).
Hence ``J = B i``, ``B`` real, one column ``e_p - e_q`` (``e_p`` to ground) per branch and ``e_k``
per source node, and every ``l`` with ``Bᵀ l = 0`` gives an exact linear equation ``lᵀ Y V = 0``,
whatever the powers. ``B`` is the incidence matrix of a graph over the nodes and ground, the
source nodes tied to ground: ``Bᵀ l = 0`` iff ``l`` is constant on each connected component (a
*cluster*) and zero on those holding ground or a source node. The clusters' normalised indicators
are thus an orthonormal basis ``L`` of the left null space, each equation stating that a cluster
draws no net current from the network: a conductor no unit touches is a cluster of its own,
``(Y V)_k = 0``; a phase-to-neutral unit's phase and neutral share one, their network currents
equal and opposite. Topology alone decides, never a snapshot's power.

Coordinates. The solver's real vector stacks ``x = [Re V / v_scale; Im V / v_scale]``,
``v_scale`` the nodes' base voltages (V), so its entries are O(1) per unit
(:class:`StateCoordinates`). With ``D = diag(v_scale)`` and ``Lᵀ Y D = P + j Q``, the complex
equations split into ``[P, -Q] x = 0`` and ``[Q, P] x = 0``; each row is scaled to unit norm. An
unsynchronized study pins the reference source phase's angle, ``Im V_ref = 0``, and leaves
``Re V_ref > 0`` to the solver. The SVD of the rows gives an orthonormal basis of their row space
(``a_eq``) and of their null space ``N``: every feasible ``x`` is ``x0 + N dy``, ``x0`` the
balanced nominal voltages projected onto that subspace, so ``dy = 0`` starts at ``x0`` and
``a_eq (x0 + N dy) = 0`` to round-off for every ``dy``.

Scope. A network without source node, with a section no source reaches (an unfed island) or with
a zone whose voltage to ground only a numerical convention sets
(:func:`~gridfm_datakit_distr.model.ground.is_conventional`) raises
:class:`UnsupportedNetworkError`; the dense build refuses large networks before allocating
(:class:`ConstraintSizeLimitError`). Each error's ``status`` names the class of failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal, get_args

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from gridfm_datakit_distr.measurements.operators import reference_source_node
from gridfm_datakit_distr.measurements.types import (
    MeasurementLayout,
    NetworkMeasurementData,
    device_branches,
)
from gridfm_datakit_distr.model.classes import UNIT_CLASSES
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element, Node
from gridfm_datakit_distr.model.ground import floating_zones, is_conventional, is_fed
from gridfm_datakit_distr.model.pairs import unit_branches
from gridfm_datakit_distr.model.topology import UnionFind

Reference = Literal["synchronized", "source_phase_a", "source_phase_b", "source_phase_c"]
"""The angle reference: absolute angles (synchronized measurements), or a source phase at 0."""
Status = Literal["unsupported", "size_limit", "ambiguous_reference"]

NOMINAL_ANGLE_DEG = {"a": 0.0, "b": -120.0, "c": 120.0, "s1": 0.0, "s2": 180.0}
"""Angle of each phase conductor at the flat start (degrees); a neutral starts at 0 V."""
DENSE_FACTOR = 4
"""Dense float64 arrays of ``(2 n_nodes)^2`` entries held at the peak of the build: the
constraint rows, the SVD's right factor, the null-space basis and the dense admittance."""
MIN_REF_PU = 1e-6
"""Smallest ``|Re V_ref|`` (per unit) of the projected flat start whose sign can be trusted."""
CONSTRAINT_ROUNDOFF = 64.0 * float(np.finfo(np.float64).eps)
"""Relative round-off of a cluster's current balance an estimate may keep
(:func:`constraint_excess`)."""


class ConstraintError(ValueError):
    """The constraints cannot be built; :attr:`status` classifies why."""

    status: ClassVar[Status]


class UnsupportedNetworkError(ConstraintError):
    """A topology the exact constraints do not cover (see the module doc)."""

    status = "unsupported"


class ConstraintSizeLimitError(ConstraintError):
    """The network exceeds the dense build's node or memory limit."""

    status = "size_limit"


class AmbiguousReferenceError(ConstraintError):
    """No unique source node on the reference phase, or a reference forced to zero."""

    status = "ambiguous_reference"


@dataclass(frozen=True, slots=True, eq=False)
class StateCoordinates:
    """Layout of the solver's real vector: ``x[re_slice] = Re V / v_scale``,
    ``x[im_slice] = Im V / v_scale``, stacked. The one place that knows the offsets."""

    v_scale: NDArray[np.float64]
    """Scale of each node's voltage (V), the base line-to-neutral voltage."""

    def __post_init__(self) -> None:
        s = self.v_scale
        if s.ndim != 1 or not (np.isfinite(s).all() and (s > 0).all()):
            raise ValueError("v_scale must be a 1-D array of finite positive voltages")

    @classmethod
    def of(cls, model: ElectricalModel) -> StateCoordinates:
        return cls(model.base_v())

    @property
    def n_nodes(self) -> int:
        return int(self.v_scale.size)

    @property
    def n_vars(self) -> int:
        return 2 * self.n_nodes

    @property
    def re_slice(self) -> slice:
        return slice(0, self.n_nodes)

    @property
    def im_slice(self) -> slice:
        return slice(self.n_nodes, self.n_vars)

    def to_scaled(self, v: NDArray[np.complex128]) -> NDArray[np.float64]:
        """``x`` of the complex node voltages ``v`` (V)."""
        if v.shape != (self.n_nodes,):
            raise ValueError(f"expected {self.n_nodes} node voltages, got shape {v.shape}")
        x = np.empty(self.n_vars, dtype=np.float64)
        x[self.re_slice] = v.real / self.v_scale
        x[self.im_slice] = v.imag / self.v_scale
        return x

    def to_complex(self, x: NDArray[np.float64]) -> NDArray[np.complex128]:
        """The complex node voltages (V) of ``x``."""
        if x.shape != (self.n_vars,):
            raise ValueError(f"expected {self.n_vars} scaled coordinates, got shape {x.shape}")
        return np.asarray((x[self.re_slice] + 1j * x[self.im_slice]) * self.v_scale)


def complex_to_scaled(
    v: NDArray[np.complex128], v_scale: NDArray[np.float64]
) -> NDArray[np.float64]:
    """:meth:`StateCoordinates.to_scaled` for the scales ``v_scale`` (V)."""
    return StateCoordinates(v_scale).to_scaled(v)


def scaled_to_complex(
    x: NDArray[np.float64], v_scale: NDArray[np.float64]
) -> NDArray[np.complex128]:
    """:meth:`StateCoordinates.to_complex` for the scales ``v_scale`` (V)."""
    return StateCoordinates(v_scale).to_complex(x)


@dataclass(frozen=True, slots=True, eq=False)
class LinearConstraints:
    """The exact linear constraints ``a_eq x = 0`` and the feasible set ``x = x0 + N dy``."""

    coordinates: StateCoordinates
    a_eq: NDArray[np.float64]
    """``(rank, 2 n_nodes)``: orthonormal rows spanning the constraints, in scaled coordinates."""
    left_null_b: NDArray[np.float64]
    """``(n_clusters, n_nodes)``: ``Lᵀ``, the normalised cluster indicators (module doc)."""
    null_basis: NDArray[np.float64]
    """``(2 n_nodes, n_free_vars)``: orthonormal ``N``; its reference-angle row is exactly 0."""
    x0: NDArray[np.float64]
    """The balanced nominal voltages projected onto the feasible set, ``Re V_ref > 0``."""
    ref_node_idx: int | None
    """Node whose angle is pinned (``Im V = 0``; ``Re V > 0`` is the solver's to hold);
    None for synchronized measurements."""
    n_zero_injection_nodes: int
    """Nodes neither a unit nor the source touches: ``(Y V)_k = 0`` each."""
    n_physical_complex_eqs: int
    """Complex current balances ``Lᵀ Y V = 0``, one per cluster."""
    n_free_vars: int
    y_state: sp.csr_matrix
    """Network admittance (S) the constraints were built from."""

    def to_scaled(self, dy: NDArray[np.float64]) -> NDArray[np.float64]:
        """``x0 + N dy``."""
        return np.asarray(self.x0 + self.null_basis @ dy, dtype=np.float64)

    def to_complex(self, dy: NDArray[np.float64]) -> NDArray[np.complex128]:
        """The node voltages (V) at ``dy``."""
        return self.coordinates.to_complex(self.to_scaled(dy))

    def project(self, v: NDArray[np.complex128]) -> NDArray[np.float64]:
        """``dy = Nᵀ (x - x0)`` of the node voltages ``v`` (V): the feasible point nearest
        ``v`` in scaled coordinates, ``v`` itself when it is feasible."""
        x = self.coordinates.to_scaled(v)
        return np.asarray(self.null_basis.T @ (x - self.x0), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class ConstraintResidual:
    """How far node voltages are from the exact constraints."""

    max_current_residual_a: float
    """``max |Lᵀ Y V|`` (A), ``L`` orthonormal."""
    relative_residual: float
    """:attr:`max_current_residual_a` over ``max(1 A, max |Y V|)``."""
    reference_re_v: float | None
    """``Re V_ref`` (V); None without reference node."""
    reference_im_v: float | None
    """``Im V_ref`` (V); None without reference node."""
    max_eq_residual: float
    """``max |a_eq x|`` in scaled coordinates, the reference row included."""


def linear_constraints(
    model: ElectricalModel,
    reference: Reference,
    *,
    y_state: sp.csr_matrix | None = None,
    max_dense_nodes: int = 250,
    max_memory_mb: float = 128.0,
) -> LinearConstraints:
    """The exact linear constraints of ``model`` and their feasible parameterization (module
    doc), from ``y_state`` (S; default ``model.ybus()``). Raises, in this order,
    :class:`UnsupportedNetworkError`, :class:`AmbiguousReferenceError` and
    :class:`ConstraintSizeLimitError` (more than ``max_dense_nodes`` nodes, or dense arrays
    above ``max_memory_mb`` MiB), the last before any dense allocation."""
    if reference not in get_args(Reference):
        raise ValueError(f"unknown reference {reference!r}; one of {get_args(Reference)}")
    check_supported(model)
    clusters, n_zero = _injection_clusters(model)
    ref = reference_node(model, reference)
    _check_size(model.n_nodes, max_dense_nodes, max_memory_mb)
    n = model.n_nodes
    if y_state is None:
        y_state = model.ybus()
    elif y_state.shape != (n, n):
        raise ValueError(f"y_state of shape {y_state.shape} for {n} nodes")
    coords = StateCoordinates.of(model)
    left = np.zeros((len(clusters), n), dtype=np.float64)
    for i, cluster in enumerate(clusters):
        left[i, cluster] = 1.0 / np.sqrt(len(cluster))
    rows = _current_balance_rows(left, y_state, coords)
    if ref is not None:
        pin = np.zeros((1, coords.n_vars), dtype=np.float64)
        pin[0, coords.im_slice][ref] = 1.0
        rows = np.vstack((rows, pin))
    a_eq, null = _row_and_null_space(rows)
    if ref is not None:  # the pinned coordinate is in the row space: exactly 0 along N
        null[coords.im_slice][ref] = 0.0
    x0 = null @ (null.T @ coords.to_scaled(_flat_start(model, ref)))
    if ref is not None:
        re_ref = float(x0[coords.re_slice][ref])
        if abs(re_ref) < MIN_REF_PU:
            raise AmbiguousReferenceError(
                f"{model.nodes[ref].opendss_node}: the constraints hold the reference near 0 V"
            )
        x0 = x0 if re_ref > 0 else -x0
    return LinearConstraints(
        coordinates=coords,
        a_eq=a_eq,
        left_null_b=left,
        null_basis=null,
        x0=x0,
        ref_node_idx=ref,
        n_zero_injection_nodes=n_zero,
        n_physical_complex_eqs=len(clusters),
        n_free_vars=int(null.shape[1]),
        y_state=y_state,
    )


def constraint_residual(
    constraints: LinearConstraints, v: NDArray[np.complex128]
) -> ConstraintResidual:
    """The residual of the node voltages ``v`` (V) against ``constraints``."""
    yv = np.asarray(constraints.y_state @ v)
    current = float(np.abs(constraints.left_null_b @ yv).max(initial=0.0))
    x = constraints.coordinates.to_scaled(v)
    ref = constraints.ref_node_idx
    return ConstraintResidual(
        max_current_residual_a=current,
        relative_residual=current / max(1.0, float(np.abs(yv).max(initial=0.0))),
        reference_re_v=None if ref is None else float(v[ref].real),
        reference_im_v=None if ref is None else float(v[ref].imag),
        max_eq_residual=float(np.abs(constraints.a_eq @ x).max(initial=0.0)),
    )


def constraint_excess(
    left: NDArray[np.float64] | sp.csr_matrix,
    y_state: sp.csr_matrix,
    v: NDArray[np.complex128],
    tol_a: float,
) -> float:
    """The largest cluster current residual ``|Lᵀ Y V|_k`` (A) of the node voltages ``v`` (V)
    over its tolerance: ``tol_a``, or the round-off of the terms the balance sums,
    ``CONSTRAINT_ROUNDOFF (|Lᵀ| |Y| |V|)_k``, if larger; above 1 the constraints are missed.
    ``left`` is ``Lᵀ``, dense or sparse. Float64 voltages are rounded to ``eps |V|``, so no
    solution, the exact one included, holds a balance closer than that round-off: IEEE 13's
    1e7 S switch at 2.4 kV sums terms of ~5e10 A, and misses by ~1e-5 A."""
    if not 0.0 < tol_a < np.inf:
        raise ValueError(f"tol_a must be finite and > 0, got {tol_a}")
    current = np.abs(left @ (y_state @ v))
    terms = abs(left) @ (abs(y_state) @ np.abs(v))
    return float((current / np.maximum(tol_a, CONSTRAINT_ROUNDOFF * terms)).max(initial=0.0))


def check_supported(model: ElectricalModel) -> None:
    """:class:`UnsupportedNetworkError` without source node, with an unfed island or with a
    zone grounded by convention only (module doc)."""
    if not any(node.is_source for node in model.nodes):
        raise UnsupportedNetworkError(f"{model.variant_id}: no source node")
    for zone in floating_zones(model):
        where = ", ".join(model.nodes[k].opendss_node for k in zone[:3])
        if not is_fed(model, zone):
            raise UnsupportedNetworkError(f"{model.variant_id}: no source reaches {where}")
        if is_conventional(model, zone):
            raise UnsupportedNetworkError(
                f"{model.variant_id}: the voltage to ground at {where} is a numerical convention"
            )


def reference_node(model: ElectricalModel, reference: Reference) -> int | None:
    """The source node of the reference phase; None when synchronized.
    :class:`AmbiguousReferenceError` unless exactly one source node is on that phase."""
    try:
        return reference_source_node(model, reference)
    except ValueError as err:
        raise AmbiguousReferenceError(str(err)) from None


def model_from_measurement_data(
    data: NetworkMeasurementData, *, layout: MeasurementLayout | None = None
) -> ElectricalModel:
    """The model an estimator may build from ``data``: its nodes (OpenDSS names included, so
    service point ids match the network's own), its PD elements (Yprims) and its units (an
    anonymous name, their wiring) at their element indices, and a disabled placeholder at every
    other index up to the largest one ``data`` or ``layout`` names. Its service points, the
    units' branches, :func:`linear_constraints` and
    :func:`~gridfm_datakit_distr.measurements.operators.compile_operators` are the network's
    own; no unit name, setpoint or power reaches it. ``ValueError`` on an element index given
    twice, or on units whose branches are not ``data.allowed_device_branches``."""
    grounded = set(data.grounded_nodes.tolist())
    sources = set(data.source_nodes.tolist())
    nodes = [
        Node(k, bus, conductor, name, base / 1e3, is_grounded=k in grounded,
             is_source=k in sources, kv_nominal_ln=None if nominal == base else nominal / 1e3)
        for k, (bus, conductor, name, base, nominal) in enumerate(
            zip(data.node_buses, data.node_conductors, data.node_opendss_names,
                data.base_v.tolist(), data.nominal_v.tolist(), strict=True)
        )
    ]  # fmt: skip
    known = {
        int(idx): Element(int(idx), name, cls, True, [list(t) for t in terminals], yprim)
        for idx, name, cls, terminals, yprim in zip(
            data.pd_element_indices.tolist(), data.pd_element_names, data.pd_element_classes,
            data.pd_terminals, data.pd_yprims, strict=True,
        )
    }  # fmt: skip
    for c in data.unit_connections:
        if c.element_idx in known:
            raise ValueError(f"element index {c.element_idx} given twice")
        terminals = [list(t) for t in c.terminals]
        name = f"unit:{c.element_idx}"
        known[c.element_idx] = Element(
            c.element_idx, name, c.element_class, False, terminals,
            n_phases=c.n_phases, is_delta=c.is_delta,
        )  # fmt: skip
    named = [] if layout is None else _element_indices(layout)
    n = 1 + max([*known, *named], default=-1)
    elements = [
        known[i]
        if i in known
        else Element(i, f"hidden:{i}", "load", False, [[GROUND]], enabled=False)
        for i in range(n)
    ]
    model = ElectricalModel(data.network_id, data.variant_id, nodes, elements)
    if device_branches(model) != data.allowed_device_branches:
        raise ValueError(f"{data.variant_id}: the units' branches are not the allowed ones")
    return model


def _injection_clusters(model: ElectricalModel) -> tuple[list[list[int]], int]:
    """The clusters the units' branches join that hold neither a source node nor a branch to
    ground (module doc), and the number of nodes neither a unit nor the source touches."""
    clusters = UnionFind[int](range(model.n_nodes))
    tied = {node.idx for node in model.nodes if node.is_source}
    touched = set(tied)
    for e in model.elements:
        if not (e.enabled and e.element_class in UNIT_CLASSES):
            continue
        branches = unit_branches(model, e)
        if branches is None:  # its injections are unknown: no exact constraint holds there
            raise UnsupportedNetworkError(f"{e.name}: a unit connection not covered")
        for p, q in branches:
            touched.add(p)
            if q == GROUND:
                tied.add(p)
            else:
                touched.add(q)
                clusters.union(p, q)
    roots = {clusters.find(k) for k in tied}
    free = [g for g in clusters.groups() if clusters.find(g[0]) not in roots]
    return free, model.n_nodes - len(touched)


def _check_size(n_nodes: int, max_dense_nodes: int, max_memory_mb: float) -> None:
    need_mb = 8 * (2 * n_nodes) ** 2 * DENSE_FACTOR / 2**20
    if n_nodes > max_dense_nodes or need_mb > max_memory_mb:
        raise ConstraintSizeLimitError(
            f"{n_nodes} nodes need ~{need_mb:.1f} MiB of dense arrays; the limits are "
            f"{max_dense_nodes} nodes and {max_memory_mb:g} MiB"
        )


def _current_balance_rows(
    left: NDArray[np.float64], y_state: sp.csr_matrix, coords: StateCoordinates
) -> NDArray[np.float64]:
    """The real rows of ``Lᵀ Y D x = 0``, each of unit norm (an all-zero row, vacuous, is
    dropped)."""
    ly = (left @ y_state.toarray()) * coords.v_scale
    rows = np.zeros((2, ly.shape[0], coords.n_vars), dtype=np.float64)
    rows[0][:, coords.re_slice], rows[0][:, coords.im_slice] = ly.real, -ly.imag
    rows[1][:, coords.re_slice], rows[1][:, coords.im_slice] = ly.imag, ly.real
    flat = rows.reshape(-1, coords.n_vars)
    norms = np.linalg.norm(flat, axis=1)
    keep = norms > 0
    return np.asarray(flat[keep] / norms[keep, None], dtype=np.float64)


def _row_and_null_space(
    a: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Orthonormal bases of the row space (rows) and null space (columns) of ``a``, the rank
    at NumPy's ``matrix_rank`` tolerance."""
    _, s, vt = np.linalg.svd(a, full_matrices=True)
    tol = s.max(initial=0.0) * max(a.shape) * np.finfo(np.float64).eps
    rank = int((s > tol).sum())
    return vt[:rank], np.ascontiguousarray(vt[rank:].T)


def _flat_start(model: ElectricalModel, ref: int | None) -> NDArray[np.complex128]:
    """Balanced nominal voltages (V), rotated so the reference node sits at angle 0."""
    shift = 0.0 if ref is None else NOMINAL_ANGLE_DEG[model.nodes[ref].conductor]
    return np.array(
        [
            0.0
            if node.conductor == "n"
            else node.nominal_v_ln
            * np.exp(1j * np.deg2rad(NOMINAL_ANGLE_DEG[node.conductor] - shift))
            for node in model.nodes
        ],
        dtype=np.complex128,
    )


def _element_indices(layout: MeasurementLayout) -> list[int]:
    """Every element index ``layout`` names, by a sensor or a channel."""
    named = [idx for sensor in layout.sensors for idx in sensor.element_indices]
    return named + [c.element_idx for c in layout.channels if c.element_idx is not None]
