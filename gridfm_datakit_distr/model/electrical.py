"""Electrical layer of the internal model: nodes, elements and primitive admittances.

Pure data and linear algebra, no OpenDSS. Conventions (outputs.md §1, §4):

- node indices are dense and 0-based; ground is never a node: a terminal position tied to
  ground has node index :data:`GROUND` (-1);
- an element's *local ordering* is terminal-major (terminal 0, positions 0..n_cond-1, then
  terminal 1, ...), the order of OpenDSS ``CktElement.NodeOrder``;
- ``yprim`` is the primitive admittance matrix in S, in local ordering, so that the currents
  flowing into the element are ``yprim @ v_local`` (ground positions have v = 0);
- ``kv_base_ln`` is the line-to-neutral base voltage of the node's bus, in kV;
- a load's power is constant unless it has a :class:`ZIP` (OpenDSS ``model=8``): then each branch
  it draws through takes its share of :func:`zip_power` at that branch's voltage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from gridfm_datakit_distr.model.classes import UNIT_CLASSES

GROUND = -1

ComplexMatrix = NDArray[np.complex128]


@dataclass(frozen=True, slots=True)
class Node:
    """One node (a conductor of a bus)."""

    idx: int
    bus: str
    conductor: str
    """``a``, ``b``, ``c``, ``n``, ``s1``, ``s2`` (outputs.md §1)."""
    opendss_node: str
    """OpenDSS name ``bus.k``."""
    kv_base_ln: float
    is_grounded: bool = False
    r_ground_ohm: float | None = None
    x_ground_ohm: float | None = None
    is_source: bool = False
    kv_nominal_ln: float | None = None
    """Nominal line-to-neutral voltage of the bus (kV) where the catalog declares one different
    from the base; None: the base. Voltage limits are per unit of it."""

    @property
    def base_v_ln(self) -> float:
        """Line-to-neutral base voltage (V)."""
        return self.kv_base_ln * 1e3

    @property
    def nominal_v_ln(self) -> float:
        """Nominal line-to-neutral voltage (V): :attr:`kv_nominal_ln`, else the base."""
        return self.base_v_ln if self.kv_nominal_ln is None else self.kv_nominal_ln * 1e3


@dataclass(frozen=True, slots=True)
class ZIP:
    """Voltage dependence of a load: OpenDSS ``model=8`` with ``ZIPV=[z_p i_p p_p z_q i_q p_q 0]``
    (no cut-off). At ``r = |V_a - V_b| / v_rated_v`` each branch ``(a, b)`` of the load takes its
    share of ``P0 (z_p r^2 + i_p r + p_p) + j Q0 (z_q r^2 + i_q r + p_q)``, ``P0 + j Q0`` the
    load's setpoint (its power at the rated voltage)."""

    v_rated_v: float
    """Rated voltage across each branch (V), OpenDSS's ``VBase``: the load's kV over √3 for a
    two- or three-phase wye, its kV otherwise."""
    z_p: float
    i_p: float
    p_p: float
    z_q: float
    i_q: float
    p_q: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.v_rated_v) and self.v_rated_v > 0):
            raise ValueError(f"v_rated_v must be finite and positive, got {self.v_rated_v}")

    @property
    def weights(self) -> tuple[float, float, float, float, float, float]:
        """``(z_p, i_p, p_p, z_q, i_q, p_q)``, OpenDSS's first six ``ZIPV``."""
        return self.z_p, self.i_p, self.p_p, self.z_q, self.i_q, self.p_q


def zip_power(
    s0: NDArray[np.complex128], r: NDArray[np.float64], weights: NDArray[np.float64]
) -> NDArray[np.complex128]:
    """``P0 (z_p r^2 + i_p r + p_p) + j Q0 (z_q r^2 + i_q r + p_q)`` elementwise: ``s0`` the
    powers at rated voltage, ``r`` the voltage ratios, ``weights`` ``(..., 6)`` as
    :attr:`ZIP.weights`."""
    w = np.asarray(weights, dtype=np.float64)
    fp = (w[..., 0] * r + w[..., 1]) * r + w[..., 2]
    fq = (w[..., 3] * r + w[..., 4]) * r + w[..., 5]
    return np.asarray(s0.real * fp + 1j * (s0.imag * fq), dtype=np.complex128)


@dataclass(frozen=True, eq=False, slots=True)
class Element:
    """A circuit element: its terminal map and, for PD elements, its primitive admittance.

    Extracted models hold enabled elements only; ``enabled`` is False only for disabled elements
    read back from tables that store them."""

    idx: int
    name: str
    """OpenDSS full name, e.g. ``Line.650632``."""
    element_class: str
    """Lower-case class: ``line``, ``transformer``, ``load``, ... (outputs.md §4)."""
    is_pd: bool
    terminals: list[list[int]]
    """Node index per terminal and conductor position; :data:`GROUND` for ground."""
    yprim: ComplexMatrix | None = None
    """Primitive admittance (S), local ordering; ``None`` for power-conversion elements."""
    is_tap_dependent: bool = False
    rating_a: float | None = None
    """Normal ampacity per conductor (A); stored as float32."""
    rating_va: float | None = None
    """Apparent-power rating (VA); stored as float32."""
    enabled: bool = True
    zip: ZIP | None = None
    """A load's voltage dependence; None: constant power (every other element)."""
    n_phases: int | None = None
    """A unit's (load, generator, PV system, storage: :data:`~gridfm_datakit_distr.model.
    classes.UNIT_CLASSES`) OpenDSS ``Phases``; None for every other element, and where it is not
    known (files before schema 2.2.0; a PV system's or storage unit's before 2.4.0): its branches
    then follow its nodes (:func:`~gridfm_datakit_distr.model.pairs.unit_branches`)."""
    is_delta: bool | None = None
    """A unit's OpenDSS ``Conn``, delta or wye; None where ``n_phases`` is."""
    winding_rating_va: tuple[float, ...] | None = None
    """A transformer's rating per winding (VA), in terminal order (OpenDSS ``kVA`` of each
    ``Wdg``); stored as float32. None for every other element, and where it is not known (files
    before schema 2.3.0): every winding then has :attr:`rating_va`, winding 1's."""
    winding_rating_a: tuple[float, ...] | None = None
    """A transformer's rated coil current per winding (A): its rating over the phases times the
    rated coil voltage (OpenDSS ``kV``, over √3 for a wye of two or three phases); stored as
    float32. None where :attr:`winding_rating_va` is."""

    def __post_init__(self) -> None:
        if not self.terminals or not self.terminals[0]:
            raise ValueError(f"{self.name}: an element needs at least one terminal and conductor")
        if self.zip is not None and self.element_class != "load":
            raise ValueError(f"{self.name}: only a load has a ZIP")
        n_conductors = len(self.terminals[0])
        if any(len(terminal) != n_conductors for terminal in self.terminals):
            raise ValueError(f"{self.name}: terminals with different numbers of conductors")
        if (self.n_phases is None) != (self.is_delta is None):
            raise ValueError(f"{self.name}: n_phases and is_delta go together")
        if self.n_phases is not None:
            if self.element_class not in UNIT_CLASSES or len(self.terminals) != 1:
                raise ValueError(f"{self.name}: only a load, generator, PV system or storage "
                                 "unit of one terminal has n_phases, is_delta")  # fmt: skip
            n, conn = self.n_phases, "delta" if self.is_delta else "wye"
            # OpenDSS: a phase more for the star point, or to close a delta of one or two phases
            if n < 1 or n_conductors != (n if self.is_delta and n >= 3 else n + 1):
                raise ValueError(f"{self.name}: {n} phases {conn} on {n_conductors} conductors")
        for ratings in (self.winding_rating_va, self.winding_rating_a):
            if ratings is not None and len(ratings) != len(self.terminals):
                raise ValueError(f"{self.name}: {len(ratings)} winding ratings for "
                                 f"{len(self.terminals)} terminals")  # fmt: skip
        if self.yprim is not None:
            n = self.n_positions
            if self.yprim.shape != (n, n) or self.yprim.dtype != np.complex128:
                raise ValueError(
                    f"{self.name}: yprim must be complex128 ({n}, {n}), "
                    f"got {self.yprim.dtype} {self.yprim.shape}"
                )

    @property
    def n_terminals(self) -> int:
        return len(self.terminals)

    @property
    def n_conductors(self) -> int:
        return len(self.terminals[0])

    @property
    def n_positions(self) -> int:
        """Size of the local ordering: terminals x conductors."""
        return self.n_terminals * self.n_conductors

    def local_nodes(self) -> list[int]:
        """Node index of every local position (terminal-major)."""
        return [node for terminal in self.terminals for node in terminal]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Element):
            return NotImplemented
        return all(_same(getattr(self, f.name), getattr(other, f.name)) for f in fields(self))


def _same(a: object, b: object) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and np.array_equal(a, b)
    return bool(a == b)


@dataclass(slots=True, weakref_slot=True)
class ElectricalModel:
    """Nodes and elements of one network variant, at one network state."""

    network_id: str
    variant_id: str
    nodes: list[Node]
    elements: list[Element]

    def __post_init__(self) -> None:
        for i, node in enumerate(self.nodes):
            if node.idx != i:
                raise ValueError(f"node {node.opendss_node!r} has index {node.idx}, expected {i}")
        for i, element in enumerate(self.elements):
            if element.idx != i:
                raise ValueError(f"element {element.name!r} has index {element.idx}, expected {i}")
        n = self.n_nodes
        for element in self.elements:
            bad = [node for node in element.local_nodes() if not GROUND <= node < n]
            if bad:
                raise ValueError(f"{element.name}: node indices out of range: {bad}")

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    def base_v(self) -> NDArray[np.float64]:
        """Line-to-neutral base voltage of each node (V)."""
        return np.array([node.base_v_ln for node in self.nodes], dtype=np.float64)

    def source_nodes(self) -> NDArray[np.int64]:
        """Indices of the source (slack) nodes."""
        return np.array([node.idx for node in self.nodes if node.is_source], dtype=np.int64)

    def pd_elements(self) -> list[Element]:
        """Enabled power-delivery elements, in element order: those of the network admittance."""
        elements = [e for e in self.elements if e.is_pd and e.enabled]
        missing = [e.name for e in elements if e.yprim is None]
        if missing:
            raise ValueError(f"enabled PD elements without Yprim: {missing[:5]}")
        return elements

    def selection(self) -> sp.csr_matrix:
        """``S``, local positions ← nodes: rows follow the local orderings of
        :meth:`pd_elements` one after the other (the rows of the element results); ground
        positions have zero rows."""
        rows: list[int] = []
        cols: list[int] = []
        offset = 0
        for element in self.pd_elements():
            for k, node in enumerate(element.local_nodes()):
                if node != GROUND:
                    rows.append(offset + k)
                    cols.append(node)
            offset += element.n_positions
        return sp.csr_matrix(
            (np.ones(len(rows)), (np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64))),
            shape=(offset, self.n_nodes),
        )

    def ybus(self) -> sp.csr_matrix:
        """Network admittance ``Y_state`` (S): Σ over enabled PD elements of ``Sᵀ Yprim S``.

        Includes lines, transformers, switches, reactors and capacitors at the current state;
        excludes power-conversion elements and the source impedance.
        """
        empty = np.zeros(0, dtype=np.int64)
        rows, cols, values = [empty], [empty], [np.zeros(0, dtype=np.complex128)]
        for element in self.pd_elements():
            y = element.yprim
            assert y is not None  # pd_elements checked it
            local = np.array(element.local_nodes(), dtype=np.int64)
            r, c = np.nonzero(y)
            keep = (local[r] != GROUND) & (local[c] != GROUND)
            r, c = r[keep], c[keep]
            rows.append(local[r])
            cols.append(local[c])
            values.append(y[r, c])
        return sp.csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=(self.n_nodes, self.n_nodes),
        )
