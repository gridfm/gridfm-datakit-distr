"""Exact forward measurement operators ``h(V)``: every channel of a layout as a function of
arbitrary complex node voltages ``V`` (V), with :data:`GROUND` at 0 V.

Each channel reads one component (magnitude, real or imaginary part) of a complex quantity
``x``, times its ``sign``:

- voltage: ``x = V[p] - V[q]``;
- current: ``x = (Yprim_e @ V_local)[t * n_cond + k]``, into element ``e`` at terminal ``t``,
  conductor position ``k``;
- terminal power: ``x = sum_k V_local[t * n_cond + k] * conj(i_e[t * n_cond + k])`` over every
  conductor of the terminal, neutral included;
- nodal (service, pseudo) power: ``x = -(V[p] - V[q]) * conj((Y_state @ V)[p])``, the power
  drawn through ``(p, q)``: ``(Y_state @ V)[p]`` is the current the units inject at ``p``.

Voltages and currents are linear in ``V``: ``x = L @ V``. Powers are sums of products of two
linear forms: ``x = G @ ((A @ V) * conj(B @ V))``. :func:`compile_operators` assembles the sparse
``L``, ``A``, ``B`` and ``G`` once from the layout and the state's Yprims; evaluating them is
three sparse products.

Phasor components (``*_re``, ``*_im``) read ``V`` in the layout's angle reference: as is for
``synchronized``, else turned by :func:`align_reference_frame` so that the reference source
phase is real and positive, as the estimator pins it. Magnitudes and powers ignore the turn.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from gridfm_datakit_distr.measurements.types import (
    CURRENT_KINDS,
    NODAL_POWER_KINDS,
    VOLTAGE_KINDS,
    ChannelSpec,
    MeasurementLayout,
    ServicePoint,
    resolve_y_state,
)
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element
from gridfm_datakit_distr.model.pairs import unit_power

_MAG, _RE, _IM = 0, 1, 2
_COMPONENT = {"mag": _MAG, "re": _RE, "im": _IM, "p": _RE, "q": _IM}
REFERENCES = ("synchronized", "source_phase_a", "source_phase_b", "source_phase_c")
"""Angle references: absolute (synchronized) angles, or a source phase at angle 0."""
NOMINAL_ANGLE_DEG = {"a": 0.0, "b": -120.0, "c": 120.0, "s1": 0.0, "s2": 180.0}
"""Angle of each phase conductor in balanced nominal operation (degrees); a neutral sits at 0 V."""


def nominal_voltage(model: ElectricalModel, ref_conductor: str | None) -> NDArray[np.complex128]:
    """Balanced nominal voltages (V): each phase node at its nominal line-to-neutral voltage and
    :data:`NOMINAL_ANGLE_DEG`, turned so that conductor ``ref_conductor`` sits at angle 0 (None:
    as is), each neutral at 0 V."""
    shift = 0.0 if ref_conductor is None else NOMINAL_ANGLE_DEG[ref_conductor]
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


def reference_source_node(model: ElectricalModel, reference: str) -> int | None:
    """The source node of phase ``x`` of ``reference = "source_phase_x"``; None when
    ``synchronized``. ``ValueError`` for an unknown reference, or unless exactly one source node
    is on that phase."""
    if reference == "synchronized":
        return None
    if reference not in REFERENCES:
        raise ValueError(f"unknown reference {reference!r}; one of {REFERENCES}")
    phase = reference.removeprefix("source_phase_")
    found = [node.idx for node in model.nodes if node.is_source and node.conductor == phase]
    if len(found) != 1:
        raise ValueError(
            f"{model.variant_id}: {len(found)} source nodes on phase {phase}, one expected"
        )
    return found[0]


def align_reference_frame(
    model: ElectricalModel, v: NDArray[np.complex128], reference: str, *, min_ref_pu: float = 1e-4
) -> NDArray[np.complex128]:
    """Node voltages ``v`` (V) turned so that :func:`reference_source_node` is real and positive;
    ``synchronized``: ``v`` as is. ``ValueError`` as :func:`reference_source_node`, and when the
    reference voltage is not finite or below ``min_ref_pu`` of its base voltage: its angle is
    then undefined, and nothing is borrowed from elsewhere to fix it."""
    v = np.asarray(v, dtype=np.complex128)
    k = reference_source_node(model, reference)
    if k is None:
        return v
    ref = complex(v[k])
    if not (np.isfinite(ref) and abs(ref) >= min_ref_pu * model.nodes[k].base_v_ln):
        raise ValueError(f"{model.variant_id}: reference voltage {ref} V, its angle is undefined")
    out = v * (ref.conjugate() / abs(ref))
    out[k] = abs(ref)  # exactly real, not to round-off
    return out


def _component_of(kind: str) -> int:
    """``v_mag`` -> magnitude, ``i_re`` / ``p_*`` -> real part, ``v_im`` / ``q_*`` -> imaginary."""
    prefix, _, suffix = kind.partition("_")
    return _COMPONENT[suffix if prefix in ("v", "i") else prefix]


@dataclass(slots=True)
class _Sparse:
    """Triplets of a sparse matrix under construction (duplicates add up)."""

    rows: list[int] = field(default_factory=list)
    cols: list[int] = field(default_factory=list)
    values: list[complex] = field(default_factory=list)

    def add(self, row: int, col: int, value: complex) -> None:
        """Add ``value`` at ``(row, col)``; a ground column holds no voltage, so drop it."""
        if col != GROUND and value != 0:
            self.rows.append(row)
            self.cols.append(col)
            self.values.append(value)

    def csr(self, shape: tuple[int, int]) -> sp.csr_matrix:
        return sp.csr_matrix(
            (
                np.array(self.values, dtype=np.complex128),
                (np.array(self.rows, dtype=np.int64), np.array(self.cols, dtype=np.int64)),
            ),
            shape=shape,
        )


@dataclass(frozen=True, slots=True, eq=False)
class CompiledOperators:
    """A layout's channels compiled against one network state: ``evaluate(V) -> h(V)``."""

    n_nodes: int
    channel_ids: tuple[str, ...]
    linear_rows: NDArray[np.int64]
    """Channels of a linear quantity, ``x = linear @ V``."""
    linear: sp.csr_matrix
    power_rows: NDArray[np.int64]
    """Channels of a power, ``x = gather @ ((a @ V) * conj(b @ V))``."""
    a: sp.csr_matrix
    b: sp.csr_matrix
    gather: sp.csr_matrix
    component: NDArray[np.int8]
    """Per channel: 0 magnitude, 1 real part, 2 imaginary part of ``x``."""
    sign: NDArray[np.float64]

    def evaluate(self, v: NDArray[np.complex128]) -> NDArray[np.float64]:
        """Every channel's reading at node voltages ``v`` (V), ``(n_nodes,)``, in layout order."""
        v = np.asarray(v, dtype=np.complex128)
        if v.shape != (self.n_nodes,):
            raise ValueError(f"voltages must have shape ({self.n_nodes},), got {v.shape}")
        if not np.isfinite(v).all():
            raise ValueError("voltages must be finite")
        x = np.zeros(len(self.channel_ids), dtype=np.complex128)
        x[self.linear_rows] = self.linear @ v
        x[self.power_rows] = self.gather @ ((self.a @ v) * np.conj(self.b @ v))
        c = self.component
        h = np.where(c == _MAG, np.abs(x), np.where(c == _RE, x.real, x.imag))
        return np.asarray(h * self.sign, dtype=np.float64)


def _yprim_row(out: _Sparse, row: int, element: Element, position: int) -> None:
    """Row ``position`` of the element's Yprim, as a linear form of the node voltages."""
    y = element.yprim
    assert y is not None  # validate_against_model checked it
    for node, value in zip(element.local_nodes(), y[position], strict=True):
        out.add(row, node, complex(value))


def _linear_row(model: ElectricalModel, out: _Sparse, row: int, channel: ChannelSpec) -> None:
    if channel.kind in VOLTAGE_KINDS:
        assert channel.node_p is not None
        assert channel.node_q is not None
        out.add(row, channel.node_p, 1.0)
        out.add(row, channel.node_q, -1.0)
        return
    assert channel.element_idx is not None
    assert channel.terminal is not None
    assert channel.conductor_pos is not None
    element = model.elements[channel.element_idx]
    _yprim_row(out, row, element, channel.terminal * element.n_conductors + channel.conductor_pos)


def _power_terms(
    model: ElectricalModel,
    y_state: sp.csr_matrix,
    a: _Sparse,
    b: _Sparse,
    channel: ChannelSpec,
    first: int,
) -> int:
    """Write a power channel's terms from term index ``first``; return how many it took."""
    if channel.kind in NODAL_POWER_KINDS:
        p, q = channel.node_p, channel.node_q
        assert p is not None
        assert q is not None
        a.add(first, p, -1.0)
        a.add(first, q, 1.0)
        start, stop = y_state.indptr[p], y_state.indptr[p + 1]
        for col, value in zip(y_state.indices[start:stop], y_state.data[start:stop], strict=True):
            b.add(first, int(col), complex(value))
        return 1
    assert channel.element_idx is not None
    assert channel.terminal is not None
    element = model.elements[channel.element_idx]
    local = element.local_nodes()
    n_cond = element.n_conductors
    for k in range(n_cond):
        position = channel.terminal * n_cond + k
        a.add(first + k, local[position], 1.0)
        _yprim_row(b, first + k, element, position)
    return n_cond


def compile_operators(
    model: ElectricalModel, layout: MeasurementLayout, *, y_state: sp.csr_matrix | None = None
) -> CompiledOperators:
    """The operators of every channel of ``layout`` at the state of ``model`` (its Yprims, and
    ``y_state`` for nodal powers, ``model.ybus()`` if None). ``ValueError`` if the layout does
    not fit the model."""
    layout.validate_against_model(model)
    channels = layout.channels
    need_y = any(c.kind in NODAL_POWER_KINDS for c in channels)
    n = model.n_nodes
    y = resolve_y_state(model, y_state) if need_y else _Sparse().csr((n, n))
    linear, a, b, gather = _Sparse(), _Sparse(), _Sparse(), _Sparse()
    linear_rows: list[int] = []
    power_rows: list[int] = []
    n_terms = 0
    for i, channel in enumerate(channels):
        if channel.kind in VOLTAGE_KINDS or channel.kind in CURRENT_KINDS:
            _linear_row(model, linear, len(linear_rows), channel)
            linear_rows.append(i)
            continue
        taken = _power_terms(model, y, a, b, channel, n_terms)
        for term in range(n_terms, n_terms + taken):
            gather.rows.append(len(power_rows))
            gather.cols.append(term)
            gather.values.append(1.0)
        n_terms += taken
        power_rows.append(i)
    return CompiledOperators(
        n_nodes=n,
        channel_ids=layout.channel_ids,
        linear_rows=np.array(linear_rows, dtype=np.int64),
        linear=linear.csr((len(linear_rows), n)),
        power_rows=np.array(power_rows, dtype=np.int64),
        a=a.csr((n_terms, n)),
        b=b.csr((n_terms, n)),
        gather=gather.csr((len(power_rows), n_terms)),
        component=np.array([_component_of(c.kind) for c in channels], dtype=np.int8),
        sign=np.array([c.sign for c in channels], dtype=np.float64),
    )


def evaluate_channels(
    model: ElectricalModel,
    layout: MeasurementLayout,
    v: NDArray[np.complex128],
    *,
    y_state: sp.csr_matrix | None = None,
) -> NDArray[np.float64]:
    """``compile_operators(model, layout, y_state=y_state).evaluate(v)``."""
    return compile_operators(model, layout, y_state=y_state).evaluate(v)


def reconcile_service_power(
    model: ElectricalModel,
    service: ServicePoint,
    s_drawn: Mapping[int, complex],
    v: NDArray[np.complex128],
) -> complex:
    """The power (VA) a service point's units draw at node voltages ``v``, from their setpoints
    ``s_drawn`` (element index -> VA drawn, export negative): the sum of
    :func:`~gridfm_datakit_distr.model.pairs.unit_power`. A check of the nodal power operator
    on solved power flows; it reads the units' setpoints, so no estimator may call it."""
    missing = [idx for idx in service.all_element_indices if idx not in s_drawn]
    if missing:
        raise ValueError(f"{service.service_id}: no setpoint for elements {missing}")
    total = 0j
    for idx in service.all_element_indices:
        total += unit_power(model, model.elements[idx], s_drawn[idx], v)
    return total
