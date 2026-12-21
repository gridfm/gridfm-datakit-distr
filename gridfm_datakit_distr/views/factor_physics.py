"""The per-unit physics of the factor-graph view: the builders that scale the stored SI model
into the per-unit arrays of :mod:`gridfm_datakit_distr.views.factor_schema`, and the functions
that compute on those arrays — the maps between per-unit and SI values, the source power and
ZIP deviation, the OPF objective, and Kirchhoff's current law on the graph.

Pure NumPy on the stored model: no I/O, no engine, no CasADi. :func:`kcl_residual` delegates
the branch currents and node injections to :mod:`gridfm_datakit_distr.model.powerflow`, the
single source of truth for the current balance, and the source cost to
:mod:`gridfm_datakit_distr.opf.support`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from gridfm_datakit_distr.model.electrical import GROUND, zip_power
from gridfm_datakit_distr.model.powerflow import BranchTable, branch_currents, node_injections
from gridfm_datakit_distr.model.source import SourcePowerAt, vsource_of
from gridfm_datakit_distr.model.units import (
    BESS_PREFIX,
    DG_PREFIX,
    PV_PREFIX,
    WIND_PREFIX,
    generator_name,
)
from gridfm_datakit_distr.opf.support import source_cost
from gridfm_datakit_distr.views.factor_schema import (
    CONDUCTOR_CLASSES,
    CONNECTIONS,
    CONSTANT_POWER,
    DEVICE_KINDS,
    PD_ELEMENT_CLASSES,
    ComplexArray,
    Conductors,
    Devices,
    FactorGraph,
    FloatArray,
    G,
    IntArray,
    KCLResidual,
    PDElements,
)

if TYPE_CHECKING:
    from gridfm_datakit_distr.io.reader import VariantData
    from gridfm_datakit_distr.model.electrical import ElectricalModel, Element


def _conductors(
    model: ElectricalModel,
    convention: NDArray[np.bool_],
    bounded: NDArray[np.bool_],
    vmin_pu: float,
    vmax_pu: float,
) -> Conductors:
    buses: dict[str, int] = {}
    bus_idx = np.array([buses.setdefault(n.bus, len(buses)) for n in model.nodes], dtype=np.int64)
    unknown = sorted({n.conductor for n in model.nodes} - set(CONDUCTOR_CLASSES))
    if unknown:
        raise ValueError(f"{model.variant_id}: unknown conductor labels {unknown}")
    conductor = np.array([CONDUCTOR_CLASSES.index(n.conductor) for n in model.nodes], np.int64)
    kv = np.array([n.kv_base_ln for n in model.nodes], dtype=np.float64)
    ratio = np.array([n.nominal_v_ln / n.base_v_ln for n in model.nodes], dtype=np.float64)
    return Conductors(
        bus_idx=bus_idx,
        bus_names=tuple(buses),
        conductor=conductor,
        kv_base_ln=kv,
        nominal_ratio=ratio,
        is_source=np.array([n.is_source for n in model.nodes], dtype=bool),
        is_grounded=np.array([n.is_grounded for n in model.nodes], dtype=bool),
        ground_by_convention=convention,
        v_limit_mask=bounded,
        vmin_pu=np.where(bounded, vmin_pu * ratio, 0.0),
        vmax_pu=np.where(bounded, vmax_pu * ratio, 0.0),
    )


PLACED = (("pv", "pv_kwp", PV_PREFIX), ("wind", "wind_kw", WIND_PREFIX),
          ("bess", "storage_kw", BESS_PREFIX), ("dg", "dg_kw", DG_PREFIX))  # fmt: skip
"""Kind, ``perturbation`` key and name prefix of the units the variants place."""


def placed_units(perturbation: str | None) -> dict[str, str]:
    """Lower-case element name -> kind of each unit a variant's ``perturbation`` (the JSON of
    ``variants/variants``) placed: a generator of the network's own files is none of them, whatever
    its name."""
    data = json.loads(perturbation) if perturbation else {}
    return {
        generator_name(prefix, load).lower(): kind
        for kind, key, prefix in PLACED
        for load in data.get(key, {})
    }


def _kind(element_class: str, name: str, placed: dict[str, str]) -> str:
    if element_class != "generator":  # load, pvsystem, storage, vsource
        return element_class
    return placed.get(name.lower(), "generator")


def _connection(model: ElectricalModel, unit: Element, branches: list[tuple[int, int]]) -> str:
    """The connection of a unit's branches (:func:`~gridfm_datakit_distr.model.pairs.
    unit_branches` gives one of these)."""
    second = {q for _, q in branches}
    if unit.is_delta and len(branches) > 1:  # open or closed, whatever conductor closes it
        return "delta"
    if second == {GROUND}:
        return "wye_g"
    if len(second) == 1 and model.nodes[next(iter(second))].conductor == "n":
        return "wye_n"
    if len(branches) in (2, 3) and unit.is_delta is None:  # before 2.2.0: the closed delta
        return "delta"
    if len(second) == 1 and len(branches) <= 2:  # one or two phases to another phase
        return "p2p"
    raise ValueError(f"{model.variant_id}: branches {branches} of no known connection")


def _devices(variant: VariantData, placed: dict[str, str]) -> Devices:
    model, base = variant.model, variant.base_v
    units = sorted(variant.branches)
    vsource = vsource_of(model)
    names, kinds, connections, n_branches, weights, v_rated = [], [], [], [], [], []
    t_node, t_dev, t_pos, t_ref = [], [], [], []
    b_dev, b_p, b_q = [], [], []
    for d, idx in enumerate(units):
        e, br = model.elements[idx], variant.branches[idx]
        terminal = e.terminals[0]
        on = [n for n in terminal if n != GROUND]
        if len({float(base[n]) for n in on}) != 1:
            raise ValueError(f"{variant.variant_id}: {e.name} spans nodes of different bases")
        connection = _connection(model, e, br)
        names.append(e.name)
        kinds.append(DEVICE_KINDS.index(_kind(e.element_class, e.name, placed)))
        connections.append(CONNECTIONS.index(connection))
        n_branches.append(len(br))
        z = variant.zip.get(idx)
        weights.append(CONSTANT_POWER if z is None else z.weights)
        v_rated.append(1.0 if z is None else z.v_rated_v / float(base[on[0]]))
        reference = {q for _, q in br} if connection == "wye_n" else set()
        for k, node in enumerate(terminal):
            if node != GROUND:
                t_node.append(node)
                t_dev.append(d)
                t_pos.append(k)
                t_ref.append(node in reference)
        for p, q in br:
            b_dev.append(d)
            b_p.append(p)
            b_q.append(q)
    d = len(units)
    names.append(vsource.name)
    kinds.append(DEVICE_KINDS.index("vsource"))
    connections.append(CONNECTIONS.index("source"))
    n_branches.append(0)
    weights.append(CONSTANT_POWER)
    v_rated.append(1.0)
    for k, node in enumerate(variant.source_nodes.tolist()):
        t_node.append(node)
        t_dev.append(d)
        t_pos.append(k)
        t_ref.append(False)
    element_idx = np.array([*units, vsource.idx], dtype=np.int64)
    device_of_element = np.full(len(model.elements), -1, dtype=np.int64)
    device_of_element[element_idx] = np.arange(element_idx.size)

    def ints(x: list[int]) -> IntArray:
        return np.array(x, dtype=np.int64)

    return Devices(
        element_idx=element_idx,
        names=tuple(names),
        kind=ints(kinds),
        connection=ints(connections),
        n_branches=ints(n_branches),
        zip_weights=np.array(weights, dtype=np.float64).reshape(-1, 6),
        v_rated_pu=np.array(v_rated, dtype=np.float64),
        terminal_node=ints(t_node),
        terminal_device=ints(t_dev),
        terminal_position=ints(t_pos),
        terminal_is_reference=np.array(t_ref, dtype=bool),
        branch_device=ints(b_dev),
        branch_p=ints(b_p),
        branch_q=ints(b_q),
        device_of_element=device_of_element,
    )


def _pd_elements(model: ElectricalModel, base_v: FloatArray, s_base: float) -> PDElements:
    elements = model.pd_elements()
    unknown = sorted({e.element_class for e in elements} - set(PD_ELEMENT_CLASSES))
    if unknown:
        raise ValueError(f"{model.variant_id}: unknown power-delivery classes {unknown}")
    pos_el, pos_node, pos_base = [], [], []
    rows, cols, values = [], [], []
    ref = np.zeros(len(elements), dtype=np.float64)
    offset = 0
    for k, e in enumerate(elements):
        local = np.array(e.local_nodes(), dtype=np.int64)
        on = local != GROUND
        if not on.any():
            raise ValueError(f"{model.variant_id}: {e.name} has no position on a node")
        ref[k] = base_v[local[on][0]]
        # a position on ground: the base of its terminal's first position on a node (a winding
        # keeps its own scale), the element's if the whole terminal is on ground
        grid = base_v[np.maximum(local, 0)].reshape(-1, e.n_conductors)
        on_t = on.reshape(grid.shape)
        first_on = grid[np.arange(grid.shape[0]), on_t.argmax(axis=1)]
        fill = np.where(on_t.any(axis=1), first_on, ref[k])
        b = np.asarray(np.where(on_t, grid, fill[:, None]).ravel(), dtype=np.float64)
        y = e.yprim
        assert y is not None  # pd_elements checked it
        r, c = np.nonzero(y)
        rows.append(offset + r)
        cols.append(offset + c)
        values.append(y[r, c] * b[r] * b[c] / s_base)
        pos_el.append(np.full(local.size, k, dtype=np.int64))
        pos_node.append(local)
        pos_base.append(b)
        offset += local.size
    n_cond = np.array([e.n_conductors for e in elements], dtype=np.int64)
    position_element = _cat(pos_el, np.int64)
    first = np.r_[0, np.cumsum([e.n_positions for e in elements])[:-1]].astype(np.int64)
    local_k = np.arange(offset, dtype=np.int64) - first[position_element]
    rating_a = np.array([e.rating_a or 0.0 for e in elements], dtype=np.float64)
    rating_va = np.array([e.rating_va or 0.0 for e in elements], dtype=np.float64)
    return PDElements(
        element_idx=np.array([e.idx for e in elements], dtype=np.int64),
        names=tuple(e.name for e in elements),
        element_class=np.array(
            [PD_ELEMENT_CLASSES.index(e.element_class) for e in elements], dtype=np.int64
        ),
        n_terminals=np.array([e.n_terminals for e in elements], dtype=np.int64),
        n_conductors=n_cond,
        is_tap_dependent=np.array([e.is_tap_dependent for e in elements], dtype=bool),
        rating_a_pu=rating_a * ref / s_base,
        has_rating_a=np.array([e.rating_a is not None for e in elements], dtype=bool),
        rating_va_pu=rating_va / s_base,
        has_rating_va=np.array([e.rating_va is not None for e in elements], dtype=bool),
        position_element=position_element,
        position_terminal=local_k // n_cond[position_element],
        position_conductor=local_k % n_cond[position_element],
        position_node=_cat(pos_node, np.int64),
        position_base_v=_cat(pos_base, np.float64),
        yprim_row=_cat(rows, np.int64),
        yprim_col=_cat(cols, np.int64),
        yprim_pu=_cat(values, np.complex128),
    )


def _cat(parts: Sequence[NDArray[Any]], dtype: type[G]) -> NDArray[G]:
    return np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype=dtype)


def y_state_pu(pd: PDElements, n_nodes: int) -> sp.csr_matrix:
    """``Y_state`` per unit: the Yprims of :class:`PDElements` on their positions' nodes
    (``Σ Sᵀ Yprim S``; entries on ground dropped)."""
    node = pd.position_node
    keep = (node[pd.yprim_row] != GROUND) & (node[pd.yprim_col] != GROUND)
    return sp.csr_matrix(
        (pd.yprim_pu[keep], (node[pd.yprim_row[keep]], node[pd.yprim_col[keep]])),
        shape=(n_nodes, n_nodes),
    )


@dataclass(frozen=True, slots=True, eq=False)
class _VariantArrays:
    variant: VariantData
    conductors: Conductors
    devices: Devices


def _complex(v_pu: FloatArray) -> ComplexArray:
    if np.iscomplexobj(v_pu):
        raise ValueError("expected (N, 2) voltages (re, im), got complex values")
    v = np.asarray(v_pu, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 2:
        raise ValueError(f"expected (N, 2) voltages (re, im), got shape {v.shape}")
    return np.asarray(v[:, 0] + 1j * v[:, 1], dtype=np.complex128)


def _pairs(v: ComplexArray) -> FloatArray:
    return np.stack([v.real, v.imag], axis=-1).astype(np.float64)


def denormalize_v(graph: FactorGraph, v_pu: FloatArray) -> ComplexArray:
    """Node voltages (V, complex, node order) of per-unit ``(N, 2)`` voltages: the ``v_pred`` of
    :func:`~gridfm_datakit_distr.evaluation.evaluate_pf_scenario`."""
    v = _complex(v_pu)
    if v.size != graph.static.n_nodes:
        raise ValueError(f"{v.size} voltages for {graph.static.n_nodes} nodes")
    return np.asarray(v * graph.static.base_v, dtype=np.complex128)


def source_power_pu(graph: FactorGraph, v_pu: FloatArray, at: SourcePowerAt | None = None) -> float:
    """Active power the source delivers at ``v_pu``, per unit, of ``i_s = y_s (e_s - v_s)``:
    at its terminal, ``Re(v_sᴴ i_s)``, or at its ideal voltages, ``Re(e_sᴴ i_s)`` (``at``:
    ``terminal`` or ``ideal``; None: the OPF label's ``source_power_at``, ``terminal`` without
    one), the OPF's source cost argument."""
    if at is None:
        at = graph.opf.source_power_at if graph.opf is not None else "terminal"
    st, e = graph.static, graph.e_s_pu
    v = _complex(v_pu)[st.source_nodes]
    return float(np.real(np.vdot(v if at == "terminal" else e, st.y_s_pu @ (e - v))))


def zip_deviation_pu(graph: FactorGraph, v_pu: FloatArray) -> float:
    """How much more active power the loads draw at ``v_pu`` than at their set-points, per unit:
    ``Σ (p0 / n) (z_p r² + i_p r + p_p - 1)`` over the branches of every load, ``r`` the
    branch voltage over ``v_rated_pu`` (0 for a constant-power load)."""
    dev = graph.static.devices
    v = _complex(v_pu)
    load = dev.kind[dev.branch_device] == DEVICE_KINDS.index("load")
    b, p, q = dev.branch_device[load], dev.branch_p[load], dev.branch_q[load]
    dv = v[p] - np.where(q == GROUND, 0.0, v[np.maximum(q, 0)])
    share = (graph.p0_pu[b] / dev.n_branches[b]).astype(np.complex128)
    drawn = zip_power(share, np.abs(dv) / dev.v_rated_pu[b], dev.zip_weights[b])
    return float(np.sum(drawn.real - share.real))


def opf_objective(
    graph: FactorGraph, v_pu: FloatArray, p_pu: FloatArray, q_pu: FloatArray
) -> float:
    """The OPF's objective from per-unit values and costs: ``Σ c2 p² + c1 p`` over the source (at
    ``v_pu``, :func:`source_power_pu`; its export at its own price,
    :func:`~gridfm_datakit_distr.opf.support.source_cost`) and the controls (``p_pu``, ``q_pu``,
    :attr:`OPFTargets.unit_device` order), plus ``Σ cq q²``, minus the source's ``c1`` times
    :func:`zip_deviation_pu` with ``zip_objective`` ``loss_aware``."""
    if graph.opf is None:
        raise ValueError(f"scenario {graph.scenario_id} has no OPF targets (task 'pf')")
    o, p = graph.opf, np.asarray(p_pu, dtype=np.float64)
    q = np.asarray(q_pu, dtype=np.float64)
    ps = source_power_pu(graph, v_pu)
    c1e = o.source_c1_pu if o.source_c1_export_pu is None else o.source_c1_export_pu
    c2e = o.source_c2_pu if o.source_c2_export_pu is None else o.source_c2_export_pu
    f = source_cost(ps, o.source_c1_pu, o.source_c2_pu, c1e, c2e) + o.c1_pu @ p + o.c2_pu @ p**2
    if o.cq_pu is not None:
        f += o.cq_pu @ q**2
    if o.zip_objective == "loss_aware":
        f -= o.source_c1_pu * zip_deviation_pu(graph, v_pu)
    return float(f)


def kcl_residual(
    graph: FactorGraph, v_pu: FloatArray, p_pu: FloatArray, q_pu: FloatArray
) -> KCLResidual:
    """Kirchhoff's current law at node voltages ``v_pu`` ``(N, 2)`` with the devices drawing
    ``p_pu + j q_pu`` at their set-points (``graph.p0_pu, graph.q0_pu`` for the power flow,
    :meth:`FactorGraph.opf_device_power` for the OPF):
    ``y_state v + y_s (v_s - e_s) + Σ_branches (i at p, -i at q)``, ``i = conj(s / (v_p - v_q))``
    the current a branch draws, ``s`` its equal share of the device's power, a ZIP load's at
    ``r = |v_p - v_q| / v_rated_pu`` (:func:`~gridfm_datakit_distr.model.electrical.zip_power`).
    A branch at zero power draws nothing. Pure NumPy, per unit throughout."""
    st, dev = graph.static, graph.static.devices
    v = _complex(v_pu)
    if v.size != st.n_nodes:
        raise ValueError(f"{v.size} voltages for {st.n_nodes} nodes")
    s0 = np.asarray(np.asarray(p_pu, np.float64) + 1j * np.asarray(q_pu, np.float64), np.complex128)
    if s0.shape != dev.kind.shape:
        raise ValueError(f"expected {dev.kind.size} device powers, got shape {s0.shape}")
    y = st.y_state_pu
    r = np.asarray(y @ v, dtype=np.complex128)
    gross = np.asarray(abs(y) @ np.abs(v), dtype=np.float64)
    src, e = st.source_nodes, graph.e_s_pu
    r[src] += st.y_s_pu @ (v[src] - e)
    gross[src] += np.abs(st.y_s_pu) @ (np.abs(v[src]) + np.abs(e))
    b, p, q = dev.branch_device, dev.branch_p, dev.branch_q
    grounded = q == GROUND
    share = s0[b] / dev.n_branches[b]
    branch_w = dev.zip_weights[b]
    is_zip = np.any(branch_w != CONSTANT_POWER, axis=1)
    zip_idx = np.flatnonzero(is_zip).astype(np.int64)
    table = BranchTable(
        a=p,
        b=q,
        s=share,
        zip_idx=zip_idx,
        zip_v0=dev.v_rated_pu[b[zip_idx]],
        zip_w=branch_w[zip_idx],
    )
    i = branch_currents(table, v)
    r -= node_injections(table, i, st.n_nodes)
    np.add.at(gross, p, np.abs(i))
    np.add.at(gross, q[~grounded], np.abs(i[~grounded]))
    return KCLResidual(r_pu=r, gross_pu=gross)
