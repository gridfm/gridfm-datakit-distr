"""Factor-graph view of a dataset for machine learning: a scenario as per-unit arrays, and back.

A scenario is a graph of three kinds of nodes, read from the stored tables alone (engine-free, as
:mod:`gridfm_datakit_distr.io.reader`, which it builds on):

- ``conductor``: the variant's nodes ``0..N-1`` (``variants/nodes.node_idx``), each a conductor
  (``a``, ``b``, ``c``, ``n``, ``s1``, ``s2``) of a bus (``bus_idx``, dense, in order of first
  appearance);
- ``pd_element``: the enabled power-delivery elements at the scenario's network state (lines,
  switches, transformers of any number of windings, capacitors, reactors), each with its
  primitive admittance; one ``(conductor, pd_element)`` edge per terminal position on a node
  (``variants/element_terminals``; a position on ground, ``node_idx = -1``, has none);
- ``device``: every enabled load, generator, PV system and storage unit (the units of
  :attr:`~gridfm_datakit_distr.io.reader.VariantData.branches`) and the voltage source, one
  ``(conductor, device)`` edge per node of its terminal. A unit draws its power through its
  branches (:func:`~gridfm_datakit_distr.model.pairs.unit_branches`): ``wye_g`` (each phase to
  ground), ``wye_n`` (each phase to a neutral node), ``delta`` (``ab``, ``bc``, ``ca``, or the two
  branches of an open delta, OpenDSS ``phases=2 conn=delta``, whatever conductor, a neutral or
  ground included, closes or joins it), ``p2p`` (branches between phases: one pair, the 240 V
  half of a split-phase service included, or the two of a two-phase wye whose star point is a
  phase conductor).

**Per unit.** Each node has the line-to-neutral base ``V_b = kv_base_ln·1e3`` (V) of its bus; a
network has one power base ``S_b`` (VA): ``s_base_va`` if given, else the configured
``networks.s_base_va``, else ``catalog/networks.s_base_va``. Then, at nodes ``i``, ``j``,

    v_i = V_i / V_b,i    s = S / S_b    i_i = I_i V_b,i / S_b    y_ij = Y_ij V_b,i V_b,j / S_b

so that ``i = y v`` and ``s_i = v_i conj(i_i)`` hold in per unit as in SI (``Y_state``, ``Yprim``
and ``Y_s`` alike; a Yprim position on ground takes the base of its terminal's first position on a
node, so each winding of a transformer keeps its own scale). Costs follow the powers:
``c1_pu = c1 S_b``, ``c2_pu = c2 S_b²``, so the objective keeps its value. Every map is a
scaling by a nonzero factor: :func:`denormalize_v` and :func:`denormalize_opf_dispatch` invert
them to float64 round-off, into the inputs of
:func:`~gridfm_datakit_distr.evaluation.evaluate_pf_scenario` and
:func:`~gridfm_datakit_distr.evaluation.evaluate_opf_scenario`.

**Kirchhoff.** :func:`kcl_residual` evaluates the network's current balance on the per-unit graph
alone, ``(Y_state + Y_s) v - Y_s e_s + Σ_branches i_drawn(v) = 0`` at every node, source nodes
included, ZIP loads at their voltages: the stored labels satisfy it to the precision of the stored
setpoints.

:class:`FactorGraphDataset` reads the scenarios of a split (:func:`~gridfm_datakit_distr.
evaluation.make_splits`) in batches, one read of each table's parts per batch, and keeps the arrays
of each ``(variant_id, state_id)``, which the scenarios sharing it share.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, TypeVar

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scipy.sparse as sp
from numpy.typing import NDArray

from gridfm_datakit_distr.config.schema import resolve_v_nev_max_v
from gridfm_datakit_distr.evaluation.metrics import PFScenarioEvaluation, evaluate_pf_scenario
from gridfm_datakit_distr.evaluation.opf import (
    OPFDispatch,
    OPFScenarioEvaluation,
    OPFScenarioSpec,
    evaluate_opf_scenario,
)
from gridfm_datakit_distr.evaluation.splits import PF_LABEL_STATUS, SPLITS, select_scenarios
from gridfm_datakit_distr.io.model_parquet import NODES
from gridfm_datakit_distr.io.reader import (
    NODE_COLUMNS,
    VARIANTS,
    DatasetReader,
    ScenarioData,
    VariantData,
    read_table,
    rows_by_key,
    voltage_block,
)
from gridfm_datakit_distr.model.cache import BoundedCache
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element, zip_power
from gridfm_datakit_distr.model.ids import split_variant_id
from gridfm_datakit_distr.model.pairs import voltage_bound_pairs
from gridfm_datakit_distr.model.source import SourcePowerAt, scenario_e, vsource_of
from gridfm_datakit_distr.model.units import (
    BESS_PREFIX,
    DG_PREFIX,
    PV_PREFIX,
    WIND_PREFIX,
    generator_name,
)
from gridfm_datakit_distr.opf.support import (
    ObjectiveSettings,
    ZIPObjective,
    ideal_grounds,
    is_opf_label,
    opf_label_mask,
    source_cost,
    thermal_mode_of,
    tiebreak,
    vpn_bounds,
)
from gridfm_datakit_distr.views.stored import PosSeqSettings

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
ComplexArray = NDArray[np.complex128]
Task = Literal["pf", "opf"]
G = TypeVar("G", bound=np.generic)

CONDUCTOR_CLASSES = ("a", "b", "c", "n", "s1", "s2")
PD_ELEMENT_CLASSES = ("line", "switch", "transformer", "capacitor", "reactor")
DEVICE_KINDS = ("load", "pv", "wind", "bess", "dg", "generator", "pvsystem", "storage", "vsource")
"""``pv``, ``wind``, ``bess``, ``dg``: the units the variant placed (its ``perturbation``,
:func:`placed_units`); ``generator``, ``pvsystem``, ``storage``: an OpenDSS ``Generator``,
``PVSystem`` or ``Storage`` of the network's own files, whatever its name (none in the OPF's
scope)."""
CONNECTIONS = ("wye_g", "wye_n", "delta", "p2p", "source")
OPF_KINDS = ("pv", "wind", "bess", "dg")
"""The OPF's controls, in its order (``opf/opf_der``)."""
CONSTANT_POWER = (0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
"""ZIP weights of a constant-power unit."""
META_COLUMNS = ("variant_id", "state_id", "pf_status", "source_v_pu", "source_u2",
                "source_u2_angle_rad")  # fmt: skip
"""The ``scenarios/scenario_meta`` columns :meth:`FactorGraphDataset.load` reads."""
DEFAULT_CACHE_SIZE = 64
"""``(variant_id, state_id)`` whose arrays a :class:`FactorGraphDataset` keeps."""

CONDUCTOR_FEATURES = (
    *(f"is_{c}" for c in CONDUCTOR_CLASSES),
    "kv_base_ln", "nominal_ratio", "is_source", "is_grounded", "ground_by_convention",
    "vmin_pu", "vmax_pu", "e_s_re", "e_s_im", "y_s_re", "y_s_im",
)  # fmt: skip
"""Columns of :func:`node_features` ``["conductor"]``: ``nominal_ratio`` is
``kv_nominal_ln / kv_base_ln``; ``vmin_pu``, ``vmax_pu`` the voltage limits of a phase node to its
neutral or to ground in per unit of its base (0 on a neutral and on a phase node bounded phase to
phase instead, in a zone without a ground reference: :attr:`Conductors.v_limit_mask`); ``e_s`` the
scenario's ideal source voltage and ``y_s`` the diagonal of the source admittance (0 off the
source)."""
PD_ELEMENT_FEATURES = (
    *(f"is_{c}" for c in PD_ELEMENT_CLASSES),
    "n_terminals", "n_conductors", "is_tap_dependent", "has_rating_a", "rating_a_pu",
    "has_rating_va", "rating_va_pu",
)  # fmt: skip
DEVICE_FEATURES = (
    *(f"is_{k}" for k in DEVICE_KINDS),
    *(f"is_{c}" for c in CONNECTIONS),
    "n_branches", "p0_pu", "q0_pu", "z_p", "i_p", "p_p", "z_q", "i_q", "p_q", "v_rated_pu",
)  # fmt: skip
EdgeType = tuple[str, str, str]
PD_TERMINAL: EdgeType = ("conductor", "pd_terminal", "pd_element")
DEVICE_TERMINAL: EdgeType = ("conductor", "device_terminal", "device")
BRANCH_P: EdgeType = ("conductor", "branch_p", "device")
BRANCH_Q: EdgeType = ("conductor", "branch_q", "device")
Y_STATE: EdgeType = ("conductor", "y_state", "conductor")
Y_SOURCE: EdgeType = ("conductor", "y_source", "conductor")
BOUNDED_PAIR: EdgeType = ("conductor", "bounded_pair", "conductor")
EDGE_FEATURES: dict[EdgeType, tuple[str, ...]] = {
    PD_TERMINAL: ("terminal", "position", "y_self_re", "y_self_im"),
    DEVICE_TERMINAL: ("position", "is_reference"),
    BRANCH_P: (),
    BRANCH_Q: ("is_ground",),
    Y_STATE: ("g", "b"),
    Y_SOURCE: ("g", "b"),
    BOUNDED_PAIR: ("is_ground", "vmin_pu", "vmax_pu"),
}
"""Columns of each edge type's attributes (:func:`edges`): ``y_self`` the position's diagonal
Yprim entry; ``is_reference`` a neutral node every branch of a ``wye_n`` unit returns through;
:data:`BRANCH_P` and :data:`BRANCH_Q` one edge per branch each, in the same order: its first and
second node (``is_ground``: the second is ground, the edge then repeats the first node); ``g + jb``
an entry of ``Y_state`` (diagonal included) or of ``Y_s``; :data:`BOUNDED_PAIR` the bounded pairs
and their bounds (:attr:`FactorGraphStatic.pair_vmin_pu`), ground as in :data:`BRANCH_Q`. With
the device features, these give Kirchhoff's law (:func:`kcl_residual`) with no index outside an
edge index."""


# ------------------------------------------------------------------------------- the arrays


@dataclass(frozen=True, slots=True, eq=False)
class Conductors:
    """The conductor nodes of a variant (``variants/nodes``)."""

    bus_idx: IntArray
    bus_names: tuple[str, ...]
    conductor: IntArray
    """Index into :data:`CONDUCTOR_CLASSES`."""
    kv_base_ln: FloatArray
    nominal_ratio: FloatArray
    is_source: NDArray[np.bool_]
    is_grounded: NDArray[np.bool_]
    ground_by_convention: NDArray[np.bool_]
    """The node's voltage to ground is not a label (outputs.md §4): only differences inside its
    zone are."""
    v_limit_mask: NDArray[np.bool_]
    """The nodes :attr:`vmin_pu`, :attr:`vmax_pu` bound: phase nodes bounded to their neutral or
    to ground (:attr:`FactorGraphStatic.bounded_pairs`). Off on a neutral and on a phase node of
    a bus without neutral in a zone without a ground reference (every
    :attr:`ground_by_convention` node, and IEEE 37's feeder behind its delta-delta substation):
    its bus's phase-to-phase pairs are bounded instead."""
    vmin_pu: FloatArray
    vmax_pu: FloatArray
    """``networks.voltage_limits`` of a phase node to its neutral or to ground, per unit of its
    base (``limit · kv_nominal_ln / kv_base_ln``); 0 off :attr:`v_limit_mask`."""

    @property
    def v_label_mask(self) -> NDArray[np.bool_]:
        """The nodes whose voltage to ground is a label: not :attr:`ground_by_convention`."""
        return ~self.ground_by_convention


@dataclass(frozen=True, slots=True, eq=False)
class PDElements:
    """The enabled power-delivery elements at a network state and their terminal positions
    (local ordering, terminal-major, one after the other)."""

    element_idx: IntArray
    names: tuple[str, ...]
    element_class: IntArray
    """Index into :data:`PD_ELEMENT_CLASSES`."""
    n_terminals: IntArray
    n_conductors: IntArray
    is_tap_dependent: NDArray[np.bool_]
    rating_a_pu: FloatArray
    """``rating_a`` per unit of the current base ``S_b / V_b`` of the element's first position on
    a node; 0 without (:attr:`has_rating_a`)."""
    has_rating_a: NDArray[np.bool_]
    rating_va_pu: FloatArray
    has_rating_va: NDArray[np.bool_]
    position_element: IntArray
    """Per position: its element (index into these arrays)."""
    position_terminal: IntArray
    position_conductor: IntArray
    """Conductor position within the terminal (``variants/element_terminals.position``)."""
    position_node: IntArray
    """The node, :data:`~gridfm_datakit_distr.model.electrical.GROUND` (-1) on ground."""
    position_base_v: FloatArray
    """The position's voltage base (V): its node's; on ground, the first node's of its terminal
    (the element's first node's if the whole terminal is on ground)."""
    yprim_row: IntArray
    yprim_col: IntArray
    yprim_pu: ComplexArray
    """The non-zero Yprim entries (block diagonal over the positions), per unit."""


@dataclass(frozen=True, slots=True, eq=False)
class Devices:
    """The units (loads, generators, PV systems, storage units) and voltage source of a variant,
    their terminals and branches."""

    element_idx: IntArray
    names: tuple[str, ...]
    kind: IntArray
    """Index into :data:`DEVICE_KINDS`."""
    connection: IntArray
    """Index into :data:`CONNECTIONS`."""
    n_branches: IntArray
    zip_weights: FloatArray
    """``(D, 6)``: ``(z_p, i_p, p_p, z_q, i_q, p_q)``, :data:`CONSTANT_POWER` unless a ZIP
    load."""
    v_rated_pu: FloatArray
    """A ZIP load's rated branch voltage per unit of its nodes' base; 1 otherwise."""
    terminal_node: IntArray
    terminal_device: IntArray
    terminal_position: IntArray
    terminal_is_reference: NDArray[np.bool_]
    branch_device: IntArray
    branch_p: IntArray
    branch_q: IntArray
    """Second node of each branch, :data:`~gridfm_datakit_distr.model.electrical.GROUND` for
    ground."""
    device_of_element: IntArray
    """Per element of the variant: its device, -1 if none."""


@dataclass(frozen=True, slots=True, eq=False)
class FactorGraphStatic:
    """What the scenarios of one ``(variant_id, state_id)`` share."""

    network_id: str
    variant_id: str
    state_id: str
    s_base_va: float
    base_v: FloatArray
    """Line-to-neutral base voltage of each node (V)."""
    conductors: Conductors
    pd_elements: PDElements
    devices: Devices
    source_nodes: IntArray
    y_s_pu: ComplexArray
    """Source admittance between its ideal voltages and :attr:`source_nodes`, per unit."""
    e_pu: ComplexArray
    """Ideal source voltages at 1 pu, per unit of the source nodes' bases."""
    y_state_pu: sp.csr_matrix
    """``Y_state`` per unit, ``D Y_state D / S_b`` with ``D = diag(V_b)``."""
    bounded_pairs: IntArray
    """``(K, 2)``: the pairs whose voltage the OPF and the metrics bound
    (:func:`~gridfm_datakit_distr.opf.support.vpn_bounds`): phase to neutral, to ground, or phase
    to phase in a zone without a ground reference; then the phase-to-phase branches of delta and
    phase-to-phase units; then, with a neutral-to-earth cap
    (``networks.voltage_limits.v_nev_max_v``), each capped neutral to ground."""
    pair_vmin_pu: FloatArray
    pair_vmax_pu: FloatArray
    """Their bounds on ``|v_p - v_q|``, per unit of the base of their first node (a capped
    neutral's: 0 and the cap)."""

    @property
    def n_nodes(self) -> int:
        return int(self.base_v.size)


@dataclass(frozen=True, slots=True, eq=False)
class OPFTargets:
    """A scenario's OPF label, per unit, its controls (the PV units, wind units, storage units and
    dispatchable generators) in the stored order of ``opf/opf_der``: PV, wind, storage, then
    DG."""

    status: str
    objective: float
    """``opf_meta.objective`` (the label's cost units; unchanged by the per-unit scaling)."""
    source_p_pu: float
    """``opf_meta.source_p_w``: the source's power at the label, which with the dispatch gives
    :attr:`objective` (:func:`source_power_pu` at :attr:`v_pu` differs by the float32 rounding of
    ``source_v_pu`` through the source admittance: ~1e-4 relative on a stiff source)."""
    source_c1_pu: float
    source_c2_pu: float
    """The source's costs of import (:func:`~gridfm_datakit_distr.opf.support.source_cost`)."""
    unit_device: IntArray
    """The device of each control."""
    p_avail_pu: FloatArray
    """``scenarios/der.p_avail_w`` (a generator: ``a · P^max``, the bound of its p; a storage
    unit: its set-point, its fixed p)."""
    s_rated_pu: FloatArray
    """``scenarios/der.s_rated_va``: an inverter's rating; a generator's at availability 1, its
    capability circle ``s_rated · a`` (``a = p_avail / P^max``)."""
    q_max_pu: FloatArray
    c1_pu: FloatArray
    c2_pu: FloatArray
    p_pu: FloatArray
    """The dispatch, injected (generation positive)."""
    q_pu: FloatArray
    v_pu: FloatArray
    """``(N, 2)``: the OPF's node voltages (re, im)."""
    controls_hold: bool | None = None
    """``opf_meta.controls_hold``: whether the regulators and switched capacitors would keep the
    scenario's taps and steps at the label's dispatch; None without controls."""
    cq_pu: FloatArray | None = None
    """The reactive tie-break ``cq S_b²`` of each control (``opf.costs.q_tiebreak_pu``); None:
    none."""
    zip_objective: ZIPObjective = "import_cost"
    """``opf.zip_objective``: ``loss_aware`` subtracts the source's ``c1`` times the ZIP loads'
    deviation (:func:`zip_deviation_pu`)."""
    source_power_at: SourcePowerAt = "terminal"
    """``opf.source_power_at``: where the source's power is read (:func:`source_power_pu`)."""
    source_c1_export_pu: float | None = None
    """The source's ``c1`` of export, per unit (``opf_meta.source_c1_export``); None:
    :attr:`source_c1_pu`."""
    source_c2_export_pu: float | None = None
    """Its ``c2`` of export, per unit; None: :attr:`source_c2_pu`."""
    state_id: str | None = None
    """The network state of the OPF (``opf_meta.opf_state_id``, else the scenario's), the
    state of :attr:`FactorGraph.static` with task ``opf``."""


@dataclass(frozen=True, slots=True, eq=False)
class FactorGraph:
    """One scenario: its static arrays, the per-unit set-points and the labels of its task."""

    scenario_id: int
    static: FactorGraphStatic
    source_v_pu: float
    source_u2: float
    source_u2_angle_rad: float | None
    e_s_pu: ComplexArray
    """The scenario's ideal source voltages at :attr:`FactorGraphStatic.source_nodes`."""
    p0_pu: FloatArray
    """Per device: the power it draws at its set-point (a load's ``P0``, a ZIP load's at its rated
    voltage; a generator's, PV system's or storage unit's negative; the source's 0), as
    ``ScenarioData.s_drawn``."""
    q0_pu: FloatArray
    v_pf_pu: FloatArray | None
    """``(N, 2)``: the power flow's node voltages (re, im); None without a power-flow label (a
    class-C scenario of task ``opf``)."""
    opf: OPFTargets | None = None

    def opf_device_power(self) -> tuple[FloatArray, FloatArray]:
        """``(p, q)`` drawn per device at the OPF label: the set-points with the controls at their
        dispatch (storage at its stored active power, loads and the network's own units as
        stored)."""
        if self.opf is None:
            raise ValueError(f"scenario {self.scenario_id} has no OPF targets (task 'pf')")
        p, q = self.p0_pu.copy(), self.q0_pu.copy()
        p[self.opf.unit_device] = -self.opf.p_pu
        q[self.opf.unit_device] = -self.opf.q_pu
        return p, q


# ---------------------------------------------------------------------- per unit and back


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


def denormalize_opf_dispatch(graph: FactorGraph, p_pu: FloatArray, q_pu: FloatArray) -> OPFDispatch:
    """The :class:`~gridfm_datakit_distr.evaluation.OPFDispatch` (W, var) of a per-unit dispatch
    of the OPF's controls (:attr:`OPFTargets.unit_device` order): the ``predicted`` of
    :func:`~gridfm_datakit_distr.evaluation.evaluate_opf_scenario` against
    ``OPFScenarioSpec.from_dataset``."""
    if graph.opf is None:
        raise ValueError(f"scenario {graph.scenario_id} has no OPF targets (task 'pf')")
    p, q = np.asarray(p_pu, dtype=np.float64), np.asarray(q_pu, dtype=np.float64)
    n = graph.opf.unit_device.size
    if p.shape != (n,) or q.shape != (n,):
        raise ValueError(f"expected {n} controls, got shapes {p.shape}, {q.shape}")
    s_base = graph.static.s_base_va
    kind = graph.static.devices.kind[graph.opf.unit_device]
    of = {k: kind == DEVICE_KINDS.index(k) for k in OPF_KINDS}
    return OPFDispatch(
        pv_p_w=p[of["pv"]] * s_base,
        pv_q_var=q[of["pv"]] * s_base,
        dg_p_w=p[of["dg"]] * s_base,
        dg_q_var=q[of["dg"]] * s_base,
        wind_p_w=p[of["wind"]] * s_base,
        wind_q_var=q[of["wind"]] * s_base,
        bess_p_w=p[of["bess"]] * s_base,
        bess_q_var=q[of["bess"]] * s_base,
    )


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


@dataclass(frozen=True, slots=True, eq=False)
class KCLResidual:
    """The current balance at every node, per unit of the node's current base."""

    r_pu: ComplexArray
    gross_pu: FloatArray
    """The currents the balance sums, in magnitude: ``|y_state| |v| + |y_s| (|v_s| + |e_s|)``
    plus each branch's ``|i|``: the scale a residual is relative to (a stiff element makes large
    currents cancel)."""

    @property
    def max_abs_pu(self) -> float:
        return float(np.max(np.abs(self.r_pu), initial=0.0))

    def backward(self, floor: float = 1e-9) -> float:
        """``max |r_i| / gross_i`` over the nodes whose gross current reaches ``floor`` times the
        largest (below that a relative error is round-off). Non-finite currents or residuals
        raise ``ValueError`` even at nodes below the cutoff."""
        if not np.isfinite(self.r_pu).all() or not np.isfinite(self.gross_pu).all():
            raise ValueError("KCL residuals and gross currents must be finite")
        if not 0 <= floor <= 1:
            raise ValueError("the relative current floor must be in [0, 1]")
        peak = float(np.max(self.gross_pu, initial=0.0))
        if peak == 0:
            return 0.0
        keep = (self.gross_pu > 0) & (self.gross_pu >= floor * peak)
        return float(np.max(np.abs(self.r_pu[keep]) / self.gross_pu[keep]))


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
    dv = v[p] - np.where(grounded, 0.0, v[np.maximum(q, 0)])
    share = s0[b] / dev.n_branches[b]
    s = zip_power(share, np.abs(dv) / dev.v_rated_pu[b], dev.zip_weights[b])
    idle = s == 0
    i = np.where(idle, 0.0, np.conj(s / np.where(idle, 1.0, dv)))
    np.add.at(r, p, i)
    np.subtract.at(r, q[~grounded], i[~grounded])
    np.add.at(gross, p, np.abs(i))
    np.add.at(gross, q[~grounded], np.abs(i[~grounded]))
    return KCLResidual(r_pu=r, gross_pu=gross)


# ------------------------------------------------------------------- features for learning


def node_features(graph: FactorGraph) -> dict[str, FloatArray]:
    """Feature matrices per node type: ``conductor`` (:data:`CONDUCTOR_FEATURES`),
    ``pd_element`` (:data:`PD_ELEMENT_FEATURES`), ``device`` (:data:`DEVICE_FEATURES`)."""
    st = graph.static
    c, pd, dev = st.conductors, st.pd_elements, st.devices
    n = st.n_nodes
    e_s = np.zeros(n, dtype=np.complex128)
    e_s[st.source_nodes] = graph.e_s_pu
    y_s = np.zeros(n, dtype=np.complex128)
    y_s[st.source_nodes] = np.diag(st.y_s_pu)
    conductor = np.column_stack([
        _one_hot(c.conductor, len(CONDUCTOR_CLASSES)), c.kv_base_ln, c.nominal_ratio,
        c.is_source, c.is_grounded, c.ground_by_convention, c.vmin_pu, c.vmax_pu,
        e_s.real, e_s.imag, y_s.real, y_s.imag,
    ])  # fmt: skip
    pd_x = np.column_stack([
        _one_hot(pd.element_class, len(PD_ELEMENT_CLASSES)), pd.n_terminals, pd.n_conductors,
        pd.is_tap_dependent, pd.has_rating_a, pd.rating_a_pu, pd.has_rating_va, pd.rating_va_pu,
    ])  # fmt: skip
    device = np.column_stack([
        _one_hot(dev.kind, len(DEVICE_KINDS)), _one_hot(dev.connection, len(CONNECTIONS)),
        dev.n_branches, graph.p0_pu, graph.q0_pu, dev.zip_weights, dev.v_rated_pu,
    ])  # fmt: skip
    return {
        "conductor": conductor.astype(np.float64),
        "pd_element": pd_x.astype(np.float64).reshape(-1, len(PD_ELEMENT_FEATURES)),
        "device": device.astype(np.float64),
    }


def edges(graph: FactorGraph) -> dict[EdgeType, tuple[IntArray, FloatArray]]:
    """``(edge_index (2, E), attributes (E, F))`` per edge type (:data:`EDGE_FEATURES`); every
    index is a node of its type (no ground)."""
    st = graph.static
    pd, dev = st.pd_elements, st.devices
    on = pd.position_node != GROUND
    diag = pd.yprim_row == pd.yprim_col
    y_self = np.zeros(pd.position_node.size, dtype=np.complex128)
    y_self[pd.yprim_row[diag]] = pd.yprim_pu[diag]
    y = st.y_state_pu.tocoo()
    grounded = dev.branch_q == GROUND
    src = st.source_nodes
    s_row, s_col = np.nonzero(st.y_s_pu)
    y_s = st.y_s_pu[s_row, s_col]
    bp, bq = st.bounded_pairs[:, 0], st.bounded_pairs[:, 1]
    to_ground = bq == GROUND
    return {
        PD_TERMINAL: (
            np.stack([pd.position_node[on], pd.position_element[on]]).astype(np.int64),
            np.column_stack(
                [pd.position_terminal, pd.position_conductor, y_self.real, y_self.imag]
            ).astype(np.float64)[on],
        ),
        DEVICE_TERMINAL: (
            np.stack([dev.terminal_node, dev.terminal_device]).astype(np.int64),
            np.column_stack([dev.terminal_position, dev.terminal_is_reference]).astype(np.float64),
        ),
        BRANCH_P: (
            np.stack([dev.branch_p, dev.branch_device]).astype(np.int64),
            np.zeros((dev.branch_p.size, 0), dtype=np.float64),
        ),
        BRANCH_Q: (
            np.stack([np.where(grounded, dev.branch_p, dev.branch_q), dev.branch_device]),
            grounded.astype(np.float64).reshape(-1, 1),
        ),
        Y_STATE: (
            np.stack([y.row, y.col]).astype(np.int64),
            np.column_stack([y.data.real, y.data.imag]).astype(np.float64),
        ),
        Y_SOURCE: (
            np.stack([src[s_row], src[s_col]]).astype(np.int64),
            np.column_stack([y_s.real, y_s.imag]).astype(np.float64),
        ),
        BOUNDED_PAIR: (
            np.stack([bp, np.where(to_ground, bp, bq)]).astype(np.int64),
            np.column_stack([to_ground, st.pair_vmin_pu, st.pair_vmax_pu]).astype(np.float64),
        ),
    }


def _one_hot(index: IntArray, n: int) -> FloatArray:
    return np.eye(n, dtype=np.float64)[index].reshape(-1, n)


# ---------------------------------------------------------------- building the static arrays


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


class _Rows:
    """A scenario table's columns as NumPy arrays, rows grouped by scenario (stored order
    kept): one sort per batch, no object per row."""

    def __init__(self, table: pa.Table) -> None:
        sids = table.column("scenario_id").to_numpy()
        order = np.argsort(sids, kind="stable")
        self.columns = {
            name: table.column(name).to_numpy()[order]
            for name in table.column_names
            if name != "scenario_id"
        }
        found, starts = np.unique(sids[order], return_index=True)
        stops = np.append(starts, sids.size)[1:]  # no rows: no stop
        self.spans = {
            int(s): slice(int(a), int(b))
            for s, a, b in zip(found.tolist(), starts.tolist(), stops.tolist(), strict=True)
        }

    def of(self, sid: int, column: str) -> NDArray[np.generic]:
        return self.columns[column][self.spans.get(sid, slice(0, 0))]


# ------------------------------------------------------------------------------ the dataset


class FactorGraphDataset:
    """The scenarios of a dataset as :class:`FactorGraph`, those with a label of ``task``
    (``pf``: a converged power flow; ``opf``: a verified OPF label,
    :func:`~gridfm_datakit_distr.opf.support.is_opf_label`, with the PF label too where there is
    one: a class-C scenario has none, :attr:`FactorGraph.v_pf_pu` None, and its graph is at the
    state of its OPF, :attr:`OPFTargets.state_id`).

    Selection: ``scenario_ids`` (``ValueError`` with ``split`` or ``splits``); else the rows of
    ``splits`` (a :data:`~gridfm_datakit_distr.evaluation.splits.SPLIT_SCHEMA` table or the path of
    one, :func:`~gridfm_datakit_distr.evaluation.write_splits`), those of ``split`` if given; else,
    with ``split`` alone, that split of ``make_splits(root, task=task)`` (``in_distribution``);
    else every labelled scenario. ``ValueError`` if a selected scenario has no label of ``task``,
    or ``splits`` has a row that names no scenario of the dataset or a scenario in two splits
    (:func:`~gridfm_datakit_distr.evaluation.splits.select_scenarios`). With
    ``require_controls_hold`` (``opf`` only), the selected scenarios whose
    ``opf_meta.controls_hold`` is False are left out: those without controls (None) and those
    whose controls hold stay. Scenarios are held in ``scenario_id`` order, which groups them by
    network, variant and chunk.

    ``s_base_va`` overrides the power base of every network. The arrays of the
    ``cache_size`` most recent ``(variant_id, state_id)`` are kept."""

    def __init__(
        self,
        root: Path,
        *,
        task: Task = "pf",
        split: str | None = None,
        splits: pa.Table | Path | None = None,
        scenario_ids: Sequence[int] | None = None,
        s_base_va: float | None = None,
        cache_size: int = DEFAULT_CACHE_SIZE,
        require_controls_hold: bool = False,
    ) -> None:
        if task not in ("pf", "opf"):
            raise ValueError(f"task must be 'pf' or 'opf', not {task!r}")
        if require_controls_hold and task != "opf":
            raise ValueError("require_controls_hold applies to task 'opf' alone")
        if s_base_va is not None and not s_base_va > 0:
            raise ValueError(f"s_base_va must be positive, got {s_base_va}")
        self.root, self.task = root, task
        self.reader = reader = DatasetReader(root)
        settings = PosSeqSettings.from_manifest(reader.manifest.config)
        self.vmin_pu, self.vmax_pu = settings.vmin_pu, settings.vmax_pu
        """``networks.voltage_limits``, per unit of each bus's nominal voltage."""
        limits = reader.manifest.config.get("networks", {}).get("voltage_limits", {})
        self.v_nev_max_v = resolve_v_nev_max_v(limits.get("v_nev_max_v"))
        """``networks.voltage_limits.v_nev_max_v`` (V), None without a cap."""
        self.objective_settings = ObjectiveSettings.from_config(reader.manifest.config)
        """The terms of the OPF's objective beyond the stored costs."""
        self._s_base = s_base_va if s_base_va is not None else settings.s_base_va
        catalog = pq.read_table(root / "catalog" / "networks.parquet",
                                columns=["network_id", "s_base_va"]).to_pydict()  # fmt: skip
        self._catalog_s_base = dict(zip(catalog["network_id"], catalog["s_base_va"], strict=True))
        # scenario_id -> row of reader.meta, by binary search: load() takes its rows alone
        sids = np.asarray(reader.meta.column("scenario_id").to_numpy(), dtype=np.int64)
        self._meta_order = np.argsort(sids, kind="stable")
        self._meta_sids = sids[self._meta_order]
        self.scenario_ids: IntArray = self._select(split, splits, scenario_ids)
        if require_controls_hold:  # after the label check: a left-out scenario is labelled
            # through the reader: a dataset before schema 2.3.0 has no controls_hold column,
            # read as nulls (no controls, nothing to hold: none is left out)
            ids = [int(s) for s in reader.meta.column("scenario_id").to_numpy()]
            hold = reader.rows("opf/opf_meta", ids, ["scenario_id", "controls_hold"])
            moved = hold.filter(pc.equal(hold["controls_hold"], pa.scalar(False)))
            self.scenario_ids = np.setdiff1d(
                self.scenario_ids, np.asarray(moved["scenario_id"].to_numpy(), dtype=np.int64)
            )
        self._variants: BoundedCache[str, _VariantArrays] = BoundedCache(cache_size)
        self._states: BoundedCache[tuple[str, str], FactorGraphStatic] = BoundedCache(cache_size)

    def _labelled(self) -> IntArray:
        meta = self.reader.meta
        if self.task == "pf":
            done = meta.filter(pc.equal(meta["pf_status"], pa.scalar(PF_LABEL_STATUS)))
            return np.asarray(done.column("scenario_id").to_numpy(), dtype=np.int64)
        try:
            opf = read_table(self.root / "opf" / "opf_meta",
                             columns=["scenario_id", "opf_status", "verified"])  # fmt: skip
        except FileNotFoundError:
            raise ValueError(f"{self.root}: no OPF labels (no opf/opf_meta)") from None
        done = opf.filter(opf_label_mask(opf))
        return np.asarray(done.column("scenario_id").to_numpy(), dtype=np.int64)

    def _select(
        self, split: str | None, splits: pa.Table | Path | None, ids: Sequence[int] | None
    ) -> IntArray:
        if ids is not None and (split is not None or splits is not None):
            raise ValueError("give scenario_ids, or split and/or splits, not both")
        labelled = self._labelled()
        if split is not None and split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
        if ids is not None:
            chosen = np.asarray(list(ids), dtype=np.int64)
        elif splits is None and split is None:
            chosen = labelled
        else:
            chosen = select_scenarios(self.reader, self.task, splits, split)
        missing = np.setdiff1d(chosen, labelled)
        if missing.size:
            raise ValueError(f"{self.root}: scenarios without a {self.task} label: "
                             f"{missing[:5].tolist()} (make_splits(..., task={self.task!r}) "
                             "selects the labelled ones)")  # fmt: skip
        return np.unique(chosen)

    def __len__(self) -> int:
        return int(self.scenario_ids.size)

    def __getitem__(self, i: int) -> FactorGraph:
        """The ``i``-th scenario (one read of its parts; :meth:`batches` reads many at once)."""
        return self.load([int(self.scenario_ids[i])])[0]

    def __iter__(self) -> Iterator[FactorGraph]:
        for batch in self.batches():
            yield from batch

    def batches(self, batch_size: int = 64) -> Iterator[list[FactorGraph]]:
        """The scenarios, ``batch_size`` at a time, in order (:meth:`load`)."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        for a in range(0, len(self), batch_size):
            yield self.load(self.scenario_ids[a : a + batch_size].tolist())

    # ------------------------------------------------------------------ static arrays

    def s_base_va(self, network_id: str) -> float:
        """The power base of a network (VA): the override, else the configured, else the
        catalog's."""
        return float(self._s_base if self._s_base is not None else self._catalog_s_base[network_id])

    def static(self, variant_id: str, state_id: str) -> FactorGraphStatic:
        """The arrays of a ``(variant_id, state_id)``, built once while cached; the conductors and
        devices are the variant's, shared by its states."""
        return self._states.get_or_set(
            (variant_id, state_id), lambda: self._build(variant_id, state_id)
        )

    def _variant_arrays(self, variant_id: str) -> _VariantArrays:
        """The variant's conductors and devices (state-independent parts). The conductors'
        ``v_limit_mask``, ``vmin_pu`` and ``vmax_pu`` are state-dependent (a switched grounded
        capacitor can toggle a zone's ground reference across states) and are computed per
        state in :meth:`_build`."""
        variant = self.reader.variant(variant_id)
        convention = pq.read_table(
            self.root / NODES / f"part-{variant.part_key}.parquet",
            columns=["node_idx", "ground_by_convention"],
        ).sort_by("node_idx")
        if convention.num_rows != variant.model.n_nodes:
            raise ValueError(f"{variant_id}: {convention.num_rows} rows in {NODES}, "
                             f"{variant.model.n_nodes} nodes")  # fmt: skip
        gbc = np.asarray(convention.column("ground_by_convention").to_numpy(), dtype=bool)
        row = pq.read_table(self.root / VARIANTS / f"part-{variant.part_key}.parquet",
                            columns=["variant_id", "perturbation"]).to_pydict()  # fmt: skip
        perturbation = dict(zip(row["variant_id"], row["perturbation"], strict=True))[variant_id]
        n_nodes = variant.model.n_nodes
        return _VariantArrays(
            variant=variant,
            conductors=_conductors(
                variant.model, gbc, np.zeros(n_nodes, dtype=bool), self.vmin_pu, self.vmax_pu
            ),
            devices=_devices(variant, placed_units(perturbation)),
        )

    def _state_conductors(self, arrays: _VariantArrays, model: ElectricalModel) -> Conductors:
        """The conductors of ``arrays`` with the voltage limits of ``model``'s state: the
        bounded pairs at this state's Yprims tell which nodes are bounded to their neutral or
        to ground (:attr:`Conductors.v_limit_mask`)."""
        base = arrays.conductors
        pairs = voltage_bound_pairs(model)
        conductor = np.array([n.conductor for n in model.nodes])
        q = pairs[:, 1]
        to_reference = pairs[(q == GROUND) | (conductor[np.maximum(q, 0)] == "n"), 0]
        bounded = np.zeros(model.n_nodes, dtype=bool)
        bounded[to_reference] = True
        ratio = base.nominal_ratio
        return replace(
            base,
            v_limit_mask=bounded,
            vmin_pu=np.where(bounded, self.vmin_pu * ratio, 0.0),
            vmax_pu=np.where(bounded, self.vmax_pu * ratio, 0.0),
        )

    def _build(self, variant_id: str, state_id: str) -> FactorGraphStatic:
        arrays = self._variants.get_or_set(variant_id, lambda: self._variant_arrays(variant_id))
        variant = arrays.variant
        network_id, _ = split_variant_id(variant_id)
        s_base = self.s_base_va(network_id)
        model = self.reader.model_at(variant_id, state_id)
        base = variant.base_v
        pd = _pd_elements(model, base, s_base)
        pairs, lo, hi = vpn_bounds(model, self.vmin_pu, self.vmax_pu, self.v_nev_max_v)
        conductors = self._state_conductors(arrays, model)
        # Strip the source nodes tied to ideal ground (:func:`live_source` in opf.support):
        # the OPF and the evaluation see the source without them.
        grounds = ideal_grounds(model)
        live = ~np.isin(variant.source_nodes, grounds)
        src_nodes = np.asarray(variant.source_nodes[live], dtype=np.int64)
        b_s = base[src_nodes]
        y_s = variant.y_s[np.ix_(live, live)]
        e_v = variant.e_v[live]
        return FactorGraphStatic(
            network_id=network_id,
            variant_id=variant_id,
            state_id=state_id,
            s_base_va=s_base,
            base_v=base,
            conductors=conductors,
            pd_elements=pd,
            devices=arrays.devices,
            source_nodes=src_nodes,
            y_s_pu=y_s * np.outer(b_s, b_s) / s_base,
            e_pu=e_v / b_s,
            y_state_pu=y_state_pu(pd, model.n_nodes),
            bounded_pairs=pairs,
            pair_vmin_pu=lo / base[pairs[:, 0]],
            pair_vmax_pu=hi / base[pairs[:, 0]],
        )

    # ------------------------------------------------------------------- scenarios

    def load(self, ids: Sequence[int]) -> list[FactorGraph]:
        """The scenarios ``ids``, in that order: each table read once for all of them
        (``DatasetReader.rows``), its rows grouped by scenario with NumPy."""
        ids = [int(i) for i in ids]
        if not ids:
            return []
        reader, opf = self.reader, self.task == "opf"
        want = np.asarray(ids, dtype=np.int64)
        at = np.searchsorted(self._meta_sids, want)
        hit = at < self._meta_sids.size
        hit[hit] = self._meta_sids[at[hit]] == want[hit]
        unknown = want[~hit]
        if unknown.size:
            raise ValueError(f"{self.root}: not scenarios of the dataset: {unknown[:5].tolist()}")
        m = reader.meta.select(list(META_COLUMNS)).take(self._meta_order[at]).to_pydict()
        not_converged = [(sid, s) for sid, s in zip(ids, m["pf_status"], strict=True)
                         if s != PF_LABEL_STATUS]  # fmt: skip
        if not_converged and not opf:
            raise ValueError(f"{self.root}: scenarios without a power-flow label (scenario_id, "
                             f"pf_status): {not_converged[:5]}")  # fmt: skip
        unit = ["scenario_id", "element_idx", "p_w", "q_var"]
        loads = _Rows(reader.rows("scenarios/loads", ids, unit))
        der = _Rows(reader.rows("scenarios/der", ids, [*unit, "p_avail_w", "s_rated_va"]))
        nodes = rows_by_key(reader.rows("scenarios/node_results", ids, NODE_COLUMNS), "scenario_id")
        if opf:
            columns = ["scenario_id", "opf_status", "verified", "controls_hold", "objective",
                       "source_p_w", "source_c1", "source_c2", "source_c1_export",
                       "source_c2_export", "opf_state_id"]  # fmt: skip
            opf_meta = reader.rows("opf/opf_meta", ids, columns).to_pydict()
            opf_row = {sid: n for n, sid in enumerate(opf_meta["scenario_id"])}
            opf_der = _Rows(reader.rows("opf/opf_der", ids))
            opf_nodes = rows_by_key(
                reader.rows("opf/opf_node_results", ids, NODE_COLUMNS), "scenario_id"
            )
        out = []
        for n, sid in enumerate(ids):
            state = m["state_id"][n]
            if opf and sid in opf_row:  # the state of the OPF (a class-C scenario's apart)
                state = opf_meta["opf_state_id"][opf_row[sid]] or state
            if state is None or m["source_v_pu"][n] is None:
                raise ValueError(f"scenario {sid} has no network state or source voltage")
            st = self.static(m["variant_id"][n], state)
            dev, s_base = st.devices, st.s_base_va
            p0, q0 = np.zeros(dev.kind.size), np.zeros(dev.kind.size)
            for rows, sign in ((loads, 1.0), (der, -1.0)):
                at = _devices_of(dev, rows.of(sid, "element_idx"), sid)
                p0[at] = sign * rows.of(sid, "p_w").astype(np.float64) / s_base
                q0[at] = sign * rows.of(sid, "q_var").astype(np.float64) / s_base
            u2, angle = float(m["source_u2"][n] or 0.0), m["source_u2_angle_rad"][n]
            v_pu = float(m["source_v_pu"][n])
            targets, v_pf = None, None
            if m["pf_status"][n] == PF_LABEL_STATUS:
                v_pf = _pairs(_voltages(nodes, sid, st, "scenarios/node_results") / st.base_v)
            if opf:
                targets = self._opf_targets(sid, st, opf_meta, opf_row, opf_der, der, opf_nodes)
            out.append(
                FactorGraph(
                    scenario_id=sid,
                    static=st,
                    source_v_pu=v_pu,
                    source_u2=u2,
                    source_u2_angle_rad=angle,
                    e_s_pu=scenario_e(st.e_pu, v_pu, u2, angle),  # linear: e_pu = e_v / V_b
                    p0_pu=p0,
                    q0_pu=q0,
                    v_pf_pu=v_pf,
                    opf=targets,
                )
            )
        return out

    def _opf_targets(
        self,
        sid: int,
        st: FactorGraphStatic,
        meta: dict[str, list[Any]],
        row: dict[int, int],
        opf_der: _Rows,
        der: _Rows,
        nodes: dict[int, pa.Table],
    ) -> OPFTargets:
        n = row.get(sid)
        status = None if n is None else meta["opf_status"][n]
        if n is None or not is_opf_label(str(status), meta["verified"][n]):
            verified = None if n is None else meta["verified"][n]
            raise ValueError(f"scenario {sid} has no OPF label ({status}, verified {verified})")
        s_base, dev = st.s_base_va, st.devices
        unit = _devices_of(dev, opf_der.of(sid, "element_idx"), sid)
        bad = [dev.names[d] for d in unit if DEVICE_KINDS[dev.kind[d]] not in OPF_KINDS]
        if bad:
            raise ValueError(f"scenario {sid}: OPF controls that are not PV, wind, storage or "
                             f"DG: {bad}")  # fmt: skip
        p_avail, s_rated = np.zeros(dev.kind.size), np.zeros(dev.kind.size)
        at = _devices_of(dev, der.of(sid, "element_idx"), sid)
        p_avail[at] = der.of(sid, "p_avail_w").astype(np.float64)
        s_rated[at] = der.of(sid, "s_rated_va").astype(np.float64)
        # A DG's capability circle at the scenario's availability (inverter_kva_per_kw times
        # its available capacity), not its rating at availability 1: the circle the OPF
        # bounded |p + jq| by, as OPFScenarioSpec.from_dataset computes it.
        dg_kind = DEVICE_KINDS.index("dg")
        dg_mask = dev.kind == dg_kind
        if dg_mask.any():
            kva_per_kw = (self.reader.manifest.config.get("dg") or {}).get("inverter_kva_per_kw")
            if kva_per_kw is not None:
                s_rated[dg_mask] = float(kva_per_kw) * p_avail[dg_mask]

        def column(name: str) -> FloatArray:
            return np.asarray(opf_der.of(sid, name), dtype=np.float64)

        objective, p_source = meta["objective"][n], meta["source_p_w"][n]
        if objective is None or p_source is None:
            raise ValueError(f"scenario {sid}: an OPF label without objective or source power")
        settings = self.objective_settings
        c1, c2 = float(meta["source_c1"][n]), float(meta["source_c2"][n])
        c1e, c2e = meta["source_c1_export"][n], meta["source_c2_export"][n]
        return OPFTargets(
            status=str(status),
            objective=float(objective),
            source_p_pu=float(p_source) / s_base,
            source_c1_pu=c1 * s_base,
            source_c2_pu=c2 * s_base**2,
            unit_device=unit,
            p_avail_pu=p_avail[unit] / s_base,
            s_rated_pu=s_rated[unit] / s_base,
            q_max_pu=column("q_max_var") / s_base,
            c1_pu=column("c1") * s_base,
            c2_pu=column("c2") * s_base**2,
            p_pu=column("p_w") / s_base,
            q_pu=column("q_var") / s_base,
            v_pu=_pairs(_voltages(nodes, sid, st, "opf/opf_node_results") / st.base_v),
            controls_hold=meta["controls_hold"][n],
            cq_pu=tiebreak(settings.q_tiebreak_pu, s_rated[unit]) * s_base**2,
            zip_objective=settings.zip_objective,
            source_power_at=settings.source_power_at,
            # null before schema 2.3.0: one quadratic for import and export
            source_c1_export_pu=(c1 if c1e is None else float(c1e)) * s_base,
            source_c2_export_pu=(c2 if c2e is None else float(c2e)) * s_base**2,
            state_id=st.state_id,
        )

    # --------------------------------------------------------------- evaluation

    def scenario(self, graph: FactorGraph) -> ScenarioData:
        """The reader's :class:`~gridfm_datakit_distr.io.reader.ScenarioData` of ``graph``, at
        the network state of its OPF with task ``opf``."""
        opf_state = self.task == "opf"
        return next(iter(self.reader.scenarios([graph.scenario_id], opf_state=opf_state)))

    def evaluate_pf(self, graph: FactorGraph, v_pu: FloatArray) -> PFScenarioEvaluation:
        """:func:`~gridfm_datakit_distr.evaluation.evaluate_pf_scenario` of predicted per-unit
        voltages ``(N, 2)``, at the dataset's voltage limits and transformer thermal mode and the
        scenario's network state."""
        sc = next(iter(self.reader.scenarios([graph.scenario_id])))
        v = denormalize_v(graph, v_pu)
        model = self.reader.state_model(sc)
        mode = thermal_mode_of(self.reader.manifest.config)
        return evaluate_pf_scenario(sc, v, self.vmin_pu, self.vmax_pu, model_at_state=model,
                                    trafo_thermal_mode=mode)  # fmt: skip

    def evaluate_opf(
        self, graph: FactorGraph, p_pu: FloatArray, q_pu: FloatArray
    ) -> OPFScenarioEvaluation:
        """:func:`~gridfm_datakit_distr.evaluation.evaluate_opf_scenario` of a predicted per-unit
        dispatch (:attr:`OPFTargets.unit_device` order) against the scenario's
        ``OPFScenarioSpec.from_dataset``."""
        sid = graph.scenario_id
        spec = OPFScenarioSpec.from_dataset(self.reader, [sid])[sid]
        sc = self.scenario(graph)
        predicted = denormalize_opf_dispatch(graph, p_pu, q_pu)
        model = self.reader.state_model(sc)
        return evaluate_opf_scenario(sc, spec, predicted, model_at_state=model)


def _devices_of(dev: Devices, element_idx: NDArray[np.generic], sid: int) -> IntArray:
    """The devices of stored ``element_idx`` (``ValueError`` for an element that is none)."""
    idx = np.asarray(element_idx, dtype=np.int64)
    inside = (idx >= 0) & (idx < dev.device_of_element.size)
    at = np.where(inside, dev.device_of_element[np.where(inside, idx, 0)], -1)
    if (at < 0).any():
        raise ValueError(f"scenario {sid}: elements {idx[at < 0][:5].tolist()} are no device")
    return np.asarray(at, dtype=np.int64)


def _voltages(
    nodes: dict[int, pa.Table], sid: int, st: FactorGraphStatic, table: str
) -> ComplexArray:
    """A scenario's stored node voltages (V) in node order, from its rows of ``table`` grouped by
    scenario: one row per node (:func:`~gridfm_datakit_distr.io.reader.voltage_block`, which
    names ``table`` and the scenario on a missing, extra, duplicate, null, negative or
    out-of-range row)."""
    return voltage_block(nodes.get(sid), st.n_nodes, f"{table}: scenario {sid}")
