"""The schema of the factor-graph view: its node and edge types, their features, and the arrays.

The constants (:data:`CONDUCTOR_CLASSES`, :data:`PD_ELEMENT_CLASSES`, :data:`DEVICE_KINDS`,
:data:`CONNECTIONS`, :data:`OPF_KINDS`, ...) name the classes of the three node kinds
(``conductor``, ``pd_element``, ``device``) and of the edge types between them
(:data:`EDGE_FEATURES`); the frozen dataclasses (:class:`Conductors`, :class:`PDElements`,
:class:`Devices`, :class:`FactorGraphStatic`, :class:`OPFTargets`, :class:`FactorGraph`,
:class:`KCLResidual`) hold the per-unit arrays of one variant, network state and scenario.

Pure data and NumPy type aliases: no physics, no I/O, no engine, no CasADi.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypeVar

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import scipy.sparse as sp

    from gridfm_datakit_distr.model.source import SourcePowerAt
    from gridfm_datakit_distr.opf.support import ZIPObjective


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
TEMPORAL_META_COLUMNS = ("trajectory_id", "step_idx", "elapsed_s", "duration_s")
"""Optional temporal columns of ``scenarios/scenario_meta`` (schema 2.5.0+; None for snapshots
and earlier schemas)."""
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
    trajectory_id: int | None = None
    """QSTS trajectory index (local to the variant); None for a snapshot scenario."""
    step_idx: int | None = None
    """Zero-based output step within the trajectory; None for a snapshot scenario."""
    elapsed_s: int | None = None
    """Seconds since the end of warm-up; None for a snapshot scenario."""
    duration_s: int | None = None
    """Duration of this output interval (s); None for a snapshot scenario."""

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
