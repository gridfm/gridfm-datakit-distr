"""Measurement records: what each meter reads, where, and what an estimator may know.

Immutable records of the measurement information boundary. SI units throughout (V, A, W, var,
S); node voltages are complex, in V; a position or endpoint tied to ground is :data:`GROUND` and
sits at 0 V. What a channel reads, by family of :data:`ChannelKind`:

- voltage (``v_mag``, ``v_re``, ``v_im``): ``V[node_p] - V[node_q]``; ground only as ``node_q``;
- current (``i_mag``, ``i_re``, ``i_im``): the current flowing *into* PD element ``element_idx``
  at local position ``terminal * n_conductors + conductor_pos`` (the Yprim convention of
  :class:`~gridfm_datakit_distr.model.electrical.Element`);
- terminal power (``p_terminal``, ``q_terminal``): the power flowing into the element at one
  terminal, summed over all its conductors, neutral included;
- nodal power (``p_service``, ``q_service``, ``p_pseudo``, ``q_pseudo``): the power drawn from
  the network at ``node_p`` through the pair ``(node_p, node_q)``: import positive, export
  negative.

A channel's reading is its quantity times ``sign``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Literal, TypeVar, get_args

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from gridfm_datakit_distr.model.classes import UNIT_CLASSES
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel
from gridfm_datakit_distr.model.pairs import unit_branches

ChannelKind = Literal[
    "v_mag",
    "v_re",
    "v_im",
    "i_mag",
    "i_re",
    "i_im",
    "p_terminal",
    "q_terminal",
    "p_service",
    "q_service",
    "p_pseudo",
    "q_pseudo",
]
SensorKind = Literal["head_scada", "service_meter", "pmu", "line_sensor", "pseudo"]
ChannelUnit = Literal["V", "A", "W", "var"]

CHANNEL_UNITS: dict[str, ChannelUnit] = {
    "v_mag": "V",
    "v_re": "V",
    "v_im": "V",
    "i_mag": "A",
    "i_re": "A",
    "i_im": "A",
    "p_terminal": "W",
    "q_terminal": "var",
    "p_service": "W",
    "q_service": "var",
    "p_pseudo": "W",
    "q_pseudo": "var",
}
"""The unit each channel kind reads in."""
VOLTAGE_KINDS = frozenset({"v_mag", "v_re", "v_im"})
CURRENT_KINDS = frozenset({"i_mag", "i_re", "i_im"})
TERMINAL_POWER_KINDS = frozenset({"p_terminal", "q_terminal"})
NODAL_POWER_KINDS = frozenset({"p_service", "q_service", "p_pseudo", "q_pseudo"})
SENSOR_KINDS = frozenset(get_args(SensorKind))

_NODE_FIELDS = ("node_p", "node_q")
_ELEMENT_FIELDS = ("element_idx", "terminal", "conductor_pos")


def _location_fields(kind: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The location fields a channel of ``kind`` needs, and those it must leave unset."""
    if kind in VOLTAGE_KINDS or kind in NODAL_POWER_KINDS:
        return _NODE_FIELDS, _ELEMENT_FIELDS
    if kind in CURRENT_KINDS:
        return _ELEMENT_FIELDS, _NODE_FIELDS
    return ("element_idx", "terminal"), (*_NODE_FIELDS, "conductor_pos")


def _require_text(owner: str, **values: str) -> None:
    for name, value in values.items():
        if not value:
            raise ValueError(f"{owner}: {name} must be a non-empty string")


def _require_index(owner: str, name: str, value: int | None, low: int = 0) -> None:
    if value is not None and value < low:
        raise ValueError(f"{owner}: {name} must be >= {low}, got {value}")


def _require_unique(what: str, ids: Iterable[str]) -> None:
    seen: set[str] = set()
    for item in ids:
        if not item:
            raise ValueError(f"empty {what} id")
        if item in seen:
            raise ValueError(f"repeated {what} id {item!r}")
        seen.add(item)


def _second_endpoint(owner: str, node_p: int | None, node_q: int | None) -> None:
    """``node_p`` a node (never ground), ``node_q`` a node or :data:`GROUND`, distinct."""
    if node_p is not None and node_p < 0:
        raise ValueError(
            f"{owner}: node_p must be a node index (ground only as node_q), got {node_p}"
        )
    if node_q is not None and (node_q < GROUND or node_q == node_p):
        raise ValueError(
            f"{owner}: node_q must be ground or a node other than node_p, got {node_q}"
        )


@dataclass(frozen=True, slots=True)
class SampleKey:
    """Identity of one estimation sample: scenario ``s`` of variant ``variant_idx`` of a network,
    in study ``study_id``, measured with placement ``placement_id``, noise replicate
    ``replicate``."""

    network_id: str
    variant_idx: int
    s: int
    study_id: str
    placement_id: int
    replicate: int

    def __post_init__(self) -> None:
        _require_text("sample key", network_id=self.network_id, study_id=self.study_id)
        for name in ("variant_idx", "s", "placement_id", "replicate"):
            _require_index("sample key", name, getattr(self, name))


@dataclass(frozen=True, slots=True)
class ChannelSpec:
    """One scalar a sensor reads (see the module doc for what each kind reads)."""

    channel_id: str
    sensor_id: str
    kind: ChannelKind
    unit: ChannelUnit
    sign: float = 1.0
    """+1 or -1: the reading is the quantity times it (a meter wired the other way round)."""
    reference: str = "unsynchronized"
    """The angle reference of a phasor reading, e.g. ``source_phase_a``; ``unsynchronized``."""
    node_p: int | None = None
    node_q: int | None = None
    element_idx: int | None = None
    terminal: int | None = None
    conductor_pos: int | None = None
    is_prior: bool = False
    """A prior (pseudo-measurement) rather than a metered reading."""

    def __post_init__(self) -> None:
        owner = f"channel {self.channel_id!r}"
        _require_text(
            owner, channel_id=self.channel_id, sensor_id=self.sensor_id, reference=self.reference
        )
        if self.kind not in CHANNEL_UNITS:
            raise ValueError(f"{owner}: unknown kind {self.kind!r}")
        if self.unit != CHANNEL_UNITS[self.kind]:
            raise ValueError(
                f"{owner}: a {self.kind} channel reads "
                f"{CHANNEL_UNITS[self.kind]}, not {self.unit!r}"
            )
        if self.sign not in (1.0, -1.0):
            raise ValueError(f"{owner}: sign must be +1.0 or -1.0, got {self.sign}")
        _second_endpoint(owner, self.node_p, self.node_q)
        for name in _ELEMENT_FIELDS:
            _require_index(owner, name, getattr(self, name))
        required, unused = _location_fields(self.kind)
        missing = [name for name in required if getattr(self, name) is None]
        if missing:
            raise ValueError(f"{owner}: a {self.kind} channel needs {', '.join(missing)}")
        extra = [name for name in unused if getattr(self, name) is not None]
        if extra:
            raise ValueError(f"{owner}: a {self.kind} channel takes no {', '.join(extra)}")


@dataclass(frozen=True, slots=True)
class SensorSpec:
    """One physical (or pseudo) sensor: its location and the channels it reads."""

    sensor_id: str
    kind: SensorKind
    location_id: str
    channel_ids: tuple[str, ...]
    clock_reference: str = "unsynchronized"
    multiplicity: int = 1
    """Customers aggregated in the reading (a service point shared by several loads)."""
    element_indices: tuple[int, ...] = ()
    node_p: int | None = None
    node_q: int | None = None

    def __post_init__(self) -> None:
        owner = f"sensor {self.sensor_id!r}"
        _require_text(
            owner,
            sensor_id=self.sensor_id,
            location_id=self.location_id,
            clock_reference=self.clock_reference,
        )
        if self.kind not in SENSOR_KINDS:
            raise ValueError(f"{owner}: unknown kind {self.kind!r}")
        if not self.channel_ids:
            raise ValueError(f"{owner}: no channels")
        _require_unique("channel", self.channel_ids)
        if self.multiplicity < 1:
            raise ValueError(f"{owner}: multiplicity must be >= 1, got {self.multiplicity}")
        for idx in self.element_indices:
            _require_index(owner, "element index", idx)
        _second_endpoint(owner, self.node_p, self.node_q)


@dataclass(frozen=True, slots=True)
class ExclusionRecord:
    """A location left unmetered, and why (a reason code such as ``multiphase_device``)."""

    location_id: str
    reason: str
    element_names: tuple[str, ...] = ()
    bus: str = ""
    phase: str = ""

    def __post_init__(self) -> None:
        _require_text("exclusion", location_id=self.location_id, reason=self.reason)


@dataclass(frozen=True, slots=True)
class ServicePoint:
    """A single-phase service: every enabled unit drawing through the pair ``(node_p, node_q)``,
    read as one net meter of ``multiplicity`` customers (its loads)."""

    service_id: str
    bus: str
    phase: str
    node_p: int
    node_q: int
    load_element_indices: tuple[int, ...]
    all_element_indices: tuple[int, ...]
    multiplicity: int
    has_der: bool

    def __post_init__(self) -> None:
        owner = f"service {self.service_id!r}"
        _require_text(owner, service_id=self.service_id)
        _second_endpoint(owner, self.node_p, self.node_q)
        if not self.load_element_indices:
            raise ValueError(f"{owner}: a service point needs a load")
        if not set(self.load_element_indices) <= set(self.all_element_indices):
            raise ValueError(f"{owner}: its loads must be among all its elements")
        if self.multiplicity < 1:
            raise ValueError(f"{owner}: multiplicity must be >= 1, got {self.multiplicity}")


@dataclass(frozen=True, slots=True)
class FeederHead:
    """A metered terminal of a PD element: its phase nodes, each read against ``voltage_pairs``'
    second node (the bus's neutral, else ground)."""

    head_id: str
    element_idx: int
    element_name: str
    terminal: int
    source_bus: str
    phase_nodes: tuple[int, ...]
    voltage_pairs: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        owner = f"feeder head {self.head_id!r}"
        _require_text(owner, head_id=self.head_id, element_name=self.element_name)
        _require_index(owner, "element_idx", self.element_idx)
        _require_index(owner, "terminal", self.terminal)
        if not self.phase_nodes or len(self.voltage_pairs) != len(self.phase_nodes):
            raise ValueError(f"{owner}: one voltage pair per phase node, at least one")


@dataclass(frozen=True, slots=True)
class MeasurementLayout:
    """Every sensor and channel of one network variant (at a state, when ``state_id`` is set),
    with the locations left unmetered. Channel order is the order of the observation vectors."""

    network_id: str
    variant_id: str
    state_id: str | None
    reference: str
    sensors: tuple[SensorSpec, ...]
    channels: tuple[ChannelSpec, ...]
    exclusions: tuple[ExclusionRecord, ...] = ()

    def __post_init__(self) -> None:
        _require_text(
            "layout",
            network_id=self.network_id,
            variant_id=self.variant_id,
            reference=self.reference,
        )
        if self.state_id is not None and not self.state_id:
            raise ValueError("layout: state_id must be None or a non-empty string")
        _require_unique("sensor", (s.sensor_id for s in self.sensors))
        _require_unique("channel", self.channel_ids)
        by_id = {c.channel_id: c for c in self.channels}
        owned: set[str] = set()
        for sensor in self.sensors:
            for cid in sensor.channel_ids:
                channel = by_id.get(cid)
                if channel is None:
                    raise ValueError(f"sensor {sensor.sensor_id!r} lists unknown channel {cid!r}")
                if channel.sensor_id != sensor.sensor_id:
                    raise ValueError(
                        f"channel {cid!r} belongs to sensor {channel.sensor_id!r}, "
                        f"not {sensor.sensor_id!r}"
                    )
                owned.add(cid)
        orphans = [cid for cid in self.channel_ids if cid not in owned]
        if orphans:
            raise ValueError(f"channels no sensor lists: {orphans[:5]}")

    @property
    def channel_ids(self) -> tuple[str, ...]:
        return tuple(c.channel_id for c in self.channels)

    def validate_against_model(self, model: ElectricalModel) -> None:
        """``ValueError`` unless every index of the layout is valid in ``model`` (same network
        and variant) and every element a current or terminal power channel reads is an enabled
        PD element with a Yprim."""
        if (model.network_id, model.variant_id) != (self.network_id, self.variant_id):
            raise ValueError(f"layout of {self.variant_id!r} applied to {model.variant_id!r}")
        n, n_elements = model.n_nodes, len(model.elements)

        def check_nodes(owner: str, node_p: int | None, node_q: int | None) -> None:
            if (node_p is not None and node_p >= n) or (node_q is not None and node_q >= n):
                raise ValueError(f"{owner}: node index out of range for {n} nodes")

        for sensor in self.sensors:
            check_nodes(f"sensor {sensor.sensor_id!r}", sensor.node_p, sensor.node_q)
            if any(idx >= n_elements for idx in sensor.element_indices):
                raise ValueError(f"sensor {sensor.sensor_id!r}: element index out of range")
        for channel in self.channels:
            owner = f"channel {channel.channel_id!r}"
            check_nodes(owner, channel.node_p, channel.node_q)
            if channel.element_idx is None or channel.terminal is None:
                continue
            if channel.element_idx >= n_elements:
                raise ValueError(f"{owner}: element index {channel.element_idx} out of range")
            element = model.elements[channel.element_idx]
            if not (element.enabled and element.is_pd and element.yprim is not None):
                raise ValueError(
                    f"{owner}: {element.name} is not an enabled PD element with a Yprim"
                )
            if channel.terminal >= element.n_terminals:
                raise ValueError(f"{owner}: {element.name} has no terminal {channel.terminal}")
            if channel.conductor_pos is not None and channel.conductor_pos >= element.n_conductors:
                raise ValueError(
                    f"{owner}: {element.name} has no conductor position {channel.conductor_pos}"
                )

    def digest(self) -> str:
        """SHA-256 (hex) of the canonical JSON of the whole layout."""
        text = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _frozen(value: object, dtype: type[np.generic], name: str, n: int) -> NDArray[np.generic]:
    """A read-only one-dimensional copy of ``value`` of ``n`` entries."""
    array = np.array(value, dtype=dtype, copy=True)
    if array.shape != (n,):
        raise ValueError(f"observations: {name} must have shape ({n},), got {array.shape}")
    array.flags.writeable = False
    return array


@dataclass(frozen=True, slots=True, eq=False)
class ObservationSet:
    """One sample's readings, aligned with ``channel_ids`` (a layout's channel order).

    ``present`` marks the channels delivered; an absent channel reads 0.0. ``sensor_online``
    is per channel: whether the channel's sensor was online (a present channel's always is).
    The arrays are read-only copies."""

    layout_digest: str
    channel_ids: tuple[str, ...]
    z: NDArray[np.float64]
    sigma: NDArray[np.float64]
    present: NDArray[np.bool_]
    sensor_online: NDArray[np.bool_]

    def __post_init__(self) -> None:
        _require_text("observations", layout_digest=self.layout_digest)
        _require_unique("channel", self.channel_ids)
        n = len(self.channel_ids)
        for name in ("present", "sensor_online"):
            if np.asarray(getattr(self, name)).dtype != np.bool_:
                raise ValueError(f"observations: {name} must be boolean")
        for name, dtype in (
            ("z", np.float64),
            ("sigma", np.float64),
            ("present", np.bool_),
            ("sensor_online", np.bool_),
        ):
            object.__setattr__(self, name, _frozen(getattr(self, name), dtype, name, n))
        if not (np.isfinite(self.z).all() and np.isfinite(self.sigma).all()):
            raise ValueError("observations: z and sigma must be finite")
        if (self.sigma < 0).any() or (self.sigma[self.present] <= 0).any():
            raise ValueError("observations: sigma must be >= 0, and > 0 on present channels")
        if (self.z[~self.present] != 0.0).any():
            raise ValueError("observations: an absent channel reads 0.0")
        if (self.present & ~self.sensor_online).any():
            raise ValueError("observations: a present channel's sensor must be online")


def resolve_y_state(model: ElectricalModel, y_state: sp.csr_matrix | None) -> sp.csr_matrix:
    """``y_state`` as a complex CSR copy, checked against ``model``; ``model.ybus()`` if None."""
    if y_state is None:
        return model.ybus()
    n = model.n_nodes
    if y_state.shape != (n, n):
        raise ValueError(f"y_state must be ({n}, {n}), got {y_state.shape}")
    return sp.csr_matrix(y_state, dtype=np.complex128, copy=True)


_Scalar = TypeVar("_Scalar", bound=np.generic)


def _read_only(array: NDArray[_Scalar]) -> NDArray[_Scalar]:
    array = np.array(array, copy=True)
    array.flags.writeable = False
    return array


@dataclass(frozen=True, slots=True)
class UnitConnection:
    """How one enabled unit (:data:`~gridfm_datakit_distr.model.classes.UNIT_CLASSES`) is wired:
    its element index, class, terminal nodes (:data:`GROUND` allowed) and OpenDSS ``Phases`` and
    ``Conn`` (None where the dataset does not store them). Wiring only: no name, setpoint or
    power. Its branches are those of :func:`~gridfm_datakit_distr.model.pairs.unit_branches`."""

    element_idx: int
    element_class: str
    terminals: tuple[tuple[int, ...], ...]
    n_phases: int | None
    is_delta: bool | None

    def __post_init__(self) -> None:
        owner = f"unit connection {self.element_idx}"
        _require_index(owner, "element_idx", self.element_idx)
        if self.element_class not in UNIT_CLASSES:
            raise ValueError(f"{owner}: {self.element_class!r} is not one of {UNIT_CLASSES}")
        if not self.terminals or not all(self.terminals):
            raise ValueError(f"{owner}: a unit needs at least one terminal and conductor")
        if any(node < GROUND for terminal in self.terminals for node in terminal):
            raise ValueError(f"{owner}: node indices must be >= {GROUND}")


_UNIT_FIELDS = ("element_idx", "element_class", "terminals", "n_phases", "is_delta")


def encode_unit_connections(connections: Iterable[UnitConnection]) -> list[dict[str, object]]:
    """``connections`` as JSON-compatible plain dicts (lists for tuples), in order."""
    return [
        {
            "element_idx": c.element_idx,
            "element_class": c.element_class,
            "terminals": [list(t) for t in c.terminals],
            "n_phases": c.n_phases,
            "is_delta": c.is_delta,
        }
        for c in connections
    ]


def decode_unit_connections(raw: object) -> tuple[UnitConnection, ...]:
    """The connections of :func:`encode_unit_connections` (or of its JSON). ``ValueError`` on
    anything else: a non-list, other keys, or values of the wrong type (a bool is no int)."""

    def is_int(value: object) -> bool:
        return isinstance(value, int) and not isinstance(value, bool)

    if not isinstance(raw, list):
        raise ValueError(f"unit connections must be a list, not {type(raw).__name__}")
    out = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict) or set(item) != set(_UNIT_FIELDS):
            raise ValueError(f"unit connection {i}: a mapping of exactly {_UNIT_FIELDS} expected")
        terminals = item["terminals"]
        ok = (
            is_int(item["element_idx"])
            and isinstance(item["element_class"], str)
            and isinstance(terminals, list)
            and all(isinstance(t, list) and all(map(is_int, t)) for t in terminals)
            and (item["n_phases"] is None or is_int(item["n_phases"]))
            and (item["is_delta"] is None or isinstance(item["is_delta"], bool))
        )
        if not ok:
            raise ValueError(f"unit connection {i}: a value of the wrong type in {item!r}")
        out.append(
            UnitConnection(
                element_idx=item["element_idx"],
                element_class=item["element_class"],
                terminals=tuple(tuple(t) for t in terminals),
                n_phases=item["n_phases"],
                is_delta=item["is_delta"],
            )
        )
    return tuple(out)


def device_branches(model: ElectricalModel) -> tuple[tuple[int, int], ...]:
    """Sorted distinct branches ``(p, q)`` the enabled units of ``model`` draw through (``q``
    may be ground); a unit whose connection :func:`unit_branches` does not cover adds none."""
    return tuple(
        sorted(
            {
                pair
                for e in model.elements
                if e.enabled and e.element_class in UNIT_CLASSES
                for pair in unit_branches(model, e) or ()
            }
        )
    )


@dataclass(frozen=True, slots=True, eq=False)
class NetworkMeasurementData:
    """What an estimator may know of the network: its nodes, the state's admittance, every PD
    element's terminals and Yprim, how each enabled unit is wired and the node pairs units draw
    through. Topology and admittances only: no unit names, powers, voltage targets or ideal
    source voltages."""

    network_id: str
    variant_id: str
    n_nodes: int
    node_buses: tuple[str, ...]
    node_conductors: tuple[str, ...]
    node_opendss_names: tuple[str, ...]
    """``bus.terminal`` OpenDSS names: service point ids (and the priors keyed by them) read
    these, never ``bus.conductor``."""
    base_v: NDArray[np.float64]
    nominal_v: NDArray[np.float64]
    source_nodes: NDArray[np.int64]
    grounded_nodes: NDArray[np.int64]
    y_state: sp.csr_matrix
    pd_element_indices: NDArray[np.int64]
    pd_element_names: tuple[str, ...]
    pd_element_classes: tuple[str, ...]
    pd_terminals: tuple[tuple[tuple[int, ...], ...], ...]
    pd_yprims: tuple[NDArray[np.complex128], ...]
    allowed_device_branches: tuple[tuple[int, int], ...]
    """:func:`device_branches`: sorted distinct branches ``(p, q)`` of the enabled units."""
    unit_connections: tuple[UnitConnection, ...]
    """One record per enabled unit, by element index: which units share a node, and how."""

    @classmethod
    def from_model(
        cls, model: ElectricalModel, y_state: sp.csr_matrix | None = None
    ) -> NetworkMeasurementData:
        pd = model.pd_elements()
        units = [e for e in model.elements if e.enabled and e.element_class in UNIT_CLASSES]
        grounded = [node.idx for node in model.nodes if node.is_grounded]
        return cls(
            network_id=model.network_id,
            variant_id=model.variant_id,
            n_nodes=model.n_nodes,
            node_buses=tuple(node.bus for node in model.nodes),
            node_conductors=tuple(node.conductor for node in model.nodes),
            node_opendss_names=tuple(node.opendss_node for node in model.nodes),
            base_v=_read_only(model.base_v()),
            nominal_v=_read_only(np.array([n.nominal_v_ln for n in model.nodes], np.float64)),
            source_nodes=_read_only(model.source_nodes()),
            grounded_nodes=_read_only(np.array(grounded, dtype=np.int64)),
            y_state=resolve_y_state(model, y_state),
            pd_element_indices=_read_only(np.array([e.idx for e in pd], dtype=np.int64)),
            pd_element_names=tuple(e.name for e in pd),
            pd_element_classes=tuple(e.element_class for e in pd),
            pd_terminals=tuple(tuple(tuple(t) for t in e.terminals) for e in pd),
            pd_yprims=tuple(_read_only(e.yprim) for e in pd if e.yprim is not None),
            allowed_device_branches=device_branches(model),
            unit_connections=tuple(
                UnitConnection(
                    element_idx=e.idx,
                    element_class=e.element_class,
                    terminals=tuple(tuple(t) for t in e.terminals),
                    n_phases=e.n_phases,
                    is_delta=e.is_delta,
                )
                for e in units
            ),
        )
