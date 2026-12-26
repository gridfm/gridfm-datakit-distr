"""Where meters go: feeder heads, single-phase service points, a seeded nested choice of
services, and the layout of the chosen meters.

Every location left unmetered is returned as an :class:`ExclusionRecord` with a reason code,
never dropped silently; nothing is ever substituted for a location asked for explicitly.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Literal, cast

import numpy as np

from gridfm_datakit_distr.measurements.types import (
    CHANNEL_UNITS,
    CURRENT_KINDS,
    VOLTAGE_KINDS,
    ChannelKind,
    ChannelSpec,
    ExclusionRecord,
    FeederHead,
    MeasurementLayout,
    SensorKind,
    SensorSpec,
    ServicePoint,
)
from gridfm_datakit_distr.model.classes import UNIT_CLASSES
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element
from gridfm_datakit_distr.model.ids import network_key
from gridfm_datakit_distr.model.pairs import unit_branches
from gridfm_datakit_distr.model.seeds import variant_rng
from gridfm_datakit_distr.model.units import PHASE_LABELS

HEAD_CLASSES = frozenset({"line", "switch", "transformer"})
"""PD classes whose terminal at the source can be a feeder head."""
HeadSelector = Literal["unique", "explicit", "none"]
SERVICE_PLACEMENT_STREAM = "dsse_service_placement"
"""Seed stream of the service priorities (the placement id is its attempt slot)."""
HEAD_CHANNELS: tuple[str, ...] = ("v_mag", "i_mag", "p_terminal", "q_terminal")
SERVICE_CHANNELS: tuple[str, ...] = ("v_mag", "p_service", "q_service")
_PHASORS: dict[str, tuple[ChannelKind, ChannelKind]] = {
    "v_mag": ("v_re", "v_im"),
    "i_mag": ("i_re", "i_im"),
}
"""What a magnitude channel becomes on a synchronized meter."""


def _phase_nodes(model: ElectricalModel, nodes: Sequence[int]) -> list[int]:
    return [n for n in nodes if n != GROUND and model.nodes[n].conductor in PHASE_LABELS]


def _node_name(model: ElectricalModel, node: int) -> str:
    return "ground" if node == GROUND else model.nodes[node].opendss_node


def _pair_label(model: ElectricalModel, p: int, q: int) -> str:
    return f"{_node_name(model, p)}-{_node_name(model, q)}"


def _head(model: ElectricalModel, element: Element, terminal: int) -> FeederHead:
    """The head at ``terminal`` of ``element``: its phase nodes, each against the bus neutral."""
    phases = tuple(_phase_nodes(model, element.terminals[terminal]))
    if not phases:
        raise ValueError(f"{element.name} terminal {terminal} has no phase conductor")
    bus = model.nodes[phases[0]].bus
    neutral = next((n.idx for n in model.nodes if n.bus == bus and n.conductor == "n"), GROUND)
    return FeederHead(
        head_id=f"head:{element.name}:t{terminal}",
        element_idx=element.idx,
        element_name=element.name,
        terminal=terminal,
        source_bus=bus,
        phase_nodes=phases,
        voltage_pairs=tuple((p, neutral) for p in phases),
    )


def enumerate_feeder_heads(
    model: ElectricalModel,
) -> tuple[list[FeederHead], list[ExclusionRecord]]:
    """Every terminal of an enabled line, switch or transformer whose phase conductors sit on
    the source's phase nodes. A terminal on some source phase nodes but not all is excluded
    (``partial_source_terminal``)."""
    source = {n.idx for n in model.nodes if n.is_source and n.conductor in PHASE_LABELS}
    heads: list[FeederHead] = []
    exclusions: list[ExclusionRecord] = []
    for e in model.elements:
        if not (e.enabled and e.is_pd and e.element_class in HEAD_CLASSES):
            continue
        for t, nodes in enumerate(e.terminals):
            phases = _phase_nodes(model, nodes)
            on_source = [n for n in phases if n in source]
            if not on_source:
                continue
            if len(on_source) < len(phases):
                exclusions.append(
                    ExclusionRecord(
                        location_id=f"head:{e.name}:t{t}",
                        reason="partial_source_terminal",
                        element_names=(e.name,),
                        bus=model.nodes[on_source[0]].bus,
                    )
                )
                continue
            heads.append(_head(model, e, t))
    return heads, exclusions


def _explicit_heads(
    model: ElectricalModel, explicit: Sequence[tuple[str, int]] | None
) -> list[FeederHead]:
    if not explicit:
        raise ValueError("explicit head selection needs at least one (element name, terminal)")
    if len(set(explicit)) != len(explicit):
        raise ValueError(f"repeated explicit heads: {list(explicit)}")
    by_name = {e.name: e for e in model.elements if e.enabled and e.is_pd}
    heads = []
    for name, terminal in explicit:
        element = by_name.get(name)
        if element is None:
            raise ValueError(f"no enabled PD element named exactly {name!r}")
        if not 0 <= terminal < element.n_terminals:
            raise ValueError(f"{name} has no terminal {terminal}")
        heads.append(_head(model, element, terminal))
    return heads


def select_feeder_heads(
    model: ElectricalModel,
    *,
    selector: HeadSelector = "unique",
    explicit: Sequence[tuple[str, int]] | None = None,
) -> tuple[list[FeederHead], list[ExclusionRecord]]:
    """The metered feeder heads. ``none``: no head. ``unique``: the one head of
    :func:`enumerate_feeder_heads`, or none with an exclusion (``no_feeder_head``,
    ``ambiguous_feeder_head``) — never a pick among several. ``explicit``: exactly the
    ``(element name, terminal)`` pairs asked for, ``ValueError`` if one does not exist."""
    if selector == "none":
        return [], []
    if selector == "explicit":
        return _explicit_heads(model, explicit), []
    if selector != "unique":
        raise ValueError(f"unknown feeder head selector {selector!r}")
    heads, exclusions = enumerate_feeder_heads(model)
    if len(heads) == 1:
        return heads, exclusions
    reason = "no_feeder_head" if not heads else "ambiguous_feeder_head"
    record = ExclusionRecord(
        location_id="feeder_head",
        reason=reason,
        element_names=tuple(h.element_name for h in heads),
        bus=heads[0].source_bus if heads else "",
    )
    return [], [*exclusions, record]


def _service_reason(
    model: ElectricalModel, p: int, units: Sequence[Element]
) -> tuple[str | None, tuple[int, int]]:
    """Why phase node ``p`` is no single-phase service point (None if it is), and its pair."""
    if model.nodes[p].is_source:
        return "source_node", (p, GROUND)
    branches = [unit_branches(model, e) for e in units]
    if any(b is None for b in branches):
        return "unsupported_connection", (p, GROUND)
    if any(len(b or ()) != 1 for b in branches):
        return "multiphase_device", (p, GROUND)
    pairs = {b[0] for b in branches if b}
    if any(a != p or (q != GROUND and model.nodes[q].conductor != "n") for a, q in pairs):
        return "delta_or_phase_to_phase", (p, GROUND)
    if len(pairs) != 1:
        return "ambiguous_return", (p, GROUND)
    if not any(e.element_class == "load" for e in units):
        return "no_load", (p, GROUND)
    return None, next(iter(pairs))


def _service_point(
    model: ElectricalModel, pair: tuple[int, int], units: Sequence[Element]
) -> ServicePoint:
    p, q = pair
    node = model.nodes[p]
    loads = tuple(sorted(e.idx for e in units if e.element_class == "load"))
    return ServicePoint(
        service_id=f"svc:{node.opendss_node}->{_node_name(model, q)}",
        bus=node.bus,
        phase=node.conductor,
        node_p=p,
        node_q=q,
        load_element_indices=loads,
        all_element_indices=tuple(sorted(e.idx for e in units)),
        multiplicity=len(loads),
        has_der=any(e.element_class != "load" for e in units),
    )


def enumerate_service_points(
    model: ElectricalModel,
) -> tuple[list[ServicePoint], list[ExclusionRecord]]:
    """Every single-phase service point, sorted by id, and every phase node with units that is
    none, with its reason. A phase node ``p`` is one iff it is no source node, an enabled load
    sits at it, and every enabled unit at it draws through one branch, the same ``(p, q)``,
    ``q`` a neutral or ground: its units are then read as one net meter. Reasons:
    ``source_node``, ``unsupported_connection``, ``multiphase_device``,
    ``delta_or_phase_to_phase``, ``ambiguous_return``, ``no_load``; a unit on no phase node at
    all, ``no_phase_node``."""
    at: dict[int, list[Element]] = {}
    exclusions: list[ExclusionRecord] = []
    for e in model.elements:
        if not (e.enabled and e.element_class in UNIT_CLASSES):
            continue
        phases = sorted(set(_phase_nodes(model, e.local_nodes())))
        if not phases:
            exclusions.append(ExclusionRecord(f"unit:{e.name}", "no_phase_node", (e.name,)))
        for p in phases:
            at.setdefault(p, []).append(e)
    services = []
    for p in sorted(at):
        reason, pair = _service_reason(model, p, at[p])
        if reason is None:
            services.append(_service_point(model, pair, at[p]))
            continue
        node = model.nodes[p]
        exclusions.append(
            ExclusionRecord(
                location_id=f"node:{node.opendss_node}",
                reason=reason,
                element_names=tuple(e.name for e in at[p]),
                bus=node.bus,
                phase=node.conductor,
            )
        )
    services.sort(key=lambda s: s.service_id)
    return services, exclusions


def select_services(
    services: Sequence[ServicePoint],
    *,
    share: float,
    seed: int,
    network_id: str,
    variant_idx: int,
    placement_id: int,
) -> tuple[list[ServicePoint], int]:
    """The metered services, sorted by id, and how many were eligible.

    Each service gets a priority keyed by its id under the seed stream
    :data:`SERVICE_PLACEMENT_STREAM` of (``seed``, network, ``variant_idx``, attempt
    ``placement_id``); the ``round(share * n)`` (half up) of highest priority are metered. The
    priorities ignore ``share``, the input order and every other service, so a smaller share's
    meters are always among a larger share's, and a network's meters ignore other networks."""
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"share must be in [0, 1], got {share}")
    for name, value in (
        ("seed", seed),
        ("variant_idx", variant_idx),
        ("placement_id", placement_id),
    ):
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}")
    ids = [s.service_id for s in services]
    if len(set(ids)) != len(ids):
        raise ValueError("repeated service ids")
    rng = variant_rng(
        seed, network_key(network_id), variant_idx, SERVICE_PLACEMENT_STREAM, attempt=placement_id
    )
    key = rng.bytes(32)

    def rank(service: ServicePoint) -> tuple[bytes, str]:
        digest = hashlib.blake2b(service.service_id.encode("utf-8"), key=key, digest_size=8)
        return digest.digest(), service.service_id

    k = math.floor(share * len(services) + 0.5)
    chosen = sorted(services, key=rank)[:k]
    return sorted(chosen, key=lambda s: s.service_id), len(services)


def _kinds(names: Sequence[str], allowed: tuple[str, ...], synchronized: bool) -> list[ChannelKind]:
    kinds: list[ChannelKind] = []
    for name in names:
        if name not in allowed:
            raise ValueError(f"channel {name!r} is not one of {allowed}")
        kinds.extend(
            _PHASORS[name] if synchronized and name in _PHASORS else (cast(ChannelKind, name),)
        )
    return kinds


def _channel(
    sensor_id: str,
    kind: ChannelKind,
    label: str,
    reference: str,
    *,
    node_p: int | None = None,
    node_q: int | None = None,
    element_idx: int | None = None,
    terminal: int | None = None,
    conductor_pos: int | None = None,
) -> ChannelSpec:
    phasor = kind in ("v_re", "v_im", "i_re", "i_im")
    return ChannelSpec(
        channel_id=f"{sensor_id}/{kind}{'/' + label if label else ''}",
        sensor_id=sensor_id,
        kind=kind,
        unit=CHANNEL_UNITS[kind],
        reference=reference if phasor else "unsynchronized",
        node_p=node_p,
        node_q=node_q,
        element_idx=element_idx,
        terminal=terminal,
        conductor_pos=conductor_pos,
    )


def _carries_current(element: Element, terminal: int, position: int) -> bool:
    """Whether a conductor position's current can be nonzero: a Yprim row of zeros (the ground
    pad of a delta winding) always reads 0 A, a magnitude without derivative there."""
    if element.yprim is None:
        return True
    return bool(np.any(element.yprim[terminal * element.n_conductors + position]))


def _head_sensor(
    model: ElectricalModel,
    head: FeederHead,
    kinds: Sequence[ChannelKind],
    reference: str,
    synchronized: bool,
) -> tuple[SensorSpec, list[ChannelSpec]]:
    kind: SensorKind = "pmu" if synchronized else "head_scada"
    sensor_id = f"{kind}@{head.head_id}"
    e, t = head.element_idx, head.terminal
    channels = []
    for k in kinds:
        if k in VOLTAGE_KINDS:
            channels += [
                _channel(sensor_id, k, _pair_label(model, p, q), reference, node_p=p, node_q=q)
                for p, q in head.voltage_pairs
            ]
        elif k in CURRENT_KINDS:
            channels += [
                _channel(
                    sensor_id, k, f"c{c}", reference, element_idx=e, terminal=t, conductor_pos=c
                )
                for c in range(model.elements[e].n_conductors)
                if _carries_current(model.elements[e], t, c)
            ]
        else:
            channels.append(_channel(sensor_id, k, "", reference, element_idx=e, terminal=t))
    sensor = SensorSpec(
        sensor_id=sensor_id,
        kind=kind,
        location_id=head.head_id,
        channel_ids=tuple(c.channel_id for c in channels),
        clock_reference=reference if synchronized else "unsynchronized",
        element_indices=(e,),
    )
    return sensor, channels


def _service_sensor(
    model: ElectricalModel,
    service: ServicePoint,
    kinds: Sequence[ChannelKind],
    reference: str,
    synchronized: bool,
) -> tuple[SensorSpec, list[ChannelSpec]]:
    sensor_id = f"service_meter@{service.service_id}"
    p, q = service.node_p, service.node_q
    label = _pair_label(model, p, q)
    channels = [
        _channel(sensor_id, k, label if k in VOLTAGE_KINDS else "", reference, node_p=p, node_q=q)
        for k in kinds
    ]
    sensor = SensorSpec(
        sensor_id=sensor_id,
        kind="service_meter",
        location_id=service.service_id,
        channel_ids=tuple(c.channel_id for c in channels),
        clock_reference=reference if synchronized else "unsynchronized",
        multiplicity=service.multiplicity,
        element_indices=service.all_element_indices,
        node_p=p,
        node_q=q,
    )
    return sensor, channels


def build_measurement_layout(
    model: ElectricalModel,
    *,
    state_id: str | None = None,
    reference: str = "source_phase_a",
    heads: Sequence[FeederHead] = (),
    services: Sequence[ServicePoint] = (),
    exclusions: Sequence[ExclusionRecord] = (),
    head_channels: tuple[str, ...] = HEAD_CHANNELS,
    service_channels: tuple[str, ...] = SERVICE_CHANNELS,
    synchronized: bool = False,
) -> MeasurementLayout:
    """The layout of a meter at each head and each service point.

    A head reads each phase against its bus neutral (or ground), the current of every conductor
    position of its terminal and the terminal's total power; a service meter its pair's voltage
    and the net power drawn through it. ``synchronized`` meters read voltage and current phasors
    (``*_re``, ``*_im`` against ``reference``) instead of magnitudes. Ids are stable:
    ``{sensor kind}@{head or service id}`` and ``{sensor id}/{kind}[/{label}]``."""
    head_kinds = _kinds(head_channels, HEAD_CHANNELS, synchronized)
    service_kinds = _kinds(service_channels, SERVICE_CHANNELS, synchronized)
    if not head_kinds:
        heads = ()  # no channel to read: no head sensor
    if not service_kinds:
        services = ()
    meters = [_head_sensor(model, h, head_kinds, reference, synchronized) for h in heads]
    meters += [_service_sensor(model, s, service_kinds, reference, synchronized) for s in services]
    return MeasurementLayout(
        network_id=model.network_id,
        variant_id=model.variant_id,
        state_id=state_id,
        reference=reference,
        sensors=tuple(sensor for sensor, _ in meters),
        channels=tuple(c for _, read in meters for c in read),
        exclusions=tuple(exclusions),
    )
