"""Sampled perturbations of a variant and the OpenDSS script that realises them.

Each quantity draws from its own stream of the variant's seed, in name order:
- line length: ``Edit Line.x length=<L·f·a>`` scales the series impedance and the shunt admittance
  by ``f·a`` exactly, ``f`` the variant's feeder factor (one draw), ``a`` the line's own;
- neutral impedance: the series matrix ``Z`` becomes ``D Z D`` with ``D = 1`` except ``sqrt(b)`` at
  the neutral conductors: neutral self terms times ``b``, phase-neutral terms times ``sqrt(b)``,
  positive definite for every ``b > 0``. Written as ``rmatrix``, ``xmatrix``, ``cmatrix`` (per the
  line's unit) followed by ``units`` and ``length``: matrices without them detach the linecode and
  rescale its capacitance wrongly;
- grounding resistance: ``R`` of a grounding reactor, ``Rneut`` of a grounded wye winding;
- multiple earthing: the share, then one uniform and one resistance per neutral node not yet
  earthed, whatever the share: a node with an electrode at one share has it, with the same
  resistance, at every higher one. Each electrode is ``New Reactor.pme_<bus>_<node> phases=1
  bus1=<bus>.<node> bus2=<bus>.0 R=<r> X=0``;
- phase reallocation: ``round(fraction · n)`` of the ``n`` eligible single-phase loads, chosen
  uniformly, each moved to one of the other phases of its bus, neutral kept (nothing drawn at 0);
- source impedance: ``Edit Vsource.x Z1=.. Z2=.. Z0=..``, each the compiled one times ``s``: the
  source's admittance divided by ``s`` exactly, on every network;
- the load level ``L`` (``loads.variant_scale``): a factor on the
  variant's nominal loads, applied by the synthetic provider; no edit;
- ZIP loads (``loads.zip``): ``z_p``, ``i_p`` per customer from the two children of stream
  ``load_zip_p``, ``z_q``, ``i_q`` from those of ``load_zip_q`` (a fixed weight draws nothing and
  shifts no other), ``p = 1 - z - i``; ``Edit Load.x model=8 zipv=[z_p i_p p_p z_q i_q p_q 0]``
  (no cut-off), after the phase moves;
- the PV units' trip thresholds (``pv.trip``): one over- and one under-voltage threshold for
  the variant, each from its own child of the stream; no edit;
- PV and wind units (:func:`_inverter_units`): the penetration, then one uniform and one size per
  customer, whatever the penetration, each kind from its own streams (``der_*`` for PV,
  ``wind_*`` for wind); storage units at PV customers likewise; a drawn reactive limit of the
  storage units and of the dispatchable generators, one per customer from its own stream
  (``storage_reactive_fraction``, ``dg_reactive_fraction``; a fixed one draws nothing);
- topology (``variants.topology``): tie-switch swaps, then outages, each on the topology the
  previous ones left and touching an element at most once. A swap draws a uniform permutation of
  the tie switches (:meth:`SwitchingGraph.ties`) and, for each in turn, of the closed switches on
  the loop it forms (:meth:`SwitchingGraph.loops` with the tie closed); an outage draws one
  permutation of the closed lines and switches on a loop, each list sorted by name first. Of each
  permutation the first that leaves every node the base energises energised is taken: uniform
  over those that do (the tie over the ties with such a loop switch).
  ``Close <e> term=1`` and ``term=2`` (an open switch may be open at either end), ``Open <e>
  term=1``, after every other edit.

Dispatchable generators are not drawn: one at every :data:`DG_EVERY`-th customer
(:func:`dg_sites`), at the network's capacity (``variants/dg.py``), the same in every variant.

:func:`check_edits` compares the line Yprims of the realised variant with the perturbation.
"""

from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass, field

import numpy as np

from gridfm_datakit_distr.config.schema import (
    PV,
    LoadZIP,
    NeutralEarthing,
    Storage,
    TopologyPerturbation,
    Variants,
    Wind,
)
from gridfm_datakit_distr.config.value_spec import Fixed, ValueSpec
from gridfm_datakit_distr.model.electrical import ComplexMatrix, ElectricalModel
from gridfm_datakit_distr.model.seeds import variant_rng, variant_sub_rngs
from gridfm_datakit_distr.model.topology import SwitchingGraph
from gridfm_datakit_distr.model.units import (
    BESS_PREFIX,
    DG_PREFIX,
    PV_PREFIX,
    WIND_PREFIX,
    generator_name,
    lower_triangle_str,
)
from gridfm_datakit_distr.variants.targets import CustomerTarget, LineTarget, VariantTargets

_IDENTITY = Fixed(1.0)
_NO_PV = Fixed(0.0)
DG_EVERY = 4
"""A dispatchable generator at every 4th load (Geth, Claeys and Deconinck, PSCC 2022)."""
_PV_KWP_BOUNDS = (4.0, 10.0, 150.0)
_STORAGE_KW = (4.0, 8.0, 25.0, 100.0)
"""SMART-DS customer batteries: the rating (kW) in each band of PV kWp between the bounds."""


@dataclass(frozen=True, slots=True)
class Perturbation:
    """The sampled parameters of one attempt at a variant."""

    attempt: int
    line_length: dict[str, float] = field(default_factory=dict)
    """Line -> length factor (times :attr:`feeder_length`)."""
    feeder_length: float = 1.0
    """Factor on every line's length (1: not drawn)."""
    neutral_impedance: dict[str, float] = field(default_factory=dict)
    """Line -> neutral impedance factor."""
    grounding_ohm: dict[str, float] = field(default_factory=dict)
    """Grounding point -> resistance (ohm)."""
    earthing_share: float = 0.0
    """Drawn share of the neutral nodes with an added electrode."""
    earthing_ohm: dict[str, float] = field(default_factory=dict)
    """Added electrode (``Reactor.pme_<bus>_<node>``) -> resistance (ohm)."""
    phases: dict[str, tuple[str, str]] = field(default_factory=dict)
    """Load -> (old bus1, new bus1)."""
    pv_penetration: float = 0.0
    """Drawn share of customers with PV (the realised share is ``len(pv_kwp) / customers``)."""
    pv_kwp: dict[str, float] = field(default_factory=dict)
    """Customer load -> peak power of its PV unit (kW)."""
    pv_power_factor: dict[str, float] = field(default_factory=dict)
    """Customer load -> power factor of its inverter, when drawn (a fixed spec is not stored per
    unit)."""
    pv_reactive_fraction: dict[str, float] = field(default_factory=dict)
    """Customer load -> largest |q| of its inverter in the OPF (fraction of the rating), when
    drawn (a fixed spec is not stored per unit)."""
    pv_reactive_threshold: dict[str, float] = field(default_factory=dict)
    """Customer load -> available power (fraction of the rating) below which its inverter gives
    no reactive power in the OPF, when drawn."""
    wind_penetration: float = 0.0
    """Drawn share of customers with a wind unit (the realised share is ``len(wind_kw) /
    customers``)."""
    wind_kw: dict[str, float] = field(default_factory=dict)
    """Customer load -> rated power of its wind unit (kW)."""
    wind_power_factor: dict[str, float] = field(default_factory=dict)
    """Customer load -> power factor of its wind unit's inverter, when drawn."""
    wind_reactive_fraction: dict[str, float] = field(default_factory=dict)
    """Customer load -> reactive limit of its wind unit (fraction of the rating), when drawn."""
    wind_reactive_threshold: dict[str, float] = field(default_factory=dict)
    """Customer load -> available power (fraction of the rating) below which its wind unit gives
    no reactive power, when drawn."""
    storage_share: float = 0.0
    """Drawn share of the PV customers with a storage unit."""
    storage_kw: dict[str, float] = field(default_factory=dict)
    """Customer load -> power rating of its storage unit (kW)."""
    storage_reactive_fraction: dict[str, float] = field(default_factory=dict)
    """Customer load -> reactive limit of its storage unit in the OPF (fraction of the inverter
    rating), when drawn."""
    dg_kw: dict[str, float] = field(default_factory=dict)
    """Customer load -> capacity ``P^max`` of its dispatchable generator (kW), not drawn: the
    network's."""
    dg_reactive_fraction: dict[str, float] = field(default_factory=dict)
    """Customer load -> reactive limit of its dispatchable generator in the OPF (fraction of its
    rating), when drawn."""
    source_impedance: float = 1.0
    """Factor on the source's impedance (1: not drawn)."""
    variant_scale: float = 1.0
    """Load level ``L``: factor on every nominal load of the variant (1: not drawn)."""
    pv_latitude: float | None = None
    """Latitude of the variant's PV units (degrees north); None: no ``pv`` config."""
    pv_trip: tuple[float, float] | None = None
    """Over- and under-voltage trip thresholds of the variant's PV units (pu of nominal);
    None: no trip."""
    topology_closed: tuple[str, ...] = ()
    """Open switches the topology edits close, in name order."""
    topology_opened: tuple[str, ...] = ()
    """Closed lines and switches the topology edits open, in name order."""
    load_zip: dict[str, tuple[float, float, float, float, float, float]] = field(
        default_factory=dict
    )
    """Customer load -> its ZIP weights ``(z_p, i_p, p_p, z_q, i_q, p_q)``; empty: constant
    power."""

    def to_json(self) -> str:
        """The ``perturbation`` column of ``variants.parquet``: the drawn quantities only."""
        data: dict[str, object] = {"attempt": self.attempt}
        for key, values in (
            ("line_length_scale", self.line_length),
            ("neutral_impedance_scale", self.neutral_impedance),
            ("grounding_resistance_ohm", self.grounding_ohm),
            ("neutral_earthing_ohm", self.earthing_ohm),
            ("phase_reallocation", {k: list(v) for k, v in self.phases.items()}),
            ("pv_kwp", self.pv_kwp),
            ("pv_power_factor", self.pv_power_factor),
            ("pv_reactive_fraction", self.pv_reactive_fraction),
            ("pv_reactive_threshold", self.pv_reactive_threshold),
            ("wind_kw", self.wind_kw),
            ("wind_power_factor", self.wind_power_factor),
            ("wind_reactive_fraction", self.wind_reactive_fraction),
            ("wind_reactive_threshold", self.wind_reactive_threshold),
            ("storage_kw", self.storage_kw),
            ("storage_reactive_fraction", self.storage_reactive_fraction),
            ("dg_kw", self.dg_kw),
            ("dg_reactive_fraction", self.dg_reactive_fraction),
            ("load_zip", {k: list(v) for k, v in self.load_zip.items()}),
        ):
            if values:
                data[key] = values
        if self.pv_penetration:
            data["pv_penetration"] = self.pv_penetration
        if self.wind_penetration:
            data["wind_penetration"] = self.wind_penetration
        if self.storage_share:
            data["storage_share"] = self.storage_share
        if self.earthing_share:
            data["neutral_earthing_share"] = self.earthing_share
        if self.feeder_length != 1.0:
            data["feeder_length_scale"] = self.feeder_length
        if self.source_impedance != 1.0:
            data["source_impedance_scale"] = self.source_impedance
        if self.variant_scale != 1.0:
            data["variant_scale"] = self.variant_scale
        if self.pv_latitude is not None:
            data["pv_latitude_deg"] = self.pv_latitude
        if self.pv_trip is not None:
            data["pv_trip"] = {"ov_pu": self.pv_trip[0], "uv_pu": self.pv_trip[1]}
        if self.topology_closed or self.topology_opened:
            data["topology"] = {
                "closed": list(self.topology_closed),
                "opened": list(self.topology_opened),
            }
        return json.dumps(data, sort_keys=True)


@dataclass(frozen=True, slots=True)
class VariantSpec:
    """What the variants of a network draw: the config's ``variants`` and, when set, its DER
    and load level."""

    variants: Variants = field(default_factory=Variants)
    pv: PV | None = None
    """The PV units of the customers, with their trip thresholds."""
    wind: Wind | None = None
    """The wind units of the customers."""
    storage: Storage | None = None
    """The storage units of the customers with PV."""
    dg_kw: float | None = None
    """A dispatchable generator of that capacity (kW) at each of :func:`dg_sites`."""
    dg_reactive_fraction: ValueSpec | None = None
    """The dispatchable generators' reactive limit (``dg.reactive_fraction``); None: not drawn."""
    load_level: ValueSpec | None = None
    """The load level ``L``."""
    load_zip: LoadZIP | None = None
    """The customers' ZIP weights; None: constant power."""


def sample_perturbation(
    variant: VariantSpec,
    targets: VariantTargets,
    seed: int,
    net: int,
    k: int,
    attempt: int = 0,
) -> Perturbation:
    """Draw the perturbation of variant ``k`` of the network of key ``net`` (attempt
    ``attempt``)."""
    spec = variant.variants
    feeder = 1.0
    if spec.feeder_length_scale != _IDENTITY:
        rng = variant_rng(seed, net, k, "feeder_length", attempt)
        feeder = float(spec.feeder_length_scale.sample(rng))
    line_length: dict[str, float] = {}
    if spec.line_length_scale != _IDENTITY:
        rng = variant_rng(seed, net, k, "line_length", attempt)
        line_length = {t.element: float(spec.line_length_scale.sample(rng)) for t in targets.lines}
    neutral: dict[str, float] = {}
    if spec.neutral_impedance_scale != _IDENTITY:
        rng = variant_rng(seed, net, k, "neutral_impedance", attempt)
        neutral = {
            t.element: float(spec.neutral_impedance_scale.sample(rng))
            for t in targets.lines
            if t.neutral
        }
    grounding: dict[str, float] = {}
    if spec.grounding_resistance_ohm is not None:
        rng = variant_rng(seed, net, k, "grounding_resistance", attempt)
        grounding = {
            g.key: float(spec.grounding_resistance_ohm.sample(rng)) for g in targets.groundings
        }
    earthing_share, earthing = _earthing(spec.neutral_earthing, targets, seed, net, k, attempt)
    phases: dict[str, tuple[str, str]] = {}
    fraction = spec.phase_reallocation_fraction
    if fraction > 0 and targets.loads:
        rng = variant_rng(seed, net, k, "phase_reallocation", attempt)
        n = len(targets.loads)
        chosen = sorted(int(c) for c in rng.choice(n, size=int(fraction * n + 0.5), replace=False))
        for c in chosen:
            t = targets.loads[c]
            new = t.candidates[int(rng.integers(len(t.candidates)))]
            phases[t.element] = (t.bus1(t.phase), t.bus1(new))
    rho, kwp, pf, q_fraction, threshold = _pv(variant.pv, targets, seed, net, k, attempt)
    wind = variant.wind
    w_rho, wind_kw, w_pf, w_fraction, w_threshold = (
        _inverter_units(wind, wind.kw, "wind", targets, seed, net, k, attempt)
        if wind is not None
        else (0.0, {}, {}, {}, {})
    )
    share, storage_kw = _storage(variant.storage, targets, kwp, seed, net, k, attempt)
    dg_kw = variant.dg_kw
    dg = {c.element: dg_kw for c in dg_sites(targets)} if dg_kw is not None else {}
    q_spec = variant.storage.reactive_fraction if variant.storage else None
    storage_q = _per_customer(
        q_spec, storage_kw, "storage_reactive_fraction", targets, seed, net, k, attempt
    )
    dg_q = _per_customer(
        variant.dg_reactive_fraction, dg, "dg_reactive_fraction", targets, seed, net, k, attempt
    )
    source = 1.0
    if spec.source_impedance_scale != _IDENTITY:
        rng = variant_rng(seed, net, k, "source_impedance", attempt)
        source = float(spec.source_impedance_scale.sample(rng))
    level = 1.0
    load_level = variant.load_level
    if load_level is not None and load_level != _IDENTITY:
        level = float(load_level.sample(variant_rng(seed, net, k, "load_level", attempt)))
    latitude = None
    if variant.pv is not None:
        latitude = float(
            variant.pv.latitude.sample(variant_rng(seed, net, k, "pv_latitude", attempt))
        )
    trip = None
    if variant.pv is not None and variant.pv.trip is not None:
        specs = (variant.pv.trip.ov_pu, variant.pv.trip.uv_pu)  # one child each: a fixed one
        rngs = variant_sub_rngs(seed, net, k, "pv_trip", attempt, 2)  # does not shift the other
        ov, uv = (float(s.sample(rng)) for s, rng in zip(specs, rngs, strict=True))
        trip = (ov, uv)
    closed, opened = _topology(spec.topology, targets.switching, seed, net, k, attempt)
    load_zip = _load_zip(variant.load_zip, targets, seed, net, k, attempt)
    return Perturbation(
        attempt=attempt,
        line_length=line_length,
        feeder_length=feeder,
        neutral_impedance=neutral,
        grounding_ohm=grounding,
        earthing_share=earthing_share,
        earthing_ohm=earthing,
        phases=phases,
        pv_penetration=rho,
        pv_kwp=kwp,
        pv_power_factor=pf,
        pv_reactive_fraction=q_fraction,
        pv_reactive_threshold=threshold,
        wind_penetration=w_rho,
        wind_kw=wind_kw,
        wind_power_factor=w_pf,
        wind_reactive_fraction=w_fraction,
        wind_reactive_threshold=w_threshold,
        storage_share=share,
        storage_kw=storage_kw,
        storage_reactive_fraction=storage_q,
        dg_kw=dg,
        dg_reactive_fraction=dg_q,
        source_impedance=source,
        variant_scale=level,
        pv_latitude=latitude,
        pv_trip=trip,
        topology_closed=closed,
        topology_opened=opened,
        load_zip=load_zip,
    )


def _load_zip(
    spec: LoadZIP | None, targets: VariantTargets, seed: int, net: int, k: int, attempt: int
) -> dict[str, tuple[float, float, float, float, float, float]]:
    """Each customer's ZIP weights: ``z``, ``i`` from the two children of ``load_zip_p`` (then
    ``load_zip_q``), one draw per customer each, and ``p = 1 - z - i`` (at least 0: the config
    bounds ``z + i`` by 1, rounding aside)."""
    if spec is None or not targets.customers:
        return {}
    shares = []
    for x, z, i in (("p", spec.z_p, spec.i_p), ("q", spec.z_q, spec.i_q)):
        rz, ri = variant_sub_rngs(seed, net, k, f"load_zip_{x}", attempt, 2)
        zs = [float(z.sample(rz)) for _ in targets.customers]
        is_ = [float(i.sample(ri)) for _ in targets.customers]
        shares.append([(a, b, max(0.0, 1.0 - a - b)) for a, b in zip(zs, is_, strict=True)])
    return {c.element: (*p, *q) for c, p, q in zip(targets.customers, *shares, strict=True)}


def placed_units(p: Perturbation) -> tuple[tuple[str, dict[str, float]], ...]:
    """Each kind of generator ``p`` places, with its customers: PV, wind, storage, then DG."""
    return (
        (PV_PREFIX, p.pv_kwp),
        (WIND_PREFIX, p.wind_kw),
        (BESS_PREFIX, p.storage_kw),
        (DG_PREFIX, p.dg_kw),
    )


def _topology(
    spec: TopologyPerturbation | None,
    graph: SwitchingGraph | None,
    seed: int,
    net: int,
    k: int,
    attempt: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The switches closed and the lines and switches opened: swaps, then outages."""
    if spec is None or graph is None:
        return (), ()
    live = graph.energized()
    switches = {b.name for b in graph.branches if b.element_class == "switch"}
    state: dict[str, bool] = {}
    rng = variant_rng(seed, net, k, "topology_switch", attempt)
    for _ in range(spec.switch_reconfigurations):
        ties = sorted(t for t in graph.ties(state) if t not in state)
        swap = None
        for i in rng.permutation(len(ties)):
            closing = {**state, ties[i]: True}
            loops = graph.loops(closing)
            label = loops.pop(ties[i])
            free = switches - state.keys()
            loop = sorted(s for s, c in loops.items() if c == label and s in free)
            if (opened := _first_kept(graph, closing, loop, live, rng)) is not None:
                swap = {**closing, opened: False}
                break
        if swap is None:
            break
        state = swap
    rng = variant_rng(seed, net, k, "topology_outage", attempt)
    for _ in range(spec.n_minus_1_outages):
        lines = sorted(b for b in graph.loops(state) if b not in state)
        if (opened := _first_kept(graph, state, lines, live, rng)) is None:
            break
        state = {**state, opened: False}
    return (
        tuple(sorted(name for name, closed in state.items() if closed)),
        tuple(sorted(name for name, closed in state.items() if not closed)),
    )


def _first_kept(
    graph: SwitchingGraph,
    state: dict[str, bool],
    candidates: list[str],
    live: frozenset[str],
    rng: np.random.Generator,
) -> str | None:
    """The first of a uniform permutation of ``candidates`` whose opening keeps ``live``
    energised: uniform over those that do; None if none does."""
    for i in rng.permutation(len(candidates)):
        if graph.energized({**state, candidates[i]: False}) == live:
            return candidates[i]
    return None


def dg_sites(targets: VariantTargets) -> tuple[CustomerTarget, ...]:
    """The customers with a dispatchable generator: the 4th, 8th, ... in the order of
    :attr:`VariantTargets.customers` (every enabled load, in name order). Our reading: the
    source gives neither an order nor a start."""
    return targets.customers[DG_EVERY - 1 :: DG_EVERY]


def storage_kw_for_pv(kwp: float) -> float:
    """Power rating (kW) of a storage unit at a customer with ``kwp`` kWp of PV, by the
    customer-battery table of NREL's SMART-DS (bands < 4, 4-10, 10-150, > 150 kW; each lower
    bound included, our reading)."""
    return _STORAGE_KW[bisect.bisect_right(_PV_KWP_BOUNDS, kwp)]


def _earthing(
    spec: NeutralEarthing | None,
    targets: VariantTargets,
    seed: int,
    net: int,
    k: int,
    attempt: int,
) -> tuple[float, dict[str, float]]:
    """Share, then one uniform draw and one resistance per neutral node whatever the share: a
    node with an electrode at one share has it, with the same resistance, at every higher one."""
    if spec is None or spec.share == _NO_PV or not targets.neutrals:
        return 0.0, {}
    rng = variant_rng(seed, net, k, "neutral_earthing_placement", attempt)
    share = float(spec.share.sample(rng))
    chosen = rng.random(len(targets.neutrals)) < share
    rng = variant_rng(seed, net, k, "neutral_earthing_resistance", attempt)
    ohm = [float(spec.resistance_ohm.sample(rng)) for _ in targets.neutrals]
    placed = zip(targets.neutrals, ohm, chosen, strict=True)
    return share, {t.element: r for t, r, on in placed if on}


def _storage(
    spec: Storage | None,
    targets: VariantTargets,
    pv: dict[str, float],
    seed: int,
    net: int,
    k: int,
    attempt: int,
) -> tuple[float, dict[str, float]]:
    """Share, then one uniform draw per customer whatever the share and the PV placement; the
    rating from the customer's PV (``kw`` null) or drawn, one per customer: a unit at one share
    is there, with the same rating, at every higher one."""
    if spec is None or spec.share == _NO_PV or not pv:
        return 0.0, {}
    rng = variant_rng(seed, net, k, "storage_placement", attempt)
    share = float(spec.share.sample(rng))
    chosen = rng.random(len(targets.customers)) < share
    placed = [
        c.element for c, on in zip(targets.customers, chosen, strict=True) if on and c.element in pv
    ]
    if spec.kw is None:
        return share, {e: storage_kw_for_pv(pv[e]) for e in placed}
    rng = variant_rng(seed, net, k, "storage_size", attempt)
    sizes = {c.element: float(spec.kw.sample(rng)) for c in targets.customers}
    return share, {e: sizes[e] for e in placed}


def _per_customer(
    spec: ValueSpec | None,
    placed: dict[str, float],
    stream: str,
    targets: VariantTargets,
    seed: int,
    net: int,
    k: int,
    attempt: int,
) -> dict[str, float]:
    """One draw of ``spec`` per customer from ``stream``, whatever the placement, kept for the
    ``placed`` units; nothing drawn for a fixed spec (or none) or without units."""
    if spec is None or isinstance(spec, Fixed) or not placed:
        return {}
    rng = variant_rng(seed, net, k, stream, attempt)
    draws = [float(spec.sample(rng)) for _ in targets.customers]
    kept = zip(targets.customers, draws, strict=True)
    return {c.element: v for c, v in kept if c.element in placed}


_Units = tuple[float, dict[str, float], dict[str, float], dict[str, float], dict[str, float]]


def _pv(
    der: PV | None, targets: VariantTargets, seed: int, net: int, k: int, attempt: int
) -> _Units:
    """The PV units (:func:`_inverter_units`, streams ``der_*``)."""
    if der is None:
        return 0.0, {}, {}, {}, {}
    return _inverter_units(der, der.kwp, "der", targets, seed, net, k, attempt)


def _inverter_units(
    der: PV | Wind,
    size: ValueSpec,
    stream: str,
    targets: VariantTargets,
    seed: int,
    net: int,
    k: int,
    attempt: int,
) -> _Units:
    """Penetration, then one uniform draw and one ``size`` per customer whatever the
    penetration: a customer with a unit at one penetration has it, with the same size, at every
    higher one; then the drawn power factors and reactive limits, one per customer. Each from its
    own stream, ``<stream>_placement``, ``<stream>_size``, ..."""
    if der.penetration == _NO_PV or not targets.customers:
        return 0.0, {}, {}, {}, {}
    rng = variant_rng(seed, net, k, f"{stream}_placement", attempt)
    rho = float(der.penetration.sample(rng))
    chosen = rng.random(len(targets.customers)) < rho
    rng = variant_rng(seed, net, k, f"{stream}_size", attempt)
    sizes = [float(size.sample(rng)) for _ in targets.customers]
    kw = {c.element: s for c, s, on in zip(targets.customers, sizes, chosen, strict=True) if on}
    drawn: list[dict[str, float]] = []
    for spec, name in (
        (der.power_factor, "power_factor"),
        (der.reactive_fraction, "reactive_fraction"),
        (der.reactive_threshold, "reactive_threshold"),
    ):
        values: dict[str, float] = {}
        if not isinstance(spec, Fixed):
            rng = variant_rng(seed, net, k, f"{stream}_{name}", attempt)
            draws = [float(spec.sample(rng)) for _ in targets.customers]
            values = {
                c.element: v
                for c, v, on in zip(targets.customers, draws, chosen, strict=True)
                if on
            }
        drawn.append(values)
    return rho, kw, drawn[0], drawn[1], drawn[2]


def edit_script(
    p: Perturbation, targets: VariantTargets, window: tuple[float, float] = (0.6, 1.5)
) -> list[str]:
    """OpenDSS commands realising ``p``: lines, grounding points, added earth electrodes, loads
    (phase moves, then ZIP models), PV units, wind units, storage units, then dispatchable
    generators (on their customer's nodes, after its phase move; output set per scenario;
    constant power within the load window ``window``, pu), each in name order; then the source's
    impedance; then the topology edits."""
    script = []
    for t in targets.lines:
        alpha = p.feeder_length * p.line_length.get(t.element, 1.0)
        beta = p.neutral_impedance.get(t.element)
        if beta is not None:
            d = _neutral_scaling(t, beta)
            script.append(
                f"Edit {t.element} rmatrix={lower_triangle_str(t.r * d)} "
                f"xmatrix={lower_triangle_str(t.x * d)} cmatrix={lower_triangle_str(t.c)} "
                f"units={t.units} length={t.length * alpha!r}"
            )
        elif alpha != 1.0 or t.element in p.line_length:
            script.append(f"Edit {t.element} length={t.length * alpha!r}")
    for g in targets.groundings:
        if g.key in p.grounding_ohm:
            script.append(f"{g.command}{p.grounding_ohm[g.key]!r}")
    for n in targets.neutrals:
        if n.element in p.earthing_ohm:
            bus = n.node.rsplit(".", 1)[0]
            script.append(
                f"New {n.element} phases=1 bus1={n.node} bus2={bus}.0 "
                f"R={p.earthing_ohm[n.element]!r} X=0"
            )
    for load in targets.loads:
        if load.element in p.phases:
            script.append(f"Edit {load.element} bus1={p.phases[load.element][1]}")
    for c in targets.customers:
        if c.element in p.load_zip:
            zipv = " ".join(repr(w) for w in (*p.load_zip[c.element], 0.0))
            script.append(f"Edit {c.element} model=8 zipv=[{zipv}]")
    for prefix, placed in placed_units(p):
        for c in targets.customers:
            if c.element in placed:
                bus1 = p.phases[c.element][1] if c.element in p.phases else c.bus1
                script.append(
                    f"New {generator_name(prefix, c.element)} bus1={bus1} phases={c.phases} "
                    f"kV={c.kv!r} conn={c.conn} kW=0 kvar=0 model=1 vminpu={window[0]!r} "
                    f"vmaxpu={window[1]!r}"
                )
    if p.source_impedance != 1.0:
        if targets.source is None:
            raise ValueError("a source impedance factor needs the targets' source")
        script.append(targets.source.edit(p.source_impedance))
    for name in p.topology_closed:
        script += [f"Close {name} term=1", f"Close {name} term=2"]
    script += [f"Open {name} term=1" for name in p.topology_opened]
    return script


def check_edits(p: Perturbation, targets: VariantTargets, model: ElectricalModel) -> float:
    """Largest deviation of a line Yprim of ``model`` from the one ``p`` predicts, relative to
    its largest entry (round-off: ~1e-15); a line the topology opens is read back instead
    (``variants.generate.readback_mismatches``)."""
    yprims = {e.name: e.yprim for e in model.elements}
    worst = 0.0
    for t in targets.lines:
        if t.element in p.topology_opened:
            continue
        actual = yprims.get(t.element)
        if actual is None:
            return math.inf
        alpha = p.feeder_length * p.line_length.get(t.element, 1.0)
        beta = p.neutral_impedance.get(t.element)
        z, shunt = _pi_blocks(t.yprim)
        if beta is not None:
            z = z * _neutral_scaling(t, beta)
        expected = _pi_yprim(alpha * z, alpha * shunt)
        worst = max(worst, float(np.abs(actual - expected).max() / np.abs(expected).max()))
    return worst


def _neutral_scaling(t: LineTarget, beta: float) -> np.ndarray:
    d = np.ones(t.r.shape[0])
    d[list(t.neutral)] = math.sqrt(beta)
    return np.outer(d, d)


def _pi_blocks(y: ComplexMatrix) -> tuple[ComplexMatrix, ComplexMatrix]:
    n = y.shape[0] // 2
    y_ft = y[:n, n:]
    return np.asarray(np.linalg.inv(-y_ft), dtype=np.complex128), y[:n, :n] + y_ft


def _pi_yprim(z: ComplexMatrix, shunt: ComplexMatrix) -> ComplexMatrix:
    ys = np.asarray(np.linalg.inv(z), dtype=np.complex128)
    return np.block([[ys + shunt, -ys], [-ys, ys + shunt]])
