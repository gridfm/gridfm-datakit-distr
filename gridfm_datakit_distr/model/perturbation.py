"""The sampled perturbation of a variant attempt: pure data and its JSON record.

:class:`Perturbation` lives in ``model/`` (stdlib only, no engine, no internal imports) so the
engine-free packages can use it without importing ``variants/``, which pulls in the OpenDSS engine
through ``variants.targets``: ``validate/closed_loop.py`` reads a stored dataset's perturbation
back to rebuild the PV units, and ``scenarios/der.py`` builds the units from it.
``variants/perturbation.py`` re-exports the class and adds the sampling that draws it and the
OpenDSS edit script that realises it.

The record groups its quantities into cohesive frozen sections — :class:`LinesSection`,
:class:`GroundingSection`, :class:`LoadsSection` and one section per DER kind (:class:`PVSection`,
:class:`WindSection`, :class:`StorageSection`, :class:`DGSection`, in
:data:`~gridfm_datakit_distr.model.units.DER_ORDER` order), plus :class:`TopologySection` — instead
of one flat list of fields. The flat field names of the old layout remain readable as properties
and accepted as constructor keywords (mapped into their section), so existing callers — including
``dataclasses.replace`` with the old names — keep working unchanged.

The JSON record is the ``perturbation`` column of ``variants.parquet``: :meth:`Perturbation.to_json`
writes the drawn quantities only (empty mappings are omitted; a scalar is omitted when it holds its
default *and* was not drawn), :meth:`Perturbation.from_json` reads them back, defaulting what is
absent. The round trip is lossless: a scalar explicitly drawn at its default value (say a feeder
factor of exactly 1.0, or a penetration of exactly 0.0) is written all the same — :attr:`drawn`
records which scalars were drawn — so a drawn default stays distinguishable from one not drawn.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Any


@dataclass(frozen=True, slots=True, kw_only=True)
class LinesSection:
    """The perturbation of the lines: their lengths and neutral impedances."""

    line_length: dict[str, float] = field(default_factory=dict)
    """Line -> length factor (times :attr:`feeder_length`)."""
    feeder_length: float = 1.0
    """Factor on every line's length (1: not drawn)."""
    neutral_impedance: dict[str, float] = field(default_factory=dict)
    """Line -> neutral impedance factor."""


@dataclass(frozen=True, slots=True, kw_only=True)
class GroundingSection:
    """The perturbation of the grounding: resistances, added electrodes, the source's impedance."""

    grounding_ohm: dict[str, float] = field(default_factory=dict)
    """Grounding point -> resistance (ohm)."""
    earthing_share: float = 0.0
    """Drawn share of the neutral nodes with an added electrode."""
    earthing_ohm: dict[str, float] = field(default_factory=dict)
    """Added electrode (``Reactor.pme_<bus>_<node>``) -> resistance (ohm)."""
    source_impedance: float = 1.0
    """Factor on the source's impedance (1: not drawn)."""


@dataclass(frozen=True, slots=True, kw_only=True)
class LoadsSection:
    """The perturbation of the loads: phase reallocation, the load level, the ZIP weights."""

    phases: dict[str, tuple[str, str]] = field(default_factory=dict)
    """Load -> (old bus1, new bus1)."""
    variant_scale: float = 1.0
    """Load level ``L``: factor on every nominal load of the variant (1: not drawn)."""
    load_zip: dict[str, tuple[float, float, float, float, float, float]] = field(
        default_factory=dict
    )
    """Customer load -> its ZIP weights ``(z_p, i_p, p_p, z_q, i_q, p_q)``; empty: constant
    power."""


@dataclass(frozen=True, slots=True, kw_only=True)
class PVSection:
    """The drawn PV units of the variant."""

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
    pv_latitude: float | None = None
    """Latitude of the variant's PV units (degrees north); None: no ``pv`` config."""
    pv_trip: tuple[float, float] | None = None
    """Over- and under-voltage trip thresholds of the variant's PV units (pu of nominal);
    None: no trip."""


@dataclass(frozen=True, slots=True, kw_only=True)
class WindSection:
    """The drawn wind units of the variant."""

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


@dataclass(frozen=True, slots=True, kw_only=True)
class StorageSection:
    """The drawn storage units of the variant."""

    storage_share: float = 0.0
    """Drawn share of the PV customers with a storage unit."""
    storage_kw: dict[str, float] = field(default_factory=dict)
    """Customer load -> power rating of its storage unit (kW)."""
    storage_reactive_fraction: dict[str, float] = field(default_factory=dict)
    """Customer load -> reactive limit of its storage unit in the OPF (fraction of the inverter
    rating), when drawn."""


@dataclass(frozen=True, slots=True, kw_only=True)
class DGSection:
    """The dispatchable generators of the variant (not drawn: the network's)."""

    dg_kw: dict[str, float] = field(default_factory=dict)
    """Customer load -> capacity ``P^max`` of its dispatchable generator (kW), not drawn: the
    network's."""
    dg_reactive_fraction: dict[str, float] = field(default_factory=dict)
    """Customer load -> reactive limit of its dispatchable generator in the OPF (fraction of its
    rating), when drawn."""


@dataclass(frozen=True, slots=True, kw_only=True)
class TopologySection:
    """The topology edits of the variant."""

    topology_closed: tuple[str, ...] = ()
    """Open switches the topology edits close, in name order."""
    topology_opened: tuple[str, ...] = ()
    """Closed lines and switches the topology edits open, in name order."""


_SECTION_CLASSES: dict[str, Any] = {
    "lines": LinesSection,
    "grounding": GroundingSection,
    "loads": LoadsSection,
    "pv": PVSection,
    "wind": WindSection,
    "storage": StorageSection,
    "dg": DGSection,
    "topology": TopologySection,
}
"""The sections of :class:`Perturbation`, in their field order, with their classes."""

_LEGACY_SECTION: dict[str, str] = {
    name: section for section, cls in _SECTION_CLASSES.items() for name in cls.__dataclass_fields__
}
"""The flat field name of the old layout -> the section that holds it (the names are unchanged
inside the sections, so the map is name -> section)."""

_SCALAR_DEFAULTS: dict[str, float] = {
    "feeder_length": 1.0,
    "earthing_share": 0.0,
    "source_impedance": 1.0,
    "variant_scale": 1.0,
    "pv_penetration": 0.0,
    "wind_penetration": 0.0,
    "storage_share": 0.0,
}
"""The scalars :meth:`Perturbation.to_json` can omit, with their defaults: a key is written when
the value differs from the default *or* the scalar was drawn (:attr:`Perturbation.drawn`)."""


@dataclass(frozen=True, slots=True, init=False)
class Perturbation:
    """The sampled parameters of one attempt at a variant, grouped into sections.

    The constructor accepts the sections (keyword-only) and, for backward compatibility, the flat
    field names of the old layout as keywords — they are mapped into their section, which also
    keeps ``dataclasses.replace(p, <old name>=...)`` working. ``attempt`` may be positional.
    """

    attempt: int
    lines: LinesSection
    grounding: GroundingSection
    loads: LoadsSection
    pv: PVSection
    wind: WindSection
    storage: StorageSection
    dg: DGSection
    topology: TopologySection
    drawn: frozenset[str] = field(default=frozenset(), compare=False, repr=False)
    """The flat names of the scalars explicitly drawn (not left at their default): their JSON keys
    are written even at the default value, so a drawn 0.0 or 1.0 survives the round trip.
    Excluded from equality: two perturbations with the same values are the same perturbation."""

    def __init__(
        self,
        attempt: int = 0,
        *,
        lines: LinesSection | None = None,
        grounding: GroundingSection | None = None,
        loads: LoadsSection | None = None,
        pv: PVSection | None = None,
        wind: WindSection | None = None,
        storage: StorageSection | None = None,
        dg: DGSection | None = None,
        topology: TopologySection | None = None,
        drawn: frozenset[str] = frozenset(),
        **flat: Any,
    ) -> None:
        sections: dict[str, Any] = {
            "lines": lines,
            "grounding": grounding,
            "loads": loads,
            "pv": pv,
            "wind": wind,
            "storage": storage,
            "dg": dg,
            "topology": topology,
        }
        per_section: dict[str, dict[str, Any]] = {name: {} for name in _SECTION_CLASSES}
        for key in list(flat):
            section = _LEGACY_SECTION.get(key)
            if section is None:
                raise TypeError(f"unexpected keyword argument {key!r}")
            per_section[section][key] = flat.pop(key)
        for name, cls in _SECTION_CLASSES.items():
            base, sub = sections[name], per_section[name]
            if base is None:
                value = cls(**sub)
            elif sub:
                value = replace(base, **sub)
            else:
                value = base
            object.__setattr__(self, name, value)
        object.__setattr__(self, "attempt", attempt)
        object.__setattr__(self, "drawn", drawn)

    # -------------------------------------------------------------- flat compat view
    # The old flat field names, as read-only properties delegating to the sections. Kept so
    # existing readers (and ``dataclasses.replace`` via the constructor above) are unaffected.

    @property
    def line_length(self) -> dict[str, float]:
        return self.lines.line_length

    @property
    def feeder_length(self) -> float:
        return self.lines.feeder_length

    @property
    def neutral_impedance(self) -> dict[str, float]:
        return self.lines.neutral_impedance

    @property
    def grounding_ohm(self) -> dict[str, float]:
        return self.grounding.grounding_ohm

    @property
    def earthing_share(self) -> float:
        return self.grounding.earthing_share

    @property
    def earthing_ohm(self) -> dict[str, float]:
        return self.grounding.earthing_ohm

    @property
    def source_impedance(self) -> float:
        return self.grounding.source_impedance

    @property
    def phases(self) -> dict[str, tuple[str, str]]:
        return self.loads.phases

    @property
    def variant_scale(self) -> float:
        return self.loads.variant_scale

    @property
    def load_zip(self) -> dict[str, tuple[float, float, float, float, float, float]]:
        return self.loads.load_zip

    @property
    def pv_penetration(self) -> float:
        return self.pv.pv_penetration

    @property
    def pv_kwp(self) -> dict[str, float]:
        return self.pv.pv_kwp

    @property
    def pv_power_factor(self) -> dict[str, float]:
        return self.pv.pv_power_factor

    @property
    def pv_reactive_fraction(self) -> dict[str, float]:
        return self.pv.pv_reactive_fraction

    @property
    def pv_reactive_threshold(self) -> dict[str, float]:
        return self.pv.pv_reactive_threshold

    @property
    def pv_latitude(self) -> float | None:
        return self.pv.pv_latitude

    @property
    def pv_trip(self) -> tuple[float, float] | None:
        return self.pv.pv_trip

    @property
    def wind_penetration(self) -> float:
        return self.wind.wind_penetration

    @property
    def wind_kw(self) -> dict[str, float]:
        return self.wind.wind_kw

    @property
    def wind_power_factor(self) -> dict[str, float]:
        return self.wind.wind_power_factor

    @property
    def wind_reactive_fraction(self) -> dict[str, float]:
        return self.wind.wind_reactive_fraction

    @property
    def wind_reactive_threshold(self) -> dict[str, float]:
        return self.wind.wind_reactive_threshold

    @property
    def storage_share(self) -> float:
        return self.storage.storage_share

    @property
    def storage_kw(self) -> dict[str, float]:
        return self.storage.storage_kw

    @property
    def storage_reactive_fraction(self) -> dict[str, float]:
        return self.storage.storage_reactive_fraction

    @property
    def dg_kw(self) -> dict[str, float]:
        return self.dg.dg_kw

    @property
    def dg_reactive_fraction(self) -> dict[str, float]:
        return self.dg.dg_reactive_fraction

    @property
    def topology_closed(self) -> tuple[str, ...]:
        return self.topology.topology_closed

    @property
    def topology_opened(self) -> tuple[str, ...]:
        return self.topology.topology_opened

    # -------------------------------------------------------------- JSON record

    def to_json(self) -> str:
        """The ``perturbation`` column of ``variants.parquet``: the drawn quantities only. Empty
        mappings are omitted; a scalar of :data:`_SCALAR_DEFAULTS` is omitted when it holds its
        default and was not drawn — a drawn default (0.0, 1.0) is written all the same."""
        data: dict[str, object] = {"attempt": self.attempt}
        for key, values in (
            ("line_length_scale", self.lines.line_length),
            ("neutral_impedance_scale", self.lines.neutral_impedance),
            ("grounding_resistance_ohm", self.grounding.grounding_ohm),
            ("neutral_earthing_ohm", self.grounding.earthing_ohm),
            ("phase_reallocation", {k: list(v) for k, v in self.loads.phases.items()}),
            ("pv_kwp", self.pv.pv_kwp),
            ("pv_power_factor", self.pv.pv_power_factor),
            ("pv_reactive_fraction", self.pv.pv_reactive_fraction),
            ("pv_reactive_threshold", self.pv.pv_reactive_threshold),
            ("wind_kw", self.wind.wind_kw),
            ("wind_power_factor", self.wind.wind_power_factor),
            ("wind_reactive_fraction", self.wind.wind_reactive_fraction),
            ("wind_reactive_threshold", self.wind.wind_reactive_threshold),
            ("storage_kw", self.storage.storage_kw),
            ("storage_reactive_fraction", self.storage.storage_reactive_fraction),
            ("dg_kw", self.dg.dg_kw),
            ("dg_reactive_fraction", self.dg.dg_reactive_fraction),
            ("load_zip", {k: list(v) for k, v in self.loads.load_zip.items()}),
        ):
            if values:
                data[key] = values
        for key, name, value in (
            ("feeder_length_scale", "feeder_length", self.lines.feeder_length),
            ("neutral_earthing_share", "earthing_share", self.grounding.earthing_share),
            ("source_impedance_scale", "source_impedance", self.grounding.source_impedance),
            ("variant_scale", "variant_scale", self.loads.variant_scale),
            ("pv_penetration", "pv_penetration", self.pv.pv_penetration),
            ("wind_penetration", "wind_penetration", self.wind.wind_penetration),
            ("storage_share", "storage_share", self.storage.storage_share),
        ):
            if value != _SCALAR_DEFAULTS[name] or name in self.drawn:
                data[key] = value
        if self.pv.pv_latitude is not None:
            data["pv_latitude_deg"] = self.pv.pv_latitude
        if self.pv.pv_trip is not None:
            data["pv_trip"] = {"ov_pu": self.pv.pv_trip[0], "uv_pu": self.pv.pv_trip[1]}
        if self.topology.topology_closed or self.topology.topology_opened:
            data["topology"] = {
                "closed": list(self.topology.topology_closed),
                "opened": list(self.topology.topology_opened),
            }
        return json.dumps(data, sort_keys=True)

    @classmethod
    def from_json(cls, data: str) -> Perturbation:
        """The perturbation of a :meth:`to_json` payload (the ``perturbation`` column of
        ``variants.parquet``). Keys ``to_json`` omits — empty mappings and scalars at their
        default that were not drawn — take their field defaults; a scalar key that is present
        marks its scalar as drawn (:attr:`drawn`), so the round trip is lossless. JSON arrays
        become the tuples the fields hold."""
        raw: dict[str, object] = json.loads(data)
        trip = raw.get("pv_trip")
        pv_trip = (float(trip["ov_pu"]), float(trip["uv_pu"])) if isinstance(trip, dict) else None
        topology = raw.get("topology")
        closed: tuple[str, ...] = ()
        opened: tuple[str, ...] = ()
        if isinstance(topology, dict):
            closed = tuple(str(name) for name in topology.get("closed", ()))
            opened = tuple(str(name) for name in topology.get("opened", ()))
        attempt = raw.get("attempt")
        drawn: set[str] = set()
        return cls(
            attempt=int(attempt) if isinstance(attempt, (int, float)) else 0,
            lines=LinesSection(
                line_length=_floats(raw, "line_length_scale"),
                feeder_length=_drawn_number(
                    raw, "feeder_length_scale", "feeder_length", 1.0, drawn
                ),
                neutral_impedance=_floats(raw, "neutral_impedance_scale"),
            ),
            grounding=GroundingSection(
                grounding_ohm=_floats(raw, "grounding_resistance_ohm"),
                earthing_share=_drawn_number(
                    raw, "neutral_earthing_share", "earthing_share", 0.0, drawn
                ),
                earthing_ohm=_floats(raw, "neutral_earthing_ohm"),
                source_impedance=_drawn_number(
                    raw, "source_impedance_scale", "source_impedance", 1.0, drawn
                ),
            ),
            loads=LoadsSection(
                phases=_pairs(raw, "phase_reallocation"),
                variant_scale=_drawn_number(raw, "variant_scale", "variant_scale", 1.0, drawn),
                load_zip=_zip_weights(raw),
            ),
            pv=PVSection(
                pv_penetration=_drawn_number(raw, "pv_penetration", "pv_penetration", 0.0, drawn),
                pv_kwp=_floats(raw, "pv_kwp"),
                pv_power_factor=_floats(raw, "pv_power_factor"),
                pv_reactive_fraction=_floats(raw, "pv_reactive_fraction"),
                pv_reactive_threshold=_floats(raw, "pv_reactive_threshold"),
                pv_latitude=_optional_number(raw, "pv_latitude_deg"),
                pv_trip=pv_trip,
            ),
            wind=WindSection(
                wind_penetration=_drawn_number(
                    raw, "wind_penetration", "wind_penetration", 0.0, drawn
                ),
                wind_kw=_floats(raw, "wind_kw"),
                wind_power_factor=_floats(raw, "wind_power_factor"),
                wind_reactive_fraction=_floats(raw, "wind_reactive_fraction"),
                wind_reactive_threshold=_floats(raw, "wind_reactive_threshold"),
            ),
            storage=StorageSection(
                storage_share=_drawn_number(raw, "storage_share", "storage_share", 0.0, drawn),
                storage_kw=_floats(raw, "storage_kw"),
                storage_reactive_fraction=_floats(raw, "storage_reactive_fraction"),
            ),
            dg=DGSection(
                dg_kw=_floats(raw, "dg_kw"),
                dg_reactive_fraction=_floats(raw, "dg_reactive_fraction"),
            ),
            topology=TopologySection(topology_closed=closed, topology_opened=opened),
            drawn=frozenset(drawn),
        )


def _floats(raw: dict[str, object], key: str) -> dict[str, float]:
    """The string -> float mapping at ``key``; empty when absent or not an object."""
    value = raw.get(key)
    if not isinstance(value, dict):
        return {}
    return {str(k): float(v) for k, v in value.items()}


def _pairs(raw: dict[str, object], key: str) -> dict[str, tuple[str, str]]:
    """The string -> (old, new) mapping at ``key`` (``phase_reallocation``); empty when absent."""
    value = raw.get(key)
    if not isinstance(value, dict):
        return {}
    return {str(k): (str(v[0]), str(v[1])) for k, v in value.items()}


def _zip_weights(
    raw: dict[str, object],
) -> dict[str, tuple[float, float, float, float, float, float]]:
    """The customer -> ``(z_p, i_p, p_p, z_q, i_q, p_q)`` mapping at ``load_zip``; empty when
    absent."""
    value = raw.get("load_zip")
    if not isinstance(value, dict):
        return {}
    return {
        str(k): (float(v[0]), float(v[1]), float(v[2]), float(v[3]), float(v[4]), float(v[5]))
        for k, v in value.items()
    }


def _drawn_number(
    raw: dict[str, object], key: str, name: str, default: float, drawn: set[str]
) -> float:
    """The float at ``key``, else ``default``; a present key marks the scalar ``name`` as drawn
    (a key :meth:`Perturbation.to_json` writes even at the default value)."""
    value = raw.get(key)
    if isinstance(value, (int, float)):
        drawn.add(name)
        return float(value)
    return default


def _optional_number(raw: dict[str, object], key: str) -> float | None:
    """The float at ``key``, else None (a key :meth:`Perturbation.to_json` omits)."""
    value = raw.get(key)
    return float(value) if isinstance(value, (int, float)) else None
