"""The sampled perturbation of a variant attempt: pure data and its JSON record.

:class:`Perturbation` lives in ``model/`` (stdlib only, no engine, no internal imports) so the
engine-free packages can use it without importing ``variants/``, which pulls in the OpenDSS engine
through ``variants.targets``: ``validate/closed_loop.py`` reads a stored dataset's perturbation
back to rebuild the PV units, and ``scenarios/der.py`` builds the units from it.
``variants/perturbation.py`` re-exports the class and adds the sampling that draws it and the
OpenDSS edit script that realises it.

The JSON record is the ``perturbation`` column of ``variants.parquet``: :meth:`Perturbation.to_json`
writes the drawn quantities only (empty mappings and default scalars are omitted),
:meth:`Perturbation.from_json` reads them back, defaulting what is absent — the round trip
preserves every value, though a drawn default (say a feeder factor of exactly 1.0) is
indistinguishable from one not drawn.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field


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

    @classmethod
    def from_json(cls, data: str) -> Perturbation:
        """The perturbation of a :meth:`to_json` payload (the ``perturbation`` column of
        ``variants.parquet``). Keys ``to_json`` omits — empty mappings, default scalars — take
        their field defaults; JSON arrays become the tuples the fields hold."""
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
        return cls(
            attempt=int(attempt) if isinstance(attempt, (int, float)) else 0,
            line_length=_floats(raw, "line_length_scale"),
            feeder_length=_number(raw, "feeder_length_scale", 1.0),
            neutral_impedance=_floats(raw, "neutral_impedance_scale"),
            grounding_ohm=_floats(raw, "grounding_resistance_ohm"),
            earthing_share=_number(raw, "neutral_earthing_share", 0.0),
            earthing_ohm=_floats(raw, "neutral_earthing_ohm"),
            phases=_pairs(raw, "phase_reallocation"),
            pv_penetration=_number(raw, "pv_penetration", 0.0),
            pv_kwp=_floats(raw, "pv_kwp"),
            pv_power_factor=_floats(raw, "pv_power_factor"),
            pv_reactive_fraction=_floats(raw, "pv_reactive_fraction"),
            pv_reactive_threshold=_floats(raw, "pv_reactive_threshold"),
            wind_penetration=_number(raw, "wind_penetration", 0.0),
            wind_kw=_floats(raw, "wind_kw"),
            wind_power_factor=_floats(raw, "wind_power_factor"),
            wind_reactive_fraction=_floats(raw, "wind_reactive_fraction"),
            wind_reactive_threshold=_floats(raw, "wind_reactive_threshold"),
            storage_share=_number(raw, "storage_share", 0.0),
            storage_kw=_floats(raw, "storage_kw"),
            storage_reactive_fraction=_floats(raw, "storage_reactive_fraction"),
            dg_kw=_floats(raw, "dg_kw"),
            dg_reactive_fraction=_floats(raw, "dg_reactive_fraction"),
            source_impedance=_number(raw, "source_impedance_scale", 1.0),
            variant_scale=_number(raw, "variant_scale", 1.0),
            pv_latitude=_optional_number(raw, "pv_latitude_deg"),
            pv_trip=pv_trip,
            topology_closed=closed,
            topology_opened=opened,
            load_zip=_zip_weights(raw),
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


def _number(raw: dict[str, object], key: str, default: float) -> float:
    """The float at ``key``, else ``default`` (a key :meth:`Perturbation.to_json` omits)."""
    value = raw.get(key)
    return float(value) if isinstance(value, (int, float)) else default


def _optional_number(raw: dict[str, object], key: str) -> float | None:
    """The float at ``key``, else None (a key :meth:`Perturbation.to_json` omits)."""
    value = raw.get(key)
    return float(value) if isinstance(value, (int, float)) else None
