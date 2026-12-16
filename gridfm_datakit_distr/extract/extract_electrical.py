"""Electrical-layer extractor: compiled OpenDSS circuit → :class:`ElectricalModel`.

Everything is read back from the engine API after compilation; the API facts relied on were
confirmed by experiment.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.model.classes import (
    CONTROL_CLASSES,
    LINE_CLASSES,
    PC_CLASSES,
    PD_CLASSES,
    SOURCE_CLASSES,
)
from gridfm_datakit_distr.model.electrical import GROUND, ZIP, ElectricalModel, Element, Node
from gridfm_datakit_distr.model.ground import ground_admittance_of
from gridfm_datakit_distr.model.units import load_v_rated
from gridfm_datakit_distr.normalize.phases import PhaseError, conductor_labels

log = logging.getLogger(__name__)

GROUNDING_MIN_S = 1e-3
"""A neutral node is grounded if its admittance to ground is at least this (S): 1 kOhm or less.
Anti-float shunts (~1e-6 S) and cable charging of LV feeders stay well below."""


class ExtractionError(RuntimeError):
    """The compiled circuit cannot be represented by the electrical model."""


class UnsupportedElementError(ExtractionError):
    """Enabled elements of classes the model does not support."""

    def __init__(self, names: list[str]) -> None:
        self.names = names
        super().__init__(f"{len(names)} enabled elements of unsupported classes: {names[:10]}")


@dataclass(frozen=True, slots=True)
class _Raw:
    """What the engine says about one element."""

    name: str
    element_class: str
    buses: list[str]
    node_order: list[int]
    n_terminals: int
    n_conductors: int


def _enabled_pd_names(ctx: DssContext) -> set[str]:
    """Lower-case names from ``First/NextPDElement``, which skips disabled elements."""
    api = ctx.api
    names = set()
    i = api.Circuit.FirstPDElement()
    while i > 0:
        names.add(str(api.CktElement.Name()).lower())
        i = api.Circuit.NextPDElement()
    return names


def _raw_elements(ctx: DssContext) -> tuple[list[_Raw], list[str]]:
    """Enabled elements as the engine reports them, and the names of the disabled ones.

    ``NodeOrder()`` of a disabled element raises (#15013, nodes not initialised), so disabled
    elements have no reliable terminal map and are left out of the electrical model.
    """
    api = ctx.api
    enabled: list[_Raw] = []
    disabled: list[str] = []
    for name in api.Circuit.AllElementNames():
        ctx.activate_element(name)
        ce = api.CktElement
        element_class = name.split(".", 1)[0].lower()
        with ctx.engine_call(f"read {name}"):
            if not ce.Enabled():
                disabled.append(str(ce.Name()))
                continue
            enabled.append(
                _Raw(
                    name=str(ce.Name()),
                    element_class=element_class,
                    buses=[b.split(".")[0].lower() for b in ce.BusNames()],
                    node_order=[int(k) for k in ce.NodeOrder()],
                    n_terminals=int(ce.NumTerminals()),
                    n_conductors=int(ce.NumConductors()),
                )
            )
    return enabled, disabled


def disabled_elements(ctx: DssContext) -> list[str]:
    """Names of the disabled elements of the compiled circuit (left out of the model)."""
    api = ctx.api
    names = []
    for name in api.Circuit.AllElementNames():
        ctx.activate_element(name)
        with ctx.engine_call(f"CktElement.Enabled {name}"):
            if not api.CktElement.Enabled():
                names.append(str(api.CktElement.Name()))
    return names


def _kv_bases(ctx: DssContext, names: list[str]) -> list[float]:
    """``Bus.kVBase`` (kV line-to-neutral) of the bus of every ``bus.k`` node name."""
    api = ctx.api
    by_bus: dict[str, float] = {}
    for name in names:
        bus = name.rpartition(".")[0]
        if bus not in by_bus:
            api.Circuit.SetActiveBus(bus)
            by_bus[bus] = float(api.Bus.kVBase())
    return [by_bus[name.rpartition(".")[0]] for name in names]


ZIP_MODEL = 8
"""OpenDSS load model ``ZIPV``."""


def unit_data(ctx: DssContext) -> tuple[dict[str, ZIP], dict[str, tuple[int, bool]]]:
    """By lower-case full name: the :class:`ZIP` of every enabled load of model ``ZIPV`` (8), its
    first six ``ZIPV`` and OpenDSS's ``VBase`` (:func:`load_v_rated`); and the ``Phases`` and
    ``IsDelta`` of every enabled load, generator, PV system and storage unit, which with the node
    order give its branches (:func:`~gridfm_datakit_distr.model.pairs.unit_branches`; a PV
    system's or storage unit's ``phases`` and ``conn``, 1 for delta, from the engine's C-API: their
    interfaces have neither). A cut-off (``ZIPV[7] > 0``) raises: the model has no counterpart for
    it."""
    api = ctx.api
    zips: dict[str, ZIP] = {}
    connections: dict[str, tuple[int, bool]] = {}
    with ctx.engine_call("Loads and Generators"):
        i = api.Loads.First()
        while i > 0:
            name = f"load.{str(api.Loads.Name()).lower()}"
            phases, delta = int(api.Loads.Phases()), bool(api.Loads.IsDelta())
            connections[name] = (phases, delta)
            if int(api.Loads.Model()) == ZIP_MODEL:
                zipv = [float(x) for x in api.Loads.ZipV()]
                if len(zipv) != 7 or zipv[6] != 0.0:
                    raise ExtractionError(f"{name}: ZIPV {zipv} needs 7 values, cut-off 0")
                zips[name] = ZIP(load_v_rated(float(api.Loads.kV()), phases, delta), *zipv[:6])
            i = api.Loads.Next()
        i = api.Generators.First()
        while i > 0:
            name = f"generator.{str(api.Generators.Name()).lower()}"
            connections[name] = (int(api.Generators.Phases()), bool(api.Generators.IsDelta()))
            i = api.Generators.Next()
    for cls in ("PVSystem", "Storage"):
        found = zip(ctx.enabled_names(cls), ctx.enabled_ints(cls, "phases"),
                    ctx.enabled_ints(cls, "conn"), strict=True)  # fmt: skip
        connections.update({name.lower(): (int(n), int(c) == 1) for name, n, c in found})
    return zips, connections


def unit_models(ctx: DssContext) -> dict[str, tuple[int, bool]]:
    """By lower-case full name: the OpenDSS ``model`` and ``balanced`` of every enabled
    generator, PV system and storage unit, from the engine's C-API (the ``PVsystems`` and
    ``Storages`` interfaces lack them). The power a unit draws splits equally over its branches
    only at ``model=1`` (constant power) and ``balanced=no``: on PV systems and storage units of
    every connection (``tests/test_unit_connections.py``) the equal shares give the engine's
    terminal currents within 4e-10; on its three-phase wye PV system ``balanced=yes`` moved them
    by 8 %, ``model=2`` by 23 %."""
    models: dict[str, tuple[int, bool]] = {}
    for cls in ("Generator", "PVSystem", "Storage"):
        found = zip(ctx.enabled_names(cls), ctx.enabled_ints(cls, "model"),
                    ctx.enabled_ints(cls, "balanced"), strict=True)  # fmt: skip
        models.update({name.lower(): (int(m), int(b) != 0) for name, m, b in found})
    return models


def load_zips(ctx: DssContext) -> dict[str, ZIP]:
    """Release 2.2.0's helper: the ZIP of :func:`unit_data` alone."""
    return unit_data(ctx)[0]


def _terminals(raw: _Raw, index: dict[str, int]) -> list[list[int]]:
    terminals = []
    for t in range(raw.n_terminals):
        positions = raw.node_order[t * raw.n_conductors : (t + 1) * raw.n_conductors]
        nodes = []
        for k in positions:
            if k == 0:
                nodes.append(GROUND)
                continue
            name = f"{raw.buses[t]}.{k}"
            if name not in index:
                raise ExtractionError(f"{raw.name}: node {name} is not in YNodeOrder")
            nodes.append(index[name])
        terminals.append(nodes)
    return terminals


def _controlled(ctx: DssContext) -> set[str]:
    """Full names (lower case) of the elements whose Yprim depends on the network state."""
    api = ctx.api
    names = set()
    i = api.RegControls.First()
    while i > 0:
        names.add(f"transformer.{api.RegControls.Transformer().lower()}")
        i = api.RegControls.Next()
    i = api.CapControls.First()
    while i > 0:
        names.add(f"capacitor.{api.CapControls.Capacitor().lower()}")
        i = api.CapControls.Next()
    return names


def _rated_linecodes(ctx: DssContext) -> set[str]:
    """LineCodes (lower case) declaring ``NormAmps`` (the JSON lists set properties only)."""
    api = ctx.api
    with ctx.engine_call("LineCode ToJSON"):
        api.Circuit.SetActiveClass("LineCode")
        codes = json.loads(api.ActiveClass.ToJSON())
    return {str(c["Name"]).lower() for c in codes if "NormAmps" in c}


def _declared_amps(ctx: DssContext, name: str, rated_codes: set[str]) -> float | None:
    """The ampacity (A) of the active line or switch ``name`` where the source declares one,
    else None.

    ``NormalAmps()`` is 400 A when nothing is declared, so the provenance is read from the JSON
    of the line, which lists the properties that were set, in order (confirmed in OpenDSS):
    with a LineCode, the linecode declares it or the line sets it after the linecode, which
    moves ``NormAmps`` out of the block ``Ratings, NormAmps, EmergAmps`` the copy puts right after
    ``LineCode`` (behind ``EmergAmps`` or another property), unless the line then sets
    ``EmergAmps`` too, right after it: then only a value other than the linecode's tells; with a
    Geometry or Spacing, the engine gives 0 when no wire declares one; otherwise the line itself
    sets ``NormAmps``.
    """
    api = ctx.api
    with ctx.engine_call(f"ToJSON {name}"):
        data = json.loads(api.Element.ToJSON())
        keys = list(data)
        amps = float(api.CktElement.NormalAmps())
        # Not api.Lines.LineCode(): activating the element leaves the engine's active Line as is.
        code = str(data.get("LineCode", "")).lower()
        code_amps = None
        if code:
            api.LineCodes.Name(code)
            code_amps = float(api.LineCodes.NormAmps())
    if "LineCode" in keys:
        after = keys[keys.index("LineCode") + 1 :]
        moved = "NormAmps" in after and any(
            k != "Ratings" for k in after[: after.index("NormAmps")]
        )
        late = moved or (code_amps is not None and amps != code_amps)
        return amps if code in rated_codes or late else None
    if "Geometry" in keys or "Spacing" in keys:
        return amps if amps > 0 else None
    return amps if "NormAmps" in keys else None


def declared_line_amps(ctx: DssContext) -> dict[str, float | None]:
    """The declared ampacity (A, or None) of every enabled line and switch, by lower-case name.

    Read before a variant's edits: an edit of the impedance matrices drops the line's LineCode,
    and with it the provenance :func:`_declared_amps` reads (the engine's 400 A default would
    then look declared). The variants never change an ampacity.
    """
    rated_codes = _rated_linecodes(ctx)
    amps: dict[str, float | None] = {}
    for name in ctx.api.Circuit.AllElementNames():
        if str(name).lower().startswith("line."):
            ctx.activate_element(name)
            if ctx.api.CktElement.Enabled():
                amps[str(name).lower()] = _declared_amps(ctx, name, rated_codes)
    return amps


def _ratings(
    ctx: DssContext,
    raw: _Raw,
    element_class: str,
    rated_codes: set[str],
    line_amps: Mapping[str, float | None] | None,
) -> tuple[float | None, float | None]:
    if element_class in LINE_CLASSES:
        if line_amps is not None and raw.name.lower() in line_amps:
            return line_amps[raw.name.lower()], None
        ctx.activate_element(raw.name)
        return _declared_amps(ctx, raw.name, rated_codes), None
    return None, None


def winding_ratings(
    ctx: DssContext, name: str, n_phases: int
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """A transformer's rating (VA) and rated coil current (A) per winding, rounded to float32 as
    stored: ``kVA`` of each ``Wdg``, and that over ``n_phases`` times the rated coil voltage,
    ``kV`` over √3 for a wye of two or three phases (OpenDSS's phase-to-phase rating), ``kV``
    otherwise (a delta coil, a single-phase winding). A rated current of 0 where ``kVA`` or ``kV``
    is not positive."""
    api = ctx.api
    api.Transformers.Name(name.split(".", 1)[1])
    va, amps = [], []
    for w in range(1, int(api.Transformers.NumWindings()) + 1):
        api.Transformers.Wdg(w)
        s = float(api.Transformers.kVA()) * 1e3
        kv = float(api.Transformers.kV()) * 1e3
        v_coil = kv / math.sqrt(3) if n_phases >= 2 and not api.Transformers.IsDelta() else kv
        va.append(float(np.float32(s)))
        amps.append(float(np.float32(s / (n_phases * v_coil))) if s > 0 and v_coil > 0 else 0.0)
    return tuple(va), tuple(amps)


def extract_electrical(
    ctx: DssContext,
    network_id: str,
    variant_id: str,
    line_amps: Mapping[str, float | None] | None = None,
) -> ElectricalModel:
    """Read the compiled circuit of ``ctx`` into an :class:`ElectricalModel`
    (:func:`extract_circuit` without the disabled elements)."""
    return extract_circuit(ctx, network_id, variant_id, line_amps)[0]


def extract_circuit(
    ctx: DssContext,
    network_id: str,
    variant_id: str,
    line_amps: Mapping[str, float | None] | None = None,
) -> tuple[ElectricalModel, tuple[str, ...]]:
    """Read the compiled circuit of ``ctx`` into an :class:`ElectricalModel`; also return the
    names of the disabled elements, left out of the model.

    ``line_amps`` (from :func:`declared_line_amps`, read before a variant's edits) gives the
    ampacity of the lines it lists; the others are read from the engine.

    Steps: nodes from ``YNodeOrder`` (labels a, b, c, n or s1, s2, n in
    split-phase zones, :func:`conductor_labels`; LN base from
    ``Bus.kVBase``), elements from ``AllElementNames`` with terminal maps from ``NodeOrder``,
    Yprims of enabled PD elements, tap dependence (RegControl transformers, CapControl
    capacitors), the ZIP of the loads of model 8 and the phases and connection of the loads,
    generators, PV systems and storage units (:func:`unit_data`), grounded neutrals
    (admittance to ground >= ``GROUNDING_MIN_S``, from the row sums of the network admittance),
    source nodes (Vsource terminal 1). Controllers and
    meters are skipped; disabled elements are left out (their terminal maps are not readable,
    see :func:`_raw_elements`); enabled elements of other classes raise
    :class:`UnsupportedElementError`.
    """
    api = ctx.api
    names = ctx.ynode_order()
    index = {name: i for i, name in enumerate(names)}
    raws, disabled = _raw_elements(ctx)
    supported = PD_CLASSES | PC_CLASSES | SOURCE_CLASSES | CONTROL_CLASSES
    unknown = sorted({r.element_class for r in raws} - supported)
    if unknown:
        raise UnsupportedElementError([r.name for r in raws if r.element_class in unknown])
    if disabled:
        log.info("left out %d disabled elements: %s", len(disabled), disabled[:10])
    kept = [r for r in raws if r.element_class in PD_CLASSES | PC_CLASSES | SOURCE_CLASSES]
    log.debug("skipped %d control/meter elements", len(raws) - len(kept))

    # Cross-check the PD classification with the engine: First/NextPDElement lists the enabled
    # PD elements.
    pd_names = {r.name.lower() for r in kept if r.element_class in PD_CLASSES}
    engine_pd = _enabled_pd_names(ctx)
    if engine_pd != pd_names:
        diff = sorted(engine_pd ^ pd_names)
        raise ExtractionError(f"PD classification differs from the engine's PD lists: {diff[:10]}")

    controlled = _controlled(ctx)
    zips, connections = unit_data(ctx)
    lines = [r.name.lower() for r in kept if r.element_class in LINE_CLASSES]
    rated_codes = (
        _rated_linecodes(ctx)
        if line_amps is None or any(name not in line_amps for name in lines)
        else set()
    )
    elements: list[Element] = []
    source_nodes: set[int] = set()
    for idx, raw in enumerate(kept):
        is_pd = raw.element_class in PD_CLASSES
        element_class = raw.element_class
        if element_class == "line":
            api.Lines.Name(raw.name.split(".", 1)[1])
            if api.Lines.IsSwitch():
                element_class = "switch"
        terminals = _terminals(raw, index)
        yprim = ctx.element_yprim(raw.name) if is_pd else None
        rating_a, rating_va = (
            _ratings(ctx, raw, element_class, rated_codes, line_amps) if is_pd else (None, None)
        )
        windings: tuple[tuple[float, ...] | None, tuple[float, ...] | None] = (None, None)
        if element_class == "transformer":  # rating_va: winding 1's
            windings = winding_ratings(ctx, raw.name, raw.n_conductors - 1)
            rating_va = windings[0][0]
        n_phases, is_delta = connections.get(raw.name.lower(), (None, None))
        elements.append(
            Element(
                idx=idx,
                name=raw.name,
                element_class=element_class,
                is_pd=is_pd,
                enabled=True,
                terminals=terminals,
                yprim=yprim,
                is_tap_dependent=raw.name.lower() in controlled,
                rating_a=rating_a,
                rating_va=rating_va,
                zip=zips.get(raw.name.lower()),
                n_phases=n_phases,
                is_delta=is_delta,
                winding_rating_va=windings[0],
                winding_rating_a=windings[1],
            )
        )
        if element_class == "vsource":
            source_nodes.update(n for n in terminals[0] if n != GROUND)
    if not source_nodes:
        raise ExtractionError("no enabled Vsource: the model has no slack nodes")

    try:
        labels = conductor_labels(names, elements)
    except PhaseError as exc:
        raise ExtractionError(str(exc)) from exc
    # Neutral grounding, whatever element provides it (reactor to ground, transformer Rneut/Xneut,
    # any shunt): the neutral node's admittance to ground within its galvanic groups.
    y_ground = ground_admittance_of(len(names), elements)
    grounding = {
        i: 1.0 / complex(y_ground[i]) + 0j  # + 0j: no negative zeros
        for i, label in enumerate(labels)
        if label == "n" and abs(y_ground[i]) >= GROUNDING_MIN_S
    }
    nodes = [
        Node(
            idx=i,
            bus=name.rpartition(".")[0],
            conductor=label,
            opendss_node=name,
            kv_base_ln=kv,
            is_grounded=i in grounding,
            r_ground_ohm=grounding[i].real if i in grounding else None,
            x_ground_ohm=grounding[i].imag if i in grounding else None,
            is_source=i in source_nodes,
        )
        for i, (name, label, kv) in enumerate(
            zip(names, labels, _kv_bases(ctx, names), strict=True)
        )
    ]
    model = ElectricalModel(network_id=network_id, variant_id=variant_id, nodes=nodes,
                            elements=elements)  # fmt: skip
    return model, tuple(disabled)
