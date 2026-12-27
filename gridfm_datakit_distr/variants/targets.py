"""What a network offers to perturb, read once from its prepared base.

- Lines: every enabled line that is not a switch (switches keep their nominal impedance), with
  its length and unit, its series and shunt matrices per unit length (``Lines.RMatrix``,
  ``XMatrix``, ``CMatrix``: ohm and nF per the line's unit) and the positions of its neutral
  conductors.
- Grounding points (earth electrodes): wye windings grounded through ``Rneut >= 0`` and grounding
  reactors (neutral conductors to ground), except a reactor at a bus where a source has its star
  point on node 0 (a Vsource, a wye winding with its neutral on node 0): there the reactor bonds
  the neutral to the source and carries the whole return current (CSIRO's
  ``Reactor.grounding``), so its resistance is not an earthing parameter. Neutrals tied to node 0
  in a bus spec are solid by construction.
- Neutral nodes (multiple earthing): every neutral node not yet earthed, i.e. without an
  admittance to ground (``Node.is_grounded``: an electrode, a grounded winding) and not at such a
  source's bus; an added electrode is ``Reactor.pme_<bus>_<node>``.
- Loads: enabled single-phase loads with one phase conductor (to neutral or ground) at a bus that
  has another phase; phase-to-phase loads are not moved.
- Source: the Vsource's sequence impedances ``Z1``, ``Z2``, ``Z0`` (ohm, as the engine reports
  them, to full precision) and its admittance ``Y_s``.
- Switching: the enabled PD elements over the nodes (:class:`SwitchingGraph`), from which the
  topology edits draw their tie switches and their loops.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.model.electrical import GROUND, ComplexMatrix
from gridfm_datakit_distr.model.ground import is_grounding_reactor
from gridfm_datakit_distr.model.source import vsource_of
from gridfm_datakit_distr.model.topology import SwitchingGraph, is_open
from gridfm_datakit_distr.model.units import PHASES
from gridfm_datakit_distr.networks.prepare import LoadedNetwork


@dataclass(frozen=True, slots=True, eq=False)
class LineTarget:
    element: str
    """Full name, ``Line.<name>``."""
    length: float
    """In the line's unit."""
    units: str
    """OpenDSS text of the line's length unit (``m``, ``km``, ``none``, ...)."""
    neutral: tuple[int, ...]
    """Conductor positions of the neutral conductors."""
    r: NDArray[np.float64]
    """Series resistance per unit length (ohm), conductor order."""
    x: NDArray[np.float64]
    """Series reactance per unit length (ohm)."""
    c: NDArray[np.float64]
    """Shunt capacitance per unit length (nF)."""
    yprim: ComplexMatrix
    """Yprim of the unperturbed line (S)."""
    geometry: str = ""
    """OpenDSS ``LineGeometry`` name when geometry-defined, empty otherwise."""


@dataclass(frozen=True, slots=True)
class GroundingTarget:
    element: str
    """``Reactor.<name>`` or ``Transformer.<name>``."""
    winding: int | None
    """The transformer winding whose neutral resistance is drawn (from 1); None: a reactor."""
    command: str
    """Edit command up to the new resistance, e.g. ``Edit Transformer.t wdg=2 Rneut=``."""

    @property
    def key(self) -> str:
        """``Reactor.<name>`` or ``Transformer.<name>/w<winding>``: the key of the grounding
        point in the perturbation."""
        return self.element if self.winding is None else f"{self.element}/w{self.winding}"


@dataclass(frozen=True, slots=True)
class NeutralTarget:
    """A neutral node without earth electrode, where one can be added."""

    node: str
    """OpenDSS name, ``<bus>.<node>``."""

    @property
    def element(self) -> str:
        """``Reactor.pme_<bus>_<node>``: one name per node (a bus name holds no dot)."""
        return f"Reactor.pme_{self.node.replace('.', '_')}"


@dataclass(frozen=True, slots=True)
class LoadTarget:
    element: str
    """Full name, ``Load.<name>``."""
    bus: str
    phase: str
    """OpenDSS node of its phase conductor."""
    rest: tuple[str, ...]
    """Its other conductors (the neutral); empty when it returns through ground implicitly."""
    candidates: tuple[str, ...]
    """The other phase nodes of its bus."""

    def bus1(self, phase: str) -> str:
        return ".".join([self.bus, phase, *self.rest])


@dataclass(frozen=True, slots=True)
class CustomerTarget:
    """An enabled load and its connection, where a PV unit can be placed."""

    element: str
    bus1: str
    """As the engine reports it (``BusNames``), nodes included when given."""
    phases: int
    kv: float
    conn: str
    """``wye`` or ``delta``."""

    @property
    def name(self) -> str:
        return self.element.split(".", 1)[1]


@dataclass(frozen=True, slots=True, eq=False)
class SourceTarget:
    """The voltage source, whose impedance ``variants.source_impedance_scale``
    scales."""

    element: str
    """``Vsource.<name>``."""
    z_ohm: tuple[complex, complex, complex]
    """``Z1``, ``Z2``, ``Z0`` (ohm)."""
    y_s: ComplexMatrix
    """Admittance of the unperturbed source (S, :func:`read_source`)."""

    def edit(self, scale: float) -> str:
        """The command giving the source ``scale`` times its impedance."""
        z = " ".join(
            f"{k}=[{scale * v.real!r}, {scale * v.imag!r}]"
            for k, v in zip(("Z1", "Z2", "Z0"), self.z_ohm, strict=True)
        )
        return f"Edit {self.element} {z}"


@dataclass(frozen=True, slots=True)
class VariantTargets:
    lines: tuple[LineTarget, ...]
    groundings: tuple[GroundingTarget, ...]
    loads: tuple[LoadTarget, ...]
    """Movable single-phase loads (phase reallocation)."""
    customers: tuple[CustomerTarget, ...] = ()
    """Every enabled load (PV placement)."""
    source: SourceTarget | None = None
    """The voltage source; None only in targets built without a network (tests)."""
    neutrals: tuple[NeutralTarget, ...] = ()
    """Neutral nodes without earth electrode (multiple earthing)."""
    switching: SwitchingGraph | None = None
    """The unperturbed network's switching graph (topology edits); None only in targets built
    without a network (tests)."""


def collect_targets(prepared: LoadedNetwork) -> VariantTargets:
    """The perturbation targets of a prepared (unperturbed) network, each kind sorted by name."""
    return VariantTargets(
        _lines(prepared),
        _groundings(prepared),
        _loads(prepared),
        _customers(prepared),
        _source(prepared),
        _neutrals(prepared),
        SwitchingGraph.of(prepared.model),
    )


def _neutrals(prepared: LoadedNetwork) -> tuple[NeutralTarget, ...]:
    model = prepared.model
    bonds = _star_ground_buses(prepared)
    out = tuple(
        NeutralTarget(n.opendss_node)
        for n in model.nodes
        if n.conductor == "n" and not n.is_grounded and n.bus not in bonds
    )
    taken = {e.name.lower() for e in model.elements} & {t.element.lower() for t in out}
    if taken:  # "New" would redefine the network's own element
        raise ValueError(f"earth electrode names already in the network: {sorted(taken)[:3]}")
    return tuple(sorted(out, key=lambda t: t.node))


def _source(prepared: LoadedNetwork) -> SourceTarget:
    ctx, model = prepared.ctx, prepared.model
    name = vsource_of(model).name

    def ohm(key: str) -> complex:  # "[R, X]"
        r, x = ctx.command(f"? {name}.{key}").strip("[] ").replace(",", " ").split()
        return complex(float(r), float(x))

    z = (ohm("Z1"), ohm("Z2"), ohm("Z0"))
    return SourceTarget(name, z, read_source(ctx, model).y_s)


def _customers(prepared: LoadedNetwork) -> tuple[CustomerTarget, ...]:
    api = prepared.ctx.api
    out = []
    i = api.Loads.First()
    while i:
        if api.CktElement.Enabled():
            out.append(
                CustomerTarget(
                    element=f"Load.{api.Loads.Name()}",
                    bus1=str(api.CktElement.BusNames()[0]),
                    phases=int(api.CktElement.NumPhases()),
                    kv=float(api.Loads.kV()),
                    conn="delta" if api.Loads.IsDelta() else "wye",
                )
            )
        i = api.Loads.Next()
    return tuple(sorted(out, key=lambda c: c.element))


def _lines(prepared: LoadedNetwork) -> tuple[LineTarget, ...]:
    ctx, model = prepared.ctx, prepared.model
    api = ctx.api
    out = []
    for e in sorted(model.elements, key=lambda e: e.name):
        if e.element_class != "line" or not e.enabled or e.yprim is None or is_open(e):
            continue  # an open line's terminals are uncoupled: no series impedance to scale
        name = e.name.split(".", 1)[1]
        api.Lines.Name(name)
        n = len(e.terminals[0])
        neutral = tuple(
            p
            for p, ends in enumerate(zip(*e.terminals, strict=True))
            if any(k != GROUND and model.nodes[k].conductor == "n" for k in ends)
        )  # a neutral at either end: one of them may be node 0
        out.append(
            LineTarget(
                element=e.name,
                length=float(api.Lines.Length()),
                units=ctx.command(f"? Line.{name}.units").strip(),
                neutral=neutral,
                r=np.asarray(api.Lines.RMatrix(), dtype=np.float64).reshape(n, n),
                x=np.asarray(api.Lines.XMatrix(), dtype=np.float64).reshape(n, n),
                c=np.asarray(api.Lines.CMatrix(), dtype=np.float64).reshape(n, n),
                yprim=e.yprim,
                geometry=api.Lines.Geometry().strip(),
            )
        )
    return tuple(out)


def _star_ground_buses(prepared: LoadedNetwork) -> set[str]:
    """Buses where a source has its star point on node 0: a Vsource whose second terminal is
    ground, a wye winding (``Rneut < 0``) whose neutral conductor is node 0."""
    model, api = prepared.model, prepared.ctx.api
    elements = {e.name: e for e in model.elements if e.enabled}
    buses: set[str] = set()
    for e in elements.values():
        if e.element_class == "vsource" and all(k == GROUND for t in e.terminals[1:] for k in t):
            buses |= {model.nodes[k].bus for k in e.terminals[0] if k != GROUND}
    i = api.Transformers.First()
    while i:
        element = elements.get(f"Transformer.{api.Transformers.Name()}")
        if element is not None:
            for w in range(1, api.Transformers.NumWindings() + 1):
                api.Transformers.Wdg(w)
                terminal = element.terminals[w - 1]
                if (
                    not api.Transformers.IsDelta()
                    and api.Transformers.Rneut() < 0
                    and terminal[-1] == GROUND
                ):
                    buses |= {model.nodes[k].bus for k in terminal if k != GROUND}
        i = api.Transformers.Next()
    return buses


def _groundings(prepared: LoadedNetwork) -> tuple[GroundingTarget, ...]:
    model, api = prepared.model, prepared.ctx.api
    names = {e.name for e in model.elements if e.enabled}
    bonds = _star_ground_buses(prepared)
    out = []
    for e in model.elements:
        if e.element_class == "reactor" and e.enabled and is_grounding_reactor(e, model):
            if {model.nodes[k].bus for k in e.terminals[0] if k != GROUND} & bonds:
                continue  # the neutral's bond to a source's star point, not an electrode
            out.append(GroundingTarget(e.name, None, f"Edit {e.name} R="))
    i = api.Transformers.First()
    while i:
        name = api.Transformers.Name()
        if f"Transformer.{name}" in names:
            for w in range(1, api.Transformers.NumWindings() + 1):
                api.Transformers.Wdg(w)
                if not api.Transformers.IsDelta() and api.Transformers.Rneut() >= 0:
                    element = f"Transformer.{name}"
                    out.append(GroundingTarget(element, w, f"Edit {element} wdg={w} Rneut="))
        i = api.Transformers.Next()
    return tuple(sorted(out, key=lambda g: g.key))


def _loads(prepared: LoadedNetwork) -> tuple[LoadTarget, ...]:
    model, api = prepared.model, prepared.ctx.api
    phases_at: dict[str, set[str]] = {}
    for node in model.nodes:
        if node.conductor in PHASES:
            phases_at.setdefault(node.bus, set()).add(node.opendss_node.rsplit(".", 1)[1])
    out = []
    i = api.Loads.First()
    while i:
        if api.CktElement.Enabled() and api.CktElement.NumPhases() == 1:
            bus = api.CktElement.BusNames()[0].split(".")[0].lower()
            nodes = [str(int(n)) for n in api.CktElement.NodeOrder()]
            available = phases_at.get(bus, set())
            phase_nodes = [n for n in nodes if n in available]
            if len(phase_nodes) == 1 and len(available) > 1:
                (phase,) = phase_nodes
                out.append(
                    LoadTarget(
                        element=f"Load.{api.Loads.Name()}",
                        bus=bus,
                        phase=phase,
                        rest=tuple(n for n in nodes if n not in (phase, "0")),
                        candidates=tuple(sorted(available - {phase}, key=int)),
                    )
                )
        i = api.Loads.Next()
    return tuple(sorted(out, key=lambda t: t.element))
