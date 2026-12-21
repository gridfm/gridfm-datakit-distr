"""Galvanic zones without a ground reference, and what sets their voltage to ground.

A zone gathers the nodes of every element's :func:`galvanic_groups`: a line, switch, reactor or
capacitor whole, each end of an open one, each terminal of a transformer (windings are coupled
magnetically, not galvanically). It is grounded when it holds a source node, a grounded neutral,
or an element position tied to node 0. In a floating zone the
common-mode voltage hangs on shunt admittances alone, weak against the series ones. Two kinds are
told apart by where that shunt comes from:

- *conventional*: no modelled element but the transformers has a shunt to ground in the zone; what
  remains is OpenDSS's anti-float admittance of the windings, a numerical convention (IEEE 123's
  bus 610: 6.5e-7 S). The voltage to ground there is not a label; voltage differences are.
- *capacitive*: lines or other elements carry a shunt to ground (cable capacitance; behind IEEE
  37's delta-delta substation 8.7e-4 S, against 2.6e-6 S of anti-float terms): physical, weakly
  coupled. The voltage to ground there is a label, bounded and verified as at any bus; the OPF
  writes the zone's net current as its own row to hold its common mode to the tolerance
  (``opf.problem._zone_rows``).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element
from gridfm_datakit_distr.model.topology import UnionFind, galvanic_groups

SHUNT_REL = 1e-12
"""A zone's shunt to ground from elements other than transformers counts when ``|1ᵀ Y_ZZ 1|`` of
those elements exceeds this share of the zone's largest Yprim entry (series-only elements sum to
round-off; IEEE 37's cables give 8.7e-7)."""


def floating_zones(model: ElectricalModel) -> list[list[int]]:
    """Node indices of each galvanic zone that nothing ties to ground (sorted, by first node)."""
    zones = UnionFind[int](range(model.n_nodes))
    grounded = {node.idx for node in model.nodes if node.is_grounded or node.is_source}
    for e in model.elements:
        if not (e.enabled and e.is_pd):
            continue
        local = e.local_nodes()
        tied = tied_to_ground(e)
        for positions in galvanic_groups(e):
            nodes = [local[k] for k in positions if local[k] != GROUND]
            if any(local[k] == GROUND and tied[k] for k in positions):
                grounded.update(nodes)
            for n in nodes[1:]:
                zones.union(n, nodes[0])
    roots = {zones.find(i) for i in grounded}
    return [zone for zone in zones.groups() if zones.find(zone[0]) not in roots]


def is_conventional(model: ElectricalModel, zone: list[int]) -> bool:
    """Whether only transformers' anti-float terms tie ``zone`` to ground (see module doc)."""
    inside = set(zone)
    shunt, scale = 0.0 + 0.0j, 0.0
    for e in model.elements:
        if not (e.enabled and e.is_pd) or e.yprim is None:
            continue
        k = [i for i, n in enumerate(e.local_nodes()) if n != GROUND and n in inside]
        if not k:
            continue
        block = e.yprim[np.ix_(k, k)]
        scale = max(scale, float(np.abs(block).max()))
        if e.element_class != "transformer":
            shunt += complex(block.sum())
    return abs(shunt) <= SHUNT_REL * scale


def conventional_zones(model: ElectricalModel) -> list[list[int]]:
    """The floating zones whose voltage to ground only a numerical convention sets."""
    return [z for z in floating_zones(model) if is_conventional(model, z)]


def capacitive_zones(model: ElectricalModel) -> list[list[int]]:
    """The floating zones whose voltage to ground physical shunts set (see module doc)."""
    return [z for z in floating_zones(model) if is_fed(model, z) and not is_conventional(model, z)]


def is_fed(model: ElectricalModel, zone: list[int]) -> bool:
    """Whether a transformer winding has a node in ``zone``. Only transformers couple zones
    (galvanic links merge them), so a floating zone without one is a section no source reaches,
    behind open elements: OpenDSS's 1e-12 S at each open conductor end is all that ties it."""
    inside = set(zone)
    return any(
        e.enabled and e.element_class == "transformer" and inside.intersection(e.local_nodes())
        for e in model.elements
    )


GROUND_TIE_ABS_S = 1e-9
"""Absolute admittance (S) above which a Yprim row ties its position to ground: above
OpenDSS's anti-float admittances (~1e-12-1e-9 S), below a physical resistive ground (up to
~1 kOhm / 1e-3 S)."""
GROUND_TIE_REL = 1e-10
"""Relative admittance threshold of :func:`tied_to_ground`: a row ties its position to ground
when its largest entry exceeds this share of the group's largest, but never below
:data:`GROUND_TIE_ABS_S` (a stiff winding must not hide a resistive neutral ground)."""


def tied_to_ground(element: Element) -> list[bool]:
    """Per local position: whether the Yprim couples it within its galvanic group (a delta
    winding lists an unused fourth position at node 0, with an empty row). The scale is the
    group's own: a solidly grounded primary neutral does not hide the secondary's grounding."""
    tied = [False] * element.n_positions
    if element.yprim is None:
        return tied
    for group in galvanic_groups(element):
        rows = np.abs(element.yprim[np.ix_(group, group)]).max(axis=1)
        threshold = max(GROUND_TIE_ABS_S, GROUND_TIE_REL * rows.max())
        for k, r in zip(group, rows, strict=True):
            tied[k] = bool(r > threshold)
    return tied


def ground_admittance(model: ElectricalModel) -> NDArray[np.complex128]:
    """:func:`ground_admittance_of` the model's elements."""
    return ground_admittance_of(model.n_nodes, model.elements)


def ground_admittance_of(n_nodes: int, elements: Iterable[Element]) -> NDArray[np.complex128]:
    """Admittance (S) from each of ``n_nodes`` nodes to ground through the enabled PD elements
    among ``elements``: the row sums of every Yprim within each of its galvanic groups, i.e. the
    current to ground with the group's nodes at 1 V and the rest at 0 V.

    Series branches contribute nothing; shunts do: grounding impedances (reactors to ground,
    transformer ``Rneut``/``Xneut``), capacitors, line charging and the transformers' anti-float
    admittance. A winding's magnetic coupling to the other terminals does not: a neutral behind a
    grounded primary is not grounded by it (Σ of the whole Ybus row would read it as such).
    """
    y = np.zeros(n_nodes, dtype=np.complex128)
    for e in elements:
        if not (e.is_pd and e.enabled):
            continue
        if e.yprim is None:
            raise ValueError(f"{e.name}: an enabled PD element without Yprim")
        local = e.local_nodes()
        for group in galvanic_groups(e):
            inside = [k for k in group if local[k] != GROUND]
            np.add.at(y, [local[k] for k in inside], e.yprim[np.ix_(inside, inside)].sum(axis=1))
    return y


def is_grounding_reactor(element: Element, model: ElectricalModel) -> bool:
    """A reactor from neutral conductors to ground."""
    first = [k for k in element.terminals[0] if k != GROUND]
    rest = [k for t in element.terminals[1:] for k in t if k != GROUND]
    return bool(first) and not rest and all(model.nodes[k].conductor == "n" for k in first)
