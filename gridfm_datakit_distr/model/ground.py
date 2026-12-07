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
  coupled.
"""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element
from gridfm_datakit_distr.model.topology import galvanic_groups
from gridfm_datakit_distr.model.units import SQRT3

SHUNT_REL = 1e-12
"""A zone's shunt to ground from elements other than transformers counts when ``|1ᵀ Y_ZZ 1|`` of
those elements exceeds this share of the zone's largest Yprim entry (series-only elements sum to
round-off; IEEE 37's cables give 8.7e-7)."""


def floating_zones(model: ElectricalModel) -> list[list[int]]:
    """Node indices of each galvanic zone that nothing ties to ground (sorted, by first node)."""
    parent = list(range(model.n_nodes))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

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
                parent[find(n)] = find(nodes[0])
    roots = {find(i) for i in grounded}
    zones: dict[int, list[int]] = {}
    for node in model.nodes:
        if find(node.idx) not in roots:
            zones.setdefault(find(node.idx), []).append(node.idx)
    return sorted(zones.values())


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


def tied_to_ground(element: Element) -> list[bool]:
    """Per local position: whether the Yprim couples it within its galvanic group (a delta
    winding lists an unused fourth position at node 0, with an empty row). The scale is the
    group's own: a solidly grounded primary neutral does not hide the secondary's grounding."""
    tied = [False] * element.n_positions
    if element.yprim is None:
        return tied
    for group in galvanic_groups(element):
        rows = np.abs(element.yprim[np.ix_(group, group)]).max(axis=1)
        for k, r in zip(group, rows, strict=True):
            tied[k] = bool(r > 0 and r >= 1e-3 * rows.max())
    return tied


def ground_admittance(model: ElectricalModel) -> NDArray[np.complex128]:
    """Admittance (S) from each node to ground through the PD elements: the row sums of every
    Yprim within each of its galvanic groups, i.e. the current to ground with the group's nodes
    at 1 V and the rest at 0 V.

    Series branches contribute nothing; shunts do: grounding impedances (reactors to ground,
    transformer ``Rneut``/``Xneut``), capacitors, line charging and the transformers' anti-float
    admittance. A winding's magnetic coupling to the other terminals does not: a neutral behind a
    grounded primary is not grounded by it (Σ of the whole Ybus row would read it as such).
    """
    y = np.zeros(model.n_nodes, dtype=np.complex128)
    for e in model.pd_elements():
        assert e.yprim is not None  # pd_elements checked it
        local = e.local_nodes()
        for group in galvanic_groups(e):
            inside = [k for k in group if local[k] != GROUND]
            np.add.at(y, [local[k] for k in inside], e.yprim[np.ix_(inside, inside)].sum(axis=1))
    return y


def unit_branches(model: ElectricalModel, element: Element) -> list[tuple[int, int]] | None:
    """The branches (node pairs, :data:`GROUND` allowed in second place) a load or PV unit draws
    its power through, each an equal share of it; None for a connection not covered.

    One terminal of ``c`` conductors (OpenDSS ``NodeOrder``): wye when the last conductor is a
    neutral node or ground, one branch from each other conductor to it (P/n per phase, checked in
    OpenDSS); delta on three phases, ``(a, b), (b, c), (c, a)``; one branch between two phases.
    """
    if element.n_terminals != 1:
        return None
    nodes = element.local_nodes()

    def ref(node: int) -> bool:
        return node == GROUND or model.nodes[node].conductor == "n"

    if len(nodes) >= 2 and ref(nodes[-1]) and not any(ref(n) for n in nodes[:-1]):
        return [(n, nodes[-1]) for n in nodes[:-1]]
    if any(ref(n) for n in nodes):
        return None
    if len(nodes) == 3:
        return [(nodes[0], nodes[1]), (nodes[1], nodes[2]), (nodes[2], nodes[0])]
    if len(nodes) == 2:
        return [(nodes[0], nodes[1])]
    return None


def is_grounding_reactor(element: Element, model: ElectricalModel) -> bool:
    """A reactor from neutral conductors to ground."""
    first = [k for k in element.terminals[0] if k != GROUND]
    rest = [k for t in element.terminals[1:] for k in t if k != GROUND]
    return bool(first) and not rest and all(model.nodes[k].conductor == "n" for k in first)


def pair_base_v(model: ElectricalModel, p: int, q: int) -> float:
    """Nominal voltage (V) of a pair: the phase node's nominal line-to-neutral voltage to a
    neutral or ground; between two phases √3 times it, across the two halves of a split-phase
    service (s1, s2) 2 times it."""
    ln = model.nodes[p].nominal_v_ln
    if q == GROUND or model.nodes[q].conductor == "n":
        return ln
    if {model.nodes[p].conductor, model.nodes[q].conductor} == {"s1", "s2"}:
        return 2.0 * ln
    return SQRT3 * ln


def pair_nominal_v(model: ElectricalModel, pairs: NDArray[np.int64]) -> NDArray[np.float64]:
    """:func:`pair_base_v` of each row of ``pairs``."""
    return np.array([pair_base_v(model, int(p), int(q)) for p, q in pairs], dtype=np.float64)


def phase_neutral_pairs(
    model: ElectricalModel, conventional: Collection[int] | None = None
) -> NDArray[np.int64]:
    """``(k, 2)``: each phase node and its bus's neutral node (:data:`GROUND` if none). At a bus
    without neutral in a zone whose voltage to ground is a numerical convention
    (:func:`conventional_zones`, or the node indices ``conventional``, e.g. a dataset's
    ``variants/nodes.ground_by_convention``), the bus's phase-to-phase pairs instead of pairs to
    ground: ``(a, b), (b, c), (c, a)``, or the one pair of two phases."""
    if conventional is None:
        conventional = {i for z in conventional_zones(model) for i in z}
    by_bus: dict[str, dict[str, int]] = {}
    for node in model.nodes:
        by_bus.setdefault(node.bus, {})[node.conductor] = node.idx
    pairs: list[tuple[int, int]] = []
    for nodes in by_bus.values():
        phases = [idx for conductor, idx in nodes.items() if conductor != "n"]
        if phases and "n" not in nodes and phases[0] in conventional:
            ring = list(zip(phases, phases[1:] + phases[:1], strict=True))
            pairs += ring if len(phases) > 2 else ring[:1] if len(phases) == 2 else []
        else:
            pairs += [(idx, nodes.get("n", GROUND)) for idx in phases]
    return np.array(pairs, dtype=np.int64).reshape(-1, 2)
