"""Node pairs whose voltage differences the labels, bounds and checks read: the branches a unit
draws its power through, each phase to its neutral (or phase to phase where the voltage to ground
is a numerical convention), the pairs the OPF bounds (phase to phase also where nothing grounds a
zone, and across every delta or phase-to-phase unit), and their nominal voltages."""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.model.classes import UNIT_CLASSES
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element, zip_power
from gridfm_datakit_distr.model.ground import conventional_zones, floating_zones, is_fed
from gridfm_datakit_distr.model.units import PHASE_LABELS, SQRT3


def unit_branches(model: ElectricalModel, element: Element) -> list[tuple[int, int]] | None:
    """The branches (node pairs, :data:`GROUND` allowed in second place) a unit (a load,
    generator, PV system or storage unit) draws its power through, each an equal share of it;
    None for a connection not covered.

    One terminal of conductors ``x_0 .. x_c-1`` (OpenDSS ``NodeOrder``) and ``n`` phases
    (``element.n_phases``), as OpenDSS connects them (checked in OpenDSS for loads and generators
    of one to three phases in any node order, and for PV systems and storage units of
    ``model=1``, ``balanced=no``): wye, ``(x_k, x_n)``; delta, ``(x_k, x_k+1 mod c)``,
    for ``k < n``. So a three-phase delta is ``(a, b), (b, c), (c, a)``, a two-phase delta on
    ``a, b, c`` the open delta ``(a, b), (b, c)``. A delta's branch from a neutral or ground draws
    the same current turned round, so it ends on it, in its place: a three-phase delta on
    ``a, b, n`` is ``(a, b), (b, n), (a, n)``. Not covered: a wye's branch from a neutral or
    ground, a branch between two of them or between a node and itself.

    Without ``n_phases`` (files before schema 2.2.0) the nodes decide: wye when the last conductor
    is a neutral node or ground, one branch from each other conductor to it; three phases, the
    closed delta; two phases, one branch. The same branches but for a two-phase delta, read as a
    closed delta or, with its third conductor on a neutral or ground, as a wye; a two-phase wye
    whose star point is a phase conductor, read as a closed delta; a three-phase delta whose last
    conductor is a neutral or ground, read as a wye of two branches; and a delta with a neutral
    or ground before its last conductor, not read.
    """
    if element.n_terminals != 1:
        return None
    nodes = element.local_nodes()

    def ref(node: int) -> bool:
        return node == GROUND or model.nodes[node].conductor == "n"

    if element.n_phases is not None:
        c, n = len(nodes), element.n_phases
        pairs = [(nodes[k], nodes[(k + 1) % c] if element.is_delta else nodes[n]) for k in range(n)]
        if element.is_delta:  # the same current turned round: the reference second
            pairs = [(q, p) if ref(p) else (p, q) for p, q in pairs]
        return None if any(ref(p) or p == q for p, q in pairs) else pairs
    if len(nodes) >= 2 and ref(nodes[-1]) and not any(ref(n) for n in nodes[:-1]):
        return [(n, nodes[-1]) for n in nodes[:-1]]
    if any(ref(n) for n in nodes):
        return None
    if len(nodes) == 3:
        return [(nodes[0], nodes[1]), (nodes[1], nodes[2]), (nodes[2], nodes[0])]
    if len(nodes) == 2:
        return [(nodes[0], nodes[1])]
    return None


def branch_nominal_v(model: ElectricalModel, p: int, q: int) -> float:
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
    """:func:`branch_nominal_v` of each row of ``pairs``."""
    return np.array([branch_nominal_v(model, int(p), int(q)) for p, q in pairs], dtype=np.float64)


def phase_neutral_pairs(
    model: ElectricalModel, conventional: Collection[int] | None = None
) -> NDArray[np.int64]:
    """``(k, 2)``: each phase node and its bus's neutral node (:data:`GROUND` if none). At a bus
    without neutral in a zone whose voltage to ground is a numerical convention
    (:func:`conventional_zones`, or the node indices ``conventional``, e.g. a dataset's
    ``variants/nodes.ground_by_convention``), the bus's phase-to-phase pairs instead of pairs to
    ground: ``(a, b), (b, c), (c, a)``, or the one pair of two phases. Phases follow the canonical
    order :data:`PHASE_LABELS`, whatever the order of the nodes."""
    if conventional is None:
        conventional = {i for z in conventional_zones(model) for i in z}
    by_bus: dict[str, dict[str, int]] = {}
    for node in model.nodes:
        by_bus.setdefault(node.bus, {})[node.conductor] = node.idx
    pairs: list[tuple[int, int]] = []
    for nodes in by_bus.values():
        phases = [nodes[c] for c in PHASE_LABELS if c in nodes]
        if phases and "n" not in nodes and phases[0] in conventional:
            ring = list(zip(phases, phases[1:] + phases[:1], strict=True))
            pairs += ring if len(phases) > 2 else ring[:1] if len(phases) == 2 else []
        else:
            pairs += [(idx, nodes.get("n", GROUND)) for idx in phases]
    return np.array(pairs, dtype=np.int64).reshape(-1, 2)


def ungrounded_nodes(model: ElectricalModel) -> set[int]:
    """The nodes of every fed zone without a ground reference (:func:`floating_zones` with a
    transformer winding in it, :func:`is_fed`): conventional and capacitive zones alike.
    ``ValueError`` if an enabled power-delivery element has no Yprim (the grounding a
    regulator's winding gives is known only at a network state)."""
    missing = [e.name for e in model.elements if e.enabled and e.is_pd and e.yprim is None]
    if missing:
        raise ValueError(
            f"{model.variant_id}: no Yprim for {', '.join(missing[:3])}: the zones without a "
            "ground reference need the model at a network state"
        )
    return {i for z in floating_zones(model) if is_fed(model, z) for i in z}


def voltage_bound_pairs(
    model: ElectricalModel, ungrounded: Collection[int] | None = None
) -> NDArray[np.int64]:
    """``(m, 2)``: the pairs whose voltage magnitude the OPF bounds, verifies and evaluates.
    :func:`phase_neutral_pairs` with every zone without a ground reference read as
    :func:`conventional_zones` are (the node indices ``ungrounded``, else
    :func:`ungrounded_nodes`): at a bus without neutral there, the bus's phase-to-phase pairs,
    the voltages its delta loads see; to ground they hang on a weak shunt, or on none. Then every
    phase-to-phase branch of an enabled unit (:data:`~gridfm_datakit_distr.model.classes.
    UNIT_CLASSES`, :func:`unit_branches`: delta, open delta, a two-phase or split-phase
    ``s1``-``s2`` unit) not among them, as an unordered pair, first phase first in
    :data:`PHASE_LABELS` order."""
    if ungrounded is None:
        ungrounded = ungrounded_nodes(model)
    pairs = [(int(p), int(q)) for p, q in phase_neutral_pairs(model, ungrounded)]
    seen = {frozenset(pair) for pair in pairs}
    rank = {label: k for k, label in enumerate(PHASE_LABELS)}
    for e in model.elements:
        if not (e.enabled and e.element_class in UNIT_CLASSES):
            continue
        for p, q in unit_branches(model, e) or []:
            ends = (model.nodes[p].conductor, model.nodes[q].conductor) if q != GROUND else ()
            if len(ends) == 2 and all(c in rank for c in ends) and frozenset((p, q)) not in seen:
                seen.add(frozenset((p, q)))
                pairs.append((p, q) if rank[ends[0]] < rank[ends[1]] else (q, p))
    return np.array(pairs, dtype=np.int64).reshape(-1, 2)


def pair_voltages(v: NDArray[np.complex128], pairs: NDArray[np.int64]) -> NDArray[np.complex128]:
    """``V_p - V_q`` (V) of each row ``(p, q)`` of ``pairs`` (:data:`GROUND` at 0 V) from node
    voltages ``v``, ``(n_nodes,)`` or ``(n_scenarios, n_nodes)``: pairs along the last axis."""
    p, q = pairs[:, 0], pairs[:, 1]
    return np.asarray(v[..., p] - np.where(q == GROUND, 0.0, v[..., np.maximum(q, 0)]))


def unit_power(
    model: ElectricalModel, element: Element, s0: complex, v: NDArray[np.complex128]
) -> complex:
    """The power (VA) a load or DER unit of setpoint ``s0`` draws at node voltages ``v``: ``s0``,
    or a ZIP load's sum over its branches (:func:`unit_branches`) of its share at their
    voltages."""
    z = element.zip
    branches = unit_branches(model, element) if z is not None else None
    if z is None or branches is None:
        return s0
    dv = pair_voltages(v, np.array(branches, dtype=np.int64))
    share = np.full(dv.size, s0 / dv.size, dtype=np.complex128)
    return complex(zip_power(share, np.abs(dv) / z.v_rated_v, np.array(z.weights)).sum())
