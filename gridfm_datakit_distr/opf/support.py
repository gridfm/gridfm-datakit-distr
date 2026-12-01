"""Which networks the OPF problem covers, and why the others are left out.

The problem of :mod:`gridfm_datakit_distr.opf.problem` covers networks whose power-delivery
elements (lines, switches, transformers, capacitors, reactors) enter through their admittances at
the network state, with one voltage source grounded at its second terminal, loads, PV units
(``Generator.pv_<load>``) and storage units (``Generator.bess_<load>``, fixed at their set-point)
connected wye (phases to a neutral node or to ground) or delta, on any number of phases
(:func:`~gridfm_datakit_distr.model.ground.unit_branches`), and dispatchable generators
(``Generator.dg_<load>``). Other generators, PV systems and ``Storage`` elements are not covered
yet. Also the OPF's bounds evaluated at given voltages (:func:`vpn_bounds`,
:func:`transformer_loading`), which the capacity of the dispatchable generators uses without the
OPF. No CasADi here: the check runs without the ``opf`` extra.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element
from gridfm_datakit_distr.model.ground import (
    floating_zones,
    is_conventional,
    pair_nominal_v,
    phase_neutral_pairs,
    unit_branches,
)

PV_PREFIX = "generator.pv_"
"""PV units are the generators the variants place, ``Generator.pv_<load>``."""
BESS_PREFIX = "generator.bess_"
"""Storage units, ``Generator.bess_<load>``: fixed injections in the OPF."""
FloatArray = NDArray[np.float64]
DG_PREFIX = "generator.dg_"
"""Dispatchable generators, ``Generator.dg_<load>``: controls of the OPF, after the PV units."""
PD_CLASSES = frozenset({"line", "switch", "transformer", "capacitor", "reactor"})
"""Power-delivery classes: they enter through their admittances at the network state."""
MAX_NAMES = 3


def unsupported_reason(model: ElectricalModel) -> str | None:
    """``None`` if the OPF problem covers ``model``, else why not (elements grouped by reason)."""
    reasons: dict[str, list[str]] = {}
    for element in model.elements:
        if element.enabled:
            why = _reason(model, element)
            if why is not None:
                reasons.setdefault(why, []).append(element.name)
    sources = sum(e.enabled and e.element_class == "vsource" for e in model.elements)
    if sources != 1:
        reasons.setdefault(f"{sources} voltage sources, the OPF needs exactly one", [])
    capacitive = sorted(
        {
            model.nodes[i].bus
            for z in floating_zones(model)
            if not is_conventional(model, z)
            for i in z
        }
    )
    if capacitive:  # zones under a numerical convention are covered on phase-to-phase voltages
        why = (
            "buses tied to ground only through line capacitance "
            "(OPF convergence there not established)"
        )
        reasons[why] = capacitive
    if not reasons:
        return None
    return "; ".join(_listed(why, names) for why, names in reasons.items())


def floating_buses(model: ElectricalModel) -> list[str]:
    """Buses of the galvanic zones that nothing ties to ground, sorted
    (:mod:`gridfm_datakit_distr.model.ground`)."""
    return sorted({model.nodes[i].bus for zone in floating_zones(model) for i in zone})


def _listed(why: str, names: list[str]) -> str:
    if not names:
        return why
    more = f" (+{len(names) - MAX_NAMES} more)" if len(names) > MAX_NAMES else ""
    return f"{why}: {', '.join(names[:MAX_NAMES])}{more}"


def _reason(model: ElectricalModel, element: Element) -> str | None:
    cls = element.element_class
    if cls in PD_CLASSES:
        return None
    if cls == "vsource":
        grounded = all(n == GROUND for terminal in element.terminals[1:] for n in terminal)
        return None if grounded else "voltage source not grounded at its second terminal"
    if cls == "generator" and not element.name.lower().startswith(
        (PV_PREFIX, BESS_PREFIX, DG_PREFIX)
    ):
        return "generator that is not a PV, storage or DG unit"
    if cls in ("load", "generator"):
        covered = unit_branches(model, element) is not None
        return None if covered else f"{cls} with a connection not covered by the OPF"
    return f"{cls} not covered by the OPF yet"


def vpn_bounds(
    model: ElectricalModel, vmin_pu: float, vmax_pu: float
) -> tuple[NDArray[np.int64], FloatArray, FloatArray]:
    """:func:`phase_neutral_pairs` and the bounds (V) of their voltage magnitudes: ``vmin_pu``
    and ``vmax_pu`` times the pair's nominal voltage (:func:`pair_nominal_v`)."""
    pairs = phase_neutral_pairs(model)
    nominal = pair_nominal_v(model, pairs)
    return pairs, vmin_pu * nominal, vmax_pu * nominal


def transformer_loading(element: Element, v: NDArray[np.complex128]) -> float:
    """Largest per-phase loading of a rated transformer at node voltages ``v`` (V): over every
    phase conductor ``p`` of every winding, ``n |V_p - V_r| |I_p| / rating``, ``I`` from the Yprim,
    ``V_r`` the winding's last conductor (the neutral of a wye winding, the node 0 a delta one
    lists, the other end of a single-phase one), ``n`` the winding's phases. ``|S|`` into a winding
    is a lower bound (phases cancel): one phase behind a Dyn transformer reaches its share of the
    rating at a third of it."""
    assert element.yprim is not None
    assert element.rating_va
    local = np.array([0.0 if n == GROUND else v[n] for n in element.local_nodes()])
    shape = (element.n_terminals, element.n_conductors)  # OpenDSS: phases + 1 per winding
    u, i = local.reshape(shape), (element.yprim @ local).reshape(shape)
    phase = np.abs(u[:, :-1] - u[:, -1:]) * np.abs(i[:, :-1])
    return float((element.n_conductors - 1) * phase.max() / element.rating_va)
