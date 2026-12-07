"""Which networks the OPF problem covers, and why the others are left out.

The problem of :mod:`gridfm_datakit_distr.opf.problem` covers networks whose power-delivery
elements (lines, switches, transformers, capacitors, reactors) enter through their admittances at
the network state, with one voltage source grounded at its second terminal, loads, PV units
(``Generator.pv_<load>``) and storage units (``Generator.bess_<load>``, fixed at their set-point)
connected wye (phases to a neutral node or to ground) or delta, on any number of phases
(:func:`~gridfm_datakit_distr.model.ground.unit_branches`), and dispatchable generators
(``Generator.dg_<load>``). Other generators, PV systems and ``Storage`` elements are not covered
yet. Also the OPF's bounds evaluated at given voltages (:func:`vpn_bounds`,
:func:`voltage_excess`, :func:`transformer_loading`, :func:`line_loading`) and on a unit's
output (:func:`relative_excess`), which the capacity of the dispatchable generators, the
verification of a dispatch and its evaluation use without the OPF. No CasADi here: the check
runs without the ``opf`` extra.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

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
LINE_CLASSES = frozenset({"line", "switch"})
"""Classes whose declared ampacity (``rating_a``) bounds the current of every conductor."""
MAX_NAMES = 3
TOLERANCE_PU = 1e-6
"""Largest voltage difference and bound excess accepted in the OpenDSS verification of a dispatch,
per unit (:mod:`gridfm_datakit_distr.opf.verify`, :mod:`gridfm_datakit_distr.evaluation.opf`)."""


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


def voltage_excess(
    model: ElectricalModel,
    v: NDArray[np.complex128],
    pairs: NDArray[np.int64],
    lo_v: FloatArray,
    hi_v: FloatArray,
) -> float:
    """Largest excess of ``|V_p - V_n|`` of the ``pairs`` (:func:`vpn_bounds`) over their bounds
    ``[lo_v, hi_v]`` (V) at node voltages ``v`` (V), per unit of each pair's nominal voltage
    (:func:`pair_nominal_v`); 0 within the bounds."""
    neutral = np.where(pairs[:, 1] == GROUND, 0.0, v[np.maximum(pairs[:, 1], 0)])
    vpn = np.abs(v[pairs[:, 0]] - neutral)
    over = np.maximum(vpn - hi_v, lo_v - vpn) / pair_nominal_v(model, pairs)
    return max(float(np.max(over, initial=0.0)), 0.0)


def relative_excess(excess: ArrayLike, scale: ArrayLike, zero_tol: float = 0.0) -> FloatArray:
    """Each unit's ``excess / scale`` (``excess``: by how much its output passes a bound, in the
    units of ``scale``), 0 within the bound. On a unit of scale 0 an excess up to ``zero_tol``
    is 0 (the round-off an NLP leaves at zero output), a larger one infinite; a NaN excess (a
    non-finite output) is infinite."""
    excess = np.asarray(excess, dtype=np.float64)
    excess = np.where(np.isnan(excess), np.inf, np.maximum(excess, 0.0))
    scale = np.asarray(scale, dtype=np.float64)
    at_zero = np.where(excess > zero_tol, np.inf, 0.0)
    return np.divide(excess, scale, out=at_zero, where=scale > 0)


def coils(element: Element) -> tuple[NDArray[np.intp], FloatArray]:
    """The coils a rated transformer's loading is read on: local positions ``(v_from, v_to,
    i_from, i_to)`` and a weight each. The coil's voltage is ``V[v_from] - V[v_to]``, its current
    ``w (I[i_from] - I[i_to])`` (``I[-1]``: 0).

    A winding whose last conductor has Yprim entries has a star point there (a wye winding's
    neutral, or node 0; a single-phase winding's other end): each other conductor ``p`` is a coil,
    ``(p, last, p, -1)``, weight 1. A three-phase delta winding (its last conductor's row and
    column empty) has the coils between consecutive conductors; their current is not seen at the
    terminals (a zero-sequence current may circulate), so they are read, as ``(I_k - I_k+1) / 3``,
    only on a transformer without a star-point winding, where nothing drives one. A transformer
    with one carries the same coil currents on it."""
    assert element.yprim is not None
    c, y = element.n_conductors, element.yprim
    star, delta = [], []
    for t in range(element.n_terminals):
        last = t * c + c - 1
        if c == 4 and not (y[last].any() or y[:, last].any()):
            delta += [
                (t * c + k, t * c + (k + 1) % 3, t * c + k, t * c + (k + 1) % 3) for k in range(3)
            ]
        else:
            star += [(p, last, p, -1) for p in range(t * c, last)]
    rows, weight = (star, 1.0) if star else (delta, 1.0 / 3.0)
    return np.array(rows, dtype=np.intp).reshape(-1, 4), np.full(len(rows), weight)


def transformer_loading(element: Element, v: NDArray[np.complex128]) -> float:
    """Largest coil loading of a rated transformer at node voltages ``v`` (V): over its
    :func:`coils`, ``n |V_coil| |I_coil| / rating``, ``I`` from the Yprim, ``n`` the phases of a
    winding (each coil's share of the rating is ``rating / n``). ``|S|`` into a winding is a lower
    bound (phases cancel): one phase behind a Dyn transformer reaches its share of the rating at a
    third of it."""
    assert element.yprim is not None
    assert element.rating_va
    local = np.array([0.0 if n == GROUND else v[n] for n in element.local_nodes()])
    current = np.r_[element.yprim @ local, 0.0]  # position -1: no current
    idx, weight = coils(element)
    v_coil = local[idx[:, 0]] - local[idx[:, 1]]
    i_coil = weight * (current[idx[:, 2]] - current[idx[:, 3]])
    n = element.n_conductors - 1
    return float(n * np.max(np.abs(v_coil) * np.abs(i_coil)) / element.rating_va)


def rated_lines(model: ElectricalModel) -> list[Element]:
    """The enabled lines and switches with a declared ampacity (``rating_a > 0``), by name."""
    found = [
        e
        for e in model.elements
        if e.enabled
        and e.element_class in LINE_CLASSES
        and e.rating_a is not None
        and e.rating_a > 0
    ]
    return sorted(found, key=lambda e: e.name)


def line_loading(element: Element, v: NDArray[np.complex128]) -> float:
    """Largest conductor loading of a rated line or switch at node voltages ``v`` (V):
    ``max |I_k| / rating_a`` over every conductor, phases and neutral, at both ends, ``I`` (A)
    from the Yprim; 1 at the ampacity, 0 without conductors."""
    assert element.yprim is not None
    assert element.rating_a
    local = np.array([0.0 if n == GROUND else v[n] for n in element.local_nodes()])
    current = element.yprim @ local
    return float(np.max(np.abs(current), initial=0.0) / element.rating_a)
