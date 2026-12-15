"""Which networks the OPF problem covers, and why the others are left out.

The problem of :mod:`gridfm_datakit_distr.opf.problem` covers networks whose power-delivery
elements (lines, switches, transformers, capacitors, reactors) enter through their admittances at
the network state, with one voltage source grounded at its second terminal, loads, PV units
(``Generator.pv_<load>``), wind units (``Generator.wind_<load>``, inverters as PV) and storage
units (``Generator.bess_<load>``, active power fixed at their set-point) connected wye (phases to a
neutral node
or to ground) or delta (one to three phases)
(:func:`~gridfm_datakit_distr.model.pairs.unit_branches`), and dispatchable generators
(``Generator.dg_<load>``). Other generators, PV systems and ``Storage`` elements are not covered
yet. Also the OPF's bounds (:class:`OPFBounds`), evaluated at given voltages
(:func:`vpn_bounds`, :func:`voltage_excess`, :func:`transformer_loading`, :func:`line_loading`)
and on a unit's output (:func:`relative_excess`), which the capacity of the dispatchable
generators, the verification of a dispatch and its evaluation use without the OPF, the statuses
of an OPF row (:data:`LABEL_STATUSES`) with the test of a label (:func:`is_opf_label`,
:func:`opf_label_mask`), and the terms of the objective the labels, the evaluation and the factor
graph share (:func:`tiebreak`, :func:`zip_deviation_w`, :class:`ObjectiveSettings`). No CasADi
here: the check runs without the ``opf`` extra.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast, get_args

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import ArrayLike, NDArray

from gridfm_datakit_distr.model.classes import LINE_CLASSES, MODEL_PD_CLASSES
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element, zip_power
from gridfm_datakit_distr.model.ground import conventional_zones, floating_zones, is_fed
from gridfm_datakit_distr.model.pairs import (
    pair_nominal_v,
    pair_voltages,
    unit_branches,
    voltage_bound_pairs,
)
from gridfm_datakit_distr.model.source import Source, SourcePowerAt
from gridfm_datakit_distr.model.units import BESS_PREFIX, DG_PREFIX, PV_PREFIX, WIND_PREFIX

FloatArray = NDArray[np.float64]
PV_UNIT, BESS_UNIT, DG_UNIT = (f"generator.{p}_" for p in (PV_PREFIX, BESS_PREFIX, DG_PREFIX))
"""Lower-case name prefixes of the generators the variants place (:func:`generator_name`): PV
units; storage units, fixed injections in the OPF; dispatchable generators, controls of the OPF
after the PV and wind units."""
WIND_UNIT = f"generator.{WIND_PREFIX}_"
"""Wind units: controls of the OPF after the PV units, with the same inverter limits."""
GROUND_OHM = 1e-8
"""Impedance (ohm) at or below which a one-conductor element from a node to ground is an ideal
ground (:func:`ideal_grounds`): PowerModelsDistribution's ``transform_loops!`` treats a series
impedance at or below the same 1e-8 ohm as a short circuit."""
MAX_NAMES = 3
TOLERANCE_PU = 1e-6
"""Largest voltage difference and bound excess accepted in the OpenDSS verification of a dispatch,
per unit (:mod:`gridfm_datakit_distr.opf.verify`, :mod:`gridfm_datakit_distr.evaluation.opf`)."""
SOLVED = "Solve_Succeeded"
"""The only Ipopt status that counts as solved."""
FIXED_FEASIBLE = "fixed_feasible"
"""Status of a class-A scenario with nothing free (PV and wind units without available power or a
reactive range, dispatchable generators out of service or absent): the NLP's equations are the
power flow's, whose solution meets every bound, so the power flow at p = q = 0 is the label. Not
solved with Ipopt; verified in OpenDSS and written to ``opf/opf_der`` and
``opf/opf_node_results``."""
NO_FREE_VARIABLE = "no_free_variable"
"""Status of a class-B scenario whose PV units, wind units and dispatchable generators are all
fixed: none placed, PV and wind units without available power or a reactive range, generators out
of service (availability 0). Not solved: nothing can move to remove the violation."""
LABEL_STATUSES = frozenset({SOLVED, FIXED_FEASIBLE})
"""``opf_status`` values that can carry an OPF label: one does when its dispatch is also
verified (:func:`is_opf_label`)."""


def is_opf_label(status: str, verified: bool | None) -> bool:
    """Whether an ``opf/opf_meta`` row is an OPF label: ``status`` in :data:`LABEL_STATUSES` and
    the dispatch verified in OpenDSS (``verified`` True). Only labels have rows in ``opf_der`` and
    ``opf_node_results``, a curtailment and active-limit counts."""
    return status in LABEL_STATUSES and verified is True


def opf_label_mask(table: pa.Table) -> pa.ChunkedArray[pa.BooleanScalar]:
    """:func:`is_opf_label` of each row of ``opf/opf_meta`` rows ``table`` (columns
    ``opf_status`` and ``verified``; a null ``verified`` is no label)."""
    status = pc.is_in(table["opf_status"], pa.array(sorted(LABEL_STATUSES)))
    verified = table["verified"]
    mask = pc.and_(status, pc.and_kleene(pc.is_valid(verified), verified))  # null: False
    return cast("pa.ChunkedArray[pa.BooleanScalar]", mask)  # the stubs make it an Array


def unsupported_reason(
    model: ElectricalModel, *, placed_generators: Collection[str] | None = None
) -> str | None:
    """Why the OPF cannot cover ``model``, or None. Generation supplies the variant's exact
    generator names (empty for the base network). Standalone models use the naming convention."""
    placed = None if placed_generators is None else set(placed_generators)
    reasons: dict[str, list[str]] = {}
    for element in model.elements:
        if element.enabled:
            why = _reason(model, element, placed)
            if why is not None:
                reasons.setdefault(why, []).append(element.name)
    sources = sum(e.enabled and e.element_class == "vsource" for e in model.elements)
    if sources != 1:
        reasons.setdefault(f"{sources} voltage sources, the OPF needs exactly one", [])
    dead = sorted({model.nodes[i].bus for z in floating_zones(model) if not is_fed(model, z)
                   for i in z})  # fmt: skip
    if dead:
        reasons["buses no source reaches (floating, behind open elements)"] = dead
    if not reasons:
        return None
    return "; ".join(_listed(why, names) for why, names in reasons.items())


def _listed(why: str, names: list[str]) -> str:
    if not names:
        return why
    more = f" (+{len(names) - MAX_NAMES} more)" if len(names) > MAX_NAMES else ""
    return f"{why}: {', '.join(names[:MAX_NAMES])}{more}"


def _reason(model: ElectricalModel, element: Element, placed: set[str] | None) -> str | None:
    cls = element.element_class
    if cls in MODEL_PD_CLASSES:  # they enter through their admittances at the network state
        return None
    if cls == "vsource":
        grounded = all(n == GROUND for terminal in element.terminals[1:] for n in terminal)
        return None if grounded else "voltage source not grounded at its second terminal"
    if cls == "generator":
        if placed is not None:
            if element.name not in placed:
                return "generator not placed by the variant"
        elif not element.name.lower().startswith((PV_UNIT, WIND_UNIT, BESS_UNIT, DG_UNIT)):
            return "generator that is not a PV, wind, storage or DG unit"
    if cls in ("load", "generator"):
        covered = unit_branches(model, element) is not None
        return None if covered else f"{cls} with a connection not covered by the OPF"
    return f"{cls} not covered by the OPF yet"


def vpn_bounds(
    model: ElectricalModel, vmin_pu: float, vmax_pu: float, v_nev_max_v: float | None = None
) -> tuple[NDArray[np.int64], FloatArray, FloatArray]:
    """:func:`~gridfm_datakit_distr.model.pairs.voltage_bound_pairs` and the bounds (V) of their
    voltage magnitudes: ``vmin_pu`` and ``vmax_pu`` times the pair's nominal voltage
    (:func:`pair_nominal_v`). With ``v_nev_max_v`` (V), then each :func:`nev_nodes` node to
    :data:`GROUND`, bounded by 0 and ``v_nev_max_v``: its neutral-to-earth voltage."""
    pairs = voltage_bound_pairs(model)
    nominal = pair_nominal_v(model, pairs)
    lo, hi = vmin_pu * nominal, vmax_pu * nominal
    if v_nev_max_v is None:
        return pairs, lo, hi
    nev = nev_nodes(model)
    pairs = np.r_[pairs, np.c_[nev, np.full(nev.size, GROUND)]].astype(np.int64)
    return pairs, np.r_[lo, np.zeros(nev.size)], np.r_[hi, np.full(nev.size, v_nev_max_v)]


def nev_nodes(model: ElectricalModel) -> NDArray[np.int64]:
    """The neutral nodes whose voltage to earth a neutral-to-earth cap bounds: every neutral
    but an ideal ground (:func:`ideal_grounds`, at 0 V) and a node of a zone whose voltage to
    ground is a numerical convention (:func:`conventional_zones`)."""
    skip = {i for z in conventional_zones(model) for i in z} | set(ideal_grounds(model).tolist())
    nodes = [n.idx for n in model.nodes if n.conductor == "n" and n.idx not in skip]
    return np.array(nodes, dtype=np.int64)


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
    vpn = np.abs(pair_voltages(v, pairs))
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


def enabled_by_name(model: ElectricalModel, element_class: str) -> list[Element]:
    """The enabled elements of ``element_class``, by name."""
    found = [e for e in model.elements if e.enabled and e.element_class == element_class]
    return sorted(found, key=lambda e: e.name)


def generator_units(
    model: ElectricalModel,
) -> tuple[list[Element], list[Element], list[Element], list[Element]]:
    """The enabled generators by name, split by their name's prefix: PV units (every other
    generator), wind units, storage units and dispatchable generators."""
    generators = enabled_by_name(model, "generator")

    def prefixed(prefix: str) -> list[Element]:
        return [e for e in generators if e.name.lower().startswith(prefix)]

    pvs = [e for e in generators if not e.name.lower().startswith((WIND_UNIT, BESS_UNIT, DG_UNIT))]
    return pvs, prefixed(WIND_UNIT), prefixed(BESS_UNIT), prefixed(DG_UNIT)


def rated_transformers(model: ElectricalModel) -> list[Element]:
    """The enabled transformers with a rating (``rating_va``), by name."""
    return [e for e in enabled_by_name(model, "transformer") if e.rating_va]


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


def ideal_grounds(model: ElectricalModel) -> NDArray[np.int64]:
    """Nodes tied to ground by a one-conductor, two-terminal element of at most
    :data:`GROUND_OHM`, such as the near-zero reactor OpenDSS needs to ground an explicit neutral.
    Each becomes an ideal ground, as OpenDSS's node 0: its voltage is 0, it has no KCL row (ground
    takes whatever flows in) and the element itself, whose admittance enters only that row,
    drops out. A stiff admittance in a KCL row turns rounding into residuals far above the
    solver's tolerance."""
    nodes = []
    for e in model.pd_elements():
        if e.n_terminals == 2 and e.n_conductors == 1 and e.yprim is not None:
            (a,), (b,) = e.terminals
            if (a == GROUND) != (b == GROUND) and abs(e.yprim[0, 1]) * GROUND_OHM >= 1.0:
                nodes.append(b if a == GROUND else a)
    return np.unique(np.array(nodes, dtype=np.int64))


def live_source(model: ElectricalModel, source: Source) -> Source:
    """``source`` without its nodes tied to ideal ground (:func:`ideal_grounds`), the source the
    OPF sees; ``ValueError`` if such a node has a nonzero ideal voltage."""
    on = np.isin(source.nodes, ideal_grounds(model))
    if np.any(source.e_v[on] != 0):
        raise ValueError("a source node tied to ideal ground has a nonzero ideal voltage")
    return Source(source.nodes[~on], source.y_s[np.ix_(~on, ~on)], source.e_v[~on])


@dataclass(frozen=True, slots=True, eq=False)
class OPFBounds:
    """What the OPF of a network state bounds, as its verification and its labels read it."""

    pv_names: tuple[str, ...]
    """PV generators by name: the order of the variant's PV units."""
    dg_names: tuple[str, ...]
    """Dispatchable generators by name, the controls after the PV and wind units."""
    pairs: NDArray[np.int64]
    """Phase and neutral node (or second phase) of every bounded voltage, then, with a
    neutral-to-earth cap, each capped neutral and :data:`GROUND` (:func:`vpn_bounds`)."""
    vpn_lo_v: FloatArray
    """Lower bound of each pair's voltage magnitude (V); 0 on a capped neutral."""
    vpn_hi_v: FloatArray
    """Upper bound of each pair's voltage magnitude (V)."""
    conventional: list[NDArray[np.int64]]
    """Zones whose voltage to ground is a numerical convention: only differences count."""
    transformer_names: tuple[str, ...]
    """Transformers whose coil loading is bounded by their rating (:func:`rated_transformers`)."""
    line_names: tuple[str, ...]
    """Lines and switches whose conductor currents are bounded by their ampacity
    (:func:`rated_lines`)."""
    s_base_va: float
    """Power base of the NLP's scaling (VA)."""
    wind_names: tuple[str, ...] = ()
    """Wind generators by name, the controls after the PV units: the order of the variant's wind
    units."""
    bess_names: tuple[str, ...] = ()
    """Storage generators by name, the controls after the wind units: the order of the variant's
    units."""

    @property
    def inverter_names(self) -> tuple[str, ...]:
        """The PV and wind units."""
        return self.pv_names + self.wind_names

    @property
    def circle_names(self) -> tuple[str, ...]:
        """The units bounded by a capability circle: PV, wind, then dispatchable generators (a
        storage unit's box lies within its circle)."""
        return self.inverter_names + self.dg_names

    @property
    def control_names(self) -> tuple[str, ...]:
        """The controls of the OPF in its order: PV, wind, storage, then dispatchable
        generators."""
        return self.inverter_names + self.bess_names + self.dg_names


def build_bounds(
    model: ElectricalModel,
    vmin_pu: float,
    vmax_pu: float,
    s_base_va: float,
    v_nev_max_v: float | None = None,
) -> OPFBounds:
    """The :class:`OPFBounds` of ``model`` with voltage bounds ``vmin_pu``, ``vmax_pu`` and the
    neutral-to-earth cap ``v_nev_max_v`` (V; None: none) (:func:`vpn_bounds`), and power base
    ``s_base_va`` (VA)."""
    pvs, winds, bess, dgs = generator_units(model)
    pairs, lo, hi = vpn_bounds(model, vmin_pu, vmax_pu, v_nev_max_v)
    return OPFBounds(
        pv_names=tuple(e.name for e in pvs),
        wind_names=tuple(e.name for e in winds),
        bess_names=tuple(e.name for e in bess),
        dg_names=tuple(e.name for e in dgs),
        pairs=pairs,
        vpn_lo_v=lo,
        vpn_hi_v=hi,
        conventional=[np.array(z, dtype=np.int64) for z in conventional_zones(model)],
        transformer_names=tuple(e.name for e in rated_transformers(model)),
        line_names=tuple(e.name for e in rated_lines(model)),
        s_base_va=s_base_va,
    )


# ----------------------------------------------------------------- terms of the objective


def tiebreak(eps_pu: float, s_rated_va: ArrayLike) -> FloatArray:
    """The ``economic`` preset's tie-break coefficient of each unit: ``eps_pu / s_rated`` (per W^2
    or var^2), ``s_rated`` its ``scenarios/der.s_rated_va`` (VA); 0 where ``s_rated`` is not
    positive. ``c2 = p_tiebreak_pu / s_rated`` makes the cost of a unit's active power strictly
    convex, its marginal cost at the rating ``2 p_tiebreak_pu`` per W; ``q_tiebreak_pu`` likewise
    on its reactive power."""
    s = np.asarray(s_rated_va, dtype=np.float64)
    return np.divide(eps_pu, s, out=np.zeros(s.shape), where=s > 0)


def zip_deviation_w(
    model: ElectricalModel, v: NDArray[np.complex128], names: Sequence[str], p_w: ArrayLike
) -> float:
    """``sum (P_0 / n) (z_p u^2 + i_p u + p_p - 1)`` over the branches of the ZIP loads among
    ``names`` (``Element.zip``; set-points ``p_w``, W, in that order) at node voltages ``v`` (V),
    ``u = |V_a - V_b| / V_0``: how much more active power they draw than at their set-points.
    0 without ZIP loads."""
    by_name = {e.name: e for e in model.elements}
    total = 0.0
    for name, p0 in zip(names, np.asarray(p_w, dtype=np.float64), strict=True):
        e = by_name[name]
        if e.zip is None:
            continue
        branches = unit_branches(model, e)
        if branches is None:
            raise ValueError(f"{name}: connection not covered")
        dv = pair_voltages(v, np.array(branches, dtype=np.int64).reshape(-1, 2))
        share = np.full(len(branches), p0 / len(branches), dtype=np.complex128)
        drawn = zip_power(share, np.abs(dv) / e.zip.v_rated_v, np.array(e.zip.weights))
        total += float(np.sum(drawn.real - share.real))
    return total


ZIPObjective = Literal["import_cost", "loss_aware"]
"""``opf.zip_objective`` (:class:`~gridfm_datakit_distr.opf.problem.OPFProblem`)."""


@dataclass(frozen=True, slots=True)
class ObjectiveSettings:
    """What a dataset's OPF objective adds to its stored costs (``opf_meta``, ``opf_der``), from
    its manifest's config: the reactive tie-break, the ZIP objective and where the source's power
    is read. A key the config lacks (a dataset made before it existed) takes the value that
    reproduces the labels of that time: no tie-break, ``import_cost``, ``ideal``."""

    q_tiebreak_pu: float = 0.0
    zip_objective: ZIPObjective = "import_cost"
    source_power_at: SourcePowerAt = "ideal"

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> ObjectiveSettings:
        """The settings of a resolved config (``manifest.json``'s ``config``); ``ValueError`` on
        a value outside the choices."""
        opf = config.get("opf") or {}
        costs = opf.get("costs") or {}
        q = costs.get("q_tiebreak_pu", 0.0) if costs.get("preset") == "economic" else 0.0
        zip_objective = opf.get("zip_objective", "import_cost")
        at = opf.get("source_power_at", "ideal")
        if zip_objective not in get_args(ZIPObjective) or at not in get_args(SourcePowerAt):
            raise ValueError(f"unknown opf.zip_objective {zip_objective!r} or source_power_at "
                             f"{at!r}")  # fmt: skip
        return cls(q_tiebreak_pu=float(q), zip_objective=zip_objective, source_power_at=at)
