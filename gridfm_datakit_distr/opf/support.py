"""Which networks the OPF problem covers, and why the others are left out.

The problem of :mod:`gridfm_datakit_distr.opf.problem` covers networks whose power-delivery
elements (lines, switches, transformers, capacitors, reactors) enter through their admittances at
the network state, with one voltage source grounded at its second terminal, loads, PV units
(``Generator.pv_<load>``), wind units (``Generator.wind_<load>``, inverters as PV) and storage
units (``Generator.bess_<load>``, active power fixed at their set-point) connected wye (phases to a
neutral node
or to ground) or delta (one to three phases)
(:func:`~gridfm_datakit_distr.model.pairs.unit_branches`), dispatchable generators
(``Generator.dg_<load>``) and the network's own generators, PV systems and ``Storage`` elements
(:func:`own_units`), held at the power they deliver in the scenario's power flow: covered at
OpenDSS ``model=1`` (constant power; a PV system or storage unit also ``balanced=no``), where
their power splits equally over their branches, when the compiled circuit is given to check it
(:func:`unsupported_reason`). Also the OPF's bounds (:class:`OPFBounds`), evaluated at given
voltages (:func:`vpn_bounds`, :func:`voltage_excess`, :func:`transformer_loading`,
:func:`line_loading`) and on a unit's output (:func:`relative_excess`), which the capacity of the
dispatchable generators, the verification of a dispatch and its evaluation use without the OPF,
the constraint data of a network state (:func:`model_constraints`, with the pre-built
:class:`TransformerThermal` and :class:`LineThermal` records) that the verification, the
labelling and the evaluation share through :mod:`~gridfm_datakit_distr.opf.constraints`, and the
terms of the objective the labels, the evaluation and the factor graph share
(:func:`tiebreak`, :func:`source_cost`, :func:`zip_deviation_w`, :class:`ObjectiveSettings`).
The statuses of an OPF row and the test of a label (:data:`LABEL_STATUSES`, :func:`is_opf_label`,
:func:`opf_label_mask`) are re-exported from :mod:`gridfm_datakit_distr.io.opf_status`, where they
live so that ``io/`` never imports ``opf/``. No CasADi here: the check runs without the ``opf``
extra.
"""

from __future__ import annotations

import functools
import itertools
import threading
import weakref
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar, get_args

import numpy as np
from numpy.typing import ArrayLike, NDArray

from gridfm_datakit_distr.io.opf_status import (
    FIXED_FEASIBLE as FIXED_FEASIBLE,
)
from gridfm_datakit_distr.io.opf_status import (
    LABEL_STATUSES as LABEL_STATUSES,
)
from gridfm_datakit_distr.io.opf_status import (
    NO_FREE_VARIABLE as NO_FREE_VARIABLE,
)
from gridfm_datakit_distr.io.opf_status import (
    SOLVED as SOLVED,
)
from gridfm_datakit_distr.io.opf_status import (
    is_opf_label as is_opf_label,
)
from gridfm_datakit_distr.io.opf_status import (
    opf_label_mask as opf_label_mask,
)
from gridfm_datakit_distr.model.cache import BoundedCache
from gridfm_datakit_distr.model.classes import LINE_CLASSES, MODEL_PD_CLASSES, UNIT_CLASSES
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element, zip_power
from gridfm_datakit_distr.model.extraction import MAX_CACHED_STATES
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


def unsupported_reason(
    model: ElectricalModel, *, unit_models: Mapping[str, tuple[int, bool]] | None = None
) -> str | None:
    """Why the OPF cannot cover ``model``, or None. ``unit_models``: the OpenDSS ``model`` and
    ``balanced`` of every enabled generator, PV system and storage unit by lower-case full name
    (:func:`~gridfm_datakit_distr.extract.extract_electrical.unit_models` of the compiled
    circuit), which must be ``model=1`` (and ``balanced=no`` on a PV system or storage unit): the
    OPF holds such a unit at constant power, split equally over its branches. A generator reads
    ``balanced`` only at ``model=7``: at ``model=1`` its terminal currents with ``balanced=yes``
    are those with ``balanced=no`` (measured on wye and delta units under unbalanced voltages).
    None: the connections alone."""
    reasons: dict[str, list[str]] = {}
    for element in model.elements:
        if element.enabled:
            why = _reason(model, element, unit_models)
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


def _reason(
    model: ElectricalModel, element: Element, models: Mapping[str, tuple[int, bool]] | None
) -> str | None:
    cls = element.element_class
    if cls in MODEL_PD_CLASSES:  # they enter through their admittances at the network state
        return None
    if cls == "vsource":
        grounded = all(n == GROUND for terminal in element.terminals[1:] for n in terminal)
        return None if grounded else "voltage source not grounded at its second terminal"
    if cls not in UNIT_CLASSES:
        return f"{cls} not covered by the OPF yet"
    if unit_branches(model, element) is None:
        return f"{cls} with a connection not covered by the OPF"
    if models is None or cls == "load":
        return None
    number, balanced = models[element.name.lower()]
    if number == 1 and not (balanced and cls != "generator"):
        return None
    needs = "model=1" if cls == "generator" else "model=1 balanced=no"
    return (f"{cls} of OpenDSS model={number}{' balanced=yes' if balanced else ''}, not the "
            f"constant power ({needs}) the OPF holds it at")  # fmt: skip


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


def voltage_excess_at(
    vpn: FloatArray, lo_v: FloatArray, hi_v: FloatArray, nominal_v: FloatArray
) -> float:
    """Largest excess of the voltage magnitudes ``vpn`` (V) over their bounds ``[lo_v, hi_v]``
    (V), per unit of each pair's nominal voltage ``nominal_v`` (V); 0 within the bounds. The core
    of :func:`voltage_excess` and of
    :func:`~gridfm_datakit_distr.opf.constraints.voltage_excess_pu`, which takes the nominal
    voltages pre-built."""
    over = np.maximum(vpn - hi_v, lo_v - vpn) / nominal_v
    return max(float(np.max(over, initial=0.0)), 0.0)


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
    return voltage_excess_at(
        np.abs(pair_voltages(v, pairs)), lo_v, hi_v, pair_nominal_v(model, pairs)
    )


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


TrafoThermalMode = Literal["current", "power", "both"]
"""``networks.trafo_thermal_mode``: what holds a transformer to its ratings
(:func:`transformer_loading`)."""
FIT_REL_TOL = 1e-9
"""Largest relative residual of the per-phase model of a transformer's Yprim
(:func:`thermal_rows`)."""


@dataclass(frozen=True, slots=True, eq=False)
class ThermalRows:
    """The thermal limits of a rated transformer, one row each, linear in its local voltages ``V``
    (V; a position on ground at 0): the row's current ``current @ V`` (A), its voltage
    ``voltage @ V`` (V), its rated current ``rating_a`` (A; NaN without a stored one) and its
    share of its winding's rating ``share_va`` (VA, the rating over the winding's phases; 0 on a
    terminal, which ``power`` does not bound).

    A row is a coil (``is_coil``), every phase of every winding, or a terminal (bushing) of a
    three-phase delta winding, rated √3 times its coils' current; a bushing's voltage is its
    conductor's to the mean of the winding's three, the phase-to-neutral voltage of the delta's
    balanced equivalent."""

    current: NDArray[np.complex128]
    voltage: FloatArray
    rating_a: FloatArray
    share_va: FloatArray
    is_coil: NDArray[np.bool_]

    def loading(self, local_v: NDArray[np.complex128], mode: TrafoThermalMode) -> FloatArray:
        """Each row's loading at local voltages ``local_v`` (``(n_pos,)``, or ``(n_pos, k)``
        for ``k`` states; 1 at its limit): ``|I| / rating_a`` (``current``),
        ``n |V| |I| / rating`` (``power``), the larger of the two (``both``); 0 on a row rated
        0 (no limit)."""
        i = np.abs(self.current @ local_v)
        out = []
        if mode in ("current", "both"):
            out.append(_per(i, self.rated_a()))
        if mode in ("power", "both"):
            out.append(_per(np.abs(self.voltage @ local_v) * i, self.share_va))
        return np.asarray(np.max(out, axis=0), dtype=np.float64)

    def rated_a(self) -> FloatArray:
        """``rating_a``; ``ValueError`` if a winding has no stored rated current."""
        if np.isnan(self.rating_a).any():
            raise ValueError("a transformer without rated coil currents (winding_rating_a): "
                             "trafo_thermal_mode 'power' only")  # fmt: skip
        return self.rating_a


def _per(x: FloatArray, rating: FloatArray) -> FloatArray:
    """``x / rating`` row by row, 0 where the rating is not positive (no limit)."""
    r = rating.reshape(rating.shape + (1,) * (x.ndim - 1))
    return np.divide(x, r, out=np.zeros(x.shape), where=r > 0)


T = TypeVar("T")

_MAX_CACHED_ELEMENTS = 4096
"""Elements whose derived data (thermal rows, thermal records) the caches below keep."""

_CACHE_LOCK = threading.Lock()
"""Guards every cache of this module (the checks run in worker threads as well as processes)."""


def _per_element(
    cache: BoundedCache[int, tuple[Element, T]], element: Element, make: Callable[[Element], T]
) -> T:
    """``make(element)``, computed once per element object and kept in a bounded cache keyed by
    its ``id``: the element itself is held in the value, so an address is never reused while its
    entry lives."""
    with _CACHE_LOCK:
        hit = cache.get(id(element))
    if hit is not None and hit[0] is element:
        return hit[1]
    value = make(element)
    with _CACHE_LOCK:
        cache.set(id(element), (element, value))
    return value


_THERMAL_ROWS: BoundedCache[int, tuple[Element, ThermalRows]] = BoundedCache(_MAX_CACHED_ELEMENTS)
"""The :class:`ThermalRows` of the rated transformers met most recently, by element ``id``."""


def thermal_rows(element: Element) -> ThermalRows:
    """The :class:`ThermalRows` of a rated transformer: the current of every coil, exact in
    OpenDSS's model, and of every bushing of a three-phase delta winding. Fitted once per element
    object and cached (bounded); the arrays are read-only, so no caller can mutate the cached
    rows.

    OpenDSS models a transformer of ``n`` phases as ``n`` identical single-phase units, one per
    phase (core limb), each of the ``W`` windings' coils on it, coupled by a ``W x W`` admittance
    ``Y_c``, plus a shunt to ground at some terminals (the anti-float admittance, a neutral's
    ``Rneut``): ``Yprim = Aᵀ (I_n ⊗ Y_c) A + diag(d)``, ``A`` the coils' voltages from the
    terminals' (a wye coil from its phase conductor to the winding's last conductor, a
    single-phase winding's from its first to its second, a three-phase delta's ``k`` between
    conductors ``k`` and ``k ± 1``, the direction read from the fit). ``Y_c`` and ``d`` are
    fitted to the Yprim (least squares, unique; ``ValueError`` when the residual exceeds
    :data:`FIT_REL_TOL` of it), so each coil's current is ``(I_n ⊗ Y_c) A V``: a delta coil's
    includes the zero-sequence current that circulates in the delta, which its terminals do not
    see (a single-phase load behind a Dyn transformer loads one primary coil, at its share of the
    rating, at a third of the rating's apparent power), and the magnetising current of winding 1.
    The shunts at the terminals are not in the coils (they are in a bushing's current). Ratings:
    ``winding_rating_va`` and ``winding_rating_a`` of each winding (without them,
    ``rating_va`` for every winding and no rated current; a rating of 0, no limit)."""
    return _per_element(_THERMAL_ROWS, element, _fit_thermal_rows)


def _fit_thermal_rows(element: Element) -> ThermalRows:
    """The fit behind :func:`thermal_rows`, which caches the result per element object."""
    assert element.yprim is not None
    assert element.rating_va
    c, w, y = element.n_conductors, element.n_terminals, element.yprim
    va = element.winding_rating_va or (element.rating_va,) * w
    amps = element.winding_rating_a or (np.nan,) * w
    current, a, delta = _coil_model(y.tobytes(), y.shape[0], c)
    n_ph = c - 1
    winding = np.tile(np.arange(w), n_ph)  # rows: phase-major, then winding
    voltage = [a]
    rows_i = [current]
    rated_a = [np.asarray(amps, dtype=np.float64)[winding]]
    share = [np.asarray(va, dtype=np.float64)[winding] / n_ph]
    coil = [np.ones(len(winding), dtype=bool)]
    for t in np.flatnonzero(delta):
        pos = t * c + np.arange(3)
        u = np.zeros((3, w * c))
        u[np.arange(3), pos] = 1.0
        u[:, pos] -= 1.0 / 3.0
        voltage.append(u)
        rows_i.append(y[pos])
        rated_a.append(np.full(3, np.sqrt(3) * float(amps[t])))
        share.append(np.zeros(3))  # power mode bounds the coils alone
        coil.append(np.zeros(3, dtype=bool))
    rows = ThermalRows(
        current=np.vstack(rows_i).astype(np.complex128),
        voltage=np.vstack(voltage),
        rating_a=np.concatenate(rated_a),
        share_va=np.concatenate(share),
        is_coil=np.concatenate(coil),
    )
    for arr in (rows.current, rows.voltage, rows.rating_a, rows.share_va, rows.is_coil):
        arr.setflags(write=False)  # cached by :func:`thermal_rows`: no caller may mutate them
    return rows


@functools.lru_cache(maxsize=4096)
def _coil_model(
    yprim: bytes, n_pos: int, c: int
) -> tuple[NDArray[np.complex128], FloatArray, NDArray[np.bool_]]:
    """Coil currents ``(n_ph W, n_pos)`` (rows phase-major, then winding), coil voltages
    ``A`` and which windings are three-phase deltas, of a transformer's Yprim (bytes of a
    complex128 ``(n_pos, n_pos)``, ``c`` conductors per terminal): :func:`thermal_rows`. The
    arrays are read-only: the cache hands them to every caller of the same Yprim."""
    y = np.frombuffer(yprim, dtype=np.complex128).reshape(n_pos, n_pos)
    w, n_ph = n_pos // c, c - 1
    last = np.arange(w) * c + c - 1
    delta = np.array([c == 4 and not (y[k].any() or y[:, k].any()) for k in last])
    eye = np.eye(n_pos)
    shunts = [np.outer(e, e).ravel() for e in eye]
    best: tuple[float, NDArray[np.complex128], FloatArray] | None = None
    for turns in itertools.product((1, 2), repeat=int(delta.sum())):  # to k+1 or k-1 (mod 3)
        step = iter(turns)
        a = np.zeros((n_ph, w, n_pos))
        for t in range(w):
            shift = next(step) if delta[t] else 0
            for k in range(n_ph):
                a[k, t] += eye[t * c + k]
                a[k, t] -= eye[t * c + (k + shift) % 3] if delta[t] else eye[last[t]]
        # Yprim = sum_k A_k^T Y_c A_k + diag(d): linear in the W^2 + n_pos unknowns
        coupling = [np.einsum("ki,kj->ij", a[:, p], a[:, q]).ravel()
                    for p in range(w) for q in range(w)]  # fmt: skip
        m = np.array(coupling + shunts).T
        x, _, rank, _ = np.linalg.lstsq(m, y.ravel(), rcond=None)
        if rank < m.shape[1]:
            continue
        residual = float(np.linalg.norm(m @ x - y.ravel()) / np.linalg.norm(y))
        if best is None or residual < best[0]:
            y_c = x[: w * w].reshape(w, w)
            currents = np.einsum("pq,kqj->kpj", y_c, a).reshape(-1, n_pos)
            best = (residual, currents, a.reshape(-1, n_pos))
    if best is None or not best[0] <= FIT_REL_TOL:
        found = "no full-rank fit" if best is None else f"a residual of {best[0]:.1e}"
        raise ValueError(f"a transformer Yprim outside OpenDSS's per-phase model ({found})")
    currents, coil_v = best[1], best[2]
    for arr in (currents, coil_v, delta):
        arr.setflags(write=False)
    return currents, coil_v, delta


def _node_map(element: Element) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """The local node index of every position of ``element`` (0 at the positions on
    :data:`GROUND`, whose voltage is never read) and the mark of those positions."""
    nodes = np.array(element.local_nodes(), dtype=np.int64)
    at_ground = nodes == GROUND
    nodes[at_ground] = 0
    return nodes, at_ground


def _local_voltages(
    nodes: NDArray[np.int64], at_ground: NDArray[np.bool_], v: NDArray[np.complex128]
) -> NDArray[np.complex128]:
    """The local voltages (V) at node voltages ``v`` (V): ``v`` at each position's node, 0 at the
    positions on ground."""
    local = v[nodes]
    local[at_ground] = 0.0
    return local


@dataclass(frozen=True, slots=True, eq=False)
class TransformerThermal:
    """A rated transformer's thermal data pre-built for the constraint checks: its name, its
    local node map and its cached :class:`ThermalRows` (:func:`thermal_rows`)."""

    name: str
    nodes: NDArray[np.int64]
    """Local node index of every position; the positions on ground index 0 and are marked in
    ``at_ground``."""
    at_ground: NDArray[np.bool_]
    rows: ThermalRows

    def loading(self, v: NDArray[np.complex128], mode: TrafoThermalMode) -> float:
        """The largest loading of its rows at node voltages ``v`` (V) in ``mode``: 1 at a limit,
        as :func:`transformer_loading`."""
        local = _local_voltages(self.nodes, self.at_ground, v)
        return float(np.max(self.rows.loading(local, mode)))


@dataclass(frozen=True, slots=True, eq=False)
class LineThermal:
    """A rated line or switch's ampacity data pre-built for the constraint checks: its name, its
    local node map, its Yprim and its ampacity."""

    name: str
    nodes: NDArray[np.int64]
    """Local node index of every position; the positions on ground index 0 and are marked in
    ``at_ground``."""
    at_ground: NDArray[np.bool_]
    yprim: NDArray[np.complex128]
    """The element's own Yprim (S), shared, not copied."""
    rating_a: float
    """The ampacity (A) of every conductor."""

    def loading(self, v: NDArray[np.complex128]) -> float:
        """The largest conductor loading at node voltages ``v`` (V): 1 at the ampacity, as
        :func:`line_loading`."""
        current = self.yprim @ _local_voltages(self.nodes, self.at_ground, v)
        return float(np.max(np.abs(current), initial=0.0) / self.rating_a)


_TRANSFORMER_THERMAL: BoundedCache[int, tuple[Element, TransformerThermal]] = BoundedCache(
    _MAX_CACHED_ELEMENTS
)
"""The :class:`TransformerThermal` records of the rated transformers met most recently."""
_LINE_THERMAL: BoundedCache[int, tuple[Element, LineThermal]] = BoundedCache(_MAX_CACHED_ELEMENTS)
"""The :class:`LineThermal` records of the rated lines and switches met most recently."""


def transformer_thermal(element: Element) -> TransformerThermal:
    """The :class:`TransformerThermal` of a rated transformer, built once per element object and
    cached (bounded), so a per-scenario loop never refits the coil model."""
    return _per_element(_TRANSFORMER_THERMAL, element, _build_transformer_thermal)


def _build_transformer_thermal(element: Element) -> TransformerThermal:
    assert element.yprim is not None
    assert element.rating_va
    nodes, at_ground = _node_map(element)
    return TransformerThermal(
        name=element.name, nodes=nodes, at_ground=at_ground, rows=thermal_rows(element)
    )


def line_thermal(element: Element) -> LineThermal:
    """The :class:`LineThermal` of a rated line or switch, built once per element object and
    cached (bounded)."""
    return _per_element(_LINE_THERMAL, element, _build_line_thermal)


def _build_line_thermal(element: Element) -> LineThermal:
    assert element.yprim is not None
    assert element.rating_a
    nodes, at_ground = _node_map(element)
    return LineThermal(
        name=element.name,
        nodes=nodes,
        at_ground=at_ground,
        yprim=element.yprim,
        rating_a=float(element.rating_a),
    )


def transformer_loading(
    element: Element, v: NDArray[np.complex128], mode: TrafoThermalMode = "current"
) -> float:
    """Largest loading of a rated transformer at node voltages ``v`` (V) over its
    :func:`thermal_rows` in ``mode`` (:data:`TrafoThermalMode`): 1 at a limit. ``current``:
    ``|I_coil| / I_rated`` of every coil of every winding (IEC 60076-7, IEEE C57.91: heating
    follows the current) and ``|I| / (√3 I_rated)`` of every bushing of a delta winding;
    ``power``: ``n |V_coil| |I_coil| / rating`` of every coil (PowerModelsDistribution's,
    pandapower's apparent-power rating, per coil), a bushing having no share of the rating;
    ``both``: the larger. ``|S|`` into a winding would be a lower bound, its phases cancelling."""
    return transformer_thermal(element).loading(v, mode)


def thermal_mode_of(config: Mapping[str, Any]) -> TrafoThermalMode:
    """``networks.trafo_thermal_mode`` of a resolved config (``manifest.json``'s ``config``);
    ``power`` without it (a dataset made before it existed: its labels held the coils' apparent
    power). ``ValueError`` on a value outside the choices."""
    mode = (config.get("networks") or {}).get("trafo_thermal_mode", "power")
    if mode not in get_args(TrafoThermalMode):
        raise ValueError(f"unknown networks.trafo_thermal_mode {mode!r}")
    return mode


def enabled_by_name(model: ElectricalModel, element_class: str) -> list[Element]:
    """The enabled elements of ``element_class``, by name."""
    found = [e for e in model.elements if e.enabled and e.element_class == element_class]
    return sorted(found, key=lambda e: e.name)


def own_units(model: ElectricalModel) -> list[Element]:
    """The network's own enabled units, which the OPF holds at fixed powers, by the naming
    convention: its generators not named as the variants name their units (:data:`PV_UNIT`,
    :data:`WIND_UNIT`, :data:`BESS_UNIT`, :data:`DG_UNIT`), then its PV systems, then its storage
    units, each by name (the order of ``scenarios/der``). Generation knows the variant's units
    and passes the network's own ones by name instead."""
    placed = (PV_UNIT, WIND_UNIT, BESS_UNIT, DG_UNIT)
    own = [e for e in enabled_by_name(model, "generator") if not e.name.lower().startswith(placed)]
    return own + enabled_by_name(model, "pvsystem") + enabled_by_name(model, "storage")


def generator_units(
    model: ElectricalModel, fixed: Collection[str] = ()
) -> tuple[list[Element], list[Element], list[Element], list[Element]]:
    """The enabled generators by name but those of ``fixed`` (the network's own, held at fixed
    powers), split by their name's prefix: PV units (every other generator), wind units, storage
    units and dispatchable generators."""
    generators = [e for e in enabled_by_name(model, "generator") if e.name not in fixed]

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
    return line_thermal(element).loading(v)


def ideal_grounds(model: ElectricalModel) -> NDArray[np.int64]:
    """Nodes tied to ground by a one-conductor, two-terminal element of at most
    :data:`GROUND_OHM`, such as the near-zero reactor OpenDSS needs to ground an explicit neutral.
    Each becomes an ideal ground in the NLP, as OpenDSS's node 0: its voltage is 0, it has no KCL
    row (ground takes whatever flows in) and the element itself, whose admittance enters only that
    row, drops out; the OPF's result then sets its voltage from its row on ``Y_state``. A stiff
    admittance in a KCL row turns rounding into residuals far above the solver's tolerance."""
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
class ModelConstraints:
    """The OPF constraint data of one network state at given voltage limits, built once per model
    object and cached (bounded) by :func:`model_constraints`: the bounded voltage pairs with
    their bounds (V) and nominal voltages (V), and the rated transformers and lines with their
    pre-built thermal data (:class:`TransformerThermal`, :class:`LineThermal`). The arrays are
    read-only. The verification, the labelling and the evaluation read their per-scenario checks
    from here (through :mod:`~gridfm_datakit_distr.opf.constraints`) instead of refitting a coil
    model or rebuilding the pairs inside the loop."""

    pairs: NDArray[np.int64]
    """Phase and neutral node (or second phase) of every bounded voltage, then, with a
    neutral-to-earth cap, each capped neutral and :data:`GROUND` (:func:`vpn_bounds`)."""
    vpn_lo_v: FloatArray
    """Lower bound of each pair's voltage magnitude (V); 0 on a capped neutral."""
    vpn_hi_v: FloatArray
    """Upper bound of each pair's voltage magnitude (V)."""
    vpn_nominal_v: FloatArray
    """Each pair's nominal voltage (V) (:func:`pair_nominal_v`)."""
    transformers: tuple[TransformerThermal, ...]
    """The rated transformers (:func:`rated_transformers`), by name."""
    lines: tuple[LineThermal, ...]
    """The rated lines and switches (:func:`rated_lines`), by name."""


_CONSTRAINTS: BoundedCache[
    tuple[int, float, float, float | None], tuple[weakref.ref[ElectricalModel], ModelConstraints]
] = BoundedCache(MAX_CACHED_STATES)
"""The constraint data of the models met most recently, by ``id`` and voltage limits: the weak
reference tells the model from a later one at the same address, and keeps none alive."""


def model_constraints(
    model: ElectricalModel, vmin_pu: float, vmax_pu: float, v_nev_max_v: float | None = None
) -> ModelConstraints:
    """The :class:`ModelConstraints` of ``model`` at the voltage limits ``vmin_pu``, ``vmax_pu``
    and the neutral-to-earth cap ``v_nev_max_v`` (V; None: none), computed once per model object
    and limits and cached (bounded)."""
    key = (id(model), vmin_pu, vmax_pu, v_nev_max_v)
    with _CACHE_LOCK:
        hit = _CONSTRAINTS.get(key)
    if hit is not None and hit[0]() is model:
        return hit[1]
    pairs, lo, hi = vpn_bounds(model, vmin_pu, vmax_pu, v_nev_max_v)
    made = ModelConstraints(
        pairs=pairs,
        vpn_lo_v=lo,
        vpn_hi_v=hi,
        vpn_nominal_v=pair_nominal_v(model, pairs),
        transformers=tuple(transformer_thermal(e) for e in rated_transformers(model)),
        lines=tuple(line_thermal(e) for e in rated_lines(model)),
    )
    for arr in (made.pairs, made.vpn_lo_v, made.vpn_hi_v, made.vpn_nominal_v):
        arr.setflags(write=False)
    with _CACHE_LOCK:
        _CONSTRAINTS.set(key, (weakref.ref(model), made))
    return made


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
    """Transformers whose coil loading is bounded by their ratings (:func:`rated_transformers`),
    in :attr:`trafo_thermal_mode`."""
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
    trafo_thermal_mode: TrafoThermalMode = "current"
    """What holds a rated transformer to its ratings (:func:`transformer_loading`)."""
    vpn_nominal_v: FloatArray = field(default_factory=lambda: np.zeros(0))
    """Each pair's nominal voltage (V), pre-built by :func:`build_bounds` from
    :func:`model_constraints`; empty on bounds built by hand, whose callers then derive it from
    the model (:func:`pair_nominal_v`)."""
    transformers: tuple[TransformerThermal, ...] = ()
    """The rated transformers of :attr:`transformer_names` with their cached thermal data, in the
    same order, pre-built per network state by :func:`build_bounds`; empty on bounds built by
    hand, whose callers then build the records from the model (:func:`transformer_thermal`)."""
    lines: tuple[LineThermal, ...] = ()
    """The rated lines and switches of :attr:`line_names` with their ampacity data, in the same
    order, pre-built by :func:`build_bounds`; empty on bounds built by hand."""
    built_from: ElectricalModel | None = None
    """The model :func:`build_bounds` built these bounds from, whose pre-built data
    (:attr:`vpn_nominal_v`, :attr:`transformers`, :attr:`lines`) they carry; None on bounds built
    by hand. A check reads the pre-built data only when it is given this very model object, and
    otherwise rebuilds it from the model it is given (a state model apart from the variant's,
    or a model with elements replaced)."""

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
    trafo_thermal_mode: TrafoThermalMode = "current",
    fixed: Collection[str] = (),
) -> OPFBounds:
    """The :class:`OPFBounds` of ``model`` with voltage bounds ``vmin_pu``, ``vmax_pu`` and the
    neutral-to-earth cap ``v_nev_max_v`` (V; None: none) (:func:`vpn_bounds`), power base
    ``s_base_va`` (VA) and the transformers' ``trafo_thermal_mode``; ``fixed``: the network's own
    generators, held at fixed powers, no controls (:func:`generator_units`). The voltage pairs,
    their nominal voltages and the rated transformers' and lines' thermal data come pre-built
    from :func:`model_constraints` (cached per model object and limits), so the per-scenario
    checks of the verification, the labelling and the evaluation never refit them."""
    pvs, winds, bess, dgs = generator_units(model, fixed)
    constraints = model_constraints(model, vmin_pu, vmax_pu, v_nev_max_v)
    return OPFBounds(
        pv_names=tuple(e.name for e in pvs),
        wind_names=tuple(e.name for e in winds),
        bess_names=tuple(e.name for e in bess),
        dg_names=tuple(e.name for e in dgs),
        pairs=constraints.pairs,
        vpn_lo_v=constraints.vpn_lo_v,
        vpn_hi_v=constraints.vpn_hi_v,
        vpn_nominal_v=constraints.vpn_nominal_v,
        conventional=[np.array(z, dtype=np.int64) for z in conventional_zones(model)],
        transformer_names=tuple(t.name for t in constraints.transformers),
        line_names=tuple(line.name for line in constraints.lines),
        s_base_va=s_base_va,
        trafo_thermal_mode=trafo_thermal_mode,
        transformers=constraints.transformers,
        lines=constraints.lines,
        built_from=model,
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


def source_cost(
    p_w: ArrayLike, c1: ArrayLike, c2: ArrayLike, c1_export: ArrayLike, c2_export: ArrayLike
) -> FloatArray:
    """The source's cost of delivering ``p_w`` (W; negative: export): ``c2 p^2 + c1 p`` on import
    ``p >= 0``, ``c2_export p^2 + c1_export p`` on export, convex for ``0 <= c1_export <= c1``,
    ``c2, c2_export >= 0``. A dataset made before export had its own price stored none: there
    ``c1_export = c1`` and ``c2_export = c2``, the one quadratic of that time."""
    p = np.asarray(p_w, dtype=np.float64)
    c1e, c2e = np.asarray(c1_export, dtype=np.float64), np.asarray(c2_export, dtype=np.float64)
    out = np.where(p >= 0, np.asarray(c1) * p + np.asarray(c2) * p**2, c1e * p + c2e * p**2)
    return np.asarray(out, dtype=np.float64)


def export_split(c1: float, c2: float, c1_export: float, c2_export: float) -> bool:
    """Whether the source's cost (:func:`source_cost`) is anything but ``c1 p``: the OPF then
    splits its power into import and export (:mod:`~gridfm_datakit_distr.opf.problem`)."""
    return c1_export != c1 or c2 != 0.0 or c2_export != 0.0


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
