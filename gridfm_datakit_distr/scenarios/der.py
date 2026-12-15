"""PV units, wind units, storage units and dispatchable generators of a variant and their output
per scenario.

Placement is part of the variant (``variants/perturbation.py``): ``Generator.pv_<load>`` on its
customer's nodes, ``model=1`` (constant P and Q within the load window).

Output per scenario: ``p_avail = kWp · clear_sky(hour) · cloud_factor(cloudiness) · a``, injected
up to the inverter rating, ``p = min(p_avail, s_rated)`` with ``s_rated = inverter_kva_per_kwp ·
kWp`` (clipping; no curtailment in PF labels); ``q = -min(p · tan(acos(pf)), q_lim)`` (the
inverter absorbs reactive power below unit power factor), ``q_lim = min(q_max_var(p_avail),
sqrt(s_rated² - p²))`` the OPF's limit and the rating's circle, so that the power flow's operating
point is one the OPF can take. With ``pv.reactive.mode: uniform`` (power factor 1)
``q = u · q_lim`` instead, ``u`` uniform on [-1, 1) per unit and scenario from ``"pv_q"``: IEEE
1547-2018's constant reactive power mode with a setpoint drawn per scenario (it does not follow
the voltage). The hour is the
time of day of the load profile when the scenario has one (seconds since the profile start, taken as
midnight), else drawn uniformly from the scenario's ``"profile_time"`` stream; cloudiness, one per
scenario for the whole network, from ``"pv_output"``; the availability ``a``, one per unit and
scenario from ``"pv_availability"`` (a fixed value draws nothing).

``clear_sky`` is a synthetic equinox shape, ``max(0, cos(π (h - 12) / 12))``: sunrise 6:00, solar
noon 12:00, sunset 18:00, no location or date. ``cloud_factor`` is the Kasten-Czeplak relation for
global irradiance, ``1 - 0.75 · c^3.4`` with ``c`` the cloud cover fraction (Kasten and Czeplak,
Solar Energy 24, 1980).

Storage units (``Generator.bess_<load>``, placed with PV customers) are fixed at a set-point per
scenario, ``p = setpoint · kW``, ``setpoint`` drawn per unit from ``"storage_setpoint"`` (positive:
discharging), ``q = 0``. ``p_avail_w`` of a storage unit is its set-point: it has nothing to
curtail. Its inverter is rated ``s_rated = inverter_kva_per_kw · kW``; with
``storage.reactive_control`` the OPF dispatches its reactive power within
``q_max = min(reactive_fraction · s_rated, sqrt(s_rated² - p²))``
(:meth:`StorageSetpoints.q_max_var`), its active power fixed at the set-point.

Wind units (``Generator.wind_<load>``, placed as PV) behind an inverter with PV's limits:
``p_avail = kW · cf · a``, ``cf`` the capacity factor, one per scenario for the whole network
(wind speed is correlated over a feeder), from ``"wind_output"``; the availability ``a``, one per
unit and scenario from ``"wind_availability"`` (a fixed value draws nothing). Then, as PV in its
``power_factor`` mode, ``p = min(p_avail, s_rated)``, ``s_rated = inverter_kva_per_kw · kW``,
``q = -min(p · tan(acos(pf)), q_lim)``. No time of day: wind blows at night too. No trip.

With ``pv.trip`` a PV unit trips (``p = q = 0``) when a voltage its protection reads is beyond
the variant's over- or under-voltage threshold (:class:`VoltageTrip`; the loop is the runner's,
``solve/pf_batch.py``).

With volt-var (``pv.reactive.mode: volt_var``) or volt-watt (``pv.volt_watt``) a unit's setpoints
follow its measured voltage ``v`` (:meth:`InverterControl.measured_pu`: the mean magnitude of its
terminal branches, each per unit of its nominal): ``p = min(p_avail, s_rated, p_lim(v))``, then
``q`` of the reactive mode at that ``p`` (active power priority: volt-var clips ``q`` to the
rating circle, it never curtails). The draw is the uncontrolled start, ``q = 0`` under volt-var;
:class:`DroopLoop` damps the fixed point the runner and ``validate/closed_loop.py`` iterate.

Dispatchable generators (``Generator.dg_<load>``, at every 4th customer, ``variants/dg.py``) are
set per scenario to ``p = setpoint · a · P^max``, ``setpoint`` drawn per unit from
``"dg_setpoint"``, ``q = 0``: the power flow's operating point; the OPF dispatches them within
``0 <= p <= a · P^max``, ``|q| <= reactive_fraction · S`` and ``p² + q² <= S²``,
``S = a · s_rated`` with ``s_rated = inverter_kva_per_kw · P^max`` (:meth:`DGSetpoints.limits`).
The availability ``a`` (0: out of service), one per unit and scenario from ``"dg_availability"``
(a fixed value draws nothing); ``p_avail_w`` of a DG is ``a · P^max``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.config.schema import (
    DG,
    PV,
    Storage,
    UniformReactive,
    VoltVarReactive,
    Wind,
)
from gridfm_datakit_distr.config.value_spec import Fixed, ValueSpec
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element
from gridfm_datakit_distr.model.pairs import branch_nominal_v, pair_voltages, unit_branches
from gridfm_datakit_distr.model.seeds import scenario_rng
from gridfm_datakit_distr.model.units import (
    BESS_PREFIX,
    DG_PREFIX,
    PV_PREFIX,
    WIND_PREFIX,
    generator_name,
)

if TYPE_CHECKING:  # variants.perturbation imports the engine (variants.targets): not at run time
    from gridfm_datakit_distr.variants.perturbation import Perturbation

DAY_S = 86400


def clear_sky(hour: float) -> float:
    """Synthetic clear-sky output (per unit of kWp) at a time of day (h)."""
    return math.cos(math.pi * (hour - 12.0) / 12.0) if 6.0 < hour < 18.0 else 0.0


def cloud_factor(cloudiness: float) -> float:
    """Share of clear-sky irradiance under a cloud cover fraction (Kasten and Czeplak)."""
    return 1.0 - 0.75 * cloudiness**3.4


@dataclass(frozen=True, slots=True)
class PVUnit:
    generator: str
    """``Generator.pv_<load>``."""
    load: str
    """The customer's ``Load.<name>``."""
    kwp: float
    s_rated_va: float
    power_factor: float
    reactive_fraction: float
    """Largest |q| in the OPF and in the power flow, as a fraction of ``s_rated_va``."""
    reactive_threshold: float
    """No reactive power in the OPF nor in the power flow below this available power (fraction
    of ``s_rated_va``)."""

    def q_max_var(self, p_avail_w: float) -> float:
        """The largest |q| (var) the OPF may dispatch at an available power (W), also the bound
        of the power flow's q in either reactive mode."""
        return _q_max_var(self, p_avail_w)


@dataclass(frozen=True, slots=True)
class WindUnit:
    """A wind turbine behind an inverter, with the limits of a :class:`PVUnit`."""

    generator: str
    """``Generator.wind_<load>``."""
    load: str
    kw: float
    """Rated active power (kW)."""
    s_rated_va: float
    power_factor: float
    reactive_fraction: float
    reactive_threshold: float

    def q_max_var(self, p_avail_w: float) -> float:
        """As :meth:`PVUnit.q_max_var`."""
        return _q_max_var(self, p_avail_w)


def _q_max_var(unit: PVUnit | WindUnit, p_avail_w: float) -> float:
    if p_avail_w < unit.reactive_threshold * unit.s_rated_va:
        return 0.0
    return unit.reactive_fraction * unit.s_rated_va


def _fixed(spec: ValueSpec) -> float:
    """The value of a fixed spec (a drawn one is stored per unit in the perturbation)."""
    if not isinstance(spec, Fixed):
        raise ValueError(f"no drawn value for a unit, spec {spec!r}")
    return spec.value


def _per_unit(drawn: dict[str, float], load: str, spec: ValueSpec) -> float:
    """The unit's drawn value, else the value of a fixed spec (looked up first: a drawn spec has
    no fixed value)."""
    return drawn[load] if load in drawn else _fixed(spec)


def pv_units(p: Perturbation, spec: PV) -> tuple[PVUnit, ...]:
    """The PV units a variant's perturbation placed, ordered by customer."""
    return tuple(
        PVUnit(
            generator=generator_name(PV_PREFIX, load),
            load=load,
            kwp=kwp,
            s_rated_va=spec.inverter_kva_per_kwp * kwp * 1e3,
            power_factor=_per_unit(p.pv_power_factor, load, spec.power_factor),
            reactive_fraction=_per_unit(p.pv_reactive_fraction, load, spec.reactive_fraction),
            reactive_threshold=_per_unit(p.pv_reactive_threshold, load, spec.reactive_threshold),
        )
        for load, kwp in sorted(p.pv_kwp.items())
    )


def wind_units(p: Perturbation, spec: Wind) -> tuple[WindUnit, ...]:
    """The wind units a variant's perturbation placed, ordered by customer."""
    return tuple(
        WindUnit(
            generator=generator_name(WIND_PREFIX, load),
            load=load,
            kw=kw,
            s_rated_va=spec.inverter_kva_per_kw * kw * 1e3,
            power_factor=_per_unit(p.wind_power_factor, load, spec.power_factor),
            reactive_fraction=_per_unit(p.wind_reactive_fraction, load, spec.reactive_fraction),
            reactive_threshold=_per_unit(p.wind_reactive_threshold, load, spec.reactive_threshold),
        )
        for load, kw in sorted(p.wind_kw.items())
    )


@dataclass(frozen=True, slots=True, eq=False)
class PVDraw:
    """One scenario's PV (or wind) setpoints, ordered as the units."""

    p_avail_w: NDArray[np.float64]
    p_w: NDArray[np.float64]
    """Injected active power (generation positive)."""
    q_var: NDArray[np.float64]
    """Injected reactive power (negative: absorbed)."""
    u: NDArray[np.float64] | None = None
    """``pv.reactive.mode: uniform``: each unit's draw on [-1, 1), ``q = u · q_lim``."""
    q_max_var: NDArray[np.float64] | None = None
    """Reactive bounds before the rating circle, zero for out-of-service units."""


class PVOutputs:
    """The outputs of a variant's PV units, scenario by scenario."""

    def __init__(self, units: Sequence[PVUnit], spec: PV) -> None:
        self.units = tuple(units)
        self.spec = spec
        self._kwp = np.array([u.kwp for u in self.units], dtype=np.float64)
        self.rated = np.array([u.s_rated_va for u in self.units], dtype=np.float64)
        self._tan = np.tan(np.arccos([u.power_factor for u in self.units]))
        self._q_frac = np.array([u.reactive_fraction for u in self.units], dtype=np.float64)
        self._q_thresh = np.array([u.reactive_threshold for u in self.units], dtype=np.float64)

    def draw(self, seed: int, net: int, k: int, s: int, time_s: int | None) -> PVDraw:
        """Setpoints of scenario ``s``; ``time_s``: the load profile's time, if it has one."""
        if time_s is None:
            hour = float(scenario_rng(seed, net, k, s, "profile_time").uniform(0, 24))
        else:
            hour = (int(time_s) % DAY_S) / 3600.0
        rng = scenario_rng(seed, net, k, s, "pv_output")
        cloudiness = float(self.spec.cloudiness.sample(rng))
        availability = self.availability(seed, net, k, s)
        p_avail = 1e3 * self._kwp * clear_sky(hour) * cloud_factor(cloudiness) * availability
        p = np.minimum(p_avail, self.rated)  # inverter clipping when kVA < kWp
        u = None
        if isinstance(self.spec.reactive, UniformReactive):
            u = scenario_rng(seed, net, k, s, "pv_q").uniform(-1.0, 1.0, len(self.units))
        q_max = self.q_max_var(p_avail, availability)
        return PVDraw(p_avail, p, self.reactive(p, p_avail, u, q_max_var=q_max), u, q_max)

    def availability(self, seed: int, net: int, k: int, s: int) -> float | NDArray[np.float64]:
        """Per-unit availability, drawn again from the same stream for stored scenarios."""
        spec, n = self.spec.availability, len(self.units)
        return _draw_factor(spec, n, seed, net, k, s, "pv_availability")

    def q_max_var(
        self, p_avail: NDArray[np.float64], availability: float | NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """The inverter's reactive bound (var) shared by the controls and the OPF."""
        return _reactive_limit(p_avail, availability, self.rated, self._q_frac, self._q_thresh)

    def reactive(
        self,
        p: NDArray[np.float64],
        p_avail: NDArray[np.float64],
        u: NDArray[np.float64] | None = None,
        v_pu: NDArray[np.float64] | None = None,
        *,
        q_max_var: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Reactive power (var) of each unit at active power ``p`` under ``pv.reactive``: ``u``
        the uniform draw; ``v_pu`` the measured voltages of volt-var (None: 0, its start)."""
        q_opf = self.q_max_var(p_avail, 1.0) if q_max_var is None else q_max_var
        room = np.sqrt(np.maximum(self.rated**2 - p**2, 0.0))  # the rating circle at p
        mode = self.spec.reactive
        if isinstance(mode, VoltVarReactive):
            if v_pu is None:
                return np.zeros(len(self.units))
            curve = (mode.v1_pu, mode.v2_pu, mode.v3_pu, mode.v4_pu), (1.0, 0.0, 0.0, -1.0)
            return np.clip(np.interp(v_pu, *curve) * q_opf, -room, room)
        q_limit = np.minimum(q_opf, room)
        if isinstance(mode, UniformReactive):
            assert u is not None
            return u * q_limit
        return -np.minimum(p * self._tan, q_limit)


def _reactive_limit(
    p_avail: NDArray[np.float64],
    availability: float | NDArray[np.float64],
    rated: NDArray[np.float64],
    q_frac: NDArray[np.float64],
    q_thresh: NDArray[np.float64],
) -> NDArray[np.float64]:
    """At threshold zero an inverter can supply vars at night, but never during an outage."""
    online = (availability > 0) & (p_avail >= q_thresh * rated)
    return np.where(online, q_frac * rated, 0.0)


WindDraw = PVDraw
"""One scenario's wind setpoints: available power, active and reactive power, per unit."""


class WindOutputs:
    """The outputs of a variant's wind units, scenario by scenario."""

    def __init__(self, units: Sequence[WindUnit], spec: Wind) -> None:
        self.units = tuple(units)
        self.spec = spec
        self._kw = np.array([u.kw for u in self.units], dtype=np.float64)
        self._rated = np.array([u.s_rated_va for u in self.units], dtype=np.float64)
        self._tan = np.tan(np.arccos([u.power_factor for u in self.units]))
        self._q_frac = np.array([u.reactive_fraction for u in self.units], dtype=np.float64)
        self._q_thresh = np.array([u.reactive_threshold for u in self.units], dtype=np.float64)

    def draw(self, seed: int, net: int, k: int, s: int) -> WindDraw:
        """Setpoints of scenario ``s``: the network's capacity factor times each unit's
        availability and rating, through the inverter at its power factor."""
        rng = scenario_rng(seed, net, k, s, "wind_output")
        capacity_factor = float(self.spec.capacity_factor.sample(rng))
        spec, n = self.spec.availability, len(self.units)
        availability = _draw_factor(spec, n, seed, net, k, s, "wind_availability")
        p_avail = 1e3 * self._kw * capacity_factor * availability
        p = np.minimum(p_avail, self._rated)
        q_max = _reactive_limit(p_avail, availability, self._rated, self._q_frac, self._q_thresh)
        q_limit = np.minimum(q_max, np.sqrt(np.maximum(self._rated**2 - p**2, 0.0)))
        return WindDraw(p_avail, p, -np.minimum(p * self._tan, q_limit), q_max_var=q_max)


def protection_pairs(model: ElectricalModel, element: Element) -> list[tuple[int, int]]:
    """The node pairs whose voltages a unit's protection reads (:data:`GROUND` allowed second):
    its own terminal branches (``unit_branches``: wye, each phase to its neutral node or to
    ground; delta, between consecutive conductors, even when they all end on its neutral) and,
    for a wye unit on several phases to a neutral or ground, phase to phase too (EN 50549-1
    4.9.3). ``ValueError`` for a connection ``unit_branches`` does not cover."""
    branches = unit_branches(model, element)
    if branches is None:
        raise ValueError(f"{element.name}: connection not covered by the voltage trip")
    if (
        not element.is_delta
        and len(branches) >= 2
        and all(q == GROUND or model.nodes[q].conductor == "n" for _, q in branches)
    ):
        phases = [p for p, _ in branches]
        ring = list(zip(phases, phases[1:] + phases[:1], strict=True))
        branches += ring if len(phases) > 2 else ring[:1]
    return branches


class VoltageTrip:
    """Over- and under-voltage disconnection of a variant's PV units: a unit trips when any
    voltage of :func:`protection_pairs`, per unit of :func:`branch_nominal_v`, is above ``ov_pu`` or
    below ``uv_pu`` (snapshot thresholds: no delay)."""

    def __init__(
        self, model: ElectricalModel, units: Sequence[PVUnit], ov_pu: float, uv_pu: float
    ) -> None:
        elements = {e.name.lower(): e for e in model.elements}
        rows = [
            (p, q, i)
            for i, u in enumerate(units)
            for p, q in protection_pairs(model, elements[u.generator.lower()])
        ]
        self.ov_pu, self.uv_pu, self.n_units = ov_pu, uv_pu, len(units)
        self._pairs = np.array([r[:2] for r in rows], dtype=np.int64).reshape(-1, 2)
        self._unit = np.array([r[2] for r in rows], dtype=np.int64)
        self._base = np.array([branch_nominal_v(model, p, q) for p, q, _ in rows], dtype=np.float64)

    def beyond(self, v: NDArray[np.complex128]) -> NDArray[np.bool_]:
        """Per unit: whether a voltage it reads is beyond a threshold; ``v`` the node voltages
        (V) in the model's node order."""
        pu = np.abs(pair_voltages(v, self._pairs)) / self._base
        out = (pu > self.ov_pu) | (pu < self.uv_pu)
        return np.bincount(self._unit[out], minlength=self.n_units) > 0


DROOP_TOL = 1e-6
"""Volt-var and volt-watt have settled when no unit's setpoint is further than this from its
curves, as a fraction of its rating (at least 1 VA)."""
MAX_DROOP_ITER = 500
"""Damped steps of :class:`DroopLoop` before the scenario is ``not_converged``."""


class InverterControl:
    """Volt-var and volt-watt of a variant's PV units: the setpoints their curves give at node
    voltages. Engine-free: only the model's nodes and the units' terminals."""

    def __init__(self, model: ElectricalModel, outputs: PVOutputs) -> None:
        elements = {e.name.lower(): e for e in model.elements}
        rows = []
        for i, u in enumerate(outputs.units):
            element = elements[u.generator.lower()]
            branches = unit_branches(model, element)
            if branches is None:
                raise ValueError(f"{element.name}: connection not covered by the voltage control")
            rows += [(p, q, i) for p, q in branches]
        n = len(outputs.units)
        self.outputs = outputs
        self.element_idx = np.array([elements[u.generator.lower()].idx for u in outputs.units])
        """Model element index of each unit."""
        self._pairs = np.array([r[:2] for r in rows], dtype=np.int64).reshape(-1, 2)
        self._unit = np.array([r[2] for r in rows], dtype=np.int64)
        self._count = np.bincount(self._unit, minlength=n)
        self._base = np.array([branch_nominal_v(model, p, q) for p, q, _ in rows], dtype=np.float64)

    def measured_pu(self, v: NDArray[np.complex128]) -> NDArray[np.float64]:
        """Per unit: the mean magnitude of its terminal branches (``unit_branches``), each per
        unit of its nominal; ``v`` the node voltages (V) in the model's node order."""
        pu = np.abs(pair_voltages(v, self._pairs)) / self._base
        return np.bincount(self._unit, weights=pu, minlength=self._count.size) / self._count

    def targets(
        self,
        v: NDArray[np.complex128],
        drawn: PVDraw,
        tripped: NDArray[np.bool_] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(p, q)`` of each unit's curves at node voltages ``v`` (V): ``drawn`` gives the
        available power (and ``u``); a tripped unit's are 0."""
        o, v_pu = self.outputs, self.measured_pu(v)
        p = np.minimum(drawn.p_avail_w, o.rated)
        vw = o.spec.volt_watt
        if vw is not None:
            ceiling = np.interp(v_pu, (vw.v1_pu, vw.v2_pu), (1.0, vw.p_min_pu))
            p = np.minimum(p, ceiling * o.rated)
        q = o.reactive(p, drawn.p_avail_w, drawn.u, v_pu, q_max_var=drawn.q_max_var)
        if tripped is not None:
            p, q = np.where(tripped, 0.0, p), np.where(tripped, 0.0, q)
        return p, q

    def residual(
        self,
        v: NDArray[np.complex128],
        current: PVDraw,
        drawn: PVDraw,
        tripped: NDArray[np.bool_] | None = None,
    ) -> NDArray[np.float64]:
        """Per unit: ``max(|p - p_curve|, |q - q_curve|)`` of the setpoints ``current`` at the
        voltages ``v`` they gave, per unit of its rating (at least 1 VA)."""
        p, q = self.targets(v, drawn, tripped)
        scale = np.maximum(self.outputs.rated, 1.0)
        return np.maximum(np.abs(current.p_w - p), np.abs(current.q_var - q)) / scale


class DroopNotConverged(ValueError):
    """Volt-var and volt-watt did not settle within :data:`MAX_DROOP_ITER` steps."""


class DroopLoop:
    """Damped fixed point of volt-var and volt-watt: after a power flow at setpoints ``x`` whose
    curves give ``T(x)`` (:meth:`InverterControl.targets`), ``x ← (1 - ω) x + ω T(x)``.

    Linearised, ``T(x) = c + J x`` with ``J`` the curves' slopes (falling with ``v``) times the
    network's voltage sensitivity; the damped map's eigenvalues are ``1 - ω (1 - λ)``, ``λ``
    those of ``J``. Undamped, a stiff loop (``λ < -1``: a steep curve on a weak feeder)
    oscillates; ``ω < 2 / (1 - λ_min)`` contracts it, for real ``λ < 1``. ``ω`` starts at 1, is
    halved when the residual ``T(x) - x`` (per unit of the ratings) grows or turns against the
    last one (an oscillation: at ``λ`` near -1 its norm barely falls), and regrows by 1.25 (up to
    1) otherwise. Each step is a convex combination of two operating points within ``p_avail``,
    ``q_max`` and the rating circle, so every pass is one too."""

    def __init__(self, control: InverterControl, drawn: PVDraw) -> None:
        self.control, self.drawn = control, drawn
        self.omega = 1.0
        self.iterations = 0
        self._last: NDArray[np.float64] | None = None
        """The last pass's residual."""

    def step(
        self, v: NDArray[np.complex128], current: PVDraw, tripped: NDArray[np.bool_] | None = None
    ) -> PVDraw | None:
        """The next setpoints after a power flow at ``current`` gave node voltages ``v``; None
        when ``current`` is on its curves (within :data:`DROOP_TOL`). :class:`DroopNotConverged`
        after :data:`MAX_DROOP_ITER` steps."""
        p, q = self.control.targets(v, self.drawn, tripped)
        scale = np.maximum(self.control.outputs.rated, 1.0)
        off = np.r_[current.p_w - p, current.q_var - q] / np.r_[scale, scale]
        worst = float(np.abs(off).max(initial=0.0))
        if worst <= DROOP_TOL:
            return None
        if self.iterations >= MAX_DROOP_ITER:
            raise DroopNotConverged(
                f"volt-var/volt-watt not settled in {MAX_DROOP_ITER} steps (a setpoint "
                f"{worst:.1e} of its rating off its curve)"
            )
        last, self._last = self._last, off
        if last is not None and (off @ off >= last @ last or off @ last < 0):
            self.omega /= 2
        else:
            self.omega = min(1.0, 1.25 * self.omega)
        self.iterations += 1
        w = self.omega
        return replace(
            current, p_w=(1 - w) * current.p_w + w * p, q_var=(1 - w) * current.q_var + w * q
        )


@dataclass(frozen=True, slots=True)
class RatedUnit:
    """A generator with a power rating at a customer: a storage unit or a DG."""

    generator: str
    """``Generator.bess_<load>`` or ``Generator.dg_<load>``."""
    load: str
    kw: float
    """Power rating (kW): a storage unit's rating, a DG's capacity ``P^max``."""
    s_rated_va: float
    """Apparent-power rating (VA): ``inverter_kva_per_kw · kW``."""
    reactive_fraction: float
    """Largest |q| in the OPF as a fraction of the rating (a DG's: at its availability)."""


def _units(
    prefix: str, placed: dict[str, float], spec: Storage | DG, drawn: dict[str, float]
) -> tuple[RatedUnit, ...]:
    k = spec.inverter_kva_per_kw
    fraction = spec.reactive_fraction
    return tuple(
        RatedUnit(
            generator_name(prefix, load), load, kw, k * kw * 1e3, _per_unit(drawn, load, fraction)
        )
        for load, kw in sorted(placed.items())
    )


def storage_units(p: Perturbation, spec: Storage) -> tuple[RatedUnit, ...]:
    """The storage units a variant's perturbation placed, ordered by customer."""
    return _units(BESS_PREFIX, p.storage_kw, spec, p.storage_reactive_fraction)


def dg_units(p: Perturbation, spec: DG) -> tuple[RatedUnit, ...]:
    """The dispatchable generators of a variant, ordered by customer."""
    return _units(DG_PREFIX, p.dg_kw, spec, p.dg_reactive_fraction)


def _draw_factor(
    spec: ValueSpec, n: int, seed: int, net: int, k: int, s: int, stream: str
) -> float | NDArray[np.float64]:
    """A fixed spec's value (nothing drawn), else ``n`` values, one per unit, drawn from
    scenario ``s``'s ``stream``."""
    if isinstance(spec, Fixed):
        return spec.value
    rng = scenario_rng(seed, net, k, s, stream)
    return np.array([float(spec.sample(rng)) for _ in range(n)])


class StorageSetpoints:
    """The set-points of a variant's storage units, scenario by scenario."""

    def __init__(self, units: Sequence[RatedUnit], spec: Storage) -> None:
        self.units = tuple(units)
        self.spec = spec
        self.rated_w = np.array([1e3 * u.kw for u in self.units], dtype=np.float64)
        self.s_rated_va = np.array([u.s_rated_va for u in self.units], dtype=np.float64)
        self._q_frac = np.array([u.reactive_fraction for u in self.units], dtype=np.float64)

    def draw(self, seed: int, net: int, k: int, s: int) -> NDArray[np.float64]:
        """Active power of each unit in scenario ``s`` (W, discharging positive): the set-point
        times the rating."""
        spec, n = self.spec.setpoint, len(self.units)
        setpoint = _draw_factor(spec, n, seed, net, k, s, "storage_setpoint")
        return setpoint * self.rated_w

    def q_max_var(self, p_w: NDArray[np.float64]) -> NDArray[np.float64]:
        """The largest |q| (var) the OPF may dispatch at active powers ``p_w`` (W): the reactive
        limit, within what the inverter circle leaves at ``p``; 0 without
        ``reactive_control``."""
        if not self.spec.reactive_control:
            return np.zeros(len(self.units))
        room = np.sqrt(np.maximum(self.s_rated_va**2 - np.asarray(p_w) ** 2, 0.0))
        return np.minimum(self._q_frac * self.s_rated_va, room)


class DGSetpoints:
    """The power-flow set-points of a variant's DG, scenario by scenario: a fraction, drawn per
    unit from its own stream, of the available capacity."""

    def __init__(self, units: Sequence[RatedUnit], spec: DG) -> None:
        self.units = tuple(units)
        self.spec = spec
        self.rated_w = np.array([1e3 * u.kw for u in self.units], dtype=np.float64)
        self._q_frac = np.array([u.reactive_fraction for u in self.units], dtype=np.float64)

    def limits(
        self, p_avail_w: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(s, q_max)`` of each unit at its available capacity ``a · P^max`` (W): the
        capability circle's radius ``S = a · s_rated = inverter_kva_per_kw · a · P^max`` (VA) and
        the reactive limit ``reactive_fraction · S`` (var)."""
        s = self.spec.inverter_kva_per_kw * np.asarray(p_avail_w, dtype=np.float64)
        return s, self._q_frac * s

    def draw(
        self, seed: int, net: int, k: int, s: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(p, p_avail)`` of each unit in scenario ``s`` (W): the available capacity ``a ·
        P^max``, ``a`` drawn per unit from ``"dg_availability"`` (a fixed value draws nothing),
        and the set-point ``p``, a fraction of it drawn from ``"dg_setpoint"``."""
        n, spec = len(self.units), self.spec
        a = _draw_factor(spec.availability, n, seed, net, k, s, "dg_availability")
        avail = a * self.rated_w
        setpoint = _draw_factor(spec.setpoint, n, seed, net, k, s, "dg_setpoint")
        return setpoint * avail, avail
