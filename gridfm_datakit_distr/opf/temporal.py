"""What couples the periods of a horizon, and the numbers of one coupled solve.

A coupled horizon (:class:`~gridfm_datakit_distr.opf.horizon.OPFHorizon` with a
:class:`Coupling`) solves its periods' AC OPF as one NLP whose periods share the storage units'
energy, the DG's ramps, a terminal rule and a monetary tariff. Its structure is a
:class:`Coupling` (part of the horizon's cache key); the numbers of one solve are
:class:`TemporalInputs`. Powers in W, energies in J, durations in s, prices in EUR/MWh.

**Storage** (units in the problem's ``bess_names`` order, their equipment a
:class:`~gridfm_datakit_distr.scenarios.storage.StorageLimits`). In a coupled horizon a storage
unit's active power is free: in each period ``P = P_dis - P_ch`` with ``0 <= P_ch <= P_ch_max``,
``0 <= P_dis <= P_dis_max``, both at most ``S``; ``|Q| <= min(Q_max, S)`` and the circle
``P^2 + Q^2 <= S^2`` at the chosen ``P``; its energy at the ``H + 1`` boundaries
``E[t + 1] = E[t] + dt[t] (eta_c P_ch[t] - P_dis[t] / eta_d)``, ``E_min <= E <= E_max``,
``E[0] = e0``. Modes ``prescribed`` (:attr:`TemporalInputs.charging`: a charging period holds
``P_dis = 0``, a discharging one ``P_ch = 0``, zero power allowed in either) or ``relaxed`` (both
free: a period that charges and discharges a unit at once, both above
:data:`~gridfm_datakit_distr.opf.support.TOLERANCE_PU` of its rating, is reported
(:attr:`TemporalResult.simultaneous`) and is no physical label, whatever drove it). ``fixed``:
the snapshot's set-points (:class:`~gridfm_datakit_distr.opf.problem.SolveInputs`).

**Terminal rule**: ``free``; ``cyclic`` ``E[H] = E[0]``; ``cyclic_min`` ``E[H] >= E[0]``;
``band`` ``E_lo <= E[H] <= E_hi``; ``value``: the objective gains ``-v (E[H] - E[0]) / 3.6e9``
EUR, ``v`` in EUR/MWh (with a tariff only).

**DG ramps** (:class:`DgRamp`, W/s): ``-r_down delta[t] <= P[t] - P[t - 1] <= r_up delta[t]``,
``delta[t]`` the spacing of the decision times: ``dt[t - 1]`` for ``t >= 1``, and from the
previously delivered power ``P[-1]`` to the first period's start for ``t = 0``.

**Tariff** (:class:`Tariff`). With ``P_source = P_import - P_export`` (import positive), the cost

    J = sum_t dt[t] / 3.6e9 (buy[t] P_import[t] - sell[t] P_export[t]
                             + use[t] (P_ch[t] + P_dis[t]) + dg[t] . P_dg[t]) + terminal

in EUR. ``0 <= sell <= buy`` in every period, equal in all of them (the source's signed power) or
lower in all (its import and export apart, exact under cost minimisation): an inversion or a mix
is refused. The periods' :class:`~gridfm_datakit_distr.opf.costs.Costs` then carry the tie-break
terms alone (the controls' ``c2``, ``cq``): a dimensionless ``c1`` is never read as a price. The
solver minimises ``J · 1e6 / (s_base · price_scale)``, ``price_scale`` the largest price
magnitude (:func:`price_scale`): per unit of power, a period's gradient is at most its duration in
hours, the scale of the W-based ``economic`` objective weighted by hours, so Ipopt's tolerance
reads alike on both. Without a tariff the periods' own costs stand, weighted by their durations
in hours.

**Screen** (:func:`screen`): bounds that leave no feasible point whatever the network does (a DG
that cannot ramp into a period's availability, a terminal band beyond the energy the ratings can
move) are named before the solve; the solve still runs and keeps the solver's own status.

CasADi-free and engine-free.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal, get_args

import numpy as np
from numpy.typing import ArrayLike

from gridfm_datakit_distr.opf.constraints import ScheduleCheck
from gridfm_datakit_distr.opf.costs import Costs
from gridfm_datakit_distr.opf.layout import CouplingLayout
from gridfm_datakit_distr.opf.support import TOLERANCE_PU, FloatArray
from gridfm_datakit_distr.scenarios.storage import StorageLimits

StorageMode = Literal["fixed", "prescribed", "relaxed"]
TerminalRule = Literal["free", "cyclic", "cyclic_min", "band", "value"]
J_PER_MWH = 3.6e9
"""Joules per megawatt-hour."""
S_PER_H = 3600.0
_SCREEN_REL = 1e-9
"""Relative slack of :func:`screen`'s comparisons: an interval met exactly is reachable."""


@dataclass(frozen=True, slots=True)
class Coupling:
    """The structure of a horizon's coupling, part of its cache key: the storage mode, the
    terminal rule, whether DG ramps and a monetary tariff apply (module docstring)."""

    storage: StorageMode = "fixed"
    terminal: TerminalRule = "free"
    dg_ramp: bool = False
    tariff: bool = False

    def __post_init__(self) -> None:
        if self.storage not in get_args(StorageMode):
            raise ValueError(f"unknown storage mode {self.storage!r}")
        if self.terminal not in get_args(TerminalRule):
            raise ValueError(f"unknown terminal rule {self.terminal!r}")
        if self.terminal != "free" and self.storage == "fixed":
            raise ValueError(f"terminal rule {self.terminal!r} without free storage")
        if self.terminal == "value" and not self.tariff:
            raise ValueError("a terminal value is in EUR/MWh: it needs a tariff")

    @property
    def block(self) -> bool:
        """Whether the NLP has a coupling block: free storage or DG ramps."""
        return self.storage != "fixed" or self.dg_ramp


UNCOUPLED = Coupling()
"""No coupling: the periods separable."""


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class Tariff:
    """Prices in EUR/MWh: ``buy`` of the source's import and ``sell`` of its export per period
    (None: ``buy``), ``use`` of the storage units' AC throughput ``P_ch + P_dis`` per period, and
    ``dg`` of each DG's energy (scalar, per DG or per period and DG)."""

    buy_eur_per_mwh: ArrayLike
    sell_eur_per_mwh: ArrayLike | None = None
    use_eur_per_mwh: ArrayLike = 0.0
    dg_eur_per_mwh: ArrayLike = 0.0


@dataclass(frozen=True, slots=True, eq=False)
class Prices:
    """A :class:`Tariff` checked and broadcast over ``H`` periods and ``m`` DG (EUR/MWh)."""

    buy: FloatArray
    sell: FloatArray
    use: FloatArray
    dg: FloatArray
    """``(H, m)``."""

    @property
    def split(self) -> bool:
        """Whether export is priced below import (the source's power apart)."""
        return bool(np.any(self.sell != self.buy))


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class DgRamp:
    """Each DG's ramp rates (W/s, ``>= 0``), its delivered power before the first period (W)
    and the spacing (s) from that delivery's decision to the first period's start."""

    up_w_per_s: ArrayLike
    down_w_per_s: ArrayLike
    p_prev_w: ArrayLike
    delta0_s: float


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class TemporalInputs:
    """The numbers of one coupled solve (module docstring): each period's duration ``dt_s``;
    the storage units' equipment, initial energy and prescribed modes (``charging``: ``(H, n)``,
    true to charge; None: relaxed); the terminal rule with its band (J) or value (EUR/MWh); the
    DG's ramps; the tariff. Their :attr:`coupling` must be the horizon's."""

    dt_s: ArrayLike
    storage: StorageLimits | None = None
    e0_j: ArrayLike | None = None
    charging: ArrayLike | None = None
    terminal: TerminalRule = "free"
    terminal_band_j: tuple[ArrayLike, ArrayLike] | None = None
    terminal_value_eur_per_mwh: ArrayLike | None = None
    dg_ramp: DgRamp | None = None
    tariff: Tariff | None = None

    @property
    def coupling(self) -> Coupling:
        """The structure these numbers fill."""
        storage: StorageMode = "fixed"
        if self.storage is not None:
            storage = "relaxed" if self.charging is None else "prescribed"
        return Coupling(storage, self.terminal, self.dg_ramp is not None, self.tariff is not None)


@dataclass(frozen=True, slots=True, eq=False)
class Resolved:
    """:class:`TemporalInputs` checked against a horizon (:func:`resolve`), as arrays."""

    dt_s: FloatArray
    limits: StorageLimits | None
    e0_j: FloatArray
    charging: np.ndarray | None
    band_j: tuple[FloatArray, FloatArray] | None
    value: FloatArray
    """Each storage unit's terminal value (EUR/MWh; 0 without the rule)."""
    ramp: tuple[FloatArray, FloatArray, FloatArray, float] | None
    """Up and down rates (W/s), previous power (W), first spacing (s)."""
    prices: Prices | None
    terminal: TerminalRule

    @property
    def dt_h(self) -> FloatArray:
        return self.dt_s / S_PER_H

    @property
    def scale(self) -> float:
        """:func:`price_scale` of these prices and terminal value."""
        return price_scale(self.prices, self.value)


def price_scale(prices: Prices | None, value: FloatArray) -> float:
    """The largest magnitude among the prices and terminal values (EUR/MWh), 1 without any."""
    parts = [] if prices is None else [prices.buy, prices.sell, prices.use, prices.dg]
    peak = max((float(np.max(np.abs(a), initial=0.0)) for a in [*parts, value]), default=0.0)
    return peak if peak > 0 else 1.0


def _array(value: ArrayLike, shape: tuple[int, ...], name: str) -> FloatArray:
    try:
        out = np.broadcast_to(np.asarray(value, dtype=np.float64), shape).copy()
    except ValueError:
        raise ValueError(f"{name} of shape {np.shape(value)} does not fit {shape}") from None
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be finite")
    return out


def _prices(tariff: Tariff, horizon: int, n_dg: int) -> Prices:
    buy = _array(tariff.buy_eur_per_mwh, (horizon,), "buy_eur_per_mwh")
    sell = buy if tariff.sell_eur_per_mwh is None else _array(
        tariff.sell_eur_per_mwh, (horizon,), "sell_eur_per_mwh")  # fmt: skip
    use = _array(tariff.use_eur_per_mwh, (horizon,), "use_eur_per_mwh")
    dg = _array(tariff.dg_eur_per_mwh, (horizon, n_dg), "dg_eur_per_mwh")
    if np.any(sell < 0) or np.any(sell > buy):
        raise ValueError("unsupported prices: 0 <= sell <= buy in every period (an inversion or "
                         "a negative export price breaks the import/export split)")  # fmt: skip
    if np.any(sell == buy) and np.any(sell < buy):
        raise ValueError("unsupported prices: export priced at import in some periods and below "
                         "it in others; the source's split is the horizon's structure")  # fmt: skip
    if np.any(use < 0):
        raise ValueError("use_eur_per_mwh must not be negative")
    return Prices(buy, sell, use, dg)


def resolve(inputs: TemporalInputs, weights_h: FloatArray, n_bess: int, n_dg: int) -> Resolved:
    """``inputs`` checked against a horizon of periods weighted ``weights_h`` (each period's
    duration in hours), ``n_bess`` storage units and ``n_dg`` DG; ``ValueError`` on numbers of
    the wrong size, durations that are not the weights, an initial energy outside the usable
    range, a band outside it or inverted, a negative rate."""
    h = weights_h.size
    dt = _array(inputs.dt_s, (h,), "dt_s")
    if np.any(dt <= 0) or not np.allclose(dt / S_PER_H, weights_h, rtol=1e-12, atol=0.0):
        raise ValueError(f"dt_s {dt} (s) must be positive and the horizon's weights "
                         f"{weights_h} (h)")  # fmt: skip
    limits, e0, charging, band = inputs.storage, np.zeros(0), None, None
    value = np.zeros(n_bess if limits is not None else 0)
    if limits is not None:
        if limits.n_units != n_bess:
            raise ValueError(f"storage limits of {limits.n_units} units for {n_bess}")
        if inputs.e0_j is None:
            raise ValueError("free storage needs its initial energy e0_j")
        e0 = limits.check_energy(inputs.e0_j)
        if inputs.charging is not None:
            charging = np.broadcast_to(np.asarray(inputs.charging, dtype=bool), (h, n_bess))
        band = _band(inputs, limits)
        if inputs.terminal == "value":
            if inputs.terminal_value_eur_per_mwh is None:
                raise ValueError("terminal rule 'value' needs terminal_value_eur_per_mwh")
            value = _array(inputs.terminal_value_eur_per_mwh, (n_bess,), "terminal value")
    ramp = None
    if inputs.dg_ramp is not None:
        r = inputs.dg_ramp
        up = _array(r.up_w_per_s, (n_dg,), "up_w_per_s")
        down = _array(r.down_w_per_s, (n_dg,), "down_w_per_s")
        if np.any(up < 0) or np.any(down < 0) or not (np.isfinite(r.delta0_s) and r.delta0_s > 0):
            raise ValueError("ramp rates must not be negative and delta0_s must be positive")
        ramp = (up, down, _array(r.p_prev_w, (n_dg,), "p_prev_w"), float(r.delta0_s))
    prices = None if inputs.tariff is None else _prices(inputs.tariff, h, n_dg)
    return Resolved(dt, limits, e0, charging, band, value, ramp, prices, inputs.terminal)


def _band(inputs: TemporalInputs, limits: StorageLimits) -> tuple[FloatArray, FloatArray] | None:
    if inputs.terminal != "band":
        return None
    if inputs.terminal_band_j is None:
        raise ValueError("terminal rule 'band' needs terminal_band_j")
    lo, hi = (_array(v, (limits.n_units,), "terminal_band_j") for v in inputs.terminal_band_j)
    if np.any(lo > hi) or np.any(lo > limits.e_max_j) or np.any(hi < limits.e_min_j):
        raise ValueError("terminal band inverted or outside the usable energy range")
    return lo, hi


def bess_box(limits: StorageLimits, s_base_va: float) -> tuple[FloatArray, ...]:
    """Each storage unit's bounds in a coupled period, per unit of ``s_base_va``: ``P`` in
    ``[p_lo, p_hi]``, ``|Q| <= q_hi`` and the circle row's bound ``S^2`` (infinite for a unit
    rated 0, held at 0 by its box: a row of zero gradient at its bound)."""
    s = limits.s_rated_va
    p_lo = -np.minimum(limits.p_ch_max_w, s) / s_base_va
    p_hi = np.minimum(limits.p_dis_max_w, s) / s_base_va
    q_hi = np.minimum(limits.q_max_var, s) / s_base_va
    return p_lo, p_hi, q_hi, np.where(s > 0, (s / s_base_va) ** 2, np.inf)


def tariff_costs(costs: Costs, prices: Prices, t: int, n_before_dg: int, scale: float) -> Costs:
    """Period ``t``'s costs under ``prices``: the source's import and export and the DG's energy
    at their prices over ``scale`` (the solver's c1), the tie-break terms of ``costs`` kept;
    ``n_before_dg``: the PV, wind and storage units. ``ValueError`` when ``costs`` carries a
    price of its own (a nonzero ``c1``, source ``c2`` or export price): only the tariff prices."""
    c1, c2 = np.asarray(costs.c1, dtype=np.float64), np.asarray(costs.c2, dtype=np.float64)
    if np.any(c1 != 0) or c2[0] != 0 or costs.c1_export != 0 or costs.source_c2_export != 0:
        raise ValueError("with a tariff the periods' costs carry the tie-break terms alone: "
                         "c1, the source's c2 and its export prices must be 0")  # fmt: skip
    c1 = np.r_[prices.buy[t], np.zeros(n_before_dg), prices.dg[t]] / scale
    export = prices.sell[t] / scale if prices.split else None
    return replace(costs, c1=c1, source_c1_export=export)


def _modes(r: Resolved, t: int) -> tuple[np.ndarray, np.ndarray]:
    """Whether each storage unit may charge and may discharge in period ``t``."""
    n = r.e0_j.size
    if r.charging is None:
        return np.ones(n, bool), np.ones(n, bool)
    return r.charging[t], ~r.charging[t]


@dataclass(frozen=True, slots=True, eq=False)
class BlockNumbers:
    """The coupling block's start, bounds and parameters of one solve (relative to its own
    vectors, :class:`~gridfm_datakit_distr.opf.layout.CouplingLayout`)."""

    z0: FloatArray
    lbz: FloatArray
    ubz: FloatArray
    lbg: FloatArray
    ubg: FloatArray
    par: FloatArray


def block_numbers(
    r: Resolved, layout: CouplingLayout, s_base_va: float, p_start: FloatArray
) -> BlockNumbers:
    """The block's numbers: ``p_start`` ``(H, n)`` the storage units' starting powers (pu)."""
    s, e_base = s_base_va, S_PER_H * s_base_va  # energies per unit of s_base for one hour
    lbz, ubz = np.zeros(layout.nz), np.full(layout.nz, np.inf)
    lbg, ubg = np.zeros(layout.n_g), np.zeros(layout.n_g)
    par = np.zeros(layout.n_par)
    par[layout.p_dt_h] = r.dt_h
    z0 = np.zeros(layout.nz)
    if layout.n_bess:
        assert r.limits is not None
        lim = r.limits
        p_lo, dis_hi, _, circle_hi = bess_box(lim, s)
        ch_hi = -p_lo
        e_lo, e_hi = lim.e_min_j / e_base, lim.e_max_j / e_base
        e = r.e0_j / e_base
        z0[layout.e(0)] = lbz[layout.e(0)] = ubz[layout.e(0)] = e
        for t in range(layout.horizon):
            charge, discharge = _modes(r, t)
            ubz[layout.ch(t)], ubz[layout.dis(t)] = ch_hi * charge, dis_hi * discharge
            ch0 = np.minimum(np.maximum(-p_start[t], 0.0), ubz[layout.ch(t)])
            dis0 = np.minimum(np.maximum(p_start[t], 0.0), ubz[layout.dis(t)])
            z0[layout.ch(t)], z0[layout.dis(t)] = ch0, dis0
            e = np.clip(e + r.dt_h[t] * (lim.eta_c * ch0 - dis0 / lim.eta_d), e_lo, e_hi)
            z0[layout.e(t + 1)] = e
            lbz[layout.e(t + 1)], ubz[layout.e(t + 1)] = e_lo, e_hi
        if r.band_j is not None:
            k = layout.e(layout.horizon)
            lbz[k] = np.maximum(e_lo, r.band_j[0] / e_base)
            ubz[k] = np.minimum(e_hi, r.band_j[1] / e_base)
            z0[k] = np.clip(z0[k], lbz[k], ubz[k])
        lbg[layout.g_circle] = -np.inf
        ubg[layout.g_circle] = np.tile(circle_hi, layout.horizon)
        ubg[layout.g_terminal] = np.inf if r.terminal == "cyclic_min" else 0.0
        par[layout.p_eta_c], par[layout.p_inv_eta_d] = lim.eta_c, 1.0 / lim.eta_d
        par[layout.p_value] = r.value / r.scale
    if r.prices is not None:
        par[layout.p_use] = r.prices.use / r.scale
    if layout.n_dg:
        assert r.ramp is not None
        up, down, prev, delta0 = r.ramp
        delta = np.r_[delta0, r.dt_s[:-1]]
        lo = -np.outer(delta, down) / s
        hi = np.outer(delta, up) / s
        lo[0], hi[0] = lo[0] + prev / s, hi[0] + prev / s
        lbg[layout.g_ramp], ubg[layout.g_ramp] = lo.ravel(), hi.ravel()
    return BlockNumbers(z0, lbz, ubz, lbg, ubg, par)


def screen(
    r: Resolved, dg_p_max_w: FloatArray, bess_names: tuple[str, ...], dg_names: tuple[str, ...]
) -> tuple[str, ...]:
    """The causes of infeasibility the coupling's own bounds leave whatever the network does
    (``dg_p_max_w``: ``(H, m)`` each DG's availability): a DG whose reachable interval under its
    ramps misses a period's ``[0, p_max]``, a terminal band beyond the energy the ratings can move
    (prescribed modes included). Empty: none found, not a proof of feasibility."""
    causes = []
    if r.ramp is not None:
        up, down, prev, delta0 = r.ramp
        lo, hi, failed = prev.copy(), prev.copy(), np.zeros(prev.size, bool)
        for t in range(r.dt_s.size):
            delta = delta0 if t == 0 else r.dt_s[t - 1]
            lo, hi = np.maximum(lo - down * delta, 0.0), np.minimum(hi + up * delta, dg_p_max_w[t])
            for j in np.flatnonzero(~failed & (lo > hi + _SCREEN_REL * np.maximum(1.0, hi))):
                causes.append(f"dg_ramp: {dg_names[j]} cannot reach [0, {dg_p_max_w[t, j]:.6g}] "
                              f"W in period {t} from {prev[j]:.6g} W")  # fmt: skip
                failed[j] = True
            hi = np.maximum(hi, lo)
    if r.band_j is not None and r.limits is not None:
        lim = r.limits
        e_lo, e_hi = r.e0_j.copy(), r.e0_j.copy()
        for t in range(r.dt_s.size):
            charge, discharge = _modes(r, t)
            ch = np.minimum(lim.p_ch_max_w, lim.s_rated_va) * charge
            dis = np.minimum(lim.p_dis_max_w, lim.s_rated_va) * discharge
            e_hi = np.minimum(lim.e_max_j, e_hi + r.dt_s[t] * lim.eta_c * ch)
            e_lo = np.maximum(lim.e_min_j, e_lo - r.dt_s[t] * dis / lim.eta_d)
        lo, hi = r.band_j
        slack = _SCREEN_REL * lim.e_capacity_j
        for u in np.flatnonzero((lo > e_hi + slack) | (hi < e_lo - slack)):
            causes.append(f"terminal_band: {bess_names[u]} needs [{lo[u]:.6g}, {hi[u]:.6g}] J, "
                          f"reachable [{e_lo[u]:.6g}, {e_hi[u]:.6g}] J")  # fmt: skip
    return tuple(causes)


def simultaneous(
    p_ch_w: FloatArray, p_dis_w: FloatArray, s_rated_va: FloatArray, s_base_va: float,
    names: tuple[str, ...],
) -> tuple[tuple[int, str], ...]:  # fmt: skip
    """The ``(period, unit)`` pairs that charge and discharge at once: both powers above
    :data:`~gridfm_datakit_distr.opf.support.TOLERANCE_PU` of the unit's rating (of the power
    base for a smaller rating)."""
    tol = TOLERANCE_PU * np.maximum(s_rated_va, s_base_va)
    both = np.argwhere(np.minimum(p_ch_w, p_dis_w) > tol)
    return tuple((int(t), names[int(u)]) for t, u in both)


@dataclass(frozen=True, slots=True, eq=False)
class TemporalCosts:
    """A coupled solve's money (EUR) by term, from its physical values: each period's energy
    ``(buy P_imp - sell P_exp) dt / 3.6e9`` (``P_imp``, ``P_exp`` the positive and negative parts
    of the source's signed power), storage throughput and DG energy; the terminal value; and the
    solver's objective in EUR, tie-break terms included."""

    energy_eur: FloatArray
    throughput_eur: FloatArray
    dg_eur: FloatArray
    terminal_eur: float
    objective_eur: float
    dt_h: FloatArray

    @property
    def period_eur(self) -> FloatArray:
        """Each period's cost (EUR), weighted by its duration."""
        return np.asarray(self.energy_eur + self.throughput_eur + self.dg_eur, dtype=np.float64)

    @property
    def rate_eur_per_h(self) -> FloatArray:
        """Each period's cost rate (EUR/h), unweighted."""
        return np.asarray(self.period_eur / self.dt_h, dtype=np.float64)

    @property
    def cost_eur(self) -> float:
        """The tariff's cost ``J`` (EUR), without the tie-break terms."""
        return float(np.sum(self.period_eur) + self.terminal_eur)

    @property
    def tiebreak_eur(self) -> float:
        """What the tie-break terms add to the solver's objective (EUR)."""
        return self.objective_eur - self.cost_eur


def monetary_costs(
    prices: Prices,
    dt_s: FloatArray,
    source_p_w: FloatArray,
    throughput_w: FloatArray,
    dg_p_w: FloatArray,
    value_eur_per_mwh: FloatArray,
    gained_j: FloatArray,
    objective_eur: float = np.nan,
) -> TemporalCosts:
    """The :class:`TemporalCosts` of periods of ``dt_s`` seconds, the source delivering
    ``source_p_w`` (W, import positive), the storage units' throughput ``P_ch + P_dis`` summed
    over them ``throughput_w`` (W) and the DG ``dg_p_w`` (``(H, m)``, W); ``gained_j`` each unit's
    ``E[H] - E[0]`` (J) at its terminal value; ``objective_eur`` the solver's objective in EUR."""
    mwh = dt_s / J_PER_MWH  # MWh per W over each period
    imp, exp = np.maximum(source_p_w, 0.0), np.maximum(-source_p_w, 0.0)
    energy = mwh * (prices.buy * imp - prices.sell * exp)
    dg = mwh * np.sum(prices.dg * dg_p_w, axis=1)
    terminal = -float(np.dot(value_eur_per_mwh, gained_j)) / J_PER_MWH
    return TemporalCosts(energy, mwh * prices.use * throughput_w, dg, terminal, objective_eur,
                         dt_s / S_PER_H)  # fmt: skip


@dataclass(frozen=True, slots=True, eq=False)
class TemporalResult:
    """What a coupled solve adds to its periods' results."""

    p_ch_w: FloatArray
    """``(H, n)``: each storage unit's charging power (W) as solved."""
    p_dis_w: FloatArray
    """``(H, n)``: its discharging power (W)."""
    e_j: FloatArray
    """``(H + 1, n)``: its energy at each boundary (J) as solved."""
    simultaneous: tuple[tuple[int, str], ...]
    """The periods and units charging and discharging at once (:func:`simultaneous`)."""
    schedule: ScheduleCheck | None
    """The net schedule against the units' ratings and energy, the energy rebuilt from the
    delivered powers (:func:`~gridfm_datakit_distr.opf.constraints.storage_schedule_check`)."""
    causes: tuple[str, ...]
    """:func:`screen`'s causes of infeasibility, found before the solve."""
    costs: TemporalCosts | None
    """The money of a solve under a tariff."""

    @property
    def exclusive(self) -> bool:
        return not self.simultaneous

    @property
    def physical(self) -> bool:
        """No unit charging and discharging at once and the schedule within its limits."""
        return self.exclusive and (self.schedule is None or self.schedule.ok)
