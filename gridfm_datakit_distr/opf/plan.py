"""A planned window outside its solver: its physical record and the joint checks.

A coupled horizon (:class:`~gridfm_datakit_distr.opf.horizon.OPFHorizon`) plans a window of
``H`` periods. :class:`WindowPlan` records the plan as physical values alone (W, var, J, s, EUR,
in the problem's unit order), next to :class:`WindowRules`, what the window declares whatever
its solution: the prescribed electrical state and the end (target time) of each period, the
storage units' equipment, initial energy and terminal requirement, the DG's ramps and the prices.
:func:`check_plan` checks the record against the rules again from the physical values, without
the solver's rows or bases: each check (:data:`PLAN_CHECKS`) an excess per unit of its scale,
accepted up to :data:`~gridfm_datakit_distr.opf.support.TOLERANCE_PU`.

- ``state`` (each period): 1 when the planned state is not the prescribed one;
- ``duration`` (each period): ``|dt - (t_k - t_{k-1})|`` per unit of that spacing, ``t_k`` the
  target times and ``t_{-1}`` the window's start;
- ``rating`` (each period and storage unit): the power checks of
  :func:`~gridfm_datakit_distr.opf.constraints.storage_schedule_check` (charge and discharge
  ratings, capability circle, reactive limit), per unit of the rating;
- ``exclusive`` (each period and storage unit): ``min(P_ch, P_dis)`` per unit of
  ``max(S, s_base)``, as :func:`~gridfm_datakit_distr.opf.temporal.simultaneous` flags it;
- ``split`` (each period and storage unit): the charge and discharge powers against the net power
  they make up, ``|P - (P_dis - P_ch)|``, and either part below 0, per unit of ``max(S, s_base)``;
- ``direction`` (each period and storage unit, prescribed modes only): the power against the
  prescribed direction, ``|P_dis|`` in a charging period and ``|P_ch|`` in a discharging one, per
  unit of ``max(S, s_base)``;
- ``ramp`` (each period and DG): the step from the previous period's power (from the delivered
  ``P[-1]`` for the first) beyond its rate times the spacing of the decision times, per unit of
  the power base;
- ``price`` (each period): the planned money against the money recomputed from the source's
  signed power, the storage units' throughput ``|P|`` and the DG's energy over the spacings, per
  unit of the money of the power base held over the period at the largest price;
- ``energy`` (each boundary and storage unit): the planned energy against the energy rebuilt from
  the initial energy and the net powers, one direction at a time
  (:func:`~gridfm_datakit_distr.scenarios.storage.energy_trace`), per unit of the capacity;
- ``energy_bounds`` (each boundary and storage unit): the rebuilt energy outside the usable range;
- ``terminal`` (the last boundary, each storage unit): the rebuilt final energy outside the
  window's requirement (:func:`terminal_interval`).

A failed check is located in time: boundary ``b`` at ``2b``, period ``k`` at ``2k + 1`` (between
its boundaries). :attr:`JointChecks.first_failure` is the earliest failure, ties in
:data:`PLAN_CHECKS` order: a changed sign of the net power in a middle period fails ``split`` in
that period (its charge and discharge powers no longer make it up), a consistent discharge in a
charging period ``direction``, a broken rating ``rating``, a changed duration ``duration``, a
changed state ``state``, an unmet terminal requirement ``terminal``.

The checks of the charge and discharge split (``exclusive``, ``split``, ``direction``) and of the
energy apply to free storage alone (:attr:`WindowRules.limits` given): fixed set-points carry no
split.

CasADi-free and engine-free.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.opf.constraints import storage_schedule_check
from gridfm_datakit_distr.opf.support import TOLERANCE_PU, FloatArray
from gridfm_datakit_distr.opf.temporal import (
    J_PER_MWH,
    S_PER_H,
    Prices,
    Resolved,
    TemporalInputs,
    TerminalRule,
    price_scale,
    resolve,
)
from gridfm_datakit_distr.scenarios.storage import StorageLimits

if TYPE_CHECKING:
    from gridfm_datakit_distr.opf.horizon import HorizonResult
    from gridfm_datakit_distr.opf.problem import OPFProblem

PLAN_CHECKS = (
    "state",
    "duration",
    "rating",
    "exclusive",
    "split",
    "direction",
    "ramp",
    "price",
    "energy",
    "energy_bounds",
    "terminal",
)
"""The joint checks of :func:`check_plan`, in their order at one instant."""
BOUNDARY_CHECKS = frozenset({"energy", "energy_bounds", "terminal"})
"""The checks located at an energy boundary; the others at a period."""
_RATING = ("charge_rating", "discharge_rating", "capability_circle", "reactive_limit")
_BOUNDS = ("energy_min", "energy_max")


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class WindowRules:
    """What a window declares, independently of its solution (module docstring)."""

    start_s: float
    """The window's start: the first period's decision time (s)."""
    target_s: FloatArray
    """``(H,)``: each period's end, the instant its planned state stands for (s)."""
    states: tuple[str, ...]
    """The prescribed electrical state (``state_id``) of each period."""
    s_base_va: float
    limits: StorageLimits | None = None
    e0_j: FloatArray = field(default_factory=lambda: np.zeros(0))
    """``(n,)``: each storage unit's energy at the window's start (J)."""
    charging: NDArray[np.bool_] | None = None
    """``(H, n)``: the prescribed direction, true to charge; None when relaxed."""
    terminal: TerminalRule = "free"
    terminal_j: tuple[FloatArray, FloatArray] = (np.zeros(0), np.zeros(0))
    """Each unit's required final energy interval (J, :func:`terminal_interval`)."""
    ramp: tuple[FloatArray, FloatArray, FloatArray, float] | None = None
    """The DG's up and down rates (W/s), delivered power before the window (W) and the spacing
    from that delivery's decision to the window's start (s); None without ramps."""
    prices: Prices | None = None
    value_eur_per_mwh: FloatArray = field(default_factory=lambda: np.zeros(0))
    """Each storage unit's terminal value (EUR/MWh; 0 without the rule)."""

    @property
    def horizon(self) -> int:
        return int(self.target_s.size)

    @property
    def spacing_s(self) -> FloatArray:
        """``(H,)``: each period's duration from the declared times (s)."""
        return np.diff(np.r_[self.start_s, self.target_s])


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class WindowPlan:
    """A solved window's physical values (``n`` storage units, ``m`` DG, positive injected)."""

    rules: WindowRules
    state_ids: tuple[str, ...]
    """The state each period was planned at."""
    dt_s: FloatArray
    """``(H,)``: each period's duration as planned (its weight in hours times 3600)."""
    source_p_w: FloatArray
    """``(H,)``: the source's active power (W, import positive)."""
    bess_p_w: FloatArray
    """``(H, n)``: the storage units' net active power (W)."""
    bess_q_var: FloatArray
    p_ch_w: FloatArray
    """``(H, n)``: the charging power the plan holds (W, >= 0)."""
    p_dis_w: FloatArray
    dg_p_w: FloatArray
    """``(H, m)``."""
    e_j: FloatArray
    """``(H + 1, n)``: the planned energy at each boundary (J)."""
    period_eur: FloatArray
    """``(H,)``: each period's planned money (EUR; NaN without a tariff)."""
    bess_names: tuple[str, ...] = ()
    dg_names: tuple[str, ...] = ()

    @property
    def horizon(self) -> int:
        return int(self.dt_s.size)


def terminal_interval(r: Resolved) -> tuple[FloatArray, FloatArray]:
    """The final energy each unit must reach under ``r``'s terminal rule (J): ``cyclic``
    ``[E0, E0]``, ``cyclic_min`` ``[E0, E_max]``, ``band`` its band, ``free`` and ``value`` the
    usable range."""
    lim = r.limits
    if lim is None:
        return np.zeros(0), np.zeros(0)
    lo, hi = lim.e_min_j.copy(), lim.e_max_j.copy()
    if r.terminal == "cyclic":
        lo, hi = r.e0_j.copy(), r.e0_j.copy()
    elif r.terminal == "cyclic_min":
        lo = r.e0_j.copy()
    elif r.terminal == "band":
        assert r.band_j is not None
        lo, hi = np.maximum(lo, r.band_j[0]), np.minimum(hi, r.band_j[1])
    return lo, hi


def plan_of(
    result: HorizonResult,
    temporal: TemporalInputs,
    problem: OPFProblem,
    *,
    start_s: float,
    target_s: FloatArray,
    states: tuple[str, ...],
    state_ids: tuple[str, ...],
) -> WindowPlan:
    """The plan of a coupled solve ``result`` of ``temporal`` (``problem``: a period's problem,
    for the units' names and the power base): its rules from ``temporal`` and the declared
    ``start_s``, ``target_s`` and prescribed ``states``; ``state_ids`` the states it was planned
    at. ``ValueError`` without a coupled result."""
    t = result.temporal
    if t is None:
        raise ValueError("a window plan needs a coupled solve (its TemporalResult)")
    dt = np.asarray(temporal.dt_s, dtype=np.float64).ravel()
    h, n, m = dt.size, len(problem.bess_names), len(problem.dg_names)
    r = resolve(temporal, dt / S_PER_H, n, m)
    rules = WindowRules(
        start_s=float(start_s), target_s=np.asarray(target_s, dtype=np.float64).ravel(),
        states=tuple(states), s_base_va=problem.s_base_va, limits=r.limits, e0_j=r.e0_j,
        charging=r.charging, terminal=r.terminal, terminal_j=terminal_interval(r), ramp=r.ramp,
        prices=r.prices, value_eur_per_mwh=r.value,
    )  # fmt: skip
    periods = result.periods
    if t.p_ch_w.shape[1] == n:  # free storage: its split as solved
        p_ch, p_dis, e = t.p_ch_w, t.p_dis_w, t.e_j
    else:  # fixed set-points: no split, no energy of the solve
        p_ch, p_dis, e = np.zeros((h, n)), np.zeros((h, n)), np.zeros((h + 1, 0))
    return WindowPlan(
        rules=rules, state_ids=tuple(state_ids), dt_s=dt,
        source_p_w=np.array([p.source_p_w for p in periods], dtype=np.float64),
        bess_p_w=np.array([p.bess_p_w for p in periods], dtype=np.float64).reshape(h, n),
        bess_q_var=np.array([p.bess_q_var for p in periods], dtype=np.float64).reshape(h, n),
        p_ch_w=p_ch, p_dis_w=p_dis,
        dg_p_w=np.array([p.dg_p_w for p in periods], dtype=np.float64).reshape(h, m),
        e_j=e, period_eur=np.full(h, np.nan) if t.costs is None else t.costs.period_eur,
        bess_names=problem.bess_names, dg_names=problem.dg_names,
    )  # fmt: skip


@dataclass(frozen=True, slots=True)
class PlanFailure:
    """A failed joint check at its first failing instant."""

    check: str
    at: int
    """The period, or the boundary for :data:`BOUNDARY_CHECKS`."""
    item: str | None
    """The worst unit there; None for a check of the whole period."""
    excess: float

    @property
    def position(self) -> int:
        """The failure's place in time: boundary ``b`` at ``2b``, period ``k`` at ``2k + 1``."""
        return 2 * self.at if self.check in BOUNDARY_CHECKS else 2 * self.at + 1

    def __str__(self) -> str:
        where = "boundary" if self.check in BOUNDARY_CHECKS else "period"
        item = f" {self.item}" if self.item is not None else ""
        return f"{self.check}: {where} {self.at}{item} by {self.excess:.2e}"


@dataclass(frozen=True, slots=True, eq=False)
class JointChecks:
    """The outcome of :func:`check_plan`."""

    excess: dict[str, FloatArray]
    """Each check of :data:`PLAN_CHECKS`: ``(H, items)`` or, at the boundaries, ``(H + 1,
    items)``; 0 within its limit."""
    items: dict[str, tuple[str, ...]]
    """The columns of each check's excess (empty for a check of the whole period)."""
    e_rebuilt_j: FloatArray
    """``(H + 1, n)``: the energy rebuilt from the initial energy and the net powers (J)."""

    @property
    def failures(self) -> tuple[PlanFailure, ...]:
        """Each failed check at its first failing instant, earliest first (module docstring)."""
        out = []
        for name in PLAN_CHECKS:
            x = self.excess[name]
            bad = np.flatnonzero(~np.all(x <= TOLERANCE_PU, axis=1)) if x.size else np.zeros(0)
            if bad.size:
                at = int(bad[0])
                row = np.where(np.isnan(x[at]), np.inf, x[at])
                u = int(np.argmax(row))
                names = self.items[name]
                out.append(PlanFailure(name, at, names[u] if names else None, float(row[u])))
        order = {c: i for i, c in enumerate(PLAN_CHECKS)}
        return tuple(sorted(out, key=lambda f: (f.position, order[f.check])))

    @property
    def first_failure(self) -> PlanFailure | None:
        failures = self.failures
        return failures[0] if failures else None

    @property
    def ok(self) -> bool:
        return not self.failures

    @property
    def reason(self) -> str | None:
        """The failed checks, earliest first; None when :attr:`ok`."""
        return "; ".join(map(str, self.failures)) or None


def check_plan(plan: WindowPlan) -> JointChecks:
    """The joint checks of ``plan`` against its rules (module docstring). ``ValueError`` when the
    plan's arrays do not fit its rules."""
    rules, h = plan.rules, plan.horizon
    n, m = len(plan.bess_names), len(plan.dg_names)
    if rules.horizon != h or len(plan.state_ids) != h or len(rules.states) != h:
        raise ValueError(f"a plan of {h} periods for rules of {rules.horizon}")
    spacing = rules.spacing_s
    if np.any(~(spacing > 0)):
        raise ValueError(f"declared times {rules.start_s}, {rules.target_s} must increase")
    excess = {
        "state": np.array([[a != b] for a, b in zip(plan.state_ids, rules.states, strict=True)],
                          dtype=np.float64),
        "duration": (np.abs(plan.dt_s - spacing) / spacing)[:, None],
    }  # fmt: skip
    items: dict[str, tuple[str, ...]] = {"state": (), "duration": (), "price": ()}
    rebuilt = np.zeros((h + 1, 0))
    zeros_p, zeros_b = np.zeros((h, n)), np.zeros((h + 1, n))
    rating, exclusive, energy, bounds, terminal = zeros_p, zeros_p, zeros_b, zeros_b, zeros_b
    split, direction = zeros_p, zeros_p
    if n and rules.limits is not None:
        lim, s = rules.limits, rules.s_base_va
        check = storage_schedule_check(lim, rules.e0_j, spacing, plan.bess_p_w, plan.bess_q_var,
                                       plan.bess_names, TOLERANCE_PU * s)  # fmt: skip
        rebuilt = check.e_j
        rating = np.max([check.excess[c] for c in _RATING], axis=0)
        bounds = np.max([check.excess[c] for c in _BOUNDS], axis=0)
        scale = np.maximum(lim.s_rated_va, s)
        exclusive = np.minimum(plan.p_ch_w, plan.p_dis_w) / scale
        split, direction = (x / scale for x in _split_excess(plan))
        cap = lim.e_capacity_j
        energy = np.abs(plan.e_j - rebuilt) / cap if plan.e_j.size else zeros_b
        lo, hi = rules.terminal_j
        terminal = zeros_b.copy()
        terminal[h] = np.maximum(np.maximum(lo - rebuilt[h], rebuilt[h] - hi), 0.0) / cap
    excess |= {"rating": rating, "exclusive": exclusive, "split": split, "direction": direction,
               "energy": energy, "energy_bounds": bounds, "terminal": terminal}  # fmt: skip
    excess["ramp"] = _ramp_excess(plan, spacing) if m and rules.ramp else np.zeros((h, m))
    excess["price"] = _price_excess(plan, spacing)
    for name in ("rating", "exclusive", "split", "direction", "energy", "energy_bounds",
                 "terminal"):  # fmt: skip
        items[name] = plan.bess_names
    items["ramp"] = plan.dg_names
    return JointChecks(excess, items, rebuilt)


def _split_excess(plan: WindowPlan) -> tuple[FloatArray, FloatArray]:
    """``(H, n)`` each (W): the charge and discharge powers against the net power they make up
    or below 0 (``split``), and against the prescribed direction (``direction``, 0 when
    relaxed)."""
    ch, dis = plan.p_ch_w, plan.p_dis_w
    negative = np.maximum(-np.minimum(ch, dis), 0.0)
    split = np.maximum(np.abs(plan.bess_p_w - (dis - ch)), negative)
    charging = plan.rules.charging
    direction = np.zeros_like(split) if charging is None else np.abs(np.where(charging, dis, ch))
    return split, direction


def _ramp_excess(plan: WindowPlan, spacing: FloatArray) -> FloatArray:
    """``(H, m)``: each DG's step beyond its ramp, per unit of the power base."""
    assert plan.rules.ramp is not None
    up, down, prev, delta0 = plan.rules.ramp
    delta = np.r_[delta0, spacing[:-1]][:, None]
    step = np.diff(np.vstack([prev[None], plan.dg_p_w]), axis=0)
    over = np.maximum(np.maximum(step - up * delta, -step - down * delta), 0.0)
    return np.asarray(over / plan.rules.s_base_va, dtype=np.float64)


def _price_excess(plan: WindowPlan, spacing: FloatArray) -> FloatArray:
    """``(H, 1)``: the planned money against the money of the physical values (module
    docstring); 0 without a tariff."""
    prices, h = plan.rules.prices, plan.horizon
    if prices is None:
        return np.zeros((h, 1))
    mwh = spacing / J_PER_MWH
    src = plan.source_p_w
    energy = mwh * (prices.buy * np.maximum(src, 0.0) - prices.sell * np.maximum(-src, 0.0))
    use = mwh * prices.use * np.sum(np.abs(plan.bess_p_w), axis=1)
    dg = mwh * np.sum(prices.dg * plan.dg_p_w, axis=1)
    scale = plan.rules.s_base_va * mwh * price_scale(prices, plan.rules.value_eur_per_mwh)
    return (np.abs(plan.period_eur - (energy + use + dg)) / scale)[:, None]
