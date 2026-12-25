"""The energy of the storage units on a QSTS path: their description, one feasible transition per
control tick and an independent ledger check (B13 F01-F02). Engine-free and deterministic.

**Description** (:class:`StorageLimits`, one array entry per unit, SI): capacity ``E_cap`` (J,
3.6e6 J per kWh), usable range ``[E_min, E_max]`` within ``[0, E_cap]``, charge and discharge
ratings at the terminals ``P_ch_max``, ``P_dis_max`` (W), efficiencies ``eta_c``, ``eta_d`` in
``(0, 1]``, the inverter's apparent-power rating ``S`` (VA) and reactive limit ``Q_max`` (var).
Converter losses are inside the efficiencies; there is no standby loss or degradation.

**Transition** (:func:`transition`). Over a tick of ``dt`` seconds a unit holds a terminal power
``P = P_dis - P_ch`` (positive: injected into the grid), ``P_ch, P_dis >= 0`` and at most one
positive. A request ``(P_req, Q_req)`` is clipped, active power first, to

    P_ch  <= min(P_ch_max,  (E_max - E) / (eta_c * dt), S)
    P_dis <= min(P_dis_max, (E - E_min) * eta_d / dt,   S)
    |Q|   <= min(Q_max, sqrt(S^2 - P^2))

and the energy at the end of the tick is ``E_next = E + dt * (eta_c * P_ch - P_dis / eta_d)``,
all in float64; ``SoC = E / E_cap``. An energy room below zero (``E`` past a bound by
round-off) counts as zero. Each clipped component records the bound that set it
(:data:`REASONS`, a bit per bound). The caller owns the energy and commits ``E_next`` once per
accepted tick (``solve/qsts_storage.py``).

**Ledger** (:func:`verify_energy_ledger`). Rebuilds the energy trace from the delivered terminal
energies alone, without the limits or :func:`transition`, and compares it with the recorded one
within a declared tolerance: :func:`float64_tolerance_j` for float64 records, plus
:func:`float32_tolerance_j` when the powers come from a float32 column (``scenarios/der.p_w``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields

import numpy as np
from numpy.typing import ArrayLike, NDArray

from gridfm_datakit_distr.config.temporal import QstsStorage

__all__ = [
    "J_PER_KWH",
    "REASONS",
    "LedgerCheck",
    "StorageLimits",
    "StorageStep",
    "energy_trace",
    "float32_tolerance_j",
    "float64_tolerance_j",
    "q_limit_var",
    "reason_names",
    "terminal_energies",
    "transition",
    "verify_energy_ledger",
]

J_PER_KWH = 3.6e6
"""Joules per kilowatt-hour."""
REASONS = (
    "charge_rating",
    "discharge_rating",
    "energy_max",
    "energy_min",
    "apparent_power",
    "reactive_limit",
    "capability_circle",
)
"""The bound that clipped a request, bit ``i`` of :attr:`StorageStep.reasons` for ``REASONS[i]``:
the charge or discharge rating, the energy room up to ``E_max`` or down to ``E_min``, the apparent
power ``S`` on the active power, then ``Q_max`` or the circle ``sqrt(S^2 - P^2)`` on the reactive
power."""
_BIT = {name: np.uint8(1 << i) for i, name in enumerate(REASONS)}
_F32_UNIT_ROUNDOFF = 2.0**-24
"""Largest relative error of rounding a normal float64 to float32."""


def _vector(value: ArrayLike, name: str) -> NDArray[np.float64]:
    out = np.atleast_1d(np.asarray(value, dtype=np.float64))
    if out.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be finite, got {out}")
    return out


def q_limit_var(q_max_var: ArrayLike, s_rated_va: ArrayLike, p_w: ArrayLike) -> NDArray[np.float64]:
    """The largest |Q| (var) at active power ``p_w`` (W): the reactive limit within what the
    capability circle of radius ``s_rated_va`` (VA) leaves at that power."""
    s = np.asarray(s_rated_va, dtype=np.float64)
    room = np.sqrt(np.maximum(s**2 - np.asarray(p_w, dtype=np.float64) ** 2, 0.0))
    return np.minimum(np.asarray(q_max_var, dtype=np.float64), room)


@dataclass(frozen=True, slots=True, eq=False)
class StorageLimits:
    """The equipment of each storage unit, described once (SI, one entry per unit)."""

    e_capacity_j: NDArray[np.float64]
    e_min_j: NDArray[np.float64]
    e_max_j: NDArray[np.float64]
    p_ch_max_w: NDArray[np.float64]
    p_dis_max_w: NDArray[np.float64]
    eta_c: NDArray[np.float64]
    eta_d: NDArray[np.float64]
    s_rated_va: NDArray[np.float64]
    q_max_var: NDArray[np.float64]

    def __post_init__(self) -> None:
        n = None
        for f in fields(self):
            value = _vector(getattr(self, f.name), f.name)
            object.__setattr__(self, f.name, value)
            if n is not None and value.size != n:
                raise ValueError(f"{f.name} has {value.size} units, expected {n}")
            n = value.size
        problems = []
        if np.any(self.e_capacity_j <= 0):
            problems.append("capacity must be positive")
        if np.any(self.e_min_j < 0) or np.any(self.e_max_j > self.e_capacity_j):
            problems.append("usable range must lie within [0, capacity]")
        if np.any(self.e_min_j > self.e_max_j):
            problems.append("e_min_j must not exceed e_max_j")
        for name in ("eta_c", "eta_d"):
            eta = getattr(self, name)
            if np.any(eta <= 0) or np.any(eta > 1):
                problems.append(f"{name} must lie in (0, 1]")
        for name in ("p_ch_max_w", "p_dis_max_w", "s_rated_va", "q_max_var"):
            if np.any(getattr(self, name) < 0):
                problems.append(f"{name} must not be negative")
        if problems:
            raise ValueError("invalid storage units: " + "; ".join(problems))

    @classmethod
    def of(
        cls,
        kw: Sequence[float],
        s_rated_va: Sequence[float],
        q_max_var: Sequence[float],
        spec: QstsStorage,
    ) -> StorageLimits:
        """The units of power ratings ``kw`` (kW), inverter ratings ``s_rated_va`` (VA) and
        reactive limits ``q_max_var`` (var) with ``spec``'s energy (``scenarios.storage``)."""
        p = 1e3 * _vector(kw, "kw")
        capacity = spec.energy_kwh_per_kw * J_PER_KWH * (p / 1e3)
        n = p.size
        return cls(
            e_capacity_j=capacity,
            e_min_j=spec.soc_min * capacity,
            e_max_j=spec.soc_max * capacity,
            p_ch_max_w=spec.charge_rating * p,
            p_dis_max_w=spec.discharge_rating * p,
            eta_c=np.full(n, spec.eta_charge),
            eta_d=np.full(n, spec.eta_discharge),
            s_rated_va=_vector(s_rated_va, "s_rated_va"),
            q_max_var=_vector(q_max_var, "q_max_var"),
        )

    @property
    def n_units(self) -> int:
        return int(self.e_capacity_j.size)

    def check_energy(self, e_j: ArrayLike) -> NDArray[np.float64]:
        """``e_j`` (J) as a float64 vector; ``ValueError`` unless finite, one per unit and within
        each unit's usable range (an initial energy)."""
        e = _vector(e_j, "energy")
        if e.size != self.n_units:
            raise ValueError(f"energy has {e.size} values for {self.n_units} units")
        bad = np.flatnonzero((e < self.e_min_j) | (e > self.e_max_j))
        if bad.size:
            u = int(bad[0])
            raise ValueError(
                f"unit {u}: energy {e[u]:.6g} J outside its usable range "
                f"[{self.e_min_j[u]:.6g}, {self.e_max_j[u]:.6g}] J"
            )
        return e


@dataclass(frozen=True, slots=True, eq=False)
class StorageStep:
    """The feasible outcome of one request over one tick (one entry per unit)."""

    p_w: NDArray[np.float64]
    """Delivered active power at the terminals (W, positive injected)."""
    q_var: NDArray[np.float64]
    """Delivered reactive power (var)."""
    p_ch_w: NDArray[np.float64]
    """Charging power at the terminals (W, >= 0)."""
    p_dis_w: NDArray[np.float64]
    """Discharging power at the terminals (W, >= 0)."""
    e_next_j: NDArray[np.float64]
    """Energy at the end of the tick (J)."""
    soc_next: NDArray[np.float64]
    """``e_next_j`` over the capacity."""
    p_ch_limit_w: NDArray[np.float64]
    """The largest charging power over this tick: ratings and energy room (W)."""
    p_dis_limit_w: NDArray[np.float64]
    """The largest discharging power over this tick (W)."""
    reasons: NDArray[np.uint8]
    """The bounds that clipped the request (bits of :data:`REASONS`); 0: delivered as requested."""


def transition(
    limits: StorageLimits, e_j: ArrayLike, p_req_w: ArrayLike, q_req_var: ArrayLike, dt_s: float
) -> StorageStep:
    """The feasible power and next energy of each unit holding the request ``(p_req_w,
    q_req_var)`` (W, var; positive injected) for ``dt_s`` seconds from energy ``e_j`` (J), by
    the equations of the module docstring. ``ValueError`` for non-finite inputs, a non-positive or
    non-finite ``dt_s``, or a vector not of one value per unit."""
    if not (np.isfinite(dt_s) and dt_s > 0):
        raise ValueError(f"dt_s must be positive and finite, got {dt_s}")
    n = limits.n_units
    e, p_req, q_req = (_vector(x, name) for x, name in ((e_j, "energy"), (p_req_w, "p_req_w"),
                                                         (q_req_var, "q_req_var")))  # fmt: skip
    for x, name in ((e, "energy"), (p_req, "p_req_w"), (q_req, "q_req_var")):
        if x.size != n:
            raise ValueError(f"{name} has {x.size} values for {n} units")
    lim = limits
    dt = np.float64(dt_s)
    room_ch = np.maximum(lim.e_max_j - e, 0.0) / (lim.eta_c * dt)
    room_dis = np.maximum(e - lim.e_min_j, 0.0) * lim.eta_d / dt
    ch_limit = np.minimum(np.minimum(lim.p_ch_max_w, room_ch), lim.s_rated_va)
    dis_limit = np.minimum(np.minimum(lim.p_dis_max_w, room_dis), lim.s_rated_va)
    ch_req, dis_req = np.maximum(-p_req, 0.0), np.maximum(p_req, 0.0)
    p_ch, p_dis = np.minimum(ch_req, ch_limit), np.minimum(dis_req, dis_limit)
    reasons = np.zeros(n, dtype=np.uint8)
    for req, limit, bounds in (
        (ch_req, ch_limit, (("charge_rating", lim.p_ch_max_w), ("energy_max", room_ch))),
        (dis_req, dis_limit, (("discharge_rating", lim.p_dis_max_w), ("energy_min", room_dis))),
    ):
        clipped = req > limit
        for name, bound in (*bounds, ("apparent_power", lim.s_rated_va)):
            reasons |= np.where(clipped & (bound == limit), _BIT[name], np.uint8(0))
    p = p_dis - p_ch
    room_q = np.sqrt(np.maximum(lim.s_rated_va**2 - p**2, 0.0))
    q_limit = np.minimum(lim.q_max_var, room_q)
    q = np.clip(q_req, -q_limit, q_limit)
    clipped_q = np.abs(q_req) > q_limit
    reasons |= np.where(clipped_q & (lim.q_max_var == q_limit), _BIT["reactive_limit"], 0).astype(
        np.uint8
    )
    reasons |= np.where(clipped_q & (room_q == q_limit), _BIT["capability_circle"], 0).astype(
        np.uint8
    )
    e_next = e + dt * (lim.eta_c * p_ch - p_dis / lim.eta_d)
    return StorageStep(
        p_w=p, q_var=q, p_ch_w=p_ch, p_dis_w=p_dis, e_next_j=e_next,
        soc_next=e_next / lim.e_capacity_j, p_ch_limit_w=ch_limit, p_dis_limit_w=dis_limit,
        reasons=reasons,
    )  # fmt: skip


def reason_names(mask: int) -> str | None:
    """The bounds of a :attr:`StorageStep.reasons` mask, ``+``-joined in :data:`REASONS` order;
    None for 0."""
    names = [name for i, name in enumerate(REASONS) if mask & (1 << i)]
    return "+".join(names) or None


# ------------------------------------------------------------------ the independent ledger


@dataclass(frozen=True, slots=True)
class LedgerCheck:
    """The comparison of a recorded energy trace with the one rebuilt from delivered energies."""

    max_error_j: float
    """Largest |recorded - rebuilt| (J)."""
    first_failure: int | None
    """The first step whose error exceeds the tolerance; None when every step agrees."""

    @property
    def ok(self) -> bool:
        return self.first_failure is None


def terminal_energies(
    p_w: ArrayLike, dt_s: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The charged and discharged terminal energies (J, each >= 0) of the delivered powers ``p_w``
    (W, positive injected) held for ``dt_s`` seconds each."""
    p, dt = _vector(p_w, "p_w"), _vector(dt_s, "dt_s")
    return dt * np.maximum(-p, 0.0), dt * np.maximum(p, 0.0)


def energy_trace(
    e0_j: ArrayLike, charge_j: ArrayLike, discharge_j: ArrayLike, eta_c: ArrayLike, eta_d: ArrayLike
) -> NDArray[np.float64]:
    """The energy (J) at every boundary of a sequence of steps, ``E[0] = e0_j`` then
    ``E[k + 1] = E[k] + eta_c * charge[k] - discharge[k] / eta_d``, from the terminal energies
    charged and discharged in each step (J, steps along the first axis, one column per unit or a
    single unit). Neither the limits nor :func:`transition`: the ledger's own arithmetic."""
    ch, dis = np.asarray(charge_j, dtype=np.float64), np.asarray(discharge_j, dtype=np.float64)
    e0 = np.asarray(e0_j, dtype=np.float64)
    step = np.asarray(eta_c, dtype=np.float64) * ch - dis / np.asarray(eta_d, dtype=np.float64)
    return np.concatenate([e0[None], e0 + np.cumsum(step, axis=0)])


def verify_energy_ledger(
    e0_j: float,
    charge_j: ArrayLike,
    discharge_j: ArrayLike,
    recorded_j: ArrayLike,
    *,
    eta_c: float,
    eta_d: float,
    tol_j: float,
) -> LedgerCheck:
    """Rebuild one unit's energy after each step from its initial energy ``e0_j`` and the terminal
    energies it charged and discharged in each step (J, :func:`terminal_energies`), ``E += eta_c
    * charge - discharge / eta_d``, and compare it with ``recorded_j``, its recorded energy after
    each step, within ``tol_j`` (J). Uses neither the limits nor :func:`transition`."""
    ch, dis = _vector(charge_j, "charge_j"), _vector(discharge_j, "discharge_j")
    rec = _vector(recorded_j, "recorded_j")
    if not ch.size == dis.size == rec.size:
        raise ValueError(f"steps differ: {ch.size} charge, {dis.size} discharge, {rec.size} energy")
    if np.any(ch < 0) or np.any(dis < 0):
        raise ValueError("terminal energies must be non-negative")
    rebuilt = energy_trace(e0_j, ch, dis, eta_c, eta_d)[1:]
    error = np.abs(rec - rebuilt)
    bad = np.flatnonzero(error > tol_j)
    return LedgerCheck(float(error.max()) if error.size else 0.0, int(bad[0]) if bad.size else None)


def float64_tolerance_j(n_steps: int, e_capacity_j: float, eta_c: float, eta_d: float) -> float:
    """Declared tolerance (J) of a float64 ledger of ``n_steps`` steps: 8 roundings of the energy
    scale per step, the scale being the capacity over the efficiencies (a step moves at most
    ``E_cap`` stored, ``E_cap / eta`` at the terminals)."""
    eps = float(np.finfo(np.float64).eps)
    return 8.0 * eps * max(n_steps, 1) * e_capacity_j / (eta_c * eta_d)


def float32_tolerance_j(p_w: ArrayLike, dt_s: ArrayLike, eta_d: float) -> float:
    """Declared extra tolerance (J) of a ledger rebuilt from powers stored as float32
    (``scenarios/der.p_w``): rounding moves each power by at most ``2^-24 |p|``, which moves a
    step's energy by at most ``dt * 2^-24 |p| / eta_d`` (``eta_c <= 1 <= 1 / eta_d``)."""
    p, dt = _vector(p_w, "p_w"), _vector(dt_s, "dt_s")
    return float(np.sum(dt * np.abs(p)) * _F32_UNIT_ROUNDOFF / eta_d)
