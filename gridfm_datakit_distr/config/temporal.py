"""The QSTS (quasi-static time-series) branch of the generation config.

``scenarios.mode: qsts`` replaces the independent snapshot scenarios with ``R`` chronological
trajectories over the source load profiles. Each trajectory ``r`` starts at source row
``a[r]`` (``start_indices``), consumes ``W`` warm-up rows (``warmup_steps``) and reports
``T`` outputs (``steps``), one every ``M = output_step_s / input_step_s`` input rows.
The control clock ticks every ``controls.step_s`` seconds (``mode: time``); with ``adaptive`` it
solves only the ticks at which something can happen (opt-in, validated devices only). The path
count ``R = len(start_indices)`` and the total observations ``R * T`` are derived;
``n_scenarios_per_variant`` is a computed field of the resolved config so existing consumers
(manifest, card, Croissant, merge) keep working.

Rejected (validated here and in ``schema.py``'s cross-field rules): an
``n_scenarios_per_variant`` other than ``R * T``, empty or negative ``start_indices``, negative
``warmup_steps``, ``steps < 1``, a non-integral cadence (``input_step_s % step_s != 0`` or
``output_step_s % input_step_s != 0``), ``R * T > 2**31``, tap jitter, static settling,
``same_timestamp: false`` and dispatchable generators.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Literal

from pydantic import Field, computed_field, field_validator, model_serializer, model_validator

from gridfm_datakit_distr.config._base import MAX_SCENARIOS_PER_VARIANT, _Config
from gridfm_datakit_distr.config.plans import QstsPlans, QstsTariff
from gridfm_datakit_distr.model.trajectory import TrajectoryPlan

__all__ = [
    "Ar1Process",
    "FractionProcess",
    "QstsInverter",
    "QstsPlans",
    "QstsScenarios",
    "QstsStorage",
    "QstsTariff",
    "QstsTimeControls",
    "QstsTrajectories",
    "SiteProcess",
    "SourceVoltageProcess",
    "UnbalanceProcess",
]


class QstsTrajectories(_Config):
    """The trajectory plan of a QSTS run: ``R`` equal-length paths over one source profile.

    ``start_indices[r]`` is the first warm-up source row (zero-based) of path ``r``; each path
    then consumes ``warmup_steps`` warm-up rows and reports ``steps`` outputs, each closing
    ``M = output_step_s / input_step_s`` input rows. All durations are integer seconds;
    ``input_step_s`` must be a multiple of the control tick (``scenarios.controls.step_s``) and
    ``output_step_s`` a multiple of ``input_step_s``.
    """

    start_indices: list[int] = Field(
        min_length=1,
        description="First warm-up source row (zero-based) of each trajectory; its length is "
        "the path count R. Non-negative, non-empty.",
    )
    warmup_steps: int = Field(
        default=0,
        ge=0,
        description="Warm-up input rows per path, consumed but never reported (W).",
    )
    steps: int = Field(
        ge=1,
        description="Reported outputs per path (T >= 1).",
    )
    input_step_s: int = Field(
        gt=0,
        description="Duration of one input row in seconds (d); a multiple of the control tick.",
    )
    output_step_s: int = Field(
        gt=0,
        description="Duration of one output step in seconds: a multiple M of `input_step_s`; "
        "each output observes the end of its M input rows and stores their energies.",
    )
    calendar_origin: str | None = Field(
        default=None,
        description="ISO 8601 date or date-time of the source's first row (the start of row 0), "
        "recorded in `trajectories/paths` as given; null: the source is not dated. Metadata "
        "only: no season, weekday or sun position is derived from it.",
    )

    @field_validator("calendar_origin")
    @classmethod
    def _iso(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                datetime.fromisoformat(value)
            except ValueError as exc:
                raise ValueError(f"calendar_origin must be ISO 8601, got {value!r}") from exc
        return value

    @field_validator("start_indices")
    @classmethod
    def _non_negative(cls, value: list[int]) -> list[int]:
        if any(a < 0 for a in value):
            raise ValueError(f"start_indices must be non-negative, got {value}")
        return value

    @model_validator(mode="after")
    def _cadence(self) -> QstsTrajectories:
        if self.output_step_s % self.input_step_s != 0:
            raise ValueError(
                f"output_step_s {self.output_step_s} is not a multiple of input_step_s "
                f"{self.input_step_s}"
            )
        return self


class Ar1Process(_Config):
    """A slowly varying input of a QSTS trajectory: a stationary Gaussian AR(1) process sampled at
    every input row, then clipped to its bounds; a number is a constant (``sigma = 0``).

    With ``d`` the input step, ``rho = exp(-d / tau_s)`` and ``z_i ~ N(0, 1)`` from the
    trajectory's stream of source row ``i``, the latent value starts stationary at the path's
    first warm-up row, ``x = mean + sigma z``, then follows
    ``x_i = mean + rho (x_{i-1} - mean) + sigma sqrt(1 - rho^2) z_i``. The emitted value is
    ``x_i`` clipped to ``[lower, upper]`` (the latent value is not: clipping does not bias the
    next rows) and every clipped row is counted in ``trajectories/paths``.
    """

    mean: float = Field(description="Stationary mean.")
    sigma: float = Field(
        default=0.0, ge=0.0, description="Stationary standard deviation; 0: constant."
    )
    tau_s: float | None = Field(
        default=None,
        gt=0.0,
        description="Correlation time (s): lag-`d` correlation `exp(-d / tau_s)`; required "
        "when the process varies.",
    )
    lower: float | None = Field(default=None, description="Lower clipping bound; null: none.")
    upper: float | None = Field(default=None, description="Upper clipping bound; null: none.")

    @model_validator(mode="before")
    @classmethod
    def _constant(cls, data: Any) -> Any:
        if isinstance(data, int | float) and not isinstance(data, bool):
            return {"mean": data}
        return data

    @model_validator(mode="after")
    def _consistent(self) -> Ar1Process:
        if self.varies and self.tau_s is None:
            raise ValueError("a varying process needs tau_s")
        lower = -math.inf if self.lower is None else self.lower
        upper = math.inf if self.upper is None else self.upper
        if not lower <= self.mean <= upper:
            raise ValueError(f"mean {self.mean} outside [{self.lower}, {self.upper}]")
        return self

    @property
    def varies(self) -> bool:
        """Whether any part of the process is random."""
        return self.sigma > 0


class SourceVoltageProcess(Ar1Process):
    """Positive-sequence magnitude of the source's ideal voltage (pu), slowly varying."""

    mean: float = Field(default=1.0, gt=0.0, description="Stationary mean (pu).")
    lower: float | None = Field(
        default=None, gt=0.0, description="Lower clipping bound (pu); required when varying."
    )

    @model_validator(mode="after")
    def _positive(self) -> SourceVoltageProcess:
        if self.varies and self.lower is None:
            raise ValueError("a varying source voltage needs a lower bound > 0")
        return self


class FractionProcess(Ar1Process):
    """A slowly varying fraction, clipped to ``[lower, upper]`` within ``[0, 1]``."""

    mean: float = Field(default=0.0, ge=0.0, le=1.0, description="Stationary mean.")
    lower: float = Field(default=0.0, ge=0.0, le=1.0, description="Lower clipping bound.")
    upper: float = Field(default=1.0, ge=0.0, le=1.0, description="Upper clipping bound.")


class UnbalanceProcess(FractionProcess):
    """Negative- over positive-sequence magnitude of the source's ideal voltage, slowly varying;
    its angle starts uniform on ``[0, 2 pi)`` per trajectory and drifts as a zero-mean AR(1)
    with ``angle_sigma_rad`` and the same ``tau_s``, wrapped (never clipped)."""

    angle_sigma_rad: float = Field(
        default=0.0, ge=0.0, description="Standard deviation of the angle's drift (rad); 0: fixed."
    )

    @property
    def varies(self) -> bool:
        return self.sigma > 0 or self.angle_sigma_rad > 0

    @property
    def enabled(self) -> bool:
        """Whether the source has a negative sequence at all."""
        return self.mean > 0 or self.sigma > 0


class SiteProcess(FractionProcess):
    """A fraction shared by a network's sites plus a residual per site: the common AR(1) value
    plus a zero-mean AR(1) residual per unit (``residual_sigma``, ``residual_tau_s``), clipped
    per unit; one clipped unit-row counts once. Lag-0 correlation between two sites before
    clipping: ``sigma^2 / (sigma^2 + residual_sigma^2)``."""

    residual_sigma: float = Field(
        default=0.0, ge=0.0, description="Standard deviation of each site's residual; 0: none."
    )
    residual_tau_s: float | None = Field(
        default=None,
        gt=0.0,
        description="Correlation time of the residuals (s); null: `tau_s`.",
    )

    @property
    def varies(self) -> bool:
        return self.sigma > 0 or self.residual_sigma > 0

    @property
    def residual_tau(self) -> float | None:
        """The residuals' correlation time: their own, else the common one."""
        return self.residual_tau_s if self.residual_tau_s is not None else self.tau_s


class QstsTimeControls(_Config):
    """The external control clock of a QSTS run: ticks of ``step_s`` seconds.

    ``mode: time`` advances the engine clock by integer ticks. ``adaptive`` (event-driven) solves
    only the mandatory stops: each input row's first tick, each reported instant and the first
    tick at or after each queued control action; it reproduces the fixed ticks and is accepted
    only for RegControl (not inverse-time or reversible) and voltage or kvar CapControl devices,
    refused before the first solve for any other control. Static settling and tap jitter are
    snapshot controls and are rejected on the QSTS path.
    """

    mode: Literal["time"] = "time"
    step_s: int = Field(
        gt=0,
        description="Control tick in seconds (h); `trajectories.input_step_s` must be a "
        "multiple of it.",
    )
    adaptive: bool = Field(
        default=False,
        description="Event-driven clock: solve only each input row's first tick, each reported "
        "instant and the first tick at or after each queued control action (the fixed ticks' "
        "results with fewer solves). Only for RegControl (not inverse-time or reversible) and "
        "voltage or kvar CapControl; any other enabled control is refused.",
    )


class QstsInverter(_Config):
    """Time-dependent local behaviour of the PV inverters on a QSTS path: their trip
    delays, return to service and ramp with ``pv.trip``, and the settling of their volt-var and
    volt-watt curves (``pv.reactive``, ``pv.volt_watt``) at each tick. The thresholds and curves
    themselves are ``pv``'s. A synthetic setting patterned on IEEE 1547-2018's Category II
    defaults: no grid-code compliance is claimed.

    The state advances once per accepted control tick of ``h`` seconds, on the voltages a unit's
    protection reads (every terminal pair, phase to neutral and phase to phase, per unit of its
    nominal: the snapshot trip's); a decision taken on the solution of tick ``t`` applies from tick
    ``t + h``. A unit trips once its voltage has been above ``pv.trip.ov_pu`` for ``ov_delay_s``
    (below ``uv_pu`` for ``uv_delay_s``), each accepted tick counting ``h`` seconds and a tick
    back within the threshold resetting the count; a tripped unit injects nothing. It returns
    once every voltage it reads has stayed within ``[reconnect_v_min_pu, reconnect_v_max_pu]``
    for ``reconnect_delay_s`` without a break, then its active power is capped at
    ``min(1, s / ramp_s)`` of its rating ``s`` seconds after the return. The band lies strictly
    inside the trip thresholds (hysteresis); the curves have none.
    """

    ov_delay_s: float = Field(
        default=2.0,
        ge=0.0,
        description="Time (s) above the over-voltage threshold (`pv.trip.ov_pu`) before a unit "
        "trips; each accepted tick counts `controls.step_s`.",
    )
    uv_delay_s: float = Field(
        default=10.0,
        ge=0.0,
        description="Time (s) below the under-voltage threshold (`pv.trip.uv_pu`) before a unit "
        "trips.",
    )
    reconnect_v_min_pu: float = Field(
        default=0.917,
        gt=0.0,
        description="Lower edge (pu) of the band every voltage of a tripped unit must stay in "
        "to return; above every `pv.trip.uv_pu`.",
    )
    reconnect_v_max_pu: float = Field(
        default=1.05,
        gt=0.0,
        description="Upper edge (pu) of the return band; below every `pv.trip.ov_pu`.",
    )
    reconnect_delay_s: float = Field(
        default=300.0,
        ge=0.0,
        description="Time (s) a tripped unit's voltages must stay in the band, without a break, "
        "before it returns.",
    )
    ramp_s: float = Field(
        default=300.0,
        ge=0.0,
        description="Return ramp (s): after returning, a unit's active power is capped at "
        "`min(1, elapsed / ramp_s)` of its rating; 0: full output at once.",
    )
    tolerance: float = Field(
        default=1e-6,
        gt=0.0,
        le=1e-3,
        description="Volt-var and volt-watt have settled at a tick when no unit is further than "
        "this from its curves, as a fraction of its rating.",
    )
    max_iterations: int = Field(
        default=500,
        ge=1,
        description="Damped steps of volt-var and volt-watt at one tick before the path fails "
        "there (`not_converged`).",
    )
    relaxation: float = Field(
        default=1.0,
        gt=0.0,
        le=1.0,
        description="First and largest damping `w` of the steps `x <- (1 - w) x + w T(x)`; it "
        "halves when the residual grows or turns, and regrows by 1.25 up to this value.",
    )

    @model_validator(mode="after")
    def _band(self) -> QstsInverter:
        if not self.reconnect_v_min_pu < self.reconnect_v_max_pu:
            raise ValueError(
                f"need reconnect_v_min_pu < reconnect_v_max_pu, got {self.reconnect_v_min_pu} "
                f"and {self.reconnect_v_max_pu}"
            )
        return self


class QstsStorage(_Config):
    """The energy of the generated storage units (``storage``) on a QSTS path: each
    unit's capacity, usable range, charge and discharge ratings and efficiencies, its energy at the
    start of each path's warm-up and the baseline policy that requests its active power. The
    placement, power rating, inverter rating and reactive limit are ``storage``'s; its drawn
    ``setpoint`` is not used. A unit of rating ``P`` kW has the capacity ``energy_kwh_per_kw · P``
    kWh (3.6e6 J per kWh), the usable range ``[soc_min, soc_max]`` of it, the charge and discharge
    ratings ``charge_rating · P`` and ``discharge_rating · P`` (W at its terminals), and stores
    ``eta_charge`` of the energy it charges and delivers ``eta_discharge`` of the energy it
    discharges. Every request is clipped to what the unit can hold for the tick, and the energy
    advances once per accepted control tick.
    """

    energy_kwh_per_kw: float = Field(
        gt=0.0, description="Energy capacity (kWh) per kW of the unit's power rating."
    )
    soc_min: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Lowest usable energy, as a fraction of capacity."
    )
    soc_max: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Highest usable energy, as a fraction of capacity."
    )
    charge_rating: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Largest charging power as a fraction of the unit's power rating.",
    )
    discharge_rating: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Largest discharging power as a fraction of the unit's power rating.",
    )
    eta_charge: float = Field(
        gt=0.0,
        le=1.0,
        description="Charging efficiency: the share of the energy taken at the terminals that is "
        "stored.",
    )
    eta_discharge: float = Field(
        gt=0.0,
        le=1.0,
        description="Discharging efficiency: the share of the stored energy drawn that reaches "
        "the terminals.",
    )
    initial_soc: float | list[float] = Field(
        description="Energy of every unit at the start of each path's warm-up, as a fraction of "
        "capacity within `[soc_min, soc_max]`; a list: one value per path (`start_indices`).",
    )
    policy: Literal["idle", "scripted", "load_following"] = Field(
        default="idle",
        description="Baseline request of each unit's active power: `idle` (none), `scripted` "
        "(`schedule`) or `load_following` (its customer's demand minus its PV unit's output, "
        "as drawn: discharging to cover a net import, charging from a surplus).",
    )
    schedule: list[float] | None = Field(
        default=None,
        description="With `scripted`: the requested active power of every unit as a fraction of "
        "its power rating (positive discharging), one per input row from the first warm-up row "
        "(`warmup_steps + steps * M` values), held over the row.",
    )
    strict: bool = Field(
        default=False,
        description="With `scripted`: refuse a schedule that any unit cannot follow exactly on "
        "any path, before the first solve; false: clip it and record the limit.",
    )

    @field_validator("initial_soc")
    @classmethod
    def _non_empty(cls, value: float | list[float]) -> float | list[float]:
        if isinstance(value, list) and not value:
            raise ValueError("initial_soc must not be an empty list")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> QstsStorage:
        if self.soc_min > self.soc_max:
            raise ValueError(f"need soc_min <= soc_max, got {self.soc_min} and {self.soc_max}")
        socs = self.initial_soc if isinstance(self.initial_soc, list) else [self.initial_soc]
        outside = [s for s in socs if not self.soc_min <= s <= self.soc_max]
        if outside:
            raise ValueError(
                f"initial_soc {outside} outside [soc_min, soc_max] = "
                f"[{self.soc_min}, {self.soc_max}]"
            )
        if (self.policy == "scripted") != (self.schedule is not None):
            raise ValueError("schedule is required with policy scripted, and only with it")
        if self.schedule is not None and any(not -1.0 <= x <= 1.0 for x in self.schedule):
            raise ValueError("schedule values must lie in [-1, 1] (fractions of the rating)")
        if self.strict and self.policy != "scripted":
            raise ValueError("strict applies to policy scripted only")
        return self


class QstsScenarios(_Config):
    """Chronological trajectories of each variant (QSTS); selected by ``mode: qsts``.

    The source voltage and unbalance, the PV units' cloud cover and the wind units' capacity
    factor are slowly varying processes (:class:`Ar1Process`) advanced once per input row from
    the trajectory seed streams, not drawn per independent scenario. The path
    count ``R`` and the total observations ``R * T`` are derived from ``trajectories``;
    ``n_scenarios_per_variant`` is the derived ``R * T`` in the resolved config, for existing
    consumers; a config may give it only with that value (a stored resolved config validates
    again).
    """

    mode: Literal["qsts"] = "qsts"
    trajectories: QstsTrajectories = Field(
        description="The trajectory plan: start indices, warm-up, steps and cadences."
    )
    controls: QstsTimeControls = Field(
        default_factory=lambda: QstsTimeControls(step_s=1),
        description="The external control clock: fixed ticks, or event-driven with `adaptive`.",
    )
    source_voltage_pu: SourceVoltageProcess = Field(
        default_factory=SourceVoltageProcess,
        description="Positive-sequence magnitude of the source's ideal voltage (pu), a slowly "
        "varying process; a number: constant.",
    )
    source_unbalance: UnbalanceProcess = Field(
        default_factory=UnbalanceProcess,
        description="Ratio of the negative- to the positive-sequence magnitude of the source's "
        "ideal voltage and its angle, slowly varying; 0: balanced.",
    )
    cloudiness: SiteProcess = Field(
        default_factory=SiteProcess,
        description="Cloud cover `c` of the PV units, common to the network plus a residual per "
        "unit: output times `1 - 0.75 c^3.4` of the clear sky; 0: clear sky.",
    )
    wind_capacity_factor: SiteProcess | None = Field(
        default=None,
        description="Capacity factor of the wind units, common to the network plus a residual "
        "per unit; required with wind units.",
    )
    inverter: QstsInverter = Field(
        default_factory=QstsInverter,
        description="Trip delays, return and ramp of the PV inverters and the settling of their "
        "volt-var and volt-watt curves at each tick; used with `pv.trip`, volt-var or volt-watt.",
    )
    storage: QstsStorage | None = Field(
        default=None,
        description="Energy, initial state and baseline policy of the storage units; required "
        "with `storage`, refused without it.",
    )
    plans: QstsPlans | None = Field(
        default=None,
        description="Optional multi-period storage planning windows (`plans/*` tables); requires "
        "`opf`, `storage` and `scenarios.storage`.",
    )
    solar_day_of_year: int | None = Field(
        default=None,
        ge=1,
        le=365,
        description="Synthetic day of the year of the source's first row, for the sun position "
        "only; it advances with the profile time across midnight. Null: drawn uniformly per "
        "trajectory.",
    )

    @model_validator(mode="before")
    @classmethod
    def _derived_count(cls, data: Any) -> Any:
        """Accept ``n_scenarios_per_variant`` (the computed field a resolved config's dump
        carries, so that a stored config validates again) only as the derived ``R * T``, and drop
        it before the fields are validated."""
        if not isinstance(data, dict) or "n_scenarios_per_variant" not in data:
            return data
        data = dict(data)
        given = data.pop("n_scenarios_per_variant")
        t = data.get("trajectories")
        if isinstance(t, QstsTrajectories):
            derived: int | None = len(t.start_indices) * t.steps
        elif isinstance(t, dict) and isinstance(t.get("start_indices"), list):
            steps = t.get("steps")
            derived = len(t["start_indices"]) * steps if type(steps) is int else None
        else:
            derived = None  # the trajectories fail their own validation
        if derived is not None and not (type(given) is int and given == derived):
            raise ValueError(
                f"n_scenarios_per_variant is derived (R * T = {derived}), got {given!r}; omit it"
            )
        return data

    @model_validator(mode="after")
    def _bounds(self) -> QstsScenarios:
        t = self.trajectories
        if t.input_step_s % self.controls.step_s != 0:
            raise ValueError(
                f"non-integral cadence: input_step_s {t.input_step_s} is not a multiple of "
                f"controls.step_s {self.controls.step_s}"
            )
        n = len(t.start_indices) * t.steps
        if n > MAX_SCENARIOS_PER_VARIANT:
            raise ValueError(
                f"R*T = {n} exceeds the 31-bit scenario field (max {MAX_SCENARIOS_PER_VARIANT})"
            )
        storage = self.storage
        if storage is not None:
            n_paths = len(t.start_indices)
            if isinstance(storage.initial_soc, list) and len(storage.initial_soc) != n_paths:
                raise ValueError(
                    f"storage.initial_soc has {len(storage.initial_soc)} values for {n_paths} paths"
                )
            rows = t.warmup_steps + t.steps * (t.output_step_s // t.input_step_s)
            if storage.schedule is not None and len(storage.schedule) != rows:
                raise ValueError(
                    f"storage.schedule has {len(storage.schedule)} values for the {rows} input "
                    "rows of a path (warmup_steps + steps * M)"
                )
        if self.plans is not None:
            p = self.plans
            if p.horizon > t.steps:
                raise ValueError(f"plans.horizon {p.horizon} exceeds trajectories.steps {t.steps}")
            starts = p.window_starts(t.steps)
            if not starts:
                raise ValueError("plans produces no window on this trajectory")
            bad = [j0 for j0 in starts if j0 + p.horizon > t.steps]
            if bad:
                raise ValueError(
                    f"plans.start_steps {bad} with horizon {p.horizon} exceed "
                    f"trajectories.steps {t.steps}"
                )
            if p.terminal_soc_band is not None and storage is not None:
                lo, hi = p.terminal_soc_band
                if not (storage.soc_min <= lo <= hi <= storage.soc_max):
                    raise ValueError(
                        f"plans.terminal_soc_band {(lo, hi)} outside storage usable range "
                        f"[{storage.soc_min}, {storage.soc_max}]"
                    )
        return self

    @model_serializer(mode="wrap")
    def _omit_absent_plans(self, handler: Any) -> dict[str, Any]:
        """Drop ``"plans": None`` from the dump so existing QSTS configs keep their hash."""
        data: dict[str, Any] = handler(self)
        if data.get("plans") is None:
            data.pop("plans", None)
        return data

    @computed_field  # type: ignore[prop-decorator]
    @property
    def n_scenarios_per_variant(self) -> int:
        """``R * T``: the derived scenario count, kept for existing consumers."""
        return len(self.trajectories.start_indices) * self.trajectories.steps

    def plan(self, chunk_size: int) -> TrajectoryPlan:
        """The integer time contract of these trajectories with parts of ``chunk_size`` outputs."""
        t = self.trajectories
        return TrajectoryPlan(
            start_indices=tuple(t.start_indices),
            warmup_steps=t.warmup_steps,
            steps=t.steps,
            input_step_s=t.input_step_s,
            output_step_s=t.output_step_s,
            control_step_s=self.controls.step_s,
            chunk_size=chunk_size,
        )
