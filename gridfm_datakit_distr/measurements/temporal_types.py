"""Immutable data types and configuration for temporal, causal asynchronous measurements.

Each reading binds a physical quantity to its trajectory, physical time interval
``[interval_start_s, interval_end_s]``, observation timestamp ``obs_time_s``, and arrival
timestamp ``arrival_time_s`` (all integer seconds from trajectory start). Active energy in
``Wh``, interval-average power in ``W``, and instantaneous power in ``W`` carry distinct
``quantity_kind`` tags and units so they can never be conflated.

Engine-free and strictly typed.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gridfm_datakit_distr.measurements.config import MeasurementConfig
from gridfm_datakit_distr.measurements.types import (
    ChannelKind,
    MeasurementLayout,
    NetworkMeasurementData,
    SampleKey,
)

QuantityKind = Literal[
    "instantaneous_v",
    "instantaneous_i",
    "instantaneous_w",
    "instantaneous_var",
    "interval_avg_w",
    "interval_avg_var",
    "active_energy_wh",
    "reactive_energy_varh",
    "interval_v_rms",
    "interval_v_mean",
]

TemporalUnit = Literal["V", "A", "W", "var", "Wh", "varh"]
VoltageAggregation = Literal["instantaneous", "rms", "arithmetic_mean"]

TEMPORAL_QUANTITY_UNITS: dict[QuantityKind, TemporalUnit] = {
    "instantaneous_v": "V",
    "instantaneous_i": "A",
    "instantaneous_w": "W",
    "instantaneous_var": "var",
    "interval_avg_w": "W",
    "interval_avg_var": "var",
    "active_energy_wh": "Wh",
    "reactive_energy_varh": "varh",
    "interval_v_rms": "V",
    "interval_v_mean": "V",
}

INSTANTANEOUS_QUANTITIES: frozenset[QuantityKind] = frozenset(
    {"instantaneous_v", "instantaneous_i", "instantaneous_w", "instantaneous_var"}
)

TEMPORAL_ASSUMPTIONS: tuple[str, ...] = (
    "exact_topology",
    "exact_line_parameters",
    "exact_tap_and_capacitor_state",
    "fixed_placement_per_trajectory",
    "causal_arrival_boundary",
)


def _sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class TemporalMeasurementConfig(BaseModel):
    """Configuration for causal, asynchronous measurements over QSTS trajectories.

    Wraps :class:`MeasurementConfig` (reusing head, service, reference, and noise specs) and
    adds SCADA transport delay, smart-meter aggregation windows, voltage aggregation, and
    asynchronous arrival semantics.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    base: MeasurementConfig
    scada_delay_s: int = Field(default=0, ge=0)
    scada_jitter_s: int = Field(default=0, ge=0)
    smart_meter_window_s: int = Field(default=900, gt=0)
    smart_meter_delay_s: int = Field(default=120, ge=0)
    smart_meter_jitter_s: int = Field(default=0, ge=0)
    smart_meter_emit_energy_wh: bool = True
    smart_meter_emit_avg_w: bool = True
    voltage_aggregation: VoltageAggregation = "rms"
    allow_partial_windows: bool = False
    packet_drop_rate: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_smart_meter_outputs(self) -> Self:
        if (
            self.base.services.share > 0.0
            and (
                self.base.services.p_sigma_w is not None
                or self.base.services.q_sigma_var is not None
            )
            and not (self.smart_meter_emit_energy_wh or self.smart_meter_emit_avg_w)
        ):
            raise ValueError(
                "at least one of smart_meter_emit_energy_wh or smart_meter_emit_avg_w "
                "must be True when service power channels are enabled"
            )
        return self

    def with_updates(self, **updates: Any) -> Self:
        """Return a re-validated copy with ``updates`` applied."""
        data = self.model_dump(mode="python")
        data.update(updates)
        return type(self).model_validate(data)

    def study_digest(self) -> str:
        """Full SHA-256 digest of the resolved temporal measurement study (includes seed)."""
        return _sha256(self.model_dump(mode="json"))

    def public_study_digest(self) -> str:
        """Seedless SHA-256 digest for estimator-facing manifests and metadata."""
        payload = self.model_dump(mode="json")
        payload["base"].pop("seed", None)
        return _sha256(payload)

    def placement_digest(self) -> str:
        """Digest of the placement-determining parameters (fixed across a trajectory)."""
        return self.base.placement_digest()


@dataclass(frozen=True, slots=True)
class TemporalKey:
    """Stable identifier of one trajectory step in a temporal state-estimation study."""

    network_id: str
    variant_idx: int
    trajectory_id: int
    step_idx: int
    study_id: str
    placement_id: int
    replicate: int

    def __post_init__(self) -> None:
        if not self.network_id:
            raise ValueError("network_id must not be empty")
        if not self.study_id:
            raise ValueError("study_id must not be empty")
        for name in ("variant_idx", "trajectory_id", "step_idx", "placement_id", "replicate"):
            val = getattr(self, name)
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                raise ValueError(f"{name} must be a non-negative int, got {val!r}")

    def to_sample_key(self, s: int) -> SampleKey:
        """Map this temporal key to a snapshot :class:`SampleKey` using scenario index ``s``."""
        return SampleKey(
            network_id=self.network_id,
            variant_idx=self.variant_idx,
            s=s,
            study_id=self.study_id,
            placement_id=self.placement_id,
            replicate=self.replicate,
        )


@dataclass(frozen=True, slots=True)
class TemporalReading:
    """One scalar temporal reading bound to trajectory, physical interval, obs and arrival times."""

    network_id: str
    variant_id: str
    variant_idx: int
    trajectory_id: int
    sensor_id: str
    channel_id: str
    channel_kind: ChannelKind
    quantity_kind: QuantityKind
    unit: TemporalUnit
    interval_start_s: int
    interval_end_s: int
    covered_duration_s: int
    is_partial: bool
    obs_time_s: int
    arrival_time_s: int
    step_indices: tuple[int, ...]
    value: float
    sigma: float
    present: bool

    def __post_init__(self) -> None:
        if not self.network_id or not self.variant_id or not self.sensor_id or not self.channel_id:
            raise ValueError("network_id, variant_id, sensor_id, and channel_id must be non-empty")
        expected_unit = TEMPORAL_QUANTITY_UNITS[self.quantity_kind]
        if self.unit != expected_unit:
            raise ValueError(
                f"quantity_kind {self.quantity_kind!r} requires unit {expected_unit!r}, "
                f"got {self.unit!r}"
            )
        if self.interval_start_s < 0:
            raise ValueError(f"interval_start_s must be >= 0, got {self.interval_start_s}")
        if self.interval_end_s < self.interval_start_s:
            raise ValueError(
                f"interval_end_s ({self.interval_end_s}) < interval_start_s "
                f"({self.interval_start_s})"
            )
        if self.obs_time_s < self.interval_end_s:
            raise ValueError(
                f"obs_time_s ({self.obs_time_s}) < interval_end_s ({self.interval_end_s})"
            )
        if self.arrival_time_s < self.obs_time_s:
            raise ValueError(
                f"arrival_time_s ({self.arrival_time_s}) < obs_time_s ({self.obs_time_s})"
            )
        span = self.interval_end_s - self.interval_start_s
        if self.quantity_kind in INSTANTANEOUS_QUANTITIES:
            if span != 0 or self.covered_duration_s != 0 or self.is_partial:
                raise ValueError("instantaneous readings must have zero span and is_partial=False")
        else:
            if span <= 0:
                raise ValueError(f"interval/energy reading requires positive span, got {span}")
            if not (0 < self.covered_duration_s <= span):
                raise ValueError(
                    f"covered_duration_s ({self.covered_duration_s}) must be in (0, {span}]"
                )
            if self.covered_duration_s < span and not self.is_partial:
                raise ValueError("reading with covered_duration_s < span must set is_partial=True")
        if not self.step_indices:
            raise ValueError("step_indices must not be empty")
        if not (math.isfinite(self.value) and math.isfinite(self.sigma) and self.sigma > 0.0):
            raise ValueError(
                f"value ({self.value}) must be finite and sigma ({self.sigma}) finite and > 0"
            )
        if not self.present and self.value != 0.0:
            raise ValueError(f"absent reading must have value == 0.0, got {self.value}")


@dataclass(frozen=True, slots=True)
class TrajectoryStepInfo:
    """Metadata of one planned output step along a QSTS trajectory."""

    scenario_id: int
    s: int
    step_idx: int
    elapsed_s: int
    duration_s: int
    state_id: str | None
    pf_status: str
    transition_status: str | None
    eligible: bool
    skip_reason: str | None = None


@dataclass(frozen=True, slots=True, eq=False)
class CausalStepFrame:
    """Estimator-safe causal snapshot at one query time along a trajectory.

    Enforces causality by construction: every reading in :attr:`arrived_readings` satisfies
    ``arrival_time_s <= query_time_s`` and ``interval_end_s <= query_time_s``. Contains zero
    truth voltages, unit setpoints, clean readings, or future observations.
    """

    key: TemporalKey
    query_time_s: int
    step_duration_s: int
    network: NetworkMeasurementData
    layout: MeasurementLayout
    reference: str
    arrived_readings: tuple[TemporalReading, ...]
    assumptions: tuple[str, ...] = TEMPORAL_ASSUMPTIONS

    def __post_init__(self) -> None:
        if self.query_time_s < 0:
            raise ValueError(f"query_time_s must be >= 0, got {self.query_time_s}")
        if self.step_duration_s <= 0:
            raise ValueError(f"step_duration_s must be > 0, got {self.step_duration_s}")
        for r in self.arrived_readings:
            if r.arrival_time_s > self.query_time_s:
                raise ValueError(
                    f"causality violation: reading {r.channel_id!r} arrives at "
                    f"{r.arrival_time_s} s > query_time_s {self.query_time_s} s"
                )
            if r.interval_end_s > self.query_time_s:
                raise ValueError(
                    f"causality violation: reading {r.channel_id!r} ends at "
                    f"{r.interval_end_s} s > query_time_s {self.query_time_s} s"
                )
