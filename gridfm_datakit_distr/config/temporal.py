"""The QSTS (quasi-static time-series) branch of the generation config (B13 A01).

``scenarios.mode: qsts`` replaces the independent snapshot scenarios with ``R`` chronological
trajectories over the source load profiles. Each trajectory ``r`` starts at source row
``a[r]`` (``start_indices``), consumes ``W`` warm-up rows (``warmup_steps``) and reports
``T`` outputs (``steps``), one input row per output in Q1 (``output_step_s == input_step_s``).
The control clock ticks every ``controls.step_s`` seconds (``mode: time``); ``adaptive`` is
refused in Q1. The path count ``R = len(start_indices)`` and the total observations ``R * T``
are derived; ``n_scenarios_per_variant`` is a computed field of the resolved config so
existing consumers (manifest, card, Croissant, merge) keep working.

Rejected in Q1 (validated here and in ``schema.py``'s cross-field rules): a user-set
``n_scenarios_per_variant``, empty or negative ``start_indices``, negative ``warmup_steps``,
``steps < 1``, a non-integral cadence (``input_step_s % step_s != 0``), ``output_step_s !=
input_step_s``, ``R * T > 2**31``, tap jitter, static settling, ``same_timestamp: false``,
``pv.trip``, ``pv.reactive.mode: volt_var``, ``pv.volt_watt`` and an adaptive clock.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field, computed_field, field_validator, model_validator

from gridfm_datakit_distr.config._base import (
    MAX_SCENARIOS_PER_VARIANT,
    FractionSpec,
    PositiveSpec,
    _Config,
)
from gridfm_datakit_distr.config.value_spec import Fixed
from gridfm_datakit_distr.model.trajectory import TrajectoryPlan

__all__ = ["QstsScenarios", "QstsTimeControls", "QstsTrajectories"]


class QstsTrajectories(_Config):
    """The trajectory plan of a QSTS run: ``R`` equal-length paths over one source profile.

    ``start_indices[r]`` is the first warm-up source row (zero-based) of path ``r``; each path
    then consumes ``warmup_steps`` warm-up rows and reports ``steps`` outputs, one input row
    per output in Q1. All durations are integer seconds; ``input_step_s`` must be a multiple of
    the control tick (``scenarios.controls.step_s``) and ``output_step_s`` must equal
    ``input_step_s`` in Q1 (output thinning is a later stage).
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
        description="Duration of one output step in seconds; equal to `input_step_s` in Q1.",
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
        if self.output_step_s != self.input_step_s:
            raise ValueError(
                "Q1 uses one input row per output: output_step_s must equal input_step_s "
                f"(got {self.output_step_s} != {self.input_step_s})"
            )
        return self


class QstsTimeControls(_Config):
    """The external control clock of a QSTS run: fixed ticks of ``step_s`` seconds.

    ``mode: time`` advances the engine clock by integer ticks; ``adaptive`` (event-driven
    wake-up) is refused in Q1. Static settling and tap jitter are snapshot controls and are
    rejected on the QSTS path.
    """

    mode: Literal["time"] = "time"
    step_s: int = Field(
        gt=0,
        description="Control tick in seconds (h); `trajectories.input_step_s` must be a "
        "multiple of it.",
    )
    adaptive: Literal[False] = Field(
        default=False,
        description="Event-driven clock; refused in Q1 (fixed ticks only).",
    )


class QstsScenarios(_Config):
    """Chronological trajectories of each variant (QSTS); selected by ``mode: qsts``.

    The source voltage and unbalance are drawn per input interval from the trajectory seed
    streams (B13 A03), not per independent scenario. The path count ``R`` and the total
    observations ``R * T`` are derived from ``trajectories``; ``n_scenarios_per_variant`` is
    the derived ``R * T`` in the resolved config, for existing consumers.
    """

    mode: Literal["qsts"] = "qsts"
    trajectories: QstsTrajectories = Field(
        description="The trajectory plan: start indices, warm-up, steps and cadences."
    )
    controls: QstsTimeControls = Field(
        default_factory=lambda: QstsTimeControls(step_s=1),
        description="The external control clock (fixed ticks in Q1).",
    )
    source_voltage_pu: PositiveSpec = Field(
        default=Fixed(1.0),
        description="Positive-sequence magnitude of the source's ideal voltage, drawn per "
        "input interval.",
    )
    source_unbalance: FractionSpec = Field(
        default=Fixed(0.0),
        description="Ratio of the negative- to the positive-sequence magnitude of the source's "
        "ideal voltage, drawn per input interval with a uniform angle.",
    )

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
        return self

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
