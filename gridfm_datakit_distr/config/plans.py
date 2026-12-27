"""Configuration of multi-period planned windows (``scenarios.plans``) for QSTS runs.

When ``scenarios.plans`` is set alongside ``opf`` and ``storage`` / ``scenarios.storage``,
``generate`` solves a coupled multi-period AC OPF over each configured window of consecutive
outputs on every trajectory, verifies every period in OpenDSS and the joint energy/rating/tariff
rules outside the solver, optionally replays each solved plan live on the trajectory, and writes
the ``plans/*`` tables atomically with the trajectory.

Pure Pydantic validation (zero engine, OPF, or I/O imports).
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, model_validator

from gridfm_datakit_distr.config._base import _Config

__all__ = ["QstsPlans", "QstsTariff"]

RUN_ID_PATTERN = r"^[A-Za-z0-9_]+$"
"""Allowed characters in ``scenarios.plans.run_id`` (used in ``plans/*`` part filenames)."""


def _as_series(value: float | list[float], horizon: int, name: str) -> list[float]:
    if isinstance(value, list):
        if len(value) != horizon:
            raise ValueError(f"{name} has {len(value)} entries, expected horizon {horizon}")
        seq = [float(x) for x in value]
    else:
        seq = [float(value)] * horizon
    if any(not math.isfinite(x) for x in seq):
        raise ValueError(f"{name} must be finite")
    return seq


class QstsTariff(_Config):
    """EUR/MWh tariff of a planned window: import, export and AC storage throughput. Each price
    is either one constant or a list of ``horizon`` values."""

    buy_eur_per_mwh: float | list[float] = Field(
        description="Net import price at the source (EUR/MWh); scalar or list of length `horizon`."
    )
    sell_eur_per_mwh: float | list[float] = Field(
        default=0.0,
        description="Net export price at the source (`>= 0`, EUR/MWh): below `buy_eur_per_mwh` "
        "in every period or equal to it in every period, never a mix; scalar or list of length "
        "`horizon`.",
    )
    use_eur_per_mwh: float | list[float] = Field(
        default=0.0,
        description="Storage AC throughput price (`>= 0`, EUR/MWh); scalar or list of length "
        "`horizon`.",
    )


class QstsPlans(_Config):
    """Multi-period storage planning windows on every QSTS trajectory (``plans/*`` tables)."""

    run_id: str = Field(
        default="plan",
        pattern=RUN_ID_PATTERN,
        description="Identifier of this planning run in `plans/*` (`[A-Za-z0-9_]+`).",
    )
    horizon: int = Field(
        ge=2,
        description="Consecutive trajectory outputs per planned window (H >= 2).",
    )
    stride: int | None = Field(
        default=None,
        ge=1,
        description="Step between consecutive window starts (`0, stride, 2*stride, ...` while "
        "`j0 + horizon <= steps`); null: non-overlapping (`stride = horizon`). Mutually "
        "exclusive with `start_steps`.",
    )
    start_steps: list[int] | None = Field(
        default=None,
        description="Explicit zero-based output step `j0` where each window starts; mutually "
        "exclusive with `stride`.",
    )
    storage_mode: Literal["relaxed", "prescribed"] = Field(
        default="relaxed",
        description="`relaxed`: continuous charge and discharge variables (simultaneous use is "
        "flagged as unverified); `prescribed`: fixed per-period direction from `charging`.",
    )
    charging: list[bool] | None = Field(
        default=None,
        description="With `storage_mode: prescribed`: length-`horizon` flags (`true` admits "
        "charging, `false` admits discharging; zero power admitted in both), applied to every "
        "storage unit.",
    )
    terminal_rule: Literal["cyclic", "cyclic_min", "free", "band", "value"] = Field(
        default="cyclic",
        description="Terminal energy rule at boundary `H`: `cyclic` (`E[H] = E[0]`), "
        "`cyclic_min` (`E[H] >= E[0]`), `free` (within usable limits), `band` "
        "(`terminal_soc_band`) or `value` (`terminal_value_eur_per_mwh`).",
    )
    terminal_soc_band: tuple[float, float] | None = Field(
        default=None,
        description="With `terminal_rule: band`: `(soc_lo, soc_hi)` fraction of capacity at "
        "boundary `H`, within `[storage.soc_min, storage.soc_max]`.",
    )
    terminal_value_eur_per_mwh: float | None = Field(
        default=None,
        description="With `terminal_rule: value`: value of remaining stored energy at boundary "
        "`H` (EUR/MWh, subtracted from the objective).",
    )
    tariff: QstsTariff = Field(description="EUR/MWh tariff for the coupled objective.")
    replay: bool = Field(
        default=True,
        description="Replay each solved window live on the trajectory with free controls and "
        "record `plans/executions` (windows with `start_step > 0` require "
        "`scenarios.storage.policy: idle`).",
    )

    @model_validator(mode="after")
    def _consistent(self) -> QstsPlans:
        if self.stride is not None and self.start_steps is not None:
            raise ValueError("give stride or start_steps, not both")
        if self.start_steps is not None:
            if not self.start_steps:
                raise ValueError("start_steps must not be empty")
            if any(j < 0 for j in self.start_steps):
                raise ValueError(f"start_steps must be non-negative, got {self.start_steps}")
            if len(set(self.start_steps)) != len(self.start_steps):
                raise ValueError(f"start_steps must not repeat values: {self.start_steps}")
        if (self.storage_mode == "prescribed") != (self.charging is not None):
            raise ValueError("charging is required with storage_mode prescribed, and only with it")
        if self.charging is not None and len(self.charging) != self.horizon:
            raise ValueError(
                f"charging has {len(self.charging)} entries, expected horizon {self.horizon}"
            )
        if (self.terminal_rule == "band") != (self.terminal_soc_band is not None):
            raise ValueError(
                "terminal_soc_band is required with terminal_rule band, and only with it"
            )
        if self.terminal_soc_band is not None:
            lo, hi = self.terminal_soc_band
            if not (0.0 <= lo <= hi <= 1.0):
                raise ValueError(
                    f"terminal_soc_band must satisfy 0 <= lo <= hi <= 1, got {(lo, hi)}"
                )
        if (self.terminal_rule == "value") != (self.terminal_value_eur_per_mwh is not None):
            raise ValueError(
                "terminal_value_eur_per_mwh is required with terminal_rule value, and only with it"
            )
        if self.terminal_value_eur_per_mwh is not None and not math.isfinite(
            self.terminal_value_eur_per_mwh
        ):
            raise ValueError("terminal_value_eur_per_mwh must be finite")
        buy = _as_series(self.tariff.buy_eur_per_mwh, self.horizon, "tariff.buy_eur_per_mwh")
        sell = _as_series(self.tariff.sell_eur_per_mwh, self.horizon, "tariff.sell_eur_per_mwh")
        use = _as_series(self.tariff.use_eur_per_mwh, self.horizon, "tariff.use_eur_per_mwh")
        if any(s > b for b, s in zip(buy, sell, strict=True)):
            raise ValueError("tariff.sell_eur_per_mwh must not exceed buy_eur_per_mwh")
        if any(s < 0.0 for s in sell):
            raise ValueError("tariff.sell_eur_per_mwh must be non-negative")
        # the import/export split is the coupled horizon's structure (opf.temporal's Tariff)
        below = [s < b for b, s in zip(buy, sell, strict=True)]
        if any(below) and not all(below):
            raise ValueError(
                "tariff.sell_eur_per_mwh must be below buy_eur_per_mwh in every period or equal "
                "to it in every period, not a mix of both"
            )
        if any(u < 0.0 for u in use):
            raise ValueError("tariff.use_eur_per_mwh must be non-negative")
        return self

    def window_starts(self, steps: int) -> tuple[int, ...]:
        """The zero-based start output step ``j0`` of each window on a trajectory of ``steps``
        outputs."""
        if self.start_steps is not None:
            return tuple(self.start_steps)
        step = self.horizon if self.stride is None else self.stride
        return tuple(range(0, steps - self.horizon + 1, step))
