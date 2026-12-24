"""Correlated temporal drivers of a QSTS trajectory (B13 D02).

A trajectory's inputs change together: one meter row for every customer, one sky over the
feeder, one wind regime, one upstream grid. :class:`PathDrivers` advances every driver of one
trajectory once per consumed source row ``i``, warm-up included, in consumption order; each
row's innovations come from :func:`~gridfm_datakit_distr.model.seeds.trajectory_input_rng`
keyed by ``(seed, network, variant, r, i, stream)`` and each path-level draw from
:func:`~gridfm_datakit_distr.model.seeds.trajectory_path_rng`, so thinning the reports,
``chunk_size``, the worker count or solver retries never shift a value.

- **Meter demand** (W, var): the provider's row ``i`` for every customer at once (coincident).
  No correlation model: the measured series; never resampled (its interval must equal
  ``input_step_s``) nor wrapped; a missing reading is not filled (the live step fails there).
- **Source voltage** (pu, ``source_voltage_pu``) and **unbalance** (``source_unbalance``: the
  negative- over positive-sequence ratio and its angle): AR(1) processes
  (:class:`~gridfm_datakit_distr.config.temporal.Ar1Process`), streams ``source_voltage``,
  ``source_unbalance`` and ``source_unbalance_drift`` per row, the angle's start from the path
  stream ``source_unbalance_angle``. The negative sequence enters as in snapshot scenarios
  (``solve/frames.py``): the phase order and the source's sequence conventions are unchanged.
- **Irradiance**: the clear sky (:func:`~gridfm_datakit_distr.scenarios.der.clear_sky`) at the
  variant's latitude, the profile time of day (the source's first row is solar midnight) and a
  **synthetic** day of the year (``solar_day_of_year``, else drawn per path from ``pv_day``),
  advanced when the profile time crosses midnight; never a meter timestamp. Times a cloud
  factor of a cover common to the network plus a residual per unit
  (:class:`~gridfm_datakit_distr.config.temporal.SiteProcess`, streams ``cloudiness``,
  ``cloudiness_residual``). Below the horizon the output is exactly 0.
- **Wind**: a capacity factor common to the network plus a residual per unit (streams
  ``wind_capacity_factor``, ``wind_capacity_factor_residual``).

Each unit's availability and, with ``pv.reactive.mode: uniform``, its reactive draw are path
draws (``pv_availability``, ``wind_availability``, ``pv_q``): fixed for the trajectory.

A synthetic process is sampled exactly on the input grid (``rho = exp(-d / tau)``, innovation
scale ``sigma sqrt(1 - rho^2)``, no interpolation); it starts stationary at the path's first
warm-up row; its emitted values are clipped to its bounds and the clipped values counted
(:attr:`PathDrivers.clipped`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.config.schema import UniformReactive
from gridfm_datakit_distr.config.temporal import QstsScenarios, SiteProcess
from gridfm_datakit_distr.model.seeds import trajectory_input_rng, trajectory_path_rng
from gridfm_datakit_distr.scenarios.der import (
    DAY_S,
    PVDraw,
    PVOutputs,
    WindDraw,
    WindOutputs,
    clear_sky,
    cloud_factor,
    unit_factors,
)

__all__ = ["CLIP_COUNTERS", "Ar1", "DriverRow", "PathDrivers", "ar1_coefficients", "solar_day"]

CLIP_COUNTERS = ("source_v_pu", "source_u2", "cloudiness", "wind_capacity_factor")
"""The drivers whose clipped values a trajectory counts (``trajectories/paths.n_clipped_*``)."""


def ar1_coefficients(d_s: float, tau_s: float | None) -> tuple[float, float]:
    """``(rho, sqrt(1 - rho^2))`` of an AR(1) process sampled every ``d_s`` seconds with
    correlation time ``tau_s``: ``rho = exp(-d_s / tau_s)``; None: white noise (``rho = 0``)."""
    rho = math.exp(-d_s / tau_s) if tau_s is not None else 0.0
    return rho, math.sqrt(1.0 - rho * rho)


class Ar1:
    """The latent value of one Gaussian AR(1) process (one or ``n`` sites) along a trajectory."""

    def __init__(self, mean: float, sigma: float, tau_s: float | None, d_s: float) -> None:
        self.mean, self.sigma = mean, sigma
        self.rho, self._scale = ar1_coefficients(d_s, tau_s)
        self.x: NDArray[np.float64] | None = None

    def step(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        """Advance one input row with standard normal innovations ``z``: the stationary draw
        ``mean + sigma z`` at the first row, then
        ``mean + rho (x - mean) + sigma sqrt(1 - rho^2) z``."""
        if self.x is None:
            self.x = self.mean + self.sigma * z
        else:
            self.x = self.mean + self.rho * (self.x - self.mean) + self.sigma * self._scale * z
        return self.x


def solar_day(first_day: int, time_s: int) -> int:
    """The synthetic day of the year (1-365) at profile time ``time_s`` (s since the source's
    first row, solar midnight of ``first_day``)."""
    return (first_day - 1 + time_s // DAY_S) % 365 + 1


@dataclass(frozen=True, slots=True, eq=False)
class DriverRow:
    """The driven inputs of one source row (the meter demand is the provider's)."""

    v_src: float
    """Source voltage magnitude (pu)."""
    u2: float
    """Negative-sequence ratio of the source (0: balanced)."""
    u2_angle: float | None
    """Its angle (rad, in [0, 2 pi)); None for a balanced source."""
    pv: PVDraw | None
    """PV set-points; None without PV units."""
    wind: WindDraw | None
    """Wind set-points; None without wind units."""
    cloudiness: NDArray[np.float64] | None = None
    """The PV units' cloud cover behind ``pv`` (clipped); None without PV units."""
    wind_capacity_factor: NDArray[np.float64] | None = None
    """The wind units' capacity factor behind ``wind`` (clipped); None without wind units."""


class PathDrivers:
    """Every driver of trajectory ``r`` of one variant, advanced row by row (module docstring).

    ``pv`` and ``wind``: the variant's units (None without them); ``d_s``: the input step.
    """

    def __init__(
        self,
        scenarios: QstsScenarios,
        *,
        seed: int,
        net: int,
        k: int,
        r: int,
        d_s: int,
        pv: PVOutputs | None = None,
        wind: WindOutputs | None = None,
    ) -> None:
        self._key = (seed, net, k, r)
        self._s = scenarios
        self._v = Ar1(scenarios.source_voltage_pu.mean, scenarios.source_voltage_pu.sigma,
                      scenarios.source_voltage_pu.tau_s, d_s)  # fmt: skip
        unbalance = scenarios.source_unbalance
        self._u2 = Ar1(unbalance.mean, unbalance.sigma, unbalance.tau_s, d_s)
        self._drift = Ar1(0.0, unbalance.angle_sigma_rad, unbalance.tau_s, d_s)
        self._angle0 = 0.0
        if unbalance.enabled:
            self._angle0 = float(self._path("source_unbalance_angle").uniform(0.0, 2 * np.pi))
        self.pv, self.wind = pv, wind
        self.solar_day: int | None = None
        """The synthetic day of the year of the source's first row; None without PV units."""
        self._pv_avail: float | NDArray[np.float64] = 1.0
        self._pv_u: NDArray[np.float64] | None = None
        if pv is not None:
            if pv.latitude_deg is None:
                raise ValueError("PV units without a latitude cannot be driven")
            n = len(pv.units)
            self._pv_avail = unit_factors(pv.spec.availability, n, self._path("pv_availability"))
            if isinstance(pv.spec.reactive, UniformReactive):
                self._pv_u = self._path("pv_q").uniform(-1.0, 1.0, n)
            day = scenarios.solar_day_of_year
            self.solar_day = day if day is not None else int(self._path("pv_day").integers(1, 366))
            self._cloud = _SiteDriver(scenarios.cloudiness, n, d_s)
        self._wind_avail: float | NDArray[np.float64] = 1.0
        if wind is not None:
            cf = scenarios.wind_capacity_factor
            if cf is None:
                raise ValueError("wind units need scenarios.wind_capacity_factor")
            n = len(wind.units)
            self._wind_avail = unit_factors(
                wind.spec.availability, n, self._path("wind_availability")
            )
            self._wind_cf = _SiteDriver(cf, n, d_s)
        self.clipped: dict[str, int | None] = {
            "source_v_pu": 0,
            "source_u2": 0 if unbalance.enabled else None,
            "cloudiness": 0 if pv is not None else None,
            "wind_capacity_factor": 0 if wind is not None else None,
        }
        """Clipped values per driver over the rows consumed so far (a site process counts each
        clipped unit-row); None for a driver the trajectory does not use."""
        self._last: int | None = None

    def _path(self, stream: str) -> np.random.Generator:
        return trajectory_path_rng(*self._key, stream)

    def _z(self, i: int, stream: str, n: int, sigma: float) -> NDArray[np.float64]:
        """``n`` innovations of row ``i`` on ``stream``; zeros (nothing drawn) at ``sigma = 0``."""
        if sigma == 0:
            return np.zeros(n)
        return trajectory_input_rng(*self._key, i, stream).standard_normal(n)

    def _clip(self, name: str, x: NDArray[np.float64], lower: float | None,
              upper: float | None) -> NDArray[np.float64]:  # fmt: skip
        out = np.clip(x, -np.inf if lower is None else lower, np.inf if upper is None else upper)
        count = self.clipped[name]
        assert count is not None
        self.clipped[name] = count + int(np.count_nonzero(out != x))
        return out

    def row(self, i: int, time_s: int) -> DriverRow:
        """The driven inputs of source row ``i`` at profile time ``time_s`` (s since the
        source's first row); rows must come one after the other."""
        if self._last is not None and i != self._last + 1:
            raise ValueError(f"drivers advance row by row: row {i} after row {self._last}")
        self._last = i
        s = self._s
        v = self._v.step(self._z(i, "source_voltage", 1, self._v.sigma))
        v_src = float(self._clip("source_v_pu", v, s.source_voltage_pu.lower,
                                 s.source_voltage_pu.upper)[0])  # fmt: skip
        u2, angle = 0.0, None
        if s.source_unbalance.enabled:
            x = self._u2.step(self._z(i, "source_unbalance", 1, self._u2.sigma))
            u2 = float(self._clip("source_u2", x, s.source_unbalance.lower,
                                  s.source_unbalance.upper)[0])  # fmt: skip
            drift = self._drift.step(self._z(i, "source_unbalance_drift", 1, self._drift.sigma))
            angle = float((self._angle0 + drift[0]) % (2 * np.pi))
        pv = wind = c = cf = None
        if self.pv is not None:
            assert self.solar_day is not None
            assert self.pv.latitude_deg is not None
            hour = (time_s % DAY_S) / 3600.0
            sky = float(clear_sky(hour, solar_day(self.solar_day, time_s), self.pv.latitude_deg))
            c = self._clip("cloudiness", self._cloud.step(self, i, "cloudiness"),
                           s.cloudiness.lower, s.cloudiness.upper)  # fmt: skip
            pv = self.pv.setpoints(sky * cloud_factor(c), self._pv_avail, self._pv_u)
        if self.wind is not None:
            spec = s.wind_capacity_factor
            assert spec is not None
            cf = self._clip("wind_capacity_factor",
                            self._wind_cf.step(self, i, "wind_capacity_factor"), spec.lower,
                            spec.upper)  # fmt: skip
            wind = self.wind.setpoints(cf, self._wind_avail)
        return DriverRow(v_src, u2, angle, pv, wind, c, cf)


class _SiteDriver:
    """A value common to ``n`` sites plus a residual per site (:class:`SiteProcess`)."""

    def __init__(self, spec: SiteProcess, n: int, d_s: int) -> None:
        self.n = n
        self.common = Ar1(spec.mean, spec.sigma, spec.tau_s, d_s)
        self.residual = Ar1(0.0, spec.residual_sigma, spec.residual_tau, d_s)

    def step(self, drivers: PathDrivers, i: int, stream: str) -> NDArray[np.float64]:
        """The sites' latent values at row ``i`` (before clipping)."""
        common = self.common.step(drivers._z(i, stream, 1, self.common.sigma))
        residual = self.residual.step(drivers._z(i, f"{stream}_residual", self.n,
                                                 self.residual.sigma))  # fmt: skip
        return common[0] + residual
