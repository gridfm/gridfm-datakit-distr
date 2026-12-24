"""Correlated temporal drivers of QSTS trajectories, without an engine (B13 D02).

Every synthetic driver is a stationary Gaussian AR(1) sampled on the input grid with
``rho = exp(-d / tau)`` and innovation scale ``sigma sqrt(1 - rho^2)``, clipped after the fact.
The statistics below are checked against that reference on long paths: stationary standard
deviation, lag-1 correlation, the spread of one-row ramps ``sigma sqrt(2 (1 - rho))``, the
cross-site correlation ``sigma_c^2 / (sigma_c^2 + sigma_r^2)`` and the clipped share
``2 (1 - Phi(b / sigma))`` of a process clipped at ``mean +- b``. Tolerances are a few standard
errors of the estimators for an AR(1) of that ``rho`` (the samples are correlated).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from gridfm_datakit_distr.config.schema import PV, Wind
from gridfm_datakit_distr.config.temporal import QstsScenarios
from gridfm_datakit_distr.scenarios.der import (
    DAY_S,
    PVOutputs,
    PVUnit,
    WindOutputs,
    WindUnit,
    clear_sky,
)
from gridfm_datakit_distr.scenarios.drivers import PathDrivers, ar1_coefficients, solar_day

D = 60
"""Input step (s)."""
N = 20_000
"""Rows of a long path."""


def scenarios(**extra: Any) -> QstsScenarios:
    data: dict[str, Any] = {
        "mode": "qsts",
        "trajectories": {"start_indices": [0], "steps": 1, "input_step_s": D,
                         "output_step_s": D},
        "controls": {"step_s": D},
    }  # fmt: skip
    data.update(extra)
    return QstsScenarios.model_validate(data)


def pv_outputs(n: int = 3, latitude: float = 40.0) -> PVOutputs:
    units = [
        PVUnit(generator=f"Generator.pv_{k}", load=f"Load.{k}", kwp=5.0, s_rated_va=5500.0,
               power_factor=1.0, reactive_fraction=0.44, reactive_threshold=0.05)
        for k in range(n)
    ]  # fmt: skip
    return PVOutputs(units, PV(), latitude)


def wind_outputs(n: int = 2) -> WindOutputs:
    units = [
        WindUnit(generator=f"Generator.wind_{k}", load=f"Load.{k}", kw=10.0, s_rated_va=11e3,
                 power_factor=1.0, reactive_fraction=0.44, reactive_threshold=0.05)
        for k in range(n)
    ]  # fmt: skip
    return WindOutputs(units, Wind())


def drivers(s: QstsScenarios, r: int = 0, **units: Any) -> PathDrivers:
    return PathDrivers(s, seed=7, net=123, k=0, r=r, d_s=D, **units)


def run(d: PathDrivers, first: int, n: int, t0: int | None = None) -> list[Any]:
    """Rows ``first .. first + n - 1`` at profile times ``(i + 1) d`` (or from ``t0``)."""
    rows = []
    for i in range(first, first + n):
        time_s = (i + 1) * D if t0 is None else t0 + (i - first) * D
        rows.append(d.row(i, time_s))
    return rows


def lag1(x: np.ndarray) -> float:
    x = x - x.mean()
    return float((x[1:] * x[:-1]).mean() / (x * x).mean())


# ----------------------------------------------------------------------------- the process


def test_ar1_coefficients_are_exact() -> None:
    rho, scale = ar1_coefficients(60, 600)
    assert rho == math.exp(-0.1)
    assert scale == pytest.approx(math.sqrt(1 - math.exp(-0.2)), rel=1e-15)
    assert ar1_coefficients(60, None) == (0.0, 1.0)  # white noise


def test_zero_variance_is_constant_and_draws_nothing() -> None:
    """Constants are the defaults: the source at 1 pu, balanced, clear sky, nothing clipped."""
    d = drivers(scenarios(source_voltage_pu=1.02), pv=pv_outputs())
    rows = run(d, 0, 50)
    assert {x.v_src for x in rows} == {1.02}
    assert {(x.u2, x.u2_angle) for x in rows} == {(0.0, None)}
    for x in rows:  # clear sky: output = clear-sky output of the profile time, every unit
        assert len(set(x.pv.p_avail_w.tolist())) == 1
    assert d.clipped == {"source_v_pu": 0, "source_u2": None, "cloudiness": 0,
                         "wind_capacity_factor": None}  # fmt: skip


@pytest.mark.parametrize("tau_s", [120.0, 600.0, 3600.0])
def test_source_voltage_matches_the_ar1_reference(tau_s: float) -> None:
    sigma = 0.01
    s = scenarios(source_voltage_pu={"mean": 1.0, "sigma": sigma, "tau_s": tau_s,
                                     "lower": 0.5, "upper": 1.5})  # fmt: skip
    d = drivers(s)
    v = np.array([x.v_src for x in run(d, 0, N)])
    rho = math.exp(-D / tau_s)
    n_eff = N * (1 - rho) / (1 + rho)  # effective sample size of the mean and variance
    assert d.clipped["source_v_pu"] == 0
    assert abs(v.mean() - 1.0) < 5 * sigma / math.sqrt(n_eff)
    assert abs(v.std() / sigma - 1) < 5 / math.sqrt(2 * n_eff)
    assert abs(lag1(v) - rho) < 5 * math.sqrt((1 - rho**2) / N) + 5 / n_eff
    ramps = np.diff(v)
    assert abs(ramps.std() / (sigma * math.sqrt(2 * (1 - rho))) - 1) < 0.05


def test_clipping_is_counted_against_the_reference() -> None:
    """Clipped at the mean +- 1 sigma: about 31.7 % of the rows, each counted; the latent value
    is not clipped, so the lag-1 correlation of the clipped series stays close to rho."""
    sigma, tau_s = 0.02, 120.0
    s = scenarios(source_voltage_pu={"mean": 1.0, "sigma": sigma, "tau_s": tau_s,
                                     "lower": 0.98, "upper": 1.02})  # fmt: skip
    d = drivers(s)
    v = np.array([x.v_src for x in run(d, 0, N)])
    expected = 2 * (1 - 0.5 * (1 + math.erf(1 / math.sqrt(2))))
    clipped = d.clipped["source_v_pu"]
    assert clipped == int(np.count_nonzero((v == 0.98) | (v == 1.02)))
    assert abs(clipped / N - expected) < 0.02
    assert v.min() == 0.98
    assert v.max() == 1.02


def test_unbalance_and_its_angle() -> None:
    s = scenarios(source_unbalance={"mean": 0.01, "sigma": 0.005, "tau_s": 600.0,
                                    "angle_sigma_rad": 0.2, "upper": 0.03})  # fmt: skip
    d = drivers(s)
    rows = run(d, 0, 5000)
    u2 = np.array([x.u2 for x in rows])
    angle = np.array([x.u2_angle for x in rows])
    assert u2.min() >= 0.0
    assert u2.max() <= 0.03
    assert d.clipped["source_u2"] == int(np.count_nonzero((u2 == 0.0) | (u2 == 0.03)))
    assert ((angle >= 0) & (angle < 2 * np.pi)).all()
    steps = np.angle(np.exp(1j * np.diff(angle)))  # wrapped one-row drifts
    rho = math.exp(-D / 600.0)
    assert abs(steps.std() / (0.2 * math.sqrt(2 * (1 - rho))) - 1) < 0.1
    fixed = drivers(scenarios(source_unbalance={"mean": 0.01}))
    assert len({x.u2_angle for x in run(fixed, 0, 20)}) == 1  # one angle per path


# ------------------------------------------------------------------------------- irradiance


def cloudy(sigma: float, residual: float, **extra: Any) -> QstsScenarios:
    cloud = {"mean": 0.5, "sigma": sigma, "tau_s": 1800.0, "residual_sigma": residual,
             "residual_tau_s": 600.0, **extra}  # fmt: skip
    return scenarios(cloudiness=cloud, solar_day_of_year=172)


def test_night_pv_is_exactly_zero_under_any_sky() -> None:
    pv = pv_outputs()
    d = drivers(cloudy(0.1, 0.05), pv=pv)
    rows = run(d, 0, 24 * 60, t0=60)  # one day from 00:01
    night = [x for t, x in enumerate(rows) if not 6 * 60 <= t < 18 * 60]
    noon = rows[12 * 60]
    for x in night[:60] + night[-60:]:
        assert (x.pv.p_avail_w == 0).all()
        assert (x.pv.p_w == 0).all()
        assert (x.pv.q_var == 0).all()
    assert (noon.pv.p_avail_w > 0).all()


def test_the_solar_day_advances_at_midnight_only() -> None:
    assert solar_day(172, 0) == 172
    assert solar_day(172, DAY_S - 1) == 172
    assert solar_day(172, DAY_S) == 173
    assert solar_day(365, DAY_S) == 1
    pv = pv_outputs()
    d = drivers(scenarios(solar_day_of_year=1), pv=pv)
    noon = [x.pv.p_avail_w[0] for x in run(d, 0, 2 * 24 * 60, t0=60)][12 * 60 - 1 :: 24 * 60]
    expected = [1e3 * 5.0 * float(clear_sky(12.0, day, 40.0)) for day in (1, 2)]
    np.testing.assert_allclose(noon, expected, rtol=1e-12)
    assert noon[0] != noon[1]  # the sun is higher on the second day of January


def test_a_drawn_solar_day_is_one_per_path_and_ignores_the_calendar_origin() -> None:
    days = {drivers(scenarios(), r=r, pv=pv_outputs()).solar_day for r in range(20)}
    assert len(days) > 1
    assert all(1 <= day <= 365 for day in days)
    trajectories = {"start_indices": [0], "steps": 1, "input_step_s": D, "output_step_s": D,
                    "calendar_origin": "2019-01-01"}  # fmt: skip
    dated = drivers(scenarios(trajectories=trajectories), pv=pv_outputs())
    assert dated.solar_day == drivers(scenarios(), pv=pv_outputs()).solar_day


def test_cloud_ramps_are_simultaneous_without_residuals() -> None:
    """A common cover alone: every unit has the same output per kWp at every row, so their
    ramps coincide; residuals make them differ."""
    pv = pv_outputs(4)
    rows = run(drivers(cloudy(0.15, 0.0), pv=pv), 0, 600, t0=10 * 3600)
    for x in rows:
        assert len(set(x.pv.p_avail_w.tolist())) == 1
    ramps = np.diff([x.pv.p_avail_w for x in rows], axis=0)
    assert (ramps[:, 1:] == ramps[:, :1]).all()
    assert np.abs(ramps).max() > 0
    rows = run(drivers(cloudy(0.15, 0.05), pv=pv), 0, 50, t0=10 * 3600)
    assert any(len(set(x.pv.p_avail_w.tolist())) == 4 for x in rows)


def test_cross_site_correlation_matches_the_reference() -> None:
    """Cover common sigma_c = 0.05 (tau 300 s) plus residuals sigma_r = 0.05 (tau 120 s) around
    0.5, never clipped: lag-0 correlation between sites sigma_c^2 / (sigma_c^2 + sigma_r^2) =
    0.5; lag-1 autocorrelation the variance-weighted mean of the two rhos."""
    pv = pv_outputs(2)
    s = scenarios(cloudiness={"mean": 0.5, "sigma": 0.05, "tau_s": 300.0, "residual_sigma": 0.05,
                              "residual_tau_s": 120.0}, solar_day_of_year=172)  # fmt: skip
    d = drivers(s, pv=pv)
    c = np.array([x.cloudiness for x in run(d, 0, N)])
    assert d.clipped["cloudiness"] == 0
    rho_c, rho_r = math.exp(-D / 300), math.exp(-D / 120)
    n_eff = N * (1 - rho_c * rho_r) / (1 + rho_c * rho_r)
    assert abs(np.corrcoef(c[:, 0], c[:, 1])[0, 1] - 0.5) < 5 * 0.75 / math.sqrt(n_eff)
    assert abs(lag1(c[:, 0]) - (rho_c + rho_r) / 2) < 0.03
    assert abs(c.std(axis=0) / math.sqrt(2 * 0.05**2) - 1).max() < 0.05


def test_cloud_clipping_is_counted_per_unit_and_row() -> None:
    """Mean 0: clipped at 0 about half the time, counted once per unit and row; a clipped
    cover gives exactly the clear-sky output."""
    pv = pv_outputs(3)
    d = drivers(scenarios(cloudiness={"mean": 0.0, "sigma": 0.2, "tau_s": 600.0},
                          solar_day_of_year=172), pv=pv)  # fmt: skip
    rows = run(d, 0, 2000, t0=12 * 3600)
    c = np.array([x.cloudiness for x in rows])
    assert d.clipped["cloudiness"] == int(np.count_nonzero(c == 0.0))
    assert abs(d.clipped["cloudiness"] / c.size - 0.5) < 0.1
    first = rows[0]
    sky = 1e3 * 5.0 * float(clear_sky((12 * 3600 % DAY_S) / 3600, 172, 40.0))
    np.testing.assert_array_equal(first.pv.p_avail_w[first.cloudiness == 0], sky)


# ------------------------------------------------------------------------------------- wind


def test_wind_is_correlated_across_units() -> None:
    cf = {"mean": 0.4, "sigma": 0.1, "tau_s": 3600.0, "residual_sigma": 0.02}
    wind = wind_outputs(2)
    d = drivers(scenarios(wind_capacity_factor=cf), wind=wind)
    rows = run(d, 0, 5000)
    p = np.array([x.wind.p_avail_w for x in rows]) / 1e4
    cf_drawn = np.array([x.wind_capacity_factor for x in rows])
    np.testing.assert_allclose(p, cf_drawn, rtol=1e-12)  # 10 kW units, availability 1
    assert np.corrcoef(p[:, 0], p[:, 1])[0, 1] > 0.9
    assert abs(lag1(p[:, 0]) - math.exp(-D / 3600)) < 0.03
    clipped = (cf_drawn == 0) | (cf_drawn == 1)
    assert d.clipped["wind_capacity_factor"] == int(np.count_nonzero(clipped))
    with pytest.raises(ValueError, match="wind_capacity_factor"):
        drivers(scenarios(), wind=wind)


# ---------------------------------------------------------------------------- repeatability


def test_rows_depend_on_the_path_and_the_row_only() -> None:
    """The same path gives the same rows whoever runs it; another path gives other rows; rows
    must be consumed in order (a skipped row is refused, never silently drawn)."""
    s = scenarios(
        cloudiness={"mean": 0.5, "sigma": 0.1, "tau_s": 1800.0, "residual_sigma": 0.05},
        source_voltage_pu={"mean": 1.0, "sigma": 0.01, "tau_s": 600, "lower": 0.9},
        solar_day_of_year=172,
    )
    a = run(drivers(s, pv=pv_outputs()), 100, 30)
    b = run(drivers(s, pv=pv_outputs()), 100, 30)
    other = run(drivers(s, r=1, pv=pv_outputs()), 100, 30)
    for x, y in zip(a, b, strict=True):
        assert x.v_src == y.v_src
        np.testing.assert_array_equal(x.pv.p_w, y.pv.p_w)
    assert [x.v_src for x in a] != [x.v_src for x in other]
    d = drivers(s, pv=pv_outputs())
    d.row(5, 360)
    with pytest.raises(ValueError, match="row by row"):
        d.row(7, 480)


def test_config_processes() -> None:
    """A number is a constant; a varying process needs its correlation time; the mean lies in
    the bounds; a varying source voltage needs a positive lower bound."""
    from pydantic import ValidationError

    assert scenarios(source_voltage_pu=1.05).source_voltage_pu.mean == 1.05
    with pytest.raises(ValidationError, match="tau_s"):
        scenarios(source_voltage_pu={"mean": 1.0, "sigma": 0.01, "lower": 0.9})
    with pytest.raises(ValidationError, match="lower bound"):
        scenarios(source_voltage_pu={"mean": 1.0, "sigma": 0.01, "tau_s": 60})
    with pytest.raises(ValidationError, match="outside"):
        scenarios(cloudiness={"mean": 0.5, "upper": 0.4})
    with pytest.raises(ValidationError, match="tau_s"):
        scenarios(source_unbalance={"mean": 0.01, "angle_sigma_rad": 0.1})
    with pytest.raises(ValidationError):
        scenarios(source_unbalance={"distribution": "uniform", "low": 0.0, "high": 0.02})
