"""Tests for PV placement (per variant) and outputs (per scenario)."""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridfm_datakit_distr.config.schema import PV, Variants
from gridfm_datakit_distr.config.value_spec import Fixed
from gridfm_datakit_distr.engine.setpoints import setpoint_report
from gridfm_datakit_distr.model.electrical import GROUND
from gridfm_datakit_distr.model.seeds import scenario_rng
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import PreparedNetwork, prepare_network
from gridfm_datakit_distr.scenarios.der import (
    PVOutputs,
    clear_sky,
    cloud_factor,
    pv_units,
)
from gridfm_datakit_distr.variants.generate import generate_variant
from gridfm_datakit_distr.variants.perturbation import VariantSpec, edit_script, sample_perturbation
from gridfm_datakit_distr.variants.targets import VariantTargets, collect_targets
from tests.circuits import VARIANT_FEEDER, write_circuit

SEED = 5
ALL_PV: dict[str, Any] = {
    "penetration": 1.0,
    "kwp": {"distribution": "uniform", "low": 2, "high": 6},
}


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> tuple[Network, Path, PreparedNetwork]:
    root = tmp_path_factory.mktemp("der")
    write_circuit(root / "src", VARIANT_FEEDER)
    network = Network(id="t/der", source="src", master="master.dss")
    return network, root, prepare_network(network, root=root)


@pytest.fixture(scope="module")
def targets(base: tuple[Network, Path, PreparedNetwork]) -> VariantTargets:
    return collect_targets(base[2])


def pv(**changes: Any) -> PV:
    return PV.model_validate({**ALL_PV, **changes})


def with_(spec: PV, **changes: Any) -> PV:
    """``spec`` with its per-scenario keys (``cloudiness``, ``availability``) changed."""
    return PV.model_validate({**spec.model_dump(), **changes})


# ------------------------------------------------------------------- placement


UNPERTURBED = Variants.model_validate(
    {
        "n_variants": 1,
        "line_length_scale": 1.0,
        "phase_reallocation_fraction": 0.0,
    }
)
"""Variants as the defaults were before they perturbed: the source network."""


def test_customers_are_every_enabled_load(targets: VariantTargets) -> None:
    by = {c.element: c for c in targets.customers}
    assert sorted(by) == [f"Load.{n}" for n in ("h1", "h2", "h3", "h4", "h5", "pp")]
    assert (by["Load.h1"].bus1, by["Load.h1"].phases, by["Load.h1"].conn) == ("b1.1.4", 1, "wye")
    assert by["Load.pp"].bus1 == "b3.1.2"


def test_placement_is_monotone_in_the_penetration(targets: VariantTargets) -> None:
    def placed(rho: float) -> dict[str, float]:
        return sample_perturbation(VariantSpec(pv=pv(penetration=rho)), targets, SEED, 0, 0).pv_kwp

    assert placed(0.0) == {}
    sets = [set(placed(rho)) for rho in (0.2, 0.5, 0.8, 1.0)]
    assert all(a <= b for a, b in itertools.pairwise(sets))  # common random numbers
    assert len(sets[-1]) == 6
    full = placed(1.0)
    assert all(2.0 <= kwp < 6.0 for kwp in full.values())
    half = placed(0.5)
    assert all(half[k] == full[k] for k in half)  # sizes do not depend on who is chosen


def test_the_penetration_is_drawn_per_variant(targets: VariantTargets) -> None:
    spec = pv(penetration={"distribution": "uniform", "low": 0.0, "high": 1.0})
    drawn = {
        sample_perturbation(VariantSpec(pv=spec), targets, SEED, 0, k).pv_penetration
        for k in range(5)
    }
    assert len(drawn) == 5


def test_generators_sit_on_their_customers_nodes(
    base: tuple[Network, Path, PreparedNetwork], targets: VariantTargets
) -> None:
    network, root, _ = base
    variants = Variants.model_validate({"phase_reallocation_fraction": 1.0})
    result = generate_variant(network, targets, VariantSpec(variants, pv=pv()), SEED, 0, root=root)
    assert result.status == "ok", result.failures
    model, p = result.model, result.perturbation
    assert model is not None
    assert p is not None
    elements = {e.name: e for e in model.elements}

    def nodes(name: str) -> list[str]:
        return [
            model.nodes[k].opendss_node if k != GROUND else "0" for k in elements[name].terminals[0]
        ]

    for load in p.pv_kwp:
        generator = f"Generator.pv_{load.split('.', 1)[1]}"
        assert nodes(generator) == nodes(load)
    assert set(p.phases) <= set(p.pv_kwp)  # moved customers keep their PV on the new phase
    news = [c for c in result.script if c.startswith("New Generator.")]
    assert len(news) == 6
    assert all(" kW=0 kvar=0 model=1 vminpu=0.6 vmaxpu=1.5" in c for c in news)


def test_zero_penetration_reproduces_the_base_case(
    base: tuple[Network, Path, PreparedNetwork], targets: VariantTargets
) -> None:
    network, root, prepared = base
    p = sample_perturbation(VariantSpec(UNPERTURBED, pv=pv(penetration=0.0)), targets, SEED, 0, 0)
    assert edit_script(p, targets) == []
    result = generate_variant(
        network, targets, VariantSpec(UNPERTURBED, pv=pv(penetration=0.0)), SEED, 0, root=root
    )
    assert result.model is not None
    assert [e.name for e in result.model.elements] == [e.name for e in prepared.model.elements]


def test_a_drawn_reactive_limit_is_used(targets: VariantTargets) -> None:
    spec = pv(
        reactive_fraction={"distribution": "uniform", "low": 0.3, "high": 0.5},
        reactive_threshold={"distribution": "uniform", "low": 0.0, "high": 0.1},
    )
    p = sample_perturbation(VariantSpec(UNPERTURBED, pv=spec), targets, SEED, 0, 0)
    units = pv_units(p, spec)  # does not raise
    assert len(units) == 6
    assert [u.reactive_fraction for u in units] == [p.pv_reactive_fraction[u.load] for u in units]
    assert [u.reactive_threshold for u in units] == [p.pv_reactive_threshold[u.load] for u in units]
    assert len({u.reactive_fraction for u in units}) > 1  # drawn per unit, not the default 0.44


# ------------------------------------------------------------------- outputs


def declination(day: float) -> float:
    """Cooper (1969), radians."""
    return math.radians(23.45) * math.sin(2 * math.pi * (284 + day) / 365)


def sunrise_hour_angle(latitude_deg: float, day: float) -> float:
    """``ω_s = arccos(-tan φ tan δ)`` (Duffie and Beckman eq. 1.6.10), radians."""
    return math.acos(-math.tan(math.radians(latitude_deg)) * math.tan(declination(day)))


EQUINOX = 81  # Cooper's declination is 0 on day 81
MANCHESTER = 53.48


def test_clear_sky_at_normal_incidence_is_the_clear_sky_model() -> None:
    # equator, equinox, solar noon, horizontal plane: the sun at the zenith, normal to the plane
    g_on = 1367 * (1 + 0.033 * math.cos(2 * math.pi * EQUINOX / 365))  # D&B eq. 1.4.1a
    air_mass = 1 / (1 + 0.50572 * 96.07995**-1.6364)  # Kasten and Young (1989) at zenith 0
    tau_b = 0.7 ** (air_mass**0.678)  # Meinel and Meinel (1976)
    normal = g_on * (tau_b + 0.271 - 0.294 * tau_b) / 1000  # beam + Liu-Jordan diffuse
    assert float(clear_sky(12.0, EQUINOX, 0.0, tilt_deg=0.0)) == pytest.approx(normal, rel=1e-12)
    assert 0.95 < normal < 1.1


def test_the_sun_rises_and_sets_at_the_formula_hour_angle() -> None:
    for latitude, day in ((MANCHESTER, 172), (MANCHESTER, 355), (38.72, 81), (-30.0, 10)):
        half_day = math.degrees(sunrise_hour_angle(latitude, day)) / 15  # hours
        for edge, inside in ((12 - half_day, 1), (12 + half_day, -1)):
            assert float(clear_sky(edge - inside * 1e-6, day, latitude, tilt_deg=0.0)) == 0.0
            assert float(clear_sky(edge + inside * 1e-3, day, latitude, tilt_deg=0.0)) > 0.0
    # day length 2 ω_s / 15 at Manchester: 16.8 h at the June solstice, 7.2 h at the December one
    # (geometric sunrise: no refraction nor the sun's radius, which add about 20 min a day)
    hours = np.arange(0, 24, 1 / 600)
    for day, length in ((172, 16.79), (355, 7.21)):
        lit = (clear_sky(hours, day, MANCHESTER, tilt_deg=0.0) > 0).sum() / 600
        assert 2 * math.degrees(sunrise_hour_angle(MANCHESTER, day)) / 15 == pytest.approx(
            length, abs=0.01
        )
        assert lit == pytest.approx(length, abs=0.01)


def test_polar_night_and_midnight_sun() -> None:
    hours = np.arange(0, 24, 1 / 60)
    for tilt in (0.0, 30.0, 90.0):
        assert not clear_sky(hours, 355, 70.0, tilt_deg=tilt).any()  # the sun never rises
    assert float(clear_sky(0.0, 172, 70.0, tilt_deg=0.0)) > 0.0  # nor sets
    assert not clear_sky(hours, 172, -70.0).any()  # the southern winter


def test_clear_sky_output_is_bounded_and_faces_the_equator() -> None:
    hours, days = np.arange(0, 24, 0.25), np.arange(1, 366)
    grid_h, grid_d = np.meshgrid(hours, days)
    for latitude in np.arange(-90.0, 91.0, 7.5):
        for tilt in (0.0, 30.0, 90.0):
            out = clear_sky(grid_h, grid_d, latitude, tilt_deg=tilt)
            assert out.min() >= 0.0
            assert out.max() <= 1.1
    # winter noon: an equator-facing plane gets more than a horizontal one, in either hemisphere
    for latitude, day in ((45.0, 355), (-45.0, 172)):
        assert clear_sky(12.0, day, latitude) > 1.5 * clear_sky(12.0, day, latitude, tilt_deg=0.0)
    # sun above the horizon but behind the plane (June, 05:00 at Manchester: in the north-east):
    # diffuse light only, less than the horizontal plane's
    assert 0 < clear_sky(5.0, 172, MANCHESTER) < clear_sky(5.0, 172, MANCHESTER, tilt_deg=0.0)


def test_clouds() -> None:
    assert cloud_factor(0.0) == 1.0
    assert cloud_factor(1.0) == pytest.approx(0.25)  # Kasten and Czeplak (1980)
    assert cloud_factor(0.5) == pytest.approx(1 - 0.75 * 0.5**3.4)
    c = np.linspace(0, 1, 1001)
    assert (np.diff(cloud_factor(c)) <= 0).all()  # never brighter under more cloud


def outputs(
    base: tuple[Network, Path, PreparedNetwork], targets: VariantTargets, **changes: Any
) -> tuple[PVOutputs, Any]:
    network, root, _ = base
    spec = pv(**changes)
    result = generate_variant(network, targets, VariantSpec(pv=spec), SEED, 0, root=root)
    assert result.perturbation is not None
    units = pv_units(result.perturbation, spec)
    return PVOutputs(units, spec, result.perturbation.pv_latitude), result


def test_outputs_follow_the_profile_and_the_rating(
    base: tuple[Network, Path, PreparedNetwork], targets: VariantTargets
) -> None:
    fleet, _ = outputs(
        base,
        targets,
        reactive={"power_factor": {"distribution": "uniform", "low": 0.9, "high": 1.0}},
    )
    kwp = np.array([u.kwp for u in fleet.units])
    rated = np.array([u.s_rated_va for u in fleet.units])
    assert rated == pytest.approx(1100 * kwp)  # 1.1 kVA per kWp, the default
    noon = fleet.draw(SEED, 0, 0, 0, time_s=12 * 3600)
    clouds = noon.p_avail_w / (1000 * kwp * fleet.sky(SEED, 0, 0, 0, 12 * 3600))
    assert np.ptp(clouds) < 1e-15  # the cloud factor, one per scenario
    assert cloud_factor(1.0) <= clouds[0] <= 1.0
    assert np.array_equal(noon.p_w, noon.p_avail_w)
    assert (noon.q_var <= 0).all()  # absorbing below unit power factor
    assert (np.hypot(noon.p_w, noon.q_var) <= rated * (1 + 1e-12)).all()
    night = fleet.draw(SEED, 0, 0, 0, time_s=86400 + 2 * 3600)  # 02:00 on a later day
    assert not night.p_w.any()
    free = [fleet.draw(SEED, 0, 0, s, time_s=None).p_avail_w[0] for s in range(40)]  # any hour
    day = [p for p in free if p > 0]
    assert 0 < len(day) < 40  # day and night
    assert len(set(day)) == len(day)


def test_the_latitude_is_drawn_per_variant_and_moves_the_sky_only(
    base: tuple[Network, Path, PreparedNetwork], targets: VariantTargets
) -> None:
    fleet, result = outputs(base, targets)
    latitude = result.perturbation.pv_latitude
    assert 25.0 <= latitude < 55.0  # the default range
    assert json.loads(result.perturbation.to_json())["pv_latitude_deg"] == latitude
    drawn = [
        sample_perturbation(VariantSpec(UNPERTURBED, pv=fleet.spec), targets, SEED, 0, k)
        for k in range(20)
    ]
    assert len({p.pv_latitude for p in drawn}) == 20
    fixed = sample_perturbation(
        VariantSpec(UNPERTURBED, pv=with_(fleet.spec, latitude=40.0)), targets, SEED, 0, 0
    )
    assert fixed.pv_latitude == 40.0
    first = sample_perturbation(VariantSpec(UNPERTURBED, pv=fleet.spec), targets, SEED, 0, 0)
    assert replace(fixed, pv_latitude=first.pv_latitude) == first  # no other draw moves
    # another latitude changes the clear sky of a scenario, not its clouds nor availabilities
    north = PVOutputs(fleet.units, fleet.spec, 55.0)
    days = set()
    for s in range(20):
        a, b = fleet.draw(SEED, 0, 0, s, None), north.draw(SEED, 0, 0, s, None)
        sky_a, sky_b = fleet.sky(SEED, 0, 0, s, None), north.sky(SEED, 0, 0, s, None)
        assert (sky_a > 0) == (a.p_avail_w > 0).all()
        if sky_a > 0 and sky_b > 0:
            np.testing.assert_allclose(a.p_avail_w / sky_a, b.p_avail_w / sky_b, rtol=1e-12)
        days.add(int(scenario_rng(SEED, 0, 0, s, "pv_day").integers(1, 366)))
    assert len(days) > 15  # a day of the year per scenario
    with pytest.raises(ValueError, match="latitude"):
        PVOutputs(fleet.units, fleet.spec).draw(SEED, 0, 0, 0, None)


def test_the_default_availability_changes_nothing(
    base: tuple[Network, Path, PreparedNetwork], targets: VariantTargets
) -> None:
    fleet, _ = outputs(base, targets)
    assert fleet.spec.availability == Fixed(1.0)
    explicit = PVOutputs(fleet.units, with_(fleet.spec, availability=1.0), fleet.latitude_deg)
    for s in range(5):
        a = fleet.draw(SEED, 0, 0, s, time_s=11 * 3600)
        b = explicit.draw(SEED, 0, 0, s, time_s=11 * 3600)
        kwp = np.array([u.kwp for u in fleet.units])
        clouds = a.p_avail_w / (1e3 * kwp * fleet.sky(SEED, 0, 0, s, 11 * 3600))
        assert np.ptp(clouds) < 1e-15  # one cloud factor, no availability share per unit
        assert cloud_factor(1.0) <= clouds[0] <= 1.0
        assert np.array_equal(a.p_avail_w, b.p_avail_w)


def test_a_drawn_availability_varies_per_unit(
    base: tuple[Network, Path, PreparedNetwork], targets: VariantTargets
) -> None:
    fleet, _ = outputs(base, targets)
    spec = {"distribution": "uniform", "low": 0.5, "high": 1.0}
    varied = PVOutputs(fleet.units, with_(fleet.spec, availability=spec), fleet.latitude_deg)
    shares = []
    for s in range(10):
        draw = varied.draw(SEED, 0, 0, s, time_s=12 * 3600)
        share = draw.p_avail_w / fleet.draw(SEED, 0, 0, s, time_s=12 * 3600).p_avail_w
        assert ((share >= 0.5) & (share < 1.0)).all()
        assert np.array_equal(draw.p_avail_w, varied.draw(SEED, 0, 0, s, 12 * 3600).p_avail_w)
        shares.append(share)
    ratio = np.array(shares)[:, 0] / np.array(shares)[:, 1]
    assert np.ptp(ratio) > 0.1  # two units' outputs are no longer proportional across scenarios


def test_a_unit_out_of_service_injects_nothing(
    base: tuple[Network, Path, PreparedNetwork], targets: VariantTargets
) -> None:
    fleet, _ = outputs(base, targets)
    spec = {"distribution": "choice", "values": [0.0, 1.0], "weights": [0.5, 0.5]}
    varied = PVOutputs(fleet.units, with_(fleet.spec, availability=spec), fleet.latitude_deg)
    draws = [varied.draw(SEED, 0, 0, s, time_s=12 * 3600) for s in range(5)]
    off = np.concatenate([d.p_avail_w == 0 for d in draws])
    assert off.any()
    assert not off.all()
    for d in draws:
        out = d.p_avail_w == 0
        assert not d.p_w[out].any()
        assert not d.q_var[out].any()


def test_only_in_service_units_can_supply_vars_at_night(
    base: tuple[Network, Path, PreparedNetwork], targets: VariantTargets
) -> None:
    fleet, _ = outputs(
        base,
        targets,
        reactive_threshold=0.0,
        reactive={"mode": "uniform"},
        availability={"distribution": "choice", "values": [0.0, 1.0], "weights": [0.5, 0.5]},
    )
    draws = [fleet.draw(SEED, 0, 0, s, time_s=0) for s in range(5)]
    for s, d in enumerate(draws):
        on = np.asarray(fleet.availability(SEED, 0, 0, s)) > 0
        assert not d.p_avail_w.any()
        assert np.array_equal(d.q_var != 0, on)
    assert any(d.q_var.any() and not d.q_var.all() for d in draws)


def test_an_undersized_inverter_clips_the_output(
    base: tuple[Network, Path, PreparedNetwork], targets: VariantTargets
) -> None:
    fleet, _ = outputs(base, targets, inverter_kva_per_kwp=0.8)  # DC/AC ratio 1.25
    rated = np.array([u.s_rated_va for u in fleet.units])
    draws = [fleet.draw(SEED, 0, 0, s, time_s=12 * 3600) for s in range(10)]
    p_avail, p = (np.concatenate([getattr(d, f) for d in draws]) for f in ("p_avail_w", "p_w"))
    assert (p_avail > np.tile(rated, 10)).any()  # some clipping happens at noon
    assert np.array_equal(p, np.minimum(p_avail, np.tile(rated, 10)))
    for d in draws:
        assert (np.hypot(d.p_w, d.q_var) <= rated * (1 + 1e-12)).all()


def reactive_limit(fleet: PVOutputs, p_avail: Any, p: Any) -> Any:
    """``L``, the bound of a drawn ``q``: the OPF's limit and the rating's circle, computed here
    from the units' values."""
    rated = np.array([u.s_rated_va for u in fleet.units])
    fraction = np.array([u.reactive_fraction for u in fleet.units])
    threshold = np.array([u.reactive_threshold for u in fleet.units])
    q_opf = np.where(p_avail < threshold * rated, 0.0, fraction * rated)
    return np.minimum(q_opf, np.sqrt(np.maximum(rated**2 - p**2, 0.0)))


def test_a_uniform_reactive_mode_draws_q_both_ways_within_its_limits(
    base: tuple[Network, Path, PreparedNetwork], targets: VariantTargets
) -> None:
    """Any hour (night, the threshold, the OPF's limit) at the default rating; at 11:00 under a
    clear sky with inverters rated at their kWp the circle binds (p/S 0.97: 0.26 S < 0.44 S)."""
    cases = ((1.1, {}, None), (1.0, {"cloudiness": 0.0}, 11 * 3600))
    binds: set[str] = set()
    q_all: list[Any] = []
    for kva_per_kwp, profile, time_s in cases:
        fleet, _ = outputs(base, targets, inverter_kva_per_kwp=kva_per_kwp)
        drawn_fleet, _ = outputs(
            base, targets, inverter_kva_per_kwp=kva_per_kwp, reactive={"mode": "uniform"}
        )
        default = PVOutputs(fleet.units, with_(fleet.spec, **profile), fleet.latitude_deg)
        drawn = PVOutputs(
            drawn_fleet.units, with_(drawn_fleet.spec, **profile), drawn_fleet.latitude_deg
        )
        rated = np.array([u.s_rated_va for u in drawn.units])
        for s in range(40):
            a, b = default.draw(SEED, 0, 0, s, time_s), drawn.draw(SEED, 0, 0, s, time_s)
            assert np.array_equal(a.p_avail_w, b.p_avail_w)  # the mode moves q only
            assert np.array_equal(a.p_w, b.p_w)
            assert not a.q_var.any()  # power factor 1
            limit = reactive_limit(drawn, b.p_avail_w, b.p_w)
            assert (np.abs(b.q_var) <= limit * (1 + 1e-9)).all()
            assert not b.q_var[limit == 0].any()
            circle = np.sqrt(rated**2 - b.p_w**2)
            for name, where in (
                ("none", limit == 0),
                ("circle", (limit > 0) & (limit == circle)),
                ("opf", (limit > 0) & (limit < circle)),
            ):
                if where.any():
                    binds.add(name)
            q_all.append(b.q_var)
    q = np.concatenate(q_all)
    assert (q > 0).any()  # both directions
    assert (q < 0).any()
    assert binds == {"none", "circle", "opf"}


def test_a_power_factor_is_held_within_the_reactive_limit(
    base: tuple[Network, Path, PreparedNetwork], targets: VariantTargets
) -> None:
    """``q = -min(p tan(acos pf), L)``: the power flow's operating point stays within the OPF's
    reactive range. At pf 0.85 (tan 0.62 > 0.44) the OPF's limit binds at high output; just after
    sunrise (available power below the threshold) the unit gives no reactive power."""
    fleet, _ = outputs(base, targets, reactive={"power_factor": 0.85})
    tan = np.tan(np.arccos([u.power_factor for u in fleet.units]))
    rated = np.array([u.s_rated_va for u in fleet.units])
    binds: set[str] = set()
    hours = [None] * 40 + [6.1 * 3600]
    for s, time_s in enumerate(hours):
        draw = fleet.draw(SEED, 0, 0, s, time_s)
        limit = reactive_limit(fleet, draw.p_avail_w, draw.p_w)
        np.testing.assert_array_equal(draw.q_var, -np.minimum(draw.p_w * tan, limit))
        opf = (limit < draw.p_w * tan) & (limit < np.sqrt(rated**2 - draw.p_w**2))
        if opf.any():
            binds.add("opf")
        if ((draw.p_w > 0) & (limit == 0)).any():
            binds.add("threshold")
    assert binds == {"opf", "threshold"}


def test_the_engine_delivers_the_sampled_outputs(
    base: tuple[Network, Path, PreparedNetwork], targets: VariantTargets
) -> None:
    network, root, _ = base
    fleet, result = outputs(base, targets)
    draw = fleet.draw(SEED, 0, 0, 3, time_s=11 * 3600)
    prepared = prepare_network(
        network, root=root, variant_id=result.variant_id, edits=result.script
    )
    for unit, p_w, q_var in zip(fleet.units, draw.p_w, draw.q_var, strict=True):
        prepared.ctx.command(
            f"Edit {unit.generator} kW={float(p_w) / 1e3!r} kvar={float(q_var) / 1e3!r}"
        )
    assert prepared.ctx.solve().converged
    report = setpoint_report(prepared.ctx)
    assert report.passes()
    api = prepared.ctx.api
    delivered = 0.0
    for unit in fleet.units:
        api.Circuit.SetActiveElement(unit.generator)
        delivered -= float(np.asarray(api.CktElement.Powers())[0::2].sum()) * 1e3
    assert delivered == pytest.approx(draw.p_w.sum(), rel=1e-9)
