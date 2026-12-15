"""Wind units: config, placement per variant, output per scenario, power flow and the views of the
stored tables, OPF controls and their evaluation, on inline feeders (the OPF tests need the
``opf`` extra)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.config.schema import (
    PV,
    GenerationConfig,
    SampledCosts,
    Storage,
    Variants,
    Wind,
)
from gridfm_datakit_distr.config.value_spec import Fixed, Uniform
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.model.seeds import scenario_rng
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import PreparedNetwork, load_network, prepare_network
from gridfm_datakit_distr.scenarios.der import PVUnit, WindDraw, WindOutputs, wind_units
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.solve.pf_batch import VariantRunner, prepare_options
from gridfm_datakit_distr.solve.tables import chunk_tables
from gridfm_datakit_distr.variants.generate import generate_variant, readback_mismatches
from gridfm_datakit_distr.variants.perturbation import (
    Perturbation,
    VariantSpec,
    edit_script,
    sample_perturbation,
)
from gridfm_datakit_distr.variants.targets import VariantTargets, collect_targets
from tests.circuits import DG_FEEDER, dg_catalog, opf_catalog, write_circuit

SEED = 5
BASE: dict[str, Any] = {
    "dataset_name": "t",
    "networks": {"include": ["x"]},
    "scenarios": {"n_scenarios_per_variant": 1},
    "settings": {"seed": 1},
}


def wind(**keys: Any) -> Wind:
    return Wind.model_validate(keys)


# ------------------------------------------------------------------------------------ config


def test_wind_is_off_by_default_and_on_with_its_defaults_when_empty() -> None:
    assert GenerationConfig.model_validate(BASE).wind is None
    on = GenerationConfig.model_validate({**BASE, "wind": {}}).wind
    assert on == Wind()
    assert (on.penetration, on.kw, on.capacity_factor) == (
        Uniform(0.0, 0.3), Uniform(5.0, 50.0), Uniform(0.0, 1.0),
    )  # fmt: skip
    assert (on.inverter_kva_per_kw, on.availability, on.power_factor) == (1.1, Fixed(1.0),
                                                                          Fixed(1.0))  # fmt: skip
    assert (on.reactive_fraction, on.reactive_threshold) == (PV().reactive_fraction,
                                                             PV().reactive_threshold)  # fmt: skip
    costs = SampledCosts()
    assert (costs.wind_c1, costs.wind_c2) == (costs.pv_c1, costs.pv_c2)  # as PV


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("penetration", 1.5, "<= 1"),
        ("kw", 0.0, "> 0"),
        ("inverter_kva_per_kw", 0.0, "greater than 0"),
        ("power_factor", 1.2, "<= 1"),
        ("capacity_factor", {"distribution": "uniform", "low": 0.5, "high": 1.5}, "<= 1"),
        ("availability", -0.1, ">= 0"),
        ("reactive", {"mode": "uniform"}, "Extra inputs"),
    ],
)
def test_wrong_wind_settings_are_refused(key: str, value: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Wind.model_validate({key: value})


# ---------------------------------------------------------------------------------- variants


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> tuple[Network, Path, PreparedNetwork]:
    root = tmp_path_factory.mktemp("wind")
    write_circuit(root / "src", DG_FEEDER)
    network = Network(id="t/wind", source="src", master="master.dss")
    return network, root, prepare_network(network, root=root)


@pytest.fixture(scope="module")
def targets(base: tuple[Network, Path, PreparedNetwork]) -> VariantTargets:
    return collect_targets(base[2])


def without_wind(p: Perturbation) -> Perturbation:
    return replace(p, wind_penetration=0.0, wind_kw={}, wind_power_factor={},
                   wind_reactive_fraction={}, wind_reactive_threshold={})  # fmt: skip


def test_wind_leaves_every_other_draw_unchanged(targets: VariantTargets) -> None:
    """Wind draws from its own streams: the variant without it is the one a config without
    ``wind`` draws, value for value and in its record."""
    spec = VariantSpec(
        Variants(phase_reallocation_fraction=0.5), pv=PV(penetration=0.6),
        storage=Storage(share=1.0), dg_kw=10.0,
    )  # fmt: skip
    before = sample_perturbation(spec, targets, SEED, 0, 0)
    assert sample_perturbation(replace(spec, wind=None), targets, SEED, 0, 0) == before
    with_wind = sample_perturbation(replace(spec, wind=wind(penetration=0.5)), targets, SEED, 0, 0)
    assert with_wind.wind_kw
    assert without_wind(with_wind) == before
    data = json.loads(with_wind.to_json())
    assert {k: v for k, v in data.items() if not k.startswith("wind_")} == json.loads(
        before.to_json()
    )
    script = edit_script(with_wind, targets)
    assert [c for c in script if "Generator.wind_" not in c] == edit_script(before, targets)
    assert "wind" not in before.to_json()


def test_placement_is_monotone_in_the_penetration(targets: VariantTargets) -> None:
    def placed(rho: float) -> dict[str, float]:
        p = sample_perturbation(VariantSpec(wind=wind(penetration=rho)), targets, SEED, 0, 0)
        return p.wind_kw

    low, high, every = placed(0.3), placed(0.7), placed(1.0)
    assert 0 < len(low) < len(high) < len(every) == len(targets.customers)
    assert all(high[load] == kw for load, kw in low.items())  # same unit, same size
    assert all(every[load] == kw for load, kw in high.items())
    assert all(5.0 <= kw < 50.0 for kw in every.values())
    assert placed(0.0) == {}


def test_the_record_holds_the_drawn_quantities_only(targets: VariantTargets) -> None:
    fixed = sample_perturbation(VariantSpec(wind=wind(penetration=1.0)), targets, SEED, 0, 0)
    data = json.loads(fixed.to_json())
    assert (data["wind_penetration"], data["wind_kw"]) == (1.0, fixed.wind_kw)
    assert not {"wind_power_factor", "wind_reactive_fraction", "wind_reactive_threshold"} & set(
        data
    )
    spec = wind(
        penetration=1.0,
        power_factor={"distribution": "uniform", "low": 0.9, "high": 1.0},
        reactive_fraction={"distribution": "uniform", "low": 0.3, "high": 0.44},
        reactive_threshold={"distribution": "uniform", "low": 0.0, "high": 0.1},
    )
    drawn = sample_perturbation(VariantSpec(wind=spec), targets, SEED, 0, 0)
    assert drawn.wind_kw == fixed.wind_kw  # each from its own stream
    data = json.loads(drawn.to_json())
    for key, (low, high) in {"wind_power_factor": (0.9, 1.0),
                             "wind_reactive_fraction": (0.3, 0.44),
                             "wind_reactive_threshold": (0.0, 0.1)}.items():  # fmt: skip
        assert set(data[key]) == set(drawn.wind_kw)
        assert all(low <= v < high for v in data[key].values())
    units = wind_units(drawn, spec)
    assert [u.load for u in units] == sorted(drawn.wind_kw)
    for u in units:
        assert u.generator == f"Generator.wind_{u.load.split('.')[1]}"
        assert u.s_rated_va == 1.1 * u.kw * 1e3
        assert u.power_factor == drawn.wind_power_factor[u.load]
        assert u.reactive_fraction == drawn.wind_reactive_fraction[u.load]
        assert u.reactive_threshold == drawn.wind_reactive_threshold[u.load]


def test_units_sit_on_their_loads_nodes_after_a_phase_move(
    base: tuple[Network, Path, PreparedNetwork], targets: VariantTargets
) -> None:
    """``Generator.wind_<load>`` after the PV units, on its customer's nodes after the phase
    move, constant power in the load window; the read-back finds a unit put elsewhere."""
    network, root, _ = base
    spec = VariantSpec(
        Variants(phase_reallocation_fraction=1.0), pv=PV(penetration=1.0),
        wind=wind(penetration=1.0),
    )  # fmt: skip
    result = generate_variant(network, targets, spec, SEED, 0, root=root, keep_prepared=True)
    assert result.status == "ok", result.failures
    p, prepared = result.perturbation, result.prepared
    assert p is not None
    assert prepared is not None
    news = [c for c in result.script if c.startswith("New Generator.")]
    names = [c.split()[1] for c in news]
    loads = sorted(c.element.split(".")[1] for c in targets.customers)
    assert names == [f"Generator.pv_{x}" for x in loads] + [f"Generator.wind_{x}" for x in loads]
    for c in news[len(loads) :]:
        load = "Load." + c.split()[1].split("_", 1)[1]
        assert f" bus1={p.phases[load][1]} " in c  # every movable load moves at fraction 1
        assert c.endswith(" kW=0 kvar=0 model=1 vminpu=0.6 vmaxpu=1.5")
    assert readback_mismatches(p, targets, prepared) == []
    moved = p.phases["Load.h1"][1]
    elsewhere = moved[:-3] + ("3.4" if moved.endswith("1.4") else "1.4")
    script = [c.replace(f"wind_h1 bus1={moved} ", f"wind_h1 bus1={elsewhere} ")
              for c in result.script]  # fmt: skip
    assert script != list(result.script)
    wrong = load_network(network, None, root, variant_id="t/wind/v0000", edits=script)
    assert readback_mismatches(p, targets, wrong) == [
        "Generator.wind_h1: not on the nodes of Load.h1"
    ]


# ------------------------------------------------------------------------------- scenarios

THREE = Perturbation(0, wind_kw={"Load.a": 10.0, "Load.b": 20.0, "Load.c": 5.0})
KW = np.array([10.0, 20.0, 5.0])


def capacity_factor(spec: Wind, s: int) -> float:
    return float(spec.capacity_factor.sample(scenario_rng(SEED, 0, 0, s, "wind_output")))


def test_the_output_is_a_network_capacity_factor_times_each_units_availability() -> None:
    spec = Wind()
    fleet = WindOutputs(wind_units(THREE, spec), spec)
    factors = []
    for s in range(12):
        d = fleet.draw(SEED, 0, 0, s)
        cf = capacity_factor(spec, s)
        assert np.array_equal(d.p_avail_w, 1e3 * KW * cf)  # one factor for every unit
        assert np.array_equal(d.p_w, d.p_avail_w)  # below the rating: no clipping
        assert np.array_equal(d.q_var, np.zeros(3))  # power factor 1
        assert np.array_equal(fleet.draw(SEED, 0, 0, s).p_w, d.p_w)  # deterministic
        factors.append(cf)
    assert np.ptp(factors) > 0.5  # per scenario
    spec = wind(availability={"distribution": "uniform", "low": 0.5, "high": 1.0})
    derated = WindOutputs(wind_units(THREE, spec), spec)
    for s in range(5):
        share = derated.draw(SEED, 0, 0, s).p_avail_w / (1e3 * KW * capacity_factor(spec, s))
        assert ((share >= 0.5) & (share < 1.0 + 1e-12)).all()
        assert len(set(share.round(9))) == 3  # per unit


def test_the_inverter_clips_and_absorbs_within_the_limits_of_a_pv_inverter() -> None:
    spec = wind(inverter_kva_per_kw=0.8, power_factor=0.9, capacity_factor=1.0)
    (u,) = units = wind_units(Perturbation(0, wind_kw={"Load.a": 10.0}), spec)
    assert u.s_rated_va == 8e3
    full = WindOutputs(units, spec).draw(SEED, 0, 0, 0)
    assert (full.p_avail_w[0], full.p_w[0], full.q_var[0]) == (10e3, 8e3, 0.0)  # on the circle

    def at(cf: float) -> WindDraw:
        return WindOutputs(units, spec.model_copy(update={"capacity_factor": Fixed(cf)})).draw(
            SEED, 0, 0, 0
        )

    half = at(0.5)
    assert half.q_var[0] == pytest.approx(-5e3 * math.tan(math.acos(0.9)), rel=1e-12)
    capped = spec.model_copy(update={"capacity_factor": Fixed(0.5), "power_factor": Fixed(0.5)})
    q = (
        WindOutputs(wind_units(Perturbation(0, wind_kw={"Load.a": 10.0}), capped), capped)
        .draw(SEED, 0, 0, 0)
        .q_var[0]
    )
    assert q == pytest.approx(-0.44 * 8e3, rel=1e-12)  # the reactive limit, not tan(acos 0.5)
    dusk = at(0.03)
    assert (dusk.p_w[0], dusk.q_var[0]) == (300.0, 0.0)  # below 0.05 of the rating: no q
    pv = PVUnit("Generator.pv_a", "Load.a", 10.0, 8e3, 0.9, 0.44, 0.05)
    for p_avail in (0.0, 300.0, 400.0, 8e3):
        assert u.q_max_var(p_avail) == pv.q_max_var(p_avail)
    assert (u.q_max_var(300.0), u.q_max_var(400.0)) == (0.0, 0.44 * 8e3)


def test_the_load_ramp_scales_wind_too() -> None:
    from gridfm_datakit_distr.solve.pf_batch import _Draws, _scaled

    w = WindDraw(np.array([5.0]), np.array([4.0]), np.array([-1.0]))
    draws = _Draws(np.ones(1), np.ones(1), None, None, 1.0, None, wind=w)
    half = _scaled(draws, 0.5).wind
    assert half is not None
    assert (half.p_w.tolist(), half.q_var.tolist()) == ([2.0], [-0.5])
    assert half.p_avail_w is w.p_avail_w  # as PV's, the available power is not ramped


# ------------------------------------------------------------------------------ power flow


def runner(tmp_path: Path, **sections: Any) -> VariantRunner:
    cfg = GenerationConfig.model_validate(
        {
            **BASE,
            "pv": {"penetration": 0.5},
            "wind": {"penetration": 0.5, "kw": 3.0},
            "scenarios": {"n_scenarios_per_variant": 10, "controls": {"mode": "as_is"}},
            "settings": {"seed": SEED, "residual_sample_rate": 1.0},
            **sections,
        }
    )
    write_circuit(tmp_path / "src", DG_FEEDER)
    network = Network(id="t/net", source="src", master="master.dss")
    options = prepare_options(cfg)
    targets = collect_targets(prepare_network(network, options, tmp_path))
    spec = VariantSpec(cfg.variants, pv=cfg.pv, wind=cfg.wind, storage=cfg.storage,
                       dg_kw=10.0 if cfg.dg else None)  # fmt: skip
    result = generate_variant(network, targets, spec, SEED, 0, options=options, root=tmp_path)
    assert result.status == "ok"
    return VariantRunner(network, result, cfg, 0, root=tmp_path)


def test_the_engine_delivers_the_drawn_setpoints_also_at_night(tmp_path: Path) -> None:
    r = runner(tmp_path, wind={"penetration": 0.5, "kw": 3.0, "power_factor": 0.95})
    assert r.wind is not None
    assert r.pv is not None
    api, night_wind = r.ctx.api, 0
    for s in range(8):
        o = r.run(s)
        assert o.pf_status == "converged", o.message  # the setpoint check covers the units
        assert o.residual_rel is not None
        assert o.residual_rel < 1e-6
        assert o.wind_p_w is not None
        assert o.wind_q_var is not None
        assert o.pv_p_avail_w is not None
        drawn = r.wind.draw(SEED, r.net, r.k, s)
        assert np.array_equal(o.wind_p_w, drawn.p_w)
        assert np.array_equal(o.wind_q_var, drawn.q_var)
        assert (o.wind_q_var <= 0).all()  # absorbing at power factor 0.95
        for unit, p_w, q_var in zip(r.wind.units, o.wind_p_w, o.wind_q_var, strict=True):
            api.Circuit.SetActiveElement(unit.generator)
            powers = np.asarray(api.CktElement.Powers())
            assert -powers[0::2].sum() * 1e3 == pytest.approx(p_w, rel=1e-6, abs=1e-6)
            assert -powers[1::2].sum() * 1e3 == pytest.approx(q_var, rel=1e-6, abs=1e-6)
        night_wind += bool(o.pv_p_avail_w.sum() == 0 and o.wind_p_w.sum() > 0)
    assert night_wind  # no sun, wind


def test_wind_rows_follow_pv_in_the_der_table(tmp_path: Path) -> None:
    """``scenarios/der``: PV, wind, storage, then DG; a wind row has ``der_type`` ``wind``, its
    available power and inverter rating, and no trip flag (``pv.trip`` trips PV units only)."""
    r = runner(tmp_path, pv={"penetration": 0.5, "trip": {}}, storage={"share": 1.0}, dg={})
    assert r.pv is not None
    assert r.wind is not None
    assert r.storage is not None
    assert r.dg is not None
    outcomes = [r.run(s) for s in range(3)]
    der = chunk_tables(r, outcomes)["scenarios/der"].to_pylist()
    n = [len(x.units) for x in (r.pv, r.wind, r.storage, r.dg)]
    assert len(der) == 3 * sum(n)
    first = der[: sum(n)]
    kinds = [k for k, m in zip(("pv", "wind", "bess", "dg"), n, strict=True) for _ in range(m)]
    assert [d["der_type"] for d in first] == kinds
    index = {e.name: e.idx for e in r.model.elements}
    rows = first[n[0] : n[0] + n[1]]
    assert [d["element_idx"] for d in rows] == [index[u.generator] for u in r.wind.units]
    o = outcomes[0]
    assert o.wind_p_w is not None
    assert o.wind_p_avail_w is not None
    assert [d["p_w"] for d in rows] == np.float32(o.wind_p_w).tolist()
    assert [d["p_avail_w"] for d in rows] == np.float32(o.wind_p_avail_w).tolist()
    assert all(d["s_rated_va"] == np.float32(1.1 * 3e3) and d["tripped"] is None for d in rows)
    assert all(isinstance(d["tripped"], bool) for d in first[: n[0]])  # PV units: flagged


# -------------------------------------------------------------- a dataset and its views


@pytest.fixture(scope="module")
def pf_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Power-flow labels with PV, wind (drawn power factor and availability), storage and DG."""
    root = tmp_path_factory.mktemp("wind_pf")
    cfg = GenerationConfig.model_validate({
        "dataset_name": "d", "networks": {"include": ["t/dg"]}, "variants": {"n_variants": 2},
        "pv": {"penetration": 0.5},
        "wind": {"penetration": 0.5, "kw": 4.0,
                 "power_factor": {"distribution": "uniform", "low": 0.9, "high": 1.0},
                 "availability": {"distribution": "choice", "values": [0.0, 1.0],
                                  "weights": [0.5, 0.5]}},
        "storage": {"share": 0.5}, "dg": {},
        "scenarios": {"n_scenarios_per_variant": 4},
        "settings": {"seed": 3, "num_processes": 1},
    })  # fmt: skip
    generate(cfg, root / "out", catalog=dg_catalog(root), root=root)
    return root / "out"


def converged(out: Path) -> list[int]:
    meta = read_table(out / "scenarios/scenario_meta").to_pylist()
    return [r["scenario_id"] for r in meta if r["pf_status"] == "converged"]


def test_the_stored_tables_reproduce_the_voltages(pf_dataset: Path) -> None:
    """Closed loop and Kron view: the wind units enter ``s_drawn`` from ``scenarios/der`` as
    any other generator."""
    from gridfm_datakit_distr.validate.closed_loop import closed_loop
    from gridfm_datakit_distr.views.kron import kron_solve

    der = read_table(pf_dataset / "scenarios/der").to_pylist()
    rows = [r for r in der if r["der_type"] == "wind"]
    assert any(r["p_w"] > 0 for r in rows)
    assert any(r["p_avail_w"] == 0 < r["s_rated_va"] for r in rows)  # out of service
    reader = DatasetReader(pf_dataset)
    ids = converged(pf_dataset)
    assert len(ids) == len(reader.meta)
    wind_idx = {(r["scenario_id"], r["element_idx"]) for r in rows}
    for sc in reader.scenarios(ids):
        mine = {k for s, k in wind_idx if s == sc.scenario_id}
        assert mine <= set(sc.s_drawn)  # drawn power: minus the output
        assert closed_loop(sc).max_dv_pu <= 1e-6
        k = kron_solve(sc)
        assert k.v.size == k.nodes.size


def test_stats_and_the_positive_sequence_export_count_wind(
    pf_dataset: Path, tmp_path: Path
) -> None:
    from typer.testing import CliRunner

    from gridfm_datakit_distr.cli import app
    from gridfm_datakit_distr.views.posseq_export import export_posseq

    result = CliRunner().invoke(app, ["stats", str(pf_dataset)])
    assert result.exit_code == 0, result.output
    (export,) = export_posseq(pf_dataset, tmp_path / "x")
    n = len(converged(pf_dataset))
    assert export.statuses == {"converged": n}
    raw = export.raw_dir / "{}" / "scenario_partition=0"
    bus = pq.read_table(str(raw).format("bus_data.parquet"))
    der = read_table(pf_dataset / "scenarios/der")
    for column, x in (("p_w", "x_der_p_mw"), ("p_avail_w", "x_der_p_avail_mw")):
        total = float(np.sum(der.column(column).to_numpy().astype(np.float64)))
        assert float(np.sum(bus.column(x).to_numpy())) == pytest.approx(total / 1e6, rel=1e-9)


# --------------------------------------------------------------------------------------- OPF


def opf_config(**changes: Any) -> GenerationConfig:
    pytest.importorskip("casadi")
    from tests.test_opf_labels import config

    return config(**changes)


LV_WIND: dict[str, Any] = {
    "networks.include": ["t/lv"],
    # the units of the PV labels' feeder: together they push the far end above its bound
    "wind": {"penetration": 1.0, "kw": 30.0, "inverter_kva_per_kw": 1.0},
}


@pytest.fixture(scope="module")
def lv(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """OPF labels, economic costs, on the three-customer LV feeder with 30 kW of PV and 30 kW of
    wind at each customer."""
    cfg = opf_config(**LV_WIND)
    root = tmp_path_factory.mktemp("wind_opf")
    generate(cfg, root / "out", catalog=opf_catalog(root), root=root)
    return root / "out"


def by_kind(out: Path) -> dict[tuple[int, int], dict[str, Any]]:
    """``scenarios/der`` rows by (scenario, element)."""
    return {(r["scenario_id"], r["element_idx"]): r
            for r in read_table(out / "scenarios/der").to_pylist()}  # fmt: skip


def test_wind_units_are_dispatched_curtailed_and_verified(lv: Path) -> None:
    from gridfm_datakit_distr.opf.support import LABEL_STATUSES, SOLVED

    opf = {r["scenario_id"]: r for r in read_table(lv / "opf/opf_meta").to_pylist()}
    assert {r["opf_status"] for r in opf.values()} <= LABEL_STATUSES
    assert {r["opf_class"] for r in opf.values()} == {"A", "B"}
    assert all(r["verified"] and r["verify_max_dv_pu"] <= 1e-6 for r in opf.values())
    pf = by_kind(lv)
    rows = read_table(lv / "opf/opf_der").to_pylist()
    assert len(rows) == 6 * len(opf)  # three PV, then three wind units
    kinds = [pf[r["scenario_id"], r["element_idx"]]["der_type"] for r in rows[:6]]
    assert kinds == ["pv"] * 3 + ["wind"] * 3
    der_order = [k for (s, k), r in pf.items() if s == rows[0]["scenario_id"]]
    assert [r["element_idx"] for r in rows[:6]] == der_order  # the order of scenarios/der
    wind = [r for r in rows if pf[r["scenario_id"], r["element_idx"]]["der_type"] == "wind"]
    # economic: renewables free, but for the tie-break 1e-4 / S of the 30 kVA units
    assert {(r["c1"], r["c2"]) for r in rows} == {(0.0, 1e-4 / 30e3)}
    for r in wind:
        d = pf[r["scenario_id"], r["element_idx"]]
        s, avail = d["s_rated_va"], d["p_avail_w"]
        assert s == 30e3
        tol = 1e-6 * s
        assert -tol <= r["p_w"] <= avail + tol
        assert math.hypot(r["p_w"], r["q_var"]) <= s + tol
        expected = 0.0 if avail < 0.05 * s else 0.44 * s
        assert r["q_max_var"] == pytest.approx(expected, rel=1e-6)
        assert abs(r["q_var"]) <= r["q_max_var"] + tol
    curtailed = {}
    for sid, m in opf.items():
        mine = [r for r in rows if r["scenario_id"] == sid]
        drop = [pf[sid, r["element_idx"]]["p_w"] - r["p_w"] for r in mine]
        assert m["curtailment_w"] == pytest.approx(sum(drop), rel=1e-5, abs=0.05)  # PV + wind
        curtailed[sid] = sum(drop[3:])  # wind
    assert any(opf[s]["opf_class"] == "B" and c > 1.0 for s, c in curtailed.items())
    # no sun, wind: the wind units are dispatched while the PV units sit at zero
    night = [
        sid for sid, m in opf.items()
        if m["opf_status"] == SOLVED
        and all(pf[sid, r["element_idx"]]["p_avail_w"] == 0 for r in rows[:3])
        and any(r["scenario_id"] == sid and r["p_w"] > 1e3 for r in wind)
    ]  # fmt: skip
    assert night


def test_neither_sun_nor_wind_leaves_nothing_free(tmp_path: Path) -> None:
    """Wind units without available power and no PV: class A is the power flow, verified
    (``fixed_feasible``), class B has nothing to move; the message names the wind units."""
    from gridfm_datakit_distr.opf.support import FIXED_FEASIBLE, NO_FREE_VARIABLE

    calm = {"networks.include": ["t/lv"], "pv.penetration": 0.0,
            "wind": {"penetration": 1.0, "kw": 30.0, "capacity_factor": 0.0}}  # fmt: skip
    out = tmp_path / "out"
    generate(opf_config(**calm), out, catalog=opf_catalog(tmp_path), root=tmp_path)
    opf = read_table(out / "opf/opf_meta").to_pylist()
    assert {(r["opf_class"], r["opf_status"]) for r in opf} == {("A", FIXED_FEASIBLE)}
    assert all(r["verified"] and r["curtailment_w"] == 0.0 for r in opf)
    rows = read_table(out / "opf/opf_der").to_pylist()
    assert len(rows) == 3 * len(opf)
    assert all(r["p_w"] == r["q_var"] == r["q_max_var"] == 0.0 for r in rows)
    out = tmp_path / "b"
    limits = {"networks.voltage_limits": {"vmin_pu": 0.80, "vmax_pu": 0.95}}  # every one above
    generate(opf_config(**calm, **limits), out, catalog=opf_catalog(tmp_path), root=tmp_path)
    opf = read_table(out / "opf/opf_meta").to_pylist()
    assert {(r["opf_class"], r["opf_status"]) for r in opf} == {("B", NO_FREE_VARIABLE)}
    assert all(r["opf_message"].startswith("PV and wind units all fixed") for r in opf)


def test_verify_bounds_a_wind_unit_by_its_inverter_rating(tmp_path: Path) -> None:
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.model.ids import split_scenario_id
    from gridfm_datakit_distr.opf.labels import OPFLabeller
    from gridfm_datakit_distr.opf.support import SOLVED
    from gridfm_datakit_distr.opf.verify import verify
    from gridfm_datakit_distr.solve import executor

    cfg = opf_config(**LV_WIND)
    (job,) = executor.jobs_of(cfg, opf_catalog(tmp_path))
    try:
        r = executor._slot(job, 0, cfg, tmp_path, "").runner
        assert r is not None
        labeller = OPFLabeller(r, cfg)
        for s in range(8):
            o = r.run(s)
            row = labeller.label(o)
            if row.status == SOLVED and o.wind_p_avail_w is not None and o.wind_p_avail_w.any():
                break
        else:
            pytest.fail("no solved scenario with wind")
        assert row.result is not None
        assert row.verification is not None
        assert row.verification.verified
        assert split_scenario_id(o.scenario_id)[2] == s
        model = r.state_model(str(o.state_id))
        over = replace(row.result, wind_q_var=np.sqrt(1.01 * row.result.wind_s_rated_va**2
                                                      - row.result.wind_p_w**2))  # fmt: skip
        check = verify(r.ctx, model, labeller.bounds, over)
        assert check.reason is not None
        assert "inverter rating exceeded: Generator.wind_" in check.reason
    finally:
        executor._init_worker(None)


# ------------------------------------------------------- costs and evaluation of a dispatch

STORED: dict[str, Any] = {
    "dataset_name": "d",
    "networks": {"include": ["t/dg"]},
    "variants": {"n_variants": 1},
    "pv": {"penetration": 0.8, "reactive": {"mode": "uniform"}},
    "wind": {
        "penetration": 0.5, "kw": 6.0,
        "power_factor": {"distribution": "uniform", "low": 0.9, "high": 1.0},
        "availability": {"distribution": "choice", "values": [0.0, 1.0], "weights": [0.3, 0.7]},
    },
    "storage": {"share": 0.5},
    "dg": {"availability": {"distribution": "choice", "values": [0.0, 1.0],
                            "weights": [0.3, 0.7]}},
    "scenarios": {
        "n_scenarios_per_variant": 6,
        "source_unbalance": {"distribution": "uniform", "low": 0.0, "high": 0.02},
    },
    "opf": {"costs": {"preset": "sampled"}},
    "settings": {"seed": 5, "num_processes": 1},
}  # fmt: skip
"""Every kind of unit, sampled costs, an unbalanced source."""


@dataclass
class Stored:
    root: Path
    out: Path
    config: GenerationConfig
    labelled: list[int]


def generated(root: Path, data: dict[str, Any]) -> Stored:
    from gridfm_datakit_distr.opf.support import LABEL_STATUSES

    cfg = GenerationConfig.model_validate(data)
    generate(cfg, root / "out", catalog=dg_catalog(root), root=root)
    opf = read_table(root / "out" / "opf/opf_meta").to_pylist()
    labelled = sorted(r["scenario_id"] for r in opf if r["opf_status"] in LABEL_STATUSES)
    assert labelled
    return Stored(root, root / "out", cfg, labelled)


@pytest.fixture(scope="module")
def stored(tmp_path_factory: pytest.TempPathFactory) -> Stored:
    pytest.importorskip("casadi")
    return generated(tmp_path_factory.mktemp("wind_stored"), STORED)


def test_sampled_wind_costs_come_last_and_leave_the_others_unchanged(
    stored: Stored, tmp_path: Path
) -> None:
    """Wind's coefficients are drawn after every other one (stored between the PV units and the
    DG, the OPF's order): the dataset without wind has the same costs for the other units; the
    stored costs reproduce the objective."""
    without = generated(tmp_path, {**STORED, "wind": None})
    pf = by_kind(stored.out)
    rows = read_table(stored.out / "opf/opf_der").to_pylist()
    kind = {(r["scenario_id"], r["element_idx"]): pf[r["scenario_id"], r["element_idx"]][
        "der_type"] for r in rows}  # fmt: skip
    wind = [r for r in rows if kind[r["scenario_id"], r["element_idx"]] == "wind"]
    assert wind
    assert all(0.0 <= r["c1"] < 1.0 and r["c2"] == 0.0 for r in wind)
    assert len({r["c1"] for r in wind}) == len(wind)  # per unit and scenario
    for sid in {r["scenario_id"] for r in rows}:
        order = [kind[sid, r["element_idx"]] for r in rows if r["scenario_id"] == sid]
        assert order == sorted(order, key=["pv", "wind", "bess", "dg"].index)
    # a unit is its kind and its rank in it: wind shifts the element indices of the others
    others = costs_by_rank(rows, kind)
    old = read_table(without.out / "opf/opf_der").to_pylist()
    pf_old = by_kind(without.out)
    before = costs_by_rank(old, {(r["scenario_id"], r["element_idx"]): pf_old[
        r["scenario_id"], r["element_idx"]]["der_type"] for r in old})  # fmt: skip
    assert {k for _, k, _ in others} == {"pv", "wind", "bess", "dg"}
    assert {k: c for k, c in others.items() if k[1] != "wind"} == before
    meta = read_table(stored.out / "opf/opf_meta").to_pylist()
    meta_before = {
        r["scenario_id"]: r for r in read_table(without.out / "opf/opf_meta").to_pylist()
    }
    assert all(m["source_c1"] == meta_before[m["scenario_id"]]["source_c1"] for m in meta)
    for m in meta:
        if m["scenario_id"] not in stored.labelled:
            continue
        mine = [r for r in rows if r["scenario_id"] == m["scenario_id"]]
        p0 = m["source_p_w"]
        cost = m["source_c1"] * p0 + m["source_c2"] * p0**2
        cost += sum(r["c1"] * r["p_w"] + r["c2"] * r["p_w"] ** 2 for r in mine)
        assert cost == pytest.approx(m["objective"], rel=1e-6, abs=1e-2)  # float32 dispatch


def costs_by_rank(
    rows: list[dict[str, Any]], kind: dict[tuple[int, int], str]
) -> dict[tuple[int, str, int], tuple[float, float]]:
    """``opf/opf_der``'s ``(c1, c2)`` by scenario, unit kind and the unit's rank in its kind."""
    out, rank = {}, Counter[tuple[int, str]]()
    for r in rows:
        key = (r["scenario_id"], kind[r["scenario_id"], r["element_idx"]])
        out[(*key, rank[key])] = (r["c1"], r["c2"])
        rank[key] += 1
    return out


def beyond(spec: Any, scale: float) -> Any:
    """PV and wind units at ``scale`` times their rating, generators at ``scale`` times their
    capacity (1 kW if out of service), storage at its set-point, no reactive power."""
    from gridfm_datakit_distr.evaluation import OPFDispatch

    n_pv, n_dg, n_wind = len(spec.pv_names), len(spec.dg_names), len(spec.wind_names)
    dg = np.where(spec.dg_p_max_w > 0, spec.dg_p_max_w, 1e3)
    return OPFDispatch(scale * spec.pv_s_rated_va, np.zeros(n_pv), scale * dg, np.zeros(n_dg),
                       scale * spec.wind_s_rated_va, np.zeros(n_wind), spec.bess_p_w,
                       np.zeros(len(spec.bess_names)))  # fmt: skip


@pytest.fixture
def replay(stored: Stored) -> Iterator[Any]:
    """The runner of the stored dataset's variant, for scenarios to be replayed in OpenDSS."""
    from gridfm_datakit_distr.solve import executor

    (job,) = executor.jobs_of(stored.config, dg_catalog(stored.root))
    reader = DatasetReader(stored.out)
    dg = reader.manifest.networks[0]["dg"]  # P^max, from the generation's preflight
    job = replace(job, dg_kw=dg["p_max_w"] / 1e3)
    try:
        r = executor._slot(job, 0, stored.config, stored.root, "").runner
        assert r is not None
        yield r
    finally:
        executor._init_worker(None)


def test_stored_wind_labels_evaluate_as_opendss_does(stored: Stored, replay: Any) -> None:
    """``OPFScenarioSpec.from_dataset`` reads the wind units; ``evaluate_opf_scenario`` on the
    stored tables gives what ``evaluate_opf_dispatch`` gives in OpenDSS, on the label (feasible,
    at its objective), beyond the ratings (violations) and far beyond (no power flow)."""
    from gridfm_datakit_distr.evaluation import (
        DispatchError,
        OPFScenarioSpec,
        evaluate_opf_dispatch,
        evaluate_opf_scenario,
    )
    from gridfm_datakit_distr.extract.source import read_source
    from gridfm_datakit_distr.model.ids import split_scenario_id

    reader = DatasetReader(stored.out)
    specs = OPFScenarioSpec.from_dataset(reader, stored.labelled)
    assert any(s.wind_names for s in specs.values())
    pairs = []
    for sc in reader.scenarios(stored.labelled):
        assert replay.run(split_scenario_id(sc.scenario_id)[2]).state_id == sc.state_id
        spec = specs[sc.scenario_id]
        assert spec.wind_names == tuple(u.generator for u in replay.wind.units)
        assert spec.der_c1.size == len(spec.names)
        replay.ctx.api.Vsources.First()  # the stored (float32) source voltage
        replay.ctx.api.Vsources.PU(spec.source_v_pu)
        source, model = read_source(replay.ctx, replay.model), reader.state_model(sc)
        cases = {"label": spec.label_dispatch, "beyond": beyond(spec, 1.5),
                 "diverging": beyond(spec, -1e4)}  # fmt: skip
        for case, d in cases.items():
            free = evaluate_opf_scenario(sc, spec, d, model_at_state=model)
            ref = evaluate_opf_dispatch(replay.ctx, model, source, spec, d)
            pairs.append((case, free, ref, bool(np.any(spec.dg_s_rated_va == 0))))
            if case == "label":
                assert ref.feasible
                assert ref.dispatch == DispatchError(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                # sampled costs on the float32 dispatch: ~1e-5 (the economic labels: 1e-6)
                assert abs(ref.objective_gap_rel) <= 1e-4, ref.objective_gap_abs
    for case, free, ref, off in pairs:
        assert (free.converged, free.feasible) == (ref.converged, ref.feasible), case
        assert free.inverter_excess_pu == ref.inverter_excess_pu
        assert free.control_bound_excess_pu == ref.control_bound_excess_pu
        assert free.dispatch == ref.dispatch
        if case == "diverging":
            assert not free.converged
            # a generator out of service has a circle of radius 0: 1 kW is infinitely beyond it
            expected = math.inf if off else pytest.approx(1e4 - 1)
            assert free.inverter_excess_pu == expected
            continue
        assert free.feasible == (case == "label")
        for name in ("voltage_excess_pu", "transformer_excess_pu", "line_excess_pu"):
            assert abs(getattr(free, name) - getattr(ref, name)) < 1e-6, (case, name)
        assert free.objective_pred == pytest.approx(ref.objective_pred, rel=1e-5)
        assert abs(free.objective_gap_rel - ref.objective_gap_rel) < 1e-5
    assert any(f.inverter_excess_pu == pytest.approx(0.5) for c, f, _, _ in pairs if c == "beyond")


def test_the_bounds_of_a_wind_unit_in_the_evaluation() -> None:
    from gridfm_datakit_distr.evaluation import OPFDispatch, OPFScenarioSpec
    from gridfm_datakit_distr.evaluation.opf import control_bound_excess, inverter_excess

    z = np.zeros(0)
    spec = OPFScenarioSpec(
        pv_names=(), dg_names=(), pv_p_avail_w=z, pv_s_rated_va=z, pv_q_max_var=z, dg_p_max_w=z,
        source_c1=1.0, source_c2=0.0, der_c1=np.zeros(2), der_c2=np.zeros(2), source_v_pu=1.0,
        vmin_pu=0.94, vmax_pu=1.1, label_objective=0.0,
        label_dispatch=OPFDispatch(z, z, wind_p_w=np.zeros(2), wind_q_var=np.zeros(2)),
        wind_names=("Generator.wind_a", "Generator.wind_b"), wind_p_avail_w=np.array([4e3, 0.0]),
        wind_s_rated_va=np.array([5e3, 0.0]), wind_q_max_var=np.array([2e3, 0.0]),
    )  # fmt: skip
    assert spec.names == spec.wind_names
    inside = OPFDispatch(z, z, wind_p_w=np.array([4e3, 0.0]), wind_q_var=np.array([-2e3, 0.0]))
    assert inverter_excess(spec, inside) == control_bound_excess(spec, inside) == 0.0
    over = OPFDispatch(z, z, wind_p_w=np.array([4.5e3, 0.0]), wind_q_var=np.array([3e3, 0.0]))
    assert inverter_excess(spec, over) == pytest.approx(math.hypot(4.5e3, 3e3) / 5e3 - 1)
    assert control_bound_excess(spec, over) == pytest.approx(1e3 / 5e3)  # |q| 1 kvar too much
    off = OPFDispatch(z, z, wind_p_w=np.array([0.0, 1.0]), wind_q_var=np.zeros(2))
    assert inverter_excess(spec, off) == math.inf  # a unit rated 0 VA delivers nothing
    assert inverter_excess(spec, off, zero_tol_va=2.0) == 0.0
    from gridfm_datakit_distr.evaluation.opf import _check

    with pytest.raises(ValueError, match=r"predicted\.wind_p_w"):
        _check(spec, OPFDispatch(z, z), "predicted")


def test_stored_wind_labels_evaluate_without_engine_or_casadi(stored: Stored) -> None:
    code = (
        "import sys\n"
        "for name in ('casadi', 'opendssdirect', 'dss'):\n"
        "    sys.modules[name] = None  # an import of it raises\n"
        "from pathlib import Path\n"
        "from gridfm_datakit_distr.evaluation import OPFScenarioSpec, evaluate_opf_scenario\n"
        "from gridfm_datakit_distr.io.reader import DatasetReader\n"
        "reader = DatasetReader(Path(sys.argv[1]))\n"
        "ids = [int(x) for x in sys.argv[2:]]\n"
        "specs = OPFScenarioSpec.from_dataset(reader, ids)\n"
        "assert any(s.wind_names for s in specs.values())\n"
        "for sc in reader.scenarios(ids):\n"
        "    spec, model = specs[sc.scenario_id], reader.state_model(sc)\n"
        "    e = evaluate_opf_scenario(sc, spec, spec.label_dispatch, model_at_state=model)\n"
        "    assert e.feasible, e\n"
    )
    args = [str(stored.out), *map(str, stored.labelled)]
    done = subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True,
                          check=False)  # fmt: skip
    assert done.returncode == 0, done.stderr
